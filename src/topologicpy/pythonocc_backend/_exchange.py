"""STEP translation and exact native hierarchy services for TPY archives."""

from __future__ import annotations

import threading

from .topology import Topology

_INTERFACE_LOCK = threading.RLock()


def _restore_root_type_hint(shape, root_type: str | None):
    """Restore only STEP topology distinctions known to be translator-ambiguous.

    OCCT maps a standalone Face and a Shell through STEP's
    ShellBasedSurfaceModel representation.  A TopologicPy-authored root-type
    hint lets us distinguish those two direct roundtrips.  Unhinted third-party
    STEP remains conservative and is never collapsed merely because a Shell has
    one Face.
    """
    if shape is None or root_type not in ("FACE", "EDGE"):
        return shape
    try:
        from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_WIRE

        shape_type = shape.ShapeType()
    except Exception:
        return shape

    if root_type == "FACE" and shape_type == TopAbs_SHELL:
        children = _direct_children(shape)
        faces = []
        for child in children:
            try:
                if child.ShapeType() == TopAbs_FACE:
                    faces.append(child)
            except Exception:
                pass
        if len(children) == 1 and len(faces) == 1:
            return faces[0]

    # Some STEP translators package a single standalone edge as a one-edge Wire.
    # This is the same class of ambiguity and is safe to resolve only when the
    # TopologicPy-authored hint explicitly says the source root was an Edge.
    if root_type == "EDGE" and shape_type == TopAbs_WIRE:
        children = _direct_children(shape)
        edges = []
        for child in children:
            try:
                if child.ShapeType() == TopAbs_EDGE:
                    edges.append(child)
            except Exception:
                pass
        if len(children) == 1 and len(edges) == 1:
            return edges[0]

    return shape


def _snapshot_interface(Interface_Static):
    """Capture only the process-global translator settings changed by this codec."""
    return {
        "write.step.schema": ("c", Interface_Static.CVal("write.step.schema")),
        "write.step.unit": ("c", Interface_Static.CVal("write.step.unit")),
        "xstep.cascade.unit": ("c", Interface_Static.CVal("xstep.cascade.unit")),
        "write.step.assembly": ("i", Interface_Static.IVal("write.step.assembly")),
        "write.step.tessellated": (
            "i",
            Interface_Static.IVal("write.step.tessellated"),
        ),
        "write.surfacecurve.mode": (
            "i",
            Interface_Static.IVal("write.surfacecurve.mode"),
        ),
    }


def _restore_interface(Interface_Static, state) -> None:
    for name, (kind, value) in state.items():
        if kind == "c":
            Interface_Static.SetCVal(name, value)
        else:
            Interface_Static.SetIVal(name, int(value))


def _direct_children(shape):
    """Return the direct OCCT children of ``shape`` without recursive exploration."""
    try:
        from OCC.Core.TopoDS import TopoDS_Iterator
    except Exception:
        return []

    children = []
    try:
        iterator = TopoDS_Iterator(shape)
        while iterator.More():
            child = iterator.Value()
            if child is not None and not child.IsNull():
                children.append(child)
            iterator.Next()
    except Exception:
        return []
    return children


def _normalise_transport_shape(shape):
    """Remove STEP/OCCT transport compounds that contain exactly one child.

    STEP product and representation translation can introduce TopoDS_Compound
    packaging around a single logical BREP result.  Such a wrapper is not a
    meaningful TopologicPy Cluster.  Only compounds with exactly one *direct*
    child are unwrapped, recursively.  Shells, CompSolids and compounds with
    multiple children are deliberately preserved because they can represent
    genuine CAD topology or assemblies.
    """
    try:
        from OCC.Core.TopAbs import TopAbs_COMPOUND
    except Exception:
        return shape

    current = shape
    seen = 0
    while current is not None and seen < 64:
        seen += 1
        try:
            if current.IsNull() or current.ShapeType() != TopAbs_COMPOUND:
                break
        except Exception:
            break
        children = _direct_children(current)
        if len(children) != 1:
            break
        current = children[0]
    return current


def _wrap_shape(shape):
    """Wrap an imported OCCT shape while preserving native container kind."""
    from .cluster import Cluster
    from .cell_complex import CellComplex

    try:
        from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID

        shape_type = shape.ShapeType()
    except Exception:
        shape_type = None

    if shape_type is not None:
        try:
            if shape_type == TopAbs_COMPOUND:
                result = Cluster.ByOcctShape(shape)
                if Topology.IsInstance(result, "Cluster"):
                    return result
            if shape_type == TopAbs_COMPSOLID:
                result = CellComplex.ByOcctShape(shape)
                if Topology.IsInstance(result, "CellComplex"):
                    return result
        except Exception:
            pass

    return Topology.ByOcctShape(shape)


def WriteSTEP(topology, temporary_path, schema, unit, assembly_mode, tolerance):
    shape = topology.GetOcctShape()
    if shape is None or shape.IsNull():
        raise RuntimeError("The OCCT BREP is null.")
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.Interface import Interface_Static
    from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer

    with _INTERFACE_LOCK:
        # Constructing the STEP controller initializes OCCT's STEP
        # Interface_Static resources before we inspect or change them.
        writer = STEPControl_Writer()
        state = _snapshot_interface(Interface_Static)
        try:
            # ``unit`` declares the physical unit represented by one
            # TopologicPy/OCCT coordinate unit. Keep CASCADE's internal
            # and STEP output units aligned so numerical scale is not
            # silently reinterpreted.
            Interface_Static.SetCVal("xstep.cascade.unit", unit)
            Interface_Static.SetCVal("write.step.unit", unit)
            Interface_Static.SetCVal("write.step.schema", schema)
            Interface_Static.SetIVal("write.step.assembly", assembly_mode)
            Interface_Static.SetIVal("write.step.tessellated", 0)
            Interface_Static.SetIVal("write.surfacecurve.mode", 1)
            # OCCT documents that a new model is required after changing
            # write.step.schema.
            writer.Model(True)
            if tolerance is not None:
                writer.SetTolerance(tolerance)
            transfer_status = writer.Transfer(shape, STEPControl_AsIs)
            if transfer_status != IFSelect_RetDone:
                raise RuntimeError("OCCT could not translate the BREP to STEP.")
            write_status = writer.Write(temporary_path)
            if write_status != IFSelect_RetDone:
                raise RuntimeError("OCCT could not write the STEP file.")
        finally:
            _restore_interface(Interface_Static, state)


def ReadSTEP(path, unit, root_type_hint):
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.Interface import Interface_Static
    from OCC.Core.STEPControl import STEPControl_Reader

    with _INTERFACE_LOCK:
        # Reader construction initializes the STEP translator resources.
        reader = STEPControl_Reader()
        previous_unit = Interface_Static.CVal("xstep.cascade.unit")
        try:
            Interface_Static.SetCVal("xstep.cascade.unit", unit)
            read_status = reader.ReadFile(path)
            if read_status != IFSelect_RetDone:
                raise RuntimeError("OCCT could not read the STEP file.")
            if not reader.TransferRoots():
                raise RuntimeError("OCCT could not transfer STEP roots to BREP.")
            count = int(reader.NbShapes())
            if count < 1:
                raise RuntimeError("The STEP file contains no transferable shapes.")

            # OCCT's OneShape() is the canonical aggregate result of the
            # transfer: it returns the sole result directly or a Compound
            # when several results were produced.  STEP product/representation
            # translation can additionally wrap one logical result in one or
            # more single-child Compounds, so remove only those transport
            # wrappers.
            shape = reader.OneShape()
            if shape is None or shape.IsNull():
                raise RuntimeError("OCCT produced a null STEP transfer result.")
            shape = _normalise_transport_shape(shape)
            shape = _restore_root_type_hint(shape, root_type_hint)
            shapes = [shape]
        finally:
            Interface_Static.SetCVal("xstep.cascade.unit", previous_unit)
    topologies = []
    for shape in shapes:
        topology = _wrap_shape(shape)
        if topology is None:
            raise RuntimeError(
                "An imported STEP root could not be wrapped as TopologicPy topology."
            )
        topologies.append(topology)
    return topologies


def Children(shape):
    from OCC.Core.TopoDS import TopoDS_Iterator

    iterator = TopoDS_Iterator(shape)
    children = []
    while iterator.More():
        children.append(iterator.Value())
        iterator.Next()
    return children


def Orientation(shape):
    return int(shape.Orientation())


def Oriented(shape, value):
    return shape.Oriented(type(shape.Orientation())(value))


def ReadShape(text):
    from .topology import _shape_from_brep_text

    return _shape_from_brep_text(text)


def WrapCompound(shape):
    from OCC.Core.TopAbs import TopAbs_COMPOUND
    from .cluster import Cluster

    if shape.ShapeType() != TopAbs_COMPOUND:
        return Topology.ByOcctShape(shape)
    wrapper = Cluster.ByTopologies(
        [WrapCompound(child) for child in Children(shape)], False
    )
    wrapper.shape = shape
    return wrapper


def RestoreSingletons(shape, aliases):
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopoDS import TopoDS_Iterator, TopoDS_Compound, TopoDS_CompSolid
    from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_SOLID
    from .occ_utils import is_valid_occ_solid

    if shape.ShapeType() != TopAbs_COMPOUND:
        return shape, frozenset()
    iterator = TopoDS_Iterator(shape, False, False)
    children = []
    while iterator.More():
        children.append(iterator.Value())
        iterator.Next()
    indices = set()
    for index, pair in aliases.items():
        if index >= len(children) or children[index].ShapeType() != TopAbs_SOLID:
            continue
        cells, complexes = pair.get("cell", []), pair.get("cellcomplex", [])
        if len(cells) != 1 or len(complexes) != 1:
            continue
        cell, complex_ = cells[0], complexes[0]
        checksum = cell["locator"].get("brepSha256")
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or checksum != complex_["locator"].get("brepSha256")
            or cell.get("dictionary") != complex_.get("dictionary")
            or not is_valid_occ_solid(children[index])
        ):
            continue
        indices.add(index)
    if not indices:
        return shape, frozenset()
    builder = BRep_Builder()
    rebuilt = TopoDS_Compound()
    builder.MakeCompound(rebuilt)
    for index, child in enumerate(children):
        if index in indices:
            container = TopoDS_CompSolid()
            builder.MakeCompSolid(container)
            builder.Add(container, child)
            child = container
        builder.Add(rebuilt, child)
    rebuilt.Location(shape.Location())
    rebuilt.Orientation(shape.Orientation())
    return rebuilt, frozenset(indices)
