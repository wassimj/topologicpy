"""Native identity, validation, repair and shared-boundary assembly."""

from __future__ import annotations


class Geometry:
    @staticmethod
    def IdentityToken(topology):
        return getattr(topology, "shape", None)

    @staticmethod
    def Same(a, b):
        if a is b:
            return a is not None
        try:
            return bool(a.IsSame(b))
        except (AttributeError, TypeError, RuntimeError, ValueError):
            return False

    @staticmethod
    def SameTopology(a, b):
        return a.shape.IsSame(b.shape)

    @staticmethod
    def UsablePair(a, b):
        return not a.IsNull() and not b.IsNull()

    @staticmethod
    def ReverseOrientation(topology):
        return type(topology).ByOcctShape(topology.shape.Reversed())

    @staticmethod
    def IsValid(topology):
        from OCC.Core.BRepCheck import BRepCheck_Analyzer

        return BRepCheck_Analyzer(topology.shape).IsValid()

    @staticmethod
    def Repair(topology, precision, tolerance):
        from OCC.Core.ShapeFix import ShapeFix_Shape
        from .topology import Topology

        fix = ShapeFix_Shape(topology.shape)
        fix.SetPrecision(precision)
        fix.SetMaxTolerance(max(tolerance, precision))
        fix.Perform()
        return Topology.ByOcctShape(fix.Shape())

    @staticmethod
    def IdentityIndex():
        return _IdentityIndex()

    @staticmethod
    def NativeShape(topology):
        if topology is None:
            return None

        try:
            shape = getattr(topology, "shape", None)
        except Exception:
            shape = None

        if shape is not None:
            return shape

        # Permit native TopoDS_Shape objects in private/synthetic paths without
        # importing OCC here. ShapeType + IsSame form the exact identity API we
        # need.
        if hasattr(topology, "ShapeType") and hasattr(topology, "IsSame"):
            return topology

        try:
            getter = getattr(topology, "GetOcctShape", None)
            if callable(getter):
                return getter()
        except Exception:
            pass

    @staticmethod
    def BucketKey(shape):
        if shape is None:
            return None

        try:
            shape_type = int(shape.ShapeType())
        except Exception:
            try:
                shape_type = str(shape.ShapeType())
            except Exception:
                shape_type = None

        try:
            shape_hash = hash(shape)
        except Exception:
            try:
                shape_hash = int(shape.HashCode(2147483647))
            except Exception:
                shape_hash = None

        return (shape_type, shape_hash)

    @staticmethod
    def BooleanOrEmpty(a, b, operation, empty):
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Common

        algorithm = {"DIFFERENCE": BRepAlgoAPI_Cut, "INTERSECTION": BRepAlgoAPI_Common}[
            operation
        ]
        return a._binary_boolean(b, algorithm, _empty_result=empty)

    @staticmethod
    def CellsBySharedRings(xyz, rings, owners, members, labels):
        from OCC.Core.gp import gp_Pnt
        from OCC.Core.BRepBuilderAPI import (
            BRepBuilderAPI_MakeVertex,
            BRepBuilderAPI_MakeEdge,
            BRepBuilderAPI_MakeFace,
        )
        from OCC.Core.BRep import BRep_Builder, BRep_Tool
        from OCC.Core.TopoDS import TopoDS_Wire, TopoDS_Shell, topods
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE
        from .topology import Topology

        vertices = [
            BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex() for p in xyz
        ]
        builder = BRep_Builder()
        edges = {}
        faces = []
        face_map = TopTools_IndexedMapOfShape()
        for fi, rs in enumerate(rings):
            wires = []
            for ring in rs:
                wire = TopoDS_Wire()
                builder.MakeWire(wire)
                for a, b in zip(ring, ring[1:] + ring[:1]):
                    key = (min(a, b), max(a, b))
                    if key not in edges:
                        make = BRepBuilderAPI_MakeEdge(
                            vertices[key[0]], vertices[key[1]]
                        )
                        if not make.IsDone():
                            raise ValueError(
                                f"Could not construct shared edge {key} of face {fi}"
                            )
                        edges[key] = make.Edge()
                    edge = (
                        edges[key]
                        if a == key[0]
                        else topods.Edge(edges[key].Reversed())
                    )
                    builder.Add(wire, edge)
                wire.Closed(True)
                wires.append(wire)
            make = BRepBuilderAPI_MakeFace(wires[0], True)
            for hole in wires[1:]:
                make.Add(hole)
            if not make.IsDone():
                raise ValueError(
                    f"Could not construct explicitly noded shared face {fi}"
                )
            face = make.Face()
            if not BRepCheck_Analyzer(face).IsValid():
                raise ValueError(
                    f"Invalid explicitly noded face {fi}; rooms {[labels[i] for i in sorted(owners[fi])]}"
                )
            if face_map.Add(face) != fi + 1:
                raise ValueError("Unexpected duplicate native shared face")
            faces.append(face)
        cells = []
        incidence = [set() for _ in faces]
        for i, indices in enumerate(members):
            shell = TopoDS_Shell()
            builder.MakeShell(shell)
            for fi in indices:
                builder.Add(shell, faces[fi])
            orient = ShapeFix_Shell(shell)
            orient.FixFaceOrientation(shell, True, False)
            fixed = orient.Shell()
            if fixed.IsNull() or not BRep_Tool.IsClosed(fixed):
                raise ValueError(
                    "Explicitly noded shared faces did not close room " + labels[i]
                )
            solid = ShapeFix_Solid().SolidFromShell(fixed)
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                raise ValueError("Invalid explicitly noded room solid " + labels[i])
            cell = Topology.ByOcctShape(solid)
            if not Topology.IsInstance(cell, "Cell"):
                raise ValueError(
                    "Native wrapper did not retain room solid " + labels[i]
                )
            ex = TopExp_Explorer(cell.shape, TopAbs_FACE)
            seen = set()
            while ex.More():
                fi = face_map.FindIndex(ex.Current()) - 1
                ex.Next()
                if fi < 0 or fi in seen:
                    raise ValueError(
                        "Native solid changed shared face identity " + labels[i]
                    )
                seen.add(fi)
                incidence[fi].add(i)
            if seen != set(indices):
                raise ValueError("Native solid changed owned face set " + labels[i])
            cells.append(cell)
        if incidence != [set(ids) for ids in owners]:
            raise ValueError("Explicit native shared face incidence differs from plan")
        return cells, incidence

    @staticmethod
    def SewOwnedFaces(faces, owners, labels, tolerance):
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell, topods
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from .topology import Topology

        sewing = BRepBuilderAPI_Sewing(min(tolerance, 1e-7))
        sewing.SetNonManifoldMode(True)
        for face in faces:
            sewing.Add(face.shape)
        sewing.Perform()
        members = [[] for _ in labels]
        for face, identities in zip(faces, owners):
            native = (
                sewing.Modified(face.shape)
                if sewing.IsModified(face.shape)
                else face.shape
            )
            if native.IsNull():
                raise ValueError("Shared interface disappeared during sewing")
            for identity in identities:
                members[identity].append(topods.Face(native))
        cells = []
        for label, boundaries in zip(labels, members):
            shell = TopoDS_Shell()
            builder = BRep_Builder()
            builder.MakeShell(shell)
            for face in boundaries:
                builder.Add(shell, face)
            orient = ShapeFix_Shell(shell)
            orient.FixFaceOrientation(shell, True, False)
            fixed_shell = orient.Shell()
            solid = ShapeFix_Solid().SolidFromShell(fixed_shell)
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                raise ValueError("Owned shared faces did not close room " + label)
            cell = Topology.ByOcctShape(solid)
            cells.append(cell)
        return cells

    @staticmethod
    def IndependentSingleton(topology, cell):
        from .topology import Topology
        from .cell_complex import CellComplex
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_CompSolid, topods

        if not topology.shape.IsSame(cell.shape):
            return topology
        builder = BRep_Builder()
        container = TopoDS_CompSolid()
        builder.MakeCompSolid(container)
        builder.Add(container, topods.Solid(cell.shape))
        complex = CellComplex(shape=container, cells=[cell])
        members = complex.Cells() or []
        if (
            not Topology.IsInstance(complex, "CellComplex")
            or len(members) != 1
            or not members[0].shape.IsSame(cell.shape)
            or complex.shape.IsSame(cell.shape)
        ):
            raise ValueError(
                "Could not establish independent singleton CellComplex identity"
            )
        return complex

    @staticmethod
    def RebuildSolid(repaired):
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell
        from .topology import Topology

        shell = TopoDS_Shell()
        builder = BRep_Builder()
        builder.MakeShell(shell)
        for face in repaired.Faces():
            builder.Add(shell, face.shape)
        orient = ShapeFix_Shell(shell)
        orient.FixFaceOrientation(shell, True, False)
        solid = ShapeFix_Solid().SolidFromShell(orient.Shell())
        if not solid.IsNull():
            repaired = Topology.ByOcctShape(solid)
        return repaired

    @staticmethod
    def CollectCells(cells):
        """Group native solids by shared face identity into genuine CellComplexes."""
        from .topology import Topology
        from .cluster import Cluster
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE
        from OCC.Core.TopoDS import TopoDS_CompSolid, topods
        from OCC.Core.BRep import BRep_Builder

        faces = TopTools_IndexedMapOfShape()
        owners = {}
        neighbours = [set() for _ in cells]
        for index, cell in enumerate(cells):
            explorer = TopExp_Explorer(cell.shape, TopAbs_FACE)
            while explorer.More():
                key = faces.Add(explorer.Current())
                explorer.Next()
                for other in owners.setdefault(key, set()):
                    if other != index:
                        neighbours[index].add(other)
                        neighbours[other].add(index)
                owners[key].add(index)
        remaining = set(range(len(cells)))
        parts = []
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            pending = [first]
            component = []
            while pending:
                index = pending.pop()
                component.append(index)
                more = neighbours[index] & remaining
                remaining.difference_update(more)
                pending.extend(sorted(more))
            if len(component) == 1:
                parts.append(cells[component[0]])
            else:
                builder = BRep_Builder()
                solid = TopoDS_CompSolid()
                builder.MakeCompSolid(solid)
                for index in sorted(component):
                    builder.Add(solid, topods.Solid(cells[index].shape))
                parts.append(Topology.ByOcctShape(solid))
        return parts[0] if len(parts) == 1 else Cluster.ByTopologies(parts)

    @staticmethod
    def RemoveEmptyWires(cell):
        from OCC.Core.BRepTools import BRepTools_ReShape, breptools
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.BRepGProp import brepgprop
        from OCC.Core.GProp import GProp_GProps
        from OCC.Core.TopoDS import topods
        from .topology import Topology

        reshape = BRepTools_ReShape()
        faces = TopExp_Explorer(cell.shape, TopAbs_FACE)
        removed = 0
        while faces.More():
            face = topods.Face(faces.Current())
            faces.Next()
            properties = GProp_GProps()
            brepgprop.SurfaceProperties(face, properties)
            if abs(properties.Mass()) <= 1e-12:
                # A collapsed outer face is just as invalid as a collapsed
                # hole wire.  Remove it before native topology inspection;
                # keeping it creates the one-vertex faces seen at roof seams.
                reshape.Remove(face)
                removed += 1
                continue
            outside = breptools.OuterWire(face)
            wires = TopExp_Explorer(face, TopAbs_WIRE)
            while wires.More():
                wire = topods.Wire(wires.Current())
                wires.Next()
                if wire.IsSame(outside):
                    continue
                edges = TopExp_Explorer(wire, TopAbs_EDGE)
                real = False
                while edges.More():
                    edge = topods.Edge(edges.Current())
                    edges.Next()
                    if not BRep_Tool.Degenerated(edge):
                        real = True
                        break
                zero_area = not real
                if real:
                    maker = BRepBuilderAPI_MakeFace(BRep_Tool.Surface(face), wire, True)
                    if maker.IsDone():
                        properties = GProp_GProps()
                        brepgprop.SurfaceProperties(maker.Face(), properties)
                        zero_area = abs(properties.Mass()) <= 1e-12
                if zero_area:
                    reshape.Remove(wire)
                    removed += 1
        if not removed:
            return cell
        cleaned = Topology.ByOcctShape(reshape.Apply(cell.shape))
        return cleaned

    @staticmethod
    def PartitionCells(cells, tolerance):
        from OCC.Core.BOPAlgo import BOPAlgo_CellsBuilder
        from OCC.Core.TopTools import TopTools_ListOfShape, TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_SOLID
        from .topology import Topology

        arguments = TopTools_ListOfShape()
        for cell in cells:
            arguments.Append(cell.shape)
        builder = BOPAlgo_CellsBuilder()
        builder.SetArguments(arguments)
        builder.SetFuzzyValue(min(tolerance, 1e-5))
        builder.SetRunParallel(False)
        builder.Perform()
        if builder.HasErrors():
            raise ValueError("Native shared-cell assembly failed")
        builder.AddAllToResult()
        builder.MakeContainers()
        # Do not fill small internal wires: they can be genuine shafts or voids.
        shared_shape = builder.Shape()
        solids = TopTools_IndexedMapOfShape()
        explorer = TopExp_Explorer(shared_shape, TopAbs_SOLID)
        result = []
        while explorer.More():
            solid = explorer.Current()
            explorer.Next()
            if not solids.Contains(solid):
                solids.Add(solid)
                result.append(Topology.ByOcctShape(solid))
        return result

    @staticmethod
    def Compound(retained):
        from .topology import Topology
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound

        compound = TopoDS_Compound()
        assembler = BRep_Builder()
        assembler.MakeCompound(compound)
        for cell in retained:
            assembler.Add(compound, cell.shape)
        return Topology.ByOcctShape(compound)

    @staticmethod
    def RepairCells(cleaned, before, tolerance):
        from .topology import Topology
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.ShapeFix import ShapeFix_Shape
        from OCC.Core.ShapeBuild import ShapeBuild_ReShape

        context = ShapeBuild_ReShape()
        # Repair invalid solids only. A shared context propagates corrected
        # faces to their valid neighbours without reprocessing valid rooms.
        for cell in before:
            if BRepCheck_Analyzer(cell.shape).IsValid():
                continue
            fix = ShapeFix_Shape(cell.shape)
            fix.SetContext(context)
            fix.SetPrecision(min(tolerance, 1e-7))
            fix.SetMaxTolerance(tolerance)
            fix.Perform()
        fixed_shape = context.Apply(cleaned.shape)
        fixed = Topology.ByOcctShape(fixed_shape)
        return fixed, BRepCheck_Analyzer(fixed_shape).IsValid()


class _IdentityIndex:
    def __init__(self):
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        self._index = TopTools_IndexedMapOfShape()

    def Add(self, topology):
        return self._index.Add(topology.shape)

    def FindIndex(self, topology):
        return self._index.FindIndex(topology.shape)

    def Extent(self):
        return self._index.Extent()

    def EdgeIndices(self, face):
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_EDGE
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.TopoDS import topods

        explorer = TopExp_Explorer(face.shape, TopAbs_EDGE)
        while explorer.More():
            edge = topods.Edge(explorer.Current())
            explorer.Next()
            if not BRep_Tool.Degenerated(edge):
                yield self._index.Add(edge)
