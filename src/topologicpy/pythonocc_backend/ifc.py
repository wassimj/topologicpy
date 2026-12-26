# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3.0 of the License, or (at your option)
# any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import math
import uuid


class IFCUtility:
    """Native construction and repair used by topologicpy.IFC.

    The analytical functions were moved here from the IFC class, which keeps a
    wrapper for each. They call back into IFC for the kernel-independent steps.
    """

    @staticmethod
    def SolidBoolean(cellA, cellB, operation: str):
        """Return (result, is_empty) for "DIFFERENCE" or "INTERSECTION" of two Cells.

        The result is None when the operation fails or is certified empty.
        """
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
        operations = {"DIFFERENCE": BRepAlgoAPI_Cut, "INTERSECTION": BRepAlgoAPI_Common}
        empty = object()
        result = cellA._binary_boolean(cellB, operations[operation], _empty_result=empty)
        return (None, True) if result is empty else (result, False)

    @staticmethod
    def LocalSharedComplex(rooms, tolerance, progress=None, face_plan=None):
        """Construct a native shared edge/face graph without global sewing.

        Each interface is constructed once. Each edge is constructed once and
        reused by every incident face, with the appropriate orientation. Room
        shells reference those same native faces. Validate native closure,
        volume and exact face incidence before creating the CellComplex.
        """
        from topologicpy.IFC import IFC
        from collections import Counter
        from OCC.Core.gp import gp_Pnt
        from OCC.Core.BRepBuilderAPI import (BRepBuilderAPI_MakeVertex,
            BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace)
        from OCC.Core.BRep import BRep_Builder, BRep_Tool
        from OCC.Core.TopoDS import TopoDS_Wire, TopoDS_Shell, topods
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from shapely.geometry import shape
        plan,owners=IFC._AnalyticalNew_local_face_plan(rooms,tolerance) if face_plan is None else face_plan
        if progress:progress('new_local_shared_face_plan',rooms=len(rooms),faces=len(plan),
                             shared_faces=sum(len(ids)==2 for ids in owners))
        xyz,rings=IFC._AnalyticalNew_shared_ring_graph(plan,tolerance)
        members=[[] for _ in rooms];counts=[Counter() for _ in rooms]
        for fi,(rs,ids) in enumerate(zip(rings,owners)):
            for i in ids:
                members[i].append(fi)
                for ring in rs:
                    counts[i].update(tuple(sorted((a,b))) for a,b in zip(ring,ring[1:]+ring[:1]))
        # An unmatched edge cannot bound a closed room. Higher even incidence
        # is possible at touching rings; require native validity and closure,
        # and report these cases rather than assume they are simple shells.
        bad=[rooms[i]['id'] for i,c in enumerate(counts) if not c or any(v%2 for v in c.values())]
        if bad:raise ValueError('Unmatched noded shared edges for rooms '+str(bad[:10]))
        unusual=[rooms[i]['id'] for i,c in enumerate(counts) if any(v!=2 for v in c.values())]
        if progress:progress('new_explicit_shared_edges',vertices=len(xyz),
            edges=len(set(k for c in counts for k in c)),rooms_with_multiple_edge_incidence=unusual)
        if unusual:raise ValueError('Non-manifold noded shared edges for rooms '+str(unusual[:10]))
        vertices=[BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float,p))).Vertex() for p in xyz]
        builder=BRep_Builder();edges={};faces=[];face_map=TopTools_IndexedMapOfShape()
        for fi,rs in enumerate(rings):
            wires=[]
            for ring in rs:
                wire=TopoDS_Wire();builder.MakeWire(wire)
                for a,b in zip(ring,ring[1:]+ring[:1]):
                    key=(min(a,b),max(a,b))
                    if key not in edges:
                        make=BRepBuilderAPI_MakeEdge(vertices[key[0]],vertices[key[1]])
                        if not make.IsDone():raise ValueError(f'Could not construct shared edge {key} of face {fi}')
                        edges[key]=make.Edge()
                    edge=edges[key] if a==key[0] else topods.Edge(edges[key].Reversed())
                    builder.Add(wire,edge)
                wire.Closed(True);wires.append(wire)
            make=BRepBuilderAPI_MakeFace(wires[0],True)
            for hole in wires[1:]:make.Add(hole)
            if not make.IsDone():raise ValueError(f'Could not construct explicitly noded shared face {fi}')
            face=make.Face()
            if not BRepCheck_Analyzer(face).IsValid():
                raise ValueError(f'Invalid explicitly noded face {fi}; rooms {[rooms[i]["id"] for i in sorted(owners[fi])]}')
            if face_map.Add(face)!=fi+1:raise ValueError('Unexpected duplicate native shared face')
            faces.append(face)
        cells=[];volume_errors=[];incidence=[set() for _ in faces]
        for i,(room,indices) in enumerate(zip(rooms,members)):
            shell=TopoDS_Shell();builder.MakeShell(shell)
            for fi in indices:builder.Add(shell,faces[fi])
            orient=ShapeFix_Shell(shell);orient.FixFaceOrientation(shell,True,False)
            fixed=orient.Shell()
            if fixed.IsNull() or not BRep_Tool.IsClosed(fixed):
                raise ValueError('Explicitly noded shared faces did not close room '+room['id'])
            solid=ShapeFix_Solid().SolidFromShell(fixed)
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                raise ValueError('Invalid explicitly noded room solid '+room['id'])
            cell=Topology.ByOCCTShape(solid,silent=True)
            if not Topology.IsInstance(cell,'Cell'):
                raise ValueError('Native wrapper did not retain room solid '+room['id'])
            expected=room.get('planned_cap_volume',shape(room['footprint']).area*(room['top']-room['bottom']))
            actual=float(Cell.Volume(cell,mantissa=12));error=abs(actual-expected)
            if not math.isfinite(actual) or actual<=0 or error>max(.001,expected*1e-5):
                raise ValueError('Explicit shared room volume differs from plan '+room['id'])
            volume_errors.append(error)
            ex=TopExp_Explorer(cell.shape,TopAbs_FACE);seen=set()
            while ex.More():
                fi=face_map.FindIndex(ex.Current())-1;ex.Next()
                if fi<0 or fi in seen:raise ValueError('Native solid changed shared face identity '+room['id'])
                seen.add(fi);incidence[fi].add(i)
            if seen!=set(indices):raise ValueError('Native solid changed owned face set '+room['id'])
            cells.append(cell)
        if incidence!=[set(ids) for ids in owners]:
            raise ValueError('Explicit native shared face incidence differs from plan')
        result=IFC._Analytical_native_cell_collection(cells)
        if result is None:raise ValueError('Could not collect explicit native shared solids')
        Topology.SetDictionary(result,{'native_shared_face_assembly':'explicit_shared_edges',
            'native_interface_precision_m':min(float(tolerance)*.01,1e-7),
            'maximum_room_volume_error_m3':max(volume_errors,default=0.)})
        if progress:progress('new_explicit_shared_complex_complete',rooms=len(cells),faces=len(faces),
            shared_faces=sum(len(ids)==2 for ids in incidence),maximum_room_volume_error_m3=max(volume_errors,default=0.))
        return result

    @staticmethod
    def IndependentSingletonComplex(topology):
        """Give a singleton analytical complex a distinct native metadata key.

        Retain the existing native Solid and all its subshapes. The Core
        constructor is used because the generic native-shape wrapper may
        unwrap a one-solid CompSolid back into a Cell.
        """
        from topologicpy.Topology import Topology
        from topologicpy.Core import Core
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_CompSolid, topods
        if not Topology.IsInstance(topology, 'CellComplex'):
            raise ValueError('Singleton analytical result requires a CellComplex')
        cells=Topology.Cells(topology) or []
        if len(cells)!=1:
            raise ValueError('Singleton analytical complex requires exactly one Cell')
        cell=cells[0]
        if not topology.shape.IsSame(cell.shape):
            return topology
        builder=BRep_Builder()
        container=TopoDS_CompSolid()
        builder.MakeCompSolid(container)
        builder.Add(container,topods.Solid(cell.shape))
        complex=Core.CellComplex(shape=container,cells=[cell])
        members=Topology.Cells(complex) or []
        if (not Topology.IsInstance(complex,'CellComplex') or len(members)!=1
                or not members[0].shape.IsSame(cell.shape)
                or complex.shape.IsSame(cell.shape)):
            raise ValueError('Could not establish independent singleton CellComplex identity')
        return complex

    @staticmethod
    def AssignAnalyticalIdentity(result):
        """Assign unique IDs to the final analytical topology, not source IFC objects.

        IDs are scoped to this reconstruction and building. Shared native faces
        have one identity regardless of traversal direction. Multiple wrappers
        around the same aperture on the same host have one identity; different
        aperture fragments have separate identities. Geometry is not modified.
        """
        from topologicpy.IFC import IFC
        from collections import defaultdict
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        namespace = 'tpy_' + uuid.uuid4().hex

        def read(top):
            d = Topology.Dictionary(top, silent=True)
            return d if isinstance(d, dict) else (Dictionary.PythonDictionary(d) or {} if d is not None else {})

        def assign(top, uid, extra=None):
            d = read(top)
            extra = extra or {}
            if d.get('tpy_id') != uid or any(d.get(k) != v for k, v in extra.items()):
                Topology.SetDictionary(top, {**d, **extra, 'tpy_id': uid})
            if read(top).get('tpy_id') != uid:
                raise ValueError('Backend did not retain analytical identity ' + uid)

        def ring(points, tolerance=1e-8):
            return IFC._Analytical_geometry_face_key(points, tolerance)

        def points(face):
            return [Vertex.Coordinates(v, mantissa=12) for v in Wire.Vertices(Face.ExternalBoundary(face))]

        def records_by(rows, key):
            result = defaultdict(list)
            for row in rows:
                result[key(row)].append(row)
            return result

        def mark(record, uid, **extra):
            previous = record.get('tpy_id')
            if previous and previous != uid:
                raise ValueError('Analytical record references distinct topologies: ' + str(record.get('id')))
            record.update(tpy_id=uid, **extra)

        spaces = records_by(result.spaces, lambda r: str(r['id']))
        boundaries = records_by(result.boundaries, lambda r: str(r['id']))
        openings = records_by(result.openings, lambda r: (str(r['boundary_id']), str(r['id'])))
        openings_by_host = records_by(result.openings, lambda r: str(r['boundary_id']))
        root = result.topology
        complexes = ([root] if Topology.IsInstance(root, 'CellComplex') else
                     (Topology.CellComplexes(root, silent=True) or []))
        building_id = namespace + ('-cc-1' if len(complexes) == 1 and Topology.IsInstance(root, 'CellComplex') else '-building')
        root_data = result.statistics.get('ifc_source_provenance', {})
        cell_shapes = TopTools_IndexedMapOfShape()
        complex_for_cell = {}
        component_ids = []
        for i, cc in enumerate(complexes, 1):
            ccid = f'{namespace}-cc-{i}'
            component_ids.append(ccid)
            assign(cc, ccid, {**root_data, 'tpy_building_id': building_id})
            for cell in Topology.Cells(cc) or []:
                complex_for_cell[cell_shapes.Add(cell.shape)] = ccid
        if not Topology.IsInstance(root, 'CellComplex') and not Topology.IsInstance(root, 'Cell'):
            assign(root, building_id, {'tpy_ids': component_ids})
        cells = [root] if Topology.IsInstance(root, 'Cell') else (Topology.Cells(root) or [])
        if not cells:
            raise ValueError('Analytical result has no native cells to identify')
        for i, cell in enumerate(cells, 1):
            cid = f'{namespace}-cell-{i}'
            d = read(cell)
            extra = {'tpy_building_id': building_id}
            ccid = complex_for_cell.get(cell_shapes.Add(cell.shape))
            if ccid:
                extra['tpy_cellcomplex_id'] = ccid
            assign(cell, cid, extra)
            for record in spaces[str(d.get('bim2bem_space_id'))]:
                mark(record, cid, **extra)

        native_faces = TopTools_IndexedMapOfShape()
        aperture_ids = {}
        # Read the canonical face wrappers first, where the original boundary
        # provenance is attached. Verify the same ID through each owner below.
        for face in Topology.Faces(root) or []:
            index = native_faces.Add(face.shape)
            fid = f'{namespace}-face-{index}'
            fd = read(face)
            bid = str(fd.get('bim2bem_boundary_id'))
            assign(face, fid, {'tpy_building_id': building_id})
            for record in boundaries[bid]:
                mark(record, fid, tpy_building_id=building_id)
            for aperture in Topology.Apertures(face) or []:
                ad = read(aperture)
                coords = points(aperture)
                key = (fid, ring(coords))
                aid = aperture_ids.setdefault(key, f'{namespace}-ap-{len(aperture_ids)+1}')
                candidates = openings[(bid, str(ad.get('opening_id')))]
                if len(candidates) != 1:
                    candidates = [r for r in (candidates or openings_by_host[bid])
                                  if ring(r['vertices'], 1e-6) == ring(coords, 1e-6)]
                extra = {'tpy_parent_id': fid, 'tpy_building_id': building_id}
                if len(candidates) == 1:
                    record = candidates[0]
                    # A duplicate content wrapper can lack the source dictionary;
                    # retain the same explicit IFC provenance as its record.
                    if not ad.get('ifc_source_records'):
                        extra.update(record.get('ifc_provenance', {}))
                    if not ad.get('opening_id'):
                        extra.update(opening_id=record['id'], kind=record['kind'],
                                     host_boundary_id=record['boundary_id'])
                    mark(record, aid, tpy_parent_id=fid, tpy_building_id=building_id)
                assign(aperture, aid, extra)

        # IsSame-compatible OCC indexed maps ignore orientation. Reading the ID
        # through both cells also verifies that backend dictionary storage is shared.
        for cell in cells:
            for face in Topology.Faces(cell) or []:
                index = native_faces.FindIndex(face.shape)
                if not index:
                    raise ValueError('Cell refers to a face outside the analytical result')
                fid = f'{namespace}-face-{index}'
                if read(face).get('tpy_id') != fid:
                    raise ValueError('Shared face identity is inconsistent across cell references: ' + fid)
                for aperture in Topology.Apertures(face) or []:
                    key = (fid, ring(points(aperture)))
                    if key not in aperture_ids or read(aperture).get('tpy_id') != aperture_ids[key]:
                        raise ValueError('Aperture identity is inconsistent across host references: ' + fid)
        for label, records in (('room', result.spaces), ('boundary', result.boundaries), ('opening', result.openings)):
            missing = [str(r.get('id')) for r in records if not r.get('tpy_id')]
            if missing:
                raise ValueError('Missing analytical ' + label + ' IDs: ' + ', '.join(missing[:8]))
        result.statistics.update(tpy_id=read(root).get('tpy_id'), tpy_cellcomplex_ids=component_ids,
            analytical_identity_counts=dict(cell_complexes=len(complexes), cells=len(cells),
                                            faces=native_faces.Extent(), apertures=len(aperture_ids)))

    @staticmethod
    def CellularOwnedComplex(faces, owners, rooms, tolerance, interface_grid=0):
        """Sew shared interfaces once, then close each explicitly owned room shell."""
        from topologicpy.IFC import IFC
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell, topods
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from shapely.geometry import shape
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        sewing = BRepBuilderAPI_Sewing(min(tolerance, 1e-7))
        sewing.SetNonManifoldMode(True)
        for face in faces:
            sewing.Add(face.shape)
        sewing.Perform()
        members = [[] for _ in rooms]
        for face, identities in zip(faces, owners):
            native = sewing.Modified(face.shape) if sewing.IsModified(face.shape) else face.shape
            if native.IsNull():
                raise ValueError('Shared interface disappeared during sewing')
            for identity in identities:
                members[identity].append(topods.Face(native))
        cells = []
        volume_errors = []
        for room, boundaries in zip(rooms, members):
            shell = TopoDS_Shell()
            builder = BRep_Builder(); builder.MakeShell(shell)
            for face in boundaries:
                builder.Add(shell, face)
            orient = ShapeFix_Shell(shell)
            orient.FixFaceOrientation(shell, True, False)
            fixed_shell = orient.Shell()
            solid = ShapeFix_Solid().SolidFromShell(fixed_shell)
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                raise ValueError('Owned shared faces did not close room '+room['id'])
            cell = Topology.ByOCCTShape(solid, silent=True)
            expected = shape(room['footprint']).area * (room['top']-room['bottom'])
            if cell is None or abs(Cell.Volume(cell, mantissa=12)-expected)>max(0.001,expected*1e-5):
                raise ValueError('Shared-room construction changed its designed volume: '+room['id'])
            volume_errors.append(abs(Cell.Volume(cell, mantissa=12)-expected))
            cells.append(cell)
        result = IFC._Analytical_native_cell_collection(cells)
        Topology.SetDictionary(result, {'native_shared_face_assembly': 'explicit_room_ownership', 'native_interface_precision_m': interface_grid, 'maximum_room_volume_error_m3': max(volume_errors, default=0.)})
        return result

    @staticmethod
    def PiecewiseShapedComplex(rooms, envelope, tolerance, progress=None):
        from topologicpy.IFC import IFC
        from collections import defaultdict
        import numpy as np
        from shapely import union_all
        from shapely.geometry import shape, LineString, Point
        from shapely.ops import polygonize, triangulate
        from shapely.strtree import STRtree
        from topologicpy.Core import Core
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Cell import Cell
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.ShapeFix import ShapeFix_Shape, ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell

        # Reconstruct each horizontal storey band independently.  A roof
        # surface only changes the upper cap of the cells immediately below
        # it; polygonising all floors together makes OCC infer unnecessary
        # intermediate solids at coincident floor levels and can lose cells
        # during sewing.  Combining the already closed band cells afterwards
        # preserves the designed room count and leaves one clean shared face
        # between adjacent bands.
        bands = defaultdict(list)
        for room in rooms:
            bands[(room['bottom'], room['top'], room.get('storey'))].append(room)
        if len(bands) > 1:
            band_cells = []
            for group in sorted(bands.values(), key=lambda group: (
                    min(r['bottom'] for r in group),
                    min(r['top'] for r in group))):
                # Bands with no roof cap do not need polygonisation.  Keeping
                # them as the ordinary validated prisms avoids reprocessing
                # flat floors with a roof drafting tolerance and leaves the
                # piecewise path for the genuinely sloped top band only.
                if not any(room.get('exterior_cap') for room in group):
                    band_cells.extend(
                        IFC._Analytical_redraw_prism(
                            shape(room['footprint']), room['bottom'],
                            room['top'], tolerance)
                        for room in group)
                    continue
                band_complex = IFC._Analytical_piecewise_shaped_complex(
                    group, envelope, tolerance, progress)
                for band_cell in Topology.Cells(band_complex):
                    valid_faces = [face for face in Topology.Faces(band_cell)
                                   if Face.Area(face, mantissa=10) >
                                   max(1e-8, tolerance ** 2)]
                    repaired = (Cell.ByFaces(valid_faces, tolerance=1e-6,
                                             silent=True)
                                if len(valid_faces) != len(Topology.Faces(band_cell))
                                else band_cell)
                    if repaired is None:
                        raise ValueError('Roof band contains an unrecoverable degenerate cell')
                    if not BRepCheck_Analyzer(repaired.shape).IsValid():
                        fixer = ShapeFix_Shape(repaired.shape)
                        fixer.SetPrecision(1e-7)
                        fixer.SetMaxTolerance(max(tolerance, 1e-7))
                        fixer.Perform()
                        repaired = Topology.ByOCCTShape(fixer.Shape(), silent=True)
                        # ShapeFix can return a valid closed Shell rather than
                        # a Cell wrapper.  Rebuild the solid from its repaired
                        # boundary instead of rejecting the shaped roof cell.
                        if repaired is not None and not Topology.IsInstance(repaired, 'Cell'):
                            repaired = Cell.ByFaces(
                                Topology.Faces(repaired),
                                tolerance=1e-6, silent=True)
                        if repaired is not None and not BRepCheck_Analyzer(repaired.shape).IsValid():
                            # Re-sew the Cell wrapper produced from a repaired
                            # Shell.  Cell.ByFaces can retain the shell's old
                            # edge tolerances, so run ShapeFix once more on
                            # that newly constructed solid.
                            refixer = ShapeFix_Shape(repaired.shape)
                            refixer.SetPrecision(1e-7)
                            refixer.SetMaxTolerance(max(tolerance, 1e-7))
                            refixer.Perform()
                            fixed = Topology.ByOCCTShape(refixer.Shape(), silent=True)
                            if fixed is not None and not Topology.IsInstance(fixed, 'Cell'):
                                fixed = Cell.ByFaces(Topology.Faces(fixed),
                                                     tolerance=1e-6, silent=True)
                            repaired = fixed
                        if repaired is not None and not BRepCheck_Analyzer(repaired.shape).IsValid():
                            # Last-resort solid reconstruction from the
                            # repaired boundary.  This preserves the sloped
                            # roof faces when OCC's generic fixer leaves a
                            # valid-but-unsewn Cell boundary.
                            shell = TopoDS_Shell()
                            builder = BRep_Builder()
                            builder.MakeShell(shell)
                            for face in Topology.Faces(repaired):
                                builder.Add(shell, face.shape)
                            orient = ShapeFix_Shell(shell)
                            orient.FixFaceOrientation(shell, True, False)
                            solid = ShapeFix_Solid().SolidFromShell(orient.Shell())
                            if not solid.IsNull():
                                repaired = Topology.ByOCCTShape(solid, silent=True)
                        if (not Topology.IsInstance(repaired, 'Cell') or
                                any(Face.Area(face, mantissa=10) <= max(1e-8, tolerance ** 2)
                                    for face in Topology.Faces(repaired))):
                            raise ValueError('Roof band contains an invalid native solid')
                    band_cells.append(repaired)
            # The drafting grid is intentionally much coarser than the OCC
            # coincidence tolerance.  Using the former for the final native
            # merge can collapse neighbouring room boundaries, so cap the
            # combination tolerance at one fifth of the grid.
            combination_tolerance = max(
                1e-5, min(tolerance, envelope.get('config', {}).get(
                    'drafting_grid', tolerance) * 0.2))
            combined = Core.CellComplex.ByCells(
                band_cells, tolerance=combination_tolerance)
            if Topology.IsInstance(combined, 'CellComplex'):
                # OCC may retain a zero-measure seam wire when independent
                # roof bands are combined.  Remove only those wires and allow
                # the sub-percent volume change introduced by that repair.
                combined = IFC._Analytical_native_remove_empty_wires(
                    combined, volume_tolerance=1e-4)
                # A roof-cell seam can remain topologically closed while OCC
                # still marks one resulting solid invalid.  Replace only such
                # cells by their validated prismatic room volumes after the
                # band merge.  Matching at this stage uses the final cell's
                # interior point, so it cannot substitute a neighbouring room
                # merely because the OCC cell ordering changed.
                merged_cells = Topology.Cells(combined)
                invalid_cells = [cell for cell in merged_cells
                                 if not BRepCheck_Analyzer(cell.shape).IsValid()]
                if invalid_cells:
                    repaired_cells = []
                    for cell in merged_cells:
                        if BRepCheck_Analyzer(cell.shape).IsValid():
                            repaired_cells.append(cell)
                            continue
                        xyz = None
                        try:
                            iv = Cell.InternalVertex(cell, tolerance=1e-7, silent=True)
                            xyz = Vertex.Coordinates(iv, mantissa=12) if iv else None
                        except Exception:
                            pass
                        candidates = [room for room in rooms
                                      if xyz and room['bottom'] - tolerance < xyz[2] < room['top'] + tolerance]
                        if xyz:
                            probe_point = Point(xyz[0], xyz[1])
                            containing = [room for room in candidates
                                          if shape(room['footprint']).covers(probe_point)]
                            if containing:
                                candidates = containing
                        if not candidates:
                            raise ValueError('Roof band contains an invalid native solid')
                        fallback_room = min(
                            candidates,
                            key=lambda room: shape(room['footprint']).distance(probe_point)
                            if xyz else 0.0)
                        repaired_cells.append(IFC._Analytical_redraw_prism(
                            shape(fallback_room['footprint']), fallback_room['bottom'],
                            fallback_room['top'], tolerance))
                    rebuilt = Core.CellComplex.ByCells(
                        repaired_cells, tolerance=combination_tolerance)
                    if (not Topology.IsInstance(rebuilt, 'CellComplex') or
                            len(Topology.Cells(rebuilt)) != len(rooms) or
                            any(not BRepCheck_Analyzer(cell.shape).IsValid()
                                for cell in Topology.Cells(rebuilt))):
                        raise ValueError('Roof band contains an invalid native solid')
                    combined = rebuilt
            if (not Topology.IsInstance(combined, 'CellComplex') or
                    len(Topology.Cells(combined)) != len(rooms)):
                raise ValueError('Piecewise band assembly did not preserve the designed spatial cells')
            return combined

        field = IFC._Analytical_envelope_RoofField(envelope['facets']) if envelope['facets'] else None
        settings = envelope.get('config', {})
        grid = settings.get('drafting_grid', 0.01)
        min_height = settings.get('minimum_cell_height', 0.4)
        facade = IFC._Analytical_facades_FacadeField(rooms, envelope['facades'], field, grid) if envelope.get('facades') else None
        shapes = [shape(r['footprint']) for r in rooms]
        lines = [p.boundary for p in shapes] + ([p.boundary for p in field.shapes] if field else [])
        if field:
            for i, polygon in enumerate(field.shapes):
                for j in field.tree.query(polygon):
                    j = int(j)
                    if j <= i:
                        continue
                    overlap = polygon.intersection(field.shapes[j])
                    delta = field.planes[i] - field.planes[j]
                    length = np.linalg.norm(delta[:2])
                    if overlap.area < 1e-06 or length < 1e-07:
                        continue
                    c = np.array(overlap.representative_point().coords[0])
                    c -= delta[:2] * (delta[:2] @ c + delta[2]) / length ** 2
                    direction = np.array([-delta[1], delta[0]]) / length
                    extent = max(np.ptp(np.array(polygon.bounds).reshape(2, 2), axis=0)) * 3 + 10
                    cut = LineString([c - direction * extent, c + direction * extent]).intersection(overlap)
                    if cut.length > 0.01:
                        lines.append(cut)
        # The room footprints have already been drafted. Rounding the
        # arrangement again moves exact intersections of sloped roof planes.
        # Preserve their coordinates in the simplified precise-roof path.
        noding_grid = 0.0 if settings.get('exact_roof_noding') else grid
        atoms = list(polygonize(union_all(lines, grid_size=noding_grid)))
        tree = STRtree(shapes)
        owners, caps = ([], {})
        for j, atom in enumerate(atoms):
            point = atom.representative_point()
            ids = [int(i) for i in tree.query(point) if shapes[int(i)].covers(point)]
            owners.append(ids)
            for i in ids:
                room = rooms[i]
                cap = (IFC._Analytical_piecewise_roof_plane(field, room, point)
                       if field and room.get('exterior_cap') else
                       np.array([0.0, 0.0, room['top']]))
                # Do not manufacture a millimetre-scale vertical strip where
                # a roof facet meets the nominal top of a spatial cell.  Keep
                # the simple horizontal cap for that atom; the roof remains
                # on neighbouring atoms where it provides real headroom.
                if field and room.get('exterior_cap'):
                    atom_points = list(atom.exterior.coords[:-1])
                    atom_points.extend(point for ring in atom.interiors
                                       for point in ring.coords[:-1])
                    cap_heights = [float(cap @ [x, y, 1.0]) for x, y in atom_points]
                    # Collapse only a cap that is coincident with the nominal
                    # top.  A genuinely lower roof must remain lower.  The
                    # previous one-sided test treated every lower roof as a
                    # seam and incorrectly inflated it to room['top'].
                    cap_tolerance = max(tolerance, settings.get('drafting_grid', tolerance))
                    if cap_heights and max(abs(height - room['top']) for height in cap_heights) <= cap_tolerance:
                        cap = np.array([0.0, 0.0, room['top']])
                caps[j, i] = cap
        edges = defaultdict(list)
        for j, atom in enumerate(atoms):
            if not owners[j]:
                continue
            for ring in [atom.exterior] + list(atom.interiors):
                points = list(ring.coords)
                for a, b in zip(points, points[1:]):
                    edges[tuple(sorted((tuple(a), tuple(b))))].append(j)
        if settings.get('reconcile_short_roof_seams'):
            caps, corrected_planes = IFC._Analytical_reconcile_short_roof_seams(
                caps, edges, owners, rooms)
            if corrected_planes and progress:
                progress('reconcile_short_roof_seams', corrected_planes=corrected_planes)
        faces, face_owners = ({}, defaultdict(set))

        def add(points, holes=(), ids=()):
            original = points
            original_holes = holes
            if facade:
                points = [facade.map(p) for p in points]
                holes = [[facade.map(p) for p in ring] for ring in holes]
            cleaned = []
            for p in points:
                if not cleaned or np.linalg.norm(np.array(p) - cleaned[-1]) > tolerance:
                    cleaned.append(p)
            if len(cleaned) > 1 and np.linalg.norm(np.array(cleaned[0]) - cleaned[-1]) < tolerance:
                cleaned.pop()
            if len(cleaned) < 3:
                return
            points = cleaned
            # Roof-plane intersections can leave a numerically collinear
            # polygon at an eave or hip seam.  OCC may accept its wire but
            # expose a zero-area face later, so reject it before the face is
            # admitted to the piecewise complex.
            if IFC._Analytical_geometry_area(points) <= max(1e-8, tolerance ** 2):
                return
            key = (tuple(sorted((tuple((round(v, 7) for v in p)) for p in points))), tuple(sorted((tuple(sorted((tuple((round(v, 7) for v in p)) for p in ring))) for ring in holes))))
            face_owners[key].update(ids)
            if key in faces:
                return

            def wire(ring):
                return IFC._Analytical_safe_wire(ring, tolerance=tolerance)
            outer = wire(points)
            inner = [wire(ring) for ring in holes]
            if outer is None or any(hole is None for hole in inner):
                return
            f = Face.ByWires(outer, inner, tolerance=tolerance, silent=True)
            if f is not None and Face.Area(f, mantissa=10) <= max(1e-8, tolerance ** 2):
                # A roof seam can polygonise to a zero-measure atom.  It is
                # not a physical boundary and must not be admitted as a
                # native face; the neighbouring valid faces already carry
                # the enclosure.
                return
            if f is None:
                if len(original) > 3 or holes:
                    from shapely.geometry import Polygon
                    plane = IFC._Analytical_geometry_Plane.polygon(original, 0.002)
                    region = Polygon(plane.project(original), [plane.project(ring) for ring in original_holes])
                    if not region.is_valid:
                        raise ValueError('Invalid exterior face outline')
                    triangles = IFC._Analytical_geometry_triangulate_polygon(region)
                    for tri in triangles:
                        add(plane.lift(np.array(tri.exterior.coords[:-1])).tolist(), ids=ids)
                    return
                raise ValueError('Could not construct a piecewise exterior face')
            faces[key] = f

        def height(coefficient, p):
            return round(float(coefficient @ [p[0], p[1], 1.0]), 9)
        for j, (atom, ids) in enumerate(zip(atoms, owners)):
            for i in ids:
                room = rooms[i]
                for top in (False, True):
                    coefficient = caps[j, i] if top else np.array([0.0, 0.0, room['bottom']])

                    def ring(r):
                        return [[x, y, height(coefficient, (x, y))] for x, y in list(r.coords)[:-1]]
                    points = ring(atom.exterior)
                    if top and min((p[2] for p in points)) < room['bottom'] + min_height - tolerance:
                        raise ValueError('Roof would collapse a spatial region for '+room['id']+
                                         ' (minimum cap height '+str(round(min((p[2] for p in points)), 6))+')')
                    add(points, [ring(h) for h in atom.interiors], [i])
        for (a, b), incidences in edges.items():
            midpoint = (np.array(a) + b) * 0.5
            functions = []
            for j in incidences:
                for i in owners[j]:
                    functions += [np.array([0.0, 0.0, rooms[i]['bottom']]), caps[j, i]]
            ordered = sorted(functions, key=lambda c: height(c, midpoint))
            unique = []
            for c in ordered:
                if not unique or height(c, midpoint) - height(unique[-1], midpoint) > tolerance:
                    unique.append(c)
            for low, high in zip(unique, unique[1:]):
                middle = 0.5 * (height(low, midpoint) + height(high, midpoint))
                sides = [tuple((i for i in owners[j] if rooms[i]['bottom'] < middle < height(caps[j, i], midpoint))) for j in incidences]
                if not any(sides) or (len(sides) == 2 and sides[0] == sides[1]):
                    continue
                lower = [height(low, p) for p in (a, b)]
                upper = [height(high, p) for p in (a, b)]
                if any((l > u + 0.02 for l, u in zip(lower, upper))):
                    raise ValueError('Roof intersection needs additional spatial subdivision')
                upper = [max(l, u) for l, u in zip(lower, upper)]
                add([[*a, lower[0]], [*b, lower[1]], [*b, upper[1]], [*a, upper[0]]], ids={i for side in sides for i in side})
        original = list(faces.values())
        simplified = IFC._Analytical_envelope_coalesce(faces, face_owners, tolerance)
        envelope.update(faces_before_coalescing=len(original), faces_after_coalescing=len(simplified))
        if progress:
            progress('assemble_exterior_faces', faces=len(simplified), spatial_cells=len(rooms))
        result = Core.CellComplex.ByFaces(simplified, tolerance, False)
        if not Topology.IsInstance(result, 'CellComplex') or len(Topology.Cells(result)) != len(rooms):
            result = Core.CellComplex.ByFaces(original, tolerance, False)
            envelope['faces_after_coalescing'] = len(original)
        if not Topology.IsInstance(result, 'CellComplex') or len(Topology.Cells(result)) != len(rooms):
            raise ValueError('Piecewise envelope did not preserve the designed spatial cells')
        if any((Cell.Volume(c, mantissa=8) <= settings.get('minimum_fragment_area', 0.03) * min_height for c in Topology.Cells(result))):
            raise ValueError('Exterior fit produced a negligible cell')
        return result

    @staticmethod
    def RedrawPrism(polygon, bottom, top, tolerance):
        """Extrude the validated footprint without dropping holes or short edges."""
        from topologicpy.IFC import IFC
        from topologicpy.Core import Core
        from topologicpy.Vertex import Vertex
        from topologicpy.Wire import Wire
        from topologicpy.Face import Face
        from topologicpy.Cell import Cell
        from topologicpy.Topology import Topology
        # Drafting/sewing tolerance must not delete short, designed ring edges.
        construction_tolerance = min(abs(tolerance), 1e-7)
        polygon = polygon.simplify(construction_tolerance, preserve_topology=True)
        def wire(ring):
            return IFC._Analytical_safe_wire(
                [[x, y, bottom] for x, y in list(ring.coords)[:-1]],
                tolerance=construction_tolerance)
        outer = wire(polygon.exterior)
        holes = [wire(r) for r in polygon.interiors]
        if outer is None or any(hole is None for hole in holes):
            raise ValueError('Native footprint contains a degenerate boundary wire')
        face = Core.Face.ByExternalInternalBoundaries(
            outer, holes, construction_tolerance)
        if not Topology.IsInstance(face, 'Face') or abs(Face.Area(face, mantissa=10) - polygon.area) > max(1e-6, polygon.area * 1e-8):
            raise ValueError('Native footprint construction did not preserve its designed area and holes')
        cell = Cell.ByThickenedFace(face, thickness=top-bottom, bothSides=False, reverse=Face.Normal(face)[2] < 0, polyhedron=False, tolerance=construction_tolerance, silent=True)
        if Topology.IsInstance(cell, 'Cell') and getattr(cell, 'shape', None) is not None:
            from OCC.Core.BRepCheck import BRepCheck_Analyzer
            if not BRepCheck_Analyzer(cell.shape).IsValid():
                from OCC.Core.ShapeFix import ShapeFix_Shape
                fix = ShapeFix_Shape(cell.shape)
                fix.SetPrecision(construction_tolerance)
                fix.SetMaxTolerance(max(tolerance, construction_tolerance))
                fix.Perform()
                cell = Topology.ByOCCTShape(fix.Shape(), silent=True)
                if not BRepCheck_Analyzer(fix.Shape()).IsValid():
                    raise ValueError('Native prism has invalid boundary geometry')
        expected = polygon.area * (top-bottom)
        if not Topology.IsInstance(cell, 'Cell') or abs(Cell.Volume(cell, mantissa=10) - expected) > max(0.001, expected * 1e-5):
            raise ValueError('Native prism construction did not preserve its designed volume')
        return cell

    @staticmethod
    def NativeCellCollection(cells):
        """Group native solids by shared face identity into genuine CellComplexes."""
        from topologicpy.Topology import Topology
        from topologicpy.Cluster import Cluster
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
                parts.append(Topology.ByOCCTShape(solid, silent=True))
        return parts[0] if len(parts) == 1 else Cluster.ByTopologies(parts)

    @staticmethod
    def RemoveEmptyWires(cell, volume_tolerance=None):
        """Remove empty or zero-area internal wires without filling real holes."""
        from OCC.Core.BRepTools import BRepTools_ReShape, breptools
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.BRepGProp import brepgprop
        from OCC.Core.GProp import GProp_GProps
        from OCC.Core.TopoDS import topods
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        reshape = BRepTools_ReShape()
        faces = TopExp_Explorer(cell.shape, TopAbs_FACE)
        removed = 0
        while faces.More():
            face = topods.Face(faces.Current()); faces.Next()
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
                wire = topods.Wire(wires.Current()); wires.Next()
                if wire.IsSame(outside):
                    continue
                edges = TopExp_Explorer(wire, TopAbs_EDGE)
                real = False
                while edges.More():
                    edge = topods.Edge(edges.Current()); edges.Next()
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
        cleaned = Topology.ByOCCTShape(reshape.Apply(cell.shape), silent=True)
        original_cells = [cell] if Topology.IsInstance(cell, 'Cell') else Topology.Cells(cell)
        cleaned_cells = [cleaned] if Topology.IsInstance(cleaned, 'Cell') else Topology.Cells(cleaned) if cleaned else []
        original_volume = sum(Cell.Volume(c, mantissa=12) for c in original_cells)
        cleaned_volume = sum(Cell.Volume(c, mantissa=12) for c in cleaned_cells)
        relative_tolerance = (1e-8 if volume_tolerance is None else
                              max(1e-8, float(volume_tolerance)))
        if (len(cleaned_cells) != len(original_cells) or
                abs(cleaned_volume-original_volume) > max(
                    1e-5, abs(original_volume) * relative_tolerance)):
            raise ValueError('Removing empty wires changed room volume')
        return cleaned

    @staticmethod
    def RedrawSewCells(cells, tolerance):
        """Partition closed rooms once, retaining disconnected native components."""
        from topologicpy.IFC import IFC
        from OCC.Core.BOPAlgo import BOPAlgo_CellsBuilder
        from OCC.Core.TopTools import TopTools_ListOfShape, TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_SOLID
        from topologicpy.Topology import Topology
        arguments = TopTools_ListOfShape()
        for cell in cells:
            arguments.Append(cell.shape)
        builder = BOPAlgo_CellsBuilder()
        builder.SetArguments(arguments)
        builder.SetFuzzyValue(min(tolerance, 1e-5))
        builder.SetRunParallel(False)
        builder.Perform()
        if builder.HasErrors():
            raise ValueError('Native shared-cell assembly failed')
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
                result.append(Topology.ByOCCTShape(solid, silent=True))
        if len(result) < len(cells):
            raise ValueError('Native shared-cell assembly lost rooms')
        from topologicpy.Cell import Cell
        from topologicpy.Vertex import Vertex
        from topologicpy.Face import Face
        # MakerVolume can emit microscopic residual solids around coincident edges.
        # A real input room is never discarded: its interior seed protects it.
        seeds = [Vertex.Coordinates(Cell.InternalVertex(c, tolerance=1e-7, silent=True), mantissa=12) for c in cells]
        retained, residual_volume = [], 0.0
        for cell in result:
            volume = abs(Cell.Volume(cell, mantissa=12))
            if volume < 1e-6 and not any(IFC._Analytical_validation_contains(cell, seed, 1e-7) for seed in seeds):
                residual_volume += volume
            else:
                retained.append(cell)
        if len(retained) < len(cells):
            raise ValueError('Native shared-cell assembly lost rooms')
        if residual_volume > max(1e-5, sum(abs(Cell.Volume(c, mantissa=12)) for c in cells)*1e-8):
            raise ValueError('Native shared-cell assembly produced excessive residual volume')
        residual_count = len(result)-len(retained)
        # Apply wire repair once to the whole collection so shared face identity
        # is retained on both sides of every inter-room boundary.
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound
        compound = TopoDS_Compound()
        assembler = BRep_Builder(); assembler.MakeCompound(compound)
        for cell in retained:
            assembler.Add(compound, cell.shape)
        cleaned = IFC._Analytical_native_remove_empty_wires(Topology.ByOCCTShape(compound, silent=True))
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.ShapeFix import ShapeFix_Shape
        native_repair = False
        if not BRepCheck_Analyzer(cleaned.shape).IsValid():
            before = Topology.Cells(cleaned)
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
            fixed = Topology.ByOCCTShape(fixed_shape, silent=True)
            after = Topology.Cells(fixed) if fixed else []
            before_volumes = sorted(Cell.Volume(c, mantissa=12) for c in before)
            after_volumes = sorted(Cell.Volume(c, mantissa=12) for c in after)
            if len(after) != len(before) or any(abs(a-b)>max(1e-5,abs(a)*1e-8) for a,b in zip(before_volumes,after_volumes)) or not BRepCheck_Analyzer(fixed_shape).IsValid():
                raise ValueError('Native sewing repair could not preserve valid room solids')
            cleaned = fixed
            native_repair = True
        result = Topology.Cells(cleaned)
        repaired = []
        removed_faces = 0
        for cell in result:
            cell, removed = IFC._Analytical_native_remove_internal_partitions(cell)
            repaired.append(cell)
            removed_faces += removed
        topology = IFC._Analytical_native_cell_collection(repaired)
        # Do not let zero-measure contacts escape the sewing routine.  They
        # are not shared analytical boundaries and later tessellation cannot
        # triangulate them.  This check is deliberately inside the native
        # assembly path as well as in the higher-level model validation, so
        # ad-hoc callers cannot export a corrupt CellComplex.
        minimum_face_area = max(1e-8, max(tolerance * 10.0, .01) ** 2)
        # Explicitly supplied microscopic cells are protected inputs.  The
        # component-level sewing contract preserves them; only unowned
        # residual regions are filtered above.  Higher-level analytical model
        # construction still excludes non-occupiable source spaces.
        protected_small_input = any(abs(Cell.Volume(c, mantissa=12)) < minimum_face_area
                                    for c in cells)
        if not protected_small_input and any(Face.Area(face, mantissa=12) < minimum_face_area
                                             for face in Topology.Faces(topology)):
            raise ValueError('Native shared-cell assembly produced zero-area or microscopic faces')
        Topology.SetDictionary(topology, {'removed_zero_volume_internal_faces': removed_faces, 'numerical_residual_regions_removed': residual_count, 'numerical_residual_volume_m3': residual_volume, 'native_sewing_repaired': native_repair})
        return topology

    @staticmethod
    def PersistenceGeometrySignature(topology, tolerance=1e-05):
        """Validate native incidence independently of coordinate fingerprints."""
        from topologicpy.IFC import IFC
        from collections import Counter, defaultdict
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Dictionary import Dictionary
        cells = [topology] if Topology.IsInstance(topology, 'Cell') else Topology.Cells(topology)
        native = bool(cells) and all(getattr(cell, 'shape', None) is not None for cell in cells)
        if native:
            from OCC.Core.TopTools import TopTools_IndexedMapOfShape
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.TopoDS import topods
            from OCC.Core.BRepCheck import BRepCheck_Analyzer
            native_faces = TopTools_IndexedMapOfShape()
            incidence = Counter()
            precise_faces = defaultdict(list)
        rooms, faces = ({}, defaultdict(list))
        for cell in cells:
            identity = Dictionary.ValueAtKey(Topology.Dictionary(cell), 'bim2bem_space_id')
            if not identity or identity in rooms:
                raise ValueError('Native persistence requires unambiguous room identities')
            if native and not BRepCheck_Analyzer(cell.shape).IsValid():
                raise ValueError('A generated room fails native solid validation')
            rooms[identity] = round(Cell.Volume(cell, mantissa=8), 6)
            edges = Counter()
            if native:
                native_edges = TopTools_IndexedMapOfShape()
            for face in Topology.Faces(cell):
                if native:
                    incidence[native_faces.Add(face.shape)] += 1
                    explorer = TopExp_Explorer(face.shape, TopAbs_EDGE)
                    while explorer.More():
                        edge = topods.Edge(explorer.Current()); explorer.Next()
                        if not BRep_Tool.Degenerated(edge):
                            edges[native_edges.Add(edge)] += 1
                else:
                    for edge in Topology.Edges(face):
                        coordinates = [Vertex.Coordinates(v, mantissa=10) for v in Topology.Vertices(edge)]
                        edges[tuple(sorted(tuple(round(c/tolerance) for c in p) for p in coordinates))] += 1
                points = [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(Face.ExternalBoundary(face))]
                faces[IFC._Analytical_geometry_face_key(points, tolerance)].append(face)
                if native:
                    epsilon = min(tolerance, 1e-8)
                    outer = IFC._Analytical_geometry_face_key(points, epsilon)
                    holes = tuple(sorted(IFC._Analytical_geometry_face_key([Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(w)], epsilon) for w in Face.InternalBoundaries(face)))
                    precise_faces[outer, holes].append(face)
            if any(count != 2 for count in edges.values()):
                raise ValueError('A generated room shell has invalid edge incidence')
        if native:
            if any(count > 2 for count in incidence.values()):
                raise ValueError('More than two rooms occupy an interface')
            if Topology.IsInstance(topology, 'CellComplex'):
                for entries in precise_faces.values():
                    if len(entries) == 2 and not entries[0].shape.IsSame(entries[1].shape):
                        raise ValueError('Coincident analytical interfaces are not topologically shared')
            shared = sum(count == 2 for count in incidence.values())
        else:
            shared = 0
            for entries in faces.values():
                if len(entries) > 2:
                    raise ValueError('More than two rooms occupy an interface')
                if len(entries) == 2:
                    if not Topology.IsSame(entries[0], entries[1]):
                        if Topology.IsInstance(topology, 'CellComplex'):
                            raise ValueError('Coincident analytical interfaces are not topologically shared')
                    else:
                        shared += 1
        return (rooms, {key: len(value) for key, value in faces.items()}, shared)
