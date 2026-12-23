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

from .cluster import Cluster
from .topology import _shape_from_brep_text


class NativeShape:
    """Native shape hierarchy, for archives that must keep exact native identity.

    Shared code treats the shapes as opaque handles that offer ``IsSame`` and
    ``hash``. A kernel without such handles omits this namespace, and archives
    then use portable geometric locators.
    """

    @staticmethod
    def ByBREPString(text):
        """Read BREP text exactly, without promotion or sewing."""
        return _shape_from_brep_text(text)

    @staticmethod
    def Children(shape):
        """Return the direct children of a shape in stored order."""
        from OCC.Core.TopoDS import TopoDS_Iterator
        iterator = TopoDS_Iterator(shape)
        children = []
        while iterator.More():
            children.append(iterator.Value())
            iterator.Next()
        return children

    @staticmethod
    def IdentityHash(topology):
        """Return a hash that agrees with ``IsSame``, or None."""
        # Not topology.shape: a lightweight Cluster builds its compound on request.
        shape = topology.GetOcctShape()
        return None if shape is None else hash(shape)

    @staticmethod
    def ClusterByHierarchy(shape):
        """Wrap a shape, keeping every compound as a Cluster of its direct children."""
        from OCC.Core.TopAbs import TopAbs_COMPOUND
        from topologicpy.Topology import Topology
        if shape.ShapeType() != TopAbs_COMPOUND:
            return Topology.ByOCCTShape(shape, silent=True)
        children = [NativeShape.ClusterByHierarchy(child) for child in NativeShape.Children(shape)]
        cluster = Cluster.ByTopologies(children, False)
        cluster.shape = shape
        return cluster

    @staticmethod
    def RestoreLegacySingletonComplexes(shape, record):
        """Restore unambiguous legacy Cell/CellComplex aliases in a Cluster.

        Called only for a checksum-verified native PythonOCC archive. Keep the
        exact existing solid occurrences; add only the missing containers.
        The returned indices identify the old paths that need one extra level.
        """
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Iterator, TopoDS_Compound, TopoDS_CompSolid
        from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_SOLID
        from .occ_utils import is_valid_occ_solid

        if shape.ShapeType() != TopAbs_COMPOUND:
            return shape, frozenset()
        # The legacy exporter wrote both dictionary records against one native
        # solid. Require matching paths, checksums and metadata before migration.
        aliases = {}
        for entry in record.get('subtopologies', []):
            if not isinstance(entry, dict):
                continue
            locator = entry.get('locator') or {}
            if not isinstance(locator, dict):
                continue
            path = locator.get('nativePath')
            kind = locator.get('type')
            if (kind in ('cell', 'cellcomplex') and isinstance(path, list)
                    and len(path) == 1 and type(path[0]) is int and path[0] >= 0):
                aliases.setdefault(path[0], {}).setdefault(kind, []).append(entry)
        iterator = TopoDS_Iterator(shape, False, False)
        children = []
        while iterator.More():
            children.append(iterator.Value())
            iterator.Next()
        indices = set()
        for index, pair in aliases.items():
            if index >= len(children) or children[index].ShapeType() != TopAbs_SOLID:
                continue
            cells, complexes = pair.get('cell', []), pair.get('cellcomplex', [])
            if len(cells) != 1 or len(complexes) != 1:
                continue
            cell, complex_ = cells[0], complexes[0]
            checksum = cell['locator'].get('brepSha256')
            if (not isinstance(checksum, str) or len(checksum) != 64
                    or checksum != complex_['locator'].get('brepSha256')
                    or cell.get('dictionary') != complex_.get('dictionary')
                    or not is_valid_occ_solid(children[index])):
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
