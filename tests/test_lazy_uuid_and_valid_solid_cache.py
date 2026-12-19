# Copyright (C) 2026
# Wassim Jabi
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3.0 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.

"""
Regression tests for wrapper identifiers made on first read, and for the cache
of solids already found valid.

A wrapper's _uuid is created the first time it is read, not on construction.
Identity must behave as before: distinct wrappers differ, a copy or a pickled
copy shares its original's identifier, and a given identifier is kept.
is_valid_occ_solid remembers valid solids only, matched by IsEqual, in a
bounded cache; its answers must not change.
"""

import copy
import pickle

import pytest

from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.pythonocc_backend import occ_utils
from topologicpy.pythonocc_backend.edge import Edge as BackendEdge


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

def test_identifier_is_made_on_first_read_and_then_stable():
    v = Vertex.ByCoordinates(0, 0, 0)
    assert v.__dict__.get("_uuid_value") is None
    first = v._uuid
    assert isinstance(first, str) and len(first) == 36
    assert v._uuid == first


def test_distinct_wrappers_have_distinct_identifiers():
    a, b = Vertex.ByCoordinates(0, 0, 0), Vertex.ByCoordinates(0, 0, 0)
    assert a._uuid != b._uuid
    assert len({a, b, a}) == 2


@pytest.mark.parametrize("read_first", [True, False])
def test_copies_share_the_identifier(read_first):
    cell = Cell.Prism()
    if read_first:
        cell._uuid
    shallow, deep = copy.copy(cell), copy.deepcopy(cell)
    assert shallow._uuid == cell._uuid
    assert deep._uuid == cell._uuid


def test_pickled_copy_shares_the_identifier():
    v = Vertex.ByCoordinates(1, 2, 3)
    assert pickle.loads(pickle.dumps(v))._uuid == v._uuid


def test_given_and_assigned_identifiers_are_kept():
    edge = BackendEdge(shape=None, _uuid="given")
    assert edge._uuid == "given"
    edge._uuid = "assigned"
    assert edge._uuid == "assigned"


def test_shapeless_clusters_compare_by_identifier():
    a = Cluster.ByTopologies([Cell.Prism()])
    b = Cluster.ByTopologies([Cell.Prism()])
    assert Topology.IsSame(a, a)
    assert not Topology.IsSame(a, b)
    assert Topology.IsSame(a, copy.copy(a))


# ---------------------------------------------------------------------------
# Valid solid cache
# ---------------------------------------------------------------------------

def _solid(cell):
    from topologicpy.pythonocc_backend.topology import _shape_from_topology
    return _shape_from_topology(cell)


@pytest.fixture(autouse=True)
def fresh_cache():
    occ_utils.clear_valid_solid_cache()
    yield
    occ_utils.clear_valid_solid_cache()


def test_valid_solid_is_remembered_and_still_valid():
    shape = _solid(Cell.Prism())
    assert occ_utils.is_valid_occ_solid(shape)
    assert len(occ_utils._VALID_SOLIDS) == 1
    assert occ_utils.is_valid_occ_solid(shape)
    assert len(occ_utils._VALID_SOLIDS) == 1


def test_invalid_shapes_are_not_remembered():
    from OCC.Core.TopoDS import TopoDS_Solid
    from topologicpy.Face import Face
    from topologicpy.pythonocc_backend.topology import _shape_from_topology
    empty = TopoDS_Solid()
    assert not occ_utils.is_valid_occ_solid(empty)
    assert not occ_utils.is_valid_occ_solid(_shape_from_topology(Face.Rectangle()))
    assert not occ_utils.is_valid_occ_solid(None)
    assert len(occ_utils._VALID_SOLIDS) == 0


def test_a_moved_or_reversed_solid_is_checked_on_its_own():
    shape = _solid(Cell.Prism())
    reversed_shape = shape.Reversed()
    occ_utils.clear_valid_solid_cache()
    fresh = occ_utils.is_valid_occ_solid(reversed_shape)  # answer without the cache
    occ_utils.clear_valid_solid_cache()
    assert occ_utils.is_valid_occ_solid(shape)
    # Same TShape, other orientation: not taken from the cache, same answer.
    assert not occ_utils._known_valid_solid(reversed_shape)[1]
    assert occ_utils.is_valid_occ_solid(reversed_shape) == fresh
    moved = _solid(Topology.Translate(Cell.Prism(), 3, 0, 0))
    assert occ_utils.is_valid_occ_solid(moved)


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(occ_utils, "_VALID_SOLIDS_MAX", 3)
    shapes = [_solid(Topology.Translate(Cell.Prism(), i, 0, 0)) for i in range(5)]
    for shape in shapes:
        assert occ_utils.is_valid_occ_solid(shape)
    assert len(occ_utils._VALID_SOLIDS) == 3
    assert not occ_utils._known_valid_solid(shapes[0])[1]  # oldest dropped
    assert occ_utils._known_valid_solid(shapes[-1])[1]


def test_cells_read_again_give_the_same_cells():
    cc = CellComplex.Prism(uSides=3, vSides=3, wSides=1)
    first = Topology.Cells(cc)
    again = Topology.Cells(cc)
    assert len(first) == len(again) == 9
    assert all(Topology.IsInstance(c, "Cell") for c in again)
    assert [round(Cell.Volume(c), 9) for c in first] == [round(Cell.Volume(c), 9) for c in again]
    assert all(Topology.IsSame(a, b) for a, b in zip(first, again))
