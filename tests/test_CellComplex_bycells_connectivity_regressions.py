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
Regression tests for the connectivity contract of CellComplex.ByCells.

A multi-cell CellComplex must be a single group of Cells connected through
shared Faces. Input that falls apart into separate groups (two separate pairs,
a pair plus a lone Cell, or Cells touching only along an Edge or at a Vertex)
is rejected with None, consistently, instead of producing a CellComplex whose
ExternalBoundary silently covers only one of the groups.
"""

import pytest

from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _box(x, y=0, z=0):
    return Cell.Prism(origin=Vertex.ByCoordinates(x + 0.5, y + 0.5, z + 0.5))


def _by_cells(cells):
    return CellComplex.ByCells(cells, silent=True)


@pytest.mark.parametrize(
    "positions, expected_cells, expected_volume",
    [
        ([(0, 0, 0), (1, 0, 0)], 2, 2.0),
        ([(0, 0, 0), (1, 0, 0), (2, 0, 0)], 3, 3.0),
        ([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], 4, 4.0),
        ([(0, 0, 0), (1, 0, 0), (1, 1, 0)], 3, 3.0),
        (
            [(x, y, z) for x in range(2) for y in range(2) for z in range(2)],
            8,
            8.0,
        ),
    ],
    ids=["pair", "row_of_three", "grid_2x2", "l_shape", "grid_2x2x2"],
)
def test_face_connected_cells_still_build_a_cellcomplex(positions, expected_cells, expected_volume):
    cc = _by_cells([_box(*p) for p in positions])

    assert Topology.IsInstance(cc, "CellComplex")
    assert len(Topology.Cells(cc)) == expected_cells
    assert CellComplex.Volume(cc) == pytest.approx(expected_volume, abs=1e-6)

    boundary = CellComplex.ExternalBoundary(cc, silent=True)
    assert Topology.IsInstance(boundary, "Shell")


def test_single_cell_is_still_accepted():
    cc = _by_cells([_box(0)])

    assert Topology.IsInstance(cc, "CellComplex")
    assert len(Topology.Cells(cc)) == 1


@pytest.mark.parametrize(
    "positions",
    [
        [(0, 0, 0), (1, 0, 0), (5, 0, 0), (6, 0, 0)],
        [(0, 0, 0), (1, 0, 0), (0, 5, 0), (1, 5, 0), (0, 0, 5), (1, 0, 5)],
        [(0, 0, 0), (1, 0, 0), (2, 0, 0), (5, 0, 0), (6, 0, 0)],
    ],
    ids=["two_separate_pairs", "three_separate_pairs", "triple_and_pair"],
)
def test_separate_face_connected_groups_are_rejected(positions):
    assert _by_cells([_box(*p) for p in positions]) is None


def test_two_separate_pairs_are_handled_like_a_pair_plus_a_lone_cell():
    pair_plus_lone = _by_cells([_box(0), _box(1), _box(5)])
    two_pairs = _by_cells([_box(0), _box(1), _box(5), _box(6)])

    assert pair_plus_lone is None
    assert two_pairs is None


@pytest.mark.parametrize(
    "positions",
    [
        [(0, 0, 0), (1, 1, 0)],
        [(0, 0, 0), (1, 1, 1)],
        [(0, 0, 0), (1, 0, 0), (2, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (2, 1, 1)],
        [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (2, 1, 1), (3, 1, 1)],
    ],
    ids=[
        "edge_touch",
        "vertex_touch",
        "pair_plus_edge_touch",
        "pair_plus_vertex_touch",
        "two_pairs_joined_by_edge",
        "two_pairs_joined_by_vertex",
    ],
)
def test_cells_touching_only_along_an_edge_or_vertex_are_rejected(positions):
    assert _by_cells([_box(*p) for p in positions]) is None


def test_by_cells_cluster_follows_the_same_contract():
    from topologicpy.Cluster import Cluster

    connected = Cluster.ByTopologies([_box(0), _box(1), _box(2)])
    disconnected = Cluster.ByTopologies([_box(0), _box(1), _box(5), _box(6)])

    assert Topology.IsInstance(CellComplex.ByCellsCluster(connected, silent=True), "CellComplex")
    assert CellComplex.ByCellsCluster(disconnected, silent=True) is None


def test_external_boundary_of_connected_complex_covers_every_cell():
    cells = [_box(0), _box(1), _box(0, 1), _box(1, 1)]
    cc = _by_cells(cells)
    boundary = CellComplex.ExternalBoundary(cc, silent=True)

    assert Topology.IsInstance(boundary, "Shell")
    xs = [Vertex.X(v) for v in Topology.Vertices(boundary)]
    ys = [Vertex.Y(v) for v in Topology.Vertices(boundary)]
    assert min(xs) == pytest.approx(0.0, abs=1e-6)
    assert max(xs) == pytest.approx(2.0, abs=1e-6)
    assert min(ys) == pytest.approx(0.0, abs=1e-6)
    assert max(ys) == pytest.approx(2.0, abs=1e-6)
