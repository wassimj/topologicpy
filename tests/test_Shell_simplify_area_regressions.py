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
Regression tests for Shell.Simplify area preservation.

Douglas-Peucker simplification may only remove vertices that lie within the
tolerance of the simplified polyline, so the covered area of the Shell must be
unchanged. Expected areas are exact rectangle areas computed by hand.
"""

import pytest

from topologicpy.Cluster import Cluster
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _area(shell):
    return sum(Face.Area(f) for f in Topology.Faces(shell))


def _coords(shell):
    return sorted(tuple(Vertex.Coordinates(v, mantissa=6)) for v in Topology.Vertices(shell))


@pytest.mark.parametrize("simplify_boundary", [True, False])
@pytest.mark.parametrize(
    "u_sides, v_sides, width, length",
    [(2, 1, 4.0, 2.0), (2, 2, 4.0, 3.0), (3, 3, 3.0, 3.0)],
)
def test_simplify_grid_shell_keeps_every_face_and_area(u_sides, v_sides, width, length, simplify_boundary):
    shell = Shell.Rectangle(width=width, length=length, uSides=u_sides, vSides=v_sides)
    result = Shell.Simplify(shell, simplifyBoundary=simplify_boundary, silent=True)

    assert Topology.IsInstance(result, "Shell")
    assert len(Topology.Faces(result)) == u_sides * v_sides
    assert _area(result) == pytest.approx(width * length, abs=1e-6)
    for face in Topology.Faces(result):
        assert Face.Area(face) == pytest.approx(width * length / (u_sides * v_sides), abs=1e-6)
    # A grid has no removable vertices, so the vertex set is unchanged.
    assert _coords(result) == _coords(shell)


@pytest.mark.parametrize("direction", [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1], [0, -1, 2]])
@pytest.mark.parametrize("origin", [[0, 0, 0], [5, -3, 2]])
def test_simplify_tilted_and_translated_grid_keeps_area(direction, origin):
    shell = Shell.Rectangle(origin=Vertex.ByCoordinates(*origin), width=4, length=3, uSides=2, vSides=2, direction=direction)
    result = Shell.Simplify(shell, silent=True)

    assert Topology.IsInstance(result, "Shell")
    assert len(Topology.Faces(result)) == 4
    assert _area(result) == pytest.approx(12.0, abs=1e-6)


@pytest.mark.parametrize("simplify_boundary", [True, False])
def test_simplify_removes_collinear_vertex_on_shared_edge_without_losing_area(simplify_boundary):
    v = Vertex.ByCoordinates
    f1 = Face.ByVertices([v(0, 0, 0), v(2, 0, 0), v(2, 1, 0), v(2, 2, 0), v(0, 2, 0)])
    f2 = Face.ByVertices([v(2, 0, 0), v(4, 0, 0), v(4, 2, 0), v(2, 2, 0), v(2, 1, 0)])
    shell = Shell.ByFaces([f1, f2])
    result = Shell.Simplify(shell, simplifyBoundary=simplify_boundary, silent=True)

    assert Topology.IsInstance(result, "Shell")
    assert len(Topology.Faces(result)) == 2
    assert _area(result) == pytest.approx(8.0, abs=1e-6)
    assert _coords(result) == sorted([
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0),
        (0.0, 2.0, 0.0), (2.0, 2.0, 0.0), (4.0, 2.0, 0.0),
    ])


def test_simplify_single_face_closed_boundary_removes_collinear_vertex():
    v = Vertex.ByCoordinates
    shell = Shell.ByFaces([Face.ByVertices([v(0, 0, 0), v(1, 0, 0), v(2, 0, 0), v(2, 2, 0), v(0, 2, 0)])])
    result = Shell.Simplify(shell, simplifyBoundary=True, silent=True)

    assert Topology.IsInstance(result, "Shell")
    assert _area(result) == pytest.approx(4.0, abs=1e-6)
    assert _coords(result) == sorted([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0)])


@pytest.mark.parametrize("simplify_boundary", [True, False])
def test_simplify_shell_with_hole_does_not_fill_the_hole(simplify_boundary):
    v = Vertex.ByCoordinates
    outer = Face.ByVertices([v(0, 0, 0), v(4, 0, 0), v(4, 4, 0), v(0, 4, 0)])
    hole = Face.ByVertices([v(1, 1, 0), v(3, 1, 0), v(3, 3, 0), v(1, 3, 0)])
    holed = Topology.Difference(outer, hole)
    cutter = Cluster.ByTopologies([Edge.ByVertices([v(2, -1, 0), v(2, 5, 0)])])
    shell = Topology.Slice(holed, cutter)
    assert Topology.IsInstance(shell, "Shell")
    assert _area(shell) == pytest.approx(12.0, abs=1e-6)

    result = Shell.Simplify(shell, simplifyBoundary=simplify_boundary, silent=True)

    assert Topology.IsInstance(result, "Shell")
    assert len(Topology.Faces(result)) == 2
    assert _area(result) == pytest.approx(12.0, abs=1e-6)
