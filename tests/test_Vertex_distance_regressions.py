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
Regression tests for Vertex.Distance and Vertex.Quadrance.

With includeCentroid=True (the default), the centroid of the input topology
was always used as a distance candidate, even when it does not lie on the
topology (a face with a hole, a concave face, a closed wire, a shell, a cell
with a cavity, a concave cell or a cluster of vertices). The returned
distance was then too small. The expected values are exact and are also
checked against OCCT's BRepExtrema_DistShapeShape.
"""

import math

import pytest

from topologicpy.Cell import Cell
from topologicpy.Cluster import Cluster
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.Wire import Wire

BRepExtrema = pytest.importorskip("OCC.Core.BRepExtrema")


def _occ_distance(vertex, topology):
    vertex_shape = Topology.OCCTShape(vertex)
    topology_shape = Topology.OCCTShape(topology)
    extrema = BRepExtrema.BRepExtrema_DistShapeShape(vertex_shape, topology_shape)
    assert extrema.IsDone()
    return extrema.Value()


def _holed_face():
    return Face.ByWires(Wire.Rectangle(width=10, length=10), [Wire.Rectangle(width=4, length=4)])


def _l_face():
    coords = [(0, 0, 0), (10, 0, 0), (10, 2, 0), (2, 2, 0), (2, 10, 0), (0, 10, 0)]
    return Face.ByVertices([Vertex.ByCoordinates(*c) for c in coords])


def _box_shell():
    return Shell.ByFaces(Topology.Faces(Cell.Prism(width=10, length=10, height=10)))


def _cell_with_cavity():
    outer = Shell.ByFaces(Topology.Faces(Cell.Prism(width=10, length=10, height=10)))
    inner = Shell.ByFaces(Topology.Faces(Cell.Prism(width=4, length=4, height=4)))
    return Cell.ByShells(outer, [inner])


def _l_cell():
    return Cell.ByThickenedFace(_l_face(), thickness=2)


def _two_vertex_cluster():
    return Cluster.ByTopologies([Vertex.ByCoordinates(-5, 0, 0), Vertex.ByCoordinates(5, 0, 0)])


# (name, topology factory, query point, exact distance)
CASES = [
    ("face_with_hole_in_hole", _holed_face, (0, 0, 0), 2.0),
    ("face_with_hole_above_hole", _holed_face, (0, 0, 3), math.sqrt(13)),
    ("face_with_hole_below_hole", _holed_face, (0.5, 0, -3), math.sqrt(1.5 ** 2 + 9)),
    ("concave_face", _l_face, (6, 6, 0), 4.0),
    ("closed_wire", lambda: Wire.Rectangle(width=10, length=10), (0, 0, 0), 5.0),
    ("closed_wire_off_centre", lambda: Wire.Rectangle(width=10, length=10), (1, 0, 0), 4.0),
    ("closed_shell", _box_shell, (0.1, 0, 0), 4.9),
    ("cell_cavity", _cell_with_cavity, (0, 0, 0), 2.0),
    ("concave_cell", _l_cell, (6, 6, 0), 4.0),
    ("vertex_cluster", _two_vertex_cluster, (0, 0, 0), 5.0),
]


@pytest.mark.parametrize("name, factory, point, expected", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("include_centroid", [True, False])
def test_distance_matches_exact_and_occt(name, factory, point, expected, include_centroid):
    topology = factory()
    assert topology is not None
    vertex = Vertex.ByCoordinates(*point)
    reference = _occ_distance(vertex, topology)
    assert reference == pytest.approx(expected, abs=1e-6)
    distance = Vertex.Distance(vertex, topology, includeCentroid=include_centroid)
    assert distance == pytest.approx(expected, abs=1e-5)
    assert distance == pytest.approx(reference, abs=1e-5)


@pytest.mark.parametrize("name, factory, point, expected", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("include_centroid", [True, False])
def test_quadrance_matches_exact(name, factory, point, expected, include_centroid):
    topology = factory()
    vertex = Vertex.ByCoordinates(*point)
    quadrance = Vertex.Quadrance(vertex, topology, includeCentroid=include_centroid)
    assert quadrance == pytest.approx(expected * expected, abs=1e-4)


def test_distance_unchanged_where_centroid_lies_on_topology():
    square = Face.Rectangle(width=10, length=10)
    assert Vertex.Distance(Vertex.ByCoordinates(0, 0, 7), square) == pytest.approx(7)
    assert Vertex.Distance(Vertex.ByCoordinates(0, 0, 0), square) == pytest.approx(0)
    assert Vertex.Distance(Vertex.ByCoordinates(8, 0, 0), square) == pytest.approx(3)
    edge = Edge.ByVertices([Vertex.ByCoordinates(-5, 0, 0), Vertex.ByCoordinates(5, 0, 0)])
    assert Vertex.Distance(Vertex.ByCoordinates(0, 2, 0), edge) == pytest.approx(2)
    open_wire = Wire.ByVertices([Vertex.ByCoordinates(-5, 0, 0), Vertex.ByCoordinates(0, 0, 0), Vertex.ByCoordinates(5, 0, 0)], close=False)
    assert Vertex.Distance(Vertex.ByCoordinates(0, 2, 0), open_wire) == pytest.approx(2)
    # A convex cell contains its centroid, so the existing behaviour is kept.
    box = Cell.Prism(width=10, length=10, height=10)
    assert Vertex.Distance(Vertex.ByCoordinates(0.1, 0, 0), box) == pytest.approx(0.1)
