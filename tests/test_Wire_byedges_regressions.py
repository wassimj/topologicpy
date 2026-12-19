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
Regression tests for wires built from edges that do not share vertices.

OCCT's BRepBuilderAPI_MakeWire merges coincident end vertices of the supplied
edges. The vertices and edges reported for the resulting wire must be those of
the OCCT wire itself: the counts are checked against TopExp.MapShapes on the
wire's shape, and every reported edge must be a sub-shape of that wire.
"""

import pytest

pytest.importorskip("OCC.Core.TopExp")

from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from topologicpy.Dictionary import Dictionary
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.Wire import Wire


RECTANGLE = [(0, 0), (4, 0), (4, 3), (0, 3)]


def _v(x, y):
    return Vertex.ByCoordinates(x, y, 0)


def _occ_map(topology, shape_type):
    shape_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(topology.shape, shape_type, shape_map)
    return shape_map


def _unshared_edges(points, closed=True):
    count = len(points) if closed else len(points) - 1
    return [
        Edge.ByVertices(_v(*points[i]), _v(*points[(i + 1) % len(points)]))
        for i in range(count)
    ]


def _assert_matches_occt(wire, vertex_count, edge_count):
    vertex_map = _occ_map(wire, TopAbs_VERTEX)
    edge_map = _occ_map(wire, TopAbs_EDGE)
    assert vertex_map.Size() == vertex_count
    assert edge_map.Size() == edge_count
    assert len(Topology.Vertices(wire)) == vertex_count
    assert len(Wire.Vertices(wire)) == vertex_count
    edges = Topology.Edges(wire)
    assert len(edges) == edge_count
    assert all(edge_map.Contains(edge.shape) for edge in edges)


def test_closed_wire_by_unshared_edges_reports_occt_vertices():
    wire = Wire.ByEdges(_unshared_edges(RECTANGLE))
    _assert_matches_occt(wire, 4, 4)
    assert Wire.IsClosed(wire)


def test_open_wire_by_unshared_edges_reports_occt_vertices():
    wire = Wire.ByEdges(_unshared_edges(RECTANGLE, closed=False))
    _assert_matches_occt(wire, 4, 3)
    assert not Wire.IsClosed(wire)


def test_wire_by_edges_given_out_of_order_and_reversed():
    edges = _unshared_edges(RECTANGLE)
    edges = [edges[0], Edge.Reverse(edges[2]), edges[1], edges[3]]
    wire = Wire.ByEdges(edges)
    _assert_matches_occt(wire, 4, 4)
    face = Face.ByWire(wire)
    assert face is not None
    assert Face.Area(face) == pytest.approx(12.0, abs=1e-9)


def test_wire_by_vertices_repeated_start_copy_reports_occt_vertices():
    wire = Wire.ByVertices([_v(0, 0), _v(1, 0), _v(0, 1), _v(0, 0)], close=False)
    _assert_matches_occt(wire, 3, 3)
    assert Wire.IsClosed(wire)


def test_wire_by_vertices_keeps_caller_vertices_and_order():
    vertices = [_v(*p) for p in RECTANGLE]
    wire = Wire.ByVertices(vertices, close=True)
    _assert_matches_occt(wire, 4, 4)
    result = Topology.Vertices(wire)
    assert all(a is b for a, b in zip(result, vertices))


def test_wire_by_edges_keeps_edge_dictionaries_and_order():
    edges = _unshared_edges(RECTANGLE)
    edges = [
        Topology.SetDictionary(edge, Dictionary.ByKeysValues(["index"], [i]))
        for i, edge in enumerate(edges)
    ]
    wire = Wire.ByEdges(edges)
    result = Topology.Edges(wire)
    assert [Dictionary.ValueAtKey(Topology.Dictionary(e), "index") for e in result] == [0, 1, 2, 3]
    for edge, (x, y) in zip(result, RECTANGLE):
        assert Vertex.Coordinates(Edge.StartVertex(edge)) == pytest.approx([x, y, 0])


def test_vertex_adjacency_in_wire_by_unshared_edges():
    wire = Wire.ByEdges(_unshared_edges(RECTANGLE))
    for vertex in Topology.Vertices(wire):
        adjacent = Topology.AdjacentTopologies(vertex, wire, topologyType="edge")
        assert len(adjacent) == 2


def test_face_by_wire_of_unshared_edges_has_exact_area():
    wire = Wire.ByEdges(_unshared_edges(RECTANGLE))
    face = Face.ByWire(wire)
    assert Face.Area(face) == pytest.approx(12.0, abs=1e-9)
    assert len(Topology.Vertices(face)) == 4
    assert len(Topology.Edges(face)) == 4
