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
Regression tests for TGraph.ByMeshData's edge loop, Ontology.CanonicalClass's
cache, and ShortestPath's endpoints.

ByMeshData adds index-pair edges without calling AddEdge per edge; the graph
must be exactly the one AddEdge builds. CanonicalClass caches its answers and
must agree with the uncached function. ShortestPath must not snap the index of
a removed vertex to another vertex.
"""

import random

import pytest

from topologicpy.Ontology import Ontology
from topologicpy.TGraph import TGraph


def _state(g):
    return {
        "vertices": g._vertices,
        "edges": g._edges,
        "dictionary": g._dictionary,
        "version": g._version,
        "out": {k: sorted(v) for k, v in g._out_edges.items() if v},
        "in": {k: sorted(v) for k, v in g._in_edges.items() if v},
        "incident": {k: sorted(v) for k, v in g._incident_edges.items() if v},
        "lookup": {k: sorted(v) for k, v in g._edge_lookup.items()},
    }


def _by_add_edge(vertices, edges, edgeDictionaries, ontology):
    """ByMeshData as it was: one AddEdge call per pair."""
    g = TGraph(directed=False, allowSelfLoops=True, allowParallelEdges=True)
    for v in vertices:
        g.AddVertex(dictionary={"x": float(v[0]), "y": float(v[1]), "z": float(v[2])})
    for i, pair in enumerate(edges):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        d = edgeDictionaries[i] if i < len(edgeDictionaries) and isinstance(edgeDictionaries[i], dict) else {}
        g.AddEdge(int(pair[0]), int(pair[1]), dictionary=d)
    return TGraph._OntologyAnnotateGraph(g, graphClass="top:Graph", vertexClass="top:Node",
                                         edgeClass="top:Relationship", generatedBy="TGraph.ByMeshData",
                                         ontology=ontology, silent=True)


@pytest.mark.parametrize("ontology", [True, False])
@pytest.mark.parametrize("seed", range(4))
def test_by_mesh_data_builds_the_graph_add_edge_builds(seed, ontology):
    rng = random.Random(seed)
    vertices = [[rng.uniform(0, 9), rng.uniform(0, 9), rng.uniform(0, 9)] for _ in range(25)]
    # Out-of-range and negative indices, self-loops, parallel edges, bad items.
    edges = [[rng.randint(-2, 26), rng.randint(-2, 26)] for _ in range(80)]
    edges += [[3, 3], [4, 5], [4, 5], (6, 7), [1], "xy", [True, 2]]
    dictionaries = [{"w": i} if i % 3 == 0 else None for i in range(len(edges))]
    built = TGraph.ByMeshData(vertices, edges, edgeDictionaries=dictionaries, ontology=ontology)
    expected = _by_add_edge(vertices, edges, dictionaries, ontology)
    assert _state(built) == _state(expected)


def test_by_mesh_data_accepts_numpy_indices():
    np = pytest.importorskip("numpy")
    vertices = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    built = TGraph.ByMeshData(vertices, np.asarray([[0, 1], [1, 2]]).tolist())
    from_numpy = TGraph.ByMeshData(vertices, [(np.int64(0), np.int32(1)), (np.int64(1), np.int64(2))])
    assert _state(built) == _state(from_numpy)
    assert TGraph.ShortestPath(from_numpy, 0, 2) == [0, 1, 2]


def test_by_mesh_data_graph_can_still_be_edited():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    index = g.AddEdge(0, 2, silent=True)
    assert index == 2
    assert TGraph.ShortestPath(g, 0, 2) == [0, 2]
    g.RemoveEdge(index, silent=True)
    assert TGraph.ShortestPath(g, 0, 2) == [0, 1, 2]


# ---------------------------------------------------------------------------
# Ontology.CanonicalClass cache
# ---------------------------------------------------------------------------

CLASSES = ["top:Node", "Node", "top:Graph", "Graph", "top:NotAClass", "NotAClass", "  top:Node  ",
           "bot:Space", "ifc:IfcWall", "http://example.org/x#Thing", "", "   ", "top:Relationship"]


@pytest.mark.parametrize("value", CLASSES)
def test_canonical_class_agrees_with_the_uncached_function(value):
    for default in (None, "fallback", "top:Node"):
        expected = Ontology._CanonicalClassUncached(value)
        expected = default if expected is None else expected
        assert Ontology.CanonicalClass(value, defaultValue=default) == expected
        # Asked again, from the cache.
        assert Ontology.CanonicalClass(value, defaultValue=default) == expected


def test_canonical_class_of_non_strings_and_none():
    assert Ontology.CanonicalClass(None, defaultValue="d") == "d"
    assert Ontology.CanonicalClass(42, defaultValue="d") == "d"


def test_canonical_class_cache_resets_when_a_namespace_is_added(monkeypatch):
    uri = "http://example.org/canonical-cache-test#"
    value = uri + "Thing"
    before = Ontology.CanonicalClass(value)
    namespaces = dict(Ontology.NAMESPACES)
    namespaces["cct"] = uri
    monkeypatch.setattr(Ontology, "NAMESPACES", namespaces)
    assert Ontology.CanonicalClass(value) == "cct:Thing"
    assert before != "cct:Thing"


# ---------------------------------------------------------------------------
# ShortestPath endpoints
# ---------------------------------------------------------------------------

def _square_with_removed_vertex():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 3, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    record = g._vertices[1]
    g.RemoveVertex(1, silent=True)
    return g, record


def test_index_of_a_removed_vertex_has_no_path():
    g, record = _square_with_removed_vertex()
    assert TGraph.ShortestPath(g, 0, 1, silent=True) is None
    assert TGraph.ShortestPath(g, 1, 2, silent=True) is None
    assert TGraph.ShortestPath(g, 0, record, silent=True) is None
    assert TGraph.KShortestPaths(g, 0, 1) == []


def test_out_of_range_index_has_no_path():
    g, _ = _square_with_removed_vertex()
    assert TGraph.ShortestPath(g, 0, 99, silent=True) is None
    assert TGraph.ShortestPath(g, -1, 2, silent=True) is None


def test_coordinates_and_vertices_still_snap():
    from topologicpy.Vertex import Vertex
    g, _ = _square_with_removed_vertex()
    assert TGraph.ShortestPath(g, [0.1, 0.0, 0.0], [2.1, 0.0, 0.0]) == [0, 3, 2]
    assert TGraph.ShortestPath(g, Vertex.ByCoordinates(0, 0.2, 0), 2) == [0, 3, 2]
    assert TGraph.ShortestPath(g, [0.1, 0.0, 0.0], [2.1, 0.0, 0.0], snapEndpoints=False, silent=True) is None


def test_records_of_active_vertices_still_resolve():
    g, _ = _square_with_removed_vertex()
    assert TGraph.ShortestPath(g, g._vertices[0], g._vertices[2]) == [0, 3, 2]
