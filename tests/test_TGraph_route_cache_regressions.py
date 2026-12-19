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
Regression tests for TGraph routing on a cached structure, and for edgeCosts.

ShortestPath and KShortestPaths cache the graph's structure (active vertices,
edges, sorted adjacency) until the graph changes, and read coordinates,
dictionaries and callbacks fresh on every call. edgeCosts gives every edge's
cost by edge index; infinity makes an edge impassable. Its results must match
the same costs given through edgeCostFunc, with and without SciPy.
"""

import builtins
import math
import random

import pytest

from topologicpy.TGraph import TGraph


def _random_graph(seed, n=30, m=90, directedShare=0.3):
    rng = random.Random(seed)
    g = TGraph(directed=False, allowSelfLoops=True, allowParallelEdges=True)
    for _ in range(n):
        g.AddVertex(dictionary={"x": float(rng.randint(0, 4)), "y": float(rng.randint(0, 4)), "z": 0.0})
    for _ in range(m):
        g.AddEdge(rng.randrange(n), rng.randrange(n), directed=rng.random() < directedShare, silent=True)
    return g


def _random_costs(seed, size):
    rng = random.Random(seed)
    return [rng.choice([0.0, 1.0, 1.0, 2.5, 4.0, math.inf]) for _ in range(size)]


def _lattice(side=9):
    points = [[float(i), 0.0, float(j)] for i in range(side) for j in range(side)]
    edges = []
    for i in range(side):
        for j in range(side):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                a, b = i + di, j + dj
                if 0 <= a < side and 0 <= b < side:
                    edges.append([i * side + j, a * side + b])
    return TGraph.ByMeshData(points, edges), len(edges)


@pytest.fixture
def no_scipy(monkeypatch):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("SciPy blocked for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


def _sp_cost(graph, s, t, mode, **options):
    result = TGraph.ShortestPath(graph, s, t, mode=mode, returnEdges=True, returnCost=True, silent=True, **options)
    return None if result is None else result


def _check_path(graph, result, costs, s, t):
    nodes, edges, cost = result
    assert nodes[0] == s and nodes[-1] == t
    for (a, b), edge in zip(zip(nodes, nodes[1:]), edges):
        assert {edge["src"], edge["dst"]} == {a, b}
    assert cost == pytest.approx(sum(costs[e["index"]] for e in edges))


@pytest.mark.parametrize("mode", ["out", "in", "all"])
@pytest.mark.parametrize("seed", range(6))
def test_shortest_path_edge_costs_match_cost_callback(seed, mode):
    g = _random_graph(seed)
    costs = _random_costs(seed + 100, len(g._edges))
    rng = random.Random(seed + 200)
    for _ in range(12):
        s, t = rng.randrange(30), rng.randrange(30)
        by_array = _sp_cost(g, s, t, mode, edgeCosts=costs)
        by_callback = _sp_cost(g, s, t, mode, edgeCostFunc=lambda e: costs[e["index"]])
        if by_callback is None or not math.isfinite(by_callback[2]):
            assert by_array is None or not math.isfinite(by_array[2])
            continue
        assert by_array is not None
        assert by_array[2] == pytest.approx(by_callback[2])
        if s != t:
            _check_path(g, by_array, costs, s, t)


@pytest.mark.parametrize("seed", range(4))
def test_shortest_path_edge_costs_without_scipy(seed, no_scipy):
    g = _random_graph(seed)
    costs = _random_costs(seed + 100, len(g._edges))
    rng = random.Random(seed + 300)
    for _ in range(10):
        s, t = rng.randrange(30), rng.randrange(30)
        by_array = _sp_cost(g, s, t, "out", edgeCosts=costs)
        by_callback = _sp_cost(g, s, t, "out", edgeCostFunc=lambda e: costs[e["index"]])
        if by_callback is None or not math.isfinite(by_callback[2]):
            assert by_array is None or not math.isfinite(by_array[2])
        else:
            assert by_array[2] == pytest.approx(by_callback[2])


@pytest.mark.parametrize("k", [1, 2, 3, 6])
@pytest.mark.parametrize("seed", range(5))
def test_k_shortest_edge_costs_match_cost_callback(seed, k):
    g = _random_graph(seed)
    costs = _random_costs(seed + 100, len(g._edges))
    rng = random.Random(seed + 400)
    for _ in range(6):
        s, t = rng.randrange(30), rng.randrange(30)
        by_array = TGraph.KShortestPaths(g, s, t, k=k, edgeCosts=costs, returnEdges=True, returnCost=True)
        by_callback = TGraph.KShortestPaths(g, s, t, k=k, edgeCostFunc=lambda e: costs[e["index"]],
                                            returnEdges=True, returnCost=True)
        assert [c for _, _, c in by_array] == pytest.approx([c for _, _, c in by_callback])
        signatures = [tuple(e["index"] for e in edges) for _, edges, _ in by_array]
        assert len(set(signatures)) == len(signatures)
        for nodes, edges, cost in by_array:
            assert len(set(nodes)) == len(nodes)  # simple
            if s != t:
                _check_path(g, (nodes, edges, cost), costs, s, t)


def test_k_shortest_edge_costs_on_a_lattice_with_ties():
    g, m = _lattice()
    lengths = [math.dist(TGraph.Coordinates(g, e["src"]), TGraph.Coordinates(g, e["dst"])) for e in g._edges]
    walls = [math.inf if i % 17 == 0 else lengths[i] for i in range(m)]
    for s, t in [(0, 80), (4, 76), (9, 71)]:
        by_array = TGraph.KShortestPaths(g, s, t, k=5, edgeCosts=walls, returnCost=True)
        by_callback = TGraph.KShortestPaths(g, s, t, k=5, edgeCostFunc=lambda e: walls[e["index"]], returnCost=True)
        assert [c for _, c in by_array] == pytest.approx([c for _, c in by_callback])


def test_k_shortest_edge_costs_without_scipy(no_scipy):
    g = _random_graph(3)
    costs = _random_costs(103, len(g._edges))
    by_array = TGraph.KShortestPaths(g, 0, 7, k=4, edgeCosts=costs, returnCost=True)
    by_callback = TGraph.KShortestPaths(g, 0, 7, k=4, edgeCostFunc=lambda e: costs[e["index"]], returnCost=True)
    assert [c for _, c in by_array] == pytest.approx([c for _, c in by_callback])


def test_zero_cost_edges_are_used():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 5, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    costs = [0.0, 0.0, 1.0, 1.0]
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=costs, returnCost=True) == ([0, 1, 2], 0.0)
    assert [c for _, c in TGraph.KShortestPaths(g, 0, 2, k=2, edgeCosts=costs, returnCost=True)] == [0.0, 2.0]


def test_parallel_edges_take_the_cheaper_one():
    g = TGraph(directed=False, allowParallelEdges=True)
    for x in (0.0, 1.0):
        g.AddVertex(dictionary={"x": x, "y": 0.0, "z": 0.0})
    g.AddEdge(0, 1, silent=True)
    g.AddEdge(0, 1, silent=True)
    path, edges, cost = TGraph.ShortestPath(g, 0, 1, edgeCosts=[5.0, 2.0], returnEdges=True, returnCost=True)
    assert (path, [e["index"] for e in edges], cost) == ([0, 1], [1], 2.0)
    assert [c for _, c in TGraph.KShortestPaths(g, 0, 1, k=3, edgeCosts=[5.0, 2.0], returnCost=True)] == [2.0, 5.0]


@pytest.mark.parametrize("bad", [[1.0, float("nan"), 1.0], [1.0, -1.0, 1.0], [1.0, 1.0], [[1.0, 1.0, 1.0]], "abc"])
def test_invalid_edge_costs_are_rejected(bad):
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], [[0, 1], [1, 2], [2, 3]])
    assert TGraph.ShortestPath(g, 0, 3, edgeCosts=bad, silent=True) is None
    with pytest.raises(ValueError):
        TGraph.KShortestPaths(g, 0, 3, k=2, edgeCosts=bad)


def test_edge_costs_and_cost_callback_cannot_be_combined():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 1]])
    assert TGraph.ShortestPath(g, 0, 1, edgeCosts=[1.0], edgeCostFunc=lambda e: 1.0, silent=True) is None
    with pytest.raises(ValueError):
        TGraph.KShortestPaths(g, 0, 1, edgeCosts=[1.0], edgeCostFunc=lambda e: 1.0)


def test_cached_structure_follows_graph_changes():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], [[0, 1], [1, 2], [2, 3]])
    assert TGraph.ShortestPath(g, 0, 3) == [0, 1, 2, 3]
    g.AddEdge(0, 3, silent=True)
    assert TGraph.ShortestPath(g, 0, 3) == [0, 3]
    assert TGraph.KShortestPaths(g, 0, 3, k=1) == [[0, 3]]
    g.RemoveEdge(3, silent=True)
    assert TGraph.ShortestPath(g, 0, 3) == [0, 1, 2, 3]


def test_values_edited_in_place_are_seen():
    # Two routes from 0 to 3: over 1 and over 2.
    g = TGraph.ByMeshData([[0, 0, 0], [1, 1, 0], [1, -2, 0], [2, 0, 0]], [[0, 1], [1, 3], [0, 2], [2, 3]])
    assert TGraph.ShortestPath(g, 0, 3) == [0, 1, 3]
    # Moving vertex 1 far away in place, without a TGraph method, is seen.
    g._vertices[1]["dictionary"]["y"] = 10.0
    assert TGraph.ShortestPath(g, 0, 3) == [0, 2, 3]
    assert TGraph.KShortestPaths(g, 0, 3, k=1) == [[0, 2, 3]]
    # So is an edge weight edited in place.
    for e in g._edges:
        e["dictionary"]["w"] = 1.0
    g._edges[2]["dictionary"]["w"] = 9.0
    assert TGraph.ShortestPath(g, 0, 3, edgeKey="w") == [0, 1, 3]
    assert TGraph.KShortestPaths(g, 0, 3, k=1, edgeKey="w") == [[0, 1, 3]]


def test_a_copy_does_not_share_the_cached_structure():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    assert TGraph.ShortestPath(g, 0, 2) == [0, 1, 2]
    c = TGraph.Copy(g)
    c.AddEdge(0, 2, silent=True)
    assert TGraph.ShortestPath(c, 0, 2) == [0, 2]
    assert TGraph.ShortestPath(g, 0, 2) == [0, 1, 2]
