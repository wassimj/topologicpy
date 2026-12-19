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


# ---------------------------------------------------------------------------
# Independent references: built from the edge records alone, not from TGraph's
# search code.
# ---------------------------------------------------------------------------

def _arcs(graph, costs, mode="out", vertexCost=None, allowed=None):
    """Arcs (u, v, edge index, cost) as the traversal mode allows them."""
    active = {v["index"] for v in graph._vertices if v.get("active", True)}
    if allowed is not None:
        active &= allowed
    arcs = {i: [] for i in active}
    for e in graph._edges:
        if not e.get("active", True):
            continue
        a, b, ei = e["src"], e["dst"], e["index"]
        if a not in active or b not in active or a == b or not math.isfinite(costs[ei]):
            continue
        directed = e.get("directed", graph._directed)
        pairs = [(a, b), (b, a)] if (not directed or mode == "all") else ([(a, b)] if mode == "out" else [(b, a)])
        for u, v in pairs:
            arcs[u].append((v, ei, costs[ei] + (vertexCost(v) if vertexCost else 0.0)))
    return arcs


def _reference_least_cost(arcs, s, t):
    import heapq
    dist, heap = {s: 0.0}, [(0.0, s)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == t:
            return d
        for v, _, w in arcs.get(u, ()):
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return None


def _reference_simple_path_costs(arcs, s, t):
    """Cost of every simple path from s to t; parallel edges are distinct paths."""
    found = []

    def walk(u, seen, cost):
        if u == t:
            found.append(cost)
            return
        for v, _, w in arcs.get(u, ()):
            if v not in seen:
                walk(v, seen | {v}, cost + w)

    walk(s, {s}, 0.0)
    return sorted(found)


def _small_graph(seed, n=8, m=15):
    return _random_graph(seed, n=n, m=m, directedShare=0.4)


# ---------------------------------------------------------------------------
# edgeCosts against the independent references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["out", "in", "all"])
@pytest.mark.parametrize("seed", range(8))
def test_shortest_path_edge_costs_match_reference_dijkstra(seed, mode):
    g = _random_graph(seed)
    costs = _random_costs(seed + 500, len(g._edges))
    arcs = _arcs(g, costs, mode)
    rng = random.Random(seed + 600)
    for _ in range(15):
        s, t = rng.randrange(30), rng.randrange(30)
        expected = 0.0 if s == t else _reference_least_cost(arcs, s, t)
        result = TGraph.ShortestPath(g, s, t, mode=mode, edgeCosts=costs, returnCost=True, silent=True)
        if expected is None:
            assert result is None
        else:
            assert result[1] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["out", "in", "all"])
@pytest.mark.parametrize("seed", range(8))
def test_k_shortest_edge_costs_match_every_simple_path(seed, mode):
    g = _small_graph(seed)
    costs = _random_costs(seed + 700, len(g._edges))
    arcs = _arcs(g, costs, mode)
    for s in range(8):
        for t in range(8):
            if s == t:
                continue
            expected = _reference_simple_path_costs(arcs, s, t)[:6]
            result = TGraph.KShortestPaths(g, s, t, k=6, mode=mode, edgeCosts=costs, returnCost=True)
            assert [c for _, c in result] == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_k_shortest_edge_costs_with_filters_match_every_simple_path(seed):
    g = _small_graph(seed)
    costs = _random_costs(seed + 800, len(g._edges))
    banned_vertex, banned_edge = 3, 2
    filtered = list(costs)
    filtered[banned_edge] = math.inf
    for s, t in [(0, 7), (1, 6), (5, 2)]:
        allowed = set(range(8)) - ({banned_vertex} - {s, t})
        arcs = _arcs(g, filtered, "out", allowed=allowed)
        expected = _reference_simple_path_costs(arcs, s, t)[:5]
        result = TGraph.KShortestPaths(g, s, t, k=5, edgeCosts=costs,
                                       vertexFilter=lambda v: v["index"] != banned_vertex or v["index"] in (s, t),
                                       edgeFilter=lambda e: e["index"] != banned_edge, returnCost=True)
        assert [c for _, c in result] == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_vertex_costs_with_edge_costs_match_reference(seed):
    g = _random_graph(seed)
    costs = _random_costs(seed + 900, len(g._edges))
    vertex_cost = lambda i: (i % 3) * 0.5
    arcs = _arcs(g, costs, "out", vertexCost=vertex_cost)
    rng = random.Random(seed + 950)
    for _ in range(10):
        s, t = rng.randrange(30), rng.randrange(30)
        if s == t:
            continue
        expected = _reference_least_cost(arcs, s, t)
        result = TGraph.ShortestPath(g, s, t, edgeCosts=costs, vertexCostFunc=lambda v: vertex_cost(v["index"]),
                                     returnCost=True, silent=True)
        if expected is None:
            assert result is None
        else:
            assert result[1] == pytest.approx(expected)


def test_numpy_and_list_edge_costs_give_the_same_routes():
    np = pytest.importorskip("numpy")
    g = _random_graph(11)
    costs = _random_costs(1100, len(g._edges))
    for s, t in [(0, 9), (4, 21), (13, 2)]:
        assert TGraph.ShortestPath(g, s, t, edgeCosts=costs, returnCost=True, silent=True) == \
            TGraph.ShortestPath(g, s, t, edgeCosts=np.asarray(costs), returnCost=True, silent=True)
        assert TGraph.KShortestPaths(g, s, t, k=4, edgeCosts=costs, returnCost=True) == \
            TGraph.KShortestPaths(g, s, t, k=4, edgeCosts=np.asarray(costs), returnCost=True)


def test_scipy_route_returns_matching_vertex_and_edge_records():
    g = _random_graph(12)
    costs = _random_costs(1200, len(g._edges))
    for s, t in [(0, 9), (4, 21), (13, 2)]:
        result = TGraph.ShortestPath(g, s, t, edgeCosts=costs, returnVertices=True, returnEdges=True,
                                     returnCost=True, silent=True)
        if result is None:
            continue
        path, vertices, edges, cost = result
        assert [v["index"] for v in vertices] == path
        assert len(edges) == len(path) - 1
        _check_path(g, (path, edges, cost), costs, s, t)


def test_k_larger_than_the_number_of_paths_with_edge_costs():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    result = TGraph.KShortestPaths(g, 0, 2, k=10, edgeCosts=[1.0, 1.0, 2.0, 2.0], returnCost=True)
    assert [c for _, c in result] == [2.0, 4.0]


def test_time_limit_with_edge_costs_returns_a_sorted_prefix():
    g, m = _lattice()
    info = TGraph.KShortestPaths(g, 0, 80, k=20, edgeCosts=[1.0] * m, timeLimit=0, returnInfo=True)
    assert info["timedOut"] and info["paths"] == []
    info = TGraph.KShortestPaths(g, 0, 80, k=5, edgeCosts=[1.0] * m, timeLimit=60, returnInfo=True, returnCost=True)
    costs = [c for _, c in info["paths"]]
    assert info["completed"] and costs == sorted(costs) and len(costs) == 5


# ---------------------------------------------------------------------------
# Callbacks, filters and options on the cached structure
# ---------------------------------------------------------------------------

def test_callbacks_run_only_for_edges_the_search_reaches():
    n = 300
    g = TGraph.ByMeshData([[float(i), 0, 0] for i in range(n)], [[i, i + 1] for i in range(n - 1)])
    calls = []

    def counting_filter(edge):
        calls.append(edge["index"])
        return True

    assert TGraph.ShortestPath(g, 0, 3, edgeFilter=counting_filter) == [0, 1, 2, 3]
    assert len(calls) < 10  # not all 299 edges


def test_negative_cost_met_by_the_search_is_reported():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    assert TGraph.ShortestPath(g, 0, 2, edgeCostFunc=lambda e: -1.0 if e["index"] == 1 else 1.0, silent=True) is None
    assert TGraph.ShortestPath(g, 0, 2, vertexCostFunc=lambda v: -1.0 if v["index"] == 1 else 0.0, silent=True) is None


def test_vertex_filter_still_applies():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 1, 0], [1, -1, 0], [2, 0, 0]], [[0, 1], [1, 3], [0, 2], [2, 3]])
    assert TGraph.ShortestPath(g, 0, 3, vertexFilter=lambda v: v["index"] != 1) == [0, 2, 3]
    assert TGraph.ShortestPath(g, 0, 3, vertexFilter=lambda v: v["index"] != 2) == [0, 1, 3]


def test_turn_costs_still_apply():
    # 3 x 3 grid, 4-connected: every corner-to-corner route is 4 long and the
    # cheapest has one right-angle turn (spread 0.5).
    points = [[float(i), float(j), 0.0] for i in range(3) for j in range(3)]
    edges = [[i * 3 + j, i * 3 + j + 1] for i in range(3) for j in range(2)] + \
            [[i * 3 + j, (i + 1) * 3 + j] for i in range(2) for j in range(3)]
    g = TGraph.ByMeshData(points, edges)
    path, cost = TGraph.ShortestPath(g, 0, 8, turnWeight=2.0, returnCost=True)
    assert cost == pytest.approx(4.0 + 2.0 * 0.5)
    assert len(path) == 5


@pytest.mark.parametrize("seed", range(5))
def test_a_star_matches_dijkstra_on_the_cached_structure(seed):
    g = _random_graph(seed)
    rng = random.Random(seed + 1300)
    for _ in range(10):
        s, t = rng.randrange(30), rng.randrange(30)
        plain = TGraph.ShortestPath(g, s, t, returnCost=True, silent=True)
        guided = TGraph.ShortestPath(g, s, t, useAStar=True, returnCost=True, silent=True)
        assert (plain is None) == (guided is None)
        if plain is not None:
            assert guided[1] == pytest.approx(plain[1])


def test_repeated_calls_return_the_same_result():
    g = _random_graph(14)
    costs = _random_costs(1400, len(g._edges))
    first = [TGraph.KShortestPaths(g, 0, t, k=4, edgeCosts=costs, returnCost=True) for t in range(1, 10)]
    again = [TGraph.KShortestPaths(g, 0, t, k=4, edgeCosts=costs, returnCost=True) for t in range(1, 10)]
    assert first == again
    assert [TGraph.ShortestPath(g, 0, t) for t in range(1, 10)] == [TGraph.ShortestPath(g, 0, t) for t in range(1, 10)]


def test_removed_vertex_is_not_routed_through():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 3, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    assert TGraph.ShortestPath(g, 0, 2) == [0, 1, 2]
    g.RemoveVertex(1, silent=True)
    assert TGraph.ShortestPath(g, 0, 2) == [0, 3, 2]
    assert TGraph.KShortestPaths(g, 0, 2, k=3) == [[0, 3, 2]]
    assert TGraph.ShortestPath(g, 0, 1, snapEndpoints=False, silent=True) is None


def test_a_graph_loaded_from_tpy_routes_like_the_original(tmp_path):
    g = TGraph.ByMeshData([[0, 0, 0], [1, 1, 0], [1, -2, 0], [2, 0, 0]], [[0, 1], [1, 3], [0, 2], [2, 3]])
    assert TGraph.ShortestPath(g, 0, 3) == [0, 1, 3]
    path = tmp_path / "route.tpy"
    if not TGraph.Save(g, str(path), silent=True):
        pytest.skip("TPY saving is not available here")
    loaded = TGraph.Load(str(path), silent=True)
    assert TGraph.ShortestPath(loaded, 0, 3) == [0, 1, 3]
    assert TGraph.KShortestPaths(loaded, 0, 3, k=2, returnCost=True) == \
        TGraph.KShortestPaths(g, 0, 3, k=2, returnCost=True)
