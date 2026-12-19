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
Regression tests for TGraph routing on navigation-style graphs.

KShortestPaths bounds its spur searches by the cost of the last candidate it
still needs. These tests check that the bound changes nothing:

    * the k costs equal an independent Dijkstra + Yen written here with heapq;
    * paths, edges and costs equal a plain, unbounded Yen over TGraph's own
      search network, element for element, on tie-heavy lattices;
    * directed, parallel and zero-length edges, disconnected graphs, k larger
      than the number of simple paths, and source == target behave as before.
"""

import heapq
import itertools
import math
import random

import pytest

from topologicpy.TGraph import TGraph


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------

def _lattice(side, diagonals=False):
    """A side x side storey, x/z plane, like Topologic Studio's benchmark grid."""
    points = [[float(i), 0.0, float(j)] for i in range(side) for j in range(side)]
    steps = [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if diagonals else [])
    edges = []
    for i in range(side):
        for j in range(side):
            for di, dj in steps:
                a, b = i + di, j + dj
                if 0 <= a < side and 0 <= b < side:
                    edges.append([i * side + j, a * side + b])
    return points, edges


def _two_storeys(side=12):
    """Two 8-connected storeys 3 m apart, joined by two stairs: egress-like."""
    points, edges = _lattice(side, diagonals=True)
    n = len(points)
    points = points + [[x, 3.0, z] for x, _, z in points]
    edges = edges + [[a + n, b + n] for a, b in edges]
    edges += [[0, n], [n - 1, 2 * n - 1]]
    return points, edges


def _random_graph(seed, n=40, m=120, directedShare=0.3):
    rng = random.Random(seed)
    g = TGraph(directed=False, allowSelfLoops=True, allowParallelEdges=True)
    for _ in range(n):
        # Coarse coordinates give many ties and some zero-length edges.
        g.AddVertex(dictionary={"x": float(rng.randint(0, 3)), "y": float(rng.randint(0, 3)), "z": 0.0})
    for _ in range(m):
        g.AddEdge(rng.randrange(n), rng.randrange(n), directed=rng.random() < directedShare,
                  dictionary={"cost": rng.choice([1.0, 2.0, 2.5])}, silent=True)
    return g


# ---------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------

def _arcs(points, edges, directed=False):
    arcs = {i: [] for i in range(len(points))}
    for a, b in edges:
        w = math.dist(points[a], points[b])
        arcs[a].append((b, w))
        if not directed:
            arcs[b].append((a, w))
    return arcs


def _dijkstra(arcs, source, target, removedNodes=(), removedArcs=()):
    dist, parent, heap = {source: 0.0}, {}, [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == target:
            path = [u]
            while u != source:
                u = parent[u]
                path.append(u)
            return path[::-1], d
        for v, w in arcs[u]:
            if v in removedNodes or (u, v) in removedArcs:
                continue
            if d + w < dist.get(v, math.inf):
                dist[v], parent[v] = d + w, u
                heapq.heappush(heap, (d + w, v))
    return None


def _yen_costs(arcs, source, target, k):
    """Costs of the k cheapest simple paths (Yen 1971), independent of TGraph."""
    first = _dijkstra(arcs, source, target)
    if first is None:
        return []
    accepted, candidates, seen, tick = [first], [], {tuple(first[0])}, itertools.count()

    def cost(path):
        return sum(min(w for v, w in arcs[a] if v == b) for a, b in zip(path, path[1:]))

    while len(accepted) < k:
        last = accepted[-1][0]
        for i in range(len(last) - 1):
            root = last[:i + 1]
            cut = {(p[i], p[i + 1]) for p, _ in accepted if len(p) > i + 1 and p[:i + 1] == root}
            spur = _dijkstra(arcs, last[i], target, set(root[:-1]), cut)
            if spur is not None:
                path = root[:-1] + spur[0]
                if tuple(path) not in seen:
                    seen.add(tuple(path))
                    heapq.heappush(candidates, (cost(path), next(tick), path))
        if not candidates:
            break
        c, _, path = heapq.heappop(candidates)
        accepted.append((path, c))
    return [c for _, c in accepted]


def _plain_yen(graph, source, target, k, **options):
    """TGraph's Yen without the spur-search bound: what the bound must reproduce."""
    adjacency = TGraph._SearchNetwork(graph, options.get("mode", "out"), options.get("edgeKey", "Length"),
                                      options.get("vertexKey"), options.get("edgeFilter"), None,
                                      options.get("edgeCostFunc"), None)
    weights = {(u, v, e): w for u, row in adjacency.items() for v, e, w in row}
    paths, candidates, seen, tick = [], [], set(), itertools.count()
    first = TGraph._SearchDijkstra(adjacency, source, target) if k else None
    if first is not None:
        paths.append(first)
        seen.add(tuple(first[1]))
    while len(paths) < k and paths:
        nodes, edges, _ = paths[-1]
        root = 0.0
        for i in range(len(nodes) - 1):
            blocked = {p[1][i] for p in paths if len(p[1]) > i and p[0][:i + 1] == nodes[:i + 1] and p[1][:i] == edges[:i]}
            spur = TGraph._SearchDijkstra(adjacency, nodes[i], target, nodes[:i], blocked)
            if spur:
                signature = tuple(edges[:i] + spur[1])
                if signature not in seen:
                    seen.add(signature)
                    heapq.heappush(candidates, (root + spur[2], next(tick), nodes[:i] + spur[0], edges[:i] + spur[1]))
            root += weights[(nodes[i], nodes[i + 1], edges[i])]
        if not candidates:
            break
        cost, _, nodes, edges = heapq.heappop(candidates)
        paths.append((nodes, edges, cost))
    return paths


def _ksp(graph, source, target, k, **options):
    result = TGraph.KShortestPaths(graph, source, target, k=k, returnEdges=True, returnCost=True, **options)
    return [(nodes, [e["index"] for e in edges], cost) for nodes, edges, cost in result]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("name", ["lattice", "diagonal", "storeys"])
def test_k_shortest_costs_match_independent_yen(name, k):
    points, edges = {"lattice": lambda: _lattice(7), "diagonal": lambda: _lattice(7, True),
                     "storeys": lambda: _two_storeys(6)}[name]()
    graph = TGraph.ByMeshData(points, edges)
    source, target = 0, len(points) - 1
    expected = _yen_costs(_arcs(points, edges), source, target, k)
    found = _ksp(graph, source, target, k)
    assert [c for _, _, c in found] == pytest.approx(expected, rel=0, abs=1e-9)
    for nodes, edgeIDs, cost in found:
        assert len(set(nodes)) == len(nodes)
        assert sum(math.dist(points[a], points[b]) for a, b in zip(nodes, nodes[1:])) == pytest.approx(cost, abs=1e-9)
    assert len({tuple(e) for _, e, _ in found}) == len(found)


@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("name", ["lattice", "diagonal", "storeys"])
def test_bounded_spur_search_returns_exactly_plain_yen(name, k):
    points, edges = {"lattice": lambda: _lattice(15), "diagonal": lambda: _lattice(15, True),
                     "storeys": lambda: _two_storeys(10)}[name]()
    graph = TGraph.ByMeshData(points, edges)
    source, target = 0, len(points) - 1
    plain = [(n, e, c) for n, e, c in _plain_yen(graph, source, target, k)]
    assert _ksp(graph, source, target, k) == plain


def test_studio_style_cost_callback_matches_plain_yen():
    points, edges = _two_storeys(10)
    graph = TGraph.ByMeshData(points, edges)
    hazard = [1.0 + 0.5 * ((i * 7919) % 5 == 0) for i in range(len(edges))]

    def cost(edge):
        a, b = edges[edge["index"]]
        return math.dist(points[a], points[b]) * hazard[edge["index"]]

    plain = _plain_yen(graph, 3, len(points) - 4, 5, edgeCostFunc=cost)
    assert _ksp(graph, 3, len(points) - 4, 5, edgeCostFunc=cost) == plain


@pytest.mark.parametrize("seed", range(12))
def test_random_directed_parallel_zero_length_graphs_match_plain_yen(seed):
    graph = _random_graph(seed)
    rng = random.Random(100 + seed)
    for _ in range(3):
        source, target = rng.randrange(40), rng.randrange(40)
        for options in ({}, {"mode": "all"}, {"mode": "in"}, {"edgeKey": "cost"}):
            for k in (2, 4, 7):
                expected = _plain_yen(graph, source, target, k, **options)
                assert _ksp(graph, source, target, k, **options) == expected


def test_k_larger_than_number_of_simple_paths():
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]]
    graph = TGraph.ByMeshData(points, [[0, 1], [1, 3], [0, 2], [2, 3], [1, 2]])
    found = _ksp(graph, 0, 3, 50)
    expected = _yen_costs(_arcs(points, [[0, 1], [1, 3], [0, 2], [2, 3], [1, 2]]), 0, 3, 50)
    assert len(found) == len(expected) == 4
    assert [c for _, _, c in found] == pytest.approx(expected, abs=1e-12)


def test_parallel_edges_are_distinct_routes():
    graph = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [0, 1], [1, 2]])
    found = _ksp(graph, 0, 2, 5)
    assert [e for _, e, _ in found] == [[0, 2], [1, 2]]
    assert [c for _, _, c in found] == [2.0, 2.0]


def test_disconnected_and_trivial_queries():
    points = [[0, 0, 0], [1, 0, 0], [5, 0, 0], [6, 0, 0]]
    graph = TGraph.ByMeshData(points, [[0, 1], [2, 3]])
    assert TGraph.KShortestPaths(graph, 0, 3, k=3) == []
    assert TGraph.ShortestPath(graph, 0, 3, silent=True) is None
    assert TGraph.KShortestPaths(graph, 1, 1, k=3, returnCost=True) == [([1], 0.0)]
    assert TGraph.ShortestPath(graph, 1, 1, returnCost=True, silent=True) == ([1], 0.0)


def test_directed_edges_respected():
    graph = TGraph(directed=True)
    for x in range(4):
        graph.AddVertex(dictionary={"x": float(x), "y": 0.0, "z": 0.0})
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        graph.AddEdge(a, b)
    assert [n for n, _, _ in _ksp(graph, 0, 3, 3)] == [[0, 1, 2, 3]]
    assert [n for n, _, _ in _ksp(graph, 3, 0, 3)] == [[3, 0]]
    assert [n for n, _, _ in _ksp(graph, 0, 3, 3, mode="all")] == [[0, 3], [0, 1, 2, 3]]


def test_shortest_path_matches_reference_and_first_k_path():
    points, edges = _two_storeys(10)
    graph = TGraph.ByMeshData(points, edges)
    source, target = 5, len(points) - 7
    path, cost = TGraph.ShortestPath(graph, source, target, returnCost=True, silent=True)
    _, expected = _dijkstra(_arcs(points, edges), source, target)
    assert cost == pytest.approx(expected, abs=1e-9)
    assert TGraph.ShortestPath(graph, source, target, useAStar=True, returnCost=True, silent=True)[1] == pytest.approx(expected, abs=1e-9)
    assert _ksp(graph, source, target, 1)[0][2] == pytest.approx(expected, abs=1e-9)


def test_time_limited_result_is_a_sorted_prefix():
    points, edges = _lattice(12, True)
    graph = TGraph.ByMeshData(points, edges)
    info = TGraph.KShortestPaths(graph, 0, len(points) - 1, k=6, returnCost=True, returnInfo=True, timeLimit=0.0)
    costs = [c for _, c in info["paths"]]
    assert costs == sorted(costs)
    assert info["timedOut"] or len(costs) == 6
