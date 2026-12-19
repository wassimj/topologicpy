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
Regression tests for TGraph routing and JSON import as used by a web backend.

References are independent of the code under test: hand-computed Euclidean
lengths, an exhaustive enumeration of simple paths, and the coordinates
written into the JSON record.
"""

import json
import math

from topologicpy.TGraph import TGraph
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _simple_path_costs(n, pairs, weight):
    """All simple 0 -> n-1 path costs of an undirected graph, sorted."""
    adjacency = {i: [] for i in range(n)}
    for index, (a, b) in enumerate(pairs):
        adjacency[a].append((b, index))
        adjacency[b].append((a, index))
    costs = []

    def visit(u, seen, cost):
        if u == n - 1:
            costs.append(cost)
            return
        for v, index in adjacency[u]:
            w = weight(index)
            if v not in seen and math.isfinite(w):
                visit(v, seen | {v}, cost + w)

    visit(0, {0}, 0.0)
    return sorted(costs)


def test_k_shortest_paths_treat_infinite_cost_as_impassable_like_shortest_path():
    # Triangle 0-1-2 whose direct edge 0-2 (index 2) has infinite cost, as a
    # hazard weight does when a temperature is infinite.
    points = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    pairs = [[0, 1], [1, 2], [0, 2]]
    g = TGraph.ByMeshData(points, pairs)

    def cost(edge):
        return math.inf if edge["index"] == 2 else 5.0

    expected = _simple_path_costs(3, pairs, lambda i: math.inf if i == 2 else 5.0)
    assert expected == [10.0]

    single = TGraph.ShortestPath(g, 0, 2, edgeCostFunc=cost, returnCost=True, silent=True)
    assert single == ([0, 1, 2], 10.0)

    paths = TGraph.KShortestPaths(g, 0, 2, k=3, edgeCostFunc=cost, returnCost=True, silent=True)
    assert paths == [([0, 1, 2], 10.0)]


def test_k_shortest_paths_still_reject_negative_and_nan_costs():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 1]])
    for bad in (-1.0, math.nan):
        try:
            TGraph.KShortestPaths(g, 0, 1, edgeCostFunc=lambda e, b=bad: b)
        except ValueError:
            continue
        raise AssertionError(f"cost {bad!r} was accepted")


def test_k_shortest_paths_default_edge_keys_use_geometric_length():
    # s=0 .. t=4. Route A, 0-1-4, has two edges but is long (2 * sqrt(104)).
    # Route B, 0-2-3-4, has three edges but is only 4 long.
    points = [[0, 0, 0], [2, 10, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]]
    pairs = [[0, 1], [1, 4], [0, 2], [2, 3], [3, 4]]
    lengths = [math.dist(points[a], points[b]) for a, b in pairs]
    expected = _simple_path_costs(5, pairs, lambda i: lengths[i])
    assert expected[0] == 4.0 and abs(expected[1] - 2 * math.sqrt(104)) < 1e-12

    g = TGraph.ByMeshData(points, pairs)
    for key in (None, "", "Distance", "Metric", "Length"):
        single = TGraph.ShortestPath(g, 0, 4, edgeKey=key, returnCost=True, silent=True)
        assert single[0] == [0, 2, 3, 4] and abs(single[-1] - 4.0) < 1e-9, key
        paths = TGraph.KShortestPaths(g, 0, 4, k=5, edgeKey=key, returnCost=True, silent=True)
        assert [p[0] for p in paths] == [[0, 2, 3, 4], [0, 1, 4]], key
        assert all(abs(p[-1] - c) < 1e-9 for p, c in zip(paths, expected)), key


def test_by_json_dictionary_accepts_a_single_record_dictionary():
    record = json.loads(Topology.JSONString(Vertex.ByCoordinates(1, 2, 3)))[0]
    assert isinstance(record, dict) and record["coordinates"] == [1, 2, 3]

    result = Topology.ByJSONDictionary(record, silent=True)
    assert isinstance(result, list) and len(result) == 1
    assert Topology.IsInstance(result[0], "Vertex")
    assert Vertex.Coordinates(result[0]) == [1, 2, 3]


def test_by_json_dictionary_single_record_matches_list_of_one():
    record = json.loads(Topology.JSONString(Vertex.ByCoordinates(-4, 0.5, 9)))[0]
    one = Topology.ByJSONDictionary(record, silent=True)
    listed = Topology.ByJSONDictionary([record], silent=True)
    assert [Vertex.Coordinates(v) for v in one] == [Vertex.Coordinates(v) for v in listed] == [[-4, 0.5, 9]]
