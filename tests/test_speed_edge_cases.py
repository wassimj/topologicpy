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
Edge cases for the speed-ups in #114 and #115: threads sharing caches,
unusual edgeCosts, cache invalidation, ByMeshData input, contents transfer and
JSON export of clusters.

A web server runs TopologicPy from several threads, so every cache added
(valid solids, routing structure, wrapper identifiers) is exercised
concurrently and compared with a serial run.
"""

import copy
import json
import math
import random
import threading

import pytest

from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Dictionary import Dictionary
from topologicpy.TGraph import TGraph
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.pythonocc_backend import occ_utils


def _run_threads(worker, count=8):
    errors, results = [], [None] * count

    def run(i):
        try:
            results[i] = worker(i)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    return results


def _grid(side=8):
    points = [[float(i), float(j), 0.0] for i in range(side) for j in range(side)]
    edges = []
    for i in range(side):
        for j in range(side):
            for di, dj in ((1, 0), (0, 1), (1, 1)):
                a, b = i + di, j + dj
                if a < side and b < side:
                    edges.append([i * side + j, a * side + b])
    return TGraph.ByMeshData(points, edges, ontology=False), len(edges)


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

def test_threads_reading_new_identifiers_agree():
    wrappers = [Vertex.ByCoordinates(i, 0, 0) for i in range(300)]
    seen = _run_threads(lambda _: [w._uuid for w in wrappers], count=12)
    assert all(ids == seen[0] for ids in seen)
    assert len(set(seen[0])) == len(wrappers)


def test_identifier_set_to_none_is_made_again_on_read():
    v = Vertex.ByCoordinates(0, 0, 0)
    first = v._uuid
    v._uuid = None
    second = v._uuid
    assert isinstance(second, str) and second != first


def test_threads_reading_cells_with_a_tiny_valid_solid_cache(monkeypatch):
    monkeypatch.setattr(occ_utils, "_VALID_SOLIDS_MAX", 2)
    occ_utils.clear_valid_solid_cache()
    cc = CellComplex.Prism(uSides=3, vSides=3, wSides=3)

    def worker(_):
        counts = []
        for _ in range(5):
            cells = Topology.Cells(cc)
            counts.append((len(cells), all(Topology.IsInstance(c, "Cell") for c in cells)))
        return counts

    for counts in _run_threads(worker):
        assert counts == [(27, True)] * 5
    occ_utils.clear_valid_solid_cache()


def test_threads_routing_on_one_graph_match_a_serial_run():
    g, m = _grid()
    rng = random.Random(3)
    costs = [rng.choice([1.0, 1.5, 2.0, math.inf]) for _ in range(m)]
    pairs = [(rng.randrange(64), rng.randrange(64)) for _ in range(12)]

    def answers(_=None):
        out = []
        for s, t in pairs:
            out.append(TGraph.ShortestPath(g, s, t, edgeCosts=costs, returnCost=True, silent=True))
            out.append(TGraph.ShortestPath(g, s, t, edgeFilter=lambda e: math.isfinite(costs[e["index"]]),
                                           returnCost=True, silent=True))
            out.append([c for _, c in TGraph.KShortestPaths(g, s, t, k=3, edgeCosts=costs, returnCost=True)])
        return out

    serial = answers()
    for result in _run_threads(answers):
        assert result == serial


# ---------------------------------------------------------------------------
# Unusual edgeCosts
# ---------------------------------------------------------------------------

def test_graph_without_edges():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [])
    assert TGraph.ShortestPath(g, 0, 1, edgeCosts=[], silent=True) is None
    assert TGraph.KShortestPaths(g, 0, 1, k=3, edgeCosts=[]) == []


def test_source_equals_target_and_unreachable_targets():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [5, 5, 0]], [[0, 1]])
    assert TGraph.ShortestPath(g, 0, 0, edgeCosts=[1.0], returnCost=True) == ([0], 0.0)
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=[1.0], silent=True) is None
    assert TGraph.KShortestPaths(g, 0, 2, k=2, edgeCosts=[1.0]) == []
    assert TGraph.ShortestPath(g, 0, 1, edgeCosts=[math.inf], silent=True) is None
    assert TGraph.KShortestPaths(g, 0, 1, k=2, edgeCosts=[math.inf]) == []


@pytest.mark.parametrize("costs", [[-0.0, 1.0], [0.0, 0.0], [1e300, 1e300], [1, 2], [True, True]])
def test_unusual_but_valid_cost_values(costs):
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    path, cost = TGraph.ShortestPath(g, 0, 2, edgeCosts=costs, returnCost=True)
    assert path == [0, 1, 2]
    assert cost == pytest.approx(float(costs[0]) + float(costs[1]))
    assert TGraph.KShortestPaths(g, 0, 2, k=1, edgeCosts=costs, returnCost=True)[0][1] == pytest.approx(cost)


def test_float32_and_longer_arrays_are_accepted():
    np = pytest.importorskip("numpy")
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=np.asarray([1, 2], dtype=np.float32)) == [0, 1, 2]
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=[1.0, 2.0, 99.0, float("nan")]) == [0, 1, 2]


def test_removed_edges_need_no_cost():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 2, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    g.RemoveEdge(3, silent=True)
    # Only edges 0..2 are active: a cost array that stops there is enough,
    # and a NaN in a removed edge's slot does not matter.
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=[1.0, 1.0, 1.0]) == [0, 1, 2]
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=[5.0, 5.0, 1.0, float("nan")], returnCost=True) == ([0, 1, 2], 10.0)


def test_removed_vertices_with_edge_costs():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 2, 0]], [[0, 1], [1, 2], [0, 3], [3, 2]])
    g.RemoveVertex(1, silent=True)
    assert TGraph.ShortestPath(g, 0, 2, edgeCosts=[1.0] * 4, returnCost=True) == ([0, 3, 2], 2.0)
    assert TGraph.KShortestPaths(g, 0, 2, k=3, edgeCosts=[1.0] * 4) == [[0, 3, 2]]


def test_directed_modes_follow_edge_direction():
    g = TGraph(directed=True)
    for x in range(3):
        g.AddVertex(dictionary={"x": float(x), "y": 0.0, "z": 0.0})
    g.AddEdge(0, 1, silent=True)
    g.AddEdge(1, 2, silent=True)
    costs = [1.0, 1.0]
    assert TGraph.ShortestPath(g, 0, 2, mode="out", edgeCosts=costs) == [0, 1, 2]
    assert TGraph.ShortestPath(g, 2, 0, mode="out", edgeCosts=costs, silent=True) is None
    assert TGraph.ShortestPath(g, 2, 0, mode="in", edgeCosts=costs) == [2, 1, 0]
    assert TGraph.ShortestPath(g, 2, 0, mode="all", edgeCosts=costs) == [2, 1, 0]
    assert TGraph.KShortestPaths(g, 2, 0, k=2, mode="in", edgeCosts=costs) == [[2, 1, 0]]


def test_k_of_zero_and_one():
    g, m = _grid(5)
    costs = [1.0] * m
    assert TGraph.KShortestPaths(g, 0, 24, k=0, edgeCosts=costs) == []
    one = TGraph.KShortestPaths(g, 0, 24, k=1, edgeCosts=costs, returnCost=True)
    assert one[0][1] == pytest.approx(TGraph.ShortestPath(g, 0, 24, edgeCosts=costs, returnCost=True)[1])


# ---------------------------------------------------------------------------
# Cache invalidation
# ---------------------------------------------------------------------------

def test_record_lists_replaced_wholesale_are_seen():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]])
    assert TGraph.ShortestPath(g, 0, 2) == [0, 1, 2]
    other = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 2]])
    g._vertices, g._edges = other._vertices, other._edges
    g._out_edges, g._in_edges = other._out_edges, other._in_edges
    g._incident_edges, g._edge_lookup = other._incident_edges, other._edge_lookup
    assert TGraph.ShortestPath(g, 0, 2) == [0, 2]


def test_many_edits_between_calls():
    g = TGraph.ByMeshData([[float(i), 0, 0] for i in range(6)], [[i, i + 1] for i in range(5)])
    for step in range(5):
        assert TGraph.ShortestPath(g, 0, 5) == [0] + list(range(1, 6))[: 5]
        shortcut = g.AddEdge(0, 5, silent=True)
        assert TGraph.ShortestPath(g, 0, 5) == [0, 5]
        g.RemoveEdge(shortcut, silent=True)


# ---------------------------------------------------------------------------
# ByMeshData input
# ---------------------------------------------------------------------------

def test_by_mesh_data_with_empty_and_boundary_input():
    empty = TGraph.ByMeshData([], [])
    assert TGraph.Order(empty) == 0 and TGraph.Size(empty) == 0
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 2], [-1, 0], [0, 1], [1.0, 0.0]])
    assert TGraph.Size(g) == 2  # out-of-range and negative indices are dropped
    assert TGraph.ShortestPath(g, 0, 1) == [0, 1]


# ---------------------------------------------------------------------------
# Contents and JSON export
# ---------------------------------------------------------------------------

def test_content_on_a_vertex_of_a_cell_moves_with_it():
    cell = Cell.Prism()
    corner = Topology.Vertices(cell)[0]
    marker = Vertex.ByCoordinates(*Vertex.Coordinates(corner))  # a content of that vertex
    cell = Topology.AddContent(cell, [marker], subTopologyType="vertex", silent=True)
    assert sum(len(Topology.Contents(v) or []) for v in Topology.Vertices(cell)) == 1
    moved = Topology.Translate(cell, 10, 0, 0)
    found = [c for v in Topology.Vertices(moved) for c in (Topology.Contents(v) or [])]
    assert len(found) == 1
    assert Vertex.Coordinates(found[0])[0] == pytest.approx(Vertex.Coordinates(marker)[0] + 10)


def test_json_export_of_deeply_nested_and_empty_clusters():
    a, b = Cell.Prism(), Topology.Translate(Cell.Prism(), 3, 0, 0)
    deep = Cluster.ByTopologies([Cluster.ByTopologies([Cluster.ByTopologies([a]), b])])
    records = json.loads(Topology.JSONString(deep))
    top = [r for r in records if r["dictionary"].get("toplevel") in (1, True)]
    assert sorted(r["type"] for r in top) == ["Cell", "Cell"]
    assert "__cluster__" not in (Dictionary.Keys(Topology.Dictionary(a)) or [])
    back = Topology.ByJSONDictionary(records, silent=True)
    assert len(Topology.Cells(back[0])) == 2


# ---------------------------------------------------------------------------
# The races, forced: thread switches are rare under the GIL, so the stress
# tests above seldom hit them. These recreate the bad interleavings directly.
# ---------------------------------------------------------------------------

def test_a_failing_valid_solid_cache_never_makes_a_valid_solid_invalid(monkeypatch):
    from topologicpy.pythonocc_backend.topology import _shape_from_topology
    shape = _shape_from_topology(Cell.Prism())

    def broken(*args, **kwargs):
        raise RuntimeError("cache changed by another thread")

    monkeypatch.setattr(occ_utils, "_known_valid_solid", broken)
    monkeypatch.setattr(occ_utils, "_remember_valid_solid", broken)
    assert occ_utils.is_valid_occ_solid(shape)
    assert Topology.IsInstance(Topology.Cells(CellComplex.Prism(uSides=2, vSides=1, wSides=1))[0], "Cell")


def test_the_first_stored_identifier_wins(monkeypatch):
    from topologicpy.pythonocc_backend import topology as backend
    v = Vertex.ByCoordinates(0, 0, 0)

    def another_thread_got_there_first():
        v.__dict__["_uuid_value"] = "stored-by-another-thread"
        return "made-by-this-thread"

    monkeypatch.setattr(backend, "_new_uuid", another_thread_got_there_first)
    assert v._uuid == "stored-by-another-thread"
    assert v._uuid == "stored-by-another-thread"
