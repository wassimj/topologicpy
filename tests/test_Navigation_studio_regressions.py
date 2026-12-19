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
Regressions found by building navigation graphs for Topologic Studio models.

References are independent of the code under test: node and edge counts of a
grid follow from the floor's dimensions, and a building whose floors are joined
by one staircase must give one connected graph.
"""
from pathlib import Path

import pytest

from topologicpy.Face import Face
from topologicpy.Navigation import Navigation
from topologicpy.TGraph import TGraph
from topologicpy.Vertex import Vertex

DATA = Path(__file__).parent / "data"


def rectangle(x, y, w, h, z=0.0):
    return Face.ByVertices([Vertex.ByCoordinates(a, b, z) for a, b in [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]])


def components(graph):
    vertices = TGraph.Vertices(graph)
    row = {v["index"]: i for i, v in enumerate(vertices)}
    parent = list(range(len(vertices)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for e in TGraph.Edges(graph):
        a, b = find(row[e["src"]]), find(row[e["dst"]])
        parent[a] = b
    return len({find(i) for i in range(len(vertices))})


def grid_edges(columns, rows, removed=()):
    """Side-sharing pairs of a columns x rows grid with some cells removed."""
    cells = {(c, r) for c in range(columns) for r in range(rows)} - set(removed)
    return sum(((c + 1, r) in cells) + ((c, r + 1) in cells) for c, r in cells)


def test_rectangular_floor_grid_counts():
    # 10 m x 6 m at 0.5 m: 20 x 12 cells, joined along shared sides only.
    graph = Navigation.Graph(Navigation.ByFaces([rectangle(0, 0, 10, 6)]), spacing=0.5)
    assert len(TGraph.Vertices(graph)) == 240
    assert len(TGraph.Edges(graph)) == grid_edges(20, 12) == 448
    assert components(graph) == 1


def test_floor_with_courtyard_hole_grid_counts():
    # 10 m square with a 4 m square hole at (3,3): 400 - 64 cells remain.
    outer = [Vertex.ByCoordinates(*p, 0) for p in [(0, 0), (10, 0), (10, 10), (0, 10)]]
    hole = [Vertex.ByCoordinates(*p, 0) for p in [(3, 3), (3, 7), (7, 7), (7, 3)]]
    from topologicpy.Wire import Wire
    face = Face.ByWires(Wire.ByVertices(outer, close=True), [Wire.ByVertices(hole, close=True)])
    graph = Navigation.Graph(Navigation.ByFaces([face]), spacing=0.5)
    removed = [(c, r) for c in range(6, 14) for r in range(6, 14)]
    assert len(TGraph.Vertices(graph)) == 400 - 64
    assert len(TGraph.Edges(graph)) == grid_edges(20, 20, removed)
    assert components(graph) == 1


def two_storey_stair(riser=3.0 / 16):
    """Ground floor, 15 treads of 0.25 m going, upper floor at 16 risers."""
    going = 0.25
    ground = rectangle(0, 0, 4, 2, 0.0)
    top = 16 * riser
    start = 4 + 15 * going
    upper = rectangle(start, 0, 4, 2, top)
    treads = [rectangle(4 + k * going, 0, going, 2, (k + 1) * riser) for k in range(15)]
    model = Navigation.ByFaces([ground, upper], storeyIDs=["ground", "upper"],
                               storeys=[{"id": "ground", "name": "Ground", "elevation": 0.0},
                                        {"id": "upper", "name": "Upper", "elevation": top}])
    model.connectors = [Navigation.Stair(treads, storey="ground", source="stair", group="stair")]
    return model, top


def test_stair_with_riser_above_step_height_joins_storeys():
    # A 0.1875 m riser exceeds maxStepHeight (0.17) but not maxStairRiser
    # (0.35): the flight's first and last risers must join the two floors.
    model, top = two_storey_stair()
    graph = Navigation.Graph(model, spacing=0.5)
    assert components(graph) == 1
    kinds = [e["dictionary"]["kind"] for e in TGraph.Edges(graph)]
    assert kinds.count("stair") == 14
    assert kinds.count("attachment") == 2
    # Ground floor centre to upper floor centre exists through the flight.
    vertices = TGraph.Vertices(graph)
    a = min(range(len(vertices)), key=lambda i: Vertex.Distance(Vertex.ByCoordinates(*(vertices[i]["dictionary"][k] for k in "xyz")), Vertex.ByCoordinates(0.25, 0.75, 0)))
    b = min(range(len(vertices)), key=lambda i: Vertex.Distance(Vertex.ByCoordinates(*(vertices[i]["dictionary"][k] for k in "xyz")), Vertex.ByCoordinates(11.5, 0.75, top)))
    path = TGraph.ShortestPath(graph, vertices[a]["index"], vertices[b]["index"], silent=True)
    nodes = path[0] if isinstance(path, tuple) else path
    assert nodes and len(nodes) > 15


def test_stair_riser_above_stair_limit_stays_unjoined():
    # Risers of 0.4 m exceed maxStairRiser: nothing may join the floors.
    model, _ = two_storey_stair(riser=0.4)
    graph = Navigation.Graph(model, spacing=0.5)
    kinds = [e["dictionary"]["kind"] for e in TGraph.Edges(graph)]
    assert kinds.count("attachment") == 0
    assert components(graph) > 1


def test_courtyard_ring_is_one_component():
    pytest.importorskip("ifcopenshell")
    model = Navigation.ByIFCPath(DATA / "courtyard-ring.ifc")
    graph = Navigation.Graph(model, spacing=0.5)
    assert len(TGraph.Vertices(graph)) > 400
    assert components(graph) == 1


def test_one_failed_product_does_not_abort_ifc_navigation(monkeypatch):
    # One element whose geometry fails (as an opening Boolean does in NIBS
    # Office A) must not discard the building: it is skipped and reported.
    pytest.importorskip("ifcopenshell")
    from topologicpy.IFC import IFC
    original = IFC._model_mesh_data
    failed = []

    def flaky(model, entity, *args, **kwargs):
        if entity.type.startswith("IFCWALL") and not failed:
            failed.append(entity.id)
            raise ValueError("Could not construct IFC Boolean operand solid")
        return original(model, entity, *args, **kwargs)
    monkeypatch.setattr(IFC, "_model_mesh_data", staticmethod(flaky))
    model = Navigation.ByIFCPath(DATA / "courtyard-ring.ifc")
    assert failed
    assert [p["id"] for p in model.metadata["failedProducts"]] == failed
    graph = Navigation.Graph(model, spacing=0.5)
    assert len(TGraph.Vertices(graph)) > 400
