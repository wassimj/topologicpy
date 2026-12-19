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
Regression tests for Topology.JSONString on clusters.

The cluster key used to rebuild a cluster on import belongs on the exported
records only, not in the dictionaries of the caller's topologies. Members of a
nested cluster are exported once each.
"""

import json

from topologicpy.Cell import Cell
from topologicpy.Cluster import Cluster
from topologicpy.Dictionary import Dictionary
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _nested_cluster():
    a = Cell.Prism()
    a = Topology.SetDictionary(a, Dictionary.ByKeysValues(["name"], ["a"]))
    b = Topology.Translate(Cell.Prism(), 5, 0, 0)
    v = Vertex.ByCoordinates(9, 9, 9)
    inner = Cluster.ByTopologies([a, b])
    return a, b, v, Cluster.ByTopologies([inner, v])


def _top_level(records):
    return [r for r in records if r["dictionary"].get("toplevel") in (1, True)]


def test_export_leaves_member_dictionaries_without_the_cluster_key():
    a, b, v, outer = _nested_cluster()
    Topology.JSONString(outer)
    for member in (a, b, v):
        keys = Dictionary.Keys(Topology.Dictionary(member)) or []
        assert "__cluster__" not in keys
    assert Dictionary.ValueAtKey(Topology.Dictionary(a), "name") == "a"


def test_nested_cluster_members_are_exported_once():
    _, _, _, outer = _nested_cluster()
    records = json.loads(Topology.JSONString(outer))
    top = _top_level(records)
    assert sorted(r["type"] for r in top) == ["Cell", "Cell", "Vertex"]
    assert len({r["dictionary"]["__cluster__"] for r in top}) == 1
    # Two prisms (8 vertices, 12 edges, 6 wires, 6 faces, 1 shell, 1 cell)
    # and one vertex.
    assert len(records) == 2 * 34 + 1
    # Exporting again gives the same records.
    assert len(json.loads(Topology.JSONString(outer))) == len(records)


def test_nested_cluster_round_trip():
    _, _, _, outer = _nested_cluster()
    back = Topology.ByJSONDictionary(json.loads(Topology.JSONString(outer)), silent=True)
    assert len(back) == 1
    cluster = back[0]
    assert Topology.IsInstance(cluster, "Cluster")
    assert len(Topology.Cells(cluster)) == 2
    assert len(Topology.Vertices(cluster)) == 17
    names = [Dictionary.ValueAtKey(Topology.Dictionary(c), "name") for c in Topology.Cells(cluster)]
    assert "a" in names


def test_plain_list_export_has_no_cluster_key():
    cells = [Cell.Prism(), Topology.Translate(Cell.Prism(), 5, 0, 0)]
    top = _top_level(json.loads(Topology.JSONString(cells)))
    assert len(top) == 2
    assert all("__cluster__" not in r["dictionary"] for r in top)
