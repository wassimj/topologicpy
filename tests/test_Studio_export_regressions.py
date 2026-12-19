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
Regression tests for the dictionary-heavy export loop of Topologic Studio.

Studio's legacy export imports a TopologicPy JSON export with
Topology.ByJSONDictionary, puts the result in a Cluster, tags every subtopology
with a uid through Topology.SetDictionary and then, for every subtopology, reads
the uid of each of its super-topologies through Topology.Dictionary. Every
dictionary read copies the stored dictionary, so the copy is on the hot path.
The backend now copies the value types dictionaries are made of without
copy.deepcopy's generic protocol. The copies must stay as deep and as
independent as before: they are compared with copy.deepcopy itself, and the
export relations with a brute-force scan written here.
"""

import copy

import pytest

from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Dictionary import Dictionary
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.pythonocc_backend import attribute_manager
from topologicpy.pythonocc_backend.attributes import ListAttribute, StringAttribute
from topologicpy.pythonocc_backend.dictionary import Dictionary as BackendDictionary

pytestmark = pytest.mark.pythonocc_only


def _structure(value, seen=None):
    """A comparable description of a value: types, contents and aliasing."""
    if seen is None:
        seen = {}
    if isinstance(value, (type(None), bool, int, float, str)):
        return (type(value).__name__, value)
    if id(value) in seen:
        return ("ref", seen[id(value)])
    seen[id(value)] = len(seen)
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_structure(item, seen) for item in value])
    if isinstance(value, dict):
        return ("dict", [(k, _structure(v, seen)) for k, v in value.items()])
    return (type(value).__name__, _structure(vars(value), seen))


def _ids(value, found=None):
    """ids of every mutable object reachable from value."""
    if found is None:
        found = set()
    if isinstance(value, (type(None), bool, int, float, str, tuple)) and not isinstance(value, tuple):
        return found
    if id(value) in found:
        return found
    if not isinstance(value, tuple):
        found.add(id(value))
    items = value if isinstance(value, (list, tuple)) else (
        list(value.keys()) + list(value.values()) if isinstance(value, dict) else [vars(value)]
    )
    for item in items:
        _ids(item, found)
    return found


def _sample_values():
    shared = [StringAttribute("x"), 1]
    dictionary = BackendDictionary({
        "uid": StringAttribute("f1"),
        "n": 3,
        "area": 2.5,
        "none": None,
        "wires": ListAttribute([StringAttribute("w0"), StringAttribute("w1")]),
        "a": shared,
        "b": shared,
    })
    cyclic = [1, 2]
    cyclic.append(cyclic)
    return [
        dictionary,
        {"k": [1, {"n": (1, 2)}], "t": (1, [2])},
        cyclic,
        (1, "a", None),
        {},
    ]


@pytest.mark.parametrize("index", range(5))
def test_dictionary_copy_matches_deepcopy(index):
    value = _sample_values()[index]
    reference = copy.deepcopy(value)
    copied = attribute_manager._copy_value(value)

    assert _structure(copied) == _structure(reference)
    # As deep as deepcopy: no mutable object is shared with the original.
    assert not (_ids(copied) & _ids(value))


def test_dictionary_copy_keeps_aliasing_and_falls_back_for_other_types():
    value = _sample_values()[0]
    copied = attribute_manager._copy_value(value)
    assert copied._data["a"] is copied._data["b"]
    assert copied._data["a"] is not value._data["a"]

    class Custom:
        def __init__(self):
            self.items = [1]

    custom = {"c": Custom()}
    copied = attribute_manager._copy_value(custom)
    assert isinstance(copied["c"], Custom)
    assert copied["c"] is not custom["c"]
    assert copied["c"].items == [1] and copied["c"].items is not custom["c"].items


def test_topology_dictionary_reads_are_independent_copies():
    vertex = Vertex.ByCoordinates(1, 2, 3)
    values = ["v0", 7, 0.25, ["e0", "e1"], None]
    keys = ["uid", "n", "area", "edges", "none"]
    Topology.SetDictionary(vertex, Dictionary.ByKeysValues(keys, values))

    read = Topology.Dictionary(vertex)
    read = Dictionary.SetValueAtKey(read, "uid", "changed")
    edges = Dictionary.ValueAtKey(read, "edges")
    edges.append("mutated")

    again = Topology.Dictionary(vertex)
    for key, value in zip(keys, values):
        assert Dictionary.ValueAtKey(again, key) == value


def test_by_json_dictionary_accepts_a_single_record_dictionary():
    record = {
        "type": "Vertex",
        "uuid": "v-1",
        "coordinates": [1.0, 2.0, 3.0],
        "dictionary": {"toplevel": 1, "name": "a"},
    }

    result = Topology.ByJSONDictionary(record, silent=True)

    assert len(result) == 1
    assert Topology.IsInstance(result[0], "Vertex")
    assert Vertex.Coordinates(result[0]) == [1.0, 2.0, 3.0]
    assert Dictionary.ValueAtKey(Topology.Dictionary(result[0]), "name") == "a"


def _key(vertex):
    return tuple(round(c, 4) + 0.0 for c in Vertex.Coordinates(vertex, mantissa=9))


def test_studio_style_uid_relations_match_brute_force():
    """Studio's loop on a 2x2x1 CellComplex imported from its own JSON export."""
    source = CellComplex.Prism(width=2, length=2, height=1, uSides=2, vSides=2, wSides=1)
    payload = __import__("json").loads(Topology.JSONString([source]))
    cluster = Cluster.ByTopologies(Topology.ByJSONDictionary(payload, silent=True))

    levels = [
        ("v", Topology.Vertices), ("e", Topology.Edges), ("w", Topology.Wires),
        ("f", Topology.Faces), ("s", Topology.Shells), ("c", Topology.Cells),
        ("x", Topology.CellComplexes),
    ]
    members = {}
    for prefix, getter in levels:
        members[prefix] = getter(cluster)
        for i, item in enumerate(members[prefix]):
            d = Dictionary.SetValueAtKey(Topology.Dictionary(item), "uid", f"{prefix}{i}")
            Topology.SetDictionary(item, d)

    keys = {prefix: [{_key(v) for v in Topology.Vertices(t)} for t in items] for prefix, items in members.items()}
    assert [len(members[p]) for p, _ in levels] == [18, 33, 20, 20, 4, 4, 1]

    names = {"e": "edge", "w": "wire", "f": "face", "s": "shell", "c": "cell", "x": "cellComplex"}
    order = [p for p, _ in levels]
    for low_index, low in enumerate(order[:-1]):
        for high in order[low_index + 1:]:
            for i, item in enumerate(members[low]):
                supers = Topology.SuperTopologies(item, hostTopology=cluster, topologyType=names[high])
                got = sorted(Dictionary.ValueAtKey(Topology.Dictionary(t), "uid") for t in supers)
                expected = sorted(
                    f"{high}{j}" for j, ks in enumerate(keys[high]) if keys[low][i] <= ks
                )
                assert got == expected, (low, i, high)
