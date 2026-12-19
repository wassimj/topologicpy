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
Regression tests for dictionaries on sub-topologies surviving a JSON round trip.

Topology.JSONString / Topology.ExportToJSON write a dictionary for every
sub-topology. Topology.ByJSONString / Topology.ByJSONPath must restore those
dictionaries on the matching sub-topologies of the imported topology. The
imported sub-topologies are matched to the originals by geometry (their set of
vertex coordinates), not by order.
"""

import pytest

from topologicpy.Vertex import Vertex
from topologicpy.Shell import Shell
from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Topology import Topology
from topologicpy.Dictionary import Dictionary


SUBTOPOLOGY_GETTERS = {
    "cell": Topology.Cells,
    "face": Topology.Faces,
    "edge": Topology.Edges,
}


def _geometry_key(topology):
    vertices = Topology.Vertices(topology, silent=True) or []
    return frozenset(tuple(round(c, 4) for c in Vertex.Coordinates(v)) for v in vertices)


def _subtopologies(topology, kind):
    return SUBTOPOLOGY_GETTERS[kind](topology, silent=True) or []


def _tag(topology, kinds):
    expected = {}
    for kind in kinds:
        expected[kind] = {}
        for i, sub in enumerate(_subtopologies(topology, kind)):
            value = f"{kind}{i}"
            Topology.SetDictionary(sub, Dictionary.ByKeysValues(["label"], [value]), silent=True)
            expected[kind][_geometry_key(sub)] = value
    return expected


def _assert_restored(imported, expected):
    for kind, values_by_key in expected.items():
        subs = _subtopologies(imported, kind)
        assert len(subs) == len(values_by_key), kind
        restored = {}
        for sub in subs:
            restored[_geometry_key(sub)] = Dictionary.ValueAtKey(Topology.Dictionary(sub), "label", silent=True)
        assert restored == values_by_key, kind


def _round_trip(topology):
    string = Topology.JSONString(topology)
    imported = Topology.ByJSONString(string, silent=True)
    assert isinstance(imported, list) and len(imported) == 1
    return imported[0]


def test_cellcomplex_cell_face_and_edge_dictionaries_survive_json_round_trip():
    cc = CellComplex.Prism(uSides=2)
    expected = _tag(cc, ["cell", "face", "edge"])
    Topology.SetDictionary(cc, Dictionary.ByKeysValues(["name"], ["complex"]), silent=True)

    imported = _round_trip(cc)

    assert Topology.IsInstance(imported, "CellComplex")
    assert Dictionary.ValueAtKey(Topology.Dictionary(imported), "name", silent=True) == "complex"
    _assert_restored(imported, expected)


def test_cell_face_dictionaries_survive_json_round_trip():
    cell = Cell.Prism()
    expected = _tag(cell, ["face", "edge"])

    imported = _round_trip(cell)

    assert Topology.IsInstance(imported, "Cell")
    _assert_restored(imported, expected)


def test_shell_face_dictionaries_survive_json_round_trip():
    shell = Shell.Rectangle(uSides=2, vSides=2)
    expected = _tag(shell, ["face", "edge"])

    imported = _round_trip(shell)

    assert Topology.IsInstance(imported, "Shell")
    _assert_restored(imported, expected)


def test_cluster_member_face_dictionaries_survive_json_round_trip():
    cluster = Cluster.ByTopologies([
        Cell.Prism(),
        Cell.Prism(origin=Vertex.ByCoordinates(5, 0, 0)),
    ])
    expected = _tag(cluster, ["cell", "face"])

    imported = _round_trip(cluster)

    assert Topology.IsInstance(imported, "Cluster")
    _assert_restored(imported, expected)


def test_cellcomplex_dictionaries_survive_json_file_round_trip(tmp_path):
    cc = CellComplex.Prism(uSides=2)
    expected = _tag(cc, ["cell", "face"])
    path = tmp_path / "cellcomplex.json"

    assert Topology.ExportToJSON(cc, str(path), overwrite=True, silent=True) is True
    imported = Topology.ByJSONPath(str(path), silent=True)

    assert isinstance(imported, list) and len(imported) == 1
    _assert_restored(imported[0], expected)


def test_untagged_subtopologies_do_not_gain_user_keys():
    cc = CellComplex.Prism(uSides=2)
    first_cell = _subtopologies(cc, "cell")[0]
    Topology.SetDictionary(first_cell, Dictionary.ByKeysValues(["label"], ["only"]), silent=True)
    tagged_key = _geometry_key(first_cell)

    imported = _round_trip(cc)

    for cell in _subtopologies(imported, "cell"):
        value = Dictionary.ValueAtKey(Topology.Dictionary(cell), "label", silent=True)
        assert value == ("only" if _geometry_key(cell) == tagged_key else None)
    for face in _subtopologies(imported, "face"):
        assert Dictionary.ValueAtKey(Topology.Dictionary(face), "label", silent=True) is None
