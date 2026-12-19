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
Regression tests for Topology.UUID(deterministic=True).

1. Equal content must give the same UUID. Coordinates are rounded to 6 decimals
   before hashing, so a coordinate of -1e-8 becomes -0.0, which str() and
   json.dumps() write as "-0.0" although -0.0 == 0.0. Such a shape used to get a
   different UUID from the same shape at 0.0. The same applied to dictionary
   values of -0.0.
2. A deterministic UUID must not print anything. It used to print a
   "Dictionary.PythonDictionary - Warning" line for every sub-topology.
"""

from topologicpy.Cell import Cell
from topologicpy.Dictionary import Dictionary
from topologicpy.TGraph import TGraph
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _box():
    """A unit box with vertex coordinates at exactly 0 and 1."""
    return Cell.Prism(origin=Vertex.ByCoordinates(0.5, 0.5, 0.5))


def _uuid(topology):
    return Topology.UUID(topology, deterministic=True)


def test_uuid_ignores_the_sign_of_zero_in_coordinates():
    box = _box()
    nudged = Topology.Translate(box, -1e-8, 0, -1e-8)       # rounds to -0.0 at 6 decimals
    assert -0.0 in [c for v in Topology.Geometry(nudged, mantissa=6)["vertices"] for c in v]
    assert _uuid(nudged) == _uuid(box)


def test_uuid_still_changes_when_the_geometry_changes():
    box = _box()
    assert _uuid(box) == _uuid(_box())
    assert _uuid(Topology.Translate(box, 1e-3, 0, 0)) != _uuid(box)
    assert _uuid(Topology.Translate(box, -1e-3, 0, 0)) != _uuid(box)


def test_uuid_ignores_the_sign_of_zero_in_dictionary_values():
    def tagged(value):
        return Topology.SetDictionary(_box(), Dictionary.ByKeysValues(["offset"], [value]))

    assert _uuid(tagged(-0.0)) == _uuid(tagged(0.0))
    assert _uuid(tagged(1e-3)) != _uuid(tagged(0.0))


def test_graph_uuid_ignores_the_sign_of_zero_in_dictionary_values():
    def graph(value):
        g = TGraph.ByEdgeIndexPairs(2, [(0, 1)])
        return Topology.SetDictionary(g, Dictionary.ByKeysValues(["offset"], [value]))

    assert _uuid(graph(-0.0)) == _uuid(graph(0.0))
    assert _uuid(graph(1e-3)) != _uuid(graph(0.0))


def test_deterministic_uuid_prints_nothing(capsys):
    box = Topology.SetDictionary(_box(), Dictionary.ByKeysValues(["name"], ["box"]))
    capsys.readouterr()
    _uuid(box)
    assert capsys.readouterr().out == ""
