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
Regression tests for Topology.IsInstance's class table and the backend's
shape null check and hash.

IsInstance looks backend classes up once per backend instead of on every call;
its answers must equal isinstance against Core.Namespace for every type name,
in any letter case, and the table must follow a change of backend.
_is_null_shape and _shape_hash avoid a second attribute lookup; their answers
must not change.
"""

import pytest

from topologicpy.Aperture import Aperture
from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Core import Core
from topologicpy.Dictionary import Dictionary
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.TGraph import TGraph
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.Wire import Wire
from topologicpy.pythonocc_backend import attribute_manager as am

CLASS_NAMES = {
    "vertex": "Vertex", "edge": "Edge", "wire": "Wire", "face": "Face", "shell": "Shell",
    "cell": "Cell", "cellcomplex": "CellComplex", "cluster": "Cluster", "topology": "Topology",
    "dictionary": "Dictionary", "context": "Context",
}
OTHER_NAMES = ["aperture", "graph", "tgraph"]


def _objects():
    v = Vertex.ByCoordinates(0, 0, 0)
    e = Edge.ByVertices(v, Vertex.ByCoordinates(1, 0, 0))
    face = Face.Rectangle()
    cell = Cell.Prism()
    return [
        v, e, Wire.Rectangle(), face, Shell.ByFaces([face]), cell,
        CellComplex.Prism(uSides=2, vSides=1, wSides=1), Cluster.ByTopologies([v, cell]),
        Dictionary.ByKeysValues(["a"], [1]), TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 1]]),
        None, 5, "vertex", [v],
    ]


@pytest.mark.parametrize("name", sorted(CLASS_NAMES))
def test_class_types_match_isinstance_on_the_backend_class(name):
    cls = Core.Namespace(CLASS_NAMES[name])
    for spelling in (name, name.upper(), name.capitalize()):
        for obj in _objects():
            assert Topology.IsInstance(obj, spelling) == isinstance(obj, cls), (spelling, type(obj).__name__)


def test_other_types_keep_their_own_rules():
    g = TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 1]])
    v = Vertex.ByCoordinates(0, 0, 0)
    assert Topology.IsInstance(g, "TGraph") and Topology.IsInstance(g, "Graph")
    assert not Topology.IsInstance(v, "TGraph") and not Topology.IsInstance(v, "Graph")
    assert Topology.IsInstance(v, "Aperture") == Core.Aperture.IsAperture(v)


def test_invalid_type_names_return_none():
    v = Vertex.ByCoordinates(0, 0, 0)
    assert Topology.IsInstance(v, "notatype") is None
    assert Topology.IsInstance(v, 3) is None
    assert Topology.IsInstance(v, None) is None


def test_class_table_follows_a_change_of_backend(monkeypatch):
    class FakeBackend:
        Vertex = int

    assert not Topology.IsInstance(5, "Vertex")
    monkeypatch.setattr(Core, "_backend", FakeBackend())
    assert Topology.IsInstance(5, "Vertex")
    monkeypatch.undo()
    assert not Topology.IsInstance(5, "Vertex")
    assert Topology.IsInstance(Vertex.ByCoordinates(0, 0, 0), "Vertex")


# ---------------------------------------------------------------------------
# _is_null_shape and _shape_hash
# ---------------------------------------------------------------------------

class _NoIsNull:
    pass


class _RaisingIsNull:
    def IsNull(self):
        raise RuntimeError("broken")


class _Unhashable:
    __hash__ = None


def _reference_is_null(shape):
    if shape is None:
        return True
    if hasattr(shape, "IsNull"):
        try:
            return bool(shape.IsNull())
        except Exception:
            pass
    return False


def _reference_hash(shape):
    if _reference_is_null(shape):
        return None
    try:
        return hash(shape)
    except Exception:
        return id(shape)


def _shapes():
    from OCC.Core.TopoDS import TopoDS_Shape
    from topologicpy.pythonocc_backend.topology import _shape_from_topology
    return [None, TopoDS_Shape(), _shape_from_topology(Cell.Prism()), _shape_from_topology(Vertex.ByCoordinates(1, 2, 3)),
            _NoIsNull(), _RaisingIsNull(), _Unhashable(), 7, "text"]


def test_null_check_matches_the_previous_rule():
    for shape in _shapes():
        assert am._is_null_shape(shape) == _reference_is_null(shape), type(shape).__name__


def test_shape_hash_matches_the_previous_rule():
    for shape in _shapes():
        assert am._shape_hash(shape) == _reference_hash(shape), type(shape).__name__


def test_dictionaries_still_follow_their_shapes():
    cell = Cell.Prism()
    cell = Topology.SetDictionary(cell, Dictionary.ByKeysValues(["name"], ["room"]))
    again = Topology.Cells(Cluster.ByTopologies([cell]))[0]
    assert Dictionary.ValueAtKey(Topology.Dictionary(again), "name") == "room"
