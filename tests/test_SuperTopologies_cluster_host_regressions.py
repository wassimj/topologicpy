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
Regression tests for Topology.SuperTopologies with a lightweight Cluster host.

A Cluster built with Cluster.ByTopologies has no native shape of its own, so
SuperTopologies answers through its compatibility fallback: a candidate matches
when its vertex keys include all of the query's. The fallback used to rebuild
every candidate and its vertex keys on every call, so a loop asking for the
super-topologies of every subtopology of a model was quadratic (an export of a
125-cell model took minutes). The candidates are now indexed once per host.

The answers must not change. They are compared with a reference that applies
the same rule by scanning the whole host. One test checks, through the private
cache attribute, that the index is built once and rebuilt when the Cluster's
members change; rename it here too if it is renamed in the backend.
"""

import pytest

from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.pythonocc_backend.topology import Topology as BackendTopology

pytestmark = pytest.mark.pythonocc_only

LEVELS = ["vertex", "edge", "wire", "face", "shell", "cell", "cellComplex"]
GETTERS = {
    "vertex": Topology.Vertices,
    "edge": Topology.Edges,
    "wire": Topology.Wires,
    "face": Topology.Faces,
    "shell": Topology.Shells,
    "cell": Topology.Cells,
    "cellComplex": Topology.CellComplexes,
}


def _key(vertex, digits=4):
    return tuple(round(c, digits) + 0.0 for c in Vertex.Coordinates(vertex, mantissa=9))


def _keys(topology):
    return {_key(v) for v in (Topology.Vertices(topology) or [])}


def _studio_like_cluster():
    """A CellComplex, two loose cells touching it without sharing faces, a loose face and edge."""
    cc = CellComplex.Prism(width=6, length=6, height=6, uSides=2, vSides=2, wSides=2)
    loose_a = Cell.Prism(origin=Vertex.ByCoordinates(4.5, -1.5, -1.5), width=3, length=3, height=3)
    loose_b = Cell.Prism(origin=Vertex.ByCoordinates(7.5, -1.5, -1.5), width=3, length=3, height=3)
    face = Face.Rectangle(origin=Vertex.ByCoordinates(0, 0, 5), width=2, length=2)
    edge = Edge.ByVertices(Vertex.ByCoordinates(-3, -3, 3), Vertex.ByCoordinates(-3, -3, 6))
    return Cluster.ByTopologies([cc, loose_a, loose_b, face, edge])


def _reference(source, host, target):
    """The fallback rule, applied by scanning every candidate in the host."""
    source_keys = _keys(source)
    return sorted(
        sorted(_keys(candidate))
        for candidate in (GETTERS[target](host) or [])
        if not Topology.IsSame(candidate, source) and source_keys <= _keys(candidate)
    )


@pytest.mark.parametrize("level", LEVELS[:-1])
def test_cluster_host_answers_match_the_vertex_containment_rule(level):
    cluster = _studio_like_cluster()
    sources = GETTERS[level](cluster) or []
    assert sources
    for target in LEVELS[LEVELS.index(level) + 1:]:
        for source in sources:
            found = Topology.SuperTopologies(source, hostTopology=cluster, topologyType=target, silent=True) or []
            assert sorted(sorted(_keys(t)) for t in found) == _reference(source, cluster, target), (level, target)


def test_touching_but_unshared_cells_are_still_found():
    cluster = _studio_like_cluster()
    loose_a = Topology.Cells(cluster)[-2]
    shared_side = [f for f in Topology.Faces(loose_a) if all(abs(Vertex.X(v) - 3.0) < 1e-6 for v in Topology.Vertices(f))]
    assert len(shared_side) == 1
    cells = Topology.SuperTopologies(shared_side[0], hostTopology=cluster, topologyType="cell", silent=True)
    assert len(cells) == 2          # loose_a itself and the complex cell it touches without sharing the face


def test_index_is_built_once_and_rebuilt_when_members_change():
    cluster = _studio_like_cluster()
    vertices = Topology.Vertices(cluster)
    for vertex in vertices[:10]:
        Topology.SuperTopologies(vertex, hostTopology=cluster, topologyType="edge", silent=True)
    cache = getattr(cluster, BackendTopology._VERTEX_KEY_INDEX_ATTR)
    first = cache["Edges"][1]
    for vertex in vertices[10:20]:
        Topology.SuperTopologies(vertex, hostTopology=cluster, topologyType="edge", silent=True)
    assert getattr(cluster, BackendTopology._VERTEX_KEY_INDEX_ATTR)["Edges"][1] is first

    extra = Edge.ByVertices(Vertex.ByCoordinates(20, 0, 0), Vertex.ByCoordinates(21, 0, 0))
    cluster.topologies.append(extra)
    end = Topology.Vertices(extra)[0]
    found = Topology.SuperTopologies(end, hostTopology=cluster, topologyType="edge", silent=True)
    assert getattr(cluster, BackendTopology._VERTEX_KEY_INDEX_ATTR)["Edges"][1] is not first
    assert len(found) == 1 and abs(Edge.Length(found[0]) - 1.0) < 1e-9
