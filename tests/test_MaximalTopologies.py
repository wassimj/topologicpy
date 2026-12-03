# Copyright (C) 2026
# Wassim Jabi
"""Regression tests for maximal topology aggregation (public API only)."""
import pytest

from topologicpy.Cell import Cell
from topologicpy.Cluster import Cluster
from topologicpy.Dictionary import Dictionary
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Provenance import Provenance
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.Wire import Wire

TOL = 1e-4


def v(x, y, z=0):
    return Vertex.ByCoordinates(x, y, z)


def edge(a, b):
    return Edge.ByVertices([v(*a), v(*b)])


def face(points):
    return Face.ByVertices([v(*p) for p in points])


def square(x, y=0):
    return face([(x, y), (x+1, y), (x+1, y+1), (x, y+1)])


def cube(x, y=0, z=0):
    return Topology.Translate(Cell.Prism(width=1, length=1, height=1), x, y, z)


def cluster(items):
    result = Cluster.ByTopologies(items, transferDictionaries=False)
    assert Topology.IsInstance(result, 'Cluster')
    return result


def tag(t, **data):
    result = Topology.SetDictionary(t, Dictionary.ByKeysValues(list(data), list(data.values())))
    assert result is not None
    return result


def value(t, key):
    return Dictionary.ValueAtKey(Topology.Dictionary(t), key)


def same(a, b):
    return a is not None and b is not None and Topology.IsSame(a, b, silent=True)


def source_index(t, sources):
    matches = [i for i, s in enumerate(sources) if same(t, s)]
    assert len(matches) == 1, 'Expected exactly one original source identity'
    return matches[0]


def measure(t, kind):
    if kind == 'Edge':
        return Edge.Length(t)
    if kind == 'Wire':
        return sum(Edge.Length(e) for e in Topology.Edges(t))
    if kind == 'Face':
        return Face.Area(t)
    if kind == 'Shell':
        return sum(Face.Area(f) for f in Topology.Faces(t))
    return Cell.Volume(t)


# Use three adjacent unit fragments, with independently known measures.
@pytest.fixture(params=['Edges', 'Wires', 'Faces', 'Shells', 'Cells'])
def family(request):
    name = request.param
    if name in ('Edges', 'Wires'):
        sources = [edge((i, 0), (i+1, 0)) for i in range(3)]
        source_kind = 'Edge'
    elif name in ('Faces', 'Shells'):
        sources = [square(i) for i in range(3)]
        source_kind = 'Face'
    else:
        sources = [cube(i) for i in range(3)]
        source_kind = 'Cell'
    sources = [tag(s, id=i, group='A' if i < 2 else 'B', level=1, rank=i) for i, s in enumerate(sources)]
    return getattr(Topology, 'Maximal'+name), sources, source_kind, name[:-1] if name != 'Shells' else 'Shell'


def verify(operator, sources, source_kind, kind, expected, **kwargs):
    root = cluster(sources)
    result, provenance = operator(root, returnProvenance=True, tolerance=TOL, **kwargs)
    assert isinstance(result, list)
    assert isinstance(provenance, Provenance) and provenance.supported
    assert len(result) == len(expected)
    assert len(provenance.Records()) == len(sources)
    groups = []
    for t in result:
        assert Topology.IsInstance(t, kind)
        contents = Topology.Contents(t, silent=True) or []
        if any(same(t, s) for s in sources):
            assert not any(same(t, c) for c in contents), 'Self-referential contents'
            assert not contents
            contents = [t]
        group = tuple(sorted(source_index(c, sources) for c in contents))
        groups.append(group)
        origins = provenance.Origins(t)
        assert sorted(source_index(r['source'], sources) for r in origins) == list(group)
        for r in origins:
            expected_relation = ('unchanged' if same(r['source'], t) else
                                 'modified' if source_kind == kind else 'generated')
            assert r['relation'] == expected_relation
        for i in group:
            descendants = provenance.Descendants(sources[i])
            assert len(descendants) == 1
            assert same(descendants[0]['result'], t)
        assert measure(t, kind) == pytest.approx(sum(measure(sources[i], source_kind) for i in group), abs=TOL)
    assert sorted(groups) == sorted(tuple(sorted(g)) for g in expected)
    return result


@pytest.mark.parametrize('constraint,expected', [
    ({}, [(0, 1, 2)]),
    ({'key': 'group'}, [(0, 1), (2,)]),
    ({'key': ['group', 'level']}, [(0, 1), (2,)]),
    ({'key': ('group', 'level')}, [(0, 1), (2,)]),
    ({'key': 'missing'}, [(0,), (1,), (2,)]),
    ({'predicate': lambda a,b: value(a,'group') == value(b,'group')}, [(0, 1), (2,)]),
    ({'key': 'group', 'predicate': lambda a,b: False}, [(0,), (1,), (2,)]),
])
def test_maximal_semantics_and_provenance(family, constraint, expected):
    operator, sources, source_kind, kind = family
    verify(operator, sources, source_kind, kind, expected, transferDictionaries=False, **constraint)
    assert [value(s, 'id') for s in sources] == [0, 1, 2]
    assert [measure(s, source_kind) for s in sources] == pytest.approx([1, 1, 1], abs=TOL)


def test_complete_link_nontransitive_predicate(family):
    operator, sources, source_kind, kind = family
    result = operator(cluster(sources), predicate=lambda a,b: abs(value(a,'rank')-value(b,'rank')) <= 1)
    assert isinstance(result, list) and len(result) == 2
    groups = []
    for t in result:
        members = Topology.Contents(t) or [t]
        group = sorted(source_index(s, sources) for s in members)
        assert max(group)-min(group) <= 1
        groups.extend(group)
    assert sorted(groups) == [0, 1, 2]


def test_transfer_dictionaries(family):
    operator, sources, source_kind, kind = family
    result = verify(operator, sources, source_kind, kind, [(0,1),(2,)], key='group', transferDictionaries=True)
    merged = next(t for t in result if len(Topology.Contents(t) or []) == 2)
    assert value(merged, 'group') == 'A'
    assert value(merged, 'level') == 1
    assert [value(s, 'id') for s in sources] == [0,1,2]


def test_edges_branch_and_disconnected():
    sources = [edge((i,0),(i+1,0)) for i in range(3)]
    sources += [edge((1,0),(1,1)), edge((5,0),(6,0))]
    result = verify(Topology.MaximalEdges, sources, 'Edge', 'Edge', [(0,1,2),(3,),(4,)])
    assert sorted(Edge.Length(e) for e in result) == pytest.approx([1,1,3], abs=TOL)


def test_wire_closed_loop():
    points = [(0,0),(1,0),(2,0),(2,1),(0,1),(0,0)]
    sources = [edge(a,b) for a,b in zip(points,points[1:])]
    result = verify(Topology.MaximalWires, sources, 'Edge', 'Wire', [tuple(range(5))])
    assert Wire.IsClosed(result[0])
    assert len(Topology.Edges(result[0])) == 4


def test_face_singleton_boundary_cleanup():
    source = face([(0,0),(1,0),(2,0),(2,1),(0,1)])
    assert len(Topology.Edges(source)) == 5
    result, provenance = Topology.MaximalFaces(source, returnProvenance=True)
    assert len(result) == 1
    assert len(Topology.Edges(result[0])) == 4
    assert Face.Area(result[0]) == pytest.approx(2, abs=TOL)
    assert len(Topology.Contents(result[0])) == 1
    assert same(Topology.Contents(result[0])[0], source)
    assert provenance.Origins(result[0])[0]['relation'] == 'modified'
    assert len(Topology.Edges(source)) == 5


def test_disconnected_faces_and_offset_edges():
    faces = [square(0), square(3)]
    verify(Topology.MaximalFaces, faces, 'Face', 'Face', [(0,), (1,)])
    edges = [edge((0,0),(1,0)), edge((1,1),(2,1))]
    verify(Topology.MaximalEdges, edges, 'Edge', 'Edge', [(0,), (1,)])


def test_shell_genuine_fold():
    sources = [square(0), face([(0,0,0),(1,0,0),(1,0,1),(0,0,1)])]
    verify(Topology.MaximalShells, sources, 'Face', 'Shell', [(0,), (1,)], angularTolerance=10)
    result = verify(Topology.MaximalShells, sources, 'Face', 'Shell', [(0,1)], angularTolerance=95)
    assert len(Topology.Faces(result[0])) == 2


def test_cells_semantic_seam_removal():
    sources = [tag(cube(x,y), function='A' if y==0 else 'B') for y in range(2) for x in range(2)]
    result = verify(Topology.MaximalCells, sources, 'Cell', 'Cell', [(0,1),(2,3)], key='function', transferDictionaries=True)
    for t in result:
        assert Cell.Volume(t) == pytest.approx(2, abs=TOL)
        assert len(Topology.Faces(t)) == 6
        assert len(Topology.Edges(t)) == 12
        assert len(Topology.Vertices(t)) == 8
    unrestricted = verify(Topology.MaximalCells, sources, 'Cell', 'Cell', [(0,1,2,3)])
    assert len(Topology.Faces(unrestricted[0])) == 6


def test_cells_edge_contact_is_not_face_adjacency():
    verify(Topology.MaximalCells, [cube(0),cube(1,1)], 'Cell', 'Cell', [(0,), (1,)])


def test_provenance_composition(family):
    operator, sources, source_kind, kind = family
    result, p = operator(cluster(sources), returnProvenance=True)
    assert len(result) == 1
    moved, translation = Topology.Translate(result[0], x=4, y=2, z=1, returnProvenance=True)
    composed = Provenance.Compose(p, translation)
    assert composed.supported
    assert sorted(source_index(r['source'], sources) for r in composed.Origins(moved)) == [0,1,2]
    for s in sources:
        descendants = composed.Descendants(s)
        assert len(descendants) == 1 and same(descendants[0]['result'], moved)
    assert measure(moved, kind) == pytest.approx(3, abs=TOL)


@pytest.mark.parametrize('name', ['Edges','Wires','Faces','Shells','Cells'])
def test_invalid_input(name):
    operator = getattr(Topology, 'Maximal'+name)
    assert operator(None, silent=True) is None
    result, provenance = operator(None, returnProvenance=True, silent=True)
    assert result is None and not provenance.supported
