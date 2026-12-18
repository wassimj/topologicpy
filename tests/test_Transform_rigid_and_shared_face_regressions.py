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
Regression tests for two Merge performance fixes.

1. Topology.Transform keeps elementary geometry for rigid matrices.

   BRepBuilderAPI_GTransform rewrites every surface and curve as a BSpline, even
   for a pure rotation. Face.Rectangle(direction=...) and Topology.Orient reach
   Topology.Transform, and CellComplex.Prism slices with such rectangles, so the
   flat internal faces of a prism grid became BSplines and every later Boolean
   had to intersect BSplines instead of planes. A rotation plus a translation
   now goes through BRepBuilderAPI_Transform. Scaling, shear and mirroring are
   not rigid and stay on the general path.

2. _solids_share_face walks the faces once instead of comparing every pair of
   solids. The answer must not change.

No test here asserts a duration. They assert the geometry and the answers.

Most tests use the public API. A few call private backend helpers on purpose,
as contracts for the two changes themselves: _solids_share_face is checked
against the original all-pairs algorithm, and Topology._rigid_trsf_or_none is
checked to accept rotations plus translations only. Rename those helpers here
too if they are renamed in the backend.
"""

import itertools
import math

import pytest

from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Cluster import Cluster
from topologicpy.Dictionary import Dictionary
from topologicpy.Face import Face
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.pythonocc_backend.topology import (
    Topology as BackendTopology,
    _shape_from_topology,
    _solids_share_face,
)

pytestmark = pytest.mark.pythonocc_only


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _subshapes(shape, kind):
    """Unique sub-shapes of one kind (TopoDS_Shape.IsSame)."""
    found = []
    explorer = TopExp_Explorer(shape, kind)
    while explorer.More():
        current = explorer.Current()
        if not any(current.IsSame(other) for other in found):
            found.append(current)
        explorer.Next()
    return found


def _non_elementary(topology):
    """(faces that are not planes, edges that are not lines) of a flat-faced topology."""
    shape = _shape_from_topology(topology)
    faces = _subshapes(shape, TopAbs_FACE)
    edges = _subshapes(shape, TopAbs_EDGE)
    assert faces and edges
    bad_faces = sum(BRepAdaptor_Surface(topods.Face(f)).GetType() != GeomAbs_Plane for f in faces)
    bad_edges = sum(BRepAdaptor_Curve(topods.Edge(e)).GetType() != GeomAbs_Line for e in edges)
    return bad_faces, bad_edges


def _points(topology):
    return [tuple(Vertex.Coordinates(v)) for v in Topology.Vertices(topology)]


def _apply(matrix, point):
    return tuple(sum(matrix[i][k] * point[k] for k in range(3)) + matrix[i][3] for i in range(3))


def _assert_same_points(actual, expected, tolerance=1e-9):
    """Every expected point is matched by exactly one actual point within the tolerance."""
    remaining = list(actual)
    assert len(remaining) == len(expected)
    for point in expected:
        match = next(
            (i for i, q in enumerate(remaining) if max(abs(a - b) for a, b in zip(point, q)) <= tolerance),
            None,
        )
        assert match is not None, f"no vertex within {tolerance} of {point}"
        remaining.pop(match)


def _rotation(axis, degrees, translation=(0.0, 0.0, 0.0)):
    """4x4 matrix of a rotation about a unit axis through the origin, then a translation."""
    length = math.sqrt(sum(a * a for a in axis))
    x, y, z = (a / length for a in axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    t = 1.0 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y, translation[0]],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x, translation[1]],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c, translation[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _determinant(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _total_volume(topology):
    return sum(Cell.Volume(c, mantissa=9) for c in Topology.Cells(topology))


def _solids(topology):
    return [_shape_from_topology(cell) for cell in Topology.Cells(topology)]


def _solids_share_face_all_pairs(solids):
    """The original all-pairs implementation, kept here as the reference."""
    if not solids or len(solids) < 2:
        return False
    face_sets = [_subshapes(s, TopAbs_FACE) for s in solids]
    if any(len(faces) == 0 for faces in face_sets):
        return False
    parent = list(range(len(solids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            if any(fa.IsSame(fb) for fa in face_sets[i] for fb in face_sets[j]):
                parent[find(i)] = find(j)
    return len({find(k) for k in range(len(solids))}) == 1


# ---------------------------------------------------------------------------
# 1. Rigid transforms keep planes and lines
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", [[1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 1, 1], [0.3, -0.5, 0.8]])
def test_rectangle_with_direction_stays_a_plane(direction):
    face = Face.Rectangle(width=4, length=2, direction=direction)
    assert Topology.IsInstance(face, "Face")
    assert _non_elementary(face) == (0, 0)
    assert Face.Area(face, mantissa=9) == pytest.approx(8.0, abs=1e-9)
    normal = Face.Normal(face, mantissa=9)
    length = math.sqrt(sum(d * d for d in direction))
    assert abs(sum(n * d / length for n, d in zip(normal, direction))) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("direction", [[1, 0, 0], [0, 1, 0], [1, 2, 3]])
def test_orient_keeps_a_prism_planar(direction):
    cell = Cell.Prism(width=2, length=3, height=4)
    oriented = Topology.Orient(cell, origin=Vertex.Origin(), dirA=[0, 0, 1], dirB=direction)
    assert Topology.IsInstance(oriented, "Cell")
    assert _non_elementary(oriented) == (0, 0)
    assert len(Topology.Faces(oriented)) == 6
    assert Cell.Volume(oriented, mantissa=9) == pytest.approx(24.0, abs=1e-9)


@pytest.mark.parametrize("sides", [(2, 2, 2), (3, 2, 1), (1, 1, 4)])
def test_cellcomplex_prism_has_only_planes_and_lines(sides):
    u, v, w = sides
    prism = CellComplex.Prism(width=10, length=10, height=10, uSides=u, vSides=v, wSides=w)
    assert Topology.IsInstance(prism, "CellComplex")
    assert len(Topology.Cells(prism)) == u * v * w
    assert len(Topology.Faces(prism)) == (u + 1) * v * w + u * (v + 1) * w + u * v * (w + 1)
    assert _non_elementary(prism) == (0, 0)
    assert _total_volume(prism) == pytest.approx(1000.0, abs=1e-6)


@pytest.mark.parametrize(
    "matrix",
    [
        _rotation((0, 0, 1), 90),
        _rotation((1, 0, 0), 37, translation=(1.5, -2.0, 0.25)),
        _rotation((1, 2, 3), 211.5, translation=(-4.0, 0.0, 7.0)),
        _rotation((0, 1, 0), 0, translation=(3.0, 4.0, 5.0)),
    ],
    ids=["quarter_turn_z", "x_axis_with_translation", "skew_axis_with_translation", "translation_only"],
)
def test_rigid_transform_matches_the_matrix_and_stays_planar(matrix):
    cell = Cell.Prism(width=2, length=3, height=4)
    before = [tuple(Vertex.Coordinates(v)) for v in Topology.Vertices(cell)]
    moved = Topology.Transform(cell, matrix)
    assert Topology.IsInstance(moved, "Cell")
    _assert_same_points(_points(moved), [_apply(matrix, p) for p in before])
    assert _non_elementary(moved) == (0, 0)
    assert Cell.Volume(moved, mantissa=9) == pytest.approx(24.0, abs=1e-9)


@pytest.mark.parametrize(
    "matrix",
    [
        [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 2, 3], [0, 0, 0, 1]],
        [[1, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    ],
    ids=["scale_x", "uniform_scale_with_translation", "shear_xy", "mirror_x", "mirror_swap_xy"],
)
def test_non_rigid_transform_still_matches_the_matrix(matrix):
    cell = Cell.Prism(width=2, length=3, height=4)
    before = [tuple(Vertex.Coordinates(v)) for v in Topology.Vertices(cell)]
    moved = Topology.Transform(cell, matrix)
    assert Topology.IsInstance(moved, "Cell")
    _assert_same_points(_points(moved), [_apply(matrix, p) for p in before])
    assert Cell.Volume(moved, mantissa=9) == pytest.approx(24.0 * abs(_determinant(matrix)), abs=1e-6)


def test_only_rotations_and_translations_are_classified_as_rigid():
    def rigid(matrix):
        r = matrix
        return BackendTopology._rigid_trsf_or_none(
            r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2],
            r[0][3], r[1][3], r[2][3],
        ) is not None

    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert rigid(identity)
    assert rigid(_rotation((1, 2, 3), 73.0, translation=(1, 2, 3)))
    assert not rigid([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]])        # uniform scale
    assert not rigid([[1, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])      # shear
    assert not rigid([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])       # mirror
    assert not rigid([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])        # singular
    # A rotation rounded to three decimals is not orthonormal: it keeps the general path.
    rounded = [[round(v, 3) for v in row] for row in _rotation((1, 2, 3), 73.0)]
    assert not rigid(rounded)
    # Non-finite values anywhere, including the translation, are never rigid.
    for bad in (math.nan, math.inf, -math.inf):
        for i, j in itertools.product(range(3), range(4)):
            matrix = [list(row) for row in identity]
            matrix[i][j] = bad
            assert not rigid(matrix), (bad, i, j)


@pytest.mark.filterwarnings("ignore:Topology.ByOcctShape. invalid solid:RuntimeWarning")
@pytest.mark.parametrize("position", [(0, 0), (1, 2), (2, 3)], ids=["rotation_diagonal", "rotation_off_diagonal", "translation"])
def test_transform_with_nan_returns_instead_of_crashing(position):
    # A NaN in the 3x3 part once passed the rigid test (NaN comparisons are False)
    # and crashed the process inside OCCT. It must take the general path, as before.
    matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    matrix[position[0]][position[1]] = math.nan
    result = Topology.Transform(Cell.Prism(), matrix, silent=True)
    assert result is None or Topology.IsInstance(result, "Topology")


@pytest.mark.parametrize(
    "matrix, rigid",
    [
        (_rotation((1, 2, 3), 73.0, translation=(1.0, 2.0, 3.0)), True),
        ([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], False),
    ],
    ids=["rigid", "scale_x"],
)
def test_every_backend_transform_call_form_gives_the_same_result(matrix, rigid):
    # The backend accepts a nested 4x4 list, a flat list of 16 values, or 12 scalars
    # (translation first). The public Topology.Transform passes the 12 scalars.
    m = matrix
    cell = Cell.Prism(width=2, length=3, height=4)
    expected = [_apply(m, p) for p in _points(cell)]
    results = {
        "nested_4x4": BackendTopology.Transform(cell, [list(row) for row in m]),
        "flat_16": BackendTopology.Transform(cell, [v for row in m for v in row]),
        "twelve_scalars": BackendTopology.Transform(
            cell, m[0][3], m[1][3], m[2][3],
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
        ),
        "public": Topology.Transform(cell, m),
    }
    for form, moved in results.items():
        assert Topology.IsInstance(moved, "Cell"), form
        _assert_same_points(_points(moved), expected)
        assert Cell.Volume(moved, mantissa=9) == pytest.approx(24.0 * abs(_determinant(m)), abs=1e-6), form
        if rigid:
            assert _non_elementary(moved) == (0, 0), form


def _named_pair():
    """A Cluster of two separate cells, each with a name, and the Cluster with a group."""
    a = Topology.SetDictionary(Cell.Prism(), Dictionary.ByKeysValues(["name"], ["a"]))
    b = Topology.SetDictionary(
        Topology.Translate(Cell.Prism(), 3, 0, 0), Dictionary.ByKeysValues(["name"], ["b"])
    )
    cluster = Cluster.ByTopologies([a, b])
    cluster = Topology.SetDictionary(cluster, Dictionary.ByKeysValues(["group"], ["pair"]))
    return cluster, {"a": _points(a), "b": _points(b)}


def test_rigid_transform_of_a_cluster_moves_members_and_keeps_dictionaries():
    cluster, originals = _named_pair()
    matrix = _rotation((0, 0, 1), 90, translation=(1.0, 2.0, 3.0))
    moved = Topology.Transform(cluster, matrix)
    assert Topology.IsInstance(moved, "Cluster")
    assert Dictionary.ValueAtKey(Topology.Dictionary(moved), "group") == "pair"
    cells = Topology.Cells(moved)
    assert len(cells) == 2
    for cell in cells:
        name = Dictionary.ValueAtKey(Topology.Dictionary(cell), "name")
        assert name in originals
        _assert_same_points(_points(cell), [_apply(matrix, p) for p in originals.pop(name)])
        assert _non_elementary(cell) == (0, 0)
    assert originals == {}


def test_rigid_transform_of_a_cluster_without_dictionary_transfer():
    cluster, originals = _named_pair()
    matrix = _rotation((0, 0, 1), 90, translation=(1.0, 2.0, 3.0))
    moved = Topology.Transform(cluster, matrix, transferDictionaries=False)
    assert Topology.IsInstance(moved, "Cluster")
    assert Dictionary.ValueAtKey(Topology.Dictionary(moved), "group") is None
    cells = Topology.Cells(moved)
    assert len(cells) == 2
    for cell in cells:
        assert Dictionary.ValueAtKey(Topology.Dictionary(cell), "name") is None
        assert _non_elementary(cell) == (0, 0)
    expected = [_apply(matrix, p) for points in originals.values() for p in points]
    _assert_same_points([p for cell in cells for p in _points(cell)], expected)


# ---------------------------------------------------------------------------
# 2. _solids_share_face gives the same answers as the all-pairs version
# ---------------------------------------------------------------------------

def test_shared_face_trivial_inputs():
    one = _solids(Cell.Prism())
    assert _solids_share_face([]) is False
    assert _solids_share_face(None) is False
    assert _solids_share_face(one) is False


def test_shared_face_true_for_cells_of_one_complex():
    for sides in ((2, 1, 1), (3, 1, 1), (2, 2, 2)):
        prism = CellComplex.Prism(width=6, length=6, height=6, uSides=sides[0], vSides=sides[1], wSides=sides[2])
        assert _solids_share_face(_solids(prism)) is True


def test_shared_face_false_for_separate_solids_even_when_they_touch():
    box = Cell.Prism(width=1, length=1, height=1)
    far = Topology.Translate(box, 5, 0, 0)
    touching = Topology.Translate(box, 1, 0, 0)      # coincident faces, but two separate shapes
    assert _solids_share_face(_solids(box) + _solids(far)) is False
    assert _solids_share_face(_solids(box) + _solids(touching)) is False


def test_shared_face_false_when_the_chain_is_broken():
    row = _solids(CellComplex.Prism(width=9, length=1, height=1, uSides=3, vSides=1, wSides=1))
    assert len(row) == 3
    assert _solids_share_face(row) is True
    linked = sorted(
        (i, j) for i, j in itertools.combinations(range(3), 2) if _solids_share_face([row[i], row[j]])
    )
    assert len(linked) == 2                         # the two end cells do not touch each other
    ends = ({0, 1, 2} - (set(linked[0]) & set(linked[1])))
    assert _solids_share_face([row[i] for i in sorted(ends)]) is False


def test_shared_face_matches_all_pairs_reference_on_every_subset():
    cells = _solids(CellComplex.Prism(width=4, length=4, height=4, uSides=2, vSides=2, wSides=2))
    assert len(cells) == 8
    stray = _solids(Topology.Translate(Cell.Prism(), 20, 0, 0))
    pool = cells + stray
    answers = set()
    for size in (2, 3, 4):
        for subset in itertools.combinations(range(len(pool)), size):
            solids = [pool[i] for i in subset]
            expected = _solids_share_face_all_pairs(solids)
            assert _solids_share_face(solids) is expected, subset
            answers.add(expected)
    assert answers == {True, False}                 # edge-only and vertex-only neighbours give False


# ---------------------------------------------------------------------------
# 3. Merge on the case that exposed both problems
# ---------------------------------------------------------------------------

def test_merge_of_prism_grid_with_shifted_copy():
    a = CellComplex.Prism(width=10, length=10, height=10, uSides=2, vSides=2, wSides=2)
    b = Topology.Translate(a, 0.37, 0.41, 0.29)
    merged = Topology.Merge(a, b)
    assert Topology.IsInstance(merged, "CellComplex")
    assert len(Topology.Cells(merged)) == 41
    assert len(Topology.Faces(merged)) == 168
    assert len(Topology.Edges(merged)) == 228
    assert len(Topology.Vertices(merged)) == 102
    union = 2 * 1000.0 - (10 - 0.37) * (10 - 0.41) * (10 - 0.29)
    assert _total_volume(merged) == pytest.approx(union, abs=1e-6)
    assert _non_elementary(merged) == (0, 0)


def test_merge_keeps_separate_cells_as_a_cluster_and_joins_adjacent_ones():
    box = Cell.Prism(width=1, length=1, height=1)
    apart = Topology.Merge(box, Topology.Translate(box, 5, 0, 0))
    assert Topology.IsInstance(apart, "Cluster")
    assert len(Topology.Cells(apart)) == 2
    joined = Topology.Merge(box, Topology.Translate(box, 1, 0, 0))
    assert Topology.IsInstance(joined, "CellComplex")
    assert len(Topology.Cells(joined)) == 2
    assert len(Topology.Faces(joined)) == 11
