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
Regression tests for Cell.ContainmentStatus, Vertex.IsInternal and
Vertex.IsPeripheral near the boundary of a Cell.

A vertex whose distance to the boundary of a Cell is within the tolerance is
on the boundary (status 1), whichever side of the boundary it lies on. A vertex
farther than the tolerance from the boundary is inside (status 0) or outside
(status 2). Vertex.IsInternal and Vertex.IsPeripheral must agree with
Cell.ContainmentStatus.
"""

import math

import pytest

Vertex = pytest.importorskip("topologicpy.Vertex").Vertex
Face = pytest.importorskip("topologicpy.Face").Face
Cell = pytest.importorskip("topologicpy.Cell").Cell
Topology = pytest.importorskip("topologicpy.Topology").Topology


TOL = 1e-4
NEAR = 0.5 * TOL
BEYOND = 3 * TOL

INSIDE = 0
ON = 1
OUTSIDE = 2


@pytest.fixture(autouse=True)
def _quiet_topologicpy_output(capsys):
    """Keep expected TopologicPy diagnostic prints out of normal pytest output."""
    yield
    capsys.readouterr()


@pytest.fixture(scope="module")
def cube():
    cell = Cell.Prism(width=1, length=1, height=1, placement="lowerleft")
    coords = [Vertex.Coordinates(v) for v in Topology.Vertices(cell)]
    for i in range(3):
        assert min(c[i] for c in coords) == pytest.approx(0.0)
        assert max(c[i] for c in coords) == pytest.approx(1.0)
    return cell


@pytest.fixture(scope="module")
def l_cell():
    """An L-shaped (concave) cell with a re-entrant vertical edge at x = 1, y = 1."""
    points = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0)]
    face = Face.ByVertices([Vertex.ByCoordinates(*p) for p in points])
    cell = Cell.ByThickenedFace(face, thickness=1.0, bothSides=True)
    assert Topology.IsInstance(cell, "Cell")
    assert Cell.Volume(cell) == pytest.approx(3.0, abs=1e-6)
    zs = [Vertex.Z(v) for v in Topology.Vertices(cell)]
    assert min(zs) == pytest.approx(-0.5)
    assert max(zs) == pytest.approx(0.5)
    return cell


def _status(cell, point):
    return Cell.ContainmentStatus(cell, Vertex.ByCoordinates(*point), tolerance=TOL)


def _offset(point, direction, distance):
    length = math.sqrt(sum(d * d for d in direction))
    return tuple(p + d / length * distance for p, d in zip(point, direction))


FACE_CENTERS = [
    ((0.5, 0.5, 1.0), (0, 0, 1)),
    ((0.5, 0.5, 0.0), (0, 0, -1)),
    ((1.0, 0.5, 0.5), (1, 0, 0)),
    ((0.0, 0.5, 0.5), (-1, 0, 0)),
    ((0.5, 1.0, 0.5), (0, 1, 0)),
    ((0.5, 0.0, 0.5), (0, -1, 0)),
]

EDGE_MIDPOINTS = [
    ((0.5, 1.0, 1.0), (0, 1, 1)),
    ((0.0, 0.5, 0.0), (-1, 0, -1)),
    ((1.0, 0.0, 0.5), (1, -1, 0)),
]

CORNERS = [
    ((1.0, 1.0, 1.0), (1, 1, 1)),
    ((0.0, 0.0, 0.0), (-1, -1, -1)),
    ((1.0, 0.0, 1.0), (1, -1, 1)),
]


@pytest.mark.parametrize("point, normal", FACE_CENTERS)
@pytest.mark.parametrize("signed_distance", [-NEAR, 0.0, NEAR])
def test_points_within_tolerance_of_a_face_are_on_from_both_sides(cube, point, normal, signed_distance):
    assert _status(cube, _offset(point, normal, signed_distance)) == ON


@pytest.mark.parametrize("point, normal", FACE_CENTERS)
def test_points_beyond_tolerance_of_a_face(cube, point, normal):
    assert _status(cube, _offset(point, normal, -BEYOND)) == INSIDE
    assert _status(cube, _offset(point, normal, BEYOND)) == OUTSIDE


@pytest.mark.parametrize("point, direction", EDGE_MIDPOINTS + CORNERS)
@pytest.mark.parametrize("signed_distance", [-NEAR, 0.0, NEAR])
def test_points_within_tolerance_of_an_edge_or_corner_are_on(cube, point, direction, signed_distance):
    assert _status(cube, _offset(point, direction, signed_distance)) == ON


@pytest.mark.parametrize("point, direction", EDGE_MIDPOINTS + CORNERS)
def test_points_beyond_tolerance_of_an_edge_or_corner(cube, point, direction):
    assert _status(cube, _offset(point, direction, -BEYOND)) == INSIDE
    assert _status(cube, _offset(point, direction, BEYOND)) == OUTSIDE


def test_point_outside_a_corner_beyond_tolerance_is_outside(cube):
    # Each coordinate is within the tolerance of the corner, but the distance
    # to the cell is about 1.39 times the tolerance.
    point = (1.0 + 0.8 * TOL, 1.0 + 0.8 * TOL, 1.0 + 0.8 * TOL)
    assert _status(cube, point) == OUTSIDE


def test_deep_inside_and_far_outside(cube):
    assert _status(cube, (0.5, 0.5, 0.5)) == INSIDE
    assert _status(cube, (0.25, 0.75, 0.6)) == INSIDE
    assert _status(cube, (5.0, 5.0, 5.0)) == OUTSIDE
    assert _status(cube, (-3.0, 0.5, 0.5)) == OUTSIDE


def test_zero_tolerance_keeps_inside_and_outside(cube):
    v_in = Vertex.ByCoordinates(0.5, 0.5, 1.0 - 1e-3)
    v_out = Vertex.ByCoordinates(0.5, 0.5, 1.0 + 1e-3)
    assert Cell.ContainmentStatus(cube, v_in, tolerance=0) == INSIDE
    assert Cell.ContainmentStatus(cube, v_out, tolerance=0) == OUTSIDE


def test_concave_cell_arms_and_notch(l_cell):
    assert _status(l_cell, (0.5, 0.5, 0.0)) == INSIDE
    assert _status(l_cell, (1.5, 0.5, 0.0)) == INSIDE
    assert _status(l_cell, (0.5, 1.5, 0.0)) == INSIDE
    assert _status(l_cell, (1.5, 1.5, 0.0)) == OUTSIDE
    assert _status(l_cell, (1.0 + BEYOND, 1.0 + BEYOND, 0.0)) == OUTSIDE


@pytest.mark.parametrize("signed_distance", [-NEAR, 0.0, NEAR])
def test_concave_cell_re_entrant_faces_are_on_from_both_sides(l_cell, signed_distance):
    assert _status(l_cell, (1.5, 1.0 + signed_distance, 0.0)) == ON
    assert _status(l_cell, (1.0 + signed_distance, 1.5, 0.0)) == ON


def test_concave_cell_re_entrant_edge(l_cell):
    # In the notch, the nearest boundary is a re-entrant face.
    assert _status(l_cell, (1.0 + NEAR, 1.0 + NEAR, 0.0)) == ON
    assert _status(l_cell, (1.0 + 0.8 * TOL, 1.0 + 0.8 * TOL, 0.0)) == ON
    assert _status(l_cell, (1.0 + 1.5 * TOL, 1.0 + 1.5 * TOL, 0.0)) == OUTSIDE
    # Inside the solid, the nearest boundary is the re-entrant edge.
    # Distance to it is about 0.71 times the tolerance.
    assert _status(l_cell, (1.0 - NEAR, 1.0 - NEAR, 0.0)) == ON
    # Distance to it is about 1.13 times the tolerance.
    assert _status(l_cell, (1.0 - 0.8 * TOL, 1.0 - 0.8 * TOL, 0.0)) == INSIDE


CONSISTENCY_POINTS = [
    (0.5, 0.5, 0.5),
    (0.5, 0.5, 1.0 - NEAR),
    (0.5, 0.5, 1.0),
    (0.5, 0.5, 1.0 + NEAR),
    (0.5, 0.5, 1.0 - BEYOND),
    (0.5, 0.5, 1.0 + BEYOND),
    (1.0 - NEAR / 2, 1.0 - NEAR / 2, 1.0 - NEAR / 2),
    (0.0 - NEAR / 2, 0.5, 0.0 + NEAR / 2),
    (5.0, 5.0, 5.0),
]


@pytest.mark.parametrize("point", CONSISTENCY_POINTS)
def test_containment_status_is_internal_and_is_peripheral_agree(cube, point):
    v = Vertex.ByCoordinates(*point)
    status = Cell.ContainmentStatus(cube, v, tolerance=TOL)
    internal = Vertex.IsInternal(v, cube, tolerance=TOL)
    peripheral = Vertex.IsPeripheral(v, cube, tolerance=TOL)
    assert status in (INSIDE, ON, OUTSIDE)
    assert internal == (status == INSIDE)
    assert peripheral == (status == ON)
    assert not (internal and peripheral)
