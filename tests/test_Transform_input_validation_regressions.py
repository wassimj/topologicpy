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
Regression tests for the matrix validation in Topology.Transform.

A matrix with NaN or infinity cannot be applied. It used to get through:
NaN compares False with everything, so the last-row check accepted a NaN last
row, and NaN or infinity elsewhere produced a shape with NaN coordinates. A
number too large for a float (for example 10**400) raised OverflowError instead
of returning None.
"""

import itertools
import math

import pytest

from topologicpy.Cell import Cell
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _identity():
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_non_finite_value_anywhere_returns_none(bad):
    cell = Cell.Prism()
    for i, j in itertools.product(range(4), range(4)):
        matrix = _identity()
        matrix[i][j] = bad
        assert Topology.Transform(cell, matrix, silent=True) is None, (i, j)


def test_value_too_large_for_a_float_returns_none():
    matrix = _identity()
    matrix[0][3] = 10 ** 400
    assert Topology.Transform(Cell.Prism(), matrix, silent=True) is None


def test_non_finite_matrix_reports_an_error(capsys):
    matrix = _identity()
    matrix[1][1] = math.nan
    assert Topology.Transform(Cell.Prism(), matrix) is None
    assert "NaN or infinite" in capsys.readouterr().out


def test_finite_matrices_still_transform():
    cell = Cell.Prism()
    assert Topology.Transform(cell, _identity()) is cell          # identity fast path
    matrix = _identity()
    matrix[0][3], matrix[1][3], matrix[2][3] = 1.0, 2.0, 3.0
    moved = Topology.Transform(cell, matrix)
    assert Topology.IsInstance(moved, "Cell")
    expected = sorted((x + 1.0, y + 2.0, z + 3.0) for x, y, z in (Vertex.Coordinates(v) for v in Topology.Vertices(cell)))
    actual = sorted(tuple(Vertex.Coordinates(v)) for v in Topology.Vertices(moved))
    assert len(actual) == len(expected)
    for point, reference in zip(actual, expected):
        assert point == pytest.approx(reference, abs=1e-9)
    assert Cell.Volume(moved, mantissa=9) == pytest.approx(1.0, abs=1e-9)
