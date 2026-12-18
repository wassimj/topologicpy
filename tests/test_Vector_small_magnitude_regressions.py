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
Regression tests for Vector.Cross and Vector.Dot with short and long vectors.

Cross used to compare |a x b| against an absolute tolerance, so two short
perpendicular vectors were reported as parallel. Dot and Cross used to reject
any input shorter than the tolerance. Both are checked here against numpy for
random vectors at scales from 1e-6 to 1e6, together with the existing
behaviour for parallel and zero vectors.
"""

import random

import numpy as np
import pytest

from topologicpy.Matrix import Matrix
from topologicpy.Vector import Vector


SCALES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
HIGH_MANTISSA = 30


def _random_vector(rng, scale):
    return [rng.uniform(-1.0, 1.0) * scale for _ in range(3)]


def _random_pairs(scale, count=40):
    rng = random.Random(int(round(np.log10(scale) * 1000)) + 12345)
    pairs = []
    while len(pairs) < count:
        a = _random_vector(rng, scale)
        b = _random_vector(rng, rng.choice([scale, 1.0, 1.0 / scale]))
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            continue
        # Keep clearly non-parallel pairs: sin(angle) well above the default tolerance.
        if np.linalg.norm(np.cross(a, b)) <= 1e-2 * na * nb:
            continue
        pairs.append((a, b))
    return pairs


def test_cross_of_short_perpendicular_vectors_is_not_reported_as_parallel():
    assert Vector.Cross([0.01, 0, 0], [0, 0.01, 0]) == pytest.approx([0.0, 0.0, 0.0001])
    assert Vector.Cross([1e-3, 0, 0], [0, 0, 1e-3], mantissa=HIGH_MANTISSA) == pytest.approx([0.0, -1e-6, 0.0], rel=1e-12)
    assert Vector.Cross([1e-5, 0, 0], [0, 1e-5, 0], mantissa=HIGH_MANTISSA, silent=True) == pytest.approx([0.0, 0.0, 1e-10], rel=1e-12)


def test_dot_of_short_vectors_is_computed():
    assert Vector.Dot([1e-5, 0, 0], [1e-5, 0, 0], mantissa=HIGH_MANTISSA, silent=True) == pytest.approx(1e-10, rel=1e-12)
    assert Vector.Dot([1e-4, 2e-4, 0], [3e-4, 0, 0], mantissa=HIGH_MANTISSA, silent=True) == pytest.approx(3e-8, rel=1e-12)


@pytest.mark.parametrize("scale", SCALES)
def test_cross_matches_numpy_across_scales(scale):
    for a, b in _random_pairs(scale):
        expected = np.cross(a, b)
        result = Vector.Cross(a, b, mantissa=HIGH_MANTISSA, silent=True)
        assert result is not None
        assert np.allclose(result, expected, rtol=1e-12, atol=1e-12 * np.linalg.norm(expected))
        # With the default mantissa the only difference from numpy is the rounding.
        rounded = Vector.Cross(a, b, silent=True)
        assert np.allclose(rounded, expected, rtol=0.0, atol=0.5e-6 + 1e-12 * np.linalg.norm(expected))


@pytest.mark.parametrize("scale", SCALES)
def test_dot_matches_numpy_across_scales(scale):
    for a, b in _random_pairs(scale):
        expected = float(np.dot(a, b))
        result = Vector.Dot(a, b, mantissa=HIGH_MANTISSA, silent=True)
        assert result is not None
        assert result == pytest.approx(expected, rel=1e-9, abs=1e-12 * np.linalg.norm(a) * np.linalg.norm(b))
        rounded = Vector.Dot(a, b, silent=True)
        assert rounded == pytest.approx(expected, rel=0.0, abs=0.5e-6 + 1e-12 * abs(expected))


@pytest.mark.parametrize("scale", SCALES)
def test_cross_of_parallel_vectors_is_zero_at_every_scale(scale):
    rng = random.Random(int(round(np.log10(scale) * 1000)) + 999)
    for _ in range(20):
        a = _random_vector(rng, scale)
        factor = rng.choice([-3.0, -1.0, 0.5, 2.0, 7.0])
        b = [factor * x for x in a]
        assert Vector.Cross(a, b, silent=True) == [0, 0, 0]


def test_cross_of_nearly_parallel_vectors_uses_relative_tolerance():
    # sin(angle) is about 1e-6, below the default tolerance, at any length.
    for scale in SCALES:
        a = [scale, 0.0, 0.0]
        b = [scale, scale * 1e-6, 0.0]
        assert Vector.Cross(a, b, silent=True) == [0, 0, 0]
    # sin(angle) is about 1e-2, above the default tolerance, at any length.
    for scale in SCALES:
        a = [scale, 0.0, 0.0]
        b = [scale, scale * 1e-2, 0.0]
        result = Vector.Cross(a, b, mantissa=HIGH_MANTISSA, silent=True)
        assert result == pytest.approx(np.cross(a, b).tolist(), rel=1e-12)


def test_unit_vector_results_are_unchanged():
    assert Vector.Cross([1, 0, 0], [0, 1, 0]) == [0.0, 0.0, 1.0]
    assert Vector.Cross([0, 1, 0], [1, 0, 0]) == [0.0, 0.0, -1.0]
    assert Vector.Cross([1, 0, 0], [2, 0, 0]) == [0, 0, 0]
    assert Vector.Cross([1, 0, 0], [-1, 0, 0]) == [0, 0, 0]
    assert Vector.Dot([1, 2, 3], [4, 5, 6]) == pytest.approx(32.0)


def test_zero_vectors_still_return_none():
    assert Vector.Cross([0, 0, 0], [1, 0, 0], silent=True) is None
    assert Vector.Cross([1, 0, 0], [0, 0, 0], silent=True) is None
    assert Vector.Cross([0, 0, 0], [0, 0, 0], silent=True) is None
    assert Vector.Dot([0, 0, 0], [1, 0, 0], silent=True) is None
    assert Vector.Dot([1, 0, 0], [0, 0, 0], silent=True) is None


def test_invalid_inputs_still_return_none():
    assert Vector.Cross("bad", [1, 0, 0], silent=True) is None
    assert Vector.Cross([1, 0, 0], None, silent=True) is None
    assert Vector.Dot("bad", [1, 0, 0], silent=True) is None
    assert Vector.Dot([1, 0, 0], None, silent=True) is None


def test_matrix_multiply_docstring_matches_application_order():
    doc = Matrix.Multiply.__doc__
    assert "matB) is applied first" in doc
    assert "(matA) is applied first" not in doc
    # Matrix.Multiply(T, S) applied to a column vector scales first, then translates.
    product = np.array(Matrix.Multiply(Matrix.ByTranslation(1, 0, 0), Matrix.ByScaling(2, 2, 2)))
    point = product @ np.array([1.0, 0.0, 0.0, 1.0])
    assert point[:3].tolist() == pytest.approx([3.0, 0.0, 0.0])
