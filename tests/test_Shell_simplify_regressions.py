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
Regression test: Shell.Simplify must keep the orientation of the faces.

Simplify flattens the shell onto a fitted plane and unflattens the result. The
fitted normal comes from numpy's eigh, whose sign is arbitrary; when it pointed
against the faces, the round trip mirrored the shell and every face came back
facing the other way. Whether that happened depended on the shell's position.
"""

import itertools

import pytest

from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _mean_normal(shell):
    total = [0.0, 0.0, 0.0]
    for face in Topology.Faces(shell):
        total = [t + n for t, n in zip(total, Face.Normal(face, mantissa=9))]
    length = sum(t * t for t in total) ** 0.5
    return [t / length for t in total]


@pytest.mark.parametrize("direction", [[1, 1, 1], [0, 0, 1], [0, 0, -1], [1, -2, 0.5], [-1, 0.3, -0.2]])
def test_simplify_keeps_face_orientation(direction):
    origins = [(x, y, z) for x, y, z in itertools.product((-3.0, 0.0, 2.5), (-1.0, 4.0), (0.0, 3.0))]
    for origin in origins:
        shell = Shell.Rectangle(origin=Vertex.ByCoordinates(*origin), width=4, length=3,
                                uSides=2, vSides=2, direction=direction)
        before = _mean_normal(shell)
        simplified = Shell.Simplify(shell, silent=True)
        assert Topology.IsInstance(simplified, "Shell"), origin
        after = _mean_normal(simplified)
        assert sum(a * b for a, b in zip(before, after)) == pytest.approx(1.0, abs=1e-6), origin
        for face in Topology.Faces(simplified):
            normal = Face.Normal(face, mantissa=9)
            assert sum(a * b for a, b in zip(before, normal)) > 0.999, origin
