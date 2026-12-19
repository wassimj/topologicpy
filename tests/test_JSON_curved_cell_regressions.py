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
Regression tests for JSON export of exact curved Cells.

An exact sphere or torus Cell has a single closed Face and an exact cone has
two. Cell.ByFaces used to reject fewer than three Faces, so Cell.ByShell
failed on their shells, Cell.ExternalBoundary found no closed shell and
indexed an empty list, and Topology.JSONString raised IndexError.
"""

import json
import math

import pytest

from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)

from topologicpy.Cell import Cell
from topologicpy.Face import Face
from topologicpy.Topology import Topology


SHAPES = {
    "cylinder": (lambda: BRepPrimAPI_MakeCylinder(1, 2).Solid(), 3, 2 * math.pi),
    "sphere": (lambda: BRepPrimAPI_MakeSphere(1).Solid(), 1, 4.0 / 3.0 * math.pi),
    "torus": (lambda: BRepPrimAPI_MakeTorus(2, 0.5).Solid(), 1, 2 * math.pi ** 2 * 2 * 0.25),
    "cone": (lambda: BRepPrimAPI_MakeCone(1, 0, 2).Solid(), 2, math.pi * 2 / 3.0),
}


def exact_cell(name):
    maker, _, _ = SHAPES[name]
    cell = Topology.ByOCCTShape(maker())
    assert Topology.IsInstance(cell, "Cell")
    return cell


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_exact_cell_fixture(name):
    _, face_count, volume = SHAPES[name]
    cell = exact_cell(name)
    assert len(Topology.Faces(cell)) == face_count
    assert Cell.Volume(cell) == pytest.approx(volume, rel=1e-4)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_cell_by_shell_keeps_type_face_count_and_volume(name):
    _, face_count, volume = SHAPES[name]
    shell = Topology.Shells(exact_cell(name))[0]
    rebuilt = Cell.ByShell(shell, silent=True)
    assert Topology.IsInstance(rebuilt, "Cell")
    assert len(Topology.Faces(rebuilt)) == face_count
    assert Cell.Volume(rebuilt) == pytest.approx(volume, rel=1e-4)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_external_boundary_of_exact_cell(name):
    _, face_count, _ = SHAPES[name]
    boundary = Cell.ExternalBoundary(exact_cell(name), silent=True)
    assert Topology.IsInstance(boundary, "Shell")
    assert len(Topology.Faces(boundary)) == face_count


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_json_string_of_exact_cell(name):
    _, face_count, _ = SHAPES[name]
    string = Topology.JSONString(exact_cell(name), silent=True)
    assert isinstance(string, str)
    records = json.loads(string)
    by_uuid = {record["uuid"]: record for record in records}
    cells = [record for record in records if record["type"] == "Cell"]
    assert len(cells) == 1
    shell_ids = cells[0]["shells"]
    assert len(shell_ids) == 1
    shell = by_uuid[shell_ids[0]]
    assert shell["type"] == "Shell"
    assert len(shell["faces"]) == face_count
    assert all(by_uuid[face_id]["type"] == "Face" for face_id in shell["faces"])


def test_external_boundary_rejects_non_cell():
    assert Cell.ExternalBoundary(None, silent=True) is None


def test_by_faces_still_rejects_open_planar_faces():
    assert Cell.ByFaces([], silent=True) is None
    one = Face.Rectangle()
    assert Cell.ByFaces([one], silent=True) is None
    two = [Face.Rectangle(), Topology.Translate(Face.Rectangle(), 0, 0, 1)]
    assert Cell.ByFaces(two, silent=True) is None
