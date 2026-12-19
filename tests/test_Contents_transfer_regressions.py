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
Regression tests for contents and apertures across transformations and copies.

Translate, Rotate, Scale, Place, Transform and Copy must keep the contents of
the host. As in Topologic's TopologyUtility, a transformed host carries
contents transformed by the same operation; a copy carries copied contents at
the same location. Each content keeps its own dictionary.
"""

import pytest

from topologicpy.Cell import Cell
from topologicpy.Dictionary import Dictionary
from topologicpy.Face import Face
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


def _coords(topology):
    return [round(v, 6) for v in Vertex.Coordinates(Topology.Centroid(topology))]


def _host_with_content():
    content = Vertex.ByCoordinates(0.25, 0.0, 0.0)
    content = Topology.SetDictionary(
        content, Dictionary.ByKeysValues(["name"], ["sensor"])
    )
    return Topology.AddContent(Cell.Prism(), content, silent=True)


def _host_with_aperture():
    host = Cell.Prism(width=4, length=4, height=4)
    opening = Face.Rectangle(width=1, length=1)
    opening = Topology.Rotate(opening, origin=Vertex.Origin(), axis=[1, 0, 0], angle=90)
    opening = Topology.Translate(opening, 0, -2, 0)
    return Topology.AddApertures(
        host, [opening], subTopologyType="face", tolerance=0.01, silent=True
    )


OPERATIONS = {
    "Translate": (
        lambda t: Topology.Translate(t, 10, 0, 0),
        lambda p: [p[0] + 10, p[1], p[2]],
    ),
    "Rotate": (
        lambda t: Topology.Rotate(t, origin=Vertex.Origin(), axis=[0, 0, 1], angle=90),
        lambda p: [-p[1], p[0], p[2]],
    ),
    "Scale": (
        lambda t: Topology.Scale(t, origin=Vertex.Origin(), x=2, y=3, z=4),
        lambda p: [2 * p[0], 3 * p[1], 4 * p[2]],
    ),
    "Place": (
        lambda t: Topology.Place(
            t, originA=Vertex.Origin(), originB=Vertex.ByCoordinates(5, 6, 7)
        ),
        lambda p: [p[0] + 5, p[1] + 6, p[2] + 7],
    ),
    "Transform": (
        lambda t: Topology.Transform(
            t, [[1, 0, 0, 3], [0, 1, 0, -2], [0, 0, 1, 1], [0, 0, 0, 1]]
        ),
        lambda p: [p[0] + 3, p[1] - 2, p[2] + 1],
    ),
    "Copy": (
        lambda t: Topology.Copy(t),
        lambda p: list(p),
    ),
    "DeepCopy": (
        lambda t: Topology.Copy(t, deep=True),
        lambda p: list(p),
    ),
}


@pytest.mark.parametrize("name", list(OPERATIONS))
def test_contents_follow_host(name):
    operation, expected = OPERATIONS[name]
    host = _host_with_content()
    original = Topology.Contents(host)
    assert len(original) == 1
    original_position = _coords(original[0])

    result = operation(host)

    assert Topology.IsInstance(result, "Topology")
    contents = Topology.Contents(result)
    assert len(contents) == 1
    assert _coords(contents[0]) == pytest.approx(expected(original_position), abs=1e-6)
    assert Dictionary.ValueAtKey(Topology.Dictionary(contents[0]), "name") == "sensor"
    assert not Topology.IsSame(contents[0], original[0])

    # The source host and its content are left untouched.
    assert len(Topology.Contents(host)) == 1
    assert _coords(Topology.Contents(host)[0]) == original_position


@pytest.mark.parametrize("name", list(OPERATIONS))
def test_transferred_content_context_is_the_result(name):
    operation, _ = OPERATIONS[name]
    result = operation(_host_with_content())
    content = Topology.Contents(result)[0]
    hosts = [context.Topology() for context in Topology.Contexts(content)]
    assert any(Topology.IsSame(host, result) for host in hosts)


@pytest.mark.parametrize("name", [n for n in OPERATIONS if n != "Copy"])
def test_apertures_follow_host(name):
    operation, expected = OPERATIONS[name]
    host = _host_with_aperture()
    original = Topology.Apertures(host, subTopologyType="all")
    assert len(original) == 1
    original_position = _coords(original[0])

    result = operation(host)

    apertures = Topology.Apertures(result, subTopologyType="all")
    assert len(apertures) == 1
    assert _coords(apertures[0]) == pytest.approx(expected(original_position), abs=1e-6)
    assert Dictionary.ValueAtKey(Topology.Dictionary(apertures[0]), "type") == "aperture"


def test_copy_keeps_root_contents_and_deep_copy_keeps_apertures():
    host = _host_with_content()
    host = Topology.AddApertures(
        host,
        [Topology.Translate(
            Topology.Rotate(Face.Rectangle(width=0.2, length=0.2), origin=Vertex.Origin(), axis=[1, 0, 0], angle=90),
            0, -0.5, 0,
        )],
        subTopologyType="face",
        tolerance=0.01,
        silent=True,
    )
    assert len(Topology.Apertures(host, subTopologyType="all")) == 1
    result = Topology.Copy(host)
    assert len(Topology.Contents(result)) == 1
    assert len(Topology.Apertures(Topology.Copy(host, deep=True), subTopologyType="all")) == 1


CELL_OPERATIONS = {
    "Translate": lambda t: Topology.Translate(t, 10, 0, 0),
    "Rotate": lambda t: Topology.Rotate(t, origin=Vertex.Origin(), axis=[0, 0, 1], angle=90),
    "Scale": lambda t: Topology.Scale(t, origin=Vertex.Origin(), x=2, y=2, z=2),
    "DeepCopy": lambda t: Topology.Copy(t, deep=True),
}


@pytest.mark.parametrize("name", list(CELL_OPERATIONS))
def test_cell_contents_of_a_cellcomplex_follow_their_cells(name):
    from topologicpy.CellComplex import CellComplex

    complex_ = CellComplex.Prism(width=2, length=2, height=1, uSides=2, vSides=2, wSides=1)
    cells = Topology.Cells(complex_)
    markers = [Topology.Centroid(cell) for cell in cells]
    complex_ = Topology.AddContent(complex_, markers, subTopologyType="cell", silent=True)

    result = CELL_OPERATIONS[name](complex_)

    result_cells = Topology.Cells(result)
    assert len(result_cells) == 4
    for cell in result_cells:
        assert Topology.IsInstance(cell, "Cell")
        contents = Topology.Contents(cell)
        assert len(contents) == 1
        # The marker sits at its transformed cell's centroid, and its context
        # is that cell.
        assert _coords(contents[0]) == pytest.approx(_coords(cell), abs=1e-6)
        hosts = [context.Topology() for context in Topology.Contexts(contents[0])]
        assert any(Topology.IsSame(host, cell) for host in hosts)
