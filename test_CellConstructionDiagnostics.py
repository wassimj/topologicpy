"""Regression tests for Cell construction tolerance and recoverable diagnostics."""
from types import SimpleNamespace

import pytest
from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Core import Core
from topologicpy.Topology import Topology

pytestmark = pytest.mark.pythonocc_only


@pytest.mark.parametrize('recover', [False, True])
@pytest.mark.parametrize('silent', [False, True])
def test_cell_byfaces_tolerance_and_diagnostics(monkeypatch, capsys, recover, silent):
    cell = Cell.Prism()
    faces = Topology.Faces(cell)
    calls = []

    def backend(faces, planarize=False, tolerance=0.0001, silent=False):
        calls.append((planarize, tolerance, silent))
        if not silent:
            print('Cell.ByShell - Error: Could not create an OpenCascade solid. Returning None.')
        return None

    monkeypatch.setattr(Core, 'Cell', SimpleNamespace(ByFaces=backend))
    monkeypatch.setattr(Topology, 'SelfMerge', lambda *a, **kw: cell if recover else None)
    capsys.readouterr()
    result = Cell.ByFaces(faces, tolerance=1e-5, silent=silent)
    assert calls == [(False, 1e-5, True)]
    assert result is (cell if recover else None)
    text = capsys.readouterr().out
    assert 'Cell.ByShell - Error:' not in text
    assert ('Cell.ByFaces - Error:' in text) == (not silent and not recover)


@pytest.mark.parametrize('recover', [False, True])
@pytest.mark.parametrize('silent', [False, True])
def test_bygeometry_cell_fallback_diagnostics(monkeypatch, capsys, recover, silent):
    cell = Cell.Prism()
    marker = object()
    vertices = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                [0,0,1],[1,0,1],[1,1,1],[0,1,1]]
    faces = [[3,2,1,0],[4,5,6,7],[0,1,5,4],
             [1,2,6,5],[2,3,7,6],[3,0,4,7]]
    calls = []
    original = Topology.IsInstance

    def is_instance(topology, type, silent=True):
        if topology is marker:
            return type.lower() == 'cellcomplex'
        return original(topology, type, silent=silent)

    def first(*args, tolerance=0.0001, silent=False, **kwargs):
        calls.append(('cell', tolerance, silent))
        if not silent:
            print('Cell.ByFaces - Error: First attempt failed.')
        return None

    def second(*args, tolerance=0.0001, silent=False, **kwargs):
        calls.append(('complex', tolerance, silent))
        return marker if recover else None

    def boundary(*args, silent=False, **kwargs):
        calls.append(('boundary', silent))
        return cell

    monkeypatch.setattr(Topology, 'IsInstance', is_instance)
    monkeypatch.setattr(Cell, 'ByFaces', first)
    monkeypatch.setattr(CellComplex, 'ByFaces', second)
    monkeypatch.setattr(CellComplex, 'ExternalBoundary', boundary)
    capsys.readouterr()
    result = Topology.ByGeometry(vertices=vertices, faces=faces,
                                 topologyType='cell', tolerance=1e-5, silent=silent)
    assert calls == [('cell', 1e-5, True), ('complex', 1e-5, True)] + ([('boundary', True)] if recover else [])
    assert result is (cell if recover else None)
    text = capsys.readouterr().out
    assert 'Cell.ByFaces - Error:' not in text
    assert ('Topology.ByGeometry - Error:' in text) == (not silent and not recover)
