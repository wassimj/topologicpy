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
Regression tests found by running a downstream web service (Topologic Studio)
against TopologicPy.

Core documents that a missing geometry kernel raises ImportError and never
falls back. Vertex.ByCoordinates caught that ImportError with a bare except and
returned None, so a server deployed without PythonOCC answered requests with
silently broken geometry instead of failing. The reference behaviour is the
one Core itself states: the ImportError reaches the caller.
"""

import pytest

import topologicpy.Core as core_module
from topologicpy.Core import Core
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex


@pytest.fixture
def restore_backend():
    saved = Core._backend
    yield
    Core._backend = saved


def test_missing_kernel_reaches_the_caller(monkeypatch, restore_backend):
    message = "TopologicPy requires PythonOCC (pythonocc-core)."

    def no_kernel():
        raise ImportError(message)

    monkeypatch.setattr(core_module, "_CreateDefaultBackend", no_kernel)
    Core._backend = None
    with pytest.raises(ImportError, match="PythonOCC"):
        Vertex.ByCoordinates(1.0, 2.0, 3.0)


def test_other_kernel_failures_still_return_none(restore_backend, capsys):
    class FailingVertex:
        @staticmethod
        def ByCoordinates(x, y, z):
            raise RuntimeError("kernel rejected the point")

    class Backend:
        Vertex = FailingVertex

    Core.SetBackend(Backend())
    assert Vertex.ByCoordinates(1.0, 2.0, 3.0) is None
    assert "Could not create a topologic vertex" in capsys.readouterr().out


def test_vertex_is_still_created_with_the_kernel(restore_backend):
    Core._backend = None
    v = Vertex.ByCoordinates(1.5, -2.0, 3.25)
    assert Topology.IsInstance(v, "Vertex")
    assert Vertex.Coordinates(v) == pytest.approx([1.5, -2.0, 3.25])
