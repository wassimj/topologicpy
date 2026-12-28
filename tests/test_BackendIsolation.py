"""Protect the boundary between the public package and the selected kernel."""

import ast
from pathlib import Path
from types import SimpleNamespace

from topologicpy.Core import Core


def _violations(source):
    def forbidden(name):
        return name.lstrip(".").split(".")[0] in {
            "OCC",
            "OCP",
        } or "pythonocc_backend" in name.split(".")

    wrappers = {
        "cell",
        "edge",
        "face",
        "wire",
        "cluster",
        "topology",
        "repaired",
        "cleaned",
    }
    tree = ast.parse(source)
    array_sizes = {
        node.left
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and isinstance(node.comparators[0], ast.Tuple)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(forbidden(item.name) for item in node.names):
                yield node.lineno
        elif isinstance(node, ast.ImportFrom):
            if forbidden(node.module or "") or any(
                forbidden(item.name) for item in node.names
            ):
                yield node.lineno
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(
                ("OCC.", "OCP.", "topologicpy.pythonocc_backend", "pythonocc_backend.")
            ):
                yield node.lineno
        elif isinstance(node, ast.Attribute):
            if node.attr in {
                "ShapeType",
                "GetOcctShape",
                "_binary_boolean",
                "HashCode",
                "Reversed",
            }:
                yield node.lineno
            # Arrays and IFC representation builders also use the name shape.
            if (
                node.attr == "shape"
                and isinstance(node.value, ast.Name)
                and node.value.id in wrappers
                and node not in array_sizes
            ):
                yield node.lineno
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"getattr", "hasattr"} and len(node.args) >= 2:
                name = node.args[1]
                if isinstance(name, ast.Constant) and (
                    name.value == "GetOcctShape"
                    or (
                        name.value == "shape"
                        and isinstance(node.args[0], ast.Name)
                        and node.args[0].id in wrappers
                    )
                ):
                    yield node.lineno


def test_backend_isolation():
    package = Path(__file__).resolve().parents[1] / "src" / "topologicpy"
    errors = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        if relative.parts[0] == "pythonocc_backend" or relative == Path("Core.py"):
            continue
        for line in _violations(path.read_text(encoding="utf-8-sig")):
            errors.append(f"{relative}:{line}")
    assert not errors, "Route kernel operations via Core at " + ", ".join(errors)


def test_late_binding_of_geometry_exchange_and_lineage(monkeypatch):
    from topologicpy.CSG import CSG
    from topologicpy.IFC import IFC
    from topologicpy.Provenance import Provenance
    from topologicpy.io.tpy import TPYCodec

    monkeypatch.setattr(Core, "_backend", Core.Backend())
    for marker in (object(), object()):
        backend = SimpleNamespace(
            Geometry=SimpleNamespace(
                NativeShape=lambda obj: marker,
                IdentityToken=lambda obj: marker,
                CollectCells=lambda cells: (marker, cells),
            ),
            Exchange=SimpleNamespace(Children=lambda obj: [marker]),
            Lineage=SimpleNamespace(capture=lambda *args, **kwargs: marker),
        )
        Core.SetBackend(backend)
        assert Provenance._native_shape(object()) is marker
        assert Core.IdentityToken(object()) is marker
        assert IFC._Analytical_native_cell_collection([1]) == (marker, [1])
        assert TPYCodec._NativeChildren(object()) == [marker]
        assert CSG._lineage_capture(0, {}, 0, [], True) is marker


def test_grid_and_cluster_use_selected_backend(monkeypatch):
    from topologicpy.Cluster import Cluster
    from topologicpy.Grid import Grid
    from topologicpy.Topology import Topology
    from topologicpy.Edge import Edge

    monkeypatch.setattr(Topology, "IsInstance", lambda *args: True)
    monkeypatch.setattr(
        Edge, "Vertices", lambda *args, **kwargs: [(0, 0, 0), (1, 0, 0)]
    )
    monkeypatch.setattr(Grid, "_Coordinates", lambda point: point)
    marker = object()
    backend = SimpleNamespace(
        Grid=SimpleNamespace(IntersectionVertices=lambda edges, tol: [(0.5, 0, 0)]),
        Cluster=SimpleNamespace(DirectTopologies=lambda cluster: [marker]),
    )
    monkeypatch.setattr(Core, "_backend", backend)
    assert Cluster.Topologies(object()) == [marker]
    assert Grid.Vertices([object()]) == [(0, 0, 0), (1, 0, 0), (0.5, 0, 0)]
