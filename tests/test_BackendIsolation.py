"""Protect the boundary between the public package and the selected kernel."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from topologicpy.Core import Core


_INSTANCE_METHODS = {
    "X", "Y", "Z", "Coordinates", "StartVertex", "EndVertex", "Edges",
    "InternalVertex", "SelfMerge", "PythonDictionary", "Keys", "ValueAtKey",
}
_PUBLIC_RECEIVERS = {
    "Core", "Vertex", "Edge", "Wire", "Face", "Shell", "Cell", "CellComplex",
    "Cluster", "Topology", "Dictionary", "_Dict", "Graph", "TGraph",
}


def _direct_instance_call(call):
    """Check operation names even when the native receiver is an alias or expression."""
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in _INSTANCE_METHODS:
        return False
    receiver = call.func.value
    if isinstance(receiver, ast.Name):
        return receiver.id not in _PUBLIC_RECEIVERS
    if isinstance(receiver, ast.Attribute) and isinstance(receiver.value, ast.Name):
        return receiver.value.id != "Core"
    return True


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
    # Wire.Roof receives 2D Polyskel points, independent of the topology kernel.
    skeleton_coordinates = {
        call
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name == "subtrees_to_edges"
        for call in ast.walk(fn)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr in {"X", "Y"}
        and ast.unparse(call.func.value) in {"source", "sink", "sk", "st.source"}
    }
    array_sizes = {
        node.left
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and isinstance(node.comparators[0], ast.Tuple)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _direct_instance_call(node) and node not in skeleton_coordinates:
            yield node.lineno
        elif isinstance(node, ast.Import):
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


def test_instance_call_guard_distinguishes_facade_and_native_calls():
    for source in ("v.X()", "edge.StartVertex()", "face.InternalVertex()",
                   "aVertex.Edges(wire, edges)", "dictionary.PythonDictionary()",
                   "Cluster.ByTopologies(edges).SelfMerge()", "rep.Z()", "other.X()", "items[i].Edges()"):
        assert list(_violations(source)) == [1]
    for source in ('Core.InstanceCall(v, "X")', 'Vertex.X(v)', 'def subtrees_to_edges(): return source.X()',
                   'Topology.Edges(wire)', 'Core.VertexCoordinates(rep)'):
        assert not list(_violations(source))


def test_dispatch_with_method_free_handles(monkeypatch):
    from topologicpy.Dictionary import Dictionary
    from topologicpy.Vertex import Vertex

    class Handle:
        pass

    point, other, data = Handle(), Handle(), Handle()
    events = []

    def dispatch(handle, operation, *args, **kwargs):
        events.append((handle, operation))
        if operation == "Coordinates":
            return (1, 2, 3) if handle is point else (0, 0, 0)
        if operation == "PythonDictionary" and handle is data:
            return {"key": 42}
        if operation == "scale":
            return args[0] * kwargs["factor"]
        raise AttributeError(operation)

    backend = SimpleNamespace(InstanceCall=dispatch, Vertex=Handle, Dictionary=Handle)
    monkeypatch.setattr(Core, "_backend", backend)
    assert Vertex.Index(point, [other, point]) == 1
    assert events == [(point, "Coordinates"), (other, "Coordinates"), (point, "Coordinates")]
    assert Dictionary.Keys(data) == ["key"]
    assert Dictionary.ValueAtKey(data, "key") == 42
    assert Core.InstanceCall(point, "scale", 6, factor=7) == 42


def test_dispatch_error_does_not_repeat_operation(monkeypatch):
    events = []
    obj = SimpleNamespace(write=lambda: events.append("direct"))

    def dispatch(handle, name):
        events.append(name)
        raise TypeError("dispatch failed")

    monkeypatch.setattr(Core, "_backend", SimpleNamespace(InstanceCall=dispatch))
    with pytest.raises(TypeError, match="dispatch failed"):
        Core.InstanceCall(obj, "write")
    assert events == ["write"]


def test_backend_without_dispatch_and_axis_only_coordinates(monkeypatch):
    point = SimpleNamespace(X=lambda: 1, Y=lambda: 2, Z=lambda: 3)
    monkeypatch.setattr(Core, "_backend", SimpleNamespace())
    assert Core.VertexCoordinates(point) == (1, 2, 3)
    assert Core.InstanceCall(point, "X") == 1


def test_pythonocc_instance_operations_pass_through_core(monkeypatch):
    from topologicpy.Dictionary import Dictionary
    from topologicpy.Face import Face
    from topologicpy.Vertex import Vertex
    from topologicpy.Wire import Wire

    point = Vertex.ByCoordinates(1, 2, 3)
    wire = Wire.Rectangle()
    face = Face.ByWire(wire)
    data = Core.Dictionary.ByKeysValues(["key"], [42])
    backend = Core.Backend()
    original = backend.InstanceCall
    reader = backend.VertexCoordinates
    events = []

    def traced_coordinates(handle):
        events.append((handle, "Coordinates"))
        return reader(handle)


    def traced(handle, operation, *args, **kwargs):
        events.append((handle, operation))
        return original(handle, operation, *args, **kwargs)

    monkeypatch.setattr(backend, "InstanceCall", traced)
    monkeypatch.setattr(backend, "VertexCoordinates", traced_coordinates)
    assert Vertex.Index(point, [point]) == 0
    assert (point, "Coordinates") in events
    events.clear()
    assert Wire.Split(wire) == [wire]
    assert sum(op == "Edges" for _, op in events) >= 4
    events.clear()
    assert Face.InternalVertex(face) is not None
    assert (face, "InternalVertex") in events
    events.clear()
    assert Dictionary.Keys(data) == ["key"]
    assert (data, "Keys") in events
    assert Dictionary.ValueAtKey(data, "key") == 42
    assert (data, "_ReadKey") in events
    assert Dictionary.ValuesAtKeys(data, ["key"]) == [42]
    assert (data, "_ReadKeys") in events
    assert (data, "PythonDictionary") not in events
