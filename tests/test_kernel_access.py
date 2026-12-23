"""Shared code reaches the geometry kernel through Core, and copes when a kernel lacks an optional capability."""
import ast
from pathlib import Path

import pytest

import topologicpy
from topologicpy.Cell import Cell
from topologicpy.Cluster import Cluster
from topologicpy.Core import Core
from topologicpy.Edge import Edge
from topologicpy.Grid import Grid
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex

SOURCE = Path(topologicpy.__file__).parent
KERNEL_PACKAGES = ("OCC", "OCP", "topologicpy.pythonocc_backend")


def _is_kernel(name):
    return any(name == k or name.startswith(k + ".") for k in KERNEL_PACKAGES)


def _direct_access(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"topologicpy.{node.module or a.name}" for a in node.names]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Also catches import_module("OCC...") and checks on the backend's module name.
            names = [node.value] if " " not in node.value and "\n" not in node.value else []
        else:
            continue
        for name in names:
            if _is_kernel(name):
                yield node.lineno, name


def test_only_core_and_the_backend_import_the_kernel():
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        name = path.relative_to(SOURCE).as_posix()
        if name == "Core.py" or name.startswith("pythonocc_backend/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        found += [f"{name}:{line} {what}" for line, what in _direct_access(tree)]
    assert not found, "Use topologicpy.Core instead of the kernel directly:\n" + "\n".join(found)


@pytest.mark.parametrize("code", [
    "import OCC.Core.gp", "from OCC.Core.gp import gp_Pnt", "from topologicpy import pythonocc_backend",
    "from .pythonocc_backend.cell import Cell", "importlib.import_module('OCC.Core.gp')",
])
def test_the_check_finds_every_kind_of_import(code):
    assert list(_direct_access(ast.parse(code)))


class _WithoutOptionalCapabilities:
    """The active kernel under another name, without the optional namespaces."""

    MISSING = ("IFCUtility", "Lineage", "NativeShape", "STEP")

    def __init__(self, kernel):
        self._kernel = kernel

    def __getattr__(self, name):
        if name in self.MISSING:
            raise AttributeError(name)
        return getattr(self._kernel, name)

    def Name(self):
        return "Plain"


@pytest.fixture
def plain_kernel():
    kernel = Core.Backend()
    Core.SetBackend(_WithoutOptionalCapabilities(kernel))
    yield
    Core.SetBackend(kernel)


def _box(x=0.0):
    return Cell.Prism(origin=Vertex.ByCoordinates(x, 0, 0))


def test_backend_name(plain_kernel):
    assert Core.BackendName() == "plain"


def test_provenance_is_reported_as_unsupported(plain_kernel):
    result, provenance = Topology.Union(_box(), _box(0.5), returnProvenance=True)
    assert Topology.IsInstance(result, "Topology")
    assert provenance.supported is False


def test_step_is_refused(plain_kernel, tmp_path):
    from topologicpy.io.step import STEPCodec
    path = tmp_path / "box.step"
    assert STEPCodec.save(_box(), str(path), silent=True) is False
    assert not path.exists()
    assert STEPCodec.load(str(path), silent=True) is None


def test_tpy_round_trip_without_native_shapes(plain_kernel, tmp_path):
    path = tmp_path / "box.tpy"
    assert Topology.Save(_box(), str(path), overwrite=True, silent=True)
    loaded = Topology.Load(str(path), silent=True)
    loaded = loaded[0] if isinstance(loaded, list) else loaded
    assert Topology.IsInstance(loaded, "Cell")
    assert Cell.Volume(loaded) == pytest.approx(1.0)


def test_step_round_trip(tmp_path):
    from topologicpy.io.step import STEPCodec
    path = tmp_path / "box.step"
    assert STEPCodec.save(_box(), str(path))
    assert Cell.Volume(STEPCodec.load(str(path))) == pytest.approx(1.0)


def test_grid_vertices_include_crossings():
    v = Vertex.ByCoordinates
    edges = [Edge.ByVertices([v(-1, 0, 0), v(1, 0, 0)]), Edge.ByVertices([v(0, -1, 0), v(0, 1, 0)])]
    assert len(Grid.Vertices(edges)) == 5


def test_cluster_direct_members_of_a_bare_shape():
    cluster = Cluster.ByTopologies([_box(), _box(5)])
    bare = Core.Cluster.ByOcctShape(Topology.OCCTShape(cluster))
    assert len(Cluster.Topologies(bare)) == 2


def test_identity_hash_of_a_lightweight_cluster():
    cluster = Cluster.ByTopologies([_box(), _box(5)])
    assert Core.NativeShape.IdentityHash(cluster) is not None


def test_solid_boolean_tells_empty_from_failed():
    result, is_empty = Core.IFCUtility.SolidBoolean(_box(), _box(5), "INTERSECTION")
    assert result is None and is_empty
    result, is_empty = Core.IFCUtility.SolidBoolean(_box(), _box(0.5), "INTERSECTION")
    assert not is_empty and Cell.Volume(result) == pytest.approx(0.5)
