from __future__ import annotations

from ._geometry import Geometry
from . import _exchange as Exchange
from . import _csg_lineage as Lineage
from .aperture import Aperture
from .attributes import DoubleAttribute, IntAttribute, ListAttribute, StringAttribute
from .cell import Cell, CellUtility
from .cell_complex import CellComplex
from .cluster import Cluster
from .context import Context
from .dictionary import Dictionary
from .edge import Edge, EdgeUtility
from .face import Face, FaceUtility
from .grid import Grid
from .shell import Shell, ShellUtility
from .topology import Topology, TopologyUtility
from .vertex import Vertex, VertexUtility
from .wire import Wire, WireUtility


def backend_name():
    return "PythonOCCBackend"


def namespaces():
    return [
        "Geometry", "Exchange", "Lineage",
        "Aperture", "Cell", "CellUtility", "CellComplex", "Cluster", "Context", "Dictionary",
        "DoubleAttribute", "Edge", "EdgeUtility", "Face", "FaceUtility",
        "Grid", "IntAttribute", "ListAttribute", "Shell",
        "ShellUtility", "StringAttribute", "Topology", "TopologyUtility",
        "Vertex", "VertexUtility", "Wire", "WireUtility",
    ]


_NAMESPACE_MAP = {
    "Geometry": Geometry, "Exchange": Exchange, "Lineage": Lineage,
    "Aperture": Aperture,
    "Cell": Cell,
    "CellUtility": CellUtility,
    "CellComplex": CellComplex,
    "Cluster": Cluster,
    "Context": Context,
    "Dictionary": Dictionary,
    "DoubleAttribute": DoubleAttribute,
    "Edge": Edge,
    "EdgeUtility": EdgeUtility,
    "Face": Face,
    "FaceUtility": FaceUtility,
    "Grid": Grid,
    "IntAttribute": IntAttribute,
    "ListAttribute": ListAttribute,
    "Shell": Shell,
    "ShellUtility": ShellUtility,
    "StringAttribute": StringAttribute,
    "Topology": Topology,
    "TopologyUtility": TopologyUtility,
    "Vertex": Vertex,
    "VertexUtility": VertexUtility,
    "Wire": Wire,
    "WireUtility": WireUtility,
}


class PythonOCCBackend:
    Geometry = Geometry
    Exchange = Exchange
    Lineage = Lineage
    Aperture = Aperture
    Cell = Cell
    CellUtility = CellUtility
    CellComplex = CellComplex
    Cluster = Cluster
    Context = Context
    Dictionary = Dictionary
    DoubleAttribute = DoubleAttribute
    Edge = Edge
    EdgeUtility = EdgeUtility
    Face = Face
    FaceUtility = FaceUtility
    Grid = Grid
    IntAttribute = IntAttribute
    ListAttribute = ListAttribute
    Shell = Shell
    ShellUtility = ShellUtility
    StringAttribute = StringAttribute
    Topology = Topology
    TopologyUtility = TopologyUtility
    Vertex = Vertex
    VertexCoordinates = staticmethod(Vertex.Coordinates)
    VertexUtility = VertexUtility
    Wire = Wire
    WireUtility = WireUtility

    @staticmethod
    def Name():
        return "PythonOCCBackend"

    @staticmethod
    def BackendName():
        return "PythonOCCBackend"

    @staticmethod
    def backend_name():
        return "PythonOCCBackend"

    @staticmethod
    def Namespaces():
        return namespaces()

    @staticmethod
    def namespaces():
        return namespaces()

    @staticmethod
    def Namespace(name):
        return _NAMESPACE_MAP.get(name, None)

# ---------------------------------------------------------------------------
# Compatibility call helper
# ---------------------------------------------------------------------------

def _instance_call(obj, method_name, *args, **kwargs):
    if obj is None:
        raise ValueError("Core.InstanceCall - Error: obj cannot be None.")
    if method_name is None:
        raise ValueError("Core.InstanceCall - Error: method_name cannot be None.")
    method = getattr(obj, method_name)
    if not callable(method):
        raise TypeError(f"Core.InstanceCall - Error: {method_name} is not callable.")
    return method(*args, **kwargs)


PythonOCCBackend.InstanceCall = staticmethod(_instance_call)
