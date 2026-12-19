# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Process-wide computational backend for IFC and TGraph."""
from importlib import import_module
from threading import RLock


class ComputeBackend:
    """Select Rust (default) or the original Python implementation.

    Python mode preserves the original execution paths, including SciPy.
    Rust mode requires the separately installed native extension; methods
    without a Rust kernel retain their existing implementation. Change the
    backend only between computations, never while another thread is working.
    """

    _mode = "rust"
    _native = None
    _calls = {}
    _lock = RLock()

    @staticmethod
    def Set(backend: str = "rust") -> str:
        """Set the global backend. Missing/incompatible Rust raises ImportError."""
        if not isinstance(backend, str) or backend.lower() not in ("python", "rust"):
            raise ValueError("backend must be 'python' or 'rust'")
        mode = backend.lower()
        with ComputeBackend._lock:
            if mode == "rust":
                ComputeBackend._Load()
            ComputeBackend._mode = mode
        return mode

    @staticmethod
    def _Load():
        # Lazy loading lets a user select Python even if the native wheel
        # is absent. A routed operation in default mode must load API v2.
        with ComputeBackend._lock:
            if ComputeBackend._native is not None:
                return ComputeBackend._native
            try:
                native = import_module("topologicpy_rust_native")
                required = ("hop_summaries", "weld_polygons", "ring_index",
                    "cluster_roots", "weighted_summaries", "brandes", "route_tree",
                    "bfs", "components", "clustering", "mst", "eigenvector",
                    "pagerank", "accessibility", "shortest_path", "traversal",
                    "parse_step_args", "transform_points", "ordered_components", "type_index",
                    "angular_exact", "low_link", "flow", "search_dijkstra")
                if native.API_VERSION != 2 or not all(callable(getattr(native,n,None)) for n in required):
                    raise ImportError("Incompatible native kernel API (v2 required)")
            except (ImportError, AttributeError, OSError) as exc:
                raise ImportError("Install the Phase 2 Rust extension (API_VERSION=2), or explicitly select Python using ComputeBackend.Set('python').") from exc
            ComputeBackend._native = native
            return native

    @staticmethod
    def _Run(name, *args, counter=None):
        result = getattr(ComputeBackend._Load(), name)(*args)
        ComputeBackend._Record(counter or "tgraph."+name)
        return result

    @staticmethod
    def _GraphRows(vertices, adjacency, edge_cost, vertex_cost, allowed_vertex):
        vertices = sorted(vertices)
        pos = {v:i for i,v in enumerate(vertices)}
        rows = [[(pos[v], float(edge_cost[e]), e) for v,e in adjacency[u]
                 if allowed_vertex.get(v,False)] for u in vertices]
        costs = [float(vertex_cost[u]) for u in vertices]
        # Preserve Python behaviour for exceptional nonfinite or overflowing costs.
        import math
        if any(not math.isfinite(w) or w<0 or w>1e300 for w in costs) or any(
                not math.isfinite(w) or w<0 or w>1e300 for r in rows for _,w,_ in r):
            ComputeBackend._Record("tgraph.routing.numeric_fallback")
            return None
        return vertices,pos,rows,costs

    @staticmethod
    def Get() -> str:
        """Return the current process-wide backend name."""
        return ComputeBackend._mode

    @staticmethod
    def Statistics(reset: bool = False) -> dict:
        """Return counts of native calls and explicit numerical fallbacks."""
        with ComputeBackend._lock:
            result = dict(ComputeBackend._calls)
            if reset:
                ComputeBackend._calls.clear()
            return result

    @staticmethod
    def _Record(name, amount=1):
        with ComputeBackend._lock:
            ComputeBackend._calls[name] = ComputeBackend._calls.get(name, 0) + amount

    @staticmethod
    def _HopSummaries(rows, sources=None, radius=None, maximum=False):
        # Conversion is included in public benchmark timing. Preserve compact
        # indices/order; dict rows represent the adjacency keys.
        adjacency = [list(row) for row in rows]
        sources = list(range(len(rows))) if sources is None else list(sources)
        result = ComputeBackend._Load().hop_summaries(adjacency, sources, radius, maximum)
        ComputeBackend._Record("tgraph.hop_summaries")
        return result

    @staticmethod
    def _WeldPolygons(polygons):
        result = ComputeBackend._Load().weld_polygons(polygons)
        ComputeBackend._Record("ifc.weld_polygons" if result is not None else "ifc.weld_polygons.precision_fallback")
        return result

    @staticmethod
    def _RingIndex(plan):
        rings = [[[list(map(float, p)) for p in ring] for ring in [outer, *holes]]
                 for outer, holes in plan]
        result = ComputeBackend._Load().ring_index(rings)
        ComputeBackend._Record("ifc.ring_index")
        return result

    @staticmethod
    def _ClusterRoots(n, pairs):
        result = ComputeBackend._Load().cluster_roots(n, pairs.tolist())
        ComputeBackend._Record("ifc.cluster_roots")
        return result
