# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Process-wide opt-in computational backend for IFC and TGraph."""
from importlib import import_module
from threading import RLock


class ComputeBackend:
    """Select Python (default) or the experimental Rust kernels.

    Python mode preserves the original execution paths, including SciPy.
    Rust mode requires the separately installed native extension; methods
    without a Rust kernel retain their existing implementation. Change the
    backend only between computations, never while another thread is working.
    """

    _mode = "python"
    _native = None
    _calls = {}
    _lock = RLock()

    @staticmethod
    def Set(backend: str = "python") -> str:
        """Set the global backend. Missing/incompatible Rust raises ImportError."""
        if not isinstance(backend, str) or backend.lower() not in ("python", "rust"):
            raise ValueError("backend must be 'python' or 'rust'")
        mode = backend.lower()
        with ComputeBackend._lock:
            if mode == "rust":
                try:
                    native = import_module("topologicpy_rust_native")
                    if native.API_VERSION != 1 or not all(callable(getattr(native, name, None)) for name in (
                        "hop_summaries", "weld_polygons", "ring_index", "cluster_roots"
                    )):
                        raise ImportError("Incompatible native kernel API")
                except (ImportError, AttributeError, OSError) as exc:
                    raise ImportError("Install the pilot's Rust extension using the README before selecting Rust.") from exc
                ComputeBackend._native = native
            ComputeBackend._mode = mode
        return mode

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
    def _Record(name):
        with ComputeBackend._lock:
            ComputeBackend._calls[name] = ComputeBackend._calls.get(name, 0) + 1

    @staticmethod
    def _HopSummaries(rows, sources=None, radius=None, maximum=False):
        # Conversion is included in public benchmark timing. Preserve compact
        # indices/order; dict rows represent the adjacency keys.
        adjacency = [list(row) for row in rows]
        sources = list(range(len(rows))) if sources is None else list(sources)
        result = ComputeBackend._native.hop_summaries(adjacency, sources, radius, maximum)
        ComputeBackend._Record("tgraph.hop_summaries")
        return result

    @staticmethod
    def _WeldPolygons(polygons):
        result = ComputeBackend._native.weld_polygons(polygons)
        ComputeBackend._Record("ifc.weld_polygons" if result is not None else "ifc.weld_polygons.precision_fallback")
        return result

    @staticmethod
    def _RingIndex(plan):
        rings = [[[list(map(float, p)) for p in ring] for ring in [outer, *holes]]
                 for outer, holes in plan]
        result = ComputeBackend._native.ring_index(rings)
        ComputeBackend._Record("ifc.ring_index")
        return result

    @staticmethod
    def _ClusterRoots(n, pairs):
        result = ComputeBackend._native.cluster_roots(n, pairs.tolist())
        ComputeBackend._Record("ifc.cluster_roots")
        return result
