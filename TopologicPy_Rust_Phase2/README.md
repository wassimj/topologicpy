# TopologicPy Rust Phase 2 (experimental)

This is a substantial continuation of the 16 December 2026 pilot. It is based on the two original supplied modules and the Phase 1 pilot. It does **not** claim that all TGraph and IFC methods have been migrated. Their public signatures and the original Python bodies remain in place. The new native extension exposes 24 kernels (up from 4).

## Install or upgrade on the existing Windows workstation

Extract the ZIP. In Anaconda PowerShell Prompt, activate the existing environment and change directory to the extracted `TopologicPy_Rust_Phase2` folder. Rust, Cargo and the MSVC build tools should already be installed from Phase 1.

```powershell
conda activate topologicpy-occ8
python -m pip install --upgrade --force-reinstall .\native
python -c "import topologicpy_rust_native as r; print(r.API_VERSION)"
```

**The output must be 2.** The Phase 1 wheel/API is incompatible with this dispatcher. Close Jupyter kernels using the old extension before upgrading, especially on Windows.

Back up the three existing modules and copy the new ones into the checkout. Replace the path if your checkout is elsewhere.

```powershell
$repo = "C:\Users\sarwj\OneDrive - Cardiff University\Documents\GitHub\topologicpy"
$dest = Join-Path $repo "src\topologicpy"
foreach ($name in "IFC.py","TGraph.py","ComputeBackend.py") {
    Copy-Item (Join-Path $dest $name) (Join-Path $dest "$name.phase1.bak")
    Copy-Item (Join-Path ".\src\topologicpy" $name) (Join-Path $dest $name)
}
python -m pip install -e "$repo"
python -c "from topologicpy.ComputeBackend import ComputeBackend as B; print(B.Get()); print(B.Set('python')); print(B.Set('rust'))"
```

Expected output: rust, python, rust. Use a fresh Jupyter kernel.

## Global switch

```python
from topologicpy.ComputeBackend import ComputeBackend
ComputeBackend.Get()          # rust in a fresh session
ComputeBackend.Set("python")  # explicit original execution path
ComputeBackend.Set("rust")    # opt back in to Rust
ComputeBackend.Statistics()  # native calls and explicit compatibility/numeric fallbacks
```

The Rust module is loaded lazily. Rust default mode does not require a native import just to import IFC or TGraph, so Python can be selected immediately even if the extension is absent. However, the first routed native operation must load API v2 successfully. Missing/incompatible native extension raises ImportError; it does not silently select Python. Some pre-existing public error-handling wrappers may catch that exception; explicitly call Set("rust") once to check installation. Switch between computations; do not change the global mode concurrently with computations. Result caches in TGraph AnalysisContext are backend-separated.

## Kernel coverage

| Family | Native implementation in this release | Original code still used |
|---|---|---|
| TGraph distance analyses | Unweighted BFS summaries, weighted Dijkstra summaries | Python graph preparation, annotations, normalization |
| Betweenness centrality | Brandes, weighted/unweighted, edge/vertex; same zero-cost tie convention | Existing preparation, edge bundling, result normalization |
| Shortest paths and trees | Ordinary additive Dijkstra, A* with Python-computed heuristic, minimum-hop tree ties, filtered/callback-evaluated costs | Turn-dependent state search and dynamic turn callbacks; numeric fallbacks |
| K-shortest and depth maps | Strict Dijkstra helper with exclusions and no deadline | Deadline-aware Dijkstra, Yen orchestration |
| Traversal and graph structure | DFS/BFS, components, low-link articulation/bridge/block traversal | Stable record preparation, returns/annotations |
| Clustering | Triangle/link counts | Clustering normalization |
| Spanning trees | Kruskal edge selection | Construction and metadata of returned graph |
| Iterative centrality | PageRank, EigenvectorCentrality, AccessibilityCentrality | Python normalization/annotations; other spectral methods |
| Angular | Exact angular centrality with an angular radius or no radius | Exact Pareto metric/hop bounded search; Tulip/Depthmap traversal; segment construction |
| Flow | Edmonds-Karp and successive shortest augmenting path residual updates, including potentials | Flow assembly, metadata, path decomposition and cuts |
| IFC STEP parsing | Batched standard ASCII arguments, nested calls/aggregates, references and basic strings/enums | Byte splitting/header matching; escaped strings, non-ASCII, UNKNOWN logical sentinel, large integers and unsupported/malformed records use original parser |
| IFC placement | Batched transformation using original normalized points and 3x4 affine formula | Placement resolution and single-point operations |
| IFC entity indexing | Stable type index (IFCModel) | Other semantic/relationship indexes, metadata, caches |
| IFC mesh | Phase 1 closed-shell welding | Numerical fallback, collinearity, noding, incidence, geometry validation |
| IFC shared interfaces | Phase 1 exact ring interning, union-find; independent reconstruction component grouping | GEOS/STRtree contact detection, KDTree, segment subdivision, OCCT construction and verification |

No OCCT or GEOS algorithm has been replaced. More than half the methods contain no identified static path to a native-capable helper. `migration_coverage.csv` enumerates active method definitions in the three top-level classes (TGraph, IFC, IFCFastTopology). A "static path" is a conservative syntax-based indication of a potentially native call and is not a guarantee that a particular argument configuration executes Rust. It also misses dynamic calls, callbacks and imported aliases. "No static path identified" does not mean that a method is necessarily computationally expensive or that it should be rewritten (e.g., getters, Python object management, geometry backend invocation).

Remaining high-priority work: turn-dependent routing and timed searches, Tulip/Pareto angular routines, graph isomorphism/matching, community algorithms, visibility kernels, IFC geometry candidate/segment tests and additional IFC semantic indexing. Preserve existing Python/GEOS/OCCT semantics and prove parity for each. Full migration also requires original test/regression datasets and an available Rust compiler.

## Validate before performance testing

```powershell
python -m unittest discover -s tests -v
```

The suite checks Phase 1 and new graph/IFC algorithms and verifies Rust call counters. If the native class is skipped, API 2 is missing. Run the full TopologicPy regression suite with explicit Python and then with Rust mode, especially the IFC analytical model corpus. Do not publish the revision to PyPI until the tests pass against the compiled extension.

Run `IFC_TGraph_Rust_Phase2_Benchmarks.ipynb`. It preserves the Python/SciPy baseline, verifies equality, alternates timing order, measures bridge conversion, and retains the optional real-IFC benchmark. The notebook is intentionally unexecuted. It restores Rust mode in its last cell.

## Validation performed in the preparation environment

- Python source imports and syntax checks; fresh-session Rust default; Python-mode baseline tests.
- 20 test methods passed using a temporary Python stand-in for the native module. This checked integration, fixtures, expected APIs, metadata reconstruction and counters. The temporary module is **not included**.
- The Rust compiler, Cargo, full TopologicPy PythonOCC environment and real IFC regression corpus were unavailable. Native v2 compilation, native algorithm parity and benchmarks remain unverified; no Rust v2 performance measurements or full-migration claims are made.

## Rollback

Use ComputeBackend.Set("python") to disable Rust kernels. If needed, restore all three Phase 1 backups and reinstall the previous Phase 1 native wheel from its native directory. Restart Python.

License: new source LGPL-3.0-or-later. Original supplied notices remain intact.
