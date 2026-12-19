# TopologicPy Rust pilot: IFC and TGraph

Experimental drop-in replacements for the supplied IFC and TGraph revisions (16 December 2026). The source archive leaves your installed TopologicPy package, its PythonOCC backend and its public API intact until you install the three Python files. Rust is an optional, separately built extension; no Rust build is necessary to use Python mode.

## 1. Install in your existing Windows conda environment

Prerequisites for building the native extension: Rust stable (rustup, MSVC target), Microsoft C++ Build Tools with the Desktop development with C++ workload, and the normal TopologicPy environment. The first native build requires network access to download the pinned PyO3 crate and build dependencies. See https://rustup.rs/ and https://www.maturin.rs/.

Extract this ZIP. Open Anaconda PowerShell Prompt in the extracted **TopologicPy_Rust_Pilot** directory.

```powershell
conda activate topologicpy-occ8
rustc --version
cargo --version
python -m pip install .\native
python -c "import topologicpy_rust_native as r; print(r.API_VERSION)"
```

The final command must print 1. The build installs a native extension into the active Python environment; it does not replace TopologicPy. If your Rust installation is missing, install it and reopen the shell before running those commands.

### Install the Python replacements

Back up your existing files before overwriting. Run these commands from the extracted pilot directory. Set `$repo` to the path to your current TopologicPy checkout.

```powershell
$repo = "C:\Users\sarwj\OneDrive - Cardiff University\Documents\GitHub\topologicpy"
$dest = Join-Path $repo "src\topologicpy"
Copy-Item (Join-Path $dest "IFC.py") (Join-Path $dest "IFC.py.pre-rust.bak")
Copy-Item (Join-Path $dest "TGraph.py") (Join-Path $dest "TGraph.py.pre-rust.bak")
Copy-Item .\src\topologicpy\IFC.py $dest
Copy-Item .\src\topologicpy\TGraph.py $dest
Copy-Item .\src\topologicpy\ComputeBackend.py $dest
python -m pip install -e "$repo"
python -c "from topologicpy.ComputeBackend import ComputeBackend; print(ComputeBackend.Get()); print(ComputeBackend.Set('rust')); print(ComputeBackend.Set('python'))"
```

Expected output: python, rust, python. Restart your Jupyter kernel after replacement. If working on a different Git branch, compare source revisions before overwriting.

## 2. Global switch

```python
from topologicpy.ComputeBackend import ComputeBackend

ComputeBackend.Set("python")  # default; original Python paths, including SciPy
ComputeBackend.Set("rust")    # selected native kernels, original paths elsewhere
print(ComputeBackend.Get())
print(ComputeBackend.Statistics())
```

The switch is process-wide and shared by both classes. Set it between computations, not during concurrent computations. It is not persisted between Python sessions. If Rust fails to import, setting Rust mode raises an ImportError and leaves the previous mode unchanged. There is no silent extension-import fallback. Native execution errors are not intentionally suppressed by the dispatcher, although existing public IFC reconstruction error handling still applies. TGraph AnalysisContext result keys include the backend to prevent cross-mode result reuse.

## 3. Scope of the pilot

| Kernel | Existing caller(s) | Rust work | Retained original work |
|---|---|---|---|
| Unweighted distance summaries | TGraph.MeanDepth, Diameter, ordinary vertex ClosenessCentrality, Integration (HH and ordinary unweighted) | Compact BFS for each source, total depth, reachable count, optional maximum, inclusive radius | Graph construction, active/stable index mapping, normalization, annotations and other algorithms |
| Weld polygon vertices | IFCFastTopology._closed_polygon_mesh | 3D spatial hash covering the same 27 neighbouring buckets, preserving candidate order, first representative and ring indices | Collinearity checks, polygon noding, shell closure, incidence and connectivity |
| Index shared rings and representative clusters | IFC._AnalyticalNew_shared_ring_graph | Exact finite-coordinate indexing, min-index union-find | SciPy KDTree queries and tolerance checks, segment subdivision, ring validation, native topology generation |

Weighted graph analyses, edge-based/ angular centralities, betweenness, path routing, IFC STEP parser, GEOS operations and OCCT are unchanged. Rust mode on those methods does not imply Rust execution. The shared-ring stage is part of the analytical model reconstruction pipeline; its contribution to overall runtime is model-dependent.

Welding falls back to the original Python loop when geometry includes non-finite, out-of-range, non-3D or near-threshold coordinates, avoiding an artificial numerical decision at the welding tolerance. For this pilot, normal 3D numeric input is expected. The Rust kernels are single-threaded with the GIL released for computation; conversion between Python and Rust is included in the benchmark. No new parallelism or changes to the IFC reconstruction algorithm are introduced.

## 4. Run the notebook

Open `IFC_TGraph_Rust_Benchmarks.ipynb` in the active conda environment, from this extracted directory. It imports your installed TopologicPy. The benchmark helpers are embedded in the notebook, so that notebook can also be copied separately. It checks that the native kernels actually ran using counters, asserts agreement, alternates the timing order, and reports median times, raw samples and speedups. No speedup is assumed. Existing SciPy optimisations are part of the Python baseline. Synthetic benchmarks isolate selected operations; an optional cell measures the actual IFC.AnalyticalModel pipeline on your own IFC file, with native incidence and geometry signature checks.

## 5. Run parity tests

From the extracted directory, after installation:

```powershell
python -m unittest discover -s tests -v
```

Native tests cover directed and undirected graphs, disconnected and inactive vertices, parallel edges, loops, radii, cache isolation, weighted fallback, closed shells, welding threshold fallback, shared-ring perturbations, holes and T-junctions. A skipped NativeParity test class means the Rust extension is unavailable, so the native tests have not run.

## 6. Validation status and limitations

- Python syntax/import and baseline tests passed in the preparation environment.
- All 11 test methods passed with a temporary **Python stand-in** for the native bridge to check dispatch and fixtures. That stand-in is not included or used by the delivered project.
- The preparation environment did not have rustc, cargo, maturin, TopologicPy's full geometry environment or the real IFC regression models. The Rust extension has **not been compiled or executed**, and performance is **not measured**. Run the actual native parity tests before trusting the results and run your existing full TopologicPy regression suite with Python mode and then Rust mode. Keep the supplied original versions available.
- The optional IFC end-to-end cell checks validity, counts and the native persistence geometry signature. This is a useful comparison, not complete evidence of interchangeable IFC semantics. Continue comparing space/boundary/opening provenance and existing model-specific regression results separately.

## 7. Roll back

Set `ComputeBackend.Set("python")` to disable Rust kernel use. To remove the pilot entirely, restore the two backed-up Python files and remove ComputeBackend.py; restart Python. The native wheel can be separately removed with `python -m pip uninstall topologicpy-rust-native`.

License: new pilot source is LGPL-3.0-or-later. The two supplied Python files retain their original notices.
