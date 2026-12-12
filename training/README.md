# TopologicPy training

## From topology to spatial intelligence

**44 self-contained Jupyter lessons · 7 thematic modules · API target v0.9.96 (December 2026)**

This course develops practical modelling skills through small, predictable examples. It progresses from native geometry and topology to spatial analysis, graph abstractions, BIM and energy exchange, semantic reasoning, learning and design workflows. Each lesson includes objectives, annotated code, checks, a practice exercise and source links. The core curriculum uses TopologicPy public methods; TGraph is the graph model throughout. Optional external libraries are introduced explicitly where required.

## Start here

1. Install PythonOCC and TopologicPy into a dedicated Conda environment, or use your existing compatible environment. The environment below is a proposed setup based on the original course; it was not created or solved in the present execution environment.
2. Launch JupyterLab from the course root and open the first notebook. Select the Python kernel corresponding to your environment.
3. Restart the kernel and run all cells. Start with the foundations, then progress through each theme or select an independent lesson.
4. Read the output and assertions, then complete the practice exercise. If an assertion fails, investigate the actual geometry or graph result before proceeding.

```bash
conda env create -f environment.yml
conda activate topologicpy-training
python -m pip install topologicpy==0.9.96
python -m pip install -r requirements-core.txt
python -m ipykernel install --user --name topologicpy-training --display-name "Python 3 (TopologicPy training)"
jupyter lab
```

For a development checkout use `python -m pip install -e /path/to/topologicpy` instead of the PyPI installation. The code targets the main branch as inspected on 12 December 2026 (version.py reports 0.9.96); some recently changed methods may need the latest checkout rather than the 5 December wheel. In particular, confirm the LLM patch and IFC analytical API are present. All lessons use the PythonOCC backend. Do not switch backends in a running kernel.

### Optional dependencies

Install only what you need for each advanced lesson. See `requirements-optional.txt` for the collection of optional packages. Use the correct CPU/GPU PyTorch wheels for your machine. OpenStudio/EnergyPlus annual simulation is outside this course. External services and LLM calls are disabled by default; enable the live LLM cell only with an API key and explicit consent to cost/network use.

## Course index

### Foundations

| Lesson | Topic | Dependencies |
|---|---|---|
| 01 | [Vertices, edges and tolerances](01_Foundations/01_vertices_edges.ipynb) | Core |
| 02 | [The topological hierarchy](01_Foundations/02_topological_hierarchy.ipynb) | Core |
| 03 | [CellComplex and shared topology](01_Foundations/03_cellcomplex.ipynb) | Core |
| 04 | [Dictionaries and semantic metadata](01_Foundations/04_dictionaries.ipynb) | Core |
| 05 | [Visualisation and communication](01_Foundations/05_visualisation.ipynb) | Core |

### Geometry and Modeling

| Lesson | Topic | Dependencies |
|---|---|---|
| 06 | [Profiles, holes and offsets](02_Geometry_and_Modeling/06_profiles_openings.ipynb) | Core |
| 07 | [Apertures and host associations](02_Geometry_and_Modeling/07_apertures.ipynb) | Core |
| 08 | [Transformations and Boolean modelling](02_Geometry_and_Modeling/08_transforms_booleans.ipynb) | Core |
| 09 | [Constructive solid geometry expression graphs](02_Geometry_and_Modeling/09_csg_expression.ipynb) | Core |
| 10 | [Triangulation and mesh data](02_Geometry_and_Modeling/10_mesh.ipynb) | Core |
| 11 | [Maximal edges and faces](02_Geometry_and_Modeling/11_maximal_edges_faces.ipynb) | Core |
| 12 | [Semantic aggregation of cells](02_Geometry_and_Modeling/12_maximal_cells.ipynb) | Core |
| 13 | [Maximal wires and shells](02_Geometry_and_Modeling/13_maximal_wires_shells.ipynb) | Core |
| 14 | [Contents and procedural provenance](02_Geometry_and_Modeling/14_provenance.ipynb) | Core |

### Spatial Analysis

| Lesson | Topic | Dependencies |
|---|---|---|
| 15 | [Spatial metrics and containment](03_Spatial_Analysis/15_spatial_metrics.ipynb) | Core |
| 16 | [Spatial indexing and clash detection](03_Spatial_Analysis/16_bvh_clash.ipynb) | Core |
| 17 | [Isovists and visual access](03_Spatial_Analysis/17_isovists.ipynb) | Core |
| 18 | [Spatial clustering](03_Spatial_Analysis/18_clustering.ipynb) | Core |

### Graphs and Networks

| Lesson | Topic | Dependencies |
|---|---|---|
| 19 | [TGraph fundamentals](04_Graphs_and_Networks/19_tgraph_basics.ipynb) | Core |
| 20 | [Graphs from spatial topology](04_Graphs_and_Networks/20_graph_from_topology.ipynb) | Core |
| 21 | [Weighted and directed routing](04_Graphs_and_Networks/21_shortest_paths.ipynb) | Core |
| 22 | [Centrality, depth and space syntax](04_Graphs_and_Networks/22_centrality.ipynb) | Core |
| 23 | [Graph abstraction: paths, line and quotient graphs](04_Graphs_and_Networks/23_graph_abstraction.ipynb) | Core |
| 24 | [Connectivity, bridges and graph matching](04_Graphs_and_Networks/24_graph_structure.ipynb) | Core |
| 25 | [Visibility, axial and segment networks](04_Graphs_and_Networks/25_visibility_networks.ipynb) | Core |

### Interoperability and BIM

| Lesson | Topic | Dependencies |
|---|---|---|
| 26 | [Topology exchange: JSON and TPY](05_Interoperability_and_BIM/26_topology_exchange.ipynb) | Core |
| 27 | [CAD and vector document import](05_Interoperability_and_BIM/27_cad_import.ipynb) | Core + PDF/DXF extras |
| 28 | [IFC inspection and geometry extraction](05_Interoperability_and_BIM/28_ifc_geometry.ipynb) | Core |
| 29 | [IFC semantic graphs](05_Interoperability_and_BIM/29_ifc_graph.ipynb) | Core |
| 30 | [IFC to analytical spatial models](05_Interoperability_and_BIM/30_ifc_analytical.ipynb) | Core + user IFC |
| 31 | [Analytical geometry to energy models](05_Interoperability_and_BIM/31_energy_exchange.ipynb) | Core + OpenStudio |
| 32 | [Honeybee and HBJSON exchange](05_Interoperability_and_BIM/32_honeybee.ipynb) | Core + honeybee-core + honeybee-energy |

### Semantics and AI

| Lesson | Topic | Dependencies |
|---|---|---|
| 33 | [Graph databases and RDF](06_Semantics_and_AI/33_rdf_graph.ipynb) | Core + rdflib |
| 34 | [Querying property graphs with GQL](06_Semantics_and_AI/34_gql.ipynb) | Core |
| 35 | [RDF ontology and reasoning](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | Core + rdflib |
| 36 | [Language models and structured output](06_Semantics_and_AI/36_llm.ipynb) | Core + optional OpenAI SDK/API key |
| 37 | [Artificial neural networks with ANN](06_Semantics_and_AI/37_ann.ipynb) | Core + torch |
| 38 | [Graph machine learning with TGraph and PyG](06_Semantics_and_AI/38_graph_ml.ipynb) | Core + torch + torch-geometric |
| 39 | [TopologicPy PyG: dataset and training workflow](06_Semantics_and_AI/39_pyg_runner.ipynb) | Core + torch + torch-geometric |

### Design Workflows

| Lesson | Topic | Dependencies |
|---|---|---|
| 40 | [Parametric design and optimisation](07_Design_Workflows/40_parametric_optimisation.ipynb) | Core |
| 41 | [Parametric multi-storey building](07_Design_Workflows/41_parametric_building.ipynb) | Core |
| 42 | [Shape grammars and rule application](07_Design_Workflows/42_shape_grammar.ipynb) | Core |
| 43 | [Construction from maximal geometry](07_Design_Workflows/43_construction_representations.ipynb) | Core |
| 44 | [Capstone: spatial model to analysis and exchange](07_Design_Workflows/44_integrated_workflow.ipynb) | Core |

## Data and outputs

Included inputs are in `data/`. Notebook paths resolve from the notebook theme folder or course root; execute one notebook per fresh kernel. New files are written to a local `results/` directory and can be regenerated. All data is synthetic or copied from the supplied archive. See [data provenance and missing datasets](data/README.md). The analytical IFC lesson requires a representative `data/building.ifc`; it reports the absence of that input without claiming reconstruction succeeded.

## Audit and validation

- [Audit and migration decisions](AUDIT.md), with a row for each of the 98 source notebooks. `AUDIT.csv` is the machine-readable crosswalk.
- `API_INDEX.csv`: static call inventory with lesson references.
- `static_verification.json`: per-notebook syntax and structural validation and SHA-256 checksums.
- `verify.py`: clean-kernel execution verifier, designed to run locally.

**Validation status:** All 44 notebooks passed structural validation and Python compilation. Geometry, graph and optional dependency execution has not been verified in this environment because the TopologicPy/PythonOCC runtime is unavailable. Assertions in lessons are expected results, not recorded test passes. The original 0.9.86 execution records are not carried forward. The default verifier excludes optional/external-input lessons unless requested and records the actual results.

```bash
python verify.py --static
python verify.py --only 01 02 03 04 05
python verify.py
python verify.py --all
```

The default execution checks all core lessons, with a fresh kernel and isolated working directory per notebook. `--all` includes optional dependencies and the IFC input exercise; missing external inputs and disabled live API calls are marked explicitly. `--only` accepts lesson numbers. The verifier saves a report with pass/fail/skip status, errors, environment details and durations.
