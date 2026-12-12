# Audit and migration record

## Scope and method

Inspected **98 original instructional/research notebooks** (82 at the archive root and 16 under tutorials), and excluded 8 checkpoint copies. The supplied ZIP remains the original research archive. Every notebook was parsed and its code cells, Markdown cells, API call patterns, paths, setup statements, saved outputs and raw-Python syntax were inventoried. The course is a rewrite with a deliberate thematic sequence. The flags are static observations, not proof that a particular old notebook fails at runtime. The current source was inspected via the repository, rather than assuming the old v0.9.86 verification applies to the new material.

Created **44** replacement lessons. The per-file crosswalk below specifies whether material was rewritten, consolidated or excluded, and where the concepts now appear. Research artefacts, old binaries, saved visualisations, benchmarking results and checkpoints are excluded from the training package. Keep the original ZIP separately if you need to reproduce the research.

## Findings

- machine-specific path: 70 notebooks
- in-notebook setup/path mutation: 69 notebooks
- sparse annotation: 36 notebooks
- saved output removed: 24 notebooks
- hard-coded v0.9.86: 16 notebooks
- legacy Graph usage (review imports): 7 notebooks
- DGL-specific API: 5 notebooks
- legacy static ML workflow: 4 notebooks
- none detected by static scan: 4 notebooks
- obsolete CSG methods: 1 notebooks
- obsolete gbXML spelling: 1 notebooks

The principal changes are the removal of legacy Graph imports, replacement of the outdated CSG expression calls, replacement of static DGL/PyG workflows, relative asset paths, removal of obsolete version assertions and clearing all cached outputs. The course introduces new lessons for current maximal topology methods, contents/provenance, IFC analytical reconstruction, LLM and native ANN/PyG workflows.

## Per-notebook decisions

The `AUDIT.csv` includes additional metrics, API call lists and flags for every original notebook. A lesson reference indicates thematic replacement, not full feature parity.

| Original notebook | Decision | Replacement lesson(s) | Reason |
|---|---|---|---|
| `ACADIA23_BGR_TrainingValidationTesting.ipynb` | Rewrite | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Legacy DGL training and local CSV/checkpoint paths; modern synthetic TGraph/PyG exercises replace the workshop pipeline. |
| `ACADIA23_BuildingGenerator.ipynb` | Consolidate | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb), [41](07_Design_Workflows/41_parametric_building.ipynb) | Building generator and classifier are split into parametric modelling and learning; trained checkpoint excluded. |
| `ACADIA23_Day1.ipynb` | Consolidate | [01](01_Foundations/01_vertices_edges.ipynb), [02](01_Foundations/02_topological_hierarchy.ipynb), [03](01_Foundations/03_cellcomplex.ipynb), [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb), [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb) | Unannotated introductory workshop examples now covered progressively. |
| `ACADIA23_GML_D02_Topologicpy_Tutorial.ipynb` | Consolidate | [04](01_Foundations/04_dictionaries.ipynb), [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb), [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb), [22](04_Graphs_and_Networks/22_centrality.ipynb) | Topology attributes and graph depth now use the current TGraph workflow. |
| `ACADIA23_GraphCSVImport.ipynb` | Rewrite | [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Old DGL CSV and private BREP input replaced by generated schema-controlled data. |
| `AdjacentVerticesByCompassDirection.ipynb` | Consolidate | [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb), [21](04_Graphs_and_Networks/21_shortest_paths.ipynb) | Core indexed adjacency is taught; specialised compass/vector search left as extension. |
| `AlignVertices.ipynb` | Consolidate | [08](02_Geometry_and_Modeling/08_transforms_booleans.ipynb), [15](03_Spatial_Analysis/15_spatial_metrics.ipynb) | Large experimental geometry cleanup and legacy Graph code omitted; transforms and geometric queries retained. |
| `ANN-new.ipynb` | Rewrite | [37](06_Semantics_and_AI/37_ann.ipynb) | Replaced external datasets, machine paths and saved models with a synthetic ANN example. |
| `Betweenness_Centrality.ipynb` | Rewrite | [22](04_Graphs_and_Networks/22_centrality.ipynb) | Direct current TGraph metric calls and a predictable reference network. |
| `Building_Tower.ipynb` | Rewrite | [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb), [41](07_Design_Workflows/41_parametric_building.ipynb), [44](07_Design_Workflows/44_integrated_workflow.ipynb) | Parametric building and graph derivation retained with consistent dimensions. |
| `BVH.ipynb` | Rewrite | [16](03_Spatial_Analysis/16_bvh_clash.ipynb) | Separate broad-phase AABB overlap from exact geometric intersection. |
| `Chessboard.ipynb` | Consolidate | [06](02_Geometry_and_Modeling/06_profiles_openings.ipynb), [07](02_Geometry_and_Modeling/07_apertures.ipynb), [17](03_Spatial_Analysis/17_isovists.ipynb) | Multiple loosely related experiments and missing IFC replaced by focused profile, aperture and isovist lessons. |
| `Clustering.ipynb` | Rewrite | [18](03_Spatial_Analysis/18_clustering.ipynb) | Small deterministic K-means and DBSCAN demonstration. |
| `CombinatorialSubComponents.ipynb` | Consolidate | [03](01_Foundations/03_cellcomplex.ipynb), [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb) | Spatial decomposition and graph grouping retained; combinatorial enumeration omitted as a specialist topic. |
| `CSG.ipynb` | Rewrite | [08](02_Geometry_and_Modeling/08_transforms_booleans.ipynb), [09](02_Geometry_and_Modeling/09_csg_expression.ipynb) | Old expression methods superseded by Init/Source/operation/Evaluate workflow. |
| `dataset-testing-PyG-local.ipynb` | Consolidate | [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Research-specific group-aware regression preparation is replaced with a generated dataset; grouped splits discussed. |
| `DGL-Classification-CSV.ipynb` | Replace | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | DGL-specific workflow excluded from the main course; current PyG wrapper taught. |
| `DGL-Classification-DGCNN.ipynb` | Replace | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | External DGCNN and legacy DGL model pipeline excluded. |
| `Edge_Face_Metrics.ipynb` | Consolidate | [02](01_Foundations/02_topological_hierarchy.ipynb), [10](02_Geometry_and_Modeling/10_mesh.ipynb), [11](02_Geometry_and_Modeling/11_maximal_edges_faces.ipynb), [15](03_Spatial_Analysis/15_spatial_metrics.ipynb) | Basic measures and continuous geometry covered directly. |
| `EnergyModel.ipynb` | Rewrite | [07](02_Geometry_and_Modeling/07_apertures.ipynb), [30](05_Interoperability_and_BIM/30_ifc_analytical.ipynb), [31](05_Interoperability_and_BIM/31_energy_exchange.ipynb), [32](05_Interoperability_and_BIM/32_honeybee.ipynb) | Private BREP and simulation setup replaced by a synthetic room, energy exchange and explicit optional inputs. |
| `ExportToGLB.ipynb` | Consolidate | [10](02_Geometry_and_Modeling/10_mesh.ipynb), [26](05_Interoperability_and_BIM/26_topology_exchange.ipynb) | Large bespoke GLB exporter removed; native mesh data and JSON/TPY exchange taught. GLB export is not reproduced. |
| `FaceByOffsetArea.ipynb` | Consolidate | [06](02_Geometry_and_Modeling/06_profiles_openings.ipynb) | Profile offset basics retained; target-area optimisation excluded from the core example. |
| `GA.ipynb` | Consolidate | [40](07_Design_Workflows/40_parametric_optimisation.ipynb) | Geometric objective and explicit search retained; genetic algorithm implementation not reproduced. |
| `GQL.ipynb` | Rewrite | [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb), [34](06_Semantics_and_AI/34_gql.ipynb) | IFC property graph and small read-only GQL exercise; mutation examples excluded. |
| `GraphBooleans.ipynb` | Consolidate | [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb), [24](04_Graphs_and_Networks/24_graph_structure.ipynb) | Graph abstraction and matching covered; graph Boolean operators are not individually demonstrated. |
| `GraphByIFCPath.ipynb` | Rewrite | [28](05_Interoperability_and_BIM/28_ifc_geometry.ipynb), [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb) | Relative fixture and current IFC/TGraph signatures. |
| `GraphGrammars.ipynb` | Consolidate | [42](07_Design_Workflows/42_shape_grammar.ipynb) | ShapeGrammar rule matching and application replace the small geometric grammar experiment. |
| `GraphIsomrphismMatching.ipynb` | Rewrite | [24](04_Graphs_and_Networks/24_graph_structure.ipynb) | Legacy Graph operations removed; explicit TGraph pattern matching. |
| `GraphRAG01.ipynb` | Consolidate | [34](06_Semantics_and_AI/34_gql.ipynb), [36](06_Semantics_and_AI/36_llm.ipynb) | Property queries and optional structured LLM output taught; no external vector database. |
| `GraphRAG02.ipynb` | Consolidate | [34](06_Semantics_and_AI/34_gql.ipynb), [36](06_Semantics_and_AI/36_llm.ipynb) | Mixed legacy graph/RAG prototype removed; graph query and LLM configuration kept separate. |
| `GraphRAG03.ipynb` | Consolidate | [24](04_Graphs_and_Networks/24_graph_structure.ipynb), [34](06_Semantics_and_AI/34_gql.ipynb), [36](06_Semantics_and_AI/36_llm.ipynb) | Graph pattern retrieval, GQL and optional structured generation; no claim of a complete RAG system. |
| `GraphRAGTopologicPy_POC-3_Claude.ipynb` | Exclude prototype | [36](06_Semantics_and_AI/36_llm.ipynb) | Large provider-specific proof of concept; secure configuration and optional structured output retained. |
| `GraphViz.ipynb` | Consolidate | [05](01_Foundations/05_visualisation.ipynb), [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb) | Core Plotly display and graph labels retained; GraphViz-specific export not taught. |
| `Graph_Bridges_Cuts.ipynb` | Rewrite | [24](04_Graphs_and_Networks/24_graph_structure.ipynb) | Bridge and component checks on an interpretable network. |
| `Graph_Partition.ipynb` | Consolidate | [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb), [24](04_Graphs_and_Networks/24_graph_structure.ipynb) | Quotient grouping and connected components taught; dedicated partition heuristics omitted. |
| `Graph_TGraph_NetworkX_Benchmark.ipynb` | Exclude benchmark | — | Performance comparison is a research benchmark; stale timings and CSV results excluded. |
| `IFC4-RV-Exporter.ipynb` | Consolidate | [28](05_Interoperability_and_BIM/28_ifc_geometry.ipynb) | Native IFC reading covered; full IFC Reference View authoring and certification workflow excluded. |
| `IFC_Explainable_Semantic_Building_Graph_Tutorial.ipynb` | Rewrite | [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb), [33](06_Semantics_and_AI/33_rdf_graph.ipynb), [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | Portable IFC graph, RDF and inference examples; project-specific ontology normalisation omitted. |
| `IFC_Healing_Semantic_Relationships.ipynb` | Exclude project workflow | [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb), [30](05_Interoperability_and_BIM/30_ifc_analytical.ipynb), [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | IFC graph and analytical reconstruction covered; automatic semantic healing omitted pending a suitable fixture and validation protocol. |
| `IFC_SpatialRelationshipsGraph.ipynb` | Consolidate | [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb), [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb), [30](05_Interoperability_and_BIM/30_ifc_analytical.ipynb) | Spatial and authored relationship graphs distinguished; full relationship classification excluded. |
| `import_HBJSON.ipynb` | Rewrite | [32](05_Interoperability_and_BIM/32_honeybee.ipynb) | Generated HBJSON round trip avoids private files. |
| `Interpolation.ipynb` | Exclude specialist demonstration | [10](02_Geometry_and_Modeling/10_mesh.ipynb), [40](07_Design_Workflows/40_parametric_optimisation.ipynb) | Interpolation research example excluded; mesh representation and parameter exploration retained; interpolation is not demonstrated. |
| `Isovist_Metrics.fixed.ipynb` | Consolidate | [17](03_Spatial_Analysis/17_isovists.ipynb) | Duplicate-named variant superseded by one annotated isovist lesson. |
| `Isovist_Metrics.ipynb` | Rewrite | [17](03_Spatial_Analysis/17_isovists.ipynb) | Small concave visibility domain and viewpoint comparison. |
| `Kuzu.ipynb` | Replace | [33](06_Semantics_and_AI/33_rdf_graph.ipynb) | Server/embedded database-specific example removed; local RDF dataset and SPARQL replace introductory database coverage. |
| `LineGraph.ipynb` | Rewrite | [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb) | Explicit path-to-line-graph example. |
| `MEP.ipynb` | Consolidate | [15](03_Spatial_Analysis/15_spatial_metrics.ipynb), [16](03_Spatial_Analysis/16_bvh_clash.ipynb) | General geometric clash checks taught independently of missing MEP data. |
| `MEP01.ipynb` | Consolidate | [16](03_Spatial_Analysis/16_bvh_clash.ipynb) | Broad-phase and precise intersection kept; MEP-specific dataset required for full coordination. |
| `MEP02.ipynb` | Consolidate | [16](03_Spatial_Analysis/16_bvh_clash.ipynb) | Same clash workflow replaces overlapping prototype. |
| `mesh_plot.ipynb` | Consolidate | [05](01_Foundations/05_visualisation.ipynb), [10](02_Geometry_and_Modeling/10_mesh.ipynb) | Native topology visualisation and mesh indices replace plotting scratchwork. |
| `MSD.ipynb` | Exclude research workflow | [40](07_Design_Workflows/40_parametric_optimisation.ipynb), [41](07_Design_Workflows/41_parametric_building.ipynb) | Parametric modelling retained; multi-stage specialist design algorithm not reproduced. |
| `MSD02.ipynb` | Exclude research workflow | [40](07_Design_Workflows/40_parametric_optimisation.ipynb), [41](07_Design_Workflows/41_parametric_building.ipynb) | Overlapping specialist design notebook excluded. |
| `Neo4j.ipynb` | Replace | [33](06_Semantics_and_AI/33_rdf_graph.ipynb) | External server and credentials excluded from core course; RDF/SPARQL local database concepts retained. |
| `NEO4J_House_Export.ipynb` | Consolidate | [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb), [33](06_Semantics_and_AI/33_rdf_graph.ipynb), [44](07_Design_Workflows/44_integrated_workflow.ipynb) | House graph, local RDF and export taught; Neo4j deployment excluded. |
| `Outposts_Graph.ipynb` | Consolidate | [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb), [20](04_Graphs_and_Networks/20_graph_from_topology.ipynb) | Basic topology-derived graph retained; outpost linking is a specialist extension. |
| `pagerank.ipynb` | Consolidate | [22](04_Graphs_and_Networks/22_centrality.ipynb) | Centrality concepts covered; PageRank is not a separate executable example. |
| `PDF_Import.ipynb` | Rewrite | [27](05_Interoperability_and_BIM/27_cad_import.ipynb) | Supplied vector PDF used through relative paths; raster limitations documented. |
| `PPTA_Analytical_Demonstrations.ipynb` | Extract teaching cases | [11](02_Geometry_and_Modeling/11_maximal_edges_faces.ipynb), [12](02_Geometry_and_Modeling/12_maximal_cells.ipynb), [13](02_Geometry_and_Modeling/13_maximal_wires_shells.ipynb), [14](02_Geometry_and_Modeling/14_provenance.ipynb), [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb), [43](07_Design_Workflows/43_construction_representations.ipynb) | Research benchmark figures, results and assertions excluded; original experiments must remain in the separate research archive. |
| `PPTA_Timber_Framing_Provenance.ipynb` | Extract teaching cases | [14](02_Geometry_and_Modeling/14_provenance.ipynb), [43](07_Design_Workflows/43_construction_representations.ipynb) | Lineage and construction concepts retained; full research framing protocol and generated IFC excluded. |
| `PPTA_Timber_Framing_Sequence.ipynb` | Extract teaching cases | [43](07_Design_Workflows/43_construction_representations.ipynb) | Compact plate/stud demonstration; eleven-step framing research notebook stays separate. |
| `PrincipalAxis_CanonicalMatrix.ipynb` | Exclude specialist demonstration | [08](02_Geometry_and_Modeling/08_transforms_booleans.ipynb) | Coordinate transformations retained; principal-axis algorithm not reproduced. |
| `Provenance.ipynb` | Rewrite | [09](02_Geometry_and_Modeling/09_csg_expression.ipynb), [14](02_Geometry_and_Modeling/14_provenance.ipynb), [42](07_Design_Workflows/42_shape_grammar.ipynb) | Contents, operation lineage, and rule-based generation presented separately. |
| `PyG-new.ipynb` | Rewrite | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Current instance API, generated dataset, train/validation/test workflow. |
| `PyG_BGR_Classification.ipynb` | Rewrite | [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Private dataset and pretrained model removed; synthetic classification. |
| `PythonOCC_benchmark_01.ipynb` | Exclude benchmark | — | Backend performance experiment excluded; no timing claims transferred. |
| `Pyvis.ipynb` | Consolidate | [05](01_Foundations/05_visualisation.ipynb), [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb) | Graph display via TGraph and Plotly; Pyvis-specific rendering excluded. |
| `QuotientGraph.ipynb` | Rewrite | [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb) | Semantic grouping of a small graph. |
| `RDF_BOT_Export.ipynb` | Consolidate | [33](06_Semantics_and_AI/33_rdf_graph.ipynb), [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | RDF graph and reasoning taught; full BOT export/import round trip is an extension. |
| `RDF_BOT_Import.ipynb` | Consolidate | [33](06_Semantics_and_AI/33_rdf_graph.ipynb), [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | Local graph persistence and inference retained; external TTL input excluded. |
| `Roof.ipynb` | Consolidate | [41](07_Design_Workflows/41_parametric_building.ipynb), [43](07_Design_Workflows/43_construction_representations.ipynb) | Parametric building and construction geometry retained; dedicated roof forms are not reproduced. |
| `Semantic_MEP_Space_Coordination_Reasoner.ipynb` | Exclude project workflow | [16](03_Spatial_Analysis/16_bvh_clash.ipynb), [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb), [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | Extracted general clash, IFC graph and reasoning lessons; full coordination rules require real MEP/IFC fixtures. |
| `ShapeGrammar_WithProvenance_Tutorial.ipynb` | Rewrite | [42](07_Design_Workflows/42_shape_grammar.ipynb) | Short rule-local example using current class, matching and application. |
| `ShellByDisjointFaces.ipynb` | Consolidate | [13](02_Geometry_and_Modeling/13_maximal_wires_shells.ipynb) | Connected shell aggregation retained; disjoint-face shell reconstruction not demonstrated. |
| `Shortest_Paths_With_Capacities.ipynb` | Consolidate | [21](04_Graphs_and_Networks/21_shortest_paths.ipynb) | Weighted and directed routing retained; capacity-constrained optimisation is a specialist extension. |
| `Space_Syntax_Gallery.ipynb` | Rewrite | [17](03_Spatial_Analysis/17_isovists.ipynb), [22](04_Graphs_and_Networks/22_centrality.ipynb), [25](04_Graphs_and_Networks/25_visibility_networks.ipynb), [27](05_Interoperability_and_BIM/27_cad_import.ipynb) | Isovist, visibility, axial and segment graph concepts split; gallery asset retained. |
| `Space_Syntax_Gallery_2.ipynb` | Consolidate | [17](03_Spatial_Analysis/17_isovists.ipynb), [22](04_Graphs_and_Networks/22_centrality.ipynb), [25](04_Graphs_and_Networks/25_visibility_networks.ipynb), [27](05_Interoperability_and_BIM/27_cad_import.ipynb) | Overlapping gallery workflow replaced by focused lessons. |
| `StreetNetworkAnalysis.ipynb` | Consolidate | [21](04_Graphs_and_Networks/21_shortest_paths.ipynb), [22](04_Graphs_and_Networks/22_centrality.ipynb), [23](04_Graphs_and_Networks/23_graph_abstraction.ipynb), [25](04_Graphs_and_Networks/25_visibility_networks.ipynb) | Routing, metrics and graph abstractions retained; no external street dataset required. |
| `SubgraphMatching.ipynb` | Rewrite | [24](04_Graphs_and_Networks/24_graph_structure.ipynb) | Current TGraph.Match example. |
| `TopologicPy_Reasoner_Demo.ipynb` | Rewrite | [35](06_Semantics_and_AI/35_ontology_reasoning.ipynb) | Native Reasoner RDF conversion and inference retained. |
| `tutorials/01_basics.ipynb` | Rewrite | [01](01_Foundations/01_vertices_edges.ipynb), [02](01_Foundations/02_topological_hierarchy.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/02_geometry_and_construction.ipynb` | Rewrite | [02](01_Foundations/02_topological_hierarchy.ipynb), [08](02_Geometry_and_Modeling/08_transforms_booleans.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/03_topological_queries.ipynb` | Rewrite | [02](01_Foundations/02_topological_hierarchy.ipynb), [03](01_Foundations/03_cellcomplex.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/04_dictionaries.ipynb` | Rewrite | [04](01_Foundations/04_dictionaries.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/05_visualisation.ipynb` | Rewrite | [05](01_Foundations/05_visualisation.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/06_meshing.ipynb` | Rewrite | [10](02_Geometry_and_Modeling/10_mesh.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/07_parametric_design.ipynb` | Rewrite | [40](07_Design_Workflows/40_parametric_optimisation.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/08_spatial_analysis.ipynb` | Rewrite | [15](03_Spatial_Analysis/15_spatial_metrics.ipynb), [16](03_Spatial_Analysis/16_bvh_clash.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/09_graphs_and_networks.ipynb` | Rewrite | [19](04_Graphs_and_Networks/19_tgraph_basics.ipynb), [21](04_Graphs_and_Networks/21_shortest_paths.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/10_data_exchange.ipynb` | Rewrite | [26](05_Interoperability_and_BIM/26_topology_exchange.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/11_graph_databases.ipynb` | Rewrite | [33](06_Semantics_and_AI/33_rdf_graph.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/12_ifc_and_bim.ipynb` | Rewrite | [28](05_Interoperability_and_BIM/28_ifc_geometry.ipynb), [29](05_Interoperability_and_BIM/29_ifc_graph.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/13_space_syntax.ipynb` | Rewrite | [22](04_Graphs_and_Networks/22_centrality.ipynb), [25](04_Graphs_and_Networks/25_visibility_networks.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/14_energy_analysis.ipynb` | Rewrite | [31](05_Interoperability_and_BIM/31_energy_exchange.ipynb), [32](05_Interoperability_and_BIM/32_honeybee.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/15_graph_machine_learning.ipynb` | Rewrite | [38](06_Semantics_and_AI/38_graph_ml.ipynb), [39](06_Semantics_and_AI/39_pyg_runner.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `tutorials/16_integrated_workflow.ipynb` | Rewrite | [44](07_Design_Workflows/44_integrated_workflow.ipynb) | Earlier v0.9.86 gateway lesson replaced with current source-aligned material and richer annotations. |
| `Unsupervised_Learning.ipynb` | Consolidate | [18](03_Spatial_Analysis/18_clustering.ipynb), [22](04_Graphs_and_Networks/22_centrality.ipynb) | Small spatial clustering and graph metrics replace private gallery input. |
| `WireByHoleArea.ipynb` | Consolidate | [06](02_Geometry_and_Modeling/06_profiles_openings.ipynb) | Holes and offsets retained; target hole-area optimisation not reproduced. |
| `WireByOffset_VariableOffsets.ipynb` | Consolidate | [06](02_Geometry_and_Modeling/06_profiles_openings.ipynb), [27](05_Interoperability_and_BIM/27_cad_import.ipynb) | Offset basics and DXF asset retained; variable per-edge offsets left as extension. |

## Remaining specialist coverage

The original project notebooks contain topics beyond this training course: advanced CAD reconstruction, interpolation, optimisation, Neo4j/Kuzu deployment, graph RAG, detailed MEP coordination, full IFC authoring/healing, CFD/physics-learning datasets and full research reproductions. These require independent fixtures, expected results and domain-specific validation. They have not been silently represented as working lessons.

## Verification

All 44 new notebooks passed nbformat validation and Python compilation (137 code cells). All saved outputs are empty. Source-level signatures were reviewed against the current GitHub branch, including Topology, TGraph, Cell, CellComplex, Face, Wire, Edge, Vertex, Dictionary, Cluster, BVH, IFC, EnergyModel, Honeybee, CSG, ShapeGrammar, ANN, PyG, GQL and Reasoner. Runtime validation remains outstanding because PythonOCC/TopologicPy are unavailable in this environment. See `static_verification.json`, `API_INDEX.csv` and `verify.py`.
