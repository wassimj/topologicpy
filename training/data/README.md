# Teaching assets

All included files are copied byte-for-byte from the supplied archive. The synthetic IFC fixture and energy assets retain the provenance below. The OBJ, DXF, PDF and CSV files were present in the supplied collection; original authorship and redistribution terms were not specified. Confirm permission before distributing them publicly. `nodes.csv`, `edges.csv`, `ann_test_dataset.csv` and `network.dxf` are supplementary assets, not required by the core lessons. No trained model binaries, project results or private absolute paths are included.

# Tutorial data

`one_room.ifc` is a synthetic IFC4 STEP fixture authored for these tutorials. It contains a project/site/building/storey hierarchy and one 4 × 3 × 3 m space in metre units. It contains no external project data. Reading it in tutorial 12 uses TopologicPy’s own IFC importer and does not require IfcOpenShell.

`energy/office.osm`, `energy/london.epw`, and `energy/london.ddy` are copies of the existing repository assets in `assets/EnergyModel`: `OSMTemplate-OfficeBuilding-3.10.0.osm` and the `GBR_London.Gatwick.037760_IWEC` files. Their existing provenance and terms apply. The template is an educational starting point; its assumptions are not a validated specification for a real building.

## Additional datasets

- `building.ifc`: a permitted, representative building with IfcSpace, walls, slabs, openings and an explicit spatial hierarchy, for the IFC analytical reconstruction lesson. Not supplied.
- For a realistic graph-ML extension: graph/node/edge tables, schema, labels and documented train/validation/test splits. Not needed for the synthetic classifier.
- For real energy studies: approved weather files, constructions, HVAC assumptions, loads and schedules. The bundled office template is only an instructional baseline.
