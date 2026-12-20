# TopologicPy BIM2BEM: Honeybee alignment for OpenStudio 3.11.0 seeds

## Install

This is an overlay for the previously delivered TopologicPy BIM2BEM 3.11.0 update.
Extract the ZIP into the root of your TopologicPy checkout, preserving paths,
and allow replacement of the two Python modules. It adds one packaged data
asset and one optional development utility:

- `src/topologicpy/Honeybee.py`: replacement module retaining the existing public
  methods and their positional parameter order.
- `src/topologicpy/SpaceClassification.py`: the shared classifier with a small
  change to decode JSON-serialized conditioning mappings from topology
  dictionaries, including an HBJSON round-trip into EnergyModel.
- `src/topologicpy/assets/EnergyModel/TPY_HoneybeePrograms-3.11.0.json`:
  portable load and schedule data derived from all nine audited OpenStudio seeds.
- `tools/build_honeybee_program_catalog.py`: reproducible offline generator.

The previously revised IFC.py and EnergyModel.py, the nine OSM seeds and their
space-type sidecars remain unchanged. The existing package-data rule
`assets/EnergyModel/*.json` includes the new asset. Reinstall your editable
checkout if necessary and restart your Jupyter kernel.

From your checkout in the intended environment:

```powershell
python -m pip install -e ".[honeybee]"
```

The legacy direct gbXML validation routines also use lxml; ensure it is installed
if you are exporting or validating gbXML. OpenStudio is unnecessary at runtime
for the Honeybee export using the packaged catalogue.

## Workflow

```python
from topologicpy.Honeybee import Honeybee

# cc is the analytical CellComplex returned by your existing IFC pipeline.
preview = Honeybee.ResolveSpaceTypes(
    cc, programArchetype="MixedUse", programSource="seed",
    unclassifiedPolicy="warn"
)
print(preview["by_space_type"], preview["by_status"])

model, report = Honeybee.ModelByTopology(
    cc, programArchetype="MixedUse", programSource="seed",
    unclassifiedPolicy="error", returnReport=True
)
Honeybee.ExportToHBJSON(model, "building.hbjson", overwrite=True)
```

For mixed buildings, the MixedUse seed is the recommended starting point.
The other archetypes are OfficeBuilding, Residential, Educational, Healthcare,
Retail, Hotel, Restaurant and IndustrialWarehouse. Use the matching archetype
in EnergyModel's OSM template selection when comparing results.

The same English/German/French/Spanish/Italian shared vocabulary, explicit IFC
classification evidence, override maps, and category-dependent conditioning are
used for both export paths. For example:

```python
model, report = Honeybee.ModelByTopology(
    cc, programArchetype="Residential", programSource="seed",
    spaceTypeOverrides={"<source IFC GlobalId or exact space name>": "Bedroom"},
    conditioningMap={"Bedroom": {"mode": "conditioned",
                                  "heating": 19, "cooling": 26}},
    unclassifiedPolicy="error", returnReport=True
)
```

An override can select a canonical category, exact space-type name from the
selected OSM seed, or installed Honeybee program identifier. A category-to-type
mapping can also be supplied with spaceTypeMap. Use the exact name if the seed
contains multiple choices for a broad category. Project-specific language aliases
and formal classification codes are supported through the shared maps.
Explicit native-standard identifiers may be selected in seed mode; the requested
program is then a deliberate exception to the shared seed loads.

### Program source

- `seed`: require the portable catalogue, recommended for consistent operational
  assumptions across Honeybee and EnergyModel.
- `auto` (default): prefer that catalogue. If absent, issue a warning and use the
  native standards library. If an installed source seed adjacent to the
  catalogue has changed, fail with instructions to regenerate the data.
- `standards`: use installed Honeybee standards, by default 2019. Approximate
  proxies, for example native whole-apartment programs for residential rooms,
  are reported as fallbacks. Other editions can be requested, but missing
  identifiers are not silently substituted from a different edition.

The default fallback comes from the chosen archetype. An explicit
defaultProgramIdentifier may be supplied. Use unclassifiedPolicy="error" to
reject unresolved assignments and proxies, "warn" to warn while retaining a
declared fallback, or "fallback" to accept fallback assignments with a report.
Always inspect the counts and area coverage. Exact manual overrides that fail
resolution are errors.

The report is available both as the optional second return value and under
model.user_data["TPY_spaceClassificationReport"]. Each room records category,
evidence, source IDs, confidence, assigned program, and conditioning policy.
The original geometry/provenance key conventions remain readable and new
classification metadata uses TPY_. Older TOPOLOGIC_ labels are accepted as input.

## Scope and assumptions

The catalogue contains 234 program definitions, including separately named
mixed-use definitions, and 107 deduplicated schedule definitions. Program loads
come from the actual previously delivered audited seed assets. The portable
format preserves applicable people density and activity, lighting, electric
equipment, ventilation, infiltration, load fractions, and annual daily profile
rules including holiday and design-day schedules. The original seeds contain
no gas or service hot-water demands. Source SHA-256 values are recorded in the
catalogue and the selected source is recorded in the assignment report. This
is a preliminary energy-load modelling dataset; its assumptions require
project-specific review.

Conditioned rooms have ideal-air systems and shared constant setpoint policies
(default 20/25 C); reduced-conditioning categories receive their shared
category defaults and unconditioned zones have neither HVAC nor thermostats.
Humidity control is now opt-in via explicit setpoints. Service hot-water demand
is disabled by default; native standards SHW can be retained explicitly with
includeServiceHotWater=True. No service-water system or fabricated uniform
demand is added. Outdoor volumes must be excluded from thermal export.
Void, shaft, plenum, lift and attic categories are excluded from floor area.

Honeybee retains its existing construction-set selection (default generic).
The catalogue intentionally does not translate the OSM seed constructions,
HVAC/plant, weather, site, or simulation controls. Honeybee and EnergyModel can
therefore share occupancy and load assumptions and classification without
guaranteeing identical simulation results. Ventilation implementation and
calendar conventions can also differ between simulation workflows. Select
project-specific construction, climate, systems and schedules as appropriate.
No complete annual EnergyPlus comparison has been performed.

## Regenerate the portable catalogue

After editing the seeds or their space-type sidecars, regenerate the asset with
OpenStudio SDK 3.11.0 installed:

```powershell
python tools/build_honeybee_program_catalog.py src/topologicpy/assets/EnergyModel src/topologicpy/assets/EnergyModel/TPY_HoneybeePrograms-3.11.0.json
```

The generator targets the audited seeds' load structures and annual schedule
rules. It is not a general translator for arbitrary OSM models. Review and
extend its validation before adopting other OSM load or schedule structures.
