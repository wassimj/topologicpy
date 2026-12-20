# Validation

Executed with Python 3.12, TopologicPy 0.9.97, PythonOCC 8.0.1.2,
Honeybee Core 1.64.93, Honeybee Energy 1.128.16,
Honeybee Energy Standards 2.3.5, Honeybee Radiance 1.66.314 and
OpenStudio SDK 3.11.0 (catalogue generation).

| Check | Result |
|---|---|
| Build all 234 native Honeybee programs and serialize/deserialize each | Pass |
| Validate 107 shared schedule resources and numerical seed load densities | Pass |
| Check curated 2019 native program identifiers against installed library | Pass |
| Real IFC fixture: ClosedOffice, MeetingRoom, Restroom analytical model to native HBJSON and back | Pass; 3 rooms, no Honeybee model validation errors |
| Seven-cell mixed-use multilingual model (office, meeting, restroom, classroom, shaft, operating theatre, warehouse) | Pass; 7 distinct assignments, model validation and native HBJSON round-trip |
| Five-cell residential model with room-level bedroom, living room, kitchen, bathroom and garage | Pass; 5 resolved types, model validation and HBJSON round-trip |
| Explicit 19/26 C bedroom thermostat through HBJSON/TopologicPy round-trip | Pass; JSON-serialized policy accepted by shared classifier |
| Unconditioned native program: remove HVAC and setpoint without changing library original | Pass |
| Legacy keys, exact mixed-use override, strict/warn/fallback and invalid override | Pass |
| Existing direct gbXML geometry exporter using native IFC fixture | Pass; 3 spaces, 16 serialized surfaces, 1 opening, identity and geometry preserved, 0 errors |

Synthetic cell fixtures generated expected warnings when individual faces lacked
source IDs or original dictionaries. The warnings were not suppressed in the
converter. Test coverage concentrates on the changed conversion paths, not the
full TopologicPy regression suite. Annual energy simulation equivalence and
full building-system translation were not tested.
