# BIM2BEM compatibility regression fix

Extract into the TopologicPy repository root after installing the earlier
BIM2BEM and Honeybee updates. Overwrite the three files at the corresponding
paths. No changes to IFC.py, EnergyModel.py, SpaceClassification.py or the
seed catalogue are needed.

## Changes

1. Honeybee's three HBJSON import entry points retain their original eleven
   dictionary keys by default. Pass includeUserData=True to return the
   model-level user_data as a twelfth key. Per-topology semantic metadata is
   still attached in both modes.
2. The existing Honeybee unit tests use lightweight fake geometry classes.
   Their Dictionary fake now implements ByPythonDictionary and the
   SetDictionary fake accepts the current silent parameter. This mirrors the
   real APIs. All previous assertions are retained, with additional assertions
   for the model metadata opt-in, forwarding, and room semantic metadata.
3. The IFC signature test explicitly checks the three added optional
   classification arguments, with None defaults. The earlier six parameters
   retain their order and existing defaults. The production IFC implementation
   is unchanged.

## Validation

Compared against the current GitHub test files and production Honeybee.py.
Reproduced the four reported failures with the original versions (4 failed,
4 passed across the targeted selection). Ran the same selection with the
patch: 8 passed, 7 warnings. The warnings are for the existing output file
test and the pytest marker configuration absent from the isolated test
environment.

Run in your existing checkout:

    python -m pytest -q tests/test_Honeybee.py tests/test_IFCAnalyticalModel.py::test_public_signature

The complete 4,000+ test suite was not rerun in the isolated environment.
