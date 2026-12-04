"""notebooks/Agent_Schedules.ipynb runs from top to bottom (its code cells, in order, in one namespace).

The notebook reads the Duplex IFC from assets/IFC, relative to the notebooks folder, so the test runs there.
Its figures are built but not shown.
"""
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("pandas")
go = pytest.importorskip("plotly.graph_objects")

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def test_agent_notebook_runs(monkeypatch):
    monkeypatch.chdir(NOTEBOOKS)
    monkeypatch.setattr(go.Figure, "show", lambda self, *args, **kwargs: None)
    namespace = {"__name__": "__agent_notebook__"}
    for n, cell in enumerate(c for c in nbformat.read("Agent_Schedules.ipynb", as_version=4).cells if c.cell_type == "code"):
        exec(compile(cell.source, f"Agent_Schedules.ipynb code cell {n + 1}", "exec"), namespace)
    agents, blocked = namespace["agents"], namespace["agents_blocked"]
    # Everyone gets out of the front door, and Dana is the only one late.
    assert all(a["legs"][-1]["reachable"] and a["events"][-1]["activity"].endswith("front door") for a in agents)
    assert [a["name"] for a in agents if any(leg["late"] for leg in a["legs"])] == ["Dana"]
    # With the stair in home A blocked, no one in A gets down or out; home B is unchanged.
    for a in blocked:
        if a["name"] in ("Amal", "Badr"):
            assert not a["legs"][-1]["reachable"]
        else:
            assert all(leg["reachable"] for leg in a["legs"])
    # At the alarm everyone sets off at once and gets out; with A's stair blocked, home A has no way out.
    alarm = namespace["alarm"]
    for e in namespace["evacuees"]:
        assert e["legs"][0]["reachable"] and e["legs"][0]["leave"] == alarm and e["legs"][0]["arrive"] > alarm
    for e in namespace["evacuees_blocked"]:
        assert e["legs"][0]["reachable"] == (e["name"] not in ("Amal", "Badr"))
