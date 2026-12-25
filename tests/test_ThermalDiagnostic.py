"""Regression tests for the diagnostic overlay, independent of an EnergyPlus CLI."""
import copy
import datetime as dt
import sqlite3
from pathlib import Path
import numpy as np
import pytest
from topologicpy.ThermalModel import ThermalModel as T
from topologicpy.ThermalValidation import (CASES, VARIABLES, diagnostic_reference, prepare_case,
    case_weather, ventilation_variant, compare_diagnostic, translated_audit, audit_model)


def weather(n=48):
    return {"interval_seconds":3600,"records":[{"timestamp":(dt.datetime(2001,1,1)+dt.timedelta(hours=i)).isoformat(),
        "dry_bulb_c":5.,"wind_m_s":2.} for i in range(n)]}

def epw(path,n=48):
    rows=["LOCATION,Fixture,ST,Country,Source,1234,51,-.1,0,10"]+["HEADER"]*7
    for r in weather(n)["records"]:
        t=dt.datetime.fromisoformat(r["timestamp"])
        row=[t.year,t.month,t.day,t.hour+1,60,"?"]+[5,0,70,101325,0,0,300,100,50,50,100,50,50,12,180,2,5,5,10,1000,9,999999999,10,.1,0,0,.2,0,0]
        assert len(row)==35
        rows.append(",".join(map(str,row)))
    path.write_text("\n".join(rows)+"\n")
    return path

def graph(method="7R2C"):
    z=dict(id="a",name="Office",category="ClosedOffice",floor_area_m2=20.,volume_m3=60.,
           program=dict(people=dict(density=.1,occupancy="off",activity_w=120.,latent=.4),
                        infiltration=dict(flow=.001),ventilation=dict(per_person=.01,per_area=.0003,
                        method="Sum")),conditioning="conditioned")
    s=dict(id="wall",owners=["a"],area_m2=10.,boundary="outdoors",kind="wall",normal=[0,1,0],
           construction=dict(name="Wall",kind="opaque",resistance_m2k_w=2.,capacity_j_m2k=100000.))
    profile=[[0],[0.]]
    return T.ByZones([z],[s],method=method,opaqueSolar=False,
                     schedules={"off":{"kind":"fractional","default":profile,"holiday":profile,
                         "summer":profile,"winter":profile,"rules":[]}})

def _assert_numeric_tree_close(actual, expected, path):
    """Keep keys and shapes exact, allowing round-off between solver paths."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            _assert_numeric_tree_close(actual[key], value, f"{path}.{key}")
        return
    assert np.shape(actual) == np.shape(expected), path
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), path
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10,
                               equal_nan=False, err_msg=path)


@pytest.mark.parametrize("method",["5R1C","7R2C","ElementRC"])
def test_components_no_physics_change(method):
    g=graph(method);w=weather()
    # Diagnostics use the reference solver. Isolate the effect of reporting
    # from the small rounding differences introduced by the optimised solve.
    auto = T.Run(g, weather=w, warmupDays=2)
    reference = T.Run(g, weather=w, warmupDays=2, solver="reference")
    b = T.Run(g, weather=w, warmupDays=2, includeDiagnostics=True)
    assert auto["timestamps"] == reference["timestamps"] == b["timestamps"]
    for key in ("building", "zones"):
        assert reference[key] == b[key]
        _assert_numeric_tree_close(auto[key], b[key], key)
    comp=b["components"];cs=comp["building_series"]
    assert max(abs(v) for v in cs["balance_residual_w"])<1e-7
    assert cs["ventilation_m3_s"]==pytest.approx([.006]*48)
    assert cs["infiltration_m3_s"]==pytest.approx([.01]*48)
    assert np.array(cs["dynamic_air_transfer_w"])==pytest.approx(
        np.array(cs["ventilation_transfer_w"])+np.array(cs["infiltration_transfer_w"]))
    assert comp["building_integrals"]["ventilation_m3"]==pytest.approx(.006*3600*48)
    assert comp["building_integrals"]["infiltration_m3"]==pytest.approx(.01*3600*48)

def test_sensitivities_are_nonmutating():
    g=graph();before=copy.deepcopy(g)
    d=ventilation_variant(g,"design");n=ventilation_variant(g,"none")
    for obj,rate in [(g,.006),(d,.026),(n,0.)]:
        r=T.Run(obj,weather=weather(2),warmupDays=0,includeDiagnostics=True)
        assert r["components"]["building_series"]["ventilation_m3_s"]==pytest.approx([rate]*2)
        assert r["components"]["building_series"]["infiltration_m3_s"]==pytest.approx([.01]*2)
    assert g==before

def test_epw_cases(tmp_path):
    p=epw(tmp_path/"source.epw")
    before=p.read_bytes()
    original=T.ReadEPW(p)
    for case in CASES:
        q=case_weather(p,tmp_path/(case+".epw"),case)
        w=T.ReadEPW(q)
        assert len(w["records"])==len(original["records"])
        assert [r["timestamp"] for r in w["records"]]==[r["timestamp"] for r in original["records"]]
        if case in ("baseline","solar","operating_schedules"):
            assert q.read_bytes()==before
        else:assert all(r["ghi_w_m2"]==r["dni_w_m2"]==r["dhi_w_m2"]==0 for r in w["records"])
    assert p.read_bytes()==before
    with pytest.raises(FileExistsError):case_weather(p,tmp_path/"baseline.epw","baseline")
    with pytest.raises(ValueError):case_weather(p,p,"baseline")

def write_sql(p,w,missing=False,duplicate=False):
    con=sqlite3.connect(p)
    con.executescript("""
      CREATE TABLE ReportDataDictionary(ReportDataDictionaryIndex INTEGER, KeyValue TEXT, Name TEXT, ReportingFrequency TEXT, Units TEXT);
      CREATE TABLE Time(TimeIndex INTEGER, Month INTEGER, Day INTEGER, Hour INTEGER, Minute INTEGER, Interval INTEGER, WarmupFlag INTEGER, EnvironmentPeriodIndex INTEGER);
      CREATE TABLE EnvironmentPeriods(EnvironmentPeriodIndex INTEGER, EnvironmentType INTEGER);
      CREATE TABLE ReportData(ReportDataDictionaryIndex INTEGER, TimeIndex INTEGER, Value REAL);
      INSERT INTO EnvironmentPeriods VALUES(1,3);
    """)
    for i,r in enumerate(w["records"],1):
        t=dt.datetime.fromisoformat(r["timestamp"])
        con.execute("INSERT INTO Time VALUES(?,?,?,?,?,?,?,?)",(i,t.month,t.day,t.hour+1,0,60,0,1))
    for i,(k,(name,units,_)) in enumerate(VARIABLES.items(),1):
        if missing and k=="oa_standard_m3_s":continue
        con.execute("INSERT INTO ReportDataDictionary VALUES(?,?,?,?,?)",(i,"A",name,"Hourly",units))
        value=360000. if units=="J" else 1.
        for j in range(1,len(w["records"])+1):
            con.execute("INSERT INTO ReportData VALUES(?,?,?)",(i,j,value))
        if duplicate and k=="heating_w":con.execute("INSERT INTO ReportData VALUES(?,?,?)",(i,1,value))
    con.commit();con.close()

def test_reference_and_metrics(tmp_path):
    w=weather(2)
    p=tmp_path/"reference.sql";write_sql(p,w,missing=True)
    ref=diagnostic_reference(p,w)
    assert ref["series"]["heating_w"]==[100.,100.]
    assert ref["series"]["zone_heating_w"]==[100.,100.]
    assert "oa_standard_m3_s" in ref["missing"]
    assert "oa_standard_m3_s" not in ref["series"]
    assert ref["by_key"]["air_c"]["A"]==[1.,1.]
    g=graph();g["zones"][0]["TPY_source"]["TPY_osm_thermal_zone_name"]="A"
    r=T.Run(g,weather=w,warmupDays=0,includeDiagnostics=True)
    report=compare_diagnostic(r,ref,g,"baseline")
    assert len(report["annual"])==4
    assert len(report["monthly"])==4
    assert any(x["metric"]=="air_c" for x in report["rooms"])
    assert any(x["metric"]=="people_sensible_w" for x in report["components"])
    assert not any(x["metric"]=="ventilation_m3_s" for x in report["components"])
    assert report["annual"][0]["reference_kwh"]==pytest.approx(.2)
    with pytest.raises(ValueError):diagnostic_reference(p,weather(3))
    p2=tmp_path/"duplicate.sql";write_sql(p2,w,duplicate=True)
    with pytest.raises(ValueError):diagnostic_reference(p2,w)

def sdk_model():
    o=pytest.importorskip("openstudio")
    from topologicpy.ThermalResources import ASSETS
    seed=ASSETS/"OSMTemplate-OfficeBuilding-3.11.0.osm"
    if not seed.is_file():pytest.skip("Office seed not installed")
    m=o.osversion.VersionTranslator().loadModel(o.path(str(seed))).get()
    pts=o.Point3dVector()
    for x,y in [(0,0),(0,4),(5,4),(5,0)]:pts.append(o.Point3d(x,y,0))
    s=o.model.Space.fromFloorPrint(pts,3,m).get();s.setSpaceType(m.getBuilding().spaceType().get())
    z=o.model.ThermalZone(m);z.setName("Diagnostic Test Zone");s.setThermalZone(z)
    th=o.model.ThermostatSetpointDualSetpoint(m)
    for name,value in [("Heating",20),("Cooling",25)]:
        sc=o.model.ScheduleConstant(m);sc.setValue(value);getattr(th,"set"+name+"SetpointTemperatureSchedule")(sc)
    z.setThermostatSetpointDualSetpoint(th);z.setUseIdealAirLoads(True)
    return m

@pytest.mark.parametrize("case",CASES)
def test_sdk_cases(case,tmp_path):
    m=sdk_model();before=str(m)
    mm,manifest=prepare_case(m,case)
    assert str(m)==before
    g=T.ByEnergyModel(mm,template="OfficeBuilding")
    z=g["zones"][0];p=z["program"];a=audit_model(g)[0]
    assert a["osm_zone"]=="Diagnostic Test Zone"
    if case!="baseline":
        assert len(mm.getZoneHVACIdealLoadsAirSystems())==1
        system=mm.getZoneHVACIdealLoadsAirSystems()[0]
        assert system.demandControlledVentilationType()=="OccupancySchedule"
        assert system.designSpecificationOutdoorAirObject().is_initialized()
        assert system.heatRecoveryType()=="None"
        assert not mm.getThermalZones()[0].useIdealAirLoads()
        assert ("people" in p)==(case in ("internal_gains","solar","operating_schedules"))
        assert ("infiltration" in p)==(case not in ("steady_transmission","dynamic_transmission"))
        assert (a["design_oa_m3_s"]>0)==(case in ("ventilation","internal_gains","solar","operating_schedules"))
    audit=translated_audit(mm,tmp_path)
    assert audit["errors"]==[]
    assert (tmp_path/"translated.idf").exists()
    r=T.Run(g,weather=weather(2),warmupDays=0,includeDiagnostics=True)
    assert max(abs(x) for x in r["components"]["building_series"]["balance_residual_w"])<1e-7

def test_runner_with_simulated_reference_cli(tmp_path,monkeypatch):
    """Exercise real SDK cloning/translation and orchestration; fake E+ SQL only."""
    import subprocess,sys,json
    from topologicpy.ThermalValidation import run_diagnostics
    source=sdk_model();original=epw(tmp_path/"source.epw",2)
    w=T.ReadEPW(original)
    invoked=[]
    def fake_run(cmd,cwd,stdout,stderr):
        invoked.append(Path(cwd).name)
        out=Path(cwd)/"run";out.mkdir()
        write_sql(out/"eplusout.sql",w)
        (out/"eplusout.err").write_text("Synthetic fixture, not an EnergyPlus run.")
        return subprocess.CompletedProcess(cmd,0)
    monkeypatch.setattr(subprocess,"run",fake_run)
    report=run_diagnostics(source,original,tmp_path/"results",template="OfficeBuilding",
        osBinaryPath=sys.executable,cases=["baseline","dynamic_transmission","infiltration"],
        methods=["7R2C"],warmupDays=0,saveHourly=True,progress=None)
    assert invoked==["baseline","dynamic_transmission","infiltration"]
    root=Path(report["output_folder"])
    assert len(report["annual"])==20  # three baseline variants, two later cases; supply and zone proxy.
    assert (root/"annual.csv").is_file()
    assert (root/"stage_deltas.csv").is_file()
    assert (root/"baseline"/"7R2C_design_graph.json").is_file()
    assert (root/"baseline"/"translated_audit.json").is_file()
    assert all(c["status"]=="completed" for c in json.loads((root/"manifest.json").read_text())["cases"])

def test_runner_preserves_failure(tmp_path,monkeypatch):
    import subprocess,sys,json
    from topologicpy.ThermalValidation import run_diagnostics
    src=sdk_model();p=epw(tmp_path/"source.epw",2)
    monkeypatch.setattr(subprocess,"run",lambda *a,**k:subprocess.CompletedProcess(a,9))
    with pytest.raises(RuntimeError,match="Partial evidence"):
        run_diagnostics(src,p,tmp_path/"out",template="OfficeBuilding",osBinaryPath=sys.executable,
                        cases=["baseline"],methods=["7R2C"],progress=None)
    root=next((tmp_path/"out").iterdir())
    assert json.loads((root/"manifest.json").read_text())["cases"][0]["status"]=="failed"
    assert (root/"baseline"/"cli.log").is_file()
