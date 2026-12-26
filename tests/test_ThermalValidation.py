import sqlite3
import pytest
from topologicpy.ThermalValidation import hourly_reference, HEATING, COOLING

def test_hourly_sql_alignment(tmp_path):
    p=tmp_path/"eplusout.sql"
    con=sqlite3.connect(p)
    con.executescript("""
    CREATE TABLE ReportDataDictionary(ReportDataDictionaryIndex INTEGER, KeyValue TEXT, Name TEXT, ReportingFrequency TEXT, Units TEXT);
    CREATE TABLE Time(TimeIndex INTEGER, Month INTEGER, Day INTEGER, Hour INTEGER, Minute INTEGER, Interval INTEGER, WarmupFlag INTEGER, EnvironmentPeriodIndex INTEGER);
    CREATE TABLE EnvironmentPeriods(EnvironmentPeriodIndex INTEGER, EnvironmentType INTEGER);
    CREATE TABLE ReportData(ReportDataDictionaryIndex INTEGER, TimeIndex INTEGER, Value REAL);
    INSERT INTO EnvironmentPeriods VALUES(1,3);
    INSERT INTO Time VALUES(1,1,1,1,0,60,0,1);
    INSERT INTO Time VALUES(2,1,1,2,0,60,0,1);
    """)
    con.executemany("INSERT INTO ReportDataDictionary VALUES(?,?,?,?,?)",
        [(1,"A",HEATING,"Hourly","J"),(2,"B",HEATING,"Hourly","J"),(3,"A",COOLING,"Hourly","J"),(4,"B",COOLING,"Hourly","J")])
    con.executemany("INSERT INTO ReportData VALUES(?,?,?)",[(i,j,3600*i*j) for i in range(1,5) for j in (1,2)])
    con.commit();con.close()
    w=dict(records=[dict(timestamp="2001-01-01T00:00:00"),dict(timestamp="2001-01-01T01:00:00")])
    r=hourly_reference(p,w)
    assert r["heating_w"]==[3.,6.]
    assert r["cooling_w"]==[7.,14.]
    with pytest.raises(ValueError):hourly_reference(p,dict(records=w["records"][1:]))


# Diagnostic overlay
"""Regression tests for the diagnostic overlay, independent of an EnergyPlus CLI."""
import copy
import datetime as dt
from pathlib import Path
import numpy as np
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
    from topologicpy.ThermalModel import ASSETS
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


# Analytical and benchmark suite checks
"""V0.4 independent analytical checks, adaptive refinement, and suite contracts."""
import csv
import json
from topologicpy.ThermalModel import ThermalModel as T, _adaptive_layer_network
from topologicpy.ThermalValidation import (
    run_analytical, slab_response, _slab, _zone, _weather,
    read_tmy3, read_reference, compare_reference, run_suite, create_seed_cases, annual_metrics,
)

def wall(con=None):
    return {"id":"w","owners":["room"],"area_m2":10.,"boundary":"outdoors","kind":"wall",
            "normal":[0,1,0],"construction":con or _slab()}

def test_adaptive_exact_conservation_order_and_limit():
    con=_slab()
    con["layers"].insert(0,{"kind":"massless","resistance_m2k_w":1.,"capacity_j_m2k":0.})
    con["resistance_m2k_w"]+=1.
    caps,rs,info=_adaptive_layer_network(con,900.,8)
    assert sum(caps)==pytest.approx(con["capacity_j_m2k"])
    assert sum(rs)==pytest.approx(con["resistance_m2k_w"])
    assert len(caps)==10 and len(rs)==9
    assert info["capped_layers"]==1 and info["layers"][0]["segments"]==0
    assert rs[0]>1. and rs[-1]<1.
    assert all(r>0 for r in rs)
    con["layers"].reverse()
    _,rev,_=_adaptive_layer_network(con,900.,8)
    assert rs==pytest.approx(rev[::-1])

def test_aggregate_fallback_and_invalid():
    caps,rs,info=_adaptive_layer_network({"name":"equivalent","capacity_j_m2k":10000.,"resistance_m2k_w":2.})
    assert caps==[0.,10000.,0.] and rs==[1.,1.] and info["source"]=="aggregate_only"
    for target,limit in [(0,32),(100,0),(100,129),(100,1.5),(100,True),(float("nan"),32)]:
        with pytest.raises(ValueError):_adaptive_layer_network(_slab(),target,limit)

def test_adaptive_native_graph_roundtrip(tmp_path):
    z=[_zone()];s=[wall()]
    legacy=T.ByZones(z,s,method="ElementRC")
    adaptive=T.ByZones(z,s,method="ElementRC",elementDiscretization="adaptive")
    assert legacy["config"]["element_discretization"]=="five_node"
    assert sum(n["capacity_j_k"] for n in legacy["nodes"])==pytest.approx(sum(n["capacity_j_k"] for n in adaptive["nodes"]))
    assert len(adaptive["nodes"])>len(legacy["nodes"])
    assert adaptive["report"]["adaptive_discretization"][0]["surface_id"]=="w"
    p=tmp_path/"g.json";T.ExportToJSON(adaptive,p)
    assert T.ByJSONPath(p)==adaptive
    assert T.ByGraph(T.Graph(adaptive,asDictionary=True))==adaptive
    result=T.Run(adaptive,weather=_weather(24,5.),warmupDays=1,includeDiagnostics=True)
    assert max(abs(x) for x in result["components"]["building_series"]["balance_residual_w"])<1e-6
    with pytest.raises(ValueError):T.ByZones(z,s,method="7R2C",elementDiscretization="adaptive")

def test_adaptive_analytic_refinement():
    con=_slab()
    errors=[slab_response(con,mode="adaptive",time_scale_seconds=t)["complex_relative_error"] for t in (3600,900,225)]
    assert errors[0]>errors[1]>errors[2]
    assert errors[-1]<.005

def test_independent_analytical(tmp_path):
    r=run_analytical(tmp_path)
    assert r["passed"], r["checks"]
    assert len(r["checks"])==20
    assert (tmp_path/"analytical_checks.csv").exists()

def tmy(path,temp=0.):
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow([725650,"Synthetic Weather Unit Test","CO",-7,39.8,-104.7,1650])
        w.writerow(["Date (MM/DD/YYYY)","Time (HH:MM)","Dry-bulb (C)","GHI (W/m^2)","DNI (W/m^2)","DHI (W/m^2)","Wspd (m/s)"])
        start=dt.datetime(2001,1,1)
        for i in range(8760):
            t=start+dt.timedelta(hours=i)
            w.writerow([t.strftime("%m/%d/%Y"),f"{t.hour+1:02d}:00",temp,0,0,0,2])
    return path

def test_tmy3_time_alignment(tmp_path):
    p=tmy(tmp_path/"data.csv")
    w=read_tmy3(p)
    assert len(w["records"])==8760 and w["records"][0]["timestamp"]=="2001-01-01T00:00:00"
    assert w["records"][23]["timestamp"]=="2001-01-01T23:00:00"
    assert w["records"][-1]["timestamp"]=="2001-12-31T23:00:00"
    with pytest.raises(ValueError):read_tmy3(p,2020)
    p.write_text(p.read_text().replace("24:00","00:00",1))
    with pytest.raises(ValueError):read_tmy3(p)

def reference(path,lower=5256,upper=5256,basis="supply_sensible"):
    path.write_text("case_id,edition,metric,unit,lower,upper,range_type,source,load_basis\n"
                    f"test,engineering-v1,annual_heating_kwh,kWh,{lower},{upper},acceptance,Analytical 1200*0.025*20*8760/1000,{basis}\n"
                    "test,engineering-v1,annual_cooling_kwh,kWh,0,0.01,comparative_example,Illustrative comparison only,supply_sensible\n")
    return path

def test_reference_strict_and_scope(tmp_path):
    p=reference(tmp_path/"ref.csv")
    refs=read_reference(p)
    actual={"annual_heating_kwh":5256,"annual_cooling_kwh":1}
    rows=compare_reference(actual,refs,"test","engineering-v1")
    assert rows[0]["status"]=="PASS" and rows[1]["status"]=="OUTSIDE_EXAMPLE_RANGE"
    assert compare_reference({},refs,"test","engineering-v1")[0]["status"]=="UNAVAILABLE"
    with pytest.raises(ValueError):compare_reference(actual,refs,"test","2023")
    p=reference(p,basis="zone_sensible")
    with pytest.raises(ValueError):read_reference(p)

def test_annual_run_records_with_independent_reference(tmp_path):
    (tmp_path/"model.json").write_text(json.dumps({"zones":[_zone(flow=.025)],"surfaces":[]}))
    tmy(tmp_path/"weather.csv");reference(tmp_path/"ref.csv",5255.99,5256.01)
    spec={"schema_version":1,"variants":["element_adaptive"],"warmup_days":0,"cases":[
        {"id":"test","edition":"engineering-v1","source":"Original analytical ventilation test",
         "input_kind":"records","model":"model.json","weather":"weather.csv","weather_format":"tmy3","reference_csv":"ref.csv"}]}
    p=tmp_path/"manifest.json";p.write_text(json.dumps(spec))
    r=run_suite(p,tmp_path/"reports",progress=None)
    assert r["completed"],r["cases"]
    assert r["reference_comparison"][0]["status"]=="PASS"
    assert r["reference_comparison"][1]["status"]=="WITHIN_EXAMPLE_RANGE"
    assert r["performance"][0]["simulated_steps"]==8760
    assert Path(r["report_zip"]).is_file()
    assert "weather_sha256" in r["cases"][0]

def test_annual_metrics_reject_partial():
    g=T.ByZones([_zone()],[],method="ElementRC");r=T.Run(g,weather=_weather(3,5.),warmupDays=0)
    with pytest.raises(ValueError):annual_metrics(r)

def test_seed_assembled_cases(tmp_path):
    o=pytest.importorskip("openstudio")
    paths=create_seed_cases(tmp_path)
    for case,template in (("office","OfficeBuilding"),("residential","Residential"),("school","Educational")):
        m=o.osversion.VersionTranslator().loadModel(o.path(paths[case])).get()
        g=T.ByEnergyModel(m,template=template,hvacPolicy="strict",method="ElementRC",elementDiscretization="adaptive")
        assert len(g["zones"])==2
        assert len(set(z["program_name"] for z in g["zones"]))==2
        assert any(s["boundary"]=="interior" for s in g["surfaces"])
        assert any(s["kind"]=="window" for s in g["surfaces"])
        assert T.Run(g,weather=_weather(2,5.),warmupDays=0)["building"]["heating_kwh"]>=0.

def test_workbook_reference_extraction(tmp_path):
    o=pytest.importorskip("openpyxl")
    w=o.Workbook();s=w.active;s.title="Reference";s["B2"]=1.2;s["C2"]=1.4
    p=tmp_path/"reference.xlsx";w.save(p)
    from topologicpy.ThermalValidation import workbook_reference_to_csv
    mapping=[{"case_id":"example","edition":"fixture","metric":"annual_heating_kwh","unit":"kWh",
              "source_unit":"MWh","sheet":"Reference","cells":["B2","C2"],"range_type":"comparative_example",
              "load_basis":"supply_sensible"}]
    out=workbook_reference_to_csv(p,mapping,tmp_path/"reference.csv")
    r=read_reference(out)[0]
    assert (r["lower"],r["upper"])==(1200.,1400.)
    assert "SHA256=" in r["source"]
    assert compare_reference({"annual_heating_kwh":1500.},[r],"example","fixture")[0]["status"]=="OUTSIDE_EXAMPLE_RANGE"

def test_osm_suite_dispatch_preserves_one_reference_and_variants(tmp_path,monkeypatch):
    """SDK model with mocked external reference data; tests runner, not E+ physics."""
    o=pytest.importorskip("openstudio")
    import shutil
    from topologicpy import ThermalValidation as V
    from topologicpy.ThermalValidation import run_suite
    from topologicpy.ThermalModel import ASSETS
    from topologicpy.IdealLoads import configure
    m=o.osversion.VersionTranslator().loadModel(o.path(str(ASSETS/"OSMTemplate-OfficeBuilding-3.11.0.osm"))).get()
    pts=o.Point3dVector()
    for x,y in ((0,0),(0,4),(5,4),(5,0)):pts.append(o.Point3d(x,y,0))
    sp=o.model.Space.fromFloorPrint(pts,3,m).get()
    sp.setSpaceType(m.getBuilding().spaceType().get())
    tz=o.model.ThermalZone(m);sp.setThermalZone(tz)
    th=o.model.ThermostatSetpointDualSetpoint(m)
    for k,t in (("Heating",20.),("Cooling",25.)):
        sc=o.model.ScheduleConstant(m);sc.setValue(t);getattr(th,"set"+k+"SetpointTemperatureSchedule")(sc)
    tz.setThermostatSetpointDualSetpoint(th);configure(m,tz,sp)
    m.save(o.path(str(tmp_path/"source.osm")),True)
    p=tmp_path/"source.epw"
    with p.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["LOCATION","Fixture","None","GBR","none","000",51,0,0,0])
        for _ in range(7):w.writerow(["fixture"])
        for i in range(8760):
            t=dt.datetime(2001,1,1)+dt.timedelta(hours=i)
            row=[0]*35;row[:6]=[2001,t.month,t.day,t.hour+1,60,"?"];row[6]=5;row[21]=2;w.writerow(row)
    call=[]
    def fake(model,weatherPath,outputFolder,**kwargs):
        call.append(kwargs["cases"])
        root=Path(outputFolder)/"diagnostic";folder=root/kwargs["cases"][0];folder.mkdir(parents=True)
        paired,manifest=V.prepare_case(model,kwargs["cases"][0]);paired.save(o.path(str(folder/"case.osm")),True)
        shutil.copyfile(weatherPath,folder/"diagnostic.epw")
        weather=T.ReadEPW(weatherPath)
        ref={"timestamps":[r["timestamp"] for r in weather["records"]],
             "series":{"heating_w":[100.]*8760,"cooling_w":[10.]*8760},
             "by_key":{},"missing":[],"invalid":{},"units":{},"resolved_variables":{}}
        (folder/"reference.json").write_text(json.dumps(ref));(folder/"case.json").write_text(json.dumps(manifest))
        return {"output_folder":str(root)}
    monkeypatch.setattr(V,"run_diagnostics",fake)
    # Use real native solver for a short run, expand its hourly values only
    # to reduce CI workload for this orchestration-only fixture.
    real=T.Run
    def fast(graph,weather,**kwargs):
        r=real(graph,weather={**weather,"records":weather["records"][:2]},**kwargs)
        r["timestamps"]=[x["timestamp"] for x in weather["records"]]
        def expand(series):
            return {k:v*4380 for k,v in series.items()}
        r["building"]["series"]=expand(r["building"]["series"])
        r["zones"]={k:expand(v) for k,v in r["zones"].items()}
        r["components"]["building_series"]=expand(r["components"]["building_series"])
        r["components"]["zone_series"]={k:expand(v) for k,v in r["components"]["zone_series"].items()}
        return r
    monkeypatch.setattr(T,"Run",fast)
    spec={"schema_version":1,"variants":["element_legacy","element_adaptive"],"warmup_days":0,"cases":[
        {"id":"test","edition":"fixture","source":"Mock E+ reference for orchestration test","input_kind":"osm",
         "model":"source.osm","weather":"source.epw","template":"OfficeBuilding"}]}
    manifest=tmp_path/"manifest.json";manifest.write_text(json.dumps(spec))
    result=run_suite(manifest,tmp_path/"report",progress=None)
    assert result["completed"], result["cases"]
    assert call==[("operating_schedules",)]
    assert len(result["energyplus_comparison"])==4
    assert {r["variant"] for r in result["energyplus_comparison"]}=={"element_legacy","element_adaptive"}


def test_consolidated_public_api(tmp_path):
    """The three class APIs and retained compatibility methods remain usable."""
    import inspect
    from topologicpy.ThermalGraph import ThermalGraph as G
    from topologicpy.ThermalModel import ThermalModel as T
    from topologicpy.ThermalValidation import ThermalValidation as V
    for cls in (G, T, V):
        for name, method in inspect.getmembers(cls, inspect.isfunction):
            if name.startswith("_"):
                continue
            doc = inspect.getdoc(method)
            assert doc and "Returns\n-------" in doc, (cls.__name__, name)
            if inspect.signature(method).parameters:
                assert "Parameters\n----------" in doc, (cls.__name__, name)
    p = tmp_path / "seed.osm"
    p.write_bytes(b"OS:Version,\r\n")
    from topologicpy.ThermalModel import osm_seed_sha256
    assert T.OSMSeedSHA256(p) == osm_seed_sha256(p)
    record = {"shgc": .5, "u_w_m2k": 2.4}
    from topologicpy.ThermalModel import normal_properties
    assert T.NormalGlazingProperties(record) == normal_properties(record)
    assert G.Standard140Case(600) == V.Standard140Case(600)
    assert G.ValidationCases() == V.ValidationCases()
    assert G.DenverCases() == V.DenverCases()
    assert V.RunAnalytical()["passed"]
