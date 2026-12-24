"""V0.4 independent analytical checks, adaptive refinement, and suite contracts."""
import csv
import datetime as dt
import copy
import json
from pathlib import Path
import pytest
from topologicpy.ThermalModel import ThermalModel as T, _adaptive_layer_network
from topologicpy.ThermalBenchmark import (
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
    from topologicpy.ThermalBenchmark import workbook_reference_to_csv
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
    from topologicpy.ThermalBenchmark import run_suite
    from topologicpy.ThermalResources import ASSETS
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
