"""Analytical, adapter, regression and portability checks."""
import copy
import datetime as dt
import json
from pathlib import Path
import numpy as np
import pytest
from topologicpy.ThermalModel import ThermalModel as T
from topologicpy.ThermalModel import load_resources, ASSETS

METHODS=["5R1C","7R2C","ElementRC"]
WALL=dict(name="Test wall",kind="opaque",resistance_m2k_w=2.,capacity_j_m2k=100000.)
def zone(id="a",mode="conditioned",**kw):
    return dict(id=id,name="Office",category="ClosedOffice",floor_area_m2=20.,volume_m3=60.,
                program={},conditioning=mode,**kw)
def surface(id="w",owners=("a",),area=10.,boundary="outdoors",**kw):
    return dict(id=id,owners=list(owners),area_m2=area,boundary=boundary,
                kind="wall",normal=[0,1,0],construction=WALL,**kw)
def weather(n=24,temp=0.):
    return {"records":[dict(timestamp=(dt.datetime(2001,1,1)+dt.timedelta(hours=i)).isoformat(),dry_bulb_c=temp) for i in range(n)]}
def build(method,**kw):
    return T.ByZones([zone()],[surface()],method=method,opaqueSolar=False,**kw)

@pytest.mark.parametrize("method",METHODS)
def test_steady_state_and_balance(method):
    g=build(method)
    # Initialize each node to the exact steady-state solution at 20 C.
    mat=T.Matrices(g); L=mat["L"].toarray(); c=mat["C"]
    air=mat["node_ids"].index(g["zones"][0]["air_node"])
    free=np.arange(len(c))!=air
    sol=np.zeros(len(c));sol[air]=20
    sol[free]=np.linalg.solve(L[free][:,free],-L[free,air]*20)
    reference=(L@sol)[air]
    result=T.Run(g,weather=weather(),warmupDays=0,initialTemperatures=dict(zip(mat["node_ids"],sol)))
    assert result["zones"]["a"]["heating_w"]==pytest.approx([reference]*24,abs=1e-8)
    assert result["building"]["heating_kwh"]==pytest.approx(reference*24/1000)
    assert result["diagnostics"]["max_nodal_balance_residual_w"]<1e-7
    ua=10/(.13+2+.04)
    expected=20/(1/ua+1/(3.45*4.5*20)) if method=="5R1C" else 20*ua if method=="7R2C" else 20*10/(1/3.45+2+.04)
    assert reference==pytest.approx(expected,rel=1e-9)

@pytest.mark.parametrize("method",METHODS)
def test_free_floating_converges(method):
    g=T.ByZones([zone(mode="unconditioned")],[surface()],method=method,opaqueSolar=False)
    r=T.Run(g,weather=weather(24*45,12.),warmupDays=0)
    assert r["zones"]["a"]["air_c"][-1]==pytest.approx(12.,abs=.05)
    assert r["building"]["heating_kwh"]==0 and r["building"]["cooling_kwh"]==0

@pytest.mark.parametrize("method",METHODS)
def test_graph_roundtrip(method,tmp_path):
    g=build(method)
    p=tmp_path/"model.json";T.ExportToJSON(g,p);assert T.ByJSONPath(p)==g
    assert T.ByGraph(T.Graph(g,asDictionary=True))==g
    native=T.Graph(g);assert T.ByGraph(native)==g
    from topologicpy.TGraph import TGraph
    vs=TGraph.Vertices(native)
    v=next(v for v in vs if v["dictionary"]["TPY_capacity_j_k"]>0)
    d=copy.deepcopy(v["dictionary"]);d["TPY_capacity_j_k"]*=2
    changed=TGraph.SetVertexDictionary(native,v["index"],d)
    altered=T.ByGraph(changed)
    node=next(x for x in altered["nodes"] if x["id"]==d["TPY_id"])
    assert node["capacity_j_k"]==d["TPY_capacity_j_k"]
    # Inspect the GraphML interchange format with the standard library.
    # TGraph construction/reimport was tested above; NetworkX is not required.
    import xml.etree.ElementTree as ET
    path=tmp_path/"graph.graphml"
    assert T.ExportToGraphML(g,path)
    ns={"g":"http://graphml.graphdrawing.org/xmlns"}
    root=ET.parse(path).getroot()
    assert root.tag=="{http://graphml.graphdrawing.org/xmlns}graphml"
    xml_graph=root.find("g:graph",ns)
    assert xml_graph is not None
    assert xml_graph.get("edgedefault")=="undirected"
    nodes=xml_graph.findall("g:node",ns)
    edges=xml_graph.findall("g:edge",ns)
    assert len(nodes)==len(g["nodes"])
    assert len(edges)==len(g["edges"])

    def payload(element):
        data=element.find('g:data[@key="payload"]',ns)
        assert data is not None and data.text is not None
        return json.loads(data.text)

    portable=T.Graph(g,asDictionary=True)
    assert payload(xml_graph)==portable["metadata"]
    by_xml_id={n.get("id"):payload(n) for n in nodes}
    assert len(by_xml_id)==len(nodes)
    assert {n["id"]:n for n in by_xml_id.values()}=={n["id"]:n for n in g["nodes"]}
    expected_edges={e["id"]:e for e in g["edges"]}
    assert len({e.get("id") for e in edges})==len(edges)
    for edge in edges:
        record=payload(edge)
        assert record==expected_edges[edge.get("id")]
        assert by_xml_id[edge.get("source")]["id"]==record["source"]
        assert by_xml_id[edge.get("target")]["id"]==record["target"]
        assert edge.get("directed")==("true" if record.get("directed",False) else "false")
    assert len(T.ExportToCSV(g,tmp_path/"csv"))==2
    r=T.Run(g,weather=weather(2),warmupDays=0,includeNodeResults=True,includeEdgeResults=True)
    T.ExportResultsToJSON(r,tmp_path/"r.json");T.ExportResultsToCSV(r,tmp_path/"r.csv")
    assert json.loads((tmp_path/"r.json").read_text())==r
    assert T.Compare(r,{"timestamps":r["timestamps"],**r["building"]["series"]})["heating_w"]["rmse"]==0

@pytest.mark.parametrize("method",METHODS)
def test_coupling_and_limits(method):
    a=zone(max_heating_w=0.);b=zone("b")
    s=[surface(),surface("b_ext",["b"]),surface("shared",["a","b"],boundary="interior")]
    g=T.ByZones([a,b],s,method=method)
    unc=T.ByZones([a,b],s,method=method,coupled=False)
    r=T.Run(g,weather=weather(48),warmupDays=3)
    u=T.Run(unc,weather=weather(48),warmupDays=3)
    assert r["zones"]["a"]["heating_w"]==[0.]*48
    assert r["zones"]["a"]["air_c"][-1]>u["zones"]["a"]["air_c"][-1]
    assert r["zones"]["b"]["air_c"][-1]==pytest.approx(20.)
    assert len(T.Graph(g,"spatial",True)["edges"])==1

def test_zero_cooling_limit_and_substep():
    g=T.ByZones([zone(max_cooling_w=0.)],[surface()],method="ElementRC")
    r=T.Run(g,weather=weather(48,40.),warmupDays=2,timestep=900)
    assert r["building"]["cooling_kwh"]==0
    assert r["zones"]["a"]["air_c"][-1]>25
    assert len(r["timestamps"])==192
    assert r["zone_summary"]["a"]["overheating_degree_hours"]>0

def test_mixed_order():
    s=[surface(),surface("b_ext",["b"]),surface("shared",["a","b"],boundary="interior")]
    g=T.ByZones([zone(),zone("b")],s,zoneMethods={"a":"5R1C","b":"7R2C"})
    assert g["method"]=="Graph" and g["config"]["theta"]==1
    assert T.Run(g,weather=weather(2),warmupDays=0)["building"]["heating_kwh"]>0
    assert T.ByGraph(T.Graph(g))==g

@pytest.mark.parametrize("archetype",["OfficeBuilding","Residential","Educational","Healthcare","Hotel","IndustrialWarehouse","MixedUse","Restaurant","Retail"])
def test_catalogue(archetype):
    p,c=load_resources(archetype);z=zone();del z["program"];del z["category"]
    z["name"]="Office"
    g=T.ByZones([z],[surface()],template=archetype,unclassifiedPolicy="fallback")
    assert T.Validate(g)["valid"]
    assert p["archetypes"][archetype]["source_sha256"]==c["archetypes"][archetype]["source_sha256"]

@pytest.mark.parametrize("language",["Büro","bureau","oficina","ufficio"])
def test_multilingual(language):
    z=zone();z.pop("category");z.pop("program");z["name"]=language
    g=T.ByZones([z],[surface()],unclassifiedPolicy="error")
    assert g["zones"][0]["assignment_status"]=="resolved"

def test_invalid_input():
    g=build("ElementRC");g["edges"][0]["conductance_w_k"]=-1
    with pytest.raises(ValueError):T.Validate(g)
    bad=surface();bad["kind"]="opening"
    with pytest.raises(ValueError):T.ByZones([zone()],[bad])

def test_ifc_fixture():
    from topologicpy.IFC import IFC
    p=Path(__file__).parent/"data"/"analytical-three-rooms-classified.ifc"
    a=IFC.AnalyticalModel(str(p),verbose=False);assert a.valid
    for method in METHODS:
        g=T.ByTopology(a,method=method,unclassifiedPolicy="error")
        assert {z["category"] for z in g["zones"]}=={"ClosedOffice","Restroom","MeetingRoom"}
        assert all(z["TPY_source"].get("tpy_id") for z in g["zones"])
        r=T.Run(g,weather=weather(48),warmupDays=1)
        assert r["diagnostics"]["max_nodal_balance_residual_w"]<1e-6

def test_native_adjacent_cells():
    from topologicpy.Cell import Cell
    from topologicpy.Vertex import Vertex
    from topologicpy.CellComplex import CellComplex
    cells=[Cell.Prism(origin=Vertex.ByCoordinates(x,0,0),width=5,length=4,height=3,placement="lowerleft") for x in [0,5]]
    cc=CellComplex.ByCells(cells)
    g=T.ByTopology(cc,method="ElementRC",unclassifiedPolicy="fallback")
    assert g["report"]["geometry"]["shared_interfaces"]==1
    assert sum(z["floor_area_m2"] for z in g["zones"])==pytest.approx(40.)
    assert sum(z["volume_m3"] for z in g["zones"])==pytest.approx(120.)
    assert sum(s["area_m2"] for s in g["surfaces"] if s["boundary"]=="interior")==pytest.approx(12.)

def test_assembled_sdk():
    o=pytest.importorskip("openstudio")
    seed=ASSETS/"OSMTemplate-OfficeBuilding-3.11.0.osm"
    if not seed.is_file():pytest.skip("Audited OSM seed is not installed.")
    m=o.osversion.VersionTranslator().loadModel(o.path(str(seed))).get()
    pts=o.Point3dVector()
    for x,y in [(0,0),(0,4),(5,4),(5,0)]:pts.append(o.Point3d(x,y,0))
    s=o.model.Space.fromFloorPrint(pts,3,m).get()
    s.setSpaceType(m.getBuilding().spaceType().get())
    z=o.model.ThermalZone(m);s.setThermalZone(z)
    th=o.model.ThermostatSetpointDualSetpoint(m)
    h=o.model.ScheduleConstant(m);h.setValue(20);c=o.model.ScheduleConstant(m);c.setValue(25)
    th.setHeatingSetpointTemperatureSchedule(h);th.setCoolingSetpointTemperatureSchedule(c)
    z.setThermostatSetpointDualSetpoint(th)
    g=T.ByEnergyModel(m,template="OfficeBuilding")
    assert g["zones"][0]["program"]["people"]["density"]>0
    assert g["zones"][0]["conditioning"]["heating"]==20
    assert T.Run(g,weather=weather(24),warmupDays=1)["building"]["heating_kwh"]>0

def test_native_aperture_net_area():
    from topologicpy.Cell import Cell
    from topologicpy.Vertex import Vertex
    from topologicpy.Face import Face
    from topologicpy.Topology import Topology
    c=Cell.Prism(origin=Vertex.ByCoordinates(0,0,0),width=5,length=4,height=3,placement="lowerleft")
    ap=Face.ByVertices([Vertex.ByCoordinates(x,0,z) for x,z in [(1,1),(2,1),(2,2),(1,2)]])
    c=Topology.AddApertures(c,[ap],subTopologyType="face")
    m=T.ByTopology(c,method="ElementRC",unclassifiedPolicy="fallback")
    windows=[s for s in m["surfaces"] if s["kind"]=="window"]
    assert len(windows)==1
    assert windows[0]["area_m2"]==pytest.approx(1.)
    assert sum(s["area_m2"] for s in m["surfaces"])==pytest.approx(94.)
    assert sum(s["area_m2"] for s in m["surfaces"] if s["kind"]=="wall")==pytest.approx(53.)

def test_solar_shgc_and_shade():
    a=zone(mode="unconditioned")
    window=surface()
    window.update(kind="window",construction={"name":"glass","kind":"glazing","u_w_m2k":1.8,"shgc":.5},normal=[0,0,1])
    w=weather(1,20.)
    w["records"][0].update(ghi_w_m2=100.,dhi_w_m2=100.)
    g=T.ByZones([a],[window],method="7R2C")
    r=T.Run(g,weather=w,warmupDays=0)
    assert r["zones"]["a"]["solar_gains_w"]==pytest.approx([500.])
    window["shade_factor"]=.3
    g=T.ByZones([a],[window],method="7R2C")
    assert T.Run(g,weather=w,warmupDays=0)["zones"]["a"]["solar_gains_w"]==pytest.approx([150.])

def test_epw_hour_alignment(tmp_path):
    p=tmp_path/"sample.epw"
    header="LOCATION,Test,Country,Region,Source,123,51,-0.1,0,10\n"+7*"Header\n"
    row=["2001","1","1","1","60","?","5","0","50","101325","0","0","0","100","0","100","0","0","0","0","180","2"]
    p.write_text(header+",".join(row)+"\n")
    w=T.ReadEPW(p)
    assert w["records"][0]["timestamp"]=="2001-01-01T00:00:00"
    assert w["records"][0]["ghi_w_m2"]==100.


# HVAC interoperability and sensitivity checks
"""v0.3 HVAC interoperability, conservation and sensitivity regression tests."""
import math
from topologicpy.ThermalModel import ThermalModel as T, _layer_network, _monthly_ground
from topologicpy.ThermalValidation import hourly_result, timestep_convergence
from topologicpy.IdealLoads import configure, migrate, inspect_zone

def hvac_weather(n=24, temp=5., sun=False):
    return {"interval_seconds":3600,
            "records":[{"timestamp":(dt.datetime(2001,1,1)+dt.timedelta(hours=i)).isoformat(),
                        "dry_bulb_c":temp,"ghi_w_m2":150. if sun else 0.,"dhi_w_m2":150. if sun else 0.}
                       for i in range(n)]}

def records():
    z=dict(id="a",name="Office",category="ClosedOffice",floor_area_m2=20.,volume_m3=60.,
           program={"ventilation":{"per_zone":.025}},conditioning="conditioned")
    c=dict(name="Layered wall",kind="opaque",resistance_m2k_w=2.,capacity_j_m2k=120000.,
           layers=[dict(kind="solid",resistance_m2k_w=.2,capacity_j_m2k=100000.,thickness_m=.1,conductivity_w_mk=.5,density_kg_m3=1000.,specific_heat_j_kgk=1000.,solar_absorptance=.7),
                   dict(kind="massless",resistance_m2k_w=1.5,capacity_j_m2k=0.),
                   dict(kind="solid",resistance_m2k_w=.3,capacity_j_m2k=20000.,thickness_m=.02,conductivity_w_mk=.06666666666667,density_kg_m3=1000.,specific_heat_j_kgk=1000.,solar_absorptance=.8)])
    s=dict(id="wall",owners=["a"],area_m2=10.,boundary="outdoors",kind="wall",normal=[0,1,0],construction=c)
    return [z],[s]

@pytest.mark.parametrize("method",["5R1C","7R2C","ElementRC"])
@pytest.mark.parametrize("temp",[0.,40.])
def test_load_identity_and_integrals(method,temp):
    z,s=records();g=T.ByZones(z,s,method=method)
    r=T.Run(g,weather=hvac_weather(12,temp),warmupDays=1,timestep=900,includeDiagnostics=True)
    b=r["building"];x=b["series"]
    h,c,zh,zc,vh,vc=[np.asarray(x[k]) for k in ("supply_heating_w","supply_cooling_w","zone_heating_proxy_w",
                         "zone_cooling_proxy_w","ventilation_heating_transfer_w","ventilation_cooling_transfer_w")]
    np.testing.assert_allclose(h-c,zh-zc+vh-vc,atol=1e-8)
    assert x["supply_heating_w"]==x["heating_w"]
    assert x["supply_cooling_w"]==x["cooling_w"]
    for k in ("supply_heating_w","supply_cooling_w","zone_heating_proxy_w","zone_cooling_proxy_w","ventilation_heating_transfer_w","ventilation_cooling_transfer_w"):
        assert sum(x[k])*900/3.6e6==pytest.approx(b[k[:-2]+"_kwh"])
    assert max(abs(v) for v in r["components"]["building_series"]["balance_residual_w"])<1e-6
    h=hourly_result(r)
    assert len(h["timestamps"])==12
    assert sum(h["building"]["series"]["heating_w"])/1000==pytest.approx(b["heating_kwh"])

def test_layer_solar_and_graph_roundtrip(tmp_path):
    z,s=records()
    c=s[0]["construction"];caps,rs=_layer_network(c)
    assert caps==[0.,100000.,20000.,0.]
    assert rs==pytest.approx([.1,1.75,.15])
    assert sum(rs)==pytest.approx(c["resistance_m2k_w"])
    s.append(dict(id="window",owners=["a"],area_m2=2.,boundary="outdoors",kind="window",normal=[0,1,0],
                  construction=dict(name="glass",kind="glazing",u_w_m2k=2.,shgc=.6)))
    g=T.ByZones(z,s,method="ElementRC",elementDiscretization="layers",solarModel="surface",groundInterpolation="linear")
    assert sum(g["zones"][0]["solar_nodes"].values())==pytest.approx(1.)
    p=tmp_path/"layer.json";T.ExportToJSON(g,p)
    assert T.ByJSONPath(p)==g
    assert T.ByGraph(T.Graph(g,asDictionary=True))==g
    r=T.Run(g,weather=hvac_weather(24,sun=True),warmupDays=1,includeDiagnostics=True)
    assert r["building"]["series"]["solar_gains_w"][0]>0.
    assert max(abs(v) for v in r["components"]["building_series"]["balance_residual_w"])<1e-6
    # Layer center order is preserved; reversing it changes transient response.
    s[0]["construction"]["layers"].reverse()
    reverse=T.ByZones(z,s,method="ElementRC",elementDiscretization="layers",solarModel="surface")
    rr=T.Run(reverse,weather=hvac_weather(24,sun=True),warmupDays=0)
    r0=T.Run(g,weather=hvac_weather(24,sun=True),warmupDays=0)
    assert rr["building"]["heating_kwh"]!=pytest.approx(r0["building"]["heating_kwh"])

def test_ground_interpolation_and_convergence():
    values=list(range(12))
    a=_monthly_ground(values,dt.datetime(2001,1,1),"linear")
    b=_monthly_ground([8.]*12,dt.datetime(2001,1,1),"linear")
    assert 0<a<11 and b==8.
    assert _monthly_ground(values,dt.datetime(2001,2,1),"monthly")==1.
    z,s=records();g=T.ByZones(z,s,method="ElementRC",elementDiscretization="layers")
    rows=timestep_convergence(g,hvac_weather(6),timesteps=(3600,900),warmupDays=0)
    assert len(rows)==8
    assert all(x["rmse"]==0. for x in rows if x["timestep_seconds"]==900)
    assert all(math.isfinite(x["rmse"]) for x in rows)

def sdk():
    o=pytest.importorskip("openstudio")
    from topologicpy.ThermalModel import ASSETS
    m=o.osversion.VersionTranslator().loadModel(o.path(str(ASSETS/"OSMTemplate-OfficeBuilding-3.11.0.osm"))).get()
    pts=o.Point3dVector()
    for x,y in [(0,0),(0,4),(5,4),(5,0)]:pts.append(o.Point3d(x,y,0))
    sp=o.model.Space.fromFloorPrint(pts,3,m).get();sp.setSpaceType(m.getBuilding().spaceType().get())
    zone=o.model.ThermalZone(m);sp.setThermalZone(zone)
    thermostat=o.model.ThermostatSetpointDualSetpoint(m)
    for k,t in (("Heating",20.),("Cooling",25.)):
        sched=o.model.ScheduleConstant(m);sched.setValue(t);getattr(thermostat,"set"+k+"SetpointTemperatureSchedule")(sched)
    zone.setThermostatSetpointDualSetpoint(thermostat);zone.setUseIdealAirLoads(True)
    return o,m,zone,sp

def test_migration_translates_strict_and_original_unchanged():
    o,m,z,sp=sdk();before=str(m)
    with pytest.raises(ValueError,match="Implicit ideal loads"):
        T.ByEnergyModel(m,template="OfficeBuilding",hvacPolicy="strict")
    from topologicpy.EnergyModel import EnergyModel
    new,audit=EnergyModel.ExplicitIdealLoads(m,returnReport=True)
    assert str(m)==before and audit[0]["mode"]=="explicit"
    system=new.getZoneHVACIdealLoadsAirSystems()[0]
    assert system.demandControlledVentilationType()=="OccupancySchedule"
    assert system.designSpecificationOutdoorAirObject().is_initialized()
    ft=o.energyplus.ForwardTranslator();idf=ft.translateModel(new)
    assert not ft.errors()
    assert "ZoneHVAC:IdealLoadsAirSystem" in str(idf)
    assert "HVACTemplate:Zone:IdealLoadsAirSystem" not in str(idf)
    g=T.ByEnergyModel(new,template="OfficeBuilding",hvacPolicy="strict")
    assert g["zones"][0]["hvac"]["system"]==system.nameString()
    assert g["report"]["hvac_audit"][0]["mode"]=="explicit"

def test_system_oa_authoritative_and_unsupported_fails():
    o,m,z,sp=sdk()
    z.setUseIdealAirLoads(False)
    system=configure(m,z,sp,person_basis="design")
    # A system-only OA object overrides inherited space type rates.
    oa=o.model.DesignSpecificationOutdoorAir(m);oa.setOutdoorAirMethod("Sum")
    oa.setOutdoorAirFlowperPerson(0.);oa.setOutdoorAirFlowperFloorArea(0.);oa.setOutdoorAirFlowAirChangesperHour(0.)
    oa.setOutdoorAirFlowRate(.04);system.setDesignSpecificationOutdoorAirObject(oa)
    g=T.ByEnergyModel(m,template="OfficeBuilding",hvacPolicy="strict")
    vent=g["zones"][0]["program"]["ventilation"]
    assert vent["person_basis"]=="design" and vent["per_zone"]==pytest.approx(.04)
    r=T.Run(g,weather=hvac_weather(2),warmupDays=0,includeDiagnostics=True)
    assert r["components"]["building_series"]["ventilation_m3_s"]==pytest.approx([.04,.04])
    system.setHeatRecoveryType("Sensible")
    with pytest.raises(ValueError,match="heatRecoveryType"):
        T.ByEnergyModel(m,template="OfficeBuilding")


def test_solar_alias_and_subhourly_reference(tmp_path):
    import sqlite3
    from topologicpy.ThermalValidation import VARIABLES, diagnostic_reference, compare_diagnostic
    path=tmp_path/"r.sql";w=hvac_weather(2)
    with sqlite3.connect(path) as con:
        con.executescript("""
          CREATE TABLE ReportDataDictionary(ReportDataDictionaryIndex INTEGER, KeyValue TEXT, Name TEXT, ReportingFrequency TEXT, Units TEXT);
          CREATE TABLE Time(TimeIndex INTEGER, Month INTEGER, Day INTEGER, Hour INTEGER, Minute INTEGER, Interval INTEGER, WarmupFlag INTEGER, EnvironmentPeriodIndex INTEGER);
          CREATE TABLE EnvironmentPeriods(EnvironmentPeriodIndex INTEGER, EnvironmentType INTEGER);
          CREATE TABLE ReportData(ReportDataDictionaryIndex INTEGER, TimeIndex INTEGER, Value REAL);
          INSERT INTO EnvironmentPeriods VALUES(1,3);
        """)
        for i,k in enumerate(("heating_w","cooling_w","transmitted_solar_w"),1):
            name,units,_=VARIABLES[k]
            if k=="transmitted_solar_w":name,units="Zone Windows Total Transmitted Solar Radiation Energy","J"
            con.execute("INSERT INTO ReportDataDictionary VALUES(?,?,?,?,?)",(i,"A",name,"Hourly",units))
            for hour in (1,2):
                if i==1:con.execute("INSERT INTO Time VALUES(?,?,?,?,?,?,?,?)",(hour,1,1,hour,0,60,0,1))
                con.execute("INSERT INTO ReportData VALUES(?,?,?)",(i,hour,360000.))
    ref=diagnostic_reference(path,w)
    assert ref["series"]["transmitted_solar_w"]==[100.,100.]
    assert ref["resolved_variables"]["transmitted_solar_w"].startswith("Zone Windows")
    assert "oa_standard_m3_s" in ref["missing"] and "oa_standard_m3_s" not in ref["series"]
    z,s=records();g=T.ByZones(z,s,method="ElementRC")
    r=T.Run(g,weather=w,timestep=900,warmupDays=0,includeDiagnostics=True)
    result=compare_diagnostic(r,ref,g,"baseline")
    assert result["annual"][0]["reference_kwh"]==pytest.approx(.2)
    assert any(x.get("metric")=="oa_standard_m3_s" and "unavailable" in x["reason"] for x in result["unmatched"])


@pytest.mark.parametrize("template",["Residential","Educational","Healthcare","Hotel","IndustrialWarehouse","MixedUse","Restaurant","Retail"])
def test_other_seed_explicit_translation(template):
    o=pytest.importorskip("openstudio")
    from topologicpy.ThermalModel import ASSETS
    m=o.osversion.VersionTranslator().loadModel(o.path(str(ASSETS/f"OSMTemplate-{template}-3.11.0.osm"))).get()
    pts=o.Point3dVector()
    for x,y in [(0,0),(0,4),(5,4),(5,0)]:pts.append(o.Point3d(x,y,0))
    sp=o.model.Space.fromFloorPrint(pts,3,m).get();sp.setSpaceType(m.getBuilding().spaceType().get())
    zone=o.model.ThermalZone(m);sp.setThermalZone(zone)
    thermostat=o.model.ThermostatSetpointDualSetpoint(m)
    for k,t in (("Heating",20.),("Cooling",25.)):
        sc=o.model.ScheduleConstant(m);sc.setValue(t);getattr(thermostat,"set"+k+"SetpointTemperatureSchedule")(sc)
    zone.setThermostatSetpointDualSetpoint(thermostat)
    configure(m,zone,sp)
    ft=o.energyplus.ForwardTranslator();idf=ft.translateModel(m)
    assert not ft.errors()
    assert "ZoneHVAC:IdealLoadsAirSystem" in str(idf)
    g=T.ByEnergyModel(m,template=template,hvacPolicy="strict")
    assert g["zones"][0]["hvac"]["mode"]=="explicit"
    T.Run(g,weather=hvac_weather(2),warmupDays=0)


def test_benchmark_suite_dispatch(tmp_path,monkeypatch):
    import topologicpy.ThermalValidation as v
    calls=[]
    def fake(model,weatherPath,outputFolder,**options):
        calls.append((model,weatherPath,outputFolder,options))
        return {"annual":[{"metric":"heating_w","model_kwh":1.}]}
    monkeypatch.setattr(v,"run_diagnostics",fake)
    data=v.run_benchmark_suite([{"name":"office","model":object(),"weatherPath":"a.epw","template":"OfficeBuilding"},
          {"name":"school","model":object(),"weatherPath":"b.epw","template":"Educational"}],
          tmp_path,cases=("operating_schedules",))
    assert len(data)==2 and (tmp_path/"suite_annual.csv").exists()
    assert calls[0][3]["cases"]==("operating_schedules",)
    assert calls[1][3]["template"]=="Educational"


# Glazing and optical closure
"""V0.5 passive optics, zero shortwave regression and network closure."""
import tempfile
import unittest
from topologicpy.ThermalModel import normal_properties,angular_properties,diffuse_properties
from topologicpy.ThermalValidation import _zone,_weather,_slab,run_analytical

def glazing():
    return {"id":"window","kind":"window","owners":["room"],"area_m2":4.,
            "boundary":"outdoors","normal":[0.,-1.,0.],
            "construction":{"kind":"glazing","name":"Test glazing","u_w_m2k":1.8,
                            "shgc":.55,"capacity_j_m2k":0.}}
def wall():
    return {"id":"wall","kind":"wall","owners":["room"],"area_m2":12.,
            "boundary":"outdoors","normal":[0.,-1.,0.],"construction":_slab()}
class TestGlazing(unittest.TestCase):
    def test_normal_energy_identity(self):
        for u in (.3,1.,1.8,3.4,4.,4.5,6.8):
            for shgc in (0.,.1,.15,.25,.55,.72,.85,1.):
                p=normal_properties({"shgc":shgc,"u_w_m2k":u})
                t,r,a,f=[p[k] for k in ("normal_transmittance","normal_reflectance","normal_absorptance","inward_fraction")]
                self.assertAlmostEqual(t+r+a,1)
                self.assertAlmostEqual(t+a*f,shgc)
                self.assertTrue(all(0<=v<=1 for v in (t,r,a,f)))
    def test_angle_and_diffuse(self):
        for clear in (False,True):
            c=np.linspace(0,1,721)
            t,r,a=angular_properties(c,.65,.15,clear)
            np.testing.assert_allclose(t+r+a,1,rtol=0,atol=1e-12)
            self.assertTrue(np.all(np.array([t,r,a])>=0))
            np.testing.assert_allclose([t[0],r[0],a[0]],[0,1,0],atol=1e-12)
            np.testing.assert_allclose([t[-1],r[-1],a[-1]],[.65,.15,.2],atol=1e-12)
            sky,ground=diffuse_properties(0.,.65,.15,clear)
            np.testing.assert_allclose(sky,ground,atol=1e-12)
            for tilt in (-1.,-.5,0.,.5,1.):
                for sector in diffuse_properties(tilt,.65,.15,clear):
                    self.assertAlmostEqual(sum(sector),1)
                    self.assertTrue(all(0<=v<=1 for v in sector))
    def test_explicit(self):
        p=normal_properties({"u_w_m2k":1.8,"shgc":.5,"solar_transmittance":.4,"solar_reflectance":.2,"inward_fraction":.25})
        self.assertAlmostEqual(p["inward_fraction"],.25)
        with self.assertRaises(ValueError):normal_properties({"u_w_m2k":1.8,"shgc":.5,"solar_transmittance":.6})
        with self.assertRaises(ValueError):normal_properties({"shgc":.5})
    def test_all_methods_zero_solar_and_closure(self):
        for method in ("5R1C","7R2C","ElementRC"):
            with self.subTest(method=method):
                g0=T.ByZones([_zone()],[wall(),glazing()],method=method)
                g1=T.ByZones([_zone()],[wall(),glazing()],method=method,glazingModel="angular")
                z=_weather(48,5.)
                r0=T.Run(g0,weather=z,warmupDays=0,includeDiagnostics=True)
                r1=T.Run(g1,weather=z,warmupDays=0,includeDiagnostics=True)
                for k in ("heating_w","cooling_w"):
                    np.testing.assert_allclose(r0["building"]["series"][k],r1["building"]["series"][k],atol=1e-9)
                for w in z["records"]:w.update(ghi_w_m2=150.,dhi_w_m2=150.)
                r=T.Run(g1,weather=z,warmupDays=0,includeDiagnostics=True)
                b=r["components"]["building_series"]
                self.assertGreater(sum(b["transmitted_solar_w"]),0)
                self.assertGreater(sum(b["inward_absorbed_solar_w"]),0)
                np.testing.assert_allclose(np.array(b["transmitted_solar_w"])+b["inward_absorbed_solar_w"],b["effective_solar_gain_w"],atol=1e-9)
                self.assertLess(max(abs(np.array(b["balance_residual_w"]))),1e-6)
                self.assertLess(max(abs(np.array(b["glazing_optical_balance_residual_w"]))),1e-8)
                with tempfile.TemporaryDirectory() as d:
                    p=Path(d)/"g.json";T.ExportToJSON(g1,p)
                    self.assertEqual(T.ByJSONPath(p),g1)
    def test_like_for_like_diagnostics(self):
        from topologicpy.ThermalValidation import compare_diagnostic
        g=T.ByZones([_zone()],[wall(),glazing()],method="ElementRC",glazingModel="angular")
        w=_weather(24,5.)
        for record in w["records"]:record.update(ghi_w_m2=120.,dhi_w_m2=120.)
        r=T.Run(g,weather=w,warmupDays=0,includeDiagnostics=True)
        b=r["components"]["building_series"]
        ref={"timestamps":r["timestamps"],"by_key":{},"series":{
            "heating_w":r["building"]["series"]["heating_w"],
            "cooling_w":r["building"]["series"]["cooling_w"],
            "transmitted_solar_w":b["transmitted_solar_w"],
            "transmitted_exterior_beam_w":b["transmitted_beam_solar_w"],
            "transmitted_exterior_diffuse_w":b["transmitted_diffuse_solar_w"],
            "window_heat_gain_w":list(np.maximum(0.,np.array(b["effective_solar_gain_w"])+b["glazing_outdoor_transfer_w"])),
            "window_heat_loss_w":list(np.maximum(0.,-np.array(b["effective_solar_gain_w"])-b["glazing_outdoor_transfer_w"]))}}
        result=compare_diagnostic(r,ref,g,"operating_schedules")
        for name in ("transmitted_solar_w","transmitted_beam_solar_w","transmitted_diffuse_solar_w","glazing_net_exchange_w"):
            row=next(x for x in result["components"] if x["metric"]==name)
            self.assertAlmostEqual(row["rmse"],0.)
        self.assertFalse(any(x["metric"]=="effective_solar_gain_w" for x in result["components"]))
    def test_paired_ablation_manifest_and_weather(self):
        import csv,json,zipfile
        from unittest.mock import patch
        from topologicpy.ThermalValidation import run_solar_ablation
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=["2001","1","1","1","60","flags"]+["10"]*29
            fp=root/"weather.epw"
            with fp.open("w",newline="") as f:
                wr=csv.writer(f);wr.writerows([["LOCATION","test"]]+[["header"]]*7+[row])
            (root/"model.osm").write_text("placeholder")
            spec={"schema_version":1,"cases":[{"id":"test","model":"model.osm","weather":"weather.epw","input_kind":"osm","edition":"test"}]}
            mf=root/"manifest.json";mf.write_text(json.dumps(spec))
            original=fp.read_bytes();manifests=[]
            def fake_run(path,out,**kwargs):
                spec=json.loads(Path(path).read_text());c=spec["cases"][0]
                with open(c["weather"],newline="") as f:epw=list(csv.reader(f))
                off=epw[8][13]=="0"
                if off:
                    self.assertEqual(epw[8][13:19],["0"]*6)
                    self.assertEqual(epw[8][:13],row[:13])
                    self.assertEqual(epw[8][19:],row[19:])
                manifests.append(spec)
                out=Path(out);out.mkdir();p=out/"fake.zip"
                with zipfile.ZipFile(p,"w"):pass
                rows=[{"case_id":"test","variant":v,"basis":"supply","metric":k,
                       "model_kwh":1 if off else 3,"reference_kwh":2 if off else 5}
                      for v in spec["variants"] for k in ("heating_w","cooling_w")]
                return {"completed":True,"report_zip":str(p),"energyplus_comparison":rows}
            with patch("topologicpy.ThermalValidation.run_suite",side_effect=fake_run):
                r=run_solar_ablation(mf,root/"runs",progress=None)
            self.assertTrue(r["completed"])
            self.assertEqual(len(r["delta"]),4)
            self.assertTrue(all(a["delta_error_kwh"]==-1 for a in r["delta"]))
            self.assertEqual(fp.read_bytes(),original)
            self.assertEqual(json.loads(mf.read_text()),spec)
            self.assertEqual(manifests[0]["cases"][0]["model"],manifests[1]["cases"][0]["model"])
    def test_analytical_regression(self):
        self.assertTrue(run_analytical()["passed"])
if __name__=="__main__":unittest.main()
