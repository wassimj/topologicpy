"""Analytical, adapter, regression and portability checks."""
import copy
import datetime as dt
import json
from pathlib import Path
import numpy as np
import pytest
from topologicpy.ThermalModel import ThermalModel as T
from topologicpy.ThermalResources import load_resources, ASSETS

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
