"""Canonical structure, lossless roundtrips, true independent engine verification."""
import copy
import csv
import datetime as dt
import importlib.metadata
import math
from pathlib import Path

import numpy as np
import pytest

from topologicpy.ThermalModel import ThermalModel as T
from topologicpy.ThermalGraph import ThermalGraph as G
from topologicpy.ThermalGraph import (_PBE_VERSION as VERSION, _orientation)
def translate(g,w): return G.Translate(g,weatherFilePath=w)
run_translation = G.RunTranslation
def native_annual(g,w,**kw): return G.RunAnnual(g,weatherFilePath=w,**kw)
compare = G.Compare


def schedule(values,minutes=(0,480,1080),kind="fractional"):
    d=[list(minutes),list(values)]
    return {"kind":kind,"default":d,"holiday":d,"summer":d,"winter":d,"rules":[]}


def case(rich=False):
    program={"ventilation":{"per_zone":.015}}
    z=[{"id":"A","name":"Office","category":"ClosedOffice","floor_area_m2":20.,
         "volume_m3":60.,"conditioning":"conditioned","program":program},
       {"id":"B","name":"Corridor","category":"Corridor","floor_area_m2":15.,
         "volume_m3":45.,"conditioning":"unconditioned","program":{"ventilation":{"per_zone":.01}}}]
    c={"name":"Test opaque","kind":"opaque","resistance_m2k_w":2.,"capacity_j_m2k":120000. if rich else 0.,
       "layers":[],"solar_absorptance":.6}
    s=[{"id":"A_wall","owners":["A"],"area_m2":20.,"boundary":"outdoors","kind":"wall","normal":[0.,-1.,0.],"construction":c},
       {"id":"B_wall","owners":["B"],"area_m2":18.,"boundary":"outdoors","kind":"wall","normal":[0.,1.,0.],"construction":c},
       {"id":"AB","owners":["A","B"],"area_m2":15.,"boundary":"interior","kind":"wall","normal":[1.,0.,0.],"construction":c}]
    kwargs={}
    if rich:
        kwargs.update(schedules={"occ":schedule([0.,.8,.1]),"heat":schedule([16.,20.,16.],kind="temperature"),
                                 "cool":schedule([30.,25.,30.],kind="temperature")},glazingModel="angular")
        z[0].update(heating_schedule="heat",cooling_schedule="cool")
        program.update(people={"density":.1,"activity_w":120.,"latent":.4,"radiant":.3,"occupancy":"occ"},
                       lighting={"watts":8.,"radiant":.4,"schedule":"occ"},
                       equipment={"watts":10.,"radiant":.3,"schedule":"occ"},
                       infiltration={"flow":.00015,"schedule":"occ"},
                       ventilation={"per_zone":.02,"per_person":.003,"schedule":"occ"})
        s.extend([{"id":"glass","owners":["A"],"area_m2":3.,"boundary":"outdoors","kind":"window","normal":[0.,-1.,0.],
                   "construction":{"name":"Test glazing","kind":"glazing","u_w_m2k":1.8,"shgc":.55,"capacity_j_m2k":0.}},
                  {"id":"ground","owners":["A"],"area_m2":20.,"boundary":"ground","kind":"floor","normal":[0.,0.,-1.],"construction":c}])
    return T.ByZones(z,s,method="ElementRC",**kwargs)


def epw(path,solar=False):
    """Generated synthetic non-leap EPW; no third-party weather asset."""
    with Path(path).open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["LOCATION","Synthetic","-","GBR","TEST","000000",51.15,-.18,0,62])
        for label in ("DESIGN CONDITIONS","TYPICAL/EXTREME PERIODS","GROUND TEMPERATURES",
                      "HOLIDAYS/DAYLIGHT SAVINGS","COMMENTS 1","COMMENTS 2","DATA PERIODS"):
            wr.writerow([label,0])
        start=dt.datetime(2009,1,1)
        for i in range(8760):
            t=start+dt.timedelta(hours=i);ir=120 if solar and 9<=t.hour<16 else 0
            row=[2009,t.month,t.day,t.hour+1,60,"synthetic",5,0,60,101325,0,0,300,ir,0,ir,
                 0,0,0,0,180,1,0,0,20,10000,0,999999999,0,0,0,0,0,0,0]
            wr.writerow(row)
    return path


@pytest.mark.parametrize("rich",[False,True])
def test_roundtrip_and_compilation(tmp_path,rich):
    native=case(rich);g=G.ByThermalModel(native)
    assert G.Validate(g)["zones"]==2
    assert G.NativeModel(g)["edges"]==native["edges"]
    assert G.NativeModel(g)["nodes"]==native["nodes"]
    G.ExportToJSON(g,tmp_path/"graph.json")
    G.ExportToGraphML(g,tmp_path/"graph.graphml")
    assert G.ByJSONPath(tmp_path/"graph.json")==g
    assert G.ByGraphMLPath(tmp_path/"graph.graphml")==g
    assert G.Hash(g)==G.Hash(G.ByJSONPath(tmp_path/"graph.json"))
    for method in ("5R1C","7R2C","ElementRC"):
        assert T.Validate(G.NativeModel(g,method))["valid"]


def test_tgraph_roundtrip():
    pytest.importorskip("topologicpy.TGraph")
    g=G.ByThermalModel(case())
    assert G.ByGraph(G.Graph(g))==g


def test_reject_native_only_edits():
    m=case();m["edges"][0]["conductance_w_k"]*=2
    with pytest.raises(ValueError,match="differ"):
        G.ByThermalModel(m)


def test_canonical_edit_dual_compilation(tmp_path):
    g=G.ByThermalModel(case());w=epw(tmp_path/"w.epw")
    p=translate(g,w)
    old=next(x for x in p["surface_audit"] if x["surface_id"]=="AB")
    edge=next(e for e in g["edges"] if e["id"]=="AB")
    edge["record"]["area_m2"]*=2
    p2=translate(g,w)
    new=next(x for x in p2["surface_audit"] if x["surface_id"]=="AB")
    assert new["area_m2"]==2*old["area_m2"]
    assert p["canonical_sha256"]!=p2["canonical_sha256"]
    assert sum(s["boundary"]=="INTERNAL" for s in p2["config"]["building"]["building_surface"])==1
    a=G.NativeModel(g)
    assert next(s["area_m2"] for s in a["surfaces"] if s["id"]=="AB")==30
    edge["target"]="does not exist"
    with pytest.raises(ValueError):G.Validate(g)


def test_orientation():
    assert _orientation([-1.,0.,0.],90.)=={"azimuth":0.,"tilt":90.}
    assert _orientation([1.,0.,0.],0.)=={"azimuth":90.,"tilt":90.}


def test_unsupported_opening(tmp_path):
    g=G.ByThermalModel(case())
    e=next(x for x in g["edges"] if x["id"]=="AB")
    e["record"]["kind"]="opening"
    e["record"]["construction"]={"kind":"air_boundary","name":"Air","layers":[]}
    with pytest.raises(ValueError,match="open exchange"):translate(g,epw(tmp_path/"w.epw"))


def test_translation_does_not_mutate_and_preserves_area(tmp_path):
    g=G.ByThermalModel(case(True));original=copy.deepcopy(g)
    p=translate(g,epw(tmp_path/"w.epw",True))
    assert g==original
    assert len(p["surface_map"])==len(g["edges"])
    assert np.isclose(sum(s["area"] for s in p["config"]["building"]["building_surface"]),
                      sum(e["record"]["area_m2"] for e in g["edges"]))
    assert p["options"]["hvac_control_variable"]=="air"
    assert next(s for s in p["config"]["building"]["building_surface"] if s["type"]=="transparent")["solar_transmittance_angular"]


@pytest.mark.parametrize("rich",[False,True])
def test_real_independent_annual(tmp_path,rich):
    try:version=importlib.metadata.version("pybuildingenergy")
    except importlib.metadata.PackageNotFoundError:pytest.skip("Optional pybuildingenergy absent")
    if version!=VERSION:pytest.skip(f"Adapter supports {VERSION}, installed {version}")
    g=G.ByThermalModel(case(rich));w=epw(tmp_path/"w.epw",rich)
    p=translate(g,w)
    ref=run_translation(p)
    assert ref["forcing_audit_pass"]
    assert len(ref["timestamps"])==8760
    assert all(v==0 for v in ref["zones"]["B"]["heating_w"])
    n=native_annual(g,w,method="ElementRC")
    rows=compare(n,ref)
    assert rows and all(math.isfinite(x["mae"]) for x in rows)
    # For the massless case compare steady-state theoretical heat requirement:
    # B is free-floating, sharing a conducting wall with conditioned A.
    if not rich:
        # Independent nodal heat balance: air A, exterior, air B,
        # wall A, partition A, wall B, partition B. Eliminate the
        # area-weighted radiant node analytically via a star-delta reduction.
        K=np.zeros((7,7))
        def link(i,j,h):
            K[i,i]+=h;K[j,j]+=h;K[i,j]-=h;K[j,i]-=h
        hc=3.45;hr=1/.13-hc
        link(0,1,18.);link(2,1,12.)
        link(3,1,20/2.04);link(5,1,18/2.04);link(4,6,15/2.)
        link(0,3,20*hc);link(0,4,15*hc)
        link(2,5,18*hc);link(2,6,15*hc)
        link(3,4,hr*20*15/35);link(5,6,hr*18*15/33)
        temperatures=np.r_[20.,5.,np.linalg.solve(K[2:,2:],-K[2:,:2]@[20.,5.])]
        tB=temperatures[2];q=(K@temperatures)[0]
        print("ANALYTICAL",q,tB,"PBE",np.mean(ref["zones"]["A"]["heating_w"][-168:]),np.mean(ref["zones"]["B"]["air_c"][-168:]),"NATIVE",np.mean(n["zones"]["A"]["heating_w"][-168:]),np.mean(n["zones"]["B"]["air_c"][-168:]))
        assert abs(np.mean(ref["zones"]["A"]["heating_w"][-168:])-q)<.5
        assert abs(np.mean(n["zones"]["A"]["heating_w"][-168:])-q)<.5
        assert abs(np.mean(ref["zones"]["B"]["air_c"][-168:])-tB)<.03
    print("RICH",rich,"NATIVE",n["timing"],"REFERENCE",ref["timing"],
          [(x["metric"],x.get("model_kwh"),x.get("reference_kwh"),x["mae"]) for x in rows if x["zone_id"] is None])
    with pytest.raises(ValueError,match="hashes"):
        compare({**n,"canonical_sha256":"different"},ref)


def _eureca_case(rich=False):
    # A real lightweight or heavyweight physical envelope plus explicit internal
    # storage, no shared partition ambiguity. Layer data deliberately specified.
    wall={"kind":"opaque","name":"Wall","layers":[{"kind":"solid","name":"Insulated mass",
           "thickness_m":.2,"conductivity_w_mk":.1,"density_kg_m3":750.,"specific_heat_j_kgk":1000.,
           "resistance_m2k_w":2.,"capacity_j_m2k":150000.,"solar_absorptance":.6}],
           "resistance_m2k_w":2.,"capacity_j_m2k":150000.,"solar_absorptance":.6}
    inside={"kind":"opaque","name":"Internal","layers":[{"kind":"solid","name":"Mass",
            "thickness_m":.1,"conductivity_w_mk":.15,"density_kg_m3":900.,"specific_heat_j_kgk":1000.,
            "resistance_m2k_w":2/3,"capacity_j_m2k":90000.,"solar_absorptance":.6}],
            "resistance_m2k_w":2/3,"capacity_j_m2k":90000.}
    z=[{"id":"A","name":"Office","category":"ClosedOffice","floor_area_m2":20.,"volume_m3":60.,
        "conditioning":"conditioned","program":{"ventilation":{"per_zone":.0125}}}]
    s=[{"id":"wall","owners":["A"],"area_m2":20.,"boundary":"outdoors","kind":"wall",
        "normal":[0.,-1.,0.],"construction":wall},
       {"id":"storage","owners":["A"],"area_m2":20.,"boundary":"adiabatic","kind":"wall",
        "normal":[1.,0.,0.],"construction":inside}]
    kwargs={"opaqueSolar":rich,"internalMass":0.}
    if rich:
        z[0]["program"].update(lighting={"watts":100.,"radiant":.4,"schedule":"occ"})
        z[0]["cooling_schedule"]="cool"
        kwargs.update(schedules={"occ":schedule([0.,1.,.1]),"cool":schedule([26.,23.,26.],kind="temperature")},
                      glazingModel="angular")
        s.append({"id":"win","owners":["A"],"area_m2":4.,"boundary":"outdoors","kind":"window",
                  "normal":[0.,-1.,0.],"construction":{"name":"Glazing","kind":"glazing","u_w_m2k":1.8,"shgc":.55}})
    return G.ByZones(z,s,method="ElementRC",**kwargs)


def test_independent_scenario_explicit(tmp_path):
    g=G.ByThermalModel(case(True));w=epw(tmp_path/"w.epw",True)
    with pytest.raises(ValueError,match="IndependentGraph"):
        G.Translate(g,backend="eureca",method="5R1C",weatherFilePath=w)
    independent=G.IndependentGraph(g)
    assert g["metadata"]["config"]["coupled"] is True
    assert independent["metadata"]["config"]["coupled"] is False
    assert G.Hash(g)!=G.Hash(independent)
    assert independent["edges"]==g["edges"]
    tr=G.Translate(independent,backend="eureca",method="7R2C",weatherFilePath=w)
    assert tr["schema"]=="TPY_EUReCATranslation"
    assert len(tr["zones"])==2


@pytest.mark.parametrize("method",["5R1C","7R2C"])
@pytest.mark.parametrize("rich",[False,True])
def test_eureca_actual_annual(tmp_path,method,rich):
    pytest.importorskip("eureca_building.thermal_zone")
    g=_eureca_case(rich)
    w=epw(tmp_path/"w.epw",rich)
    tr=G.Translate(g,backend="eureca",method=method,weatherFilePath=w)
    r=G.RunTranslation(tr)
    assert r["forcing_audit_pass"]
    assert len(r["timestamps"])==8760
    assert len(r["surface_audit"])>=1
    assert math.isfinite(r["building"]["heating_kwh"])
    if not rich:
        p=r["engine_parameters"]["A"]
        if method=="5R1C":
            h=1/(1/p["Htr_is"]+1/p["Htr_ms"]+1/p["Htr_em"])
        else:
            h=1/(p["RrestAW"]+p["R1AW"]+p["RalphaStarAW"]+p["RalphaStarIL"])
        expected=15.*(15.+h)
        actual=np.mean(r["zones"]["A"]["heating_w"][-168:])
        print("EUReCA",method,"analytic",expected,"actual",actual)
        assert actual==pytest.approx(expected,abs=.001)
        assert r["building"]["cooling_kwh"]==pytest.approx(0.)
    else:
        assert r["building"]["cooling_kwh"]>0
    native=G.RunAnnual(g,method=method,weatherFilePath=w)
    rows=G.Compare(native,r)
    print("EUReCA",method,"rich",rich,"timing",r["timing"],"native",native["timing"],
          [(x["metric"],x.get("model_kwh"),x.get("reference_kwh"),x["mae"]) for x in rows if x["zone_id"] is None])
    assert len(rows)>0
    with pytest.raises(ValueError,match="corresponding"):
        G.Compare({**native,"method":"ElementRC"},r)


def test_independent_projection_preserves_half_partition():
    g=G.ByThermalModel(case(True))
    subset=G.IndependentGraph(g,["B"])
    assert G.Validate(subset)["zones"]==1
    cut=next(e for e in subset["edges"] if e["id"]=="AB")
    original=next(e for e in g["edges"] if e["id"]=="AB")
    assert cut["source"]=="B" and cut["target"]=="boundary:adiabatic"
    assert cut["record"]["normal"]==[-v for v in original["record"]["normal"]]
    for key in ("resistance_m2k_w","capacity_j_m2k"):
        assert cut["record"]["construction"][key]==.5*original["record"]["construction"][key]
    assert G.NativeModel(subset)["config"]["coupled"] is False
    assert g["metadata"]["config"]["coupled"] is True


def test_eureca_parameterization_audit(tmp_path):
    pytest.importorskip("eureca_building.thermal_zone")
    g=_eureca_case(True)
    tr=G.Translate(g,backend="eureca",method="7R2C",weatherFilePath=epw(tmp_path/"w.epw",True))
    audit=G.AuditTranslation(tr)
    assert audit["valid"] and audit["passed"]==1
    assert audit["zones"][0]["parameters"]["RrestAW"]>0


def test_spatial_tgraph_coordinates_are_display_only():
    from topologicpy.TGraph import TGraph
    g=G.ByThermalModel(case())
    h=G.Hash(g)
    coords={"A":[1.,2.,3.],"B":{"xyz_m":[4.,5.,6.]}}
    tg=G.Graph(g,positions=coords)
    vd={v["dictionary"]["TPY_node_id"]:v["dictionary"] for v in TGraph.Vertices(tg)}
    assert [vd["A"][k] for k in "xyz"]==[1.,2.,3.]
    assert [vd["B"][k] for k in "xyz"]==[4.,5.,6.]
    assert vd["boundary:outdoors"]["TPY_symbolic_position"]
    assert len(TGraph.Edges(tg))==len(g["edges"])
    assert G.Hash(G.ByGraph(tg))==h==G.Hash(g)
    with pytest.raises(ValueError,match="each zone ID"):
        G.Graph(g,positions={"A":[1,2,3]})
    with pytest.raises(ValueError,match="coordinates"):
        G.Graph(g,positions={"A":[1,2,3],"B":[1,2,float("nan")]})


def test_scenario_changes_hash_without_altering_source():
    g=_eureca_case(True); h=G.Hash(g)
    f=G.Scenario(g,freeFloating=True,gainAllocation="iso50")
    assert G.Hash(g)==h!=G.Hash(f)
    source=g["nodes"][0]["record"]; target=f["nodes"][0]["record"]
    assert source["conditioning"]["mode"]=="conditioned"
    assert target["conditioning"]["mode"]=="unconditioned"
    assert source["program"]==target["program"]
    assert g["edges"]==f["edges"]
    assert f["metadata"]["config"]["TPY_eureca_5r1c_gain_allocation"]=="iso50"
    assert G.NativeModel(f,"5R1C")["zones"][0]["conditioning"]["mode"]=="unconditioned"


def test_coupled_partition_has_physical_effect(tmp_path):
    g=G.ByThermalModel(case()); independent=G.IndependentGraph(g)
    weather=T.ReadEPW(epw(tmp_path/"w.epw"),calendarYear=2009)
    weather["records"]=weather["records"][:336]
    for method in ("5R1C","7R2C","ElementRC"):
        n=T.Run(G.NativeModel(g,method),weather=weather,warmupDays=0)
        i=T.Run(G.NativeModel(independent,method),weather=weather,warmupDays=0)
        # An unheated adjacent room is warmed by the conditioned space.
        assert np.mean(n["zones"]["B"]["air_c"][-24:])>np.mean(i["zones"]["B"]["air_c"][-24:])+.1
        assert np.mean(n["zones"]["A"]["heating_w"][-24:])>np.mean(i["zones"]["A"]["heating_w"][-24:])+.1
        assert max(n["zones"]["B"]["heating_w"])==0.


def test_eureca_free_floating_annual(tmp_path):
    pytest.importorskip("eureca_building.thermal_zone")
    g=G.Scenario(_eureca_case(True),freeFloating=True,gainAllocation="iso50")
    w=epw(tmp_path/"w.epw",True)
    ref=G.RunAnnual(g,backend="eureca",method="5R1C",weatherFilePath=w)
    native=G.RunAnnual(g,method="5R1C",weatherFilePath=w)
    for r in (ref,native):
        assert r["building"]["heating_kwh"]==r["building"]["cooling_kwh"]==0.
        assert np.std(r["zones"]["A"]["air_c"])>.1
    rows=G.Compare(native,ref)
    ar=next(r for r in rows if r["metric"]=="air_c")
    assert np.isfinite(ar["p95_abs_error"])
    assert next(r for r in rows if r["metric"]=="heating_w")["cv_rmse_pct"] is None


def test_audit_diagnostic_ablations_do_not_change_input(monkeypatch):
    import topologicpy.ThermalGraph as module
    from topologicpy.ThermalGraph import _EurecaParameterError
    s1={"id":"g","boundary":"ground","construction":{"kind":"opaque"}}
    s2={"id":"w","boundary":"outdoors","construction":{"kind":"glazing"}}
    s3={"id":"e","boundary":"outdoors","construction":{"kind":"opaque"}}
    package={"schema":"TPY_EUReCATranslation","method":"7R2C","config":{},
             "zones":[{"zone":{"id":"A","floor_area_m2":1.},"surfaces":[s1,s2,s3]}]}
    saved=copy.deepcopy(package)
    monkeypatch.setattr(module,"_eureca_engine",lambda:None)
    def zone(entry,*args):
        if len(entry["surfaces"])==3:raise _EurecaParameterError("A",{"RrestAW":-.1},{"RgesAW_K_W":.2})
        return None,{"RrestAW":.1},None,None,None
    monkeypatch.setattr(module,"_eureca_zone",zone)
    audit=G.AuditTranslation(package,diagnose=True)
    row=audit["zones"][0]
    assert not audit["valid"] and row["parameters"]["RrestAW"]==-.1
    assert row["diagnostic_variants"]["without_ground"]["valid"]
    assert row["diagnostic_variants"]["without_glazing"]["diagnostic_only"]
    assert package==saved


def test_eureca_rejects_ground_glazing_aggregation_real_engine(tmp_path):
    """Reduced ground room resembling KIT 013; fail strictly, no resistance clamping."""
    pytest.importorskip("eureca_building.thermal_zone")
    def mat(n,t,k,rho,cp):
        return {"name":n,"kind":"solid","thickness_m":t,"conductivity_w_mk":k,
                "density_kg_m3":rho,"specific_heat_j_kgk":cp,
                "resistance_m2k_w":t/k,"capacity_j_m2k":t*rho*cp}
    def gap(n,r):
        return {"name":n,"kind":"massless","resistance_m2k_w":r,"capacity_j_m2k":0.}
    def con(n,layers):
        return {"kind":"opaque","name":n,"layers":layers,
                "resistance_m2k_w":sum(x["resistance_m2k_w"] for x in layers),
                "capacity_j_m2k":sum(x["capacity_j_m2k"] for x in layers)}
    wall=con("Light wall",[gap("Sheath",.3626),mat("Insulation",.1184,.045,265,836.8),mat("Gypsum",.0127,.16,784.9,830)])
    slab=con("Insulated slab",[mat("Insulation",.12,.035,35,1450),mat("Concrete",.15,1.4,2300,880),
                               mat("Screed",.04,1.,1800,840),gap("Underlay",.2165)])
    zone={"id":"A","name":"Reduced ground-floor room","floor_area_m2":13.65,"volume_m3":40.95,
          "program":{"ventilation":{"per_zone":.01}},"conditioning":"conditioned"}
    def surf(id,area,kind,bc,normal,construction):
        return dict(id=id,owners=["A"],area_m2=area,kind=kind,boundary=bc,normal=normal,construction=construction)
    win={"name":"Window","kind":"glazing","u_w_m2k":1.8,"shgc":.38}
    g=G.ByZones([zone],[surf("wall",6.009992,"wall","outdoors",[0,1,0],wall),
                        surf("ground",13.65,"floor","ground",[0,0,-1],slab),
                        surf("w1",1.495004,"window","outdoors",[0,1,0],win),
                        surf("w2",1.495004,"window","outdoors",[0,1,0],win)],method="ElementRC")
    tr=G.Translate(g,backend="eureca",method="7R2C",weatherFilePath=epw(tmp_path/"w.epw"))
    row=G.AuditTranslation(tr,diagnose=True)["zones"][0]
    assert not row["valid"]
    assert row["parameters"]["RrestAW"]<0
    assert row["parameter_diagnostics"]["RgesAW_K_W"]>0
    assert all(row["diagnostic_variants"][k]["valid"] for k in ("without_ground","without_glazing","ground_only"))
    with pytest.raises(ValueError,match="nonpositive"):
        G.RunTranslation(tr)
    independent=G.IndependentGraph(g)
    alt=G.Passive2CScenario(independent)
    assert G.Hash(alt)!=G.Hash(independent)
    fixed=G.AuditTranslation(G.Translate(alt,backend="eureca",method="7R2C",weatherFilePath=tmp_path/"w.epw"))["zones"][0]
    assert fixed["valid"]
    assert sum(fixed["parameters"][k] for k in ("R1AW","RrestAW"))==pytest.approx(sum(row["parameters"][k] for k in ("R1AW","RrestAW")))


# v0.8 numerical equivalence tests. The reference is the unchanged general
# sparse active-set formulation, not an annual-load fit.
def _v08_weather(hours=72):
    start=dt.datetime(2009,2,2)
    records=[]
    for i in range(hours):
        stamp=start+dt.timedelta(hours=i)
        sun=250. if 8<=stamp.hour<=16 else 0.
        records.append(dict(timestamp=stamp.isoformat(),dry_bulb_c=2. if i<24 else 34. if i<48 else 21.,
                            ghi_w_m2=sun,dni_w_m2=.7*sun,dhi_w_m2=.3*sun,wind_m_s=1.+i%5))
    return dict(interval_seconds=3600,location=dict(latitude=51.15,longitude=-.18,timezone=0),records=records)


def _v08_assert_same(a,b):
    assert a["timestamps"]==b["timestamps"]
    assert a["model_hash"]==b["model_hash"]
    assert a["zones"].keys()==b["zones"].keys()
    for z in a["zones"]:
        assert a["zones"][z].keys()==b["zones"][z].keys()
        for k,v in a["zones"][z].items():
            np.testing.assert_allclose(v,b["zones"][z][k],rtol=1e-9,atol=2e-7,err_msg=f"{z} {k}")
        assert a["zone_summary"][z].keys()==b["zone_summary"][z].keys()
        for k,v in a["zone_summary"][z].items():
            assert v==pytest.approx(b["zone_summary"][z][k],rel=1e-9,abs=2e-7),k
    for k,v in a["building"].items():
        if k=="series":
            for f,val in v.items():np.testing.assert_allclose(val,b["building"][k][f],rtol=1e-9,atol=2e-7)
        elif v is None:assert b["building"][k] is None
        else:assert v==pytest.approx(b["building"][k],rel=1e-9,abs=2e-7),k
    for k,v in a["final_temperatures_c"].items():assert v==pytest.approx(b["final_temperatures_c"][k],abs=2e-8)
    assert a["diagnostics"]["max_nodal_balance_residual_w"]<1e-6
    import json
    json.dumps(a,allow_nan=False)


@pytest.mark.parametrize("method",["5R1C","7R2C","ElementRC"])
@pytest.mark.parametrize("rate_limited",[False,True])
def test_v08_independent_schur_equivalent(method,rate_limited):
    g=G.IndependentGraph(G.ByThermalModel(case(True)))
    m=G.NativeModel(g,method)
    # Exercise scheduled gains, air-temperature/wind-dependent infiltration,
    # irregular thermal capacities, holiday handling, theta and subhourly time.
    zone=m["zones"][0]
    zone["program"]["infiltration"]["coefficients"]=[.75,.02,.04,.01]
    zone["program"]["ventilation"]["method"]="Maximum"
    zone["program"]["ventilation"]["person_basis"]="design"
    if rate_limited:zone.update(max_heating_w=120.,max_cooling_w=100.)
    m["config"]["ground_interpolation"]="linear"
    m["config"]["ground_temperature_c"]=[10.+i for i in range(12)]
    kw=dict(weather=_v08_weather(),timestep=1800,warmupDays=1,storeEvery=3,
            holidays=["02-03"],initialTemperatures={zone["air_node"]:19.})
    a=T.Run(m,solver="auto",**kw);b=T.Run(m,solver="reference",**kw)
    assert a["diagnostics"]["solver_strategy"]=="independent_schur"
    assert a["diagnostics"]["sparse_fallback_steps"]==0
    _v08_assert_same(a,b)
    if rate_limited:
        assert max(a["zones"]["A"]["heating_w"])<=120.+1e-6
        assert max(a["zones"]["A"]["cooling_w"])<=100.+1e-6


def test_v08_unconditioned_and_legacy_glazing():
    g=G.Scenario(G.IndependentGraph(G.ByThermalModel(case())),freeFloating=True)
    m=G.NativeModel(g,"5R1C")
    a=T.Run(m,weather=_v08_weather(),warmupDays=0)
    b=T.Run(m,weather=_v08_weather(),warmupDays=0,solver="reference")
    assert a["diagnostics"]["solver_strategy"]=="independent_schur"
    assert a["building"]["heating_kwh"]==a["building"]["cooling_kwh"]==0.
    _v08_assert_same(a,b)


def test_v08_solver_dispatch_and_detailed_output():
    coupled=G.ByThermalModel(case(True))
    m=G.NativeModel(coupled,"7R2C")
    weather=_v08_weather(12)
    a=T.Run(m,weather=weather,warmupDays=0)
    assert a["diagnostics"]["solver_strategy"]=="coupled_schur"
    assert "multiple room air nodes" in a["diagnostics"]["solver_reason"]
    _v08_assert_same(a,T.Run(m,weather=weather,warmupDays=0,solver="reference"))
    m=G.NativeModel(G.IndependentGraph(coupled),"7R2C")
    detailed=T.Run(m,weather=weather,warmupDays=0,includeDiagnostics=True,includeNodeResults=True,includeEdgeResults=True)
    assert detailed["diagnostics"]["solver_strategy"]=="sparse_reference"
    assert "components" in detailed and "node_temperatures_c" in detailed and "edge_heat_flow_w" in detailed
    _v08_assert_same(T.Run(m,weather=weather,warmupDays=0),detailed)
    with pytest.raises(ValueError,match="solver must be"):
        T.Run(m,weather=weather,solver="unrecognised")


def test_v08_dynamic_edge_outside_air_falls_back():
    m=G.NativeModel(G.IndependentGraph(G.ByThermalModel(case())),"5R1C")
    e=next(e for e in m["edges"] if e.get("dynamic"))
    z=m["zones"][0]
    e["target"]=z["mass_node"]  # valid custom scheduled edge, no longer boundary-to-air
    a=T.Run(m,weather=_v08_weather(12),warmupDays=0)
    assert a["diagnostics"]["solver_strategy"]=="sparse_reference"
    assert "dynamic conductance" in a["diagnostics"]["solver_reason"]
    _v08_assert_same(a,T.Run(m,weather=_v08_weather(12),warmupDays=0,solver="reference"))


@pytest.mark.parametrize("method",["5R1C","7R2C","ElementRC"])
@pytest.mark.parametrize("free",[False,True])
def test_v08_single_zone_batch_equivalent(method,free):
    g=G.IndependentGraph(G.ByThermalModel(case(True)),["A"])
    if free:g=G.Scenario(g,freeFloating=True)
    m=G.NativeModel(g,method)
    z=m["zones"][0]
    z.update(max_heating_w=115.,max_cooling_w=135.)
    z["program"]["infiltration"]["coefficients"]=[.7,0.,.03,.02]
    m["config"]["ground_interpolation"]="linear"
    m["config"]["ground_temperature_c"]=[10.+i for i in range(12)]
    kw=dict(weather=_v08_weather(),timestep=1800,warmupDays=2,storeEvery=5,
            holidays=["2009-02-03"],initialTemperatures={z["air_node"]:18.})
    a=T.Run(m,**kw);b=T.Run(m,solver="reference",**kw)
    assert a["diagnostics"]["solver_strategy"]=="independent_schur"
    # The batch is restricted to <=8 finite states; a detailed ElementRC
    # construction may exceed that limit and use the equivalent vector path.
    if method!="ElementRC":assert a["diagnostics"]["single_zone_batch"] is True
    _v08_assert_same(a,b)
    if free:assert a["building"]["heating_kwh"]==a["building"]["cooling_kwh"]==0.
    else:
        assert max(a["zones"]["A"]["heating_w"])<=115.+1e-6
        assert max(a["zones"]["A"]["cooling_w"])<=135.+1e-6


def test_v08_single_zone_temperature_dependent_infiltration():
    m=G.NativeModel(G.IndependentGraph(G.ByThermalModel(case(True)),["A"]),"5R1C")
    m["zones"][0]["program"]["infiltration"]["coefficients"]=[1.,.02,.03,.01]
    a=T.Run(m,weather=_v08_weather(),warmupDays=0)
    b=T.Run(m,weather=_v08_weather(),warmupDays=0,solver="reference")
    assert a["diagnostics"]["solver_strategy"]=="independent_schur"
    assert a["diagnostics"]["single_zone_batch"] is False
    _v08_assert_same(a,b)


def test_v08_single_zone_legacy_solar_without_location():
    m=G.NativeModel(G.IndependentGraph(G.ByThermalModel(case()),["A"]),"5R1C")
    weather=_v08_weather(48)
    weather.pop("location")
    for r in weather["records"]:r.update(dni_w_m2=0.,dhi_w_m2=40.)
    a=T.Run(m,weather=weather,warmupDays=0)
    assert a["diagnostics"]["single_zone_batch"]
    _v08_assert_same(a,T.Run(m,weather=weather,warmupDays=0,solver="reference"))
    weather["records"][0]["dni_w_m2"]=1.
    with pytest.raises(ValueError,match="latitude/longitude/timezone"):T.Run(m,weather=weather,warmupDays=0)

@pytest.mark.parametrize("method",["5R1C","7R2C","ElementRC"])
def test_v081_coupled_controls(method):
    m=G.NativeModel(G.ByThermalModel(case(True)),method)
    for i,z in enumerate(m["zones"]):
        z.update(conditioning=dict(mode="conditioned",heating=20.-i,cooling=25.+i),
                 max_heating_w=140.+i*10,max_cooling_w=110.+i*20)
    kw=dict(weather=_v08_weather(),warmupDays=1,timestep=1800,storeEvery=3)
    a=T.Run(m,**kw)
    assert a["diagnostics"]["solver_strategy"]=="coupled_schur"
    assert a["diagnostics"]["sparse_fallback_steps"]==0
    _v08_assert_same(a,T.Run(m,solver="reference",**kw))

@pytest.mark.parametrize("method",["5R1C","7R2C"])
def test_v081_matched(tmp_path,method):
    pytest.importorskip("eureca_building.thermal_zone")
    g=G.IndependentGraph(_eureca_case(True))
    before=G.Hash(g)
    kw=dict(weatherFilePath=epw(tmp_path/"w.epw",True),method=method)
    ref=G.RunAnnual(g,backend="eureca",**kw)
    n=G.RunAnnual(g,physics={"formulation":"eureca_matched"},**kw)
    assert n["formulation"]=="eureca_matched" and G.Hash(g)==before
    for k in n["zones"]["A"]:
        np.testing.assert_allclose(n["zones"]["A"][k],ref["zones"]["A"][k],atol=1e-5,rtol=0)

def test_v081_physical_gains():
    g=G.IndependentGraph(G.ByThermalModel(case(True)),["A"])
    m=G.NativeModel(g,"5R1C",formulation="physical_gains")
    w=_v08_weather()
    _v08_assert_same(T.Run(m,weather=w),T.Run(m,weather=w,solver="reference"))
    with pytest.raises(ValueError):G.NativeModel(g,"5R1C",formulation="bogus")

def test_v081_diffuse_against_pvlib():
    pv=pytest.importorskip("pvlib")
    from topologicpy.ThermalModel import _haydavies_sources
    day,zen,az,tilt,face=np.meshgrid([1,81,172,266,355],[5,40,75,89.5],[30,180,260],[0,30,90,135],[0,90,180,270],indexing="ij")
    day,zen,az,tilt,face=[v.ravel() for v in (day,zen,az,tilt,face)]
    rad=np.deg2rad
    up=np.cos(rad(zen))
    cosine=up*np.cos(rad(tilt))+np.sin(rad(zen))*np.sin(rad(tilt))*np.cos(rad(az-face))
    dni=850*up;dhi=110.
    circum,sky=_haydavies_sources(dni,dhi,up,day)
    actual=circum*np.maximum(cosine,0)+sky*(1+np.cos(rad(tilt)))/2
    expected=pv.irradiance.haydavies(tilt,face,dhi,dni,pv.irradiance.get_extra_radiation(day),zen,az)
    np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=0)
    assert _haydavies_sources(0.,0.,-.1,1)==(0.,0.)

@pytest.mark.parametrize("coupled",[True,False])
def test_v081_sky_paths(coupled):
    g=G.ByThermalModel(case(True))
    m=G.NativeModel(g if coupled else G.IndependentGraph(g,["A"]),"5R1C",sky_model="haydavies")
    assert m["config"]["TPY_sky_model"]=="haydavies"
    w=_v08_weather()
    _v08_assert_same(T.Run(m,weather=w),T.Run(m,weather=w,solver="reference"))

@pytest.mark.parametrize("name,count,shared",[("light",1,0),("heavy",1,0),("pair",2,1),("stack",3,2),("D600",1,0),("D900",1,0)])
def test_v082_cases(name,count,shared):
    graph={**G.ValidationCases(),**G.DenverCases()}[name]
    original=G.Hash(graph)
    model=G.NativeModel(graph,"ElementRC")
    assert len(model["zones"])==count
    assert sum(len(s["owners"])==2 for s in model["surfaces"])==shared
    ff=G.Scenario(graph,freeFloating=True)
    assert all(z["conditioning"]["mode"]=="unconditioned" for z in G.NativeModel(ff)["zones"])
    assert G.Hash(ff)!=original==G.Hash(graph)

def test_v082_paired_annual(tmp_path):
    pytest.importorskip("pybuildingenergy")
    if importlib.metadata.version("pybuildingenergy")!=VERSION:pytest.skip("Different optional engine version")
    graph=G.ValidationCases()["light"]
    r=G.BenchmarkAnnual(graph,epw(tmp_path/"simple.epw",True),keepHourly=True,nativeFirst=False)
    assert len(r["metrics"])==7 and len(r["monthly"])==24
    assert all(row["pass"] for row in r["audit"])
    for k in ("heating_w","cooling_w"):
        metric=next(v for v in r["metrics"] if v["metric"]==k and v["zone_id"] is None)
        assert sum(v["native_kwh"] for v in r["monthly"] if v["metric"]==k)==pytest.approx(metric["model_kwh"])
    a,b=r["hourly"]["native"],r["hourly"]["pybuildingenergy"]
    b["forcing_audit_pass"]=False
    with pytest.raises(ValueError,match="forcing"):G.Compare(a,b)

def _graph83():
    g=G.ValidationCases()["light"]
    for e in g["edges"]:
        c=e["record"]["construction"]
        c["TPY_films"]=dict(inside_convective=2.2,inside_radiative=5.13,outside_convective=11.9,outside_radiative=4.14)
        c["TPY_sky_deficit_k"]=11.
        if c["kind"]=="glazing":
            c["TPY_recess_m"]=[2.,2.,1.,.5,1.]
            c["TPY_g_table"]=dict(angles_deg=[0,45,90],g=[.55,.46,0.],diffuse=.42)
    return g

@pytest.mark.parametrize("step",[1800,3600])
def test_v083_radiation_reference(step):
    g=_graph83()
    m=G.NativeModel(g,solar_model="surface")
    w=_v08_weather(96)
    a=T.Run(m,weather=w,timestep=step,warmupDays=1)
    assert a["diagnostics"]["single_zone_batch"]
    _v08_assert_same(a,T.Run(m,weather=w,timestep=step,warmupDays=1,solver="reference"))
    with pytest.raises(ValueError,match="engine-specific"):G.Translate(g,backend="pybuildingenergy")

def test_v083_invalid_optics():
    m=G.NativeModel(_graph83())
    next(s for s in m["surfaces"] if s["kind"]=="window")["construction"]["TPY_g_table"]["g"][1]=1.2
    with pytest.raises(ValueError,match="angular g"):T.Run(m,weather=_v08_weather(24))

def test_v083_visibility_and_optical_balance():
    from topologicpy.ThermalModel import _Network,_window_beam_visibility
    net=_Network(G.NativeModel(_graph83()))
    np.testing.assert_allclose(_window_beam_visibility(net,np.array([0.,-1.,0.])),[1.])
    np.testing.assert_allclose(_window_beam_visibility(net,np.array([0.,-1.,1.])),[.75])
    np.testing.assert_allclose(_window_beam_visibility(net,np.array([2.,-1.,1.])),[0.])
    w=_v08_weather(24)
    for row in w["records"]:
        data=net.solar_inputs(row,dt.datetime.fromisoformat(row["timestamp"]),w["location"])
        _,gain,short,inward,conv,incident,reflected,outward,beam,diffuse=data
        np.testing.assert_allclose(gain+reflected+outward,incident,atol=1.e-8)
        np.testing.assert_allclose(beam+diffuse,short,atol=1.e-8)

def test_v083_persist_before_failure(tmp_path,monkeypatch):
    pytest.importorskip("pybuildingenergy")
    g=G.ValidationCases()["light"]
    file=epw(tmp_path/"trial.epw",True)
    cache=tmp_path/"runs"
    real=G.RunAnnual
    names=[]
    def interrupted(graph,backend,**kwargs):
        names.append(backend)
        if backend=="pybuildingenergy":raise RuntimeError("interruption")
        return real(graph,backend=backend,**kwargs)
    monkeypatch.setattr(G,"RunAnnual",staticmethod(interrupted))
    for i in (1,2):
        with pytest.raises(RuntimeError,match="interruption"):G.BenchmarkAnnual(g,file,cacheFolder=cache)
    assert names==["native","pybuildingenergy","pybuildingenergy"]
    assert len(list(cache.glob("native_*.gz")))==1
    with pytest.raises(RuntimeError):G.BenchmarkAnnual(g,file,cacheFolder=cache,holidays=["01-02"])
    assert len(list(cache.glob("native_*.gz")))==2


def test_v084_fabric_cases():
    for case in (600,610,620,630,640,650,660,670,680,685,695,900,910,920,930,940,950,960,980,985,995):
        g=G.Standard140Case(case)
        model=G.NativeModel(g)
        assert len(model["zones"])==(2 if case==960 else 1)
        assert sum(x["area_m2"] for x in model["surfaces"] if x["kind"]=="window")==12
        for s in model["surfaces"]:
            if s["kind"]=="floor":assert s["shade_factor"]==0
            if s["kind"]=="roof" and case in (680,695,980,995):
                assert s["construction"]["capacity_j_m2k"]==pytest.approx(.01*950*840+.4*12*840+.019*530*900)
    with pytest.raises(ValueError):G.Standard140Case(777)


@pytest.mark.parametrize("solver",["auto","reference"])
def test_v084_exact_scheduled_setpoint(solver):
    model=G.NativeModel(G.Standard140Case(685))
    z=T.Run(model,weather=_v08_weather(),warmupDays=0,solver=solver)["zones"]["Test"]
    np.testing.assert_allclose(z["air_c"],20,rtol=0,atol=1e-7)
    assert max(z["heating_w"])>0 and max(z["cooling_w"])>0
    assert not np.any(np.array(z["heating_w"])*np.array(z["cooling_w"]))


def test_v084_complete_and_signed():
    cases=(600,610,620,630,640,650,660,670,680,685,695,900,910,920,930,940,950,960,980,985,995)
    a={i:dict(heat=i,cool=i) for i in cases}
    result=G.Standard140Score(a)
    assert len(result["checks"])==40
    assert all(g["status"]=="UNVERIFIED" for g in result["groups"])
    assert [c["MWh"] for c in result["checks"] if c["test"]=="900-910"]==[-10,-10]
    with pytest.raises(ValueError):G.Standard140Score(a,[])
    with pytest.raises(ValueError):G.Standard140Score({600:a[600]})
    a[600]["heat"]=float("nan")
    with pytest.raises(ValueError):G.Standard140Score(a)


def test_v084_invalid_interpolation():
    m=G.NativeModel(G.Standard140Case(600))
    for s in m["surfaces"]:
        if s["kind"]=="window":s["construction"]["TPY_g_table"]["interpolation"]="unknown"
    with pytest.raises(ValueError,match="interpolation"):T.Run(m,weather=_v08_weather(),warmupDays=0)


@pytest.mark.parametrize("method", ["5R1C", "7R2C", "ElementRC"])
def test_v084a_graph_api(method, tmp_path):
    from topologicpy.TGraph import TGraph
    g = G.ValidationCases()["pair"]
    physical = G.Graph(g)
    compiled = G.Compile(physical, method=method)
    assert isinstance(physical, TGraph) and isinstance(compiled, TGraph)
    assert G.Hash(physical) == G.Hash(g)
    assert isinstance(G.Scenario(physical, freeFloating=True), TGraph)
    assert G.Hash(physical) == G.Hash(g)
    model = G.NativeModel(g, method)
    assert model == T.ByGraph(compiled)
    assert T.Validate(compiled) == T.Validate(model)
    np.testing.assert_array_equal(T.Matrices(compiled)["C"], T.Matrices(model)["C"])
    w = _v08_weather()
    baseline = T.Run(model, weather=w)
    _v08_assert_same(G.Simulate(compiled, w), baseline)
    _v08_assert_same(T.Run(compiled, weather=w), baseline)
    _v08_assert_same(G.Run(physical, method=method, weather=w), baseline)
    G.ExportToJSON(physical, tmp_path/"physical.json")
    T.ExportToJSON(compiled, tmp_path/"compiled.json")
    assert G.ByJSONPath(tmp_path/"physical.json") == g
    assert T.ByJSONPath(tmp_path/"compiled.json") == model


def test_v084a_weather_and_graph_levels(tmp_path):
    from topologicpy.TGraph import TGraph
    p = G.Standard140Case(600, asDictionary=False)
    assert isinstance(p, TGraph)
    c = G.Compile(p)
    assert T.ByGraph(c)["method"] == "ElementRC"
    path = epw(tmp_path/"w.epw", False)
    _v08_assert_same(G.Simulate(c, path), G.Simulate(c, weatherFilePath=path))
    with pytest.raises(ValueError): G.Compile(c)
    with pytest.raises(ValueError): G.Simulate(p, path)
    with pytest.raises(ValueError): G.Simulate(T.Graph(c, level="spatial"), path)
    with pytest.raises(ValueError): G.Simulate(c)
    with pytest.raises(ValueError): G.Simulate(c, _v08_weather(), weatherFilePath=path)


def test_v084a_energy_model():
    from topologicpy.TGraph import TGraph
    o = pytest.importorskip("openstudio")
    from topologicpy.ThermalResources import ASSETS
    seed = ASSETS/"OSMTemplate-OfficeBuilding-3.11.0.osm"
    if not seed.is_file():
        pytest.skip("Office template unavailable")
    m = o.osversion.VersionTranslator().loadModel(o.path(str(seed))).get()
    pts = o.Point3dVector()
    for x, y in [(0,0),(0,4),(5,4),(5,0)]:
        pts.append(o.Point3d(x,y,0))
    s = o.model.Space.fromFloorPrint(pts,3,m).get()
    s.setSpaceType(m.getBuilding().spaceType().get())
    z = o.model.ThermalZone(m)
    s.setThermalZone(z)
    th = o.model.ThermostatSetpointDualSetpoint(m)
    for label, value in [("Heating",20.), ("Cooling",25.)]:
        schedule = o.model.ScheduleConstant(m)
        schedule.setValue(value)
        getattr(th, "set"+label+"SetpointTemperatureSchedule")(schedule)
    z.setThermostatSetpointDualSetpoint(th)
    z.setUseIdealAirLoads(True)
    p = G.ByEnergyModel(m, template="OfficeBuilding")
    assert isinstance(p, TGraph)
    assert G.ByGraph(p) == G.ByEnergyModel(m, template="OfficeBuilding", asDictionary=True)
    c = G.Compile(p)
    assert isinstance(c, TGraph)
    assert len(G.Simulate(c, _v08_weather())["timestamps"]) == 72


def test_v084a_public_docstrings():
    import inspect
    import re
    for cls in (G, T):
        for name, method in inspect.getmembers(cls, inspect.isfunction):
            if name.startswith("_"):
                continue
            doc = inspect.getdoc(method)
            assert doc and "\nReturns\n-------\n" in doc, name
            args = list(inspect.signature(method).parameters)
            if args:
                assert "\nParameters\n----------\n" in doc, name
                assert re.findall(r"^\*{0,2}(\w+) : ", doc, re.M) == args, name


def test_v084a_simulate_honours_static_edge_edits():
    from topologicpy.TGraph import TGraph
    p = G.Standard140Case(600, asDictionary=False)
    source = G.Hash(p)
    c = G.Compile(p)
    w = _v08_weather()
    baseline = G.Simulate(c, w)["building"]["heating_kwh"]
    for edge in TGraph.Edges(c):
        attrs = dict(edge["dictionary"])
        if not attrs.get("TPY_dynamic"):
            attrs["TPY_conductance_w_k"] *= 0.8
            TGraph.SetEdgeDictionary(c, edge["index"], attrs)
    changed = G.Simulate(c, w)["building"]["heating_kwh"]
    assert changed != pytest.approx(baseline)
    assert G.Hash(p) == source
    assert G.Simulate(G.Compile(p), w)["building"]["heating_kwh"] == pytest.approx(baseline)
