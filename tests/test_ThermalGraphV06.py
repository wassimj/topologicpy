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
from topologicpy.ThermalPyBuildingEnergy import translate,run_translation,native_annual,compare,VERSION,_orientation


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
