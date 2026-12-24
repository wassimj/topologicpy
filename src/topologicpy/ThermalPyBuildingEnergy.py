# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional translation and independent ISO 52016 comparison with pyBuildingEnergy.

Supported API: pybuildingenergy 2.5.0; no changes or monkeypatches to its solver.
A translation package is generated from the canonical physical graph and can
be saved independently. Unsupported semantics raise rather than disappearing.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import importlib.metadata
import math
import time
import warnings
from pathlib import Path

import numpy as np

from topologicpy.ThermalGraph import ThermalGraph, _records
from topologicpy.ThermalModel import ThermalModel, _schedule, _films, _distribution, _num, _atomic_write

VERSION = "2.5.0"
YEAR = 2009  # pyBuildingEnergy maps non-leap hourly EPW data to 2009.
HOURS = 8760
CLASSES = {
    "class_i": np.array([0.,0.,0.,0.,1.]),
    "class_e": np.array([1.,0.,0.,0.,0.]),
    "class_ie": np.array([.5,0.,0.,0.,.5]),
    "class_d": np.array([.125,.25,.25,.25,.125]),
    "class_m": np.array([0.,0.,1.,0.,0.]),
}


def _year_times():
    start = dt.datetime(YEAR,1,1)
    return [start+dt.timedelta(hours=i) for i in range(HOURS)]


def _weather(path):
    path = Path(path).expanduser().resolve()
    w = ThermalModel.ReadEPW(path,calendarYear=YEAR)
    if len(w["records"]) != HOURS or [r["timestamp"] for r in w["records"]] != [
            t.isoformat() for t in _year_times()]:
        raise ValueError("v0.6 requires a complete ordered non-leap 8760-hour EPW.")
    if float(w["location"]["timezone"]) % 1:
        raise ValueError("pyBuildingEnergy 2.5.0 truncates fractional EPW time zones.")
    return path,w


def _profile(array):
    return {"hourly": np.asarray(array,dtype=float).tolist()}


def _normalized(array):
    x = np.asarray(array,dtype=float)
    if not np.isfinite(x).all() or (x < -1e-10).any():
        raise ValueError("Non-finite or negative forcing.")
    x = np.maximum(x,0.)
    peak = float(x.max())
    return peak,_profile(x/peak if peak else x)


def _thermostat(a, heating):
    vals = sorted(set(float(x) for x in a))
    if len(vals) > 2:
        raise ValueError("pyBuildingEnergy uses two-level thermostat profiles; more than two values cannot be represented.")
    active = vals[-1] if heating else vals[0]
    setback = vals[0] if heating else vals[-1]
    return active,setback,_profile(np.isclose(a,active).astype(float))


def _orientation(normal,north):
    x,y,z = normal
    # Same positive north rotation as ThermalModel._sun.
    az = (math.degrees(math.atan2(x,y))+float(north))%360
    tilt = math.degrees(math.acos(max(-1.,min(1.,z))))
    return {"azimuth":az,"tilt":tilt}


def _mass_class(rec):
    c = _distribution(rec)
    return min(CLASSES,key=lambda k: np.linalg.norm(c/max(float(c.sum()),1.)-CLASSES[k])) if c.sum() else "class_m"


def _glazing(rec,shade,angular):
    g = float(rec.get("shgc",0.))
    out = {"g_value":g*shade,"frame_area_fraction":0.}
    if angular and g*shade>0:
        from topologicpy.ThermalGlazing import normal_properties,angular_properties
        p = normal_properties(rec)
        angles=np.arange(0.,91.,10.)
        t,_,a=angular_properties(np.cos(np.radians(angles)),p["normal_transmittance"],
                                 p["normal_reflectance"],p["curve"]=="clear")
        mu,weights=np.polynomial.legendre.leggauss(48);mu=(mu+1)/2
        td,_,ad=angular_properties(mu,p["normal_transmittance"],p["normal_reflectance"],p["curve"]=="clear")
        gdiff=float((weights*mu)@(td+ad*p["inward_fraction"]))
        gv=(t+a*p["inward_fraction"])*shade
        gv[0]=g*shade
        out["solar_transmittance_angular"]={"incidence_angles_deg":angles.tolist(),
                                           "g_values":gv.tolist(),"g_diffuse":gdiff*shade}
    else:
        out["solar_transmittance_correction_factor"]=1.
    return out


def translate(graph,weatherFilePath,holidays=None,groundPerimeterM=None,
              groundWallThicknessM=None, includeSolar=True, includeGains=True,
              includeVentilation=True):
    """Translate to a versioned plain-JSON package and explicitly record differences.

    The engine receives the same sensible gain totals, thermostat levels and
    scheduled outdoor-air conductance, with source IDs preserved in a sidecar.
    Unrepresentable opening, internal glazing, uncoupled partition, multi-level
    thermostat, or temperature-dependent infiltration fails explicitly.
    """
    start=time.perf_counter()
    ThermalGraph.Validate(graph)
    zones,surfaces=_records(graph)
    m=graph["metadata"];cfg=m["config"];schedules=m["schedules"]
    # Also exercise existing native input validation before translation.
    ThermalGraph.NativeModel(graph)
    path,weather=_weather(weatherFilePath)
    if len(zones)<1:raise ValueError("No zones.")
    if not cfg.get("coupled",True) and any(s["boundary"]=="interior" for s in surfaces):
        raise ValueError("Uncoupled shared partitions require explicit re-modelling for pyBuildingEnergy.")
    if cfg.get("initial_temperature_c",20.)!=20.:
        raise ValueError("pyBuildingEnergy 2.5.0 fixes initial state at 20 C.")
    if cfg.get("albedo",.2)!=.2 and includeSolar:
        raise ValueError("pyBuildingEnergy uses fixed ground solar reflectance 0.2.")
    if cfg.get("ground_interpolation","monthly")!="monthly" and any(s["boundary"]=="ground" for s in surfaces):
        raise ValueError("Linear ground interpolation is not supported by this translator.")
    zone_map={z["id"]:f"TPY_Z{i:04d}" for i,z in enumerate(zones,1)}
    surface_map={s["id"]:f"TPY_S{i:05d}" for i,s in enumerate(surfaces,1)}
    times=[t+dt.timedelta(minutes=30) for t in _year_times()]
    hset=set(holidays or [])
    if any(not isinstance(x,str) for x in hset):raise ValueError("Holidays must be ISO date or MM-DD strings.")
    cache={}
    def values(key,default=1.):
        tag=(key,float(default))
        if tag not in cache:
            cache[tag]=np.array([_schedule(schedules,key,t,hset,default) for t in times])
        return cache[tag]
    pbe_zones=[];expected={}
    total_conv=total_gain=0.
    exterior={z["id"]:0. for z in zones}
    for s in surfaces:
        if s["boundary"]=="outdoors":
            exterior[s["owners"][0]]+=s["area_m2"]
    for z in zones:
        zid=z["id"]; token=zone_map[zid]
        area=z["floor_area_m2"];vol=z["volume_m3"]
        p=z["program"];people=p.get("people",{});light=p.get("lighting",{});eq=p.get("equipment",{})
        n=people.get("density",0.)*area*values(people.get("occupancy"))
        qp=n*values(people.get("activity"),people.get("activity_w",120.) if people else 0.)*(1-people["latent"] if people.get("latent") is not None else cfg["sensible_people_fraction"])
        ql=area*light.get("watts",0.)*values(light.get("schedule"))
        qe=area*eq.get("watts",0.)*values(eq.get("schedule"))
        qr=(qp*people.get("radiant",0.)+ql*(light.get("radiant",0.)+light.get("visible",0.))+
            qe*eq.get("radiant",0.))
        qc=(qp*(1-people.get("radiant",0.))+ql*(1-light.get("radiant",0.)-light.get("visible",0.)-light.get("return_air",0.))+
            qe*(1-eq.get("radiant",0.)-eq.get("latent",0.)-eq.get("lost",0.)))
        gain=qr+qc
        if includeGains:total_conv+=float(qc.sum());total_gain+=float(gain.sum())
        # Source programs remain authoritative. Collapse all sensible gains into
        # one explicitly profiled field; override all three engine defaults.
        peak,profile=_normalized(gain/area)
        gains=[{"name":"occupants","full_load":peak,**profile},
               {"name":"lighting","full_load":0.,**_profile(np.zeros(HOURS))},
               {"name":"appliances","full_load":0.,**_profile(np.zeros(HOURS))}]
        v=p.get("ventilation",{});inf=p.get("infiltration",{})
        vn=n if v.get("person_basis","scheduled")=="scheduled" else np.full(HOURS,people.get("density",0.)*area)
        vterms=[v.get("per_person",0.)*vn,np.full(HOURS,v.get("per_area",0.)*area),
                np.full(HOURS,v.get("per_zone",0.)),np.full(HOURS,v.get("ach",0.)*vol/3600.)]
        met=str(v.get("method","Sum")).lower()
        if met not in ("sum","maximum","max"):raise ValueError(f"Unsupported outdoor air method in {zid}.")
        flow=(np.sum(vterms,axis=0) if met=="sum" else np.max(vterms,axis=0))*values(v.get("schedule"))
        c0,c1,c2,c3=inf.get("coefficients",[1.,0.,0.,0.])
        if includeVentilation and inf.get("flow",0.) and any(abs(c)>1e-12 for c in (c1,c2,c3)):
            raise ValueError(f"Zone {zid}: temperature/wind-dependent infiltration cannot be flattened losslessly.")
        infiltration=inf.get("flow",0.)*exterior[zid]*values(inf.get("schedule"))*max(0.,c0)
        conductance=1200.*(flow*(1-cfg.get("heat_recovery_efficiency",0.))+infiltration)
        h_peak,h_profile=_normalized(conductance)
        free=z["conditioning"]["mode"]=="unconditioned"
        if free:
            lo=np.full(HOURS,cfg["heating_c"]);hi=np.full(HOURS,cfg["cooling_c"])
        else:
            lo=values(z.get("heating_schedule"),z["conditioning"]["heating"])
            hi=values(z.get("cooling_schedule"),z["conditioning"]["cooling"])
        if np.any(lo>=hi):raise ValueError(f"Invalid thermostat deadband in {zid}.")
        hs,hb,hp=_thermostat(lo,True);cs,cb,cp=_thermostat(hi,False)
        # Category key is a required lookup key only: all loads are overridden.
        # Preserve actual TPY category, program and names in the canonical graph.
        e={"name":token,"building_type_class":"Residential_apartment",
           "net_floor_area":area,"volume":vol,"free_floating":free,
           "heating_setpoint":hs,"heating_setback":hb,"cooling_setpoint":cs,"cooling_setback":cb,
           "heating_profile":hp,"cooling_profile":cp,"internal_gains":gains,
           "ventilation_type":"custom","custom_heat_transfer_coefficient_ventilation":h_peak,
           "ventilation_profile":h_profile}
        for old,new in (("max_heating_w","heating_capacity"),("max_cooling_w","cooling_capacity")):
            if z.get(old) is not None:e[new]=z[old]
        pbe_zones.append(e)
        expected[token]={"gain_w":(gain if includeGains else np.zeros(HOURS)).tolist(),
                         "h_ve_w_k":(conductance if includeVentilation else np.zeros(HOURS)).tolist(),
                         "heating_setpoint_c":lo.tolist(),"cooling_setpoint_c":hi.tolist(),"free_floating":free}
    pbe_surfaces=[];surface_audit=[];ground_area=0.;wall_thickness=[]
    for s in surfaces:
        sid=s["id"];rec=s["construction"];boundary=s["boundary"];kind=rec["kind"]
        if kind=="air_boundary" or s["kind"]=="opening":
            raise ValueError(f"Surface {sid}: open exchange is not a prescribed directional airflow. Add an explicit physical airflow model first.")
        if kind=="glazing" and boundary!="outdoors":
            raise ValueError(f"Surface {sid}: internal/ground/adiabatic glazing not supported by this adapter.")
        ri,r,re=_films(rec,s["kind"],boundary)
        hc=min(.9/ri,float(cfg.get("interior_convection_w_m2k",3.45)))
        hcb=min(.9/re,float(cfg.get("interior_convection_w_m2k",3.45)))
        orientation=_orientation(s["normal"],cfg["north_axis_degrees"])
        ec={"name":surface_map[sid],"zone":zone_map[s["owners"][0]],
            "boundary":"INTERNAL" if boundary=="interior" else boundary.upper(),"type":"transparent" if kind=="glazing" else "opaque",
            "area":s["area_m2"],"orientation":orientation,
            "u_value":1/(ri+r+re),"thermal_capacity":rec.get("capacity_j_m2k",0.),
            "construction_class":_mass_class(rec),
            "convective_heat_transfer_coefficient_internal":hc,
            "radiative_heat_transfer_coefficient_internal":1/ri-hc,
            "convective_heat_transfer_coefficient_external":.8/re,
            "radiative_heat_transfer_coefficient_external":.2/re,
            "solar_absorptance":float(rec.get("solar_absorptance",.6))*s.get("shade_factor",1.) if cfg.get("opaque_solar",True) else 0.,
            "sky_view_factor":(1+s["normal"][2])/2}
        if boundary=="interior":
            ec["adjacent_zone"]=zone_map[s["owners"][1]]
            ec["convective_heat_transfer_coefficient_internal_b"]=hcb
            ec["radiative_heat_transfer_coefficient_internal_b"]=1/re-hcb
        if boundary=="ground":ground_area+=s["area_m2"]
        if boundary=="outdoors" and s["kind"]=="wall" and kind=="opaque":
            thick=sum(float(l.get("thickness_m",0.)) for l in rec.get("layers",[]))
            if thick>0:wall_thickness.append((thick,s["area_m2"]))
        if kind=="glazing":
            # Area is exact; dimensions are equivalent square since no geometry
            # is required by our constant shading/SHGC transfer.
            ec.update(width=math.sqrt(s["area_m2"]),height=math.sqrt(s["area_m2"]),
                      solar_absorptance=0.,**_glazing(rec,s.get("shade_factor",1.),cfg.get("glazing_model")=="angular"))
        pbe_surfaces.append(ec)
        surface_audit.append({"surface_id":sid,"engine_name":ec["name"],
                              "owner_a":s["owners"][0],"owner_b":s["owners"][1] if boundary=="interior" else None,
                              "boundary":boundary,"area_m2":ec["area"],"u_w_m2k":ec["u_value"],
                              "capacity_j_m2k":ec["thermal_capacity"],"construction_class":ec["construction_class"],
                              "azimuth":orientation["azimuth"],"tilt":orientation["tilt"]})
    bld={"name":"TPY_Building","building_type_class":"Residential_apartment",
         "net_floor_area":sum(z["floor_area_m2"] for z in zones),
         "construction_class":"class_m","latitude":weather["location"]["latitude"],"longitude":weather["location"]["longitude"],
         "country":"GB"}
    bp={"temperature_setpoints":{"heating_setpoint":cfg["heating_c"],"cooling_setpoint":cfg["cooling_c"]},
        "ventilation":{"ventilation_type":"none"}}
    differences=[
        "PBE independently assembles/aggregates its element and radiation network; numerical RC edges are not translated.",
        "Explicit full-year profiles override all typology defaults (Residential_apartment is a required lookup key only).",
        "Total sensible gains and effective outdoor-air conductance matched; global radiative/convective gain split uses annual gain-weighted fraction.",
        "Source layer masses collapsed to nearest ISO five-node mass class; engine may aggregate surfaces and snap orientations to 45-degree buckets.",
        "PBE air/furniture capacity uses 10000 J/(m2 K), whereas native air capacity uses 1200 J/(m3 K).",
        "Nominal films mapped to matching total U; exterior film split assumes 80% convective, 20% radiative; zero prescribed sky temperature deficit for comparison.",
        "PBE solar algorithm and internally lumped window gain distribution differ; angular curves use total SHGC and one hemispherical diffuse value.",
        "Adiabatic surface mass is lumped into PBE air storage; square equivalent window dimensions used without geometric shading.",
        "Native and PBE weather annual calendar 2009; PBE uses preceding December as warmup; profiles are repeated by month/day in December.",
        "No actual building performance or standard-conformity claim; graph is not the engine's internal matrix."
    ]
    if ground_area:
        perimeter=float(groundPerimeterM) if groundPerimeterM is not None else 4*math.sqrt(ground_area)
        thickness=float(groundWallThicknessM) if groundWallThicknessM is not None else (
            sum(x*a for x,a in wall_thickness)/sum(a for _,a in wall_thickness) if wall_thickness else .30)
        _num(perimeter,"exposed ground perimeter",1e-9);_num(thickness,"wall thickness",0.)
        bld["exposed_perimeter"]=perimeter
        bp["construction"]={"wall_thickness":thickness}
        bp["ground_temperature_model"]="monthly";bp["ground_temperature_monthly"]=cfg["ground_temperature_c"]
        differences.append(f"Ground: PBE ISO ground conductance/soil model differs from native prescribed-film model. "
                           f"Perimeter {perimeter:.3f} m ({'supplied' if groundPerimeterM is not None else 'equivalent square estimate'}); "
                           f"wall thickness {thickness:.3f} m ({'supplied' if groundWallThicknessM is not None else 'area-weighted wall layer thickness or 0.30 m fallback'}).")
    config={"weather":{"source":"epw","file":str(path)},"building":{"building":bld,"building_parameters":bp,
            "zones":pbe_zones,"building_surface":pbe_surfaces},
            "simulation":{"include_solar":bool(includeSolar),"include_internal_gains":bool(includeGains),
                          "include_ventilation":bool(includeVentilation)}}
    options={"warmup_hours":744,"include_latent":False,"include_total":False,
             "hvac_control_variable":"air","include_thermal_bridges":False,"delta_Theta_er":0.,
             "f_int_c":total_conv/total_gain if total_gain else .4,"c_int_per_A_us":10000.}
    return {"schema":"TPY_PyBuildingEnergyTranslation","schema_version":1,"engine_version":VERSION,
            "canonical_sha256":ThermalGraph.Hash(graph),"weather_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "holidays":sorted(hset),"config":config,"options":options,"zone_map":zone_map,"surface_map":surface_map,
            "surface_audit":surface_audit,"expected_forcings":expected,
            "expected_outdoor_c":[r["dry_bulb_c"] for r in weather["records"]],"differences":differences,
            "translation_seconds":time.perf_counter()-start}


def export_translation(package,path,overwrite=False):
    """Save complete engine input, mappings, expected forcing and assumptions."""
    import json
    _atomic_write(path,json.dumps(package,indent=2,allow_nan=False)+"\n",overwrite)
    return True


def _engine():
    try:
        version=importlib.metadata.version("pybuildingenergy")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError(f"Install the optional backend: pip install pybuildingenergy=={VERSION}") from exc
    if version != VERSION:
        raise RuntimeError(f"Adapter tested for pybuildingenergy=={VERSION}; installed {version}.")
    from pybuildingenergy.source.composer import simulate_multizone
    return simulate_multizone


def _normalize(hourly,package):
    import pandas as pd
    expected_index=pd.DatetimeIndex(_year_times())
    if not hourly.index.equals(expected_index):
        raise ValueError(f"Unexpected PBE interval/calendar index ({len(hourly)} rows). Refusing positional matching.")
    zones={};summary={};audit=[]
    def column(name):
        a=hourly[name].to_numpy(dtype=float)
        if a.shape!=(HOURS,) or not np.isfinite(a).all():
            raise ValueError("Invalid engine output: "+name)
        return a
    outdoor=column("T_ext");ex=np.asarray(package["expected_outdoor_c"])
    audit.append({"zone_id":None,"metric":"outdoor_c","max_abs_error":float(np.max(np.abs(outdoor-ex))),
                  "pass":bool(np.allclose(outdoor,ex,atol=1e-8,rtol=0.))})
    for zid,token in package["zone_map"].items():
        expected=package["expected_forcings"][token]
        for key,prefix in (("gain_w","Phi_int"),("h_ve_w_k","H_ve"),
                           ("heating_setpoint_c","T_set_H"),("cooling_setpoint_c","T_set_C")):
            if expected["free_floating"] and key.endswith("setpoint_c"):continue
            a=column(f"{prefix}_{token}");b=np.asarray(expected[key])
            err=float(np.max(np.abs(a-b)))
            ok=bool(np.allclose(a,b,atol=1e-5,rtol=1e-7))
            audit.append({"zone_id":zid,"metric":key,"max_abs_error":err,"pass":ok})
        q=column(f"Q_HVAC_{token}");h=np.maximum(q,0.);c=np.maximum(-q,0.)
        zones[zid]={"heating_w":h.tolist(),"cooling_w":c.tolist(),
                    "air_c":column(f"T_air_{token}").tolist(),"radiant_c":column(f"T_rad_{token}").tolist(),
                    "operative_c":column(f"T_op_{token}").tolist()}
        summary[zid]={"heating_kwh":float(h.sum()/1000),"cooling_kwh":float(c.sum()/1000),
                      "peak_heating_w":float(h.max()),"peak_cooling_w":float(c.max())}
    bh=np.sum([z["heating_w"] for z in zones.values()],axis=0)
    bc=np.sum([z["cooling_w"] for z in zones.values()],axis=0)
    return {"schema":"TPY_ThermalResults","schema_version":1,"method":"ISO52016","backend":"pybuildingenergy",
            "engine_version":VERSION,"model_hash":package["canonical_sha256"],"timestamps":[t.isoformat() for t in expected_index],
            "timestep_seconds":3600,"store_every":1,"zones":zones,"zone_summary":summary,
            "building":{"heating_kwh":float(bh.sum()/1000),"cooling_kwh":float(bc.sum()/1000),
                        "peak_heating_w":float(bh.max()),"peak_cooling_w":float(bc.max()),
                        "series":{"heating_w":bh.tolist(),"cooling_w":bc.tolist()}},
            "forcing_audit":audit,"forcing_audit_pass":all(a["pass"] for a in audit),
            "simulation_flags":copy.deepcopy(package["config"]["simulation"]),"weather_sha256":package["weather_sha256"],
            "holidays":package.get("holidays",[]),
            "load_basis":"Ideal sensible heat demand (positive heating and cooling separately; not electricity)."}


def run_translation(package,verifyForcings=True,progress=None):
    """Execute untouched independent engine; verify forcing and exact output index."""
    if package.get("schema")!="TPY_PyBuildingEnergyTranslation" or package.get("engine_version")!=VERSION:
        raise ValueError("Unexpected translation schema/version.")
    path=Path(package["config"]["weather"]["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=package["weather_sha256"]:
        raise ValueError("Weather file changed after translation.")
    engine=_engine()
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        options=copy.deepcopy(package["options"])
        if progress is not None:options.update(progress_log_every_steps=168,progress_logger=progress)
        result=engine(copy.deepcopy(package["config"]),**options)
    solver_seconds=time.perf_counter()-start
    norm_start=time.perf_counter()
    normalized=_normalize(result.hourly,package)
    normalized["timing"]={"translation_seconds":package["translation_seconds"],"engine_call_seconds":solver_seconds,
                          "normalization_seconds":time.perf_counter()-norm_start}
    normalized["engine_warnings"]=list(dict.fromkeys(str(w.message) for w in ws))
    normalized["translation_differences"]=package["differences"]
    if verifyForcings and not normalized["forcing_audit_pass"]:
        bad=[x for x in normalized["forcing_audit"] if not x["pass"]]
        raise ValueError(f"Independent engine forcing verification failed for {len(bad)} fields: {bad[:6]}")
    return normalized


def run(graph,weatherFilePath,verifyForcings=True,progress=None,**kwargs):
    return run_translation(translate(graph,weatherFilePath,**kwargs),verifyForcings=verifyForcings,progress=progress)


def native_annual(graph,weatherFilePath,method=None,holidays=None,physics=None):
    """Run native solver on preceding December plus the same annual weather.

    Recompute annual metrics after discarding warmup. For annual schedules the
    native clock is the same 2009 calendar; December warmup weekdays may differ
    because PBE repeats the annual December profiles by date.
    """
    path,w=_weather(weatherFilePath)
    holidays=sorted(set(holidays or []))
    if any(not isinstance(x,str) for x in holidays):raise ValueError("Holidays must be ISO date or MM-DD strings.")
    warm=copy.deepcopy(w["records"][-744:])
    for r in warm:
        r["timestamp"]=dt.datetime.fromisoformat(r["timestamp"]).replace(year=YEAR-1).isoformat()
    w["records"]=warm+w["records"]
    start=time.perf_counter()
    model=ThermalGraph.NativeModel(graph,method,**(physics or {}))
    compiled=time.perf_counter()-start
    start=time.perf_counter()
    raw=ThermalModel.Run(model,weather=w,warmupDays=0,holidays=holidays)
    elapsed=time.perf_counter()-start
    start=time.perf_counter()
    zones={z:{k:v[744:] for k,v in data.items() if k in
              ("heating_w","cooling_w","air_c","radiant_c","operative_c")}
           for z,data in raw["zones"].items()}
    summary={}
    for z,data in zones.items():
        summary[z]={}
        for k in ("heating","cooling"):
            x=np.asarray(data[k+"_w"])
            summary[z][k+"_kwh"]=float(x.sum()/1000)
            summary[z]["peak_"+k+"_w"]=float(x.max())
    bh=np.sum([v["heating_w"] for v in zones.values()],axis=0)
    bc=np.sum([v["cooling_w"] for v in zones.values()],axis=0)
    return {"schema":"TPY_ThermalResults","schema_version":1,"backend":"native","method":model["method"],
            "model_hash":raw["model_hash"],"canonical_sha256":ThermalGraph.Hash(graph),
            "weather_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"holidays":holidays,
            "timestamps":raw["timestamps"][744:],"timestep_seconds":3600,"store_every":1,
            "zones":zones,"zone_summary":summary,
            "building":{"heating_kwh":float(bh.sum()/1000),"cooling_kwh":float(bc.sum()/1000),
                        "peak_heating_w":float(bh.max()),"peak_cooling_w":float(bc.max()),
                        "series":{"heating_w":bh.tolist(),"cooling_w":bc.tolist()}},
            "timing":{"compilation_seconds":compiled,"engine_call_seconds":elapsed,
                      "normalization_seconds":time.perf_counter()-start}}


def compare(native,reference):
    """Compare same physical graph, all zones and exact time index. No interpolation."""
    if native.get("canonical_sha256") != reference.get("model_hash"):
        raise ValueError("Canonical graph hashes differ.")
    if native.get("weather_sha256")!=reference.get("weather_sha256"):
        raise ValueError("Weather file hashes differ.")
    if native.get("holidays",[])!=reference.get("holidays",[]):
        raise ValueError("Holiday calendars differ.")
    if not all(reference.get("simulation_flags",{}).get(k,False) for k in ("include_solar","include_internal_gains","include_ventilation")):
        raise ValueError("Comparison requires full physical forcings; encode ablations in the canonical graph.")
    if native["timestamps"]!=reference["timestamps"] or set(native["zones"])!=set(reference["zones"]):
        raise ValueError("Incompatible zone sets or interval timestamps.")
    if native["timestep_seconds"]!=3600 or reference["timestep_seconds"]!=3600:
        raise ValueError("Comparison requires one-hour output intervals.")
    if not reference.get("forcing_audit_pass",False):
        raise ValueError("The reference engine failed the input-forcing audit.")
    rows=[]
    for zid in [None,*native["zones"]]:
        a=native["building"]["series"] if zid is None else native["zones"][zid]
        b=reference["building"]["series"] if zid is None else reference["zones"][zid]
        for k in ("heating_w","cooling_w","air_c","radiant_c","operative_c"):
            if k not in a or k not in b:continue
            x,y=np.asarray(a[k],float),np.asarray(b[k],float)
            if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite or mismatched result series.")
            err=x-y
            row={"method":native["method"],"reference":reference["backend"],"zone_id":zid,
                 "metric":k,"mae":float(np.abs(err).mean()),"rmse":float(np.sqrt(np.mean(err**2))),
                 "bias":float(err.mean()),"correlation":float(np.corrcoef(x,y)[0,1]) if x.std()>1e-12 and y.std()>1e-12 else None}
            if k.endswith("_w"):
                energy=float(x.sum()/1000);ref=float(y.sum()/1000)
                peak=float(x.max());rp=float(y.max())
                row.update(model_kwh=energy,reference_kwh=ref,energy_error_kwh=energy-ref,
                           annual_error_pct=100*(energy-ref)/ref if ref>1. else None,
                           peak_model_w=peak,peak_reference_w=rp,
                           peak_error_pct=100*(peak-rp)/rp if rp>10. else None)
            rows.append(row)
    return rows
