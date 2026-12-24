# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent thermal verification, reference comparison and reproducible suites.

Analytical checks use closed-form equations. The external comparison runner
does not certify compliance with ANSI/ASHRAE Standard 140.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import tempfile
import time

import numpy as np

from topologicpy.ThermalModel import ThermalModel as T, _adaptive_layer_network, _layer_network, _distribution

VARIANTS = {
    "5R1C": ("5R1C", {}),
    "7R2C": ("7R2C", {}),
    "element_legacy": ("ElementRC", {}),
    "element_surface": ("ElementRC", {"solarModel": "surface"}),
    "element_layers": ("ElementRC", {"elementDiscretization": "layers", "solarModel": "surface"}),
    "element_adaptive": ("ElementRC", {"elementDiscretization": "adaptive", "solarModel": "surface"}),
}
OPTIONAL_VARIANTS = {
    "element_adaptive_fine": ("ElementRC", {"elementDiscretization": "adaptive", "adaptiveTimeScale": 900., "solarModel": "surface"}),
    "mixed_lumped": ("7R2C", {}),
}
METRICS = {
    "annual_heating_kwh": "kWh", "annual_cooling_kwh": "kWh",
    "hourly_peak_heating_w": "W", "hourly_peak_cooling_w": "W",
    "min_air_c": "C", "max_air_c": "C", "mean_air_c": "C",
}

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024), b""): h.update(buf)
    return h.hexdigest()

def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

def _csv(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        if keys:
            writer=csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

def _weather(hours, temperature):
    start=dt.datetime(2001,1,1)
    return {"interval_seconds":3600,"records":[
        {"timestamp":(start+dt.timedelta(hours=i)).isoformat(),
         "dry_bulb_c":temperature,"ghi_w_m2":0.,"dni_w_m2":0.,"dhi_w_m2":0.,"wind_m_s":0.}
        for i in range(hours)]}

def _zone(mode="conditioned", flow=0.):
    return {"id":"room","name":"Test room","category":"ClosedOffice",
            "floor_area_m2":20.,"volume_m3":60.,
            "conditioning":mode,"program":{"ventilation":{"per_zone":flow}}}

def _slab(thickness=.3, k=1.4, rho=2300., cp=880.):
    r=thickness/k; c=thickness*rho*cp
    return {"name":"Homogeneous slab","kind":"opaque","resistance_m2k_w":r,"capacity_j_m2k":c,
            "layers":[{"kind":"solid","thickness_m":thickness,"conductivity_w_mk":k,
                       "density_kg_m3":rho,"specific_heat_j_kgk":cp,
                       "resistance_m2k_w":r,"capacity_j_m2k":c}]}

def slab_response(construction, period_hours=24., mode="adaptive", time_scale_seconds=3600., max_segments=32):
    """Complex inner-face flux from a 1 K outside-face sinusoid, inner face fixed.

    For a homogeneous slab (one massive layer), the exact 1D diffusion
    solution is q(L) = k*gamma/sinh(gamma*L), gamma=sqrt(i*omega/alpha).
    This isolates construction spatial discretization from timestep, films,
    HVAC and whole-building solar assumptions. Units W/m² per K.
    """
    layers=construction.get("layers",[])
    if len(layers)!=1 or layers[0].get("kind")!="solid":
        raise ValueError("Analytical slab requires one homogeneous solid layer.")
    l=layers[0]; d=float(l["thickness_m"]);k=float(l["conductivity_w_mk"])
    rho=float(l["density_kg_m3"]);cp=float(l["specific_heat_j_kgk"])
    if not all(math.isfinite(v) and v>0 for v in (d,k,rho,cp,period_hours)):
        raise ValueError("Positive finite slab properties and period required.")
    if not math.isclose(construction["resistance_m2k_w"],d/k,rel_tol=1e-6) or not math.isclose(construction["capacity_j_m2k"],d*rho*cp,rel_tol=1e-6):
        raise ValueError("Inconsistent homogeneous slab properties.")
    if mode=="adaptive":caps,rs,_=_adaptive_layer_network(construction,time_scale_seconds,max_segments)
    elif mode=="layers":caps,rs=_layer_network(construction)
    elif mode=="five_node":
        r=construction["resistance_m2k_w"];caps=_distribution(construction);rs=[r/6,r/3,r/3,r/6]
    else:raise ValueError("Invalid slab discretization.")
    omega=2*math.pi/(period_hours*3600)
    gamma=np.sqrt(1j*omega*rho*cp/k)
    exact=k*gamma/np.sinh(gamma*d)
    # Complex nodal energy balances on the internal finite volumes.
    g=1/np.asarray(rs);n=len(caps)-2
    a=np.diag(g[:-1]+g[1:]+1j*omega*np.asarray(caps[1:-1]))
    if n>1:a+=np.diag(-g[1:-1],1)+np.diag(-g[1:-1],-1)
    rhs=np.zeros(n,complex);rhs[0]=g[0]
    flux=np.linalg.solve(a,rhs)[-1]*g[-1]
    return {"mode":mode,"target_seconds":time_scale_seconds if mode=="adaptive" else None,
            "nodes":len(caps),"period_hours":period_hours,
            "reference_amplitude_w_m2":float(abs(exact)),"model_amplitude_w_m2":float(abs(flux)),
            "reference_phase_deg":float(np.angle(exact,deg=True)),"model_phase_deg":float(np.angle(flux,deg=True)),
            "complex_relative_error":float(abs(flux-exact)/abs(exact)),
            "phase_error_deg":float(np.angle(flux/exact,deg=True))}

def run_analytical(outputFolder=None):
    """Reproducible independent engineering verification (no OpenStudio)."""
    rows=[];harmonic=[]
    def check(case,method,metric,actual,reference,tolerance,units):
        rows.append({"case":case,"method":method,"metric":metric,"model":float(actual),
                     "reference":float(reference),"absolute_error":float(abs(actual-reference)),
                     "absolute_tolerance":float(tolerance),"unit":units,
                     "status":"PASS" if abs(actual-reference)<=tolerance else "FAIL"})
    for method in ("5R1C","7R2C","ElementRC"):
        # 0.025 m³/s * 1200 J/m³K * 20 K = 600 W.
        g=T.ByZones([_zone(flow=.025)],[],method=method,opaqueSolar=False)
        for temp,kind,setpoint in ((0.,"heating",20.),(40.,"cooling",25.)):
            # Initialize exactly at setpoint to exclude startup storage.
            initial={n["id"]:setpoint for n in g["nodes"] if "boundary" not in n}
            r=T.Run(g,weather=_weather(6,temp),warmupDays=0,initialTemperatures=initial,includeDiagnostics=True)
            expected=1200*.025*abs(setpoint-temp)
            check("outdoor_air_only",method,kind+"_w",r["building"]["series"][kind+"_w"][-1],expected,1e-6,"W")
            check("outdoor_air_only",method,kind+"_kwh",r["building"][kind+"_kwh"],expected*6/1000,1e-8,"kWh")
        # A single wall, steady state. Formulation-specific films are explicit.
        con={"name":"Wall","kind":"opaque","resistance_m2k_w":2.,"capacity_j_m2k":100000.}
        s={"id":"w","owners":["room"],"area_m2":10.,"boundary":"outdoors","kind":"wall",
           "normal":[0,1,0],"construction":con}
        g=T.ByZones([_zone()],[s],method=method,opaqueSolar=False)
        # Repeat 60 days of constant excitation without supplying the native
        # matrix's steady-state solution as an initial condition.
        r=T.Run(g,weather=_weather(24,0.),warmupDays=60)
        ua=10/(.13+2+.04)
        expected=20/(1/ua+1/(3.45*4.5*20)) if method=="5R1C" else 20*ua if method=="7R2C" else 20*10/(1/3.45+2+.04)
        check("steady_wall",method,"heating_w",r["building"]["series"]["heating_w"][-1],expected,.02,"W")
    # Free-floating air only: C*dT/dt=H(To-T), exact exponential.
    g=T.ByZones([_zone("unconditioned",.04)],[],method="ElementRC",opaqueSolar=False)
    for step in (300,60,30):
        r=T.Run(g,weather=_weather(1,0.),warmupDays=0,timestep=step)
        exact=20*math.exp(-(1200*.04)*3600/(1200*60))
        check("free_float_exponential",f"ElementRC {step}s","final_air_c",
              r["final_temperatures_c"]["room:air"],exact,{300:.6,60:.15,30:.07}[step],"C")
    # Independent 24-hour temperature wave through 300 mm concrete.
    slab=_slab()
    for mode,target in (("five_node",None),("layers",None),("adaptive",3600.),("adaptive",900.),("adaptive",225.)):
        harmonic.append(slab_response(slab,mode=mode,time_scale_seconds=target or 3600.))
    fine=harmonic[-1]
    check("harmonic_slab","adaptive 225s","complex_relative_error",fine["complex_relative_error"],0.,.05,"fraction")
    # Adiabatic, unconditioned, two coupled rooms: graph must conserve stored energy.
    from copy import deepcopy
    a=_zone("unconditioned"); b=deepcopy(a);b.update(id="other",name="Second test room")
    s={"id":"partition","owners":["room","other"],"area_m2":10.,"boundary":"interior",
       "kind":"wall","normal":[1,0,0],"construction":_slab(.15)}
    g=T.ByZones([a,b],[s],method="ElementRC",elementDiscretization="adaptive",opaqueSolar=False)
    ini={n["id"]:10. if n.get("zone_id")=="other" else 30. if n.get("zone_id")=="room" else 20.
         for n in g["nodes"] if "boundary" not in n}
    r=T.Run(g,weather=_weather(24,18.),initialTemperatures=ini,warmupDays=0,timestep=900)
    stored_before=sum(n["capacity_j_k"]*ini[n["id"]] for n in g["nodes"] if n["id"] in ini)
    stored_after=sum(n["capacity_j_k"]*r["final_temperatures_c"][n["id"]] for n in g["nodes"] if n["id"] in ini)
    check("closed_two_zone","ElementRC adaptive","storage_change_j",stored_after-stored_before,0.,.01,"J")
    result={"checks":rows,"slab_response":harmonic,"passed":all(r["status"]=="PASS" for r in rows),
            "scope":"Independent analytical engineering checks; not Standard 140 acceptance."}
    if outputFolder is not None:
        p=Path(outputFolder);p.mkdir(parents=True,exist_ok=True)
        _csv(p/"analytical_checks.csv",rows);_csv(p/"slab_response.csv",harmonic);_json(p/"analytical_summary.json",result)
    return result

def read_tmy3(path, calendar_year=2001):
    """Read standard NREL TMY3 CSV directly (including Standard 140 weather).

    Radiation is hourly Wh/m², numerically equal to mean W/m² for the
    one-hour interval. TMY3 dates identify the end of each hour (01–24).
    Weather has no leap day; source-month years are normalized to a single
    nonleap calendar. The originally published weather data are not altered.
    """
    import calendar
    if type(calendar_year) is not int or calendar.isleap(calendar_year):
        raise ValueError("TMY3 requires a nonleap calendar year.")
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        rows=csv.reader(f)
        meta=next(rows)
        if len(meta)<7:raise ValueError("Incomplete TMY3 station header.")
        header=[v.strip() for v in next(rows)]
        fields={"date":"Date (MM/DD/YYYY)","time":"Time (HH:MM)",
                "dry_bulb_c":"Dry-bulb (C)","ghi_w_m2":"GHI (W/m^2)",
                "dni_w_m2":"DNI (W/m^2)","dhi_w_m2":"DHI (W/m^2)","wind_m_s":"Wspd (m/s)"}
        if len(set(header))!=len(header) or not set(fields.values())<=set(header):
            raise ValueError("Unsupported TMY3 header: expected original NREL column labels.")
        idx={k:header.index(v) for k,v in fields.items()}
        records=[]
        for row in rows:
            if not row:continue
            if len(row)!=len(header):raise ValueError("Incomplete TMY3 weather row.")
            day=dt.datetime.strptime(row[idx["date"]],"%m/%d/%Y")
            h,m=map(int,row[idx["time"]].split(":"))
            if not 1<=h<=24 or m!=0:raise ValueError("TMY3 hours must end 01:00 through 24:00.")
            stamp=dt.datetime(calendar_year,day.month,day.day,h-1)
            values={k:float(row[i]) for k,i in idx.items() if k not in ("date","time")}
            for k,v in values.items():
                lo,hi=(-90.,70.) if k=="dry_bulb_c" else (0.,100.) if k=="wind_m_s" else (0.,1500.)
                if not math.isfinite(v) or not lo<=v<=hi:raise ValueError("Invalid TMY3 weather: "+k)
            records.append({"timestamp":stamp.isoformat(),**values})
    st=dt.datetime(calendar_year,1,1)
    if len(records)!=8760 or any(r["timestamp"]!=(st+dt.timedelta(hours=i)).isoformat() for i,r in enumerate(records)):
        raise ValueError("TMY3 must contain every hour of a single nonleap typical year.")
    loc={"station_id":meta[0].strip(),"city":meta[1].strip(),"state":meta[2].strip(),
         "timezone":float(meta[3]),"latitude":float(meta[4]),"longitude":float(meta[5]),"elevation_m":float(meta[6])}
    for k,limit in (("latitude",90),("longitude",180),("timezone",14)):
        if not math.isfinite(loc[k]) or abs(loc[k])>limit:raise ValueError("Invalid TMY3 station metadata.")
    if not math.isfinite(loc["elevation_m"]):raise ValueError("Invalid TMY3 elevation.")
    return {"calendar_year":calendar_year,"interval_seconds":3600,"records":records,"location":loc,
            "source":str(Path(path).resolve()),"weather_format":"TMY3"}

def create_seed_cases(output_folder):
    """Create three original, small assembled OSM examples for cross-archetype tests.

    A user still supplies actual local-climate EPWs. Explicit ideal systems
    and space types reproduce the seed's actual program and constructions.
    These are TopologicPy benchmark designs, not ASHRAE test buildings.
    """
    import openstudio as o
    from topologicpy.ThermalResources import ASSETS
    from topologicpy.IdealLoads import configure
    root=Path(output_folder).resolve();root.mkdir(parents=True,exist_ok=True)
    specs=[
        ("office","OfficeBuilding",6.,5.,3.,["ClosedOffice","Conference"],.35),
        ("residential","Residential",4.,5.,2.7,["Living Room","Bedroom"],.2),
        ("school","Educational",8.,7.,3.2,["Educational | Classroom","Educational | Library"],.3),
    ]
    paths={}
    for case,template,width,depth,height,types,wwr in specs:
        path=root/(case+".osm")
        if path.exists():raise FileExistsError(path)
        m=o.osversion.VersionTranslator().loadModel(o.path(str(ASSETS/f"OSMTemplate-{template}-3.11.0.osm"))).get()
        spaces=o.model.SpaceVector()
        for j,typ in enumerate(types):
            points=o.Point3dVector()
            for x,y in ((j*width,0),(j*width,depth),((j+1)*width,depth),((j+1)*width,0)):
                points.append(o.Point3d(x,y,0))
            sp=o.model.Space.fromFloorPrint(points,height,m).get()
            sp.setName(case+" "+typ);sp.additionalProperties().setFeature("tpy_id",case+"_"+str(j))
            candidates=[st for st in m.getSpaceTypes() if st.nameString()==typ or " - "+typ+" - " in st.nameString()]
            if len(candidates)!=1:raise ValueError("Seed space type missing or ambiguous: "+typ)
            if not sp.setSpaceType(candidates[0]):raise ValueError("Space type assignment failed.")
            tz=o.model.ThermalZone(m);tz.setName(case+" Zone "+str(j+1));sp.setThermalZone(tz)
            th=o.model.ThermostatSetpointDualSetpoint(m)
            for k,t in (("Heating",20.),("Cooling",25.)):
                sc=o.model.ScheduleConstant(m);sc.setValue(t)
                if not getattr(th,"set"+k+"SetpointTemperatureSchedule")(sc):raise ValueError("Setpoint assignment failed.")
            tz.setThermostatSetpointDualSetpoint(th)
            configure(m,tz,sp);spaces.append(sp)
        o.model.matchSurfaces(spaces)
        for sp in spaces:
            for sf in sp.surfaces():
                if sf.outsideBoundaryCondition()=="Outdoors" and sf.surfaceType()=="Wall":
                    if not sf.setWindowToWallRatio(wwr).is_initialized():raise ValueError("Window creation failed.")
        # Strict native adaptation and OpenStudio forward translation before save.
        g=T.ByEnergyModel(m,template=template,hvacPolicy="strict",method="ElementRC")
        if len(g["zones"])!=2 or not any(s["boundary"]=="interior" for s in g["surfaces"]):
            raise ValueError("Benchmark partition was not matched.")
        ft=o.energyplus.ForwardTranslator();ft.translateModel(m)
        if ft.errors():raise ValueError("Benchmark OSM could not translate: "+str(list(ft.errors())))
        if not m.save(o.path(str(path)),False):raise ValueError("OSM save failed.")
        paths[case]=str(path)
    return paths


def annual_metrics(result):
    """Full calendar-year metrics, no partial-year extrapolation.

    The peak uses an hourly mean, including for subhourly native runs.
    Free-floating temperatures are supported for a single zone only.
    """
    from topologicpy.ThermalValidation import hourly_result
    if result.get("store_every")!=1:raise ValueError("Annual metrics require all simulated timesteps.")
    r=hourly_result(result); ts=[dt.datetime.fromisoformat(x) for x in r["timestamps"]]
    if not ts or ts[0]!=dt.datetime(ts[0].year,1,1) or ts[-1]+dt.timedelta(hours=1)!=dt.datetime(ts[0].year+1,1,1) or any(b-a!=dt.timedelta(hours=1) for a,b in zip(ts,ts[1:])):
        raise ValueError("Exactly one complete calendar year required.")
    series=r["building"]["series"]
    out={"annual_heating_kwh":sum(series["heating_w"])/1000.,
         "annual_cooling_kwh":sum(series["cooling_w"])/1000.,
         "hourly_peak_heating_w":max(series["heating_w"]),
         "hourly_peak_cooling_w":max(series["cooling_w"])}
    if len(r["zones"])==1:
        air=next(iter(r["zones"].values()))["air_c"]
        out.update(min_air_c=min(air),max_air_c=max(air),mean_air_c=sum(air)/len(air))
    return out

def workbook_reference_to_csv(workbook, mappings, destination):
    """Extract published reference cells without guessing workbook layout.

    Each mapping specifies case_id, edition, metric, unit, sheet,
    cells (list of explicitly selected numerical source addresses),
    source_unit, range_type and load_basis. Range is min/max of those
    values; acceptance bounds must be an explicit two-cell pair.
    Only MWh->kWh or kW->W automatic conversions are supported.
    Formula cells require cached values. Requires optional openpyxl.
    """
    import openpyxl
    path=Path(workbook).resolve()
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    rows=[]
    try:
        for m in mappings:
            sheet=book[m["sheet"]]; cells=m["cells"]
            if not isinstance(cells,list) or not cells or len(set(cells))!=len(cells):
                raise ValueError("Specify unique individual reference cells.")
            if m["range_type"]=="acceptance" and len(cells)!=2:
                raise ValueError("Acceptance needs explicitly published lower and upper cells.")
            vals=[]
            for cell in cells:
                if not re.fullmatch(r"[A-Za-z]{1,3}[1-9][0-9]*",cell):raise ValueError("Only individual Excel cell addresses supported.")
                v=sheet[cell].value
                if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
                    raise ValueError("Reference cell not finite numeric: "+cell)
                vals.append(float(v))
            unit=m["unit"]; source_unit=m["source_unit"]
            if source_unit==unit:factor=1.
            elif (source_unit,unit) in (("MWh","kWh"),("kW","W")):factor=1000.
            else:raise ValueError("Unsupported explicit reference unit conversion.")
            if m["range_type"]=="acceptance" and vals[0]>vals[1]:raise ValueError("Reversed acceptance cell bounds.")
            rows.append({k:m[k] for k in ("case_id","edition","metric","unit","range_type","load_basis")}|{
                "lower":min(vals)*factor,"upper":max(vals)*factor,
                "source":f"{path.name}; SHA256={_sha(path)}; {m['sheet']}!{','.join(cells)}; source unit {source_unit}"})
    finally:book.close()
    p=Path(destination)
    if p.exists():raise FileExistsError(p)
    try:
        _csv(p,rows);read_reference(p)
    except Exception:
        p.unlink(missing_ok=True);raise
    return str(p)

def create_analytical_annual_cases(output_folder):
    """Create two exact annual reference cases with synthetic hourly climates.

    Constant ideal air setpoints, no envelope or gains, 0.025 m³/s OA.
    The temperatures vary seasonally and diurnally while remaining below
    heating or above cooling setpoint respectively. Exact hourly heat
    requirement is evaluated from air heat capacity and temperature difference.
    These are engineered weather fixtures, not measured weather or BESTEST.
    """
    root=Path(output_folder).resolve();root.mkdir(parents=True,exist_ok=True)
    cases=[]
    for cid,setpoint,center,season,diurnal,kind in (("cold_oa",20.,4.,8.,3.,"heating"),
                                                  ("hot_oa",25.,36.,5.,3.,"cooling")):
        folder=root/cid;folder.mkdir()
        z=_zone(flow=.025)
        model={"zones":[z],"surfaces":[],"options":{"initialTemperature":setpoint}}
        _json(folder/"model.json",model)
        start=dt.datetime(2001,1,1);loads=[]
        with (folder/"synthetic_tmy3.csv").open("w",newline="",encoding="utf-8") as f:
            wr=csv.writer(f)
            wr.writerow(["000000","Synthetic "+cid,"XX",0.,0.,0.,0.])
            wr.writerow(["Date (MM/DD/YYYY)","Time (HH:MM)","Dry-bulb (C)","GHI (W/m^2)","DNI (W/m^2)","DHI (W/m^2)","Wspd (m/s)"])
            for i in range(8760):
                t=start+dt.timedelta(hours=i)
                temp=round(center+season*math.cos(2*math.pi*i/8760)+diurnal*math.sin(2*math.pi*i/24),4)
                wr.writerow([t.strftime("%m/%d/%Y"),f"{t.hour+1:02d}:00",temp,0,0,0,2])
                loads.append(1200*.025*abs(setpoint-temp))
        values={"annual_heating_kwh":sum(loads)/1000 if kind=="heating" else 0.,
                "annual_cooling_kwh":sum(loads)/1000 if kind=="cooling" else 0.,
                "hourly_peak_heating_w":max(loads) if kind=="heating" else 0.,
                "hourly_peak_cooling_w":max(loads) if kind=="cooling" else 0.}
        refs=[]
        for k,v in values.items():
            # Numeric tolerance only: exact closed-form reference.
            tol=1e-5
            refs.append({"case_id":cid,"edition":"TPY analytical v1","metric":k,"unit":METRICS[k],
                "lower":max(0.,v-tol),"upper":v+tol,"range_type":"acceptance","load_basis":"supply_sensible",
                "source":"Independent hourly OA equation Q=1200*0.025*abs(Tset-To); synthetic weather."})
        _csv(folder/"reference.csv",refs)
        cases.append({"id":cid,"edition":"TPY analytical v1","source":"Original synthetic analytical case; no formal standard.",
                      "input_kind":"records","model":f"{cid}/model.json","weather":f"{cid}/synthetic_tmy3.csv",
                      "weather_format":"tmy3","reference_csv":f"{cid}/reference.csv"})
    p=root/"annual_analytical_manifest.json"
    _json(p,{"schema_version":1,"variants":["5R1C","7R2C","element_adaptive"],"timestep_seconds":3600,
             "warmup_days":0,"cases":cases})
    return str(p)


def read_reference(path):
    """Read an independently transcribed, explicitly scoped reference table.

    Column contract: case_id, edition, metric, unit, lower, upper,
    range_type (comparative_example or acceptance), source, load_basis.
    Bounds are inclusive; comparative examples never produce PASS/FAIL.
    """
    required={"case_id","edition","metric","unit","lower","upper","range_type","source","load_basis"}
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not required<=set(reader.fieldnames or []):raise ValueError("Reference CSV missing columns: "+str(sorted(required-set(reader.fieldnames or []))))
        rows=list(reader)
    if not rows:raise ValueError("No reference metrics; populate from a verified source first.")
    seen=set()
    for row in rows:
        key=(row["case_id"],row["edition"],row["metric"],row["load_basis"])
        if key in seen:raise ValueError("Duplicate reference metric: "+str(key))
        seen.add(key)
        if not all(str(row[k]).strip() for k in required):raise ValueError("Blank reference field.")
        if row["metric"] not in METRICS or row["unit"]!=METRICS[row["metric"]]:raise ValueError("Reference metric/unit mismatch.")
        if row["range_type"] not in ("comparative_example","acceptance"):raise ValueError("Unknown reference range type.")
        basis="air_temperature" if row["metric"].endswith("_c") else "supply_sensible"
        if row["load_basis"]!=basis:raise ValueError("Reference basis does not match native metric; reconcile externally first.")
        row["lower"],row["upper"]=float(row["lower"]),float(row["upper"])
        if not math.isfinite(row["lower"]) or not math.isfinite(row["upper"]) or row["lower"]>row["upper"]:raise ValueError("Invalid bound.")
    return rows

def compare_reference(metrics, references, case_id, edition):
    """Compare explicitly matched case/edition/metric. Never infer missing data."""
    selected=[r for r in references if r["case_id"]==case_id and r["edition"]==edition]
    if not selected:raise ValueError("No reference for matching case and edition: "+case_id)
    out=[]
    for r in selected:
        value=metrics.get(r["metric"])
        if value is None: status="UNAVAILABLE";distance=None
        else:
            if not math.isfinite(value):raise ValueError("Nonfinite model metric.")
            distance=max(r["lower"]-value,value-r["upper"],0.)
            if r["range_type"]=="acceptance":status="PASS" if distance==0 else "FAIL"
            else:status="WITHIN_EXAMPLE_RANGE" if distance==0 else "OUTSIDE_EXAMPLE_RANGE"
        out.append({**r,"model_value":value,"distance_outside_range":distance,"status":status})
    return out

def _graph_stats(g):
    return {"nodes":len(g["nodes"]),"edges":len(g["edges"]),"zones":len(g["zones"]),
            "surfaces":len(g["surfaces"]),"capacity_j_k":sum(n["capacity_j_k"] for n in g["nodes"]),
            "capped_layers":sum(d["capped_layers"] for d in g["report"].get("adaptive_discretization",[])),
            "aggregate_only_surfaces":sum(d["source"]=="aggregate_only" for d in g["report"].get("adaptive_discretization",[]))}

def run_suite(manifestPath, outputFolder, osBinaryPath=None, progress=print):
    """Run multi-building/independent-climate validation using a JSON manifest.

    Inputs are exact assembled OSM + EPW pairs or portable native graph inputs
    (zone/surface records + schedules) + EPW. OSM cases reuse one diagnostic
    EnergyPlus baseline per case. Native-only cases require external reference
    tables; no claim of model equivalence is inferred from a case identifier.
    A per-case reference CSV is optional for OSM. Failure leaves evidence.
    """
    from topologicpy import ThermalValidation as V
    import zipfile
    import scipy
    mf=Path(manifestPath).resolve(); spec=json.loads(mf.read_text(encoding="utf-8"))
    if spec.get("schema_version")!=1:raise ValueError("Unsupported benchmark manifest version.")
    cases=spec["cases"]; names=[c["id"] for c in cases]
    if not names or len(set(names))!=len(names) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",n) for n in names):
        raise ValueError("Unique filesystem-safe case identifiers required.")
    variants=spec.get("variants",list(VARIANTS))
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(VARIANTS)|set(OPTIONAL_VARIANTS):raise ValueError("Unknown or duplicate variant.")
    step=spec.get("timestep_seconds",3600);warm=spec.get("warmup_days",14)
    if type(step) is not int or step<=0 or 3600%step or type(warm) is not int or warm<0:raise ValueError("Invalid timestep or warmup days.")
    if any(c.get("input_kind") not in ("osm","records") for c in cases):raise ValueError("Unknown benchmark input_kind.")
    glazing=spec.get("glazing_model","angular")
    if glazing not in ("legacy","angular"):raise ValueError("Invalid glazing_model.")
    parent=Path(outputFolder).resolve();parent.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="TPY_Validation_V05_",dir=parent))
    _json(root/"input_manifest.json",spec)
    status=[];metrics=[];comparison=[];performance=[];annual=[]
    diagnostics={k:[] for k in ("monthly","rooms","components","monthly_components","totals","unmatched")}
    provenance={"python":platform.python_version(),"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,
                "manifest_sha256":_sha(mf),"timestep_seconds":step,"warmup_days":warm,"cases":status,
                "thermal_release":"0.5","osm_glazing_model":glazing,
                "source_sha256":{n:_sha(Path(__file__).with_name(n+".py")) for n in ("ThermalBenchmark","ThermalModel","ThermalGlazing","ThermalValidation")}}
    def update():
        _json(root/"provenance.json",provenance)
        for name,rows in (("annual_metrics",metrics),("reference_comparison",comparison),("performance",performance),("energyplus_comparison",annual)):
            _csv(root/(name+".csv"),rows)
        for name,rows in diagnostics.items():_csv(root/("energyplus_"+name+".csv"),rows)
    def locate(value):
        p=(mf.parent/value).resolve()
        if not p.is_file():raise FileNotFoundError(p)
        return p
    for c in cases:
        folder=root/c["id"];folder.mkdir()
        state={"case_id":c["id"],"edition":c.get("edition"),"status":"running","source":c.get("source")}
        status.append(state);update()
        try:
            if progress:progress("Benchmark: "+c["id"])
            if not c.get("source") or not c.get("edition"):raise ValueError("Specify case source and edition/revision.")
            weather_path=locate(c["weather"]);source=locate(c["model"])
            state.update(model_path=str(source),model_sha256=_sha(source),weather_path=str(weather_path),weather_sha256=_sha(weather_path))
            weather_format=c.get("weather_format","epw")
            if weather_format not in ("epw","tmy3"):raise ValueError("Unsupported weather format.")
            if c["input_kind"]=="osm" and weather_format!="epw":raise ValueError("EnergyPlus OSM cases require EPW.")
            w=T.ReadEPW(weather_path) if weather_format=="epw" else read_tmy3(weather_path,c.get("calendar_year",2001))
            state["weather_format"]=weather_format
            n=len(w["records"])
            if n not in (8760,8784):raise ValueError("Annual benchmark requires full-year weather.")
            yr=w["calendar_year"]
            if w["records"][0]["timestamp"]!=dt.datetime(yr,1,1).isoformat() or w["records"][-1]["timestamp"]!=dt.datetime(yr,12,31,23).isoformat():
                raise ValueError("Annual benchmark requires calendar-aligned weather.")
            ref=None; refs=None
            if c.get("reference_csv"):
                rp=locate(c["reference_csv"]);refs=read_reference(rp);state["reference_sha256"]=_sha(rp)
            common={"template":c.get("template","MixedUse")}
            if c["input_kind"]=="osm":
                import openstudio as o
                state["glazing_model"]=glazing
                state["openstudio_sdk"]=o.openStudioVersion()
                m=o.osversion.VersionTranslator().loadModel(o.path(str(source)))
                if not m.is_initialized():raise ValueError("Could not load OSM.")
                model=m.get()
                # Strict extraction before a potentially costly EnergyPlus run.
                T.ByEnergyModel(model,method="ElementRC",hvacPolicy="strict",glazingModel=glazing,**common)
                comparison_case=c.get("comparison_case","operating_schedules")
                if comparison_case not in ("operating_schedules","baseline"):raise ValueError("Unsupported OSM annual comparison case.")
                state["comparison_case"]=comparison_case
                result=V.run_diagnostics(model,weather_path,folder,osBinaryPath=osBinaryPath,
                    cases=(comparison_case,),methods=("ElementRC",),baselineSensitivities=False,
                    warmupDays=warm,nativeTimestep=step,saveHourly=True,progress=progress,
                    thermalOptions={"glazingModel":glazing},**common)
                path=Path(result["output_folder"])/comparison_case
                state["reference_run"]=str(path)
                state["paired_osm_sha256"]=_sha(path/"case.osm")
                state["paired_epw_sha256"]=_sha(path/"diagnostic.epw")
                model=o.osversion.VersionTranslator().loadModel(o.path(str(path/"case.osm"))).get()
                w=T.ReadEPW(path/"diagnostic.epw")
                ref=json.loads((path/"reference.json").read_text(encoding="utf-8"))
                case_manifest=json.loads((path/"case.json").read_text(encoding="utf-8"))
                outputs_path=path/"run"/"eplusout.err"
                if outputs_path.exists():state["energyplus_header"]=outputs_path.read_text(errors="replace").splitlines()[:2]
            else:
                if refs is None:raise ValueError("Independent reference CSV required for records cases.")
                model=json.loads(source.read_text(encoding="utf-8"))
                if set(model.get("options",{})) & {"elementDiscretization","solarModel","method","template"}:
                    raise ValueError("Native case options cannot override variant settings or template.")
                # Inputs are actual case records, with explicit programs and constructions.
                if any("program" not in z or "conditioning" not in z for z in model["zones"]) or any("construction" not in s for s in model["surfaces"] if s["kind"]!="opening"):
                    raise ValueError("Explicit programs, conditioning and constructions required for external cases.")
                if any(s["boundary"]=="ground" for s in model["surfaces"]) and model.get("options",{}).get("groundTemperature") is None:
                    raise ValueError("External records require explicit groundTemperature for ground boundaries.")
            for variant in variants:
                method,opts=({**VARIANTS,**OPTIONAL_VARIANTS})[variant]
                opts=dict(opts)
                if variant=="mixed_lumped":
                    mapping=c.get("mixed_zone_methods")
                    if not isinstance(mapping,dict) or not mapping or set(mapping.values())!={"5R1C","7R2C"}:
                        raise ValueError("mixed_lumped requires case-specific mixed_zone_methods with both lumped methods.")
                    opts["zoneMethods"]=mapping
                if progress:progress("  "+variant)
                start=time.perf_counter()
                if c["input_kind"]=="osm":g=T.ByEnergyModel(model,method=method,hvacPolicy="strict",glazingModel=glazing,**common,**opts)
                else:g=T.ByZones(model["zones"],model["surfaces"],method=method,**common,**{**model.get("options",{}),**opts})
                build_seconds=time.perf_counter()-start
                start=time.perf_counter()
                r=T.Run(g,weather=w,warmupDays=warm,timestep=step,includeDiagnostics=True)
                run_seconds=time.perf_counter()-start
                tags={"case_id":c["id"],"variant":variant,"method":g["method"],"edition":c["edition"],"glazing_model":g["config"].get("glazing_model","legacy")}
                performance.append({**tags,**_graph_stats(g),"build_seconds":build_seconds,"run_seconds":run_seconds,
                    "simulated_steps":r["diagnostics"]["simulated_steps"]})
                measured=annual_metrics(r)
                metrics.extend({**tags,"metric":k,"unit":METRICS[k],"value":v} for k,v in measured.items())
                if refs is not None:comparison.extend({**tags,**row} for row in compare_reference(measured,refs,c["id"],c["edition"]))
                if ref is not None:
                    report=V.compare_diagnostic(r,ref,g,comparison_case,variant,case_manifest)
                    for key in diagnostics:
                        diagnostics[key].extend({**tags,**row} for row in report[key])
                    for row in report["annual"]:
                        reference=row.get("reference_kwh")
                        error_pct=100*(row["model_kwh"]-reference)/reference if reference is not None and reference>1e-9 else None
                        annual.append({**tags,**row,"annual_error_pct":error_pct})
                T.ExportToJSON(g,folder/(variant+"_graph.json"),overwrite=True)
                if spec.get("save_hourly",False):T.ExportResultsToJSON(r,folder/(variant+"_results.json"),overwrite=True)
                update()
            state["status"]="completed"
        except Exception as exc:
            state.update(status="failed",error=str(exc));update()
            if progress:progress("  FAILED: "+str(exc))
            # Continue so an incompatible case does not suppress other evidence.
        update()
    counts={k:sum(r["status"]==k for r in comparison) for k in
            ("PASS","FAIL","UNAVAILABLE","WITHIN_EXAMPLE_RANGE","OUTSIDE_EXAMPLE_RANGE")}
    acceptance_rows=[r for r in comparison if r["range_type"]=="acceptance"]
    accepted=all(r["status"]=="PASS" for r in acceptance_rows) if acceptance_rows else None
    completed=all(s["status"]=="completed" for s in status)
    _json(root/"suite_status.json",{"completed":completed,"reference_status_counts":counts,
                                   "all_available_acceptance_passed":accepted,
                                   "scope":"Completion describes execution; acceptance results describe only supplied reference rows."})
    archive=root/"TPY_V05_Validation_Report.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.glob("*.csv"))+sorted(root.glob("*.json")):z.write(p,p.relative_to(root))
        for c in cases:
            for p in sorted((root/c["id"]).glob("*_graph.json")):z.write(p,p.relative_to(root))
            for p in sorted((root/c["id"]).rglob("TPY_Diagnostic_Report.zip")):z.write(p,p.relative_to(root))
    return {"output_folder":str(root),"report_zip":str(archive),"cases":status,"annual_metrics":metrics,
            "reference_comparison":comparison,"energyplus_comparison":annual,"performance":performance,
            "completed":completed,"reference_status_counts":counts,"all_available_acceptance_passed":accepted}


def run_solar_ablation(manifestPath, outputFolder, osBinaryPath=None, progress=print,
                       variants=("element_legacy","element_adaptive")):
    """Optional paired OSM experiment: all shortwave inputs on versus zero.

    Both solvers receive the same modified EPW; thermostat/occupancy,
    infiltration, outdoor air, temperature and horizontal infrared are
    preserved. This measures the effect of *all* shortwave solar (opaque
    and glazed), including load interactions. It does not isolate glazing.
    The original notebook, manifest and weather files are never modified.
    """
    from topologicpy import ThermalValidation as V
    import copy
    import zipfile
    mf=Path(manifestPath).resolve()
    spec=json.loads(mf.read_text(encoding="utf-8"))
    if spec.get("schema_version")!=1:raise ValueError("Unsupported benchmark manifest version.")
    if not spec.get("cases") or any(c.get("input_kind")!="osm" for c in spec["cases"]):
        raise ValueError("Solar ablation requires OSM cases only.")
    names=[c["id"] for c in spec["cases"]]
    if len(set(names))!=len(names) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",n) for n in names):
        raise ValueError("Unique filesystem-safe case identifiers required.")
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(VARIANTS)|set(OPTIONAL_VARIANTS):
        raise ValueError("Unknown or duplicate variant.")
    parent=Path(outputFolder).resolve();parent.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="TPY_SolarAblation_V05_",dir=parent))
    on=copy.deepcopy(spec);on["variants"]=list(variants)
    weather_audit=[]
    for c in on["cases"]:
        for key in ("model","weather"):
            c[key]=str((mf.parent/c[key]).resolve())
        c.pop("reference_csv",None)  # reference CSV applies only to original weather
    off=copy.deepcopy(on)
    for c1,c2 in zip(on["cases"],off["cases"]):
        key="weather"
        src=Path(c1[key]);dest=root/"weather"/(c1["id"]+"_no_shortwave.epw")
        V.case_weather(src,dest,"internal_gains")
        c2[key]=str(dest)
        weather_audit.append({"case_id":c1["id"],"weather_on_sha256":_sha(src),"weather_off_sha256":_sha(dest)})
    results={}
    for label,manifest in (("solar_on",on),("solar_off",off)):
        path=root/(label+".json");_json(path,manifest)
        if progress:progress(label)
        results[label]=run_suite(path,root/label,osBinaryPath=osBinaryPath,progress=progress)
    def loads(result):
        return {(r["case_id"],r["variant"],r["metric"]):r for r in result["energyplus_comparison"] if r["basis"]=="supply"}
    a=loads(results["solar_on"]);b=loads(results["solar_off"]);delta=[]
    for key in sorted(a.keys() & b.keys()):
        x,y=a[key],b[key]
        native=x["model_kwh"]-y["model_kwh"];ref=x["reference_kwh"]-y["reference_kwh"]
        delta.append(dict(case_id=key[0],variant=key[1],metric=key[2],model_on_kwh=x["model_kwh"],
                          model_off_kwh=y["model_kwh"],reference_on_kwh=x["reference_kwh"],
                          reference_off_kwh=y["reference_kwh"],model_delta_kwh=native,
                          reference_delta_kwh=ref,delta_error_kwh=native-ref))
    _csv(root/"solar_ablation.csv",delta)
    complete=all(r["completed"] for r in results.values()) and len(delta)==len(on["cases"])*len(variants)*2
    _json(root/"solar_ablation_status.json",{"completed":complete,"source_manifest_sha256":_sha(mf),
          "weather_audit":weather_audit,"scope":"Difference in annual sensible supply loads, all shortwave on minus off."})
    archive=root/"TPY_V05_SolarAblation_Report.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.glob("*.csv"))+sorted(root.glob("*.json")):z.write(p,p.name)
        for label,r in results.items():z.write(r["report_zip"],label+"/TPY_V05_Validation_Report.zip")
    return {"output_folder":str(root),"report_zip":str(archive),"completed":complete,"delta":delta}
