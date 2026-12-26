# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph-based, sensible-load reduced-order building thermal simulation.

A JSON-serializable thermal multigraph is the authoritative simulation model.
No OpenStudio, Honeybee or geometry kernel is needed by the numerical solver.
All quantities are SI; temperatures are Celsius, time intervals seconds.
See the accompanying README for formulation, scope and validation limits.
"""
from __future__ import annotations
from functools import lru_cache
import bisect
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import warnings
from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

_SCHEMA = "TPY_ThermalModel"
_VERSION = 1
_AIR = 1200.0  # volumetric sensible heat capacity, J/(m³ K)
_MASS_CLASSES = {"VeryLight": (2.5, 80000.), "Light": (2.5, 110000.),
                 "Medium": (2.5, 165000.), "Heavy": (3., 260000.),
                 "VeryHeavy": (3.5, 370000.)}
_METHODS = {"5R1C", "7R2C", "ElementRC", "Graph"}
_ROLE_FILM = {"wall": .13, "roof": .10, "floor": .17, "door": .13,
              "window": .13, "skylight": .10, "glass_door": .13, "operable_window": .13,
              "overhead_door": .13}
_EXCLUDE = {"Void", "Shaft", "Plenum", "Lift", "Attic"}


# ---- Portable resources, OpenStudio extraction and program catalogues ----
PROGRAM_FILE = "TPY_HoneybeePrograms-3.11.0.json"
CONSTRUCTION_FILE = "TPY_ThermalConstructions-3.11.0.json"
ASSETS = Path(__file__).resolve().parent / "assets" / "EnergyModel"


def osm_seed_sha256(path):
    """Return the SHA-256 of an OSM seed with CRLF normalised to LF.

    OSM files are text. Git and Windows editors can change the line ending
    convention without changing the underlying model. The portable resource
    catalogues use LF-canonical bytes; all other byte changes are significant.
    """
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_resources(archetype="MixedUse", assets=None):
    """Read and verify the paired portable resource catalogues."""
    folder = Path(assets) if assets is not None else ASSETS
    programs = json.loads((folder / PROGRAM_FILE).read_text(encoding="utf-8"))
    constructions = json.loads((folder / CONSTRUCTION_FILE).read_text(encoding="utf-8"))
    if programs.get("schema_version") != 1 or constructions.get("schema_version") != 1:
        raise ValueError("Unsupported TPY thermal resource schema.")
    if archetype not in programs["archetypes"] or archetype not in constructions["archetypes"]:
        raise ValueError("Unknown thermal archetype: " + str(archetype))
    p, c = programs["archetypes"][archetype], constructions["archetypes"][archetype]
    if p["source_sha256"] != c["source_sha256"]:
        raise ValueError("Construction and program catalogues refer to different OSM seeds.")
    seed = folder / p["template"]
    if seed.is_file() and osm_seed_sha256(seed) != p["source_sha256"]:
        raise ValueError("OSM seed has changed; regenerate both portable catalogues.")
    return programs, constructions


def optional(value, default=None):
    """Extract an OpenStudio optional value or return an explicit default."""
    if hasattr(value, "is_initialized"):
        return value.get() if value.is_initialized() else default
    return value


def construction_record(construction):
    """Extract ordered physical layers and nominal glazing properties from SDK."""
    if construction.to_ConstructionAirBoundary().is_initialized():
        return {"name": construction.nameString(), "kind": "air_boundary", "layers": []}
    c = optional(construction.to_Construction())
    if c is None:
        raise ValueError("Unsupported construction: " + construction.nameString())
    result = {"name": c.nameString(), "kind": "opaque", "layers": []}
    for material in c.layers():
        standard = optional(material.to_StandardOpaqueMaterial())
        massless = optional(material.to_MasslessOpaqueMaterial())
        gap = optional(material.to_AirGap())
        simple = optional(material.to_SimpleGlazing())
        glazing = optional(material.to_StandardGlazing())
        layer = {"name": material.nameString()}
        if standard is not None:
            t, k, rho, cp = (standard.thickness(), standard.conductivity(),
                             standard.density(), standard.specificHeat())
            layer.update(kind="solid", thickness_m=t, conductivity_w_mk=k,
                         density_kg_m3=rho, specific_heat_j_kgk=cp, resistance_m2k_w=t/k,
                         capacity_j_m2k=t*rho*cp, solar_absorptance=standard.solarAbsorptance(),
                         emissivity=standard.thermalAbsorptance())
        elif massless is not None:
            layer.update(kind="massless", resistance_m2k_w=massless.thermalResistance(),
                         capacity_j_m2k=0.0, solar_absorptance=optional(massless.solarAbsorptance(), .6),
                         emissivity=optional(massless.thermalAbsorptance(), .9))
        elif gap is not None:
            layer.update(kind="air_gap", resistance_m2k_w=gap.thermalResistance(), capacity_j_m2k=0.)
        elif simple is not None:
            result.update(kind="glazing", u_w_m2k=simple.uFactor(),
                          shgc=simple.solarHeatGainCoefficient(), optical_basis="whole-unit simple glazing")
            layer.update(kind="simple_glazing", capacity_j_m2k=0.0)
        elif glazing is not None:
            # The audited Office standard glazing is interior single glass.
            # SHGC is not inferred from direct solar transmittance.
            result.update(kind="glazing", solar_transmittance=optional(glazing.solarTransmittanceatNormalIncidence()),
                          optical_basis="direct normal transmittance; no SHGC inferred")
            layer.update(kind="standard_glazing",
                         resistance_m2k_w=glazing.thickness()/glazing.conductivity(), capacity_j_m2k=0.0)
        else:
            raise ValueError("Unsupported material: "+material.nameString())
        result["layers"].append(layer)
    if result["kind"] == "opaque" or "u_w_m2k" not in result:
        result["resistance_m2k_w"] = sum(x["resistance_m2k_w"] for x in result["layers"])
    result["capacity_j_m2k"] = sum(x.get("capacity_j_m2k", 0.) for x in result["layers"])
    if result["kind"] == "opaque":
        if result["resistance_m2k_w"] <= 0:
            raise ValueError("Invalid construction resistance: "+result["name"])
        result["solar_absorptance"] = result["layers"][0].get("solar_absorptance", .6)
        result["emissivity"] = result["layers"][0].get("emissivity", .9)
    return result


def ground_temperatures(model):
    gt = optional(model.getOptionalSiteGroundTemperatureBuildingSurface())
    if gt is None:
        return None
    return [float(getattr(gt, name+"GroundTemperature")()) for name in
            ("january","february","march","april","may","june","july","august",
             "september","october","november","december")]


def construction_set_record(model):
    """Extract the building default construction set with explicit roles."""
    cs = optional(model.getBuilding().defaultConstructionSet())
    if cs is None:
        raise ValueError("Model has no building default construction set.")
    roles, records = {}, {}
    for boundary, method in [("outdoors","defaultExteriorSurfaceConstructions"),
                             ("interior","defaultInteriorSurfaceConstructions"),
                             ("ground","defaultGroundContactSurfaceConstructions")]:
        group = optional(getattr(cs, method)())
        if group is None:
            raise ValueError("Missing construction set group: "+boundary)
        for role, method in [("wall","wallConstruction"),("floor","floorConstruction"),
                             ("roof","roofCeilingConstruction")]:
            con = optional(getattr(group, method)())
            if con is not None:
                rec = construction_record(con)
                records[rec["name"]] = rec
                roles[boundary+"_"+role] = rec["name"]
    for boundary, method in [("outdoors","defaultExteriorSubSurfaceConstructions"),
                             ("interior","defaultInteriorSubSurfaceConstructions")]:
        group = optional(getattr(cs, method)())
        if group is None:
            raise ValueError("Missing subsurface construction set: "+boundary)
        for role, method in [("window","fixedWindowConstruction"),("operable_window","operableWindowConstruction"),
                             ("door","doorConstruction"),("glass_door","glassDoorConstruction"),
                             ("overhead_door","overheadDoorConstruction"),("skylight","skylightConstruction")]:
            con = optional(getattr(group, method)())
            if con is not None:
                rec = construction_record(con)
                records[rec["name"]] = rec
                roles[boundary+"_"+role] = rec["name"]
    return {"construction_set": cs.nameString(), "roles": roles,
            "constructions": records, "ground_temperature_c": ground_temperatures(model)}


def build_construction_catalogue(assets, output):
    """Generate catalogue from the nine audited OpenStudio seed templates."""
    import openstudio as o
    assets, output = Path(assets), Path(output)
    cat = {"schema_version": 1, "source_sdk": o.openStudioVersion(), "archetypes": {}}
    for path in sorted(assets.glob("OSMTemplate-*-3.11.0.osm")):
        model = optional(o.osversion.VersionTranslator().loadModel(o.path(str(path))))
        if model is None:
            raise ValueError("Could not load "+str(path))
        archetype = path.stem[len("OSMTemplate-"):-len("-3.11.0")]
        cat["archetypes"][archetype] = {"template": path.name,
            "source_sha256": osm_seed_sha256(path), **construction_set_record(model)}
    if not cat["archetypes"]:
        raise ValueError("No matching OSM seeds found.")
    output.write_text(json.dumps(cat, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return cat


def schedule_record(schedule, schedules, kind="fractional"):
    """Serialize constant or annual weekday/weekend schedules without SDK handles."""
    def day(s):
        if hasattr(s, "interpolatetoTimestep") and s.interpolatetoTimestep() != "No":
            raise ValueError("Interpolated schedule unsupported: "+s.nameString())
        ts=[round(t.totalMinutes()) for t in s.times()]
        vs=list(s.values())
        if not ts or ts[-1]!=1440 or len(ts)!=len(vs):
            raise ValueError("Schedule must cover a full day: "+s.nameString())
        return [[0]+ts[:-1],vs]
    c=optional(schedule.to_ScheduleConstant())
    if c is not None:
        d=[[0],[c.value()]]
        record=dict(kind=kind,default=d,rules=[],holiday=d,summer=d,winter=d)
    else:
        r=optional(schedule.to_ScheduleRuleset())
        if r is None:raise ValueError("Unsupported schedule: "+schedule.nameString())
        rules=[]
        for rule in r.scheduleRules():
            for method,target in (("startDate",(1,1)),("endDate",(12,31))):
                date=optional(getattr(rule,method)())
                if date is not None and (date.monthOfYear().value(),date.dayOfMonth())!=target:
                    raise ValueError("Seasonal schedule rule unsupported: "+r.nameString())
            rules.append(dict(days=[getattr(rule,"apply"+x)() for x in
                         ("Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday")],
                         day=day(rule.daySchedule())))
        record=dict(kind=kind, default=day(r.defaultDaySchedule()),rules=rules,
                    holiday=day(r.holidaySchedule()),summer=day(r.summerDesignDaySchedule()),
                    winter=day(r.winterDesignDaySchedule()))
    key="TPY_Schedule_"+hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()[:16]
    schedules[key]=record
    return key


def space_program(space,schedules,include_ventilation=True):
    """Resolve actual Space/SpaceType loads for the supported audited seed schema."""
    st=optional(space.spaceType())
    out={"source_type":st.nameString() if st is not None else space.nameString()}
    def objects(attr):
        values=list(getattr(space,attr)()) if hasattr(space,attr) else []
        if st is not None and hasattr(st,attr):values+=list(getattr(st,attr)())
        values=list({str(x.handle()):x for x in values}.values())
        if len(values)>1:raise ValueError("Multiple "+attr+" objects in "+space.nameString())
        if values and hasattr(values[0],"multiplier") and values[0].multiplier()!=1:
            raise ValueError("Load multiplier unsupported in "+space.nameString())
        return values
    def ref(opt,kind="fractional"):
        s=optional(opt)
        if s is None:raise ValueError("Missing load schedule in "+space.nameString())
        return schedule_record(s,schedules,kind)
    for attr in ("gasEquipment","otherEquipment","hotWaterEquipment","steamEquipment",
                 "spaceInfiltrationEffectiveLeakageAreas","spaceInfiltrationFlowCoefficients",
                 "internalMass","luminaire"):
        if objects(attr):raise ValueError("Unsupported load type "+attr+" in "+space.nameString())
    a=space.floorArea()
    if a<=0:raise ValueError("Nonpositive space floor area.")
    def density(d,method):
        v=optional(getattr(d,method)())
        if v is None:raise ValueError("Only area-based loads supported in "+space.nameString()+": "+method)
        return float(v)
    for x in objects("people"):
        d=x.peopleDefinition();s=optional(d.sensibleHeatFraction())
        out["people"]=dict(density=density(d,"peopleperSpaceFloorArea"),radiant=d.fractionRadiant(),
            latent=1-s if s is not None else None,occupancy=ref(x.numberofPeopleSchedule()),
            activity=ref(x.activityLevelSchedule(),"activity_level"))
    for x in objects("lights"):
        d=x.lightsDefinition()
        out["lighting"]=dict(watts=density(d,"wattsperSpaceFloorArea"),radiant=d.fractionRadiant(),
            visible=d.fractionVisible(),return_air=d.returnAirFraction(),schedule=ref(x.schedule()))
    for x in objects("electricEquipment"):
        d=x.electricEquipmentDefinition()
        out["equipment"]=dict(watts=density(d,"wattsperSpaceFloorArea"),radiant=d.fractionRadiant(),
            latent=d.fractionLatent(),lost=d.fractionLost(),schedule=ref(x.schedule()))
    for x in objects("spaceInfiltrationDesignFlowRates"):
        out["infiltration"]=dict(flow=density(x,"flowperExteriorSurfaceArea"),schedule=ref(x.schedule()),
            coefficients=[x.constantTermCoefficient(),x.temperatureTermCoefficient(),
                          x.velocityTermCoefficient(),x.velocitySquaredTermCoefficient()])
    x=optional(space.designSpecificationOutdoorAir()) if include_ventilation else None
    if include_ventilation and x is None and st is not None:x=optional(st.designSpecificationOutdoorAir())
    if x is not None:
        out["ventilation"]=dict(method=x.outdoorAirMethod(),per_person=x.outdoorAirFlowperPerson(),
            per_area=x.outdoorAirFlowperFloorArea(),per_zone=x.outdoorAirFlowRate(),
            ach=x.outdoorAirFlowAirChangesperHour(),schedule=ref(x.outdoorAirFlowRateFractionSchedule())
            if optional(x.outdoorAirFlowRateFractionSchedule()) is not None else None)
    return out


# ---- Glazing optics ----
# EnergyPlus SimpleGlazingSystem normal correlations and coated-glass angular
# approximation. The latter approximates the 28-bin angular algorithm.
# https://bigladdersoftware.com/epx/docs/25-2/engineering-reference/window-calculation-module.html
SOURCE="EnergyPlus 25.2 Engineering Reference, Window Calculation Module; simplified normal correlations and coated-glass angular surrogate"

def _val(x,name,lo,hi):
    if isinstance(x,bool):raise ValueError(name)
    x=float(x)
    if not math.isfinite(x) or not lo<=x<=hi:raise ValueError("Invalid "+name)
    return x

def normal_properties(record):
    """Return dimensionless normal T, R, A, inward fraction; ensure T+R+A=1.

    U is whole-window U (W/m²K); SHGC includes inward absorbed solar.
    Explicit normal optical properties can override correlation estimates.
    With incomplete optical data use the equivalent simple-glazing inference.
    """
    g=_val(record["shgc"],"SHGC",0,1)
    if "u_w_m2k" not in record:raise ValueError("Angular glazing requires explicit whole-window u_w_m2k.")
    u=_val(record["u_w_m2k"],"glazing U",1e-6,100.)
    w=min(1.,max(0.,(u-3.4)/1.1))
    low=.41040*g if g<=.15 else .085775*g*g+.963954*g-.084958
    high=.939998*g*g+.20332*g if g<.7206 else 1.30415*g-.30515
    estimated=(1-w)*low+w*high
    t=_val(record["solar_transmittance"],"solar transmittance",0,g) if record.get("solar_transmittance") is not None else min(g,max(0.,estimated))
    d=g-t
    # Equivalent summer films estimated using the published normal correlations.
    ufilm=min(6.99,max(.2,u))
    rw_i=1/(.359073*math.log(ufilm)+6.949915) if ufilm<5.85 else 1/(1.788041*ufilm-2.886625)
    rw_o=1/(.025342*ufilm+29.163853)
    core=max(0.,1/ufilm-rw_i-rw_o)
    ri_low=1/(199.8208128*d**3-90.639733*d*d+19.737055*d+6.766575)
    ri_high=1/(29.436546*d**3-21.943415*d*d+9.945872*d+7.426151)
    ro_low=1/(5.763355*d+20.541528);ro_high=1/(2.225824*d+20.57708)
    ri=(1-w)*ri_low+w*ri_high;ro=(1-w)*ro_low+w*ro_high
    f=(ro+.5*core)/(ro+core+ri)
    constrained=False
    if record.get("solar_reflectance") is not None:
        r=_val(record["solar_reflectance"],"solar reflectance",0,1-t)
        a=1-t-r
        if d>a+1e-9:raise ValueError("Normal SHGC exceeds transmitted plus absorbed solar.")
        f=d/a if a>1e-12 else 0.
    else:
        # Rare extreme/simple indices may require a bound for a passive optical budget.
        fmin=d/(1-t) if t<1 else 0.
        if record.get("inward_fraction") is not None:
            f=_val(record["inward_fraction"],"inward fraction",0,1)
            if f+1e-12<fmin:raise ValueError("Explicit inward fraction conflicts with SHGC.")
            if f==0. and d>0.:raise ValueError("Positive absorbed gain requires positive inward fraction.")
        elif f<fmin: f=fmin;constrained=True
        a=d/f if f>0 else 0.
        r=max(0.,1-t-a);a=1-t-r
    if record.get("inward_fraction") is not None:
        explicit=_val(record["inward_fraction"],"inward fraction",0,1)
        if abs(t+a*explicit-g)>1e-8:raise ValueError("Explicit inward fraction conflicts with SHGC.")
        f=explicit
    return {"normal_transmittance":t,"normal_reflectance":r,"normal_absorptance":a,
            "inward_fraction":f,"shgc":g,"u_w_m2k":u,
            "curve":"clear" if t>.645 else "bronze",
            "source":SOURCE,"explicit_transmittance":record.get("solar_transmittance") is not None,
            "explicit_reflectance":record.get("solar_reflectance") is not None,
            "passivity_bound_applied":constrained,"film_u_clamped":u!=ufilm}

# Coated-glass normalized angular regressions, listed in order of increasing cos(theta).
# Reflectance-fit coefficients represent normalized T+R; subtract normalized T.
_T=np.array([[-.002,2.813,-2.341,-.05725,.599],[-.0015,3.355,-3.840,1.460,.0288]])
_R=np.array([[.997,-1.868,6.513,-7.862,3.225],[.999,-.563,2.043,-2.532,1.054]])

def angular_properties(cosine, t0, r0, clear):
    """Vectorised incident-angle fractions (T, R, A), exactly bounded.

    Normalize published fit endpoints so that normal values are retained
    exactly and grazing incidence has zero transmission/absorption.
    """
    x=np.clip(np.asarray(cosine,dtype=float),0.,1.)
    k=np.asarray(clear,dtype=int)
    tcoef=_T[k];rcoef=_R[k]
    def poly(a):
        return ((((a[...,4]*x+a[...,3])*x+a[...,2])*x+a[...,1])*x+a[...,0])
    tr=poly(tcoef);rr=poly(rcoef)-tr
    tmin=tcoef[...,0];tmax=tcoef.sum(axis=-1)
    rmin=rcoef[...,0]-tmin;rmax=rcoef.sum(axis=-1)-tmax
    t=np.asarray(t0)*np.clip((tr-tmin)/(tmax-tmin),0.,1.)
    rf=np.clip((rr-rmax)/(rmin-rmax),0.,1.)
    r=np.asarray(r0)+(1-np.asarray(r0))*rf
    t=np.minimum(t,1-r)
    return t,r,np.maximum(0.,1-t-r)

@lru_cache(maxsize=512)
def diffuse_properties(tilt_cos,t0,r0,clear):
    """Isotropic sky and reflected-ground optical coefficients, separately.

    Integrate over the outward hemisphere with projected-solid-angle weight
    2*mu dmu. The fraction of azimuth above the horizon is analytic.
    Normalize each sector separately and apply geometric view factors in
    the caller. Gauss-Legendre quadrature is precomputed once per surface.
    """
    z=max(-1.,min(1.,float(tilt_cos)))
    x,w=np.polynomial.legendre.leggauss(48);mu=(x+1)/2;weight=w*mu
    h=math.sqrt(max(0.,1-z*z))*np.sqrt(1-mu**2)
    if abs(z)==1:p=np.full_like(mu,1. if z>0 else 0.)
    else:p=np.arccos(np.clip(-mu*z/np.maximum(h,1e-15),-1,1))/math.pi
    t,r,a=angular_properties(mu,t0,r0,clear)
    def average(f):
        ww=f*weight;total=ww.sum()
        if total<=1e-12:return (0.,1.,0.)
        return tuple(float(ww@v/total) for v in (t,r,a))
    return average(p),average(1-p)


# ---- Native thermal model ----
def _num(x, label, minimum=None, maximum=None):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(label + " must be numeric.")
    try: v = float(x)
    except (TypeError, ValueError) as exc: raise ValueError(label+" must be numeric.") from exc
    if not math.isfinite(v) or (minimum is not None and v < minimum) or (maximum is not None and v > maximum):
        raise ValueError(label+" out of range: "+str(x))
    return v


def _jsonable(value):
    if isinstance(value, dict): return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,np.ndarray)): return [_jsonable(v) for v in value]
    if isinstance(value,np.generic): return value.item()
    if value is None or isinstance(value,(str,int,float,bool)): return value
    if isinstance(value,(dt.datetime,dt.date)): return value.isoformat()
    return str(value)


def _hash(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()[:20]


def _polygon(points):
    p = np.asarray(points,dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p)<3 or not np.isfinite(p).all():
        raise ValueError("Invalid polygon vertices.")
    origin = p[0]
    cross = np.cross(p-origin,np.roll(p,-1,axis=0)-origin).sum(axis=0)
    norm = np.linalg.norm(cross)
    if norm <= 1e-12: raise ValueError("Degenerate polygon.")
    return float(norm*.5), (cross/norm).tolist()


def _polygon_key(points, tolerance):
    # Conformal faces have the same perimeter; remove collinear seam points.
    p = [np.asarray(v,dtype=float) for v in points]
    keep = True
    while keep and len(p)>3:
        keep=False
        for i in range(len(p)):
            a,b,c=p[i-1],p[i],p[(i+1)%len(p)]
            w=c-a
            if np.linalg.norm(w)>tolerance and np.linalg.norm(np.cross(b-a,w))/np.linalg.norm(w)<=tolerance and np.dot(b-a,c-b)>=0:
                p.pop(i);keep=True;break
    return tuple(sorted(tuple(int(round(float(c)/tolerance)) for c in v) for v in p))


def _films(record, role, boundary):
    """Nominal film resistances used by every formulation (m² K/W)."""
    ri = _ROLE_FILM.get(role,.13)
    re = ri if boundary=="interior" else .04
    if record.get("TPY_films") is not None:
        f=record["TPY_films"]
        hi=_num(f["inside_convective"],"inside convection",1e-9)+_num(f["inside_radiative"],"inside radiation",1e-9)
        he=hi if boundary=="interior" else _num(f["outside_convective"],"outside convection",1e-9)+_num(f["outside_radiative"],"outside radiation",0.)
        core=(1/_num(record["u_w_m2k"],"window U",1e-9)-1/hi-1/he if record["kind"]=="glazing" else record["resistance_m2k_w"])
        return 1/hi,_num(core,"positive core resistance excluding films",1e-10),1/he
    # Explicit opaque film overrides in R-value units; whole-unit glazing U
    # already includes its standard films and therefore retains that convention.
    if record.get("kind")=="opaque":
        ri=_num(record.get("interior_film_m2k_w",ri),"inside film resistance",1e-9)
        re=_num(record.get("interior_film_m2k_w",ri) if boundary=="interior" else record.get("exterior_film_m2k_w",re),"other-side film resistance",1e-9)
    if record.get("kind")=="glazing" and "u_w_m2k" in record:
        # Whole-unit U includes standard films. Keep a positive core resistance.
        total=1/_num(record["u_w_m2k"],"U-value",1e-9)
        if ri+re>=total:
            scale=.9*total/(ri+re);ri*=scale;re*=scale
        return ri,total-ri-re,re
    return ri,_num(record["resistance_m2k_w"],"construction resistance",1e-12),re


def _cap(record, effective=False):
    """Full layer capacity, or indicative daily accessible mass from two sides."""
    if not effective: return float(record.get("capacity_j_m2k",0.))
    # Bound participation using daily diffusion depth; this is a documented
    # engineering proxy, not the periodic admittance procedure of ISO 13786.
    layers=record.get("layers",[])
    weighted=0.
    for l in layers:
        c=float(l.get("capacity_j_m2k",0.))
        if l.get("kind")=="solid" and c:
            alpha=l["conductivity_w_mk"]/(l["density_kg_m3"]*l["specific_heat_j_kgk"])
            depth=math.sqrt(alpha*86400/math.pi)
            c*=min(1.,2*depth/l["thickness_m"])
        weighted+=c
    return weighted if layers else float(record.get("capacity_j_m2k",0.))


def _distribution(record):
    """Distribute construction capacity over five resistance-coordinate nodes."""
    layers=record.get("layers",[])
    total=sum(float(x.get("resistance_m2k_w",0.)) for x in layers)
    if total<=0 or not layers:
        return np.asarray([0.,0.,float(record.get("capacity_j_m2k",0.)),0.,0.])
    positions=np.array([0.,1/6,1/2,5/6,1.])
    capacities=np.zeros(5);r=0.
    for l in layers:
        lr=float(l.get("resistance_m2k_w",0.))
        pos=(r+.5*lr)/total;r+=lr
        j=min(3,max(0,int(np.searchsorted(positions,pos,side="right")-1)))
        f=(pos-positions[j])/(positions[j+1]-positions[j])
        cap=float(l.get("capacity_j_m2k",0.))
        capacities[j]+=cap*(1-f);capacities[j+1]+=cap*f
    return capacities


def _layer_network(record):
    """Layer-aligned resistance/capacitance chain, ordered outside to inside.

    Capacity sits at the center of each massive layer. Massless layers act as
    series resistors. Retain both physical surface nodes. A record without
    explicit layers uses a single centered equivalent capacity.
    """
    total=float(record["resistance_m2k_w"]); cap=float(record.get("capacity_j_m2k",0.))
    layers=record.get("layers",[])
    if not layers:return [0.,cap,0.],[total/2,total/2]
    caps=[0.]; rs=[]; pending=0.
    for layer in layers:
        r=_num(layer["resistance_m2k_w"],"layer resistance",1e-12)
        c=_num(layer.get("capacity_j_m2k",0.),"layer capacity",0.)
        if c>0:
            rs.append(pending+r/2);caps.append(c);pending=r/2
        else:pending+=r
    rs.append(pending);caps.append(0.)
    if not math.isclose(sum(rs),total,rel_tol=1e-6,abs_tol=1e-9) or not math.isclose(sum(caps),cap,rel_tol=1e-6,abs_tol=1e-5):
        raise ValueError("Construction layer totals disagree with aggregate R/C: "+str(record.get("name")))
    return caps,rs


def _adaptive_layer_network(record, time_scale_seconds=3600., max_segments=32):
    """Outside-to-inside conservative finite-volume chain.

    Each massive layer has n equal cells with R_cell*C_cell <= time_scale
    when uncapped. This is a spatial-resolution heuristic, not an error
    bound or explicit integration stability condition. Massless resistance
    remains in series. Aggregate-only records retain one equivalent cell.
    """
    target=_num(time_scale_seconds,"adaptive time scale seconds",1.)
    if isinstance(max_segments,bool) or not isinstance(max_segments,int) or not 1<=max_segments<=128:
        raise ValueError("adaptiveMaxSegments must be an integer in [1,128].")
    # Validate complete construction totals before subdivision.
    base_caps,base_rs=_layer_network(record)
    layers=record.get("layers",[])
    if not layers:
        return base_caps,base_rs,{"source":"aggregate_only","layers":[],
                                  "node_count":len(base_caps),"capped_layers":0}
    refined=[]; details=[]
    for i,layer in enumerate(layers):
        r=float(layer["resistance_m2k_w"]);c=float(layer.get("capacity_j_m2k",0.))
        requested=max(1,math.ceil(math.sqrt(r*c)/math.sqrt(target))) if c else 0
        n=min(requested,max_segments)
        details.append({"layer_index":i,"segments":n,"requested_segments":requested,
                        "capped":requested>n,"cell_diffusion_time_seconds":r*c/n**2 if n else 0.})
        if n:
            refined.extend({**layer,"resistance_m2k_w":r/n,"capacity_j_m2k":c/n} for _ in range(n))
        else:refined.append(layer)
    caps,rs=_layer_network({**record,"layers":refined})
    return caps,rs,{"source":"explicit_layers","layers":details,"node_count":len(caps),
                    "capped_layers":sum(d["capped"] for d in details)}


def _monthly_ground(values, timestamp, mode):
    """Monthly means or continuous interpolation between calendar mid-months."""
    if mode=="monthly":return values[timestamp.month-1]
    import calendar
    def midpoint(year, month):
        return dt.datetime(year,month,1)+dt.timedelta(days=calendar.monthrange(year,month)[1]/2)
    y,m=timestamp.year,timestamp.month
    center=midpoint(y,m)
    if timestamp>=center:
        y2,m2=(y+1,1) if m==12 else (y,m+1)
        a,b=center,midpoint(y2,m2);va,vb=values[m-1],values[m2-1]
    else:
        y2,m2=(y-1,12) if m==1 else (y,m-1)
        a,b=midpoint(y2,m2),center;va,vb=values[m2-1],values[m-1]
    return va+(vb-va)*(timestamp-a).total_seconds()/(b-a).total_seconds()


class _Builder:
    def __init__(self, method, zones, surfaces, schedules, config, report):
        self.model={"schema":_SCHEMA,"schema_version":_VERSION,"method":method,
                    "zones":zones,"surfaces":surfaces,"schedules":schedules,
                    "nodes":[],"edges":[],"config":config,"report":report}
        self.nodes={}; self.edges=set()
    def node(self, identifier, kind, capacity=0., zone=None, boundary=None, **meta):
        if identifier in self.nodes: raise ValueError("Duplicate node: "+identifier)
        rec={"id":identifier,"kind":kind,"capacity_j_k":float(capacity),"zone_id":zone,
             "initial_temperature_c":self.model["config"]["initial_temperature_c"],**meta}
        if zone is not None:
            z=next((x for x in self.model["zones"] if x["id"]==zone),None)
            if z and "centroid_m" in z:rec["centroid_m"]=z["centroid_m"]
        if boundary is not None: rec["boundary"]=boundary
        self.nodes[identifier]=rec;self.model["nodes"].append(rec)
        return identifier
    def edge(self, source, target, g, mechanism, surface=None, dynamic=None, directed=False):
        g=_num(g,"conductance",0.)
        if source==target: raise ValueError("Thermal self-loop.")
        identifier="edge:"+str(len(self.model["edges"]))
        rec={"id":identifier,"source":source,"target":target,"conductance_w_k":g,
             "resistance_k_w":1/g if g>0 else None,"mechanism":mechanism,"directed":bool(directed)}
        if surface is not None:
            rec.update(surface_id=surface["id"],area_m2=surface["area_m2"],
                       TPY_source=surface.get("TPY_source",{}),
                       TPY_construction=surface.get("construction",{}).get("name"))
        if dynamic is not None:rec["dynamic"]=dynamic
        self.model["edges"].append(rec);return identifier
    def outside(self, surface, solar=True):
        sid=surface["id"]; kind=surface["boundary"]
        if kind=="ground": key="boundary:ground";spec={"kind":"ground"}
        elif kind=="outdoors" and ((solar and surface["construction"]["kind"]=="opaque") or surface["construction"].get("TPY_sky_deficit_k",0.)):
            key="boundary:solair:"+sid;spec={"kind":"sol_air","surface_id":sid}
        else:key="boundary:outdoor";spec={"kind":"outdoor"}
        if key not in self.nodes:self.node(key,"boundary",boundary=spec)
        return key
    def air_path(self, z):
        if "boundary:outdoor" not in self.nodes:self.node("boundary:outdoor","boundary",boundary={"kind":"outdoor"})
        p=z.get("program",{}); v=p.get("ventilation",{}); i=p.get("infiltration",{})
        a=z["floor_area_m2"]; vol=z["volume_m3"]; ex=z["exposed_area_m2"]
        nom=[v.get("per_person",0.)*p.get("people",{}).get("density",0.)*a,v.get("per_area",0.)*a,
             v.get("per_zone",0.),v.get("ach",0.)*vol/3600]
        nom=max(nom) if v.get("method","Sum").lower()=="maximum" else sum(nom)
        self.edge("boundary:outdoor",z["air_node"],_AIR*(nom*(1-self.model["config"]["heat_recovery_efficiency"])+i.get("flow",0.)*ex),
                  "outdoor_air",dynamic={"kind":"outdoor_air","zone_id":z["id"]})
    def connect_interzone(self,s,a,b):
        if not self.model["config"]["coupled"]: return
        if s["kind"]=="opening":
            g=s["area_m2"]*self.model["config"]["void_exchange_w_m2k"]
            self.edge(a["air_node"],b["air_node"],g,"air_opening_exchange",s)
        elif s["construction"]["kind"]=="air_boundary":
            self.edge(a["air_node"],b["air_node"],s["area_m2"]*self.model["config"]["void_exchange_w_m2k"],"air_boundary_exchange",s)
        else:
            ri,r,re=_films(s["construction"],s["kind"],"interior")
            # Air-to-air U, retaining both nominal films; shared wall counted once.
            self.edge(a["air_node"],b["air_node"],s["area_m2"]/(ri+r+re),"interzone_conduction",s)


def _assemble(zones,surfaces,schedules,method,config,report):
    b=_Builder(method,zones,surfaces,schedules,config,report)
    incident=defaultdict(list)
    for s in surfaces:
        for zid in s["owners"]:incident[zid].append(s)
    by_id={z["id"]:z for z in zones}
    for z in zones:
        zid=z["id"]; a=z["floor_area_m2"]; vol=z["volume_m3"]
        z["air_node"]=b.node(zid+":air","air",_AIR*vol if method=="ElementRC" else 0.,zid,
                            TPY_source=z["TPY_source"],TPY_type=z["category"])
        ss=incident[zid]; ext=[s for s in ss if s["boundary"] in ("outdoors","ground")]
        opaque=[s for s in ext if s["construction"]["kind"]=="opaque" and s["kind"] not in ("door","overhead_door","opening")]
        light=[s for s in ext if s not in opaque and s["kind"]!="opening"]
        z["exposed_area_m2"]=sum(s["area_m2"] for s in ext if s["boundary"]=="outdoors")
        z["actual_surface_area_m2"]=sum(s["area_m2"] for s in ss)
        b.air_path(z)
        if method=="5R1C":
            factor,cm=_MASS_CLASSES[z.get("mass_class",config["mass_class"])]
            at=4.5*a if config["area_mode"]=="standard" else z["actual_surface_area_m2"]
            am=factor*a
            if at<=0 or am>at:raise ValueError("Effective mass area exceeds total surface area for "+zid)
            ca=cm*a; hms=9.1*am; his=3.45*at
            z["mass_area_m2"]=am;z["surface_area_m2"]=at
            z["surface_node"]=b.node(zid+":surface","surface",zone=zid)
            z["mass_node"]=b.node(zid+":mass","mass",ca,zid)
            b.edge(z["air_node"],z["surface_node"],his,"air_surface")
            b.edge(z["surface_node"],z["mass_node"],hms,"surface_mass")
            def ua(s):
                return s["area_m2"]/sum(_films(s["construction"],s["kind"],s["boundary"]))
            hop=sum(ua(s) for s in opaque); hw=sum(ua(s) for s in light)
            z["htr_opaque_w_k"]=hop;z["htr_light_w_k"]=hw
            if hop>=hms: raise ValueError("5R1C Htr,op >= Htr,ms; use another mass class or ElementRC: "+zid)
            if hop:
                hem=1/(1/hop-1/hms)
                for s in opaque:b.edge(z["mass_node"],b.outside(s,solar=config["opaque_solar"]),hem*ua(s)/hop,"opaque_transmission",s)
            for s in light:b.edge(z["surface_node"],b.outside(s,solar=False),ua(s),"light_transmission",s)
            f=am/at;loss=hw/(9.1*at)
            if f+loss>1+1e-9:raise ValueError("Invalid 5R1C gain split; use ElementRC: "+zid)
            z["gain_route"]={"scheme":"5R1C","mass_fraction":f,"surface_fraction":max(0.,1-f-loss),
                             "rejected_fraction":loss}
            z["radiant_nodes"]={z["surface_node"]:1.}
        elif method=="7R2C":
            ae=sum(s["area_m2"] for s in opaque); ai=sum(s["area_m2"] for s in ss if s not in ext and s["construction"]["kind"]=="opaque")+config["internal_mass_area_ratio"]*a
            # Separate exterior and interior lumped masses. Interior shared
            # construction capacity allocated once, half to each incident zone.
            ce=sum(s["area_m2"]*_cap(s["construction"],True) for s in opaque)
            ci=sum(.5*s["area_m2"]*_cap(s["construction"],True) for s in ss if s["boundary"]=="interior" and s["construction"]["kind"]=="opaque")+sum(s["area_m2"]*_cap(s["construction"],True) for s in ss if s["boundary"]=="adiabatic" and s["construction"]["kind"]=="opaque")+config["internal_mass_j_m2"]*a
            # A zone without external or internal partitions has no corresponding
            # storage branch; use only the physically present branch.
            radiants={}
            if ae>0:
                sw=b.node(zid+":surface_ext","surface_external",zone=zid)
                mw=b.node(zid+":mass_ext","mass_external",ce,zid)
                ha=3.45*ae
                b.edge(z["air_node"],sw,ha,"air_external_surface")
                h=[]; exterior_connections=[]
                # Effective resistance from external mass to interior surface,
                # and exterior to mass. Preserve positive series conductance.
                for s in opaque:
                    ri,r,re=_films(s["construction"],s["kind"],s["boundary"])
                    g=s["area_m2"]/(ri+r+re)
                    h.append(g);exterior_connections.append((s,g))
                hop=sum(h)
                # Steady radiative/convective parallel path through the internal surface.
                hr=5.*min(ae,ai);hi=3.45*ai
                ha_eff=ha+(hr*hi/(hr+hi) if hr+hi>0 else 0.)
                if hop>=ha_eff:raise ValueError("7R2C opaque conductance exceeds interior film; use ElementRC: "+zid)
                hg=1/(1/hop-1/ha_eff)
                b.edge(mw,sw,2*hg,"external_mass_surface")
                for s,g in exterior_connections:b.edge(mw,b.outside(s,solar=config["opaque_solar"]),2*hg*g/hop,"external_mass_boundary",s)
                radiants[sw]=ae
                z["htr_opaque_w_k"]=hop
            if ai>0:
                si=b.node(zid+":surface_int","surface_internal",zone=zid)
                mi=b.node(zid+":mass_int","mass_internal",ci,zid)
                b.edge(si,mi,9.1*ai,"internal_mass_surface")
                b.edge(z["air_node"],si,3.45*ai,"air_internal_surface")
                if ae>0:b.edge(sw,si,5.*min(ae,ai),"interior_radiative_exchange")
                radiants[si]=ai
            # Explicit lightweight paths bypass exterior thermal mass; they add
            # branches to the nominal 7R2C topology.
            for s in light:
                g=s["area_m2"]/sum(_films(s["construction"],s["kind"],s["boundary"]))
                b.edge(z["air_node"],b.outside(s,solar=False),g,"light_transmission",s)
            if not radiants:radiants[z["air_node"]]=1.
            z["radiant_nodes"]={n:v/sum(radiants.values()) for n,v in radiants.items()}
            z["gain_route"]={"scheme":"physical"}
        elif method=="ElementRC":
            z["radiant_node"]=b.node(zid+":radiant","radiant",zone=zid)
            z["radiant_nodes"]={z["radiant_node"]:1.}
            z["gain_route"]={"scheme":"physical"}
    if method!="ElementRC":
        for s in surfaces:
            if s["boundary"]=="interior" and config["coupled"]:b.connect_interzone(s,by_id[s["owners"][0]],by_id[s["owners"][1]])
            elif s["kind"]=="opening" and s["boundary"]=="outdoors":
                b.edge("boundary:outdoor",by_id[s["owners"][0]]["air_node"],s["area_m2"]*config["exterior_opening_exchange_w_m2k"],"exterior_opening_exchange",s)
    else:
        def roomfilm(z,s,node,r):
            if config.get("solar_model")=="surface" and s["construction"]["kind"]=="opaque":
                # Use the absorptance of the interior-exposed face of the layered
                # material (first layer for second owner, last for first owner).
                layers=s["construction"].get("layers",[])
                layer=layers[-1 if z["id"]==s["owners"][0] else 0] if layers else {}
                alpha=_num(layer.get("solar_absorptance",.6),"interior absorptance",0.,1.)
                z.setdefault("solar_nodes",{})[node]=s["area_m2"]*alpha
            g=s["area_m2"]/r; hc=min(g*.9,config.get("interior_convection_w_m2k",3.45)*s["area_m2"])
            films=s["construction"].get("TPY_films")
            if films:
                hc=g*films["inside_convective"]/(films["inside_convective"]+films["inside_radiative"])
            b.edge(z["air_node"],node,hc,"surface_convection",s)
            b.edge(z["radiant_node"],node,g-hc,"surface_radiation",s)
        for s in surfaces:
            if s["boundary"]=="adiabatic" and s["construction"]["kind"]=="air_boundary":continue
            z1=by_id[s["owners"][0]]; z2=by_id[s["owners"][1]] if len(s["owners"])==2 else None
            if s["kind"]=="opening" or s["construction"]["kind"]=="air_boundary":
                if z2 is not None:b.connect_interzone(s,z1,z2)
                else:b.edge("boundary:outdoor",z1["air_node"],s["area_m2"]*config["exterior_opening_exchange_w_m2k"],"exterior_opening_exchange",s)
                continue
            rec=s["construction"]; area=s["area_m2"];ri,r,re=_films(rec,s["kind"],s["boundary"])
            if rec["kind"]=="glazing":
                caps=[0.,0.];rs=[r]
            elif config.get("element_discretization")=="adaptive":
                caps,rs,detail=_adaptive_layer_network(rec,config["adaptive_time_scale_seconds"],config["adaptive_max_segments"])
                detail.update(surface_id=s["id"],assembly="half_partition" if z2 is not None and not config["coupled"] else "full_chain")
                if detail["assembly"]=="half_partition":detail["node_count"]=2
                report.setdefault("adaptive_discretization",[]).append(detail)
            elif config.get("element_discretization")=="layers":
                caps,rs=_layer_network(rec)
            else:
                caps=_distribution(rec).tolist();rs=[r/6,r/3,r/3,r/6]
            if z2 is not None and not config["coupled"]:
                # Insulated midplane; independent half-partitions retain half mass
                # in each zone instead of discarding internal thermal storage.
                for z,rr in ((z1,ri),(z2,re)):
                    cap=sum(caps)*area*.5
                    n=b.node(s["id"]+":"+z["id"]+":half","element_mass",cap,z["id"],TPY_source=s.get("TPY_source",{}))
                    roomfilm(z,s,n,rr+r*.5)
                continue
            ns=[]
            for j,cap in enumerate(caps):
                ns.append(b.node(s["id"]+":element:"+str(j),"element",float(cap)*area,
                                 z1["id"] if j==len(caps)-1 else z2["id"] if j==0 and z2 else None,
                                 TPY_source=s.get("TPY_source",{}),TPY_surface_id=s["id"],**({"centroid_m":s["centroid_m"]} if "centroid_m" in s else {})))
            for j,res in enumerate(rs):b.edge(ns[j],ns[j+1],area/res,"layer_conduction",s)
            roomfilm(z1,s,ns[-1],ri)
            if z2 is not None:roomfilm(z2,s,ns[0],re)
            elif s["boundary"]!="adiabatic":b.edge(ns[0],b.outside(s,solar=config["opaque_solar"]),area/re,"exterior_film",s)
        for z in zones:
            weights=z.get("solar_nodes",{})
            if weights and sum(weights.values())>0:
                z["solar_nodes"]={k:v/sum(weights.values()) for k,v in weights.items()}
            else:z["solar_nodes"]=dict(z["radiant_nodes"])
        # A completely open or adiabatic-only room has no radiation sink.
        attached={e["source"] for e in b.model["edges"]}|{e["target"] for e in b.model["edges"]}
        for z in zones:
            if z["radiant_node"] not in attached:b.edge(z["radiant_node"],z["air_node"],1.,"radiant_air_surrogate")
    return b.model


def _source(data):
    """Only selected, serializable source identities and semantic evidence."""
    return _jsonable({k:v for k,v in (data or {}).items() if v is not None and
        (str(k).startswith(("TPY_","TOPOLOGIC_","tpy_","bim2bem_","ifc_source_"))
         or k in ("kind","source_space_id","source_element_id","opening_id","host_boundary_id","exposure","physical_or_virtual","glazing_geometry","surface_role","source_element_ids"))})


def _resolve_program(z, programs, archetype, cfg, overrides, aliases, codes, mapping, conditioning_map, fallback):
    from topologicpy.SpaceClassification import classify, conditioning, get_key
    data=dict(z.get("dictionary",{}));data.update(z.get("TPY_source",{}))
    data.setdefault("TPY_name",z.get("name",z["id"]))
    data.setdefault("tpy_id",z["id"])
    if z.get("category"):data["TPY_type"]=z["category"]
    group=programs["archetypes"][archetype]
    names=group["space_types"]
    choices={**group["mapping"],**(mapping or {})}
    if any(v not in names for v in choices.values()):raise ValueError("Space type mapping refers to absent seed program.")
    dec=classify(data,aliases,codes,overrides,infer=cfg["auto_classify"])
    cat=dec["category"];raw=dec.get("raw_type");target=None
    if raw in names:
        target=raw
        reverse=[k for k,v in choices.items() if v==raw]
        if "|" in raw:
            exact=classify({"TPY_type":raw.split("|",1)[1].strip()},aliases,infer=False)["category"]
            if exact!="Unclassified":cat=exact
        elif len(reverse)==1:cat=reverse[0]
    elif cat in choices:target=choices[cat]
    if cat=="Outdoor":raise ValueError("Outdoor volumes must be removed from thermal simulation: "+z["id"])
    if z.get("conditioning") is not None:
        supplied={k:v for k,v in z["conditioning"].items() if v is not None} if isinstance(z["conditioning"],dict) else z["conditioning"]
    else:supplied=get_key(data,"TPY_conditioning")
    policy=conditioning(cat,cfg["heating_c"],cfg["cooling_c"],conditioning_map,supplied,cfg["auto_classify"])
    status="resolved";program=z.get("program")
    if program is not None:
        target=z.get("program_name","User supplied program")
        status="explicit"
    else:
        if target is None and policy["mode"]=="unconditioned" and cat!="Unclassified":
            target="TPY Unconditioned No Loads";program={};status="resolved"
        elif target is None:
            if dec["source"]=="user_override":raise ValueError("Unresolved explicit override: "+str(raw))
            target=fallback or group["default"]
            status="fallback"
        if program is None:
            if target not in names:raise ValueError("Unknown seed program: "+str(target))
            program=copy.deepcopy(programs["programs"][names[target]])
    z.update(category=cat,classification={**dec,"category":cat},program=program,
             program_name=target,assignment_status=status,conditioning=policy,
             TPY_source=_source(data))
    z.pop("dictionary",None)


def _normal_role(normal):
    nz=float(normal[2])
    return "floor" if nz<-.5 else "roof" if nz>.5 else "wall"


def _config(method, coupled, massClass, areaMode, autoClassify, heatingTemp, coolingTemp,
            initialTemperature, opaqueSolar, northAxis, albedo, sensiblePeopleFraction,
            voidExchange, exteriorOpeningExchange, internalMass, internalMassArea, groundTemperature):
    if massClass not in _MASS_CLASSES:raise ValueError("Unknown thermal mass class.")
    if areaMode not in ("standard","geometry"):raise ValueError("areaMode must be standard or geometry.")
    if not math.isfinite(float(northAxis)):raise ValueError("northAxis must be finite.")
    return dict(coupled=bool(coupled),mass_class=massClass,area_mode=areaMode,
                auto_classify=bool(autoClassify),heating_c=_num(heatingTemp,"heating setpoint"),
                cooling_c=_num(coolingTemp,"cooling setpoint"),initial_temperature_c=_num(initialTemperature,"initial temperature"),
                opaque_solar=bool(opaqueSolar),north_axis_degrees=float(northAxis),
                albedo=_num(albedo,"albedo",0.,1.),sensible_people_fraction=_num(sensiblePeopleFraction,"sensible people fraction",0.,1.),
                void_exchange_w_m2k=_num(voidExchange,"void exchange",0.),
                exterior_opening_exchange_w_m2k=None if exteriorOpeningExchange is None else _num(exteriorOpeningExchange,"open exterior exchange",0.),
                internal_mass_j_m2=_num(internalMass,"internal mass",0.),
                internal_mass_area_ratio=_num(internalMassArea,"internal mass area ratio",0.),
                ground_temperature_c=groundTemperature,
                heat_recovery_efficiency=0.,
                theta=.5 if method=="5R1C" else 1.)


class ThermalModel:
    """Static API for portable TopologicPy reduced-order thermal graphs."""

    @staticmethod
    def ByZones(zones, surfaces, template="MixedUse", method="7R2C", coupled=True,
                assetsPath=None, spaceTypeOverrides=None, spaceTypeMap=None,
                spaceTypeAliases=None, spaceClassificationMap=None, conditioningMap=None,
                autoClassify=True, unclassifiedPolicy="warn", defaultSpaceType=None,
                massClass="Medium", areaMode="standard", heatingTemp=20., coolingTemp=25.,
                initialTemperature=20., opaqueSolar=True, northAxis=0., albedo=.2,
                sensiblePeopleFraction=.6, voidExchange=3., exteriorOpeningExchange=None,
                internalMass=30000., internalMassArea=2., groundTemperature=None,
                constructionOverrides=None, schedules=None, zoneMethods=None, heatRecoveryEfficiency=0.,
                elementDiscretization="five_node", solarModel="legacy", groundInterpolation="monthly",
                interiorConvectionCoefficient=3.45, adaptiveTimeScale=3600., adaptiveMaxSegments=32, glazingModel="legacy"):
        """
        Builds a portable thermal network from SI zone and surface records.

        Parameters
        ----------
        zones : list of dict
            Zone records with id, floor_area_m2 and volume_m3. Optional program and conditioning
            entries override the seed defaults.
        surfaces : list of dict
            Surface records with id, owners, area_m2, kind, boundary and normal. Supply each shared
            face once, with both zone IDs in owners. Use outdoors, interior, adiabatic or ground
            for the boundary and an outward normal for the first owner.
        template : str, optional
            Archetype name in the thermal catalogues used to assign missing programs and
            constructions. Default is 'MixedUse'.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is '7R2C'.
        coupled : bool, optional
            Include heat transfer between adjacent zones. Default is True.
        assetsPath : str or pathlib.Path, optional
            Directory containing the program and construction catalogues. None selects the
            installed assets. Default is None.
        spaceTypeOverrides : dict, optional
            Explicit space classifications keyed by source identifiers. Default is None.
        spaceTypeMap : dict, optional
            Map space categories to named programs in the selected template. Default is None.
        spaceTypeAliases : dict, optional
            Additional space names used when classifying zones. Default is None.
        spaceClassificationMap : dict, optional
            Map source classification codes to space categories. Default is None.
        conditioningMap : dict, optional
            Map categories to conditioning modes or thermostat settings. Default is None.
        autoClassify : bool, optional
            Infer space classifications from the available metadata. Default is True.
        unclassifiedPolicy : str, optional
            Handle unresolved spaces with "warn", "error" or "fallback". Default is 'warn'.
        defaultSpaceType : str, optional
            Name of the fallback program. None uses the template default. Default is None.
        massClass : str, optional
            Effective mass class for the lumped model. Choose VeryLight, Light, Medium, Heavy or
            VeryHeavy. Default is 'Medium'.
        areaMode : str, optional
            Use "standard" for the conventional effective surface area or "geometry" for the
            recorded surface area. Default is 'standard'.
        heatingTemp : float, optional
            Default heating setpoint in degrees Celsius. Default is 20.0.
        coolingTemp : float, optional
            Default cooling setpoint in degrees Celsius. Default is 25.0.
        initialTemperature : float, optional
            Starting node temperature in degrees Celsius. Default is 20.0.
        opaqueSolar : bool, optional
            Include absorbed exterior solar radiation on opaque surfaces. Default is True.
        northAxis : float, optional
            Building north-axis rotation in degrees. Default is 0.0.
        albedo : float, optional
            Ground reflectance between zero and one. Default is 0.2.
        sensiblePeopleFraction : float, optional
            Sensible fraction of occupant heat gains between zero and one. Default is 0.6.
        voidExchange : float, optional
            Heat exchange per unit opening area between zones in W/(m² K). Default is 3.0.
        exteriorOpeningExchange : float, optional
            Heat exchange per unit area of an open exterior boundary in W/(m² K). Required for
            exterior voids. Default is None.
        internalMass : float, optional
            Additional 7R2C internal heat capacity per square metre of floor area in J/(m² K).
            Default is 30000.0.
        internalMassArea : float, optional
            Ratio of additional internal mass area to floor area for 7R2C. Default is 2.0.
        groundTemperature : float or sequence of float, optional
            Constant ground temperature or twelve monthly temperatures in degrees Celsius. None
            uses the catalogue. Default is None.
        constructionOverrides : dict, optional
            Map surface IDs to construction names or construction records. Default is None.
        schedules : dict, optional
            Custom schedule records keyed by schedule ID. Default is None.
        zoneMethods : dict, optional
            Map zone IDs to 5R1C or 7R2C for mixed lumped networks. ElementRC requires a single
            global discretisation. Default is None.
        heatRecoveryEfficiency : float, optional
            Fraction of sensible ventilation heat recovered, between zero and one. Default is 0.0.
        elementDiscretization : str, optional
            ElementRC conduction scheme. Choose "five_node", "layers" or the experimental
            "adaptive" scheme. Default is 'five_node'.
        solarModel : str, optional
            Use "legacy" for default gain routing or "surface" for ElementRC surface absorption.
            Default is 'legacy'.
        groundInterpolation : str, optional
            Use "monthly" for piecewise constant temperatures or "linear" between monthly
            midpoints. Default is 'monthly'.
        interiorConvectionCoefficient : float, optional
            ElementRC interior convective film coefficient in W/(m² K). Default is 3.45.
        adaptiveTimeScale : float, optional
            Target diffusion time in seconds for adaptive subdivision. Smaller values refine the
            mesh. Default is 3600.0.
        adaptiveMaxSegments : int, optional
            Maximum subdivisions per massive layer, from 1 to 128. Default is 32.
        glazingModel : str, optional
            Use "legacy" for constant solar gain coefficients or "angular" for angle-dependent
            optics. Default is 'legacy'.

        Returns
        -------
        dict
            Compiled network with embedded schedules, assignments, assumptions and construction
            data. Use ThermalModel.Graph to obtain a TGraph.
        """
        if method in ("ISO52016","ISO52016-1"):
            warnings.warn("ISO52016 selects the ElementRC approximation; it is not an ISO conformity implementation.",RuntimeWarning,stacklevel=2)
            method="ElementRC"
        if method not in _METHODS-{"Graph"}:raise ValueError("Unknown thermal model method.")
        if unclassifiedPolicy not in ("warn","error","fallback"):raise ValueError("Invalid unclassifiedPolicy.")
        pcat,ccat=load_resources(template,assetsPath)
        cgroup=ccat["archetypes"][template];group=pcat["archetypes"][template]
        ground=groundTemperature if groundTemperature is not None else cgroup["ground_temperature_c"]
        if ground is not None:
            if isinstance(ground,(list,tuple)):
                if len(ground)!=12:raise ValueError("Ground temperature must have 12 monthly values.")
                ground=[_num(x,"ground temperature") for x in ground]
            else:ground=[_num(ground,"ground temperature")]*12
        cfg=_config(method,coupled,massClass,areaMode,autoClassify,heatingTemp,coolingTemp,
                    initialTemperature,opaqueSolar,northAxis,albedo,sensiblePeopleFraction,
                    voidExchange,exteriorOpeningExchange,internalMass,internalMassArea,ground)
        if cfg["heating_c"]>=cfg["cooling_c"]:raise ValueError("Heating setpoint must be below cooling setpoint.")
        if elementDiscretization not in ("five_node","layers","adaptive") or solarModel not in ("legacy","surface") or groundInterpolation not in ("monthly","linear"):
            raise ValueError("Invalid discretization, solar or ground option.")
        if method!="ElementRC" and (elementDiscretization!="five_node" or solarModel!="legacy"):
            raise ValueError("Layer discretization and surface solar routing require ElementRC.")
        hc=_num(interiorConvectionCoefficient,"interior convection coefficient W/m²K",1e-9)
        if method!="ElementRC" and hc!=3.45:raise ValueError("Custom convection coefficient requires ElementRC.")
        cfg.update(element_discretization=elementDiscretization,solar_model=solarModel,ground_interpolation=groundInterpolation,
                   interior_convection_w_m2k=hc)
        if glazingModel not in ("legacy","angular"):raise ValueError("Invalid glazingModel.")
        if glazingModel=="angular":cfg["glazing_model"]="angular"
        if elementDiscretization=="adaptive":
            cfg["adaptive_time_scale_seconds"]=_num(adaptiveTimeScale,"adaptive time scale seconds",1.)
            if isinstance(adaptiveMaxSegments,bool) or not isinstance(adaptiveMaxSegments,int) or not 1<=adaptiveMaxSegments<=128:
                raise ValueError("adaptiveMaxSegments must be an integer in [1,128].")
            cfg["adaptive_max_segments"]=adaptiveMaxSegments
        cfg["heat_recovery_efficiency"]=_num(heatRecoveryEfficiency,"sensible heat recovery efficiency",0.,1.)
        cfg.update(template=template,source_osm_template=group["template"],source_osm_sha256=group["source_sha256"])
        zones=copy.deepcopy(_jsonable(zones));surfaces=copy.deepcopy(_jsonable(surfaces))
        if not zones:raise ValueError("No thermal zones.")
        seen=set()
        for z in zones:
            z["id"]=str(z["id"])
            if z["id"] in seen or z["id"].startswith("boundary:"):raise ValueError("Duplicate or reserved zone ID.")
            seen.add(z["id"]);z.setdefault("name",z["id"])
            z["floor_area_m2"]=_num(z["floor_area_m2"],"zone floor area",1e-9)
            z["volume_m3"]=_num(z["volume_m3"],"zone volume",1e-9)
            if z.get("mass_class",massClass) not in _MASS_CLASSES:raise ValueError("Unknown zone mass class.")
            for key in ("max_heating_w","max_cooling_w"):
                if z.get(key) is not None:z[key]=_num(z[key],key,0.)
            _resolve_program(z,pcat,template,cfg,spaceTypeOverrides,spaceTypeAliases,spaceClassificationMap,
                             spaceTypeMap,conditioningMap,defaultSpaceType)
            z["count_floor_area"]=z.get("count_floor_area",z["category"] not in _EXCLUDE)
        unresolved=[z["id"] for z in zones if z["assignment_status"]=="fallback"]
        if unresolved:
            msg="ThermalModel: unresolved seed programs for "+", ".join(unresolved[:20])
            if unclassifiedPolicy=="error":raise ValueError(msg)
            if unclassifiedPolicy=="warn":warnings.warn(msg,RuntimeWarning,stacklevel=2)
        roles=cgroup["roles"];cons=cgroup["constructions"];surface_ids=set();overrides=constructionOverrides or {}
        for s in surfaces:
            s["id"]=str(s["id"])
            if s["id"] in surface_ids:raise ValueError("Duplicate surface ID: "+s["id"])
            surface_ids.add(s["id"]);s["owners"]=[str(x) for x in s["owners"]]
            s["area_m2"]=_num(s["area_m2"],"surface area",1e-9)
            boundary=s["boundary"];kind=s["kind"]
            if boundary not in ("outdoors","ground","interior","adiabatic"):raise ValueError("Unsupported boundary: "+str(boundary))
            if len(s["owners"])!=(2 if boundary=="interior" else 1) or len(set(s["owners"]))!=len(s["owners"]) or not set(s["owners"])<=seen:
                raise ValueError("Invalid surface ownership: "+s["id"])
            if kind not in _ROLE_FILM and kind!="opening":raise ValueError("Unsupported surface kind: "+kind)
            normal=np.asarray(s.get("normal",[0.,0.,1.]),dtype=float)
            if normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-10:raise ValueError("Invalid surface normal.")
            s["normal"]=(normal/np.linalg.norm(normal)).tolist()
            s["shade_factor"]=_num(s.get("shade_factor",1.),"solar shade factor",0.,1.)
            if boundary=="ground" and ground is None:raise ValueError("Ground temperature required.")
            if boundary=="outdoors" and kind=="opening" and exteriorOpeningExchange is None:
                raise ValueError("Exterior open void requires explicit exteriorOpeningExchange W/m²K: "+s["id"])
            if kind=="opening":rec={"name":"TPY Air Opening","kind":"air_boundary","layers":[]}
            else:
                selected=overrides.get(s["id"],s.get("construction"))
                if selected is None:
                    key=("interior" if boundary=="adiabatic" else boundary)+"_"+kind
                    if key not in roles:raise ValueError("No construction for "+key)
                    selected=roles[key]
                rec=copy.deepcopy(cons[selected] if isinstance(selected,str) and selected in cons else selected)
                if not isinstance(rec,dict):raise ValueError("Unknown construction "+str(selected))
            if rec.get("kind") not in ("opaque","glazing","air_boundary"):raise ValueError("Invalid construction record.")
            if rec["kind"]=="air_boundary" and boundary=="outdoors" and exteriorOpeningExchange is None:
                raise ValueError("Exterior air boundary requires an explicit exchange coefficient.")
            if rec["kind"]!="air_boundary":
                _films(rec,kind,boundary)
                _num(rec.get("capacity_j_m2k",0.),"construction capacity",0.)
                for layer in rec.get("layers",[]):
                    _num(layer.get("capacity_j_m2k",0.),"layer capacity",0.)
                    if "resistance_m2k_w" in layer:_num(layer["resistance_m2k_w"],"layer resistance",0.)
                if "shgc" in rec:_num(rec["shgc"],"SHGC",0.,1.)
            if rec["kind"]=="glazing" and boundary=="outdoors" and "shgc" not in rec:
                raise ValueError("Exterior glazing requires SHGC: "+s["id"])
            if rec["kind"]=="glazing" and boundary=="outdoors" and glazingModel=="angular":
                rec["glazing_optics"]=normal_properties(rec)
            if rec["kind"]=="air_boundary":s["kind"]="opening"
            s["construction"]=rec;s["TPY_source"]=_source(s.get("TPY_source",{}))
        schedule_data={**pcat["schedules"],**(schedules or {})}
        # Embed only referenced schedule resources, including custom setpoints.
        used=set()
        def refs(obj):
            if isinstance(obj,dict):
                for value in obj.values():refs(value)
            elif isinstance(obj,list):
                for value in obj:refs(value)
            elif isinstance(obj,str) and obj in schedule_data:used.add(obj)
        for z in zones:refs(z["program"]);refs(z.get("heating_schedule"));refs(z.get("cooling_schedule"))
        schedule_data={k:copy.deepcopy(schedule_data[k]) for k in sorted(used)}
        report={"assignment_counts":dict((status,sum(z["assignment_status"]==status for z in zones)) for status in ("resolved","explicit","fallback")),
                "unresolved_zone_ids":unresolved,"assumptions":["Sensible loads only; ideal HVAC.",
                "Nominal films; constant or seed monthly ground temperature; no soil dynamics.",
                "Seed occupancy, equipment and HVAC assumptions require project verification.",
                "Uncontrolled air openings use explicit heat-exchange coefficients, not pressure-driven airflow.",
                "Isotropic sky. Shading and sky temperature offsets require explicit inputs.",
                ("7R2C effective mass is an engineering approximation; ElementRC uses five resistance-coordinate nodes." if elementDiscretization=="five_node" else "7R2C effective mass is an engineering approximation; ElementRC discretization: "+elementDiscretization+"."),
                "No formal ISO or VDI conformity asserted."],
                "source_osm_template":group["template"],"source_osm_sha256":group["source_sha256"]}
        if glazingModel=="angular":
            report["assumptions"].append("Angular equivalent glazing: separate transmitted shortwave and inward absorbed solar; isotropic diffuse sectors; no ray tracing or detailed glazing dynamics.")
        if zoneMethods:
            if method=="ElementRC" or any(v not in ("5R1C","7R2C") for v in zoneMethods.values()) or not set(zoneMethods)<=seen:
                raise ValueError("Mixed zone methods support only 5R1C and 7R2C.")
            # Build each zone's independent network with full incidence geometry.
            # Interzone conduction/air opening edges are appended once.
            partial=[]
            cfg["theta"]=1.
            for z in zones:
                subset=[s for s in surfaces if z["id"] in s["owners"]]
                z["method"]=zoneMethods.get(z["id"],method)
                localcfg={**cfg,"coupled":False}
                partial.append(_assemble([z],subset,schedule_data,z["method"],localcfg,report))
            combined=_Builder("Graph",zones,surfaces,schedule_data,cfg,report)
            for g in partial:
                for n in g["nodes"]:
                    if n["id"] not in combined.nodes:
                        combined.nodes[n["id"]]=n;combined.model["nodes"].append(n)
                for e in g["edges"]:
                    e["id"]="edge:"+str(len(combined.model["edges"]));combined.model["edges"].append(e)
            idx={z["id"]:z for z in zones}
            for s in surfaces:
                if s["boundary"]=="interior" and cfg["coupled"]:combined.connect_interzone(s,idx[s["owners"][0]],idx[s["owners"][1]])
            model=combined.model
        else:
            for z in zones:z["method"]=method
            model=_assemble(zones,surfaces,schedule_data,method,cfg,report)
        ThermalModel.Validate(model)
        return model

    @staticmethod
    def ByTopology(topology, template="MixedUse", method="7R2C", coupled=True,
                   tolerance=.00001, **kwargs):
        """
        Builds a thermal network from conformal building geometry.

        Parameters
        ----------
        topology : Cell, CellComplex, Cluster or analytical result
            Conformal building geometry. Each enclosed cell represents a thermal zone.
        template : str, optional
            Archetype name in the thermal catalogues used to assign missing programs and
            constructions. Default is 'MixedUse'.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is '7R2C'.
        coupled : bool, optional
            Include heat transfer between adjacent zones. Default is True.
        tolerance : float, optional
            Geometric matching tolerance in model units. Default is 1e-05.
        **kwargs : keyword arguments
            Additional ThermalModel.ByZones options for materials, programs and simulation
            settings.

        Returns
        -------
        dict
            Compiled network with source geometry references and a geometry report.
        """
        if hasattr(topology,"topology") and hasattr(topology,"valid"):
            if not topology.valid:raise ValueError("IFC analytical result is invalid.")
            topology=topology.topology
        zones,surfaces,report=_topology_records(topology,tolerance)
        model=ThermalModel.ByZones(zones,surfaces,template,method,coupled,**kwargs)
        model["report"]["geometry"]=report
        return model

    @staticmethod
    def ByIFC(file, template="MixedUse", method="7R2C", options=None, **kwargs):
        """
        Builds a thermal network through IFC.AnalyticalModel and ThermalModel.ByTopology.

        Parameters
        ----------
        file : str, pathlib.Path or IFC model
            Building input accepted by IFC.AnalyticalModel.
        template : str, optional
            Archetype name in the thermal catalogues used to assign missing programs and
            constructions. Default is 'MixedUse'.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is '7R2C'.
        options : dict, optional
            Options forwarded to IFC.AnalyticalModel during geometry extraction. Default is None.
        **kwargs : keyword arguments
            Additional ThermalModel.ByTopology options, including tolerance and thermal
            assignments.

        Returns
        -------
        dict
            Compiled network with source identifiers. IFC extraction errors propagate to the
            caller.
        """
        from topologicpy.IFC import IFC
        result=IFC.AnalyticalModel(file, options=options)
        return ThermalModel.ByTopology(result,template,method,**kwargs)

    @staticmethod
    def ByEnergyModel(model, template="MixedUse", method="7R2C", coupled=True, hvacPolicy="legacy", **kwargs):
        """
        Extracts thermal zones and constructions from an assembled OpenStudio model.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled OpenStudio model with independently controlled thermal zones and supported
            schedules and constructions.
        template : str, optional
            Archetype name in the thermal catalogues used to assign missing programs and
            constructions. Default is 'MixedUse'.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is '7R2C'.
        coupled : bool, optional
            Include heat transfer between adjacent zones. Default is True.
        hvacPolicy : str, optional
            Use "strict" to require a supported explicit ideal system or "legacy" to permit
            implicit ideal loads with a warning. Default is 'legacy'.
        **kwargs : keyword arguments
            Additional ThermalModel.ByZones settings. Explicit schedules override extracted
            schedules with the same ID.

        Returns
        -------
        dict
            Compiled native model using one independently controlled thermal zone per space. The
            OpenStudio CLI is unnecessary.
        """
        zones,surfaces,schedules,ground,north=_openstudio_records(model,hvacPolicy)
        if kwargs.get("heatRecoveryEfficiency",0.) != 0. and any(z["hvac"]["mode"]=="explicit" for z in zones):
            raise ValueError("Native heat recovery override conflicts with explicit no-recovery HVAC.")
        supplied=kwargs.pop("schedules",{})
        if ground is not None:kwargs.setdefault("groundTemperature",ground)
        kwargs.setdefault("northAxis",north)
        out=ThermalModel.ByZones(zones,surfaces,template,method,coupled,schedules={**schedules,**supplied},**kwargs)
        out["report"]["source"]="assembled OpenStudio spaces and constructions"
        out["report"]["hvac_policy"]=hvacPolicy
        out["report"]["hvac_audit"]=[{"zone_id":z["id"],**z["hvac"]} for z in out["zones"]]
        if model.getShadingSurfaces():
            msg="OSM shading geometry is not ray-traced by ThermalModel; only fixed exposure/shade factors are modeled."
            warnings.warn(msg,RuntimeWarning,stacklevel=2);out["report"]["assumptions"].append(msg)
        return out

    @staticmethod
    def Validate(model):
        """
        Checks the network, boundary conditions, schedules and thermal properties.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.

        Returns
        -------
        dict
            Validation status and counts of nodes, edges, zones, storage nodes and boundary nodes.
            Invalid inputs raise an exception.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        if not isinstance(model,dict) or model.get("schema")!=_SCHEMA or model.get("schema_version")!=_VERSION:
            raise ValueError("Invalid TPY thermal graph schema.")
        if model.get("method") not in _METHODS:raise ValueError("Invalid graph method.")
        cfg=model["config"]
        if cfg.get("ground_interpolation","monthly") not in ("monthly","linear") or cfg.get("solar_model","legacy") not in ("legacy","surface") or cfg.get("element_discretization","five_node") not in ("five_node","layers","adaptive"):
            raise ValueError("Invalid thermal physics configuration.")
        if cfg.get("glazing_model","legacy") not in ("legacy","angular"):raise ValueError("Invalid glazing_model.")
        if cfg.get("glazing_model")=="angular":
            for s in model["surfaces"]:
                if s["boundary"]=="outdoors" and s["construction"]["kind"]=="glazing":
                    expected=normal_properties(s["construction"])
                    stored=s["construction"].get("glazing_optics")
                    if stored is not None and stored!=expected:raise ValueError("Glazing optical provenance disagrees with construction inputs.")
        _num(cfg.get("interior_convection_w_m2k",3.45),"interior convection coefficient",1e-9)
        if cfg.get("element_discretization")=="adaptive":
            if model["method"]!="ElementRC":raise ValueError("Adaptive discretization requires ElementRC.")
            _num(cfg["adaptive_time_scale_seconds"],"adaptive time scale seconds",1.)
            count=cfg["adaptive_max_segments"]
            if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=128:
                raise ValueError("adaptiveMaxSegments must be an integer in [1,128].")
        nodes=model.get("nodes",[]);edges=model.get("edges",[]);zones=model.get("zones",[])
        if not nodes or not zones:raise ValueError("Empty thermal graph.")
        nd={n["id"]:n for n in nodes};zd={z["id"]:z for z in zones}
        if len(nd)!=len(nodes) or len(zd)!=len(zones):raise ValueError("Duplicate node or zone IDs.")
        sd={s["id"]:s for s in model.get("surfaces",[])}
        if len(sd)!=len(model.get("surfaces",[])):raise ValueError("Duplicate surface IDs.")
        for n in nodes:
            cap=_num(n["capacity_j_k"],"capacity",0.)
            _num(n.get("initial_temperature_c",20.),"initial temperature")
            if "boundary" in n:
                if cap!=0:raise ValueError("Boundary node has nonzero capacitance.")
                spec=n["boundary"]
                if spec.get("kind") not in ("outdoor","ground","sol_air","constant"):raise ValueError("Unknown boundary.")
                if spec["kind"]=="constant":_num(spec["temperature_c"],"constant boundary")
                if spec["kind"]=="ground" and model["config"].get("ground_temperature_c") is None:raise ValueError("Missing ground temperature.")
                if spec["kind"]=="sol_air" and spec.get("surface_id") not in sd:raise ValueError("Missing sol-air surface.")
            if n.get("zone_id") is not None and n["zone_id"] not in zd:raise ValueError("Invalid node zone.")
        seen=set();adj=defaultdict(set)
        for e in edges:
            if e["id"] in seen:raise ValueError("Duplicate edge ID.")
            seen.add(e["id"])
            a,c=e["source"],e["target"]
            if a==c or a not in nd or c not in nd:raise ValueError("Invalid edge endpoints.")
            g=_num(e["conductance_w_k"],"conductance",0.)
            if e.get("dynamic") is not None:
                if e["dynamic"].get("kind")!="outdoor_air" or e["dynamic"].get("zone_id") not in zd or e.get("directed"):
                    raise ValueError("Invalid scheduled edge.")
            if g>0 or e.get("dynamic"):
                adj[a].add(c);adj[c].add(a)
            if e.get("surface_id") is not None and e["surface_id"] not in sd:raise ValueError("Invalid edge surface ID.")
        # Dynamic or fixed-temperature reference in each component.
        visited=set()
        for n in nd:
            if n in visited:continue
            queue=[n];component=set()
            while queue:
                v=queue.pop()
                if v in component:continue
                component.add(v);queue.extend(adj[v]-component)
            visited|=component
            if not any("boundary" in nd[v] or nd[v]["capacity_j_k"]>0 for v in component):
                raise ValueError("Thermal component lacks storage or fixed-temperature reference: "+n)
        sched=model.get("schedules",{})
        for k,v in sched.items():
            for day in [v["default"],v["holiday"],v["summer"],v["winter"]]+[r["day"] for r in v.get("rules",[])]:
                mins,vals=day
                if not mins or mins[0]!=0 or len(mins)!=len(vals) or any(a>=b for a,b in zip(mins,mins[1:])) or mins[-1]>=1440:
                    raise ValueError("Invalid schedule profile "+k)
                for x in vals:_num(x,"schedule value",0. if v.get("kind") in ("fractional","activity_level") else None,1. if v.get("kind")=="fractional" else None)
        for z in zones:
            air=z["air_node"]
            if air not in nd or "boundary" in nd[air] or nd[air].get("zone_id")!=z["id"]:raise ValueError("Invalid zone air node.")
            _num(z["floor_area_m2"],"zone area",1e-9);_num(z["volume_m3"],"volume",1e-9)
            if z["conditioning"]["mode"] not in ("conditioned","reduced","unconditioned"):raise ValueError("Invalid conditioning mode.")
            if z["conditioning"]["mode"]!="unconditioned":
                if _num(z["conditioning"]["heating"],"heating setpoint")>=_num(z["conditioning"]["cooling"],"cooling setpoint"):
                    raise ValueError("Invalid thermostat deadband.")
            for n,w in z["radiant_nodes"].items():
                if n not in nd or "boundary" in nd[n]:raise ValueError("Invalid radiant node.")
                _num(w,"radiant weight",0.,1.)
            if not math.isclose(sum(z["radiant_nodes"].values()),1.,abs_tol=1e-9):raise ValueError("Radiant weights must sum to one.")
            if "solar_nodes" in z:
                if any(n not in nd or "boundary" in nd[n] or _num(w,"solar weight",0.,1.)<0 for n,w in z["solar_nodes"].items()) or not math.isclose(sum(z["solar_nodes"].values()),1.,abs_tol=1e-9):
                    raise ValueError("Invalid solar distribution.")
            for key in ("heating_schedule","cooling_schedule"):
                if z.get(key) and z[key] not in sched:raise ValueError("Missing thermostat schedule: "+str(z[key]))
            p=z.get("program",{})
            if p.get("ventilation",{}).get("person_basis","scheduled") not in ("scheduled","design"):
                raise ValueError("Invalid ventilation person_basis for "+z["id"])
            for resource,keys in (("people",("density","activity_w")),("lighting",("watts",)),("equipment",("watts",)),("infiltration",("flow",)),("ventilation",("per_person","per_area","per_zone","ach"))):
                for k in keys:
                    if k in p.get(resource,{}):_num(p[resource][k],resource+" "+k,0.)
            for resource,keys in (("people",("radiant",)),("lighting",("radiant","visible","return_air")),("equipment",("radiant","latent","lost"))):
                fractions=[_num(p.get(resource,{}).get(k,0.),resource+" "+k,0.,1.) for k in keys]
                if sum(fractions)>1.+1e-9:raise ValueError("Gain fractions exceed one.")
            if p.get("people",{}).get("latent") is not None:_num(p["people"]["latent"],"people latent",0.,1.)
            for resource,keys in (("people",("occupancy","activity")),("lighting",("schedule",)),("equipment",("schedule",)),
                                  ("infiltration",("schedule",)),("ventilation",("schedule",))):
                for k in keys:
                    ref=p.get(resource,{}).get(k)
                    if ref is not None and ref not in sched:raise ValueError("Missing program schedule: "+str(ref))
            if z.get("gain_route",{}).get("scheme")=="5R1C":
                r=z["gain_route"]
                if any(z.get(k) not in nd for k in ("mass_node","surface_node")):raise ValueError("Missing 5R1C node.")
                if not math.isclose(sum(r[k] for k in ("mass_fraction","surface_fraction","rejected_fraction")),1.,abs_tol=1e-9):
                    raise ValueError("Invalid 5R1C gain distribution.")
        # A fixed-flow directed graph must balance volumetric heat capacity flow
        # at every unknown node. Pairwise conductive exchange does not enter this.
        balance=defaultdict(float)
        for e in edges:
            if e.get("directed"):
                if e.get("mechanism")!="airflow" or e.get("dynamic"):raise ValueError("Directed edges are fixed balanced airflow only.")
                balance[e["source"]]-=e["conductance_w_k"];balance[e["target"]]+=e["conductance_w_k"]
        for n,x in balance.items():
            if "boundary" not in nd[n] and abs(x)>1e-7:raise ValueError("Unbalanced directed airflow at "+n)
        # Verify finite portable representation.
        json.dumps(model,allow_nan=False)
        return {"valid":True,"nodes":len(nodes),"edges":len(edges),"zones":len(zones),
                "dynamic_nodes":sum(n["capacity_j_k"]>0 for n in nodes),
                "boundary_nodes":sum("boundary" in n for n in nodes)}

    @staticmethod
    def Graph(model, level="thermal", asDictionary=False):
        """
        Creates a computational TGraph or a simplified spatial view.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.
        level : str, optional
            Graph detail. Choose "thermal" for the full RC network, "spatial" for zone adjacency or
            "aggregated" for groups of zones. Default is 'thermal'.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is False.

        Returns
        -------
        TGraph or dict
            Graph at the requested level. Only the thermal level retains the complete simulation
            network.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        ThermalModel.Validate(model)
        if level=="thermal":
            nodes=copy.deepcopy(model["nodes"]);edges=copy.deepcopy(model["edges"])
            metadata={k:copy.deepcopy(v) for k,v in model.items() if k not in ("nodes","edges")}
        elif level in ("spatial","aggregated"):
            groups={};mapping={}
            for z in model["zones"]:
                key=z["id"] if level=="spatial" else str(z.get("TPY_source",{}).get("TPY_zone",z["category"]))
                mapping[z["id"]]=key
                rec=groups.setdefault(key,{"id":key,"kind":"zone","floor_area_m2":0.,"volume_m3":0.,"TPY_source_zone_ids":[]})
                rec["floor_area_m2"]+=z["floor_area_m2"];rec["volume_m3"]+=z["volume_m3"];rec["TPY_source_zone_ids"].append(z["id"])
            nodes=list(groups.values());edges=[]
            for s in model["surfaces"]:
                if s["boundary"]!="interior":continue
                a,b=(mapping[z] for z in s["owners"])
                if a==b:continue
                g=0. if s["construction"]["kind"]=="air_boundary" else s["area_m2"]/sum(_films(s["construction"],s["kind"],"interior"))
                edges.append({"id":s["id"],"source":a,"target":b,"directed":False,"mechanism":"shared_interface",
                              "conductance_w_k":g,"area_m2":s["area_m2"],"TPY_source":s["TPY_source"]})
            metadata={"schema":"TPY_SpatialThermalGraph","schema_version":1}
        else:raise ValueError("Unknown graph level.")
        data={"level":level,"nodes":nodes,"edges":edges,"metadata":metadata}
        if asDictionary:return data
        from topologicpy.TGraph import TGraph
        idx={n["id"]:i for i,n in enumerate(nodes)}
        def attrs(rec):
            return {"TPY_record":copy.deepcopy(rec), **{("TPY_"+k+"_node" if k in ("source","target") else k if k.startswith("TPY_") else "TPY_"+k):copy.deepcopy(v) for k,v in rec.items()}}
        vd=[attrs(n) for n in nodes];ed=[{**attrs(e),"directed":bool(e.get("directed",False))} for e in edges]
        graph=TGraph.ByEdgeIndexPairs(len(nodes),[(idx[e["source"]],idx[e["target"]]) for e in edges],
                 vertexDictionaries=vd,edgeDictionaries=ed,allowParallelEdges=True,allowSelfLoops=False,
                 dictionary={"TPY_thermalGraphLevel":level,"TPY_thermalGraphMetadata":metadata},ontology=False)
        if graph is None:raise ValueError("TGraph construction failed.")
        return graph

    @staticmethod
    def ByGraph(graph):
        """
        Reconstructs a simulation model from a full thermal graph.

        Parameters
        ----------
        graph : TGraph or dict
            Full computational TGraph or portable thermal graph dictionary.

        Returns
        -------
        dict
            Validated model using current edge incidence, TPY_capacity_j_k and TPY_conductance_w_k.
            Scheduled edges also require edits to their dynamic recipes.
        """
        if isinstance(graph,dict):
            if graph.get("schema")==_SCHEMA:model=copy.deepcopy(graph)
            else:
                if graph.get("level")!="thermal":raise ValueError("A full thermal graph is required.")
                model={**copy.deepcopy(graph["metadata"]),"nodes":copy.deepcopy(graph["nodes"]),"edges":copy.deepcopy(graph["edges"])}
        else:
            from topologicpy.TGraph import TGraph
            if not isinstance(graph, TGraph):
                raise TypeError("Expected a computational TGraph or thermal dictionary.")
            d=TGraph.Dictionary(graph)
            if not isinstance(d, dict) or d.get("TPY_thermalGraphLevel")!="thermal":raise ValueError("A full thermal TGraph is required.")
            model=copy.deepcopy(d["TPY_thermalGraphMetadata"])
            def unpack(attrs):
                if "TPY_record" not in attrs:raise ValueError("Missing canonical TPY_record.")
                out=copy.deepcopy(attrs["TPY_record"])
                for k in out:
                    flat="TPY_"+k+"_node" if k in ("source","target") else k if k.startswith("TPY_") else "TPY_"+k
                    if flat in attrs:out[k]=copy.deepcopy(attrs[flat])
                return out
            # Edge endpoints are authoritative TGraph incidences. Persist IDs
            # from actual vertex records, not stale endpoint dictionary strings.
            verts=TGraph.Vertices(graph);edgs=TGraph.Edges(graph)
            model["nodes"]=[unpack(v["dictionary"]) for v in verts]
            ids={v["index"]:n["id"] for v,n in zip(verts,model["nodes"])}
            model["edges"]=[]
            for e in edgs:
                r=unpack(e["dictionary"]);r.update(source=ids[e["src"]],target=ids[e["dst"]],directed=bool(e["directed"]))
                model["edges"].append(r)
        for e in model["edges"]:
            g=_num(e["conductance_w_k"],"conductance",0.);e["resistance_k_w"]=1/g if g else None
        ThermalModel.Validate(model);return model

    @staticmethod
    def ExportToJSON(model,path,overwrite=False):
        """
        Writes the complete native model to a UTF-8 JSON file.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        ThermalModel.Validate(model)
        _atomic_write(path,json.dumps(model,ensure_ascii=False,indent=2,allow_nan=False)+"\n",overwrite)
        return True

    @staticmethod
    def ByJSONPath(path):
        """
        Reads a native thermal network from JSON and validates it.

        Parameters
        ----------
        path : str or pathlib.Path
            Source file path.

        Returns
        -------
        dict
            Simulation model including the stored configuration and schedules.
        """
        return ThermalModel.ByGraph(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def ExportToGraphML(model,path,level="thermal",overwrite=False):
        """
        Writes the selected network representation to GraphML.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.
        path : str or pathlib.Path
            Destination file path.
        level : str, optional
            Graph detail. Choose "thermal" for the full RC network, "spatial" for zone adjacency or
            "aggregated" for groups of zones. Default is 'thermal'.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        import xml.etree.ElementTree as ET
        data=ThermalModel.Graph(model,level,True)
        root=ET.Element("graphml",xmlns="http://graphml.graphdrawing.org/xmlns")
        keys=(("payload","all","TPY_json","string"),("kind","node","kind","string"),
              ("capacity","node","capacity_j_k","double"),("g","edge","conductance_w_k","double"),
              ("r","edge","resistance_k_w","double"),("mechanism","edge","mechanism","string"))
        for ident,scope,name,typ in keys:ET.SubElement(root,"key",id=ident,**{"for":scope,"attr.name":name,"attr.type":typ})
        g=ET.SubElement(root,"graph",id="TPY_thermal",edgedefault="undirected")
        def item(element,key,value):ET.SubElement(element,"data",key=key).text=str(value)
        item(g,"payload",json.dumps(data["metadata"],ensure_ascii=False,allow_nan=False))
        index={n["id"]:"n"+str(i) for i,n in enumerate(data["nodes"])}
        for n in data["nodes"]:
            x=ET.SubElement(g,"node",id=index[n["id"]]);item(x,"payload",json.dumps(n,ensure_ascii=False))
            item(x,"kind",n["kind"])
            if "capacity_j_k" in n:item(x,"capacity",n["capacity_j_k"])
        for e in data["edges"]:
            x=ET.SubElement(g,"edge",id=e["id"],source=index[e["source"]],target=index[e["target"]],directed="true" if e.get("directed") else "false")
            item(x,"payload",json.dumps(e,ensure_ascii=False));item(x,"g",e["conductance_w_k"]);item(x,"mechanism",e["mechanism"])
            if e.get("resistance_k_w") is not None:item(x,"r",e["resistance_k_w"])
        _atomic_write(path,ET.tostring(root,encoding="unicode",xml_declaration=True),overwrite)
        return True

    @staticmethod
    def ExportToCSV(model,folder,level="thermal",overwrite=False):
        """
        Writes the node and edge records to separate CSV files.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.
        folder : str or pathlib.Path
            Destination directory for nodes.csv and edges.csv. Missing directories are created.
        level : str, optional
            Graph detail. Choose "thermal" for the full RC network, "spatial" for zone adjacency or
            "aggregated" for groups of zones. Default is 'thermal'.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        list of str
            Paths to the node file and the edge file, in that order.
        """
        import io
        graph=ThermalModel.Graph(model,level,True);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        paths=[folder/"nodes.csv",folder/"edges.csv"]
        if not overwrite and any(p.exists() for p in paths):raise FileExistsError("Thermal CSV output exists.")
        for name,path in zip(("nodes","edges"),paths):
            rows=graph[name];fields=list(dict.fromkeys(k for r in rows for k in r)) or ["id"]
            f=io.StringIO();w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
            _atomic_write(path,f.getvalue(),overwrite)
        return [str(x) for x in paths]

    @staticmethod
    def Matrices(model):
        """
        Assembles nominal conductance and capacity matrices for downstream solvers.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.

        Returns
        -------
        dict
            CSR matrices L and B in W/K, capacity vector C in J/K and corresponding node IDs.
            Scheduled edges use nominal conductances.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        ThermalModel.Validate(model)
        network=_Network(model)
        L,B=network.matrices(np.array([e["conductance_w_k"] for e in model["edges"]]))
        return {"L":L,"C":network.cap.copy(),"B":B,"node_ids":network.unknown_ids,
                "boundary_ids":network.boundary_ids,"units":{"L":"W/K","C":"J/K","B":"W/K"}}

    @staticmethod
    def ToPyG(model):
        """
        Builds a PyTorch Geometric graph with capacities and conductances as features.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.

        Returns
        -------
        torch_geometric.data.Data
            Node and edge tensors with identifiers. Undirected links contribute both directions.
            Dynamic schedules remain in the native model.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        import torch
        from torch_geometric.data import Data
        ThermalModel.Validate(model)
        inds={n["id"]:i for i,n in enumerate(model["nodes"])}
        edges=[];attrs=[];edge_ids=[]
        for e in model["edges"]:
            a,b=inds[e["source"]],inds[e["target"]]
            for i,j in [(a,b)] if e.get("directed") else [(a,b),(b,a)]:
                edges.append([i,j]);attrs.append([e["conductance_w_k"],float(e.get("directed",False))]);edge_ids.append(e["id"])
        data=Data(x=torch.tensor([[n["capacity_j_k"],float("boundary" in n)] for n in model["nodes"]],dtype=torch.float64),
                  edge_index=torch.tensor(edges,dtype=torch.long).reshape(-1,2).t().contiguous(),
                  edge_attr=torch.tensor(attrs,dtype=torch.float64).reshape(-1,2))
        data.node_ids=list(inds);data.edge_ids=edge_ids;return data

    @staticmethod
    def Run(model,weatherFilePath=None,weather=None,timestep=3600,warmupDays=7,
            holidays=None, includeNodeResults=False, includeEdgeResults=False,
            initialTemperatures=None, storeEvery=1, overheatingTemp=26., underheatingTemp=18.,
            includeDiagnostics=False, solver="auto"):
        """
        Solves the native thermal network over a regular series of weather observations.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.
        weatherFilePath : str or pathlib.Path, optional
            Path to an EnergyPlus weather file in EPW format. Default is None.
        weather : dict, optional
            Regular weather records with interval_seconds, records and site location. Supply one
            weather source. When present, this argument takes precedence over weatherFilePath.
            Default is None.
        timestep : int, optional
            Simulation step in seconds. It must divide the weather interval. Each observation is
            held constant over its subdivisions. Default is 3600.
        warmupDays : int, optional
            Number of repetitions of the first day of weather before recording results. Default is
            7.
        holidays : iterable of str, optional
            Holiday dates as YYYY-MM-DD or recurring MM-DD values for schedule selection. Default
            is None.
        includeNodeResults : bool, optional
            Store temperatures for individual network nodes. Default is False.
        includeEdgeResults : bool, optional
            Store individual edge heat flows. Default is False.
        initialTemperatures : dict, optional
            Initial temperatures in degrees Celsius keyed by unknown node ID. Default is None.
        storeEvery : int, optional
            Store one output sample every specified number of steps. Energy totals use all steps.
            Default is 1.
        overheatingTemp : float, optional
            Upper temperature threshold in degrees Celsius for discomfort degree-hours. Default is
            26.0.
        underheatingTemp : float, optional
            Lower temperature threshold in degrees Celsius for discomfort degree-hours. Default is
            18.0.
        includeDiagnostics : bool, optional
            Record component flows and the integrated building energy balance. Default is False.
        solver : str, optional
            Use "auto" for eligible reduced solves or "reference" for the sparse solver. Detailed
            outputs require the reference solver. Default is 'auto'.

        Returns
        -------
        dict
            Building and zone results with nonnegative sensible heating and cooling loads in W and
            integrated energy in kWh. These are thermal demands. Electrical consumption requires a
            separate equipment model.
        """
        if not isinstance(model, dict):
            model = ThermalModel.ByGraph(model)
        ThermalModel.Validate(model)
        if weather is None:
            if weatherFilePath is None:raise ValueError("Supply weatherFilePath or weather.")
            weather=ThermalModel.ReadEPW(weatherFilePath)
        return _run(model,weather,timestep,warmupDays,holidays,includeNodeResults,includeEdgeResults,initialTemperatures,storeEvery,overheatingTemp,underheatingTemp,includeDiagnostics,solver)

    @staticmethod
    def ReadEPW(path,calendarYear=None):
        """
        Reads hourly EPW data in local standard time.

        Parameters
        ----------
        path : str or pathlib.Path
            Source file path.
        calendarYear : int, optional
            Year assigned to all records. None selects 2020 for leap data or 2001 otherwise.
            Default is None.

        Returns
        -------
        dict
            Site location, interval duration and weather records stamped at the beginning of each
            interval.
        """
        with Path(path).open(encoding="utf-8-sig",errors="strict",newline="") as f:
            reader=csv.reader(f);loc=next(reader)
            if not loc or loc[0].strip().upper()!="LOCATION":raise ValueError("Invalid EPW LOCATION.")
            for _ in range(7):next(reader)
            raw=[r for r in reader if r]
        if not raw:raise ValueError("EPW has no records.")
        if calendarYear is None:calendarYear=2020 if any(int(r[1])==2 and int(r[2])==29 for r in raw) else 2001
        records=[]
        for r in raw:
            if len(r)<22 or int(r[3]) not in range(1,25):raise ValueError("Invalid EPW weather record.")
            t=dt.datetime(calendarYear,int(r[1]),int(r[2]),int(r[3])-1)
            temp=_num(r[6],"EPW dry bulb",-90.,70.)
            ghi,dni,dhi=(_num(r[i],"EPW radiation",0.,1500.) for i in (13,14,15))
            wind=_num(r[21],"EPW wind",0.,100.)
            records.append({"timestamp":t.isoformat(),"dry_bulb_c":temp,"ghi_w_m2":ghi,"dni_w_m2":dni,"dhi_w_m2":dhi,"wind_m_s":wind})
        return {"location":{"name":loc[1],"latitude":float(loc[6]),"longitude":float(loc[7]),"timezone":float(loc[8]),"elevation_m":float(loc[9])},"interval_seconds":3600,"records":records,
                "calendar_year":calendarYear,"time_basis":"local standard time; timestamp is interval start"}

    @staticmethod
    def Results(result, zoneID=None):
        """
        Selects results for the building or an individual thermal zone.

        Parameters
        ----------
        result : dict
            Simulation result from ThermalModel.Run or ThermalGraph.Simulate.
        zoneID : str, optional
            Zone identifier. None selects the whole building. Default is None.

        Returns
        -------
        dict
            Building summary and series, or a zone record containing series and summary.
        """
        if zoneID is None:return result["building"]
        return {"series":result["zones"][zoneID],"summary":result["zone_summary"][zoneID]}

    @staticmethod
    def ExportResultsToJSON(result,path,overwrite=False):
        """
        Writes the complete simulation results, timestamps and model hash to JSON.

        Parameters
        ----------
        result : dict
            Simulation result from ThermalModel.Run or ThermalGraph.Simulate.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        if result.get("schema")!="TPY_ThermalResults":raise ValueError("Invalid thermal results.")
        _atomic_write(path,json.dumps(result,ensure_ascii=False,allow_nan=False),overwrite)
        return True

    @staticmethod
    def ExportResultsToCSV(result,path,overwrite=False):
        """
        Writes a time series with one row per zone and timestamp.

        Parameters
        ----------
        result : dict
            Simulation result from ThermalModel.Run or ThermalGraph.Simulate.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        import io
        f=io.StringIO();writer=csv.writer(f)
        keys=list(next(iter(result["zones"].values())))
        writer.writerow(["timestamp","zone_id",*keys])
        for zid,series in result["zones"].items():
            for i,t in enumerate(result["timestamps"]):writer.writerow([t,zid,*[series[k][i] for k in keys]])
        _atomic_write(path,f.getvalue(),overwrite)
        return True

    @staticmethod
    def Compare(result, reference, zoneID=None):
        """
        Compares native results with a reference series at identical timestamps.

        Parameters
        ----------
        result : dict
            Simulation result from ThermalModel.Run or ThermalGraph.Simulate.
        reference : dict
            Aligned timestamps, heating_w and cooling_w series and optional air_c values.
        zoneID : str, optional
            Zone identifier. None selects the whole building. Default is None.

        Returns
        -------
        dict
            Mean absolute error, root mean square error and bias per metric, plus energy and peak
            values for loads. The simulation must store every step.
        """
        target=result["building"]["series"] if zoneID is None else result["zones"][zoneID]
        if list(reference["timestamps"])!=result["timestamps"]:raise ValueError("Reference timestamps differ.")
        if result.get("store_every",1)!=1:raise ValueError("Compare requires every timestep.")
        metrics={}
        for key in ("heating_w","cooling_w","air_c"):
            if key not in target or key not in reference:continue
            x=np.asarray(target[key],float);y=np.asarray(reference[key],float)
            if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("Invalid reference series.")
            err=x-y;rec={"mae":float(np.mean(np.abs(err))),"rmse":float(np.sqrt(np.mean(err**2))),"bias":float(np.mean(err))}
            if key!="air_c":
                scale=result["timestep_seconds"]/3.6e6
                rec.update(model_kwh=float(x.sum()*scale),reference_kwh=float(y.sum()*scale),
                           peak_model_w=float(x.max()),peak_reference_w=float(y.max()))
            metrics[key]=rec
        return metrics

    @staticmethod
    def OSMSeedSHA256(path):
        """
        Return the SHA-256 of an OSM seed with CRLF normalised to LF.

        OSM files are text. Git and Windows editors can change the line ending
        convention without changing the underlying model. The portable resource
        catalogues use LF-canonical bytes; all other byte changes are significant.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the input file.

        Returns
        -------
        str
            Normalized hexadecimal SHA-256 digest.
        """
        return osm_seed_sha256(path)

    @staticmethod
    def LoadResources(archetype='MixedUse', assets=None):
        """
        Read and verify the paired portable resource catalogues.

        Parameters
        ----------
        archetype : str, optional
            Audited seed template name. Default is 'MixedUse'.
        assets : str or pathlib.Path, optional
            Path to the EnergyModel asset directory. Default is None.

        Returns
        -------
        tuple
            Verified program and construction catalogues.
        """
        return load_resources(archetype, assets)

    @staticmethod
    def OptionalValue(value, default=None):
        """
        Extract an OpenStudio optional value or return an explicit default.

        Parameters
        ----------
        value : object
            OpenStudio optional or plain value.
        default : object, optional
            Fallback value for an empty optional. Default is None.

        Returns
        -------
        object
            Unwrapped value or explicit default.
        """
        return optional(value, default)

    @staticmethod
    def ConstructionRecord(construction):
        """
        Extract ordered physical layers and nominal glazing properties from SDK.

        Parameters
        ----------
        construction : dict
            Ordered physical construction layers with thermal properties.

        Returns
        -------
        dict
            Portable layer and construction properties.
        """
        return construction_record(construction)

    @staticmethod
    def GroundTemperatures(model):
        """
        Read monthly ground temperatures.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.

        Returns
        -------
        list or None
            Twelve monthly ground temperatures in degrees Celsius, if available.
        """
        return ground_temperatures(model)

    @staticmethod
    def ConstructionSetRecord(model):
        """
        Extract the building default construction set with explicit roles.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.

        Returns
        -------
        dict
            Default construction set and role mappings.
        """
        return construction_set_record(model)

    @staticmethod
    def BuildConstructionCatalogue(assets, output):
        """
        Generate catalogue from the nine audited OpenStudio seed templates.

        Parameters
        ----------
        assets : str or pathlib.Path
            Path to the EnergyModel asset directory.
        output : str or pathlib.Path
            Destination construction catalogue path.

        Returns
        -------
        dict
            Generated portable construction catalogue.
        """
        return build_construction_catalogue(assets, output)

    @staticmethod
    def ScheduleRecord(schedule, schedules, kind='fractional'):
        """
        Serialize constant or annual weekday/weekend schedules without SDK handles.

        Parameters
        ----------
        schedule : object
            OpenStudio constant or ruleset schedule.
        schedules : dict
            Mutable dictionary of serialized schedules.
        kind : str, optional
            Schedule value type. Default is 'fractional'.

        Returns
        -------
        str
            Identifier for the serialized schedule in the supplied dictionary.
        """
        return schedule_record(schedule, schedules, kind)

    @staticmethod
    def SpaceProgram(space, schedules, include_ventilation=True):
        """
        Resolve actual Space/SpaceType loads for the supported audited seed schema.

        Parameters
        ----------
        space : openstudio.model.Space
            Space from the assembled model.
        schedules : dict
            Mutable dictionary of serialized schedules.
        include_ventilation : bool, optional
            Include mechanical outdoor air in the program. Default is True.

        Returns
        -------
        dict
            Resolved space thermal program.
        """
        return space_program(space, schedules, include_ventilation)

    @staticmethod
    def NormalGlazingProperties(record):
        """
        Return dimensionless normal T, R, A, inward fraction; ensure T+R+A=1.

        U is whole-window U (W/m²K); SHGC includes inward absorbed solar.
        Explicit normal optical properties can override correlation estimates.
        With incomplete optical data use the equivalent simple-glazing inference.

        Parameters
        ----------
        record : dict
            Glazing construction record with thermal and optical properties.

        Returns
        -------
        dict
            Normal optical fractions, glazing indices and inference metadata.
        """
        return normal_properties(record)

    @staticmethod
    def AngularGlazingProperties(cosine, t0, r0, clear):
        """
        Vectorised incident-angle fractions (T, R, A), exactly bounded.

        Normalize published fit endpoints so that normal values are retained
        exactly and grazing incidence has zero transmission/absorption.

        Parameters
        ----------
        cosine : float or numpy.ndarray
            Cosine of the angle of incidence.
        t0 : float
            Normal-incidence transmittance.
        r0 : float
            Normal-incidence reflectance.
        clear : bool
            Use the clear-glass angular correlation.

        Returns
        -------
        tuple
            Angle-dependent transmittance, reflectance and absorptance.
        """
        return angular_properties(cosine, t0, r0, clear)

    @staticmethod
    def DiffuseGlazingProperties(tilt_cos, t0, r0, clear):
        """
        Isotropic sky and reflected-ground optical coefficients, separately.

        Integrate over the outward hemisphere with projected-solid-angle weight
        2*mu dmu. The fraction of azimuth above the horizon is analytic.
        Normalize each sector separately and apply geometric view factors in
        the caller. Gauss-Legendre quadrature is precomputed once per surface.

        Parameters
        ----------
        tilt_cos : float
            Cosine of the surface tilt from horizontal.
        t0 : float
            Normal-incidence transmittance.
        r0 : float
            Normal-incidence reflectance.
        clear : bool
            Use the clear-glass angular correlation.

        Returns
        -------
        tuple
            Sky and ground diffuse optical coefficients.
        """
        return diffuse_properties(tilt_cos, t0, r0, clear)



def _atomic_write(path,content,overwrite):
    p=Path(path)
    if p.exists() and not overwrite:raise FileExistsError(str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix="."+p.name+".")
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="") as f:f.write(content)
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def _schedule(schedules, key, timestamp, holidays, default=1.):
    if key is None:return default
    s=schedules[key]
    if timestamp.date().isoformat() in holidays or timestamp.strftime("%m-%d") in holidays:day=s["holiday"]
    else:
        day=s["default"]; weekday=(timestamp.weekday()+1)%7
        for rule in s.get("rules",[]):
            if rule["days"][weekday]:
                day=rule["day"];break
    minutes=timestamp.hour*60+timestamp.minute+timestamp.second/60
    return float(day[1][bisect.bisect_right(day[0],minutes)-1])


def _sun(timestamp,location,north):
    """NOAA-style fractional-year solar approximation; ENU vector, local standard time."""
    lat=math.radians(location["latitude"]);lon=location["longitude"];tz=location["timezone"]
    hour=timestamp.hour+timestamp.minute/60+timestamp.second/3600
    n=366 if __import__("calendar").isleap(timestamp.year) else 365
    gamma=2*math.pi/n*(timestamp.timetuple().tm_yday-1+(hour-12)/24)
    eq=229.18*(.000075+.001868*math.cos(gamma)-.032077*math.sin(gamma)-.014615*math.cos(2*gamma)-.040849*math.sin(2*gamma))
    dec=.006918-.399912*math.cos(gamma)+.070257*math.sin(gamma)-.006758*math.cos(2*gamma)+.000907*math.sin(2*gamma)-.002697*math.cos(3*gamma)+.00148*math.sin(3*gamma)
    ha=math.radians((hour*60+eq+4*lon-60*tz)/4-180)
    east=-math.cos(dec)*math.sin(ha)
    northc=math.cos(lat)*math.sin(dec)-math.sin(lat)*math.cos(dec)*math.cos(ha)
    up=math.sin(lat)*math.sin(dec)+math.cos(lat)*math.cos(dec)*math.cos(ha)
    # Positive northAxis is counter-clockwise from the model +Y towards true north.
    a=math.radians(north)
    return np.array([east*math.cos(a)-northc*math.sin(a),east*math.sin(a)+northc*math.cos(a),up])


def _haydavies_sources(dni,dhi,up,day):
    """Return circumsolar normal and residual isotropic horizontal irradiance.
    Spencer extraterrestrial radiation, 1366.1 W/m2. Below the horizon
    retain diffuse only. Use a one-degree denominator floor near sunset.
    """
    b=(2*np.pi/365.)*(np.asarray(day)-1.)
    extra=1366.1*(1.00011+.034221*np.cos(b)+.00128*np.sin(b)+.000719*np.cos(2*b)+.000077*np.sin(2*b))
    fraction=np.where(np.asarray(up)>0,np.clip(dni/extra,0.,1.),0.)
    return dhi*fraction/np.maximum(up,.01745),dhi*(1.-fraction)


def _window_beam_visibility(net,sun):
    """Projected direct irradiance on a vertical window with an infinite
    horizontal overhang and full-height side fins. No diffuse obstruction.
    """
    import numpy as np
    rays=np.atleast_2d(sun)
    vis=np.ones((len(rays),len(net.window_indices)))
    for j,i in enumerate(net.window_indices):
        spec=net.recess.get(net.solar_surfaces[i]["id"])
        if spec is None:continue
        width,height,depth,gap,fin=spec
        n=net.normals[i]
        if abs(n[2])>1e-8 or min(width,height)<=0 or min(depth,gap,fin)<0:
            raise ValueError("Expected vertical window with valid dimensions")
        front=np.maximum(rays@n,1e-10)
        side=np.abs(rays[:,0]*n[1]-rays[:,1]*n[0])
        vis[:,j]=(1-np.clip((depth*rays[:,2]/front-gap)/height,0,1))*(1-np.clip(fin*side/front/width,0,1))
    return vis[0] if np.ndim(sun)==1 else vis


class _Network:
    def __init__(self,model):
        self.model=model
        self.unknown=[n for n in model["nodes"] if "boundary" not in n]
        self.boundary=[n for n in model["nodes"] if "boundary" in n]
        self.unknown_ids=[n["id"] for n in self.unknown];self.boundary_ids=[n["id"] for n in self.boundary]
        self.ui={n:i for i,n in enumerate(self.unknown_ids)};self.bi={n:i for i,n in enumerate(self.boundary_ids)}
        self.cap=np.array([n["capacity_j_k"] for n in self.unknown],float)
        self.air=np.array([self.ui[z["air_node"]] for z in model["zones"]],int)
        self.zones=model["zones"];self.zidx={z["id"]:i for i,z in enumerate(self.zones)}
        self.edges=model["edges"];self.g0=np.array([e["conductance_w_k"] for e in self.edges],float)
        self.surface_index={s["id"]:i for i,s in enumerate(model["surfaces"])}
        self.solar_surfaces=[s for s in model["surfaces"] if s["boundary"]=="outdoors"]
        self.solar_index={s["id"]:i for i,s in enumerate(self.solar_surfaces)}
        self.normals=np.asarray([s["normal"] for s in self.solar_surfaces]).reshape(-1,3)
        self.shade=np.asarray([s.get("shade_factor",1.) for s in self.solar_surfaces])
        self.boundary_object=[]
        self.boundary_solar_factor=[];self.sky_offset=np.zeros(len(self.boundary))
        for n in self.boundary:
            spec=n["boundary"];s=None
            if spec["kind"]=="sol_air":s=self.solar_surfaces[self.solar_index[spec["surface_id"]]]
            self.boundary_object.append((spec,s))
            if s is not None and s["construction"].get("TPY_sky_deficit_k",0.):
                c=s["construction"];films=c["TPY_films"]
                self.sky_offset[self.bi[n["id"]]]=_num(c["TPY_sky_deficit_k"],"sky air temperature difference",0.)*(1+s["normal"][2])*.5*films["outside_radiative"]/(films["outside_radiative"]+films["outside_convective"])
            self.boundary_solar_factor.append(
                (float(s["construction"].get("solar_absorptance",.6)) if s["construction"]["kind"]=="opaque" and model["config"]["opaque_solar"] else 0.,_films(s["construction"],s["kind"],s["boundary"])[2])
                if s is not None else (0.,0.))
        # Precompute fixed sparse assembly positions; only conductances vary.
        self.lr=[];self.lc=[];self.le=[];self.lsign=[]
        self.br=[];self.bc=[];self.be=[]
        for i,e in enumerate(self.edges):
            directions=[(e["source"],e["target"])]
            if not e.get("directed"):directions.append((e["target"],e["source"]))
            for src,dst in directions:
                if dst not in self.ui:continue
                d=self.ui[dst]
                self.lr.append(d);self.lc.append(d);self.le.append(i);self.lsign.append(1.)
                if src in self.ui:
                    self.lr.append(d);self.lc.append(self.ui[src]);self.le.append(i);self.lsign.append(-1.)
                else:
                    self.br.append(d);self.bc.append(self.bi[src]);self.be.append(i)
        self.le=np.asarray(self.le,int);self.be=np.asarray(self.be,int);self.lsign=np.asarray(self.lsign)
        self.dynamic=[(i,self.zidx[e["dynamic"]["zone_id"]]) for i,e in enumerate(self.edges) if e.get("dynamic")]
        self.gain_rad=[[(self.ui[key],w) for key,w in z["radiant_nodes"].items()] for z in self.zones]
        self.gain_solar=[[(self.ui[key],w) for key,w in z.get("solar_nodes",z["radiant_nodes"]).items()] for z in self.zones]
        self.solar_gain=[]
        for i,s in enumerate(self.solar_surfaces):
            if s["construction"]["kind"]=="glazing":
                self.solar_gain.append((i,self.zidx[s["owners"][0]],s["area_m2"]*s["construction"]["shgc"]))
        self.sky_model=model["config"].get("TPY_sky_model","isotropic")
        if self.sky_model not in ("isotropic","haydavies"):raise ValueError("Unknown TPY_sky_model")
        self.recess=model["config"].get("TPY_window_recess",{})
        self.recess=dict(self.recess)
        self.g_tables=[]
        for s in self.solar_surfaces:
            c=s["construction"]
            if "TPY_recess_m" in c:self.recess[s["id"]]=c["TPY_recess_m"]
            if "TPY_g_table" in c or s["id"] in self.recess:
                if c["kind"]!="glazing" or model["config"].get("glazing_model")!="angular":
                    raise ValueError("Window geometry and g tables require exterior angular glazing")
        self.angular=model["config"].get("glazing_model","legacy")=="angular"
        if self.angular and self.solar_gain:
            self.window_indices=np.array([i for i,z,f in self.solar_gain],int)
            self.window_zones=np.array([z for i,z,f in self.solar_gain],int)
            wins=[self.solar_surfaces[i] for i in self.window_indices]
            self.window_area=np.array([s["area_m2"] for s in wins])
            for j,s in enumerate(wins):
                c=s["construction"]
                if "TPY_g_table" in c:
                    table=c["TPY_g_table"]
                    a=np.asarray(table["angles_deg"],float);g=np.asarray(table["g"],float)
                    if a.ndim!=1 or a.size<2 or g.shape!=a.shape or a[0]!=0 or a[-1]!=90 or not np.isfinite(a).all() or not np.isfinite(g).all() or np.any(np.diff(a)<=0) or g.min()<0 or g.max()>1 or abs(g[0]-c["shgc"])>1e-7:
                        raise ValueError("Invalid angular g table")
                    mode=table.get("interpolation","angle")
                    if mode not in ("angle","cosine"):
                        raise ValueError("Expected angle or cosine interpolation")
                    self.g_tables.append((j,mode,a,g,_num(table["diffuse"],"diffuse g",0.,1.)))
            props=[normal_properties(s["construction"]) for s in wins]
            self.window_t=np.array([p["normal_transmittance"] for p in props])
            self.window_r=np.array([p["normal_reflectance"] for p in props])
            self.window_f=np.array([p["inward_fraction"] for p in props])
            self.window_clear=np.array([p["curve"]=="clear" for p in props])
            diff=[diffuse_properties(s["normal"][2],p["normal_transmittance"],p["normal_reflectance"],p["curve"]=="clear") for s,p in zip(wins,props)]
            self.window_sky=np.array([d[0] for d in diff]);self.window_ground=np.array([d[1] for d in diff])
            self.window_conv=np.array([s["construction"]["TPY_films"]["inside_convective"]*_films(s["construction"],s["kind"],"outdoors")[0] if "TPY_films" in s["construction"] else min(.9,model["config"].get("interior_convection_w_m2k",3.45)*_films(s["construction"],s["kind"],"outdoors")[0]) for s in wins])

    def effective_optics(self,cos,beam,sky,ground,tt,optical):
        """Match supplied total g while retaining the optical model's relative
        split of transmitted and inward heat. These are equivalent components."""
        for j,mode,a,g,d in self.g_tables:
            mu=np.clip(cos[...,j],0.,1.)
            if mode=="cosine":
                beam_g=np.interp(mu,np.cos(np.radians(a[::-1])),g[::-1])
            else:
                beam_g=np.interp(np.degrees(np.arccos(mu)),a,g)
            f=self.window_f[j]
            old=optical[...,j,0]+f*optical[...,j,2]
            target=beam[...,j]*beam_g+(sky[...,j]+ground[...,j])*d
            scale=np.divide(target,old,out=np.zeros_like(old),where=old>0)
            optical[...,j,0]=np.where(old>0,optical[...,j,0]*scale,target)
            optical[...,j,2]=np.minimum(optical[...,j,2]*scale,
                np.maximum(0.,beam[...,j]+sky[...,j]+ground[...,j]-target)/max(1-f,1.e-12))
            optical[...,j,0]=target-f*optical[...,j,2]
            optical[...,j,1]=np.maximum(0.,beam[...,j]+sky[...,j]+ground[...,j]-optical[...,j,0]-optical[...,j,2])
            tt[...,j]=beam_g*np.divide(optical[...,j,0],target,out=np.zeros_like(old),where=target>0)

    def matrices(self,g):
        n=len(self.ui);nb=len(self.bi)
        L=sparse.coo_matrix((self.lsign*g[self.le],(self.lr,self.lc)),shape=(n,n)).tocsr()
        B=sparse.coo_matrix((g[self.be],(self.br,self.bc)),shape=(n,nb)).tocsr()
        return L,B

    def solar_inputs(self,rec,mid,location):
        model=self.model;cfg=model["config"];sd=model["schedules"]
        outside=float(rec["dry_bulb_c"]);wind=float(rec.get("wind_m_s",0.))
        ghi=float(rec.get("ghi_w_m2",0.));dni=float(rec.get("dni_w_m2",0.));dhi=float(rec.get("dhi_w_m2",0.))
        sun=_sun(mid,location,cfg["north_axis_degrees"]) if location is not None else np.array([0.,0.,0.])
        if location is None and dni>0:raise ValueError("Solar direct irradiance requires weather latitude/longitude/timezone.")
        if len(self.normals):
            cos=np.maximum(0.,self.normals@sun) if sun[2]>0 else np.zeros(len(self.normals))
            if self.sky_model=="haydavies":
                if location is None:raise ValueError("Hay-Davies requires weather location")
                circum,dhi=_haydavies_sources(dni,dhi,sun[2],mid.timetuple().tm_yday)
                dni+=circum
            tilt=self.normals[:,2]
            radiation=(dni*cos+dhi*(1+tilt)/2+ghi*cfg["albedo"]*(1-tilt)/2)*self.shade
        else:radiation=np.zeros(0)
        solar=np.zeros(len(self.zones))
        shortwave=np.zeros_like(solar);inward=np.zeros_like(solar);absconv=np.zeros_like(solar)
        incident=np.zeros_like(solar);reflected=np.zeros_like(solar);outward=np.zeros_like(solar)
        beam_trans=np.zeros_like(solar);diffuse_trans=np.zeros_like(solar)
        if self.angular and self.solar_gain:
            ix=self.window_indices
            view=_window_beam_visibility(self,sun) if self.recess else 1.
            beam=view*dni*cos[ix]*self.shade[ix]*self.window_area
            sky=dhi*(1+tilt[ix])/2*self.shade[ix]*self.window_area
            ground=ghi*cfg["albedo"]*(1-tilt[ix])/2*self.shade[ix]*self.window_area
            tt,rr,aa=angular_properties(cos[ix],self.window_t,self.window_r,self.window_clear)
            optical=beam[:,None]*np.column_stack((tt,rr,aa))+sky[:,None]*self.window_sky+ground[:,None]*self.window_ground
            if self.g_tables:self.effective_optics(cos[ix],beam,sky,ground,tt,optical)
            def perzone(v):return np.bincount(self.window_zones,weights=v,minlength=len(self.zones))
            shortwave=perzone(optical[:,0])
            inward=perzone(optical[:,2]*self.window_f)
            absconv=perzone(optical[:,2]*self.window_f*self.window_conv)
            incident=perzone(beam+sky+ground);reflected=perzone(optical[:,1]);outward=perzone(optical[:,2]*(1-self.window_f))
            beam_trans=perzone(view*float(rec.get("dni_w_m2",0.))*cos[ix]*self.shade[ix]*self.window_area*tt);diffuse_trans=shortwave-beam_trans
            solar=shortwave+inward
        else:
            for i,z,f in self.solar_gain:solar[z]+=radiation[i]*f
            shortwave=solar.copy()
        return radiation,solar,shortwave,inward,absconv,incident,reflected,outward,beam_trans,diffuse_trans

    def inputs(self,rec,mid,location,holidays,previous,diagnostics=False):
        model=self.model;cfg=model["config"];sd=model["schedules"]
        outside=float(rec["dry_bulb_c"]);wind=float(rec.get("wind_m_s",0.))
        radiation,solar,shortwave,inward,absconv,incident,reflected,outward,beam_trans,diffuse_trans=self.solar_inputs(rec,mid,location)
        boundary=[]
        ground_temperature=None
        for i,(spec,s) in enumerate(self.boundary_object):
            k=spec["kind"]
            if k=="outdoor":v=outside
            elif k=="ground":
                if ground_temperature is None:
                    ground_temperature=_monthly_ground(cfg["ground_temperature_c"],mid,cfg.get("ground_interpolation","monthly"))
                v=ground_temperature
            elif k=="constant":v=spec["temperature_c"]
            else:
                # Preserve original product order to avoid changing numerical results.
                absorptance,re=self.boundary_solar_factor[i]
                v=outside+absorptance*radiation[self.solar_index[s["id"]]]*re-self.sky_offset[i]
            boundary.append(v)
        gains=np.zeros(len(self.unknown));flows=np.zeros(len(self.zones));internal=np.zeros(len(self.zones));rejected=np.zeros(len(self.zones))
        bands=[];detail=[]
        # Per-timestep cache only: shared schedules have identical date/time,
        # holidays and fallback values for every zone. No persistence or state.
        schedule_cache={}
        def get(key,default=1.):
            tag=(key,default)
            if tag not in schedule_cache:
                schedule_cache[tag]=_schedule(sd,key,mid,holidays,default)
            return schedule_cache[tag]
        for i,z in enumerate(self.zones):
            p=z["program"];a=z["floor_area_m2"];vol=z["volume_m3"]
            people=p.get("people",{});n=people.get("density",0.)*a*get(people.get("occupancy"))
            activity=people.get("activity_w",120.) if people else 0.
            pwr=n*get(people.get("activity"),activity)
            sensible=1-people["latent"] if people.get("latent") is not None else cfg["sensible_people_fraction"]
            qp=pwr*sensible
            lights=p.get("lighting",{});ql=a*lights.get("watts",0.)*get(lights.get("schedule"))
            light_rad=ql*(lights.get("radiant",0.)+lights.get("visible",0.))
            light_conv=ql*(1-lights.get("radiant",0.)-lights.get("visible",0.)-lights.get("return_air",0.))
            eq=p.get("equipment",{});qe=a*eq.get("watts",0.)*get(eq.get("schedule"))
            eq_rad=qe*eq.get("radiant",0.);eq_conv=qe*(1-eq.get("radiant",0.)-eq.get("latent",0.)-eq.get("lost",0.))
            rad=qp*people.get("radiant",0.)+light_rad+eq_rad
            conv=qp*(1-people.get("radiant",0.))+light_conv+eq_conv
            if min(rad,conv,n)<-1e-9:raise ValueError("Invalid sensible gain or negative schedule in "+z["id"])
            total=rad+conv; internal[i]=total
            route=z.get("gain_route",{"scheme":"physical"})
            if route["scheme"]=="5R1C":
                # Reference 50/50 internal gain split; ISO glazing leakage term
                # is explicitly reported as rejected rather than lost silently.
                physical=cfg.get("TPY_gain_split")=="physical"
                q=(rad if physical else .5*total)+solar[i]-absconv[i]
                gains[self.air[i]]+=(conv if physical else .5*total)+absconv[i]
                gains[self.ui[z["mass_node"]]]+=route["mass_fraction"]*q
                gains[self.ui[z["surface_node"]]]+=route["surface_fraction"]*q
                rejected[i]=route["rejected_fraction"]*q
            else:
                gains[self.air[i]]+=conv+absconv[i]
                if cfg.get("solar_model")=="surface":
                    for node,w in self.gain_rad[i]:gains[node]+=w*(rad+inward[i]-absconv[i])
                    for node,w in self.gain_solar[i]:gains[node]+=w*shortwave[i]
                else:
                    for node,w in self.gain_rad[i]:gains[node]+=w*(rad+solar[i]-absconv[i])
            vent=p.get("ventilation",{});infil=p.get("infiltration",{})
            person_basis=vent.get("person_basis","scheduled")
            if person_basis not in ("scheduled","design"):raise ValueError("Invalid ventilation person_basis: "+str(person_basis))
            vent_people=n if person_basis=="scheduled" else people.get("density",0.)*a
            rates=[vent.get("per_person",0.)*vent_people,vent.get("per_area",0.)*a,vent.get("per_zone",0.),vent.get("ach",0.)*vol/3600]
            met=str(vent.get("method","Sum")).lower()
            if met not in ("sum","maximum","max"):raise ValueError("Unsupported outdoor air method: "+met)
            outdoor=(max(rates) if met!="sum" else sum(rates))*get(vent.get("schedule"))
            c0,c1,c2,c3=infil.get("coefficients",[1.,0.,0.,0.])
            inf=infil.get("flow",0.)*z.get("exposed_area_m2",0.)*get(infil.get("schedule"))*max(0.,c0+c1*abs(previous[self.air[i]]-outside)+c2*wind+c3*wind**2)
            flows[i]=_AIR*(outdoor*(1-cfg.get("heat_recovery_efficiency",0.))+inf)
            if diagnostics:detail.append(dict(people_count=float(n),ventilation_people_count=float(vent_people),
                people_sensible_w=float(qp),lighting_sensible_w=float(light_rad+light_conv),
                equipment_sensible_w=float(eq_rad+eq_conv),internal_radiant_w=float(rad),
                internal_convective_w=float(conv),ventilation_m3_s=float(outdoor),infiltration_m3_s=float(inf),
                ventilation_effective_m3_s=float(outdoor*(1-cfg.get("heat_recovery_efficiency",0.)))))
            if diagnostics and self.angular:
                detail[-1].update(transmitted_solar_w=float(shortwave[i]),inward_absorbed_solar_w=float(inward[i]),
                    glazing_incident_solar_w=float(incident[i]),glazing_reflected_solar_w=float(reflected[i]),
                    glazing_outward_absorbed_solar_w=float(outward[i]),glazing_absorbed_convective_w=float(absconv[i]),
                    transmitted_beam_solar_w=float(beam_trans[i]),transmitted_diffuse_solar_w=float(diffuse_trans[i]),
                    glazing_optical_balance_residual_w=float(incident[i]-reflected[i]-outward[i]-solar[i]))
            if z["conditioning"]["mode"]=="unconditioned":bands.append(None)
            else:
                lo=get(z.get("heating_schedule"),z["conditioning"]["heating"])
                hi=get(z.get("cooling_schedule"),z["conditioning"]["cooling"])
                if lo>hi:raise ValueError("Invalid scheduled thermostat deadband.")
                bands.append((lo,hi,z.get("max_heating_w"),z.get("max_cooling_w")))
        g=self.g0.copy()
        for edge,zone in self.dynamic:g[edge]=flows[zone]
        return np.asarray(boundary),g,gains,bands,internal,solar,rejected,detail


def _solve(A,rhs,network,bands):
    """Simultaneous active-set ideal-air thermostat solution.

    Enforce free-floating or deadband-complementarity conditions, with optional
    finite rate limits. Algebraic air nodes are solved with the dynamic nodes.
    """
    n=len(rhs)
    active={};limited={};controlled={int(node):band for node,band in zip(network.air,bands) if band is not None}
    for _ in range(4*len(controlled)+12):
        b=rhs.copy()
        for k,(q,mode) in limited.items():b[k]+=q
        fixed=np.array(sorted(active),int)
        free=np.ones(n,dtype=bool);free[fixed]=False
        t=np.empty(n);t[fixed]=[active[k][0] for k in fixed]
        if free.any():
            v=b[free]-(A[free][:,fixed]@t[fixed] if len(fixed) else 0.)
            try:t[free]=splu(A[free][:,free].tocsc()).solve(v)
            except RuntimeError as exc:raise ValueError("Singular thermal network; check isolated nodes and capacities.") from exc
        if not np.isfinite(t).all():raise ValueError("Nonfinite thermal solution.")
        q=A@t-rhs
        change=False
        for k,band in controlled.items():
            lo,hi,hmax,cmax=band
            if k in active:
                _,mode=active[k]
                if (mode=="heat" and q[k]<-1e-7) or (mode=="cool" and q[k]>1e-7):
                    active.pop(k);change=True
                elif mode=="heat" and hmax is not None and q[k]>hmax+1e-7:
                    active.pop(k);limited[k]=(hmax,"heat");change=True
                elif mode=="cool" and cmax is not None and q[k]<-cmax-1e-7:
                    active.pop(k);limited[k]=(-cmax,"cool");change=True
            elif k in limited:
                # A different zone may make the previous rate limit unnecessary.
                if (limited[k][1]=="heat" and t[k]>lo+1e-7) or (limited[k][1]=="cool" and t[k]<hi-1e-7):
                    limited.pop(k);change=True
            elif t[k]<lo-1e-8:active[k]=(lo,"heat");change=True
            elif t[k]>hi+1e-8:active[k]=(hi,"cool");change=True
        if not change:
            hvac=np.zeros(n)
            for k in controlled:hvac[k]=q[k] if k in active else limited.get(k,(0.,None))[0]
            residual=A@t-rhs-hvac
            return t,hvac,float(np.max(np.abs(residual))),float(np.sum(residual))
    raise RuntimeError("Thermostat active set did not converge.")


class _IndependentSolver:
    """Exact Schur elimination of non-air states for independent components.

    For A = [[a, F], [E, D]], solve D*y = rhs_nonair once per step
    and cache w = -D^-1 E (one column per connected component).
    The air equation is scalar per component; solve thermostat bounds and power
    limits simultaneously with the storage/surface states. Only boundary-to-air
    conductances may vary. Never remove physical edges or alter integration.
    """
    @classmethod
    def prepare(cls, net, cd):
        if any(e.get("directed") for e in net.edges):
            return None,"directed airflow requires general sparse solve"
        air=net.air
        if len(set(air))!=len(air):
            return None,"air nodes are not unique"
        airpos={int(u):i for i,u in enumerate(air)}
        dynamic=[]
        for edge,zone in net.dynamic:
            e=net.edges[edge];a,b=e["source"],e["target"]
            if b in net.bi:a,b=b,a
            if a not in net.bi or b not in net.ui or net.ui[b] not in airpos:
                return None,"dynamic conductance is not boundary-to-air"
            dynamic.append((edge,airpos[net.ui[b]],net.bi[a],zone))
        g0=net.g0.copy()
        if dynamic:g0[[d[0] for d in dynamic]]=0.
        L,B=net.matrices(g0)
        A=(L+sparse.diags(cd)).tocsr()
        A.eliminate_zeros()
        count,labels=sparse.csgraph.connected_components(A,directed=False)
        coupled=bool(np.any(np.bincount(labels[air],minlength=count)>1))
        if coupled and (len(air)>256 or len(air)*len(cd)>2000000):
            return None,"coupled reduction exceeds dense workspace limit"
        nonair=np.setdiff1d(np.arange(len(cd)),air)
        air_map=np.full(count,len(air),int);air_map[labels[air]]=np.arange(len(air))
        try:
            factor=splu(A[nonair][:,nonair].tocsc()) if len(nonair) else None
        except RuntimeError:
            return None,"static non-air block is singular"
        E=A[nonair][:,air];F=A[air][:,nonair]
        # Every non-air row belongs to at most one air component.
        w=factor.solve(-np.asarray(E.sum(axis=1)).ravel()) if factor else np.empty(0)
        schur=A.diagonal()[air]+F@w
        if not np.isfinite(w).all() or not np.isfinite(schur).all():
            return None,"nonfinite matrix reduction"
        obj=cls()
        obj.A=A;obj.B=B;obj.cd=cd;obj.air=air;obj.nonair=nonair
        obj.factor=factor;obj.F=F;obj.w=w;obj.air_map=air_map[labels[nonair]]
        obj.schur=schur;obj.g0=g0;obj.nz=len(air)
        obj.de,obj.da,obj.db,obj.dz=(np.asarray(x,int) for x in zip(*dynamic)) if dynamic else (np.empty(0,int),)*4
        obj.component_count=count
        obj.coupled=coupled
        if coupled:
            # Preserve every interzone link, including shared storage states.
            obj.response=factor.solve(-E.toarray()) if factor else np.empty((0,len(air)))
            obj.reduced=A[air][:,air].toarray()+F@obj.response
            if not np.isfinite(obj.reduced).all():return None,"ill-conditioned coupled reduction"
        return obj,"one or zero air nodes per finite-node component"

    def solve(self,net,previous,bt,gain,flow,bands):
        nz=self.nz
        dyn=flow[self.dz]
        delta=np.bincount(self.da,weights=dyn,minlength=nz)
        rhs=self.cd*previous+self.B@bt+gain
        rhs[self.air]+=np.bincount(self.da,weights=dyn*bt[self.db],minlength=nz)
        S=self.schur+delta
        # Fall back on the original equations for numerical pathologies rather
        # than clipping conductances or silently correcting a singular matrix.
        def reference():
            g=self.g0.copy();g[self.de]=dyn
            L,B=net.matrices(g)
            legacy_bands=[None if not np.isfinite(lo) else
                (lo,hi,None if np.isinf(h) else h,None if np.isinf(c) else c)
                for lo,hi,h,c in bands.T]
            return (*_solve((L+sparse.diags(self.cd)).tocsr(),self.cd*previous+B@bt+gain,net,legacy_bands),True)
        if np.any(S<=0.) or not np.isfinite(S).all():return reference()
        y=self.factor.solve(rhs[self.nonair]) if self.factor else np.empty(0)
        if self.coupled:
            K=self.reduced.copy()
            K.flat[::nz+1]+=delta
            b=rhs[self.air]-self.F@y
            lo,hi,hmax,cmax=bands
            # Active constraints are solved simultaneously. Recompute all
            # multipliers and release any constraint with the wrong sign.
            mode=np.zeros(nz,dtype=np.int8)
            for _ in range(4*nz+12):
                fixed=np.abs(mode)==1
                free=~fixed
                ta=np.where(mode==1,lo,np.where(mode==-1,hi,0.))
                q=np.where(mode==2,hmax,np.where(mode==-2,-cmax,0.))
                try:
                    if not fixed.any():ta=np.linalg.solve(K,b+q)
                    elif free.any():
                        ta[free]=np.linalg.solve(K[np.ix_(free,free)],(b+q-K@ta)[free])
                except np.linalg.LinAlgError:return reference()
                q[fixed]=(K@ta-b)[fixed]
                new=mode.copy()
                new[(mode==0)&(ta<lo-1e-8)]=1
                new[(mode==0)&(ta>hi+1e-8)]=-1
                new[(mode==1)&(q>hmax+1e-7)]=2
                new[(mode==-1)&(q<-cmax-1e-7)]=-2
                new[((mode==1)&(q< -1e-7))|((mode==-1)&(q>1e-7))|
                    ((mode==2)&(ta>lo+1e-7))|((mode==-2)&(ta<hi-1e-7))]=0
                if np.array_equal(mode,new):break
                mode=new
            else:return reference()
            temp=np.empty_like(rhs);temp[self.air]=ta
            temp[self.nonair]=y+np.einsum("ij,j->i",self.response,ta)
            hvac=np.zeros_like(rhs);hvac[self.air]=q
            residual=self.A@temp-rhs-hvac
            residual[self.air]+=delta*ta
            err=float(np.max(np.abs(residual)))
            if not np.isfinite(err) or err>1e-5:return reference()
            return temp,hvac,err,float(residual.sum()),False
        free=(rhs[self.air]-self.F@y)/S
        lo,hi,hmax,cmax=bands
        target=np.where(free<lo-1e-8,lo,np.where(free>hi+1e-8,hi,free))
        q=(target-free)*S
        limited=(q>hmax+1e-7)|(q<-cmax-1e-7)
        q=np.where(limited,np.clip(q,-cmax,hmax),q)
        ta=np.where(limited,free+q/S,target)
        temp=np.empty_like(rhs);temp[self.air]=ta
        temp[self.nonair]=y+self.w*np.append(ta,0.)[self.air_map]
        hvac=np.zeros_like(rhs);hvac[self.air]=q
        residual=self.A@temp-rhs-hvac
        residual[self.air]+=delta*ta
        err=float(np.max(np.abs(residual)))
        if not np.isfinite(temp).all() or not np.isfinite(hvac).all() or not math.isfinite(err) or err>1e-5:
            return reference()
        return temp,hvac,err,float(residual.sum()),False


class _CompiledForcing:
    """Cache schedule-dependent loads per local weekly/holiday profile.

    The schedule law uses weekday, holiday and clock time only. Temperature-
    and wind-dependent infiltration, sun, and ground are evaluated each step.
    Cache is bounded and local to a run. No weather or schedule is resampled.
    """
    def __init__(self,net,location,holidays):
        self.net=net;self.cfg=net.model["config"];self.sd=net.model["schedules"]
        self.location=location;self.holidays=set(holidays or []);self.cache={}
        self.nz=len(net.zones);self.nn=len(net.unknown)
        kinds=[s["kind"] for s,_ in net.boundary_object]
        self.out=np.array([i for i,k in enumerate(kinds) if k=="outdoor"],int)
        self.ground=np.array([i for i,k in enumerate(kinds) if k=="ground"],int)
        self.sol=np.array([i for i,k in enumerate(kinds) if k=="sol_air"],int)
        self.solidx=np.array([net.solar_index[net.boundary_object[i][1]["id"]] for i in self.sol],int)
        factors=np.asarray(net.boundary_solar_factor).reshape(-1,2)
        self.absorptance=factors[self.sol,0];self.re=factors[self.sol,1]
        self.bt=np.array([s["temperature_c"] if k=="constant" else 0. for k,(s,_) in zip(kinds,net.boundary_object)])
        self.iso=np.array([i for i,z in enumerate(net.zones) if z.get("gain_route",{}).get("scheme")=="5R1C"],int)
        self.phys=np.array([i for i in range(self.nz) if i not in set(self.iso)],int)
        self.mass=np.array([net.ui[net.zones[i]["mass_node"]] for i in self.iso],int)
        self.surface=np.array([net.ui[net.zones[i]["surface_node"]] for i in self.iso],int)
        self.fractions=np.array([[net.zones[i]["gain_route"][k] for i in self.iso] for k in ("mass_fraction","surface_fraction","rejected_fraction")])
        def indices(routes,selected):
            pairs=[(node,i,w) for i in selected for node,w in routes[i]]
            if not pairs:return np.empty(0,int),np.empty(0,int),np.empty(0)
            n,z,w=zip(*pairs);return np.asarray(n,int),np.asarray(z,int),np.asarray(w,float)
        self.rn,self.rz,self.rw=indices(net.gain_rad,self.phys)
        self.sn,self.sz,self.sw=indices(net.gain_solar,self.phys)
        self.tn,self.tz,self.tw=indices(net.gain_rad,range(self.nz))
        self.infil_coeff=np.array([z["program"].get("infiltration",{}).get("coefficients",[1.,0.,0.,0.]) for z in net.zones],float).T
        if self.infil_coeff.shape!=(4,self.nz):raise ValueError("Invalid infiltration coefficients.")

    def schedule_loads(self,mid):
        holiday=mid.date().isoformat() in self.holidays or mid.strftime("%m-%d") in self.holidays
        tag=(holiday,mid.weekday(),mid.hour,mid.minute,mid.second)
        if tag in self.cache:return self.cache[tag]
        cfg=self.cfg;sd=self.sd
        rad=[];conv=[];vent=[];inf=[];bands=[]
        schedule_cache={}
        def get(key,default=1.):
            tag=(key,default)
            if tag not in schedule_cache:schedule_cache[tag]=_schedule(sd,key,mid,self.holidays,default)
            return schedule_cache[tag]
        for z in self.net.zones:
            p=z["program"];a=z["floor_area_m2"];vol=z["volume_m3"]
            people=p.get("people",{});n=people.get("density",0.)*a*get(people.get("occupancy"))
            activity=people.get("activity_w",120.) if people else 0.
            pwr=n*get(people.get("activity"),activity)
            sensible=1-people["latent"] if people.get("latent") is not None else cfg["sensible_people_fraction"]
            qp=pwr*sensible
            lights=p.get("lighting",{});ql=a*lights.get("watts",0.)*get(lights.get("schedule"))
            light_rad=ql*(lights.get("radiant",0.)+lights.get("visible",0.))
            light_conv=ql*(1-lights.get("radiant",0.)-lights.get("visible",0.)-lights.get("return_air",0.))
            eq=p.get("equipment",{});qe=a*eq.get("watts",0.)*get(eq.get("schedule"))
            eq_rad=qe*eq.get("radiant",0.);eq_conv=qe*(1-eq.get("radiant",0.)-eq.get("latent",0.)-eq.get("lost",0.))
            r=qp*people.get("radiant",0.)+light_rad+eq_rad
            c=qp*(1-people.get("radiant",0.))+light_conv+eq_conv
            if min(r,c,n)<-1e-9:raise ValueError("Invalid sensible gain or negative schedule in "+z["id"])
            rad.append(r);conv.append(c)
            v=p.get("ventilation",{});i=p.get("infiltration",{})
            person_basis=v.get("person_basis","scheduled")
            vent_people=n if person_basis=="scheduled" else people.get("density",0.)*a
            rates=[v.get("per_person",0.)*vent_people,v.get("per_area",0.)*a,v.get("per_zone",0.),v.get("ach",0.)*vol/3600]
            met=str(v.get("method","Sum")).lower()
            if met not in ("sum","maximum","max"):raise ValueError("Unsupported outdoor air method: "+met)
            outdoor=(max(rates) if met!="sum" else sum(rates))*get(v.get("schedule"))
            vent.append(outdoor*(1-cfg.get("heat_recovery_efficiency",0.)))
            inf.append(i.get("flow",0.)*z.get("exposed_area_m2",0.)*get(i.get("schedule")))
            if z["conditioning"]["mode"]=="unconditioned":bands.append((-np.inf,np.inf,np.inf,np.inf))
            else:
                lo=get(z.get("heating_schedule"),z["conditioning"]["heating"])
                hi=get(z.get("cooling_schedule"),z["conditioning"]["cooling"])
                if lo>hi:raise ValueError("Invalid scheduled thermostat deadband.")
                h,c=z.get("max_heating_w"),z.get("max_cooling_w")
                if any(v is not None and v<0 for v in (h,c)):raise ValueError("Negative HVAC capacity.")
                bands.append((lo,hi,np.inf if h is None else h,np.inf if c is None else c))
        value=(*map(np.asarray,(rad,conv,vent,inf)),np.asarray(bands).T)
        if len(self.cache)>=4096:self.cache.clear()
        self.cache[tag]=value
        return value

    def inputs(self,rec,mid,previous):
        net=self.net;cfg=self.cfg
        outside=float(rec["dry_bulb_c"]);wind=float(rec.get("wind_m_s",0.))
        radiation,solar,shortwave,inward,absconv,*_=net.solar_inputs(rec,mid,self.location)
        bt=self.bt.copy();bt[self.out]=outside
        if len(self.ground):bt[self.ground]=_monthly_ground(cfg["ground_temperature_c"],mid,cfg.get("ground_interpolation","monthly"))
        bt[self.sol]=outside+self.absorptance*radiation[self.solidx]*self.re-net.sky_offset[self.sol]
        rad,conv,vent,inf,bands=self.schedule_loads(mid)
        total=rad+conv
        a,b,c,d=self.infil_coeff
        flow=_AIR*(vent+inf*np.maximum(0.,a+b*np.abs(previous[net.air]-outside)+c*wind+d*wind**2))
        gain=np.zeros(self.nn);rejected=np.zeros(self.nz)
        i=self.iso
        if len(i):
            physical=cfg.get("TPY_gain_split")=="physical"
            q=(rad[i] if physical else .5*total[i])+solar[i]-absconv[i]
            # np.add.at preserves multiple contributions to a node.
            np.add.at(gain,net.air[i],(conv[i] if physical else .5*total[i])+absconv[i])
            np.add.at(gain,self.mass,self.fractions[0]*q)
            np.add.at(gain,self.surface,self.fractions[1]*q)
            rejected[i]=self.fractions[2]*q
        p=self.phys
        if len(p):
            np.add.at(gain,net.air[p],conv[p]+absconv[p])
            if cfg.get("solar_model")=="surface":
                np.add.at(gain,self.rn,self.rw*(rad+inward-absconv)[self.rz])
                np.add.at(gain,self.sn,self.sw*shortwave[self.sz])
            else:np.add.at(gain,self.rn,self.rw*(rad+solar-absconv)[self.rz])
        return bt,gain,flow,bands,total,solar,rejected,vent


def _sun_many(times,location,north):
    """Vectorised evaluation of the same NOAA-style equations as _sun."""
    import calendar
    hour=np.array([t.hour+t.minute/60+t.second/3600 for t in times])
    day=np.array([t.timetuple().tm_yday for t in times])
    year=np.array([366 if calendar.isleap(t.year) else 365 for t in times])
    gamma=2*np.pi/year*(day-1+(hour-12)/24)
    eq=229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    dec=.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
    lat=math.radians(location["latitude"]);a=math.radians(north)
    ha=np.radians((hour*60+eq+4*location["longitude"]-60*location["timezone"])/4-180)
    east=-np.cos(dec)*np.sin(ha)
    northc=math.cos(lat)*np.sin(dec)-math.sin(lat)*np.cos(dec)*np.cos(ha)
    up=math.sin(lat)*np.sin(dec)+math.cos(lat)*np.cos(dec)*np.cos(ha)
    return np.column_stack((east*math.cos(a)-northc*math.sin(a),east*math.sin(a)+northc*math.cos(a),up))


def _single_zone_trajectory(f,solver,records,times,previous,theta):
    """Optional small-network batch forcing and scalar thermostat recurrence.

    Only one zone, at most eight finite states, and no temperature-dependent
    infiltration. All exogenous forcings are evaluated on the same timestamps.
    No empirical coefficients. Check the original nodal equations afterwards;
    if the batch is ill-conditioned, return None and use the general hot path.
    """
    if f.nz!=1 or f.nn>96 or np.any(f.infil_coeff[1]!=0.):return None
    n=len(times)
    # Bound the batch size, including the surface-by-time optical arrays.
    net=f.net;cfg=f.cfg
    if n*max(f.nn,len(net.normals),len(net.boundary))>2_000_000:return None
    outside=np.array([r["dry_bulb_c"] for r in records],float)
    wind=np.array([r.get("wind_m_s",0.) for r in records],float)
    ghi,dni,dhi=(np.array([r.get(k,0.) for r in records],float) for k in ("ghi_w_m2","dni_w_m2","dhi_w_m2"))
    if f.location is None:
        if np.any(dni>0.):raise ValueError("Solar direct irradiance requires weather latitude/longitude/timezone.")
        sun=np.zeros((n,3))
    else:sun=_sun_many(times,f.location,cfg["north_axis_degrees"])
    cos=np.maximum(0.,sun@net.normals.T);cos[sun[:,2]<=0.]=0.
    if net.sky_model=="haydavies":
        if f.location is None:raise ValueError("Hay-Davies requires weather location")
        circum,dhi=_haydavies_sources(dni,dhi,sun[:,2],[t.timetuple().tm_yday for t in times])
        dni+=circum
    tilt=net.normals[:,2]
    radiation=(dni[:,None]*cos+dhi[:,None]*(1+tilt)/2+ghi[:,None]*cfg["albedo"]*(1-tilt)/2)*net.shade
    solar=np.zeros(n);shortwave=np.zeros(n);inward=np.zeros(n);absconv=np.zeros(n)
    if net.angular and net.solar_gain:
        ix=net.window_indices
        view=_window_beam_visibility(net,sun) if net.recess else 1.
        beam=view*dni[:,None]*cos[:,ix]*net.shade[ix]*net.window_area
        sky=dhi[:,None]*(1+tilt[ix])/2*net.shade[ix]*net.window_area
        ground=ghi[:,None]*cfg["albedo"]*(1-tilt[ix])/2*net.shade[ix]*net.window_area
        tt,rr,aa=angular_properties(cos[:,ix],net.window_t,net.window_r,net.window_clear)
        optical=beam[:,:,None]*np.stack((tt,rr,aa),axis=-1)+sky[:,:,None]*net.window_sky+ground[:,:,None]*net.window_ground
        if net.g_tables:net.effective_optics(cos[:,ix],beam,sky,ground,tt,optical)
        shortwave=optical[:,:,0].sum(axis=1)
        inward=(optical[:,:,2]*net.window_f).sum(axis=1)
        absconv=(optical[:,:,2]*net.window_f*net.window_conv).sum(axis=1)
        solar=shortwave+inward
    else:
        for i,z,w in net.solar_gain:solar+=radiation[:,i]*w
        shortwave=solar.copy()
    bt=np.broadcast_to(f.bt,(n,len(f.bt))).copy();bt[:,f.out]=outside[:,None]
    if len(f.ground):
        bt[:,f.ground]=np.asarray([_monthly_ground(cfg["ground_temperature_c"],t,cfg.get("ground_interpolation","monthly")) for t in times])[:,None]
    bt[:,f.sol]=outside[:,None]+f.absorptance*radiation[:,f.solidx]*f.re-net.sky_offset[f.sol]
    profiles=[f.schedule_loads(t) for t in times]
    rad,conv,vent,inf=(np.array([p[i][0] for p in profiles]) for i in range(4))
    bands=np.array([p[4][:,0] for p in profiles])
    a,_,c,d=f.infil_coeff[:,0]
    flow=_AIR*(vent+inf*np.maximum(0.,a+c*wind+d*wind**2))
    total=rad+conv;gain=np.zeros((n,f.nn));rejected=np.zeros(n)
    if len(f.iso):
        physical=cfg.get("TPY_gain_split")=="physical"
        q=(rad if physical else .5*total)+solar-absconv
        gain[:,net.air[0]]+=(conv if physical else .5*total)+absconv
        gain[:,f.mass[0]]+=f.fractions[0,0]*q
        gain[:,f.surface[0]]+=f.fractions[1,0]*q
        rejected=f.fractions[2,0]*q
    else:
        gain[:,net.air[0]]+=conv+absconv
        if cfg.get("solar_model")=="surface":
            for node,w in zip(f.rn,f.rw):gain[:,node]+=w*(rad+inward-absconv)
            for node,w in zip(f.sn,f.sw):gain[:,node]+=w*shortwave
        else:
            for node,w in zip(f.rn,f.rw):gain[:,node]+=w*(rad+solar-absconv)
    rhs=(solver.B@bt.T).T+gain
    delta=flow*len(solver.de)
    rhs[:,solver.air[0]]+=(flow[:,None]*bt[:,solver.db]).sum(axis=1)
    S=solver.schur[0]+delta
    if np.any(S<=0.) or not np.isfinite(S).all():return None
    ai=int(solver.air[0]);ix=solver.nonair;m=len(ix)
    if m:
        Dinv=solver.factor.solve(np.eye(m))
        H=Dinv*solver.cd[ix]
        y0=rhs[:,ix]@Dinv.T
        F=solver.F.toarray()[0];num=rhs[:,ai]-y0@F
        coeff=-F@H
    else:
        H=np.empty((0,0));y0=np.empty((n,0));num=rhs[:,ai];coeff=np.empty(0)
    # Precompute all scalar coefficients in Python form, avoiding small NumPy
    # operations and allocations for every hour of a single-room simulation.
    H=H.tolist();coeff=coeff.tolist();w=solver.w.tolist()
    state=previous.tolist();prev_air=state[ai];state=[state[i] for i in ix]
    cd_air=float(solver.cd[ai]);dynamic_air=bool(net.cap[ai]>0)
    dynamic=[bool(net.cap[i]>0) for i in ix]
    results=np.empty((n,f.nn));endstates=np.empty_like(results);loads=np.empty(n)
    # Nodes with no air in their component have zero response w. Eligibility
    # still permits their storage trajectory, as in the general Schur path.
    if m>7:
        H=np.asarray(H);coeff=np.asarray(coeff);w=np.asarray(w);state=np.asarray(state);dynamic=np.asarray(dynamic)
        for k,(base,den,(lo,hi,hmax,cmax),yb) in enumerate(zip(num,S,bands,y0)):
            free=(base+cd_air*prev_air+coeff@state)/den
            target=lo if free<lo-1e-8 else hi if free>hi+1e-8 else free
            q=(target-free)*den
            if q>hmax+1e-7:q=hmax;target=free+q/den
            elif q<-cmax-1e-7:q=-cmax;target=free+q/den
            y=yb+H@state+w*target
            results[k,ai]=target;results[k,ix]=y;loads[k]=q
            prev_air=(target-(1-theta)*prev_air)/theta if dynamic_air else target
            state=y if theta==1. else np.where(dynamic,(y-(1-theta)*state)/theta,y)
            endstates[k,ai]=prev_air;endstates[k,ix]=state
    elif m==2:
        x0,x1=state;h00,h01=H[0];h10,h11=H[1];c0,c1=coeff;w0,w1=w
        i0,i1=ix.tolist();d0,d1=dynamic
        for k,(base,den,(lo,hi,hmax,cmax),(b0,b1)) in enumerate(zip(num.tolist(),S.tolist(),bands.tolist(),y0.tolist())):
            free=(base+cd_air*prev_air+c0*x0+c1*x1)/den
            target=lo if free<lo-1e-8 else hi if free>hi+1e-8 else free
            q=(target-free)*den
            if q>hmax+1e-7:q=hmax;target=free+q/den
            elif q<-cmax-1e-7:q=-cmax;target=free+q/den
            y1=b1+h10*x0+h11*x1+w1*target
            y0k=b0+h00*x0+h01*x1+w0*target
            results[k,ai]=target;results[k,i0]=y0k;results[k,i1]=y1;loads[k]=q
            prev_air=(target-(1-theta)*prev_air)/theta if dynamic_air else target
            x0=(y0k-(1-theta)*x0)/theta if d0 else y0k
            x1=(y1-(1-theta)*x1)/theta if d1 else y1
            endstates[k,ai]=prev_air;endstates[k,i0]=x0;endstates[k,i1]=x1
    else:
        for k,(base,den,band,ybase) in enumerate(zip(num.tolist(),S.tolist(),bands.tolist(),y0.tolist())):
            free=(base+cd_air*prev_air+sum(c*x for c,x in zip(coeff,state)))/den
            lo,hi,hmax,cmax=band
            target=lo if free<lo-1e-8 else hi if free>hi+1e-8 else free
            q=(target-free)*den
            if q>hmax+1e-7:q=hmax;target=free+q/den
            elif q<-cmax-1e-7:q=-cmax;target=free+q/den
            y=[b+sum(c*x for c,x in zip(row,state))+wi*target for b,row,wi in zip(ybase,H,w)]
            results[k,ai]=target;results[k,ix]=y;loads[k]=q
            prev_air=(target-(1-theta)*prev_air)/theta if dynamic_air else target
            state=[(x-(1-theta)*p)/theta if d else x for x,p,d in zip(y,state,dynamic)]
            endstates[k,ai]=prev_air;endstates[k,ix]=state
    prior=np.vstack((previous,endstates[:-1]))
    residual=(solver.A@results.T).T-rhs-solver.cd*prior
    residual[:,ai]+=delta*results[:,ai]-loads
    if not np.isfinite(results).all() or not np.isfinite(residual).all() or np.max(np.abs(residual))>1e-5:return None
    return results,loads,total,solar,rejected,vent,bands,outside,endstates[-1],residual


def _run_independent(model,net,solver,weather,times,timestep,sub,warmup_days,holidays,
                     previous,theta,store_every,overheating_temp,underheating_temp):
    """Compact NumPy storage; return exactly the legacy list/dictionary schema."""
    records=weather["records"];loc=weather.get("location")
    if loc is not None:
        for key,limit in (("latitude",90),("longitude",180),("timezone",14)):_num(loc[key],key,-limit,limit)
    f=_CompiledForcing(net,loc,holidays)
    nz=len(net.zones);steps=len(records)*sub;nstore=(steps+store_every-1)//store_every
    keys=("air_c","radiant_c","operative_c","heating_w","cooling_w","internal_gains_w","solar_gains_w",
          "rejected_gains_w","unmet_heating_c","unmet_cooling_c","supply_heating_w","supply_cooling_w",
          "zone_heating_proxy_w","zone_cooling_proxy_w","ventilation_heating_transfer_w","ventilation_cooling_transfer_w")
    load_keys=keys[10:];bkeys=("heating_w","cooling_w","internal_gains_w","solar_gains_w")+load_keys
    energy_keys=("heating_kwh","cooling_kwh","internal_gains_kwh","solar_gains_kwh")+tuple(k[:-2]+"_kwh" for k in load_keys)
    peak_keys=("peak_heating_w","peak_cooling_w")+tuple("peak_"+k for k in load_keys)
    # Preallocated contiguous numeric series avoid millions of Python objects
    # and the recursive JSON traversal; convert once at the API boundary.
    values=np.empty((len(keys),nz,nstore));bvalues=np.empty((len(bkeys),nstore))
    energies=np.zeros((len(energy_keys),nz));peaks=np.zeros((len(peak_keys),nz))
    comfort=np.zeros((2,nz));benergies=np.zeros(len(load_keys));bpeaks=np.zeros(len(bkeys))
    timestamps=[];maxres=balance_wh=0.;fallback_steps=0
    dynamic=net.cap>0;scale=timestep/3.6e6;hour=timestep/3600.
    half=dt.timedelta(seconds=timestep/2)
    def step(rec,t,index=None):
        nonlocal previous,maxres,balance_wh,fallback_steps
        mid=t+half
        if f.cfg.get("TPY_repeat_december") and mid.year==2008 and mid.month==12:mid=mid.replace(year=2009)
        bt,gain,flow,bands,internal,solar,rejected,vent=f.inputs(rec,mid,previous)
        temp,hvac,err,balance,fallback=solver.solve(net,previous,bt,gain,flow,bands)
        fallback_steps+=int(fallback)
        if theta==1.:previous=temp
        else:
            nxt=temp.copy();nxt[dynamic]=(temp[dynamic]-(1-theta)*previous[dynamic])/theta;previous=nxt
        if index is None:return
        maxres=max(maxres,err);balance_wh+=abs(balance)*hour
        air=temp[net.air];rad=np.bincount(f.tz,weights=temp[f.tn]*f.tw,minlength=nz)
        q=hvac[net.air];heat=np.maximum(q,0.);cool=np.maximum(-q,0.)
        v=_AIR*vent*(air-float(rec["dry_bulb_c"]));zone_net=q-v
        loads=np.stack((heat,cool,np.maximum(zone_net,0.),np.maximum(-zone_net,0.),np.maximum(v,0.),np.maximum(-v,0.)))
        integrated=np.vstack((heat,cool,internal,solar,loads));energies[:]+=integrated*scale
        np.maximum(peaks,np.vstack((heat,cool,loads)),out=peaks)
        comfort[0]+=np.maximum(air-overheating_temp,0.)*hour
        comfort[1]+=np.maximum(underheating_temp-air,0.)*hour
        b=np.r_[heat.sum(),cool.sum(),internal.sum(),solar.sum(),loads.sum(axis=1)]
        benergies[:]+=b[4:]*scale;np.maximum(bpeaks,b,out=bpeaks)
        if index%store_every==0:
            j=index//store_every
            timestamps.append(t.isoformat())
            values[:,:,j]=np.vstack((air,rad,.5*(air+rad),heat,cool,internal,solar,rejected,
                                     np.maximum(bands[0]-air,0.),np.maximum(air-bands[1],0.),loads))
            bvalues[:,j]=b
    warm_count=min(len(records),max(1,int(86400//weather.get("interval_seconds",3600))))
    batch=None
    if nz==1 and f.nn<=96 and f.infil_coeff[1,0]==0.:
        sequence_count=(warm_count*warmup_days+len(records))*sub
        if sequence_count*max(1,len(net.normals),len(net.boundary))<=2_000_000:
            sequence=list(zip(records[:warm_count],times[:warm_count]))*warmup_days+list(zip(records,times))
            expanded=[(rec,t+dt.timedelta(seconds=j*timestep)) for rec,t in sequence for j in range(sub)]
            mids=[t+half for _,t in expanded]
            if f.cfg.get("TPY_repeat_december"):mids=[t.replace(year=2009) if t.year==2008 and t.month==12 else t for t in mids]
            batch=_single_zone_trajectory(f,solver,[r for r,_ in expanded],mids,previous,theta)
    if batch is None:
        for _ in range(warmup_days):
            for rec,t in zip(records[:warm_count],times[:warm_count]):
                for j in range(sub):step(rec,t+dt.timedelta(seconds=j*timestep))
        for i,(rec,t) in enumerate(zip(records,times)):
            for j in range(sub):step(rec,t+dt.timedelta(seconds=j*timestep),i*sub+j)
    else:
        temp,q,internal,solar,rejected,vent,bands,outside,previous,residual=batch
        offset=warm_count*warmup_days*sub
        temp,q,internal,solar,rejected,vent,bands,outside,residual=(x[offset:] for x in (temp,q,internal,solar,rejected,vent,bands,outside,residual))
        maxres=float(np.max(np.abs(residual)));balance_wh=float(np.abs(residual.sum(axis=1)).sum()*hour)
        air=temp[:,net.air[0]];rad=(temp[:,f.tn]*f.tw).sum(axis=1)
        heat=np.maximum(q,0.);cool=np.maximum(-q,0.)
        v=_AIR*vent*(air-outside);zone_net=q-v
        loads=np.stack((heat,cool,np.maximum(zone_net,0.),np.maximum(-zone_net,0.),np.maximum(v,0.),np.maximum(-v,0.)))
        integrated=np.vstack((heat,cool,internal,solar,loads))
        energies[:,0]=integrated.sum(axis=1)*scale
        peaks[:,0]=np.vstack((heat,cool,loads)).max(axis=1)
        comfort[:,0]=[np.maximum(air-overheating_temp,0.).sum()*hour,np.maximum(underheating_temp-air,0.).sum()*hour]
        b=np.vstack((heat,cool,internal,solar,loads));benergies[:]=loads.sum(axis=1)*scale;bpeaks[:]=b.max(axis=1)
        values[:,0,:]=np.vstack((air,rad,.5*(air+rad),heat,cool,internal,solar,rejected,
                                  np.maximum(bands[:,0]-air,0.),np.maximum(air-bands[:,1],0.),loads))[:,::store_every]
        bvalues[:]=b[:,::store_every]
        timestamps=[t.isoformat() for _,t in expanded[offset::store_every]]
    zone_series={z["id"]:{k:values[m,i].tolist() for m,k in enumerate(keys)} for i,z in enumerate(net.zones)}
    summary={}
    for i,z in enumerate(net.zones):
        summary[z["id"]]={**dict(zip(energy_keys,energies[:,i].tolist())),**dict(zip(peak_keys,peaks[:,i].tolist())),
                          "overheating_degree_hours":float(comfort[0,i]),"underheating_degree_hours":float(comfort[1,i])}
    area=sum(z["floor_area_m2"] for z in net.zones if z.get("count_floor_area",True))
    h=sum(a["heating_kwh"] for a in summary.values());c=sum(a["cooling_kwh"] for a in summary.values())
    building={"heating_kwh":h,"cooling_kwh":c,"heating_kwh_m2":h/area if area else None,"cooling_kwh_m2":c/area if area else None,
              "floor_area_m2":area,"peak_heating_w":float(bpeaks[0]),"peak_cooling_w":float(bpeaks[1]),
              "series":dict(zip(bkeys,bvalues.tolist()))}
    building.update(dict(zip((k[:-2]+"_kwh" for k in load_keys),benergies.tolist())))
    building.update(dict(zip(("peak_"+k for k in load_keys),bpeaks[4:].tolist())))
    return {"schema":"TPY_ThermalResults","schema_version":1,"method":model["method"],"model_hash":_hash(model),
        "timestamps":timestamps,"timestep_seconds":timestep,"store_every":store_every,"zones":zone_series,
        "zone_summary":summary,"building":building,
        "diagnostics":{"max_nodal_balance_residual_w":maxres,"accumulated_absolute_balance_residual_wh":balance_wh,
                       "overheating_threshold_c":overheating_temp,"underheating_threshold_c":underheating_temp,
                       "simulated_steps":steps,"warmup_repetitions":warmup_days,
                       "temperature_basis":f"integration evaluation, theta={theta}",
                       "edge_flow_basis":"signed source-to-target heat exchange; directed airflow uses enthalpy relative to 0 C",
                       "solver_strategy":"coupled_schur" if solver.coupled else "independent_schur",
                       "solver_reason":"multiple room air nodes in a finite component" if solver.coupled else "one or zero air nodes per finite-node component",
                       "sparse_fallback_steps":fallback_steps,"finite_components":solver.component_count,
                       "single_zone_batch":batch is not None},
        "final_temperatures_c":dict(zip(net.unknown_ids,previous.tolist())),
        "load_basis":{"supply":"Legacy heating_w/cooling_w aliases; ideal sensible net HVAC balance including modeled mechanical OA.",
          "zone_proxy":"Algebraic net supply minus signed mechanical OA sensible demand, split per zone before summation. Not a simulated zone coil output.",
          "ventilation_transfer":"Signed effective mechanical OA sensible demand split into positive heating/cooling transfer; not actual coil consumption.",
          "identity":"supply heating - supply cooling = zone proxy heating - zone proxy cooling + ventilation heating transfer - ventilation cooling transfer"}}


def _run(model,weather,timestep,warmup_days,holidays,include_nodes,include_edges,initial,store_every,overheating_temp,underheating_temp,include_diagnostics=False,solver="auto"):
    if solver not in ("auto","reference"):raise ValueError("solver must be auto or reference.")
    overheating_temp=_num(overheating_temp,"overheating threshold");underheating_temp=_num(underheating_temp,"underheating threshold")
    if underheating_temp>=overheating_temp:raise ValueError("Invalid comfort thresholds.")
    timestep=_num(timestep,"timestep",1.);interval=_num(weather.get("interval_seconds",3600),"weather interval",1.)
    if interval%timestep or int(timestep)!=timestep:raise ValueError("Integer timestep must divide the weather interval.")
    sub=int(interval/timestep)
    if not isinstance(warmup_days,int) or warmup_days<0 or not isinstance(store_every,int) or store_every<1:raise ValueError("Invalid warmupDays/storeEvery.")
    records=weather["records"]
    if not records:raise ValueError("Weather records are empty.")
    times=[dt.datetime.fromisoformat(str(r["timestamp"])) for r in records]
    if any(t.tzinfo is not None for t in times):raise ValueError("Weather timestamps must use naive local standard time.")
    if any((b-a).total_seconds()!=interval for a,b in zip(times,times[1:])):raise ValueError("Weather must have regular consecutive timestamps.")
    for r in records:
        _num(r["dry_bulb_c"],"dry bulb",-100.,100.)
        for key in ("ghi_w_m2","dni_w_m2","dhi_w_m2","wind_m_s"):_num(r.get(key,0.),key,0.)
    net=_Network(model);cfg=model["config"];theta=_num(cfg.get("theta",1.),"integration theta",.5,1.)
    previous=np.array([initial.get(n["id"],n["initial_temperature_c"]) if initial else n["initial_temperature_c"] for n in net.unknown],float)
    if not np.isfinite(previous).all():raise ValueError("Invalid initial temperature.")
    cd=net.cap/(theta*timestep);diag=sparse.diags(cd)
    # Choose from actual finite-node graph connectivity, not config.coupled.
    # A prescribed boundary shared by many rooms does not couple their states.
    fast=None
    fallback="reference requested" if solver=="reference" else "detailed outputs requested"
    if solver=="auto" and not (include_nodes or include_edges or include_diagnostics):
        fast,fallback=_IndependentSolver.prepare(net,cd)
    if fast is not None:
        return _run_independent(model,net,fast,weather,times,timestep,sub,warmup_days,
                                holidays,previous,theta,store_every,overheating_temp,underheating_temp)
    zone_series={z["id"]:{k:[] for k in ("air_c","radiant_c","operative_c","heating_w","cooling_w","internal_gains_w","solar_gains_w","rejected_gains_w","unmet_heating_c","unmet_cooling_c")} for z in net.zones}
    summary={z["id"]:{"heating_kwh":0.,"cooling_kwh":0.,"peak_heating_w":0.,"peak_cooling_w":0.,"overheating_degree_hours":0.,"underheating_degree_hours":0.,"internal_gains_kwh":0.,"solar_gains_kwh":0.} for z in net.zones}
    building={"heating_w":[],"cooling_w":[],"internal_gains_w":[],"solar_gains_w":[]}
    load_keys=("supply_heating_w","supply_cooling_w","zone_heating_proxy_w","zone_cooling_proxy_w",
               "ventilation_heating_transfer_w","ventilation_cooling_transfer_w")
    load_totals={k[:-2]+"_kwh":0. for k in load_keys}
    load_peaks={k:0. for k in load_keys}
    for k in load_keys:building[k]=[]
    for zid in zone_series:
        for k in load_keys:
            zone_series[zid][k]=[]
            summary[zid][k[:-2]+"_kwh"]=0.
            summary[zid]["peak_"+k]=0.

    timestamps=[];node_series={n["id"]:[] for n in model["nodes"]} if include_nodes else None
    edge_series={e["id"]:[] for e in model["edges"]} if include_edges else None
    maxres=0.;balance_wh=0.;peak_h=peak_c=0.;hset=set(holidays or [])
    component_zones={z["id"]:{} for z in net.zones}
    component_building={};component_integrals={}
    exterior_edges=[]
    if include_diagnostics:
        for i,e in enumerate(net.edges):
            src,dst=e["source"],e["target"]
            if src in net.bi and dst in net.ui:
                exterior_edges.append((i,net.bi[src],net.ui[dst],1))
            elif dst in net.bi and src in net.ui:
                exterior_edges.append((i,net.bi[dst],net.ui[src],-1))
    loc=weather.get("location")
    if loc is not None:
        for key,limit in (("latitude",90),("longitude",180),("timezone",14)):_num(loc[key],key,-limit,limit)
    def step(rec,t,store,account):
        nonlocal previous,maxres,balance_wh,peak_h,peak_c
        mid=t+dt.timedelta(seconds=timestep/2)
        if cfg.get("TPY_repeat_december") and mid.year==2008 and mid.month==12:mid=mid.replace(year=2009)
        bt,g,gain,bands,internal,solar,rejected,detail=net.inputs(rec,mid,loc,hset,previous,account)
        L,B=net.matrices(g);A=(L+diag).tocsr();rhs=cd*previous+B@bt+gain
        temp,hvac,err,balance=_solve(A,rhs,net,bands)
        next_temp=temp.copy()
        dynamic=net.cap>0
        next_temp[dynamic]=(temp[dynamic]-(1-theta)*previous[dynamic])/theta
        storage_w=float(net.cap@(next_temp-previous)/timestep) if include_diagnostics and account else 0.
        previous=next_temp
        if not account:return
        maxres=max(maxres,err);balance_wh+=abs(balance)*timestep/3600
        heat=np.maximum(hvac[net.air],0.);cool=np.maximum(-hvac[net.air],0.)
        peak_h=max(peak_h,float(heat.sum()));peak_c=max(peak_c,float(cool.sum()))
        scale=timestep/3.6e6
        load_values={k:0. for k in load_keys}
        for i,z in enumerate(net.zones):
            zid=z["id"];air=float(temp[net.air[i]]);rad=float(sum(temp[j]*w for j,w in net.gain_rad[i]))
            lo,hi=(bands[i][0],bands[i][1]) if bands[i] else (air,air)
            vals={"air_c":air,"radiant_c":rad,"operative_c":.5*(air+rad),"heating_w":float(heat[i]),"cooling_w":float(cool[i]),
                  "internal_gains_w":float(internal[i]),"solar_gains_w":float(solar[i]),"rejected_gains_w":float(rejected[i]),
                  "unmet_heating_c":max(0.,lo-air),"unmet_cooling_c":max(0.,air-hi)}
            d=detail[i]
            outdoor=float(rec["dry_bulb_c"])
            vent_demand=_AIR*d["ventilation_effective_m3_s"]*(air-outdoor)
            zone_net=float(heat[i]-cool[i])-vent_demand
            separate=dict(supply_heating_w=float(heat[i]),supply_cooling_w=float(cool[i]),
                zone_heating_proxy_w=max(0.,zone_net),zone_cooling_proxy_w=max(0.,-zone_net),
                ventilation_heating_transfer_w=max(0.,vent_demand),ventilation_cooling_transfer_w=max(0.,-vent_demand))
            vals.update(separate)
            for key,val in separate.items():
                load_values[key]+=val
                summary[zid][key[:-2]+"_kwh"]+=val*scale
                summary[zid]["peak_"+key]=max(summary[zid]["peak_"+key],val)
            if include_diagnostics:
                d.update(heating_setpoint_c=float(bands[i][0]) if bands[i] else None,
                    cooling_setpoint_c=float(bands[i][1]) if bands[i] else None,
                    ventilation_transfer_w=_AIR*d["ventilation_effective_m3_s"]*(outdoor-air),
                    infiltration_transfer_w=_AIR*d["infiltration_m3_s"]*(outdoor-air))
                if store:
                    for key,val in d.items():component_zones[zid].setdefault(key,[]).append(val)
            a=summary[zid];a["heating_kwh"]+=heat[i]*scale;a["cooling_kwh"]+=cool[i]*scale
            a["peak_heating_w"]=max(a["peak_heating_w"],heat[i]);a["peak_cooling_w"]=max(a["peak_cooling_w"],cool[i])
            a["overheating_degree_hours"]+=max(0.,air-overheating_temp)*timestep/3600
            a["underheating_degree_hours"]+=max(0.,underheating_temp-air)*timestep/3600
            a["internal_gains_kwh"]+=internal[i]*scale;a["solar_gains_kwh"]+=solar[i]*scale
            if store:
                for k,v in vals.items():zone_series[zid][k].append(v)
        for key,val in load_values.items():
            load_totals[key[:-2]+"_kwh"]+=val*scale
            load_peaks[key]=max(load_peaks[key],val)
            if store:building[key].append(float(val))
        if include_diagnostics:
            # Positive rates enter the finite thermal graph; internal/interzone
            # conductive transfers cancel on summation. Use actual solved edge
            # fluxes, not UA estimates. Storage uses the true end-state change.
            cb={"outdoor_temperature_c":float(rec["dry_bulb_c"]),
                "hvac_net_w":float(hvac.sum()),"routed_gains_w":float(gain.sum()),
                "storage_change_w":storage_w,"ground_transfer_w":0.,
                "outdoor_envelope_transfer_w":0.,"other_boundary_transfer_w":0.,
                "dynamic_air_transfer_w":0.,"opaque_outdoor_transfer_w":0.,
                "glazing_outdoor_transfer_w":0.,"opening_outdoor_transfer_w":0.,
                "opaque_solair_increment_w":0.}
            for i,b,u,direction in exterior_edges:
                edge=net.edges[i];spec,_=net.boundary_object[b]
                q=g[i]*(bt[b]-temp[u]) if not edge.get("directed") else direction*g[i]*(bt[b] if direction==1 else temp[u])
                key=("dynamic_air_transfer_w" if edge.get("dynamic") else "ground_transfer_w" if spec["kind"]=="ground"
                     else "outdoor_envelope_transfer_w" if spec["kind"] in ("outdoor","sol_air") else "other_boundary_transfer_w")
                cb[key]+=float(q)
                if key=="outdoor_envelope_transfer_w":
                    sid=edge.get("surface_id") or spec.get("surface_id")
                    surf=net.model["surfaces"][net.surface_index[sid]] if sid in net.surface_index else None
                    if surf is not None:
                        typ=surf["construction"]["kind"]
                        subkey={"opaque":"opaque_outdoor_transfer_w","glazing":"glazing_outdoor_transfer_w","air_boundary":"opening_outdoor_transfer_w"}.get(typ)
                        if subkey:cb[subkey]+=float(q)
                    if spec["kind"]=="sol_air" and not edge.get("directed"):
                        cb["opaque_solair_increment_w"]+=float(g[i]*(bt[b]-float(rec["dry_bulb_c"])))
            for key in detail[0] if detail else ():
                if key.endswith("_c"):continue
                cb[key]=sum(d[key] for d in detail)
            cb.update(internal_gains_w=float(internal.sum()),transmitted_solar_w=float(sum(d.get("transmitted_solar_w",solar[i]) for i,d in enumerate(detail))),
                      effective_solar_gain_w=float(solar.sum()),
                      rejected_gains_w=float(rejected.sum()))
            cb["balance_residual_w"]=sum(cb[k] for k in ("hvac_net_w","routed_gains_w","ground_transfer_w",
                "outdoor_envelope_transfer_w","other_boundary_transfer_w","dynamic_air_transfer_w"))-storage_w
            for key,val in cb.items():
                if key.endswith("_w"):
                    label=key[:-2]+"_kwh"
                    component_integrals[label]=component_integrals.get(label,0.)+val*scale
                elif key.endswith("_m3_s"):
                    label=key[:-5]+"_m3"
                    component_integrals[label]=component_integrals.get(label,0.)+val*timestep
                if store:component_building.setdefault(key,[]).append(float(val))
        if store:
            timestamps.append(t.isoformat())
            for k,v in (("heating_w",heat.sum()),("cooling_w",cool.sum()),("internal_gains_w",internal.sum()),("solar_gains_w",solar.sum())):building[k].append(float(v))
            if node_series is not None or edge_series is not None:
                tv={**dict(zip(net.unknown_ids,temp)),**dict(zip(net.boundary_ids,bt))}
                if node_series is not None:
                    for k,v in tv.items():node_series[k].append(float(v))
                if edge_series is not None:
                    for e,h in zip(model["edges"],g):
                        flow=h*(tv[e["source"]] if e.get("directed") else tv[e["source"]]-tv[e["target"]])
                        edge_series[e["id"]].append(float(flow))
    # Repeat the first available 24h (or shorter sequence) to warm storage.
    warm_count=min(len(records),max(1,int(86400//interval)))
    for _ in range(warmup_days):
        for r,t in zip(records[:warm_count],times[:warm_count]):
            for j in range(sub):step(r,t+dt.timedelta(seconds=j*timestep),False,False)
    for i,(r,t) in enumerate(zip(records,times)):
        for j in range(sub):
            index=i*sub+j;step(r,t+dt.timedelta(seconds=j*timestep),index%store_every==0,True)
    area=sum(z["floor_area_m2"] for z in net.zones if z.get("count_floor_area",True))
    h=sum(a["heating_kwh"] for a in summary.values());c=sum(a["cooling_kwh"] for a in summary.values())
    result={"schema":"TPY_ThermalResults","schema_version":1,"method":model["method"],
            "model_hash":_hash(model),"timestamps":timestamps,"timestep_seconds":timestep,"store_every":store_every,
            "zones":zone_series,"zone_summary":summary,"building":{"heating_kwh":h,"cooling_kwh":c,
            "heating_kwh_m2":h/area if area else None,"cooling_kwh_m2":c/area if area else None,
            "floor_area_m2":area,"peak_heating_w":peak_h,"peak_cooling_w":peak_c,"series":building},
            "diagnostics":{"max_nodal_balance_residual_w":maxres,"accumulated_absolute_balance_residual_wh":balance_wh,
                           "overheating_threshold_c":overheating_temp,"underheating_threshold_c":underheating_temp,
                           "simulated_steps":len(records)*sub,"warmup_repetitions":warmup_days,
                           "temperature_basis":f"integration evaluation, theta={theta}",
                           "edge_flow_basis":"signed source-to-target heat exchange; directed airflow uses enthalpy relative to 0 C"},
            "final_temperatures_c":dict(zip(net.unknown_ids,previous.tolist()))}
    result["building"].update(load_totals)
    result["building"].update({"peak_"+key:val for key,val in load_peaks.items()})
    result["load_basis"]={
        "supply":"Legacy heating_w/cooling_w aliases; ideal sensible net HVAC balance including modeled mechanical OA.",
        "zone_proxy":"Algebraic net supply minus signed mechanical OA sensible demand, split per zone before summation. Not a simulated zone coil output.",
        "ventilation_transfer":"Signed effective mechanical OA sensible demand split into positive heating/cooling transfer; not actual coil consumption.",
        "identity":"supply heating - supply cooling = zone proxy heating - zone proxy cooling + ventilation heating transfer - ventilation cooling transfer"}
    if include_diagnostics:
        result["components"]={"zone_series":component_zones,"building_series":component_building,
            "building_integrals":component_integrals,
            "sign_convention":"positive transfer into graph; positive storage change is stored heat; kWh signed",
            "scope":"Every integrated timestep; series use storeEvery. Ventilation and infiltration split is evaluated from actual scheduled flow and air temperature; outdoor envelope includes sol-air. No unique shared partition zone storage attribution."}
    result["diagnostics"]["solver_strategy"]="sparse_reference"
    result["diagnostics"]["solver_reason"]=fallback
    if node_series is not None:result["node_temperatures_c"]=node_series
    if edge_series is not None:result["edge_heat_flow_w"]=edge_series
    return _jsonable(result)


def _topology_records(topology,tolerance):
    from topologicpy.Topology import Topology
    from topologicpy.Cell import Cell
    from topologicpy.Face import Face
    from topologicpy.Wire import Wire
    from topologicpy.Vertex import Vertex
    from topologicpy.EnergyModel import EnergyModel
    from topologicpy.SpaceClassification import get_key
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    tol=_num(tolerance,"geometry tolerance",1e-10)
    rooms=[topology] if Topology.IsInstance(topology,"Cell") else Topology.Cells(topology)
    if not rooms:raise ValueError("Input has no closed cells.")
    def ring(w):
        return [Vertex.Coordinates(v,mantissa=12) for v in Wire.Vertices(w)]
    def facepoints(f):return ring(Face.ExternalBoundary(f))
    groups=defaultdict(list);zones=[];lowest=float("inf")
    for room in rooms:
        faces=Topology.Faces(room)
        normals=EnergyModel._ExportFaceNormals(faces)
        points=[facepoints(f) for f in faces]
        d=EnergyModel._ExportDictionary(room)
        zid=str(get_key(d,"tpy_id") or d.get("bim2bem_space_id") or "zone:"+_hash(sorted(_polygon_key(p,tol) for p in points)))
        lowest=min(lowest,min(p[2] for ps in points for p in ps))
        floor=sum(_polygon(p)[0]*(-n[2]) for p,n in zip(points,normals) if n[2]<-.707)
        zones.append(dict(id=zid,name=str(get_key(d,"TPY_name") or zid),dictionary=d,
                          floor_area_m2=floor,volume_m3=abs(Cell.Volume(room,mantissa=12)),
                          centroid_m=Vertex.Coordinates(Topology.CenterOfMass(room),mantissa=12)))
        for f,p,n in zip(faces,points,normals):
            fd=EnergyModel._ExportDictionary(f);children={}
            for w in Face.InternalBoundaries(f) or []:
                pp=ring(w);children[_polygon_key(pp,tol)]=(pp,"opening",{})
            for ap in Topology.ApertureTopologies(f) or []:
                if not Topology.IsInstance(ap,"Face"):
                    raise ValueError("Thermal opening must be planar Face geometry.")
                pp=facepoints(ap);ad=EnergyModel._ExportDictionary(ap)
                kind=str(ad.get("kind") or get_key(ad,"TPY_type") or "").lower()
                kind=("opening" if EnergyModel._IsUnfilledOpening(kind) else
                      "glass_door" if "door" in kind and ad.get("glazing_geometry") else
                      "door" if "door" in kind else "skylight" if n[2]>.707 else "window")
                children[_polygon_key(pp,tol)]=(pp,kind,ad)
            groups[_polygon_key(p,tol)].append((zid,p,n,fd,children))
    surfaces=[];review=[]
    for key,owners in groups.items():
        if len(owners)>2:raise ValueError("Nonmanifold thermal face: more than two rooms.")
        z,p,n,d,children=owners[0];children=dict(children);normal=np.array(n)
        source=_source(d);ids=[z]
        if len(owners)==2:
            z2,p2,n2,d2,c2=owners[1]
            if z==z2 or np.dot(n,n2)>-.99:raise ValueError("Overlapping or inconsistent room faces.")
            ids.append(z2);source["TPY_other_side"]=_source(d2)
            for k,v in c2.items():
                if k in children:
                    a=children[k]
                    if a[1]!=v[1] and a[1]!="opening" and v[1]!="opening":raise ValueError("Conflicting shared opening types.")
                    if a[1]!="opening":continue
                children[k]=v
            boundary="interior"
        else:
            record=d.get("analytical_record",{})
            if isinstance(record,str):
                try:record=json.loads(record)
                except ValueError:record={}
            if not isinstance(record,dict):record={}
            evidence=record.get("exposure",d.get("exposure","unknown"))
            explicit_owners=record.get("owners",d.get("owners"))
            if isinstance(explicit_owners,str):
                try:explicit_owners=json.loads(explicit_owners)
                except ValueError:explicit_owners=None
            if str(evidence).lower() in ("interior","internal") or isinstance(explicit_owners,list) and len(explicit_owners)>1:
                raise ValueError("Unmatched explicitly shared analytical surface.")
            boundary=EnergyModel._ExteriorBoundaryCondition(d,lowest,[v[2] for v in p],n[2],tol,bool(children)).lower()
            if str(evidence).lower() in ("unknown","","none"):review.append("surface:"+_hash(key))
        sid="surface:"+_hash(key)
        origin=np.array(p[0]);u=np.array(p[1])-origin;u/=np.linalg.norm(u);v=np.cross(normal,u)
        def project(pp):
            q=np.asarray(pp)-origin
            if np.max(np.abs(q@normal))>tol*4:raise ValueError("Nonplanar host/opening: "+sid)
            r=Polygon(np.column_stack([q@u,q@v]))
            if not r.is_valid or r.area<=tol*tol:raise ValueError("Invalid polygon: "+sid)
            return r
        host=project(p);holes=[]
        for ck,(pp,kind,ad) in children.items():
            poly=project(pp)
            if poly.difference(host.buffer(tol)).area>tol*tol:raise ValueError("Opening exceeds host: "+sid)
            poly=poly.intersection(host);holes.append(poly)
            surfaces.append(dict(id=sid+":opening:"+_hash(ck),owners=ids,area_m2=poly.area,
                                 boundary=boundary,kind=kind,normal=n,centroid_m=np.mean(pp,axis=0).tolist(),TPY_source={**_source(ad),"TPY_host_surface_id":sid}))
        union=unary_union(holes)
        if sum(x.area for x in holes)-union.area>max(tol*tol,host.area*1e-8):
            raise ValueError("Overlapping openings: "+sid)
        area=host.area-union.area
        kind="floor" if boundary=="interior" and abs(n[2])>.5 else _normal_role(n)
        if area>tol*tol:surfaces.append(dict(id=sid,owners=ids,area_m2=area,boundary=boundary,kind=kind,normal=n,centroid_m=np.mean(p,axis=0).tolist(),TPY_source=source))
    # Reject nonconformal overlapping opposite-facing exterior hosts rather
    # than silently converting shared wall area to outdoor exposure.
    unmatched=[items[0] for items in groups.values() if len(items)==1]
    from shapely.strtree import STRtree
    from shapely.geometry import box
    bounds=[(np.min(x[1],axis=0),np.max(x[1],axis=0)) for x in unmatched]
    if bounds:
        tree=STRtree([box(lo[0]-tol,lo[1]-tol,hi[0]+tol,hi[1]+tol) for lo,hi in bounds])
        for i,(z,p,n,d,c) in enumerate(unmatched):
            lo,hi=bounds[i];origin=np.array(p[0]);normal=np.array(n)
            u=np.array(p[1])-origin;u/=np.linalg.norm(u);v=np.cross(normal,u)
            def proj(pp):
                q=np.asarray(pp)-origin
                return Polygon(np.column_stack([q@u,q@v]))
            for j in tree.query(box(lo[0]-tol,lo[1]-tol,hi[0]+tol,hi[1]+tol)):
                if j<=i:continue
                z2,p2,n2,_,_=unmatched[j]
                if z==z2 or np.dot(n,n2)>-.99 or np.max(np.abs((np.asarray(p2)-origin)@normal))>tol*4:continue
                if proj(p).intersection(proj(p2)).area>max(tol*tol,1e-8):
                    raise ValueError("Nonconformal shared face; reconcile or conform the cells before thermal conversion.")
    return zones,surfaces,dict(cells=len(zones),interfaces=len(groups),
        shared_interfaces=sum(len(x)==2 for x in groups.values()),
        unresolved_exposure_surface_ids=review,exposure_policy="EnergyModel basal-floor fallback")


def _openstudio_records(model,hvacPolicy="legacy"):
    def metadata(obj):
        if hasattr(obj,"hasAdditionalProperties") and not obj.hasAdditionalProperties():return {}
        p=obj.additionalProperties();d={}
        for k in p.featureNames():
            for method in ("getFeatureAsString","getFeatureAsDouble","getFeatureAsInteger","getFeatureAsBoolean"):
                v=optional(getattr(p,method)(k))
                if v is not None:d[k]=v;break
        return d
    def points(obj,space):
        return [[q.x(),q.y(),q.z()] for q in (space.transformation()*p for p in obj.vertices())]
    from topologicpy.IdealLoads import check_model, inspect_zone
    check_model(model)
    zones=[];surfaces=[];schedules={};ids={};zone_handles=set()
    spaces=list(model.getSpaces())
    for sp in spaces:
        tz=optional(sp.thermalZone());d=metadata(sp)
        if tz is None:raise ValueError("Unzoned OpenStudio space: "+sp.nameString())
        if str(tz.handle()) in zone_handles:raise ValueError("ByEnergyModel requires one space per thermal zone.")
        zone_handles.add(str(tz.handle()))
        if tz.multiplier()!=1 or sp.multiplier()!=1:raise ValueError("Space/zone multiplier unsupported.")
        zid=str(d.get("tpy_id") or d.get("bim2bem_space_id") or sp.handle());ids[str(sp.handle())]=zid
        hvac,oa=inspect_zone(tz,sp,hvacPolicy)
        prog=space_program(sp,schedules,include_ventilation=False)
        # The explicit system's actual OA object is authoritative, even if the
        # inherited SpaceType contains a different nonzero specification.
        if oa is None:prog.pop("ventilation",None)
        else:
            schedule=optional(oa.outdoorAirFlowRateFractionSchedule())
            prog["ventilation"]=dict(method=oa.outdoorAirMethod(),per_person=oa.outdoorAirFlowperPerson(),
                per_area=oa.outdoorAirFlowperFloorArea(),per_zone=oa.outdoorAirFlowRate(),
                ach=oa.outdoorAirFlowAirChangesperHour(),person_basis=hvac["person_basis"],
                schedule=schedule_record(schedule,schedules) if schedule is not None else None)
        d.setdefault("TPY_name",sp.nameString())
        d.setdefault("TPY_type",prog["source_type"])
        d["TPY_osm_thermal_zone_name"]=tz.nameString()
        d["TPY_osm_exterior_area_m2"]=sp.exteriorArea()
        d["TPY_osm_exterior_wall_area_m2"]=sp.exteriorWallArea()
        d["TPY_osm_design_people"]=sp.numberOfPeople()
        d["TPY_osm_use_ideal_air_loads"]=tz.useIdealAirLoads()
        rec=dict(id=zid,name=sp.nameString(),floor_area_m2=sp.floorArea(),volume_m3=sp.volume(),
                 dictionary=d,program=prog,program_name=prog["source_type"],count_floor_area=sp.partofTotalFloorArea(),hvac=hvac)
        thermostat=optional(tz.thermostatSetpointDualSetpoint())
        if thermostat is None:rec["conditioning"]="unconditioned"
        else:
            heat=optional(thermostat.heatingSetpointTemperatureSchedule());cool=optional(thermostat.coolingSetpointTemperatureSchedule())
            if heat is None or cool is None:raise ValueError("A dual-setpoint thermostat must have both schedules.")
            rec["heating_schedule"]=schedule_record(heat,schedules,"temperature")
            rec["cooling_schedule"]=schedule_record(cool,schedules,"temperature")
            rec["conditioning"]={"mode":"conditioned","heating":schedules[rec["heating_schedule"]]["default"][1][0],
                                 "cooling":schedules[rec["cooling_schedule"]]["default"][1][0]}
        zones.append(rec)
    visited=set();subvisited=set()
    subkind={"fixedwindow":"window","operablewindow":"operable_window","door":"door",
             "glassdoor":"glass_door","overheaddoor":"overhead_door","skylight":"skylight"}
    def resource(obj):
        c=optional(obj.construction())
        if c is None:raise ValueError("Missing actual construction: "+obj.nameString())
        return construction_record(c)
    for sp in spaces:
        zid=ids[str(sp.handle())]
        for s in sp.surfaces():
            sh=str(s.handle())
            if sh in visited:continue
            visited.add(sh);boundary=s.outsideBoundaryCondition().lower();adj=None
            owners=[zid];src=metadata(s);other=None
            if boundary=="surface":
                other=optional(s.adjacentSurface())
                if other is None:raise ValueError("Unmatched OpenStudio surface.")
                asp=optional(other.space())
                if asp is None:raise ValueError("Adjacent surface has no space.")
                owners.append(ids[str(asp.handle())]);visited.add(str(other.handle()));boundary="interior"
                if abs(s.grossArea()-other.grossArea())>1e-5:raise ValueError("Mismatched shared surface area.")
                src["TPY_other_side"]=_source(metadata(other))
            if boundary not in ("interior","outdoors","ground","adiabatic"):raise ValueError("Unsupported OpenStudio boundary: "+boundary)
            p=points(s,sp);_,n=_polygon(p)
            kind={"wall":"wall","floor":"floor","roofceiling":"roof"}.get(s.surfaceType().lower())
            if kind is None:raise ValueError("Unsupported surface type.")
            if boundary=="interior" and kind=="roof":kind="floor"
            c=resource(s)
            # Construction orientation follows first owner, reversed construction
            # on the paired surface is checked for total resistance/capacity.
            if other is not None:
                c2=resource(other)
                if c["kind"]!=c2["kind"] or any(not math.isclose(c.get(k,0.),c2.get(k,0.),rel_tol=1e-5,abs_tol=1e-5)
                    for k in ("resistance_m2k_w","capacity_j_m2k","u_w_m2k")):
                    raise ValueError("Contradictory constructions across shared surface.")
                if abs(s.netArea()-other.netArea())>1e-5:raise ValueError("Mismatched shared net surface area.")
            sid="surface:"+sh
            if s.netArea()>1e-9:surfaces.append(dict(id=sid,owners=owners,area_m2=s.netArea(),boundary=boundary,
                kind=kind,normal=n,construction=c,shade_factor=0. if boundary=="outdoors" and s.sunExposure()=="NoSun" else 1.,TPY_source={**src,"TPY_osm_handle":sh,"TPY_osm_name":s.nameString(),"TPY_sun_exposure":s.sunExposure()}))
            for sub in s.subSurfaces():
                h=str(sub.handle())
                if h in subvisited:continue
                subvisited.add(h)
                if other is not None:
                    peer=optional(sub.adjacentSubSurface())
                    if peer is None or abs(sub.grossArea()-peer.grossArea())>1e-5:raise ValueError("Unmatched shared OpenStudio opening.")
                    subvisited.add(str(peer.handle()))
                k=subkind.get(sub.subSurfaceType().lower())
                if k is None:raise ValueError("Unsupported OpenStudio opening type: "+sub.subSurfaceType())
                surfaces.append(dict(id="surface:"+h,owners=owners,area_m2=sub.grossArea(),boundary=boundary,
                    kind=k,normal=n,construction=resource(sub),shade_factor=0. if boundary=="outdoors" and s.sunExposure()=="NoSun" else 1.,TPY_source={**metadata(sub),"TPY_osm_handle":h,"TPY_host_surface_id":sid,"TPY_sun_exposure":s.sunExposure()}))
    return zones,surfaces,schedules,ground_temperatures(model),model.getBuilding().northAxis()
