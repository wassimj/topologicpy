# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable thermal resources used by ThermalModel.

OpenStudio is imported only by the optional extraction routines. The existing
TPY_HoneybeePrograms catalogue is shared, unchanged, with Honeybee.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import math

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
