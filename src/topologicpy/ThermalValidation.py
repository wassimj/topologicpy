# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Thermal validation, independent reference runs and comparison tools."""
import copy
import hashlib
import importlib.metadata
import json
import math
import time
import numpy as np
from topologicpy.ThermalGraph import ThermalGraph
from topologicpy.ThermalModel import ThermalModel, _num
import datetime as dt
import sqlite3
from pathlib import Path

HEATING="Zone Ideal Loads Supply Air Sensible Heating Energy"
COOLING="Zone Ideal Loads Supply Air Sensible Cooling Energy"


def prepare_energyplus(model,calendarYear=2001):
    """Clone the assembled OSM and request hourly ideal sensible supply loads.

    Office/other seed ideal loads need to be present. Supply-side sensible loads
    include outdoor air treatment; heat recovery, economizer and humidity
    controls should be disabled or explicitly reconciled for a fair comparison.
    """
    import openstudio as o
    m=model.clone().to_Model()
    present={(v.variableName().casefold(),v.keyValue().casefold(),v.reportingFrequency().casefold())
             for v in m.getOutputVariables()}
    for name in (HEATING,COOLING,"Zone Mean Air Temperature"):
        if (name.casefold(),"*","hourly") not in present:
            v=o.model.OutputVariable(name,m)
            v.setKeyValue("*");v.setReportingFrequency("Hourly")
    m.getOutputSQLite().setOptionType("SimpleAndTabular")
    sim=m.getSimulationControl()
    sim.setRunSimulationforSizingPeriods(False)
    sim.setRunSimulationforWeatherFileRunPeriods(True)
    m.getYearDescription().setCalendarYear(calendarYear)
    return m


def hourly_reference(sqlPath,weather):
    """Read a full building hourly sensible-load series from EnergyPlus SQLite.

    All ideal system keys are summed. Refuses missing, partial, duplicate or
    non-hourly weather-run data. Uses the weather calendar for timestamp
    alignment, since typical EPWs are often assembled from different years.
    """
    path=Path(sqlPath).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    if weather.get("interval_seconds",3600)!=3600:raise ValueError("Hourly weather required.")
    stamps=[r["timestamp"] for r in weather["records"]]
    expected=[dt.datetime.fromisoformat(t) for t in stamps]
    if not expected:raise ValueError("Empty reference weather.")
    year=expected[0].year
    result={"timestamps":stamps}
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as con:
        for key,var in (("heating_w",HEATING),("cooling_w",COOLING)):
            rows=con.execute("""
                SELECT t.Month,t.Day,t.Hour,t.Minute,t.Interval,
                    SUM(r.Value),COUNT(DISTINCT d.KeyValue),COUNT(*)
                FROM ReportData r
                JOIN ReportDataDictionary d ON d.ReportDataDictionaryIndex=r.ReportDataDictionaryIndex
                JOIN Time t ON t.TimeIndex=r.TimeIndex
                JOIN EnvironmentPeriods e ON e.EnvironmentPeriodIndex=t.EnvironmentPeriodIndex
                WHERE lower(d.Name)=lower(?) AND lower(d.ReportingFrequency)='hourly'
                    AND d.Units='J' AND t.WarmupFlag=0 AND e.EnvironmentType=3
                GROUP BY t.TimeIndex ORDER BY t.TimeIndex
                """,(var,)).fetchall()
            if len(rows)!=len(expected):raise ValueError("Missing/partial hourly EnergyPlus variable: "+var)
            actual=[];values=[];count=rows[0][6]
            for month,day,hour,minute,interval,value,keys,n in rows:
                if hour not in range(1,25) or minute not in (0,60) or interval!=60 or keys!=count or n!=count:
                    raise ValueError("Ambiguous, duplicate or nonhourly EnergyPlus data.")
                actual.append(dt.datetime(year,month,day)+dt.timedelta(hours=hour-1))
                values.append(float(value)/3600.)
            if actual!=expected:raise ValueError("EnergyPlus weather-run time alignment differs.")
            result[key]=values
    return result


# Diagnostic variables are explicit about units and aggregation. Temperatures
# are retained by reporting key; averaging them across unequal zones is avoided.
ZONE_HEATING="Zone Ideal Loads Zone Sensible Heating Energy"
ZONE_COOLING="Zone Ideal Loads Zone Sensible Cooling Energy"
OA_HEATING="Zone Ideal Loads Outdoor Air Sensible Heating Energy"
OA_COOLING="Zone Ideal Loads Outdoor Air Sensible Cooling Energy"
VARIABLES={
    "heating_w":(HEATING,"J","sum"),
    "cooling_w":(COOLING,"J","sum"),
    "zone_heating_w":(ZONE_HEATING,"J","sum"),
    "zone_cooling_w":(ZONE_COOLING,"J","sum"),
    "oa_heating_w":(OA_HEATING,"J","sum"),
    "oa_cooling_w":(OA_COOLING,"J","sum"),
    "oa_mass_kg_s":("Zone Ideal Loads Outdoor Air Mass Flow Rate","kg/s","sum"),
    "oa_standard_m3_s":("Zone Ideal Loads Outdoor Air Standard Density Volume Flow Rate","m3/s","sum"),
    "air_c":("Zone Mean Air Temperature","C","key"),
    "heating_setpoint_c":("Zone Thermostat Heating Setpoint Temperature","C","key"),
    "cooling_setpoint_c":("Zone Thermostat Cooling Setpoint Temperature","C","key"),
    "infiltration_standard_m3_s":("Zone Infiltration Standard Density Volume Flow Rate","m3/s","sum"),
    "infiltration_current_m3_s":("Zone Infiltration Current Density Volume Flow Rate","m3/s","sum"),
    "infiltration_heat_w":("Zone Infiltration Sensible Heat Gain Energy","J","sum"),
    "infiltration_loss_w":("Zone Infiltration Sensible Heat Loss Energy","J","sum"),
    "people_sensible_w":("Zone People Sensible Heating Rate","W","sum"),
    "lighting_sensible_w":("Zone Lights Total Heating Rate","W","sum"),
    "equipment_sensible_w":("Zone Electric Equipment Total Heating Rate","W","sum"),
    "transmitted_solar_w":("Enclosure Windows Total Transmitted Solar Radiation Rate","W","sum"),
    "transmitted_exterior_beam_w":("Enclosure Exterior Windows Total Transmitted Beam Solar Radiation Rate","W","sum"),
    "transmitted_exterior_diffuse_w":("Enclosure Exterior Windows Total Transmitted Diffuse Solar Radiation Rate","W","sum"),
    "window_heat_gain_w":("Zone Windows Total Heat Gain Rate","W","sum"),
    "window_heat_loss_w":("Zone Windows Total Heat Loss Rate","W","sum"),
    "air_surface_convection_w":("Zone Air Heat Balance Surface Convection Rate","W","sum"),
    "air_internal_convection_w":("Zone Air Heat Balance Internal Convective Heat Gain Rate","W","sum"),
    "air_outdoor_transfer_w":("Zone Air Heat Balance Outdoor Air Transfer Rate","W","sum"),
    "air_interzone_transfer_w":("Zone Air Heat Balance Interzone Air Transfer Rate","W","sum"),
    "air_system_transfer_w":("Zone Air Heat Balance System Air Transfer Rate","W","sum"),
    "air_storage_w":("Zone Air Heat Balance Air Energy Storage Rate","W","sum"),
}
CASES=("baseline","steady_transmission","dynamic_transmission","infiltration",
       "ventilation","internal_gains","solar","operating_schedules")
_CONTROLLED=CASES[1:]


def prepare_diagnostic_energyplus(model,calendarYear=2001):
    """Clone and request the audited hourly reference variables."""
    import openstudio as o
    m=prepare_energyplus(model,calendarYear)
    present={(v.variableName().casefold(),v.keyValue().casefold(),v.reportingFrequency().casefold())
             for v in m.getOutputVariables()}
    for name,_,_ in VARIABLES.values():
        if (name.casefold(),"*","hourly") not in present:
            v=o.model.OutputVariable(name,m)
            v.setKeyValue("*");v.setReportingFrequency("Hourly")
    return m


def diagnostic_reference(sqlPath,weather,requireLoads=True):
    """Read aligned hourly E+ variables, retaining reporting keys and missingness.

    Missing optional outputs are named in 'missing'; incomplete/duplicated
    outputs are named in 'invalid' and are never treated as zeros.
    Annual and partial contiguous hourly periods are accepted when timestamps
    exactly agree.  Energy variables in J are converted to mean W.
    """
    import math
    path=Path(sqlPath).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    if weather.get("interval_seconds",3600)!=3600:raise ValueError("Hourly weather required.")
    stamps=[r["timestamp"] for r in weather["records"]]
    expected=[dt.datetime.fromisoformat(t) for t in stamps]
    if not expected or any(b-a!=dt.timedelta(hours=1) for a,b in zip(expected,expected[1:])):
        raise ValueError("Reference weather must be contiguous hourly.")
    if any(t.tzinfo is not None for t in expected):raise ValueError("Naive local standard timestamps required.")
    # TimeIndex uniqueness plus full month/day/hour alignment protects against
    # multiple weather-run environments, partial rows and accidental design days.
    result={"timestamps":stamps,"series":{},"by_key":{},"missing":[],"invalid":{},
            "units":{},"source":str(path),"resolved_variables":{}}
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as con:
        for ident,(name,units,agg) in VARIABLES.items():
            query="""
              SELECT d.KeyValue,t.TimeIndex,t.Month,t.Day,t.Hour,t.Minute,t.Interval,r.Value
              FROM ReportData r JOIN ReportDataDictionary d
              ON d.ReportDataDictionaryIndex=r.ReportDataDictionaryIndex
              JOIN Time t ON t.TimeIndex=r.TimeIndex
              JOIN EnvironmentPeriods e ON e.EnvironmentPeriodIndex=t.EnvironmentPeriodIndex
              WHERE lower(d.Name)=lower(?) AND lower(d.ReportingFrequency)='hourly'
                AND d.Units=? AND t.WarmupFlag=0 AND e.EnvironmentType=3
              ORDER BY d.KeyValue,t.TimeIndex
            """
            rows=con.execute(query,(name,units)).fetchall()
            if not rows and ident=="transmitted_solar_w":
                for alias,alias_units in (("Enclosure Windows Total Transmitted Solar Radiation Energy","J"),
                                          ("Zone Windows Total Transmitted Solar Radiation Rate","W"),
                                          ("Zone Windows Total Transmitted Solar Radiation Energy","J")):
                    rows=con.execute(query,(alias,alias_units)).fetchall()
                    if rows:
                        name,units=alias,alias_units;break
            if not rows:
                result["missing"].append(ident);continue
            keyed={}
            try:
                for key,idx,month,day,hour,minute,interval,value in rows:
                    if hour not in range(1,25) or minute not in (0,60) or interval!=60 or not math.isfinite(value):
                        raise ValueError("Nonhourly or invalid value")
                    points=keyed.setdefault(key,[])
                    if points and points[-1][0]>=idx:raise ValueError("Duplicate TimeIndex")
                    points.append((idx,(month,day,hour-1),float(value)/(3600. if units=="J" else 1.)))
                want=[(t.month,t.day,t.hour) for t in expected]
                if any([r[1] for r in points]!=want for points in keyed.values()):
                    raise ValueError("Incomplete or misaligned reporting key")
                first_indices=[row[0] for row in next(iter(keyed.values()))]
                if any([row[0] for row in points]!=first_indices for points in keyed.values()):
                    raise ValueError("Reporting keys belong to different time indices")
                by_key={key:[v for _,_,v in points] for key,points in keyed.items()}
                result["by_key"][ident]=by_key;result["units"][ident]="W" if units=="J" else units
                result["resolved_variables"][ident]=name
                if agg=="sum":result["series"][ident]=[sum(v) for v in zip(*by_key.values())]
            except (ValueError,TypeError) as exc:result["invalid"][ident]=str(exc)
    if requireLoads and any(k not in result["series"] for k in ("heating_w","cooling_w")):
        raise ValueError("Missing/invalid primary EnergyPlus loads: "+str(result["missing"])+" "+str(result["invalid"]))
    if all(k in result["series"] for k in ("heating_w","cooling_w","zone_heating_w","zone_cooling_w",
                                           "oa_heating_w","oa_cooling_w")):
        r=result["series"]
        # Diagnostic difference only: sign conventions, heat recovery and
        # separately active OA terms can prevent an exact identity.
        r["supply_zone_oa_net_difference_w"]=[a-b-c+d-e+f for a,b,c,d,e,f in
            zip(r["heating_w"],r["cooling_w"],r["zone_heating_w"],r["zone_cooling_w"],
                r["oa_heating_w"],r["oa_cooling_w"])]
    return result


def case_weather(source,destination,case,steadyTemperature=5.):
    """Write a fresh case-specific EPW, keeping record alignment.

    Steady transmission: fixed dry bulb, dewpoint, RH, horizontal IR, 2 m/s
    wind, no sun. Non-solar stages: zero shortwave and illuminance, retaining
    actual dry bulb and longwave. Baseline/solar/schedules: exact copy.
    The steady EPW is a synthetic engineering experiment, not a climate file.
    """
    import csv,math,shutil
    p,q=Path(source).resolve(),Path(destination).resolve()
    if p==q:raise ValueError("Output EPW must not overwrite the input.")
    if case not in CASES:raise ValueError("Unknown validation case: "+str(case))
    if q.exists():raise FileExistsError(q)
    q.parent.mkdir(parents=True,exist_ok=True)
    if case in ("baseline","solar","operating_schedules"):
        shutil.copyfile(p,q);return q
    temp=float(steadyTemperature)
    if not -30<=temp<=40:raise ValueError("Steady dry bulb must be between -30 and 40 C.")
    dew=temp-5.
    rh=100*math.exp(17.625*dew/(243.04+dew)-17.625*temp/(243.04+temp))
    with p.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.reader(f))
    if len(rows)<9 or rows[0][0].upper()!="LOCATION":raise ValueError("Invalid EPW.")
    data=[]
    for row in rows[8:]:
        if not row:continue
        if len(row)<35:raise ValueError("Incomplete EPW record.")
        for idx in range(13,19):row[idx]="0"
        if case=="steady_transmission":
            row[6]=str(temp);row[7]=str(dew);row[8]=str(round(rh))
            row[12]=str(round(5.670374419e-8*(temp+273.15)**4))
            row[20]="180";row[21]="2";row[22]="10";row[23]="10"
            row[26]="9";row[27]="999999999";row[30]="0";row[33]="0";row[34]="0"
        data.append(row)
    with q.open("w",encoding="utf-8",newline="") as f:
        wr=csv.writer(f);wr.writerows(rows[:8]);wr.writerows(data)
    return q


def _check(ok,description):
    if ok is False:raise ValueError("OpenStudio rejected "+description)


def _oa(sp):
    from topologicpy.ThermalModel import optional
    x=optional(sp.designSpecificationOutdoorAir())
    st=optional(sp.spaceType())
    if x is None and st is not None:x=optional(st.designSpecificationOutdoorAir())
    return x


def _nominal_oa(sp):
    x=_oa(sp)
    if x is None:return 0.
    rates=[x.outdoorAirFlowperPerson()*sp.numberOfPeople(),
           x.outdoorAirFlowperFloorArea()*sp.floorArea(),x.outdoorAirFlowRate(),
           x.outdoorAirFlowAirChangesperHour()*sp.volume()/3600.]
    method=x.outdoorAirMethod().casefold()
    if method=="sum":return sum(rates)
    if method=="maximum":return max(rates)
    raise ValueError("Unsupported controlled outdoor air method: "+x.outdoorAirMethod())


def prepare_case(model,case,calendarYear=2001,steadyTemperature=5.,
                 heatingTemp=20.,coolingTemp=25.,activityW=120.,sensiblePeopleFraction=.6):
    """Create an independent, controlled OSM clone and a manifest.

    Requires one Space per thermal zone, ideal loads (implicit or explicit)
    and the seed's supported load types. Controlled cases use explicitly
    configured ideal air systems rather than implicit template defaults.
    Originals are never modified. Steady/dynamic keep full opaque mass; only
    the steady case removes the weather excitation after warmup.
    """
    import openstudio as o
    from topologicpy.ThermalModel import optional
    if case not in CASES:raise ValueError("Unknown validation case: "+str(case))
    m=prepare_diagnostic_energyplus(model,calendarYear)
    manifest={"case":case,"calendar_year":calendarYear,"warnings":[],"zones":[]}
    if case=="baseline":
        manifest.update(description="Original ideal-load settings, schedules, weather and controls; hourly output variables added.")
        for tz in m.getThermalZones():
            ideal=[x for x in tz.equipment() if x.to_ZoneHVACIdealLoadsAirSystem().is_initialized()]
            manifest["zones"].append({"zone":tz.nameString(),"system":ideal[0].nameString() if len(ideal)==1 else None,
                "implicit_ideal_air_loads":tz.useIdealAirLoads()})
        return m,manifest
    if not heatingTemp<coolingTemp or not 0<=sensiblePeopleFraction<=1 or not activityW>0:
        raise ValueError("Invalid controlled thermostat or people parameters.")
    ix=_CONTROLLED.index(case)
    schedules_original=case=="operating_schedules"
    infiltration=ix>=2
    ventilation=ix>=3
    gains=ix>=4
    solar=ix>=5
    manifest.update(description="Cumulative controlled experiment",solar=solar,
        infiltration=infiltration,ventilation=ventilation,internal_gains=gains,
        schedules_original=schedules_original,steady_temperature_c=steadyTemperature if ix==0 else None,
        heating_c=heatingTemp if not schedules_original else None,cooling_c=coolingTemp if not schedules_original else None,
        normalized_ideal_controls=True,activity_w=activityW if gains and not schedules_original else None,
        people_sensible_fraction=sensiblePeopleFraction if gains and not schedules_original else None)
    if m.getAirLoopHVACs() or m.getZoneMixings() or m.getZoneVentilationDesignFlowRates() or m.getZoneVentilationWindandStackOpenAreas():
        raise ValueError("Controlled cases require ideal loads without air loops, mixing or independent zone ventilation.")
    if optional(m.getOptionalAirflowNetworkSimulationControl()) is not None:
        raise ValueError("Controlled cases do not support an airflow network.")
    for getter in ("getGasEquipments","getOtherEquipments","getHotWaterEquipments","getSteamEquipments",
                   "getInternalMasss","getSpaceInfiltrationEffectiveLeakageAreas","getSpaceInfiltrationFlowCoefficients"):
        if hasattr(m,getter) and getattr(m,getter)():
            raise ValueError("Unsupported controlled model object: "+getter)
    # Collect design flows before people are removed. Keep fixed nominal OA
    # in controlled cases so adding gains does not silently change ventilation.
    # The last case restores the actual DSOA schedules and per-person rates.
    spaces=list(m.getSpaces());a_by_zone={}
    for sp in spaces:
        tz=optional(sp.thermalZone())
        if tz is None:raise ValueError("Unzoned space "+sp.nameString())
        h=str(tz.handle())
        if h in a_by_zone or tz.multiplier()!=1 or sp.multiplier()!=1:raise ValueError("One unmultiplied space per zone required.")
        a_by_zone[h]=(sp,_nominal_oa(sp),_oa(sp))
    def constant(name,value):
        s=o.model.ScheduleConstant(m);s.setName("TPY_Diagnostic_"+name);s.setValue(float(value));return s
    one=constant("AlwaysOn",1.);heat=constant("Heating",heatingTemp);cool=constant("Cooling",coolingTemp)
    act=constant("Activity",activityW)
    if not gains:
        for getter in ("getPeoples","getLightss","getElectricEquipments"):
            for x in list(getattr(m,getter)()):x.remove()
    elif not schedules_original:
        for x in m.getPeoples():
            _check(x.setNumberofPeopleSchedule(one),"people schedule")
            _check(x.setActivityLevelSchedule(act),"activity schedule")
            _check(x.peopleDefinition().setSensibleHeatFraction(sensiblePeopleFraction),"people sensible fraction")
        for getter in ("getLightss","getElectricEquipments"):
            for x in getattr(m,getter)():_check(x.setSchedule(one),"constant gains schedule")
    for x in list(m.getSpaceInfiltrationDesignFlowRates()):
        if not infiltration:x.remove()
        elif not schedules_original:_check(x.setSchedule(one),"infiltration schedule")
    sim=m.getSimulationControl()
    for setter in ("setDoZoneSizingCalculation","setDoSystemSizingCalculation","setDoPlantSizingCalculation",
                   "setDoHVACSizingSimulationforSizingPeriods"):
        _check(getattr(sim,setter)(False),setter)
    run=m.getRunPeriod()
    for setter,val in (("setBeginMonth",1),("setBeginDayOfMonth",1),("setEndMonth",12),("setEndDayOfMonth",31),
                       ("setUseWeatherFileDaylightSavings",False),("setUseWeatherFileHolidays",False),
                       ("setApplyWeekendHolidayRule",False),("setUseWeatherFileRainInd",False),("setUseWeatherFileSnowInd",False)):
        _check(getattr(run,setter)(val),setter)
    for name in ("getRunPeriodControlSpecialDayss",):
        if hasattr(m,name):
            for obj in list(getattr(m,name)()):obj.remove()
    dst=optional(m.getOptionalRunPeriodControlDaylightSavingTime())
    if dst is not None:dst.remove()
    if ix==0:
        gt=m.getSiteGroundTemperatureBuildingSurface()
        for mo in ("january","february","march","april","may","june","july","august","september","october","november","december"):
            _check(getattr(gt,"set"+mo.capitalize()+"GroundTemperature")(steadyTemperature),"steady ground temperature")
    for tz in m.getThermalZones():
        if str(tz.handle()) not in a_by_zone:raise ValueError("Thermal zone without a space.")
        sp,nominal,original=a_by_zone[str(tz.handle())]
        th=optional(tz.thermostatSetpointDualSetpoint())
        conditioned=th is not None
        equipment=list(tz.equipment())
        if any(not x.to_ZoneHVACIdealLoadsAirSystem().is_initialized() for x in equipment):
            raise ValueError("Non-ideal HVAC equipment in "+tz.nameString())
        # Retain the initial model's thermal zoning and controls. Do not turn
        # previously unconditioned spaces into conditioned spaces.
        if conditioned and not (tz.useIdealAirLoads() or equipment):
            raise ValueError("Conditioned zone lacks ideal loads: "+tz.nameString())
        tz.setUseIdealAirLoads(False)
        for x in equipment:x.remove()
        if not schedules_original or not conditioned or not ventilation or original is None:
            oa=o.model.DesignSpecificationOutdoorAir(m);oa.setName("TPY_Diagnostic_OA_"+sp.nameString())
            _check(oa.setOutdoorAirMethod("Sum"),"outdoor air method")
            for setter in ("setOutdoorAirFlowperPerson","setOutdoorAirFlowperFloorArea","setOutdoorAirFlowAirChangesperHour"):
                _check(getattr(oa,setter)(0.),setter)
            _check(oa.setOutdoorAirFlowRate(nominal if ventilation and conditioned else 0.),"fixed outdoor air")
            _check(oa.setOutdoorAirFlowRateFractionSchedule(one),"outdoor air schedule")
        else:oa=original
        _check(sp.setDesignSpecificationOutdoorAir(oa),"space outdoor air")
        system=None
        if conditioned:
            if not schedules_original:
                _check(th.setHeatingSetpointTemperatureSchedule(heat),"heating schedule")
                _check(th.setCoolingSetpointTemperatureSchedule(cool),"cooling schedule")
            from topologicpy.IdealLoads import configure
            ideal=configure(m,tz,sp,oa=oa,person_basis="scheduled",name="TPY_Diagnostic_Ideal_"+tz.nameString())
            system=ideal.nameString()
        elif tz.useIdealAirLoads():raise ValueError("Unexpected unconditioned ideal-load zone")
        manifest["zones"].append({"space":sp.nameString(),"zone":tz.nameString(),"system":system,
                                  "conditioned":conditioned,"original_nominal_oa_m3_s":nominal,
                                  "controlled_oa_m3_s":None if schedules_original and conditioned else (nominal if ventilation and conditioned else 0.)})
    manifest["warnings"].append("Ground and longwave models, convective films, radiation and ideal system supply constraints still differ.")
    return m,manifest


def ventilation_variant(graph,basis):
    """Return an independent baseline sensitivity graph: scheduled/design/none.

    'none' disables mechanical outdoor air only, retaining infiltration.
    Sensitivities do not modify or calibrate the reference simulation.
    """
    import copy
    if basis not in ("configured","scheduled","design","none"):raise ValueError("Invalid ventilation basis.")
    g=copy.deepcopy(graph)
    zones={z["id"]:z for z in g["zones"]}
    for z in zones.values():
        v=z["program"].get("ventilation")
        if v is None:continue
        if basis=="none":
            for k in ("per_person","per_area","per_zone","ach"):v[k]=0.
        if basis!="configured":v["person_basis"]="design" if basis=="design" else "scheduled"
    if basis=="none":
        for edge in g["edges"]:
            if edge.get("dynamic",{}).get("kind")!="outdoor_air":continue
            z=zones[edge["dynamic"]["zone_id"]]
            h=1200.*z["program"].get("infiltration",{}).get("flow",0.)*z.get("exposed_area_m2",0.)
            edge["conductance_w_k"]=h;edge["resistance_k_w"]=1/h if h else None
    g["report"]["TPY_ventilation_sensitivity"]=basis
    return g


def audit_model(graph):
    """Inspect shared native model inputs. No changes to the graph."""
    rows=[]
    for z in graph["zones"]:
        p=z["program"];src=z.get("TPY_source",{});v=p.get("ventilation",{});inf=p.get("infiltration",{})
        a=z["floor_area_m2"];vol=z["volume_m3"];design=p.get("people",{}).get("density",0.)*a
        rates=[v.get("per_person",0.)*design,v.get("per_area",0.)*a,v.get("per_zone",0.),v.get("ach",0.)*vol/3600.]
        oa=max(rates) if str(v.get("method","Sum")).casefold() in ("max","maximum") else sum(rates)
        surfaces=[s for s in graph["surfaces"] if z["id"] in s["owners"]]
        from topologicpy.ThermalModel import _films
        ua={}
        for s in surfaces:
            key=s["boundary"]
            if key=="adiabatic" or s["construction"]["kind"]=="air_boundary":continue
            ua[key]=ua.get(key,0.)+s["area_m2"]/sum(_films(s["construction"],s["kind"],key))
        rows.append(dict(zone_id=z["id"],name=z["name"],osm_zone=src.get("TPY_osm_thermal_zone_name"),
            category=z.get("category"),conditioning=z["conditioning"]["mode"],floor_area_m2=a,volume_m3=vol,
            osm_exterior_area_m2=src.get("TPY_osm_exterior_area_m2"),native_exterior_area_m2=z.get("exposed_area_m2"),
            osm_design_people=src.get("TPY_osm_design_people"),native_design_people=design,
            design_oa_m3_s=oa,design_infiltration_m3_s=inf.get("flow",0.)*z.get("exposed_area_m2",0.),
            ua_outdoors_w_k=ua.get("outdoors",0.),ua_ground_w_k=ua.get("ground",0.),
            ua_interior_w_k=ua.get("interior",0.),people_basis=v.get("person_basis","scheduled"),
            hvac_mode=z.get("hvac",{}).get("mode"),ideal_system=z.get("hvac",{}).get("system"),
            ventilation_schedule=v.get("schedule"),infiltration_schedule=inf.get("schedule"),
            heating_schedule=z.get("heating_schedule"),cooling_schedule=z.get("cooling_schedule"),
            infiltration_coefficients=inf.get("coefficients")))
    return rows


def translated_audit(model,directory):
    """Capture actual OpenStudio forward-translation and HVAC input text."""
    import openstudio as o
    p=Path(directory);p.mkdir(exist_ok=True,parents=True)
    ft=o.energyplus.ForwardTranslator();w=ft.translateModel(model)
    _check(w.save(o.path(str((p/"translated.idf").resolve())),True),"translated IDF save")
    objs=[]
    for typ in ("HVACTemplate:Zone:IdealLoadsAirSystem","ZoneHVAC:IdealLoadsAirSystem",
                "DesignSpecification:OutdoorAir","ZoneInfiltration:DesignFlowRate",
                "ZoneHVAC:EquipmentConnections","ZoneHVAC:EquipmentList"):
        for x in w.getObjectsByType(o.IddObjectType(typ)):
            objs.append({"type":typ,"text":str(x)})
    errors=[x.logMessage() for x in ft.errors()]
    return {"objects":objs,"warnings":[x.logMessage() for x in ft.warnings()],"errors":errors}


def _metric(x,y,timestamps,units="W"):
    import numpy as np
    a=np.asarray(x,float);b=np.asarray(y,float)
    if len(a)!=len(timestamps) or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonaligned metric data.")
    d=a-b;mean=float(b.mean());rmse=float(np.sqrt(np.mean(d*d)))
    r=dict(mae=float(np.abs(d).mean()),rmse=rmse,bias=float(d.mean()),model_mean=float(a.mean()),
        reference_mean=mean,units=units,reference_nonzero_hours=int(np.count_nonzero(np.abs(b)>1e-6)))
    if units=="W":
        r.update(model_kwh=float(a.sum()/1000),reference_kwh=float(b.sum()/1000),
            energy_error_pct=100*float(d.sum()/b.sum()) if abs(b.sum())>1e-9 else None,
            peak_model_w=float(a.max()),peak_reference_w=float(b.max()),
            peak_model_at=timestamps[int(a.argmax())],peak_reference_at=timestamps[int(b.argmax())],
            model_at_reference_peak_w=float(a[int(b.argmax())]),
            reference_at_model_peak_w=float(b[int(a.argmax())]),
            rmse_pct_of_mean=100*rmse/abs(mean) if abs(mean)>1e-9 else None)
    return r


def _key_match(values,candidates):
    matches=[]
    for wanted in candidates:
        if wanted is None:continue
        for k in values:
            if k.casefold()==str(wanted).casefold() and k not in matches:matches.append(k)
    return matches[0] if len(matches)==1 else None


def compare_diagnostic(result,reference,graph,case,variant="scheduled",manifest=None):
    """Generate building, month, room and component comparisons.

    Full native HVAC includes outdoor air. The primary comparison uses E+
    supply-side sensible demand. The separate zone-side proxy subtracts the
    ventilation heat requirement per zone before splitting heat/cool; this is
    an approximation and is kept in a separate comparison basis.
    """
    import numpy as np
    if result["timestep_seconds"]!=3600:result=hourly_result(result)
    ts=result["timestamps"]
    if ts!=reference["timestamps"] or result["timestep_seconds"]!=3600 or result.get("store_every")!=1:
        raise ValueError("Diagnostic comparison requires aligned, unthinned hourly data.")
    native=result["building"]["series"];ref=reference["series"]
    comp=result.get("components",{});bs=comp.get("building_series",{});zs=comp.get("zone_series",{})
    base=dict(case=case,method=graph["method"],variant=variant)
    monthly=[];annual=[];rooms=[];components=[];monthly_components=[];unmatched=[]
    months={}
    for i,t in enumerate(ts):months.setdefault(t[:7],[]).append(i)
    def compare_load(key,x,y,basis,zone=None):
        tags={**base,"basis":basis,"metric":key}
        if zone is not None:
            rooms.append({**tags,"zone_id":zone,**_metric(x,y,ts)});return
        annual.append({**tags,**_metric(x,y,ts)})
        for month,idx in months.items():
            monthly.append({**tags,"month":month,**_metric([x[i] for i in idx],[y[i] for i in idx],[ts[i] for i in idx])})
    for k in ("heating_w","cooling_w"):compare_load(k,native[k],ref[k],"supply")
    zone_proxy_heat=[];zone_proxy_cool=[]
    for z in graph["zones"]:
        zid=z["id"];v=zs.get(zid,{})
        if "ventilation_transfer_w" not in v:break
        net=np.asarray(result["zones"][zid]["heating_w"])-np.asarray(result["zones"][zid]["cooling_w"])+np.asarray(v["ventilation_transfer_w"])
        zone_proxy_heat.append(np.maximum(net,0.));zone_proxy_cool.append(np.maximum(-net,0.))
    if all(k in ref for k in ("zone_heating_w","zone_cooling_w")):
        if "zone_heating_proxy_w" in native:
            compare_load("heating_w",native["zone_heating_proxy_w"],ref["zone_heating_w"],"zone_proxy")
            compare_load("cooling_w",native["zone_cooling_proxy_w"],ref["zone_cooling_w"],"zone_proxy")
        elif len(zone_proxy_heat)==len(graph["zones"]):
            compare_load("heating_w",np.sum(zone_proxy_heat,axis=0),ref["zone_heating_w"],"zone_proxy")
            compare_load("cooling_w",np.sum(zone_proxy_cool,axis=0),ref["zone_cooling_w"],"zone_proxy")
    # Only compare explicitly comparable quantities. The E+ "air storage"
    # and "surface convection" outputs do not describe the full RC network.
    pairs=[("ventilation_m3_s","oa_standard_m3_s","m3/s"),
           ("infiltration_m3_s","infiltration_standard_m3_s","m3/s"),
           ("people_sensible_w","people_sensible_w","W"),("lighting_sensible_w","lighting_sensible_w","W"),
           ("equipment_sensible_w","equipment_sensible_w","W")]
    angular=graph.get("config",{}).get("glazing_model","legacy")=="angular"
    interior_glazing=any(s["boundary"]=="interior" and s["construction"]["kind"]=="glazing" for s in graph.get("surfaces",[]))
    if angular and not interior_glazing:
        pairs.extend([("transmitted_solar_w","transmitted_solar_w","W"),
                      ("transmitted_beam_solar_w","transmitted_exterior_beam_w","W"),
                      ("transmitted_diffuse_solar_w","transmitted_exterior_diffuse_w","W")])
    elif not angular:
        pairs.append(("effective_solar_gain_w" if "effective_solar_gain_w" in bs else "transmitted_solar_w","transmitted_solar_w","W"))
    else:
        unmatched.append({**base,"metric":"transmitted_solar_w","reason":"Internal glazing: native exterior transmission cannot be matched to enclosure total."})
    def component_pair(nk,rk,x,y,units="W",scope=None):
        tags={**base,"metric":nk,"reference_metric":rk}
        if scope is not None:tags["comparison_scope"]=scope
        elif nk in ("transmitted_solar_w","effective_solar_gain_w"):
            tags["comparison_scope"]="Exterior transmitted shortwave, excluding inward absorbed heat." if angular else "Native effective SHGC gain vs E+ transmitted shortwave; related but physically distinct."
        elif nk=="transmitted_diffuse_solar_w" and angular:
            tags["comparison_scope"]="Isotropic sky and ground transmission; E+ includes its detailed optical and diffuse model."
        elif nk=="transmitted_beam_solar_w" and angular:
            tags["comparison_scope"]="Beam transmission from native angular optics vs E+ exterior transmitted beam."
        components.append({**tags,**_metric(x,y,ts,units)})
        for month,idx in months.items():
            monthly_components.append({**tags,"month":month,
                **_metric([x[i] for i in idx],[y[i] for i in idx],[ts[i] for i in idx],units)})
    for nk,rk,units in pairs:
        if nk in bs and rk in ref:
            label=reference.get("resolved_variables",{}).get(rk,rk) if rk=="transmitted_solar_w" else rk
            component_pair(nk,label,bs[nk],ref[rk],units)
    if angular and not interior_glazing and all(k in bs for k in ("effective_solar_gain_w","glazing_outdoor_transfer_w")) and all(k in ref for k in ("window_heat_gain_w","window_heat_loss_w")):
        x=np.asarray(bs["effective_solar_gain_w"])+np.asarray(bs["glazing_outdoor_transfer_w"])
        y=np.asarray(ref["window_heat_gain_w"])-np.asarray(ref["window_heat_loss_w"])
        component_pair("glazing_net_exchange_w","E+ Zone Windows Total Heat Gain minus Heat Loss",x,y,
                       scope="Approximate exterior window net exchange: effective solar plus signed boundary conduction. E+ includes detailed surface exchange; zone/interior shortwave redistribution may differ.")
    if "infiltration_transfer_w" in bs and all(k in ref for k in ("infiltration_heat_w","infiltration_loss_w")):
        arr=np.asarray(ref["infiltration_heat_w"])-np.asarray(ref["infiltration_loss_w"])
        component_pair("infiltration_transfer_w","E+ signed infiltration heat gain minus loss",bs["infiltration_transfer_w"],arr)
    # Record independent totals even when components are not physically
    # interchangeable; the separate component audit file labels units/source.
    integrals=comp.get("building_integrals",{})
    # Resolve exact names for zone outputs and for known system names; never
    # match by substring or assume list position.
    names={str(x["zone"]).casefold():x.get("system") for x in (manifest or {}).get("zones",[])}
    keys=reference["by_key"]
    for z in graph["zones"]:
        zid=z["id"];zone_name=z.get("TPY_source",{}).get("TPY_osm_thermal_zone_name")
        if not zone_name:unmatched.append({"zone_id":zid,"reason":"No OpenStudio thermal zone name"});continue
        src=result["zones"][zid];comp_z=zs.get(zid,{})
        system=names.get(zone_name.casefold())
        # Implicit template name may be ambiguous; use only an exact key match
        # and label it inferred when not obtained from an explicit OSM object.
        candidates=[system,zone_name+" Ideal Loads Air System"]
        for nk,rk,units in (("air_c","air_c","C"),("heating_setpoint_c","heating_setpoint_c","C"),
                           ("cooling_setpoint_c","cooling_setpoint_c","C"),
                           ("infiltration_m3_s","infiltration_standard_m3_s","m3/s"),
                           ("ventilation_m3_s","oa_standard_m3_s","m3/s"),
                           ("heating_w","heating_w","W"),("cooling_w","cooling_w","W")):
            vv=keys.get(rk,{})
            if not vv:continue
            is_system=rk in ("heating_w","cooling_w","oa_standard_m3_s")
            k=_key_match(vv,candidates if is_system else [zone_name])
            if k is None:unmatched.append({"zone_id":zid,"metric":rk,"reason":"No unique reporting key"});continue
            x=src.get(nk,comp_z.get(nk))
            if x is None or any(i is None for i in x):continue
            rooms.append({**base,"zone_id":zid,"zone_name":zone_name,"metric":nk,"reference_key":k,
                          "match_basis":"explicit system" if is_system and system and k.casefold()==system.casefold() else
                              "inferred exact template name" if is_system else "exact zone name",**_metric(x,vv[k],ts,units)})
    totals=[]
    for key in reference.get("missing",[]):
        unmatched.append({**base,"metric":key,"reason":"Optional EnergyPlus output unavailable"})
    for key,reason in reference.get("invalid",{}).items():
        unmatched.append({**base,"metric":key,"reason":"Invalid EnergyPlus output: "+str(reason)})
    for key,values in ref.items():
        if key.endswith("_w"):totals.append({**base,"source":"EnergyPlus","metric":key,"value":sum(values)/1000.,"units":"kWh"})
        elif key.endswith("_m3_s"):totals.append({**base,"source":"EnergyPlus","metric":key,"value":sum(values)*3600.,"units":"m3"})
    for key,val in integrals.items():
        totals.append({**base,"source":"ThermalModel","metric":key,"value":val,"units":"kWh" if key.endswith("_kwh") else "m3"})
    return dict(annual=annual,monthly=monthly,rooms=rooms,components=components,monthly_components=monthly_components,totals=totals,unmatched=unmatched)


def _write_csv(path,rows):
    import csv
    rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def _write_json(path,value):
    import json
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def run_diagnostics(model,weatherPath,outputFolder,template="MixedUse",osBinaryPath=None,
                    cases=CASES,methods=("5R1C","7R2C","ElementRC"),warmupDays=14,
                    baselineSensitivities=True,saveHourly=True,steadyTemperature=5.,
                    thermalOptions=None,progress=print,nativeTimestep=3600):
    """Run one EnergyPlus reference per case and every native formulation.

    Writes evidence incrementally in a new timestamped directory. Failure
    propagates with evidence already preserved; no stale SQLite is reused.
    The cloned OSM is retained for every experiment. No original file changes.
    """
    import shutil,tempfile,subprocess,time
    import openstudio as o
    from topologicpy.ThermalModel import ThermalModel as T
    cli=str(osBinaryPath or shutil.which("openstudio") or "")
    if not cli:raise FileNotFoundError("Set osBinaryPath to the OpenStudio CLI.")
    if Path(cli).is_file():cli=str(Path(cli).resolve())
    elif shutil.which(cli):cli=str(Path(shutil.which(cli)).resolve())
    else:raise FileNotFoundError("OpenStudio CLI not found: "+cli)
    weatherPath=Path(weatherPath).resolve()
    if not weatherPath.is_file():raise FileNotFoundError(weatherPath)
    cases=list(cases);methods=list(methods)
    if not cases or len(set(cases))!=len(cases) or not set(cases)<=set(CASES):raise ValueError("Invalid diagnostic cases.")
    if not methods or len(set(methods))!=len(methods) or not set(methods)<={"5R1C","7R2C","ElementRC"}:raise ValueError("Invalid diagnostic methods.")
    if not isinstance(nativeTimestep,int) or nativeTimestep<=0 or 3600%nativeTimestep:
        raise ValueError("nativeTimestep must be a positive integer divisor of 3600.")
    opts=dict(thermalOptions or {})
    # Prevent opaqueSolar or heat recovery overrides from invalidating matched
    # experiments. Controlled OSM explicitly has no recovery.
    if opts.get("heatRecoveryEfficiency",0.)!=0.:raise ValueError("Controlled cases require zero native heat recovery.")
    # These overrides would no longer describe the same OSM controls or weather.
    forbidden={"groundTemperature","northAxis","constructionOverrides","conditioningMap","schedules",
               "spaceTypeOverrides","spaceTypeMap","opaqueSolar","heatingTemp","coolingTemp","sensiblePeopleFraction"}
    if forbidden.intersection(opts):raise ValueError("Configure matched OSM inputs before running diagnostics; unsupported thermal overrides: "+str(sorted(forbidden.intersection(opts))))
    parent=Path(outputFolder).resolve();parent.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="TPY_ThermalDiagnostic_",dir=parent))
    original_weather=T.ReadEPW(weatherPath)
    year=original_weather["calendar_year"]
    tables={k:[] for k in ("annual","monthly","rooms","components","monthly_components","totals","unmatched")}
    summaries=[]; audit_rows=[]
    def update_tables():
        for key,rows in tables.items():_write_csv(root/(key+".csv"),rows)
        _write_csv(root/"input_audit.csv",audit_rows)
        # Adjacent controlled stages only, never bridge omitted stages.
        rows=[];idx={(x["case"],x["method"],x["variant"],x["metric"]):x for x in tables["annual"] if x["basis"]=="supply"}
        for j,c in enumerate(_CONTROLLED[1:],1):
            prev=_CONTROLLED[j-1]
            for m in methods:
                for k in ("heating_w","cooling_w"):
                    a=idx.get((c,m,"scheduled",k));b=idx.get((prev,m,"scheduled",k))
                    if a and b:
                        dm=a["model_kwh"]-b["model_kwh"];dr=a["reference_kwh"]-b["reference_kwh"]
                        rows.append({"case":c,"previous":prev,"method":m,"metric":k,
                            "native_delta_kwh":dm,"reference_delta_kwh":dr,"delta_error_kwh":dm-dr})
        _write_csv(root/"stage_deltas.csv",rows)
        _write_json(root/"manifest.json",{"output":str(root),"cases":summaries,"methods":methods,
                    "calendar_year":year,"source_weather":str(weatherPath),"thermal_options":opts,"native_timestep_seconds":nativeTimestep})
    def bundle():
        import zipfile
        p=root/"TPY_Diagnostic_Report.zip"
        with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.glob("*.csv")):z.write(f,f.relative_to(root))
            z.write(root/"manifest.json","manifest.json")
            for sub in root.iterdir():
                if not sub.is_dir():continue
                for rel in ("case.json","reference_status.json","translated_audit.json","run/eplusout.err","run/eplusout.rdd","expanded_hvac_audit.json"):
                    f=sub/rel
                    if f.is_file():z.write(f,f.relative_to(root))
        return p
    if progress:progress(f"Diagnostic output: {root}")
    for case in cases:
        start=time.perf_counter();folder=root/case;folder.mkdir()
        rec={"case":case,"status":"running"};summaries.append(rec);update_tables()
        try:
            if progress:progress(f"{case}: preparing paired model...")
            mm,manifest=prepare_case(model,case,year,steadyTemperature)
            _write_json(folder/"case.json",manifest)
            epw=case_weather(weatherPath,folder/"diagnostic.epw",case,steadyTemperature)
            w=T.ReadEPW(epw,calendarYear=year)
            if [r["timestamp"] for r in w["records"]]!=[r["timestamp"] for r in original_weather["records"]]:
                raise ValueError("Case weather alignment changed.")
            osm=folder/"case.osm";_check(mm.save(o.path(str(osm)),True),"case OSM save")
            audit=translated_audit(mm,folder);_write_json(folder/"translated_audit.json",audit)
            if audit["errors"]:raise ValueError("OpenStudio forward translation failed: "+str(audit["errors"]))
            # Explicit new OSW prevents unrelated inherited measures from
            # changing controlled resources. Source models with applied model
            # measures are already assembled; runtime measures are omitted.
            workflow=o.WorkflowJSON()
            workflow.setSeedFile(o.path(str(osm)));workflow.setWeatherFile(o.path(str(epw)))
            osw=folder/"case.osw";_check(workflow.saveAs(o.path(str(osw))),"case workflow save")
            if progress:progress(f"{case}: EnergyPlus reference run")
            with (folder/"cli.log").open("w",encoding="utf-8") as log:
                run=subprocess.run([cli,"run","-w",str(osw)],cwd=folder,stdout=log,stderr=subprocess.STDOUT)
            sql=folder/"run"/"eplusout.sql"
            if run.returncode!=0 or not sql.is_file():raise RuntimeError(f"EnergyPlus failed; inspect {folder/'cli.log'}")
            err=folder/"run"/"eplusout.err"
            if err.exists() and "**  Fatal  **" in err.read_text(errors="replace"):raise RuntimeError(f"EnergyPlus reported fatal errors: {err}")
            # Preserve the actual expanded HVAC text when the CLI retains it.
            expanded=next((x for x in (folder/"run"/"expanded.idf",folder/"run"/"in.idf") if x.exists()),None)
            if expanded:
                import re
                idf=re.sub(r"!.*","",expanded.read_text(errors="replace"))
                kinds=("zonehvac:idealloadsairsystem","hvactemplate:zone:idealloadsairsystem",
                       "designspecification:outdoorair","zoneventilation:designflowrate","zoneventilation:windandstackopenarea",
                       "zoneinfiltration:designflowrate","fan:zoneexhaust","zonehvac:equipmentconnections","zonehvac:equipmentlist")
                objects=[x.strip()+";" for x in idf.split(";") if x.strip().split(",",1)[0].strip().casefold() in kinds]
                _write_json(folder/"expanded_hvac_audit.json",{"source":expanded.name,"objects":objects})
            ref=diagnostic_reference(sql,w)
            _write_json(folder/"reference_status.json",{"missing":ref["missing"],"invalid":ref["invalid"],"units":ref["units"],"resolved_variables":ref["resolved_variables"]})
            if saveHourly:_write_json(folder/"reference.json",ref)
            for method in methods:
                if progress:progress(f"{case}: {method}")
                g=T.ByEnergyModel(mm,template=template,method=method,**opts)
                for row in audit_model(g):audit_rows.append({"case":case,"method":method,**row})
                variants=("scheduled","design","none") if case=="baseline" and baselineSensitivities else ("scheduled",)
                if case=="baseline" and any(z.get("hvac",{}).get("person_basis")=="design" for z in g["zones"]):
                    variants=("configured",)+variants if baselineSensitivities else ("configured",)
                for variant in variants:
                    q=ventilation_variant(g,variant)
                    result=T.Run(q,weather=w,warmupDays=warmupDays,includeDiagnostics=True,timestep=nativeTimestep)
                    if saveHourly:
                        T.ExportToJSON(q,folder/f"{method}_{variant}_graph.json",overwrite=True)
                        T.ExportResultsToJSON(result,folder/f"{method}_{variant}_results.json",overwrite=True)
                    report=compare_diagnostic(result,ref,q,case,variant,manifest)
                    for key,rows in report.items():tables[key].extend(rows)
                    update_tables()
            rec.update(status="completed",elapsed_seconds=time.perf_counter()-start)
            update_tables()
        except Exception as exc:
            rec.update(status="failed",error=str(exc),elapsed_seconds=time.perf_counter()-start);update_tables();bundle()
            raise RuntimeError(f"Diagnostic case {case!r} failed. Partial evidence: {root}") from exc
    package=bundle()
    if progress:progress(f"Compact report: {package}")
    return {"output_folder":str(root),"report_zip":str(package),"cases":summaries,**tables,"input_audit":audit_rows}


def hourly_result(result):
    """Average complete regular sub-hourly interval rates to hourly rates.

    Native integrated summary and substep peaks are kept; the resulting series
    and benchmark peaks from those series correspond to hourly mean loads.
    This operation never interpolates missing or thinned samples.
    """
    import copy, numpy as np
    step=result["timestep_seconds"]
    if result.get("store_every")!=1 or step<=0 or 3600%step:
        raise ValueError("Complete equal substeps dividing one hour required.")
    if step==3600:return copy.deepcopy(result)
    n=int(3600//step);ts=[dt.datetime.fromisoformat(t) for t in result["timestamps"]]
    if not ts or ts[0].minute or ts[0].second or ts[0].microsecond or len(ts)%n or any((b-a).total_seconds()!=step for a,b in zip(ts,ts[1:])):
        raise ValueError("Subhourly result is not aligned to complete hours.")
    def average(series):
        out={}
        for k,values in series.items():
            if len(values)!=len(ts):raise ValueError("Incomplete result series: "+k)
            blocks=[values[i:i+n] for i in range(0,len(values),n)]
            out[k]=[None if any(v is None for v in block) else float(np.mean(block)) for block in blocks]
        return out
    q=copy.deepcopy(result)
    q["timestamps"]=result["timestamps"][::n];q["timestep_seconds"]=3600
    q["source_timestep_seconds"]=step
    q["building"]["series"]=average(result["building"]["series"])
    q["zones"]={k:average(v) for k,v in result["zones"].items()}
    if "components" in result:
        q["components"]["building_series"]=average(result["components"]["building_series"])
        q["components"]["zone_series"]={k:average(v) for k,v in result["components"]["zone_series"].items()}
    for k in ("node_temperatures_c","edge_heat_flow_w"):
        if k in result:q[k]=average(result[k])
    return q


def timestep_convergence(graph,weather,timesteps=(3600,1800,900),warmupDays=7,**runOptions):
    """Compare hourly mean loads and integrated energy to the finest native step."""
    import numpy as np
    from topologicpy.ThermalModel import ThermalModel as T
    steps=list(timesteps)
    if not steps or len(set(steps))!=len(steps) or any(not isinstance(x,int) or x<=0 or 3600%x for x in steps):
        raise ValueError("Unique positive integral hour divisors required.")
    if runOptions.get("storeEvery",1)!=1:raise ValueError("Convergence requires all steps.")
    outputs={step:T.Run(graph,weather=weather,timestep=step,warmupDays=warmupDays,**runOptions) for step in steps}
    hourly={step:hourly_result(r) for step,r in outputs.items()}
    fine=min(steps);rows=[]
    for step in sorted(steps,reverse=True):
        for metric in ("heating_w","cooling_w","zone_heating_proxy_w","zone_cooling_proxy_w"):
            x=hourly[step]["building"]["series"][metric];y=hourly[fine]["building"]["series"][metric]
            row=_metric(x,y,hourly[fine]["timestamps"])
            rows.append({"method":graph["method"],"timestep_seconds":step,"reference_timestep_seconds":fine,
                         "metric":metric,**row,"native_substep_peak_w":max(outputs[step]["building"]["series"][metric])})
    return rows


def run_benchmark_suite(benchmarks, outputFolder, **options):
    """Run independent source OSM/EPW benchmark pairs (including external test cases).

    Each case maps name, model, weatherPath and optional template/options.
    The caller supplies verified matching models and climate data. No ASHRAE
    acceptance ranges or conformance are inferred from case labels.
    """
    import re
    root=Path(outputFolder).resolve();root.mkdir(parents=True,exist_ok=True)
    cases=list(benchmarks);names=[str(c["name"]) for c in cases]
    if not names or len(set(names))!=len(names) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",x) for x in names):
        raise ValueError("Unique filesystem-safe benchmark case names required.")
    rows=[]
    for c,name in zip(cases,names):
        local={**options,**c.get("options",{})}
        local.setdefault("template",c.get("template","MixedUse"))
        result=run_diagnostics(c["model"],c["weatherPath"],root/name,**local)
        rows.extend({"benchmark":name,**row} for row in result["annual"])
    _write_csv(root/"suite_annual.csv",rows)
    return rows


# ---- Analytical checks, annual cases and benchmark reports ----
import csv
import platform
import re
import tempfile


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
    from topologicpy.ThermalModel import ASSETS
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
                "thermal_release":"0.8.4b","osm_glazing_model":glazing,
                "source_sha256":{n:_sha(Path(__file__).with_name(n+".py")) for n in ("ThermalGraph","ThermalModel","ThermalValidation")}}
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
                result=run_diagnostics(model,weather_path,folder,osBinaryPath=osBinaryPath,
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
                    report=compare_diagnostic(r,ref,g,comparison_case,variant,case_manifest)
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
        case_weather(src,dest,"internal_gains")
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


# ---- Engine comparisons and annual thermal fabric fixtures ----
def _compare(native,reference):
    """Compare same physical graph, all zones and exact time index. No interpolation."""
    if reference.get("backend")=="eureca" and native.get("method")!=reference.get("method"):
        raise ValueError("EUReCA method comparison requires the corresponding native 5R1C or 7R2C method.")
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
                           peak_error_pct=100*(peak-rp)/rp if rp>10. else None,
                           cv_rmse_pct=100*float(np.sqrt(np.mean(err**2)))/float(y.mean()) if y.mean()>1. else None,
                           peak_model_timestamp=native["timestamps"][int(np.argmax(x))] if peak>0 else None,
                           peak_reference_timestamp=reference["timestamps"][int(np.argmax(y))] if rp>0 else None)
            row["p95_abs_error"]=float(np.quantile(np.abs(err),.95))
            rows.append(row)
    return rows



_FABRIC_CASES = (600, 610, 620, 630, 640, 650, 660, 670, 680, 685, 695, 900, 910, 920, 930, 940, 950, 960, 980, 985, 995)


def _fabric_model(case):
    from copy import deepcopy
    def assembly(name, inside_first):
        layers=[]
        for d,k,r,c in reversed(inside_first):
            layers.append(dict(kind="solid" if r else "massless",thickness_m=d,conductivity_w_mk=k,density_kg_m3=r,
                specific_heat_j_kgk=c,resistance_m2k_w=d/k,capacity_j_m2k=d*r*c))
        return dict(name=name,kind="opaque",layers=layers,solar_absorptance=.6,
            resistance_m2k_w=sum(x["resistance_m2k_w"] for x in layers),capacity_j_m2k=sum(x["capacity_j_m2k"] for x in layers))

    def profile(hour,values,kind="temperature"):
        day=[[0,420,hour*60],values]
        return dict(kind=kind,default=day,holiday=day,summer=day,winter=day,rules=[])

    def make(case):
        heavy=case>=900
        variant=case-300 if heavy else case
        if case==960:heavy=False
        insulated=variant in (680,695)
        model=ThermalGraph.NativeModel(ThermalValidation.DenverCases()['D600'])
        s=model['surfaces']
        z=dict(id="Test",name="Test",floor_area_m2=48.,volume_m3=129.6,category="ClosedOffice",
               conditioning=dict(mode="conditioned",heating=20.,cooling=27.),program=model["zones"][0]["program"])
        zones=[z]; schedules={}
        def materials(heavy):
            wall=assembly("wall",[(.1,.51,1400,1000) if heavy else (.012,.16,950,840),
                ((.2452 if heavy else .25),.04,10,1400) if insulated else ((.0615,.04,10,1400) if heavy else (.066,.04,12,840)),
                (.009,.14,530,900)])
            roof=assembly("roof",[(.010,.16,950,840),(.4,.04,12,840) if insulated else (.1118,.04,12,840),(.019,.14,530,900)])
            floor=assembly("floor",[(.08,1.13,1400,1000),(1.007,.04,0,0)] if heavy else [(.025,.14,650,1200),(1.003,.04,0,0)])
            return dict(wall=wall,roof=roof,floor=floor)
        mats=materials(heavy)
        if case==960:
            sun=deepcopy(z);sun.update(id="Sun",name="Sun",floor_area_m2=16.,volume_m3=43.2,conditioning="unconditioned",
                program=dict(ventilation=dict(per_zone=z['program']['ventilation']['per_zone']/3)))
            zones.append(sun)
            for f in s:
                if f['id'] in ('south','left','right'):f['owners']=['Sun']
            for f in list(s):
                if f['id'] in ('west','east','floor','roof'):
                    a=deepcopy(f);a['owners']=['Sun'];a['id']='sun_'+f['id'];a['area_m2']/=3;s.append(a)
            s.append(dict(id='shared',owners=['Test','Sun'],area_m2=21.6,boundary='interior',kind='wall',normal=[0,-1,0],
                          construction=assembly("common",[(.2,.51,1400,1000)])))
        for f in s:
            if f['kind']!='window' and f['id']!='shared':
                f['construction']=deepcopy((materials(True) if f['owners']==['Sun'] else mats)[f['kind']])
            if variant in (620,630):
                if f['id']=='south':f['area_m2']+=12
                if f['id'] in ('east','west'):f['area_m2']-=6
                if f['kind']=='window':f['normal']=[1 if f['id']=='left' else -1,0,0]
            if f['kind']=='window' and case in (660,670):
                u,g=(1/(.55814+.00318+.00305+1/4.5+1/17.8),.44) if case==660 else (1/(.00305+1/7.8+1/16),.864)
                f['construction']=dict(kind='glazing',name=str(case),shgc=g,u_w_m2k=u,capacity_j_m2k=0.)
        if variant==640:
            schedules["heat"]=profile(23,[10.,20.,10.]);z["heating_schedule"]="heat"
        if variant==650:
            z['conditioning']['heating']=-999.
            schedules["cool"]=profile(18,[999.,27.,999.]);z["cooling_schedule"]="cool"
            vent=z['program']['ventilation'];factor=1+1700/(.5*129.6)
            vent["per_zone"]*=factor;vent["schedule"]="vent"
            schedules["vent"]=profile(18,[1.,1/factor,1.],"fractional")
        if variant in (685,695):
            schedules["fixed"]=profile(23,[20.,20.,20.]);z.update(heating_schedule="fixed",cooling_schedule="fixed")
        for f in s:
            c=f["construction"]
            hc,he={"wall":(2.2,11.9),"roof":(1.8,14.4),"floor":(2.2,.8),"window":(2.4,8.)}[f["kind"]]
            c["TPY_films"]=dict(inside_convective=hc,inside_radiative=5.13,outside_convective=he,outside_radiative=4.14)
            if f["kind"]=="window":
                core={660:.55814+.00318+.00305,670:.00305}.get(case,1/5.208+.006096)
                c["u_w_m2k"]=1/(core+1/(hc+5.13)+1/(he+4.14))
            if f["boundary"]=="outdoors":c["TPY_sky_deficit_k"]=11.
            if f["kind"]=="window":
                if variant in (610,630):c["TPY_recess_m"]=[3.,2.,1.,.5,1. if variant==630 else 0.]
                curve,diffuse={660:([.440,.443,.438,.432,.422,.403,.361,.278,.148,0.],.377),
                   670:([.864,.864,.862,.859,.851,.831,.785,.673,.424,0.],.787)}.get(case,
                   ([.769,.768,.766,.761,.748,.718,.651,.509,.267,0.],.670))
                c["TPY_g_table"]=dict(interpolation="cosine",angles_deg=list(range(0,91,10)),g=curve,diffuse=diffuse)
        return ThermalModel.ByZones(zones,s,method="ElementRC",solarModel="surface",schedules=schedules,glazingModel="angular",elementDiscretization="five_node")

    return make(case)


class ThermalValidation:
    """Static API for thermal diagnostics and reproducible comparisons."""

    @staticmethod
    def ValidationCases():
        """
        Creates four reusable physical models for comparative simulations.

        Returns
        -------
        dict
            Canonical dictionaries keyed by light, heavy, pair and stack.
        """
        out={}
        for name,n,stack,cap in [("light",1,False,40000.),("heavy",1,False,220000.),
                                 ("pair",2,False,120000.),("stack",3,True,120000.)]:
            zones=[];surfaces=[]
            opaque=dict(name=name,kind="opaque",resistance_m2k_w=3.,capacity_j_m2k=cap,layers=[],solar_absorptance=.6)
            glass=dict(name="Window",kind="glazing",u_w_m2k=1.6,shgc=.55,capacity_j_m2k=0.)
            def face(label,area,kind,normal,other=None):
                surfaces.append(dict(id=zid+"_"+label,owners=[zid,other] if other else [zid],area_m2=area,
                    kind=kind,boundary="interior" if other else "outdoors",normal=normal,
                    construction=copy.deepcopy(glass if kind=="window" else opaque)))
            for i in range(n):
                zid="Z"+str(i+1)
                zones.append(dict(id=zid,name=zid,category="ClosedOffice",floor_area_m2=30.,volume_m3=90.,
                    conditioning=dict(mode="conditioned",heating=20.-i,cooling=25.+i),
                    program=dict(ventilation=dict(per_zone=.0125))))
                face("south",14.,"wall",[0.,-1.,0.])
                face("glass",4.,"window",[0.,-1.,0.])
                face("north",18.,"wall",[0.,1.,0.])
                if stack or i==0:face("west",15.,"wall",[-1.,0.,0.])
                if stack or i==n-1:face("east",15.,"wall",[1.,0.,0.])
                if not stack or i==0:face("base",30.,"floor",[0.,0.,-1.])
                if not stack or i==n-1:face("roof",30.,"roof",[0.,0.,1.])
                if i<n-1:face("shared",30. if stack else 15.,"floor" if stack else "wall",
                              [0.,0.,1.] if stack else [1.,0.,0.],"Z"+str(i+2))
            out[name]=ThermalGraph.ByThermalModel(ThermalModel.ByZones(zones,surfaces,method="ElementRC",glazingModel="angular"))
        return out


    @staticmethod
    def BenchmarkAnnual(graph, weatherFilePath, method="ElementRC", holidays=None, keepHourly=False,
                        progress=None, nativeFirst=True, cacheFolder=None, refresh=False):
        """
        Runs a paired annual comparison with pyBuildingEnergy 2.5.0.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        weatherFilePath : str or pathlib.Path
            Path to a complete hourly EPW for a non-leap year.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is 'ElementRC'.
        holidays : iterable of str, optional
            Holiday dates as YYYY-MM-DD or recurring MM-DD values for schedule selection. Default
            is None.
        keepHourly : bool, optional
            Include the two hourly engine outputs in the report. Default is False.
        progress : callable, optional
            Callback receiving progress messages, for example print. Default is None.
        nativeFirst : bool, optional
            Run TopologicPy before pyBuildingEnergy. Default is True.
        cacheFolder : str or pathlib.Path, optional
            Directory for complete per-engine results. None disables caching. A cache hit reports
            the original timing. Default is None.
        refresh : bool, optional
            Recompute the runs even when matching cached results exist. Default is False.

        Returns
        -------
        dict
            Monthly totals, errors, workflow timings, forcing audit, warnings and optional hourly
            results. Completed runs may be cached separately.
        """
        # Cache only complete normalised engine results. No pickle or solver state.
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        import threading, tempfile, os, gzip, re, platform
        holidays=sorted(set(holidays or []))
        def fingerprint(name):
            files=["ThermalGraph.py","ThermalValidation.py","ThermalModel.py"]
            deps=["numpy","scipy"]+([] if name=="native" else ["pybuildingenergy","pandas","pvlib"])
            spec=dict(schema=1,graph=key,weather=sha,holidays=holidays,engine=name,
                method=method if name=="native" else "ISO52016",python=platform.python_version(),
                packages={k:importlib.metadata.version(k) for k in deps},
                code={k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in files})
            return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        def persist(path,token,data):
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:tmp=Path(f.name)
                with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=2) as f:
                    json.dump(dict(key=token,result=data),f,allow_nan=False,separators=(",",":"))
                os.replace(tmp,path)
            finally:
                if tmp:tmp.unlink(missing_ok=True)
        def eta(message):
            match=re.search(r"(\d+)/(\d+)",str(message))
            if match:
                i,n=map(int,match.groups())
                now=time.perf_counter()
                if not first:first.append((i,now))
                count=i-first[0][0]
                if count>0:
                    remaining=(now-first[0][1])*(n-i)/count
                    message+=f" | elapsed {(now-start)/60:.1f} min | estimated remaining {remaining/60:.1f} min"
            progress(message)
        try:
            import psutil
            rss=psutil.Process().memory_info
        except ImportError:
            rss=None
        if method not in ("ElementRC","5R1C","7R2C"):raise ValueError("Unknown method")
        key=ThermalGraph.Hash(graph)
        path=Path(weatherFilePath).resolve()
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        results={};timing={}
        for name in (("native","pybuildingenergy") if nativeFirst else ("pybuildingenergy","native")):
            first=[]
            if progress:progress(name)
            if cacheFolder is not None:
                folder=Path(cacheFolder).expanduser().resolve()
                folder.mkdir(parents=True,exist_ok=True)
                token=fingerprint(name)
                path_cache=folder/(name+"_"+token+".json.gz")
                if path_cache.exists() and not refresh:
                    with gzip.open(path_cache,"rt",encoding="utf-8") as fh:entry=json.load(fh)
                    item=entry["result"]
                    if (entry["key"]!=token or item["backend"]!=name or item["weather_sha256"]!=sha
                        or item["holidays"]!=holidays or item.get("canonical_sha256",item["model_hash"])!=key
                        or len(item["timestamps"])!=8760 or item["method"]!=(method if name=="native" else "ISO52016")
                        or (name!="native" and not item["forcing_audit_pass"])):
                        raise ValueError("Invalid cached result. Inspect the file or use refresh=True.")
                    results[name]=item
                    timing[name]=dict(cached=True,original_engine_call_seconds=item["timing"]["engine_call_seconds"])
                    if progress:progress("Reused "+str(path_cache))
                    continue
            stop=threading.Event()
            samples=[rss().rss] if rss else []
            def monitor():
                while not stop.wait(.02):samples.append(rss().rss)
            if rss:
                worker=threading.Thread(target=monitor,daemon=True)
                worker.start()
            start=time.perf_counter()
            try:
                result=ThermalGraph.RunAnnual(graph,backend=name,weatherFilePath=path,holidays=holidays,
                    **(dict(method=method,repeatDecember=True) if name=="native" else {"progress":eta if progress else None}))
            finally:
                elapsed=time.perf_counter()-start
                stop.set()
                if rss:worker.join();samples.append(rss().rss)
            if result["weather_sha256"]!=sha or ThermalGraph.Hash(graph)!=key:
                raise ValueError("Inputs changed during annual comparison")
            if cacheFolder is not None:
                persist(path_cache,token,result)
                if progress:progress("Saved "+str(path_cache))
            results[name]=result
            timing[name]=dict(result["timing"],wall_s=elapsed,cached=False,
                peak_process_mib=max(samples)/1048576 if rss else None,
                rss_growth_mib=(max(samples)-samples[0])/1048576 if rss else None)
        a,b=results["native"],results["pybuildingenergy"]
        metrics=ThermalValidation.Compare(a,b)
        if len(metrics)!=2+5*len(a["zones"]):raise ValueError("Incomplete comparison metrics")
        months=np.array([int(t[5:7]) for t in a["timestamps"]])
        monthly=[]
        for k in ("heating_w","cooling_w"):
            x,y=[np.asarray(r["building"]["series"][k]) for r in (a,b)]
            for mo in range(1,13):
                xx,yy=x[months==mo],y[months==mo]
                monthly.append(dict(month=mo,metric=k,native_kwh=float(xx.sum()/1000),
                    reference_kwh=float(yy.sum()/1000),bias_w=float((xx-yy).mean()),
                    native_only_hours=int(((xx>1)&(yy<=1)).sum()),reference_only_hours=int(((yy>1)&(xx<=1)).sum())))
        report=dict(schema="TPY_AnnualComparison_083",graph=key,weather=sha,method=method,
            version=b["engine_version"],metrics=metrics,monthly=monthly,timing=timing,
            warnings=b["engine_warnings"],audit=b["forcing_audit"],differences=b["translation_differences"],
            diagnostics=a["solver_diagnostics"],holidays=a["holidays"],native_first=nativeFirst)
        if keepHourly:report["hourly"]=results
        return report


    @staticmethod
    def Standard140Case(case, asDictionary=True, positions=None):
        """
        Builds one annual thermal fabric test case for ASHRAE Standard 140.

        Parameters
        ----------
        case : int
            One of the 21 annual thermal fabric cases. Supported numbers are 600, 610, 620, 630,
            640, 650, 660, 670, 680, 685, 695, 900, 910, 920, 930, 940, 950, 960, 980, 985 and 995.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is True.
        positions : dict, optional
            Map every zone ID to an XYZ triple in metres or a record with xyz_m. Boundary positions
            are optional. Display coordinates require a TGraph and have no effect on the solution.
            Default is None.

        Returns
        -------
        dict or TGraph
            Physical model with the convective film option and angular glazing. The caller supplies
            the weather when running the simulation.
        """
        if type(case) is not int or case not in _FABRIC_CASES:
            raise ValueError("Expected an annual fabric case number")
        physical = ThermalGraph.ByThermalModel(_fabric_model(case))
        if asDictionary and positions is None:
            return physical
        return ThermalGraph.Graph(physical, asDictionary=asDictionary, positions=positions)


    @staticmethod
    def Standard140Score(annual, limits=None):
        """
        Grades the two annual thermal fabric groups using signed differences and inclusive bounds.

        Parameters
        ----------
        annual : dict
            All 21 integer case IDs mapped to heat and cool values in MWh. Use unrounded annual
            loads.
        limits : iterable of dict, optional
            Verified Annex A3 rows with test, metric, lower and upper fields in MWh. Omit to
            calculate differences without grading them. Default is None.

        Returns
        -------
        dict
            Forty individual checks and two group decisions. Without limits, the status is
            UNVERIFIED. Other test groups are outside this assessment.
        """
        if set(annual)!=set(_FABRIC_CASES):
            raise ValueError("Expected exactly 21 annual fabric cases")
        values={}
        for case,row in annual.items():
            for metric in ("heat","cool"):
                values[case,metric]=_num(row[metric],"annual MWh",0.)
        bounds={}
        if limits is not None:
            canonical=[]
            for row in limits:
                key=(str(row["test"]),row["metric"])
                lo,hi=float(row["lower"]),float(row["upper"])
                if key in bounds or not math.isfinite(lo+hi) or lo>hi:
                    raise ValueError("Invalid or duplicate range")
                bounds[key]=(lo,hi)
                left,_,right=key[0].partition("-")
                canonical.append([key[1],int(left),int(right or 0),lo,hi])
            data=json.dumps(sorted(canonical),separators=(",",":")).encode()
            if hashlib.sha256(data).hexdigest()!="6a80e54bbf8980e763ff11a27d60987ec9845bb47cf96ab6dc1fa7abbf28873a":
                raise ValueError("Ranges differ from the verified Annex A3 tables")
        checks=[]
        for case in _FABRIC_CASES:
            parent={600:0,900:0,630:620,930:920,695:685,995:985}.get(case,600 if case<900 else 900)
            left,right=(parent,case) if case==910 else (case,parent)
            label=f"{left}-{right}" if right else str(left)
            for metric in ("heat","cool"):
                if metric=="heat" and case in (650,950):
                    continue
                value=values[left,metric]-(values[right,metric] if right else 0.)
                status="UNVERIFIED"
                if bounds:
                    lo,hi=bounds[label,metric]
                    status="PASS" if lo<=value<=hi else "FAIL"
                checks.append(dict(group="low" if case<900 else "high",test=label,
                                   metric=metric,MWh=value,status=status))
        groups=[]
        for group,required in (("low",18),("high",17)):
            subset=[r for r in checks if r["group"]==group]
            passed=sum(r["status"]=="PASS" for r in subset) if bounds else None
            groups.append(dict(group=group,passed=passed,total=len(subset),required=required,
                status="UNVERIFIED" if passed is None else "PASS" if passed>=required else "FAIL"))
        return dict(checks=checks,groups=groups)


    @staticmethod
    def DenverCases():
        """
        Creates the earlier simplified Denver reference models.

        Returns
        -------
        dict
            D600 and D900 physical dictionaries with equivalent resistance and heat capacity. Use
            Standard140Case for the detailed fixtures.
        """
        out={}
        def material(name,layers):
            return dict(kind="opaque",name=name,layers=[],solar_absorptance=.6,
                        resistance_m2k_w=sum(d/k for d,k,r,c in layers),
                        capacity_j_m2k=sum(d*r*c for d,k,r,c in layers))
        roof=material("roof",[(.010,.16,950,840),(.1118,.04,12,840),(.019,.14,530,900)])
        for heavy in (False,True):
            wall=material("wall",([(.1,.51,1400,1000),(.0615,.04,10,1400)] if heavy else
                                   [(.012,.16,950,840),(.066,.04,12,840)])+[(.009,.14,530,900)])
            floor=material("floor",[(.08,1.13,1400,1000),(1.007,.04,0,0)] if heavy else
                           [(.025,.14,650,1200),(1.003,.04,0,0)])
            window=dict(kind="glazing",name="double",u_w_m2k=1/(1/5.208+.006096+1/4.5+1/17.8),
                        shgc=.769,capacity_j_m2k=0.)
            z=dict(id="Test",name="Test",category="ClosedOffice",floor_area_m2=48.,volume_m3=129.6,
                   conditioning=dict(mode="conditioned",heating=20.,cooling=27.),
                   program=dict(equipment=dict(watts=200/48,radiant=.6),
                                ventilation=dict(per_zone=.5*129.6/3600*1.0156*1015/1200)))
            faces=[]
            for label,area,normal,c in [("south",9.6,[0,-1,0],wall),("north",21.6,[0,1,0],wall),
                    ("west",16.2,[-1,0,0],wall),("east",16.2,[1,0,0],wall),("roof",48,[0,0,1],roof),
                    ("floor",48,[0,0,-1],floor),("left",6,[0,-1,0],window),("right",6,[0,-1,0],window)]:
                faces.append(dict(id=label,owners=["Test"],boundary="outdoors",area_m2=area,normal=normal,
                    kind="window" if c is window else label if label in ("floor","roof") else "wall",
                    shade_factor=0. if label=="floor" else 1.,construction=copy.deepcopy(c)))
            out["D900" if heavy else "D600"]=ThermalGraph.ByThermalModel(
                ThermalModel.ByZones([z],faces,method="ElementRC",glazingModel="angular"))
        return out


    @staticmethod
    def Compare(native,reference):
        """
        Compares two audited annual runs with matching weather, zones and timestamps.

        Parameters
        ----------
        native : dict
            Native annual result from ThermalGraph.RunAnnual, including the canonical graph hash.
        reference : dict
            Audited annual output from the external engine for the same physical graph, weather and
            calendar.

        Returns
        -------
        list of dict
            Errors by metric for the building and each zone, with integrated energy and peak loads
            where applicable.
        """
        return _compare(native,reference)


    @staticmethod
    def PrepareEnergyPlus(model, calendarYear=2001):
        """
        Clone the assembled OSM and request hourly ideal sensible supply loads.

        Office/other seed ideal loads need to be present. Supply-side sensible loads
        include outdoor air treatment; heat recovery, economizer and humidity
        controls should be disabled or explicitly reconciled for a fair comparison.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.
        calendarYear : int, optional
            Calendar year for the simulation and weather alignment. Default is 2001.

        Returns
        -------
        openstudio.model.Model
            Cloned, configured reference model.
        """
        return prepare_energyplus(model, calendarYear)

    @staticmethod
    def HourlyReference(sqlPath, weather):
        """
        Read a full building hourly sensible-load series from EnergyPlus SQLite.

        All ideal system keys are summed. Refuses missing, partial, duplicate or
        non-hourly weather-run data. Uses the weather calendar for timestamp
        alignment, since typical EPWs are often assembled from different years.

        Parameters
        ----------
        sqlPath : str or pathlib.Path
            Path to the EnergyPlus output SQLite database.
        weather : dict
            Weather dictionary with aligned time records.

        Returns
        -------
        dict
            Aligned timestamps and hourly sensible loads in W.
        """
        return hourly_reference(sqlPath, weather)

    @staticmethod
    def PrepareDiagnosticEnergyPlus(model, calendarYear=2001):
        """
        Clone and request the audited hourly reference variables.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.
        calendarYear : int, optional
            Calendar year for the simulation and weather alignment. Default is 2001.

        Returns
        -------
        openstudio.model.Model
            Cloned model with diagnostic output requests.
        """
        return prepare_diagnostic_energyplus(model, calendarYear)

    @staticmethod
    def DiagnosticReference(sqlPath, weather, requireLoads=True):
        """
        Read aligned hourly E+ variables, retaining reporting keys and missingness.

        Missing optional outputs are named in 'missing'; incomplete/duplicated
        outputs are named in 'invalid' and are never treated as zeros.
        Annual and partial contiguous hourly periods are accepted when timestamps
        exactly agree.  Energy variables in J are converted to mean W.

        Parameters
        ----------
        sqlPath : str or pathlib.Path
            Path to the EnergyPlus output SQLite database.
        weather : dict
            Weather dictionary with aligned time records.
        requireLoads : bool, optional
            Require the reference sensible-load outputs. Default is True.

        Returns
        -------
        dict
            Aligned reference variables with reporting keys and missingness.
        """
        return diagnostic_reference(sqlPath, weather, requireLoads)

    @staticmethod
    def CaseWeather(source, destination, case, steadyTemperature=5.0):
        """
        Write a fresh case-specific EPW, keeping record alignment.

        Steady transmission: fixed dry bulb, dewpoint, RH, horizontal IR, 2 m/s
        wind, no sun. Non-solar stages: zero shortwave and illuminance, retaining
        actual dry bulb and longwave. Baseline/solar/schedules: exact copy.
        The steady EPW is a synthetic engineering experiment, not a climate file.

        Parameters
        ----------
        source : str or pathlib.Path
            Source EPW path.
        destination : str or pathlib.Path
            Destination file path.
        case : str
            Diagnostic stage identifier from CASES.
        steadyTemperature : float, optional
            Outdoor dry-bulb temperature in degrees Celsius for steady transmission.
            Default is 5.0.

        Returns
        -------
        pathlib.Path
            Path to the generated case-specific EPW.
        """
        return case_weather(source, destination, case, steadyTemperature)

    @staticmethod
    def PrepareCase(model, case, calendarYear=2001, steadyTemperature=5.0, heatingTemp=20.0, coolingTemp=25.0, activityW=120.0, sensiblePeopleFraction=0.6):
        """
        Create an independent, controlled OSM clone and a manifest.

        Requires one Space per thermal zone, ideal loads (implicit or explicit)
        and the seed's supported load types. Controlled cases use explicitly
        configured ideal air systems rather than implicit template defaults.
        Originals are never modified. Steady/dynamic keep full opaque mass; only
        the steady case removes the weather excitation after warmup.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.
        case : str
            Diagnostic stage identifier from CASES.
        calendarYear : int, optional
            Calendar year for the simulation and weather alignment. Default is 2001.
        steadyTemperature : float, optional
            Outdoor dry-bulb temperature in degrees Celsius for steady transmission.
            Default is 5.0.
        heatingTemp : float, optional
            Heating setpoint in degrees Celsius. Default is 20.0.
        coolingTemp : float, optional
            Cooling setpoint in degrees Celsius. Default is 25.0.
        activityW : float, optional
            Metabolic activity per person in W. Default is 120.0.
        sensiblePeopleFraction : float, optional
            Fraction of people activity represented as sensible heat. Default is 0.6.

        Returns
        -------
        tuple
            Controlled OpenStudio model and case manifest.
        """
        return prepare_case(model, case, calendarYear, steadyTemperature, heatingTemp, coolingTemp, activityW, sensiblePeopleFraction)

    @staticmethod
    def VentilationVariant(graph, basis):
        """
        Return an independent baseline sensitivity graph: scheduled/design/none.

        'none' disables mechanical outdoor air only, retaining infiltration.
        Sensitivities do not modify or calibrate the reference simulation.

        Parameters
        ----------
        graph : dict
            Thermal graph dictionary used by the diagnostic or benchmark workflow.
        basis : str
            Mechanical outdoor air basis: scheduled, design or none.

        Returns
        -------
        dict
            Independent graph dictionary with modified mechanical outdoor air.
        """
        return ventilation_variant(graph, basis)

    @staticmethod
    def AuditModel(graph):
        """
        Inspect shared native model inputs. No changes to the graph.

        Parameters
        ----------
        graph : dict
            Thermal graph dictionary used by the diagnostic or benchmark workflow.

        Returns
        -------
        list
            Rows describing the model inputs.
        """
        return audit_model(graph)

    @staticmethod
    def TranslatedAudit(model, directory):
        """
        Capture actual OpenStudio forward-translation and HVAC input text.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.
        directory : str or pathlib.Path
            Output directory for translated model evidence.

        Returns
        -------
        dict
            Forward-translation object counts, warnings and errors.
        """
        return translated_audit(model, directory)

    @staticmethod
    def CompareDiagnostic(result, reference, graph, case, variant='scheduled', manifest=None):
        """
        Generate building, month, room and component comparisons.

        Full native HVAC includes outdoor air. The primary comparison uses E+
        supply-side sensible demand. The separate zone-side proxy subtracts the
        ventilation heat requirement per zone before splitting heat/cool; this is
        an approximation and is kept in a separate comparison basis.

        Parameters
        ----------
        result : dict
            Native simulation result with time series.
        reference : dict
            Aligned independent simulation outputs.
        graph : dict
            Thermal graph dictionary used by the diagnostic or benchmark workflow.
        case : str
            Diagnostic stage identifier from CASES.
        variant : str, optional
            Ventilation variant label used in comparison tables. Default is 'scheduled'.
        manifest : dict, optional
            Optional case manifest. Default is None.

        Returns
        -------
        dict
            Annual, monthly, zone and component comparisons.
        """
        return compare_diagnostic(result, reference, graph, case, variant, manifest)

    @staticmethod
    def RunDiagnostics(model, weatherPath, outputFolder, template='MixedUse', osBinaryPath=None, cases=CASES, methods=('5R1C', '7R2C', 'ElementRC'), warmupDays=14, baselineSensitivities=True, saveHourly=True, steadyTemperature=5.0, thermalOptions=None, progress=print, nativeTimestep=3600):
        """
        Run one EnergyPlus reference per case and every native formulation.

        Writes evidence incrementally in a new timestamped directory. Failure
        propagates with evidence already preserved; no stale SQLite is reused.
        The cloned OSM is retained for every experiment. No original file changes.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled model to be used as the independent reference.
        weatherPath : str or pathlib.Path
            Path to the source EPW weather file.
        outputFolder : str or pathlib.Path
            Directory for generated reports and evidence.
        template : str, optional
            Portable seed archetype. Default is 'MixedUse'.
        osBinaryPath : str or pathlib.Path, optional
            OpenStudio CLI executable path; None uses discovery. Default is None.
        cases : sequence, optional
            Diagnostic stage identifiers. Default is CASES.
        methods : sequence, optional
            Native thermal calculation methods. Default is ('5R1C', '7R2C', 'ElementRC').
        warmupDays : int, optional
            Number of warm-up days. Default is 14.
        baselineSensitivities : bool, optional
            Include mechanical outdoor air sensitivity variants. Default is True.
        saveHourly : bool, optional
            Save hourly time series to the evidence archive. Default is True.
        steadyTemperature : float, optional
            Outdoor dry-bulb temperature in degrees Celsius for steady transmission.
            Default is 5.0.
        thermalOptions : dict, optional
            Additional native thermal model options. Default is None.
        progress : callable, optional
            Progress callback; None suppresses progress output. Default is print.
        nativeTimestep : int, optional
            Native timestep in seconds. Default is 3600.

        Returns
        -------
        dict
            Diagnostic results, output directory and report archive.
        """
        return run_diagnostics(model, weatherPath, outputFolder, template, osBinaryPath, cases, methods, warmupDays, baselineSensitivities, saveHourly, steadyTemperature, thermalOptions, progress, nativeTimestep)

    @staticmethod
    def HourlyResult(result):
        """
        Average complete regular sub-hourly interval rates to hourly rates.

        Native integrated summary and substep peaks are kept; the resulting series
        and benchmark peaks from those series correspond to hourly mean loads.
        This operation never interpolates missing or thinned samples.

        Parameters
        ----------
        result : dict
            Native simulation result with time series.

        Returns
        -------
        dict
            Result with hourly mean rate series and preserved integrated summary.
        """
        return hourly_result(result)

    @staticmethod
    def TimestepConvergence(graph, weather, timesteps=(3600, 1800, 900), warmupDays=7, **runOptions):
        """
        Compare hourly mean loads and integrated energy to the finest native step.

        Parameters
        ----------
        graph : dict
            Thermal graph dictionary used by the diagnostic or benchmark workflow.
        weather : dict
            Weather dictionary with aligned time records.
        timesteps : sequence, optional
            Native timesteps in seconds to compare. Default is (3600, 1800, 900).
        warmupDays : int, optional
            Number of warm-up days. Default is 7.
        **runOptions : keyword arguments
            Additional options passed to the native solver.

        Returns
        -------
        list
            Convergence comparison rows.
        """
        return timestep_convergence(graph, weather, timesteps, warmupDays, **runOptions)

    @staticmethod
    def RunBenchmarkSuite(benchmarks, outputFolder, **options):
        """
        Run independent source OSM/EPW benchmark pairs (including external test cases).

        Each case maps name, model, weatherPath and optional template/options.
        The caller supplies verified matching models and climate data. No ASHRAE
        acceptance ranges or conformance are inferred from case labels.

        Parameters
        ----------
        benchmarks : sequence
            Mappings describing independent named model and weather pairs.
        outputFolder : str or pathlib.Path
            Directory for generated reports and evidence.
        **options : keyword arguments
            Additional diagnostic run options.

        Returns
        -------
        list
            Summary rows for the independent benchmark pairs.
        """
        return run_benchmark_suite(benchmarks, outputFolder, **options)

    @staticmethod
    def SlabResponse(construction, period_hours=24.0, mode='adaptive', time_scale_seconds=3600.0, max_segments=32):
        """
        Complex inner-face flux from a 1 K outside-face sinusoid, inner face fixed.

        For a homogeneous slab (one massive layer), the exact 1D diffusion
        solution is q(L) = k*gamma/sinh(gamma*L), gamma=sqrt(i*omega/alpha).
        This isolates construction spatial discretization from timestep, films,
        HVAC and whole-building solar assumptions. Units W/m² per K.

        Parameters
        ----------
        construction : dict
            Ordered physical construction layers with thermal properties.
        period_hours : float, optional
            Period of the sinusoidal excitation in hours. Default is 24.0.
        mode : str, optional
            Element RC discretization mode. Default is 'adaptive'.
        time_scale_seconds : float, optional
            Target time scale for adaptive discretization, in seconds. Default is 3600.0.
        max_segments : int, optional
            Maximum number of adaptive segments. Default is 32.

        Returns
        -------
        dict
            Computed complex-response metrics and discretization information.
        """
        return slab_response(construction, period_hours, mode, time_scale_seconds, max_segments)

    @staticmethod
    def RunAnalytical(outputFolder=None):
        """
        Reproducible independent engineering verification (no OpenStudio).

        Parameters
        ----------
        outputFolder : str or pathlib.Path, optional
            Directory for generated reports and evidence. Default is None.

        Returns
        -------
        dict
            Independent analytical verification results.
        """
        return run_analytical(outputFolder)

    @staticmethod
    def ReadTMY3(path, calendar_year=2001):
        """
        Read standard NREL TMY3 CSV directly (including Standard 140 weather).

        Radiation is hourly Wh/m², numerically equal to mean W/m² for the
        one-hour interval. TMY3 dates identify the end of each hour (01–24).
        Weather has no leap day; source-month years are normalized to a single
        nonleap calendar. The originally published weather data are not altered.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the input file.
        calendar_year : int, optional
            Calendar year assigned to the TMY3 weather records. Default is 2001.

        Returns
        -------
        dict
            Hourly weather records, calendar and site location.
        """
        return read_tmy3(path, calendar_year)

    @staticmethod
    def CreateSeedCases(output_folder):
        """
        Create three original, small assembled OSM examples for cross-archetype tests.

        A user still supplies actual local-climate EPWs. Explicit ideal systems
        and space types reproduce the seed's actual program and constructions.
        These are TopologicPy benchmark designs, not ASHRAE test buildings.

        Parameters
        ----------
        output_folder : str or pathlib.Path
            Folder for the generated cases.

        Returns
        -------
        dict
            Paths to the generated OSM case files.
        """
        return create_seed_cases(output_folder)

    @staticmethod
    def AnnualMetrics(result):
        """
        Full calendar-year metrics, no partial-year extrapolation.

        The peak uses an hourly mean, including for subhourly native runs.
        Free-floating temperatures are supported for a single zone only.

        Parameters
        ----------
        result : dict
            Native simulation result with time series.

        Returns
        -------
        dict
            Full-year energy, peak or temperature statistics.
        """
        return annual_metrics(result)

    @staticmethod
    def WorkbookReferenceToCSV(workbook, mappings, destination):
        """
        Extract published reference cells without guessing workbook layout.

        Each mapping specifies case_id, edition, metric, unit, sheet,
        cells (list of explicitly selected numerical source addresses),
        source_unit, range_type and load_basis. Range is min/max of those
        values; acceptance bounds must be an explicit two-cell pair.
        Only MWh->kWh or kW->W automatic conversions are supported.
        Formula cells require cached values. Requires optional openpyxl.

        Parameters
        ----------
        workbook : str or pathlib.Path
            Path to the published reference workbook.
        mappings : sequence
            Explicit sheet, cells, unit and case mappings.
        destination : str or pathlib.Path
            Destination file path.

        Returns
        -------
        str
            Path to the extracted reference CSV.
        """
        return workbook_reference_to_csv(workbook, mappings, destination)

    @staticmethod
    def CreateAnalyticalAnnualCases(output_folder):
        """
        Create two exact annual reference cases with synthetic hourly climates.

        Constant ideal air setpoints, no envelope or gains, 0.025 m³/s OA.
        The temperatures vary seasonally and diurnally while remaining below
        heating or above cooling setpoint respectively. Exact hourly heat
        requirement is evaluated from air heat capacity and temperature difference.
        These are engineered weather fixtures, not measured weather or BESTEST.

        Parameters
        ----------
        output_folder : str or pathlib.Path
            Folder for the generated cases.

        Returns
        -------
        str
            Path to the generated case manifest.
        """
        return create_analytical_annual_cases(output_folder)

    @staticmethod
    def ReadReference(path):
        """
        Read an independently transcribed, explicitly scoped reference table.

        Column contract: case_id, edition, metric, unit, lower, upper,
        range_type (comparative_example or acceptance), source, load_basis.
        Bounds are inclusive; comparative examples never produce PASS/FAIL.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the input file.

        Returns
        -------
        list
            Validated reference table rows.
        """
        return read_reference(path)

    @staticmethod
    def CompareReference(metrics, references, case_id, edition):
        """
        Compare explicitly matched case/edition/metric. Never infer missing data.

        Parameters
        ----------
        metrics : dict
            Computed metrics indexed by metric identifier.
        references : list
            Validated reference table rows.
        case_id : str
            Reference case identifier.
        edition : str
            Reference edition identifier.

        Returns
        -------
        list
            Comparison status and distance outside each reference range.
        """
        return compare_reference(metrics, references, case_id, edition)

    @staticmethod
    def RunSuite(manifestPath, outputFolder, osBinaryPath=None, progress=print):
        """
        Run multi-building/independent-climate validation using a JSON manifest.

        Inputs are exact assembled OSM + EPW pairs or portable native graph inputs
        (zone/surface records + schedules) + EPW. OSM cases reuse one diagnostic
        EnergyPlus baseline per case. Native-only cases require external reference
        tables; no claim of model equivalence is inferred from a case identifier.
        A per-case reference CSV is optional for OSM. Failure leaves evidence.

        Parameters
        ----------
        manifestPath : str or pathlib.Path
            Path to the JSON benchmark manifest.
        outputFolder : str or pathlib.Path
            Directory for generated reports and evidence.
        osBinaryPath : str or pathlib.Path, optional
            OpenStudio CLI executable path; None uses discovery. Default is None.
        progress : callable, optional
            Progress callback; None suppresses progress output. Default is print.

        Returns
        -------
        dict
            Case status, metric tables and evidence locations.
        """
        return run_suite(manifestPath, outputFolder, osBinaryPath, progress)

    @staticmethod
    def RunSolarAblation(manifestPath, outputFolder, osBinaryPath=None, progress=print, variants=('element_legacy', 'element_adaptive')):
        """
        Optional paired OSM experiment: all shortwave inputs on versus zero.

        Both solvers receive the same modified EPW; thermostat/occupancy,
        infiltration, outdoor air, temperature and horizontal infrared are
        preserved. This measures the effect of *all* shortwave solar (opaque
        and glazed), including load interactions. It does not isolate glazing.
        The original notebook, manifest and weather files are never modified.

        Parameters
        ----------
        manifestPath : str or pathlib.Path
            Path to the JSON benchmark manifest.
        outputFolder : str or pathlib.Path
            Directory for generated reports and evidence.
        osBinaryPath : str or pathlib.Path, optional
            OpenStudio CLI executable path; None uses discovery. Default is None.
        progress : callable, optional
            Progress callback; None suppresses progress output. Default is print.
        variants : sequence, optional
            Native benchmark variants for the paired study. Default is ('element_legacy',
            'element_adaptive').

        Returns
        -------
        dict
            Paired solar sensitivity results and evidence archive.
        """
        return run_solar_ablation(manifestPath, outputFolder, osBinaryPath, progress, variants)
