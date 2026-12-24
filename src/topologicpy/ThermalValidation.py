# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional EnergyPlus reference workflow for ThermalModel."""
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
    from topologicpy.ThermalResources import optional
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
    from topologicpy.ThermalResources import optional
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
