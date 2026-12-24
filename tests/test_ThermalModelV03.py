"""v0.3 HVAC interoperability, conservation and sensitivity regression tests."""
import copy
import datetime as dt
import math
import numpy as np
import pytest
from topologicpy.ThermalModel import ThermalModel as T, _layer_network, _monthly_ground
from topologicpy.ThermalValidation import hourly_result, timestep_convergence
from topologicpy.IdealLoads import configure, migrate, inspect_zone

def weather(n=24, temp=5., sun=False):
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
    r=T.Run(g,weather=weather(12,temp),warmupDays=1,timestep=900,includeDiagnostics=True)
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
    r=T.Run(g,weather=weather(24,sun=True),warmupDays=1,includeDiagnostics=True)
    assert r["building"]["series"]["solar_gains_w"][0]>0.
    assert max(abs(v) for v in r["components"]["building_series"]["balance_residual_w"])<1e-6
    # Layer center order is preserved; reversing it changes transient response.
    s[0]["construction"]["layers"].reverse()
    reverse=T.ByZones(z,s,method="ElementRC",elementDiscretization="layers",solarModel="surface")
    rr=T.Run(reverse,weather=weather(24,sun=True),warmupDays=0)
    r0=T.Run(g,weather=weather(24,sun=True),warmupDays=0)
    assert rr["building"]["heating_kwh"]!=pytest.approx(r0["building"]["heating_kwh"])

def test_ground_interpolation_and_convergence():
    values=list(range(12))
    a=_monthly_ground(values,dt.datetime(2001,1,1),"linear")
    b=_monthly_ground([8.]*12,dt.datetime(2001,1,1),"linear")
    assert 0<a<11 and b==8.
    assert _monthly_ground(values,dt.datetime(2001,2,1),"monthly")==1.
    z,s=records();g=T.ByZones(z,s,method="ElementRC",elementDiscretization="layers")
    rows=timestep_convergence(g,weather(6),timesteps=(3600,900),warmupDays=0)
    assert len(rows)==8
    assert all(x["rmse"]==0. for x in rows if x["timestep_seconds"]==900)
    assert all(math.isfinite(x["rmse"]) for x in rows)

def sdk():
    o=pytest.importorskip("openstudio")
    from topologicpy.ThermalResources import ASSETS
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
    r=T.Run(g,weather=weather(2),warmupDays=0,includeDiagnostics=True)
    assert r["components"]["building_series"]["ventilation_m3_s"]==pytest.approx([.04,.04])
    system.setHeatRecoveryType("Sensible")
    with pytest.raises(ValueError,match="heatRecoveryType"):
        T.ByEnergyModel(m,template="OfficeBuilding")


def test_solar_alias_and_subhourly_reference(tmp_path):
    import sqlite3
    from topologicpy.ThermalValidation import VARIABLES, diagnostic_reference, compare_diagnostic
    path=tmp_path/"r.sql";w=weather(2)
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
    from topologicpy.ThermalResources import ASSETS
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
    T.Run(g,weather=weather(2),warmupDays=0)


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
