"""Generate native Honeybee load-program inputs from geometry-free OSM seeds.
Run using OpenStudio SDK 3.11.0. No geometry/constructions/HVAC are transferred.
"""
import json,hashlib,re,argparse
from pathlib import Path
from topologicpy.ThermalResources import osm_seed_sha256
import openstudio as o
parser=argparse.ArgumentParser()
parser.add_argument("assets",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
catalog={"schema_version":1,"source_sdk":o.openStudioVersion(),"schedules":{},"programs":{},"archetypes":{}}
def day(s):
    ts=[round(t.totalMinutes()) for t in s.times()]
    vs=list(s.values())
    assert len(ts)==len(vs) and ts[-1]==1440,(s.nameString(),ts,vs)
    assert all(a<b for a,b in zip(ts,ts[1:]))
    return [[0]+ts[:-1],vs]
def profile(s,kind):
    if s.to_ScheduleConstant().is_initialized():
        d=[[0],[s.to_ScheduleConstant().get().value()]]
        record={"kind":kind,"default":d,"rules":[],"holiday":d,"summer":d,"winter":d}
    else:
        r=s.to_ScheduleRuleset().get()
        rules=[]
        for rule in r.scheduleRules():
            flags=[getattr(rule,"apply"+x)() for x in ("Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday")]
            # The audited seeds use annual weekday/weekend rules only.
            for method, target in [("startDate",(1,1)),("endDate",(12,31))]:
                opt=getattr(rule,method)()
                if opt.is_initialized():
                    dt=opt.get()
                    assert (dt.monthOfYear().value(),dt.dayOfMonth())==target,(r.nameString(),method,dt)
            rules.append({"days":flags,"day":day(rule.daySchedule())})
        record={"kind":kind,"default":day(r.defaultDaySchedule()),"rules":rules,"holiday":day(r.holidaySchedule()),
                "summer":day(r.summerDesignDaySchedule()),"winter":day(r.winterDesignDaySchedule())}
    id="TPY_Schedule_"+hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()[:16]
    catalog["schedules"][id]=record
    return id
def schedule(opt,kind="fractional"):
    assert opt.is_initialized()
    return profile(opt.get(),kind)
for path in sorted(args.assets.glob("OSMTemplate-*-3.11.0.osm")):
    group=path.stem[len("OSMTemplate-"):-len("-3.11.0")]
    side=json.loads(path.with_suffix(".space_types.json").read_text())
    m=o.osversion.VersionTranslator().loadModel(o.path(str(path))).get()
    groups=catalog["archetypes"]
    groups[group]={"template":path.name,"source_sha256":osm_seed_sha256(path),"mapping":side["mapping"],"default":side["default_space_type"],"space_types":{}}
    for st in sorted(m.getSpaceTypes(),key=lambda x:x.nameString()):
        name=st.nameString()
        # Distinct IDs per archetype/native OSM space type, stable across executions.
        identifier="TPY_"+group+"_"+re.sub(r"[^A-Za-z0-9]+","_",name).strip("_")[:47]+"_"+hashlib.sha256(name.encode()).hexdigest()[:8]
        out={"archetype":group,"source_type":name}
        for attr in ("people","lights","electricEquipment","spaceInfiltrationDesignFlowRates","gasEquipment"):
            assert len(getattr(st,attr)())<=1,(group,name,attr)
        assert not st.gasEquipment()
        if st.people():
            x=st.people()[0];d=x.peopleDefinition()
            out["people"]={"density":d.peopleperSpaceFloorArea().get(),"radiant":d.fractionRadiant(),
                "latent":1-d.sensibleHeatFraction().get() if d.sensibleHeatFraction().is_initialized() else None,
                "occupancy":schedule(x.numberofPeopleSchedule()),"activity":schedule(x.activityLevelSchedule(),"activity_level")}
        if st.lights():
            x=st.lights()[0];d=x.lightsDefinition()
            out["lighting"]={"watts":d.wattsperSpaceFloorArea().get(),"radiant":d.fractionRadiant(),"visible":d.fractionVisible(),"return_air":d.returnAirFraction(),"schedule":schedule(x.schedule())}
        if st.electricEquipment():
            x=st.electricEquipment()[0];d=x.electricEquipmentDefinition()
            out["equipment"]={"watts":d.wattsperSpaceFloorArea().get(),"radiant":d.fractionRadiant(),"latent":d.fractionLatent(),"lost":d.fractionLost(),"schedule":schedule(x.schedule())}
        if st.spaceInfiltrationDesignFlowRates():
            x=st.spaceInfiltrationDesignFlowRates()[0]
            assert x.flowperExteriorSurfaceArea().is_initialized(),(name,x.nameString())
            out["infiltration"]={"flow":x.flowperExteriorSurfaceArea().get(),"schedule":schedule(x.schedule()),
                "coefficients":[x.constantTermCoefficient(),x.temperatureTermCoefficient(),x.velocityTermCoefficient(),x.velocitySquaredTermCoefficient()]}
        if st.designSpecificationOutdoorAir().is_initialized():
            x=st.designSpecificationOutdoorAir().get()
            out["ventilation"]={"method":x.outdoorAirMethod(),"per_person":x.outdoorAirFlowperPerson(),"per_area":x.outdoorAirFlowperFloorArea(),"per_zone":x.outdoorAirFlowRate(),"ach":x.outdoorAirFlowAirChangesperHour(),
                "schedule":schedule(x.outdoorAirFlowRateFractionSchedule()) if x.outdoorAirFlowRateFractionSchedule().is_initialized() else None}
        catalog["programs"][identifier]=out
        groups[group]["space_types"][name]=identifier
    assert set(groups[group]["mapping"].values())<=set(groups[group]["space_types"])
    assert groups[group]["default"] in groups[group]["space_types"]
args.output.write_text(json.dumps(catalog,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")
print("Catalog:",len(catalog["archetypes"]),"archetypes",len(catalog["programs"]),"programs",len(catalog["schedules"]),"unique schedules",args.output.stat().st_size,"bytes")
