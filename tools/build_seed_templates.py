"""Build geometry-free OpenStudio 3.11 libraries from the audited office seed.

The selected PNNL reference data and TPY engineering overrides are recorded in
archetype_catalog.json. The initial reviewed residential and office seeds are
inputs. Preserve both original names and shared constructions.
Run with Python OpenStudio 3.11.0, from any working directory.
"""
from pathlib import Path
import json
import openstudio as o
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'src/topologicpy/assets/EnergyModel'
DATA=json.loads((Path(__file__).parent/'archetype_catalog.json').read_text())
assert o.openStudioVersion()=='3.11.0'
OFFICE=ASSETS/'OSMTemplate-OfficeBuilding-3.11.0.osm'
RESIDENTIAL=ASSETS/'OSMTemplate-Residential-3.11.0.osm'
def load(p):
    vt=o.osversion.VersionTranslator();m=vt.loadModel(o.path(str(p)))
    assert m.is_initialized() and not vt.errors(),p
    return m.get()
def ok(x):
    assert x is not False
def check(m):
    assert 'there are no errors' in str(m.validityReport(o.StrictnessLevel('Final'))).lower()
    assert not m.getSpaces() and not m.getThermalZones()
    assert not m.getObjectsByType(o.IddObjectType('OS:SizingPeriod:DesignDay'))
    assert len(m.getDefaultConstructionSets())==len(m.getDefaultScheduleSets())==1
def save(m,path,mapping,default,header=None):
    check(m)
    assert m.getBuilding().spaceType().get().nameString()==default
    for v in mapping.values():assert m.getSpaceTypeByName(v).is_initialized(),v
    ok(m.save(o.path(str(path)),True))
    if header:path.write_text(header+'\n'+path.read_text())
    side={'schema_version':1,'default_space_type':default,'mapping':mapping,
          'template':path.name,'notes':'Generic design/load seed. No regulatory compliance claim.'}
    path.with_suffix('.space_types.json').write_text(json.dumps(side,indent=2)+'\n')
    check(load(path))
def annotate(m,mapping):
    # Reverse category mapping, prefer specific category for shared name.
    for cat,name in mapping.items():
        st=m.getSpaceTypeByName(name).get()
        props=st.additionalProperties()
        if not props.hasFeature('TPY_category'):props.setFeature('TPY_category',cat)
def newmodel():
    m=load(OFFICE)
    b=m.getBuilding();b.resetSpaceType()
    for st in list(m.getSpaceTypes()):st.remove()
    # Retain common fallback DCS/DSS. Old loads and schedules are now unused.
    return m
def day(day,vals):
    day.clearValues()
    last=None
    # Compact consecutive hours, with EnergyPlus end-hour values.
    for i,v in enumerate(vals):
        if i==len(vals)-1 or v!=vals[i+1]:
            ok(day.addValue(o.Time(0,i+1,0,0),float(v)))
def profile(m,name,pp,lim):
    r=o.model.ScheduleRuleset(m);r.setName(name);r.setScheduleTypeLimits(lim)
    day(r.defaultDaySchedule(),pp['Default'])
    for key,method in [('Sat','setApplySaturday'),('Sun','setApplySunday')]:
        rule=o.model.ScheduleRule(r);rule.setName(name+' '+key)
        rule.setApplyAllDays(False);getattr(rule,method)(True);day(rule.daySchedule(),pp[key])
    for key,method in [('SmrDsn','setSummerDesignDaySchedule'),('WntrDsn','setWinterDesignDaySchedule'),('Hol','setHolidaySchedule')]:
        sd=o.model.ScheduleDay(m);sd.setScheduleTypeLimits(lim);day(sd,pp[key]);ok(getattr(r,method)(sd))
    return r
def const(m,name,value,lim):
    s=o.model.ScheduleConstant(m);s.setName(name);s.setScheduleTypeLimits(lim);s.setValue(value);return s
def type_limits(m,name,unit,upper=None):
    x=o.model.ScheduleTypeLimits(m);x.setName(name);x.setLowerLimitValue(0)
    if upper is not None:x.setUpperLimitValue(upper)
    x.setNumericType('Continuous');x.setUnitType(unit);return x
def header(group,details,default):
    lines=[
    f'! TPY {group} Seed | OpenStudio 3.11.0 / EnergyPlus 25.2.0',
    '! Geometry-free preliminary building-load archetype; not a code compliance model.',
    '! Envelope, ground boundary, site settings and simulation controls taken from the',
    '! audited office seed: U wall ~0.31, roof ~0.22, exposed floor ~0.25 W/m2K;',
    '! glazing U=1.8 W/m2K, SHGC=0.38, VT=0.55; ground proxy=18 C.',
    '! No building geometry, design days or weather path embedded; supply matching EPW/DDY.',
    '! Heating/cooling and conditioning assigned by EnergyModel.ByTopology.',
    '! One common construction and schedule set; distinct explicit space load schedules.',
    '! Source: PNNL Building Energy Standards Data, commit '+DATA['source']['commit'],
    '! https://github.com/pnnl/building-energy-standards-data',
    '! Selected SI conversions from 90.1-2022 lighting and 62.1-2022 ventilation data,',
    '! average equipment data and hourly occupancy/lighting/equipment profiles.',
    '! Values are reference design allowances and illustrative assumptions, not verified',
    '! project inputs or certification; lights/equipment/people may require measured data.',
    '! No real HVAC, heat recovery, pressure modelling, clinical ventilation compliance,',
    '! kitchen exhaust, refrigeration, industrial process, lifts, DHW, or system energy.',
    '! Per-area/ACH ventilation is continuous with OpenStudio ideal-loads shortcut;',
    '! person OA follows occupancy. Clinical and kitchen OA/loads are rough proxies.',
    '! Infiltration 0.000226568 m3/s per m2 exposed surface, constant 1,0,0,0 coefficients.',
    '! Lights 30% radiant,20% visible,50% convective; equipment 20% radiant,',
    '! latent varies (0 normally, kitchen 0.15); remainder convective, zero lost.',
    '! All non-reference overrides are in archetype_catalog.json and listed below.',
    '! Default SpaceType: '+default,
    '! Category | people/m2 | lights W/m2 | equip W/m2 | OA m3/s/person | OA m3/s/m2 | OA ACH',
    ]
    for cat,d in details.items():
        lines.append('! '+cat+' | '+' | '.join(f'{d[k]:.6g}' for k in ('people','lighting','equipment','oa_person','oa_area','oa_ach')))
        lines.append('!   Lighting: '+d['lighting_reference'])
        lines.append('!   Ventilation: '+d['ventilation_reference'])
        lines.append('!   Equipment: '+d['equipment_reference']+'; schedule: '+d['schedule'])
        if d['explicit_assumption_overrides']:lines.append('!   TPY assumptions: '+json.dumps(d['explicit_assumption_overrides']))
    lines+=['! Clinical seeds do not establish healthcare infection control or ventilation design.',
            '! Educational seed has no project-specific term/holiday calendar; hotel and other',
            '! profiles are typical schedules. Adjust for actual occupancy, climate and use.',
            '! For actual ground losses use project-specific ground coupling; solve detailed',
            '! airflow, ventilation and equipment systems separately.']
    return '\n'.join(lines)+'\n'
def build(group,config):
    m=newmodel();b=m.getBuilding();b.setName('TPY '+group+' Preliminary Seed')
    b.setStandardsBuildingType(group)
    # preserve single fallback schedule set, overwrite old unreferenced defaults
    ds=m.getDefaultScheduleSets()[0]
    ds.setName('TPY '+group+' Fallback Schedules')
    lim=type_limits(m,'TPY '+group+' Fraction','Dimensionless',1.)
    actlim=type_limits(m,'TPY '+group+' Activity','ActivityLevel')
    always=const(m,'TPY '+group+' Always On',1.,lim)
    mapping={};details={}
    for cat in config['categories']:
        d=DATA['archetypes'][cat];details[cat]=d;name=group+' | '+cat
        st=o.model.SpaceType(m);st.setName(name);st.setStandardsBuildingType(group);st.setStandardsSpaceType(cat)
        st.additionalProperties().setFeature('TPY_category',cat)
        st.additionalProperties().setFeature('TPY_assumptions',json.dumps(d,sort_keys=True))
        mapping[cat]=name
        pp=DATA['profiles'][d['schedule']]
        occ=profile(m,name+' Occupancy',pp['Occupancy'],lim)
        light=profile(m,name+' Lighting',pp['Lighting'],lim)
        eq=always if d['equipment_always_on'] else profile(m,name+' Equipment',pp['Equipment'],lim)
        activity=const(m,name+' Activity W/person',d['activity'],actlim)
        if d['people']>0:
            pd=o.model.PeopleDefinition(m);pd.setName(name+' People Definition');ok(pd.setPeopleperSpaceFloorArea(d['people']));ok(pd.setFractionRadiant(.3))
            po=o.model.People(pd);po.setName(name+' People');ok(po.setSpaceType(st));ok(po.setNumberofPeopleSchedule(occ));ok(po.setActivityLevelSchedule(activity))
        if d['lighting']>0:
            ld=o.model.LightsDefinition(m);ld.setName(name+' Lights Definition');ok(ld.setWattsperSpaceFloorArea(d['lighting']));ok(ld.setReturnAirFraction(0));ok(ld.setFractionRadiant(.3));ok(ld.setFractionVisible(.2))
            ll=o.model.Lights(ld);ll.setName(name+' Lights');ok(ll.setSpaceType(st));ok(ll.setSchedule(light))
        if d['equipment']>0:
            ed=o.model.ElectricEquipmentDefinition(m);ed.setName(name+' Equipment Definition');ok(ed.setWattsperSpaceFloorArea(d['equipment']));ok(ed.setFractionRadiant(.05 if cat=='ITRoom' else .2));ok(ed.setFractionLatent(d['latent_fraction']));ok(ed.setFractionLost(0))
            ee=o.model.ElectricEquipment(ed);ee.setName(name+' Equipment');ok(ee.setSpaceType(st));ok(ee.setSchedule(eq))
        oa=o.model.DesignSpecificationOutdoorAir(m);oa.setName(name+' Outdoor Air');oa.setOutdoorAirMethod('Sum')
        ok(oa.setOutdoorAirFlowperPerson(d['oa_person']));ok(oa.setOutdoorAirFlowperFloorArea(d['oa_area']));ok(oa.setOutdoorAirFlowRate(0));ok(oa.setOutdoorAirFlowAirChangesperHour(d['oa_ach']));ok(st.setDesignSpecificationOutdoorAir(oa))
        inf=o.model.SpaceInfiltrationDesignFlowRate(m);inf.setName(name+' Envelope Leakage');ok(inf.setSpaceType(st));ok(inf.setSchedule(always));ok(inf.setFlowperExteriorSurfaceArea(.000226568));ok(inf.setConstantTermCoefficient(1));ok(inf.setTemperatureTermCoefficient(0));ok(inf.setVelocityTermCoefficient(0));ok(inf.setVelocitySquaredTermCoefficient(0))
        if cat==config['default']:
            b.setSpaceType(st);ds.setNumberofPeopleSchedule(occ);ds.setPeopleActivityLevelSchedule(activity);ds.setLightingSchedule(light);ds.setElectricEquipmentSchedule(eq);ds.setInfiltrationSchedule(always);ds.setHoursofOperationSchedule(always)
    m.purgeUnusedResourceObjects()
    path=ASSETS/('OSMTemplate-'+group+'-3.11.0.osm')
    save(m,path,mapping,mapping[config['default']],header(group,details,mapping[config['default']]))
    return path,mapping
# Preserve original audited files byte-for-byte: sidecars map their legacy names
# and the audited Building default. The MixedUse seed tags cloned types.
prefix='189.1-2009 - Office - '
office_map={k:prefix+v+' - CZ4-8' for k,v in {
 'Office':'WholeBuilding - Lg Office','OpenOffice':'OpenOffice','ClosedOffice':'ClosedOffice',
 'MeetingRoom':'Conference','BreakRoom':'BreakRoom','Corridor':'Corridor','MechanicalRoom':'Elec/MechRoom',
 'ElectricalRoom':'Elec/MechRoom','Lobby':'Lobby','ITRoom':'IT_Room','Restroom':'Restroom','Stair':'Stair'}.items()}
res_map={'LivingRoom':'Living Room','Bedroom':'Bedroom','Kitchen':'Kitchen','Bathroom':'Bathroom',
         'Restroom':'Bathroom','Corridor':'Circulation','Stair':'Circulation','Lobby':'Circulation',
         'Storage':'Storage','Garage':'Garage','Attic':'Attic','Unconditioned':'Unconditioned',
         'Shaft':'Unconditioned','Plenum':'Unconditioned','Void':'Unconditioned'}
def sidecar(path,mapping,default):
    m=load(path);check(m)
    assert all(m.getSpaceTypeByName(v).is_initialized() for v in mapping.values())
    path.with_suffix('.space_types.json').write_text(json.dumps({'schema_version':1,'default_space_type':default,'mapping':mapping,'template':path.name},indent=2)+'\n')
sidecar(OFFICE,office_map,office_map['Office'])
sidecar(RESIDENTIAL,res_map,'Generic Room')
new=[]
for group,cfg in DATA['groups'].items():
    result=build(group,cfg);new.append(result);print('BUILT',result[0].name,flush=True)
# Mixed use: copy all unique named resource sets from these seed models. Select
# one explicit category default while retaining all archetype-specific choices.
mixed=load(OFFICE);annotate(mixed,office_map)
mapping=dict(office_map)
for p,mp in [(RESIDENTIAL,res_map)]+new:
    origin=load(p);annotate(origin,mp)
    for st in origin.getSpaceTypes():
        if p==RESIDENTIAL:
            original=st.nameString();st.setName('Residential | '+original)
        else:original=st.nameString()
        name=st.nameString()
        assert not mixed.getSpaceTypeByName(name).is_initialized(),name
        clone=st.clone(mixed).to_SpaceType().get()
        clone.resetDefaultConstructionSet()
        clone.resetDefaultScheduleSet() # residential loads are directly scheduled; verify below
        clone.additionalProperties().setFeature('TPY_sourceTemplate',p.name)
        for k,field in [('people','numberofPeopleSchedule'),('lights','schedule'),('electricEquipment','schedule'),('spaceInfiltrationDesignFlowRates','schedule')]:
            for obj in getattr(clone,k)():
                assert getattr(obj,field)().is_initialized(),(name,k)
        if p==RESIDENTIAL:
            for cat,value in mp.items():
                if value==original:mapping.setdefault(cat,name)
        else:
            for cat,value in mp.items():
                if value==original:mapping.setdefault(cat,name)
# Common category defaults intentionally use office for general circulation;
# explicit building-context type name overrides select hospital/hotel/etc.
mixed.getBuilding().setName('TPY Mixed Use Preliminary Seed')
mixed.getBuilding().setStandardsBuildingType('MixedUse')
# Additional clone resource default sets may exist. Drop only unassigned sets.
d=mixed.getBuilding().defaultConstructionSet().get();ss=mixed.getBuilding().defaultScheduleSet().get()
for st in mixed.getSpaceTypes():st.resetDefaultConstructionSet();st.resetDefaultScheduleSet()
for x in list(mixed.getDefaultConstructionSets()):
    if x.handle()!=d.handle():x.remove()
for x in list(mixed.getDefaultScheduleSets()):
    if x.handle()!=ss.handle():x.remove()
mixed.purgeUnusedResourceObjects()
mixed_path=ASSETS/'OSMTemplate-MixedUse-3.11.0.osm'
mixed_header='''! TPY Mixed Use Seed | OpenStudio 3.11.0 / EnergyPlus 25.2.0
! Combined audited office, residential and six PNNL-reference-derived archetypes.
! Single primary common office envelope; source SpaceType loads/schedules cloned.
! Explicit exact names (e.g. "Healthcare | Corridor", "Hotel | Corridor") are
! important for generic spaces to use the intended building-context schedules.
! Sidecar maps shared categories to declared generic defaults, office first;
! specialist categories use dedicated building type. No geometry, system, EPW or
! sizing days. Numerical assumptions retained on individual source SpaceTypes,
! and in the source OSM headers/catalog. No regulatory or clinical compliance.
! Unclassified fallback is large-office average; always inspect classification report.
! All space-type objects are alternatives, never stacked on one space.
! Source data and license: see tools/archetype_catalog.json and PNNL_DATA_LICENSE.md.
'''
save(mixed,mixed_path,mapping,office_map['Office'],mixed_header)
print('BUILT',mixed_path.name,len(mixed.getSpaceTypes()),flush=True)
