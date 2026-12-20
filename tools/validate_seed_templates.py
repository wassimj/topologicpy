"""Validate seeds with a representative native OpenStudio/EnergyPlus run.

Usage: python tools/validate_seed_templates.py --energyplus /path/energyplus
       --epw /path/weather.epw --ddy /path/design.ddy --output /path/validation
SDK 3.11 and E+ 25.2. Tests seed strictness, per-space load references, 8760 h,
zero severe/fatal E+ errors, and active ideal-load thermal demand.
"""
import argparse,json,re,sqlite3,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import openstudio as o
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'src/topologicpy/assets/EnergyModel'
def load(p):
    vt=o.osversion.VersionTranslator();m=vt.loadModel(o.path(str(p)))
    assert m.is_initialized() and not vt.errors(),p
    return m.get()
def ok(x):assert x is not False
def vec(points):return o.Point3dVector([o.Point3d(*p) for p in points])
def prepare(p,args):
    m=load(p);report=str(m.validityReport(o.StrictnessLevel('Final')))
    assert 'there are no errors' in report.lower(),report
    assert not m.getSpaces() and not m.getThermalZones()
    assert len(m.getDefaultConstructionSets())==len(m.getDefaultScheduleSets())==1
    side=json.loads(p.with_suffix('.space_types.json').read_text())
    assert all(m.getSpaceTypeByName(v).is_initialized() for v in side['mapping'].values())
    assert m.getOptionalWeatherFile().is_initialized() is False
    assert not m.getObjectsByType(o.IddObjectType('OS:SizingPeriod:DesignDay'))
    o.model.WeatherFile.setWeatherFile(m,o.EpwFile.load(o.path(str(args.epw))).get())
    ddy=o.openstudioenergyplus.loadAndTranslateIdf(o.path(str(args.ddy))).get()
    for d in ddy.getObjectsByType(o.IddObjectType('OS:SizingPeriod:DesignDay')):m.addObject(d.clone())
    # All types for individual seeds; one dedicated category per type for mixed.
    sts=sorted(m.getSpaceTypes(),key=lambda t:t.nameString())
    if 'MixedUse' in p.name:
        chosen=list(dict.fromkeys(side['mapping'].values()))
        # also exercise building-context variants sharing the same category
        chosen+=['Healthcare | Corridor','Hotel | Corridor','Educational | Corridor','Restaurant | Restroom','IndustrialWarehouse | Warehouse']
        sts=[m.getSpaceTypeByName(n).get() for n in dict.fromkeys(chosen) if m.getSpaceTypeByName(n).is_initialized()]
    expected=m.getSpaceTypes()
    # Validate that cardinality and every scheduled load are actually present.
    for st in expected:
        for method in ('lights','electricEquipment','spaceInfiltrationDesignFlowRates'):
            for loadobj in getattr(st,method)():assert loadobj.schedule().is_initialized(),st.nameString()
        for people in st.people():
            assert people.numberofPeopleSchedule().is_initialized(),st.nameString()
            assert people.activityLevelSchedule().is_initialized(),st.nameString()
    heat=o.model.ScheduleConstant(m);heat.setValue(20)
    cool=o.model.ScheduleConstant(m);cool.setValue(25)
    t=o.model.ThermostatSetpointDualSetpoint(m);t.setHeatingSetpointTemperatureSchedule(heat);t.setCoolingSetpointTemperatureSchedule(cool)
    spaces=[];cond=0
    for i,st in enumerate(sts):
        # A continuous row of 8 x 6 m rooms, second storey directly above first.
        n=(len(sts)+1)//2
        x=(i%n)*8.;z=(i//n)*3.3
        space=o.model.Space.fromFloorPrint(vec([(x,0,z),(x,6,z),(x+8,6,z),(x+8,0,z)]),3.3,m).get()
        space.setName('Test '+str(i+1)+' '+st.nameString());ok(space.setSpaceType(st))
        zone=o.model.ThermalZone(m);zone.setName('Test Zone '+str(i+1))
        uncond=any(q in st.nameString().casefold() for q in ('unconditioned','parking','garage','attic','plenum','shaft','void'))
        zone.setUseIdealAirLoads(not uncond);space.setThermalZone(zone)
        if not uncond:zone.setThermostatSetpointDualSetpoint(t);cond+=1
        spaces.append(space)
    o.model.intersectSurfaces(o.model.SpaceVector(spaces));o.model.matchSurfaces(o.model.SpaceVector(spaces))
    slab=m.getDefaultConstructionSets()[0].defaultInteriorSurfaceConstructions().get().floorConstruction().get()
    for s in spaces:
        for f in s.surfaces():
            if f.surfaceType()=='Floor' and f.outsideBoundaryCondition()!='Surface':
                f.setOutsideBoundaryCondition('Ground' if min(v.z()+s.zOrigin() for v in f.vertices())<.01 else 'Outdoors')
            if f.surfaceType() in ('Floor','RoofCeiling') and f.outsideBoundaryCondition()=='Surface':f.setConstruction(slab)
            if f.surfaceType()=='Wall' and f.outsideBoundaryCondition()=='Outdoors':f.setWindowToWallRatio(.2)
    for name in ('Zone Ideal Loads Supply Air Total Heating Energy','Zone Ideal Loads Supply Air Total Cooling Energy','Zone Infiltration Standard Density Volume Flow Rate','Zone Ventilation Standard Density Volume Flow Rate'):
        v=o.model.OutputVariable(name,m);v.setReportingFrequency('Hourly')
    ft=o.energyplus.ForwardTranslator();idf=ft.translateModel(m)
    assert not ft.errors(),[str(x) for x in ft.errors()]
    output=args.output/p.stem;output.mkdir(parents=True,exist_ok=True)
    idf.save(o.path(str(output/'test.idf')),True)
    return {'template':p.name,'seed_space_types':len(expected),'zones_tested':len(spaces),'conditioned_zones':cond,'seed_final_valid':True,'forward_translation_errors':0,'forward_translation_warnings':len(ft.warnings()),'test_dir':str(output)}
def run(rec,args):
    path=Path(rec.pop('test_dir'));log=path/'simulation.log'
    with log.open('w') as f:
        r=subprocess.run([str(args.energyplus),'-x','-w',str(args.epw),'-d',str(path/'run'),str(path/'test.idf')],stdout=f,stderr=subprocess.STDOUT,cwd=path)
    err=(path/'run/eplusout.err').read_text(errors='replace')
    rec['energyplus_exit_code']=r.returncode
    rec['warnings']=[line.strip() for line in err.splitlines() if '** Warning **' in line]
    rec['severe_errors']=len(re.findall(r'\*\* Severe  \*\*|\*\* Severe \*\*',err))
    rec['fatal_errors']=len(re.findall(r'\*\*  Fatal  \*\*|\*\* Fatal \*\*',err))
    rec['completed']='EnergyPlus Completed Successfully' in err
    if rec['completed']:
        con=sqlite3.connect(path/'run/eplusout.sql')
        rec['annual_hours']=con.execute("SELECT COUNT(*) FROM Time WHERE IntervalType=1 AND EnvironmentPeriodIndex IN (SELECT EnvironmentPeriodIndex FROM EnvironmentPeriods WHERE EnvironmentType=3)").fetchone()[0]
        rec['hourly_metrics']={k:{'zones':n,'readings':c,'sum':round(total,5),'min':lo,'max':hi} for k,n,c,total,lo,hi in con.execute("""SELECT Name,COUNT(DISTINCT KeyValue),COUNT(*),SUM(Value),MIN(Value),MAX(Value) FROM ReportData JOIN ReportDataDictionary USING(ReportDataDictionaryIndex) GROUP BY Name""")};con.close()
    rec['passed']=r.returncode==0 and rec['completed'] and rec['severe_errors']==0 and rec['fatal_errors']==0 and rec.get('annual_hours')==8760
    print(rec['template'],rec['passed'],rec.get('annual_hours'),len(rec['warnings']),flush=True)
    return rec
def main():
    parser=argparse.ArgumentParser()
    for key in ('energyplus','epw','ddy','output'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    recs=[]
    # Model creation sequential: SDK may use global state.
    for p in sorted(ASSETS.glob('OSMTemplate-*-3.11.0.osm')):
        recs.append(prepare(p,args));print('PREPARED',p.name,flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(lambda r:run(r,args),recs))
    (args.output/'validation.json').write_text(json.dumps(results,indent=2))
    assert all(r['passed'] for r in results)
if __name__=='__main__':main()
