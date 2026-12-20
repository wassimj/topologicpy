"""Regression tests for canonical space classification and OpenStudio resolution."""
import json
from pathlib import Path
import pytest

from topologicpy.SpaceClassification import classify, canonicalize, conditioning, get_key
from topologicpy.IFC import IFC, IFCFastEntity, IFCModel

@pytest.mark.parametrize("label,category",[
    ("Office 101","Office"),("Open plan office","OpenOffice"),("Meeting room 2","MeetingRoom"),
    ("Großraumbüro 201","OpenOffice"),("Besprechungsraum","MeetingRoom"),("Treppenhaus","Stair"),
    ("Bureau privé","ClosedOffice"),("Salle de réunion","MeetingRoom"),("Couloir","Corridor"),
    ("Oficina abierta","OpenOffice"),("Sala de reuniones","MeetingRoom"),("Aseos","Restroom"),
    ("Ufficio singolo","ClosedOffice"),("Sala riunioni","MeetingRoom"),("Servizi igienici","Restroom"),
    ("Camera da letto","Bedroom"),("Sottotetto","Attic"),("Salle opératoire","OperatingTheatre"),
    ("WC 03","Restroom"),("IT_Room","ITRoom"),("Classroom 101","Classroom"),
    ("Serverraum","ITRoom"),("Cucina professionale","CommercialKitchen"),
    ("Terraza","Outdoor"),("Terrazza","Outdoor"),("Storage 001","Storage"),
    ("ROOM 102","Unclassified"),("SPACE_0012","Unclassified"),("OFFICE / LAB","Unclassified"),
    ("provider","Unclassified"),
])
def test_names(label,category):
    assert classify({"TPY_name":label})["category"]==category

def test_priority_and_legacy():
    d={"TPY_name":"WC","TOPOLOGIC_type":"ClosedOffice"}
    assert classify(d)["category"]=="ClosedOffice"
    assert classify({**d,"TPY_type":"MeetingRoom"})["category"]=="MeetingRoom"
    assert canonicalize({"TOPOLOGIC_name":"A","TPY_name":"B"})=={"TPY_name":"B"}
    assert get_key({"TOPOLOGIC_name":"legacy"},"TPY_name")=="legacy"
    assert get_key({"TPY_name":"canonical"},"TOPOLOGIC_name")=="canonical"
    assert classify({"TPY_name":"WC","ifc_source_global_id":"G"},
                    overrides={"G":"Office"})["category"]=="Office"
    assert classify({"TPY_name":"WC"},infer=False)["category"]=="Unclassified"
    data={"TPY_type":"Unclassified","TPY_typeSource":"conflicting_source_spaces",
          "TPY_typeCandidates":json.dumps(["Bedroom","Office"]),"TPY_name":"Office"}
    assert classify(data)["source"]=="conflicting_source_spaces"

def test_ifc_source_evidence_and_code_map():
    # Synthetic parser entities: native IFCModel; no geometry dependencies.
    ref=lambda i:("REF",i)
    def e(i,t,args):return IFCFastEntity(i,t,args)
    model=IFCModel(entities={
        1:e(1,"IFCSPACE",["GUID","", "101","Description",None,None,None,"Salle de réunion"]),
        2:e(2,"IFCSPACETYPE",["TYPE",None,"Office",None,None,[],None,None,None,None,None]),
        3:e(3,"IFCPROPERTYSET",["PSET",None,"Pset_SpaceOccupancyRequirements",None,[ref(4)]]),
        4:e(4,"IFCPROPERTYSINGLEVALUE",["OccupancyType",None,("CALL","IFCLABEL",["WC"]),None]),
        5:e(5,"IFCRELDEFINESBYPROPERTIES",["REL",None,None,None,[ref(1)],ref(3)]),
        6:e(6,"IFCRELDEFINESBYTYPE",["REL2",None,None,None,[ref(1)],ref(2)]),
        7:e(7,"IFCCLASSIFICATIONREFERENCE",[None,"X123",None,None]),
        8:e(8,"IFCRELASSOCIATESCLASSIFICATION",["REL3",None,None,None,[ref(1)],ref(7)])
    })
    data=IFC.ClassifySpaces(model)
    assert data["#1"]["category"]=="Office"  # typed IFC evidence outranks properties/name
    assert data["#1"]["source_evidence"]["occurrence_use"]==["WC"]
    assert data["#1"]["source_evidence"]["long_name"]=="Salle de réunion"
    assert data["#1"]["source_evidence"]["classifications"]==["X123"]
    assert IFC.ClassifySpaces(model,classificationMap={"X123":"Laboratory"})["#1"]["category"]=="Laboratory"
    assert IFC.ClassifySpaces(model,overrides={"GUID":"Bedroom"})["#1"]["category"]=="Bedroom"

def test_conditioning():
    assert conditioning("Shaft")["mode"]=="unconditioned"
    assert conditioning("Corridor")["heating"]==18
    assert conditioning("Corridor",17,26)["heating"]==17
    assert conditioning("ITRoom")["cooling"]==25
    assert conditioning("Stair",overrides={"Stair":{"mode":"conditioned","heating":20,"cooling":25}})["mode"]=="conditioned"
    with pytest.raises(ValueError):conditioning("Office",25,20)

def test_template_resolution(monkeypatch):
    o=pytest.importorskip("openstudio")
    from topologicpy.EnergyModel import EnergyModel
    # Only topology lookup mocked: actual OpenStudio resource objects and
    # VersionTranslator are used. No geometric backend is required for this test.
    monkeypatch.setattr(EnergyModel,"_ExportDictionary",staticmethod(lambda x:x))
    assets=Path(__file__).resolve().parents[1]/'src/topologicpy/assets/EnergyModel'
    p=assets/'OSMTemplate-OfficeBuilding-3.11.0.osm'
    m=o.osversion.VersionTranslator().loadModel(o.path(str(p))).get()
    rooms=[{"TPY_name":"Büro 201"},{"TPY_name":"WC 3"},{"TOPOLOGIC_name":"Besprechungsraum"},
           {"TPY_name":"ROOM 101"},{"TPY_name":"Shaft"},{"TPY_name":"Lobby","bim2bem_space_id":"R1"}]
    report=EnergyModel.ResolveSpaceTypes(None,m,templatePath=p,_cells=rooms,unclassifiedPolicy="fallback",
                                        spaceTypeOverrides={"R1":"ClosedOffice"})
    a=report["assignments"]
    assert a[0]["category"]=="Office" and a[0]["status"]=="resolved"
    assert a[1]["assigned_space_type"].endswith("Restroom - CZ4-8")
    assert a[2]["assigned_space_type"].endswith("Conference - CZ4-8")
    assert a[3]["status"]=="fallback"
    assert a[4]["conditioning"]["mode"]=="unconditioned"
    assert a[4]["assigned_space_type"]=="TPY Unconditioned No Loads"
    assert a[5]["category"]=="ClosedOffice"
    assert report["by_status"]["fallback"]==1
    with pytest.raises(ValueError):
        EnergyModel.ResolveSpaceTypes(None,m,templatePath=p,_cells=[rooms[3]],unclassifiedPolicy="error")
    with pytest.raises(ValueError):
        EnergyModel.ResolveSpaceTypes(None,m,templatePath=p,_cells=[rooms[5]],spaceTypeOverrides={"R1":"No Such Template Type"})
    # Residential default selected without hard-coded office name.
    r=assets/'OSMTemplate-Residential-3.11.0.osm'
    report=EnergyModel.ResolveSpaceTypes(None,r,_cells=[{"TPY_name":"Camera da letto"}])
    assert report["assignments"][0]["assigned_space_type"]=="Bedroom"
    # Mixed-use exact selection and canonical specialist mapping.
    p=assets/'OSMTemplate-MixedUse-3.11.0.osm'
    report=EnergyModel.ResolveSpaceTypes(None,p,_cells=[{"TPY_name":"Quirófano"},{"TPY_type":"Hotel | Corridor"}])
    assert report["assignments"][0]["assigned_space_type"]=="Healthcare | OperatingTheatre"
    assert report["assignments"][1]["assigned_space_type"]=="Hotel | Corridor"
    assert report["assignments"][1]["category"]=="Corridor"

def test_import_space_type_library():
    o=pytest.importorskip("openstudio")
    from topologicpy.EnergyModel import EnergyModel
    assets=Path(__file__).resolve().parents[1]/'src/topologicpy/assets/EnergyModel'
    m=o.osversion.VersionTranslator().loadModel(o.path(str(assets/'OSMTemplate-OfficeBuilding-3.11.0.osm'))).get()
    p=assets/'OSMTemplate-Educational-3.11.0.osm'
    EnergyModel._ImportSpaceTypeLibraries(m,[p],o)
    s=m.getSpaceTypeByName('Educational | Classroom').get()
    assert s.people() and s.lights() and s.electricEquipment() and s.designSpecificationOutdoorAir().is_initialized()
    assert s.people()[0].numberofPeopleSchedule().is_initialized()
    assert not s.defaultConstructionSet().is_initialized()

@pytest.mark.parametrize("label,role",[("Terraza","outdoor"),("Terrazza","outdoor"),
                                        ("Cavedio","shaft"),("Escalera","stair"),
                                        ("Corridoio","room")])
def test_multilingual_spatial_roles(label,role):
    assert IFC._Analytical_semantics_role({"id":1,"source":"A","name":label}, {},
           IFC._Analytical_model_Config())[0]==role

def test_actual_ifc_analytical_to_osm(tmp_path):
    """Known-answer IFC fixture with labels changed, geometry unchanged.

    Weather assets are supplied by the user's checkout or environment. The
    actual IFC parser and PythonOCC backend are exercised, not mocked.
    """
    import os
    pytest.importorskip("OCC.Core.TopoDS")
    pytest.importorskip("shapely")
    pytest.importorskip("scipy")
    o=pytest.importorskip("openstudio")
    from topologicpy.Topology import Topology
    from topologicpy.Dictionary import Dictionary
    from topologicpy.EnergyModel import EnergyModel
    assets=Path(__file__).resolve().parents[1]/'src/topologicpy/assets/EnergyModel'
    epw=Path(os.environ.get('TPY_TEST_EPW',str(assets/'GBR_London.Gatwick.037760_IWEC.epw')))
    ddy=Path(os.environ.get('TPY_TEST_DDY',str(assets/'GBR_London.Gatwick.037760_IWEC.ddy')))
    if not (epw.is_file() and ddy.is_file()):pytest.skip('Supply TPY_TEST_EPW and TPY_TEST_DDY for native export test.')
    p=Path(__file__).parent/'data/analytical-three-rooms-classified.ifc'
    a=IFC.ClassifySpaces(str(p))
    categories={'MeetingRoom','ClosedOffice','Restroom'}
    assert {x['category'] for x in a.values()}==categories
    result=IFC.AnalyticalModel(str(p),options={'map_unfilled_openings':False,'max_local_merges':0},verbose=False)
    assert result.valid and len(result.spaces)==3
    assert {r['space_semantics']['TPY_type'] for r in result.spaces}==categories
    for cell in Topology.Cells(result.topology):
        d=Topology.Dictionary(cell);d=d if isinstance(d,dict) else Dictionary.PythonDictionary(d)
        assert d['TPY_type'] in categories and d['TPY_spaceEvidence']
    model,report=EnergyModel.ByTopology(result.topology,
        osModelPath=str(assets/'OSMTemplate-OfficeBuilding-3.11.0.osm'),
        weatherFilePath=str(epw),designDayFilePath=str(ddy),
        unclassifiedPolicy='error',returnReport=True)
    assert report['by_status']=={'resolved':3}
    assert {r['category'] for r in report['assignments']}==categories
    assert all(r['ifc_use_evidence'] for r in report['assignments'])
    assert len(model.getThermalZones())==3
    assert len(model.getBuilding().additionalProperties().getFeatureAsString('TPY_spaceClassificationReport').get())>0
    ft=o.energyplus.ForwardTranslator();ft.translateModel(model)
    assert not ft.errors()

def test_actual_mixed_use_export():
    """Native shared topology, specialist space types, and unconditioned shaft."""
    import os
    pytest.importorskip("OCC.Core.TopoDS")
    pytest.importorskip("shapely")
    o=pytest.importorskip("openstudio")
    from topologicpy.Cell import Cell
    from topologicpy.CellComplex import CellComplex
    from topologicpy.Vertex import Vertex
    from topologicpy.Topology import Topology
    from topologicpy.Dictionary import Dictionary
    from topologicpy.EnergyModel import EnergyModel
    assets=Path(__file__).resolve().parents[1]/'src/topologicpy/assets/EnergyModel'
    epw=Path(os.environ.get('TPY_TEST_EPW',str(assets/'GBR_London.Gatwick.037760_IWEC.epw')))
    ddy=Path(os.environ.get('TPY_TEST_DDY',str(assets/'GBR_London.Gatwick.037760_IWEC.ddy')))
    if not (epw.is_file() and ddy.is_file()):pytest.skip('Supply weather assets for native export test.')
    labels=['Büro 01','Salle de réunion','Aseos','Camera da letto','Shaft','Quirófano','Sala riunioni','Warehouse']
    cells=[]
    for i,label in enumerate(labels):
        c=Cell.Prism(origin=Vertex.ByCoordinates(i*6,0,0),width=6,length=6,height=3,placement='lowerleft')
        Topology.SetDictionary(c,{'TPY_name':label,'bim2bem_space_id':'R'+str(i),'tpy_id':'test-cell-'+str(i)})
        cells.append(c)
    cc=CellComplex.ByCells(cells,transferDictionaries=True)
    assert cc and len(Topology.Cells(cc))==len(labels)
    # Assign names to the final verified cells by their known fixture centres.
    for c in Topology.Cells(cc):
        i=int(Vertex.X(Topology.CenterOfMass(c))//6)
        Topology.SetDictionary(c,{'TPY_name':labels[i],'bim2bem_space_id':'R'+str(i),'tpy_id':'test-cell-'+str(i)})
    m,r=EnergyModel.ByTopology(cc,osModelPath=str(assets/'OSMTemplate-MixedUse-3.11.0.osm'),
        weatherFilePath=str(epw),designDayFilePath=str(ddy),floorLevels=[0,3],unclassifiedPolicy='error',returnReport=True)
    assert r['by_status']=={'resolved':len(labels)}
    assert len(m.getThermalZones())==len(labels)
    assert len({x['assigned_space_type'] for x in r['assignments']})>=7
    assert any(not z.useIdealAirLoads() for z in m.getThermalZones())
    assert any(x['conditioning']['mode']=='unconditioned' for x in r['assignments'])
    ft=o.energyplus.ForwardTranslator();ft.translateModel(m);assert not ft.errors()
