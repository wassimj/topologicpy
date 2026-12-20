"""Space-first analytical reconstruction contracts and local BIMData regressions."""
import inspect
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
from topologicpy.IFC import IFC, IFCFastEntity
from topologicpy.Topology import Topology

# Match the public defaults, except that recovery must not merge rooms in tests.
SETTINGS = dict(simplification=.10, drafting_grid=.005, max_wall_gap=.50,
                minimum_room_area=1., minimum_clear_height=1.2,
                max_merge_room_area=4., max_local_merges=0,
                level_tolerance=.25, vertical_gap=.50,
                max_enclosed_vertical_gap=3., tolerance=1e-5,
                geometry_tolerance=.03, network_angular_tolerance=2.5,
                preserve_inclined_source=True, max_source_faces=128,
                reconcile_conflicting_spaces=True, map_unfilled_openings=False,
                role_overrides={})
DATA = Path(os.environ.get('TOPOLOGICPY_BIMDATA', Path(__file__).parent / 'data' / 'bimdata'))
FILES = sorted(DATA.rglob('*.ifc'))
ENVELOPE_ERROR = 'NEW_UNRESOLVED_ENCLOSED_VERTICAL_GAPS'


def record(i, polygon, bottom=0., top=3., name='Room', **kwargs):
    return dict(dict(id=i, source=str(i), type='IFCSPACE', footprint=polygon,
                     z0=bottom, z1=top, name=name, long_name='', building=1,
                     storey=2), **kwargs)


def layout(records, **options):
    return IFC._AnalyticalNew_layout(records, {}, dict(SETTINGS, **options))


def source_ids(rooms):
    return {sid for r in rooms for sid in r['source_space_ids']}


def exclusions(fidelity):
    return {r['source']: r['reason'] for r in fidelity['excluded_source_spaces']}


def assert_partition(rooms):
    assert rooms
    for r in rooms:
        p = shape(r['footprint'])
        assert p.is_valid and p.area > 0
        assert r['top'] - r['bottom'] >= SETTINGS['minimum_clear_height'] - SETTINGS['tolerance']
    groups, pairs = IFC._AnalyticalNew_components(rooms, SETTINGS['tolerance'])
    assert sum(map(len, groups)) == len(rooms)
    return groups, pairs


def assert_native(result):
    assert result.topology is not None, result.report()
    assert result.statistics['geometry_verified'], result.report()
    assert result.cell_complexes
    assert all(Topology.IsInstance(cc, 'CellComplex') for cc in result.cell_complexes)
    assert len(Topology.Cells(result.topology)) == len(result.spaces)
    assert sum(len(Topology.Cells(cc)) for cc in result.cell_complexes) == len(result.spaces)
    assert all(len(b['owners']) in (1, 2) for b in result.boundaries)
    assert result.statistics['minimum_edge_length'] > SETTINGS['tolerance'] * .5
    assert result.statistics['minimum_face_area'] > max(SETTINGS['tolerance']**2, 1e-8)
    assert all(r['analytical_volume'] > 0 for r in result.spaces)
    # The native implementation checks adjacency before inverse rotation; do
    # not repeat exact planar overlays in restored world coordinates.
    assert all(shape(r['footprint']).is_valid and shape(r['footprint']).area > 0
               for r in result.spaces)
    assert result.statistics['verified_shared_faces'] == sum(len(b['owners']) == 2 for b in result.boundaries)


def test_public_signature():
    params = inspect.signature(IFC.AnalyticalModel).parameters
    assert list(params) == ['file', 'options', 'coordinateFrame', 'progress',
                            'alignBuildingAxes', 'verbose', 'spaceTypeOverrides',
                            'spaceTypeAliases', 'spaceClassificationMap']
    for name in ('spaceTypeOverrides', 'spaceTypeAliases', 'spaceClassificationMap'):
        assert params[name].default is None
    assert params['coordinateFrame'].default == 'world'
    assert params['alignBuildingAxes'].default is True
    assert params['verbose'].default is True
    assert not hasattr(IFC, 'AnalyticalModelNew')


@pytest.mark.parametrize('options', [dict(unknown_option=True), dict(max_local_merges=-1),
    dict(max_enclosed_vertical_gap=0), dict(drafting_grid=.2), dict(tolerance=.01),
    dict(map_unfilled_openings='False'), dict(simplification=float('nan'))])
def test_invalid_options_rejected(options):
    with pytest.raises((ValueError, TypeError)):
        IFC.AnalyticalModel('unused', options=options, verbose=False)


def test_hierarchy_requires_storey_under_building_and_accepts_nested_spaces():
    e = {i: IFCFastEntity(i, kind, []) for i, kind in
         [(1,'IFCBUILDING'), (2,'IFCBUILDINGSTOREY'), (3,'IFCSPACE'),
          (4,'IFCWALL'), (5,'IFCWALL'), (6,'IFCBUILDINGSTOREY'), (7,'IFCWALL')]}
    for i, parent, children in [(10,1,[2,5]), (11,2,[3]), (12,3,[4]), (13,6,[7])]:
        e[i] = IFCFastEntity(i, 'IFCRELAGGREGATES', [None]*4 + [('REF',parent), [('REF',c) for c in children]])
    m = IFC._Simplified_membership(e)
    assert m[4] == (1,2) and m[3] == (1,2)
    assert 5 not in m and 7 not in m


def test_low_height_and_plenum_excluded():
    rooms, _, fidelity = layout([record(1, box(0,0,4,4)),
        record(2, box(4,0,8,4), top=.5), record(3, box(0,0,4,4),3,3.5,'Plenum')])
    assert source_ids(rooms) == {'1'}
    assert {'2','3'} <= exclusions(fidelity).keys()


def test_straight_wall_becomes_shared_centreline_without_empty_strip():
    records = [record(1,box(0,0,4,4)), record(2,box(4.2,0,8.2,4)),
               record(3,box(4,0,4.2,4),type='IFCWALL')]
    rooms, _, _ = layout(records)
    polygons = [shape(r['footprint']) for r in rooms]
    assert len(polygons) == 2
    assert source_ids(rooms) == {'1','2'}
    assert unary_union(polygons).symmetric_difference(box(0,0,8.2,4)).area < 1e-8
    shared = polygons[0].boundary.intersection(polygons[1].boundary)
    assert shared.length == pytest.approx(4)
    assert shared.bounds[0] == pytest.approx(4.1)
    assert shared.bounds[2] == pytest.approx(4.1)
    _, pairs = assert_partition(rooms)
    assert len(pairs) == 1



def test_sliver_absorption_preserves_source_identity():
    rooms, _, fidelity = layout([record(1,box(0,0,4,4)), record(2,box(4.02,0,8,4)),
        record(3,box(4,0,4.02,4)), record(4,box(0,0,8,4),3,3.5,'Plenum')])
    assert len(rooms)==2 and source_ids(rooms)=={'1','2','3'}
    assert fidelity['source_space_coverage']==pytest.approx(1)
    assert '4' in exclusions(fidelity)
    assert len(assert_partition(rooms)[1])==1


def test_disconnected_spaces_remain_independent_components():
    rooms, _, _ = layout([record(1,box(0,0,4,4)), record(2,box(20,0,24,4))])
    groups, pairs = assert_partition(rooms)
    assert len(groups)==2 and not pairs
    assert source_ids(rooms)=={'1','2'}


@pytest.mark.parametrize('angle', [-27.9,7.,31.])
def test_dominant_orientation_and_inverse_rotation(angle):
    from shapely.affinity import rotate
    p=rotate(box(0,0,8,4),angle,origin=(0,0))
    points=[[x,y,z] for z in (0.,3.) for x,y in list(p.exterior.coords)[:-1]]
    records=[record(1,p,points=points)]
    orientation=IFC._Simplified_building_orientation(records,SETTINGS)
    assert orientation['applied'] and orientation['confidence']==pytest.approx(1.)
    assert orientation['angle_degrees']==pytest.approx(angle)
    aligned=IFC._Simplified_rotate_evidence(records,-angle)
    assert aligned[0]['footprint'].symmetric_difference(box(0,0,8,4)).area < 1e-8
    restored=IFC._Simplified_rotate_evidence(aligned,angle)
    assert restored[0]['footprint'].symmetric_difference(p).area < 1e-8
    import numpy as np
    assert np.asarray(restored[0]['points']) == pytest.approx(np.asarray(points),abs=1e-10)


def test_overlapping_area_record_does_not_swallow_rooms():
    rooms, _, fidelity = layout([record(1,box(0,0,4,4)), record(2,box(4,0,8,4)),
                                 record(3,box(0,0,8,4),name='Gross area')])
    assert source_ids(rooms) == {'1','2'}
    assert '3' in exclusions(fidelity)


@pytest.mark.parametrize('label', ['BRA','BOA','BYA'])
def test_area_measurements_require_geometric_corroboration(label):
    refs = [record(1,box(0,0,4,4)), record(2,box(4.2,0,8.2,4)),
            record(3,box(-.5,-.5,8.7,4.5),name=label)]
    rooms, _, fidelity = layout(refs)
    assert source_ids(rooms) == {'1','2'}
    assert {r['source'] for r in fidelity['excluded_area_measurements']} == {'3'}
    assert len(assert_partition(rooms)[1]) == 1
    alone, _, report = layout([refs[2]])
    assert source_ids(alone) == {'3'}
    assert not report['excluded_area_measurements']


def test_partial_aggregate_does_not_create_exterior_fragments():
    refs = [record(1,box(0,0,4,4)), record(2,box(4.2,0,8.2,4)),
            record(3,box(0,4.2,4,8.2))]
    summary = unary_union([r['footprint'] for r in refs]).buffer(.2,join_style=2)
    rooms, _, fidelity = layout(refs + [record(4,summary,name='Area summary')])
    assert source_ids(rooms) == {'1','2','3'}
    assert len(rooms) == 3 and '4' in exclusions(fidelity)
    assert unary_union([shape(r['footprint']) for r in rooms]).intersection(box(5,5,7,7)).area == 0
    for room in rooms:
        p = shape(room['footprint'])
        source = next(r for r in refs if r['source'] == room['source_space_id'])
        assert p.intersection(source['footprint']).area > .9*source['footprint'].area


def test_courtyard_preserved():
    courtyard = box(3,3,7,7)
    footprint = box(0,0,10,10).difference(courtyard)
    rooms, _, _ = layout([record(1,footprint)])
    actual = unary_union([shape(r['footprint']) for r in rooms])
    assert actual.symmetric_difference(footprint).area < 1e-8
    assert len(actual.interiors) == 1
    assert actual.intersection(courtyard).area == 0


def test_nested_occupied_island_preserved():
    island = box(3,3,7,7)
    hall = box(0,0,10,10).difference(island)
    rooms, _, _ = layout([record(1,hall,name='Hall'), record(2,island,name='Office')])
    assert source_ids(rooms) == {'1','2'}
    assert len(rooms) == 2 and len(assert_partition(rooms)[1]) == 1
    assert unary_union([shape(r['footprint']) for r in rooms]).area == pytest.approx(100)


def test_duplicate_identity_retains_both_source_ids():
    rooms, _, fidelity = layout([record(1,box(0,0,4,4),name='Office 1'),
                                record(2,box(0,0,4,4),name='Office 1')])
    assert len(rooms) == 1 and source_ids(rooms) == {'1','2'}
    assert len(fidelity['duplicate_source_spaces']) == 1
    assert fidelity['source_space_coverage'] == pytest.approx(1)


def test_roof_designations_and_voids_not_rooms_but_provider_is():
    rooms, _, fidelity = layout([record(1,box(0,0,4,4),name='PROVIDER CUBICLES'),
        record(2,box(0,0,4,4),3,7,'ROOF'),
        record(3,box(4,0,8,4),name='OPEN TO BELOW')])
    assert source_ids(rooms) == {'1'}
    assert exclusions(fidelity)['2'] == 'roof'
    assert exclusions(fidelity)['3'] == 'void'


def test_roomless_storey_not_invented_in_building_with_explicit_rooms():
    refs = [record(1,box(0,0,4,4)), record(2,box(0,0,4,4),3,3.3,type='IFCSLAB',storey=3,predefined_type='FLOOR'),
            record(3,box(0,0,.2,4),3,6,type='IFCWALL',storey=3)]
    rooms, _, _ = layout(refs)
    assert len(rooms) == 1 and source_ids(rooms) == {'1'}


def envelope_evidence(upper=False, roof=False, ceiling=True, walls=True, partial=False, void=None):
    """Synthetic construction evidence; cap must contain actual horizontal faces."""
    p = box(0,0,4,4)
    records = [record(1,p,0,2.8,'Lower')]
    cap = box(0,0,2,4) if partial else p
    if upper:
        records.append(record(2,cap,4.5,7.3,'Upper',storey=3))
    if ceiling:
        records.append(record(3,p,2.8,2.85,type='IFCCOVERING',predefined_type='CEILING'))
    if walls:
        for i,w in enumerate([box(-.2,-.2,0,4.2),box(4,-.2,4.2,4.2),
                              box(0,-.2,4,0),box(0,4,4,4.2)],10):
            records.append(record(i,w,0,4.5,type='IFCWALL'))
    if roof:
        x0,y0,x1,y1 = cap.bounds
        records.append(record(20,cap,4.5,4.7,type='IFCROOF',
            points=[[x0,y0,4.5],[x1,y0,4.5],[x1,y1,4.5],[x0,y1,4.5]],faces=[[0,1,2,3]]))
    if void:
        records.append(record(21,p,2.8,4.5,name=void,external=void=='Courtyard'))
    return records


@pytest.mark.parametrize('case, expected_top, evidence', [
    (dict(upper=True),4.5,'occupied_upper_floor_and_ceiling'),
    (dict(roof=True),4.5,'physical_cap'),
    (dict(roof=True,void='OPEN TO BELOW'),4.5,'physical_cap'),
    (dict(),2.8,None),
    (dict(upper=True,ceiling=False),2.8,None),
    (dict(upper=True,walls=False),2.8,None),
    (dict(roof=True,void='Courtyard'),2.8,None),
    (dict(upper=True,void='OPEN TO BELOW'),2.8,None),
])
def test_evidence_based_vertical_reconciliation(case, expected_top, evidence):
    rooms, _, fidelity = layout(envelope_evidence(**case))
    lower = next(r for r in rooms if r['source_space_id'] == '1')
    assert lower['top'] == pytest.approx(expected_top)
    report = fidelity['vertical_reconciliation']
    if evidence:
        assert len(report['extensions']) == 1
        assert report['extensions'][0]['evidence'] == evidence
        assert report['added_volume_m3'] == pytest.approx(16*(4.5-2.8))
    else:
        assert not report['extensions']
    assert_partition(rooms)


def test_roof_label_or_footprint_without_mesh_does_not_prove_overhead_cover():
    refs = envelope_evidence()
    refs += [record(20,box(0,0,4,4),4.5,7.5,'ROOF'),
             record(22,box(0,0,4,4),4.5,4.7,type='IFCROOF')]
    rooms, _, fidelity = layout(refs)
    assert len(rooms) == 1 and rooms[0]['top'] == pytest.approx(2.8)
    assert not fidelity['vertical_reconciliation']['extensions']


def test_partial_overhead_coverage_reports_error_without_extension():
    rooms, diagnostics, fidelity = layout(envelope_evidence(upper=True,partial=True))
    lower = next(r for r in rooms if r['source_space_id'] == '1')
    assert lower['top'] == pytest.approx(2.8)
    report = fidelity['vertical_reconciliation']
    assert not report['extensions'] and len(report['unresolved']) == 1
    assert report['unresolved_volume_m3'] > 0
    assert any(d.code == ENVELOPE_ERROR and d.severity == 'error' for d in diagnostics)
    assert not IFC._Analytical_model_Result(topology=object(), diagnostics=diagnostics).valid


@pytest.mark.parametrize('limit', [.5,1.0])
def test_vertical_gap_limit_respected(limit):
    rooms, _, fidelity = layout(envelope_evidence(upper=True),max_enclosed_vertical_gap=limit)
    assert next(r for r in rooms if r['source_space_id']=='1')['top'] == pytest.approx(2.8)
    assert not fidelity['vertical_reconciliation']['extensions']


@pytest.mark.parametrize('offset', [.58, .8])
def test_minor_split_level_overlap_preserves_both_room_heights(offset):
    lower = box(0, 0, 4, 4)
    upper = box(3.995, 0, 8, 4)
    rooms, diagnostics, fidelity = layout([
        record(1, lower, 0., 3., 'Lower'),
        record(2, upper, offset, offset+3., 'Upper', storey=3)])
    assert source_ids(rooms) == {'1', '2'} and len(rooms) == 2
    by_source = {r['source_space_id']: r for r in rooms}
    assert by_source['1']['bottom'] == pytest.approx(0.)
    assert by_source['1']['top'] == pytest.approx(3.)
    assert by_source['2']['bottom'] == pytest.approx(offset)
    assert by_source['2']['top'] == pytest.approx(offset+3.)
    polygons = [shape(r['footprint']) for r in rooms]
    assert polygons[0].intersection(polygons[1]).area <= SETTINGS['tolerance']**2*10
    assert unary_union(polygons).symmetric_difference(lower.union(upper)).area < 1e-8
    assert len(assert_partition(rooms)[1]) == 1
    repairs = fidelity['cross_level_overlap_repairs']
    assert len(repairs) == 1 and set(repairs[0]['source_ids']) == {'1', '2'}
    assert repairs[0]['removed_area_m2'] == pytest.approx(.02)
    assert any(d.code == 'NEW_CROSS_LEVEL_OVERLAP_REPAIRED' and d.severity == 'warning' for d in diagnostics)
    faces, owners = IFC._AnalyticalNew_local_face_plan(rooms, SETTINGS['tolerance'])
    assert any(len(ids)==2 for ids in owners)


def test_substantial_split_level_overlap_remains_an_error():
    with pytest.raises(ValueError, match='insufficient height'):
        layout([record(1, box(0,0,4,4),0.,3.,'Lower'),
                record(2, box(3.8,0,8,4),.58,3.58,'Upper',storey=3)])


@pytest.mark.parametrize('case', ['aggregate', 'unrelated_number', 'different_use',
    'insufficient_area', 'insufficient_volume', 'overlapping_children',
    'separate_floor', 'different_building'])
def test_cross_level_hierarchical_aggregate_requires_corroborating_evidence(case):
    # Coarse representation starts 450 mm above detailed constituent rooms.
    parent=record(10,box(0,0,10,4),.45,3.45,'A.1',long_name='Commercial',storey=3)
    children=[record(11,box(0,0,8.8,4),0.,3.5,'A.1.1',long_name='Commercial'),
              record(12,box(8.9,0,10,4),0.,3.5,'A.1.2',long_name='Commercial')]
    if case=='unrelated_number':children[1]['name']='A.2.2'
    if case=='different_use':children[1]['long_name']='Office'
    if case=='insufficient_area':children[1]['footprint']=box(9.5,0,10,4)
    if case=='insufficient_volume':children[0]['z1']=2.95
    if case=='overlapping_children':children[1]['footprint']=box(8.7,0,10,4)
    if case=='separate_floor':parent.update(z0=3.5,z1=6.5)
    if case=='different_building':children[1]['building']=2
    refs=[parent,*children]
    report=IFC._AnalyticalNew_cross_level_aggregates(refs,SETTINGS)
    if case!='aggregate':
        assert not report
        return
    assert len(report)==1 and report[0]['source']=='10'
    assert not IFC._AnalyticalNew_cross_level_aggregates(refs,dict(SETTINGS,reconcile_conflicting_spaces=False))
    assert set(report[0]['child_source_ids'])=={'11','12'}
    assert report[0]['projected_area_coverage']==pytest.approx(.99)
    assert report[0]['prismatic_volume_coverage']==pytest.approx(.99)
    rooms,diagnostics,fidelity=layout(refs)
    assert source_ids(rooms)=={'11','12'} and len(rooms)==2
    assert all(r['top']-r['bottom']==pytest.approx(3.5) for r in rooms)
    assert fidelity['source_space_coverage']==pytest.approx(1.)
    assert exclusions(fidelity)['10']=='corroborated cross-level hierarchical aggregate'
    assert fidelity['excluded_cross_level_aggregates']==report
    assert any(d.code=='NEW_CROSS_LEVEL_AGGREGATES_EXCLUDED' for d in diagnostics)
    assert_partition(rooms)


def test_cross_level_summary_does_not_exclude_unrelated_same_number_below():
    parent=record(10,box(0,0,10,4),.45,3.45,'A.1',long_name='Commercial',storey=3)
    basement=record(13,box(0,0,10,4),-3.,0.,'A.1',long_name='Commercial',storey=1)
    children=[record(11,box(0,0,8.8,4),0.,3.5,'A.1.1',long_name='Commercial'),
              record(12,box(8.9,0,10,4),0.,3.5,'A.1.2',long_name='Commercial')]
    rooms,_,fidelity=layout([parent,basement,*children])
    assert source_ids(rooms)=={'11','12','13'}
    assert [r['source'] for r in fidelity['excluded_cross_level_aggregates']]==['10']
    assert_partition(rooms)


def test_stacked_rooms_preserve_horizontal_interface_without_repair():
    p=box(0,0,4,4)
    rooms, _, fidelity=layout([record(1,p,0.,3.),record(2,p,3.,6.,storey=3)])
    assert len(rooms)==2 and source_ids(rooms)=={'1','2'}
    assert not fidelity['cross_level_overlap_repairs']
    assert len(assert_partition(rooms)[1])==1
    assert sorted((r['bottom'],r['top']) for r in rooms)==[(0.,3.),(3.,6.)]



@pytest.mark.parametrize('case, extends', [('coincident', True), ('no_mesh', False),
    ('wrong_elevation', False), ('wall_only', False), ('courtyard', False),
    ('interior_hole', False)])
def test_structural_wall_end_faces_complete_supported_floor_only(case, extends):
    # 0.4 m wide strip between slabs at the same structural level.
    # Wall footprint by itself is deliberately insufficient evidence.
    refs = envelope_evidence()
    cap_z = 4.5
    slabs = [box(0,0,1.8,4),box(2.2,0,4,4)]
    if case == 'interior_hole':
        slabs = [box(0,0,1.8,4),box(2.2,0,2.5,4),box(3.5,0,4,4),
                 box(2.5,0,3.5,1),box(2.5,3,3.5,4)]
    def faces(p,z):
        pts=[[x,y,z] for x,y in list(p.exterior.coords)[:-1]]
        return dict(points=pts,faces=[list(range(len(pts)))])
    if case != 'wall_only':
        for i,p in enumerate(slabs,30):
            refs.append(record(i,p,4.3,cap_z,type='IFCSLAB',predefined_type='FLOOR',**faces(p,cap_z)))
    wall=box(1.8,0,2.2,4)
    z=cap_z+.1 if case=='wrong_elevation' else cap_z
    refs.append(record(40,wall,z,7.5,type='IFCWALL',**({} if case=='no_mesh' else faces(wall,z))))
    if case=='courtyard':
        refs.append(record(41,wall,2.8,7.5,name='Courtyard',external=True))
    rooms,diagnostics,fidelity=layout(refs)
    lower=next(r for r in rooms if r['source_space_id']=='1')
    report=fidelity['vertical_reconciliation']
    assert lower['top']==pytest.approx(4.5 if extends else 2.8)
    assert bool(report['extensions'])==extends
    if extends:
        entry=report['extensions'][0]
        assert entry['physical_cap_fraction_before_wall_support']==pytest.approx(.90)
        assert entry['support_fraction']==pytest.approx(1.)
        assert entry['structural_wall_source_ids']==['40']
        assert {'30','31','40'} <= set(entry['construction_source_ids'])
        assert not report['unresolved']
        assert not any(d.code==ENVELOPE_ERROR for d in diagnostics)


@pytest.mark.parametrize('width, repaired', [(.15,True),(.35,False)])
def test_authored_tall_space_local_boundary_repair(width,repaired):
    # The lower space spans two storeys; the upper room intersects only a
    # boundary strip. The higher footprint is trimmed, leaving lower intact.
    lower=box(0,0,2,2)
    upper=box(2-width,0,8,1)
    rooms,diagnostics,fidelity=layout([record(1,lower,0.,5.6,'Tall'),
        record(2,upper,3.,5.6,'Upper',storey=3)])
    by={r['source_space_id']:r for r in rooms}
    repairs=fidelity['cross_level_overlap_repairs']
    assert bool(repairs)==repaired
    assert shape(by['1']['footprint']).equals(lower)
    assert by['1']['top']==pytest.approx(5.6 if repaired else 3.)
    if repaired:
        assert repairs[0]['reason']=='preserve_authored_tall_space'
        assert repairs[0]['removed_area_m2']==pytest.approx(width)
        assert shape(by['2']['footprint']).equals(upper.difference(lower))
        assert by['2']['bottom']==pytest.approx(3.)
        assert by['2']['top']==pytest.approx(5.6)
    assert_partition(rooms)

def test_roundoff_equivalent_levels_emit_one_horizontal_interface():
    p = mapping(box(0,0,4,4))
    rooms = [dict(id='lower',footprint=p,bottom=0.,top=3.+1e-13),
             dict(id='upper',footprint=p,bottom=3.,top=6.)]
    tol = SETTINGS['tolerance']
    IFC._AnalyticalNew_canonical_levels(rooms,tol)
    assert rooms[0]['top'] == rooms[1]['bottom'] == 3.
    faces, owners = IFC._AnalyticalNew_local_face_plan(rooms,tol)
    assert len(faces) == 11
    assert sum(len(ids)==2 for ids in owners) == 1
    assert len(assert_partition(rooms)[1]) == 1


def spanning_wall_evidence(roof=True, wall_top=6., partial_roof=False):
    """Two storeys; all four enclosure walls are assigned to the lower one."""
    walls = [box(-.2,-.2,0,4.2),box(4,-.2,4.2,4.2),
             box(0,-.2,4,0),box(0,4,4,4.2)]
    refs = [record(i,w,0.,wall_top,type='IFCWALL',storey=2)
            for i,w in enumerate(walls,10)]
    refs += [record(20,box(-.2,-.2,4.2,4.2),-.2,0.,type='IFCSLAB',storey=2,predefined_type='FLOOR'),
             record(21,box(-.2,-.2,4.2,4.2),2.8,3.,type='IFCSLAB',storey=3,predefined_type='FLOOR')]
    if roof:
        refs.append(record(22,box(-.2,-.2,2 if partial_roof else 4.2,4.2),5.8,6.,
                           type='IFCSLAB',storey=4,predefined_type='ROOF'))
    context = {'storeys': {2:{'elevation':0.},3:{'elevation':3.},4:{'elevation':6.}}}
    return refs,context


def test_roomless_multistorey_walls_follow_physical_extent():
    refs,context = spanning_wall_evidence()
    rooms,diagnostics,fidelity = IFC._AnalyticalNew_layout(refs,context,SETTINGS)
    assert len(rooms)==2 and all(r['inferred'] for r in rooms)
    assert sorted((r['storey'],r['bottom'],r['top']) for r in rooms)==[(2,0.,3.),(3,3.,6.)]
    assert not fidelity['source_space_coverage_applicable']
    upper = next(r for r in rooms if r['storey']==3)
    assert upper['inferred_evidence_step_ids']==dict(walls=[10,11,12,13],floors=[21],overhead=[22])
    assert len(assert_partition(rooms)[1])==1
    faces,owners=IFC._AnalyticalNew_local_face_plan(rooms,SETTINGS['tolerance'])
    assert sum(len(o)==2 for o in owners)==1
    assert not any(d.severity=='error' for d in diagnostics)


@pytest.mark.parametrize('roof,wall_top,partial_roof',[(False,6.,False),(True,3.,False),(True,6.,True)])
def test_roomless_upper_floor_requires_physical_enclosure(roof,wall_top,partial_roof):
    refs,context=spanning_wall_evidence(roof,wall_top,partial_roof)
    rooms,diagnostics,_=IFC._AnalyticalNew_layout(refs,context,SETTINGS)
    assert len(rooms)==1 and rooms[0]['storey']==2 and rooms[0]['top']==pytest.approx(3.)
    if wall_top==6.:
        assert any(d.code=='NEW_INFERRED_REGION_WITHOUT_UPPER_ENCLOSURE' for d in diagnostics)


def test_roomless_upper_floor_preserves_interior_roof_hole():
    refs,context=spanning_wall_evidence()
    refs[-1]['footprint']=refs[-1]['footprint'].difference(box(1.8,1.8,2.2,2.2))
    rooms,diagnostics,_=IFC._AnalyticalNew_layout(refs,context,SETTINGS)
    assert len(rooms)==1 and rooms[0]['storey']==2
    assert any(d.code=='NEW_INFERRED_REGION_WITHOUT_UPPER_ENCLOSURE' for d in diagnostics)


def test_diagonal_horizontal_overlay_keeps_narrow_real_interface():
    # A diagonal, nearly coincident boundary can produce zero-area overlay
    # atoms and a representative point outside a genuine narrow polygon.
    from shapely.geometry import Polygon
    lower=Polygon([(79.1,27.67),(79.965,26.81),(79.025,25.87),(77.71,24.56),(76.85,25.42)])
    upper=Polygon([(79.1,27.67),(79.965,26.81),(79.025,25.87),(77.72502857142857,24.574971428571434),(76.865,25.435)])
    rooms=[dict(id='lower',footprint=mapping(lower),bottom=0.,top=3.),
           dict(id='upper',footprint=mapping(upper),bottom=3.,top=6.)]
    faces,owners=IFC._AnalyticalNew_local_face_plan(rooms,SETTINGS['tolerance'])
    xyz,rings=IFC._AnalyticalNew_shared_ring_graph(faces,SETTINGS['tolerance'])
    counts=[Counter() for _ in rooms]
    for face,ids in zip(rings,owners):
        for i in ids:
            for ring in face:
                counts[i].update(tuple(sorted((a,b))) for a,b in zip(ring,ring[1:]+ring[:1]))
    assert all(c and set(c.values())=={2} for c in counts)
    assert any(ids=={0,1} for ids in owners)
    assert any(ids=={0} and all(abs(p[2]-3.)<1e-8 for p in outer)
               for (outer,_),ids in zip(faces,owners))


def test_numerically_pinched_horizontal_interface_preserves_both_face_regions():
    from shapely.geometry import Polygon
    # Two genuine overlap regions touch at a point at native precision.
    # Their overlay can be one valid GEOS polygon with a numerical neck.
    lower=Polygon([(15.785,13.325),(16.615,14.9),(18.63,13.835),
        (16.58,9.96),(14.565,11.03),(14.595,11.09),(15.03,11.91),
        (15.98,11.41),(16.19,11.8),(15.68,12.07),(16.215,13.09)])
    upper=Polygon([(13.195,12.33),(13.945,13.75),(14.05,13.69),
        (14.315,14.195),(15.06,15.595),(16.56,14.795),(15.63,13.04),
        (14.57,11.04),(14.61,11.015),(14.54,10.985),(13.04,11.78),(13.3,12.27)])
    rooms=[dict(id='lower',footprint=mapping(lower),bottom=0.,top=3.),
           dict(id='upper',footprint=mapping(upper),bottom=3.,top=6.)]
    faces,owners=IFC._AnalyticalNew_local_face_plan(rooms,SETTINGS['tolerance'])
    xyz,rings=IFC._AnalyticalNew_shared_ring_graph(faces,SETTINGS['tolerance'])
    counts=[Counter() for _ in rooms]
    shared=[]
    for (outer,holes),face,ids in zip(faces,rings,owners):
        if ids=={0,1}:
            shared.append(Polygon([(p[0],p[1]) for p in outer],
                                  [[(p[0],p[1]) for p in h] for h in holes]))
        for i in ids:
            for ring in face:
                assert len(set(ring))==len(ring)
                counts[i].update(tuple(sorted((a,b))) for a,b in zip(ring,ring[1:]+ring[:1]))
    assert all(c and set(c.values())=={2} for c in counts)
    assert len(shared)>=2
    assert unary_union(shared).symmetric_difference(lower.intersection(upper)).area < 1e-7


def split_source_hole_fixture():
    from shapely.geometry import Polygon
    a=Polygon([(2.23,2.01),(2.53,2.00),(2.53,2.005)])
    b=Polygon([(2.23,2.01),(2.005,2.015),(2.,2.01)])
    joined=unary_union([a,b]).convex_hull
    other=box(3.,3.,3.1,3.1)
    outer=box(0,0,4,4)
    p=Polygon(outer.exterior,[a.exterior,b.exterior,other.exterior])
    original=Polygon(outer.exterior,[joined.exterior,other.exterior])
    room=dict(id='room',source_space_id='1',source_space_ids=['1'],
              footprint=mapping(p),area=p.area,bottom=0.,top=3.)
    return room,record(1,original),a,b,other,joined


def test_split_source_void_reconnection_preserves_holes_and_manifold_edges():
    room,source,a,b,other,joined=split_source_hole_fixture()
    result,repairs=IFC._AnalyticalNew_repair_split_source_holes([room],[source],SETTINGS)
    assert len(repairs)==1 and repairs[0]['repair']=='reconnect_split_source_void'
    p=shape(result[0]['footprint']);old=shape(room['footprint'])
    assert p.is_valid and len(p.interiors)==2
    assert p.equals(source['footprint']) and p.exterior.equals(old.exterior)
    assert old.area-p.area==pytest.approx(repairs[0]['added_void_area_m2'])
    assert p.difference(old).area==0 and p.intersection(other).area==0
    assert result[0]['source_space_ids']==room['source_space_ids']
    faces,owners=IFC._AnalyticalNew_local_face_plan(result,SETTINGS['tolerance'])
    _,rings=IFC._AnalyticalNew_shared_ring_graph(faces,SETTINGS['tolerance'])
    counts=Counter(tuple(sorted((a,b))) for rr in rings for ring in rr
                   for a,b in zip(ring,ring[1:]+ring[:1]))
    assert counts and set(counts.values())=={2}
    # No mutation and no cumulative enlargement on another pass.
    again,more=IFC._AnalyticalNew_repair_split_source_holes(result,[source],SETTINGS)
    assert not more and shape(again[0]['footprint']).equals(p)


@pytest.mark.parametrize('case',['missing_source','different_holes','occupied_hole','inferred'])
def test_split_source_void_reconnection_requires_source_and_unoccupied_cavity(case):
    from shapely.geometry import Polygon
    room,source,a,b,other,joined=split_source_hole_fixture()
    rooms=[room];records=[source]
    if case=='missing_source':records=[]
    if case=='different_holes':
        # Separate authored voids must never be joined by this repair.
        source['footprint']=Polygon(box(0,0,4,4).exterior,
            [a.buffer(-.0001).exterior,b.buffer(-.0001).exterior,other.exterior])
    if case=='occupied_hole':
        rooms.append(dict(id='neighbour',source_space_id='2',footprint=mapping(a),
                          area=a.area,bottom=0.,top=3.))
    if case=='inferred':room['inferred']=True
    result,repairs=IFC._AnalyticalNew_repair_split_source_holes(rooms,records,SETTINGS)
    assert not repairs and result==rooms


@pytest.mark.pythonocc_only
def test_native_roomless_multistorey_enclosure():
    refs,context=spanning_wall_evidence()
    result=IFC._AnalyticalNew_building(refs,context,SETTINGS)
    assert result.valid,result.report()
    assert_native(result)
    assert len(result.spaces)==2


@pytest.mark.pythonocc_only
def test_native_shared_partition_reassigns_sliver_and_excludes_plenum():
    refs = [record(1,box(0,0,4,4)), record(2,box(4.02,0,8,4)),
            record(3,box(4,0,4.02,4)), record(4,box(0,0,8,4),3,3.5,'Plenum')]
    result = IFC._AnalyticalNew_building(refs,{},SETTINGS)
    assert result.valid, result.report()
    assert_native(result)
    assert len(result.spaces) == 2
    assert result.statistics['verified_shared_faces'] >= 1
    # Small absorbed spaces retain their provenance; only the plenum is excluded.
    assert source_ids(result.spaces) == {'1','2','3'}
    assert '4' in exclusions(result.fidelity)


@pytest.mark.pythonocc_only
def test_native_retry_preserves_rooms(monkeypatch):
    original = IFC._AnalyticalNew_local_shared_complex
    attempts = []
    def fail_first(rooms,*args,**kwargs):
        attempts.append(len(rooms))
        if len(attempts)==1:
            raise ValueError('Injected first native assembly failure')
        return original(rooms,*args,**kwargs)
    def fail(*args,**kwargs):
        raise ValueError('Injected fallback failure')
    monkeypatch.setattr(IFC,'_AnalyticalNew_local_shared_complex',fail_first)
    monkeypatch.setattr(IFC,'_Analytical_cellular_shared_complex',fail)
    monkeypatch.setattr(IFC,'_Analytical_redraw_prism',fail)
    result = IFC._AnalyticalNew_building([record(1,box(0,0,4,4)),record(2,box(4,0,8,4))],{},SETTINGS)
    assert result.valid, result.report()
    assert_native(result)
    assert attempts == [2,2]
    assert source_ids(result.spaces)=={'1','2'}
    assert result.statistics['selected_simplification_m']==pytest.approx(.20)


@pytest.mark.pythonocc_only
def test_all_native_assembly_failures_do_not_merge_rooms_when_disabled(monkeypatch):
    attempts = []
    def fail(rooms,*args,**kwargs):
        attempts.append(len(rooms))
        raise ValueError('Injected native assembly failure')
    def fail_prism(*args,**kwargs):
        raise ValueError('Injected prism failure')
    def forbidden_merge(*args,**kwargs):
        pytest.fail('Local room aggregation is disabled')
    monkeypatch.setattr(IFC,'_AnalyticalNew_local_shared_complex',fail)
    monkeypatch.setattr(IFC,'_Analytical_cellular_shared_complex',fail)
    monkeypatch.setattr(IFC,'_Analytical_redraw_prism',fail_prism)
    monkeypatch.setattr(IFC,'_AnalyticalNew_merge_small_room',forbidden_merge)
    with pytest.raises(ValueError,match='did not yield verified CellComplexes'):
        IFC._AnalyticalNew_building([record(1,box(0,0,4,4)),record(2,box(4,0,8,4))],{},SETTINGS)
    assert attempts == [2]*6


@pytest.mark.pythonocc_only
@pytest.mark.parametrize('two_rooms',[False,True])
@pytest.mark.parametrize('frame',['world','local'])
def test_public_coordinates_hierarchy_and_lightweight_provenance(monkeypatch,two_rooms,frame):
    from topologicpy.Vertex import Vertex
    from topologicpy.Dictionary import Dictionary
    entities = {i:IFCFastEntity(i,kind,[str(i)]) for i,kind in
                [(1,'IFCBUILDING'),(2,'IFCBUILDINGSTOREY'),(3,'IFCSPACE'),(4,'IFCSPACE')]}
    entities[10] = IFCFastEntity(10,'IFCRELAGGREGATES',[None]*4+[('REF',1),[('REF',2)]])
    entities[11] = IFCFastEntity(11,'IFCRELAGGREGATES',[None]*4+[('REF',2),[('REF',3)]])
    evidence = SimpleNamespace(entities=entities,records=[record(3,box(0,0,4,4)),record(4,box(100,100,200,200))],
                               context={},origin=[1000.,2000.,30.],statistics={'source_sha256':'synthetic-document'})
    if two_rooms:
        entities[5] = IFCFastEntity(5,'IFCSPACE',['5'])
        entities[11].args[5].append(('REF',5))
        evidence.records.append(record(5,box(4,0,8,4)))
    monkeypatch.setattr(IFC,'_Analytical_evidence_read_evidence',lambda *args:evidence)
    events=[]
    result = IFC.AnalyticalModel('mock',options={'max_local_merges':0},coordinateFrame=frame,
                                 progress=lambda event,**details:events.append(event),verbose=False)
    assert result.valid, result.report()
    assert_native(result)
    assert result.statistics['ignored_nonhierarchical_products'] == 1
    assert result.statistics['building_membership'] == 'ifc_hierarchy'
    assert result.statistics['ifc_source_metadata_mode'] == 'ids'
    assert source_ids(result.spaces) == ({'3','5'} if two_rooms else {'3'})
    coords = [Vertex.Coordinates(v) for v in Topology.Vertices(result.topology)]
    x,y,z = (1000.,2000.,30.) if frame=='world' else (0.,0.,0.)
    assert min(p[0] for p in coords) == pytest.approx(x)
    assert max(p[0] for p in coords) == pytest.approx(x+(8 if two_rooms else 4))
    room = next(r for r in result.spaces if r['source_space_id']=='3')
    assert shape(room['footprint']).bounds == pytest.approx((x,y,x+4,y+4))
    assert room['bottom'] == pytest.approx(z)
    assert result.editable_plan['rooms'][0]['bottom'] == pytest.approx(0.)
    assert result.editable_plan['origin'] == [1000.,2000.,30.]
    assert IFC._Analytical_persistence_geometry_signature(result.topology)[2] == (1 if two_rooms else 0)
    assert 'new_source_provenance_complete' in events and 'finished' in events
    root_raw=Topology.Dictionary(result.topology)
    root_data=root_raw if isinstance(root_raw,dict) else Dictionary.PythonDictionary(root_raw)
    assert root_data['tpy_id'] == result.statistics['tpy_id']
    assert root_data['tpy_id'] == result.statistics['tpy_cellcomplex_ids'][0]
    assert root_data['ifc_source_step_id'] == 1
    assert 'bim2bem_space_id' not in root_data
    ids={root_data['tpy_id']}
    for cell in Topology.Cells(result.topology):
        assert not result.topology.shape.IsSame(cell.shape)
        raw=Topology.Dictionary(cell)
        d=raw if isinstance(raw,dict) else Dictionary.PythonDictionary(raw)
        assert d['tpy_id'] and d['tpy_id'] not in ids
        ids.add(d['tpy_id'])
        assert d['ifc_source_document_id']=='synthetic-document'
        rows=json.loads(d['ifc_source_records'])
        assert {r['role'] for r in rows} >= {'primary_space','storey','context_building'}
        assert all('dictionary' not in r for r in rows)
        assert {r['step_id'] for r in rows} == set(d['ifc_source_step_ids'])


def test_bimdata_corpus_present():
    assert FILES, 'Set TOPOLOGICPY_BIMDATA to the BIMData IFC fixture directory'


@pytest.mark.pythonocc_only
@pytest.mark.parametrize('path',FILES,ids=lambda p:p.name)
def test_bimdata_all_files(path):
    result = IFC.AnalyticalModel(str(path),options={'max_local_merges':0},coordinateFrame='local',verbose=False)
    report_dir = os.environ.get('TOPOLOGICPY_ANALYTICAL_REPORTS') or os.environ.get('TOPOLOGICPY_SIMPLIFIED_REPORTS')
    if report_dir:
        destination = Path(report_dir)
        destination.mkdir(parents=True,exist_ok=True)
        summary=dict(file=str(path),valid=result.valid,statistics=result.statistics,
                     buildings=[dict(id=b.building_id,statistics=b.statistics,fidelity=b.fidelity,
                                     diagnostics=[dict(code=d.code,message=d.message,severity=d.severity) for d in b.diagnostics])
                                for b in result.building_models])
        (destination/(path.stem+'.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    stem=path.stem.removesuffix('(1)')
    # The known clinic envelope defect is an explicit expected diagnostic,
    # never permission to ignore other assembly or geometry errors.
    allowed_errors={ENVELOPE_ERROR} if stem=='Medical_Clinic' else set()
    errors={d.code for d in result.diagnostics if d.severity=='error'}
    unexpected = [d for d in result.diagnostics
                  if d.severity == 'error' and d.code not in allowed_errors]
    assert not unexpected, '\n'.join(f'{d.code}: {d.message}' for d in unexpected)
    assert result.valid == (not errors), result.report()
    assert result.building_models
    assert result.statistics['ifc_source_metadata_mode']=='ids'
    for building in result.building_models:
        assert_native(building)
        assert building.statistics['building_membership'] in {'ifc_hierarchy','recovered_spatial_membership'}
        assert not building.fidelity['rejected_native_rooms']
        assert not {d.code for d in building.diagnostics if d.severity=='error'}-allowed_errors
        assert all(r['ifc_provenance']['ifc_source_records'] for r in building.spaces)
    minimum_rooms={'Medical_Clinic':258,'Munkerud_House':54,'SRP_1045':65,'Wellness_Center':53,'Duplex_House':20}
    if stem in minimum_rooms:
        assert result.statistics['rooms'] >= minimum_rooms[stem]
    if stem=='Medical_Clinic':
        reports=[b.fidelity['vertical_reconciliation'] for b in result.building_models]
        assert any(r['extensions'] for r in reports)
        # Fixture-specific GlobalIds: IFC Name contains the room number,
        # whereas the descriptive label is stored in LongName.
        present=source_ids(result.spaces)
        assert {'0ztdC3L1HAzhbhMHypqcAu','0ztdC3L1HAzhbhMHypqc9V'} <= present
        assert not present & {
            '0ClPCUC7jCQRnj1dhupMQD','0ClPCUC7jCQRnj1dhupMQE','0ClPCUC7jCQRnj1dhupMDM',
            '0_IXpwL5b29BZ7C0XgKBsS','0_IXpwL5b29BZ7C0XgKBsG','0_IXpwL5b29BZ7C0XgKBd3',
            '0_IXpwL5b29BZ7C0XgKBd4','0_IXpwL5b29BZ7C0XgKBdO','0_IXpwL5b29BZ7C0XgKBf4'}
        if errors:
            assert any(r['unresolved'] for r in reports)
    if stem=='Munkerud_House':
        assert result.statistics['rooms']==54
        assert sorted(Counter(r['storey'] for r in result.spaces).values())==[18,18,18]
        assert len(source_ids(result.spaces))==54
        assert not any(r.get('inferred') for r in result.spaces)
        assert sum(len(b.fidelity['excluded_area_measurements']) for b in result.building_models)>0
    if stem=='SRP_1045':
        roof_access = [r for r in result.spaces if r['source_space_id']=='2M8mzZQZDA7wMX0K8jXnkT']
        tank_room = [r for r in result.spaces if r['source_space_id']=='1qSU_Bg7f0pvc9HGBIPoHe']
        assert len(roof_access)==len(tank_room)==1
        assert roof_access[0]['id'] != tank_room[0]['id']
        assert roof_access[0]['top']-roof_access[0]['bottom'] == pytest.approx(3.,abs=1e-4)
        assert tank_room[0]['top']-tank_room[0]['bottom'] >= 2.6
        assert any(b.fidelity.get('cross_level_overlap_repairs') for b in result.building_models)
    if stem=='Wellness_Center':
        assert all(r.get('inferred') for r in result.spaces)
        assert sorted(Counter(r['storey'] for r in result.spaces).values())==[12,18,23]
        for room in result.spaces:
            evidence=room['inferred_evidence_step_ids']
            assert all(evidence[key] for key in ('walls','floors','overhead'))
            roles={r['role'] for r in json.loads(room['ifc_provenance']['ifc_source_records'])}
            assert {'inferred_enclosure_wall','inferred_floor_support','inferred_overhead_support'} <= roles
    if stem=='Duplex_House':
        assert result.valid and result.statistics['rooms']==20
        tall=[r for r in result.spaces if r['name'] in {'A105','B105'}]
        assert len(tall)==2
        assert all(r['top']-r['bottom']>=5.681-1e-4 for r in tall)
        assert sum(len(b.fidelity['cross_level_overlap_repairs']) for b in result.building_models)>=2
        extensions=[r for b in result.building_models for r in b.fidelity['vertical_reconciliation']['extensions']]
        assert len([r for r in extensions if r.get('structural_wall_source_ids')])>=2
        assert not any(b.fidelity['vertical_reconciliation']['unresolved'] for b in result.building_models)
    if stem=='OVW_13':
        assert result.valid and result.statistics['rooms']==330
        summaries=[entry for b in result.building_models for entry in b.fidelity['excluded_cross_level_aggregates']]
        assert len(summaries)==2
        assert {r['source'] for r in summaries}=={'1ViDuDNyX9t8TTEejXyurN','1ViDuDNyX9t8TTEejXyveU'}
        assert all(r['prismatic_volume_coverage']>=.95 for r in summaries)
        assert all(set(r['child_source_ids'])<=source_ids(result.spaces) for r in summaries)
        assert all(b.fidelity['source_space_coverage']==pytest.approx(1.) for b in result.building_models)
    if stem=='OVW_32':
        assert result.valid and result.statistics['rooms']==117
        assert '3QwrOzjCDD8w5YU7NDQsNw' in source_ids(result.spaces)
        repairs=[r for b in result.building_models for r in b.fidelity.get('manifold_footprint_repairs',[])]
        assert any(r.get('repair')=='reconnect_split_source_void' and r.get('source')=='3QwrOzjCDD8w5YU7NDQsNw' for r in repairs)
    if stem=='SRP_1433':
        assert result.statistics['analytical_volume'] < 50000


# Aperture recovery and physical roofing evidence regressions.
def aperture_wall(bid, x0, x1, y, owners=None):
    return dict(id=bid, vertices=[[x0,y,0],[x1,y,0],[x1,y,3],[x0,y,3]],
                holes=[], owners=owners or ['room'])


def aperture_window(i=1, source='window', y=0.):
    return dict(id=i, source=source, points=[[0,y,1],[2,y,1],[2,y,2],[0,y,2]],
                faces=[[0,1,2,3]], source_normal=[0,1,0])


def test_aperture_recovery_slices_across_distinct_host_planes():
    hosts=[aperture_wall('left',0,1,.10),aperture_wall('right',1,2,.20)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[aperture_window()],
                     {'1':dict(kind='window',source='window')},1e-5)
    assert not review
    assert {r['boundary_id'] for r in rows}=={'left','right'}
    assert {r['source_element_id'] for r in rows}=={'window'}
    assert .95<sum(r['area_retention'] for r in rows)<=1.000001
    for r in rows:
        assert all(abs(v[1]-({'left':.1,'right':.2}[r['boundary_id']]))<1e-7 for v in r['vertices'])


def test_aperture_recovery_parallel_hosts_do_not_duplicate_opening():
    hosts=[aperture_wall('external',0,2,-.1),aperture_wall('shared',0,2,.1,['a','b'])]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[aperture_window()],
                     {'1':dict(kind='door',source='door')},1e-5)
    assert not review and {r['boundary_id'] for r in rows}=={'shared'}
    assert .95<sum(r['area_retention'] for r in rows)<=1.000001


@pytest.mark.parametrize('distance,kind,expected',[(.4,'window',True),(2.,'window',False),(.4,'void',False)])
def test_aperture_recovery_bounded_search_and_fill_policy(distance,kind,expected):
    rows,review=IFC._AnalyticalNew_aperture_candidates([aperture_wall('host',0,2,distance)],
                      [aperture_window()],{'1':dict(kind=kind,source='opening')},1e-5)
    assert bool(rows)==expected
    assert bool(review)!=expected


def test_duplicate_source_opening_is_not_relocated_to_parallel_wall():
    hosts=[aperture_wall('near',0,2,.05),aperture_wall('far',0,2,.35)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[aperture_window(1,'a'),aperture_window(2,'b')],
                    {'1':dict(kind='window',source='a'),'2':dict(kind='window',source='b')},1e-5)
    assert {r['source_element_id'] for r in rows}=={'a'}
    assert {r['source'] for r in review}=={'b'}


@pytest.mark.parametrize('support,expected',[(False,False),(True,True)])
def test_skylight_projection_requires_evidence_for_extended_roof_search(support,expected):
    def horizontal(bid,z,owners):
        return dict(id=bid,vertices=[[0,0,z],[3,0,z],[3,3,z],[0,3,z]],holes=[],owners=owners)
    hosts=[horizontal('bottom',0.,['a']),horizontal('roof',3.,['a']),horizontal('shared',4.,['a','b'])]
    o=dict(id=1,source='sky',points=[[.5,.5,4.1],[1.5,.5,4.1],[1.5,1.5,4.1],[.5,1.5,4.1]],
           faces=[[0,1,2,3]],source_normal=[0,0,1])
    if support:o.update(source_roof_support_id=20,source_roof_projection_limit_m=1.3)
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[o],{'1':dict(kind='window',source='sky')},1e-5)
    assert bool(rows)==expected
    assert all(r['boundary_id']=='roof' for r in rows)


def roofing_record(hole=False):
    p=box(-.2,-.2,4.2,4.2)
    if hole:p=p.difference(box(1.5,1.5,2.5,2.5))
    return record(22,p,5.8,6.,type='IFCCOVERING',predefined_type='ROOFING',storey=4,
                  points=[[-.2,-.2,5.8],[4.2,-.2,5.8],[4.2,4.2,5.8],[-.2,4.2,5.8]],faces=[[0,1,2,3]])


def test_roomless_building_recognises_explicit_physical_roofing():
    refs,context=spanning_wall_evidence(roof=False)
    roof=roofing_record();refs.append(roof)
    rooms,_,_=IFC._AnalyticalNew_layout(refs,context,SETTINGS)
    assert len(rooms)==2 and max(r['top'] for r in rooms)==pytest.approx(5.8)
    roof['predefined_type']='CEILING'
    rooms,_,_=IFC._AnalyticalNew_layout(refs,context,SETTINGS)
    assert len(rooms)==1


@pytest.mark.parametrize('kind,z,extent,expected',[
    ('IFCWINDOW',5.9,2.5,True),('IFCDOOR',5.9,2.5,False),('IFCWINDOW',8.,2.5,False),('IFCWINDOW',5.9,2.,False)])
def test_roof_hole_requires_nearby_complete_physical_glazing(kind,z,extent,expected):
    roof=roofing_record(hole=True)
    window=record(23,box(1.5,1.5,extent,2.5),z,z+.02,type=kind,
        points=[[1.5,1.5,z],[extent,1.5,z],[extent,2.5,z],[1.5,2.5,z]],faces=[[0,1,2,3]])
    filled,used=IFC._AnalyticalNew_roof_glazed_holes(roof['footprint'],[roof],[window],SETTINGS)
    assert bool(used)==expected
    assert filled.area==pytest.approx(roof['footprint'].area+int(expected))
    assert roof['footprint'].difference(filled).area<1e-8


def test_opening_broad_face_rejects_wall_jamb_normal():
    pts=[[0,0,0],[1,0,0],[1,.1,0],[0,.1,0],[0,0,2],[1,0,2],[1,.1,2],[0,.1,2]]
    opening=record(1,box(0,0,1,.1),0,2,type='IFCOPENINGELEMENT',fill_type='door',fill_source='door',host_id=10,
                   points=pts,faces=[[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    jamb=record(10,box(0,0,.01,.1),0,2,type='IFCWALL',points=[pts[j] for j in [3,0,4,7]],faces=[[0,1,2,3]])
    openings,_=IFC._AnalyticalNew_opening_evidence([opening],[jamb])
    assert abs(openings[0]['source_normal'][1])==pytest.approx(1.)
    assert openings[0]['source_normal_basis']=='opening_thickness_axis'


# Location-based redraw is a final fallback for explicit windows only.
def redraw_horizontal(bid,x0,x1,y0,y1,z,owner='room'):
    return dict(id=bid,vertices=[[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]],
                holes=[],owners=[owner])


def test_window_redraw_perpendicular_wall_preserves_area():
    # Original wall direction has disappeared from the analytical model.
    host=dict(id='turned_wall',vertices=[[1,-1.5,0],[1,1.5,0],[1,1.5,3],[1,-1.5,3]],
              holes=[],owners=['room'])
    rows,review=IFC._AnalyticalNew_aperture_candidates([host],[aperture_window()],
                    {'1':dict(kind='window',source='window')},1e-5)
    assert not review and len(rows)==1
    r=rows[0]
    assert r['projection_method']=='location_based_redraw'
    assert r['projection_alignment']==pytest.approx(0.)
    assert .98<r['area_retention']<=1.
    assert r['area']==pytest.approx(2.,abs=.02)
    assert all(v[0]==pytest.approx(1.) for v in r['vertices'])


def test_named_roof_window_redraw_on_flat_roof():
    # A steep roof window has a normal almost horizontal. Name/host evidence
    # overrides the purely normal-based role decision in the final redraw.
    opening=dict(id=1,source='sky',source_name='Dachfenster',source_normal=[1.,0.,0.],
                 points=[[1.,1.,4.],[1.,2.,4.],[1.,2.,5.],[1.,1.,5.]],faces=[[0,1,2,3]])
    hosts=[redraw_horizontal('floor',-1,4,-1,4,0),
           redraw_horizontal('roof',-1,4,-1,4,3)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening],
                 {'1':dict(kind='window',source='sky')},1e-5)
    assert not review and len(rows)==1
    r=rows[0]
    assert r['boundary_id']=='roof'
    assert r['projection_method']=='location_based_redraw'
    assert r['redraw_host_role']=='roof'
    assert r['projection_alignment']==pytest.approx(0.)
    assert r['projection_distance_m']==pytest.approx(1.5)
    assert r['area']==pytest.approx(1.,abs=.01)
    assert all(v[2]==pytest.approx(3.) for v in r['vertices'])


def test_roof_redraw_splits_across_stepped_roof_without_area_duplication():
    opening=dict(id=1,source='sky',source_host_type='IFCROOF',source_normal=[1.,0.,0.],
                 points=[[1.,.5,4.],[1.,2.5,4.],[1.,2.5,5.],[1.,.5,5.]],faces=[[0,1,2,3]])
    hosts=[redraw_horizontal('floor',0,3,0,3,0),
           redraw_horizontal('roof1',0,3,0,1.5,3),
           redraw_horizontal('roof2',0,3,1.5,3,3.2)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening],
                 {'1':dict(kind='window',source='sky')},1e-5)
    assert not review
    assert {r['boundary_id'] for r in rows}=={'roof1','roof2'}
    assert {r['source_element_id'] for r in rows}=={'sky'}
    assert .98<sum(r['area_retention'] for r in rows)<=1.000001
    assert sum(r['area'] for r in rows)==pytest.approx(2.,abs=.03)


@pytest.mark.parametrize('name,kind,z,expect',[
    ('Dachfenster','window',8.,False),
    ('Dachfenster','door',4.5,False),
    ('Blende Raffstore','window',4.5,False)])
def test_location_redraw_rejects_remote_nonwindow_and_shading(name,kind,z,expect):
    opening=dict(id=1,source='x',source_name=name,source_normal=[1.,0.,0.],
                 points=[[1.,1.,z-.5],[1.,2.,z-.5],[1.,2.,z+.5],[1.,1.,z+.5]],faces=[[0,1,2,3]])
    hosts=[redraw_horizontal('floor',0,3,0,3,0),
           redraw_horizontal('roof',0,3,0,3,3)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening],
                      {'1':dict(kind=kind,source='x')},1e-5)
    assert bool(rows)==expect
    assert bool(review)!=expect


def test_location_redraw_does_not_move_duplicate_to_other_wall():
    opening=aperture_window(1,'a')
    duplicate=aperture_window(2,'b')
    hosts=[aperture_wall('near',0,2,.05),aperture_wall('far',0,2,.8)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening,duplicate],
                     {'1':dict(kind='window',source='a'),'2':dict(kind='window',source='b')},1e-5)
    assert {r['source_element_id'] for r in rows}=={'a'}
    assert {r['source'] for r in review}=={'b'}


def test_location_redraw_existing_success_is_unchanged():
    hosts=[aperture_wall('host',0,2,.05)]
    o=aperture_window()
    fills={'1':dict(kind='window',source='window')}
    old,old_review=IFC._AnalyticalNew_aperture_candidates_strict(hosts,[o],fills,1e-5)
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[o],fills,1e-5)
    assert rows==old and not review and not old_review


def test_filled_window_metadata_survives_omitted_filling_mesh():
    opening=record(1,box(0,0,1,.1),1,2,type='IFCOPENINGELEMENT',fill_type='window',fill_source=2,
                   host_id=10,points=[[0,0,1],[1,0,1],[1,0,2],[0,0,2]],faces=[[0,1,2,3]])
    entities={1:IFCFastEntity(1,'IFCOPENINGELEMENT',['opening',None,'Opening']),
              2:IFCFastEntity(2,'IFCWINDOW',['window',None,'RF-103-W01','Rooflight','Velux',None,None,'tag',1.,1.])}
    resolved,_=IFC._Simplified_resolve_openings([opening],entities,{}, {})
    assert len(resolved)==1
    assert 'Rooflight' in resolved[0]['source_filling_name']
    openings,fills=IFC._AnalyticalNew_opening_evidence(resolved,[opening])
    assert 'Rooflight' in openings[0]['source_filling_name']
    assert fills['1']['source']==2


def test_evidenced_roof_window_redraw_above_simplified_double_height_ceiling():
    opening=dict(id=1,source='sky',source_name='Rooflight',source_roof_support_id=21,
                 source_normal=[0.,0.,1.],
                 points=[[1.,1.,8.],[2.,1.,8.],[2.,2.,8.],[1.,2.,8.]],faces=[[0,1,2,3]])
    hosts=[redraw_horizontal('floor',0,3,0,3,0,'a'),
           redraw_horizontal('low_roof',0,3,0,3,2,'a'),
           redraw_horizontal('upper_floor',0,3,0,3,2.5,'b'),
           redraw_horizontal('upper_roof',0,3,0,3,3,'b')]
    # Make the upper room tall enough to be a real upper boundary.
    hosts[2]=redraw_horizontal('upper_floor',0,3,0,3,2.,'b')
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening],
                     {'1':dict(kind='window',source='sky')},1e-5)
    assert not review and len(rows)==1
    r=rows[0]
    assert r['boundary_id']=='upper_roof'
    assert r['redraw_extended_roof'] is True
    assert r['projection_distance_m']==pytest.approx(5.)
    assert r['redraw_in_plane_shift_m']==pytest.approx(0.)
    assert .98<r['area_retention']<=1.


def test_extended_roof_redraw_requires_actual_plan_overlap():
    opening=dict(id=1,source='sky',source_name='Rooflight',source_roof_support_id=21,
                 source_normal=[0.,0.,1.],
                 points=[[1.,1.,8.],[2.,1.,8.],[2.,2.,8.],[1.,2.,8.]],faces=[[0,1,2,3]])
    hosts=[redraw_horizontal('floor',2.1,4,0,3,0),
           redraw_horizontal('roof',2.1,4,0,3,3)]
    rows,review=IFC._AnalyticalNew_aperture_candidates(hosts,[opening],
                     {'1':dict(kind='window',source='sky')},1e-5)
    assert not rows and review
    assert review[0]['redraw_reason']=='no_local_compatible_host'
