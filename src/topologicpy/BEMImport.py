# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common polygonal building energy model import. Geometry through TopologicPy only."""
from __future__ import annotations
import json
import math
from pathlib import Path
from collections import defaultdict, deque
import warnings
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union


def _scale(units):
    key = str(units).lower().replace(' ', '')
    scales = {'meters':1,'metres':1,'meter':1,'metre':1,'m':1,
              'millimeters':.001,'millimetres':.001,'mm':.001,
              'centimeters':.01,'centimetres':.01,'cm':.01,
              'kilometers':1000,'feet':.3048,'foot':.3048,'ft':.3048,
              'inches':.0254,'inch':.0254,'in':.0254,'yards':.9144,'yard':.9144,
              'miles':1609.344}
    if key not in scales: raise ValueError('Unsupported length unit: '+str(units))
    return scales[key]


def _meta(record, fmt, **extra):
    d = dict(record.get('user_data') or {})
    ident = record.get('identifier')
    if ident is not None: d['source_id'] = str(ident)
    name = d.get('tpy_name') or record.get('display_name') or ident
    if name is not None: d['TOPOLOGIC_name'] = str(name)
    d.update({k:v for k,v in extra.items() if v is not None})
    d['source_format'] = fmt
    return d


def _face(vertices, holes=(), openings=(), metadata=None):
    return dict(vertices=vertices, holes=list(holes or []), openings=list(openings or []), dictionary=metadata or {})


def _opening(vertices, metadata, holes=()):
    return _face(vertices, holes, metadata=metadata)


def _model(rooms, shades, orphans, metadata, fmt):
    return dict(rooms=rooms, shades=shades, orphans=orphans, dictionary=metadata, format=fmt, diagnostics=[])


def _hbjson(text):
    m = json.loads(text)
    if m.get('type') != 'Model': raise ValueError('HBJSON must contain a Model')
    s = _scale(m.get('units','Meters'))
    shades, orphans = [], []
    def face(obj, kind=None):
        g=obj['geometry']; bc=obj.get('boundary_condition') or {}
        d=_meta(obj,'HBJSON',kind=kind,surface_type=obj.get('face_type'),boundary_condition=bc.get('type'),boundary_condition_objects=bc.get('boundary_condition_objects'),is_glass=obj.get('is_glass'),is_operable=obj.get('is_operable'))
        if obj.get('properties'): d['source_properties']=obj['properties']
        if obj.get('face_type')=='AirBoundary': d['physical_or_virtual']='virtual'
        r=_face((np.asarray(g['boundary'],float)*s).tolist(),[(np.asarray(h,float)*s).tolist() for h in g.get('holes') or []],metadata=d)
        for key,k in [('apertures','window'),('doors','door')]:
            r['openings'].extend(face(o,k) for o in obj.get(key) or [])
        for key in ('indoor_shades','outdoor_shades','shades'):
            shades.extend(face(o,'shade') for o in obj.get(key) or [])
        return r
    rooms=[]
    for r in m.get('rooms') or []:
        d=_meta(r,'HBJSON',storey=r.get('story'))
        if r.get('properties'): d['source_properties']=r['properties']
        rooms.append(dict(dictionary=d,faces=[face(f) for f in r.get('faces') or []]))
        for key in ('indoor_shades','outdoor_shades'): shades.extend(face(o,'shade') for o in r.get(key) or [])
    for key,kind in [('orphaned_faces',None),('orphaned_apertures','window'),('orphaned_doors','door')]: orphans.extend(face(o,kind) for o in m.get(key) or [])
    for key in ('orphaned_shades','shades'): shades.extend(face(o,'shade') for o in m.get(key) or [])
    for o in (m.get('context_geometry') or {}).get('shades',[]): shades.append(face(o,'shade'))
    result=_model(rooms,shades,orphans,_meta(m,'HBJSON'),'HBJSON')
    if m.get('orphaned_shade_meshes'): result['diagnostics'].append('HBJSON shade meshes are not supported by the polygonal importer.')
    return result


def _gbxml(text, mapping=None):
    from xml.etree import ElementTree as ET
    root=ET.fromstring(text)
    if root.tag.split('}')[-1]!='gbXML': raise ValueError('Expected gbXML root')
    for e in root.iter(): e.tag=e.tag.split('}')[-1]
    s=_scale(root.get('lengthUnit','Meters')); mapping=mapping or {}
    def md(e, table):
        ident=e.get('id'); d=dict(mapping.get(table,{}).get(ident,{}) or {})
        d.update(e.attrib); d['source_format']='gbXML'; d['source_id']=ident
        d['TOPOLOGIC_name']=d.get('tpy_name') or e.findtext('Name') or ident
        ids=[v.text for v in e.findall('CADObjectId') if v.text]
        if ids:
            d['cad_object_ids']=ids
            # A CADObjectId need not be a TopologicPy identity.
            tpy=[v for v in ids if v.startswith('tpy_')]
            if len(tpy)==1: d.setdefault('tpy_id',tpy[0])
            elif tpy: d['tpy_ids']=tpy
        return {k:v for k,v in d.items() if v is not None}
    def loop(e,scale=s): return [[float(c.text)*scale for c in p.findall('Coordinate')] for p in e.findall('CartesianPoint')]
    def panel(e, table):
        d=md(e,table); loops=e.findall('PlanarGeometry/PolyLoop')
        if not loops: raise ValueError('Missing PlanarGeometry for '+str(e.get('id')))
        return _face(loop(loops[0]),[loop(l) for l in loops[1:]],metadata=d)
    rooms={}; shades=[]; orphans=[]; diagnostics=[]
    for b in root.findall('.//Building'):
        for r in b.findall('Space'):
            ident=r.get('id')
            if not ident or ident in rooms: raise ValueError('Missing or duplicate gbXML Space id')
            d=md(r,'spaces'); d.update(building_id=b.get('id'),storey=r.get('buildingStoreyIdRef'),thermal_zone=r.get('zoneIdRef'))
            rooms[ident]=dict(dictionary=d,faces=[])
    for e in root.findall('.//Surface'):
        try:
            f=panel(e,'surfaces'); d=f['dictionary']; d['surface_type']=e.get('surfaceType','')
            if d['surface_type'].lower()=='air': d['physical_or_virtual']='virtual'
            for o in e.findall('Opening'):
                a=panel(o,'openings'); ot=o.get('openingType','').lower(); a['dictionary']['kind']='door' if 'door' in ot else 'hole' if 'air' in ot else 'window' if any(x in ot for x in ('window','skylight')) else 'opening'; f['openings'].append(a)
            adjacent=[a.get('spaceIdRef') for a in e.findall('AdjacentSpaceId')]
            d['adjacent_space_ids']=adjacent
            if len(adjacent)>2: diagnostics.append('More than two spaces on surface '+str(e.get('id')))
            if not adjacent:
                if 'shade' in d['surface_type'].lower(): shades.append(f)
                else: orphans.append(f)
            for idx,rid in enumerate(adjacent):
                if rid not in rooms: diagnostics.append('Unknown adjacent space '+str(rid)); continue
                import copy
                side=copy.deepcopy(f)
                src=[v for v in side['dictionary'].get('sources',[]) if v.get('parent_id')==rid]
                if len(src)==1:
                    side['dictionary'].update({k:v for k,v in src[0].items() if k.startswith('tpy_') and v is not None})
                if idx: side['vertices'].reverse(); [h.reverse() for h in side['holes']]
                rooms[rid]['faces'].append(side)
        except (ValueError,KeyError,TypeError) as exc: diagnostics.append('gbXML surface '+str(e.get('id'))+': '+str(exc))
    # Retain both space-local geometry representations for validated fallback.
    # ShellGeometry may declare a length unit different from the root.
    for e in root.findall('.//Building/Space'):
        r=rooms[e.get('id')]; alternatives={}
        for shell in e.findall('ShellGeometry'):
            try:
                scale=_scale(shell.get('unit') or root.get('lengthUnit','Meters'))
                for mode,panels in [('ClosedShell',shell.findall('ClosedShell/PolyLoop')),
                                    ('AnalyticalShell',shell.findall('AnalyticalShell/ShellSurface'))]:
                    for j,p in enumerate(panels):
                        loops=[p] if mode=='ClosedShell' else p.findall('PolyLoop')
                        if not loops: continue
                        ident=p.get('id') or f'{e.get("id")}:{mode}:{len(alternatives.get(mode,[]))+1}'
                        d=md(p,'surfaces'); d.update(source_id=ident,gbxml_geometry_source=mode)
                        if p.get('surfaceType'): d['surface_type']=p.get('surfaceType')
                        if str(d.get('surface_type','')).lower()=='air': d['physical_or_virtual']='virtual'
                        f=_face(loop(loops[0],scale),[loop(l,scale) for l in loops[1:]],metadata=d)
                        for k,a in enumerate(p.findall('ShellOpening')):
                            al=a.findall('PolyLoop')
                            if not al: continue
                            ad=md(a,'openings'); ot=str(a.get('openingType','')).lower()
                            ad.update(source_id=a.get('id') or f'{ident}:opening:{k+1}',gbxml_geometry_source=mode,
                                      kind='door' if 'door' in ot else 'hole' if 'air' in ot else 'window' if any(x in ot for x in ('window','skylight')) else 'opening')
                            f['openings'].append(_opening(loop(al[0],scale),ad,[loop(l,scale) for l in al[1:]]))
                        alternatives.setdefault(mode,[]).append(f)
            except (ValueError,TypeError,KeyError) as exc:
                diagnostics.append(f'{e.get("id")}: invalid ShellGeometry: {exc}')
        if alternatives: r['gbxml_alternatives']=alternatives
    buildings=root.findall('.//Building'); d=md(buildings[0],'buildings') if len(buildings)==1 else {'source_format':'gbXML'}
    result=_model(list(rooms.values()),shades,orphans,d,'gbXML'); result['diagnostics']=diagnostics; return result


def _gem(text,mapping=None):
    from topologicpy.EnergyModel import EnergyModel
    raw=EnergyModel._GEMRead(text); mapping=mapping or {}; maps=mapping.get('rooms') or []
    if maps and (len(maps)!=len(raw) or any(a.get('gem_name')!=r['name'] for a,r in zip(maps,raw))): raise ValueError('GEM mapping does not match the room records')
    rooms=[]; shades=[]
    def md(m, ident=None):
        d=dict(m.get('dictionary') or {}); d.update({k:v for k,v in m.items() if k.startswith('tpy_') and v is not None}); d['source_format']='GEM'
        if ident is not None: d['source_id']=ident
        return d
    for i,r in enumerate(raw):
        rm=maps[i] if maps else {}; d=md(rm,rm.get('id',r['name'])); d['TOPOLOGIC_name']=rm.get('name') or r['name']; d['gem_name']=r['name']; faces=[]
        fm=rm.get('faces') or []
        if fm and len(fm)!=len(r['faces']): raise ValueError('GEM mapping panel count mismatch in '+r['name'])
        for j,f in enumerate(r['faces']):
            mp=fm[j] if fm else {}; om=mp.get('openings') or []
            if om and len(om)!=len(f['openings']): raise ValueError('GEM mapping opening count mismatch in '+r['name'])
            fd=md(mp,mp.get('id',f'{r["name"]}:{j+1}')); opens=[]
            for k,a in enumerate(f['openings']):
                am=om[k] if om else {}; ad=md(am,am.get('id',f'{fd["source_id"]}:{k+1}')); ad['kind']={0:'window',1:'door',2:'hole'}[a['type']]; ad['gem_opening_type']=a['type']; opens.append(_opening(a['vertices'],ad))
            faces.append(_face(f['vertices'],openings=opens,metadata=fd))
        if r['kind']=='shade': shades.extend(faces)
        else: rooms.append(dict(dictionary=d,faces=faces))
    return _model(rooms,shades,[],md(mapping),'GEM')


def _osm(model):
    from topologicpy.EnergyModel import EnergyModel
    opt=EnergyModel._OptionalGet
    def name(o): return EnergyModel._ObjectName(o,str(o.handle()))
    def md(o, **extra):
        d={'source_format':'OSM','source_id':str(o.handle()),'TOPOLOGIC_name':name(o)}
        p=o.additionalProperties()
        for key in p.featureNames():
            for kind in ('String','Double','Integer','Boolean'):
                fn=getattr(p,'getFeatureAs'+kind,None)
                if fn:
                    try: value=opt(fn(key))
                    except Exception: continue
                    if value is not None:
                        if key=='tpy_ids' and isinstance(value,str):
                            try: value=json.loads(value)
                            except ValueError: pass
                        d[key]=value; break
        d.update({k:v for k,v in extra.items() if v is not None}); d['TOPOLOGIC_name']=d.get('tpy_name') or d['TOPOLOGIC_name']; return d
    def ref(o,method):
        v=opt(getattr(o,method)()); return str(v.handle()) if v is not None else None
    def pts(o,t):
        return [[p.x(),p.y(),p.z()] for p in (t*v if t is not None else v for v in o.vertices())]
    rooms=[]; shades=[]
    for r in model.getSpaces():
        t=r.transformation(); faces=[]
        for f in r.surfaces():
            adjacent=opt(f.adjacentSurface()); adjacent_space=ref(adjacent,'space') if adjacent is not None else None
            d=md(f,surface_type=f.surfaceType(),boundary_condition=f.outsideBoundaryCondition(),adjacent_surface_id=ref(f,'adjacentSurface'),adjacent_space_id=adjacent_space,construction_id=ref(f,'construction'),sun_exposure=f.sunExposure(),wind_exposure=f.windExposure(),view_factor_to_ground=opt(f.viewFactorToGround()) if hasattr(f,'viewFactorToGround') else None); aa=[]
            for a in f.subSurfaces():
                kind=a.subSurfaceType(); ad=md(a,subsurface_type=kind,construction_id=ref(a,'construction')); ad.setdefault('kind','door' if 'door' in kind.lower() else 'window'); aa.append(_opening(pts(a,t),ad))
            faces.append(_face(pts(f,t),openings=aa,metadata=d))
        rooms.append(dict(dictionary=md(r,thermal_zone=ref(r,'thermalZone'),storey=ref(r,'buildingStory')),faces=faces))
    for f in model.getShadingSurfaces():
        group=opt(f.shadingSurfaceGroup()); t=None
        if group is not None:
            t=group.transformation() if hasattr(group,'transformation') else None
            space=opt(group.space())
            if t is None and space is not None: t=space.transformation()
        shades.append(_face(pts(f,t),metadata=md(f,surface_role='exterior_shading')))
    return _model(rooms,shades,[],md(model.getBuilding()),'OSM')


def _frame(points):
    p=np.asarray(points,float); o=p[0]; q=p-o
    n=np.sum(np.cross(q,np.roll(q,-1,axis=0)),axis=0); ln=np.linalg.norm(n)
    if ln<1e-14: raise ValueError('Degenerate polygon')
    n/=ln; a=np.eye(3)[np.argmin(abs(n))]; u=np.cross(a,n); u/=np.linalg.norm(u); v=np.cross(n,u)
    return o,u,v,n


def _ring(points,tol):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all(): raise ValueError('Invalid 3D coordinates')
    out=[]
    for a in p:
        if not out or np.linalg.norm(a-out[-1])>tol*1e-3: out.append(a)
    if len(out)>1 and np.linalg.norm(out[0]-out[-1])<=tol*1e-3: out.pop()
    if len(out)<3: raise ValueError('Fewer than three distinct vertices')
    return np.asarray(out)


def _poly(face,frame,tol):
    o,u,v,n=frame
    def xy(r):
        p=np.asarray(r,float)-o
        if np.max(abs(p@n))>tol: raise ValueError('Non-coplanar polygon')
        return np.column_stack((p@u,p@v))
    p=Polygon(xy(face['vertices']),[xy(h) for h in face['holes']])
    if not p.is_valid or p.area<=1e-13: raise ValueError('Invalid or degenerate polygon')
    return p


def _prepare_face(f,tol):
    f['vertices']=_ring(f['vertices'],tol)
    f['holes']=[_ring(h,tol) for h in f['holes']]
    frame=_frame(f['vertices'])
    for i,h in enumerate(f['holes']):
        if _frame(h)[3]@frame[3]>0: f['holes'][i]=h[::-1]
    _poly(f,frame,tol)
    # Openings are prepared independently during host matching; a bad
    # hosted opening must not invalidate an otherwise closed room.
    for a in f['openings']:
        try: _prepare_face(a,tol)
        except ValueError: pass


def _edge_table(faces,tol,extra=()):
    rings=[r for f in faces for r in [f['vertices']]+f['holes']]+list(extra)
    if not rings: raise ValueError('No room surfaces')
    points=np.unique(np.round(np.vstack(rings),12),axis=0); tree=cKDTree(points); reps={}
    for i,p in enumerate(points):
        if i not in reps:
            for j in tree.query_ball_point(p,tol): reps.setdefault(j,i)
    def key(p): return reps[int(tree.query(p)[1])]
    def edges(r):
        result=[]
        for a,b in zip(r,np.roll(r,-1,axis=0)):
            d=b-a; l=float(d@d)
            if l<1e-24: continue
            t=(points-a)@d/l; mask=(t>1e-10)&(t<1-1e-10)&(np.linalg.norm(points-a-t[:,None]*d,axis=1)<=tol)
            chain=[key(p) for p in np.vstack((a,points[mask][np.argsort(t[mask])],b))]
            result.extend((min(x,y),max(x,y),1 if x<y else -1) for x,y in zip(chain,chain[1:]) if x!=y)
        return result
    table=defaultdict(list)
    for i,f in enumerate(faces):
        for r in [f['vertices']]+f['holes']:
            for a,b,s in edges(r): table[a,b].append((i,s))
    return points,table,edges


def _repair_holes(faces,fmt,tol,diagnostics,label):
    # Only infer a structural loop if every segment already occurs exactly once
    # on other room faces and the loop is strictly inside a unique parent.
    candidates=[a['vertices'] for f in faces for a in f['openings']] if fmt=='GEM' else []
    points,table,edges=_edge_table(faces,tol,candidates)
    if fmt=='GEM':
        for i,f in enumerate(faces):
            frame=_frame(f['vertices']); parent=_poly(f,frame,tol); kept=[]
            for a in f['openings']:
                try:
                    h=a['vertices']; sub=_poly(a,frame,tol); ee=edges(h)
                    if ee and len({(x,y) for x,y,_ in ee})==len(ee) and parent.contains(sub) and parent.boundary.distance(sub)>tol and all(len(table.get((x,y),[]))==1 and table[x,y][0][0]!=i for x,y,_ in ee):
                        if _frame(h)[3]@frame[3]>0: h=h[::-1]
                        f['holes'].append(h)
                        f['dictionary'].setdefault('structural_hole_records',[]).append(a['dictionary'])
                        for x,y,s in edges(h): table[x,y].append((i,s))
                        continue
                except ValueError: pass
                kept.append(a)
            f['openings']=kept
    elif fmt=='gbXML':
        adj=defaultdict(list)
        for (a,b),inc in table.items():
            if len(inc)==1: adj[a].append(b); adj[b].append(a)
        seen=set()
        for start in adj:
            if start in seen: continue
            stack=[start]; component=set()
            while stack:
                a=stack.pop()
                if a in component: continue
                component.add(a); stack.extend(adj[a])
            seen.update(component)
            if len(component)<3 or any(len(adj[a])!=2 for a in component): continue
            cycle=[start]; prev=None; cur=start
            while True:
                nxt=next(a for a in adj[cur] if a!=prev)
                if nxt==start: break
                if nxt in cycle: break
                cycle.append(nxt); prev,cur=cur,nxt
            if len(cycle)!=len(component): continue
            h=points[cycle]; hosts=[]
            for i,f in enumerate(faces):
                try:
                    frame=_frame(f['vertices']); parent=_poly(f,frame,tol); sub=_poly(_face(h),frame,tol)
                    if parent.contains(sub) and parent.boundary.distance(sub)>tol: hosts.append(i)
                except ValueError: continue
            if len(hosts)==1:
                f=faces[hosts[0]]
                if _frame(h)[3]@_frame(f['vertices'])[3]>0: h=h[::-1]
                f['holes'].append(h); diagnostics.append(f'{label}: inferred structural inner loop from unmatched gbXML shell edges.')


def _orient_room(room,fmt,tol,diagnostics):
    faces=room['faces']; label=room['dictionary'].get('source_id','room')
    for f in faces: _prepare_face(f,tol)
    _repair_holes(faces,fmt,tol,diagnostics,label)
    points,table,_=_edge_table(faces,tol)
    bad=[e for e,v in table.items() if len(v)!=2 or v[0][0]==v[1][0]]
    if bad: raise ValueError(f'{len(bad)} unmatched or non-manifold edge segments')
    adj=defaultdict(list)
    for (a,b),((i,s),(j,t)) in table.items(): adj[i].append((j,-s*t)); adj[j].append((i,-s*t))
    flips={0:1}; q=deque([0])
    while q:
        i=q.popleft()
        for j,k in adj[i]:
            value=flips[i]*k
            if j in flips and flips[j]!=value: raise ValueError('Inconsistent shell winding')
            if j not in flips: flips[j]=value; q.append(j)
    if len(flips)!=len(faces): raise ValueError('Disconnected room boundary shells are unsupported')
    def flip(f): f['vertices']=f['vertices'][::-1]; f['holes']=[h[::-1] for h in f['holes']]
    for i,k in flips.items():
        if k<0: flip(faces[i])
    o=points.mean(axis=0)
    def vol(r):
        p=r-o; return sum(float(p[0]@np.cross(p[j],p[j+1])) for j in range(1,len(p)-1))/6
    volume=sum(vol(r) for f in faces for r in [f['vertices']]+f['holes'])
    if abs(volume)<=1e-10: raise ValueError('Zero shell volume')
    if volume<0:
        for f in faces: flip(f)
    return abs(volume)


def _restore_osm_room(room,tol):
    """Reverse documented exporter subdivisions, never arbitrary coplanar seams.

    Returns the original room on any ambiguity or changed shell volume.
    The individual OSM surface identifiers and metadata remain available.
    """
    import copy
    from shapely.geometry.polygon import orient
    groups=defaultdict(list)
    for i,f in enumerate(room['faces']):
        d=f['dictionary']; ident=d.get('tpy_id') or d.get('bim2bem_boundary_id')
        if not isinstance(ident,str) or not ident.strip(): continue
        # Do not merge across distinct semantic or thermal interfaces.
        key=(ident,)+tuple(json.dumps(d.get(k),sort_keys=True) for k in (
            'tpy_parent_id','bim2bem_boundary_id','surface_type','boundary_condition',
            'construction_id','adjacent_space_id','physical_or_virtual','surface_role',
            'kind','sun_exposure','wind_exposure','view_factor_to_ground'))
        groups[key].append(i)
    replacements={}; removed=set()
    for indices in groups.values():
        if len(indices)<2: continue
        fs=[room['faces'][i] for i in indices]
        try:
            # Require the pieces to be coplanar to numerical precision, not
            # merely inside a potentially much larger modelling tolerance.
            first=np.asarray(fs[0]['vertices'],float); frame=_frame(first)
            o,u,v,n=frame; eps=min(tol,1e-8)
            rings=[np.asarray(r,float) for f in fs for r in [f['vertices']]+f['holes']]
            pts=np.vstack(rings)
            if np.max(abs((pts-o)@n))>eps: continue
            if any(_frame(f['vertices'])[3]@n<1-1e-9 for f in fs): continue
            # Drop the dominant coordinate to avoid projection roundoff on
            # shared edges. Reuse original XYZ points on the union boundary.
            axes=[i for i in range(3) if i!=int(np.argmax(abs(n)))]; xy=pts[:,axes]
            polys=[Polygon(np.asarray(f['vertices'])[:,axes], [np.asarray(h)[:,axes] for h in f['holes']]) for f in fs]
            if any(not p.is_valid or p.area<=1e-13 for p in polys): continue
            union=unary_union(polys)
            if union.geom_type!='Polygon' or not union.is_valid: continue
            area=sum(p.area for p in polys); budget=max(1e-12,area*1e-10)
            if abs(area-union.area)>budget: continue
            tree=cKDTree(xy)
            def ring(coords):
                q=np.asarray(list(coords)[:-1]); dist,idx=tree.query(q)
                if max(dist)>eps: raise ValueError('Union introduces new vertices')
                return pts[idx].tolist()
            union=orient(union,sign=1.0)
            outer=ring(union.exterior.coords); holes=[ring(h.coords) for h in union.interiors]
            if _frame(outer)[3]@n<0: outer.reverse(); [h.reverse() for h in holes]
            ds=[f['dictionary'] for f in fs]
            md={k:value for k,value in ds[0].items() if all(k in d and d[k]==value for d in ds[1:])}
            md['source_id']=md.get('tpy_id') or md.get('bim2bem_boundary_id')
            md['TOPOLOGIC_name']=md.get('tpy_name') or md.get('TOPOLOGIC_name') or md['source_id']
            md['osm_surface_ids']=[d.get('source_id') for d in ds]
            md['osm_source_records']=ds
            merged=_face(outer,holes,[a for f in fs for a in f['openings']],md)
            _prepare_face(merged,tol)
            # Confirm reconstructed polygon coverage in the original plane.
            ps=[_poly(f,frame,eps) for f in fs]; candidate=_poly(merged,frame,eps)
            union3=unary_union(ps)
            if candidate.symmetric_difference(union3).area>max(1e-10,union3.area*1e-10): continue
            if any(_poly(a,frame,tol).difference(candidate).area>max(1e-12,tol*tol) for a in merged['openings']): continue
            replacements[indices[0]]=merged; removed.update(indices[1:])
        except (ValueError,TypeError,ArithmeticError): continue
        except Exception: continue  # GEOS failure: retain the original panels.
    if not removed: return room
    candidate=dict(room,faces=[replacements.get(i,f) for i,f in enumerate(room['faces']) if i not in removed])
    try:
        original=copy.deepcopy(room); restored=copy.deepcopy(candidate)
        before=_orient_room(original,'OSM',tol,[]); after=_orient_room(restored,'OSM',tol,[])
        if abs(before-after)>max(1e-8,before*1e-10): return room
    except Exception: return room
    return candidate


def _restore_void_room(room,fmt,tol,diagnostics):
    """Reverse TopologicPy's export-only void surface partitions.

    Explicit void records are converted back to hosted apertures, including
    opaque thermal approximations. Ordinary third-party Air surfaces are
    deliberately not interpreted as openings without source provenance.
    """
    import copy,re
    def isvoid(f):
        d=f['dictionary']
        if str(d.get('topologicpy_opening_kind','')).lower()=='void': return True
        if fmt!='gbXML': return False
        # TopologicPy analytical IDs on a Surface (rather than an Opening)
        # identify both the paired Air and opaque-approximation void records.
        ids=[d.get('tpy_id')]+list(d.get('cad_object_ids') or [])
        return any(isinstance(i,str) and re.fullmatch(r'tpy_[0-9a-fA-F]+-ap-\d+',i) for i in ids)
    original=room['faces']; indices=[i for i,f in enumerate(original) if isvoid(f)]
    if not indices: return room,room
    work=copy.deepcopy(room); faces=work['faces']; label=room['dictionary'].get('source_id','room')
    voids=set(indices); parent={}; groups=defaultdict(list)
    # Full-face aperture fallback preserves the source geometry and semantics
    # even if the original host partition cannot be safely recombined.
    def opening(f):
        d=dict(f['dictionary']); d['kind']='void'; d['topologicpy_opening_kind']='void'
        return _opening(copy.deepcopy(f['vertices']),d,copy.deepcopy(f['holes']))
    def host_metadata(f,pid):
        d=dict(f['dictionary']); src=copy.deepcopy(d)
        for k in ('kind','topologicpy_opening_kind','topologicpy_void_treatment','opening_id','bim2bem_opening_id','tpy_id','tpy_ids','tpy_parent_id','cad_object_ids','source_id','TOPOLOGIC_name'):
            d.pop(k,None)
        if pid: d.update(tpy_id=pid,source_id=pid)
        d['void_surface_source_record']=src
        return d
    def infer_parent(i):
        f=faces[i]; d=f['dictionary']; pid=d.get('tpy_parent_id')
        if pid: return pid
        # Standalone gbXML has no explicit parent pointer. Use a unique
        # source face ID on coplanar neighbours sharing an actual edge.
        if fmt!='gbXML': return None
        frame=_frame(f['vertices']); p=_poly(f,frame,tol); hits=set()
        for j,g in enumerate(faces):
            if j in voids: continue
            gid=g['dictionary'].get('tpy_id')
            if not isinstance(gid,str) or not re.fullmatch(r'tpy_[0-9a-fA-F]+-face-\d+',gid): continue
            try:
                q=_poly(g,frame,min(tol,1e-7))
                if p.intersection(q).area>max(1e-9,p.area*1e-9): continue
                if p.boundary.intersection(q.boundary.buffer(min(tol,1e-7))).length>max(1e-6,10*min(tol,1e-7)): hits.add(gid)
            except (ValueError,TypeError): continue
        return next(iter(hits)) if len(hits)==1 else None
    for i in indices:
        try: pid=infer_parent(i)
        except Exception: pid=None
        parent[i]=pid
        if pid: groups[pid].append(i)
    fallback=copy.deepcopy(room)
    for i in indices:
        f=fallback['faces'][i]; a=opening(f)
        f['dictionary']=host_metadata(f,parent[i]); f['openings'].append(a)
    replacements={}; removed=set(); restored=set()
    for pid,vi in groups.items():
        oi=[j for j,f in enumerate(faces) if j not in voids and f['dictionary'].get('tpy_id')==pid]
        if not oi: continue
        ids=sorted(oi+vi); fs=copy.deepcopy([faces[j] for j in ids]); eps=min(tol,1e-8)
        try:
            frame=_frame(fs[0]['vertices']); n=frame[3]
            for f in fs:
                _prepare_face(f,eps)
                _poly(f,frame,eps)
                if _frame(f['vertices'])[3]@n<0:
                    f['vertices']=f['vertices'][::-1]; f['holes']=[h[::-1] for h in f['holes']]
            # Recover outer and inner loops from the noded boundary edges.
            # This avoids GEOS roundoff gaps at T-junctions between patches.
            points,table,_=_edge_table(fs,eps); outgoing={}; incoming={}
            for (a,b),inc in table.items():
                if len(inc)==2 and inc[0][1]+inc[1][1]==0: continue
                if len(inc)!=1: raise ValueError('Overlapping or non-manifold partition edges')
                if inc[0][1]<0: a,b=b,a
                if a in outgoing or b in incoming: raise ValueError('Ambiguous partition boundary')
                outgoing[a]=b; incoming[b]=a
            if not outgoing or set(outgoing)!=set(incoming): raise ValueError('Open partition boundary')
            loops=[]
            while outgoing:
                start=next(iter(outgoing)); ring=[start]; cur=outgoing.pop(start)
                while cur!=start:
                    if cur not in outgoing: raise ValueError('Open partition loop')
                    ring.append(cur); cur=outgoing.pop(cur)
                if len(ring)<3: raise ValueError('Degenerate partition loop')
                loops.append(points[ring])
            outer=[r for r in loops if _frame(r)[3]@n>0]; holes=[r for r in loops if _frame(r)[3]@n<0]
            if len(outer)!=1: raise ValueError('Disconnected partition')
            ds=[faces[j]['dictionary'] for j in oi]; md={k:v for k,v in ds[0].items() if all(k in d and d[k]==v for d in ds[1:])}
            md.update(tpy_id=pid,source_id=pid,restored_void_surface_records=[faces[j]['dictionary'] for j in vi],restored_host_surface_records=ds)
            aa=[a for j in ids for a in faces[j]['openings']]+[opening(faces[j]) for j in vi]
            merged=_face(outer[0],holes,aa,md); _prepare_face(merged,eps)
            p=_poly(merged,frame,eps); ps=[_poly(f,frame,eps) for f in fs]; area=sum(q.area for q in ps)
            budget=max(1e-8,area*1e-9,eps*p.length*2)
            if abs(p.area-area)>budget or any(q.difference(p).area>budget for q in ps) or p.difference(unary_union(ps)).area>budget:
                raise ValueError('Partition union changed surface coverage')
            if any(_poly(a,frame,tol).difference(p).area>max(budget,tol*tol) for a in aa): raise ValueError('Opening outside restored host')
            replacements[ids[0]]=merged; removed.update(ids[1:]); restored.update(vi)
        except Exception as exc:
            diagnostics.append(f'{label}: could not reunify void host {pid}: {exc}; retaining its panels with embedded voids.')
    for i in indices:
        if i not in restored:
            replacements[i]=fallback['faces'][i]
            if not parent[i]: diagnostics.append(f'{label}: no unique source host for void {faces[i]["dictionary"].get("source_id")}; retained as full-face aperture.')
    candidate=dict(work,faces=[replacements.get(i,f) for i,f in enumerate(faces) if i not in removed])
    if restored:
        try:
            before=_orient_room(copy.deepcopy(room),fmt,tol,[]); after=_orient_room(copy.deepcopy(candidate),fmt,tol,[])
            if abs(before-after)>max(1e-8,before*1e-10): raise ValueError('Room volume changed')
        except Exception as exc:
            diagnostics.append(f'{label}: void reconstruction failed shell validation: {exc}; retaining original panels with embedded voids.')
            return fallback,fallback
    return candidate,fallback


def _gbxml_repair_shell(room,tol):
    """Close small, isolated boundary gaps with source-aligned planar patches.

    No source vertices move. Only simple cycles of singly incident edges are
    eligible; branched boundaries, large missing panels and ambiguous geometry
    remain residual. The repair envelope is deliberately independent of the
    sewing tolerance (20 cm maximum ribbon width, 2% of source shell area).
    """
    import copy
    from functools import lru_cache
    r=copy.deepcopy(room); fs=r['faces']; label=r['dictionary'].get('source_id','room')
    for f in fs: _prepare_face(f,tol)
    _repair_holes(fs,'gbXML',tol,[],label)
    pts,table,_=_edge_table(fs,tol); adj=defaultdict(list)
    for (a,b),inc in table.items():
        if len(inc)==2 and inc[0][0]!=inc[1][0]: continue
        if len(inc)!=1: raise ValueError('Non-manifold edges cannot be capped safely')
        adj[a].append(b); adj[b].append(a)
    if not adj or any(len(v)!=2 for v in adj.values()): raise ValueError('No simple open boundary cycles')
    frames=[_frame(f['vertices']) for f in fs]
    source_area=sum(_poly(f,fr,tol).area for f,fr in zip(fs,frames))
    width_limit=.2; area_limit=source_area*.02
    def aligned(normal): return any(abs(normal@fr[3])>=1-1e-9 for fr in frames)
    def narrow(poly):
        rect=np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
        return min(np.linalg.norm(np.diff(rect,axis=0),axis=1))<=width_limit
    seen=set(); patches=[]; patcharea=0.
    for start in sorted(adj):
        if start in seen: continue
        cycle=[start]; prev=None; cur=start
        while True:
            nxt=next(a for a in adj[cur] if a!=prev)
            if nxt==start: break
            if nxt in cycle: raise ValueError('Self-intersecting boundary cycle')
            cycle.append(nxt); prev,cur=cur,nxt
        seen.update(cycle); p=pts[cycle]; n=len(p)
        if n<3 or n>80: raise ValueError('Unsupported gap loop size')
        # Prefer a single planar polygon. For a folded ribbon, split along
        # source-aligned planes rather than inventing diagonal partitions.
        try:
            fr=_frame(p); poly=_poly(_face(p),fr,min(tol,1e-7))
            planar=True
        except ValueError:
            planar=False
        if planar:
            if not aligned(fr[3]) or not narrow(poly): raise ValueError('Not a narrow aligned loop')
            local=[(poly.area,p)]
        else:
            @lru_cache(None)
            def tri(i,j,k):
                q=p[[i,j,k]]; cross=np.cross(q[1]-q[0],q[2]-q[0]); a=np.linalg.norm(cross)*.5
                if a<=tol*tol: return None
                longest=max(np.linalg.norm(q[x]-q[y]) for x,y in ((0,1),(1,2),(2,0)))
                if 2*a/longest>width_limit or not aligned(cross/(2*a)): return None
                return a,q
            @lru_cache(None)
            def dp(i,j):
                if j<=i+1: return 0.,[]
                best=None
                for k in range(i+1,j):
                    tr=tri(i,k,j)
                    if tr is None: continue
                    left=dp(i,k); right=dp(k,j)
                    if left is None or right is None: continue
                    cost=tr[0]+left[0]+right[0]
                    if best is None or cost<best[0]-1e-12: best=(cost,left[1]+right[1]+[tr])
                return best
            result=dp(0,n-1)
            if result is None: raise ValueError('No source-aligned narrow gap closure')
            local=result[1]
        for a,q in local:
            patches.append(_face(q)); patcharea+=a
        if patcharea>area_limit: raise ValueError('Gap repair exceeds shell area budget')
    # Unify coplanar repair pieces without changing the source surface mesh.
    groups=[]
    for f in patches:
        fr=_frame(f['vertices']); target=None
        for group in groups:
            gfr=group[0]
            if abs(fr[3]@gfr[3])>1-1e-9 and max(abs((f['vertices']-gfr[0])@gfr[3]))<=min(tol,1e-7):
                target=group; break
        if target is None: groups.append((fr,[f]))
        else: target[1].append(f)
    final=[]
    for fr,group in groups:
        ps=[_poly(f,fr,tol) for f in group]; union=unary_union(ps)
        if sum(p.area for p in ps)-union.area>max(1e-10,tol*tol): raise ValueError('Repair patches overlap')
        # Reject overlap with existing source panels in the same plane.
        for f in fs:
            try: p=_poly(f,fr,min(tol,1e-7))
            except ValueError: continue
            if union.intersection(p).area>max(1e-10,tol*tol): raise ValueError('Repair overlaps a source panel')
        # Re-use exact source coordinates at the union boundary.
        o,u,v,n=fr; points=np.vstack([f['vertices'] for f in group]); rel=points-o
        tree=cKDTree(np.column_stack((rel@u,rel@v)))
        def ring(coords):
            dist,idx=tree.query(np.asarray(list(coords)[:-1]))
            if max(dist)>min(tol,1e-7): raise ValueError('Repair union introduces new vertices')
            return points[idx]
        polygons=[union] if union.geom_type=='Polygon' else list(getattr(union,'geoms',[]))
        if not polygons or any(p.geom_type!='Polygon' or not p.is_valid for p in polygons): raise ValueError('Invalid repair polygon union')
        for p in polygons:
            final.append(_face(ring(p.exterior.coords),[ring(h.coords) for h in p.interiors],metadata={
                'source_id':f'{label}:gap-repair:{len(final)+1}', 'source_format':'gbXML',
                'gbxml_geometry_source':'generated_gap_patch','gbxml_generated':True,
                'surface_role':'gap_repair','gbxml_repair_area_m2':float(p.area)}))
    fs.extend(final)
    _orient_room(r,'gbXML',tol,[])
    r['dictionary']['gbxml_gap_patch_count']=len(final)
    r['dictionary']['gbxml_gap_patch_area_m2']=patcharea
    return r


def _gbxml_reconcile_shell(room,campus,analytical,tol):
    """Transfer campus provenance to alternative shell geometry.

    Analytical ShellOpening records are authoritative for their own host.
    Campus openings fill gaps in that record set, not duplicate it. Only
    coplanar matches are used for analytical shells. For physical shells the
    closest parallel overlapping analytical/campus panel can be offset by
    wall thickness; displacement is explicit and limited to 0.15 m.
    """
    import copy
    physical=room['dictionary'].get('gbxml_geometry_source')=='ClosedShell'
    plane_limit=max(tol,.15) if physical else tol
    sources=campus+analytical
    def kind(d): return str(d.get('kind','opening')).lower()
    def projection(f,fr,limit):
        n=_frame(f['vertices'])[3]
        if abs(n@fr[3])<1-1e-7: raise ValueError('Not parallel')
        o,u,v,n=fr
        dist=float(np.mean((np.asarray(f['vertices'])-o)@n))
        return _poly(f,fr,limit),dist
    # Prepare source records once. Malformed panels are never matched by name.
    prepared=[]
    for src in sources:
        try:
            s=copy.deepcopy(src); _prepare_face(s,tol); prepared.append(s)
        except (ValueError,TypeError): continue
    for f in room['faces']:
        if f['dictionary'].get('gbxml_generated'): continue
        _prepare_face(f,tol); frame=_frame(f['vertices']); parent=_poly(f,frame,tol)
        matches=[]
        for s in prepared:
            try:
                p,dist=projection(s,frame,plane_limit); overlap=p.intersection(parent).area
                if overlap>max(tol*tol, min(p.area,parent.area)*1e-6): matches.append((abs(dist),overlap,s))
            except ValueError: continue
        if not matches: continue
        min_dist=min(x[0] for x in matches)
        matches=[x for x in matches if x[0]<=min_dist+tol]
        matches.sort(key=lambda x:(-x[1],str(x[2]['dictionary'].get('source_id',''))))
        records=[x[2]['dictionary'] for x in matches]
        fd=f['dictionary']; fd['gbxml_panel_sources']=records
        # Keep the alternative panel's own ID; source attributes are linked.
        for k,v in records[0].items():
            if k not in ('source_id','gbxml_geometry_source','TOPOLOGIC_name') and all(d.get(k)==v for d in records): fd.setdefault(k,v)
        existing=[]
        for a in f['openings']:
            try: existing.append((_poly(a,frame,tol),a))
            except ValueError: continue
        o,u,v,n=frame
        def xyz(coords):
            q=np.asarray(list(coords)[:-1]); return o+q[:,:1]*u+q[:,1:2]*v
        for _,_,src in matches:
            for a in src['openings']:
                try:
                    ap,dist=projection(a,frame,plane_limit); clipped=ap.intersection(parent)
                    if clipped.area<=tol*tol: continue
                    polygons=[clipped] if clipped.geom_type=='Polygon' else [p for p in getattr(clipped,'geoms',[]) if p.geom_type=='Polygon']
                    for p in polygons:
                        if p.area<=tol*tol: continue
                        # Merge provenance for duplicate or overlapping records
                        # and add only the part not already described by a shell opening.
                        comparable=[(q,b) for q,b in existing if kind(b['dictionary'])==kind(a['dictionary']) or 'opening' in (kind(b['dictionary']),kind(a['dictionary']))]
                        for q,b in comparable:
                            if q.intersection(p).area>tol*tol:
                                rec=b['dictionary'].setdefault('gbxml_opening_sources',[])
                                ad=a['dictionary']
                                if ad not in rec: rec.append(ad)
                        # Do not add overlapping geometry even if two sources disagree on type.
                        uncovered=p.difference(unary_union([q for q,b in existing])) if existing else p
                        if uncovered.area<=max(tol*tol,tol*p.length): continue
                        for piece in ([uncovered] if uncovered.geom_type=='Polygon' else getattr(uncovered,'geoms',[])):
                            if piece.geom_type!='Polygon' or piece.area<=max(tol*tol,tol*p.length): continue
                            ad=copy.deepcopy(a['dictionary']); ad['gbxml_opening_source']='projected_source_panel' if abs(dist)>tol else 'source_panel'
                            if abs(dist)>tol: ad['gbxml_opening_projection_m']=abs(dist)
                            new=_opening(xyz(piece.exterior.coords),ad,[xyz(h.coords) for h in piece.interiors])
                            f['openings'].append(new); existing.append((piece,new))
                except (ValueError,TypeError): continue
    # Audit all campus opening polygons, not just ones encountered in a
    # matching panel. Unrepresented source geometry is retained separately.
    retained=[]; seen=set()
    all_openings=[a for f in room['faces'] for a in f['openings']]
    bounds=[(np.min(a['vertices'],axis=0),np.max(a['vertices'],axis=0)) for a in all_openings]
    for f in campus:
        for a in f['openings']:
            ident=a['dictionary'].get('source_id') or id(a)
            try:
                fr=_frame(a['vertices']); original=_poly(a,fr,tol); parts=[]
                lo=np.min(a['vertices'],axis=0); hi=np.max(a['vertices'],axis=0)
                for b,(blo,bhi) in zip(all_openings,bounds):
                    if np.any(np.minimum(hi,bhi)-np.maximum(lo,blo)<-plane_limit): continue
                    try: p,_=projection(b,fr,plane_limit); parts.append(p)
                    except ValueError: continue
                missing=original.difference(unary_union(parts))
                if missing.area<=max(tol*tol,tol*original.length): continue
                if ident in seen: continue
                seen.add(ident)
                o,u,v,n=fr
                def xyz(coords):
                    q=np.asarray(list(coords)[:-1]); return o+q[:,:1]*u+q[:,1:2]*v
                for p in ([missing] if missing.geom_type=='Polygon' else getattr(missing,'geoms',[])):
                    if p.geom_type!='Polygon' or p.area<=tol*tol: continue
                    md=copy.deepcopy(a['dictionary']); md['gbxml_unattached_source_opening']=True
                    retained.append(_opening(xyz(p.exterior.coords),md,[xyz(h.coords) for h in p.interiors]))
            except (ValueError,TypeError):
                # Preserve malformed records for the downstream diagnostic.
                retained.append(copy.deepcopy(a))
    if retained: room['gbxml_unattached_openings']=retained
    return room


def _gbxml_room_candidates(room,tol):
    """Yield validated candidates in order, preserving exact campus geometry first."""
    import copy
    # No alternate representations: preserve the original modern gbXML path,
    # including the normal void restoration and native construction fallback.
    alternatives=room.get('gbxml_alternatives',{})
    if not alternatives: return []
    base=dict(dictionary=room['dictionary'],faces=room['faces'])
    campus=base['faces']; analytical=alternatives.get('AnalyticalShell',[])
    failures=[]
    for mode,repair in [('Campus',False),('AnalyticalShell',False),('AnalyticalShell',True),('ClosedShell',False),('ClosedShell',True)]:
        fs=campus if mode=='Campus' else alternatives.get(mode,[])
        if not fs: continue
        r=copy.deepcopy(dict(dictionary=room['dictionary'],faces=fs))
        r['dictionary']['gbxml_geometry_source']=mode
        notes=[]
        try:
            if repair: r=_gbxml_repair_shell(r,tol)
            _orient_room(r,'gbXML',tol,notes)
            if mode!='Campus': r=_gbxml_reconcile_shell(r,campus,analytical,tol)
            r['dictionary']['gbxml_reconstruction_attempts']=list(failures)
            yield r,notes
        except Exception as exc:
            failures.append(f'{mode}{" repaired" if repair else ""}: {exc}')


def _build(data,tol,returnDetails,silent):
    from topologicpy.Vertex import Vertex
    from topologicpy.Wire import Wire
    from topologicpy.Face import Face
    from topologicpy.Cell import Cell
    from topologicpy.CellComplex import CellComplex
    from topologicpy.Shell import Shell
    from topologicpy.Cluster import Cluster
    from topologicpy.Topology import Topology
    from topologicpy.Aperture import Aperture
    from topologicpy.Context import Context
    from topologicpy.Dictionary import Dictionary
    diag=data['diagnostics']; valid=[]; residual=[]; shades=[]; orphan=[]; apertures=[]; stats={}
    def note(message): diag.append(str(message))
    def istype(t,k): return t is not None and Topology.IsInstance(t,k)
    def setdict(t,d):
        # Keep structured values as JSON, rather than relying on a backend's
        # interpretation of nested dictionary attributes.
        clean={k:(json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v) for k,v in d.items() if v is not None}
        current=Topology.Dictionary(t,silent=True)
        old=Dictionary.PythonDictionary(current,silent=True) if current is not None else {}
        Topology.SetDictionary(t,{**(old or {}),**clean},silent=True)
        return t
    def wire(r):
        w=Wire.ByVertices([Vertex.ByCoordinates(*map(float,p)) for p in r],close=True,tolerance=tol,silent=True)
        if not istype(w,'Wire'): raise ValueError('Wire construction failed')
        return w
    def buildface(f):
        p=_poly(f,_frame(f['vertices']),tol)
        t=Face.ByWires(wire(f['vertices']),[wire(h) for h in f['holes']],tolerance=tol,silent=True)
        if not istype(t,'Face'): raise ValueError('Face construction failed')
        if len(Face.InternalBoundaries(t) or [])!=len(f['holes']) or abs(abs(Face.Area(t,mantissa=12))-p.area)>max(1e-9,tol*p.length): raise ValueError('Face construction changed the source polygon')
        return setdict(t,f['dictionary'])
    def combine(items):
        if not items: return None
        if len(items)==1: return items[0]
        return Cluster.ByTopologies(items)
    def actualface(f):
        def r(w): return np.asarray([Vertex.Coordinates(v,mantissa=12) for v in Wire.Vertices(w)],float)
        return _face(r(Face.ExternalBoundary(f)),[r(w) for w in Face.InternalBoundaries(f) or []])
    def tryroom(r, original=None, alternatives=()):
        label=r['dictionary'].get('source_id','room'); reason=None
        try: volume=_orient_room(r,data['format'],tol,diag)
        except Exception as e: volume=None; reason=str(e)
        made=[]; rec=[]
        for f in r['faces']:
            try:
                _prepare_face(f,tol); made.append(buildface(f)); rec.append(f)
            except Exception as e: note(f'{label}: panel {f["dictionary"].get("source_id","")}: {e}')
        if volume is not None and len(made)==len(r['faces']):
            try:
                cell=Cell.ByFaces(made,tolerance=tol,silent=True)
                if not istype(cell,'Cell'): raise ValueError('Cell construction failed')
                measured=abs(Cell.Volume(cell,mantissa=12)); area=sum(abs(Face.Area(f,mantissa=12)) for f in made)
                if abs(measured-volume)>max(1e-8,tol*area): raise ValueError('Cell construction changed room volume')
                valid.append((setdict(cell,r['dictionary']),r,volume)); return
            except Exception as e: reason=str(e)
        next_candidate=next(iter(alternatives),None)
        if next_candidate is not None:
            next_room,next_notes=next_candidate
            note(f'{label}: {r["dictionary"].get("gbxml_geometry_source","Campus")} native construction failed ({reason or "incomplete faces"}); trying {next_room["dictionary"].get("gbxml_geometry_source")}.')
            diag.extend(next_notes)
            return tryroom(next_room, original=original, alternatives=alternatives)
        if original is not None:
            note(f'{label}: restored face construction failed; retrying original surface panels.')
            return tryroom(original)
        note(f'{label}: room retained as residual geometry: {reason or "incomplete faces"}')
        if made:
            shell=None
            try: shell=Shell.ByFaces(made,tolerance=tol,silent=True)
            except Exception: pass
            t=shell if istype(shell,'Shell') else combine(made)
            if t is not None: residual.append((setdict(t,r['dictionary']),dict(r,faces=rec)))
    for r in data['rooms']:
        native_alternatives=iter(())
        if data['format']=='gbXML' and r.get('gbxml_alternatives'):
            candidates=_gbxml_room_candidates(r,tol)
            first=next(candidates,None)
            if first is not None and first[0]['dictionary']['gbxml_geometry_source']!='Campus':
                chosen,notes=first; diag.extend(notes)
                tryroom(chosen, alternatives=candidates); continue
            if first is not None:
                native_alternatives=candidates
            if first is None:
                # Keep the most informative available source shell as residual
                # if no safe closed representation could be recovered.
                import copy
                mode=next((m for m in ('AnalyticalShell','ClosedShell') if r['gbxml_alternatives'].get(m)),None)
                if mode:
                    candidate=copy.deepcopy(dict(dictionary=r['dictionary'],faces=r['gbxml_alternatives'][mode])); candidate['dictionary']['gbxml_geometry_source']=mode
                    try:
                        candidate=_gbxml_reconcile_shell(candidate,r['faces'],r['gbxml_alternatives'].get('AnalyticalShell',[]),tol)
                    except Exception: pass
                    tryroom(candidate); continue
        restored=_restore_osm_room(r,tol) if data['format']=='OSM' else r
        backup=r
        if data['format'] in ('OSM','HBJSON','gbXML'):
            restored, void_backup = _restore_void_room(restored,data['format'],tol,diag)
            if void_backup is not restored or any(f['dictionary'].get('void_surface_source_record') for f in void_backup['faces']): backup=void_backup
        tryroom(restored,original=backup if restored is not backup else None, alternatives=native_alternatives)
    # Assemble a CellComplex only when the resulting cells can be bijectively
    # matched to the original valid cells, without a volume or room count loss.
    source_cells=[c for c,r,v in valid]; pairs=[(c,r) for c,r,v in valid]; primary=None
    assemble=valid; independent=[]; conflicts=[]
    if data['format']=='gbXML' and any(r['dictionary'].get('gbxml_geometry_source') in ('AnalyticalShell','ClosedShell') for c,r,v in valid):
        # A closed room need not be compatible with its neighbours. Do not
        # let mutually overlapping source spaces silently split or disappear
        # in a conformal assembly. Keep both conflicting rooms independently.
        bounds=[]
        for c,r,v in valid:
            pts=np.vstack([np.asarray(f['vertices']) for f in r['faces']]); bounds.append((pts.min(axis=0),pts.max(axis=0)))
        bad=set()
        for i,(c,r,v) in enumerate(valid):
            lo,hi=bounds[i]
            for j,(other,rr,vv) in enumerate(valid[:i]):
                olo,ohi=bounds[j]
                if np.any(np.minimum(hi,ohi)-np.maximum(lo,olo)<=tol): continue
                try:
                    common=Topology.Intersect(c,other,tolerance=tol,silent=True)
                    if common is None: continue
                    cells=[common] if istype(common,'Cell') else (Topology.Cells(common,silent=True) or [])
                    overlap=sum(abs(Cell.Volume(x,mantissa=12)) for x in cells)
                    if overlap<=max(tol**3,1e-8,min(v,vv)*1e-8): continue
                    ids=[rr['dictionary'].get('source_id'),r['dictionary'].get('source_id')]
                    conflicts.append(dict(rooms=ids,overlap_m3=overlap)); bad.update((i,j))
                    note(f'gbXML: overlapping source spaces {ids[0]} and {ids[1]} ({overlap:.6g} m3); both retained as independent Cells.')
                except Exception as exc:
                    note(f'gbXML overlap check failed for {rr["dictionary"].get("source_id")} and {r["dictionary"].get("source_id")}: {exc}')
        assemble=[x for i,x in enumerate(valid) if i not in bad]; independent=[x for i,x in enumerate(valid) if i in bad]
        stats['gbxmlOverlapConflicts']=conflicts
        stats['gbxmlIndependentOverlappingCells']=len(independent)
    if len(assemble)>1:
        try:
            cc=CellComplex.ByCells([c for c,r,v in assemble],tolerance=tol,silent=True)
            if not istype(cc,'CellComplex'): raise ValueError('CellComplex construction failed')
            cells=Topology.Cells(cc) or []
            if len(cells)!=len(assemble): raise ValueError('CellComplex changed room count')
            assigned=set(); matched=[]
            for c,r,v in assemble:
                p=Cell.InternalVertex(c,tolerance=tol,silent=True)
                choices=[i for i,x in enumerate(cells) if i not in assigned and (Topology.IsSame(c,x) or (p is not None and Vertex.IsInternal(p,x,tolerance=tol,silent=True))) and abs(abs(Cell.Volume(x,mantissa=12))-v)<=max(1e-8,tol*Cell.Area(c))]
                if len(choices)!=1: raise ValueError('Cannot uniquely match reconstructed room '+str(r['dictionary'].get('source_id')))
                i=choices[0]; assigned.add(i); matched.append((cells[i],r))
            matched_by_room={id(r):c for c,r in matched}
            pairs=[(matched_by_room.get(id(r),c),r) for c,r,v in valid]
            primary=combine([cc]+[c for c,r,v in independent])
        except Exception as e: note(str(e)+'; retaining independent valid Cells.')
    if primary is None: primary=combine(source_cells)
    # Match final faces to source panels by coplanar polygon intersection, not
    # object identity or centroid proximity. This also handles split surfaces.
    hosts=[]; opening_coverage={}
    def attach_metadata(t,r):
        setdict(t,r['dictionary']); fs=Topology.Faces(t,silent=True) or []
        for f in r['faces']:
            for a in f['openings']:
                try:
                    frame=_frame(a['vertices']); p=_poly(a,frame,tol)
                    opening_coverage.setdefault(id(a),dict(record=a,frame=frame,polygon=p,parts=[]))
                except Exception as e: note('Invalid source aperture: '+str(e))
        for host in fs:
            try: h=actualface(host); frame=_frame(h['vertices']); hp=_poly(h,frame,tol)
            except Exception as e: note('Cannot read final host face: '+str(e)); continue
            found=next((x for x in hosts if Topology.IsSame(x['host'],host)),None)
            if found is None:
                found=dict(host=host,frame=frame,polygon=hp,sources=[],openings=[]); hosts.append(found)
            else:
                # Every polygon stored on this shared native face must be in
                # the same coordinate frame, regardless of which room-side
                # occurrence supplied it. The other occurrence can reverse
                # the normal and begin its boundary at a different vertex.
                # Mixing its 2D coordinates with the first frame displaces
                # or mirrors openings when they are reconstructed in 3D.
                frame, hp = found['frame'], found['polygon']
            for f in r['faces']:
                try: sp=_poly(f,frame,tol)
                except ValueError: continue
                if sp.intersection(hp).area<=max(1e-12,tol*tol): continue
                found['sources'].append(f['dictionary'])
                for a in f['openings']:
                    try:
                        ap=_poly(a,frame,tol); clipped=ap.intersection(hp)
                        polygons=[clipped] if clipped.geom_type=='Polygon' else [g for g in getattr(clipped,'geoms',[]) if g.geom_type=='Polygon']
                        for p in polygons:
                            if p.area<=tol*tol: continue
                            existing=next((x for x in found['openings'] if p.symmetric_difference(x[0]).area<=max(1e-12,tol*max(p.length,x[0].length)) and p.hausdorff_distance(x[0])<=tol),None)
                            if existing is None: found['openings'].append((p,[a['dictionary']],[id(a)]))
                            else: existing[1].append(a['dictionary']); existing[2].append(id(a))
                    except Exception as e: note('Opening '+str(a['dictionary'].get('source_id'))+': '+str(e))
    for t,r in pairs+residual: attach_metadata(t,r)
    def merged(ds):
        if not ds: return {}
        result={}
        for k in set().union(*(d.keys() for d in ds)):
            values=[]
            for d in ds:
                if k in d and d[k] not in values: values.append(d[k])
            if len(values)==1: result[k]=values[0]
            elif values: result[k+'_values']=values
        ids=sorted({str(v) for d in ds for v in ([d['tpy_id']] if d.get('tpy_id') else [])+(d.get('tpy_ids') if isinstance(d.get('tpy_ids'),list) else [])})
        if ids: result['tpy_ids']=ids
        result['source_records']=ds
        return result
    for h in hosts:
        host=h['host']; setdict(host,merged(h['sources'])); o,u,v,n=h['frame']
        if not h['sources']: note('A reconstructed face has no matching source panel.')
        def xyz(coords):
            a=np.asarray(list(coords)[:-1]); return o+a[:,:1]*u+a[:,1:2]*v
        for p,ds,keys in h['openings']:
            try:
                a=buildface(_face(xyz(p.exterior.coords),[xyz(r.coords) for r in p.interiors],metadata=merged(ds)))
                centre=Face.InternalVertex(a,tolerance=tol,silent=True)
                uv=Face.VertexParameters(host,centre,tolerance=tol,silent=True) if centre is not None else None
                ctx=Context.ByTopologyParameters(host,*(uv or [.5,.5]),.5)
                embedded=Aperture.ByTopologyContext(a,ctx) if ctx is not None else None
                if embedded is None or not any(Topology.IsSame(embedded,x) for x in Topology.Apertures(host,silent=True) or []): raise ValueError('Aperture attachment failed')
                apertures.append(embedded)
                for key in keys:
                    if key not in opening_coverage: continue
                    cov=opening_coverage[key]; frame=cov['frame']
                    piece=_face(xyz(p.exterior.coords),[xyz(r.coords) for r in p.interiors])
                    cov['parts'].append(_poly(piece,frame,tol))
            except Exception as e: note('Could not embed aperture: '+str(e))
    for cov in opening_coverage.values():
        missing=cov['polygon'].difference(unary_union(cov['parts'])).area
        if missing>max(1e-12,tol*cov['polygon'].length):
            note(f'Opening {cov["record"]["dictionary"].get("source_id")}: {missing:.9g} m2 not attached to a final host.')
            try: orphan.append(buildface(cov['record']))
            except Exception as e: note('Could not retain unattached opening: '+str(e))
    def standalone(records,dest,shade=False):
        for f in records:
            try:
                _prepare_face(f,tol)
                if shade: f['dictionary'].setdefault('surface_role','exterior_shading')
                t=buildface(f); dest.append(t)
                # Orphan faces and shade surfaces can also host child openings.
                for a in f['openings']:
                    ap=buildface(a); centre=Face.InternalVertex(ap,tolerance=tol,silent=True)
                    uv=Face.VertexParameters(t,centre,tolerance=tol,silent=True) if centre is not None else None
                    ctx=Context.ByTopologyParameters(t,*(uv or [.5,.5]),.5)
                    embedded=Aperture.ByTopologyContext(ap,ctx) if ctx is not None else None
                    if embedded is None: orphan.append(ap); note('Could not embed standalone opening')
                    else: apertures.append(embedded)
            except Exception as e: note('Standalone surface: '+str(e))
    standalone(data['shades'],shades,True); standalone(data['orphans'],orphan)
    if data['format']=='gbXML':
        for t,r in pairs+residual:
            pending=r.get('gbxml_unattached_openings',[])
            if pending:
                note(f'{r["dictionary"].get("source_id")}: {len(pending)} source opening pieces retained separately; no unambiguous host coverage.')
                standalone(pending,orphan)
    parts=([primary] if primary is not None else [])+[t for t,r in residual]+shades+orphan
    result=combine(parts)
    if result is not None:
        if istype(result,'Cell') or istype(result,'Face') or istype(result,'Shell'):
            setdict(result,{'source_building':data['dictionary']})
        else: setdict(result,data['dictionary'])
    if data['format']=='gbXML':
        selected=[r['dictionary'] for t,r in pairs+residual]
        methods={}
        for d in selected:
            mode=d.get('gbxml_geometry_source','Campus'); methods[mode]=methods.get(mode,0)+1
        repairs=[d for d in selected if d.get('gbxml_gap_patch_count')]
        stats.update(gbxmlGeometrySources=methods, gbxmlRepairedRooms=len(repairs),
                     gbxmlGeneratedGapFaces=sum(d['gbxml_gap_patch_count'] for d in repairs),
                     gbxmlGeneratedGapArea_m2=sum(d['gbxml_gap_patch_area_m2'] for d in repairs),
                     gbxmlRoomReconstruction=[{k:d[k] for k in ('source_id','gbxml_geometry_source','gbxml_gap_patch_count','gbxml_gap_patch_area_m2','gbxml_reconstruction_attempts') if k in d} for d in selected if d.get('gbxml_geometry_source') not in (None,'Campus')])
        if repairs: note(f'gbXML: closed narrow boundary gaps in {len(repairs)} rooms with {stats["gbxmlGeneratedGapFaces"]} generated planar patches ({stats["gbxmlGeneratedGapArea_m2"]:.6g} m2); review gbxmlRoomReconstruction statistics.')
    if data['format']=='OSM':
        stats.update(sourceRoomSideFaces=sum(len(r['faces']) for r in data['rooms']),
                     reconstructedRoomSideFaces=sum(len(r['faces']) for t,r in pairs+residual),
                     restoredOSMSeams=sum(len(f['dictionary'].get('osm_surface_ids',[]))-1 for t,r in pairs+residual for f in r['faces'] if f['dictionary'].get('osm_surface_ids')))
    stats.update(sourceRooms=len(data['rooms']),cells=len(pairs),residualRooms=len(residual),sourceRoomVolume=sum(v for c,r,v in valid),volume_m3=sum(abs(Cell.Volume(c,mantissa=12)) for c,r in pairs),apertures=len(apertures),shadingFaces=len(shades),sourceApertureSides=sum(len(f['openings']) for t,r in pairs+residual for f in r['faces']),structuralHoles=sum(len(f['holes']) for t,r in pairs+residual for f in r['faces']),restoredVoidSides=sum(1 for t,r in pairs+residual for f in r['faces'] for a in f['openings'] if a['dictionary'].get('topologicpy_opening_kind')=='void'))
    if diag and not silent: warnings.warn('BEMImport: '+ '; '.join(diag[:5])+ (f'; {len(diag)-5} more diagnostics' if len(diag)>5 else ''),RuntimeWarning,stacklevel=3)
    return dict(topology=result,cells=[c for c,r in pairs],apertures=apertures,shadingFaces=shades,orphanedTopologies=[t for t,r in residual]+orphan,diagnostics=diag,statistics=stats) if returnDetails else result


class BEMImport:
    @staticmethod
    def ByPath(path, format, tolerance=0.0001, returnDetails=False, silent=False):
        """Import a polygonal BEM file as a Topology (metres).

        Parameters
        ----------
        path : str or pathlib.Path
            Source energy model file.
        format : str
            OSM, HBJSON, GBXML or GEM (case insensitive).
        tolerance : float, optional
            Geometric tolerance in metres. Default is 0.0001.
        returnDetails : bool, optional
            Return a dictionary including the topology, cells, apertures,
            shading faces, residual topologies, diagnostics and statistics.
        silent : bool, optional
            Suppress warnings. Fatal errors still appear in details, if requested.

        Returns
        -------
        Topology or dict or None
            CellComplex when assembly succeeds, Cell for one closed room,
            Cluster for residual or independent geometry, or None on failure.
        """
        try:
            tol=float(tolerance)
            if not math.isfinite(tol) or tol<=0: raise ValueError('Tolerance must be finite and positive')
            p=Path(path); fmt=str(format).upper()
            if fmt=='OSM':
                from topologicpy.EnergyModel import EnergyModel
                model=EnergyModel.ByOSMPath(str(p))
                if model is None: raise ValueError('OpenStudio could not load OSM')
                data=_osm(model)
            elif fmt=='GEM':
                mp=Path(str(p)+'.json'); mapping=json.loads(mp.read_text(encoding='utf-8-sig')) if mp.is_file() else None
                text=p.read_text(encoding='utf-8-sig')
                try: data=_gem(text,mapping)
                except ValueError as exc:
                    if mapping is None: raise
                    data=_gem(text); data['diagnostics'].append('Ignored GEM mapping: '+str(exc))
            elif fmt=='GBXML':
                # Preserve the XML declaration and BOM for encoding detection by ElementTree.
                xml_bytes=p.read_bytes()
                mp=p.with_suffix('.json'); mapping=None
                if mp.is_file():
                    try: possible=json.loads(mp.read_text(encoding='utf-8-sig'))
                    except (ValueError,OSError): possible=None
                    if isinstance(possible,dict) and possible.get('schema_version')==2 and 'spaces' in possible and 'surfaces' in possible:
                        import hashlib
                        if possible.get('gbxml_sha256')==hashlib.sha256(xml_bytes).hexdigest(): mapping=possible
                        elif not silent: warnings.warn('Ignoring gbXML sidecar: missing or mismatched file digest.',RuntimeWarning)
                data=_gbxml(xml_bytes,mapping)
            elif fmt=='HBJSON': data=_hbjson(p.read_text(encoding='utf-8-sig'))
            else: raise ValueError('Unsupported format: '+str(format))
            return _build(data,tol,returnDetails,silent)
        except Exception as e:
            if not silent: warnings.warn('BEMImport - Error: '+str(e),RuntimeWarning,stacklevel=2)
            return dict(topology=None,cells=[],apertures=[],shadingFaces=[],orphanedTopologies=[],diagnostics=[str(e)],statistics={}) if returnDetails else None

    @staticmethod
    def ByString(text, format, tolerance=0.0001, returnDetails=False, silent=False):
        """Import HBJSON, gbXML, GEM or OSM text. OSM uses the OpenStudio SDK.

        See ByPath for reconstruction options and return values. No sidecar
        mappings are read when importing strings.
        """
        try:
            tol=float(tolerance)
            if not math.isfinite(tol) or tol<=0: raise ValueError('Tolerance must be finite and positive')
            fmt=str(format).upper()
            if fmt=='HBJSON': data=_hbjson(text)
            elif fmt=='GBXML': data=_gbxml(text)
            elif fmt=='GEM': data=_gem(text)
            elif fmt=='OSM':
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)/'model.osm'; p.write_text(text,encoding='utf-8')
                    return BEMImport.ByPath(p,fmt,tol,returnDetails,silent)
            else: raise ValueError('Unsupported format: '+str(format))
            return _build(data,tol,returnDetails,silent)
        except Exception as e:
            if not silent: warnings.warn('BEMImport - Error: '+str(e),RuntimeWarning,stacklevel=2)
            return dict(topology=None,cells=[],apertures=[],shadingFaces=[],orphanedTopologies=[],diagnostics=[str(e)],statistics={}) if returnDetails else None
