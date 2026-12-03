"""Provenance-preserving topology abstraction; native operations only."""
import math
from collections import defaultdict
from . import topology as T


def finish_provenance(topology, operation, result, pairs, parameters, source_kind, result_kind):
    """Materialise exact accepted aggregate lineage using the public Provenance API.

    A non-merging cluster supplies the single authoritative result root expected
    by Provenance. No native subshape correspondence is inferred or fabricated.
    """
    from topologicpy.Provenance import Provenance
    metadata = {"parameters": parameters, "captureMechanism": "accepted-aggregation",
                "sourceType": source_kind, "resultType": result_kind,
                "scope": "aggregate-entities", "nativeSubshapeHistory": False}
    if result is None:
        metadata["reason"] = "operation_failed"
        return None, Provenance.ByRecords([], operation=operation,
            sources={"self": topology}, result=None, supported=False, metadata=metadata)
    records = []
    # Pairs are appended only after a result is accepted or explicitly retained.
    # Check coverage by object identity: these are the exact extracted wrappers.
    expected = parts(topology, source_kind)
    actual = [source for _, sources in pairs for source in sources]
    # Native IsSame is authoritative for independently traversed wrappers.
    complete = (len(result) == len(pairs) and len(expected) == len(actual)
                and all(any(T.Topology.IsSame(source, x) for x in actual) for source in expected)
                and all(any(T.Topology.IsSame(source, x) for x in expected) for source in actual)
                and all(item is pair[0] for item, pair in zip(result, pairs)))
    for item, sources in pairs:
        for source in sources:
            records.append({"source": source, "result": item,
                "sourceType": source_kind, "resultType": result_kind,
                "sourceRole": "self", "operation": operation,
                "relation": "unchanged" if T.Topology.IsSame(source, item) else
                    ("modified" if source_kind == result_kind else "generated"),
                "captureMechanism": "accepted-aggregation"})
    if len(result) == 1:
        result_root = result[0]
    elif result:
        from .cluster import Cluster
        result_root = Cluster.ByTopologies(result, transferDictionaries=False)
    else:
        result_root = None
    if not complete or (result and result_root is None):
        metadata["reason"] = "incomplete_aggregate_lineage"
        complete = False
    return result, Provenance.ByRecords(records, operation=operation,
        sources={"self": topology}, result=result_root, supported=complete, metadata=metadata)


def append_aggregate(out, item, sources, lineage):
    out.append(item)
    if lineage is not None:
        lineage.append((item, list(sources)))


def parts(topology, kind):
    if T._topology_type_name(topology) == kind:
        return [topology]
    result = []
    getattr(topology, 'Vertices' if kind=='Vertex' else kind+'s')(None, result)
    return T._deduplicate_by_identity(result)


def shape(item):
    return T._shape_from_topology(item)


def wrap(s, sources, transfer=False):
    d = None
    if transfer:
        d = {}
        for x in sources:
            d = T._merge_backend_dictionaries(d, x.GetDictionary())
    return T.Topology.ByOcctShape(s, dictionary=d, contents=sources)


def groups(items, compatible, complete=False):
    """Deterministic connected components or complete-link groups."""
    if complete:
        result = []
        for x in items:
            for g in result:
                if all(compatible(x,y) for y in g):
                    g.append(x); break
            else: result.append([x])
        return result
    parent = list(range(len(items)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,x in enumerate(items):
        for j in range(i):
            if compatible(x,items[j]): parent[root(i)]=root(j)
    result = {}
    for i,x in enumerate(items): result.setdefault(root(i),[]).append(x)
    return list(result.values())


def endpoints(e):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    c=BRepAdaptor_Curve(T.topods_Edge(shape(e)))
    return c.Value(c.FirstParameter()),c.Value(c.LastParameter())


def network(edges,tol):
    """Endpoint incidence, using geometric coincidence without tolerance chaining."""
    points=[]; ends=[]; adj=defaultdict(list); bins=defaultdict(list)
    from itertools import product
    for i,e in enumerate(edges):
        pair=[]
        for p in endpoints(e):
            k=tuple(math.floor(x/tol) for x in (p.X(),p.Y(),p.Z()))
            candidates=[j for delta in product((-1,0,1),repeat=3) for j in bins[tuple(a+b for a,b in zip(k,delta))] if p.Distance(points[j])<=tol]
            if candidates: j=min(candidates,key=lambda j:(p.Distance(points[j]),j))
            else: j=len(points); points.append(p); bins[k].append(j)
            pair.append(j); adj[j].append(i)
        ends.append(tuple(pair))
    return points,ends,adj


def paths(ends,adj):
    used=set(); result=[]
    def walk(v,i):
        route=[]; vertices=[v]
        while i not in used:
            used.add(i); route.append(i)
            a,b=ends[i]; v=b if v==a else a; vertices.append(v)
            if len(adj[v])!=2: break
            nxt=[j for j in adj[v] if j not in used]
            if not nxt: break
            i=nxt[0]
        return route,vertices
    for v,inc in adj.items():
        if len(inc)!=2:
            for i in inc:
                if i not in used: result.append(walk(v,i))
    for i,(a,b) in enumerate(ends):
        if i not in used: result.append(walk(a,i))
    return result


def MaximalWires(topology, transferDictionaries=False, angularTolerance=0.1, tolerance=0.0001, silent=False, key=None, predicate=None, lineage=None):
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from .wire import Wire
    compatible = semantic_compatibility(key, predicate)
    es=parts(topology,'Edge'); _,ends,adj=network(es,tolerance); out=[]
    routes = paths(ends, adj)
    sources = ([es[i] for i in ids] for ids, _ in routes) if key is None and predicate is None else semantic_paths(routes, es, compatible)
    for src in sources:
        try:
            # Simplify only inside a nonbranching path, not across its junctions.
            w=Wire.ByEdges([T.Topology.ByOcctShape(T.BRepBuilderAPI_Copy(shape(e)).Shape()) for e in src],tolerance=tolerance)
            if w is None: raise ValueError('wire construction failed')
            s=shape(w)
            if not T.BRepCheck_Analyzer(s).IsValid() or abs(mass(s,1)-sum(mass(shape(e),1) for e in src))>max(tolerance, mass(s,1)*1e-9):
                raise ValueError('invalid wire or incomplete source coverage')
            s, _ = clean_domain(s,tolerance,angularTolerance,silent)
            append_aggregate(out, wrap(s,src,transferDictionaries), src, lineage)
        except Exception:
            for e in src:
                w=BRepBuilderAPI_MakeWire(T.topods_Edge(T.BRepBuilderAPI_Copy(shape(e)).Shape())).Wire()
                append_aggregate(out, wrap(w,[e],transferDictionaries), [e], lineage)
    return out


def mass(s,dim):
    p=T.GProp_GProps(); (T.brepgprop.LinearProperties,T.brepgprop.SurfaceProperties,T.brepgprop.VolumeProperties)[dim-1](s,p); return abs(p.Mass())


def clean_domain(s, tolerance, angularTolerance=0.1, silent=False):
    """Unify redundant same-domain subdivisions on independent native shapes.

    Return (shape, changed). Never operate on a CellComplex or compound here:
    their shared interfaces may be essential to the original cell incidence.
    """
    if T._is_null_shape(s) or s.ShapeType() not in (T.TopAbs_WIRE, T.TopAbs_FACE, T.TopAbs_SHELL, T.TopAbs_SOLID):
        return s, False
    def items(sh, typ):
        return [sh] if sh.ShapeType() == typ else T._iter_occ_subshapes_unique(sh, typ)
    def counts(sh):
        return tuple(len(items(sh, typ)) for typ in (T.TopAbs_FACE, T.TopAbs_EDGE, T.TopAbs_VERTEX))
    kind = s.ShapeType()
    dims = (1,) if kind == T.TopAbs_WIRE else ((2, 3) if kind == T.TopAbs_SOLID else (2,))
    def boundary_length(sh):
        # Use occurrence incidence: a periodic seam occurs twice in a face.
        # Count occurrences by IsSame rather than relying on orientation-sensitive keys.
        incidence = defaultdict(list)
        for face in items(sh, T.TopAbs_FACE):
            for edge in T._iter_occ_subshapes(face, T.TopAbs_EDGE):
                bucket = incidence[hash(edge)]
                for rec in bucket:
                    if edge.IsSame(rec[0]):
                        rec[1] += 1
                        break
                else:
                    bucket.append([edge, 1])
        return sum(mass(e, 1) for bucket in incidence.values() for e, n in bucket if n == 1)
    current = s
    try:
        if not T.BRepCheck_Analyzer(s).IsValid():
            return s, False
        before = counts(s)
        current = s
        # Face merging can expose additional redundant edge subdivisions.
        # Iterate to a decreasing-count fixed point, preserving native closure.
        while True:
            copied = T.BRepBuilderAPI_Copy(current).Shape()
            unify = T.ShapeUpgrade_UnifySameDomain(copied, True, kind != T.TopAbs_WIRE, True)
            unify.SetSafeInputMode(True)
            unify.SetLinearTolerance(tolerance)
            unify.SetAngularTolerance(math.radians(angularTolerance))
            unify.Build()
            candidate = unify.Shape()
            if T._is_null_shape(candidate):
                break
            # Some kernel versions return a lone Face after shell unification.
            # Retain the shell type without recreating redundant boundaries.
            if kind == T.TopAbs_SHELL and candidate.ShapeType() == T.TopAbs_FACE:
                from OCC.Core.BRep import BRep_Builder
                from OCC.Core.TopoDS import TopoDS_Shell
                shell = TopoDS_Shell()
                builder = BRep_Builder(); builder.MakeShell(shell); builder.Add(shell, candidate)
                candidate = shell
            if candidate.ShapeType() != kind or not T.BRepCheck_Analyzer(candidate).IsValid():
                break
            old_counts, new_counts = counts(current), counts(candidate)
            if sum(new_counts) >= sum(old_counts) or any(b > a for a,b in zip(old_counts,new_counts)):
                break
            if kind == T.TopAbs_SOLID and len(items(candidate,T.TopAbs_SHELL)) != len(items(s,T.TopAbs_SHELL)):
                break
            if kind == T.TopAbs_FACE and len(items(candidate,T.TopAbs_WIRE)) != len(items(s,T.TopAbs_WIRE)):
                break
            if kind in (T.TopAbs_WIRE,T.TopAbs_SHELL) and bool(candidate.Closed()) != bool(s.Closed()):
                break
            valid = True
            for dim in dims:
                a,b = mass(s,dim),mass(candidate,dim)
                eps = max(tolerance * max(a ** ((dim-1)/dim), tolerance ** (dim-1)), a*1e-9)
                if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or abs(a-b)>eps:
                    valid=False; break
            if not valid:
                break
            if kind in (T.TopAbs_FACE,T.TopAbs_SHELL):
                a,b=boundary_length(s),boundary_length(candidate)
                if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>max(tolerance,a*1e-9):
                    break
            current = candidate
        return current, counts(current) != before
    except Exception as exc:
        if not silent:
            print(f'Topology abstraction - Warning: Same-domain cleanup failed: {exc}. Retaining valid input.')
        return current, not current.IsSame(s)


def shared_boundary(a,b,tol):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    # Native shared edge identity first, then geometric common boundary.
    aa=T._iter_occ_subshapes_unique(shape(a),T.TopAbs_EDGE); bb=T._iter_occ_subshapes_unique(shape(b),T.TopAbs_EDGE)
    for x in aa:
        for y in bb:
            if x.IsSame(y) and mass(x,1)>tol: return x
            op=BRepAlgoAPI_Common(x,y); op.SetFuzzyValue(tol); op.Build()
            if op.IsDone():
                for e in T._iter_occ_subshapes_unique(op.Shape(),T.TopAbs_EDGE):
                    if mass(e,1)>tol: return e
    return None


def face_props(f,p):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.GeomLProp import GeomLProp_SLProps
    surf=BRep_Tool.Surface(T.topods_Face(shape(f)))
    proj=GeomAPI_ProjectPointOnSurf(p,surf)
    if proj.NbPoints()==0: raise ValueError('projection failed')
    u,v=proj.LowerDistanceParameters(); props=GeomLProp_SLProps(surf,u,v,2,1e-9)
    return props,proj.LowerDistance()


def face_continuity(a,b,angle,tol,level):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    e=shared_boundary(a,b,tol)
    if e is None: return False
    if level=='G0': return True
    c=BRepAdaptor_Curve(T.topods_Edge(e)); lo,hi=c.FirstParameter(),c.LastParameter()
    for t in (0.05,0.25,0.5,0.75,0.95):
        p=c.Value(lo+(hi-lo)*t); x,dx=face_props(a,p); y,dy=face_props(b,p)
        if max(dx,dy)>tol or not x.IsNormalDefined() or not y.IsNormalDefined(): return False
        ang=x.Normal().Angle(y.Normal())
        if min(ang,math.pi-ang)>angle: return False
        if level=='G2':
            # Compare curvature tensors in world coordinates, not only principal values.
            if not x.IsCurvatureDefined() or not y.IsCurvatureDefined(): return False
            sign=1 if ang<math.pi/2 else -1
            from OCC.Core.gp import gp_Dir
            def tensor(prop):
                k1,k2=prop.MaxCurvature(),prop.MinCurvature()
                n=T.gp_Vec(prop.Normal())
                if abs(k1-k2)<=1e-12:
                    v=(n.X(),n.Y(),n.Z())
                    return [[k1*((1 if i==j else 0)-v[i]*v[j]) for j in range(3)] for i in range(3)]
                d1,d2=gp_Dir(),gp_Dir(); prop.CurvatureDirections(d1,d2)
                a=(d1.X(),d1.Y(),d1.Z()); b=(d2.X(),d2.Y(),d2.Z())
                return [[k1*a[i]*a[j]+k2*b[i]*b[j] for j in range(3)] for i in range(3)]
            tx,ty=tensor(x),tensor(y)
            if math.sqrt(sum((tx[i][j]-sign*ty[i][j])**2 for i in range(3) for j in range(3)))>tol: return False
    return True


def edge_continuity(a,b,angle,tol,level):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.gp import gp_Pnt,gp_Vec
    ca,cb=[BRepAdaptor_Curve(T.topods_Edge(shape(e))) for e in (a,b)]
    for ia,ta in enumerate((ca.FirstParameter(),ca.LastParameter())):
        for ib,tb in enumerate((cb.FirstParameter(),cb.LastParameter())):
            if ca.Value(ta).Distance(cb.Value(tb))>tol: continue
            if level=='G0': return True
            p,q=gp_Pnt(),gp_Pnt(); v,w,dd,ee=gp_Vec(),gp_Vec(),gp_Vec(),gp_Vec()
            if level=='G1': ca.D1(ta,p,v); cb.D1(tb,q,w)
            else: ca.D2(ta,p,v,dd); cb.D2(tb,q,w,ee)
            if ia==1: v.Reverse()
            if ib==1: w.Reverse()
            if v.Magnitude()<=1e-12 or w.Magnitude()<=1e-12 or abs(math.pi-v.Angle(w))>angle: continue
            if level=='G1': return True
            def curvature(v,d):
                return v.Crossed(d.Crossed(v)).Multiplied(1/v.Magnitude()**4)
            if curvature(v,dd).Subtracted(curvature(w,ee)).Magnitude()<=tol: return True
    return False


def GroupByContinuity(topology,topologyType='Face',continuity='G1',angularTolerance=0.1,tolerance=0.0001,silent=False):
    kind=topologyType.capitalize(); level=continuity.upper()
    if kind not in ('Edge','Face') or level not in ('G0','G1','G2'): raise ValueError('Unsupported type or continuity')
    fn=edge_continuity if kind=='Edge' else face_continuity
    def compatible(a,b):
        try: return fn(a,b,math.radians(angularTolerance),tolerance,level)
        except Exception: return False
    return groups(parts(topology,kind),compatible)


def GroupByGeometry(topology,topologyType='Face',relationship='sameDomain',angularTolerance=0.1,tolerance=0.0001,silent=False):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve,BRepAdaptor_Surface
    from OCC.Core.GeomAbs import GeomAbs_Line,GeomAbs_Plane,GeomAbs_Circle,GeomAbs_Ellipse,GeomAbs_Cylinder,GeomAbs_Cone,GeomAbs_Sphere,GeomAbs_Torus
    kind=topologyType.capitalize(); rel=relationship.lower(); angle=math.radians(angularTolerance)
    if kind not in ('Edge','Face') or rel not in ('collinear','coplanar','parallel','perpendicular','concentric','coaxial','samedomain'): raise ValueError('Unsupported type or relationship')
    def desc(x):
        a=BRepAdaptor_Curve(T.topods_Edge(shape(x))) if kind=='Edge' else BRepAdaptor_Surface(T.topods_Face(shape(x)))
        # Curve and surface enum values overlap in PythonOCC. Never use a
        # combined lookup or compare raw enum values across these domains.
        methods = ({GeomAbs_Line: 'Line', GeomAbs_Circle: 'Circle',
                    GeomAbs_Ellipse: 'Ellipse'} if kind == 'Edge' else
                   {GeomAbs_Plane: 'Plane', GeomAbs_Cylinder: 'Cylinder',
                    GeomAbs_Cone: 'Cone', GeomAbs_Sphere: 'Sphere',
                    GeomAbs_Torus: 'Torus'})
        name = methods.get(a.GetType())
        return name, getattr(a, name)() if name is not None else None
    items=parts(topology,kind); cache={id(x):desc(x) for x in items}
    def compatible(a,b):
        ta,x=cache[id(a)]; tb,y=cache[id(b)]
        if x is None or y is None: return False
        try:
            if ta=='Sphere' or tb=='Sphere':
                if ta!=tb: return False
                return (rel=='concentric' or (rel=='samedomain' and abs(x.Radius()-y.Radius())<=tolerance)) and x.Location().Distance(y.Location())<=tolerance
            ax=x.Position() if ta=='Line' else x.Axis(); ay=y.Position() if tb=='Line' else y.Axis(); ang=ax.Direction().Angle(ay.Direction()); parallel=min(ang,math.pi-ang)<=angle
            delta=T.gp_Vec(ax.Location(),ay.Location()); d=delta.Crossed(T.gp_Vec(ax.Direction())).Magnitude()
            if rel=='parallel': return parallel
            if rel=='perpendicular': return abs(ang-math.pi/2)<=angle
            if rel=='coaxial': return parallel and d<=tolerance
            if rel=='concentric': return ta==tb and ta in ('Circle','Ellipse','Torus') and x.Location().Distance(y.Location())<=tolerance and parallel
            if ta!=tb: return False
            if ta=='Line': return rel in ('collinear','samedomain') and parallel and d<=tolerance
            if ta=='Plane': return rel in ('coplanar','samedomain') and parallel and x.Distance(y.Location())<=tolerance
            if rel!='samedomain': return False
            if ta=='Circle': return parallel and x.Location().Distance(y.Location())<=tolerance and abs(x.Radius()-y.Radius())<=tolerance
            if ta=='Cylinder': return parallel and d<=tolerance and abs(x.Radius()-y.Radius())<=tolerance
            if ta=='Sphere': return x.Location().Distance(y.Location())<=tolerance and abs(x.Radius()-y.Radius())<=tolerance
            if ta=='Torus': return parallel and x.Location().Distance(y.Location())<=tolerance and abs(x.MajorRadius()-y.MajorRadius())<=tolerance and abs(x.MinorRadius()-y.MinorRadius())<=tolerance
            if ta=='Cone': return parallel and x.Apex().Distance(y.Apex())<=tolerance and abs(abs(x.SemiAngle())-abs(y.SemiAngle()))<=angle
            if ta=='Ellipse': return parallel and x.Location().Distance(y.Location())<=tolerance and abs(x.MajorRadius()-y.MajorRadius())<=tolerance and abs(x.MinorRadius()-y.MinorRadius())<=tolerance and min(x.XAxis().Direction().Angle(y.XAxis().Direction()),math.pi-x.XAxis().Direction().Angle(y.XAxis().Direction()))<=angle
        except Exception: return False
        return False
    # Perpendicular is not an equivalence relation: return matching pairs.
    if rel=='perpendicular': return [[a,b] for i,a in enumerate(items) for b in items[:i] if compatible(a,b)]
    return groups(items,compatible,complete=True)


def MaximalShells(topology,angularTolerance=30,key=None,transferDictionaries=False,tolerance=0.0001,silent=False,predicate=None, lineage=None):
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    semantic = semantic_compatibility(key, predicate)
    fs=parts(topology,'Face')
    def compatible(a,b):
        try: return face_continuity(a,b,math.radians(angularTolerance),tolerance,'G1')
        except Exception: return False
    out=[]
    face_groups = groups(fs, compatible) if key is None and predicate is None else semantic_connected_groups(fs, compatible, semantic)
    for g in face_groups:
        sew=BRepBuilderAPI_Sewing(tolerance)
        for f in g: sew.Add(T.BRepBuilderAPI_Copy(shape(f)).Shape())
        sew.Perform(); s=sew.SewedShape()
        if not T._is_null_shape(s) and s.ShapeType()==T.TopAbs_SHELL and T.BRepCheck_Analyzer(s).IsValid() and abs(mass(s,2)-sum(mass(shape(f),2) for f in g))<=tolerance*max(1,math.sqrt(mass(s,2))):
            # Grouping angle may be large; use a strict angle for seam cleanup.
            s, _ = clean_domain(s,tolerance,0.1,silent)
            append_aggregate(out, wrap(s,g,transferDictionaries), g, lineage)
        else:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.TopoDS import TopoDS_Shell
            for f in g:
                shell=TopoDS_Shell(); builder=BRep_Builder(); builder.MakeShell(shell); builder.Add(shell,T.BRepBuilderAPI_Copy(shape(f)).Shape()); shell, _ = clean_domain(shell,tolerance,0.1,silent); append_aggregate(out, wrap(shell,[f],transferDictionaries), [f], lineage)
    return out


def dict_value(x,key):
    """Compare values rather than the identity of native attribute wrappers."""
    d=T._merge_backend_dictionaries({},x.GetDictionary())
    def plain(value):
        if value is None or isinstance(value,(str,int,float,bool)):
            return value
        if isinstance(value,(tuple,list)):
            return [plain(v) for v in value]
        if isinstance(value,dict):
            return {k:plain(v) for k,v in value.items()}
        for name in ('Value','IntValue','DoubleValue','StringValue','ListValue','value'):
            attr=getattr(value,name,None)
            if attr is not None:
                try:
                    v=attr() if callable(attr) else attr
                    if v is not value: return plain(v)
                except (TypeError,ValueError,RuntimeError):
                    pass
        return value
    return plain(d.get(key))


def semantic_compatibility(key=None, predicate=None):
    """Return an aggregate compatibility test over original source fragments.

    Keys apply to the source dimension (edges, faces or cells), not to
    subentities of those sources. Cache values lazily for this invocation.
    """
    if key is None:
        keys = ()
    elif isinstance(key, str) and key:
        keys = (key,)
    elif isinstance(key, (list, tuple)) and key and all(isinstance(k, str) and k for k in key):
        keys = tuple(dict.fromkeys(key))
    else:
        raise TypeError('key must be None, a non-empty string or a non-empty list/tuple of strings')
    if predicate is not None and not callable(predicate):
        raise TypeError('predicate must be callable or None')
    if not keys and predicate is None:
        return lambda a, b: True
    values = {}
    # Retain references alongside cached values so object identities cannot be reused.
    def read(x):
        token = id(x)
        if token not in values:
            values[token] = (x, tuple(dict_value(x, k) for k in keys))
        return values[token][1]
    def compatible(a, b):
        for x in a:
            for y in b:
                if keys:
                    vx, vy = read(x), read(y)
                    if any(u is None or v is None or u != v for u, v in zip(vx, vy)):
                        return False
                if predicate is not None and not bool(predicate(x, y)):
                    return False
        return True
    return compatible


def semantic_paths(routes, edges, compatible):
    """Split ordered paths at incompatible fragments, including cyclic joins."""
    for ids, vertices in routes:
        runs = []
        for i in ids:
            edge = edges[i]
            if runs and compatible(runs[-1], [edge]):
                runs[-1].append(edge)
            else:
                runs.append([edge])
        if len(runs) > 1 and vertices[0] == vertices[-1] and compatible(runs[-1], runs[0]):
            runs[0] = runs.pop() + runs[0]
        yield from runs


def semantic_connected_groups(items, adjacent, compatible):
    """Connected groups with complete-link semantic compatibility.

    A geometric adjacency link between groups is sufficient, whereas every
    cross-pair must satisfy the semantic criterion. Greedy, deterministic.
    """
    links = [set() for _ in items]
    for i, a in enumerate(items):
        for j in range(i):
            if compatible([a], [items[j]]) and adjacent(a, items[j]):
                links[i].add(j)
                links[j].add(i)
    owner = list(range(len(items)))
    members = {i: [i] for i in range(len(items))}
    # A rejected semantic cross-pair remains rejected as groups grow, so
    # a single pass over adjacency links suffices for symmetric predicates.
    for i, neighbors in enumerate(links):
        for j in sorted(neighbors):
            if j <= i:
                continue
            a, b = owner[i], owner[j]
            if a == b:
                continue
            if not compatible([items[k] for k in members[a]], [items[k] for k in members[b]]):
                continue
            for k in members[b]:
                owner[k] = a
            members[a].extend(members.pop(b))
    return [[items[k] for k in sorted(g)] for g in members.values()]


def MaximalCells(topology,key=None,predicate=None,transferDictionaries=False,tolerance=0.0001,silent=False, lineage=None):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common,BRepAlgoAPI_Fuse
    compatible = semantic_compatibility(key, predicate)
    entries=[(shape(c),[c]) for c in parts(topology,'Cell')]
    def boolean(cls,a,b):
        op=cls()
        op.SetArguments(T._make_toptools_list([a]))
        op.SetTools(T._make_toptools_list([b]))
        op.SetNonDestructive(True)
        op.SetFuzzyValue(tolerance)
        op.Build()
        return op
    i=0
    while i<len(entries):
        a,sa=entries[i]; changed=False
        for j in range(i+1,len(entries)):
            b,sb=entries[j]
            if not compatible(sa, sb): continue
            try:
                # Require positive shared face area, not merely a point/edge contact.
                common=boolean(BRepAlgoAPI_Common,a,b)
                if not common.IsDone(): continue
                cs=common.Shape()
                if T._iter_occ_subshapes_unique(cs,T.TopAbs_SOLID): continue
                # Solid common often omits lower-dimensional contact; compare faces.
                touching=False
                for f in T._iter_occ_subshapes_unique(a,T.TopAbs_FACE):
                    for h in T._iter_occ_subshapes_unique(b,T.TopAbs_FACE):
                        if f.IsSame(h) and mass(f,2)>tolerance*tolerance: touching=True; break
                        op=boolean(BRepAlgoAPI_Common,f,h)
                        if op.IsDone() and mass(op.Shape(),2)>tolerance*tolerance: touching=True; break
                    if touching: break
                if not touching: continue
                fuse=boolean(BRepAlgoAPI_Fuse,a,b)
                if not fuse.IsDone(): continue
                s=fuse.Shape(); solids=T._iter_occ_subshapes_unique(s,T.TopAbs_SOLID)
                if len(solids)!=1 or not T.BRepCheck_Analyzer(solids[0]).IsValid(): continue
                s=solids[0]; expected=mass(a,3)+mass(b,3)
                if abs(mass(s,3)-expected)>max(tolerance*expected**(2/3),expected*1e-9): continue
                s, _ = clean_domain(s,tolerance,0.1,silent)
                entries[i]=(s,sa+sb); del entries[j]; changed=True; break
            except Exception: continue
        i=0 if changed else i+1
    out=[]
    for s,g in entries:
        if len(g)>1:
            append_aggregate(out, wrap(s,g,transferDictionaries), g, lineage)
        else:
            s, changed=clean_domain(s,tolerance,0.1,silent)
            append_aggregate(out, wrap(s,g,transferDictionaries) if changed else g[0], g, lineage)
    return out


def MinimalVertices(topology,angularTolerance=0.1,tolerance=0.0001,silent=False):
    es=parts(topology,'Edge'); vs=parts(topology,'Vertex'); points,ends,adj=network(es,tolerance)
    significant=[]
    for i,p in enumerate(points):
        inc=adj[i]
        try: smooth=len(inc)==2 and inc[0]!=inc[1] and edge_continuity(es[inc[0]],es[inc[1]],math.radians(angularTolerance),tolerance,'G1')
        except Exception: smooth=False
        if not smooth: significant.append(p)
    from OCC.Core.BRep import BRep_Tool
    return [v for v in vs if (lambda p: not any(p.Distance(q)<=tolerance for q in points) or any(p.Distance(q)<=tolerance for q in significant))(BRep_Tool.Pnt(T.topods_Vertex(shape(v))))]


def Features(topology,angularTolerance=0.1,tolerance=0.0001,silent=False):
    es=parts(topology,'Edge'); fs=parts(topology,'Face'); out={k:[] for k in ('boundaryEdges','nonManifoldEdges','smoothEdges','creases','openingBoundaries','isolatedEdges','featureVertices','ridges','valleys','eaves','corners','convexEdges','concaveEdges')}
    incidence=defaultdict(list)
    for f in fs:
        for e in T._iter_occ_subshapes_unique(shape(f),T.TopAbs_EDGE): incidence[hash(e)].append(f)
        from OCC.Core.BRepTools import breptools
        outer=breptools.OuterWire(T.topods_Face(shape(f)))
        for w in T._iter_occ_subshapes_unique(shape(f),T.TopAbs_WIRE):
            if not w.IsSame(outer): out['openingBoundaries'].extend(T.Topology.ByOcctShape(e) for e in T._iter_occ_subshapes_unique(w,T.TopAbs_EDGE))
    for e in es:
        owners=incidence[hash(shape(e))]; n=len(owners)
        if n==0: out['isolatedEdges'].append(e)
        elif n==1: out['boundaryEdges'].append(e)
        elif n>2: out['nonManifoldEdges'].append(e)
        else:
            try: smooth=face_continuity(*owners,math.radians(angularTolerance),tolerance,'G1')
            except Exception: smooth=False
            out['smoothEdges' if smooth else 'creases'].append(e)
            if not smooth and T._topology_type_name(topology)=='Cell':
                # Signed dihedral requires consistently outward-oriented faces.
                try:
                    from OCC.Core.TopAbs import TopAbs_REVERSED
                    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
                    f,g=owners; occurrence=next(x for x in T._iter_occ_subshapes(shape(f),T.TopAbs_EDGE) if x.IsSame(shape(e)))
                    c=BRepAdaptor_Curve(T.topods_Edge(occurrence)); p=T.gp_Pnt(); tangent=T.gp_Vec(); c.D1((c.FirstParameter()+c.LastParameter())/2,p,tangent)
                    if occurrence.Orientation()==TopAbs_REVERSED: tangent.Reverse()
                    normals=[]
                    for face in (f,g):
                        prop,_=face_props(face,p); n=T.gp_Vec(prop.Normal())
                        if shape(face).Orientation()==TopAbs_REVERSED: n.Reverse()
                        normals.append(n)
                    a,b=normals; signed=a.Crossed(b).Dot(tangent)
                    if abs(signed)>1e-12:
                        convex=signed>0; out['convexEdges' if convex else 'concaveEdges'].append(e)
                        # Z-up architectural heuristic: sloped upward faces, horizontal/vertical eaves.
                        za,zb=a.Z(),b.Z(); inclined=lambda z: 1e-6<z<1-1e-6
                        if inclined(za) and inclined(zb): out['ridges' if convex else 'valleys'].append(e)
                        elif (inclined(za) and abs(zb)<1e-6) or (inclined(zb) and abs(za)<1e-6): out['eaves'].append(e)
                except Exception: pass
    out['featureVertices']=MinimalVertices(topology,angularTolerance,tolerance,silent)
    out['corners']=list(out['featureVertices'])
    out['openingBoundaries']=T._deduplicate_by_identity(out['openingBoundaries'])
    # Architectural labels are only inferred for a single oriented Cell.
    return out


def Canonicalize(topology,tolerance=0.0001,silent=False):
    """Recognize straight spline curves and planar spline surfaces conservatively."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve,BRepAdaptor_Surface
    from OCC.Core.GeomAbs import GeomAbs_Line,GeomAbs_Plane,GeomAbs_BSplineCurve,GeomAbs_BezierCurve,GeomAbs_BSplineSurface,GeomAbs_BezierSurface
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge,BRepBuilderAPI_MakeFace
    from OCC.Core.BRepTools import breptools
    kind=T._topology_type_name(topology); s=shape(topology)
    try:
        if kind=='Edge':
            a=BRepAdaptor_Curve(T.topods_Edge(s)); typ=a.GetType()
            if typ not in (GeomAbs_BSplineCurve,GeomAbs_BezierCurve): return topology
            spline=a.BSpline() if typ==GeomAbs_BSplineCurve else a.Bezier()
            p,q=endpoints(topology); axis=T.gp_Vec(p,q); length=axis.Magnitude()
            if length<=tolerance: return topology
            # All control points lie on the same line and are monotonically ordered.
            # This is conservative for trimmed splines and excludes backtracking.
            positions=[]
            for i in range(1,spline.NbPoles()+1):
                v=T.gp_Vec(p,spline.Pole(i))
                if v.Crossed(axis).Magnitude()/length>tolerance: return topology
                positions.append(v.Dot(axis)/length)
            if any(y<x-tolerance for x,y in zip(positions,positions[1:])): return topology
            candidate=BRepBuilderAPI_MakeEdge(p,q).Edge()
            candidate.Orientation(s.Orientation())
            if T.BRepCheck_Analyzer(candidate).IsValid() and abs(mass(candidate,1)-mass(s,1))<=tolerance: return wrap(candidate,[topology],True)
        elif kind=='Face':
            a=BRepAdaptor_Surface(T.topods_Face(s)); typ=a.GetType()
            if typ in (GeomAbs_BSplineSurface,GeomAbs_BezierSurface):
                from OCC.Core.BRep import BRep_Tool
                from OCC.Core.GeomLib import GeomLib_IsPlanarSurface
                check=GeomLib_IsPlanarSurface(BRep_Tool.Surface(T.topods_Face(s)),tolerance)
                if check.IsPlanar():
                    copied=T.BRepBuilderAPI_Copy(s).Shape(); outer=breptools.OuterWire(T.topods_Face(copied)); mk=BRepBuilderAPI_MakeFace(check.Plan(),outer,True)
                    for w in T._iter_occ_subshapes_unique(copied,T.TopAbs_WIRE):
                        if not w.IsSame(outer): mk.Add(T.topods_Wire(w))
                    if mk.IsDone():
                        candidate=mk.Face(); candidate.Orientation(s.Orientation()); area=mass(s,2)
                        if T.BRepCheck_Analyzer(candidate).IsValid() and len(T._iter_occ_subshapes_unique(candidate,T.TopAbs_WIRE))==len(T._iter_occ_subshapes_unique(s,T.TopAbs_WIRE)) and abs(mass(candidate,2)-area)<=tolerance*max(1,math.sqrt(area)):
                            candidate, _ = clean_domain(candidate,tolerance,0.1,silent)
                            return wrap(candidate,[topology],True)
            fs=T.Topology.MaximalFaces(topology,transferDictionaries=True,tolerance=tolerance,silent=silent)
            return fs[0] if fs else topology
        elif kind=='Wire':
            candidate, changed=clean_domain(s,tolerance,0.1,silent)
            return wrap(candidate,[topology],True) if changed else topology
        elif kind=='Cluster':
            # Do not canonicalize independent members of a shared complex.
            return topology
        elif kind in ('Shell','Cell'):
            candidate, changed=clean_domain(s,tolerance,0.1,silent)
            return wrap(candidate,[topology],True) if changed else topology
        elif kind=='CellComplex':
            # A conformal complex requires shared subdivisions; leave it intact.
            return topology
    except Exception as exc:
        if not silent: print(f'Topology.Canonicalize - Warning: Native conversion failed: {exc}. Retaining input.')
    return topology


def ByMaximalTopologies(topology,preserveTopology=True,tolerance=0.0001,silent=False):
    from .cluster import Cluster
    kind=T._topology_type_name(topology)
    if preserveTopology and kind in ('Cell','Shell'):
        return Canonicalize(topology,tolerance,silent)
    if preserveTopology and kind in ('CellComplex','Cluster'):
        # No general incidence-preserving reconstruction is implemented.
        return topology
    if kind=='Vertex': return topology
    if kind=='Edge': return topology
    if kind=='Wire': return Canonicalize(topology,tolerance,silent)
    if kind=='Face': return Canonicalize(topology,tolerance,silent)
    if parts(topology,'Face'): items=T.Topology.MaximalFaces(topology,tolerance=tolerance,silent=silent)
    else: items=T.Topology.MaximalEdges(topology,tolerance=tolerance,silent=silent)
    if items is None: return None
    if not items: return topology
    return items[0] if len(items)==1 else Cluster.ByTopologies(items)
