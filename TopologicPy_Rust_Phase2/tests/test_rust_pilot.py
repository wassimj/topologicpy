"""Run with python -m unittest discover -s tests -v after installing replacements."""
import math
import random
import unittest
from collections import deque
from topologicpy.ComputeBackend import ComputeBackend as Backend
from topologicpy.IFC import IFC, IFCFastTopology, IFCModel
from topologicpy.TGraph import TGraph
from benchmark_cases import grid_graph, tiled_shell, shared_plan, assert_equal


class PythonBaseline(unittest.TestCase):
    def tearDown(self):
        Backend.Set("python")

    def test_default_path(self):
        Backend.Set("python")
        Backend.Statistics(reset=True)
        g = grid_graph(4)
        self.assertEqual(TGraph.Diameter(g), 6)
        self.assertEqual(len(TGraph.MeanDepth(g)), 16)
        mesh = IFCFastTopology._closed_polygon_mesh(tiled_shell(4))
        self.assertEqual(len(mesh["faces"]), 96)
        self.assertEqual(len(mesh["vertices"]), 98)
        coords, rings = IFC._AnalyticalNew_shared_ring_graph(shared_plan(4), 0.0001)
        self.assertEqual(len(coords), 25)
        self.assertEqual(len(rings), 16)
        self.assertEqual(Backend.Statistics(), {})
        with self.assertRaises(ValueError):
            Backend.Set("invalid")

    def test_install_failure_is_atomic(self):
        from unittest.mock import patch
        Backend.Set("python")
        with patch.object(Backend,"_native",None), patch("topologicpy.ComputeBackend.import_module", side_effect=ImportError("missing")):
            with self.assertRaises(ImportError):
                Backend.Set("rust")
        self.assertEqual(Backend.Get(), "python")


class NativeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            Backend.Set("rust")
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        finally:
            Backend.Set("python")

    def tearDown(self):
        Backend.Set("python")

    def compare(self, function, counter):
        Backend.Set("python")
        a = function()
        Backend.Set("rust")
        Backend.Statistics(reset=True)
        b = function()
        assert_equal(a,b)
        self.assertGreater(Backend.Statistics().get(counter,0),0)
        return b

    def test_graph_measures(self):
        for directed in (False, True):
            g = grid_graph(10, directed)
            for mode in ("out","in","all"):
                for function in (
                    lambda: TGraph.MeanDepth(g, mode=mode),
                    lambda: TGraph.Diameter(g, mode=mode),
                    lambda: TGraph.ClosenessCentrality(g, mode=mode, radius=3.5,
                                                      key=None,colorKey=None),
                ):
                    self.compare(function, "tgraph.hop_summaries")
            self.compare(lambda: TGraph.Integration(g,method="hh",key=None,colorKey=None,radius=3.5),
                         "tgraph.hop_summaries")

    def test_cache_isolation(self):
        g = grid_graph(10)
        TGraph.AnalysisContext(g)
        self.compare(lambda: TGraph.MeanDepth(g), "tgraph.hop_summaries")

    def test_disconnected_parallel_self_loop_and_inactive(self):
        g=TGraph.ByEdgeIndexPairs(7,[(0,1),(0,1),(1,1),(1,2),(3,4),(4,5)],
                                  directed=True,allowParallelEdges=True,ontology=False)
        g.RemoveVertex(5)
        for mode in ("out","in","all"):
            self.compare(lambda: TGraph.MeanDepth(g,mode=mode), "tgraph.hop_summaries")
            self.compare(lambda: TGraph.Diameter(g,mode=mode), "tgraph.hop_summaries")

    def test_hop_randomized(self):
        rng=random.Random(42)
        Backend.Set("rust")
        for n in (1,5,40,101):
            rows=[[v for v in range(n) if rng.random()<0.08] for _ in range(n)]
            for radius in (None,0,1.5,4):
                expected=[]
                for source in range(n):
                    seen={source:0}
                    queue=deque([source])
                    while queue:
                        u=queue.popleft()
                        d=seen[u]+1
                        if radius is not None and d>radius: continue
                        for v in rows[u]:
                            if v not in seen:
                                seen[v]=d
                                queue.append(v)
                    expected.append((float(sum(seen.values())), len(seen),float(max(seen.values()))))
                assert_equal(expected,Backend._HopSummaries(rows,radius=radius,maximum=True))

    def test_closed_shell(self):
        for n in (1,5,12):
            faces=tiled_shell(n)
            mesh=self.compare(lambda: IFCFastTopology._closed_polygon_mesh(faces),"ifc.weld_polygons")
            self.assertIsNotNone(mesh)
            self.assertEqual(len(mesh["faces"]),6*n*n)

    def test_precision_fallback(self):
        faces=[[(0.,0.,0.),(1e-7,0.,0.),(0.,1.,0.)]]
        self.compare(lambda: IFCFastTopology._closed_polygon_mesh(faces),"ifc.weld_polygons.precision_fallback")

    def test_shared_ring(self):
        for n in (1,5,12):
            self.compare(lambda: IFC._AnalyticalNew_shared_ring_graph(shared_plan(n),1e-4),"ifc.cluster_roots")
            self.assertGreater(Backend.Statistics().get("ifc.ring_index",0),0)

    def test_ring_holes_and_tjunction(self):
        plan=[
            ([(0.,0.,0.),(2.,0.,0.),(2.,2.,0.),(0.,2.,0.)],[
              [(0.5,0.5,0.),(1.5,0.5,0.),(1.5,1.5,0.),(0.5,1.5,0.)]]),
            ([(0.,0.,0.),(1.,0.,0.),(1.,-1.,0.),(0.,-1.,0.)],[]),
        ]
        self.compare(lambda: IFC._AnalyticalNew_shared_ring_graph(plan,1e-4),"ifc.ring_index")

    def test_weighted_summaries_and_brandes(self):
        pairs=[(0,1),(0,1),(1,2),(0,2),(2,3),(2,4),(4,3)]
        weights=[0.0,0.0,1.25,1.25,2.0,0.5,1.5]
        for directed in (False,True):
            g=TGraph.ByEdgeIndexPairs(6,pairs,edgeDictionaries=[{"w":w} for w in weights],
                                     directed=directed,allowParallelEdges=True,ontology=False)
            for radius in (None,0,1.5,4):
                self.compare(lambda:TGraph.ClosenessCentrality(g,weightKey="w",radius=radius,key=None,colorKey=None),
                             "tgraph.weighted_summaries")
                for weight in (None,"w"):
                    for edges in (False,True):
                        self.compare(lambda:TGraph.BetweennessCentrality(g,weightKey=weight,radius=radius,
                                                    useEdges=edges,key=None,colorKey=None),"tgraph.brandes")

    def test_routing(self):
        g=TGraph.ByEdgeIndexPairs(6,[(0,1),(0,2),(1,3),(2,3),(3,4),(0,4)],
              edgeDictionaries=[{"w":1.0},{"w":0.5},{"w":0.0},{"w":0.5},{"w":2.0},{"w":4.0}],
              vertexDictionaries=[{"vc":0.25} for _ in range(6)],ontology=False)
        for mode in ("out","in","all"):
            for edgeKey in ("hop","w"):
                self.compare(lambda:TGraph.ShortestPathTree(g,0,mode=mode,edgeKey=edgeKey,vertexKey="vc",
                                        includePaths=True,includeEdges=True),"tgraph.route_tree")
                self.compare(lambda:TGraph.ShortestPath(g,0,4,mode=mode,edgeKey=edgeKey,vertexKey="vc",
                                        returnEdges=True,returnCost=True),"tgraph.shortest_path")

    def test_traversal_clustering_and_structure(self):
        g=TGraph.ByEdgeIndexPairs(8,[(0,1),(1,2),(2,0),(2,3),(3,4),(3,4),(4,5),(6,6)],
                                   allowParallelEdges=True,ontology=False)
        for mode in ("in","out","all"):
            self.compare(lambda:TGraph.BreadthFirstSearch(g,0,mode),"tgraph.traversal")
            self.compare(lambda:TGraph.DepthFirstSearch(g,0,mode),"tgraph.traversal")
            self.compare(lambda:TGraph.ConnectedComponents(g,mode=mode),"tgraph.components")
        self.compare(lambda:TGraph.LocalClusteringCoefficient(g,key=None),"tgraph.clustering")
        self.compare(lambda:TGraph._StructuralAnalysis(g),"tgraph.low_link")
        self.compare(lambda:TGraph.BiconnectedComponents(g),"tgraph.low_link")
        self.compare(lambda:[e["index"] for e in TGraph.Bridges(g)],"tgraph.low_link")
        self.compare(lambda:[v["index"] for v in TGraph.CutVertices(g)],"tgraph.low_link")

    def test_spectral_and_accessibility(self):
        for size in (4,9):
            g=grid_graph(size)
            self.compare(lambda:TGraph.PageRank(g,key=None),"tgraph.pagerank")
            self.compare(lambda:TGraph.EigenvectorCentrality(g,key=None),"tgraph.eigenvector")
            self.compare(lambda:TGraph.AccessibilityCentrality(g,step=2,key=None,colorKey=None),"tgraph.accessibility")

    def test_search_network(self):
        g=TGraph.ByEdgeIndexPairs(5,[(0,1),(0,2),(1,3),(2,3),(3,4)],
                                  edgeDictionaries=[{"w":1},{"w":1},{"w":0},{"w":0},{"w":2}],
                                  ontology=False)
        Backend.Set("python")
        adj=TGraph._SearchNetwork(g,"out","w")
        self.compare(lambda:TGraph._SearchDijkstra(adj,0),"tgraph.search_dijkstra")
        self.compare(lambda:TGraph._SearchDijkstra(adj,0,target=4,blockedVertices=[1]),"tgraph.search_dijkstra")
        self.compare(lambda:TGraph.DepthMap(g,source=0,key=None),"tgraph.search_dijkstra")

    def test_flow(self):
        arcs=[dict(src=u,dst=v,capacity=c,cost=w) for u,v,c,w in
              [(0,1,3,2),(0,2,2,0),(1,2,2,0),(1,3,2,1),(2,3,3,3),(1,3,1,2)]]
        for limit in (None,2.5):
            for fn in (TGraph._MaximumFlowEngine,TGraph._MinimumCostFlowEngine):
                self.compare(lambda:fn(list(range(4)),arcs,0,3,maxFlow=limit),"tgraph.flow")

    def test_mst(self):
        g=TGraph.ByEdgeIndexPairs(4,[(0,1),(1,2),(2,3),(0,3),(0,1)],
              edgeDictionaries=[{"weight":2},{"weight":-1},{"weight":0},{"weight":3},{"weight":1}],
              allowParallelEdges=True,ontology=False)
        self.compare(lambda:[(e["src"],e["dst"],e["dictionary"]) for e in TGraph.MinimumSpanningTree(g)._edges],
                     "tgraph.mst")

    def test_exact_angular(self):
        g=TGraph.ByEdgeIndexPairs(5,[(0,1),(1,2),(1,3),(3,4)],
              vertexDictionaries=[dict(x=x,y=y,z=0) for x,y in [(0,0),(1,0),(2,0),(1,1),(2,1)]],
              ontology=False)
        for radius in (None,0,1.5):
            for choice in (False,True):
                self.compare(lambda:TGraph._AngularCentrality(g,choice=choice,radius=radius,
                              key=None,colorKey=None),"tgraph.angular_exact")

    def test_ifc_step_parser(self):
        data=(b"#1=IFCCARTESIANPOINT((1.0,-2.5E-3,3));"
              b"#2=IFCPROPERTYSINGLEVALUE('O''Brien',$,IFCLENGTHMEASURE(4.2),#1);"
              b"#3=IFCFOO(.T.,.F.,.UNKNOWN.,*,#2,());"
              b"#4=IFCFOO(.U.,'\\X2\\03B1\\X0\\');"
              b"#5=IFCFOO(1234567890123456789012345);"
              b"#6=IFCFOO('abc',);"
              b"#2=IFCFOO(7);")
        def parse():
            return [(i,e.type,e.args) for i,e in IFCFastTopology.ParseBytes(data,silent=True).items()]
        self.compare(parse,"ifc.parse_step_args.native_records")
        self.assertGreater(Backend.Statistics().get("ifc.parse_step_args.compatibility_fallback",0),0)

    def test_ifc_transform_and_index(self):
        points=[[0,1],[3,4,5],[-1.0,2.5,4.0],[0,0,0]]
        matrix=[[0.,-1.,0.,100.],[1.,0.,0.,-8.],[0.,0.,1.,3.],[0.,0.,0.,1.]]
        self.compare(lambda:IFCFastTopology._transform_points(points,matrix,0.001),"ifc.transform_points")
        Backend.Set("python")
        entities=IFCFastTopology.ParseBytes(b"#3=IFCFOO(3);#1=IFCFOO(1);#2=IFCBAR(2);",silent=True)
        self.compare(lambda:{k:[e.id for e in v] for k,v in IFC._model_index(IFCModel(entities),"by_type").items()},
                     "ifc.type_index")


if __name__=="__main__":
    unittest.main()
