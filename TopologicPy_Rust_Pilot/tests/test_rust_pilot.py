"""Run with python -m unittest discover -s tests -v after installing replacements."""
import math
import random
import unittest
from collections import deque
from topologicpy.ComputeBackend import ComputeBackend as Backend
from topologicpy.IFC import IFC, IFCFastTopology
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
        with patch("topologicpy.ComputeBackend.import_module", side_effect=ImportError("missing")):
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

    def test_weighted_stays_python(self):
        g=TGraph.ByEdgeIndexPairs(3,[(0,1),(1,2)],edgeDictionaries=[{"w":2},{"w":3}],ontology=False)
        Backend.Set("python")
        a=TGraph.ClosenessCentrality(g,weightKey="w",key=None,colorKey=None)
        Backend.Set("rust")
        Backend.Statistics(reset=True)
        b=TGraph.ClosenessCentrality(g,weightKey="w",key=None,colorKey=None)
        assert_equal(a,b)
        self.assertEqual(Backend.Statistics(),{})


if __name__=="__main__":
    unittest.main()
