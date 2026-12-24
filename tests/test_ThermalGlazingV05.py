"""V0.5 passive optics, zero shortwave regression and network closure."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from topologicpy.ThermalModel import ThermalModel as T
from topologicpy.ThermalGlazing import normal_properties,angular_properties,diffuse_properties
from topologicpy.ThermalBenchmark import _zone,_weather,_slab,run_analytical

def glazing():
    return {"id":"window","kind":"window","owners":["room"],"area_m2":4.,
            "boundary":"outdoors","normal":[0.,-1.,0.],
            "construction":{"kind":"glazing","name":"Test glazing","u_w_m2k":1.8,
                            "shgc":.55,"capacity_j_m2k":0.}}
def wall():
    return {"id":"wall","kind":"wall","owners":["room"],"area_m2":12.,
            "boundary":"outdoors","normal":[0.,-1.,0.],"construction":_slab()}
class TestGlazing(unittest.TestCase):
    def test_normal_energy_identity(self):
        for u in (.3,1.,1.8,3.4,4.,4.5,6.8):
            for shgc in (0.,.1,.15,.25,.55,.72,.85,1.):
                p=normal_properties({"shgc":shgc,"u_w_m2k":u})
                t,r,a,f=[p[k] for k in ("normal_transmittance","normal_reflectance","normal_absorptance","inward_fraction")]
                self.assertAlmostEqual(t+r+a,1)
                self.assertAlmostEqual(t+a*f,shgc)
                self.assertTrue(all(0<=v<=1 for v in (t,r,a,f)))
    def test_angle_and_diffuse(self):
        for clear in (False,True):
            c=np.linspace(0,1,721)
            t,r,a=angular_properties(c,.65,.15,clear)
            np.testing.assert_allclose(t+r+a,1,rtol=0,atol=1e-12)
            self.assertTrue(np.all(np.array([t,r,a])>=0))
            np.testing.assert_allclose([t[0],r[0],a[0]],[0,1,0],atol=1e-12)
            np.testing.assert_allclose([t[-1],r[-1],a[-1]],[.65,.15,.2],atol=1e-12)
            sky,ground=diffuse_properties(0.,.65,.15,clear)
            np.testing.assert_allclose(sky,ground,atol=1e-12)
            for tilt in (-1.,-.5,0.,.5,1.):
                for sector in diffuse_properties(tilt,.65,.15,clear):
                    self.assertAlmostEqual(sum(sector),1)
                    self.assertTrue(all(0<=v<=1 for v in sector))
    def test_explicit(self):
        p=normal_properties({"u_w_m2k":1.8,"shgc":.5,"solar_transmittance":.4,"solar_reflectance":.2,"inward_fraction":.25})
        self.assertAlmostEqual(p["inward_fraction"],.25)
        with self.assertRaises(ValueError):normal_properties({"u_w_m2k":1.8,"shgc":.5,"solar_transmittance":.6})
        with self.assertRaises(ValueError):normal_properties({"shgc":.5})
    def test_all_methods_zero_solar_and_closure(self):
        for method in ("5R1C","7R2C","ElementRC"):
            with self.subTest(method=method):
                g0=T.ByZones([_zone()],[wall(),glazing()],method=method)
                g1=T.ByZones([_zone()],[wall(),glazing()],method=method,glazingModel="angular")
                z=_weather(48,5.)
                r0=T.Run(g0,weather=z,warmupDays=0,includeDiagnostics=True)
                r1=T.Run(g1,weather=z,warmupDays=0,includeDiagnostics=True)
                for k in ("heating_w","cooling_w"):
                    np.testing.assert_allclose(r0["building"]["series"][k],r1["building"]["series"][k],atol=1e-9)
                for w in z["records"]:w.update(ghi_w_m2=150.,dhi_w_m2=150.)
                r=T.Run(g1,weather=z,warmupDays=0,includeDiagnostics=True)
                b=r["components"]["building_series"]
                self.assertGreater(sum(b["transmitted_solar_w"]),0)
                self.assertGreater(sum(b["inward_absorbed_solar_w"]),0)
                np.testing.assert_allclose(np.array(b["transmitted_solar_w"])+b["inward_absorbed_solar_w"],b["effective_solar_gain_w"],atol=1e-9)
                self.assertLess(max(abs(np.array(b["balance_residual_w"]))),1e-6)
                self.assertLess(max(abs(np.array(b["glazing_optical_balance_residual_w"]))),1e-8)
                with tempfile.TemporaryDirectory() as d:
                    p=Path(d)/"g.json";T.ExportToJSON(g1,p)
                    self.assertEqual(T.ByJSONPath(p),g1)
    def test_like_for_like_diagnostics(self):
        from topologicpy.ThermalValidation import compare_diagnostic
        g=T.ByZones([_zone()],[wall(),glazing()],method="ElementRC",glazingModel="angular")
        w=_weather(24,5.)
        for record in w["records"]:record.update(ghi_w_m2=120.,dhi_w_m2=120.)
        r=T.Run(g,weather=w,warmupDays=0,includeDiagnostics=True)
        b=r["components"]["building_series"]
        ref={"timestamps":r["timestamps"],"by_key":{},"series":{
            "heating_w":r["building"]["series"]["heating_w"],
            "cooling_w":r["building"]["series"]["cooling_w"],
            "transmitted_solar_w":b["transmitted_solar_w"],
            "transmitted_exterior_beam_w":b["transmitted_beam_solar_w"],
            "transmitted_exterior_diffuse_w":b["transmitted_diffuse_solar_w"],
            "window_heat_gain_w":list(np.maximum(0.,np.array(b["effective_solar_gain_w"])+b["glazing_outdoor_transfer_w"])),
            "window_heat_loss_w":list(np.maximum(0.,-np.array(b["effective_solar_gain_w"])-b["glazing_outdoor_transfer_w"]))}}
        result=compare_diagnostic(r,ref,g,"operating_schedules")
        for name in ("transmitted_solar_w","transmitted_beam_solar_w","transmitted_diffuse_solar_w","glazing_net_exchange_w"):
            row=next(x for x in result["components"] if x["metric"]==name)
            self.assertAlmostEqual(row["rmse"],0.)
        self.assertFalse(any(x["metric"]=="effective_solar_gain_w" for x in result["components"]))
    def test_paired_ablation_manifest_and_weather(self):
        import csv,json,zipfile
        from unittest.mock import patch
        from topologicpy.ThermalBenchmark import run_solar_ablation
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=["2001","1","1","1","60","flags"]+["10"]*29
            fp=root/"weather.epw"
            with fp.open("w",newline="") as f:
                wr=csv.writer(f);wr.writerows([["LOCATION","test"]]+[["header"]]*7+[row])
            (root/"model.osm").write_text("placeholder")
            spec={"schema_version":1,"cases":[{"id":"test","model":"model.osm","weather":"weather.epw","input_kind":"osm","edition":"test"}]}
            mf=root/"manifest.json";mf.write_text(json.dumps(spec))
            original=fp.read_bytes();manifests=[]
            def fake_run(path,out,**kwargs):
                spec=json.loads(Path(path).read_text());c=spec["cases"][0]
                with open(c["weather"],newline="") as f:epw=list(csv.reader(f))
                off=epw[8][13]=="0"
                if off:
                    self.assertEqual(epw[8][13:19],["0"]*6)
                    self.assertEqual(epw[8][:13],row[:13])
                    self.assertEqual(epw[8][19:],row[19:])
                manifests.append(spec)
                out=Path(out);out.mkdir();p=out/"fake.zip"
                with zipfile.ZipFile(p,"w"):pass
                rows=[{"case_id":"test","variant":v,"basis":"supply","metric":k,
                       "model_kwh":1 if off else 3,"reference_kwh":2 if off else 5}
                      for v in spec["variants"] for k in ("heating_w","cooling_w")]
                return {"completed":True,"report_zip":str(p),"energyplus_comparison":rows}
            with patch("topologicpy.ThermalBenchmark.run_suite",side_effect=fake_run):
                r=run_solar_ablation(mf,root/"runs",progress=None)
            self.assertTrue(r["completed"])
            self.assertEqual(len(r["delta"]),4)
            self.assertTrue(all(a["delta_error_kwh"]==-1 for a in r["delta"]))
            self.assertEqual(fp.read_bytes(),original)
            self.assertEqual(json.loads(mf.read_text()),spec)
            self.assertEqual(manifests[0]["cases"][0]["model"],manifests[1]["cases"][0]["model"])
    def test_analytical_regression(self):
        self.assertTrue(run_analytical()["passed"])
if __name__=="__main__":unittest.main()
