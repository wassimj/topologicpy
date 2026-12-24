# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Engine-independent attributed building thermal multigraph (TPY v0.6).

Zone vertices hold complete operating programs; surface edges hold complete
constructions and geometry. Boundary vertices are explicit. A numerical RC
graph is a compiled representation, not the portable building specification.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from topologicpy.ThermalModel import ThermalModel, _assemble, _atomic_write, _films, _num

_SCHEMA = "TPY_BuildingThermalGraph"
_DERIVED_ZONE_KEYS = {
    "method", "air_node", "radiant_node", "surface_node", "mass_node",
    "radiant_nodes", "solar_nodes", "gain_route", "exposed_area_m2",
    "actual_surface_area_m2", "surface_area_m2", "mass_area_m2",
    "htr_opaque_w_k", "htr_light_w_k",
}
_BOUNDARY = {"outdoors": "boundary:outdoors", "ground": "boundary:ground",
             "adiabatic": "boundary:adiabatic"}


def _clean_zone(zone):
    return {k: copy.deepcopy(v) for k, v in zone.items()
            if k not in _DERIVED_ZONE_KEYS and k != "id"}


def _records(graph):
    nodes = {v["id"]: v for v in graph["nodes"]}
    zones = [{"id": v["id"], **copy.deepcopy(v["record"])}
             for v in graph["nodes"] if v["kind"] == "zone"]
    surfaces = []
    for e in graph["edges"]:
        dest = nodes[e["target"]]
        boundary = "interior" if dest["kind"] == "zone" else dest["boundary"]
        owners = [e["source"], e["target"]] if boundary == "interior" else [e["source"]]
        surfaces.append({"id": e["id"], "owners": owners, "boundary": boundary,
                         **copy.deepcopy(e["record"])})
    return zones, surfaces


class ThermalGraph:
    """Canonical physical thermal graph and engine dispatch (no mandatory external engine)."""

    @staticmethod
    def ByZones(zones, surfaces, **kwargs):
        """Build the canonical graph directly from physical zone and surface records.

        Uses the v0.5 normalizer and its construction/program defaults.
        See ThermalModel.ByZones for accepted options.
        """
        return ThermalGraph.ByThermalModel(ThermalModel.ByZones(zones, surfaces, **kwargs))

    @staticmethod
    def ByEnergyModel(model, **kwargs):
        """Extract canonical physical records from an OpenStudio energy model.

        Uses ThermalModel.ByEnergyModel for extraction and validation.
        """
        return ThermalGraph.ByThermalModel(ThermalModel.ByEnergyModel(model, **kwargs))

    @staticmethod
    def ByThermalModel(model):
        """Convert an unmodified v0.5 native graph. Reject solver-level-only edits.

        Accept a TPY thermal model, dictionary graph, or TGraph understood by
        ThermalModel.ByGraph. Native-only edits cannot be generally inverted to
        physical construction and program records; keep those in the native API.
        """
        m = ThermalModel.ByGraph(model)
        if m["method"] == "Graph":
            raise ValueError("Mixed-order or custom RC graphs have no unique physical inverse in v0.6.")
        nodes = [{"id": z["id"], "kind": "zone", "record": _clean_zone(z)}
                 for z in m["zones"]]
        for b, bid in _BOUNDARY.items():
            if any(s["boundary"] == b for s in m["surfaces"]):
                nodes.append({"id": bid, "kind": "boundary", "boundary": b})
        edges = []
        for s in m["surfaces"]:
            a = s["owners"][0]
            b = s["owners"][1] if s["boundary"] == "interior" else _BOUNDARY[s["boundary"]]
            edges.append({"id": s["id"], "source": a, "target": b, "kind": "surface",
                          "directed": False, "record": {k: copy.deepcopy(v) for k, v in s.items()
                              if k not in ("id", "owners", "boundary")}})
        report = copy.deepcopy(m.get("report", {}))
        report.pop("adaptive_discretization", None)
        graph = {"schema": _SCHEMA, "schema_version": 1, "nodes": nodes, "edges": edges,
                 "metadata": {"schedules": copy.deepcopy(m["schedules"]), "config": copy.deepcopy(m["config"]),
                              "source_report": report, "native_method": m["method"]}}
        ThermalGraph.Validate(graph)
        check = ThermalGraph.NativeModel(graph)
        # Allow graph record order changes, but never quietly discard changes
        # in capacities, conductance, endpoints, boundary state or gain routing.
        for field in ("nodes", "edges"):
            if {r["id"]: r for r in check[field]} != {r["id"]: r for r in m[field]}:
                raise ValueError(f"Native RC {field} differ from physical records. "
                                 "Edit the canonical zone/surface graph instead, or retain the native RC graph.")
        for z, original in zip(check["zones"], m["zones"]):
            for k in _DERIVED_ZONE_KEYS:
                if z.get(k) != original.get(k):
                    raise ValueError(f"Native zone {original['id']} has edited derived field {k}.")
        return graph

    @staticmethod
    def Validate(graph):
        """Validate physical graph identity, incidence and numerical inputs."""
        if not isinstance(graph, dict) or graph.get("schema") != _SCHEMA or graph.get("schema_version") != 1:
            raise ValueError("Expected TPY_BuildingThermalGraph schema version 1.")
        json.dumps(graph, allow_nan=False)
        nodes = {}
        for v in graph["nodes"]:
            k = v["id"]
            if not isinstance(k, str) or not k or k in nodes:
                raise ValueError("Invalid or duplicate vertex ID.")
            nodes[k] = v
            if v["kind"] == "zone":
                if k.startswith("boundary:") or "id" in v["record"]:
                    raise ValueError("Reserved zone ID or ambiguous record identity.")
                z = v["record"]
                if set(z) & _DERIVED_ZONE_KEYS:
                    raise ValueError("Canonical zones cannot store stale RC solver fields.")
                _num(z["floor_area_m2"], "zone area", 1e-9)
                _num(z["volume_m3"], "zone volume", 1e-9)
                if z["conditioning"]["mode"] not in ("conditioned", "reduced", "unconditioned"):
                    raise ValueError("Unknown conditioning mode.")
            elif v["kind"] != "boundary" or _BOUNDARY.get(v.get("boundary")) != k:
                raise ValueError("Invalid boundary vertex.")
        if not any(v["kind"] == "zone" for v in nodes.values()):
            raise ValueError("No zones.")
        seen = set()
        for e in graph["edges"]:
            if not isinstance(e["id"], str) or not e["id"] or e["id"] in seen:
                raise ValueError("Invalid or duplicate surface ID.")
            seen.add(e["id"])
            a,b = e["source"],e["target"]
            if a not in nodes or b not in nodes or a == b or nodes[a]["kind"] != "zone":
                raise ValueError("Invalid surface incidence.")
            if e["kind"] != "surface" or e["directed"]:
                raise ValueError("Canonical surface edges must be undirected.")
            s = e["record"]
            if set(s) & {"id","owners","boundary"}:
                raise ValueError("Surface identity and ownership must come from edge incidence.")
            _num(s["area_m2"], "surface area", 1e-9)
            n = s["normal"]
            if len(n) != 3 or not math.isclose(sum(_num(x, "normal")**2 for x in n), 1., rel_tol=1e-7):
                raise ValueError("Surface normal must be a unit vector.")
            _num(s.get("shade_factor",1.), "shade factor", 0., 1.)
            con = s["construction"]
            if con["kind"] not in ("opaque","glazing","air_boundary"):
                raise ValueError("Unknown construction kind.")
            if con["kind"] != "air_boundary":
                _films(con,s["kind"],"interior" if nodes[b]["kind"]=="zone" else nodes[b]["boundary"])
                _num(con.get("capacity_j_m2k",0.),"areal capacity",0.)
        metadata = graph["metadata"]
        if metadata["native_method"] not in ("5R1C","7R2C","ElementRC"):
            raise ValueError("Invalid native method.")
        for k in ("config","schedules"):
            if not isinstance(metadata[k],dict):
                raise ValueError("Invalid canonical metadata.")
        return {"zones": sum(v["kind"] == "zone" for v in nodes.values()),
                "surfaces": len(seen), "vertices": len(nodes), "valid": True}

    @staticmethod
    def NativeModel(graph, method=None, **physics):
        """Compile physical graph into the unchanged v0.5 native RC solver."""
        ThermalGraph.Validate(graph)
        z,s = _records(graph)
        m = graph["metadata"]
        method = method or m["native_method"]
        if method not in ("5R1C","7R2C","ElementRC"):
            raise ValueError("Unknown native method.")
        cfg = copy.deepcopy(m["config"])
        allowed = {"element_discretization","solar_model","glazing_model","adaptive_time_scale_seconds",
                   "adaptive_max_segments","interior_convection_w_m2k","opaque_solar"}
        if set(physics) - allowed:
            raise ValueError("Unknown compiler options: " + str(sorted(set(physics)-allowed)))
        if method != "ElementRC":
            cfg.update(element_discretization="five_node",solar_model="legacy",interior_convection_w_m2k=3.45)
            cfg.pop("adaptive_time_scale_seconds", None)
            cfg.pop("adaptive_max_segments", None)
        cfg.update(physics)
        cfg["theta"] = .5 if method == "5R1C" else 1.
        if cfg.get("glazing_model")=="angular":
            from topologicpy.ThermalGlazing import normal_properties
            for surface in s:
                if surface["boundary"]=="outdoors" and surface["construction"]["kind"]=="glazing":
                    surface["construction"]["glazing_optics"]=normal_properties(surface["construction"])
        for zone in z:
            zone["method"] = method
        report = copy.deepcopy(m.get("source_report",{}))
        report.pop("adaptive_discretization",None)
        result = _assemble(z,s,copy.deepcopy(m["schedules"]),method,cfg,report)
        ThermalModel.Validate(result)
        return result

    @staticmethod
    def Hash(graph):
        ThermalGraph.Validate(graph)
        return hashlib.sha256(json.dumps(graph,sort_keys=True,separators=(",",":"),
                                         ensure_ascii=False,allow_nan=False).encode()).hexdigest()

    @staticmethod
    def ExportToJSON(graph,path,overwrite=False):
        ThermalGraph.Validate(graph)
        _atomic_write(path,json.dumps(graph,ensure_ascii=False,indent=2,allow_nan=False)+"\n",overwrite)
        return True

    @staticmethod
    def ByJSONPath(path):
        g = json.loads(Path(path).read_text(encoding="utf-8"))
        ThermalGraph.Validate(g)
        return g

    @staticmethod
    def ExportToGraphML(graph,path,overwrite=False):
        """Lossless GraphML; full records available as JSON-valued attributes."""
        import xml.etree.ElementTree as ET
        ThermalGraph.Validate(graph)
        ns="http://graphml.graphdrawing.org/xmlns"
        ET.register_namespace("",ns)
        tag=lambda x:f"{{{ns}}}{x}"
        root=ET.Element(tag("graphml"))
        for key,scope in (("TPY_metadata","graph"),("TPY_record_node","node"),("TPY_record_edge","edge")):
            ET.SubElement(root,tag("key"),{"id":key,"for":scope,"attr.name":key,"attr.type":"string"})
        g=ET.SubElement(root,tag("graph"),{"id":"TPY_BuildingThermalGraph","edgedefault":"undirected"})
        def data(el,key,value):
            ET.SubElement(el,tag("data"),{"key":key}).text=json.dumps(value,ensure_ascii=False,allow_nan=False)
        data(g,"TPY_metadata",graph["metadata"])
        ids={n["id"]:f"n{i}" for i,n in enumerate(graph["nodes"])}
        for n in graph["nodes"]:
            el=ET.SubElement(g,tag("node"),{"id":ids[n["id"]]})
            data(el,"TPY_record_node",n)
        for i,e in enumerate(graph["edges"]):
            el=ET.SubElement(g,tag("edge"),{"id":f"e{i}","source":ids[e["source"]],"target":ids[e["target"]]})
            data(el,"TPY_record_edge",e)
        _atomic_write(path,ET.tostring(root,encoding="unicode")+"\n",overwrite)
        return True

    @staticmethod
    def ByGraphMLPath(path):
        """Read canonical GraphML; reject disagreement between records and incidences."""
        import xml.etree.ElementTree as ET
        ns={"g":"http://graphml.graphdrawing.org/xmlns"}
        g=ET.parse(path).getroot().find("g:graph",ns)
        if g is None or g.get("id")!="TPY_BuildingThermalGraph" or g.get("edgedefault")!="undirected":
            raise ValueError("Expected canonical undirected thermal GraphML.")
        def data(el,key):
            d=el.find(f"g:data[@key='{key}']",ns)
            if d is None:raise ValueError("Missing canonical GraphML record.")
            return json.loads(d.text)
        nodes=[];edges=[];ids={}
        for n in g.findall("g:node",ns):
            r=data(n,"TPY_record_node")
            if n.get("id") in ids:raise ValueError("Duplicate GraphML node ID.")
            ids[n.get("id")]=r["id"];nodes.append(r)
        for e in g.findall("g:edge",ns):
            r=data(e,"TPY_record_edge")
            if any(r[k]!=ids.get(e.get(k)) for k in ("source","target")) or e.get("directed","false")!="false":
                raise ValueError("GraphML incidence mismatch.")
            edges.append(r)
        graph={"schema":_SCHEMA,"schema_version":1,"nodes":nodes,"edges":edges,"metadata":data(g,"TPY_metadata")}
        ThermalGraph.Validate(graph)
        return graph

    @staticmethod
    def Graph(graph,asDictionary=False):
        """Represent the canonical graph as TGraph (with lossless records)."""
        ThermalGraph.Validate(graph)
        if asDictionary:
            return copy.deepcopy(graph)
        from topologicpy.TGraph import TGraph
        idx = {n["id"]: i for i,n in enumerate(graph["nodes"])}
        return TGraph.ByEdgeIndexPairs(len(idx),
            [(idx[e["source"]],idx[e["target"]]) for e in graph["edges"]],
            vertexDictionaries=[{"TPY_record":copy.deepcopy(n)} for n in graph["nodes"]],
            edgeDictionaries=[{"TPY_record":copy.deepcopy(e),"directed":False} for e in graph["edges"]],
            allowParallelEdges=True,allowSelfLoops=False,ontology=False,
            dictionary={"TPY_schema":_SCHEMA,"TPY_schema_version":1,
                        "TPY_thermalGraphMetadata":copy.deepcopy(graph["metadata"])})

    @staticmethod
    def ByGraph(graph):
        if isinstance(graph,dict):
            ThermalGraph.Validate(graph)
            return copy.deepcopy(graph)
        from topologicpy.TGraph import TGraph
        d = TGraph.Dictionary(graph)
        if d.get("TPY_schema") != _SCHEMA:
            raise ValueError("Expected canonical thermal TGraph.")
        vertices = TGraph.Vertices(graph)
        nodes = [copy.deepcopy(v["dictionary"]["TPY_record"]) for v in vertices]
        ids = {v["index"]:n["id"] for v,n in zip(vertices,nodes)}
        edges = []
        for e in TGraph.Edges(graph):
            r = copy.deepcopy(e["dictionary"]["TPY_record"])
            # TGraph may order undirected endpoints arbitrarily; restore side A
            # only when the saved source is still incident, otherwise fail.
            ends = (ids[e["src"]],ids[e["dst"]])
            if r["source"] not in ends:
                raise ValueError("Retargeted surface requires explicit side-A orientation update.")
            r["target"] = ends[1] if ends[0] == r["source"] else ends[0]
            r["directed"] = bool(e["directed"])
            edges.append(r)
        g = {"schema":_SCHEMA,"schema_version":1,"nodes":nodes,"edges":edges,
             "metadata":copy.deepcopy(d["TPY_thermalGraphMetadata"])}
        ThermalGraph.Validate(g)
        return g

    @staticmethod
    def Translate(graph,backend="pybuildingenergy",**kwargs):
        if backend == "native":
            return ThermalGraph.NativeModel(graph,**kwargs)
        if backend != "pybuildingenergy":
            raise ValueError("Unknown backend.")
        from topologicpy.ThermalPyBuildingEnergy import translate
        return translate(graph,**kwargs)

    @staticmethod
    def Run(graph,backend="native",**kwargs):
        if backend == "native":
            method = kwargs.pop("method",None)
            physics = kwargs.pop("physics",{})
            return ThermalModel.Run(ThermalGraph.NativeModel(graph,method,**physics),**kwargs)
        if backend != "pybuildingenergy":
            raise ValueError("Unknown backend.")
        from topologicpy.ThermalPyBuildingEnergy import run
        return run(graph,**kwargs)
