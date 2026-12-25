# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Engine-independent attributed building thermal multigraph (TPY v0.8.4a).

Zone vertices hold complete operating programs; surface edges hold complete
constructions and geometry. Boundary vertices are explicit. A numerical RC
graph is a compiled representation, not the portable building specification.
"""
from __future__ import annotations

import copy
import datetime as dt
import importlib.metadata
import time
import warnings
import numpy as np
import hashlib
import json
import math
from pathlib import Path

from topologicpy.ThermalModel import ThermalModel, _assemble, _atomic_write, _films, _num, _schedule, _distribution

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
    def ByZones(zones, surfaces, asDictionary=True, positions=None, **kwargs):
        """
        Creates a physical thermal graph from zone and surface records.

        Parameters
        ----------
        zones : list of dict
            Zone records with id, floor_area_m2 and volume_m3. Optional program and conditioning
            entries override the seed defaults.
        surfaces : list of dict
            Surface records with id, owners, area_m2, kind, boundary and normal. Supply each shared
            face once, with both zone IDs in owners. Use outdoors, interior, adiabatic or ground
            for the boundary and an outward normal for the first owner.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is True.
        positions : dict, optional
            Map every zone ID to an XYZ triple in metres or a record with xyz_m. Boundary positions
            are optional. Display coordinates require a TGraph and have no effect on the solution.
            Default is None.
        **kwargs : keyword arguments
            Options accepted by ThermalModel.ByZones, including template, method, schedules and
            constructionOverrides.

        Returns
        -------
        dict or TGraph
            Canonical physical records or a multigraph with one edge per surface.
        """
        physical = ThermalGraph.ByThermalModel(ThermalModel.ByZones(zones, surfaces, **kwargs))
        if asDictionary and positions is None:
            return physical
        return ThermalGraph.Graph(physical, asDictionary=asDictionary, positions=positions)

    @staticmethod
    def ByEnergyModel(model, asDictionary=False, positions=None, **kwargs):
        """
        Creates a physical thermal graph from an assembled OpenStudio model.

        Parameters
        ----------
        model : openstudio.model.Model
            Assembled OpenStudio model with independently controlled thermal zones and supported
            schedules and constructions.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is False.
        positions : dict, optional
            Map every zone ID to an XYZ triple in metres or a record with xyz_m. Boundary positions
            are optional. Display coordinates require a TGraph and have no effect on the solution.
            Default is None.
        **kwargs : keyword arguments
            ThermalModel.ByEnergyModel options including template, method, coupled and hvacPolicy.

        Returns
        -------
        TGraph or dict
            Zones and boundary conditions as vertices, with constructions and geometry on surface
            edges. Use asDictionary=True for the earlier dictionary interface.
        """
        physical = ThermalGraph.ByThermalModel(ThermalModel.ByEnergyModel(model, **kwargs))
        if asDictionary and positions is None:
            return physical
        return ThermalGraph.Graph(physical, asDictionary=asDictionary, positions=positions)

    @staticmethod
    def ByThermalModel(model):
        """
        Recovers a physical graph from a native network that can be recompiled without losing
        edits.

        Parameters
        ----------
        model : TGraph or dict
            Full computational TGraph or native thermal model dictionary.

        Returns
        -------
        dict
            Canonical graph with physical zone and surface records. Mixed networks and edits
            confined to solver nodes or edges have no unique inverse and raise ValueError.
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
        """
        Checks physical graph structure, identifiers, incidence and thermal records.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.

        Returns
        -------
        dict
            Validation status and counts of vertices, zones and surfaces. Invalid records raise an
            exception.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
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
    def Compile(physical, method="ElementRC", **physics):
        """
        Compiles a physical graph into a computational thermal TGraph.

        Parameters
        ----------
        physical : TGraph or dict
            Physical graph of zones, boundaries and surfaces, supplied as a TGraph or canonical
            dictionary.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is 'ElementRC'.
        **physics : keyword arguments
            ThermalGraph.NativeModel options such as sky_model ("isotropic" or "haydavies"),
            element_discretization, solar_model and glazing_model.

        Returns
        -------
        TGraph
            Full RC network with node capacities in J/K, conductances in W/K, boundary records and
            schedules. Pass it directly to ThermalGraph.Simulate.

        Examples
        --------
        >>> physical = ThermalGraph.Standard140Case(600, asDictionary=False)
        >>> network = ThermalGraph.Compile(physical, method="ElementRC")
        """
        model = ThermalGraph.NativeModel(physical, method=method, **physics)
        return ThermalModel.Graph(model, level="thermal")

    @staticmethod
    def Simulate(computational, weather=None, weatherFilePath=None, **kwargs):
        """
        Solves the supplied computational network using its current topology and attributes.

        Parameters
        ----------
        computational : TGraph or dict
            Full thermal network from ThermalGraph.Compile or a native model dictionary. Spatial
            and aggregated views cannot be simulated.
        weather : dict, str or pathlib.Path, optional
            Weather from ThermalModel.ReadEPW or an EPW file path. Supply exactly one weather
            source. Default is None.
        weatherFilePath : str or pathlib.Path, optional
            Path to an EnergyPlus weather file in EPW format. Default is None.
        **kwargs : keyword arguments
            ThermalModel.Run options including timestep in seconds, warmupDays, solver,
            initialTemperatures, includeNodeResults, includeEdgeResults and includeDiagnostics.

        Returns
        -------
        dict
            Native time series, integrated sensible loads, zone summaries and diagnostics. The
            network is read as supplied without recompiling the building.

        Examples
        --------
        >>> physical = ThermalGraph.Standard140Case(600, asDictionary=False)
        >>> network = ThermalGraph.Compile(physical, method="ElementRC")
        >>> result = ThermalGraph.Simulate(network, weather)  # doctest: +SKIP
        """
        from os import PathLike
        if isinstance(weather, (str, PathLike)):
            if weatherFilePath is not None:
                raise ValueError("Supply only one weather source.")
            weatherFilePath, weather = weather, None
        if (weather is None) == (weatherFilePath is None):
            raise ValueError("Supply exactly one weather dictionary or EPW path.")
        if weather is not None and not isinstance(weather, dict):
            raise TypeError("Expected a weather dictionary or EPW path.")
        if isinstance(computational, dict) and computational.get("schema") == _SCHEMA:
            raise ValueError("Use ThermalGraph.Compile before Simulate.")
        model = ThermalModel.ByGraph(computational)
        return ThermalModel.Run(model, weather=weather, weatherFilePath=weatherFilePath, **kwargs)

    @staticmethod
    def NativeModel(graph, method=None, **physics):
        """
        Builds a native computational model from the physical graph.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        method : str, optional
            Choose "5R1C", "7R2C" or "ElementRC". None uses the method stored on the physical
            graph. Default is None.
        **physics : keyword arguments
            Optional formulation, sky_model, element_discretization, solar_model, glazing_model,
            adaptive_time_scale_seconds, adaptive_max_segments, interior_convection_w_m2k and
            opaque_solar overrides.

        Returns
        -------
        dict
            Portable network with solver nodes, edges, schedules and configuration. Use
            ThermalGraph.Compile for a TGraph.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        z,s = _records(graph)
        m = graph["metadata"]
        method = method or m["native_method"]
        if method not in ("5R1C","7R2C","ElementRC"):
            raise ValueError("Unknown native method.")
        cfg = copy.deepcopy(m["config"])
        variant=physics.pop("formulation","native")
        if variant not in ("native","physical_gains","air_storage","eureca_matched"):
            raise ValueError("Unknown thermal formulation")
        if variant!="native" and method=="ElementRC":raise ValueError("Use native for ElementRC")
        if variant=="physical_gains" and method!="5R1C":raise ValueError("Physical gain experiment requires 5R1C")
        if variant=="eureca_matched" and physics:raise ValueError("Matched mode uses original scenario physics")
        sky=physics.pop("sky_model",None)
        if sky is not None and sky not in ("isotropic","haydavies"):raise ValueError("Unknown sky_model")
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
        if variant=="eureca_matched":return _matched_model(graph,method,result)
        if sky is not None:result["config"]["TPY_sky_model"]=sky
        if variant=="physical_gains":result["config"]["TPY_gain_split"]="physical"
        if variant=="air_storage":
            volumes={zone["air_node"]:zone["volume_m3"] for zone in result["zones"]}
            for node in result["nodes"]:
                if node["id"] in volumes:node["capacity_j_k"]=1200.*volumes[node["id"]]
        ThermalModel.Validate(result)
        return result

    @staticmethod
    def Hash(graph):
        """
        Computes the SHA-256 digest of the validated physical graph.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.

        Returns
        -------
        str
            Hexadecimal digest of the canonical JSON records. Display coordinates are excluded.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        return hashlib.sha256(json.dumps(graph,sort_keys=True,separators=(",",":"),
                                         ensure_ascii=False,allow_nan=False).encode()).hexdigest()

    @staticmethod
    def ExportToJSON(graph,path,overwrite=False):
        """
        Writes a canonical physical graph to a UTF-8 JSON file.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        _atomic_write(path,json.dumps(graph,ensure_ascii=False,indent=2,allow_nan=False)+"\n",overwrite)
        return True

    @staticmethod
    def ByJSONPath(path):
        """
        Reads and validates a canonical physical graph from JSON.

        Parameters
        ----------
        path : str or pathlib.Path
            Source file path.

        Returns
        -------
        dict
            Physical graph suitable for ThermalGraph.Graph or ThermalGraph.Compile.
        """
        g = json.loads(Path(path).read_text(encoding="utf-8"))
        ThermalGraph.Validate(g)
        return g

    @staticmethod
    def ExportToGraphML(graph,path,overwrite=False):
        """
        Writes a physical multigraph to GraphML with embedded thermal records.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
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
        """
        Reads a physical graph written by ThermalGraph.ExportToGraphML.

        Parameters
        ----------
        path : str or pathlib.Path
            Source file path.

        Returns
        -------
        dict
            Reconstructed physical graph with its metadata and surface records.
        """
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
    def Graph(graph,asDictionary=False,positions=None):
        """
        Creates a physical TGraph or a copy of its canonical records.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is False.
        positions : dict, optional
            Map every zone ID to an XYZ triple in metres or a record with xyz_m. Boundary positions
            are optional. Display coordinates require a TGraph and have no effect on the solution.
            Default is None.

        Returns
        -------
        TGraph or dict
            Physical graph with optional Cartesian display coordinates. TPY_record holds the
            authoritative record on each vertex and edge.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        if asDictionary:
            if positions is not None:
                raise ValueError("Spatial positions are TGraph display attributes; use asDictionary=False.")
            return copy.deepcopy(graph)
        from topologicpy.TGraph import TGraph
        idx = {n["id"]: i for i,n in enumerate(graph["nodes"])}
        coordinates = {}
        if positions is not None:
            zone_ids = {n["id"] for n in graph["nodes"] if n["kind"]=="zone"}
            if not isinstance(positions,dict) or not zone_ids <= set(positions) or set(positions)-set(idx):
                raise ValueError("positions must provide each zone ID and only canonical node IDs.")
            for key,value in positions.items():
                if isinstance(value,dict):value=value.get("xyz_m")
                try: a=np.asarray(value,dtype=float)
                except (TypeError,ValueError):raise ValueError("Invalid coordinates for "+key) from None
                if a.shape!=(3,) or not np.isfinite(a).all():
                    raise ValueError("Invalid finite xyz coordinates for "+key)
                coordinates[key]=a
            xyz=np.array([coordinates[key] for key in sorted(zone_ids)])
            low=xyz.min(axis=0);high=xyz.max(axis=0);mid=(low+high)/2
            pad=max(1.,float(np.max(high-low))*.12)
            anchors={"boundary:outdoors":[high[0]+pad,mid[1],mid[2]],
                     "boundary:ground":[mid[0],mid[1],low[2]-pad],
                     "boundary:adiabatic":[low[0]-pad,mid[1],mid[2]]}
            for key,point in anchors.items():
                if key in idx:coordinates.setdefault(key,np.asarray(point,float))
        vd=[]
        for n in graph["nodes"]:
            d={"TPY_record":copy.deepcopy(n),"TPY_node_id":n["id"],"TPY_kind":n["kind"]}
            if n["kind"]=="zone":
                rec=n["record"]
                d.update(TPY_name=rec.get("name",n["id"]),TPY_category=rec.get("category","Unclassified"),
                         TPY_floor_area_m2=rec["floor_area_m2"],TPY_volume_m3=rec["volume_m3"])
            else:
                d.update(TPY_name=n["boundary"].title(),TPY_category="Boundary",TPY_symbolic_position=True)
            if n["id"] in coordinates:
                d.update(zip(("x","y","z"),map(float,coordinates[n["id"]])))
            vd.append(d)
        return TGraph.ByEdgeIndexPairs(len(idx),
            [(idx[e["source"]],idx[e["target"]]) for e in graph["edges"]],
            vertexDictionaries=vd,
            edgeDictionaries=[{"TPY_record":copy.deepcopy(e),"directed":False} for e in graph["edges"]],
            allowParallelEdges=True,allowSelfLoops=False,ontology=False,
            dictionary={"TPY_schema":_SCHEMA,"TPY_schema_version":1,
                        "TPY_thermalGraphMetadata":copy.deepcopy(graph["metadata"])})

    @staticmethod
    def Scenario(graph,freeFloating=False,gainAllocation=None):
        """
        Creates a separate physical scenario with optional thermostat and gain changes.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        freeFloating : bool, optional
            Disable ideal heating and cooling in all zones while retaining gains and ventilation.
            Default is False.
        gainAllocation : str, optional
            EUReCA 1C internal gain convention. Choose "physical" or "iso50". None keeps the
            existing setting. Default is None.

        Returns
        -------
        TGraph or dict
            Scenario in the input representation. The source graph is unchanged.
        """
        as_tgraph = not isinstance(graph, dict)
        if as_tgraph:
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        if gainAllocation not in (None,"iso50","physical"):
            raise ValueError("gainAllocation must be iso50 or physical.")
        g=copy.deepcopy(graph)
        if freeFloating:
            for node in g["nodes"]:
                if node["kind"]=="zone":
                    z=node["record"]
                    z["conditioning"]["mode"]="unconditioned"
                    for key in ("heating_schedule","cooling_schedule","max_heating_w","max_cooling_w"):
                        z.pop(key,None)
            g["metadata"]["config"]["TPY_free_floating_scenario"]=True
        if gainAllocation is not None:
            g["metadata"]["config"]["TPY_eureca_5r1c_gain_allocation"]=gainAllocation
        ThermalGraph.Validate(g)
        return ThermalGraph.Graph(g) if as_tgraph else g

    @staticmethod
    def ByGraph(graph):
        """
        Recovers the canonical dictionary from a physical graph.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.

        Returns
        -------
        dict
            Validated physical records using surface incidence and the original side-A orientation.
        """
        if isinstance(graph,dict):
            ThermalGraph.Validate(graph)
            return copy.deepcopy(graph)
        from topologicpy.TGraph import TGraph
        if not isinstance(graph, TGraph):
            raise TypeError("Expected a physical TGraph or canonical dictionary.")
        d = TGraph.Dictionary(graph)
        if not isinstance(d, dict) or d.get("TPY_schema") != _SCHEMA:
            raise ValueError("Expected a physical ThermalGraph TGraph with zone and surface records.")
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
    def IndependentGraph(graph,zoneIDs=None):
        """
        Creates an uncoupled scenario for selected zones.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        zoneIDs : iterable of str, optional
            Zone IDs to retain. None includes all zones. Cut opaque partitions retain half their
            original construction as an adiabatic surface. Default is None.

        Returns
        -------
        TGraph or dict
            Independent model in the input representation. Retained zones keep shared surface
            records with interzone conduction disabled.
        """
        as_tgraph = not isinstance(graph, dict)
        if as_tgraph:
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        g=copy.deepcopy(graph)
        all_zones={v["id"] for v in g["nodes"] if v["kind"]=="zone"}
        chosen=all_zones if zoneIDs is None else set(zoneIDs)
        if not chosen or not chosen<=all_zones:raise ValueError("zoneIDs must select existing zones.")
        if chosen!=all_zones:
            vertices={v["id"]:v for v in g["nodes"]}
            edges=[]
            for e in g["edges"]:
                a,b=e["source"],e["target"]
                if vertices[b]["kind"]=="boundary":
                    if a in chosen:edges.append(e)
                    continue
                if a in chosen and b in chosen:edges.append(e);continue
                if a not in chosen and b not in chosen:continue
                record=e["record"];con=record["construction"]
                if con["kind"]!="opaque" or record["kind"]=="opening":
                    raise ValueError("Cannot project a nonopaque/open shared partition: "+e["id"])
                reverse=b in chosen
                if reverse:
                    record["normal"]=[-v for v in record["normal"]]
                    con["layers"]=list(reversed(con.get("layers",[])))
                for key in ("resistance_m2k_w","capacity_j_m2k"):
                    if key in con:con[key]*=.5
                for layer in con.get("layers",[]):
                    for key in ("thickness_m","resistance_m2k_w","capacity_j_m2k"):
                        if key in layer:layer[key]*=.5
                record["TPY_independent_projection"]={"source_surface":e["id"],"original_owners":[a,b],"half_construction":True}
                e["source"]=b if reverse else a;e["target"]=_BOUNDARY["adiabatic"]
                edges.append(e)
            boundary_ids={e["target"] for e in edges if e["target"].startswith("boundary:")}
            g["nodes"]=[v for v in g["nodes"] if v["id"] in chosen or v["id"] in boundary_ids]
            if _BOUNDARY["adiabatic"] in boundary_ids and not any(v["id"]==_BOUNDARY["adiabatic"] for v in g["nodes"]):
                g["nodes"].append({"id":_BOUNDARY["adiabatic"],"kind":"boundary","boundary":"adiabatic"})
            g["edges"]=edges
        g["metadata"]["config"]["coupled"]=False
        g["metadata"]["scenario"]={"kind":"independent_zones","zone_ids":sorted(chosen),
            "source_graph_sha256":ThermalGraph.Hash(graph),
            "description":"Shared construction mass retained; interzone conduction disabled."}
        ThermalGraph.Validate(g)
        return ThermalGraph.Graph(g) if as_tgraph else g

    @staticmethod
    def Passive2CScenario(graph):
        """
        Enables the experimental passive film split on an independent EUReCA 2C scenario.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.

        Returns
        -------
        TGraph or dict
            Modified scenario for diagnosis. Exclude it from independent reference comparisons.
        """
        as_tgraph = not isinstance(graph, dict)
        if as_tgraph:
            graph = ThermalGraph.ByGraph(graph)
        ThermalGraph.Validate(graph)
        if graph["metadata"]["config"].get("coupled",True):
            raise ValueError("Use IndependentGraph first")
        clone=copy.deepcopy(graph)
        clone["metadata"]["config"]["TPY_2C_passive_split"]=True
        return ThermalGraph.Graph(clone) if as_tgraph else clone

    @staticmethod
    def AuditTranslation(package,diagnose=False):
        """
        Checks the parameters of every zone in a translated EUReCA model.

        Parameters
        ----------
        package : dict
            Engine input package returned by ThermalGraph.Translate.
        diagnose : bool, optional
            For rejected EUReCA 2C zones, repeat parameter checks with selected surfaces removed to
            isolate the cause. Default is False.

        Returns
        -------
        dict
            Per-zone parameters or failure messages, counts and optional diagnostic variants.
        """
        if package.get("schema")!="TPY_EUReCATranslation":raise ValueError("AuditTranslation currently supports EUReCA packages.")
        engine=_eureca_engine();method=package["method"];cfg=package["config"]
        rows=[]
        def one(entry):
            try:
                _,params,_,_,_= _eureca_zone(entry,cfg,method,engine)
                return {"valid":True,"parameters":params,"error":None}
            except _EurecaParameterError as exc:
                return {"valid":False,"parameters":exc.parameters,"parameter_diagnostics":exc.diagnostics,"error":str(exc)}
            except (ValueError,ArithmeticError,TypeError,AttributeError,np.linalg.LinAlgError) as exc:
                return {"valid":False,"parameters":None,"error":str(exc)}
        for entry in package["zones"]:
            z=entry["zone"];row={"zone_id":z["id"],"zone_name":z.get("name",z["id"]),
                                 "category":z.get("category"),"floor_area_m2":z["floor_area_m2"],**one(entry)}
            if diagnose and method=="7R2C" and not row["valid"]:
                ss=entry["surfaces"]
                variants={"without_ground":[s for s in ss if s["boundary"]!="ground"],
                          "without_glazing":[s for s in ss if s["construction"]["kind"]!="glazing"],
                          "ground_only":[s for s in ss if s["boundary"]!="outdoors"]}
                row["diagnostic_variants"]={}
                for name,selected in variants.items():
                    if len(selected)==len(ss) or not any(s["boundary"] in ("outdoors","ground") and s["construction"]["kind"]=="opaque" for s in selected):
                        continue
                    trial=one({**entry,"surfaces":selected})
                    row["diagnostic_variants"][name]={**trial,"removed_surface_ids":[s["id"] for s in ss if s not in selected],
                        "diagnostic_only":True}
            rows.append(row)
        return {"valid":all(r["valid"] for r in rows),"zones":rows,
                "passed":sum(r["valid"] for r in rows),"failed":sum(not r["valid"] for r in rows),
                "diagnostic_only_note":"Ablations remove physical surfaces solely to isolate the parameter failure; never simulate them as the real building."}

    @staticmethod
    def Backends():
        """
        Checks the availability of simulation engines without importing them.

        Returns
        -------
        dict
            Engine names mapped to availability, methods and installed versions where applicable.
        """
        out={"native":{"available":True,"methods":["5R1C","7R2C","ElementRC"]}}
        for name,dist,methods in (("eureca","eureca",["5R1C","7R2C"]),("pybuildingenergy","pybuildingenergy",["ISO52016"])):
            try:version=importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:version=None
            out[name]={"available":version is not None,"version":version,"methods":methods}
        return out

    @staticmethod
    def Translate(graph,backend="pybuildingenergy",**kwargs):
        """
        Converts the physical graph into inputs for the selected simulation engine.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        backend : str, optional
            Simulation engine. Choose "native", "pybuildingenergy" or "eureca". Default is
            'pybuildingenergy'.
        **kwargs : keyword arguments
            NativeModel compiler options or external inputs including weatherFilePath and holidays.
            EUReCA accepts method. pyBuildingEnergy also accepts groundPerimeterM,
            groundWallThicknessM, includeSolar, includeGains and includeVentilation.

        Returns
        -------
        dict
            Native network or external engine package. Unsupported native film, optical and shading
            inputs raise ValueError for external engines.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        backend=backend.lower()
        if backend=="native":return ThermalGraph.NativeModel(graph,**kwargs)
        if backend in ("pybuildingenergy","eureca") and any(
            any(k in e["record"].get("construction",{}) for k in ("TPY_recess_m","TPY_g_table","TPY_films","TPY_sky_deficit_k"))
            for e in graph["edges"]):
            raise ValueError("Explicit native optical, shading or film inputs require an independent engine-specific translation.")
        if backend=="pybuildingenergy":return _pbe_translate(graph,**kwargs)
        if backend=="eureca":return _eureca_translate(graph,**kwargs)
        raise ValueError("Unknown backend: "+backend)

    @staticmethod
    def ExportTranslation(package,path,overwrite=False):
        """
        Writes an engine input package and its mappings to JSON.

        Parameters
        ----------
        package : dict
            Engine input package returned by ThermalGraph.Translate.
        path : str or pathlib.Path
            Destination file path.
        overwrite : bool, optional
            Allow replacement of existing output files. Default is False.

        Returns
        -------
        bool
            True after the file is written.
        """
        return _export_translation(package,path,overwrite)

    @staticmethod
    def RunTranslation(package,**kwargs):
        """
        Executes a prepared pyBuildingEnergy or EUReCA input package.

        Parameters
        ----------
        package : dict
            Engine input package returned by ThermalGraph.Translate.
        **kwargs : keyword arguments
            Optional verifyForcings flag and progress callback for the selected engine.

        Returns
        -------
        dict
            Normalised building and zone outputs with forcing checks and engine metadata.
        """
        schema=package.get("schema")
        if schema=="TPY_PyBuildingEnergyTranslation":return _pbe_run_translation(package,**kwargs)
        if schema=="TPY_EUReCATranslation":return _eureca_run_translation(package,**kwargs)
        raise ValueError("Unknown translation schema.")

    @staticmethod
    def Run(graph,backend="native",**kwargs):
        """
        Compiles and runs a physical graph with the selected engine.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        backend : str, optional
            Simulation engine. Choose "native", "pybuildingenergy" or "eureca". Default is
            'native'.
        **kwargs : keyword arguments
            Native method, physics dictionary and ThermalModel.Run weather and output options, or
            external translation options including weatherFilePath, progress and verifyForcings.

        Returns
        -------
        dict
            Engine results. Use ThermalGraph.Simulate when the input is already a computational
            graph.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        backend=backend.lower()
        if backend=="native":
            method=kwargs.pop("method",None);physics=kwargs.pop("physics",{})
            return ThermalModel.Run(ThermalGraph.NativeModel(graph,method,**physics),**kwargs)
        progress=kwargs.pop("progress",None);verify=kwargs.pop("verifyForcings",True)
        return ThermalGraph.RunTranslation(ThermalGraph.Translate(graph,backend,**kwargs),
                                           verifyForcings=verify,progress=progress)

    @staticmethod
    def RunAnnual(graph,backend="native",**kwargs):
        """
        Runs an hourly annual benchmark on a shared 2009 calendar.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        backend : str, optional
            Simulation engine. Choose "native", "pybuildingenergy" or "eureca". Default is
            'native'.
        **kwargs : keyword arguments
            Supply weatherFilePath and optional holidays. Native runs also accept method, physics,
            solver and repeatDecember. External engines use ThermalGraph.Run options.

        Returns
        -------
        dict
            Annual loads, hourly records and identifiers used to compare matching runs.
        """
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        if backend.lower()=="native":return _native_annual(graph,**kwargs)
        return ThermalGraph.Run(graph,backend,**kwargs)

    @staticmethod
    def ValidationCases():
        """
        Creates four reusable physical models for comparative simulations.

        Returns
        -------
        dict
            Canonical dictionaries keyed by light, heavy, pair and stack.
        """
        out={}
        for name,n,stack,cap in [("light",1,False,40000.),("heavy",1,False,220000.),
                                 ("pair",2,False,120000.),("stack",3,True,120000.)]:
            zones=[];surfaces=[]
            opaque=dict(name=name,kind="opaque",resistance_m2k_w=3.,capacity_j_m2k=cap,layers=[],solar_absorptance=.6)
            glass=dict(name="Window",kind="glazing",u_w_m2k=1.6,shgc=.55,capacity_j_m2k=0.)
            def face(label,area,kind,normal,other=None):
                surfaces.append(dict(id=zid+"_"+label,owners=[zid,other] if other else [zid],area_m2=area,
                    kind=kind,boundary="interior" if other else "outdoors",normal=normal,
                    construction=copy.deepcopy(glass if kind=="window" else opaque)))
            for i in range(n):
                zid="Z"+str(i+1)
                zones.append(dict(id=zid,name=zid,category="ClosedOffice",floor_area_m2=30.,volume_m3=90.,
                    conditioning=dict(mode="conditioned",heating=20.-i,cooling=25.+i),
                    program=dict(ventilation=dict(per_zone=.0125))))
                face("south",14.,"wall",[0.,-1.,0.])
                face("glass",4.,"window",[0.,-1.,0.])
                face("north",18.,"wall",[0.,1.,0.])
                if stack or i==0:face("west",15.,"wall",[-1.,0.,0.])
                if stack or i==n-1:face("east",15.,"wall",[1.,0.,0.])
                if not stack or i==0:face("base",30.,"floor",[0.,0.,-1.])
                if not stack or i==n-1:face("roof",30.,"roof",[0.,0.,1.])
                if i<n-1:face("shared",30. if stack else 15.,"floor" if stack else "wall",
                              [0.,0.,1.] if stack else [1.,0.,0.],"Z"+str(i+2))
            out[name]=ThermalGraph.ByThermalModel(ThermalModel.ByZones(zones,surfaces,method="ElementRC",glazingModel="angular"))
        return out

    @staticmethod
    def BenchmarkAnnual(graph, weatherFilePath, method="ElementRC", holidays=None, keepHourly=False,
                        progress=None, nativeFirst=True, cacheFolder=None, refresh=False):
        """
        Runs a paired annual comparison with pyBuildingEnergy 2.5.0.

        Parameters
        ----------
        graph : TGraph or dict
            Physical graph with zone vertices and surface edges, or its canonical dictionary.
        weatherFilePath : str or pathlib.Path
            Path to a complete hourly EPW for a non-leap year.
        method : str, optional
            Native model to compile. Choose "5R1C", "7R2C" or "ElementRC". Default is 'ElementRC'.
        holidays : iterable of str, optional
            Holiday dates as YYYY-MM-DD or recurring MM-DD values for schedule selection. Default
            is None.
        keepHourly : bool, optional
            Include the two hourly engine outputs in the report. Default is False.
        progress : callable, optional
            Callback receiving progress messages, for example print. Default is None.
        nativeFirst : bool, optional
            Run TopologicPy before pyBuildingEnergy. Default is True.
        cacheFolder : str or pathlib.Path, optional
            Directory for complete per-engine results. None disables caching. A cache hit reports
            the original timing. Default is None.
        refresh : bool, optional
            Recompute the runs even when matching cached results exist. Default is False.

        Returns
        -------
        dict
            Monthly totals, errors, workflow timings, forcing audit, warnings and optional hourly
            results. Completed runs may be cached separately.
        """
        # Cache only complete normalised engine results. No pickle or solver state.
        if not isinstance(graph, dict):
            graph = ThermalGraph.ByGraph(graph)
        import threading, tempfile, os, gzip, re, platform
        holidays=sorted(set(holidays or []))
        def fingerprint(name):
            files=["ThermalGraph.py","ThermalGlazing.py","ThermalModel.py"]
            deps=["numpy","scipy"]+([] if name=="native" else ["pybuildingenergy","pandas","pvlib"])
            spec=dict(schema=1,graph=key,weather=sha,holidays=holidays,engine=name,
                method=method if name=="native" else "ISO52016",python=platform.python_version(),
                packages={k:importlib.metadata.version(k) for k in deps},
                code={k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in files})
            return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        def persist(path,token,data):
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:tmp=Path(f.name)
                with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=2) as f:
                    json.dump(dict(key=token,result=data),f,allow_nan=False,separators=(",",":"))
                os.replace(tmp,path)
            finally:
                if tmp:tmp.unlink(missing_ok=True)
        def eta(message):
            match=re.search(r"(\d+)/(\d+)",str(message))
            if match:
                i,n=map(int,match.groups())
                now=time.perf_counter()
                if not first:first.append((i,now))
                count=i-first[0][0]
                if count>0:
                    remaining=(now-first[0][1])*(n-i)/count
                    message+=f" | elapsed {(now-start)/60:.1f} min | estimated remaining {remaining/60:.1f} min"
            progress(message)
        try:
            import psutil
            rss=psutil.Process().memory_info
        except ImportError:
            rss=None
        if method not in ("ElementRC","5R1C","7R2C"):raise ValueError("Unknown method")
        key=ThermalGraph.Hash(graph)
        path=Path(weatherFilePath).resolve()
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        results={};timing={}
        for name in (("native","pybuildingenergy") if nativeFirst else ("pybuildingenergy","native")):
            first=[]
            if progress:progress(name)
            if cacheFolder is not None:
                folder=Path(cacheFolder).expanduser().resolve()
                folder.mkdir(parents=True,exist_ok=True)
                token=fingerprint(name)
                path_cache=folder/(name+"_"+token+".json.gz")
                if path_cache.exists() and not refresh:
                    with gzip.open(path_cache,"rt",encoding="utf-8") as fh:entry=json.load(fh)
                    item=entry["result"]
                    if (entry["key"]!=token or item["backend"]!=name or item["weather_sha256"]!=sha
                        or item["holidays"]!=holidays or item.get("canonical_sha256",item["model_hash"])!=key
                        or len(item["timestamps"])!=8760 or item["method"]!=(method if name=="native" else "ISO52016")
                        or (name!="native" and not item["forcing_audit_pass"])):
                        raise ValueError("Invalid cached result. Inspect the file or use refresh=True.")
                    results[name]=item
                    timing[name]=dict(cached=True,original_engine_call_seconds=item["timing"]["engine_call_seconds"])
                    if progress:progress("Reused "+str(path_cache))
                    continue
            stop=threading.Event()
            samples=[rss().rss] if rss else []
            def monitor():
                while not stop.wait(.02):samples.append(rss().rss)
            if rss:
                worker=threading.Thread(target=monitor,daemon=True)
                worker.start()
            start=time.perf_counter()
            try:
                result=ThermalGraph.RunAnnual(graph,backend=name,weatherFilePath=path,holidays=holidays,
                    **(dict(method=method,repeatDecember=True) if name=="native" else {"progress":eta if progress else None}))
            finally:
                elapsed=time.perf_counter()-start
                stop.set()
                if rss:worker.join();samples.append(rss().rss)
            if result["weather_sha256"]!=sha or ThermalGraph.Hash(graph)!=key:
                raise ValueError("Inputs changed during annual comparison")
            if cacheFolder is not None:
                persist(path_cache,token,result)
                if progress:progress("Saved "+str(path_cache))
            results[name]=result
            timing[name]=dict(result["timing"],wall_s=elapsed,cached=False,
                peak_process_mib=max(samples)/1048576 if rss else None,
                rss_growth_mib=(max(samples)-samples[0])/1048576 if rss else None)
        a,b=results["native"],results["pybuildingenergy"]
        metrics=ThermalGraph.Compare(a,b)
        if len(metrics)!=2+5*len(a["zones"]):raise ValueError("Incomplete comparison metrics")
        months=np.array([int(t[5:7]) for t in a["timestamps"]])
        monthly=[]
        for k in ("heating_w","cooling_w"):
            x,y=[np.asarray(r["building"]["series"][k]) for r in (a,b)]
            for mo in range(1,13):
                xx,yy=x[months==mo],y[months==mo]
                monthly.append(dict(month=mo,metric=k,native_kwh=float(xx.sum()/1000),
                    reference_kwh=float(yy.sum()/1000),bias_w=float((xx-yy).mean()),
                    native_only_hours=int(((xx>1)&(yy<=1)).sum()),reference_only_hours=int(((yy>1)&(xx<=1)).sum())))
        report=dict(schema="TPY_AnnualComparison_083",graph=key,weather=sha,method=method,
            version=b["engine_version"],metrics=metrics,monthly=monthly,timing=timing,
            warnings=b["engine_warnings"],audit=b["forcing_audit"],differences=b["translation_differences"],
            diagnostics=a["solver_diagnostics"],holidays=a["holidays"],native_first=nativeFirst)
        if keepHourly:report["hourly"]=results
        return report


    @staticmethod
    def Standard140Case(case, asDictionary=True, positions=None):
        """
        Builds one annual thermal fabric test case for ASHRAE Standard 140.

        Parameters
        ----------
        case : int
            One of the 21 annual thermal fabric cases. Supported numbers are 600, 610, 620, 630,
            640, 650, 660, 670, 680, 685, 695, 900, 910, 920, 930, 940, 950, 960, 980, 985 and 995.
        asDictionary : bool, optional
            Return a portable dictionary when True or a TGraph when False. Default is True.
        positions : dict, optional
            Map every zone ID to an XYZ triple in metres or a record with xyz_m. Boundary positions
            are optional. Display coordinates require a TGraph and have no effect on the solution.
            Default is None.

        Returns
        -------
        dict or TGraph
            Physical model with the convective film option and angular glazing. The caller supplies
            the weather when running the simulation.
        """
        if type(case) is not int or case not in _FABRIC_CASES:
            raise ValueError("Expected an annual fabric case number")
        physical = ThermalGraph.ByThermalModel(_fabric_model(case))
        if asDictionary and positions is None:
            return physical
        return ThermalGraph.Graph(physical, asDictionary=asDictionary, positions=positions)

    @staticmethod
    def Standard140Score(annual, limits=None):
        """
        Grades the two annual thermal fabric groups using signed differences and inclusive bounds.

        Parameters
        ----------
        annual : dict
            All 21 integer case IDs mapped to heat and cool values in MWh. Use unrounded annual
            loads.
        limits : iterable of dict, optional
            Verified Annex A3 rows with test, metric, lower and upper fields in MWh. Omit to
            calculate differences without grading them. Default is None.

        Returns
        -------
        dict
            Forty individual checks and two group decisions. Without limits, the status is
            UNVERIFIED. Other test groups are outside this assessment.
        """
        if set(annual)!=set(_FABRIC_CASES):
            raise ValueError("Expected exactly 21 annual fabric cases")
        values={}
        for case,row in annual.items():
            for metric in ("heat","cool"):
                values[case,metric]=_num(row[metric],"annual MWh",0.)
        bounds={}
        if limits is not None:
            canonical=[]
            for row in limits:
                key=(str(row["test"]),row["metric"])
                lo,hi=float(row["lower"]),float(row["upper"])
                if key in bounds or not math.isfinite(lo+hi) or lo>hi:
                    raise ValueError("Invalid or duplicate range")
                bounds[key]=(lo,hi)
                left,_,right=key[0].partition("-")
                canonical.append([key[1],int(left),int(right or 0),lo,hi])
            data=json.dumps(sorted(canonical),separators=(",",":")).encode()
            if hashlib.sha256(data).hexdigest()!="6a80e54bbf8980e763ff11a27d60987ec9845bb47cf96ab6dc1fa7abbf28873a":
                raise ValueError("Ranges differ from the verified Annex A3 tables")
        checks=[]
        for case in _FABRIC_CASES:
            parent={600:0,900:0,630:620,930:920,695:685,995:985}.get(case,600 if case<900 else 900)
            left,right=(parent,case) if case==910 else (case,parent)
            label=f"{left}-{right}" if right else str(left)
            for metric in ("heat","cool"):
                if metric=="heat" and case in (650,950):
                    continue
                value=values[left,metric]-(values[right,metric] if right else 0.)
                status="UNVERIFIED"
                if bounds:
                    lo,hi=bounds[label,metric]
                    status="PASS" if lo<=value<=hi else "FAIL"
                checks.append(dict(group="low" if case<900 else "high",test=label,
                                   metric=metric,MWh=value,status=status))
        groups=[]
        for group,required in (("low",18),("high",17)):
            subset=[r for r in checks if r["group"]==group]
            passed=sum(r["status"]=="PASS" for r in subset) if bounds else None
            groups.append(dict(group=group,passed=passed,total=len(subset),required=required,
                status="UNVERIFIED" if passed is None else "PASS" if passed>=required else "FAIL"))
        return dict(checks=checks,groups=groups)

    @staticmethod
    def DenverCases():
        """
        Creates the earlier simplified Denver reference models.

        Returns
        -------
        dict
            D600 and D900 physical dictionaries with equivalent resistance and heat capacity. Use
            Standard140Case for the detailed fixtures.
        """
        out={}
        def material(name,layers):
            return dict(kind="opaque",name=name,layers=[],solar_absorptance=.6,
                        resistance_m2k_w=sum(d/k for d,k,r,c in layers),
                        capacity_j_m2k=sum(d*r*c for d,k,r,c in layers))
        roof=material("roof",[(.010,.16,950,840),(.1118,.04,12,840),(.019,.14,530,900)])
        for heavy in (False,True):
            wall=material("wall",([(.1,.51,1400,1000),(.0615,.04,10,1400)] if heavy else
                                   [(.012,.16,950,840),(.066,.04,12,840)])+[(.009,.14,530,900)])
            floor=material("floor",[(.08,1.13,1400,1000),(1.007,.04,0,0)] if heavy else
                           [(.025,.14,650,1200),(1.003,.04,0,0)])
            window=dict(kind="glazing",name="double",u_w_m2k=1/(1/5.208+.006096+1/4.5+1/17.8),
                        shgc=.769,capacity_j_m2k=0.)
            z=dict(id="Test",name="Test",category="ClosedOffice",floor_area_m2=48.,volume_m3=129.6,
                   conditioning=dict(mode="conditioned",heating=20.,cooling=27.),
                   program=dict(equipment=dict(watts=200/48,radiant=.6),
                                ventilation=dict(per_zone=.5*129.6/3600*1.0156*1015/1200)))
            faces=[]
            for label,area,normal,c in [("south",9.6,[0,-1,0],wall),("north",21.6,[0,1,0],wall),
                    ("west",16.2,[-1,0,0],wall),("east",16.2,[1,0,0],wall),("roof",48,[0,0,1],roof),
                    ("floor",48,[0,0,-1],floor),("left",6,[0,-1,0],window),("right",6,[0,-1,0],window)]:
                faces.append(dict(id=label,owners=["Test"],boundary="outdoors",area_m2=area,normal=normal,
                    kind="window" if c is window else label if label in ("floor","roof") else "wall",
                    shade_factor=0. if label=="floor" else 1.,construction=copy.deepcopy(c)))
            out["D900" if heavy else "D600"]=ThermalGraph.ByThermalModel(
                ThermalModel.ByZones([z],faces,method="ElementRC",glazingModel="angular"))
        return out

    @staticmethod
    def Compare(native,reference):
        """
        Compares two audited annual runs with matching weather, zones and timestamps.

        Parameters
        ----------
        native : dict
            Native annual result from ThermalGraph.RunAnnual, including the canonical graph hash.
        reference : dict
            Audited annual output from the external engine for the same physical graph, weather and
            calendar.

        Returns
        -------
        list of dict
            Errors by metric for the building and each zone, with integrated energy and peak loads
            where applicable.
        """
        return _compare(native,reference)


# ---- Optional pyBuildingEnergy backend and common annual benchmark ----
_PBE_VERSION = "2.5.0"
_YEAR = 2009  # pyBuildingEnergy maps non-leap hourly EPW data to 2009.
_HOURS = 8760
_PBE_CLASSES = {
    "class_i": np.array([0.,0.,0.,0.,1.]),
    "class_e": np.array([1.,0.,0.,0.,0.]),
    "class_ie": np.array([.5,0.,0.,0.,.5]),
    "class_d": np.array([.125,.25,.25,.25,.125]),
    "class_m": np.array([0.,0.,1.,0.,0.]),
}


def _year_times():
    start = dt.datetime(_YEAR,1,1)
    return [start+dt.timedelta(hours=i) for i in range(_HOURS)]


def _weather(path):
    path = Path(path).expanduser().resolve()
    w = ThermalModel.ReadEPW(path,calendarYear=_YEAR)
    if len(w["records"]) != _HOURS or [r["timestamp"] for r in w["records"]] != [
            t.isoformat() for t in _year_times()]:
        raise ValueError("v0.7 requires a complete ordered non-leap 8760-hour EPW.")
    if float(w["location"]["timezone"]) % 1:
        raise ValueError("pyBuildingEnergy 2.5.0 truncates fractional EPW time zones.")
    return path,w


def _profile(array):
    return {"hourly": np.asarray(array,dtype=float).tolist()}


def _normalized(array):
    x = np.asarray(array,dtype=float)
    if not np.isfinite(x).all() or (x < -1e-10).any():
        raise ValueError("Non-finite or negative forcing.")
    x = np.maximum(x,0.)
    peak = float(x.max())
    return peak,_profile(x/peak if peak else x)


def _thermostat(a, heating):
    vals = sorted(set(float(x) for x in a))
    if len(vals) > 2:
        raise ValueError("pyBuildingEnergy uses two-level thermostat profiles; more than two values cannot be represented.")
    active = vals[-1] if heating else vals[0]
    setback = vals[0] if heating else vals[-1]
    return active,setback,_profile(np.isclose(a,active).astype(float))


def _orientation(normal,north):
    x,y,z = normal
    # Same positive north rotation as ThermalModel._sun.
    az = (math.degrees(math.atan2(x,y))+float(north))%360
    tilt = math.degrees(math.acos(max(-1.,min(1.,z))))
    return {"azimuth":az,"tilt":tilt}


def _mass_class(rec):
    c = _distribution(rec)
    return min(_PBE_CLASSES,key=lambda k: np.linalg.norm(c/max(float(c.sum()),1.)-_PBE_CLASSES[k])) if c.sum() else "class_m"


def _glazing(rec,shade,angular):
    g = float(rec.get("shgc",0.))
    out = {"g_value":g*shade,"frame_area_fraction":0.}
    if angular and g*shade>0:
        from topologicpy.ThermalGlazing import normal_properties,angular_properties
        p = normal_properties(rec)
        angles=np.arange(0.,91.,10.)
        t,_,a=angular_properties(np.cos(np.radians(angles)),p["normal_transmittance"],
                                 p["normal_reflectance"],p["curve"]=="clear")
        mu,weights=np.polynomial.legendre.leggauss(48);mu=(mu+1)/2
        td,_,ad=angular_properties(mu,p["normal_transmittance"],p["normal_reflectance"],p["curve"]=="clear")
        gdiff=float((weights*mu)@(td+ad*p["inward_fraction"]))
        gv=(t+a*p["inward_fraction"])*shade
        gv[0]=g*shade
        out["solar_transmittance_angular"]={"incidence_angles_deg":angles.tolist(),
                                           "g_values":gv.tolist(),"g_diffuse":gdiff*shade}
    else:
        out["solar_transmittance_correction_factor"]=1.
    return out


def _pbe_translate(graph,weatherFilePath,holidays=None,groundPerimeterM=None,
              groundWallThicknessM=None, includeSolar=True, includeGains=True,
              includeVentilation=True):
    """Translate to a versioned plain-JSON package and explicitly record differences.

    The engine receives the same sensible gain totals, thermostat levels and
    scheduled outdoor-air conductance, with source IDs preserved in a sidecar.
    Unrepresentable opening, internal glazing, uncoupled partition, multi-level
    thermostat, or temperature-dependent infiltration fails explicitly.
    """
    start=time.perf_counter()
    ThermalGraph.Validate(graph)
    zones,surfaces=_records(graph)
    m=graph["metadata"];cfg=m["config"];schedules=m["schedules"]
    # Also exercise existing native input validation before translation.
    ThermalGraph.NativeModel(graph)
    path,weather=_weather(weatherFilePath)
    if len(zones)<1:raise ValueError("No zones.")
    if not cfg.get("coupled",True) and any(s["boundary"]=="interior" for s in surfaces):
        raise ValueError("Uncoupled shared partitions require explicit re-modelling for pyBuildingEnergy.")
    if cfg.get("initial_temperature_c",20.)!=20.:
        raise ValueError("pyBuildingEnergy 2.5.0 fixes initial state at 20 C.")
    if cfg.get("albedo",.2)!=.2 and includeSolar:
        raise ValueError("pyBuildingEnergy uses fixed ground solar reflectance 0.2.")
    if cfg.get("ground_interpolation","monthly")!="monthly" and any(s["boundary"]=="ground" for s in surfaces):
        raise ValueError("Linear ground interpolation is not supported by this translator.")
    zone_map={z["id"]:f"TPY_Z{i:04d}" for i,z in enumerate(zones,1)}
    surface_map={s["id"]:f"TPY_S{i:05d}" for i,s in enumerate(surfaces,1)}
    times=[t+dt.timedelta(minutes=30) for t in _year_times()]
    hset=set(holidays or [])
    if any(not isinstance(x,str) for x in hset):raise ValueError("Holidays must be ISO date or MM-DD strings.")
    cache={}
    def values(key,default=1.):
        tag=(key,float(default))
        if tag not in cache:
            cache[tag]=np.array([_schedule(schedules,key,t,hset,default) for t in times])
        return cache[tag]
    pbe_zones=[];expected={}
    total_conv=total_gain=0.
    exterior={z["id"]:0. for z in zones}
    for s in surfaces:
        if s["boundary"]=="outdoors":
            exterior[s["owners"][0]]+=s["area_m2"]
    for z in zones:
        zid=z["id"]; token=zone_map[zid]
        area=z["floor_area_m2"];vol=z["volume_m3"]
        p=z["program"];people=p.get("people",{});light=p.get("lighting",{});eq=p.get("equipment",{})
        n=people.get("density",0.)*area*values(people.get("occupancy"))
        qp=n*values(people.get("activity"),people.get("activity_w",120.) if people else 0.)*(1-people["latent"] if people.get("latent") is not None else cfg["sensible_people_fraction"])
        ql=area*light.get("watts",0.)*values(light.get("schedule"))
        qe=area*eq.get("watts",0.)*values(eq.get("schedule"))
        qr=(qp*people.get("radiant",0.)+ql*(light.get("radiant",0.)+light.get("visible",0.))+
            qe*eq.get("radiant",0.))
        qc=(qp*(1-people.get("radiant",0.))+ql*(1-light.get("radiant",0.)-light.get("visible",0.)-light.get("return_air",0.))+
            qe*(1-eq.get("radiant",0.)-eq.get("latent",0.)-eq.get("lost",0.)))
        gain=qr+qc
        if includeGains:total_conv+=float(qc.sum());total_gain+=float(gain.sum())
        # Source programs remain authoritative. Collapse all sensible gains into
        # one explicitly profiled field; override all three engine defaults.
        peak,profile=_normalized(gain/area)
        gains=[{"name":"occupants","full_load":peak,**profile},
               {"name":"lighting","full_load":0.,**_profile(np.zeros(_HOURS))},
               {"name":"appliances","full_load":0.,**_profile(np.zeros(_HOURS))}]
        v=p.get("ventilation",{});inf=p.get("infiltration",{})
        vn=n if v.get("person_basis","scheduled")=="scheduled" else np.full(_HOURS,people.get("density",0.)*area)
        vterms=[v.get("per_person",0.)*vn,np.full(_HOURS,v.get("per_area",0.)*area),
                np.full(_HOURS,v.get("per_zone",0.)),np.full(_HOURS,v.get("ach",0.)*vol/3600.)]
        met=str(v.get("method","Sum")).lower()
        if met not in ("sum","maximum","max"):raise ValueError(f"Unsupported outdoor air method in {zid}.")
        flow=(np.sum(vterms,axis=0) if met=="sum" else np.max(vterms,axis=0))*values(v.get("schedule"))
        c0,c1,c2,c3=inf.get("coefficients",[1.,0.,0.,0.])
        if includeVentilation and inf.get("flow",0.) and any(abs(c)>1e-12 for c in (c1,c2,c3)):
            raise ValueError(f"Zone {zid}: temperature/wind-dependent infiltration cannot be flattened losslessly.")
        infiltration=inf.get("flow",0.)*exterior[zid]*values(inf.get("schedule"))*max(0.,c0)
        conductance=1200.*(flow*(1-cfg.get("heat_recovery_efficiency",0.))+infiltration)
        h_peak,h_profile=_normalized(conductance)
        free=z["conditioning"]["mode"]=="unconditioned"
        if free:
            lo=np.full(_HOURS,cfg["heating_c"]);hi=np.full(_HOURS,cfg["cooling_c"])
        else:
            lo=values(z.get("heating_schedule"),z["conditioning"]["heating"])
            hi=values(z.get("cooling_schedule"),z["conditioning"]["cooling"])
        if np.any(lo>=hi):raise ValueError(f"Invalid thermostat deadband in {zid}.")
        hs,hb,hp=_thermostat(lo,True);cs,cb,cp=_thermostat(hi,False)
        # Category key is a required lookup key only: all loads are overridden.
        # Preserve actual TPY category, program and names in the canonical graph.
        e={"name":token,"building_type_class":"Residential_apartment",
           "net_floor_area":area,"volume":vol,"free_floating":free,
           "heating_setpoint":hs,"heating_setback":hb,"cooling_setpoint":cs,"cooling_setback":cb,
           "heating_profile":hp,"cooling_profile":cp,"internal_gains":gains,
           "ventilation_type":"custom","custom_heat_transfer_coefficient_ventilation":h_peak,
           "ventilation_profile":h_profile}
        for old,new in (("max_heating_w","heating_capacity"),("max_cooling_w","cooling_capacity")):
            if z.get(old) is not None:e[new]=z[old]
        pbe_zones.append(e)
        expected[token]={"gain_w":(gain if includeGains else np.zeros(_HOURS)).tolist(),
                         "h_ve_w_k":(conductance if includeVentilation else np.zeros(_HOURS)).tolist(),
                         "heating_setpoint_c":lo.tolist(),"cooling_setpoint_c":hi.tolist(),"free_floating":free}
    pbe_surfaces=[];surface_audit=[];ground_area=0.;wall_thickness=[]
    for s in surfaces:
        sid=s["id"];rec=s["construction"];boundary=s["boundary"];kind=rec["kind"]
        if kind=="air_boundary" or s["kind"]=="opening":
            raise ValueError(f"Surface {sid}: open exchange is not a prescribed directional airflow. Add an explicit physical airflow model first.")
        if kind=="glazing" and boundary!="outdoors":
            raise ValueError(f"Surface {sid}: internal/ground/adiabatic glazing not supported by this adapter.")
        ri,r,re=_films(rec,s["kind"],boundary)
        hc=min(.9/ri,float(cfg.get("interior_convection_w_m2k",3.45)))
        hcb=min(.9/re,float(cfg.get("interior_convection_w_m2k",3.45)))
        orientation=_orientation(s["normal"],cfg["north_axis_degrees"])
        ec={"name":surface_map[sid],"zone":zone_map[s["owners"][0]],
            "boundary":"INTERNAL" if boundary=="interior" else boundary.upper(),"type":"transparent" if kind=="glazing" else "opaque",
            "area":s["area_m2"],"orientation":orientation,
            "u_value":1/(ri+r+re),"thermal_capacity":rec.get("capacity_j_m2k",0.),
            "construction_class":_mass_class(rec),
            "convective_heat_transfer_coefficient_internal":hc,
            "radiative_heat_transfer_coefficient_internal":1/ri-hc,
            "convective_heat_transfer_coefficient_external":.8/re,
            "radiative_heat_transfer_coefficient_external":.2/re,
            "solar_absorptance":float(rec.get("solar_absorptance",.6))*s.get("shade_factor",1.) if cfg.get("opaque_solar",True) else 0.,
            "sky_view_factor":(1+s["normal"][2])/2}
        if boundary=="interior":
            ec["adjacent_zone"]=zone_map[s["owners"][1]]
            ec["convective_heat_transfer_coefficient_internal_b"]=hcb
            ec["radiative_heat_transfer_coefficient_internal_b"]=1/re-hcb
        if boundary=="ground":ground_area+=s["area_m2"]
        if boundary=="outdoors" and s["kind"]=="wall" and kind=="opaque":
            thick=sum(float(l.get("thickness_m",0.)) for l in rec.get("layers",[]))
            if thick>0:wall_thickness.append((thick,s["area_m2"]))
        if kind=="glazing":
            # Area is exact; dimensions are equivalent square since no geometry
            # is required by our constant shading/SHGC transfer.
            ec.update(width=math.sqrt(s["area_m2"]),height=math.sqrt(s["area_m2"]),
                      solar_absorptance=0.,**_glazing(rec,s.get("shade_factor",1.),cfg.get("glazing_model")=="angular"))
        pbe_surfaces.append(ec)
        surface_audit.append({"surface_id":sid,"engine_name":ec["name"],
                              "owner_a":s["owners"][0],"owner_b":s["owners"][1] if boundary=="interior" else None,
                              "boundary":boundary,"area_m2":ec["area"],"u_w_m2k":ec["u_value"],
                              "capacity_j_m2k":ec["thermal_capacity"],"construction_class":ec["construction_class"],
                              "azimuth":orientation["azimuth"],"tilt":orientation["tilt"]})
    bld={"name":"TPY_Building","building_type_class":"Residential_apartment",
         "net_floor_area":sum(z["floor_area_m2"] for z in zones),
         "construction_class":"class_m","latitude":weather["location"]["latitude"],"longitude":weather["location"]["longitude"],
         "country":"GB"}
    bp={"temperature_setpoints":{"heating_setpoint":cfg["heating_c"],"cooling_setpoint":cfg["cooling_c"]},
        "ventilation":{"ventilation_type":"none"}}
    differences=[
        "PBE independently assembles/aggregates its element and radiation network; numerical RC edges are not translated.",
        "Explicit full-year profiles override all typology defaults (Residential_apartment is a required lookup key only).",
        "Total sensible gains and effective outdoor-air conductance matched; global radiative/convective gain split uses annual gain-weighted fraction.",
        "Source layer masses collapsed to nearest ISO five-node mass class; engine may aggregate surfaces and snap orientations to 45-degree buckets.",
        "PBE air/furniture capacity uses 10000 J/(m2 K), whereas native air capacity uses 1200 J/(m3 K).",
        "Nominal films mapped to matching total U; exterior film split assumes 80% convective, 20% radiative; zero prescribed sky temperature deficit for comparison.",
        "PBE solar algorithm and internally lumped window gain distribution differ; angular curves use total SHGC and one hemispherical diffuse value.",
        "Adiabatic surface mass is lumped into PBE air storage; square equivalent window dimensions used without geometric shading.",
        "Native and PBE weather annual calendar 2009; PBE uses preceding December as warmup; profiles are repeated by month/day in December.",
        "No actual building performance or standard-conformity claim; graph is not the engine's internal matrix."
    ]
    if ground_area:
        perimeter=float(groundPerimeterM) if groundPerimeterM is not None else 4*math.sqrt(ground_area)
        thickness=float(groundWallThicknessM) if groundWallThicknessM is not None else (
            sum(x*a for x,a in wall_thickness)/sum(a for _,a in wall_thickness) if wall_thickness else .30)
        _num(perimeter,"exposed ground perimeter",1e-9);_num(thickness,"wall thickness",0.)
        bld["exposed_perimeter"]=perimeter
        bp["construction"]={"wall_thickness":thickness}
        bp["ground_temperature_model"]="monthly";bp["ground_temperature_monthly"]=cfg["ground_temperature_c"]
        differences.append(f"Ground: PBE ISO ground conductance/soil model differs from native prescribed-film model. "
                           f"Perimeter {perimeter:.3f} m ({'supplied' if groundPerimeterM is not None else 'equivalent square estimate'}); "
                           f"wall thickness {thickness:.3f} m ({'supplied' if groundWallThicknessM is not None else 'area-weighted wall layer thickness or 0.30 m fallback'}).")
    config={"weather":{"source":"epw","file":str(path)},"building":{"building":bld,"building_parameters":bp,
            "zones":pbe_zones,"building_surface":pbe_surfaces},
            "simulation":{"include_solar":bool(includeSolar),"include_internal_gains":bool(includeGains),
                          "include_ventilation":bool(includeVentilation)}}
    options={"warmup_hours":744,"include_latent":False,"include_total":False,
             "hvac_control_variable":"air","include_thermal_bridges":False,"delta_Theta_er":0.,
             "f_int_c":total_conv/total_gain if total_gain else .4,"c_int_per_A_us":10000.}
    return {"schema":"TPY_PyBuildingEnergyTranslation","schema_version":1,"engine_version":_PBE_VERSION,
            "canonical_sha256":ThermalGraph.Hash(graph),"weather_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "holidays":sorted(hset),"config":config,"options":options,"zone_map":zone_map,"surface_map":surface_map,
            "surface_audit":surface_audit,"expected_forcings":expected,
            "expected_outdoor_c":[r["dry_bulb_c"] for r in weather["records"]],"differences":differences,
            "translation_seconds":time.perf_counter()-start}


def _export_translation(package,path,overwrite=False):
    """Save complete engine input, mappings, expected forcing and assumptions."""
    import json
    _atomic_write(path,json.dumps(package,indent=2,allow_nan=False)+"\n",overwrite)
    return True


def _pbe_engine():
    try:
        version=importlib.metadata.version("pybuildingenergy")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError(f"Install the optional backend: pip install pybuildingenergy=={_PBE_VERSION}") from exc
    if version != _PBE_VERSION:
        raise RuntimeError(f"Adapter tested for pybuildingenergy=={_PBE_VERSION}; installed {version}.")
    from pybuildingenergy.source.composer import simulate_multizone
    return simulate_multizone


def _pbe_normalize(hourly,package):
    import pandas as pd
    expected_index=pd.DatetimeIndex(_year_times())
    if not hourly.index.equals(expected_index):
        raise ValueError(f"Unexpected PBE interval/calendar index ({len(hourly)} rows). Refusing positional matching.")
    zones={};summary={};audit=[]
    def column(name):
        a=hourly[name].to_numpy(dtype=float)
        if a.shape!=(_HOURS,) or not np.isfinite(a).all():
            raise ValueError("Invalid engine output: "+name)
        return a
    outdoor=column("T_ext");ex=np.asarray(package["expected_outdoor_c"])
    audit.append({"zone_id":None,"metric":"outdoor_c","max_abs_error":float(np.max(np.abs(outdoor-ex))),
                  "pass":bool(np.allclose(outdoor,ex,atol=1e-8,rtol=0.))})
    for zid,token in package["zone_map"].items():
        expected=package["expected_forcings"][token]
        for key,prefix in (("gain_w","Phi_int"),("h_ve_w_k","H_ve"),
                           ("heating_setpoint_c","T_set_H"),("cooling_setpoint_c","T_set_C")):
            if expected["free_floating"] and key.endswith("setpoint_c"):continue
            a=column(f"{prefix}_{token}");b=np.asarray(expected[key])
            err=float(np.max(np.abs(a-b)))
            ok=bool(np.allclose(a,b,atol=1e-5,rtol=1e-7))
            audit.append({"zone_id":zid,"metric":key,"max_abs_error":err,"pass":ok})
        q=column(f"Q_HVAC_{token}");h=np.maximum(q,0.);c=np.maximum(-q,0.)
        zones[zid]={"heating_w":h.tolist(),"cooling_w":c.tolist(),
                    "air_c":column(f"T_air_{token}").tolist(),"radiant_c":column(f"T_rad_{token}").tolist(),
                    "operative_c":column(f"T_op_{token}").tolist()}
        summary[zid]={"heating_kwh":float(h.sum()/1000),"cooling_kwh":float(c.sum()/1000),
                      "peak_heating_w":float(h.max()),"peak_cooling_w":float(c.max())}
    bh=np.sum([z["heating_w"] for z in zones.values()],axis=0)
    bc=np.sum([z["cooling_w"] for z in zones.values()],axis=0)
    return {"schema":"TPY_ThermalResults","schema_version":1,"method":"ISO52016","backend":"pybuildingenergy",
            "engine_version":_PBE_VERSION,"model_hash":package["canonical_sha256"],"timestamps":[t.isoformat() for t in expected_index],
            "timestep_seconds":3600,"store_every":1,"zones":zones,"zone_summary":summary,
            "building":{"heating_kwh":float(bh.sum()/1000),"cooling_kwh":float(bc.sum()/1000),
                        "peak_heating_w":float(bh.max()),"peak_cooling_w":float(bc.max()),
                        "series":{"heating_w":bh.tolist(),"cooling_w":bc.tolist()}},
            "forcing_audit":audit,"forcing_audit_pass":all(a["pass"] for a in audit),
            "simulation_flags":copy.deepcopy(package["config"]["simulation"]),"weather_sha256":package["weather_sha256"],
            "holidays":package.get("holidays",[]),
            "load_basis":"Ideal sensible heat demand (positive heating and cooling separately; not electricity)."}


def _pbe_run_translation(package,verifyForcings=True,progress=None):
    """Execute untouched independent engine; verify forcing and exact output index."""
    if package.get("schema")!="TPY_PyBuildingEnergyTranslation" or package.get("engine_version")!=_PBE_VERSION:
        raise ValueError("Unexpected translation schema/version.")
    path=Path(package["config"]["weather"]["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=package["weather_sha256"]:
        raise ValueError("Weather file changed after translation.")
    engine=_pbe_engine()
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        options=copy.deepcopy(package["options"])
        if progress is not None:options.update(progress_log_every_steps=168,progress_logger=progress)
        result=engine(copy.deepcopy(package["config"]),**options)
    solver_seconds=time.perf_counter()-start
    norm_start=time.perf_counter()
    normalized=_pbe_normalize(result.hourly,package)
    normalized["timing"]={"translation_seconds":package["translation_seconds"],"engine_call_seconds":solver_seconds,
                          "normalization_seconds":time.perf_counter()-norm_start}
    normalized["engine_warnings"]=list(dict.fromkeys(str(w.message) for w in ws))
    normalized["translation_differences"]=package["differences"]
    if verifyForcings and not normalized["forcing_audit_pass"]:
        bad=[x for x in normalized["forcing_audit"] if not x["pass"]]
        raise ValueError(f"Independent engine forcing verification failed for {len(bad)} fields: {bad[:6]}")
    return normalized


def _pbe_run(graph,weatherFilePath,verifyForcings=True,progress=None,**kwargs):
    return _pbe_run_translation(_pbe_translate(graph,weatherFilePath,**kwargs),verifyForcings=verifyForcings,progress=progress)


def _matched_model(graph, method, model):
    """Compile EUReCA-derived coefficients into a separately solved TPY graph.

    Verification of equation implementation only. The external parameter
    generator is shared, so this is not an independent physical validation.
    """
    from topologicpy.ThermalModel import _Builder
    cfg=model["config"]
    if cfg["coupled"]:raise ValueError("Matched coefficients require IndependentGraph.")
    engine=_eureca_engine()
    cfg.update(theta=1.,TPY_parameter_source="EUReCA",TPY_gain_split=cfg.get("TPY_eureca_5r1c_gain_allocation","physical"))
    b=_Builder(method,model["zones"],model["surfaces"],model["schedules"],cfg,model["report"])
    audit={}
    for z in model["zones"]:
        zid=z["id"]
        ss=[s for s in model["surfaces"] if zid in s["owners"]]
        if any(s["construction"]["kind"] not in ("opaque","glazing") or s["kind"]=="opening" for s in ss):
            raise ValueError("Unsupported matched construction")
        tz,params,op,win,_=_eureca_zone(dict(zone=z,surfaces=ss),cfg,method,engine)
        audit[zid]=dict(params,air_capacity_j_k=float(tz._air_thermal_capacity))
        def node(label,cap=0.):
            return b.node(zid+":"+label,label,cap,zid)
        air=z["air_node"]=node("air",tz._air_thermal_capacity)
        b.air_path(z)
        if method=="5R1C":
            surf=z["surface_node"]=node("surface")
            mass=z["mass_node"]=node("mass",tz.Cm)
            b.edge(air,surf,tz.Htr_is,"air_surface")
            b.edge(surf,mass,tz.Htr_ms,"surface_mass")
            f=float(tz.Am/tz.Atot);loss=float(tz.Htr_w/(9.1*tz.Atot))
            z["gain_route"]=dict(scheme="5R1C",mass_fraction=f,surface_fraction=1-f-loss,rejected_fraction=loss)
            z["radiant_nodes"]={surf:1.}
            z["htr_light_w_k"]=float(tz.Htr_w);z["htr_opaque_w_k"]=float(tz.Htr_op)
            z["mass_area_m2"]=float(tz.Am);z["surface_area_m2"]=float(tz.Atot)
            for s in ss:
                sid=s["id"]
                if sid in op:b.edge(mass,b.outside(s,cfg["opaque_solar"]),tz.Htr_em*op[sid]/sum(op.values()),"opaque_transmission",s)
                if sid in win:b.edge(surf,b.outside(s,False),tz.Htr_w*win[sid]/sum(win.values()),"light_transmission",s)
        else:
            me=node("mass_ext",tz.C1AW);mi=node("mass_int",tz.C1IW)
            se=node("surface_ext");si=node("surface_int");star=node("star")
            for u,v,r in [(me,se,"R1AW"),(se,star,"RalphaStarAW"),(star,air,"RalphaStarIL"),(star,si,"RalphaStarIW"),(si,mi,"R1IW")]:
                b.edge(u,v,1/params[r],r)
            f=float(tz.Aaw_tot/tz.Araum_tot)
            z["radiant_nodes"]={se:f,si:1-f}
            total=sum(op.values())+sum(win.values())
            z["htr_opaque_w_k"]=sum(op.values())
            for s in ss:
                sid=s["id"]
                if sid in op or sid in win:
                    b.edge(me,b.outside(s,cfg["opaque_solar"]),(op.get(sid,0.)+win.get(sid,0.))/total/tz.RrestAW,"equivalent_exterior",s)
        z.pop("solar_nodes",None)
    b.model["report"]["TPY_matched_coefficients"]=audit
    ThermalModel.Validate(b.model)
    return b.model


def _native_annual(graph,weatherFilePath,method=None,holidays=None,physics=None,solver="auto",repeatDecember=False):
    """Run native solver on preceding December plus the same annual weather.

    Recompute annual metrics after discarding warmup. For annual schedules the
    native clock is the same 2009 calendar; December warmup weekdays may differ
    because PBE repeats the annual December profiles by date.
    """
    path,w=_weather(weatherFilePath)
    holidays=sorted(set(holidays or []))
    if any(not isinstance(x,str) for x in holidays):raise ValueError("Holidays must be ISO date or MM-DD strings.")
    warm=copy.deepcopy(w["records"][-744:])
    for r in warm:
        r["timestamp"]=dt.datetime.fromisoformat(r["timestamp"]).replace(year=_YEAR-1).isoformat()
    w["records"]=warm+w["records"]
    start=time.perf_counter()
    model=ThermalGraph.NativeModel(graph,method,**(physics or {}))
    compiled=time.perf_counter()-start
    variant=(physics or {}).get("formulation","native")
    if repeatDecember or variant=="eureca_matched":
        # Both engines repeat December of the source year, including weekdays.
        # Use the same contiguous clock via explicit schedule calendar remapping.
        model["config"]["TPY_repeat_december"]=True
    start=time.perf_counter()
    raw=ThermalModel.Run(model,weather=w,warmupDays=0,holidays=holidays,solver=solver)
    elapsed=time.perf_counter()-start
    start=time.perf_counter()
    zones={z:{k:v[744:] for k,v in data.items() if k in
              ("heating_w","cooling_w","air_c","radiant_c","operative_c")}
           for z,data in raw["zones"].items()}
    summary={}
    for z,data in zones.items():
        summary[z]={}
        for k in ("heating","cooling"):
            x=np.asarray(data[k+"_w"])
            summary[z][k+"_kwh"]=float(x.sum()/1000)
            summary[z]["peak_"+k+"_w"]=float(x.max())
    bh=np.sum([v["heating_w"] for v in zones.values()],axis=0)
    bc=np.sum([v["cooling_w"] for v in zones.values()],axis=0)
    return {"schema":"TPY_ThermalResults","schema_version":1,"backend":"native","method":model["method"],"formulation":variant,
            "model_hash":raw["model_hash"],"canonical_sha256":ThermalGraph.Hash(graph),
            "weather_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"holidays":holidays,
            "timestamps":raw["timestamps"][744:],"timestep_seconds":3600,"store_every":1,
            "zones":zones,"zone_summary":summary,
            "building":{"heating_kwh":float(bh.sum()/1000),"cooling_kwh":float(bc.sum()/1000),
                        "peak_heating_w":float(bh.max()),"peak_cooling_w":float(bc.max()),
                        "series":{"heating_w":bh.tolist(),"cooling_w":bc.tolist()}},
            "timing":{"compilation_seconds":compiled,"engine_call_seconds":elapsed,
                      "normalization_seconds":time.perf_counter()-start},
            "solver_diagnostics":{k:raw["diagnostics"][k] for k in ("solver_strategy","solver_reason","max_nodal_balance_residual_w","accumulated_absolute_balance_residual_wh","sparse_fallback_steps","finite_components","single_zone_batch") if k in raw["diagnostics"]}}


def _compare(native,reference):
    """Compare same physical graph, all zones and exact time index. No interpolation."""
    if reference.get("backend")=="eureca" and native.get("method")!=reference.get("method"):
        raise ValueError("EUReCA method comparison requires the corresponding native 5R1C or 7R2C method.")
    if native.get("canonical_sha256") != reference.get("model_hash"):
        raise ValueError("Canonical graph hashes differ.")
    if native.get("weather_sha256")!=reference.get("weather_sha256"):
        raise ValueError("Weather file hashes differ.")
    if native.get("holidays",[])!=reference.get("holidays",[]):
        raise ValueError("Holiday calendars differ.")
    if not all(reference.get("simulation_flags",{}).get(k,False) for k in ("include_solar","include_internal_gains","include_ventilation")):
        raise ValueError("Comparison requires full physical forcings; encode ablations in the canonical graph.")
    if native["timestamps"]!=reference["timestamps"] or set(native["zones"])!=set(reference["zones"]):
        raise ValueError("Incompatible zone sets or interval timestamps.")
    if native["timestep_seconds"]!=3600 or reference["timestep_seconds"]!=3600:
        raise ValueError("Comparison requires one-hour output intervals.")
    if not reference.get("forcing_audit_pass",False):
        raise ValueError("The reference engine failed the input-forcing audit.")
    rows=[]
    for zid in [None,*native["zones"]]:
        a=native["building"]["series"] if zid is None else native["zones"][zid]
        b=reference["building"]["series"] if zid is None else reference["zones"][zid]
        for k in ("heating_w","cooling_w","air_c","radiant_c","operative_c"):
            if k not in a or k not in b:continue
            x,y=np.asarray(a[k],float),np.asarray(b[k],float)
            if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite or mismatched result series.")
            err=x-y
            row={"method":native["method"],"reference":reference["backend"],"zone_id":zid,
                 "metric":k,"mae":float(np.abs(err).mean()),"rmse":float(np.sqrt(np.mean(err**2))),
                 "bias":float(err.mean()),"correlation":float(np.corrcoef(x,y)[0,1]) if x.std()>1e-12 and y.std()>1e-12 else None}
            if k.endswith("_w"):
                energy=float(x.sum()/1000);ref=float(y.sum()/1000)
                peak=float(x.max());rp=float(y.max())
                row.update(model_kwh=energy,reference_kwh=ref,energy_error_kwh=energy-ref,
                           annual_error_pct=100*(energy-ref)/ref if ref>1. else None,
                           peak_model_w=peak,peak_reference_w=rp,
                           peak_error_pct=100*(peak-rp)/rp if rp>10. else None,
                           cv_rmse_pct=100*float(np.sqrt(np.mean(err**2)))/float(y.mean()) if y.mean()>1. else None,
                           peak_model_timestamp=native["timestamps"][int(np.argmax(x))] if peak>0 else None,
                           peak_reference_timestamp=reference["timestamps"][int(np.argmax(y))] if rp>0 else None)
            row["p95_abs_error"]=float(np.quantile(np.abs(err),.95))
            rows.append(row)
    return rows


# ---- EUReCA independent sensible-load backend ----
# Pin the audited upstream revision; import lazily so normal TPY use is unaffected.
_EURECA_COMMIT = "aa46bb3711366c0bbc6069af899aa138e6af62b3"
_EURECA_VERSION = "1.0.0b0"


def _eureca_engine():
    try:
        from eureca_building.config import CONFIG
        from eureca_building.thermal_zone import ThermalZone
        from eureca_building.material import Material, AirGapMaterial
        from eureca_building.construction import Construction
        from eureca_building.surface import Surface, SurfaceInternalMass
        from eureca_building.window import SimpleWindow
    except ImportError as exc:
        raise ImportError("EUReCA is optional. Install the audited revision with "
                          f'python -m pip install "eureca @ git+https://github.com/BETALAB-team/EUReCA.git@{_EURECA_COMMIT}"') from exc
    # Pinned source installation has direct_url.json; verify commit where supplied.
    # Also accept the audited version from a local development checkout, but label it.
    try:
        dist=importlib.metadata.distribution("eureca")
        version=dist.version
        if version!=_EURECA_VERSION:
            raise RuntimeError(f"EUReCA adapter expects {_EURECA_VERSION}; found {version}.")
        direct=json.loads(dist.read_text("direct_url.json") or "{}")
        commit=direct.get("vcs_info",{}).get("commit_id")
        if commit and commit!=_EURECA_COMMIT:
            raise RuntimeError(f"EUReCA commit {commit} differs from audited {_EURECA_COMMIT}.")
    except importlib.metadata.PackageNotFoundError:
        version="source checkout (distribution metadata unavailable)"
        commit=None
    if CONFIG.time_step!=3600:
        raise ValueError("EUReCA global configuration must have a 3600 s timestep for this benchmark. "
                         "The adapter does not modify your global EUReCA configuration.")
    return ThermalZone,Material,AirGapMaterial,Construction,Surface,SurfaceInternalMass,SimpleWindow,version,commit


def _eureca_profiles(zone, schedules, cfg, times, holidays, exterior_area, cache=None):
    """Explicit common operations, no EUReCA archetype substitutions."""
    cache={} if cache is None else cache
    def values(key,default=1.):
        tag=(key,float(default))
        if tag not in cache:
            cache[tag]=np.array([_schedule(schedules,key,t,holidays,default) for t in times])
        return cache[tag]
    z=zone;p=z["program"];a=z["floor_area_m2"];v=z["volume_m3"]
    people=p.get("people",{});light=p.get("lighting",{});eq=p.get("equipment",{})
    n=people.get("density",0.)*a*values(people.get("occupancy"))
    qp=n*values(people.get("activity"),people.get("activity_w",120.) if people else 0.)*(1-people["latent"] if people.get("latent") is not None else cfg["sensible_people_fraction"])
    ql=a*light.get("watts",0.)*values(light.get("schedule"));qe=a*eq.get("watts",0.)*values(eq.get("schedule"))
    rad=qp*people.get("radiant",0.)+ql*(light.get("radiant",0.)+light.get("visible",0.))+qe*eq.get("radiant",0.)
    conv=qp*(1-people.get("radiant",0.))+ql*(1-light.get("radiant",0.)-light.get("visible",0.)-light.get("return_air",0.))+qe*(1-eq.get("radiant",0.)-eq.get("latent",0.)-eq.get("lost",0.))
    vent=p.get("ventilation",{});inf=p.get("infiltration",{})
    c0,c1,c2,c3=inf.get("coefficients",[1.,0.,0.,0.])
    if inf.get("flow",0.) and any(abs(c)>1e-12 for c in (c1,c2,c3)):
        raise ValueError(f"{z['id']}: temperature/wind-dependent infiltration not supported in controlled EUReCA comparison.")
    vn=n if vent.get("person_basis","scheduled")=="scheduled" else np.full(_HOURS,people.get("density",0.)*a)
    terms=[vent.get("per_person",0.)*vn,np.full(_HOURS,vent.get("per_area",0.)*a),
           np.full(_HOURS,vent.get("per_zone",0.)),np.full(_HOURS,vent.get("ach",0.)*v/3600.)]
    mode=str(vent.get("method","Sum")).lower()
    if mode not in ("sum","maximum","max"):raise ValueError("Unsupported outdoor-air method.")
    flow=(np.sum(terms,axis=0) if mode=="sum" else np.max(terms,axis=0))*values(vent.get("schedule"))
    hve=1200.*(flow*(1-cfg.get("heat_recovery_efficiency",0.))+
                inf.get("flow",0.)*exterior_area*values(inf.get("schedule"))*max(0.,c0))
    free=z["conditioning"]["mode"]=="unconditioned"
    if free:
        heat=np.full(_HOURS,cfg["heating_c"]);cool=np.full(_HOURS,cfg["cooling_c"])
    else:
        heat=values(z.get("heating_schedule"),z["conditioning"]["heating"])
        cool=values(z.get("cooling_schedule"),z["conditioning"]["cooling"])
    for x in (rad,conv,hve,heat,cool):
        if not np.isfinite(x).all():raise ValueError("Nonfinite zone forcing: "+z["id"])
    if min(rad.min(),conv.min(),hve.min())<-1e-8 or (not free and np.any(heat>=cool)):raise ValueError("Invalid forcing: "+z["id"])
    return {"convective_w":conv.tolist(),"radiant_w":rad.tolist(),"h_ve_w_k":hve.tolist(),
            "heating_setpoint_c":heat.tolist(),"cooling_setpoint_c":cool.tolist(),"free_floating":free}


def _eureca_translate(graph,weatherFilePath,method="7R2C",holidays=None):
    """Prepare independent EUReCA thermal zones, source constructions and hourly forcing.

    EUReCA is called only during execution. No original shared partition is
    discarded: the user must explicitly choose IndependentGraph for decoupling.
    """
    t0=time.perf_counter()
    method={"1C":"5R1C","2C":"7R2C"}.get(method,method)
    if method not in ("5R1C","7R2C"):raise ValueError("EUReCA backend supports 5R1C/7R2C only.")
    if graph["metadata"]["config"].get("TPY_2C_passive_split") and method!="7R2C":
        raise ValueError("Passive2CScenario requires 7R2C")
    ThermalGraph.Validate(graph)
    zones,surfaces=_records(graph);cfg=copy.deepcopy(graph["metadata"]["config"])
    cfg["interior_convection_w_m2k"]=3.45
    if cfg.get("coupled",True) and any(s["boundary"]=="interior" for s in surfaces):
        raise ValueError("EUReCA's standard zone solver is independent. Explicitly use ThermalGraph.IndependentGraph(graph) "
                         "and run BOTH engines on that scenario for a matched comparison.")
    path,w=_weather(weatherFilePath)
    times=[t+dt.timedelta(minutes=30) for t in _year_times()]
    holidays=sorted(set(holidays or []))
    if any(not isinstance(h,str) for h in holidays):raise ValueError("Holidays must be ISO date or MM-DD strings.")
    incident={z["id"]:[] for z in zones}
    for s in surfaces:
        if s["kind"]=="opening" or s["construction"]["kind"]=="air_boundary":
            raise ValueError("EUReCA controlled adapter does not model open boundaries: "+s["id"])
        if s["construction"]["kind"]=="glazing" and s["boundary"]!="outdoors":
            raise ValueError("EUReCA controlled adapter does not model internal/non-outdoor glazing: "+s["id"])
        for zid in s["owners"]:incident[zid].append(s)
    inputs=[];cache={}
    for z in zones:
        zid=z["id"];ss=incident[zid]
        if not any(s["boundary"] in ("outdoors","ground") and s["construction"]["kind"]=="opaque" for s in ss):
            raise ValueError("No opaque envelope branch for EUReCA's lumped network: "+zid)
        if method=="7R2C" and not any(s["boundary"] in ("interior","adiabatic") for s in ss) and not cfg.get("internal_mass_j_m2",0.):
            raise ValueError("EUReCA 2C requires internal storage: "+zid)
        inputs.append({"zone":copy.deepcopy(z),"surfaces":copy.deepcopy(ss),
                       "profiles":_eureca_profiles(z,graph["metadata"]["schedules"],cfg,times,set(holidays),
                               sum(s["area_m2"] for s in ss if s["boundary"]=="outdoors"),cache)})
    return {"schema":"TPY_EUReCATranslation","schema_version":1,"backend":"eureca","method":method,
            "expected_commit":_EURECA_COMMIT,"canonical_sha256":ThermalGraph.Hash(graph),
            "weather_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"weather_file":str(path),
            "holidays":holidays,"config":copy.deepcopy(cfg),"zones":inputs,
            "translation_seconds":time.perf_counter()-t0,
            "differences":[
                "EUReCA directly parameterizes its 1C/2C networks from independently constructed material and surface objects; the native RC matrix is not used.",
                "Sensible-only controlled-input adapter invokes EUReCA sensible_balance_1C/sensible_balance_2C. It uses TPY weather, solar irradiation, glazing optics, schedules and ideal-air thermostat control; it is not the full EUReCA HVAC/latent/weather pipeline.",
                "Shared partitions in an explicitly independent scenario contribute half thickness and mass per owner, with reversed layer order on the opposite owner. No interzone conduction.",
                "Layerless opaque inputs use an equivalent homogeneous material preserving nominal R and C; massless layers use EUReCA AirGapMaterial with negligible air capacity.",
                "Glazing grouped into matched opaque host surfaces by owner and normal; area and U/SHGC preserved, equivalent synthetic surface geometry used for parameterization.",
                "EUReCA uses its own standard surface film coefficients, periodic admittance and ground U reduction; native uses different mass and resistance approximations.",
                "TPY prescribed ground and sol-air temperatures are translated to equivalent aggregate boundary forcing; 1C uses an algebraically equivalent mass-node input.",
                "5R1C uses EUReCA physical mass/area gain splitting, native uses mass-class and standard-area approximations; 7R2C uses independent EUReCA external/internal radiation weights.",
                "EUReCA 1C internal sensible gain allocation: "+cfg.get("TPY_eureca_5r1c_gain_allocation","physical")+" (iso50 aligns convective/radiative allocation with native 5R1C).",
                "TPY configured generic internal mass is represented as an equivalent internal surface for 2C only; assumed material resistance 0.10 m2K/W.",
                "Prescribed convective/radiative gains, effective outdoor-air conductance and setpoints are audited at the adapter/solver input boundary; EUReCA low-level solver does not emit a separate forcing report.",
                "Fixed 2009 non-leap hourly calendar and 744-hour preceding December warmup repeated by date. Native warmup weekdays may differ."
            ]}


def _eureca_construction(rec, role, scale, reverse, Material, AirGapMaterial, Construction):
    layers=copy.deepcopy(rec.get("layers",[]))
    if reverse:layers.reverse()
    if not layers:
        # Choose a homogeneous layer with exactly the supplied areal R and C.
        R=float(rec["resistance_m2k_w"]);C=float(rec.get("capacity_j_m2k",0.))
        if C>0:
            thick=max(.05,min(.95,C/1e7));layers=[{"kind":"solid","name":"equivalent","thickness_m":thick,
                "conductivity_w_mk":thick/R,"density_kg_m3":C/(1000.*thick),"specific_heat_j_kgk":1000.}]
        else:layers=[{"kind":"massless","name":"equivalent","resistance_m2k_w":R}]
    mats=[]
    for i,l in enumerate(layers):
        name=f"TPY_L{i}_{l.get('name','layer')}"
        if l["kind"]=="solid":
            mat=Material(name,thick=l["thickness_m"]*scale,cond=l["conductivity_w_mk"],
                         dens=l["density_kg_m3"],spec_heat=l["specific_heat_j_kgk"],
                         thermal_absorptance=l.get("solar_absorptance",rec.get("solar_absorptance",.6)))
        else:
            # Positive but negligible air capacitance; R must be exact.
            mat=AirGapMaterial(name,thick=.001*scale,thermal_resistance=l["resistance_m2k_w"]*scale)
        mats.append(mat)
    # Construction expects ext_absorptance on the first layer even if massless.
    if not hasattr(mats[0],"thermal_absorptance"):
        mats[0].thermal_absorptance=rec.get("solar_absorptance",.6)
    return Construction(rec.get("name","TPY_Construction"),mats,role)


class _EurecaParameterError(ValueError):
    def __init__(self,zid,parameters,diagnostics):
        super().__init__(f"EUReCA returned singular/nonpositive physical parameters for {zid}: {parameters}")
        self.parameters={k:(v if math.isfinite(v) else None) for k,v in parameters.items()}
        self.diagnostics=diagnostics


def _eureca_zone(entry,cfg,method,engine):
    ThermalZone,Material,AirGapMaterial,Construction,Surface,SurfaceInternalMass,SimpleWindow,*_=engine
    z=entry["zone"];ss=entry["surfaces"];zid=z["id"]
    exterior=[s for s in ss if s["boundary"] in ("outdoors","ground") and s["construction"]["kind"]=="opaque"]
    windows=[s for s in ss if s["construction"]["kind"]=="glazing"]
    groups={s["id"]:[] for s in exterior}
    for w in windows:
        host=w.get("TPY_source",{}).get("TPY_host_surface_id")
        candidates=[s for s in exterior if s["boundary"]=="outdoors" and np.dot(s["normal"],w["normal"])>.99999]
        match=next((s for s in candidates if s["id"]==host or s.get("TPY_source",{}).get("TPY_osm_handle")==host),None)
        if match is None and candidates:match=max(candidates,key=lambda s:s["area_m2"])
        if match is None:raise ValueError("Glazing has no coplanar opaque host for EUReCA: "+w["id"])
        groups[match["id"]].append(w)
    objs=[];audit=[];op_u={};window_u={}
    for i,s in enumerate(exterior):
        role="GroundFloor" if s["boundary"]=="ground" else ("Roof" if s["kind"]=="roof" or s["normal"][2]>.7 else "ExtWall")
        con=_eureca_construction(s["construction"],role,1.,False,Material,AirGapMaterial,Construction)
        direction=_orientation(s["normal"],cfg["north_axis_degrees"])
        # EUReCA azimuth is south=0, east=-90, and the convenience constructor
        # accepts that convention. Geometry is a nominal square for area/tilt.
        azi=((180.-direction["azimuth"]+180.)%360.)-180.
        tilt=direction["tilt"]
        ws=groups[s["id"]];wa=sum(w["area_m2"] for w in ws)
        parts=ws if ws else [None]
        for j,w in enumerate(parts):
            aw=w["area_m2"] if w else 0.;ao=s["area_m2"]*aw/wa if w else s["area_m2"]
            wwr=aw/(ao+aw)
            if wwr>.999:raise ValueError("EUReCA host WWR > 0.999: "+s["id"])
            win=None
            if w is not None:
                r=w["construction"]
                win=SimpleWindow(w["id"],r["u_w_m2k"],r["shgc"],
                                 visible_transmittance=r.get("visible_transmittance",.6) or .6,
                                 frame_factor=0.,shading_coef_int=1.,shading_coef_ext=1.)
                window_u[w["id"]]=float(win.u_value)*aw
            obj=Surface.from_area_azimuth_height(f"TPY_S{i}_{j}",ao+aw,tilt,azi,wwr=wwr,surface_type=role,construction=con,window=win)
            if abs(obj._opaque_area-ao)>1e-7*max(1.,ao) or abs(obj._glazed_area-aw)>1e-7*max(1.,aw):
                raise ValueError("EUReCA surface area mismatch.")
            objs.append(obj)
            audit.append({"surface_id":s["id"],"window_id":w["id"] if w else None,"zone_id":zid,
                          "opaque_area_m2":ao,"glazing_area_m2":aw,"u_opaque_w_m2k":float(con._u_value),
                          "u_glazing_w_m2k":float(win.u_value) if win else None})
        op_u[s["id"]]=float(con._u_value)*s["area_m2"]
    for i,s in enumerate(ss):
        if s["boundary"] not in ("interior","adiabatic"):continue
        shared=s["boundary"]=="interior";reverse=shared and zid==s["owners"][1]
        normal=np.asarray(s["normal"])*(-1 if reverse else 1)
        role="IntFloor" if normal[2]<-.7 else ("IntCeiling" if normal[2]>.7 else "IntWall")
        con=_eureca_construction(s["construction"],role,.5 if shared else 1.,reverse,Material,AirGapMaterial,Construction)
        objs.append(SurfaceInternalMass(f"TPY_I{i}",s["area_m2"],role,con))
    if method=="7R2C" and cfg.get("internal_mass_j_m2",0.)>0:
        area=cfg["internal_mass_area_ratio"]*z["floor_area_m2"]
        if area<=0:raise ValueError("Internal mass requires positive area.")
        rec={"name":"TPY_GenericInternalMass","resistance_m2k_w":.1,
             "capacity_j_m2k":cfg["internal_mass_j_m2"]*z["floor_area_m2"]/area}
        con=_eureca_construction(rec,"IntWall",1.,False,Material,AirGapMaterial,Construction)
        objs.append(SurfaceInternalMass("TPY_GenericInternalMass",area,"IntWall",con))
    tz=ThermalZone(zid,objs,net_floor_area=z["floor_area_m2"],volume=z["volume_m3"])
    if method=="5R1C":
        tz._ISO13790_params()
        attrs=("Htr_is","Htr_w","Htr_ms","Htr_em","Cm","Am","Atot","Htr_op")
        f=tz.Am/tz.Atot;loss=tz.Htr_w/(9.1*tz.Atot)
        if f+loss>1+1e-8:raise ValueError("EUReCA 1C negative surface gain fraction: "+zid)
    else:
        tz._VDI6007_params()
        attrs=("R1AW","R1IW","C1AW","C1IW","RrestAW","RalphaStarIL","RalphaStarAW","RalphaStarIW","UA_tot","Aaw_tot","Araum_tot")
    params={k:float(getattr(tz,k)) for k in attrs}
    if method=="7R2C" and cfg.get("TPY_2C_passive_split") and tz.RrestAW<=0 and tz.R1AW>0:
        # The series sum already excludes the internal parallel film. Reserve
        # the exterior film at the same 20 W/m²K used by the engine and assign
        # the remaining resistance to the opaque storage branch. Preserve UA.
        before=float(tz.RrestAW+tz.R1AW)
        exterior_film=1./(20.*float(tz.Aaw_tot))
        if math.isfinite(before) and before>exterior_film:
            audit.append(dict(zone_id=zid,TPY_reduction="experimental_film_split",
                              original_RrestAW=float(tz.RrestAW),original_R1AW=float(tz.R1AW),
                              new_RrestAW=exterior_film,new_R1AW=before-exterior_film))
            tz.RrestAW=params["RrestAW"]=exterior_film
            tz.R1AW=params["R1AW"]=before-exterior_film
    if any(not math.isfinite(x) or x<0 for x in params.values()) or any(x<=0 for k,x in params.items() if k!="Htr_w"):
        diag={}
        if method=="7R2C" and all(math.isfinite(params[k]) for k in ("UA_tot","R1AW","RrestAW")) and params["UA_tot"]>0:
            rges=1/params["UA_tot"]
            diag={"RgesAW_K_W":rges,"R1AW_K_W":params["R1AW"],
                  "interior_parallel_film_K_W":rges-params["R1AW"]-params["RrestAW"],
                  "RrestAW_K_W":params["RrestAW"],
                  "surface_conductance_and_area":audit,
                  "ground_opaque_area_m2":sum(s["area_m2"] for s in exterior if s["boundary"]=="ground"),
                  "glazed_area_m2":sum(s["area_m2"] for s in windows)}
        raise _EurecaParameterError(zid,params,diag)
    tz.reset_init_values(T=float(cfg["initial_temperature_c"]))
    return tz,params,op_u,window_u,audit


def _eureca_radiation(weather,cfg):
    from topologicpy.ThermalModel import _sun,_monthly_ground
    times=[t+dt.timedelta(minutes=30) for t in _year_times()]
    recs=weather["records"]
    sun=np.asarray([_sun(t,weather["location"],cfg["north_axis_degrees"]) for t in times])
    outside=np.array([r["dry_bulb_c"] for r in recs])
    ground=np.array([_monthly_ground(cfg["ground_temperature_c"],t,cfg.get("ground_interpolation","monthly")) for t in times])
    return sun,outside,ground,np.array([r["dni_w_m2"] for r in recs]),np.array([r["dhi_w_m2"] for r in recs]),np.array([r["ghi_w_m2"] for r in recs])


def _eureca_envelope_inputs(ss,cfg,op_u,window_u,forcing):
    sun,outside,ground,dni,dhi,ghi=forcing
    ext=np.zeros(_HOURS);rad=np.zeros(_HOURS);conv=np.zeros(_HOURS)
    opaque_u=sum(op_u.values());total_u=opaque_u+sum(window_u.values())
    for s in ss:
        sid=s["id"];boundary=s["boundary"]
        if boundary not in ("outdoors","ground"):continue
        rec=s["construction"];n=np.asarray(s["normal"]);shade=s.get("shade_factor",1.)
        cos=np.where(sun[:,2]>0,np.maximum(0.,sun@n),0.);beam=dni*cos*shade;sky=dhi*(1+n[2])/2*shade
        reflected=ghi*cfg["albedo"]*(1-n[2])/2*shade
        if sid in op_u:
            if boundary=="ground":temp=ground
            elif cfg.get("opaque_solar",True):temp=outside+rec.get("solar_absorptance",.6)*(beam+sky+reflected)*_films(rec,s["kind"],boundary)[2]
            else:temp=outside
            ext+=op_u[sid]*temp
        elif sid in window_u:
            area=s["area_m2"]
            if cfg.get("glazing_model")=="angular":
                from topologicpy.ThermalGlazing import normal_properties,angular_properties,diffuse_properties
                p=normal_properties(rec)
                t,_,a=angular_properties(cos,p["normal_transmittance"],p["normal_reflectance"],p["curve"]=="clear")
                dsky,dground=diffuse_properties(float(n[2]),p["normal_transmittance"],p["normal_reflectance"],p["curve"]=="clear")
                # Exact existing native optical components, no additional frame factor.
                optical=beam[:,None]*np.column_stack((t,np.zeros_like(t),a))+sky[:,None]*np.asarray(dsky)+reflected[:,None]*np.asarray(dground)
                absorbed=optical[:,2]*p["inward_fraction"]*area
                cf=min(.9,cfg.get("interior_convection_w_m2k",3.45)*_films(rec,s["kind"],boundary)[0])
                conv+=absorbed*cf;rad+=optical[:,0]*area+absorbed*(1-cf)
            else:rad+=(beam+sky+reflected)*area*rec["shgc"]
    t_op=ext/opaque_u
    t_eq=(ext+outside*sum(window_u.values()))/total_u
    return t_op,t_eq,conv,rad


def _eureca_run_translation(package,verifyForcings=True,progress=None):
    if package.get("schema")!="TPY_EUReCATranslation":raise ValueError("Unexpected EUReCA translation.")
    path,w=_weather(package["weather_file"])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=package["weather_sha256"]:
        raise ValueError("Weather file changed after translation.")
    engine=_eureca_engine();method=package["method"];cfg=package["config"];t0=time.perf_counter()
    weather_forcing=_eureca_radiation(w,cfg);outside=weather_forcing[1]
    out={};summary={};audits=[];surface_audit=[];parameters={};prep=solve=0.
    for k,entry in enumerate(package["zones"],1):
        z=entry["zone"];zid=z["id"];start=time.perf_counter()
        tz,params,op_u,win_u,sa=_eureca_zone(entry,cfg,method,engine);surface_audit.extend(sa);parameters[zid]=params
        top,teq,solar_conv,solar_rad=_eureca_envelope_inputs(entry["surfaces"],cfg,op_u,win_u,weather_forcing)
        p=entry["profiles"];conv=np.asarray(p["convective_w"]);rad=np.asarray(p["radiant_w"])
        hve=np.asarray(p["h_ve_w_k"]);lo=np.asarray(p["heating_setpoint_c"]);hi=np.asarray(p["cooling_setpoint_c"])
        if any(x.shape!=(_HOURS,) or not np.isfinite(x).all() for x in (conv,rad,hve,lo,hi,top,teq,solar_conv,solar_rad)):
            raise ValueError("Invalid EUReCA solver forcing arrays: "+zid)
        if min(conv.min(),rad.min(),hve.min())<-1e-8 or (not p["free_floating"] and np.any(lo>=hi)):
            raise ValueError("Invalid EUReCA solver forcing: "+zid)
        # Explicitly construct the heat sources for the published EUReCA network.
        if method=="5R1C":
            allocation=cfg.get("TPY_eureca_5r1c_gain_allocation","physical")
            if allocation not in ("physical","iso50"):raise ValueError("Invalid EUReCA 1C gain allocation.")
            if allocation=="iso50":
                conv=rad=(conv+rad)*.5
            f=tz.Am/tz.Atot;loss=tz.Htr_w/(9.1*tz.Atot)
            phi=np.column_stack((conv+solar_conv,(1-f-loss)*(rad+solar_rad),
                                 f*(rad+solar_rad)+tz.Htr_em*(top-outside)))
            expected=conv+solar_conv+(1-loss)*(rad+solar_rad)+tz.Htr_em*(top-outside)
        else:
            f=tz.Aaw_tot/tz.Araum_tot
            phi=np.column_stack((conv+solar_conv,f*(rad+solar_rad),(1-f)*(rad+solar_rad)))
            expected=conv+solar_conv+rad+solar_rad
        err=float(np.max(np.abs(phi.sum(axis=1)-expected)))
        audit={"zone_id":zid,"metric":"sensible_node_input_conservation_w","max_abs_error":err,"pass":err<1e-6,
               "scope":"adapter forcing conservation; engine does not report forcing separately"}
        audits.append(audit);prep+=time.perf_counter()-start
        if verifyForcings and not audit["pass"]:raise ValueError("EUReCA input heat balance failed.")
        start=time.perf_counter()
        data=np.zeros((_HOURS,5));free=p["free_floating"]
        maxh=z.get("max_heating_w");maxc=z.get("max_cooling_w")
        for i in [*range(_HOURS-744,_HOURS),*range(_HOURS)]:
            hv=[0.,float(hve[i])];te=float(outside[i]);q=phi[i]
            if method=="5R1C":
                def call(flag,**kwargs):return tz.sensible_balance_1C(flag,hv,te,te,q,**kwargs)
                x=call("phiset",phi_HC_set=0.);ai,qi=1,0
            else:
                def call(flag,**kwargs):return tz.sensible_balance_2C(flag,hv,te,float(teq[i]),te,q,**kwargs)
                x=call("phiset",phi_HC_set=0.);ai,qi=3,4
            if not free and (x[ai]<lo[i] or x[ai]>hi[i]):
                heating=x[ai]<lo[i]
                x=call("Tset",T_set=float(lo[i] if heating else hi[i]))
                limit=maxh if heating else maxc
                if limit is not None and abs(x[qi])>limit:
                    x=call("phiset",phi_HC_set=float(limit if heating else -limit))
            ta=float(x[ai]);load=float(x[qi])
            if method=="5R1C":
                tr=float(x[2]);tz.Tm0=[float(x[3])]*2
            else:
                tr=float(x[1]*f+x[5]*(1-f));tz.Tm0=[float(x[0]),float(x[6])]
            tz.Ta0=ta
            data[i]=[max(load,0.),max(-load,0.),ta,tr,(ta+tr)/2.]
        if not np.isfinite(data).all():raise ValueError("Nonfinite EUReCA simulation: "+zid)
        solve+=time.perf_counter()-start
        out[zid]={name:data[:,i].tolist() for i,name in enumerate(("heating_w","cooling_w","air_c","radiant_c","operative_c"))}
        summary[zid]={name:val for i,kind in enumerate(("heating","cooling"))
                      for name,val in ((kind+"_kwh",float(data[:,i].sum()/1000)),("peak_"+kind+"_w",float(data[:,i].max())))}
        if progress:progress(f"EUReCA {method}: {k}/{len(package['zones'])} zones complete")
    h=np.sum([x["heating_w"] for x in out.values()],axis=0);c=np.sum([x["cooling_w"] for x in out.values()],axis=0)
    return {"schema":"TPY_ThermalResults","schema_version":1,"backend":"eureca","method":method,
            "parameterization":"TPY_experimental_film_split" if cfg.get("TPY_2C_passive_split") else "strict",
            "engine_version":engine[-2],"engine_commit":engine[-1],"model_hash":package["canonical_sha256"],
            "weather_sha256":package["weather_sha256"],"holidays":package["holidays"],
            "timestamps":[t.isoformat() for t in _year_times()],"timestep_seconds":3600,"store_every":1,
            "zones":out,"zone_summary":summary,"building":{"heating_kwh":float(h.sum()/1000),"cooling_kwh":float(c.sum()/1000),
                "peak_heating_w":float(h.max()),"peak_cooling_w":float(c.max()),"series":{"heating_w":h.tolist(),"cooling_w":c.tolist()}},
            "forcing_audit":audits,"forcing_audit_pass":all(a["pass"] for a in audits),
            "simulation_flags":{"include_solar":True,"include_internal_gains":True,"include_ventilation":True},
            "surface_audit":surface_audit,"engine_parameters":parameters,"translation_differences":package["differences"],
            "timing":{"translation_seconds":package["translation_seconds"],"engine_call_seconds":time.perf_counter()-t0,
                      "parameterization_and_forcing_seconds":prep,"time_stepping_seconds":solve},
            "load_basis":"Ideal sensible heat demand (W / kWh). EUReCA low-level zone solver, controlled TPY forcings."}


_FABRIC_CASES = (600, 610, 620, 630, 640, 650, 660, 670, 680, 685, 695, 900, 910, 920, 930, 940, 950, 960, 980, 985, 995)


def _fabric_model(case):
    from copy import deepcopy
    def assembly(name, inside_first):
        layers=[]
        for d,k,r,c in reversed(inside_first):
            layers.append(dict(kind="solid" if r else "massless",thickness_m=d,conductivity_w_mk=k,density_kg_m3=r,
                specific_heat_j_kgk=c,resistance_m2k_w=d/k,capacity_j_m2k=d*r*c))
        return dict(name=name,kind="opaque",layers=layers,solar_absorptance=.6,
            resistance_m2k_w=sum(x["resistance_m2k_w"] for x in layers),capacity_j_m2k=sum(x["capacity_j_m2k"] for x in layers))

    def profile(hour,values,kind="temperature"):
        day=[[0,420,hour*60],values]
        return dict(kind=kind,default=day,holiday=day,summer=day,winter=day,rules=[])

    def make(case):
        heavy=case>=900
        variant=case-300 if heavy else case
        if case==960:heavy=False
        insulated=variant in (680,695)
        model=ThermalGraph.NativeModel(ThermalGraph.DenverCases()['D600'])
        s=model['surfaces']
        z=dict(id="Test",name="Test",floor_area_m2=48.,volume_m3=129.6,category="ClosedOffice",
               conditioning=dict(mode="conditioned",heating=20.,cooling=27.),program=model["zones"][0]["program"])
        zones=[z]; schedules={}
        def materials(heavy):
            wall=assembly("wall",[(.1,.51,1400,1000) if heavy else (.012,.16,950,840),
                ((.2452 if heavy else .25),.04,10,1400) if insulated else ((.0615,.04,10,1400) if heavy else (.066,.04,12,840)),
                (.009,.14,530,900)])
            roof=assembly("roof",[(.010,.16,950,840),(.4,.04,12,840) if insulated else (.1118,.04,12,840),(.019,.14,530,900)])
            floor=assembly("floor",[(.08,1.13,1400,1000),(1.007,.04,0,0)] if heavy else [(.025,.14,650,1200),(1.003,.04,0,0)])
            return dict(wall=wall,roof=roof,floor=floor)
        mats=materials(heavy)
        if case==960:
            sun=deepcopy(z);sun.update(id="Sun",name="Sun",floor_area_m2=16.,volume_m3=43.2,conditioning="unconditioned",
                program=dict(ventilation=dict(per_zone=z['program']['ventilation']['per_zone']/3)))
            zones.append(sun)
            for f in s:
                if f['id'] in ('south','left','right'):f['owners']=['Sun']
            for f in list(s):
                if f['id'] in ('west','east','floor','roof'):
                    a=deepcopy(f);a['owners']=['Sun'];a['id']='sun_'+f['id'];a['area_m2']/=3;s.append(a)
            s.append(dict(id='shared',owners=['Test','Sun'],area_m2=21.6,boundary='interior',kind='wall',normal=[0,-1,0],
                          construction=assembly("common",[(.2,.51,1400,1000)])))
        for f in s:
            if f['kind']!='window' and f['id']!='shared':
                f['construction']=deepcopy((materials(True) if f['owners']==['Sun'] else mats)[f['kind']])
            if variant in (620,630):
                if f['id']=='south':f['area_m2']+=12
                if f['id'] in ('east','west'):f['area_m2']-=6
                if f['kind']=='window':f['normal']=[1 if f['id']=='left' else -1,0,0]
            if f['kind']=='window' and case in (660,670):
                u,g=(1/(.55814+.00318+.00305+1/4.5+1/17.8),.44) if case==660 else (1/(.00305+1/7.8+1/16),.864)
                f['construction']=dict(kind='glazing',name=str(case),shgc=g,u_w_m2k=u,capacity_j_m2k=0.)
        if variant==640:
            schedules["heat"]=profile(23,[10.,20.,10.]);z["heating_schedule"]="heat"
        if variant==650:
            z['conditioning']['heating']=-999.
            schedules["cool"]=profile(18,[999.,27.,999.]);z["cooling_schedule"]="cool"
            vent=z['program']['ventilation'];factor=1+1700/(.5*129.6)
            vent["per_zone"]*=factor;vent["schedule"]="vent"
            schedules["vent"]=profile(18,[1.,1/factor,1.],"fractional")
        if variant in (685,695):
            schedules["fixed"]=profile(23,[20.,20.,20.]);z.update(heating_schedule="fixed",cooling_schedule="fixed")
        for f in s:
            c=f["construction"]
            hc,he={"wall":(2.2,11.9),"roof":(1.8,14.4),"floor":(2.2,.8),"window":(2.4,8.)}[f["kind"]]
            c["TPY_films"]=dict(inside_convective=hc,inside_radiative=5.13,outside_convective=he,outside_radiative=4.14)
            if f["kind"]=="window":
                core={660:.55814+.00318+.00305,670:.00305}.get(case,1/5.208+.006096)
                c["u_w_m2k"]=1/(core+1/(hc+5.13)+1/(he+4.14))
            if f["boundary"]=="outdoors":c["TPY_sky_deficit_k"]=11.
            if f["kind"]=="window":
                if variant in (610,630):c["TPY_recess_m"]=[3.,2.,1.,.5,1. if variant==630 else 0.]
                curve,diffuse={660:([.440,.443,.438,.432,.422,.403,.361,.278,.148,0.],.377),
                   670:([.864,.864,.862,.859,.851,.831,.785,.673,.424,0.],.787)}.get(case,
                   ([.769,.768,.766,.761,.748,.718,.651,.509,.267,0.],.670))
                c["TPY_g_table"]=dict(interpolation="cosine",angles_deg=list(range(0,91,10)),g=curve,diffuse=diffuse)
        return ThermalModel.ByZones(zones,s,method="ElementRC",solarModel="surface",schedules=schedules,glazingModel="angular",elementDiscretization="five_node")

    return make(case)
