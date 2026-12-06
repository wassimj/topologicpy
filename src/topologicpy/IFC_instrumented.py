# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
#
# Pure-Python IFC topology importer for TopologicPy.
# This module intentionally avoids IfcOpenShell for geometry extraction.
# It parses IFC STEP text directly and converts supported IFC geometry
# constructs to TopologicPy topologies via Topology.ByGeometry.
#
# It is a benchmark / experimental importer, not a complete IFC geometric kernel.
# Supported constructs include common IFC2X3/IFC4 LOD100-LOD200 geometry:
# - IfcExtrudedAreaSolid from arbitrary closed/void profiles, rectangles, circles
# - IfcShellBasedSurfaceModel / IfcFaceBasedSurfaceModel
# - IfcFacetedBrep / IfcClosedShell / IfcOpenShell / IfcFace / IfcPolyLoop
# - IfcBoundingBox
# - IfcPolyline / IfcIndexedPolyCurve
# - IfcMappedItem / IfcRepresentationMap
# - Native solid Boolean operations and product opening subtraction
# - IfcLocalPlacement and Axis2Placement transforms

from __future__ import annotations

# The optional exporter is loaded only when exporting. Reading IFC and IDS
# assessment must not import its IfcOpenShell dependency.
IFCReferenceViewExporter = None
IFCExportConfig = None

import math
import os
import re
import time
import uuid
from numbers import Real, Integral
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


# Opt-in native intersection diagnostic. No geometry repair or tolerance changes.
# Set TOPOLOGICPY_IFC_INTERSECTION_TRACE to a fresh output directory before running.
# Two rolling JSONL journals per thread preserve the most recent operands even if
# a native crash prevents the call from returning. WKB preserves coordinates;
# precision-grid metadata is recorded separately because WKB does not store it.
_ifc_trace_local = None


def _ifc_trace_intersection(left, right, site):
    directory = os.environ.get("TOPOLOGICPY_IFC_INTERSECTION_TRACE")
    if not directory:
        return left.intersection(right)
    import json
    import threading
    import shapely
    global _ifc_trace_local
    if _ifc_trace_local is None:
        _ifc_trace_local = threading.local()
    state = getattr(_ifc_trace_local, "state", None)
    key = (os.getpid(), threading.get_ident(), os.path.abspath(directory))
    if state is None or state["key"] != key:
        if state is not None:
            state["stream"].close()
        os.makedirs(key[2], exist_ok=True)
        stem = os.path.join(key[2], f"intersection-{key[0]}-{key[1]}-{uuid.uuid4().hex[:8]}")
        state = {"key": key, "stem": stem, "slot": 0, "size": 0, "seq": 0,
                 "stream": open(stem + ".0.jsonl", "wb", buffering=0)}
        _ifc_trace_local.state = state
    state["seq"] += 1
    seq = state["seq"]
    # Serialize without normalization, snapping or repair. Record failures as
    # such rather than altering the geometry passed into the original operation.
    record = {"event": "start", "seq": seq, "site": site}
    try:
        record.update(a_wkb=left.wkb_hex, b_wkb=right.wkb_hex,
                      a_precision=float(shapely.get_precision(left)),
                      b_precision=float(shapely.get_precision(right)))
    except Exception as exc:
        record["capture_error"] = repr(exc)
    payload = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
    # Rotate only before a START so its completion stays in the same file.
    # A single oversized operand pair is retained intact.
    if state["size"] and state["size"] + len(payload) > 16 * 1024 * 1024:
        state["stream"].close()
        state["slot"] ^= 1
        state["stream"] = open(state["stem"] + f'.{state["slot"]}.jsonl', "wb", buffering=0)
        state["size"] = 0
    def write(data):
        # Unbuffered writes survive worker termination (not a machine/power loss).
        view = memoryview(data)
        while view:
            written = state["stream"].write(view)
            if not written:
                raise OSError("IFC intersection diagnostic write failed")
            view = view[written:]
        state["size"] += len(data)
    write(payload)
    try:
        result = left.intersection(right)
    except BaseException as exc:
        write((json.dumps({"event": "exception", "seq": seq, "error": repr(exc)}) + "\n").encode("utf-8"))
        raise
    write(f'{{"event":"return","seq":{seq}}}\n'.encode("utf-8"))
    return result


Ref = Tuple[str, int]
Call = Tuple[str, str, list]


class IFCLogicalUnknown(str):
    """STEP logical UNKNOWN, distinguished from a literal string value."""
    pass


@dataclass
class IFCFastEntity:
    id: int
    type: str
    args: list

    def is_a(self, name: Optional[str] = None):
        if name is None:
            return self.type
        return self.type.lower() == str(name).lower()

    def __repr__(self):
        return f"#{self.id}={self.type}(...)"

@dataclass
class IFCModel:
    """
    Stores one parsed IFC document in memory.

    The model owns the parsed ``IFCFastEntity`` dictionary together with source
    metadata and caches that can be reused by subsequent IFC operations. The
    input entity dictionary is retained by reference rather than copied so that
    future semantic and exporter operations can modify one shared in-memory
    model.

    Parameters
    ----------
    entities : dict
        Parsed IFC entities keyed by STEP id.
    sourcePath : str , optional
        Original IFC path, when known. Default is None.
    schema : str , optional
        IFC schema identifier, such as ``IFC2X3`` or ``IFC4``. Default is None.
    header : str , optional
        Preserved STEP HEADER section. Default is None.
    modelId : str , optional
        Unique identifier for this in-memory model. A UUID is generated by
        default.
    revision : int , optional
        In-memory model revision. Default is 0.
    dirty : bool , optional
        Indicates whether the model differs from its source. Default is False.

    Notes
    -----
    ``nextEntityId`` is initialized to one greater than the largest existing
    STEP id. The cache dictionaries are intentionally empty at creation and will
    be populated lazily by later stages of the IFC API refactor.
    """

    entities: Dict[int, IFCFastEntity]
    sourcePath: Optional[str] = None
    schema: Optional[str] = None
    header: Optional[str] = None
    modelId: str = field(default_factory=lambda: uuid.uuid4().hex)
    revision: int = 0
    dirty: bool = False
    metadataCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    placementCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    meshCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    topologyCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    propertyCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    tripleCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    summaryCache: Dict[Any, Any] = field(default_factory=dict, repr=False)
    indexes: Dict[str, Any] = field(default_factory=dict, repr=False)
    nextEntityId: int = field(init=False)

    def __post_init__(self):
        if not isinstance(self.entities, dict):
            raise TypeError("IFCModel.entities must be a dictionary.")

        if isinstance(self.sourcePath, str) and self.sourcePath.strip():
            self.sourcePath = os.path.abspath(self.sourcePath.strip())
        else:
            self.sourcePath = None

        if self.schema is not None:
            schema = str(self.schema).strip().upper()
            self.schema = schema or None

        if self.header is not None:
            header = str(self.header).strip()
            self.header = header or None

        self.modelId = str(self.modelId or uuid.uuid4().hex)
        self.revision = max(0, int(self.revision or 0))
        self.dirty = bool(self.dirty)
        self.nextEntityId = max(
            (key for key in self.entities if isinstance(key, int)),
            default=0,
        ) + 1

    def __contains__(self, entityId):
        return entityId in self.entities

    def __getitem__(self, entityId):
        return self.entities[entityId]

    def __len__(self):
        return len(self.entities)

    def __repr__(self):
        source = self.sourcePath or "<memory>"
        schema = self.schema or "UNKNOWN"
        return (
            f"<IFCModel schema={schema} entities={len(self.entities)} "
            f"revision={self.revision} source={source!r}>"
        )

    def get(self, entityId, default=None):
        """Returns the entity at the input STEP id."""
        return self.entities.get(entityId, default)

    def items(self):
        """Returns the model entity items view."""
        return self.entities.items()

    def keys(self):
        """Returns the model entity keys view."""
        return self.entities.keys()

    def values(self):
        """Returns the model entity values view."""
        return self.entities.values()

    def invalidateCaches(self, geometry: bool = False):
        """Invalidates cached data after an in-memory model modification."""
        self.metadataCache.clear()
        self.propertyCache.clear()
        self.tripleCache.clear()
        self.summaryCache.clear()
        self.indexes.clear()
        if geometry:
            self.placementCache.clear()
            self.meshCache.clear()
            self.topologyCache.clear()
        return self

    def touch(self, geometry: bool = False):
        """Marks the model as modified and invalidates affected caches."""
        self.revision += 1
        self.dirty = True
        self.nextEntityId = max(
            self.nextEntityId,
            max((key for key in self.entities if isinstance(key, int)), default=0) + 1,
        )
        self.invalidateCaches(geometry=geometry)
        return self

class IFCEntity:
    """
    Lightweight dynamic wrapper around an IFCFastEntity.

    This class exposes IFC root attributes, extracted properties,
    quantities, classifications, materials, and type information
    through Python attribute access.

    Example
    -------
    wall = IFC.Object(file, globalId)

    print(wall.GlobalId)
    print(wall.Name)
    print(wall.FireRating)
    print(wall.Materials)
    """

    _ROOT_ATTRS = {
        "GlobalId": 0,
        "OwnerHistory": 1,
        "Name": 2,
        "Description": 3,
    }

    def __init__(self, entity, entities=None, properties=None):
        self._entity = entity
        self._entities = entities or {}
        self._properties = properties or {}

    def __repr__(self):
        gid = self.GlobalId or ""
        return f"<{self.IFCType} #{self.IFCId} {gid}>"

    @property
    def IFCId(self):
        return self._entity.id if self._entity is not None else None

    @property
    def IFCKey(self):
        return f"#{self._entity.id}" if self._entity is not None else None

    @property
    def IFCType(self):
        if self._entity is None:
            return None

        t = self._entity.type

        if str(t).upper().startswith("IFC"):
            return "Ifc" + str(t)[3:].lower().title().replace("_", "")

        return t

    @property
    def Entity(self):
        """
        Returns the wrapped IFCFastEntity.
        """
        return self._entity

    @property
    def Properties(self):
        return self._properties.get("properties", {})

    @property
    def TypeProperties(self):
        return self._properties.get("type_properties", {})

    @property
    def Quantities(self):
        return self._properties.get("quantities", {})

    @property
    def TypeQuantities(self):
        return self._properties.get("type_quantities", {})

    @property
    def Classifications(self):
        return self._properties.get("classifications", [])

    @property
    def Materials(self):
        return self._properties.get("materials", [])

    @property
    def Type(self):
        return self._properties.get("type", None)

    def is_a(self, name=None):
        if self._entity is None:
            return None if name is None else False

        return self._entity.is_a(name)

    def Attribute(self, name, default=None):
        """
        Returns an attribute/property safely.
        """

        try:
            return getattr(self, name)
        except Exception:
            return default

    def ToDict(self):
        """
        Returns a serializable dictionary representation.
        """

        return {
            "ifc_id": self.IFCId,
            "ifc_key": self.IFCKey,
            "ifc_type": self.IFCType,
            "global_id": self.GlobalId,
            "name": self.Name,
            "description": self.Description,
            "properties": self.Properties,
            "type_properties": self.TypeProperties,
            "quantities": self.Quantities,
            "type_quantities": self.TypeQuantities,
            "classifications": self.Classifications,
            "materials": self.Materials,
            "type": self.Type,
        }

    def _normalise_name(self, value):
        if value is None:
            return ""

        return "".join(
            ch for ch in str(value).strip().lower()
            if ch.isalnum()
        )

    def _lookup_in_grouped_dict(self, grouped, name):
        """
        Searches grouped property dictionaries.

        Supports:
        - FireRating
        - Pset_WallCommon.FireRating
        """

        target = self._normalise_name(name)

        if not isinstance(grouped, dict):
            return None

        # Direct property search.
        for group_name, values in grouped.items():
            if not isinstance(values, dict):
                continue

            for key, value in values.items():
                if self._normalise_name(key) == target:
                    return value

        # Qualified search.
        if "." in str(name):
            group_part, key_part = str(name).split(".", 1)

            group_target = self._normalise_name(group_part)
            key_target = self._normalise_name(key_part)

            for group_name, values in grouped.items():
                if self._normalise_name(group_name) != group_target:
                    continue

                if not isinstance(values, dict):
                    continue

                for key, value in values.items():
                    if self._normalise_name(key) == key_target:
                        return value

        return None

    def __getattr__(self, name):
        """
        Dynamic IFC-style attribute lookup.

        Lookup order:
        1. IFC root attributes
        2. instance properties
        3. type properties
        4. instance quantities
        5. type quantities
        """

        # IFC root attributes.
        if name in IFCEntity._ROOT_ATTRS:
            index = IFCEntity._ROOT_ATTRS[name]

            try:
                return IFCFastTopology._root_attr(self._entity, index)
            except Exception:
                return None

        # Instance properties.
        value = self._lookup_in_grouped_dict(
            self.Properties,
            name
        )

        if value is not None:
            return value

        # Type properties.
        value = self._lookup_in_grouped_dict(
            self.TypeProperties,
            name
        )

        if value is not None:
            return value

        # Instance quantities.
        value = self._lookup_in_grouped_dict(
            self.Quantities,
            name
        )

        if value is not None:
            return value

        # Type quantities.
        value = self._lookup_in_grouped_dict(
            self.TypeQuantities,
            name
        )

        if value is not None:
            return value

        raise AttributeError(
            f"{self.IFCType} has no attribute '{name}'"
        )

class IFCFastTopology:
    """
    Experimental pure-Python IFC importer for TopologicPy topologies.

    Geometry parsing and mesh construction backend for the IFC public API.
    Legacy topology entry points delegate to IFC rather than duplicating it.

    Simple geometry uses direct mesh construction. Faces with holes and solid
    Booleans use the configured native kernel. Unsupported Boolean operands and
    advanced surfaces raise ValueError rather than returning misleading geometry.
    """

    _REC_HEAD_RE = re.compile(rb"^\s*#\s*(\d+)\s*=\s*([A-Z][A-Z0-9_]*)\s*\(", re.I)

    _PRODUCT_TYPES = {
        "IFCACTUATOR", "IFCAIRTERMINAL", "IFCAIRTERMINALBOX", "IFCAIRTOAIRHEATRECOVERY",
        "IFCALARM", "IFCANNOTATION", "IFCBEAM", "IFCBEAMSTANDARDCASE", "IFCBOILER",
        "IFCBUILDING", "IFCBUILDINGELEMENTPART", "IFCBUILDINGELEMENTPROXY", "IFCBUILDINGSTOREY",
        "IFCBURNER", "IFCCHILLER", "IFCCHIMNEY", "IFCCIVILELEMENT", "IFCCOLUMN",
        "IFCCOLUMNSTANDARDCASE", "IFCCOMPRESSOR", "IFCCONDENSER", "IFCCONTROLLER",
        "IFCCOOLEDBEAM", "IFCCOOLINGTOWER", "IFCCOVERING", "IFCCURTAINWALL", "IFCDAMPER",
        "IFCDISCRETEACCESSORY", "IFCDISTRIBUTIONCHAMBERELEMENT", "IFCDISTRIBUTIONCONTROLELEMENT",
        "IFCDISTRIBUTIONELEMENT", "IFCDISTRIBUTIONFLOWELEMENT", "IFCDOOR", "IFCDOORSTANDARDCASE",
        "IFCELECTRICAPPLIANCE", "IFCELECTRICDISTRIBUTIONBOARD", "IFCELECTRICFLOWSTORAGEDEVICE",
        "IFCELECTRICGENERATOR", "IFCELECTRICMOTOR", "IFCELECTRICTIMECONTROL", "IFCELEMENTASSEMBLY",
        "IFCENERGYCONVERSIONDEVICE", "IFCEVAPORATIVECOOLER", "IFCEVAPORATOR", "IFCFAN",
        "IFCFASTENER", "IFCFILTER", "IFCFIRESUPPRESSIONTERMINAL", "IFCFLOWCONTROLLER",
        "IFCFLOWFITTING", "IFCFLOWINSTRUMENT", "IFCFLOWMOVINGDEVICE", "IFCFLOWSEGMENT",
        "IFCFLOWSTORAGEDEVICE", "IFCFLOWTERMINAL", "IFCFLOWTREATMENTDEVICE", "IFCFOOTING",
        "IFCFURNISHINGELEMENT", "IFCFURNITURE", "IFCGEOGRAPHICELEMENT", "IFCGRID", "IFCGRIDAXIS",
        "IFCHEATEXCHANGER", "IFCHUMIDIFIER", "IFCINTERCEPTOR", "IFCJUNCTIONBOX", "IFCLAMP",
        "IFCLIGHTFIXTURE", "IFCMECHANICALFASTENER", "IFCMEMBER", "IFCMEMBERSTANDARDCASE",
        "IFCMOTORCONNECTION", "IFCOPENINGELEMENT", "IFCPILE", "IFCPIPEFITTING", "IFCPIPESEGMENT",
        "IFCPLATE", "IFCPLATESTANDARDCASE", "IFCPROJECT", "IFCPROJECTIONELEMENT", "IFCPROTECTIVEDEVICE",
        "IFCPROTECTIVEDEVICETRIPPINGUNIT", "IFCPUMP", "IFCRAILING", "IFCRAMP", "IFCRAMPFLIGHT",
        "IFCREINFORCINGBAR", "IFCREINFORCINGMESH", "IFCROOF", "IFCSANITARYTERMINAL", "IFCSHADINGDEVICE",
        "IFCSITE", "IFCSLAB", "IFCSLABELEMENTEDCASE", "IFCSLABSTANDARDCASE", "IFCSPACE",
        "IFCSPATIALELEMENT", "IFCSPATIALSTRUCTUREELEMENT", "IFCSTACKTERMINAL", "IFCSTAIR",
        "IFCSTAIRFLIGHT", "IFCSWITCHINGDEVICE", "IFCSYSTEMFURNITUREELEMENT", "IFCTANK",
        "IFCTRANSPORTELEMENT", "IFCTUBEBUNDLE", "IFCUNITARYCONTROLELEMENT", "IFCUNITARYEQUIPMENT",
        "IFCVALVE", "IFCVIRTUALELEMENT", "IFCWALL", "IFCWALLELEMENTEDCASE", "IFCWALLSTANDARDCASE",
        "IFCWASTETERMINAL", "IFCWINDOW", "IFCWINDOWSTANDARDCASE",
    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------


    @staticmethod
    def OpeningElementsByFillingType(
        entities: Dict[int, IFCFastEntity],
        fillingTypes: list = None,
        silent: bool = False,
    ) -> list:
        """
        Returns IfcOpeningElement entities that are filled by the requested IFC element types.

        Typical use:
            OpeningElementsByFillingType(entities, ["IfcDoor"])
            OpeningElementsByFillingType(entities, ["IfcWindow"])
        """

        if fillingTypes is None:
            fillingTypes = ["IfcDoor"]

        fillingTypes = {t.lower() for t in fillingTypes}
        openings = []
        seen = set()

        def _get_attr(entity, name, default=None):
            if entity is None:
                return default

            if hasattr(entity, name):
                return getattr(entity, name)

            attrs = getattr(entity, "attributes", None)
            if isinstance(attrs, dict):
                return attrs.get(name, default)

            data = getattr(entity, "data", None)
            if isinstance(data, dict):
                return data.get(name, default)

            if isinstance(entity, dict):
                return entity.get(name, default)

            return default

        def _ref_id(value):
            if value is None:
                return None

            if isinstance(value, int):
                return value

            if isinstance(value, str):
                value = value.strip()
                if value.startswith("#"):
                    value = value[1:]
                if value.isdigit():
                    return int(value)
                return None

            entity_id = getattr(value, "id", None)
            if isinstance(entity_id, int):
                return entity_id

            if callable(entity_id):
                try:
                    return entity_id()
                except Exception:
                    return None

            return None

        for rel in entities.values():
            rel_type = getattr(rel, "type", None)
            if not isinstance(rel_type, str):
                continue

            if rel_type.lower() != "ifcrelfillselement":
                continue

            opening_ref = _get_attr(rel, "RelatingOpeningElement")
            filling_ref = _get_attr(rel, "RelatedBuildingElement")

            opening_id = _ref_id(opening_ref)
            filling_id = _ref_id(filling_ref)

            if opening_id is None or filling_id is None:
                continue

            opening = entities.get(opening_id)
            filling = entities.get(filling_id)

            if opening is None or filling is None:
                continue

            opening_type = getattr(opening, "type", "").lower()
            filling_type = getattr(filling, "type", "").lower()

            if opening_type != "ifcopeningelement":
                continue

            if filling_type not in fillingTypes:
                continue

            if opening_id not in seen:
                openings.append(opening)
                seen.add(opening_id)

        if not openings and not silent:
            print(
                "IFCFastTopology.OpeningElementsByFillingType - Warning: "
                "No matching IfcOpeningElement entities were found. "
                "The IFC file may not contain IfcRelFillsElement relationships."
            )

        return openings
    
    @staticmethod
    def TopologiesByPath(path: str,
                         includeTypes: list = [],
                         excludeTypes: list = [],
                         dictionaryMode: str = "basic",
                         clean: bool = False,
                         scale: Optional[float] = None,
                         topologyType: str = None,
                         circleSides: int = 24,
                         ontology: bool = True,
                         epsilon: float = 0.01,
                         angTolerance: float = 0.1,
                         tolerance: float = 0.0001,
                         silent: bool = False) -> list:
        """
        Imports IFC product geometry from a file path into TopologicPy topologies.

        Parameters
        ----------
        path : str
            The path to the input IFC file.
        includeTypes : list , optional
            The list of IFC entity types to include. If empty, all supported types are
            included. Default is [].
        excludeTypes : list , optional
            The list of IFC entity types to exclude. Default is [].
        dictionaryMode : str , optional
            The dictionary import mode. Options are "none", "basic", and "full".
            Default is "basic".
        clean : bool , optional
            If set to True, the imported topologies are cleaned. Default is False.
        scale : float , optional
            Deprecated raw-coordinate multiplier. Default is None, which converts
            IFC length units to metres. An explicit finite, positive value
            overrides automatic unit conversion and keeps legacy behavior.
        topologyType : str , optional
            The desired output topology type. If set to None, the method returns the
            most appropriate topology type for each imported product. Default is None.
        circleSides : int , optional
            The number of sides used to approximate circular geometry. Default is 24.
        ontology : bool , optional
            If set to True, ontology metadata and semantic class annotations are added
            to the imported topologies. Default is True.
        epsilon : float , optional
            The geometric epsilon used during import. Default is 0.01.
        angTolerance : float , optional
            The angular tolerance used during import. Default is 0.1.
        tolerance : float , optional
            The desired tolerance. Default is 0.0001.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            The list of imported TopologicPy topologies.

        """
        return IFC.TopologiesByPath(
            path,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            clean=clean,
            scale=scale,
            topologyType=topologyType,
            circleSides=circleSides,
            ontology=ontology,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def TopologiesByFile(file,
                         includeTypes: list = [],
                         excludeTypes: list = [],
                         dictionaryMode: str = "basic",
                         clean: bool = False,
                         scale: Optional[float] = None,
                         topologyType: str = None,
                         circleSides: int = 24,
                         ontology: bool = True,
                         epsilon: float = 0.01,
                         angTolerance: float = 0.1,
                         tolerance: float = 0.0001,
                         silent: bool = False) -> list:


        """
        Imports IFC product geometry from a file path into TopologicPy topologies.

        Parameters
        ----------
        file : str or ifcopenshell.file-like object
            Prefer passing a path string. If an ifcopenshell file-like object is
            supplied, this method attempts to serialise it to STEP text.
        includeTypes : list , optional
            The list of IFC entity types to include. If empty, all supported types are
            included. Default is [].
        excludeTypes : list , optional
            The list of IFC entity types to exclude. Default is [].
        dictionaryMode : str , optional
            The dictionary import mode. Options are "none", "basic", and "full".
            Default is "basic".
        clean : bool , optional
            If set to True, the imported topologies are cleaned. Default is False.
        scale : float , optional
            Deprecated raw-coordinate multiplier. Default is None, which converts
            IFC length units to metres. An explicit finite, positive value
            overrides automatic unit conversion and keeps legacy behavior.
        topologyType : str , optional
            The desired output topology type. If set to None, the method returns the
            most appropriate topology type for each imported product. Default is None.
        circleSides : int , optional
            The number of sides used to approximate circular geometry. Default is 24.
        ontology : bool , optional
            If set to True, ontology metadata and semantic class annotations are added
            to the imported topologies. Default is True.
        epsilon : float , optional
            The geometric epsilon used during import. Default is 0.01.
        angTolerance : float , optional
            The angular tolerance used during import. Default is 0.1.
        tolerance : float , optional
            The desired tolerance. Default is 0.0001.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            The list of imported TopologicPy topologies.

        """
        return IFC.TopologiesByFile(
            file,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            clean=clean,
            scale=scale,
            topologyType=topologyType,
            circleSides=circleSides,
            ontology=ontology,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def MeshDataByPath(path: str,
                       includeTypes: list = [],
                       excludeTypes: list = [],
                       dictionaryMode: str = "basic",
                       circleSides: int = 24,
                       scale: Optional[float] = None,
                       ontology: bool = True,
                       silent: bool = False) -> dict:
        """Compatibility wrapper for IFC.MeshDataByPath."""
        return IFC.MeshDataByPath(
            path,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            circleSides=circleSides,
            scale=scale,
            ontology=ontology,
            silent=silent,
        )

    @staticmethod
    def TopologiesByEntities(entities: Dict[int, IFCFastEntity],
                             includeTypes: list = [],
                             excludeTypes: list = [],
                             dictionaryMode: str = "basic",
                             clean: bool = False,
                             epsilon: float = 0.01,
                             angTolerance: float = 0.1,
                             tolerance: float = 0.0001,
                             circleSides: int = 24,
                             topologyType: str = None,
                             scale: Optional[float] = None,
                             ontology: bool = True,
                             source: str = None,
                             silent: bool = False) -> list:
        
        """Compatibility wrapper; IFC.Topologies owns topology construction."""
        return IFC.TopologiesByEntities(
            entities,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            clean=clean,
            scale=scale,
            topologyType=topologyType,
            circleSides=circleSides,
            ontology=ontology,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
            source=source,
        )

    @staticmethod
    def SummaryByPath(path: str, silent: bool = False) -> dict:
        """Returns the legacy summary fields through the canonical IFC API."""
        summary = IFC.SummaryByPath(path, silent=silent)
        if summary is None:
            return None
        return {key: summary[key] for key in (
            "entity_count", "product_count", "entity_type_counts",
            "product_type_counts", "shape_representation_counts",
            "representation_item_counts",
        )}

    # ------------------------------------------------------------------
    # STEP parsing
    # ------------------------------------------------------------------

    @staticmethod
    def Parse(path: str, silent: bool = False) -> Dict[int, IFCFastEntity]:
        with open(path, "rb") as f:
            data = f.read()
        entities = IFCFastTopology.ParseBytes(data, silent=True)
        return entities

    @staticmethod
    def ParseText(text: str, silent: bool = False) -> Dict[int, IFCFastEntity]:
        data = text.encode("utf-8", errors="ignore")
        return IFCFastTopology.ParseBytes(data, silent=silent)

    @staticmethod
    def ParseBytes(data: bytes, silent: bool = False) -> Dict[int, IFCFastEntity]:
        entities: Dict[int, IFCFastEntity] = {}
        start = time.time()
        for stmt in IFCFastTopology._iter_step_statements(data):
            m = IFCFastTopology._REC_HEAD_RE.match(stmt)
            if not m:
                continue
            step_id = int(m.group(1))
            entity_type = m.group(2).decode("ascii", errors="ignore").upper()
            p0 = stmt.find(b"(", m.end() - 1)
            p1 = stmt.rfind(b")")
            if p0 < 0 or p1 <= p0:
                continue
            raw_args = stmt[p0 + 1:p1].decode("utf-8", errors="ignore")
            try:
                args = _STEPArgParser(raw_args).parse_list_content()
                entities[step_id] = IFCFastEntity(step_id, entity_type, args)
            except Exception as e:
                if not silent:
                    print(f"IFCFastTopology.ParseBytes - Warning: Could not parse #{step_id}={entity_type}: {e}")
        if not silent:
            print(f"IFCFastTopology.ParseBytes - Parsed {len(entities)} entities in {time.time() - start:.3f}s.")
        return entities

    @staticmethod
    def _iter_step_statements(data: bytes) -> Iterator[bytes]:
        """
        Fast IFC STEP statement splitter.

        IFC exchange files are statement-oriented and each entity assignment ends
        with a semicolon. This intentionally uses a direct byte split for speed.
        It is substantially faster and avoids pathological behaviour caused by
        malformed or non-standard apostrophe escaping in large STEP strings.
        Semicolons inside string literals are theoretically possible but rare in
        authoring-tool IFC exports; if encountered, only that individual record
        is likely to fail parsing and will be skipped.
        """
        for stmt in data.split(b";"):
            stmt = stmt.strip()
            if stmt.startswith(b"#") or stmt.startswith(b"\r#") or stmt.startswith(b"\n#"):
                yield stmt

    @staticmethod
    def _file_to_step_text(file: Any) -> Optional[str]:
        if file is None:
            return None
        # IfcOpenShell usually supports to_string() on the file object.
        for attr in ("to_string",):
            fn = getattr(file, attr, None)
            if callable(fn):
                try:
                    s = fn()
                    if isinstance(s, bytes):
                        return s.decode("utf-8", errors="ignore")
                    if isinstance(s, str) and "ISO-10303-21" in s:
                        return s
                except Exception:
                    pass
        try:
            s = str(file)
            if "ISO-10303-21" in s:
                return s
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Product selection / mesh extraction
    # ------------------------------------------------------------------

    @staticmethod
    def ProductsByEntities(entities: Dict[int, IFCFastEntity], includeTypes: list = [], excludeTypes: list = []) -> list:
        include = IFCFastTopology._normalise_type_set(includeTypes)
        exclude = IFCFastTopology._normalise_type_set(excludeTypes)
        products = []
        feature_subtraction_types = {"IFCOPENINGELEMENT", "IFCFEATUREELEMENTSUBTRACTION", "IFCVOIDINGFEATURE"}
        for e in entities.values():
            if include and e.type not in include:
                continue
            if exclude and e.type in exclude:
                continue
            # Match IFC.TopologiesByFile/IfcOpenShell behaviour more closely: do not
            # import subtraction features such as IfcOpeningElement as standalone
            # visible products unless the caller explicitly requests them.
            if not include and e.type in feature_subtraction_types:
                continue
            if IFCFastTopology._is_product_like(e):
                products.append(e)
        products.sort(key=lambda ent: ent.id)
        return products

    @staticmethod
    def MeshDataByProducts(products: list,
                           entities: Dict[int, IFCFastEntity],
                           dictionaryMode: str = "basic",
                           circleSides: int = 24,
                           scale: Optional[float] = None,
                           ontology: bool = True,
                           source: str = None,
                           silent: bool = False) -> dict:
        scale = IFCFastTopology._coordinate_scale(entities, scale)
        vertices, edges, faces, vertex_dictionaries, product_ranges = [], [], [], [], []
        metadata_cache = IFCFastTopology._entity_metadata_cache(entities, dictionaryMode=dictionaryMode)
        placement_cache = {}
        for product in products:
            mesh = IFCFastTopology.MeshDataByProduct(product, entities, circleSides=circleSides, scale=scale, placementCache=placement_cache)
            if not mesh or not mesh.get("vertices"):
                continue
            d = IFCFastTopology._entity_dictionary(product, dictionaryMode, metadataCache=metadata_cache, ontology=ontology, source=source, generatedBy='IFCFastTopology.MeshDataByProducts')
            v0, e0, f0 = len(vertices), len(edges), len(faces)
            vertices.extend(mesh.get("vertices") or [])
            vertex_dictionaries.extend([d] * len(mesh.get("vertices") or []))
            edges.extend([[a + v0, b + v0] for a, b in (mesh.get("edges") or [])])
            faces.extend([[i + v0 for i in face] for face in (mesh.get("faces") or [])])
            product_ranges.append({
                "id": product.id,
                "type": product.type,
                "global_id": IFCFastTopology._root_attr(product, 0),
                "name": IFCFastTopology._root_attr(product, 2),
                "start": v0,
                "end": len(vertices),
                "edge_start": e0,
                "edge_end": len(edges),
                "face_start": f0,
                "face_end": len(faces),
            })
        if not silent:
            print(
                f"IFCFastTopology.MeshDataByProducts - Extracted {len(product_ranges)} products, "
                f"{len(vertices)} vertices, {len(edges)} edges, {len(faces)} faces."
            )
        return {"vertices": vertices, "edges": edges, "faces": faces, "vertex_dictionaries": vertex_dictionaries, "product_ranges": product_ranges}

    @staticmethod
    def _validated_scale(scale):
        """Rejects degenerate or non-finite coordinate multipliers."""
        if isinstance(scale, bool) or not isinstance(scale, Real):
            raise ValueError("scale must be a finite, positive number")
        try:
            scale = float(scale)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("scale must be a finite, positive number") from error
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be a finite, positive number")
        return scale

    @staticmethod
    def _length_unit_scale(entities):
        """Resolves project length units to metres without changing STEP data.

        Unitless fragments retain the historical assumption of metres. Declared
        but invalid, unsupported, or conflicting length units raise ValueError.
        Only project-assigned units are considered, so property-specific units
        cannot accidentally determine the geometry unit.
        """
        prefixes = {
            None: 1.0, "EXA": 1e18, "PETA": 1e15, "TERA": 1e12,
            "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2,
            "DECA": 1e1, "DECI": 1e-1, "CENTI": 1e-2, "MILLI": 1e-3,
            "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12,
            "FEMTO": 1e-15, "ATTO": 1e-18,
        }

        def entity_at(reference):
            entity = IFCFastTopology._entity_from_ref(reference, entities)
            if entity is None:
                raise ValueError("IFC length unit contains an unresolved reference")
            return entity

        def argument(entity, index):
            return entity.args[index] if len(entity.args) > index else None

        def unit_factor(unit, visited):
            if unit.id in visited:
                raise ValueError("IFC length unit conversion contains a cycle")
            visited = visited | {unit.id}
            if argument(unit, 1) != "LENGTHUNIT":
                raise ValueError("IFC length conversion must reference a length unit")
            if unit.type == "IFCSIUNIT":
                prefix = argument(unit, 2)
                if argument(unit, 3) != "METRE" or prefix not in prefixes:
                    raise ValueError("Unsupported IFC SI length unit")
                return prefixes[prefix]
            if unit.type in ("IFCCONVERSIONBASEDUNIT", "IFCCONVERSIONBASEDUNITWITHOFFSET"):
                if unit.type.endswith("WITHOFFSET") and argument(unit, 4) != 0:
                    raise ValueError("IFC length units with nonzero offsets are unsupported")
                measure = entity_at(argument(unit, 3))
                if measure.type != "IFCMEASUREWITHUNIT":
                    raise ValueError("Invalid IFC length conversion factor")
                value = argument(measure, 0)
                if isinstance(value, tuple) and len(value) == 3 and value[0] == "CALL":
                    values = value[2]
                    if len(values) != 1:
                        raise ValueError("Invalid IFC length conversion value")
                    value = values[0]
                factor = IFCFastTopology._validated_scale(value)
                base = entity_at(argument(measure, 1))
                return IFCFastTopology._validated_scale(factor * unit_factor(base, visited))
            raise ValueError("Unsupported IFC length unit: " + unit.type)

        projects = [e for e in entities.values() if e.type == "IFCPROJECT"]
        assignments = []
        for project in projects:
            reference = argument(project, 8)
            if reference is None:
                continue
            assignment = entity_at(reference)
            if assignment.type != "IFCUNITASSIGNMENT":
                raise ValueError("Invalid IFC project unit assignment")
            assignments.append(assignment)
        if not projects:
            assignments = [e for e in entities.values() if e.type == "IFCUNITASSIGNMENT"]
        if not assignments:
            return 1.0

        factors = []
        for assignment in assignments:
            units = [entity_at(ref) for ref in IFCFastTopology._refs_in_value(argument(assignment, 0))]
            lengths = [unit for unit in units if argument(unit, 1) == "LENGTHUNIT"]
            if len(lengths) != 1:
                raise ValueError("IFC unit assignment must contain exactly one length unit")
            factors.append(unit_factor(lengths[0], set()))
        if any(not math.isclose(factor, factors[0], rel_tol=1e-12, abs_tol=0.0) for factor in factors[1:]):
            raise ValueError("IFC projects declare conflicting length units")
        return factors[0]

    @staticmethod
    def _coordinate_scale(entities, scale=None):
        """None uses IFC units; explicit scale retains legacy raw multiplication."""
        if scale is not None:
            return IFCFastTopology._validated_scale(scale)
        return IFCFastTopology._length_unit_scale(entities)

    @staticmethod
    def MeshDataByProduct(product: IFCFastEntity,
                          entities: Dict[int, IFCFastEntity],
                          circleSides: int = 24,
                          scale: Optional[float] = None,
                          placementCache: dict = None) -> Optional[dict]:
        scale = IFCFastTopology._coordinate_scale(entities, scale)
        placement = IFCFastTopology._product_placement_matrix(
            product,
            entities,
            cache=placementCache,
        )
        rep_ref = product.args[6] if len(product.args) > 6 else None
        rep = IFCFastTopology._entity_from_ref(rep_ref, entities)
        if rep is None or rep.type != "IFCPRODUCTDEFINITIONSHAPE":
            return None

        # IFC products often carry several shape representations simultaneously,
        # for example Body + Axis + BoundingBox. IFC.TopologiesByFile/IfcOpenShell
        # effectively imports the visible/body geometry. Merging every
        # representation into one TopologicPy object creates apparent placement
        # errors: walls get their axis curves, windows get their bounding boxes,
        # and panes may appear duplicated or offset.
        shape_reps = []
        for sr_ref in IFCFastTopology._refs_in_value(rep.args[2] if len(rep.args) > 2 else None):
            sr = IFCFastTopology._entity_from_ref(sr_ref, entities)
            if sr is None or sr.type != "IFCSHAPEREPRESENTATION":
                continue
            identifier = str(sr.args[1]).upper() if len(sr.args) > 1 and sr.args[1] not in (None, "*") else ""
            rep_type = str(sr.args[2]).upper() if len(sr.args) > 2 and sr.args[2] not in (None, "*") else ""
            shape_reps.append((identifier, rep_type, sr))

        if not shape_reps:
            return None

        body_reps = [sr for ident, rtype, sr in shape_reps if ident == "BODY"]
        if body_reps:
            selected_reps = body_reps
        else:
            non_bbox = [(ident, rtype, sr) for ident, rtype, sr in shape_reps if rtype != "BOUNDINGBOX" and ident != "BOX"]
            # Prefer footprint/curve geometry for virtual elements and other
            # products that genuinely have no Body representation. Avoid Axis
            # unless it is the only available representation.
            non_axis = [sr for ident, rtype, sr in non_bbox if ident != "AXIS"]
            selected_reps = non_axis if non_axis else [sr for ident, rtype, sr in non_bbox]
            if not selected_reps:
                # Last resort: explicit IFC bounding box. This is useful for very
                # coarse models, but it must not be merged with body geometry.
                selected_reps = [sr for ident, rtype, sr in shape_reps if rtype == "BOUNDINGBOX" or ident == "BOX"]

        meshes = []
        for sr in selected_reps:
            for item_ref in IFCFastTopology._refs_in_value(sr.args[3] if len(sr.args) > 3 else None):
                item = IFCFastTopology._entity_from_ref(item_ref, entities)
                if item is None:
                    continue
                m = IFCFastTopology._mesh_from_item(item, entities, placement, circleSides=circleSides, scale=scale)
                if m is not None and m.get("vertices"):
                    meshes.append(m)
        if not meshes:
            return None
        mesh = IFCFastTopology._merge_meshes(meshes, dedupe=True)
        index_key = ("voids", id(entities), len(entities))
        opening_index = placementCache.get(index_key) if isinstance(placementCache, dict) else None
        if opening_index is None:
            opening_index = {}
            for relation in entities.values():
                if relation.type == "IFCRELVOIDSELEMENT" and len(relation.args) >= 6:
                    host = IFCFastTopology._entity_from_ref(relation.args[4], entities)
                    if host is not None:
                        opening_index.setdefault(host.id, []).append(relation.args[5])
            if isinstance(placementCache, dict):
                placementCache[index_key] = opening_index
        active_key = ("active_openings", id(entities))
        cache = placementCache if isinstance(placementCache, dict) else {}
        active = cache.setdefault(active_key, set())
        if product.id in active:
            raise ValueError("Cyclic IFC opening relationships")
        for opening_ref in opening_index.get(product.id, []):
            opening = IFCFastTopology._entity_from_ref(opening_ref, entities)
            if opening is None:
                raise ValueError("Missing IFC opening element")
            active.add(product.id)
            try:
                cutter = IFCFastTopology.MeshDataByProduct(opening, entities, circleSides, scale, cache)
                mesh = IFCFastTopology._boolean_mesh(mesh, cutter, "DIFFERENCE")
            finally:
                active.remove(product.id)
        return mesh

    @staticmethod
    def _closed_polygon_mesh(polygons):
        """Index a conforming closed polygon shell, or reject the fast path."""
        from collections import Counter
        from itertools import product
        import math
        vertices, faces, lookup = [], [], {}
        tolerance = 1e-7
        for polygon in polygons:
            ids = []
            for point in polygon:
                key = tuple(math.floor(float(v)/tolerance) for v in point)
                index = None
                for offset in product((-1, 0, 1), repeat=3):
                    neighbour = tuple(k+d for k, d in zip(key, offset))
                    for candidate in lookup.get(neighbour, []):
                        if sum((float(v)-w)**2 for v, w in zip(point, vertices[candidate])) <= tolerance**2:
                            index = candidate
                            break
                    if index is not None:
                        break
                if index is None:
                    index = len(vertices)
                    lookup.setdefault(key, []).append(index)
                    vertices.append([float(v) for v in point])
                if not ids or ids[-1] != index:
                    ids.append(index)
            if len(ids) > 1 and ids[0] == ids[-1]:
                ids.pop()
            if len(ids) >= 3:
                # Triangulation can create collinear cap triangles at a cut
                # touching a floor within floating-point precision. They are
                # not surfaces; retain their vertices for edge noding below.
                origin = vertices[ids[0]]
                deltas = [[p[k]-origin[k] for k in range(3)] for p in (vertices[i] for i in ids)]
                axis = max(deltas, key=lambda d: sum(v*v for v in d))
                length2 = sum(v*v for v in axis)
                if all(sum((d[(k+1)%3]*axis[(k+2)%3]-d[(k+2)%3]*axis[(k+1)%3])**2 for k in range(3)) <= tolerance**2*length2 for d in deltas):
                    continue
                faces.append(ids)
        if not faces:
            return {"vertices": [], "faces": [], "edges": []}
        counts = Counter(tuple(sorted((a, b))) for f in faces for a, b in zip(f, f[1:]+f[:1]))
        if any(count != 2 for count in counts.values()):
            # Noding T-junctions changes no surface: neighbouring wall panels
            # can introduce intermediate heights along an existing edge.
            import numpy as np
            points = np.array(vertices)
            splits = {}
            for a, b in counts:
                delta = points[b]-points[a]
                length2 = delta@delta
                if length2 < 1e-20:
                    return None
                t = (points-points[a])@delta/length2
                residual = points-(points[a]+t[:, None]*delta)
                ids = np.flatnonzero((t > 1e-9) & (t < 1-1e-9) & (np.linalg.norm(residual, axis=1) < 2e-8))
                splits[a, b] = [int(i) for i in ids[np.argsort(t[ids])]]
            conformed = []
            for f in faces:
                ring = []
                for a, b in zip(f, f[1:]+f[:1]):
                    ring.append(a)
                    ring.extend(splits[a, b] if a < b else reversed(splits[b, a]))
                conformed.append(ring)
            faces = conformed
            counts = Counter(tuple(sorted((a, b))) for f in faces for a, b in zip(f, f[1:]+f[:1]))
        if any(count != 2 for count in counts.values()):
            return None
        # Compound shells and enclosed cavities retain the general kernel path.
        incidence = {}
        adjacent = [set() for _ in faces]
        for index, f in enumerate(faces):
            for a, b in zip(f, f[1:]+f[:1]):
                key = tuple(sorted((a, b)))
                if key in incidence:
                    other = incidence[key]
                    adjacent[index].add(other)
                    adjacent[other].add(index)
                else:
                    incidence[key] = index
        visited, pending = set(), [0]
        while pending:
            index = pending.pop()
            if index not in visited:
                visited.add(index)
                pending.extend(adjacent[index]-visited)
        if len(visited) != len(faces):
            return None
        return {"vertices": vertices, "faces": faces, "edges": []}

    @staticmethod
    def _prism_profile(mesh, axis=None):
        """Recognise a straight prism from equal caps and straight side faces."""
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        points = np.asarray(mesh.get("vertices", []), dtype=float)
        if len(points) < 4 or not mesh.get("faces"):
            return None
        mesh = IFCFastTopology._closed_polygon_mesh([points[f] for f in mesh["faces"]])
        if mesh is None or not mesh["faces"]:
            return None
        points = np.asarray(mesh["vertices"], dtype=float)
        tolerance = max(1e-7, float(np.ptp(points, axis=0).max())*1e-10)
        normals = {}
        if axis is not None:
            normal = np.asarray(axis, dtype=float)
            normals[tuple(normal)] = normal
        else:
            for ids in mesh["faces"]:
                p = points[ids]
                n = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
                length = np.linalg.norm(n)
                if length < 1e-10:
                    continue
                n /= length
                if next(v for v in n if abs(v) > 1e-10) < 0:
                    n = -n
                normals[tuple(np.round(n, 8))] = n
        for n in sorted(normals.values(), key=lambda n: float(np.ptp(points@n))):
            depths = points@n
            low, high = float(depths.min()), float(depths.max())
            if high-low < tolerance or np.any(np.minimum(abs(depths-low), abs(depths-high)) > tolerance):
                continue
            u = np.cross(n, np.eye(3)[int(np.argmin(abs(n)))])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            projected = np.column_stack((points@u, points@v))
            caps = [[], []]
            supported = True
            for ids in mesh["faces"]:
                d = depths[ids]
                poly = Polygon(projected[ids])
                if max(abs(d-low)) <= tolerance or max(abs(d-high)) <= tolerance:
                    if not poly.is_valid or poly.area <= tolerance**2:
                        supported = False
                        break
                    caps[int(max(abs(d-high)) <= tolerance)].append(poly)
                elif poly.area > tolerance*max(1., np.ptp(projected[ids], axis=0).max()):
                    supported = False  # A warped/non-prismatic side must use CSG.
                    break
            if not supported or not all(caps):
                continue
            first, second = (unary_union(c) for c in caps)
            if first.symmetric_difference(second).area > max(1e-8, first.area*1e-8):
                continue
            return n, u, v, low, high, first
        return None

    @staticmethod
    def _prismatic_difference(a, b):
        """Exact through-cut in a common prism frame; None means use 3D CSG.

        Partial-depth pockets, differing caps and incomplete triangulations are
        deliberately not approximated. No source opening is omitted.
        """
        import numpy as np
        from collections import Counter
        from shapely.ops import triangulate
        host = IFCFastTopology._prism_profile(a)
        if host is None:
            return None
        n, u, v, low, high, profile = host
        cutter = IFCFastTopology._prism_profile(b, n)
        if cutter is None or cutter[3] > low+1e-7 or cutter[4] < high-1e-7:
            return None
        result = profile.difference(cutter[5])
        if result.is_empty:
            return {"vertices": [], "faces": [], "edges": []}
        if not result.is_valid or result.geom_type not in {"Polygon", "MultiPolygon"}:
            return None
        if result.equals(profile):
            return a
        polygons = [result] if result.geom_type == "Polygon" else list(result.geoms)
        faces = []
        for polygon in polygons:
            triangles = [t for t in triangulate(polygon) if polygon.covers(t)]
            if abs(sum(t.area for t in triangles)-polygon.area) > max(1e-8, polygon.area*1e-8):
                return None
            counts, directions = Counter(), {}
            def point(p, depth):
                return u*p[0]+v*p[1]+n*depth
            for triangle in triangles:
                p = list(triangle.exterior.coords)[:-1]
                if not triangle.exterior.is_ccw:
                    p.reverse()
                faces.append([point(q, low) for q in reversed(p)])
                faces.append([point(q, high) for q in p])
                for start, end in zip(p, p[1:]+p[:1]):
                    key = tuple(sorted((tuple(start), tuple(end))))
                    counts[key] += 1
                    directions[key] = (start, end)
            for key, count in counts.items():
                if count == 1:
                    start, end = directions[key]
                    faces.append([point(start, low), point(end, low), point(end, high), point(start, high)])
        return IFCFastTopology._closed_polygon_mesh(faces)

    @staticmethod
    def _column_difference(a, b):
        """Exact polyhedral cuts in a conforming vertical-column arrangement.

        Plane projections are subdivided at every crossing before interval
        subtraction. This preserves mitered wall ends, roof steps, full-depth
        openings and partial-depth pockets, without solid Boolean operations.
        Complex/nonconforming inputs fall back to the general geometry kernel.
        """
        import numpy as np
        from collections import defaultdict
        from shapely import union_all
        from shapely.geometry import Polygon, LineString
        from shapely.ops import unary_union, polygonize, triangulate
        from shapely.strtree import STRtree
        if len(a.get("faces", []))+len(b.get("faces", [])) > 2000:
            return None
        pa, pb = np.asarray(a["vertices"], dtype=float), np.asarray(b["vertices"], dtype=float)
        if np.any(pa.max(0) <= pb.min(0)+1e-8) or np.any(pb.max(0) <= pa.min(0)+1e-8):
            return a
        def surfaces(mesh):
            points = np.array(mesh["vertices"], dtype=float)
            if IFCFastTopology._closed_polygon_mesh([points[f] for f in mesh["faces"]]) is None:
                return None
            grouped = defaultdict(list)
            for ids in mesh["faces"]:
                p = points[ids]
                shifted = p-p[0]
                n = np.cross(shifted, np.roll(shifted, -1, axis=0)).sum(0)
                length = np.linalg.norm(n)
                if length < 1e-12:
                    return None
                n /= length
                if max(abs(shifted@n)) > 1e-7:
                    return None
                if abs(n[2]) < 1e-10:
                    continue
                poly = Polygon(p[:, :2])
                if not poly.is_valid or poly.area < 1e-12:
                    return None
                coefficient = (-n[0]/n[2], -n[1]/n[2], float(n@p[0]/n[2]))
                grouped[tuple(round(v, 10) for v in coefficient)].append(poly)
            if len(grouped) > 64:
                return None
            return [(np.array(c), unary_union(p)) for c, p in grouped.items()]
        sa, sb = surfaces(a), surfaces(b)
        if not sa or not sb:
            return None
        all_surfaces = sa+sb
        polys = [p for _, p in all_surfaces]
        tree = STRtree(polys)
        lines = [p.boundary for p in polys]
        for i, (coefficient, poly) in enumerate(all_surfaces):
            for j in tree.query(poly):
                j = int(j)
                if j <= i:
                    continue
                delta = coefficient-all_surfaces[j][0]
                length = np.linalg.norm(delta[:2])
                if length < 1e-10:
                    continue
                overlap = poly.intersection(polys[j])
                if overlap.area < 1e-12:
                    continue
                c = np.array(overlap.representative_point().coords[0])
                c -= delta[:2]*(delta[:2]@c+delta[2])/length**2
                d = np.array([-delta[1], delta[0]])/length
                extent = max(overlap.bounds[2]-overlap.bounds[0], overlap.bounds[3]-overlap.bounds[1])*2+1
                cut = LineString([c-d*extent, c+d*extent]).intersection(overlap)
                if cut.length > 1e-8:
                    lines.append(cut)
        atoms = list(polygonize(union_all(lines, grid_size=1e-8)))
        if len(atoms) > 2048:
            return None
        intervals, changed = [], False
        def z(c, p):
            return float(c@[p[0], p[1], 1.])
        def ordered(items, point):
            result = []
            for c in sorted(items, key=lambda c: z(c, point)):
                if not result or z(c, point)-z(result[-1], point) > 1e-7:
                    result.append(c)
            return result
        for atom in atoms:
            p = np.array(atom.representative_point().coords[0])
            inside = [[c for c, poly in surfaces if poly.covers(atom.representative_point())] for surfaces in (sa, sb)]
            aa, bb = (ordered(c, p) for c in inside)
            if len(aa) % 2 or len(bb) % 2:
                return None
            bounds = ordered(aa+bb, p)
            spans = []
            for low, high in zip(bounds, bounds[1:]):
                mid = .5*(z(low, p)+z(high, p))
                in_a = any(z(aa[i], p) < mid < z(aa[i+1], p) for i in range(0, len(aa), 2))
                in_b = any(z(bb[i], p) < mid < z(bb[i+1], p) for i in range(0, len(bb), 2))
                changed |= in_a and in_b
                if in_a and not in_b:
                    spans.append((low, high))
            intervals.append(spans)
        if not changed:
            return a
        faces, edges = [], defaultdict(list)
        for j, (atom, spans) in enumerate(zip(atoms, intervals)):
            if not spans:
                continue
            caps = [atom]
            if atom.interiors:
                caps = [t for t in triangulate(atom) if atom.covers(t)]
                if abs(sum(p.area for p in caps)-atom.area) > max(1e-8, atom.area*1e-8):
                    return None
            for low, high in spans:
                for poly in caps:
                    p = list(poly.exterior.coords)[:-1]
                    if not poly.exterior.is_ccw:
                        p.reverse()
                    faces.append([[x, y, z(low, (x, y))] for x, y in reversed(p)])
                    faces.append([[x, y, z(high, (x, y))] for x, y in p])
            for ring in [atom.exterior]+list(atom.interiors):
                p = list(ring.coords)
                for start, end in zip(p, p[1:]):
                    edges[tuple(sorted((tuple(start), tuple(end))))].append(j)
        for (start, end), sides in edges.items():
            p = (np.array(start)+end)*.5
            coefficients = ordered([c for j in sides for span in intervals[j] for c in span], p)
            for low, high in zip(coefficients, coefficients[1:]):
                mid = .5*(z(low, p)+z(high, p))
                occupied = [any(z(lo, p) < mid < z(hi, p) for lo, hi in intervals[j]) for j in sides]
                if not any(occupied) or (len(occupied) == 2 and occupied[0] == occupied[1]):
                    continue
                lower, upper = [z(low, q) for q in (start, end)], [z(high, q) for q in (start, end)]
                if any(lo > hi+1e-7 for lo, hi in zip(lower, upper)):
                    return None
                face = [[*start, lower[0]], [*end, lower[1]], [*end, upper[1]], [*start, upper[0]]]
                material = atoms[next(j for j, active in zip(sides, occupied) if active)].representative_point()
                d = np.array(end)-start
                outward = np.array([d[1], -d[0]])
                if outward@(np.array(material.coords[0])-p) > 0:
                    face.reverse()
                faces.append(face)
        return IFCFastTopology._closed_polygon_mesh(faces)

    @staticmethod
    def _clip_convex_mesh(mesh, origin, normal, keep_negative):
        """Clip a certified convex closed shell by a plane without solid CSG."""
        import numpy as np
        from shapely.geometry import MultiPoint
        from shapely.ops import triangulate
        points = np.asarray(mesh.get("vertices", []), dtype=float)
        if len(points) < 4:
            return None
        tolerance = max(1e-7, float(np.ptp(points, axis=0).max())*1e-10)
        normal = np.asarray(normal, dtype=float)
        normal /= np.linalg.norm(normal)
        origin = np.asarray(origin, dtype=float)
        original, oriented = [], []
        centre = points.mean(axis=0)
        for ids in mesh["faces"]:
            p = points[ids]
            n = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
            length = np.linalg.norm(n)
            if length < 1e-10:
                return None
            n /= length
            distance = (points-p[0])@n
            if distance.min() < -tolerance and distance.max() > tolerance:
                return None  # Non-convex shell: use the general kernel.
            if max(abs((p-p[0])@n)) > tolerance:
                return None
            if (centre-p[0])@n > 0:
                p = p[::-1]
            original.append(list(p))
            oriented.append(list(p))
        if IFCFastTopology._closed_polygon_mesh(original) is None:
            return None
        sign = -1. if keep_negative else 1.
        signed = (points-origin)@normal*sign
        if signed.min() >= -tolerance:
            return mesh
        if signed.max() < tolerance:
            return {"vertices": [], "faces": [], "edges": []}
        faces, cuts = [], []
        for polygon in oriented:
            result = []
            for a, b in zip(polygon, polygon[1:]+polygon[:1]):
                da, db = float((a-origin)@normal*sign), float((b-origin)@normal*sign)
                if da >= -tolerance:
                    result.append(a)
                if (da > tolerance and db < -tolerance) or (da < -tolerance and db > tolerance):
                    p = a+(b-a)*da/(da-db)
                    result.append(p)
                    cuts.append(p)
                elif abs(da) <= tolerance:
                    cuts.append(a)
            if len(result) >= 3:
                faces.append(result)
        if len(cuts) < 3:
            return None
        u = np.cross(normal, np.eye(3)[int(np.argmin(abs(normal)))])
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        uv = [(float(p@u), float(p@v)) for p in cuts]
        cap = MultiPoint(uv).convex_hull
        triangles = triangulate(MultiPoint(uv))
        if cap.geom_type != "Polygon" or abs(sum(t.area for t in triangles)-cap.area) > max(1e-8, cap.area*1e-8):
            return None
        depth = float(origin@normal)
        for tri in triangles:
            p = list(tri.exterior.coords)[:-1]
            if tri.exterior.is_ccw == (sign > 0):
                p.reverse()
            faces.append([u*x+v*y+normal*depth for x, y in p])
        return IFCFastTopology._closed_polygon_mesh(faces)


    @staticmethod
    def _validate_import_mesh(mesh):
        """Reject malformed mesh data without modifying coordinates or indices."""
        if not isinstance(mesh, dict):
            raise ValueError("Invalid IFC mesh data")
        vertices = mesh.get("vertices", [])
        if vertices is None:
            raise ValueError("Missing IFC mesh vertices")
        for index, point in enumerate(vertices):
            if (point is None or len(point) != 3 or
                    not all(isinstance(c, Real) and math.isfinite(c) for c in point)):
                raise ValueError(f"Invalid IFC mesh vertex {index}")
        for kind, minimum in (("edges", 2), ("faces", 3)):
            for index, item in enumerate(mesh.get(kind) or []):
                if (item is None or len(item) < minimum or
                        (kind == "edges" and len(item) != 2) or
                        any(not isinstance(i, Integral) or isinstance(i, bool) or
                            not 0 <= i < len(vertices) for i in item)):
                    raise ValueError(f"Invalid IFC mesh {kind}[{index}] indices")
                if len({tuple(vertices[i]) for i in item}) < minimum:
                    raise ValueError(f"Degenerate IFC mesh {kind}[{index}]")

    @staticmethod
    def _boolean_mesh(a: dict, b: dict, operation: str) -> dict:
        from topologicpy.Topology import Topology
        if a is None or b is None:
            raise ValueError("Unsupported IFC Boolean operand geometry")
        IFCFastTopology._validate_import_mesh(a)
        IFCFastTopology._validate_import_mesh(b)
        empty = {"vertices": [], "edges": [], "faces": []}
        if not a.get("vertices"):
            return b if operation == "UNION" else empty
        if not b.get("vertices"):
            return empty if operation == "INTERSECTION" else a
        if operation == "DIFFERENCE":
            prismatic = IFCFastTopology._prismatic_difference(a, b)
            if prismatic is not None:
                return prismatic
            columns = IFCFastTopology._column_difference(a, b)
            if columns is not None:
                return columns
        solids = [Topology.ByGeometry(vertices=m["vertices"], faces=m["faces"], topologyType="cell", silent=True) for m in (a,b)]
        if any(solid is None or not Topology.IsInstance(solid, "Cell") for solid in solids):
            raise ValueError("Could not construct IFC Boolean operand solid")
        methods = {"DIFFERENCE": Topology.Difference, "UNION": Topology.Union, "INTERSECTION": Topology.Intersect}
        if operation not in methods:
            raise ValueError("Unsupported IFC Boolean operator: " + operation)
        certified_empty = object()
        if operation in ("DIFFERENCE", "INTERSECTION"):
            # The backend's ordinary wrappers use None for both failure and
            # emptiness. Request its explicit empty sentinel to keep these distinct.
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Common
            result = solids[0]._binary_boolean(solids[1],
                BRepAlgoAPI_Cut if operation == "DIFFERENCE" else BRepAlgoAPI_Common,
                _empty_result=certified_empty)
        else:
            result = methods[operation](*solids, silent=True)
        if result is certified_empty:
            return empty
        if result is None:
            raise ValueError("Native IFC Boolean operation failed: " + operation)
        mesh = Topology.Geometry(result, triangulate=True, silent=True)
        if mesh is None:
            raise ValueError("Could not extract IFC Boolean result")
        return mesh

    @staticmethod
    def _mesh_from_item(item: IFCFastEntity,
                        entities: Dict[int, IFCFastEntity],
                        matrix: list,
                        circleSides: int = 24,
                        scale: float = 1.0) -> Optional[dict]:
        t = item.type
        if t == "IFCEXTRUDEDAREASOLID":
            return IFCFastTopology._extruded_area_solid_mesh(item, entities, matrix, circleSides, scale)
        if t == "IFCPOLYLINE":
            pts = IFCFastTopology._polyline_points(item, entities)
            if not pts:
                return None
            pts = [IFCFastTopology._transform_point(p, matrix, scale) for p in pts]
            return {"vertices": pts, "edges": [[i, i + 1] for i in range(len(pts) - 1)], "faces": []}
        if t == "IFCINDEXEDPOLYCURVE":
            pts, eds = IFCFastTopology._indexed_polycurve_points_edges(item, entities)
            if not pts:
                return None
            pts = [IFCFastTopology._transform_point(p, matrix, scale) for p in pts]
            return {"vertices": pts, "edges": eds, "faces": []}
        if t == "IFCBOUNDINGBOX":
            m = IFCFastTopology._bounding_box_mesh(item, entities)
            if m is None:
                return None
            m["vertices"] = [IFCFastTopology._transform_point(p, matrix, scale) for p in m["vertices"]]
            return m
        if t in ("IFCSHELLBASEDSURFACEMODEL", "IFCFACEBASEDSURFACEMODEL"):
            return IFCFastTopology._surface_model_mesh(item, entities, matrix, scale)
        if t in ("IFCFACETEDBREP", "IFCADVANCEDBREP"):
            shell = IFCFastTopology._entity_from_ref(item.args[0] if item.args else None, entities)
            return IFCFastTopology._shell_mesh(shell, entities, matrix, scale) if shell is not None else None
        if t in ("IFCCLOSEDSHELL", "IFCOPENSHELL", "IFCCONNECTEDFACESET"):
            return IFCFastTopology._shell_mesh(item, entities, matrix, scale)
        if t == "IFCMAPPEDITEM":
            return IFCFastTopology._mapped_item_mesh(item, entities, matrix, circleSides, scale)
        if t in ("IFCBOOLEANRESULT", "IFCBOOLEANCLIPPINGRESULT"):
            first = IFCFastTopology._entity_from_ref(item.args[1] if len(item.args) > 1 else None, entities)
            second = IFCFastTopology._entity_from_ref(item.args[2] if len(item.args) > 2 else None, entities)
            if first is None or second is None:
                raise ValueError("Missing IFC Boolean operand")
            a = IFCFastTopology._mesh_from_item(first, entities, matrix, circleSides, scale)
            if second.type in ("IFCHALFSPACESOLID", "IFCBOXEDHALFSPACE", "IFCPOLYGONALBOUNDEDHALFSPACE"):
                if str(item.args[0]).strip(".").upper() == "UNION":
                    raise ValueError("Cannot produce a finite mesh for an unbounded half-space union")
                b = IFCFastTopology._half_space_mesh(second, entities, matrix, scale, a)
            else:
                b = IFCFastTopology._mesh_from_item(second, entities, matrix, circleSides, scale)
            return IFCFastTopology._boolean_mesh(a, b, str(item.args[0]).strip(".").upper())
        return None

    @staticmethod
    def _half_space_mesh(item, entities, matrix, scale, operand):
        """Bound a clipping half-space outside the finite operand's full extent."""
        if operand is None:
            raise ValueError("Unsupported IFC clipping operand")
        if not operand.get("vertices"):
            return {"vertices": [], "edges": [], "faces": []}
        surface = IFCFastTopology._entity_from_ref(item.args[0], entities)
        if surface is None or surface.type != "IFCPLANE":
            raise ValueError("Only planar IFC clipping half-spaces are supported")
        frame = IFCFastTopology._matmul(matrix, IFCFastTopology._axis2placement_matrix(
            IFCFastTopology._entity_from_ref(surface.args[0], entities), entities))
        origin = IFCFastTopology._transform_point([0,0,0], frame, scale)
        axes = [IFCFastTopology._normalize([frame[i][j] for i in range(3)]) for j in range(3)]
        local = [[IFCFastTopology._dot([p[i]-origin[i] for i in range(3)], axis) for axis in axes] for p in operand["vertices"]]
        margin = max(1.0, max(max(p[i] for p in local)-min(p[i] for p in local) for i in range(3)))
        low = [min(p[i] for p in local)-margin for i in range(3)]
        high = [max(p[i] for p in local)+margin for i in range(3)]
        if item.args[1] is True:
            high[2] = 0.0
            low[2] = min(low[2], -margin)
        else:
            low[2] = 0.0
            high[2] = max(high[2], margin)
        points = [[x,y,z] for z in (low[2],high[2]) for x,y in ((low[0],low[1]),(high[0],low[1]),(high[0],high[1]),(low[0],high[1]))]
        mesh = {"vertices": [[origin[i]+sum(p[j]*axes[j][i] for j in range(3)) for i in range(3)] for p in points],
                "edges": [], "faces": [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]}
        if item.type == "IFCBOXEDHALFSPACE":
            enclosure = IFCFastTopology._entity_from_ref(item.args[2], entities)
            box = IFCFastTopology._mesh_from_item(enclosure, entities, matrix, scale=scale) if enclosure else None
            return IFCFastTopology._boolean_mesh(mesh, box, "INTERSECTION")
        if item.type == "IFCPOLYGONALBOUNDEDHALFSPACE":
            boundary_frame = IFCFastTopology._matmul(matrix, IFCFastTopology._axis2placement_matrix(
                IFCFastTopology._entity_from_ref(item.args[2], entities), entities))
            inverse = IFCFastTopology._inverse_rigid_matrix(boundary_frame)
            # Work in IFC coordinates for the boundary extrusion, then scale once.
            heights = [IFCFastTopology._transform_point([v/scale for v in p], inverse)[2] for p in operand["vertices"]]
            z0, z1 = min(heights)-margin/scale, max(heights)+margin/scale
            boundary = IFCFastTopology._curve_points_local(IFCFastTopology._entity_from_ref(item.args[3], entities), entities)
            if not boundary:
                raise ValueError("Unsupported IFC half-space boundary")
            if IFCFastTopology._points_close(boundary[0], boundary[-1]):
                boundary = boundary[:-1]
            vertices = [IFCFastTopology._transform_point([p[0],p[1],z], boundary_frame, scale) for z in (z0,z1) for p in boundary]
            n = len(boundary)
            faces = [list(range(n)),list(range(n,2*n))] + [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
            prism = {"vertices": vertices, "edges": [], "faces": faces}
            clipped = IFCFastTopology._clip_convex_mesh(prism, origin, axes[2], item.args[1] is True)
            if clipped is not None:
                return clipped
            return IFCFastTopology._boolean_mesh(mesh, prism, "INTERSECTION")
        return mesh

    @staticmethod
    def _surface_model_mesh(item: IFCFastEntity, entities: Dict[int, IFCFastEntity], matrix: list, scale: float) -> Optional[dict]:
        meshes = []
        for ref in IFCFastTopology._refs_in_value(item.args[0] if item.args else None):
            shell = IFCFastTopology._entity_from_ref(ref, entities)
            if shell is not None:
                if shell.type in ("IFCCLOSEDSHELL", "IFCOPENSHELL", "IFCCONNECTEDFACESET"):
                    m = IFCFastTopology._shell_mesh(shell, entities, matrix, scale)
                    if m is not None:
                        meshes.append(m)
                elif shell.type in ("IFCFACE", "IFCADVANCEDFACE"):
                    m = IFCFastTopology._face_mesh(shell, entities, matrix, scale)
                    if m is not None:
                        meshes.append(m)
        return IFCFastTopology._merge_meshes(meshes, dedupe=True) if meshes else None

    @staticmethod
    def _shell_mesh(shell: IFCFastEntity, entities: Dict[int, IFCFastEntity], matrix: list, scale: float) -> Optional[dict]:
        if shell is None or not shell.args:
            return None
        meshes = []
        for ref in IFCFastTopology._refs_in_value(shell.args[0]):
            face = IFCFastTopology._entity_from_ref(ref, entities)
            if face is None or face.type not in ("IFCFACE", "IFCADVANCEDFACE"):
                raise ValueError("Unsupported IFC shell face")
            meshes.append(IFCFastTopology._face_mesh(face, entities, matrix, scale))
        return IFCFastTopology._merge_meshes(meshes, dedupe=True) if meshes else None

    @staticmethod
    def _loops_mesh(loops: list) -> dict:
        """Preserve inner bounds by triangulating a native face only when needed."""
        cleaned = []
        for loop in loops:
            pts = []
            for point in loop:
                if not pts or not IFCFastTopology._points_close(pts[-1], point):
                    pts.append(point)
            if len(pts) > 1 and IFCFastTopology._points_close(pts[0], pts[-1]):
                pts.pop()
            if len(pts) < 3:
                raise ValueError("Invalid IFC face boundary")
            cleaned.append(pts)
        if len(cleaned) == 1:
            return {"vertices": cleaned[0], "edges": [], "faces": [list(range(len(cleaned[0])))]}
        from topologicpy.Vertex import Vertex
        from topologicpy.Wire import Wire
        from topologicpy.Face import Face
        from topologicpy.Topology import Topology
        import numpy as np
        def safe_wire(loop):
            points = [np.asarray(p, dtype=float) for p in loop]
            if len(points) < 3 or any(point.shape != (3,) or not np.isfinite(point).all() for point in points):
                return None
            area_vector = np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)
            if float(np.linalg.norm(area_vector)) <= 1e-14:
                return None
            try:
                vertices = [Vertex.ByCoordinates(*point.tolist()) for point in points]
                if any(v is None or not Topology.IsInstance(v, "Vertex") for v in vertices):
                    return None
                return Wire.ByVertices(vertices, close=True, tolerance=1e-7)
            except (TypeError, ValueError, RuntimeError):
                return None
        wires = [safe_wire(loop) for loop in cleaned]
        if any(wire is None for wire in wires):
            raise ValueError('Could not construct a non-degenerate IFC face wire')
        face = Face.ByWires(wires[0], wires[1:], silent=True)
        if face is None:
            raise ValueError("Could not construct IFC face with inner bounds")
        mesh = Topology.Geometry(face, triangulate=True, silent=True)
        if not mesh or not mesh.get("faces"):
            raise ValueError("Could not triangulate IFC face with inner bounds")
        return mesh

    @staticmethod
    def _face_mesh(face: IFCFastEntity, entities: Dict[int, IFCFastEntity], matrix: list, scale: float) -> Optional[dict]:
        if face.type == "IFCADVANCEDFACE":
            surface = IFCFastTopology._entity_from_ref(face.args[1] if len(face.args) > 1 else None, entities)
            if surface is None or surface.type != "IFCPLANE":
                raise ValueError("Curved IfcAdvancedFace surfaces are not supported; refusing a planar approximation")
        loops = IFCFastTopology._face_loops(face, entities)
        if not loops:
            raise ValueError("IFC face has no valid boundary")
        mesh = IFCFastTopology._loops_mesh([[IFCFastTopology._transform_point(p, matrix, scale) for p in loop] for loop in loops])
        if face.type == "IFCADVANCEDFACE" and len(face.args) > 2 and face.args[2] is False:
            mesh["faces"] = [list(reversed(f)) for f in mesh["faces"]]
        return mesh

    @staticmethod
    def _face_loops(face: IFCFastEntity, entities: Dict[int, IFCFastEntity]) -> list:
        loops = []
        outer = None
        for bound_ref in IFCFastTopology._refs_in_value(face.args[0] if face.args else None):
            bound = IFCFastTopology._entity_from_ref(bound_ref, entities)
            if bound is None or bound.type not in ("IFCFACEOUTERBOUND", "IFCFACEBOUND"):
                continue
            loop_ent = IFCFastTopology._entity_from_ref(bound.args[0] if bound.args else None, entities)
            if loop_ent is None:
                continue
            pts = []
            if loop_ent.type == "IFCPOLYLOOP":
                for p_ref in IFCFastTopology._refs_in_value(loop_ent.args[0] if loop_ent.args else None):
                    p = IFCFastTopology._cartesian_point(p_ref, entities)
                    if p is not None:
                        pts.append(p)
            elif loop_ent.type == "IFCEDGELOOP":
                # Minimal edge-loop support. Curved edges are approximated by endpoints.
                for edge_ref in IFCFastTopology._refs_in_value(loop_ent.args[0] if loop_ent.args else None):
                    edge = IFCFastTopology._entity_from_ref(edge_ref, entities)
                    pts.extend(IFCFastTopology._edge_points(edge, entities))
            if len(bound.args) > 1 and bound.args[1] is False:
                pts.reverse()
            if len(pts) >= 3:
                if bound.type == "IFCFACEOUTERBOUND":
                    outer = pts
                else:
                    loops.append(pts)
        if outer is None and loops:
            # IFC permits faces whose bounds are all IfcFaceBound. The set is
            # unordered; for planar polygonal faces the enclosing loop has the
            # greatest area vector magnitude (independent of plane or winding).
            def area_vector_length(loop):
                vector = [0.0, 0.0, 0.0]
                for a, b in zip(loop, loop[1:]+loop[:1]):
                    cross = IFCFastTopology._cross(a, b)
                    vector = [vector[i]+cross[i] for i in range(3)]
                return IFCFastTopology._norm(vector)
            outer = max(loops, key=area_vector_length)
            loops = [loop for loop in loops if loop is not outer]
        return ([outer] if outer is not None else []) + loops

    @staticmethod
    def _edge_points(edge: Optional[IFCFastEntity], entities: Dict[int, IFCFastEntity]) -> list:
        if edge is None:
            return []
        if edge.type == "IFCORIENTEDEDGE":
            edge_element = IFCFastTopology._entity_from_ref(edge.args[2] if len(edge.args) > 2 else None, entities)
            pts = IFCFastTopology._edge_points(edge_element, entities)
            orientation = edge.args[3] if len(edge.args) > 3 else True
            return pts if orientation is not False else list(reversed(pts))
        if edge.type in ("IFCEDGE", "IFCEDGECURVE"):
            a = IFCFastTopology._vertex_point(edge.args[0] if len(edge.args) > 0 else None, entities)
            b = IFCFastTopology._vertex_point(edge.args[1] if len(edge.args) > 1 else None, entities)
            if edge.type == "IFCEDGECURVE":
                curve = IFCFastTopology._entity_from_ref(edge.args[2] if len(edge.args)>2 else None, entities)
                if curve is None:
                    raise ValueError("Missing IFC edge curve")
                if curve.type != "IFCLINE":
                    points = IFCFastTopology._curve_points_local(curve, entities)
                    if not points or a is None or b is None:
                        raise ValueError("Unsupported IFC edge curve: " + curve.type)
                    if len(edge.args)>3 and edge.args[3] is False:
                        points.reverse()
                    if not IFCFastTopology._points_close(points[0],a) or not IFCFastTopology._points_close(points[-1],b):
                        raise ValueError("Unsupported trimmed IFC edge curve")
                    return points
            return [p for p in [a, b] if p is not None]
        return []

    @staticmethod
    def _vertex_point(v: Any, entities: Dict[int, IFCFastEntity]) -> Optional[list]:
        vertex = IFCFastTopology._entity_from_ref(v, entities)
        if vertex is None:
            return None
        if vertex.type == "IFCVERTEXPOINT":
            return IFCFastTopology._cartesian_point(vertex.args[0] if vertex.args else None, entities)
        return None

    @staticmethod
    def _mapped_item_mesh(item: IFCFastEntity, entities: Dict[int, IFCFastEntity], matrix: list, circleSides: int, scale: float) -> Optional[dict]:
        """
        Returns mesh data for an IfcMappedItem.

        The correct transform chain is:

            product/local placement * mapping target * inverse(mapping source origin)

        The previous version used:

            product/local placement * mapping target * mapping source origin

        That is wrong when the representation map has a non-identity
        MappingOrigin. It typically shows up first in repeated components such
        as window panes, mullions, curtain-wall parts, and partition modules.
        """
        mapping_source = IFCFastTopology._entity_from_ref(item.args[0] if len(item.args) > 0 else None, entities)
        operator = IFCFastTopology._entity_from_ref(item.args[1] if len(item.args) > 1 else None, entities)
        if mapping_source is None or mapping_source.type != "IFCREPRESENTATIONMAP":
            return None

        origin = IFCFastTopology._entity_from_ref(mapping_source.args[0] if len(mapping_source.args) > 0 else None, entities)
        origin_matrix = IFCFastTopology._axis2placement_matrix(origin, entities)
        origin_inverse = IFCFastTopology._inverse_rigid_matrix(origin_matrix)

        source_rep = IFCFastTopology._entity_from_ref(mapping_source.args[1] if len(mapping_source.args) > 1 else None, entities)
        op_matrix = IFCFastTopology._mapped_item_operator_matrix(operator, entities)

        new_matrix = IFCFastTopology._matmul(matrix, IFCFastTopology._matmul(op_matrix, origin_inverse))

        meshes = []
        if source_rep is not None and source_rep.type == "IFCSHAPEREPRESENTATION":
            for ref in IFCFastTopology._refs_in_value(source_rep.args[3] if len(source_rep.args) > 3 else None):
                child = IFCFastTopology._entity_from_ref(ref, entities)
                if child is not None:
                    m = IFCFastTopology._mesh_from_item(child, entities, new_matrix, circleSides, scale)
                    if m is not None:
                        meshes.append(m)
        return IFCFastTopology._merge_meshes(meshes, dedupe=True) if meshes else None

    # ------------------------------------------------------------------
    # Swept solids / profiles
    # ------------------------------------------------------------------

    @staticmethod
    def _extruded_area_solid_mesh(solid: IFCFastEntity, entities: Dict[int, IFCFastEntity], product_matrix: list, circleSides: int, scale: float) -> Optional[dict]:
        if len(solid.args) < 4:
            return None
        profile = IFCFastTopology._entity_from_ref(solid.args[0], entities)
        position = IFCFastTopology._axis2placement_matrix(IFCFastTopology._entity_from_ref(solid.args[1], entities), entities)
        direction = IFCFastTopology._direction(solid.args[2], entities, default=[0.0, 0.0, 1.0])
        depth = IFCFastTopology._as_float(solid.args[3], 0.0)
        if profile is None or abs(depth) <= 1e-12:
            return None
        loops = IFCFastTopology._profile_loops(profile, entities, circleSides)
        if not loops:
            return None
        if len(loops) > 1:
            direction = IFCFastTopology._normalize(IFCFastTopology._normalise_point(direction))
            offset = [v * depth for v in direction]
            matrix = IFCFastTopology._matmul(product_matrix, position)
            bottom = []
            top = []
            sides = []
            for loop in loops:
                if IFCFastTopology._points_close(loop[0], loop[-1]):
                    loop = loop[:-1]
                low = [IFCFastTopology._transform_point(p, matrix, scale) for p in loop]
                high = [IFCFastTopology._transform_point([p[i]+offset[i] for i in range(3)], matrix, scale) for p in loop]
                bottom.append(low)
                top.append(high)
                for i in range(len(low)):
                    j = (i+1) % len(low)
                    sides.append({"vertices": [low[i], low[j], high[j], high[i]], "edges": [], "faces": [[0,1,2,3]]})
            return IFCFastTopology._merge_meshes([IFCFastTopology._loops_mesh(bottom), IFCFastTopology._loops_mesh(top)] + sides, dedupe=True)
        outer = loops[0]
        if len(outer) > 1 and IFCFastTopology._points_close(outer[0], outer[-1]):
            outer = outer[:-1]
        if len(outer) < 3:
            return None
        direction = IFCFastTopology._normalize(IFCFastTopology._normalise_point(direction))
        if IFCFastTopology._norm(direction) <= 1e-12:
            direction = [0.0, 0.0, 1.0]
        top_offset = [direction[0] * depth, direction[1] * depth, direction[2] * depth]
        n = len(outer)
        local_vertices = [IFCFastTopology._normalise_point(p) for p in outer]
        local_vertices += [[p[0] + top_offset[0], p[1] + top_offset[1], p[2] + top_offset[2]] for p in local_vertices[:n]]
        matrix = IFCFastTopology._matmul(product_matrix, position)
        vertices = [IFCFastTopology._transform_point(p, matrix, scale) for p in local_vertices]
        faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))]
        for i in range(n):
            j = (i + 1) % n
            faces.append([i, j, j + n, i + n])
        return {"vertices": vertices, "edges": [], "faces": faces}

    @staticmethod
    def _profile_loops(profile: IFCFastEntity, entities: Dict[int, IFCFastEntity], circleSides: int) -> list:
        t = profile.type
        if t == "IFCARBITRARYCLOSEDPROFILEDEF":
            curve = IFCFastTopology._entity_from_ref(profile.args[2] if len(profile.args) > 2 else None, entities)
            pts = IFCFastTopology._curve_points_local(curve, entities, circleSides)
            return [pts] if pts else []
        if t == "IFCARBITRARYPROFILEDEFWITHVOIDS":
            outer_curve = IFCFastTopology._entity_from_ref(profile.args[2] if len(profile.args) > 2 else None, entities)
            pts = IFCFastTopology._curve_points_local(outer_curve, entities, circleSides)
            loops = [pts] if pts else []
            for ref in IFCFastTopology._refs_in_value(profile.args[3] if len(profile.args) > 3 else None):
                inner = IFCFastTopology._curve_points_local(IFCFastTopology._entity_from_ref(ref, entities), entities, circleSides)
                if not inner:
                    raise ValueError("Unsupported IFC profile void curve")
                loops.append(inner)
            return loops
        if t == "IFCRECTANGLEPROFILEDEF":
            xdim = IFCFastTopology._as_float(profile.args[3] if len(profile.args) > 3 else 0.0, 0.0)
            ydim = IFCFastTopology._as_float(profile.args[4] if len(profile.args) > 4 else 0.0, 0.0)
            hx, hy = xdim * 0.5, ydim * 0.5
            pts = [[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]]
            pos = IFCFastTopology._axis2placement_matrix(IFCFastTopology._entity_from_ref(profile.args[2] if len(profile.args) > 2 else None, entities), entities)
            return [[IFCFastTopology._transform_point(p, pos) for p in pts]]
        if t == "IFCCIRCLEPROFILEDEF":
            radius = IFCFastTopology._as_float(profile.args[3] if len(profile.args) > 3 else 0.0, 0.0)
            if radius <= 0:
                return []
            sides = max(8, int(circleSides or 24))
            pts = [[radius * math.cos(2 * math.pi * i / sides), radius * math.sin(2 * math.pi * i / sides), 0.0] for i in range(sides)]
            pos = IFCFastTopology._axis2placement_matrix(IFCFastTopology._entity_from_ref(profile.args[2] if len(profile.args) > 2 else None, entities), entities)
            return [[IFCFastTopology._transform_point(p, pos) for p in pts]]
        return []

    @staticmethod
    def _plane_angle_unit_scale(entities):
        """Resolve assigned curve parameters to radians (unitless fragments use radians)."""
        def factor(unit, seen):
            if unit is None or unit.id in seen:
                raise ValueError("Invalid IFC plane angle unit")
            if len(unit.args) < 2 or unit.args[1] != "PLANEANGLEUNIT":
                raise ValueError("Invalid IFC plane angle conversion unit")
            if unit.type == "IFCSIUNIT" and unit.args[2] is None and unit.args[3] == "RADIAN":
                return 1.0
            if unit.type == "IFCCONVERSIONBASEDUNIT":
                measure = IFCFastTopology._entity_from_ref(unit.args[3], entities)
                if measure is None or measure.type != "IFCMEASUREWITHUNIT":
                    raise ValueError("Invalid IFC plane angle conversion factor")
                value = IFCFastTopology._validated_scale(IFCFastTopology._as_float(measure.args[0]))
                base = IFCFastTopology._entity_from_ref(measure.args[1], entities)
                return value * factor(base, seen | {unit.id})
            raise ValueError("Unsupported IFC plane angle unit")

        projects = [e for e in entities.values() if e.type == "IFCPROJECT"]
        assignments = [IFCFastTopology._entity_from_ref(e.args[8], entities)
                       for e in projects if len(e.args) > 8 and e.args[8] is not None]
        if not projects:
            assignments = [e for e in entities.values() if e.type == "IFCUNITASSIGNMENT"]
        factors = []
        for assignment in assignments:
            if assignment is None or assignment.type != "IFCUNITASSIGNMENT":
                raise ValueError("Invalid IFC project unit assignment")
            for ref in IFCFastTopology._refs_in_value(assignment.args[0]):
                unit = IFCFastTopology._entity_from_ref(ref, entities)
                if unit is not None and len(unit.args) > 1 and unit.args[1] == "PLANEANGLEUNIT":
                    factors.append(factor(unit, set()))
        if factors and any(not math.isclose(v, factors[0], rel_tol=1e-12) for v in factors):
            raise ValueError("Conflicting IFC plane angle units")
        return factors[0] if factors else 1.0

    @staticmethod
    def _curve_points_local(curve: Optional[IFCFastEntity], entities: Dict[int, IFCFastEntity], circleSides: int = 24, _active=None) -> list:
        if curve is None:
            return []
        active = set() if _active is None else _active
        if curve.id in active:
            raise ValueError("Cyclic IFC composite curve")
        active = active | {curve.id}
        if curve.type == "IFCCOMPOSITECURVE":
            points = []
            for ref in IFCFastTopology._refs_in_value(curve.args[0]):
                segment = IFCFastTopology._entity_from_ref(ref, entities)
                if segment is None or segment.type != "IFCCOMPOSITECURVESEGMENT":
                    raise ValueError("Invalid IFC composite curve segment")
                parent = IFCFastTopology._entity_from_ref(segment.args[2], entities)
                part = IFCFastTopology._curve_points_local(parent, entities, circleSides, active)
                if not part:
                    raise ValueError("Unsupported IFC composite curve segment")
                if segment.args[1] is False:
                    part = list(reversed(part))
                if points:
                    if not IFCFastTopology._points_close(points[-1], part[0]):
                        raise ValueError("Disconnected IFC composite curve segments")
                    part = part[1:]
                points.extend(part)
            return points
        if curve.type == "IFCTRIMMEDCURVE":
            basis = IFCFastTopology._entity_from_ref(curve.args[0], entities)
            if basis is None or basis.type != "IFCCIRCLE":
                return []
            frame = IFCFastTopology._axis2placement_matrix(
                IFCFastTopology._entity_from_ref(basis.args[0], entities), entities)
            inverse = IFCFastTopology._inverse_rigid_matrix(frame)
            radius = IFCFastTopology._as_float(basis.args[1])
            if radius <= 0:
                raise ValueError("Invalid IFC trimmed circle radius")
            angle_scale = IFCFastTopology._plane_angle_unit_scale(entities)

            def parameter(values):
                # Honour the preferred trimming representation when both are present.
                prefer_parameter = len(curve.args) > 4 and curve.args[4] == "PARAMETER"
                ordered = sorted(values, key=lambda v: (isinstance(v, tuple) and v[0] == "REF") == prefer_parameter)
                for value in ordered:
                    point = IFCFastTopology._entity_from_ref(value, entities)
                    if point is not None and point.type == "IFCCARTESIANPOINT":
                        local = IFCFastTopology._transform_point(
                            IFCFastTopology._normalise_point(point.args[0]), inverse)
                        return math.atan2(local[1], local[0])
                    if isinstance(value, (int, float)) or (isinstance(value, tuple) and value[0] == "CALL"):
                        return IFCFastTopology._as_float(value) * angle_scale
                raise ValueError("Unsupported IFC circle trimming parameter")

            start, end = parameter(curve.args[1]), parameter(curve.args[2])
            sweep = (end - start) % (2 * math.pi)
            if curve.args[3] is False:
                sweep = -((start - end) % (2 * math.pi))
            count = max(1, math.ceil(abs(sweep) * max(8, int(circleSides)) / (2 * math.pi)))
            return [IFCFastTopology._transform_point(
                [radius * math.cos(start + sweep*i/count),
                 radius * math.sin(start + sweep*i/count), 0], frame)
                for i in range(count + 1)]
        if curve.type == "IFCPOLYLINE":
            return IFCFastTopology._polyline_points(curve, entities)
        if curve.type == "IFCINDEXEDPOLYCURVE":
            pts, edges = IFCFastTopology._indexed_polycurve_points_edges(curve, entities)
            ordered = []
            for a, b in edges:
                if ordered and not IFCFastTopology._points_close(ordered[-1], pts[a]):
                    raise ValueError("Disconnected IfcIndexedPolyCurve segments")
                if not ordered:
                    ordered.append(pts[a])
                ordered.append(pts[b])
            return ordered
        return []

    @staticmethod
    def _polyline_points(polyline: IFCFastEntity, entities: Dict[int, IFCFastEntity]) -> list:
        pts = []
        for r in IFCFastTopology._refs_in_value(polyline.args[0] if polyline.args else None):
            p = IFCFastTopology._cartesian_point(r, entities)
            if p is not None:
                pts.append(p)
        return pts

    @staticmethod
    def _arc_points(a, b, c, circleSides=24):
        u = [b[i]-a[i] for i in range(3)]
        v = [c[i]-a[i] for i in range(3)]
        normal = IFCFastTopology._cross(u, v)
        norm2 = IFCFastTopology._dot(normal, normal)
        if norm2 <= 1e-24:
            raise ValueError("Collinear IFC arc points")
        vx = IFCFastTopology._cross(v, normal)
        nx = IFCFastTopology._cross(normal, u)
        center = [a[i]+(IFCFastTopology._dot(u,u)*vx[i]+IFCFastTopology._dot(v,v)*nx[i])/(2*norm2) for i in range(3)]
        x = IFCFastTopology._normalize([a[i]-center[i] for i in range(3)])
        y = IFCFastTopology._cross(IFCFastTopology._normalize(normal), x)
        radius = IFCFastTopology._norm([a[i]-center[i] for i in range(3)])
        def angle(p):
            delta = [p[i]-center[i] for i in range(3)]
            return math.atan2(IFCFastTopology._dot(delta,y), IFCFastTopology._dot(delta,x)) % (2*math.pi)
        mid, end = angle(b), angle(c)
        if mid > end:
            mid -= 2*math.pi
            end -= 2*math.pi
        points = [a]
        for start, finish in ((0.0,mid),(mid,end)):
            count = max(1, math.ceil(abs(finish-start)*max(8,circleSides)/(2*math.pi)))
            points.extend([[center[j]+radius*(math.cos(start+(finish-start)*i/count)*x[j]+math.sin(start+(finish-start)*i/count)*y[j]) for j in range(3)] for i in range(1,count+1)])
        points[-1] = c
        return points

    @staticmethod
    def _indexed_polycurve_points_edges(curve: IFCFastEntity, entities: Dict[int, IFCFastEntity]) -> tuple[list, list]:
        point_list = IFCFastTopology._entity_from_ref(curve.args[0] if curve.args else None, entities)
        if point_list is None:
            return [], []
        pts = []
        coords = point_list.args[0] if point_list.args else []
        if isinstance(coords, list):
            for c in coords:
                if isinstance(c, list):
                    pts.append(IFCFastTopology._normalise_point(c))
        edges = [[i, i + 1] for i in range(len(pts) - 1)]
        segments = curve.args[1] if len(curve.args) > 1 else None
        if isinstance(segments, list) and segments:
            edges = []
            for seg in segments:
                if not (isinstance(seg, tuple) and len(seg) == 3 and seg[0] == "CALL"):
                    raise ValueError("Invalid IFC indexed curve segment")
                idxs = [int(x)-1 for x in seg[2][0]]
                if any(i < 0 or i >= len(coords) for i in idxs):
                    raise ValueError("IFC indexed curve point index out of range")
                if seg[1] == "IFCLINEINDEX":
                    edges.extend([[a,b] for a,b in zip(idxs[:-1],idxs[1:])])
                elif seg[1] == "IFCARCINDEX" and len(idxs) == 3:
                    arc = IFCFastTopology._arc_points(*(pts[i] for i in idxs))
                    chain = [idxs[0]]
                    for point in arc[1:-1]:
                        chain.append(len(pts))
                        pts.append(point)
                    chain.append(idxs[-1])
                    edges.extend([[a,b] for a,b in zip(chain[:-1],chain[1:])])
                else:
                    raise ValueError("Unsupported IFC indexed curve segment: " + str(seg[1]))
        return pts, edges

    @staticmethod
    def _bounding_box_mesh(box: IFCFastEntity, entities: Dict[int, IFCFastEntity]) -> Optional[dict]:
        corner = IFCFastTopology._cartesian_point(box.args[0] if len(box.args) > 0 else None, entities)
        if corner is None or len(box.args) < 4:
            return None
        xdim = IFCFastTopology._as_float(box.args[1], 0.0)
        ydim = IFCFastTopology._as_float(box.args[2], 0.0)
        zdim = IFCFastTopology._as_float(box.args[3], 0.0)
        x, y, z = IFCFastTopology._normalise_point(corner)
        verts = [
            [x, y, z], [x + xdim, y, z], [x + xdim, y + ydim, z], [x, y + ydim, z],
            [x, y, z + zdim], [x + xdim, y, z + zdim], [x + xdim, y + ydim, z + zdim], [x, y + ydim, z + zdim],
        ]
        faces = [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        return {"vertices": verts, "edges": [], "faces": faces}

    # ------------------------------------------------------------------
    # Placement / transforms
    # ------------------------------------------------------------------

    @staticmethod
    def _product_placement_matrix(
        product: IFCFastEntity,
        entities: Dict[int, IFCFastEntity],
        cache: dict = None,
    ) -> list:
        cache_key = ("product", product.id) if product is not None else None
        if isinstance(cache, dict) and cache_key in cache:
            return cache[cache_key]
        placement = IFCFastTopology._entity_from_ref(
            product.args[5] if len(product.args) > 5 else None,
            entities,
        )
        matrix = IFCFastTopology._local_placement_matrix(
            placement,
            entities,
            cache=cache,
        )
        if isinstance(cache, dict) and cache_key is not None:
            cache[cache_key] = matrix
        return matrix

    @staticmethod
    def _local_placement_matrix(
        placement: Optional[IFCFastEntity],
        entities: Dict[int, IFCFastEntity],
        cache: dict = None,
    ) -> list:
        if placement is None or placement.type != "IFCLOCALPLACEMENT":
            return IFCFastTopology._identity()
        cache_key = ("local", placement.id)
        if isinstance(cache, dict) and cache_key in cache:
            return cache[cache_key]
        parent = IFCFastTopology._entity_from_ref(
            placement.args[0] if len(placement.args) > 0 else None,
            entities,
        )
        rel = IFCFastTopology._entity_from_ref(
            placement.args[1] if len(placement.args) > 1 else None,
            entities,
        )
        parent_matrix = (
            IFCFastTopology._local_placement_matrix(parent, entities, cache=cache)
            if parent is not None
            else IFCFastTopology._identity()
        )
        rel_matrix = IFCFastTopology._axis2placement_matrix(rel, entities)
        matrix = IFCFastTopology._matmul(parent_matrix, rel_matrix)
        if isinstance(cache, dict):
            cache[cache_key] = matrix
        return matrix

    @staticmethod
    def _axis2placement_matrix(axis: Optional[IFCFastEntity], entities: Dict[int, IFCFastEntity]) -> list:
        if axis is None:
            return IFCFastTopology._identity()
        if axis.type == "IFCAXIS2PLACEMENT3D":
            loc = IFCFastTopology._cartesian_point(axis.args[0] if len(axis.args) > 0 else None, entities) or [0.0, 0.0, 0.0]
            z = IFCFastTopology._direction(axis.args[1] if len(axis.args) > 1 else None, entities, default=[0.0, 0.0, 1.0])
            x = IFCFastTopology._direction(axis.args[2] if len(axis.args) > 2 else None, entities, default=[1.0, 0.0, 0.0])
            z = IFCFastTopology._normalize(IFCFastTopology._normalise_point(z))
            x = IFCFastTopology._normalize(IFCFastTopology._normalise_point(x))
            y = IFCFastTopology._normalize(IFCFastTopology._cross(z, x))
            x = IFCFastTopology._normalize(IFCFastTopology._cross(y, z))
            loc = IFCFastTopology._normalise_point(loc)
            return [[x[0], y[0], z[0], loc[0]], [x[1], y[1], z[1], loc[1]], [x[2], y[2], z[2], loc[2]], [0.0, 0.0, 0.0, 1.0]]
        if axis.type == "IFCAXIS2PLACEMENT2D":
            loc = IFCFastTopology._cartesian_point(axis.args[0] if len(axis.args) > 0 else None, entities) or [0.0, 0.0, 0.0]
            x = IFCFastTopology._direction(axis.args[1] if len(axis.args) > 1 else None, entities, default=[1.0, 0.0, 0.0])
            x = IFCFastTopology._normalize(IFCFastTopology._normalise_point(x))
            y = [-x[1], x[0], 0.0]
            loc = IFCFastTopology._normalise_point(loc)
            return [[x[0], y[0], 0.0, loc[0]], [x[1], y[1], 0.0, loc[1]], [0.0, 0.0, 1.0, loc[2]], [0.0, 0.0, 0.0, 1.0]]
        return IFCFastTopology._identity()

    @staticmethod
    def _mapped_item_operator_matrix(operator: Optional[IFCFastEntity], entities: Dict[int, IFCFastEntity]) -> list:
        if operator is None:
            return IFCFastTopology._identity()

        if operator.type in ("IFCCARTESIANTRANSFORMATIONOPERATOR3D", "IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM"):
            raw_axis1 = IFCFastTopology._direction(operator.args[0] if len(operator.args) > 0 else None, entities, default=[1.0, 0.0, 0.0])
            raw_axis2 = IFCFastTopology._direction(operator.args[1] if len(operator.args) > 1 else None, entities, default=None)
            origin = IFCFastTopology._cartesian_point(operator.args[2] if len(operator.args) > 2 else None, entities) or [0.0, 0.0, 0.0]
            s1 = IFCFastTopology._as_float(operator.args[3] if len(operator.args) > 3 else 1.0, 1.0)
            raw_axis3 = IFCFastTopology._direction(operator.args[4] if len(operator.args) > 4 else None, entities, default=None)
            s2 = IFCFastTopology._as_float(operator.args[5] if len(operator.args) > 5 else s1, s1)
            s3 = IFCFastTopology._as_float(operator.args[6] if len(operator.args) > 6 else s1, s1)

            x = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis1 or [1.0, 0.0, 0.0]))
            if raw_axis2 is not None:
                y = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis2))
            elif raw_axis3 is not None:
                z_tmp = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis3))
                y = IFCFastTopology._normalize(IFCFastTopology._cross(z_tmp, x))
            else:
                y = [0.0, 1.0, 0.0]

            if raw_axis3 is not None:
                z = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis3))
            else:
                z = IFCFastTopology._normalize(IFCFastTopology._cross(x, y))

            y = IFCFastTopology._normalize(IFCFastTopology._cross(z, x))
            x = IFCFastTopology._normalize(IFCFastTopology._cross(y, z))

            o = IFCFastTopology._normalise_point(origin)
            return [
                [x[0] * s1, y[0] * s2, z[0] * s3, o[0]],
                [x[1] * s1, y[1] * s2, z[1] * s3, o[1]],
                [x[2] * s1, y[2] * s2, z[2] * s3, o[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]

        if operator.type == "IFCCARTESIANTRANSFORMATIONOPERATOR2D":
            raw_axis1 = IFCFastTopology._direction(operator.args[0] if len(operator.args) > 0 else None, entities, default=[1.0, 0.0, 0.0])
            raw_axis2 = IFCFastTopology._direction(operator.args[1] if len(operator.args) > 1 else None, entities, default=None)
            origin = IFCFastTopology._cartesian_point(operator.args[2] if len(operator.args) > 2 else None, entities) or [0.0, 0.0, 0.0]
            s1 = IFCFastTopology._as_float(operator.args[3] if len(operator.args) > 3 else 1.0, 1.0)
            x = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis1 or [1.0, 0.0, 0.0]))
            if raw_axis2 is None:
                y = [-x[1], x[0], 0.0]
            else:
                y = IFCFastTopology._normalize(IFCFastTopology._normalise_point(raw_axis2))
            o = IFCFastTopology._normalise_point(origin)
            return [
                [x[0] * s1, y[0] * s1, 0.0, o[0]],
                [x[1] * s1, y[1] * s1, 0.0, o[1]],
                [0.0, 0.0, s1, o[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]

        return IFCFastTopology._identity()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------


    @staticmethod
    def _ifc_display_class(ifcType):
        """
        Returns a canonical IFC class name such as IfcBuildingStorey.

        Python's title-casing cannot recover internal IFC camel case
        (for example IFCOPENINGELEMENT -> IfcOpeningelement), so this
        method uses a curated table for common IFC classes and falls back
        conservatively for uncommon entities.
        """
        if ifcType is None:
            return None
        s = str(ifcType).strip()
        if not s:
            return None
        key = s.replace("_", "").upper()
        canonical = {
            "IFCPROJECT": "IfcProject",
            "IFCSITE": "IfcSite",
            "IFCBUILDING": "IfcBuilding",
            "IFCBUILDINGSTOREY": "IfcBuildingStorey",
            "IFCSPACE": "IfcSpace",
            "IFCZONE": "IfcZone",
            "IFCSYSTEM": "IfcSystem",
            "IFCWALL": "IfcWall",
            "IFCWALLSTANDARDCASE": "IfcWallStandardCase",
            "IFCWALLELEMENTEDCASE": "IfcWallElementedCase",
            "IFCCURTAINWALL": "IfcCurtainWall",
            "IFCDOOR": "IfcDoor",
            "IFCDOORSTANDARDCASE": "IfcDoorStandardCase",
            "IFCWINDOW": "IfcWindow",
            "IFCWINDOWSTANDARDCASE": "IfcWindowStandardCase",
            "IFCSLAB": "IfcSlab",
            "IFCSLABSTANDARDCASE": "IfcSlabStandardCase",
            "IFCSLABELEMENTEDCASE": "IfcSlabElementedCase",
            "IFCROOF": "IfcRoof",
            "IFCCOLUMN": "IfcColumn",
            "IFCCOLUMNSTANDARDCASE": "IfcColumnStandardCase",
            "IFCBEAM": "IfcBeam",
            "IFCBEAMSTANDARDCASE": "IfcBeamStandardCase",
            "IFCMEMBER": "IfcMember",
            "IFCSTAIR": "IfcStair",
            "IFCSTAIRFLIGHT": "IfcStairFlight",
            "IFCRAILING": "IfcRailing",
            "IFCOPENINGELEMENT": "IfcOpeningElement",
            "IFCBUILDINGELEMENTPROXY": "IfcBuildingElementProxy",
            "IFCFURNISHINGELEMENT": "IfcFurnishingElement",
            "IFCFURNITURE": "IfcFurniture",
            "IFCDISTRIBUTIONPORT": "IfcDistributionPort",
            "IFCDISTRIBUTIONELEMENT": "IfcDistributionElement",
            "IFCDISTRIBUTIONFLOWELEMENT": "IfcDistributionFlowElement",
            "IFCDISTRIBUTIONCONTROLELEMENT": "IfcDistributionControlElement",
            "IFCENERGYCONVERSIONDEVICE": "IfcEnergyConversionDevice",
            "IFCFLOWTERMINAL": "IfcFlowTerminal",
            "IFCFLOWSEGMENT": "IfcFlowSegment",
            "IFCFLOWFITTING": "IfcFlowFitting",
            "IFCFLOWCONTROLLER": "IfcFlowController",
            "IFCFLOWMOVINGDEVICE": "IfcFlowMovingDevice",
            "IFCFLOWSTORAGEDEVICE": "IfcFlowStorageDevice",
            "IFCFLOWTREATMENTDEVICE": "IfcFlowTreatmentDevice",
            "IFCDUCTSEGMENT": "IfcDuctSegment",
            "IFCDUCTFITTING": "IfcDuctFitting",
            "IFCPIPESEGMENT": "IfcPipeSegment",
            "IFCPIPEFITTING": "IfcPipeFitting",
            "IFCPUMP": "IfcPump",
            "IFCFAN": "IfcFan",
            "IFCVALVE": "IfcValve",
            "IFCDAMPER": "IfcDamper",
            "IFCBOILER": "IfcBoiler",
            "IFCCHILLER": "IfcChiller",
            "IFCSENSOR": "IfcSensor",
            "IFCLIGHTFIXTURE": "IfcLightFixture",
            "IFCMATERIAL": "IfcMaterial",
            "IFCMATERIALLIST": "IfcMaterialList",
            "IFCMATERIALLAYERSET": "IfcMaterialLayerSet",
            "IFCMATERIALCONSTITUENTSET": "IfcMaterialConstituentSet",
            "IFCPROPERTYSET": "IfcPropertySet",
            "IFCELEMENTQUANTITY": "IfcElementQuantity",
            "IFCCLASSIFICATIONREFERENCE": "IfcClassificationReference",
            "IFCRELCONTAINEDINSPATIALSTRUCTURE": "IfcRelContainedInSpatialStructure",
            "IFCRELAGGREGATES": "IfcRelAggregates",
            "IFCRELNESTS": "IfcRelNests",
            "IFCRELASSIGNSTOGROUP": "IfcRelAssignsToGroup",
            "IFCRELDEFINESBYPROPERTIES": "IfcRelDefinesByProperties",
            "IFCRELDEFINESBYTYPE": "IfcRelDefinesByType",
            "IFCRELASSOCIATESMATERIAL": "IfcRelAssociatesMaterial",
            "IFCRELASSOCIATESCLASSIFICATION": "IfcRelAssociatesClassification",
            "IFCRELASSOCIATESDOCUMENT": "IfcRelAssociatesDocument",
            "IFCRELASSOCIATESAPPROVAL": "IfcRelAssociatesApproval",
            "IFCRELASSOCIATESCONSTRAINT": "IfcRelAssociatesConstraint",
            "IFCRELVOIDSELEMENT": "IfcRelVoidsElement",
            "IFCRELFILLSELEMENT": "IfcRelFillsElement",
            "IFCRELSPACEBOUNDARY": "IfcRelSpaceBoundary",
            "IFCRELSPACEBOUNDARY1STLEVEL": "IfcRelSpaceBoundary1stLevel",
            "IFCRELSPACEBOUNDARY2NDLEVEL": "IfcRelSpaceBoundary2ndLevel",
            "IFCRELCONNECTSELEMENTS": "IfcRelConnectsElements",
            "IFCRELCONNECTSPATHELEMENTS": "IfcRelConnectsPathElements",
            "IFCRELCONNECTSPORTS": "IfcRelConnectsPorts",
            "IFCRELCONNECTSPORTTOELEMENT": "IfcRelConnectsPortToElement",
            "IFCRELSERVICESBUILDINGS": "IfcRelServicesBuildings",
        }
        if key in canonical:
            return canonical[key]
        if key.startswith("IFC"):
            return "Ifc" + key[3:].lower().title().replace("_", "")
        return s

    @staticmethod
    def _ifc_to_brick_maps():
        """
        Returns curated IFC-to-Brick mapping tables.

        The table is deliberately split into:
        - direct: concrete IFC classes/types that can be mapped safely.
        - generic: abstract IFC MEP supertypes that must remain conservative.
        - keyword: optional controlled refinement tokens for explicit type/predefined
          metadata. Current class-level mapping does not use loose keyword
          refinement for abstract supertypes to avoid false positives.
        """
        direct = {
            # Air-side equipment and terminals.
            "IFCAIRTERMINAL": "brick:Air_Terminal",
            "IFCAIRTERMINALTYPE": "brick:Air_Terminal",
            "IFCAIRTERMINALBOX": "brick:Terminal_Unit",
            "IFCAIRTERMINALBOXTYPE": "brick:Terminal_Unit",
            "IFCAIRTOAIRHEATRECOVERY": "brick:Heat_Exchanger",
            "IFCAIRTOAIRHEATRECOVERYTYPE": "brick:Heat_Exchanger",
            "IFCCOOLEDBEAM": "brick:Chilled_Beam",
            "IFCCOOLEDBEAMTYPE": "brick:Chilled_Beam",
            "IFCDAMPER": "brick:Damper",
            "IFCDAMPERTYPE": "brick:Damper",
            "IFCDUCTSEGMENT": "brick:Duct",
            "IFCDUCTSEGMENTTYPE": "brick:Duct",
            "IFCDUCTFITTING": "brick:Duct_Fitting",
            "IFCDUCTFITTINGTYPE": "brick:Duct_Fitting",
            "IFCDUCTSILENCER": "brick:Duct",
            "IFCDUCTSILENCERTYPE": "brick:Duct",
            "IFCFAN": "brick:Fan",
            "IFCFANTYPE": "brick:Fan",
            "IFCFILTER": "brick:Filter",
            "IFCFILTERTYPE": "brick:Filter",
            "IFCHUMIDIFIER": "brick:Humidifier",
            "IFCHUMIDIFIERTYPE": "brick:Humidifier",
            "IFCSTACKTERMINAL": "brick:Exhaust_Fan",
            "IFCSTACKTERMINALTYPE": "brick:Exhaust_Fan",

            # Hydronic / plant / energy conversion equipment.
            "IFCBOILER": "brick:Boiler",
            "IFCBOILERTYPE": "brick:Boiler",
            "IFCBURNER": "brick:Burner",
            "IFCBURNERTYPE": "brick:Burner",
            "IFCCHILLER": "brick:Chiller",
            "IFCCHILLERTYPE": "brick:Chiller",
            "IFCCOIL": "brick:Coil",
            "IFCCOILTYPE": "brick:Coil",
            "IFCCOMPRESSOR": "brick:Compressor",
            "IFCCOMPRESSORTYPE": "brick:Compressor",
            "IFCCONDENSER": "brick:Condenser",
            "IFCCONDENSERTYPE": "brick:Condenser",
            "IFCCOOLINGTOWER": "brick:Cooling_Tower",
            "IFCCOOLINGTOWERTYPE": "brick:Cooling_Tower",
            "IFCEVAPORATIVECOOLER": "brick:Evaporative_Cooler",
            "IFCEVAPORATIVECOOLERTYPE": "brick:Evaporative_Cooler",
            "IFCEVAPORATOR": "brick:Evaporator",
            "IFCEVAPORATORTYPE": "brick:Evaporator",
            "IFCHEATEXCHANGER": "brick:Heat_Exchanger",
            "IFCHEATEXCHANGERTYPE": "brick:Heat_Exchanger",
            "IFCPUMP": "brick:Pump",
            "IFCPUMPTYPE": "brick:Pump",
            "IFCTANK": "brick:Storage_Tank",
            "IFCTANKTYPE": "brick:Storage_Tank",
            "IFCTUBEBUNDLE": "brick:Heat_Exchanger",
            "IFCTUBEBUNDLETYPE": "brick:Heat_Exchanger",
            "IFCUNITARYEQUIPMENT": "brick:Unitary_HVAC",
            "IFCUNITARYEQUIPMENTTYPE": "brick:Unitary_HVAC",

            # Piping and plumbing.
            "IFCPIPESEGMENT": "brick:Pipe",
            "IFCPIPESEGMENTTYPE": "brick:Pipe",
            "IFCPIPEFITTING": "brick:Pipe_Fitting",
            "IFCPIPEFITTINGTYPE": "brick:Pipe_Fitting",
            "IFCVALVE": "brick:Valve",
            "IFCVALVETYPE": "brick:Valve",
            "IFCSANITARYTERMINAL": "brick:Plumbing_Fixture",
            "IFCSANITARYTERMINALTYPE": "brick:Plumbing_Fixture",
            "IFCWASTETERMINAL": "brick:Plumbing_Fixture",
            "IFCWASTETERMINALTYPE": "brick:Plumbing_Fixture",
            "IFCINTERCEPTOR": "brick:Plumbing_Equipment",
            "IFCINTERCEPTORTYPE": "brick:Plumbing_Equipment",

            # Electrical equipment and distribution.
            "IFCCABLECARRIERSEGMENT": "brick:Cable",
            "IFCCABLECARRIERSEGMENTTYPE": "brick:Cable",
            "IFCCABLECARRIERFITTING": "brick:Cable",
            "IFCCABLECARRIERFITTINGTYPE": "brick:Cable",
            "IFCCABLESEGMENT": "brick:Cable",
            "IFCCABLESEGMENTTYPE": "brick:Cable",
            "IFCELECTRICAPPLIANCE": "brick:Electrical_Equipment",
            "IFCELECTRICAPPLIANCETYPE": "brick:Electrical_Equipment",
            "IFCELECTRICDISTRIBUTIONBOARD": "brick:Electrical_Panel",
            "IFCELECTRICDISTRIBUTIONBOARDTYPE": "brick:Electrical_Panel",
            "IFCELECTRICFLOWSTORAGEDEVICE": "brick:Battery",
            "IFCELECTRICFLOWSTORAGEDEVICETYPE": "brick:Battery",
            "IFCELECTRICGENERATOR": "brick:Generator",
            "IFCELECTRICGENERATORTYPE": "brick:Generator",
            "IFCELECTRICMOTOR": "brick:Motor",
            "IFCELECTRICMOTORTYPE": "brick:Motor",
            "IFCLIGHTFIXTURE": "brick:Luminaire",
            "IFCLIGHTFIXTURETYPE": "brick:Luminaire",
            "IFCMOTORCONNECTION": "brick:Motor",
            "IFCMOTORCONNECTIONTYPE": "brick:Motor",
            "IFCOUTLET": "brick:Outlet",
            "IFCOUTLETTYPE": "brick:Outlet",
            "IFCPROTECTIVEDEVICE": "brick:Electrical_Equipment",
            "IFCPROTECTIVEDEVICETYPE": "brick:Electrical_Equipment",
            "IFCPROTECTIVEDEVICETRIPPINGUNIT": "brick:Electrical_Equipment",
            "IFCPROTECTIVEDEVICETRIPPINGUNITTYPE": "brick:Electrical_Equipment",
            "IFCSWITCHINGDEVICE": "brick:Switch",
            "IFCSWITCHINGDEVICETYPE": "brick:Switch",

            # Controls, instruments, sensors, and meters.
            "IFCACTUATOR": "brick:Actuator",
            "IFCACTUATORTYPE": "brick:Actuator",
            "IFCALARM": "brick:Alarm",
            "IFCALARMTYPE": "brick:Alarm",
            "IFCCONTROLLER": "brick:Controller",
            "IFCCONTROLLERTYPE": "brick:Controller",
            "IFCFLOWINSTRUMENT": "brick:Meter",
            "IFCFLOWINSTRUMENTTYPE": "brick:Meter",
            "IFCFLOWMETER": "brick:Meter",
            "IFCFLOWMETERTYPE": "brick:Meter",
            "IFCSENSOR": "brick:Sensor",
            "IFCSENSORTYPE": "brick:Sensor",
            "IFCUNITARYCONTROLELEMENT": "brick:Controller",
            "IFCUNITARYCONTROLELEMENTTYPE": "brick:Controller",

            # Fire/life-safety terminals.
            "IFCFIRESUPPRESSIONTERMINAL": "brick:Fire_Safety_System",
            "IFCFIRESUPPRESSIONTERMINALTYPE": "brick:Fire_Safety_System",
        }
        generic = {
            "IFCDISTRIBUTIONCONTROLELEMENT": "brick:Control_Equipment",
            "IFCDISTRIBUTIONCONTROLELEMENTTYPE": "brick:Control_Equipment",
            "IFCDISTRIBUTIONELEMENT": "brick:Equipment",
            "IFCDISTRIBUTIONELEMENTTYPE": "brick:Equipment",
            "IFCDISTRIBUTIONFLOWELEMENT": "brick:Equipment",
            "IFCDISTRIBUTIONFLOWELEMENTTYPE": "brick:Equipment",
            "IFCENERGYCONVERSIONDEVICE": "brick:Equipment",
            "IFCENERGYCONVERSIONDEVICETYPE": "brick:Equipment",
            "IFCFLOWCONTROLLER": "brick:Equipment",
            "IFCFLOWCONTROLLERTYPE": "brick:Equipment",
            "IFCFLOWFITTING": "brick:Equipment",
            "IFCFLOWFITTINGTYPE": "brick:Equipment",
            "IFCFLOWMOVINGDEVICE": "brick:Equipment",
            "IFCFLOWMOVINGDEVICETYPE": "brick:Equipment",
            "IFCFLOWSEGMENT": "brick:Equipment",
            "IFCFLOWSEGMENTTYPE": "brick:Equipment",
            "IFCFLOWSTORAGEDEVICE": "brick:Equipment",
            "IFCFLOWSTORAGEDEVICETYPE": "brick:Equipment",
            "IFCFLOWTERMINAL": "brick:Terminal_Unit",
            "IFCFLOWTERMINALTYPE": "brick:Terminal_Unit",
            "IFCFLOWTREATMENTDEVICE": "brick:Equipment",
            "IFCFLOWTREATMENTDEVICETYPE": "brick:Equipment",
        }
        keyword = {
            "AIRTERMINAL": "brick:Air_Terminal",
            "AIR_TERMINAL": "brick:Air_Terminal",
            "BOILER": "brick:Boiler",
            "CABLE": "brick:Cable",
            "CHILLER": "brick:Chiller",
            "COIL": "brick:Coil",
            "COMPRESSOR": "brick:Compressor",
            "CONDENSER": "brick:Condenser",
            "CONTROLLER": "brick:Controller",
            "COOLINGTOWER": "brick:Cooling_Tower",
            "COOLING_TOWER": "brick:Cooling_Tower",
            "DAMPER": "brick:Damper",
            "DUCT": "brick:Duct",
            "FAN": "brick:Fan",
            "FILTER": "brick:Filter",
            "HEATEXCHANGER": "brick:Heat_Exchanger",
            "HEAT_EXCHANGER": "brick:Heat_Exchanger",
            "HUMIDIFIER": "brick:Humidifier",
            "LIGHT": "brick:Luminaire",
            "LUMINAIRE": "brick:Luminaire",
            "METER": "brick:Meter",
            "PIPE": "brick:Pipe",
            "PLUMBING": "brick:Plumbing_Fixture",
            "PUMP": "brick:Pump",
            "SANITARY": "brick:Plumbing_Fixture",
            "SENSOR": "brick:Sensor",
            "TERMINALBOX": "brick:Terminal_Unit",
            "TERMINAL_BOX": "brick:Terminal_Unit",
            "VAV": "brick:VAV",
            "VALVE": "brick:Valve",
        }
        return {"direct": direct, "generic": generic, "keyword": keyword}


    @staticmethod
    def _relationship_predicate_by_ifc_class(ifcClass: str, defaultValue: Any = None) -> dict:
        """
        Returns semantic predicate metadata for an IFC relationship class.

        The returned dictionary is intended for TGraph edge dictionaries and
        RDF/KG export. ``ontology_class`` should remain ``top:Relationship``;
        the semantic meaning of the relationship is carried by
        ``ontology_predicate``. When known, ``inverse_predicate`` is included.
        """
        if ifcClass is None:
            return {"ontology_predicate": defaultValue} if defaultValue is not None else {}

        key = str(ifcClass).strip().upper()
        if key.startswith("IFC"):
            key = "IFC" + key[3:].replace("_", "")

        mapping = {
            # Spatial and decomposition relationships.
            "IFCRELCONTAINEDINSPATIALSTRUCTURE": {
                "relationship": "contained_in_spatial_structure",
                "ontology_predicate": "bot:containsElement",
                "inverse_predicate": "bot:hasElement",
            },
            "IFCRELAGGREGATES": {
                "relationship": "aggregates",
                "ontology_predicate": "top:aggregates",
                "inverse_predicate": "top:isAggregatedBy",
            },
            "IFCRELNESTS": {
                "relationship": "nests",
                "ontology_predicate": "brick:hasPart",
                "inverse_predicate": "brick:isPartOf",
            },
            "IFCRELASSIGNSTOGROUP": {
                "relationship": "assigns_to_group",
                "ontology_predicate": "brick:hasPart",
                "inverse_predicate": "brick:isPartOf",
            },

            # Type, property, material, classification, and external metadata.
            "IFCRELDEFINESBYPROPERTIES": {
                "relationship": "defines_by_properties",
                "ontology_predicate": "top:hasPropertySet",
                "inverse_predicate": "top:isPropertySetOf",
            },
            "IFCRELDEFINESBYTYPE": {
                "relationship": "defines_by_type",
                "ontology_predicate": "top:hasIFCType",
                "inverse_predicate": "top:isIFCTypeOf",
            },
            "IFCRELASSOCIATESMATERIAL": {
                "relationship": "associates_material",
                "ontology_predicate": "top:hasMaterial",
                "inverse_predicate": "top:isMaterialOf",
            },
            "IFCRELASSOCIATESCLASSIFICATION": {
                "relationship": "associates_classification",
                "ontology_predicate": "top:hasClassification",
                "inverse_predicate": "top:isClassificationOf",
            },
            "IFCRELASSOCIATESDOCUMENT": {
                "relationship": "associates_document",
                "ontology_predicate": "top:hasDocument",
                "inverse_predicate": "top:isDocumentOf",
            },
            "IFCRELASSOCIATESAPPROVAL": {
                "relationship": "associates_approval",
                "ontology_predicate": "top:hasApproval",
                "inverse_predicate": "top:isApprovalOf",
            },
            "IFCRELASSOCIATESCONSTRAINT": {
                "relationship": "associates_constraint",
                "ontology_predicate": "top:hasConstraint",
                "inverse_predicate": "top:isConstraintOf",
            },

            # Openings, fillings, and space boundaries.
            "IFCRELVOIDSELEMENT": {
                "relationship": "voids_element",
                "ontology_predicate": "top:hasOpening",
                "inverse_predicate": "top:isOpeningIn",
            },
            "IFCRELFILLSELEMENT": {
                "relationship": "fills_element",
                "ontology_predicate": "top:fillsOpening",
                "inverse_predicate": "top:isFilledBy",
            },
            "IFCRELSPACEBOUNDARY": {
                "relationship": "space_boundary",
                "ontology_predicate": "bot:adjacentElement",
                "inverse_predicate": "bot:interfaceOf",
            },
            "IFCRELSPACEBOUNDARY1STLEVEL": {
                "relationship": "space_boundary",
                "ontology_predicate": "bot:adjacentElement",
                "inverse_predicate": "bot:interfaceOf",
            },
            "IFCRELSPACEBOUNDARY2NDLEVEL": {
                "relationship": "space_boundary",
                "ontology_predicate": "bot:adjacentElement",
                "inverse_predicate": "bot:interfaceOf",
            },

            # MEP connectivity/service relationships.
            "IFCRELCONNECTSPORTS": {
                "relationship": "connects_ports",
                "ontology_predicate": "top:connectsPort",
                # A symmetric property is its own inverse.
                "inverse_predicate": "top:connectsPort",
            },
            "IFCRELCONNECTSPORTTOELEMENT": {
                "relationship": "connects_port_to_element",
                "ontology_predicate": "top:connectsPortToElement",
                "inverse_predicate": "top:hasConnectedPort",
            },
            "IFCRELCONNECTSELEMENTS": {
                "relationship": "connects_elements",
                "ontology_predicate": "top:connectsTo",
                # A symmetric property is its own inverse.
                "inverse_predicate": "top:connectsTo",
            },
            "IFCRELCONNECTSPATHELEMENTS": {
                "relationship": "connects_path_elements",
                "ontology_predicate": "brick:feeds",
                "inverse_predicate": "brick:isFedBy",
            },
            "IFCRELSERVICESBUILDINGS": {
                "relationship": "services_buildings",
                "ontology_predicate": "top:servesBuilding",
                "inverse_predicate": "top:isServedBy",
            },
        }

        if key in mapping:
            return dict(mapping[key])

        if key.startswith("IFCREL"):
            local = key[6:].lower()
            local = re.sub(r"[^a-z0-9]+", "_", local).strip("_") or "relationship"
            return {
                "relationship": local,
                "ontology_predicate": "top:connectsTo",
                "ifc_relationship": IFCFastTopology._ifc_display_class(ifcClass),
            }

        return {"ontology_predicate": defaultValue} if defaultValue is not None else {}

    @staticmethod
    def _brick_class_by_ifc_class(ifcClass, predefinedType=None, objectType=None, metadata=None, defaultValue=None):
        """
        Returns the closest Brick class for an IFC MEP entity.

        The mapping is intentionally conservative. Concrete IFC classes and IFC
        type entities use a curated direct map. Abstract IFC distribution/flow
        supertypes return generic Brick classes and are not specialised from
        incidental property-set/name text. This prevents errors such as mapping
        IfcFlowSegment or IfcSpace to brick:Duct or brick:Luminaire.
        """
        if ifcClass is None:
            return defaultValue

        def _norm(value):
            if value is None:
                return ""
            text = str(value).strip()
            if text.startswith(".") and text.endswith("."):
                text = text[1:-1]
            return "".join(ch for ch in text.upper() if ch.isalnum() or ch == "_")

        key = _norm(ifcClass)

        non_mep = {
            "IFCPROJECT", "IFCSITE", "IFCBUILDING", "IFCBUILDINGSTOREY", "IFCSPACE",
            "IFCWALL", "IFCWALLSTANDARDCASE", "IFCWALLELEMENTEDCASE", "IFCSLAB",
            "IFCSLABSTANDARDCASE", "IFCSLABELEMENTEDCASE", "IFCROOF", "IFCBEAM",
            "IFCBEAMSTANDARDCASE", "IFCCOLUMN", "IFCCOLUMNSTANDARDCASE", "IFCMEMBER",
            "IFCPLATE", "IFCDOOR", "IFCDOORSTANDARDCASE", "IFCWINDOW",
            "IFCWINDOWSTANDARDCASE", "IFCSTAIR", "IFCSTAIRFLIGHT", "IFCRAMP",
            "IFCRAMPFLIGHT", "IFCRAILING", "IFCCOVERING", "IFCFURNISHINGELEMENT",
            "IFCFURNITURE", "IFCANNOTATION", "IFCGRID", "IFCGRIDAXIS", "IFCOPENINGELEMENT",
            "IFCRELAGGREGATES", "IFCRELCONTAINEDINSPATIALSTRUCTURE", "IFCRELDEFINESBYPROPERTIES",
            "IFCRELDEFINESBYTYPE", "IFCRELSPACEBOUNDARY", "IFCPROPERTYSET", "IFCELEMENTQUANTITY",
        }
        if key in non_mep:
            return defaultValue

        maps = IFCFastTopology._ifc_to_brick_maps()
        direct = maps["direct"]
        generic = maps["generic"]

        if key in direct:
            return direct[key]
        if key in generic:
            return generic[key]
        return defaultValue

    @staticmethod
    def _brick_uri(brickClass):
        if not brickClass or ":" not in str(brickClass):
            return ""
        prefix, local = str(brickClass).split(":", 1)
        if prefix == "brick":
            return "https://brickschema.org/schema/Brick#" + local
        return ""

    @staticmethod
    def _ifc_predefined_type(entity):
        """Best-effort extraction of IFC PredefinedType for common MEP/product entities."""
        if entity is None:
            return None
        etype = str(getattr(entity, "type", "")).strip().upper()
        args = getattr(entity, "args", []) or []
        # IFC4 products commonly place PredefinedType after Tag; IFC2X3 generic
        # distribution elements usually do not, so psets/type names refine them.
        indexes = {
            "IFCAIRTERMINAL": 8,
            "IFCAIRTERMINALBOX": 8,
            "IFCBOILER": 8,
            "IFCBURNER": 8,
            "IFCCHILLER": 8,
            "IFCCOIL": 8,
            "IFCCOMPRESSOR": 8,
            "IFCCONDENSER": 8,
            "IFCCONTROLLER": 8,
            "IFCCOOLEDBEAM": 8,
            "IFCCOOLINGTOWER": 8,
            "IFCDAMPER": 8,
            "IFCDUCTFITTING": 8,
            "IFCDUCTSEGMENT": 8,
            "IFCELECTRICAPPLIANCE": 8,
            "IFCELECTRICDISTRIBUTIONBOARD": 8,
            "IFCELECTRICFLOWSTORAGEDEVICE": 8,
            "IFCELECTRICGENERATOR": 8,
            "IFCELECTRICMOTOR": 8,
            "IFCFAN": 8,
            "IFCFILTER": 8,
            "IFCFLOWINSTRUMENT": 8,
            "IFCHEATEXCHANGER": 8,
            "IFCHUMIDIFIER": 8,
            "IFCLIGHTFIXTURE": 8,
            "IFCPIPEFITTING": 8,
            "IFCPIPESEGMENT": 8,
            "IFCPUMP": 8,
            "IFCSANITARYTERMINAL": 8,
            "IFCSENSOR": 8,
            "IFCTANK": 8,
            "IFCVALVE": 8,
        }
        idx = indexes.get(etype, None)
        if idx is not None and len(args) > idx:
            value = args[idx]
            if value not in [None, "", "$", "*"]:
                return value
        return None

    @staticmethod
    def _ontology_class_by_ifc_class(ifcClass, defaultValue="top:Element"):
        """
        Returns a TopologicPy ontology class from an IFC class.

        This method first delegates to topologicpy.Ontology when available. A
        local fallback is kept here so IFC import remains robust even if the
        Ontology class is unavailable during partial installations or tests.
        """
        if ifcClass is None:
            return defaultValue

        key = str(ifcClass).strip()
        key_upper = key.upper()

        # Ontology.py is the canonical vocabulary authority in the _005 stack.
        # The local mapping below is kept only as a fallback for partial
        # installations and tests where Ontology.py is unavailable.
        try:
            from topologicpy.Ontology import Ontology
            result = Ontology.ClassByIFCClass(ifcClass, defaultValue=None)
            if result not in [None, ""]:
                return result
        except Exception:
            try:
                from Ontology import Ontology
                result = Ontology.ClassByIFCClass(ifcClass, defaultValue=None)
                if result not in [None, ""]:
                    return result
            except Exception:
                pass

        mapping = {
            "IFCPROJECT": "top:Project",
            "IFCSITE": "top:Site",
            "IFCBUILDING": "top:Building",
            "IFCBUILDINGSTOREY": "top:Storey",
            "IFCSPACE": "top:Space",
            "IFCZONE": "top:Zone",
            "IFCSYSTEM": "top:System",

            "IFCWALL": "top:Wall",
            "IFCWALLSTANDARDCASE": "top:Wall",
            "IFCWALLELEMENTEDCASE": "top:Wall",
            "IFCCURTAINWALL": "top:Wall",
            "IFCDOOR": "top:Door",
            "IFCDOORSTANDARDCASE": "top:Door",
            "IFCWINDOW": "top:Window",
            "IFCWINDOWSTANDARDCASE": "top:Window",
            "IFCSLAB": "top:Slab",
            "IFCSLABSTANDARDCASE": "top:Slab",
            "IFCSLABELEMENTEDCASE": "top:Slab",
            "IFCROOF": "top:Roof",
            "IFCCOLUMN": "top:Column",
            "IFCCOLUMNSTANDARDCASE": "top:Column",
            "IFCBEAM": "top:Beam",
            "IFCBEAMSTANDARDCASE": "top:Beam",
            "IFCMEMBER": "top:Member",
            "IFCSTAIR": "top:Stair",
            "IFCSTAIRFLIGHT": "top:Stair",
            "IFCRAILING": "top:Railing",
            "IFCOPENINGELEMENT": "top:Opening",
            "IFCDISTRIBUTIONPORT": "top:Port",
            "IFCVIRTUALELEMENT": "top:Element",
            "IFCFURNISHINGELEMENT": "top:Furniture",
            "IFCFURNITURE": "top:Furniture",
            "IFCFLOWTERMINAL": "top:Equipment",
            "IFCFLOWSEGMENT": "top:Equipment",
            "IFCFLOWFITTING": "top:Equipment",
            "IFCFLOWCONTROLLER": "top:Equipment",
            "IFCFLOWMOVINGDEVICE": "top:Equipment",
            "IFCFLOWSTORAGEDEVICE": "top:Equipment",
            "IFCFLOWTREATMENTDEVICE": "top:Equipment",
            "IFCDISTRIBUTIONFLOWELEMENT": "top:Equipment",
            "IFCDISTRIBUTIONELEMENT": "top:Equipment",
            "IFCENERGYCONVERSIONDEVICE": "top:Equipment",
            "IFCDUCTSEGMENT": "top:Equipment",
            "IFCDUCTFITTING": "top:Equipment",
            "IFCPIPESEGMENT": "top:Equipment",
            "IFCPIPEFITTING": "top:Equipment",
            "IFCPUMP": "top:Equipment",
            "IFCFAN": "top:Equipment",
            "IFCVALVE": "top:Equipment",
            "IFCDAMPER": "top:Equipment",
            "IFCBOILER": "top:Equipment",
            "IFCCHILLER": "top:Equipment",
            "IFCSENSOR": "top:Equipment",
            "IFCLIGHTFIXTURE": "top:Equipment",
            "IFCDISTRIBUTIONCONTROLELEMENT": "top:Equipment",
            "IFCCONTROLLERTYPE": "top:Equipment",
            "IFCBOILERTYPE": "top:Equipment",
            "IFCHEATEXCHANGERTYPE": "top:Equipment",
            "IFCPROTECTIVEDEVICETYPE": "top:Equipment",
            "IFCVALVETYPE": "top:Equipment",
            "IFCDUCTFITTINGTYPE": "top:Equipment",
            "IFCPIPEFITTINGTYPE": "top:Equipment",
            "IFCFANTYPE": "top:Equipment",
            "IFCPUMPTYPE": "top:Equipment",
            "IFCCABLESEGMENTTYPE": "top:Equipment",
            "IFCDUCTSEGMENTTYPE": "top:Equipment",
            "IFCPIPESEGMENTTYPE": "top:Equipment",
            "IFCELECTRICAPPLIANCETYPE": "top:Equipment",
            "IFCLIGHTFIXTURETYPE": "top:Equipment",
            "IFCOUTLETTYPE": "top:Equipment",
            "IFCSANITARYTERMINALTYPE": "top:Equipment",
            "IFCBUILDINGELEMENTPROXY": "top:Element",
            "IFCSPACETYPE": "top:Space",

            "IFCDOORLININGPROPERTIES": "top:PropertySet",
            "IFCDOORPANELPROPERTIES": "top:PropertySet",
            "IFCWINDOWLININGPROPERTIES": "top:PropertySet",
            "IFCWINDOWPANELPROPERTIES": "top:PropertySet",
            "IFCMATERIAL": "top:Material",
            "IFCMATERIALLIST": "top:MaterialSet",
            "IFCMATERIALLAYERSET": "top:MaterialSet",
            "IFCMATERIALCONSTITUENTSET": "top:MaterialSet",
            "IFCCLASSIFICATIONREFERENCE": "top:ClassificationReference",
            "IFCAPPROVAL": "top:Approval",
            "IFCCONSTRAINT": "top:Constraint",
            "IFCDOCUMENTREFERENCE": "top:DocumentReference",

            "IFCELEMENTQUANTITY": "top:Quantity",
            "IFCPROPERTYSET": "top:PropertySet",
            "IFCRELCONTAINEDINSPATIALSTRUCTURE": "top:Relationship",
            "IFCRELAGGREGATES": "top:Relationship",
            "IFCRELDEFINESBYPROPERTIES": "top:Relationship",
            "IFCRELDEFINESBYTYPE": "top:Relationship",
            "IFCRELASSIGNSTOGROUP": "top:Relationship",
            "IFCRELASSOCIATESCLASSIFICATION": "top:Relationship",
            "IFCRELASSOCIATESMATERIAL": "top:Relationship",
            "IFCRELCONNECTSPORTS": "top:Relationship",
            "IFCRELFILLSELEMENT": "top:Relationship",
            "IFCRELSERVICESBUILDINGS": "top:Relationship",
            "IFCRELNESTS": "top:Relationship",
            "IFCRELVOIDSELEMENT": "top:Relationship",

            "IFCRELSPACEBOUNDARY": "top:Interface",
            "IFCRELSPACEBOUNDARY1STLEVEL": "top:Interface",
            "IFCRELSPACEBOUNDARY2NDLEVEL": "top:Interface",
        }

        if key_upper in mapping:
            return mapping[key_upper]

        if key_upper.startswith("IFCREL"):
            return "top:Relationship"
        if key_upper.endswith("PROPERTIES") or key_upper.endswith("PROPERTYSET"):
            return "top:PropertySet"
        if key_upper.startswith("IFCMATERIAL"):
            return "top:MaterialSet"

        return defaultValue

    @staticmethod
    def _ontology_category_by_class(ontologyClass, defaultValue="element"):
        """
        Returns a broad TopologicPy ontology category for an ontology class.
        """
        if ontologyClass is None:
            return defaultValue

        try:
            from topologicpy.Ontology import Ontology
            result = Ontology.CategoryByClass(ontologyClass, defaultValue=None)
            if result not in [None, ""]:
                return result
        except Exception:
            pass

        cls = str(ontologyClass).strip()

        if cls in ["top:Project"]:
            return "project"
        if cls in ["top:Site"]:
            return "site"
        if cls in ["top:Building"]:
            return "building"
        if cls in ["top:Storey"]:
            return "storey"
        if cls in ["top:Zone", "top:Space", "top:Room", "top:ThermalZone"]:
            return "space"
        if cls in ["top:Interface"]:
            return "interface"
        if cls in ["top:Equipment"] or str(cls).startswith("brick:"):
            return "equipment"
        if cls in ["top:Graph", "top:SpatialGraph", "top:AdjacencyGraph", "top:VisibilityGraph", "top:CirculationGraph", "top:ConnectivityGraph", "top:KnowledgeGraph"]:
            return "graph"
        if cls in ["top:Vertex", "top:Edge", "top:Wire", "top:Face", "top:Shell", "top:Cell", "top:CellComplex", "top:Cluster", "top:Aperture"]:
            return "topology"
        return defaultValue

    @staticmethod
    def _bot_class_by_ontology_class(ontologyClass):
        """
        Returns an aligned BOT class when available.
        """
        if ontologyClass is None:
            return None

        try:
            from topologicpy.Ontology import Ontology
            result = Ontology.BOTClassByClass(ontologyClass, defaultValue=None)
            if result not in [None, ""]:
                return result
        except Exception:
            pass

        mapping = {
            "top:Site": "bot:Site",
            "top:Building": "bot:Building",
            "top:Storey": "bot:Storey",
            "top:Zone": "bot:Zone",
            "top:Space": "bot:Space",
            "top:Room": "bot:Space",
            "top:Element": "bot:Element",
            "top:Equipment": "bot:Element",
            "top:Wall": "bot:Element",
            "top:Door": "bot:Element",
            "top:Window": "bot:Element",
            "top:Slab": "bot:Element",
            "top:Roof": "bot:Element",
            "top:Column": "bot:Element",
            "top:Beam": "bot:Element",
            "top:Interface": "bot:Interface",
        }
        return mapping.get(str(ontologyClass).strip(), None)

    @staticmethod
    def _annotate_topology_with_ontology(topology,
                                         entity=None,
                                         ifcClass=None,
                                         ifcGUID=None,
                                         ifcName=None,
                                         source=None,
                                         generatedBy=None,
                                         silent=True):
        """
        Applies Ontology.py annotations to a topology when Ontology.py is
        available. The method is deliberately fault-tolerant because IFC imports
        should not fail merely because semantic annotation is unavailable.
        """
        if topology is None:
            return None

        try:
            from topologicpy.Ontology import Ontology

            if entity is not None:
                ifcClass = ifcClass or IFCFastTopology._ifc_display_class(getattr(entity, "type", None))
                ifcGUID = ifcGUID or IFCFastTopology._root_attr(entity, 0)
                ifcName = ifcName or IFCFastTopology._root_attr(entity, 2)

            topology = Ontology.AnnotateIFC(
                topology,
                ifcClass=ifcClass,
                ifcGUID=ifcGUID,
                ifcName=ifcName,
                source=source,
                silent=silent,
            )

            if generatedBy is not None:
                topology = Ontology.Annotate(
                    topology,
                    generatedBy=generatedBy,
                    silent=silent,
                )
        except Exception:
            pass

        return topology


    @staticmethod
    def _clean_topology(topology, epsilon, angTolerance, tolerance, silent):
        from topologicpy.Topology import Topology
        try:
            t_id = Topology.Type(topology)
            clean_faces = t_id > 8 or (t_id == 128 and len(Topology.Faces(topology)) >= 2)
            clean_edges = t_id > 2 or (t_id == 128 and len(Topology.Wires(topology)) > 0)
            if clean_faces:
                temp = Topology.RemoveCoplanarFaces(topology, epsilon=epsilon, tolerance=tolerance, silent=silent)
                if Topology.IsInstance(temp, "Topology"):
                    topology = temp
            if clean_edges:
                temp = Topology.RemoveCollinearEdges(topology, angTolerance=angTolerance, tolerance=tolerance, silent=silent)
                if Topology.IsInstance(temp, "Topology"):
                    topology = temp
        except Exception:
            pass
        return topology

    @staticmethod
    def _normalise_type_set(types: Optional[list]) -> set:
        if not types:
            return set()
        return {str(t).strip().upper() for t in types if t is not None and str(t).strip()}

    @staticmethod
    def _is_product_like(e: IFCFastEntity) -> bool:
        if e.type in IFCFastTopology._PRODUCT_TYPES:
            return True
        # Fallback heuristic for IfcProduct descendants: ObjectPlacement and Representation slots.
        return e.type.startswith("IFC") and not e.type.startswith("IFCREL") and len(e.args) >= 7 and IFCFastTopology._is_ref(e.args[5])

    @staticmethod
    def _root_attr(entity: IFCFastEntity, index: int) -> Any:
        if entity is None or index >= len(entity.args):
            return None
        v = entity.args[index]
        if isinstance(v, str):
            return v
        return None if v in (None, "*") else v

    @staticmethod
    def _dictionary_key(value) -> str:
        """
        Returns a safe, flat dictionary key component.
        """
        if value in [None, "", "*"]:
            return ""
        value = str(value).strip()
        value = re.sub(r"[^0-9A-Za-z_]+", "_", value)
        value = re.sub(r"_+", "_", value).strip("_")
        return value

    @staticmethod
    def _dictionary_value(value, entities: Dict[int, IFCFastEntity] = None):
        """
        Converts parsed IFC STEP values to TopologicPy Dictionary-friendly values.

        The STEP parser represents references as ("REF", id) and typed IFC values
        as ("CALL", type, args). For dictionary storage we keep scalar values as
        scalars, convert references to "#id", unwrap one-argument typed values,
        and stringify complex nested values.
        """
        if value in [None, "*", "$"]:
            return ""

        if isinstance(value, (str, int, float, bool)):
            return value

        if IFCFastTopology._is_ref(value):
            return f"#{value[1]}"

        if isinstance(value, tuple):
            if len(value) == 3 and value[0] == "CALL":
                call_name = str(value[1])
                args = value[2] or []
                if len(args) == 1:
                    return IFCFastTopology._dictionary_value(args[0], entities=entities)
                clean_args = [IFCFastTopology._dictionary_value(v, entities=entities) for v in args]
                return f"{call_name}({', '.join(str(v) for v in clean_args)})"
            return str(value)

        if isinstance(value, (list, set)):
            clean_values = [IFCFastTopology._dictionary_value(v, entities=entities) for v in value]
            if all(isinstance(v, (str, int, float, bool)) for v in clean_values):
                return ", ".join(str(v) for v in clean_values if str(v) != "")
            return str(clean_values)

        try:
            return str(value)
        except Exception:
            return ""

    @staticmethod
    def _entity_metadata_cache(entities: Dict[int, IFCFastEntity], dictionaryMode: str = "basic") -> dict:
        """
        Builds a flat metadata cache for IFC entities.

        The cache is intentionally built once per import. It captures relationship-
        based semantic data that cannot be discovered from an entity alone:
        property sets, type property sets, quantities, type quantities, materials,
        classifications, and type assignments.
        """
        mode = (dictionaryMode or "none").strip().lower()
        if mode not in ("all", "full"):
            return {}

        if entities is None or not isinstance(entities, dict):
            return {}

        def _normalise_type(value):
            if value is None:
                return ""
            return str(value).strip().upper()

        def _refs(value):
            try:
                return IFCFastTopology._refs_in_value(value)
            except Exception:
                return []

        def _entity_from_ref(ref):
            try:
                return IFCFastTopology._entity_from_ref(ref, entities)
            except Exception:
                return None

        def _root_attr(entity, index):
            try:
                return IFCFastTopology._root_attr(entity, index)
            except Exception:
                return None

        def _name(entity, fallback):
            value = _root_attr(entity, 2)
            if value in [None, "", "*"]:
                return fallback
            return str(value)

        def _clean_key(*parts):
            clean = [IFCFastTopology._dictionary_key(p) for p in parts]
            clean = [p for p in clean if p]
            return "_".join(clean)

        def _clean_value(value):
            return IFCFastTopology._dictionary_value(value, entities=entities)

        def _property_name(prop):
            if prop is None:
                return ""
            try:
                return str(prop.args[0]) if len(prop.args) > 0 and prop.args[0] not in [None, "", "*"] else ""
            except Exception:
                return ""

        def _property_value(prop):
            if prop is None:
                return ""
            ptype = _normalise_type(prop.type)
            args = prop.args or []

            if ptype == "IFCPROPERTYSINGLEVALUE":
                return _clean_value(args[2] if len(args) > 2 else "")
            if ptype == "IFCPROPERTYENUMERATEDVALUE":
                return _clean_value(args[2] if len(args) > 2 else "")
            if ptype == "IFCPROPERTYLISTVALUE":
                return _clean_value(args[2] if len(args) > 2 else "")
            if ptype == "IFCPROPERTYBOUNDEDVALUE":
                upper = _clean_value(args[2] if len(args) > 2 else "")
                lower = _clean_value(args[3] if len(args) > 3 else "")
                setpoint = _clean_value(args[5] if len(args) > 5 else "")
                return f"LowerBoundValue={lower}; UpperBoundValue={upper}; SetPointValue={setpoint}"
            if ptype == "IFCPROPERTYTABLEVALUE":
                defining = _clean_value(args[2] if len(args) > 2 else "")
                defined = _clean_value(args[3] if len(args) > 3 else "")
                return f"DefiningValues={defining}; DefinedValues={defined}"
            if ptype == "IFCCOMPLEXPROPERTY":
                values = []
                for child_ref in _refs(args[3] if len(args) > 3 else None):
                    child = _entity_from_ref(child_ref)
                    child_name = _property_name(child)
                    if child_name:
                        values.append(f"{child_name}={_property_value(child)}")
                return "; ".join(values)
            return _clean_value(args)

        def _quantity_name(q):
            if q is None:
                return ""
            try:
                return str(q.args[0]) if len(q.args) > 0 and q.args[0] not in [None, "", "*"] else ""
            except Exception:
                return ""

        def _quantity_value(q):
            if q is None:
                return ""
            qtype = _normalise_type(q.type)
            args = q.args or []
            value_slots = {
                "IFCQUANTITYLENGTH": 3,
                "IFCQUANTITYAREA": 3,
                "IFCQUANTITYVOLUME": 3,
                "IFCQUANTITYCOUNT": 3,
                "IFCQUANTITYWEIGHT": 3,
                "IFCQUANTITYTIME": 3,
            }
            slot = value_slots.get(qtype, 3)
            return _clean_value(args[slot] if len(args) > slot else "")

        def _material_name(material):
            if material is None:
                return None
            mtype = _normalise_type(material.type)
            args = material.args or []
            if mtype == "IFCMATERIAL":
                return _clean_value(args[0] if len(args) > 0 else "")
            if mtype in ("IFCMATERIALLIST", "IFCMATERIALLAYERSET", "IFCMATERIALPROFILESET", "IFCMATERIALCONSTITUENTSET"):
                names = []
                for ref in _refs(args[0] if len(args) > 0 else None):
                    child = _entity_from_ref(ref)
                    child_name = _material_name(child)
                    if child_name:
                        names.append(str(child_name))
                return ", ".join(names) if names else _clean_value(args)
            if mtype in ("IFCMATERIALLAYER", "IFCMATERIALPROFILE", "IFCMATERIALCONSTITUENT"):
                for arg in args:
                    for ref in _refs(arg):
                        child = _entity_from_ref(ref)
                        if child is not None and _normalise_type(child.type).startswith("IFCMATERIAL"):
                            child_name = _material_name(child)
                            if child_name:
                                return child_name
                return _clean_value(args)
            return _clean_value(args)

        def _classification_label(classification):
            if classification is None:
                return None
            args = classification.args or []
            ctype = _normalise_type(classification.type)
            # IfcClassificationReference commonly has Location/Identification/Name.
            candidates = []
            for i in range(min(len(args), 4)):
                v = _clean_value(args[i])
                if v not in [None, ""]:
                    candidates.append(str(v))
            if not candidates:
                return ctype
            return " | ".join(candidates)

        property_sets = {}
        quantity_sets = {}

        for entity in entities.values():
            etype = _normalise_type(entity.type)
            args = entity.args or []

            if etype == "IFCPROPERTYSET":
                pset_name = _name(entity, f"IfcPropertySet_{entity.id}")
                values = {}
                for prop_ref in _refs(args[4] if len(args) > 4 else None):
                    prop = _entity_from_ref(prop_ref)
                    pname = _property_name(prop)
                    if pname:
                        values[pname] = _property_value(prop)
                property_sets[entity.id] = {"name": pset_name, "values": values}

            elif etype == "IFCELEMENTQUANTITY":
                qset_name = _name(entity, f"IfcElementQuantity_{entity.id}")
                values = {}
                for q_ref in _refs(args[5] if len(args) > 5 else None):
                    q = _entity_from_ref(q_ref)
                    qname = _quantity_name(q)
                    if qname:
                        values[qname] = _quantity_value(q)
                quantity_sets[entity.id] = {"name": qset_name, "values": values}

        cache = {}

        def _ensure(entity):
            if entity is None:
                return None
            eid = getattr(entity, "id", None)
            if eid is None:
                return None
            if eid not in cache:
                cache[eid] = {}
            return cache[eid]

        def _add_group(record, prefix, group_name, values):
            if record is None or not isinstance(values, dict):
                return
            for key, value in values.items():
                flat_key = _clean_key(prefix, group_name, key)
                if flat_key:
                    record[flat_key] = value

        # Instance property and quantity assignments.
        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELDEFINESBYPROPERTIES" or len(rel.args) <= 5:
                continue
            related_refs = _refs(rel.args[4])
            definition_refs = _refs(rel.args[5])
            for definition_ref in definition_refs:
                definition = _entity_from_ref(definition_ref)
                if definition is None:
                    continue
                pset = property_sets.get(definition.id)
                qset = quantity_sets.get(definition.id)
                for related_ref in related_refs:
                    related = _entity_from_ref(related_ref)
                    record = _ensure(related)
                    if pset is not None:
                        _add_group(record, "IFC_pset", pset["name"], pset["values"])
                    if qset is not None:
                        _add_group(record, "IFC_qto", qset["name"], qset["values"])

        # Type property and quantity assignments.
        type_payload = {}

        def _type_payload(type_entity):
            if type_entity is None:
                return None
            if type_entity.id in type_payload:
                return type_payload[type_entity.id]
            payload = {
                "ifc_id": type_entity.id,
                "ifc_key": f"#{type_entity.id}",
                "ifc_type": str(type_entity.type).lower(),
                "global_id": _root_attr(type_entity, 0),
                "name": _root_attr(type_entity, 2),
                "properties": {},
                "quantities": {},
            }
            for slot in (5, 6):
                if len(type_entity.args) <= slot:
                    continue
                for definition_ref in _refs(type_entity.args[slot]):
                    definition = _entity_from_ref(definition_ref)
                    if definition is None:
                        continue
                    pset = property_sets.get(definition.id)
                    qset = quantity_sets.get(definition.id)
                    if pset is not None:
                        payload["properties"][pset["name"]] = dict(pset["values"])
                    if qset is not None:
                        payload["quantities"][qset["name"]] = dict(qset["values"])
            type_payload[type_entity.id] = payload
            return payload

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELDEFINESBYTYPE" or len(rel.args) <= 5:
                continue
            for type_ref in _refs(rel.args[5]):
                type_entity = _entity_from_ref(type_ref)
                payload = _type_payload(type_entity)
                if payload is None:
                    continue
                for related_ref in _refs(rel.args[4]):
                    related = _entity_from_ref(related_ref)
                    record = _ensure(related)
                    if record is None:
                        continue
                    record["IFC_type_object_id"] = payload["ifc_id"]
                    record["IFC_type_object_key"] = payload["ifc_key"]
                    record["IFC_type_object_type"] = payload["ifc_type"]
                    record["IFC_type_object_global_id"] = _clean_value(payload["global_id"])
                    record["IFC_type_object_name"] = _clean_value(payload["name"])
                    for group_name, values in payload["properties"].items():
                        _add_group(record, "IFC_type_pset", group_name, values)
                    for group_name, values in payload["quantities"].items():
                        _add_group(record, "IFC_type_qto", group_name, values)

        # Materials.
        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELASSOCIATESMATERIAL" or len(rel.args) <= 5:
                continue
            names = []
            for material_ref in _refs(rel.args[5]):
                material = _entity_from_ref(material_ref)
                name = _material_name(material)
                if name:
                    names.append(str(name))
            if not names:
                continue
            material_value = ", ".join(dict.fromkeys(names))
            for related_ref in _refs(rel.args[4]):
                related = _entity_from_ref(related_ref)
                record = _ensure(related)
                if record is not None:
                    record["IFC_materials"] = material_value

        # Classifications.
        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELASSOCIATESCLASSIFICATION" or len(rel.args) <= 5:
                continue
            labels = []
            for classification_ref in _refs(rel.args[5]):
                classification = _entity_from_ref(classification_ref)
                label = _classification_label(classification)
                if label:
                    labels.append(str(label))
            if not labels:
                continue
            classification_value = ", ".join(dict.fromkeys(labels))
            for related_ref in _refs(rel.args[4]):
                related = _entity_from_ref(related_ref)
                record = _ensure(related)
                if record is not None:
                    record["IFC_classifications"] = classification_value

        return cache

    @staticmethod
    def _entity_dictionary(entity: IFCFastEntity,
                           dictionaryMode: str = "basic",
                           metadataCache: dict = None,
                           ontology: bool = False,
                           source: str = None,
                           generatedBy: str = None):
        """
        Returns a TopologicPy Dictionary for an IFCFastEntity.

        In "basic" mode this preserves the previous compact behaviour. In
        "all" or "full" mode it stores all positional IFC arguments as
        individually retrievable keys, adds common semantic aliases, and merges
        relationship-derived metadata from metadataCache when supplied.
        """
        mode = (dictionaryMode or "none").strip().lower()
        if mode in ("none", "off", "false", "no") and not ontology:
            return None
        try:
            from topologicpy.Dictionary import Dictionary
        except Exception:
            return None
        if entity is None:
            return None

        def _value(value):
            return IFCFastTopology._dictionary_value(value)

        def _add(keys, values, key, value):
            if key is None or key == "":
                return
            if key in keys:
                return
            keys.append(key)
            values.append(_value(value))

        def _add_arg_alias(keys, values, key, index):
            try:
                value = entity.args[index] if index < len(entity.args) else ""
            except Exception:
                value = ""
            _add(keys, values, key, value)

        ifc_type = str(getattr(entity, "type", "")).strip().upper()
        ifc_type_lower = ifc_type.lower()
        ifc_class = IFCFastTopology._ifc_display_class(ifc_type)
        ontology_class = IFCFastTopology._ontology_class_by_ifc_class(ifc_class, defaultValue="top:Element") if ontology else None
        ontology_category = IFCFastTopology._ontology_category_by_class(ontology_class, defaultValue="element") if ontology else ifc_type_lower
        bot_class = IFCFastTopology._bot_class_by_ontology_class(ontology_class) if ontology else None
        ontology_uri = "http://w3id.org/topologicpy#" + str(ontology_class).split(":", 1)[1] if ontology_class and ":" in str(ontology_class) else ""
        predefined_type = IFCFastTopology._ifc_predefined_type(entity)
        object_type = None
        try:
            object_type = entity.args[4] if len(entity.args) > 4 else None
        except Exception:
            object_type = None
        metadata = {}
        if metadataCache is not None:
            try:
                metadata = metadataCache.get(entity.id, {}) or {}
            except Exception:
                metadata = {}
        brick_class = IFCFastTopology._brick_class_by_ifc_class(ifc_class, predefinedType=predefined_type, objectType=object_type, metadata=metadata, defaultValue=None) if ontology else None
        brick_uri = IFCFastTopology._brick_uri(brick_class) if brick_class else ""
        # Keep ontology_class in the TopologicPy namespace. External schema
        # alignments such as Brick are stored separately as brick_class/brick_uri
        # and can be emitted as additional rdf:type triples downstream.
        if brick_class:
            ontology_category = "equipment"

        keys = []
        values = []

        step_id = getattr(entity, "id", "")
        step_key = f"#{step_id}" if step_id not in [None, ""] else ""
        gid = IFCFastTopology._root_attr(entity, 0)
        name = IFCFastTopology._root_attr(entity, 2)

        # Preserve legacy IFC_* keys for backward compatibility, but also
        # write canonical lower-case keys that Ontology_005 maps to declared
        # top:ifc* datatype properties.
        _add(keys, values, "IFC_id", step_id)
        _add(keys, values, "IFC_key", step_key)
        _add(keys, values, "IFC_type", ifc_class or ifc_type_lower)
        _add(keys, values, "IFC_type_upper", ifc_type)
        _add(keys, values, "IFC_global_id", gid)
        _add(keys, values, "IFC_name", name)
        _add(keys, values, "ifc_step_id", step_id)
        _add(keys, values, "ifc_step_key", step_key)
        _add(keys, values, "ifc_type", ifc_class or ifc_type_lower)

        
        label = name if name not in [None, "", "*"] else gid
        if label in [None, "", "*"]:
            label = f"{ifc_type_lower}_{getattr(entity, 'id', '')}"
        _add(keys, values, "label", label)
        _add(keys, values, "type", ifc_type_lower)
        _add(keys, values, "category", ontology_category)

        if ontology:
            _add(keys, values, "ontology_class", ontology_class)
            _add(keys, values, "ontology_uri", ontology_uri)
            _add(keys, values, "topologic_class", IFCFastTopology._ontology_class_by_ifc_class(ifc_class, defaultValue="top:Element"))
            _add(keys, values, "brick_class", brick_class)
            _add(keys, values, "brick_uri", brick_uri)
            _add(keys, values, "bot_class", bot_class)
            _add(keys, values, "ifc_class", ifc_class)
            _add(keys, values, "ifc_predefined_type", predefined_type)
            _add(keys, values, "ifc_guid", gid)
            _add(keys, values, "ifc_name", name)
            _add(keys, values, "source", source)
            _add(keys, values, "derived_from", f"#{getattr(entity, 'id', '')}")
            _add(keys, values, "generated_by", generatedBy)

        if mode not in ("all", "full"):
            try:
                return Dictionary.ByKeysValues(keys, values)
            except Exception:
                return None

        # Store all IFC positional arguments as separate retrievable keys.
        try:
            for i, arg in enumerate(entity.args):
                _add(keys, values, f"IFC_arg_{i}", arg)
        except Exception:
            pass

        # Common IfcRoot / IfcObject / IfcProduct aliases.
        _add_arg_alias(keys, values, "IFC_owner_history", 1)
        _add_arg_alias(keys, values, "IFC_description", 3)
        _add_arg_alias(keys, values, "IFC_object_type", 4)
        _add_arg_alias(keys, values, "IFC_object_placement", 5)
        _add_arg_alias(keys, values, "IFC_representation", 6)
        _add_arg_alias(keys, values, "IFC_tag", 7)

        # Product aliases.
        if ifc_type in IFCFastTopology._PRODUCT_TYPES or IFCFastTopology._is_product_like(entity):
            _add_arg_alias(keys, values, "IFC_product_object_placement", 5)
            _add_arg_alias(keys, values, "IFC_product_representation", 6)

        # Common element aliases.
        if any(token in ifc_type for token in ["WALL", "DOOR", "WINDOW", "SLAB", "COLUMN", "BEAM", "MEMBER", "OPENING", "BUILDINGELEMENT"]):
            _add_arg_alias(keys, values, "IFC_element_tag", 7)

        if ifc_type == "IFCSPACE":
            _add_arg_alias(keys, values, "IFC_long_name", 7)
            _add_arg_alias(keys, values, "IFC_composition_type", 8)
            _add_arg_alias(keys, values, "IFC_interior_or_exterior_space", 9)
            _add_arg_alias(keys, values, "IFC_elevation_with_flooring", 10)

        if ifc_type == "IFCOPENINGELEMENT":
            _add_arg_alias(keys, values, "IFC_opening_tag", 7)
            _add_arg_alias(keys, values, "IFC_opening_predefined_type", 8)

        if ifc_type in ("IFCDOOR", "IFCDOORSTANDARDCASE"):
            _add_arg_alias(keys, values, "IFC_door_tag", 7)
            _add_arg_alias(keys, values, "IFC_overall_height", 8)
            _add_arg_alias(keys, values, "IFC_overall_width", 9)
            _add_arg_alias(keys, values, "IFC_door_predefined_type", 10)
            _add_arg_alias(keys, values, "IFC_door_operation_type", 11)
            _add_arg_alias(keys, values, "IFC_user_defined_operation_type", 12)

        if ifc_type in ("IFCWINDOW", "IFCWINDOWSTANDARDCASE"):
            _add_arg_alias(keys, values, "IFC_window_tag", 7)
            _add_arg_alias(keys, values, "IFC_overall_height", 8)
            _add_arg_alias(keys, values, "IFC_overall_width", 9)
            _add_arg_alias(keys, values, "IFC_window_predefined_type", 10)
            _add_arg_alias(keys, values, "IFC_partitioning_type", 11)
            _add_arg_alias(keys, values, "IFC_user_defined_partitioning_type", 12)

        if ifc_type in ("IFCWALL", "IFCWALLSTANDARDCASE", "IFCWALLELEMENTEDCASE"):
            _add_arg_alias(keys, values, "IFC_wall_tag", 7)
            _add_arg_alias(keys, values, "IFC_wall_predefined_type", 8)

        if ifc_type == "IFCSLAB":
            _add_arg_alias(keys, values, "IFC_slab_tag", 7)
            _add_arg_alias(keys, values, "IFC_slab_predefined_type", 8)

        if ifc_type in ("IFCRELSPACEBOUNDARY", "IFCRELSPACEBOUNDARY1STLEVEL", "IFCRELSPACEBOUNDARY2NDLEVEL"):
            _add_arg_alias(keys, values, "IFC_relating_space", 4)
            _add_arg_alias(keys, values, "IFC_related_building_element", 5)
            _add_arg_alias(keys, values, "IFC_connection_geometry", 6)
            _add_arg_alias(keys, values, "IFC_physical_or_virtual_boundary", 7)
            _add_arg_alias(keys, values, "IFC_internal_or_external_boundary", 8)
            _add_arg_alias(keys, values, "IFC_parent_boundary", 9)
            _add_arg_alias(keys, values, "IFC_corresponding_boundary", 10)

        if ifc_type == "IFCRELFILLSELEMENT":
            _add_arg_alias(keys, values, "IFC_relating_opening_element", 4)
            _add_arg_alias(keys, values, "IFC_related_building_element", 5)

        if ifc_type == "IFCRELVOIDSELEMENT":
            _add_arg_alias(keys, values, "IFC_relating_building_element", 4)
            _add_arg_alias(keys, values, "IFC_related_opening_element", 5)

        if ifc_type == "IFCRELCONTAINEDINSPATIALSTRUCTURE":
            _add_arg_alias(keys, values, "IFC_related_elements", 4)
            _add_arg_alias(keys, values, "IFC_relating_structure", 5)

        if ifc_type == "IFCRELAGGREGATES":
            _add_arg_alias(keys, values, "IFC_relating_object", 4)
            _add_arg_alias(keys, values, "IFC_related_objects", 5)

        if ifc_type == "IFCRELDEFINESBYPROPERTIES":
            _add_arg_alias(keys, values, "IFC_related_objects", 4)
            _add_arg_alias(keys, values, "IFC_relating_property_definition", 5)

        if ifc_type == "IFCRELDEFINESBYTYPE":
            _add_arg_alias(keys, values, "IFC_related_objects", 4)
            _add_arg_alias(keys, values, "IFC_relating_type", 5)

        if ifc_type == "IFCPRODUCTDEFINITIONSHAPE":
            _add_arg_alias(keys, values, "IFC_shape_name", 0)
            _add_arg_alias(keys, values, "IFC_shape_description", 1)
            _add_arg_alias(keys, values, "IFC_representations", 2)

        if ifc_type == "IFCSHAPEREPRESENTATION":
            _add_arg_alias(keys, values, "IFC_context_of_items", 0)
            _add_arg_alias(keys, values, "IFC_representation_identifier", 1)
            _add_arg_alias(keys, values, "IFC_representation_type", 2)
            _add_arg_alias(keys, values, "IFC_items", 3)

        # Merge relationship-derived psets, type psets, qtos, materials, classifications.
        if metadataCache is not None:
            try:
                extra = metadataCache.get(entity.id, {})
            except Exception:
                extra = {}
            if isinstance(extra, dict):
                for key, value in extra.items():
                    _add(keys, values, key, value)

        # Keep the compact raw argument string for debugging only. Retrieval should use IFC_arg_N or aliases.
        try:
            _add(keys, values, "IFC_raw_args", str(entity.args))
        except Exception:
            pass

        try:
            return Dictionary.ByKeysValues(keys, values)
        except Exception:
            d = None
            for k, v in zip(keys, values):
                try:
                    if d is None:
                        d = Dictionary.ByKeyValue(k, v)
                    else:
                        d = Dictionary.SetValueAtKey(d, k, v)
                except Exception:
                    pass
            return d

    @staticmethod
    def _is_ref(v: Any) -> bool:
        return isinstance(v, tuple) and len(v) == 2 and v[0] == "REF"

    @staticmethod
    def _entity_from_ref(v: Any, entities: Dict[int, IFCFastEntity]) -> Optional[IFCFastEntity]:
        return entities.get(v[1]) if IFCFastTopology._is_ref(v) else None

    @staticmethod
    def _refs_in_value(v: Any) -> list:
        if IFCFastTopology._is_ref(v):
            return [v]
        out = []
        if isinstance(v, list):
            for item in v:
                out.extend(IFCFastTopology._refs_in_value(item))
        return out

    @staticmethod
    def _cartesian_point(v: Any, entities: Dict[int, IFCFastEntity]) -> Optional[list]:
        e = IFCFastTopology._entity_from_ref(v, entities)
        if e is None or e.type != "IFCCARTESIANPOINT" or not e.args:
            return None
        coords = e.args[0]
        return IFCFastTopology._normalise_point(coords) if isinstance(coords, list) else None

    @staticmethod
    def _direction(v: Any, entities: Dict[int, IFCFastEntity], default: Optional[list] = None) -> list:
        e = IFCFastTopology._entity_from_ref(v, entities)
        if e is not None and e.type == "IFCDIRECTION" and e.args and isinstance(e.args[0], list):
            return IFCFastTopology._normalise_point(e.args[0])
        if isinstance(v, list):
            return IFCFastTopology._normalise_point(v)
        return list(default) if default is not None else [0.0, 0.0, 1.0]

    @staticmethod
    def _normalise_point(coords: Sequence[Any]) -> list:
        vals = [IFCFastTopology._as_float(x, 0.0) for x in coords]
        if len(vals) == 2:
            vals.append(0.0)
        while len(vals) < 3:
            vals.append(0.0)
        return vals[:3]

    @staticmethod
    def _as_float(v: Any, default: float = 0.0) -> float:
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, tuple) and len(v) == 3 and v[0] == "CALL":
            return IFCFastTopology._as_float(v[2][0], default) if v[2] else default
        try:
            return float(v)
        except Exception:
            return float(default)

    @staticmethod
    def _as_string(v: Any) -> Optional[str]:
        return v if isinstance(v, str) else None

    @staticmethod
    def _point_key(p: Sequence[float], mantissa: int = 7) -> tuple:
        return (round(float(p[0]), mantissa), round(float(p[1]), mantissa), round(float(p[2]), mantissa))

    @staticmethod
    def _merge_meshes(meshes: list, dedupe: bool = False) -> Optional[dict]:
        if not meshes:
            return None
        vertices, edges, faces = [], [], []
        key_to_new = {}
        for mesh in meshes:
            local_map = []
            for p in mesh.get("vertices") or []:
                if dedupe:
                    key = IFCFastTopology._point_key(p)
                    idx = key_to_new.get(key)
                    if idx is None:
                        idx = len(vertices)
                        key_to_new[key] = idx
                        vertices.append(p)
                    local_map.append(idx)
                else:
                    local_map.append(len(vertices))
                    vertices.append(p)
            for a, b in mesh.get("edges") or []:
                if 0 <= a < len(local_map) and 0 <= b < len(local_map) and local_map[a] != local_map[b]:
                    edges.append([local_map[a], local_map[b]])
            for face in mesh.get("faces") or []:
                nf = [local_map[i] for i in face if 0 <= i < len(local_map)]
                if len(set(nf)) >= 3:
                    faces.append(nf)
        return {"vertices": vertices, "edges": edges, "faces": faces}

    @staticmethod
    def _identity() -> list:
        return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    @staticmethod
    def _matmul(a: list, b: list) -> list:
        return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    @staticmethod
    def _inverse_rigid_matrix(m: list) -> list:
        """
        Inverts a 4x4 matrix whose upper-left 3x3 block is a rotation-like
        orthonormal frame. This is used for IfcRepresentationMap.MappingOrigin.
        """
        try:
            r00, r01, r02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
            r10, r11, r12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
            r20, r21, r22 = float(m[2][0]), float(m[2][1]), float(m[2][2])
            tx, ty, tz = float(m[0][3]), float(m[1][3]), float(m[2][3])

            itx = -(r00 * tx + r10 * ty + r20 * tz)
            ity = -(r01 * tx + r11 * ty + r21 * tz)
            itz = -(r02 * tx + r12 * ty + r22 * tz)

            return [
                [r00, r10, r20, itx],
                [r01, r11, r21, ity],
                [r02, r12, r22, itz],
                [0.0, 0.0, 0.0, 1.0],
            ]
        except Exception:
            return IFCFastTopology._identity()

    @staticmethod
    def _transform_point(p: Sequence[float], m: list, scale: float = 1.0) -> list:
        x, y, z = IFCFastTopology._normalise_point(p)
        return [
            scale * (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]),
            scale * (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]),
            scale * (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]),
        ]

    @staticmethod
    def _dot(a, b) -> float:
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    @staticmethod
    def _cross(a, b) -> list:
        return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

    @staticmethod
    def _norm(a) -> float:
        return math.sqrt(IFCFastTopology._dot(a, a))

    @staticmethod
    def _normalize(a) -> list:
        n = IFCFastTopology._norm(a)
        return [0.0, 0.0, 0.0] if n <= 1e-12 else [a[0]/n, a[1]/n, a[2]/n]

    @staticmethod
    def _points_close(a, b, tol: float = 1e-7) -> bool:
        return IFCFastTopology._norm([a[0]-b[0], a[1]-b[1], a[2]-b[2]]) <= tol


class _STEPArgParser:
    __slots__ = ("text", "i", "n")

    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.n = len(text)

    def parse_list_content(self) -> list:
        values = []
        while True:
            self._skip_ws()
            if self.i >= self.n:
                break
            values.append(self._parse_value())
            self._skip_ws()
            if self.i < self.n and self.text[self.i] == ',':
                self.i += 1
                continue
            break
        return values

    def _parse_value(self) -> Any:
        self._skip_ws()
        if self.i >= self.n:
            return None
        c = self.text[self.i]
        if c == '$':
            self.i += 1
            return None
        if c == '*':
            self.i += 1
            return '*'
        if c == '#':
            return self._parse_ref()
        if c == "'":
            return self._parse_string()
        if c == '(':
            return self._parse_list()
        if c == '.':
            return self._parse_enum_or_bool()
        if c.isalpha() or c == '_':
            return self._parse_call_or_word()
        return self._parse_number_or_word()

    def _parse_ref(self) -> Ref:
        self.i += 1
        start = self.i
        while self.i < self.n and self.text[self.i].isdigit():
            self.i += 1
        return ("REF", int(self.text[start:self.i]))

    def _parse_string(self) -> str:
        self.i += 1
        chars = []
        while self.i < self.n:
            c = self.text[self.i]
            if c == "'":
                if self.i + 1 < self.n and self.text[self.i + 1] == "'":
                    chars.append("'")
                    self.i += 2
                    continue
                self.i += 1
                break
            chars.append(c)
            self.i += 1
        value = ''.join(chars)
        # Decode once, recognizing escaped backslashes before STEP directives.
        # Separate substitutions could reinterpret literal text as an escape.
        def decode(match):
            if match[0] == '\\\\':
                return '\\'
            if match[1] is not None:
                return bytes.fromhex(match[1]).decode('utf-16-be')
            if match[2] is not None:
                return bytes.fromhex(match[2]).decode('utf-32-be')
            if match[3] is not None:
                return bytes.fromhex(match[3]).decode('latin-1')
            return chr(ord(match[4]) + 128)
        return re.sub(r'\\\\|\\X2\\([0-9A-Fa-f]+)\\X0\\|\\X4\\([0-9A-Fa-f]+)\\X0\\|\\X\\([0-9A-Fa-f]{2})|\\S\\(.)', decode, value)


    def _parse_list(self) -> list:
        self.i += 1
        values = []
        while True:
            self._skip_ws()
            if self.i < self.n and self.text[self.i] == ')':
                self.i += 1
                break
            values.append(self._parse_value())
            self._skip_ws()
            if self.i < self.n and self.text[self.i] == ',':
                self.i += 1
                continue
            if self.i < self.n and self.text[self.i] == ')':
                self.i += 1
                break
            if self.i >= self.n:
                break
        return values

    def _parse_enum_or_bool(self):
        self.i += 1
        start = self.i
        while self.i < self.n and self.text[self.i] != '.':
            self.i += 1
        token = self.text[start:self.i].upper()
        if self.i < self.n and self.text[self.i] == '.':
            self.i += 1
        if token == 'T':
            return True
        if token == 'F':
            return False
        if token == 'U':
            return IFCLogicalUnknown('UNKNOWN')
        return token

    def _parse_call_or_word(self):
        start = self.i
        while self.i < self.n and (self.text[self.i].isalnum() or self.text[self.i] in ['_', '-']):
            self.i += 1
        word = self.text[start:self.i].upper()
        self._skip_ws()
        if self.i < self.n and self.text[self.i] == '(':
            args = self._parse_list()
            return ("CALL", word, args)
        return word

    def _parse_number_or_word(self):
        start = self.i
        while self.i < self.n and self.text[self.i] not in ',)':
            self.i += 1
        token = self.text[start:self.i].strip()
        if not token:
            return None
        try:
            if any(ch in token for ch in '.Ee'):
                return float(token)
            return int(token)
        except Exception:
            return token

    def _skip_ws(self):
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1


class IFC:
    """Public IFC model, semantic, and geometry operations.

    Geometry import converts project length units to metres by default.
    ``scale=None`` selects declared units; unitless fragments assume metres.
    Explicit ``scale`` is a deprecated compatibility override that applies a
    finite, positive multiplier to raw IFC coordinates, without also applying
    unit conversion. Tolerances and geometric thresholds use output units.
    Source entities and semantic quantities retain their IFC values and units.
    """






    @staticmethod
    def AnalyticalModel(file, options=None, coordinateFrame: str = "world",
                                   verify: bool = True, progress=None):
        """Redraw occupiable storey volumes with topology taking priority over fidelity.

        Only evidence descended from an IfcBuildingStorey within an IfcBuilding
        is used. Source geometry supplies approximate footprints and heights,
        not mandatory subdivisions. Each building is reconstructed independently.

        Options (metres): minimum_clear_width=0.6, minimum_clear_height=1.8,
        simplification=0.1, drafting_grid=0.05, tolerance=1e-5,
        network_wall_thickness=0.35, network_angular_tolerance=2.5,
        role_overrides={}. Width/height are modelling heuristics, not building
        regulations. A retained prism must contain a vertical cylinder of that
        diameter and height. Explicit plenums, shafts and inaccessible voids
        are not independent cells. Missing doors do not imply inaccessibility.

        Shared-grid retries adjust room boundaries while preserving room labels.
        Source-space buildings are never collapsed into storey/building blocks.
        Inferred floors require wall support and nearby floor-level slabs;
        disconnected site fragments and unsupported roof floors are excluded.
        Only models without source spaces may fall back to storey envelopes,
        retaining their own footprints rather than a common building hull.
        Retries may assign bounded inter-room gaps to neighbouring rooms. Large
        existing courtyards are protected. If no single connected partition can
        be built, verified CellComplex components are retained with a warning
        rather than discarding otherwise usable geometry.
        Unreadable input or no occupiable hierarchical evidence yields an error
        result. No geometry-only method can establish real-world accessibility.

        Native closure and shared-face verification is always mandatory in this
        method; verify is accepted for API compatibility. Returns the analytical
        Result type. Apertures/construction semantics
        are not inferred by this initial simplified API. The existing
        AnalyticalModel and AnalyticalModelByPlan pipelines are unchanged.
        """
        import math
        from collections import defaultdict
        from topologicpy.Topology import Topology
        defaults = dict(minimum_clear_width=0.6, minimum_clear_height=1.8,
                        simplification=0.1, drafting_grid=0.05, tolerance=1e-5,
                        network_wall_thickness=0.35, network_angular_tolerance=2.5,
                        role_overrides={})
        if coordinateFrame not in {'local', 'world'}:
            raise ValueError("coordinateFrame must be 'local' or 'world'")
        settings = dict(defaults)
        if options is not None:
            if not isinstance(options, dict) or set(options) - set(defaults):
                raise ValueError('Unsupported simplified analytical options')
            settings.update(options)
        for key in set(defaults) - {'role_overrides'}:
            value = settings[key]
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(key + ' must be finite and positive')
        if not isinstance(settings['role_overrides'], dict):
            raise TypeError('role_overrides must be a dictionary')
        config = IFC._Analytical_model_Config(role_overrides=settings['role_overrides'])
        try:
            evidence = IFC._Analytical_evidence_read_evidence(file, progress, config)
            membership = IFC._Simplified_membership(evidence.entities)
            groups = defaultdict(list)
            ignored = 0
            # IfcOpeningElement is commonly related to a wall through
            # IfcRelVoidsElement rather than spatially contained in a storey.
            # Carry such openings with their in-scope host wall, while still
            # excluding unrelated site geometry.
            opening_hosts, opening_fills = {}, {}
            for entity in evidence.entities.values():
                if entity.type == 'IFCRELVOIDSELEMENT' and len(entity.args) > 5:
                    host = IFC._Analytical_evidence_ref(entity.args[4])
                    opening = IFC._Analytical_evidence_ref(entity.args[5])
                    if host is not None and opening is not None:
                        opening_hosts[opening] = host
                elif entity.type == 'IFCRELFILLSELEMENT' and len(entity.args) > 5:
                    opening = IFC._Analytical_evidence_ref(entity.args[4])
                    fill = IFC._Analytical_evidence_ref(entity.args[5])
                    if opening is not None and fill is not None:
                        fill_entity = evidence.entities.get(fill)
                        if fill_entity is not None:
                            kind = IFC._Simplified_filling_kind(fill_entity.type)
                            if kind:
                                opening_fills[opening] = (kind, fill)
            for record in evidence.records:
                parent = membership.get(record['id'])
                if record['type'] == 'IFCOPENINGELEMENT':
                    host = opening_hosts.get(record['id'])
                    if parent is None:
                        parent = membership.get(host) if host is not None else None
                    if parent is not None:
                        fill = opening_fills.get(record['id'])
                        record = {**record, 'host_id': host,
                                  'fill_type': fill[0] if fill else 'void',
                                  'fill_source': fill[1] if fill else None}
                if parent is None:
                    ignored += 1
                    continue
                groups[parent[0]].append({**record, 'building': parent[0], 'storey': parent[1]})
            buildings = []
            evidence.context['_source_dictionary_cache'] = IFCFastTopology._entity_metadata_cache(evidence.entities, dictionaryMode='full')
            source_dictionary_cache = {}
            for building, records in sorted(groups.items()):
                if progress:
                    progress('simplified_building', building=building, products=len(records))
                name = str(evidence.entities[building].args[0])
                try:
                    opening_records, opening_review = IFC._Simplified_resolve_openings(
                        records, evidence.entities, evidence.context, membership)
                    result = IFC._Simplified_building(records, evidence.context, settings, progress,
                                                      opening_records=opening_records)
                    if opening_review:
                        result.statistics['opening_classification_review'] = opening_review
                        unresolved = [r for r in opening_review if r['action'] == 'review']
                        if unresolved:
                            result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                                'OPENING_CLASSIFICATION_REVIEW',
                                f'{len(unresolved)} source openings have unresolved filling evidence; review before energy simulation',
                                'warning', [str(r['source']) for r in unresolved]))
                except (ValueError, RuntimeError) as exc:
                    result = IFC._Analytical_model_Result(diagnostics=[
                        IFC._Analytical_model_Diagnostic('SIMPLIFIED_BUILDING_FAILED', str(exc), 'error')])
                result.building_id, result.origin = name, evidence.origin
                if result.editable_plan:
                    result.editable_plan.update(origin=evidence.origin, building_id=name,
                                                coordinate_frame='local_metres')
                result.statistics.update(building_membership='strict_ifc_hierarchy')
                if result.topology is not None:
                    try:
                        IFC._Simplified_source_metadata(result, evidence, building, records, source_dictionary_cache)
                    except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
                        result.diagnostics.append(IFC._Analytical_model_Diagnostic('IFC_SOURCE_METADATA_INCOMPLETE', str(exc), 'warning'))
                if coordinateFrame == 'world' and result.topology is not None:
                    result = IFC._Analytical_api_world(result)
                    from shapely.affinity import translate
                    from shapely.geometry import shape, mapping
                    for space in result.spaces:
                        space['footprint'] = mapping(translate(shape(space['footprint']),
                            xoff=evidence.origin[0], yoff=evidence.origin[1]))
                        space['bottom'] += evidence.origin[2]
                        space['top'] += evidence.origin[2]
                    from topologicpy.Core import Core
                    from topologicpy.Dictionary import Dictionary
                    if Topology.IsInstance(result.topology, 'Cell'):
                        result.topology = Core.CellComplex.ByCells([result.topology], tolerance=settings['tolerance'])
                    metadata = Dictionary.PythonDictionary(Topology.Dictionary(result.topology)) or {}
                    Topology.SetDictionary(result.topology, {**metadata, **result.statistics.get('ifc_source_provenance', {}), 'method':'simplified_spatial_redraw'})
                    IFC._Analytical_persistence_geometry_signature(result.topology, settings['tolerance'])
                if result.topology is not None:
                    try:
                        IFC._AssignAnalyticalIdentity(result)
                    except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
                        result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                            'ANALYTICAL_IDENTITY_INCOMPLETE', str(exc), 'error'))
                buildings.append(result)
            result = IFC._Analytical_buildings_combine(buildings, evidence.origin)
            result.statistics.update(method='simplified_spatial_redraw',
                                     ignored_nonhierarchical_products=ignored,
                                     geometry_verified=bool(buildings) and all(
                                         b.statistics.get('geometry_verified', False) for b in buildings))
            if not buildings:
                result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                    'NO_BUILDING_STOREY_EVIDENCE', 'No evidence belongs to a storey within a building', 'error'))
            return result
        except (ValueError, RuntimeError, OSError) as exc:
            return IFC._Analytical_model_Result(diagnostics=[IFC._Analytical_model_Diagnostic(
                'SIMPLIFIED_RECONSTRUCTION_FAILED', str(exc), 'error')])

    @staticmethod
    def _AssignAnalyticalIdentity(result):
        """Assign unique IDs to the final analytical topology, not source IFC objects.

        IDs are scoped to this reconstruction and building. Shared native faces
        have one identity regardless of traversal direction. Multiple wrappers
        around the same aperture on the same host have one identity; different
        aperture fragments have separate identities. Geometry is not modified.
        """
        from collections import defaultdict
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        namespace = 'tpy_' + uuid.uuid4().hex

        def read(top):
            d = Topology.Dictionary(top, silent=True)
            return d if isinstance(d, dict) else (Dictionary.PythonDictionary(d) or {} if d is not None else {})

        def assign(top, uid, extra=None):
            d = read(top)
            extra = extra or {}
            if d.get('tpy_id') != uid or any(d.get(k) != v for k, v in extra.items()):
                Topology.SetDictionary(top, {**d, **extra, 'tpy_id': uid})
            if read(top).get('tpy_id') != uid:
                raise ValueError('Backend did not retain analytical identity ' + uid)

        def ring(points, tolerance=1e-8):
            return IFC._Analytical_geometry_face_key(points, tolerance)

        def points(face):
            return [Vertex.Coordinates(v, mantissa=12) for v in Wire.Vertices(Face.ExternalBoundary(face))]

        def records_by(rows, key):
            result = defaultdict(list)
            for row in rows:
                result[key(row)].append(row)
            return result

        def mark(record, uid, **extra):
            previous = record.get('tpy_id')
            if previous and previous != uid:
                raise ValueError('Analytical record references distinct topologies: ' + str(record.get('id')))
            record.update(tpy_id=uid, **extra)

        spaces = records_by(result.spaces, lambda r: str(r['id']))
        boundaries = records_by(result.boundaries, lambda r: str(r['id']))
        openings = records_by(result.openings, lambda r: (str(r['boundary_id']), str(r['id'])))
        openings_by_host = records_by(result.openings, lambda r: str(r['boundary_id']))
        root = result.topology
        complexes = ([root] if Topology.IsInstance(root, 'CellComplex') else
                     (Topology.CellComplexes(root, silent=True) or []))
        building_id = namespace + ('-cc-1' if len(complexes) == 1 and Topology.IsInstance(root, 'CellComplex') else '-building')
        root_data = result.statistics.get('ifc_source_provenance', {})
        cell_shapes = TopTools_IndexedMapOfShape()
        complex_for_cell = {}
        component_ids = []
        for i, cc in enumerate(complexes, 1):
            ccid = f'{namespace}-cc-{i}'
            component_ids.append(ccid)
            assign(cc, ccid, {**root_data, 'tpy_building_id': building_id})
            for cell in Topology.Cells(cc) or []:
                complex_for_cell[cell_shapes.Add(cell.shape)] = ccid
        if not Topology.IsInstance(root, 'CellComplex') and not Topology.IsInstance(root, 'Cell'):
            assign(root, building_id, {'tpy_ids': component_ids})
        cells = [root] if Topology.IsInstance(root, 'Cell') else (Topology.Cells(root) or [])
        if not cells:
            raise ValueError('Analytical result has no native cells to identify')
        for i, cell in enumerate(cells, 1):
            cid = f'{namespace}-cell-{i}'
            d = read(cell)
            extra = {'tpy_building_id': building_id}
            ccid = complex_for_cell.get(cell_shapes.Add(cell.shape))
            if ccid:
                extra['tpy_cellcomplex_id'] = ccid
            assign(cell, cid, extra)
            for record in spaces[str(d.get('bim2bem_space_id'))]:
                mark(record, cid, **extra)

        native_faces = TopTools_IndexedMapOfShape()
        aperture_ids = {}
        # Read the canonical face wrappers first, where the original boundary
        # provenance is attached. Verify the same ID through each owner below.
        for face in Topology.Faces(root) or []:
            index = native_faces.Add(face.shape)
            fid = f'{namespace}-face-{index}'
            fd = read(face)
            bid = str(fd.get('bim2bem_boundary_id'))
            assign(face, fid, {'tpy_building_id': building_id})
            for record in boundaries[bid]:
                mark(record, fid, tpy_building_id=building_id)
            for aperture in Topology.Apertures(face) or []:
                ad = read(aperture)
                coords = points(aperture)
                key = (fid, ring(coords))
                aid = aperture_ids.setdefault(key, f'{namespace}-ap-{len(aperture_ids)+1}')
                candidates = openings[(bid, str(ad.get('opening_id')))]
                if len(candidates) != 1:
                    candidates = [r for r in (candidates or openings_by_host[bid])
                                  if ring(r['vertices'], 1e-6) == ring(coords, 1e-6)]
                extra = {'tpy_parent_id': fid, 'tpy_building_id': building_id}
                if len(candidates) == 1:
                    record = candidates[0]
                    # A duplicate content wrapper can lack the source dictionary;
                    # retain the same explicit IFC provenance as its record.
                    if not ad.get('ifc_source_records'):
                        extra.update(record.get('ifc_provenance', {}))
                    if not ad.get('opening_id'):
                        extra.update(opening_id=record['id'], kind=record['kind'],
                                     host_boundary_id=record['boundary_id'])
                    mark(record, aid, tpy_parent_id=fid, tpy_building_id=building_id)
                assign(aperture, aid, extra)

        # IsSame-compatible OCC indexed maps ignore orientation. Reading the ID
        # through both cells also verifies that backend dictionary storage is shared.
        for cell in cells:
            for face in Topology.Faces(cell) or []:
                index = native_faces.FindIndex(face.shape)
                if not index:
                    raise ValueError('Cell refers to a face outside the analytical result')
                fid = f'{namespace}-face-{index}'
                if read(face).get('tpy_id') != fid:
                    raise ValueError('Shared face identity is inconsistent across cell references: ' + fid)
                for aperture in Topology.Apertures(face) or []:
                    key = (fid, ring(points(aperture)))
                    if key not in aperture_ids or read(aperture).get('tpy_id') != aperture_ids[key]:
                        raise ValueError('Aperture identity is inconsistent across host references: ' + fid)
        for label, records in (('room', result.spaces), ('boundary', result.boundaries), ('opening', result.openings)):
            missing = [str(r.get('id')) for r in records if not r.get('tpy_id')]
            if missing:
                raise ValueError('Missing analytical ' + label + ' IDs: ' + ', '.join(missing[:8]))
        result.statistics.update(tpy_id=read(root).get('tpy_id'), tpy_cellcomplex_ids=component_ids,
            analytical_identity_counts=dict(cell_complexes=len(complexes), cells=len(cells),
                                            faces=native_faces.Extent(), apertures=len(aperture_ids)))

    @staticmethod
    def _Simplified_source_metadata(result, evidence, building_id, records, cache):
        """Attach source evidence without changing geometry or asserting thermal semantics."""
        import json
        from collections import defaultdict
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        entities = evidence.entities
        def read(top):
            d = Topology.Dictionary(top)
            return dict(d) if isinstance(d, dict) else Dictionary.PythonDictionary(d) or {}
        def resolve(value):
            if isinstance(value, int):
                return value if value in entities else None
            if isinstance(value, str) and value.lstrip('#').isdigit():
                i = int(value.lstrip('#'))
                if i in entities and value.startswith('#'):
                    return i
            return aliases.get(str(value))
        aliases = {}
        ambiguous = set()
        for i, e in entities.items():
            if e.type not in IFCFastTopology._PRODUCT_TYPES and not e.type.startswith('IFCRELSPACEBOUNDARY'):
                continue
            gid = IFCFastTopology._root_attr(e, 0)
            if isinstance(gid, str) and len(gid) == 22:
                if gid in aliases and aliases[gid] != i:
                    ambiguous.add(gid)
                aliases[gid] = i
        for r in records:
            key = str(r['source'])
            if key in aliases and aliases[key] != r['id']:
                ambiguous.add(key)
            aliases[key] = r['id']
        for gid in ambiguous:
            aliases.pop(gid, None)
        def metadata(i):
            if i not in cache:
                d = IFCFastTopology._entity_dictionary(entities[i], dictionaryMode='full',
                    metadataCache=evidence_metadata, ontology=False)
                cache[i] = dict(d) if isinstance(d, dict) else (Dictionary.PythonDictionary(d) or {} if d is not None else {})
            return cache[i]
        evidence_metadata = evidence.context['_source_dictionary_cache']
        doc = evidence.statistics.get('source_sha256') or evidence.statistics.get('native_model_id') or ''
        def payload(links, basis):
            # Explicit roles distinguish direct provenance from candidate evidence.
            rows = []
            for role, i in sorted(set(links)):
                if i not in entities:
                    continue
                e = entities[i]
                gid = IFCFastTopology._root_attr(e, 0)
                gid = gid if isinstance(gid, str) and len(gid) == 22 else ''
                rows.append(dict(role=role, step_id=i, step_key=f'#{i}', global_id=gid,
                                 ifc_type=e.type, source_uid=f'{doc}:#{i}', dictionary=metadata(i)))
            out = dict(ifc_source_document_id=doc, ifc_source_basis=basis,
                       ifc_source_count=len(rows),
                       ifc_source_records=json.dumps(rows, ensure_ascii=False, default=str, sort_keys=True))
            direct = [r for r in rows if r['role'] in ('building', 'primary_space', 'filling', 'opening')]
            if direct:
                primary = direct[0]
                # Source fields cannot replace analytical name/type/identity keys.
                out.update({k:v for k,v in primary['dictionary'].items() if k.startswith(('IFC_', 'ifc_'))})
                out.update(ifc_source_step_id=primary['step_id'], ifc_source_global_id=primary['global_id'],
                           ifc_source_uid=primary['source_uid'])
            return out
        def apply(top, record, data):
            record['ifc_provenance'] = data
            if top is not None:
                Topology.SetDictionary(top, {**read(top), **data})
        room_links = {}
        cells = [result.topology] if Topology.IsInstance(result.topology, 'Cell') else Topology.Cells(result.topology)
        by_room = {str(read(c).get('bim2bem_space_id')): c for c in cells}
        for room in result.spaces:
            links = []
            primary = resolve(room.get('source_space_id'))
            if primary in entities and entities[primary].type == 'IFCSPACE':
                links.append(('primary_space', primary))
            for value in room.get('source_space_ids', []) + [s.get('source') for s in room.get('absorbed_source_spaces', [])]:
                i = resolve(value)
                if i != primary and i in entities and entities[i].type == 'IFCSPACE':
                    links.append(('contributing_space', i))
            storey = room.get('storey')
            if isinstance(storey, int) and storey in entities and entities[storey].type == 'IFCBUILDINGSTOREY':
                links.append(('storey', storey))
            links.append(('context_building', building_id))
            room_links[str(room['id'])] = links
            apply(by_room.get(str(room['id'])), room, payload(links, 'source_space_evidence' if primary is not None else 'inferred_space_context'))
        # The simplified algorithm does not establish an exact IFC wall-to-face
        # correspondence. Retain related elements as candidates, not assignments.
        related = defaultdict(set)
        for b in evidence.context.get('boundaries', []):
            sid, eid = resolve(b.get('space')), b.get('element_id')
            if sid is not None and eid in entities:
                related[sid].add(eid)
        hosts, fills = defaultdict(set), defaultdict(set)
        for e in entities.values():
            if e.type in ('IFCRELVOIDSELEMENT', 'IFCRELFILLSELEMENT') and len(e.args) > 5:
                a, b = (IFC._Analytical_evidence_ref(e.args[j]) for j in (4,5))
                if e.type == 'IFCRELVOIDSELEMENT':
                    hosts[b].add(a)
                else:
                    fills[a].add(b)
        opening_records = defaultdict(list)
        for opening in result.openings:
            links = []
            ref = resolve(opening.get('reference_opening_id'))
            element = resolve(opening.get('source_element_id'))
            if ref in entities:
                links.append(('opening' if entities[ref].type == 'IFCOPENINGELEMENT' else 'filling', ref))
            if element in entities and element != ref:
                links.append(('filling' if entities[element].type != 'IFCOPENINGELEMENT' else 'opening', element))
            for source in opening.get('sources', []):
                source_id = resolve(source)
                if source_id in entities and source_id != ref and entities[source_id].type == 'IFCOPENINGELEMENT':
                    links.append(('opening', source_id))
                    links.extend(('source_opening_host', i) for i in hosts.get(source_id, ()) if i in entities)
            if ref is not None:
                links.extend(('filling', i) for i in fills[ref] if i in entities)
                links.extend(('source_opening_host', i) for i in hosts[ref] if i in entities)
            opening['ifc_provenance'] = payload(links, 'mapped_opening_evidence')
            opening_records[str(opening['id'])].append(opening)
        boundaries = {str(b['id']): b for b in result.boundaries}
        for face in Topology.Faces(result.topology):
            d = read(face)
            boundary = boundaries.get(str(d.get('bim2bem_boundary_id')))
            if boundary is not None:
                links = []
                for owner in boundary['owners']:
                    for role, i in room_links.get(str(owner), []):
                        if role in ('primary_space', 'contributing_space'):
                            links.append(('adjacent_source_space', i))
                            links.extend(('related_element_candidate', e) for e in related[i])
                for aperture in Topology.Apertures(face) or []:
                    ad = read(aperture)
                    matches = [o for o in opening_records.get(str(ad.get('opening_id')), []) if o['boundary_id'] == boundary['id']]
                    if len(matches) == 1:
                        o = matches[0]
                        Topology.SetDictionary(aperture, {**ad, **o['ifc_provenance']})
                        ref = resolve(o.get('reference_opening_id'))
                        links.extend(('mapped_opening_host_candidate', i) for i in hosts.get(ref, ()) if i in entities)
                apply(face, boundary, payload(links, 'adjacent_space_and_related_element_candidates_not_verified'))
        building_data = payload([('building', building_id)], 'source_building')
        Topology.SetDictionary(result.topology, {**read(result.topology), **building_data})
        result.statistics['ifc_source_provenance'] = building_data
        result.statistics['ifc_source_metadata_mode'] = 'full'

    @staticmethod
    def _Simplified_membership(entities):
        """Require a decomposition/containment path through storey then building."""
        from collections import defaultdict
        parents = defaultdict(set)
        for entity in entities.values():
            if entity.type in {'IFCRELAGGREGATES', 'IFCRELNESTS', 'IFCRELCONTAINEDINSPATIALSTRUCTURE'}:
                p, c = (5, 4) if entity.type == 'IFCRELCONTAINEDINSPATIALSTRUCTURE' else (4, 5)
                for child in entity.args[c] or []:
                    parents[IFC._Analytical_evidence_ref(child)].add(IFC._Analytical_evidence_ref(entity.args[p]))
        result = {}
        for identity in entities:
            pending, seen, matches = [(identity, None)], set(), set()
            while pending:
                current, storey = pending.pop()
                if (current, storey) in seen or current not in entities:
                    continue
                seen.add((current, storey))
                kind = entities[current].type
                if kind == 'IFCBUILDINGSTOREY':
                    storey = current
                if kind == 'IFCBUILDING':
                    if storey is not None:
                        matches.add((current, storey))
                    continue
                pending.extend((parent, storey) for parent in parents[current])
            if len(matches) == 1:
                result[identity] = next(iter(matches))
        return result

    @staticmethod
    def _Simplified_occupiable(polygon, height, settings):
        # Erosion tests a circle in the actual footprint, not its bounding box.
        # Allow kernel tolerance at exact tangency, including rotated corridors.
        radius = max(0., settings['minimum_clear_width']/2-settings.get('tolerance',1e-5))
        if height < settings['minimum_clear_height'] or polygon.is_empty:
            return False
        core = polygon.buffer(-radius)
        if core.is_empty:
            return False
        # A small pocket must not legitimise an otherwise wall-shaped cell.
        usable = _ifc_trace_intersection(core.buffer(radius), polygon, '_Simplified_occupiable:4682')
        return usable.area >= .9 * polygon.area

    @staticmethod
    def _Simplified_filter_partition_walls(members, context, spaces, domain, settings,
                                           opening_records=None):
        """Remove likely duplicate interior faces at the exterior envelope.

        Some IFC exports contain an interior wall face or a second partition
        immediately inside an exterior wall.  Treating that geometry as a
        genuine analytical partition creates a thin strip and can also cover a
        window.  Keep walls that define the envelope, but omit non-envelope
        walls that are parallel and within 0.5 m of an envelope wall, or that
        geometrically obstruct an exterior window.
        """
        import numpy as np
        from shapely.geometry import LineString, Point
        if not members or domain is None or domain.is_empty:
            return list(members or [])
        tolerance = settings['tolerance']
        outer_limit = 0.5
        # In IFC, an opening is normally the storey-member record.  The
        # IfcWindow that fills it is reached through IfcRelFillsElement and is
        # carried as ``fill_type``.  Looking only for an IFCWINDOW record
        # therefore misses the very windows this filter must protect.
        window_pool = list(members or []) + list(opening_records or [])
        window_records = [record for record in window_pool
                          if ('WINDOW' in record.get('type', '') or
                              str(record.get('fill_type', '')).lower() == 'window')]
        wall_data = []
        envelope_boundary = domain.boundary
        for wall in members:
            if 'WALL' not in wall.get('type', ''):
                continue
            footprint = wall.get('footprint')
            axis_data = IFC._Analytical_redraw_axis(wall)
            if footprint is None or footprint.is_empty or axis_data is None:
                continue
            axis, width = axis_data
            # The wall may be slightly outside the union of the space
            # footprints because the space boundary is its inner face.  Use a
            # tight contact test here: a second wall 0.1--0.5 m inside the
            # envelope must remain classifiable as an interior duplicate.
            contact_length = _ifc_trace_intersection(footprint.boundary, envelope_boundary, '_Simplified_filter_partition_walls:4725').length
            outer = contact_length >= max(0.5, 0.2 * float(axis.length))
            direction = np.asarray(axis.coords[-1]) - np.asarray(axis.coords[0])
            length = float(np.linalg.norm(direction))
            if length <= tolerance:
                continue
            wall_data.append((wall, footprint, axis, width, outer,
                              direction / length))
        outer_data = [item for item in wall_data if item[4]]
        # Do not return early when the space union is slightly inset from all
        # wall footprints.  In that common IFC condition no wall has enough
        # exact contact with ``domain.boundary`` to be classified as an
        # envelope wall, but the window-blocking test below is still decisive.
        if not wall_data:
            return list(members)

        relations = {}
        for boundary in context.get('boundaries', []):
            relations.setdefault(boundary.get('element'), []).append(boundary)

        def is_explicit_internal(wall):
            rels = relations.get(wall.get('source'), [])
            label = str(wall.get('name', '')).upper()
            return (any(str(r.get('internal_or_external', '')).lower() == 'internal'
                        for r in rels) or
                    any(token in label for token in
                        ('INTERIOR', 'PARTITION', 'FURRING', 'PLUMBING')) or
                    'PARTY WALL' in label or 'DIMISING WALL' in label)

        removed = set()
        removed_data = []
        for wall, footprint, axis, width, outer, direction in wall_data:
            if outer:
                continue
            suspicious_parallel = False
            for _, outer_fp, outer_axis, _, _, outer_direction in outer_data:
                parallel = abs(float(direction @ outer_direction)) >= 0.985
                close = min(footprint.distance(outer_fp),
                            axis.distance(outer_axis)) < outer_limit
                if parallel and close:
                    suspicious_parallel = True
                    break
            blocks_window = False
            for window in window_records:
                window_fp = window.get('footprint')
                if window_fp is None or window_fp.is_empty:
                    continue
                if window.get('z1', 0.0) <= wall.get('z0', 0.0) + tolerance or \
                   window.get('z0', 0.0) >= wall.get('z1', 0.0) - tolerance:
                    continue
                if footprint.distance(window_fp) < max(0.25, 2.0 * width):
                    blocks_window = True
                    break
            if suspicious_parallel or blocks_window:
                # Explicit interior labels increase confidence, but the
                # geometric tests are intentionally sufficient when labels are
                # absent.  A non-envelope wall meeting either test is the
                # duplicate geometry this filter is intended to remove.
                removed.add(wall.get('source') or id(wall))
                removed_data.append((wall, footprint, axis, width))

        retained = [wall for wall in members
                    if (wall.get('source') or id(wall)) not in removed]

        # A false interior wall often terminates several legitimate partitions.
        # Once it is removed, continue each attached partition from its endpoint
        # to the analytical exterior boundary. Add only a one-sided extension
        # away from the removed wall, so this cannot create a new partition
        # across the whole building.
        if removed_data:
            bounds = domain.bounds if domain is not None and not domain.is_empty else (0, 0, 0, 0)
            reach = max(10.0, 4.0 * max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1.0))
            for wall in retained:
                axis_data = IFC._Analytical_redraw_axis(wall)
                if axis_data is None:
                    continue
                axis, width = axis_data
                coordinates = list(axis.coords)
                if len(coordinates) < 2:
                    continue
                direction = np.asarray(coordinates[-1], dtype=float) - np.asarray(coordinates[0], dtype=float)
                length = float(np.linalg.norm(direction))
                if length <= tolerance:
                    continue
                direction /= length
                extensions = []
                for _, removed_fp, removed_axis, removed_width in removed_data:
                    removed_direction = np.asarray(removed_axis.coords[-1], dtype=float) - np.asarray(removed_axis.coords[0], dtype=float)
                    removed_length = float(np.linalg.norm(removed_direction))
                    if removed_length <= tolerance:
                        continue
                    removed_direction /= removed_length
                    if abs(float(direction @ removed_direction)) >= 0.985:
                        continue
                    # Use the real wall footprints for attachment.  The
                    # analytical centre-line deliberately extends beyond the
                    # source footprint, so testing the centre-line here would
                    # incorrectly attach unrelated nearby partitions.
                    connection_limit = max(
                        0.1,
                        0.5 * (width + removed_width) + tolerance * 10.0)
                    if wall.get('footprint').distance(removed_fp) > connection_limit:
                        continue
                    endpoint = min((Point(coordinates[0]), Point(coordinates[-1])),
                                   key=lambda point: point.distance(removed_fp))
                    if endpoint.distance(removed_fp) > connection_limit:
                        continue
                    nearest = removed_fp.boundary.interpolate(
                        removed_fp.boundary.project(endpoint))
                    away = np.asarray([endpoint.x - nearest.x, endpoint.y - nearest.y], dtype=float)
                    away_length = float(np.linalg.norm(away))
                    if away_length <= tolerance:
                        probes = [direction, -direction]
                        away = max(probes, key=lambda vector: endpoint.distance(
                            Point(endpoint.x + vector[0] * max(width, 0.1),
                                  endpoint.y + vector[1] * max(width, 0.1))))
                        away_length = float(np.linalg.norm(away))
                    away /= max(away_length, tolerance)
                    ray = LineString([
                        (endpoint.x, endpoint.y),
                        (endpoint.x + away[0] * reach, endpoint.y + away[1] * reach)])
                    clipped = _ifc_trace_intersection(ray, domain, '_Simplified_filter_partition_walls:4846')
                    if clipped.is_empty:
                        continue
                    parts = [clipped] if clipped.geom_type == 'LineString' else list(getattr(clipped, 'geoms', []))
                    parts = [part for part in parts if part.geom_type == 'LineString' and part.length > tolerance]
                    if parts:
                        extensions.append(max(parts, key=lambda part: part.length))
                if extensions:
                    wall['_simplified_extended_axes'] = extensions
        return retained

    @staticmethod
    def _Simplified_internal_wall_fill(members, context, spaces, domain, settings):
        """Return wall strips that must not be left as exterior gaps.

        IFC space-boundary relationships are not consistently authored.  In
        particular, a party wall in a duplex is often reported as ``EXTERNAL``
        for both dwelling units even though it is an interior separator of the
        building as a whole.  The simplified model must therefore use both the
        relationship semantics and the construction label, and close only the
        narrow wall gaps that are already adjacent to usable spaces.  Exterior
        walls are deliberately excluded.
        """
        from collections import defaultdict
        from shapely.ops import unary_union

        tolerance = settings['tolerance']
        # Include one drafting-grid step so a wall whose faces are exactly at
        # the nominal clearance radius is not lost to floating-point noise.
        reach = max(settings['minimum_clear_width'] / 2.0 +
                    settings.get('drafting_grid', tolerance), tolerance * 10.0)
        space_ids = {r.get('source') for r in spaces}
        relations = defaultdict(list)
        for boundary in context.get('boundaries', []):
            element = boundary.get('element')
            space = boundary.get('space')
            if element and space in space_ids:
                relations[element].append(boundary)

        fills = []
        for wall in members:
            if 'WALL' not in wall.get('type', ''):
                continue
            label = str(wall.get('name', '')).upper()
            rels = relations.get(wall.get('source'), [])
            explicit_internal = any(
                str(r.get('internal_or_external', '')).lower() == 'internal'
                for r in rels)
            # These labels are stable construction evidence in IFC exports,
            # while ``EXTERNAL`` space-boundary flags are not reliable for
            # party walls between separately named dwelling units.
            labelled_internal = any(token in label for token in (
                'INTERIOR', 'PARTITION', 'FURRING', 'PLUMBING'))
            party_wall = 'PARTY WALL' in label or 'DIMISING WALL' in label
            if not (explicit_internal or labelled_internal or party_wall):
                continue
            footprint = wall.get('footprint')
            if footprint is None or footprint.is_empty:
                continue
            # Include short bridges from each wall face to the adjacent room
            # footprint.  Clipping to the existing rotated envelope prevents
            # an internal wall from growing the building envelope at its free
            # ends.
            candidate = _ifc_trace_intersection(footprint.buffer(reach, join_style=2), domain.minimum_rotated_rectangle, '_Simplified_internal_wall_fill:4909')
            if candidate.is_empty or candidate.area <= tolerance ** 2:
                continue
            nearby = sum(
                1 for source in spaces
                if _ifc_trace_intersection(candidate.buffer(tolerance * 10.0), source['footprint'], '_Simplified_internal_wall_fill:4915').area > tolerance ** 2)
            if nearby < 2 and not (explicit_internal or labelled_internal):
                continue
            fills.append(candidate)
        return unary_union(fills) if fills else None

    @staticmethod
    def _Simplified_supported_gap_fill(spaces, walls, domain, settings):
        """Close only gaps occupied by a wall between two enclosed spaces.

        A global morphological closing is attractive because it removes wall
        thicknesses, but it also fills genuine exterior setbacks.  Restrict
        the closing additions to wall footprints that touch at least two room
        footprints.  Exterior walls, terraces and open recesses touch only one
        enclosed space and therefore remain part of the exterior boundary.
        """
        from shapely.ops import unary_union

        if domain is None or domain.is_empty or not walls or len(spaces) < 2:
            return domain
        tolerance = settings['tolerance']
        radius = max(settings['minimum_clear_width'] / 2.0,
                     tolerance * 10.0)
        reach = radius + settings.get('drafting_grid', tolerance)
        supports = []
        for wall in walls:
            footprint = wall.get('footprint')
            if footprint is None or footprint.is_empty:
                continue
            probe = footprint.buffer(reach, join_style=2)
            nearby = sum(
                probe.intersection(space['footprint']).area > tolerance ** 2
                for space in spaces)
            if nearby < 2:
                continue
            supports.append(probe)
        if not supports:
            return domain
        closed = domain.buffer(radius, join_style=2).buffer(
            -radius, join_style=2).union(domain)
        additions = closed.difference(domain)
        if additions.is_empty:
            return domain
        supported = unary_union(supports)
        return domain.union(additions.intersection(supported)).buffer(0)

    @staticmethod
    def _Simplified_resulting_partition_lines(candidates, linework, exterior_walls,
                                              opening_records, domain, bottom, top,
                                              settings):
        """Remove analytical partitions that reproduce false exterior walls.

        The source-wall filter cannot see a partition created later from two
        separate room footprints. This pass examines the resulting shared room
        boundaries, removes qualifying segments, and continues attached
        boundaries to the exterior before polygonization is repeated.
        """
        import numpy as np
        from shapely.geometry import LineString, Point
        from shapely.ops import unary_union

        if not candidates or domain is None or domain.is_empty:
            return linework, set(), []
        tolerance = settings['tolerance']
        clearance = 0.5

        def line_parts(geometry):
            if geometry is None or geometry.is_empty:
                return []
            if geometry.geom_type == 'LineString':
                return [geometry]
            if geometry.geom_type == 'MultiLineString':
                return list(geometry.geoms)
            if geometry.geom_type == 'GeometryCollection':
                return [part for part in geometry.geoms if part.geom_type == 'LineString']
            return []

        def direction(line):
            coordinates = list(line.coords)
            if len(coordinates) < 2:
                return None
            vector = np.asarray(coordinates[-1], dtype=float) - np.asarray(coordinates[0], dtype=float)
            length = float(np.linalg.norm(vector))
            return vector / length if length > tolerance else None

        # Use walls that actually define the analytical exterior.  In many
        # IFCs the External flag is absent or false, so retain the common
        # type/name conventions as a second source of evidence.  A wall must
        # also lie against the occupied footprint; nearby interior walls are
        # not eligible reference walls even when they are close to a room
        # boundary.
        exterior = []
        fallback = []
        for wall in exterior_walls or []:
            footprint = wall.get('footprint')
            axis_data = IFC._Analytical_redraw_axis(wall)
            if footprint is None or footprint.is_empty or axis_data is None:
                continue
            axis, width = axis_data
            contact = footprint.boundary.intersection(domain.boundary).length
            distance = footprint.distance(domain.boundary)
            label = str(wall.get('name', '')).upper()
            explicit_external = bool(wall.get('external')) or any(token in label for token in
                                  ('EXTERNAL', 'OUTER', 'FACADE', 'EW.', 'EW '))
            item = (footprint, axis, width)
            if explicit_external and distance <= clearance:
                exterior.append(item)
            if contact >= max(0.5, 0.2 * float(axis.length)) or distance <= clearance:
                fallback.append(item)
        if not exterior:
            exterior = fallback
        if not exterior:
            return linework, set(), []

        windows = []
        for record in opening_records or []:
            if 'WINDOW' not in str(record.get('type', '')).upper() and \
               str(record.get('fill_type', '')).lower() != 'window':
                continue
            footprint = record.get('footprint')
            if footprint is None or footprint.is_empty:
                continue
            windows.append((footprint, float(record.get('z0', bottom)),
                            float(record.get('z1', top))))

        removals = []
        removed_sources = set()
        for index, (source_a, polygon_a) in enumerate(candidates):
            for source_b, polygon_b in candidates[index + 1:]:
                shared = polygon_a.boundary.intersection(polygon_b.boundary)
                for segment in line_parts(shared):
                    if segment.length <= max(tolerance * 10.0, 1e-6):
                        continue
                    # A point contact at the end of a polygon edge is not a
                    # wall.  Require a meaningful run before considering the
                    # resulting boundary for removal.
                    if segment.length < max(0.5, 10.0 * tolerance):
                        continue
                    segment_direction = direction(segment)
                    if segment_direction is None:
                        continue
                    parallel_close = False
                    for footprint, axis, width in exterior:
                        axis_direction = direction(axis)
                        if axis_direction is None or abs(float(segment_direction @ axis_direction)) < 0.985:
                            continue
                        distance = min(segment.distance(footprint), segment.distance(axis))
                        overlap = segment.intersection(footprint.buffer(clearance)).length
                        if distance <= clearance and overlap / segment.length >= 0.6:
                            parallel_close = True
                            break
                    blocks_window = any(
                        segment.distance(footprint) <= clearance and
                        segment.intersection(footprint.buffer(clearance)).length / segment.length >= 0.5 and
                        min(top, z1) - max(bottom, z0) > tolerance
                        for footprint, z0, z1 in windows)
                    # Require both independent signals for a resulting face:
                    # it must reproduce a near-parallel exterior strip and
                    # obstruct an opening.  This avoids merging legitimate
                    # partitions that merely share a facade axis.
                    if parallel_close and blocks_window:
                        removals.append(segment)
                        removed_sources.update((source_a.get('source'), source_b.get('source')))

        if not removals:
            return linework, set(), []

        # Continue any non-parallel boundary that terminates at a removed
        # segment. This preserves legitimate room partitions while the false
        # strip is merged away.
        extensions = []
        reach = max(10.0, 4.0 * max(domain.bounds[2] - domain.bounds[0],
                                   domain.bounds[3] - domain.bounds[1], 1.0))
        all_edges = []
        for _, polygon in candidates:
            all_edges.extend(line_parts(polygon.boundary))
        for removed in removals:
            removed_direction = direction(removed)
            if removed_direction is None:
                continue
            for edge in all_edges:
                edge_direction = direction(edge)
                if edge_direction is None or abs(float(edge_direction @ removed_direction)) >= 0.985:
                    continue
                if edge.distance(removed) > max(tolerance * 10.0, 1e-5):
                    continue
                coordinates = list(edge.coords)
                endpoint = min((Point(coordinates[0]), Point(coordinates[-1])),
                               key=lambda point: point.distance(removed))
                nearest = removed.boundary.interpolate(removed.boundary.project(endpoint))
                away = np.asarray([endpoint.x - nearest.x, endpoint.y - nearest.y], dtype=float)
                length = float(np.linalg.norm(away))
                if length <= tolerance:
                    continue
                away /= length
                ray = LineString([(endpoint.x, endpoint.y),
                                  (endpoint.x + away[0] * reach,
                                   endpoint.y + away[1] * reach)])
                clipped = ray.intersection(domain)
                parts = line_parts(clipped)
                if parts:
                    extensions.append(max(parts, key=lambda part: part.length))

        cleaned = unary_union(linework).difference(unary_union(removals))
        if extensions:
            cleaned = unary_union([cleaned] + extensions)
        return cleaned, removed_sources, removals

    @staticmethod
    def _Simplified_cleanup_resulting_rooms(rooms, records, settings,
                                            max_merges=None):
        """Merge false partitions introduced by a later room redraw.

        ``_Simplified_layout`` removes source-wall evidence before the first
        polygonization.  Coarser retry grids can introduce a new shared edge
        afterwards, however.  This pass therefore operates on the resulting
        room polygons immediately before cell construction and merges the two
        owning rooms across a qualifying edge.  It deliberately changes the
        room count rather than leaving a false partition as an exterior face.
        """
        from collections import defaultdict
        from shapely.geometry import mapping, shape
        from shapely.ops import unary_union

        if not rooms:
            return rooms
        groups = defaultdict(list)
        for room in rooms:
            if room.get('roof_space'):
                continue
            groups[(room.get('bottom'), room.get('top'), room.get('storey'))].append(room)
        for key, members in groups.items():
            if len(members) < 2:
                continue
            bottom, top, _ = key
            walls = [record for record in records
                     if 'WALL' in str(record.get('type', '')).upper() and
                     min(float(record.get('z1', top)), top) > max(float(record.get('z0', bottom)), bottom)]
            openings = [record for record in records
                        if record.get('type') == 'IFCOPENINGELEMENT' and
                        min(float(record.get('z1', top)), top) > max(float(record.get('z0', bottom)), bottom)]
            active = list(members)
            merges_done = 0
            # A single pass can expose another qualifying edge after a merge;
            # repeat to a bounded fixed point, never more than the number of
            # original room boundaries.
            for _ in range(max(1, len(members))):
                candidates = []
                for room in active:
                    polygon = shape(room['footprint'])
                    if polygon.is_empty:
                        continue
                    proxy = dict(room)
                    proxy['source'] = room.get('id') or room.get('source_space_id')
                    candidates.append((proxy, polygon))
                if len(candidates) < 2:
                    break
                if max_merges is not None and merges_done >= max_merges:
                    break
                domain = unary_union([polygon for _, polygon in candidates]).buffer(0)
                linework = [domain.boundary] + [polygon.boundary.intersection(domain)
                                                for _, polygon in candidates]
                _, _, removals = IFC._Simplified_resulting_partition_lines(
                    candidates, linework, walls, openings, domain, bottom, top, settings)
                if not removals:
                    break
                merged = False
                for removal in sorted(removals, key=lambda segment: segment.length, reverse=True):
                    pair = None
                    for i, (left, left_polygon) in enumerate(candidates):
                        for j, (right, right_polygon) in enumerate(candidates[i + 1:], i + 1):
                            shared = left_polygon.boundary.intersection(right_polygon.boundary)
                            if shared.is_empty or shared.distance(removal) > settings['tolerance'] * 10:
                                continue
                            if shared.length + settings['tolerance'] >= removal.length:
                                pair = (i, j)
                                break
                        if pair is not None:
                            break
                    if pair is None:
                        continue
                    i, j = pair
                    left_room, left_polygon = candidates[i][0], candidates[i][1]
                    right_room, right_polygon = candidates[j][0], candidates[j][1]
                    united = unary_union([left_polygon, right_polygon]).buffer(0)
                    if united.is_empty or united.geom_type != 'Polygon':
                        continue
                    # Retain the larger identity and let it absorb the smaller
                    # room.  This keeps dictionaries and aperture ownership
                    # stable while eliminating the false analytical boundary.
                    survivor = active[i] if left_polygon.area >= right_polygon.area else active[j]
                    removed = active[j] if survivor is active[i] else active[i]
                    survivor['footprint'] = mapping(united)
                    active.remove(removed)
                    merged = True
                    merges_done += 1
                    break
                if not merged:
                    break
            for room in list(members):
                if room not in active and room in rooms:
                    rooms.remove(room)
        return rooms

    @staticmethod
    def _Simplified_layout(records, context, settings, scale):
        from collections import defaultdict
        import numpy as np
        import shapely
        from shapely import set_precision
        from shapely.geometry import mapping, LineString
        from shapely.ops import unary_union, polygonize
        config = IFC._Analytical_model_Config(role_overrides=settings['role_overrides'])
        by_storey = defaultdict(list)
        for record in records:
            by_storey[record['storey']].append(record)
        bands, excluded = [], []
        for storey, members in sorted(by_storey.items()):
            spaces, protected = [], []
            for record in members:
                if record['type'] != 'IFCSPACE':
                    continue
                role, basis = IFC._Analytical_semantics_role(record, context, config)
                label = (record.get('name', '') + ' ' + record.get('long_name', '')).upper()
                unusable = role in {'outdoor', 'void', 'roof', 'plenum', 'inaccessible', 'area_measurement'}
                # Keep an enclosed shaft as its own cell when its source
                # footprint and height satisfy the geometric occupancy rule.
                unusable |= role == 'shaft' and not IFC._Simplified_occupiable(
                    record['footprint'], record['z1'] - record['z0'], settings)
                # Roof/attic spaces are handled in a separate final pass so
                # they cannot overlap or distort the ordinary floor layout.
                unusable |= 'ROOF' in label or 'ATTIC' in label
                unusable |= any(word in label for word in ('INACCESSIBLE', 'CEILING VOID', 'SERVICE VOID'))
                unusable |= record.get('name','').upper().startswith('AREA:')
                if unusable or record['z1']-record['z0'] < settings['minimum_clear_height']:
                    excluded.append(record['source'])
                    if role in {'outdoor', 'void'}:
                        protected.append(record['footprint'])
                    continue
                spaces.append(record)
            # Overlapping floor/area summaries are reference envelopes, not rooms.
            # Identify them by containment of several smaller rooms, regardless
            # of language or IFC label. Preserve actual rooms and their identities.
            aggregates = []
            for parent in spaces:
                p = parent['footprint']
                children = [r['footprint'] for r in spaces if r is not parent
                            and r['footprint'].area < .8*p.area
                            and _ifc_trace_intersection(p, r['footprint'], '_Simplified_layout:5264').area >= .98*r['footprint'].area]
                if len(children) >= 2 and unary_union(children).area >= .7*p.area:
                    aggregates.append(parent)
            excluded.extend(r['source'] for r in aggregates)
            spaces = [r for r in spaces if not any(r is a for a in aggregates)]
            inferred = not any(r['type'] == 'IFCSPACE' for r in members)
            if not spaces and not inferred:
                continue
            if inferred and any(r['type'] == 'IFCSPACE' for r in records):
                # A model with explicit rooms does not establish occupancy on
                # a roomless roof/service storey merely through walls and slabs.
                continue
            if inferred:
                walls = [r for r in members if 'WALL' in r['type']]
                declared = context.get('storeys', {}).get(storey, {}).get('elevation')
                enclosing = [r for r in walls if r['z1']-r['z0'] >= settings['minimum_clear_height']
                             and (declared is None or abs(r['z0']-declared) <= .8)]
                if enclosing:
                    walls = enclosing
                slabs = [r for r in members if r['type'].startswith('IFCSLAB') and r.get('predefined_type') != 'ROOF']
                if declared is not None and slabs:
                    slabs = [r for r in slabs if min(abs(r['z0']-declared),abs(r['z1']-declared)) <= .35]
                    if not slabs:
                        continue
                if not walls and not slabs:
                    continue
                if not slabs:
                    # Walls/parapets alone do not establish an occupied roof floor.
                    continue
                refs = slabs or walls
                domain = unary_union([r['footprint'] for r in refs])
                if walls:
                    enclosure = unary_union([r['footprint'] for r in walls]).convex_hull
                    domain = _ifc_trace_intersection(domain, enclosure.buffer(.25, join_style=2), '_Simplified_layout:5297') if slabs else enclosure
                else:
                    # A slab alone provides no evidence of an enclosed occupiable floor.
                    continue
                domain = domain.buffer(.1, join_style=2).buffer(-.1, join_style=2)
                components = IFC._Analytical_evidence_polygons(domain)
                if not components:
                    continue
                # Detached paving/landscape fragments are not joined by a hull.
                domain = max(components, key=lambda p:p.area)
                bottom = float(np.median([r['z0'] for r in walls or slabs]))
                top = float(np.median([r['z1'] for r in walls])) if walls else bottom + 3.0
                lines = [domain.boundary]
                for wall in walls:
                    axis = IFC._Analytical_redraw_axis(wall)
                    if axis:
                        lines.append(_ifc_trace_intersection(axis[0], domain, '_Simplified_layout:5313'))
                pieces = list(polygonize(unary_union(lines)))
                for i, p in enumerate(pieces):
                    if domain.covers(p.representative_point()) and IFC._Simplified_occupiable(p, top-bottom, settings):
                        spaces.append(dict(source=f'inferred-{storey}-{i}', name=f'Inferred space {i+1}',
                                           footprint=p, z0=bottom, z1=top))
            if not spaces:
                continue
            bottom = float(np.median([r['z0'] for r in spaces]))
            top = float(np.median([r['z1'] for r in spaces]))
            bands.append(dict(storey=storey, bottom=bottom, top=top, spaces=spaces, protected=protected,
                              inferred=inferred, inferred_domain=domain if inferred else None,
                              walls=[r for r in members if 'WALL' in r['type']],
                              opening_records=[r for r in members
                                               if r.get('type') == 'IFCOPENINGELEMENT']))
        bands.sort(key=lambda b: (b['bottom'], b['storey']))
        rooms = []
        grid = settings['drafting_grid'] * scale
        for index, band in enumerate(bands):
            bottom, top = band['bottom'], band['top']
            if index + 1 < len(bands):
                # One common floor plane; accept height changes to eliminate gaps.
                top = bands[index + 1]['bottom']
            if top-bottom < settings['minimum_clear_height']:
                excluded.extend(r['source'] for r in band['spaces'])
                continue
            references = []
            for source in sorted(band['spaces'], key=lambda r: r['source']):
                p = set_precision(source['footprint'].simplify(settings['simplification']*scale, preserve_topology=True), grid)
                if not p.is_empty:
                    references.append((source, p))
                else:
                    excluded.append(source['source'])
            if not references:
                continue
            # Preserve the pre-cleanup interior domain. Thin extensions belong
            # to this domain and must be reassigned, never eroded or deleted.
            radius = settings['minimum_clear_width']/2
            domain = unary_union([p for _,p in references])
            if band['inferred_domain'] is not None:
                domain = band['inferred_domain']
            if band['protected']:
                domain = domain.difference(unary_union(band['protected']))
            # Remove duplicate interior wall faces before they can add
            # partitions, gap fills, or artificial exterior strips.
            analytical_walls = IFC._Simplified_filter_partition_walls(
                band['walls'], context, band['spaces'], domain, settings,
                opening_records=band.get('opening_records'))
            # Remove only wall-supported internal gaps.  Closing the complete
            # footprint here erases genuine exterior setbacks and recessed
            # facades that are not occupiable spaces.
            domain = IFC._Simplified_supported_gap_fill(
                band['spaces'], analytical_walls, domain, settings)
            # Close narrow gaps occupied by original internal partitions.  A
            # wall must become a shared analytical boundary or be absorbed by
            # a neighbouring room, never an exterior face of the complex.
            internal_wall_fill = IFC._Simplified_internal_wall_fill(
                analytical_walls, context, band['spaces'], domain, settings)
            if internal_wall_fill is not None and not internal_wall_fill.is_empty:
                domain = domain.union(internal_wall_fill)
                domain = domain.buffer(0)
            domain = set_precision(domain, grid)
            lines = [domain.boundary] + [_ifc_trace_intersection(p.boundary, domain, '_Simplified_layout:5375') for _,p in references]
            extension_lines = []
            for wall in analytical_walls:
                axis = IFC._Analytical_redraw_axis(wall)
                if axis and wall['footprint'].area >= .85*wall['footprint'].minimum_rotated_rectangle.area:
                    # A straight wall is an analytical centreline, not a space.
                    lines.append(set_precision(_ifc_trace_intersection(axis[0], domain, '_Simplified_layout:5381'),grid))
                    for extension in wall.get('_simplified_extended_axes', []):
                        if extension is not None and not extension.is_empty:
                            extension_lines.append(set_precision(_ifc_trace_intersection(extension, domain, '_Simplified_layout:5384'), grid))

            def candidates_from_lines(linework):
                geometry = unary_union(linework) if isinstance(linework, (list, tuple)) else linework
                atoms = [p for p in polygonize(geometry)
                         if domain.covers(p.representative_point())]
                candidates = []
                for atom in atoms:
                    overlaps = [_ifc_trace_intersection(atom, p, '_Simplified_layout:5392').area for _,p in references]
                    if max(overlaps,default=0) > settings['tolerance']**2:
                        owner = max(range(len(references)),key=lambda i:(round(overlaps[i]/atom.area,6),-references[i][1].area))
                    else:
                        owner = min(range(len(references)),key=lambda i:(atom.representative_point().distance(references[i][1]),-_ifc_trace_intersection(atom.boundary, references[i][1].boundary, '_Simplified_layout:5396').length,i))
                    candidates.append([references[owner][0],atom])
                return sorted(IFC._Simplified_convex_reassign(candidates,top-bottom,settings),key=lambda item:(item[0]['source'],item[1].bounds))

            # Add extensions one at a time.  If an extension would absorb a
            # room that survived the ordinary partitioning, reject that
            # extension rather than changing room count to force the rule.
            candidates = candidates_from_lines(lines)
            base_retained = {source['source'] for source,_ in candidates}
            selected_extensions = []
            for extension in extension_lines:
                trial = candidates_from_lines(lines + selected_extensions + [extension])
                trial_retained = {source['source'] for source,_ in trial}
                if base_retained.issubset(trial_retained):
                    selected_extensions.append(extension)
                    candidates = trial
            if selected_extensions:
                candidates = candidates_from_lines(lines + selected_extensions)

            # A partition can be created by the room footprints themselves,
            # even when its IFC wall was rejected above.  Inspect those
            # resulting shared boundaries before accepting the layout.  If a
            # boundary is a near-parallel strip beside the analytical exterior
            # or blocks an exterior opening, remove that boundary and let the
            # surviving room absorb the resulting area.  The retained-source
            # guard prevents this cleanup from consuming unrelated rooms.
            resulting_linework, resulting_removed_sources, resulting_removals = \
                IFC._Simplified_resulting_partition_lines(
                    candidates, lines + selected_extensions, band['walls'],
                    band.get('opening_records'), domain, bottom, top, settings)
            if resulting_removals:
                # Apply the cleanup conservatively, one resulting boundary at
                # a time.  A whole band can contain many near-envelope edges;
                # removing all of them at once would merge unrelated rooms.
                # One genuine false partition is enough to close the defect,
                # while the guard preserves the rest of the room identities.
                opening_footprints = [r.get('footprint') for r in band.get('opening_records', [])
                                      if r.get('footprint') is not None]
                def removal_priority(segment):
                    window_overlap = max((_ifc_trace_intersection(segment, fp.buffer(.5), '_Simplified_layout:5435').length /
                                          max(segment.length, 1e-9)
                                          for fp in opening_footprints), default=0.0)
                    return (window_overlap, segment.length)
                accepted_linework = unary_union(lines + selected_extensions)
                accepted_candidates = candidates
                max_loss = max(1, min(3, len(base_retained) // 20))
                for removal in sorted(resulting_removals, key=removal_priority, reverse=True):
                    trial_linework = accepted_linework.difference(removal)
                    trial_candidates = candidates_from_lines(trial_linework)
                    trial_retained = {source['source'] for source, _ in trial_candidates}
                    lost = base_retained - trial_retained
                    geometrically_clean = all(
                        polygon.area > settings['tolerance'] ** 2 and
                        polygon.minimum_clearance >= max(settings['drafting_grid'], 0.05)
                        for _, polygon in trial_candidates)
                    if len(lost) <= max_loss and geometrically_clean:
                        accepted_linework = trial_linework
                        accepted_candidates = trial_candidates
                        if len(lost) >= max_loss:
                            break
                candidates = accepted_candidates
            coverage = unary_union([p for _,p in candidates])
            if domain.symmetric_difference(coverage).area > max(settings['tolerance']**2,domain.area*1e-8):
                raise ValueError('Fragment reassignment changed the interior/exterior boundary')
            retained = {source['source'] for source,_ in candidates}
            excluded.extend(source['source'] for source,_ in references if source['source'] not in retained)
            polygons = [p for _,p in candidates]
            for (source, _), p in zip(candidates, polygons):
                rooms.append(dict(id=f'simplified-{len(rooms)}', name=source.get('name') or source['source'],
                                  source_space_id=source['source'], storey=band['storey'],
                                  footprint=mapping(p), bottom=bottom, top=top,
                                  inferred=band['inferred']))
        if not rooms:
            raise ValueError('No human-occupiable spaces within the building/storey hierarchy')
        rooms = IFC._Simplified_vertical_coverage(rooms, records, context, settings)
        rooms = IFC._Simplified_axis_regularize(rooms, settings)
        return rooms, excluded

    @staticmethod
    def _Simplified_roof_layout(records, context, settings, base_rooms):
        """Build explicit roof/attic spaces after the ordinary floors.

        Roof-labelled ``IfcSpace`` records are deliberately kept out of the
        ordinary floor pass.  They are redrawn as a final layer, clipped to
        the highest occupied footprint when they have a supporting floor, and
        vertically started at the top of the ordinary model.  This prevents a
        roof space from becoming a second, overlapping cell around the top
        storey while retaining an attic that can accommodate a person.
        """
        from shapely.geometry import shape, mapping, Polygon
        from shapely.ops import unary_union
        from shapely import set_precision
        config = IFC._Analytical_model_Config(role_overrides=settings['role_overrides'])
        candidates = []
        for record in records:
            if record.get('type') != 'IFCSPACE':
                continue
            role, _ = IFC._Analytical_semantics_role(record, context, config)
            label = (record.get('name', '') + ' ' + record.get('long_name', '')).upper()
            if role != 'roof' and 'ROOF' not in label and 'ATTIC' not in label:
                continue
            # Mechanical plenums, shafts, voids and explicitly inaccessible
            # areas remain excluded even when they are located in a roof zone.
            if role in {'plenum', 'shaft', 'void', 'inaccessible', 'area_measurement'}:
                continue
            if any(word in label for word in ('INACCESSIBLE', 'CEILING VOID', 'SERVICE VOID')):
                continue
            height = record['z1'] - record['z0']
            if height < settings['minimum_clear_height']:
                continue
            polygon = shape(record['footprint']).simplify(
                settings['simplification'], preserve_topology=True)
            if polygon.is_empty:
                continue
            candidates.append((record, polygon))
        if not candidates or not base_rooms:
            return []

        # Use the uppermost ordinary room as the support plane.  A roof cell
        # that starts below it is trimmed vertically rather than intersecting
        # the upper-floor cells.  This is deliberately global: it keeps one
        # clean horizontal interface for a storey roof even when the source
        # roof has a slightly irregular z range.
        support_top = max(float(room['top']) for room in base_rooms)
        support = unary_union([shape(room['footprint']) for room in base_rooms
                               if room['top'] >= support_top - settings['tolerance']])
        output = []
        grid = settings['drafting_grid']
        for record, polygon in candidates:
            overlap = polygon.intersection(support)
            if not overlap.is_empty and overlap.area > settings['tolerance']**2:
                # Preserve the roof footprint where possible, but remove
                # unsupported overhangs so the new cell meets the complex.
                polygon = overlap
            # The source roof often starts a few centimetres above the last
            # floor because of modelling tolerances or a finish layer.  Start
            # it exactly at the simplified support plane so the resulting
            # cell shares a real horizontal face with the complex.
            bottom = support_top
            top = float(record['z1'])
            if top - bottom < settings['minimum_clear_height']:
                continue
            polygon = set_precision(polygon, grid)
            if polygon.is_empty:
                continue
            cleaned = IFC._Simplified_convex_reassign(
                [[record, polygon]], top-bottom, settings)
            for index, (source, piece) in enumerate(cleaned):
                if not IFC._Simplified_occupiable(piece, top-bottom, settings):
                    continue
                output.append(dict(
                    id=f"simplified-roof-{len(output)}",
                    name=source.get('name') or source.get('source'),
                    source_space_id=source['source'], storey=source.get('storey'),
                    footprint=mapping(piece), bottom=bottom, top=top,
                    inferred=False, roof_space=True))
        return output

    @staticmethod
    def _Simplified_roof_envelope(records, rooms, settings):
        """Extract upward roof facets and select cells that can receive them."""
        import numpy as np
        from shapely.geometry import Polygon, shape, mapping
        from shapely import set_precision
        from shapely.ops import unary_union
        from scipy.spatial import ConvexHull, QhullError
        patches = {}
        for record in records:
            is_roof = record.get('type') == 'IFCROOF' or (
                record.get('type', '').startswith('IFCSLAB') and
                record.get('predefined_type') == 'ROOF')
            if not is_roof:
                continue
            points = np.asarray(record.get('points', []), dtype=float)
            if len(points) < 3:
                continue
            faces = record.get('faces', [])
            if not faces:
                try:
                    faces = ConvexHull(points).simplices.tolist()
                except QhullError:
                    continue
            candidates = []
            for ids in faces:
                p = points[np.asarray(ids, dtype=int)]
                if len(p) < 3:
                    continue
                # Do not use a least-squares SVD here.  On some Windows
                # pythonocc/NumPy combinations the LAPACK call can terminate
                # the process while the rest of the analytical reconstruction
                # is perfectly healthy.  A roof facet is already supplied as
                # a polygon, so its plane normal can be obtained directly
                # from the first non-collinear edge pair.
                normal = None
                for ia in range(len(p) - 2):
                    u = p[ia + 1] - p[ia]
                    for ib in range(ia + 2, len(p)):
                        v = p[ib] - p[ia]
                        candidate = np.cross(u, v)
                        length = float(np.linalg.norm(candidate))
                        if length > 1e-10:
                            normal = candidate / length
                            break
                    if normal is not None:
                        break
                if normal is None:
                    continue
                if abs(normal[2]) < 0.08:
                    continue
                coefficient = np.array([-normal[0] / normal[2],
                                        -normal[1] / normal[2],
                                        normal @ p.mean(0) / normal[2]])
                polygon = Polygon(p[:, :2])
                if polygon.is_valid and polygon.area > 0.02:
                    candidates.append((polygon, coefficient))
            for polygon, coefficient in candidates:
                point = polygon.representative_point()
                highest = max((other @ [point.x, point.y, 1.0]
                               for region, other in candidates
                               if region.buffer(1e-6).covers(point)),
                              default=coefficient @ [point.x, point.y, 1.0])
                if coefficient @ [point.x, point.y, 1.0] < highest - 0.005:
                    continue
                # IFC tessellation often duplicates the same roof plane with
                # micrometre-level coefficient noise. Preserve enough plane
                # precision that adjacent roof facets
                # meet continuously.  Rounding slopes to centimetres creates
                # artificial millimetre-high seams along a barrel vault.
                key = tuple(np.round(coefficient, 4))
                patches.setdefault(key, []).append(polygon)
        if not patches:
            return None
        facets = []
        for plane, parts in patches.items():
            footprint = set_precision(unary_union(parts), settings['drafting_grid'])
            if footprint.is_empty:
                continue
            facets.append({'footprint': mapping(footprint), 'plane': list(plane)})
        # Reconcile the intercepts of neighbouring roof facets.  IFC roof
        # tessellations commonly carry independently rounded planes, which
        # can differ by a few millimetres at a shared seam.  Propagating a
        # seam correction from the largest facet removes those artificial
        # vertical slivers while retaining each facet's slope.
        if len(facets) > 1:
            polygons = [shape(f['footprint']) for f in facets]
            visited = set()
            queue = [max(range(len(facets)), key=lambda i: polygons[i].area)]
            visited.add(queue[0])
            while queue:
                i = queue.pop(0)
                for j in range(len(facets)):
                    if j in visited:
                        continue
                    seam = polygons[i].boundary.intersection(polygons[j].boundary)
                    if seam.is_empty or seam.length < 0.05:
                        continue
                    point = seam.representative_point()
                    vector = np.array([point.x, point.y, 1.0])
                    delta = float(np.array(facets[i]['plane']) @ vector -
                                  np.array(facets[j]['plane']) @ vector)
                    if abs(delta) <= 0.05:
                        facets[j]['plane'][2] += delta
                        visited.add(j)
                        queue.append(j)
        field = IFC._Analytical_envelope_RoofField([
            {'footprint': f['footprint'], 'plane': f['plane']} for f in facets])
        candidates = []
        def cap_heights(room, roof_field):
            polygon = shape(room['footprint'])
            sample_points = list(polygon.exterior.coords)
            for facet in facets:
                overlap = shape(facet['footprint']).intersection(polygon)
                for part in IFC._Analytical_evidence_polygons(overlap):
                    sample_points.extend(list(part.exterior.coords))
            return [roof_field.height(x, y, room['top']) for x, y in sample_points]
        for room in rooms:
            if room.get('roof_space'):
                continue
            polygon = shape(room['footprint'])
            if field.domain.intersection(polygon).area < 0.75 * polygon.area:
                continue
            # Select the uppermost cell locally under the roof. This allows
            # stepped buildings and multiple roof wings rather than choosing
            # only the globally highest storey.
            covered_by_upper = any(
                other is not room and other['top'] > room['top'] + settings['tolerance'] and
                shape(other['footprint']).intersection(polygon).area > 0.25 * polygon.area
                for other in rooms)
            if covered_by_upper:
                continue
            heights = cap_heights(room, field)
            if max(heights, default=room['top']) > room['top'] + 12:
                continue
            candidates.append((room, heights))
        if not candidates:
            return None
        # Low eaves can fall below the human-clearance threshold of the
        # prismatic source space. Lift the complete roof field just enough to
        # preserve a usable cell while retaining the barrel-vault curvature.
        shift = max((room['bottom'] + settings['minimum_clear_height'] -
                     min(heights, default=room['top'])
                     for room, heights in candidates), default=0.0)
        if shift > settings['tolerance']:
            for facet in facets:
                facet['plane'][2] += shift
            field = IFC._Analytical_envelope_RoofField([
                {'footprint': f['footprint'], 'plane': f['plane']} for f in facets])
        selected = []
        for room, _ in candidates:
            heights = cap_heights(room, field)
            # Treat the clearance threshold as satisfied at modelling
            # tolerance.  A lifted roof often lands on the threshold to the
            # last floating-point bit, and rejecting it here would leave only
            # the crown cell shaped while its neighbouring roof cells remain
            # flat.
            if min(heights, default=room['top']) + settings['tolerance'] < room['bottom'] + settings['minimum_clear_height']:
                continue
            room['exterior_cap'] = True
            room['envelope_height_range'] = [min(heights), max(heights)]
            selected.append(room['id'])
        if not selected:
            return None
        return {'facets': facets, 'shaped_room_ids': selected,
                'config': {'drafting_grid': settings['drafting_grid'],
                           'minimum_cell_height': settings['minimum_clear_height'],
                           'minimum_fragment_area': 0.0001}}

    @staticmethod
    def _Simplified_filling_kind(ifc_type):
        if str(ifc_type).upper() in {'IFCWINDOW', 'IFCWINDOWSTANDARDCASE'}:
            return 'window'
        if str(ifc_type).upper() in {'IFCDOOR', 'IFCDOORSTANDARDCASE'}:
            return 'door'
        return None

    @staticmethod
    def _Simplified_resolve_openings(records, entities, context, membership):
        """Resolve missing filling links without altering room/host geometry.

        Use formal relationships, unique source element tags, and strong spatial
        correspondence. Curtain walls contribute only evidenced glazed panels;
        solid/spandrel panels remain opaque. Unfilled recesses are not through
        openings. Retain unresolved ordinary openings and expose review records.
        """
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import MultiPoint
        by_id = {r['id']: r for r in records}
        scope = {r.get('building') for r in records}
        children = context.get('children', {})
        tags = defaultdict(list)
        def text(e, i):
            return str(e.args[i] or '').strip() if e and len(e.args) > i else ''
        def tag(e):
            return text(e, 7).casefold()
        def scoped(i):
            parent = membership.get(i)
            return i in by_id or (parent is not None and parent[0] in scope)
        for e in entities.values():
            if (IFC._Simplified_filling_kind(e.type) or e.type == 'IFCCURTAINWALL') and tag(e):
                tags[tag(e)].append(e)
        def descendants(i):
            pending, seen = list(children.get(i, [])), {i}
            while pending:
                j = pending.pop()
                if j in seen:
                    continue
                seen.add(j)
                yield j
                pending.extend(children.get(j, []))
        def glazed(e):
            if IFC._Simplified_filling_kind(e.type) == 'window':
                return True
            if e.type not in {'IFCPLATE', 'IFCPLATESTANDARDCASE', 'IFCBUILDINGELEMENTPROXY'}:
                return False
            # Instance object type is more specific than the description (some
            # exporters label opaque infill as a generic glazed panel).
            specific = text(e, 4).casefold()
            general = ' '.join(text(e, i) for i in (2, 3)).casefold()
            materials = ' '.join(str(m.get('name', '')) for m in context.get('materials', {}).get(e.id, [])).casefold()
            if re.search(r'\b(?:solid|opaque|spandrel|insulated|blank)(?:\b|_)', specific.replace('_', ' ')):
                return False
            return bool(re.search(r'\b(?:glass|glaz\w*|window)\b', (specific+' '+materials+' '+general).replace('_', ' ')))
        def projected_pair(opening, candidate):
            # Compare areas in the opening's own plane, and reject remote
            # parallel elements. XY-only overlap would confuse stacked windows.
            a, b = np.asarray(opening['points'], float), np.asarray(candidate['points'], float)
            if len(a) < 3 or len(b) < 3:
                return None
            centre = a.mean(axis=0)
            _, _, axes = np.linalg.svd(a-centre, full_matrices=False)
            if len(axes) < 3:
                return None
            normal = axes[-1]
            da, db = (a-centre) @ normal, (b-centre) @ normal
            gap = max(0., float(da.min()-db.max()), float(db.min()-da.max()))
            if gap > 0.15:
                return None
            pa = MultiPoint((a-centre) @ axes[:2].T).convex_hull
            pb = MultiPoint((b-centre) @ axes[:2].T).convex_hull
            if min(pa.area, pb.area) <= 1e-8:
                return None
            area = pa.intersection(pb).area
            return area/pa.area, area/pb.area
        def note(r, action, **kwargs):
            review.append(dict(source=r['source'], step_id=r['id'], action=action, **kwargs))
        review, resolved, consumed = [], [], set()
        # Explicit fillings are authoritative and must not be inferred again.
        explicit = {r.get('fill_source') for r in records if r.get('fill_source') is not None}
        standalone = [r for r in records if IFC._Simplified_filling_kind(r['type']) and r['id'] not in explicit]
        for r in records:
            if r['type'] != 'IFCOPENINGELEMENT':
                continue
            e = entities.get(r['id'])
            if r.get('fill_type') in {'window', 'door'}:
                resolved.append(r)
                continue
            if any(text(e, i).upper() == 'RECESS' for i in (4, 8)):
                note(r, 'suppressed_recess')
                continue
            matches = [f for f in tags.get(tag(e), []) if scoped(f.id) or (membership.get(f.id) is None and text(e, 2) and text(e, 2).casefold() == text(f, 2).casefold())] if tag(e) else []
            # Tags can recur on multiple instances. A unique tag is accepted
            # only if names agree or the placed geometry corroborates the link.
            if len(matches) == 1:
                f = matches[0]
                pair = projected_pair(r, by_id[f.id]) if f.id in by_id else None
                same_name = bool(text(e, 2)) and text(e, 2).casefold() == text(f, 2).casefold()
                if not same_name and not (pair and pair[0] >= .7 and pair[1] >= .7):
                    matches = []
            if len(matches) == 1 and IFC._Simplified_filling_kind(matches[0].type):
                f = matches[0]
                kind = IFC._Simplified_filling_kind(f.type)
                resolved.append({**r, 'fill_type': kind, 'fill_source': f.id})
                consumed.add(f.id)
                note(r, 'matched_tag', kind=kind, filling_step_id=f.id)
                continue
            if len(matches) == 1 and matches[0].type == 'IFCCURTAINWALL':
                f = matches[0]
                panels = []
                for i in descendants(f.id):
                    panel, entity = by_id.get(i), entities.get(i)
                    if panel is None or entity is None or not glazed(entity):
                        continue
                    pair = projected_pair(r, panel)
                    # Do not introduce a panel extending substantially beyond
                    # this source opening; such cases need explicit review.
                    if pair and pair[1] >= .90 and pair[0] > 0.001:
                        panels.append(panel)
                if panels:
                    for panel in panels:
                        if panel['id'] not in consumed:
                            resolved.append({**panel, 'fill_type': 'window', 'fill_source': panel['id'],
                                             'reference_opening_source': r['source']})
                            consumed.add(panel['id'])
                    note(r, 'curtain_glazing_panels', curtain_step_id=f.id,
                         panel_step_ids=[p['id'] for p in panels])
                    continue
                # No proof of glazing: a curtain-wall label alone is not a
                # licence to turn the whole assembly into a transparent hole.
                note(r, 'review', reason='curtain_wall_without_matching_glazed_panel_geometry')
                continue
            candidates = []
            for candidate in standalone:
                if candidate.get('storey') != r.get('storey'):
                    continue
                if candidate['footprint'].distance(r['footprint']) > .15:
                    continue
                if min(candidate['z1'], r['z1']) <= max(candidate['z0'], r['z0']):
                    continue
                pair = projected_pair(r, candidate)
                if pair and min(pair) >= .80:
                    candidates.append(candidate)
            if len(candidates) == 1:
                f = candidates[0]
                kind = IFC._Simplified_filling_kind(f['type'])
                resolved.append({**r, 'fill_type': kind, 'fill_source': f['id']})
                consumed.add(f['id'])
                note(r, 'matched_geometry', kind=kind, filling_step_id=f['id'])
                continue
            description = ' '.join(text(e, i) for i in (2, 3)).casefold()
            if re.search(r'\b(?:door|window|curtain wall|glazing)\b', description) or candidates or matches:
                note(r, 'review', reason='unresolved_or_ambiguous_filling')
                # Do not export a known-ambiguous filled opening as an air
                # boundary. Preserve its source reference in the review report.
                continue
            resolved.append(r)
        resolved.extend(r for r in standalone if r['id'] not in consumed)
        return resolved, review

    @staticmethod
    def _Simplified_opening_evidence(records):
        """Return explicit opening/fill records for the simplified model."""
        from shapely.geometry import mapping
        openings, fill_types = [], {}
        for record in records:
            kind = IFC._Simplified_filling_kind(record.get('type')) or record.get('fill_type') or 'void'
            if record.get('type') != 'IFCOPENINGELEMENT' and not IFC._Simplified_filling_kind(record.get('type')) and kind not in {'window', 'door'}:
                continue
            points = record.get('points', [])
            if hasattr(points, 'tolist'):
                points = points.tolist()
            openings.append({'id': record['id'], 'source': record['source'],
                             'footprint': mapping(record['footprint']),
                             'points': points, 'bottom': record['z0'], 'top': record['z1'],
                             'evidence_method': 'simplified_source_geometry',
                             'source_parent_opening': record.get('reference_opening_source')})
            fill_types[str(record['id'])] = {
                'kind': kind,
                'source': record.get('fill_source') or record['source']}
        return openings, fill_types

    @staticmethod
    def _Analytical_offset_aperture_face(face, offset, tolerance):
        """Offset a projected aperture toward its host-face interior."""
        from topologicpy.Face import Face
        from topologicpy.Topology import Topology
        result = Face.ByOffset(face, offset=offset, smooth=False,
                               tolerance=tolerance, silent=True)
        if Topology.IsInstance(result, 'Face'):
            return [result]
        if Topology.IsInstance(result, 'Cluster'):
            return [f for f in Topology.Faces(result) if Topology.IsInstance(f, 'Face')]
        return []

    @staticmethod
    def _Simplified_convex_reassign(candidates, height, settings):
        """Preserve usable concave rooms; reassign narrow pieces along source axes."""
        import shapely
        from shapely.ops import unary_union
        from collections import defaultdict
        tolerance = settings['tolerance']
        radius = max(0., settings['minimum_clear_width']/2-tolerance)
        groups = defaultdict(list)
        sources = {}
        for source,p in candidates:
            groups[source.get('source',source.get('id'))].append(p)
            sources[source.get('source',source.get('id'))] = source
        def source_key(source):
            return source.get('source', source.get('id'))
        pieces=[]
        for identity,polygons in groups.items():
            for polygon in IFC._Analytical_evidence_polygons(unary_union(polygons)):
                # Concavity does not imply an unusable room. In particular,
                # triangulating an L-shaped room can transfer one triangle to
                # its neighbour and invent a diagonal partition.
                if IFC._Simplified_occupiable(polygon, height, settings):
                    pieces.append([sources[identity], polygon])
                    continue
                from math import atan2, degrees
                from shapely.affinity import rotate
                from shapely.geometry import box
                coords = list(polygon.exterior.coords)
                a, b = max(zip(coords, coords[1:]),
                           key=lambda edge: (edge[1][0]-edge[0][0])**2 +
                                            (edge[1][1]-edge[0][1])**2)
                angle = degrees(atan2(b[1]-a[1], b[0]-a[0]))
                aligned = rotate(polygon, -angle, origin=(0, 0))
                levels = sorted({y for ring in [aligned.exterior, *aligned.interiors]
                                 for x, y in ring.coords})
                columns = sorted({x for ring in [aligned.exterior, *aligned.interiors]
                                  for x, y in ring.coords})
                triangles = []
                for low, high in zip(levels, levels[1:]):
                    for left, right in zip(columns, columns[1:]):
                        strip = _ifc_trace_intersection(aligned, box(left, low, right, high), '_Simplified_convex_reassign:5960')
                        triangles.extend(rotate(part, angle, origin=(0, 0))
                                         for part in IFC._Analytical_evidence_polygons(strip))
                # Merge adjacent strips where their union remains convex.
                # New cuts follow a source boundary axis, never a triangulation
                # diagonal. Existing oblique source edges remain untouched.
                changed=True
                while changed:
                    changed=False
                    for i,a in enumerate(triangles):
                        for j in range(i+1,len(triangles)):
                            b=triangles[j]
                            if _ifc_trace_intersection(a.boundary, b.boundary, '_Simplified_convex_reassign:5972').length <= tolerance:continue
                            merged=a.union(b)
                            if merged.geom_type=='Polygon' and merged.convex_hull.area-merged.area <= tolerance**2:
                                triangles[i]=merged;triangles.pop(j);changed=True;break
                        if changed:break
                pieces.extend([sources[identity],p] for p in triangles)
        before=unary_union([p for _,p in pieces])
        microscopic_debris = []
        def usable(p):
            return IFC._Simplified_occupiable(p,height,settings)
        # A room's main convex regions remain. Only its narrow appendages move.
        while True:
            bad=sorted([item for item in pieces if not usable(item[1])],key=lambda x:x[1].area)
            if not bad:break
            progressed=False
            for item in bad:
                # A long narrow fragment can run past several rooms. Split it
                # at existing neighbour wall endpoints before choosing its owner;
                # otherwise one slightly longer total contact claims the whole strip.
                x0, y0, x1, y1 = item[1].bounds
                dx, dy = x1-x0, y1-y0
                short, long = min(dx, dy), max(dx, dy)
                if (short < settings['minimum_clear_width'] and
                        long > max(3 * short, settings['minimum_clear_width'])):
                    vertical = dy > dx
                    low, high = (y0, y1) if vertical else (x0, x1)
                    levels = set()
                    for other in pieces:
                        if other is item:
                            continue
                        contact = _ifc_trace_intersection(item[1].boundary, other[1].boundary, '_Simplified_convex_reassign:6002')
                        if contact.length <= tolerance:
                            continue
                        levels.update(point[1 if vertical else 0]
                                      for line in shapely.get_parts(contact)
                                      if line.geom_type == 'LineString'
                                      for point in (line.coords[0], line.coords[-1]))
                    cuts = sorted(level for level in levels
                                  if low + short / 2 < level < high - short / 2)
                    cuts = [level for i, level in enumerate(cuts)
                            if i == 0 or level - cuts[i-1] > tolerance]
                    if 0 < len(cuts) <= 30:
                        from shapely.geometry import box
                        fragments = []
                        for start, end in zip([low, *cuts], [*cuts, high]):
                            region = (box(x0-1, start, x1+1, end) if vertical else
                                      box(start, y0-1, end, y1+1))
                            fragments.extend(IFC._Analytical_evidence_polygons(
                                _ifc_trace_intersection(item[1], region, '_Simplified_convex_reassign:6020')))
                        if (len(fragments) > 1 and
                                abs(sum(p.area for p in fragments)-item[1].area)
                                <= max(tolerance**2, item[1].area*1e-8)):
                            pieces.remove(item)
                            pieces.extend([item[0], p] for p in fragments)
                            progressed = True
                            break
                choices=[]
                for other in pieces:
                    if other is item:continue
                    shared=_ifc_trace_intersection(item[1].boundary, other[1].boundary, '_Simplified_convex_reassign:6031').length
                    if shared<=tolerance:continue
                    merged=item[1].union(other[1])
                    if merged.geom_type!='Polygon':continue
                    # Among occupiable merges, prefer the longest shared
                    # wall; the source identity breaks equal-length ties.
                    same_source = source_key(item[0]) == source_key(other[0])
                    choices.append((usable(merged), shared, same_source,
                                    usable(other[1]), other[1].area, other, merged))
                if choices:
                    *_,target,merged=max(choices,key=lambda c:c[:5])
                    target[1]=merged;pieces.remove(item);progressed=True;break
            if not progressed:
                # Point contacts cannot support a room merge. Remove only a
                # microscopic orphan adjacent to substantial retained space.
                # This avoids inventing a bridge or an unsupported partition.
                debris = next((item for item in bad
                               if item[1].area < .1 and
                               any(other is not item and other[1].area >= .1 and
                                   item[1].distance(other[1]) <= .05
                                   for other in pieces)), None)
                if debris is None:
                    # A larger isolated piece has no evidenced merge. Retain
                    # it as an independent room fragment rather than fail.
                    break
                microscopic_debris.append(debris[1])
                pieces.remove(debris)
        groups=defaultdict(list)
        for source,p in pieces:groups[source.get('source',source.get('id'))].append(p)
        result=[]
        for identity,polygons in groups.items():
            for p in IFC._Analytical_evidence_polygons(unary_union(polygons)):
                result.append([sources[identity],p.simplify(0)])
        after=unary_union([p for _,p in result])
        unexplained = before.symmetric_difference(after)
        if microscopic_debris:
            unexplained = unexplained.difference(unary_union(microscopic_debris))
        if unexplained.area > max(tolerance**2,before.area*1e-8):
            raise ValueError('Convex fragment cleanup lost interior coverage')
        return result

    @staticmethod
    def _Simplified_vertical_coverage(rooms, records, context, settings):
        """Close unsupported vertical shafts between adjacent occupied bands.

        A frequent IFC authoring pattern is a lower-storey ``IfcSpace`` whose
        geometry spans the next floor while the upper-storey spaces are drawn
        around it.  Trimming every room to a common storey prism then exposes
        the lower room's ceiling as an open shaft.  Where the source contains
        no explicit void/outdoor space, assign that missing footprint to the
        nearest upper room instead.
        """
        from collections import defaultdict
        from shapely.geometry import Polygon, shape, mapping
        from shapely.ops import unary_union

        tolerance = settings['tolerance']
        config = IFC._Analytical_model_Config(
            role_overrides=settings['role_overrides'])
        by_band = defaultdict(list)
        for room in rooms:
            if room.get('roof_space'):
                continue
            by_band[(round(float(room['bottom']), 6),
                     round(float(room['top']), 6))].append(room)
        bands = sorted(by_band, key=lambda key: (key[0], key[1]))
        for lower_key, upper_key in zip(bands, bands[1:]):
            lower_top = lower_key[1]
            upper_bottom = upper_key[0]
            if abs(lower_top - upper_bottom) > max(tolerance, .01):
                continue
            lower = by_band[lower_key]
            upper = by_band[upper_key]
            lower_domain = unary_union([shape(r['footprint']) for r in lower])
            upper_domain = unary_union([shape(r['footprint']) for r in upper])
            missing = lower_domain.difference(upper_domain)
            if missing.is_empty or missing.area <= tolerance ** 2:
                continue
            # Only fill a gap supported by a source space that genuinely spans
            # the interface. Explicit void/outdoor/service spaces remain open.
            spanning = []
            spanning_sources = []
            protected_voids = []
            for source in records:
                if source.get('type') != 'IFCSPACE':
                    continue
                # A roof/attic record many metres above this interface must
                # not preserve a pinhole in the floor below it.  Protect only
                # an explicit void whose vertical span actually crosses the
                # interface being repaired.
                if source.get('z1', 0) <= upper_bottom - .05 or source.get('z0', 0) >= upper_bottom + .05:
                    continue
                role, _ = IFC._Analytical_semantics_role(source, context, config)
                label = (str(source.get('name', '')) + ' ' +
                         str(source.get('long_name', ''))).upper()
                if label.startswith('AREA:'):
                    continue
                explicitly_open = role in {'outdoor', 'void', 'roof', 'plenum',
                                           'shaft', 'inaccessible', 'area_measurement'}
                if explicitly_open or any(word in label for word in
                                          ('VOID', 'SHAFT', 'INACCESSIBLE',
                                           'CEILING VOID')):
                    if source.get('footprint') is not None:
                        protected_voids.append(source['footprint'])
                    continue
                if source.get('z1', 0) <= upper_bottom + .05:
                    continue
                part = missing.intersection(source['footprint'])
                if not part.is_empty and part.area > tolerance ** 2:
                    if (source['z0'] < upper_bottom - .05 and
                            not label.startswith('AREA:')):
                        spanning_sources.append((source, part))
                    else:
                        spanning.append(part)
            # Keep a lower-storey IFC space that spans this interface as its
            # own upper-band cell. Never transfer its entire footprint to an
            # unrelated upstairs room merely because that room has a long edge.
            claimed = []
            for source, part in sorted(spanning_sources,
                                       key=lambda entry: entry[1].area):
                unclaimed = part.difference(unary_union(claimed)) if claimed else part
                for piece in IFC._Analytical_evidence_polygons(unclaimed):
                    if piece.area < .1 or not IFC._Simplified_occupiable(
                            piece, upper_key[1]-upper_key[0], settings):
                        spanning.append(piece)
                        continue
                    room = dict(id=f'simplified-span-{len(rooms)}',
                                name=source.get('name') or source['source'],
                                source_space_id=source['source'],
                                storey=upper[0]['storey'],
                                footprint=mapping(piece),
                                bottom=upper_key[0], top=upper_key[1],
                                inferred=False, spanning_source=True)
                    rooms.append(room)
                    upper.append(room)
                    claimed.append(piece)
            # The lower storey may extend well beyond the upper storey.
            # That is not evidence of upper-floor rooms. Close only small
            # interior pinholes without explicit spanning-space support.
            protected = unary_union(protected_voids) if protected_voids else None
            fallback = missing if protected is None else missing.difference(protected)
            if claimed:
                fallback = fallback.difference(unary_union(claimed))
            for small_gap in IFC._Analytical_evidence_polygons(fallback):
                if tolerance ** 2 < small_gap.area < .1:
                    spanning.append(small_gap)
            if not spanning:
                continue
            fill = unary_union(spanning)
            for piece in IFC._Analytical_evidence_polygons(fill):
                choices = []
                for target in upper:
                    target_shape = shape(target['footprint'])
                    shared = target_shape.boundary.intersection(piece.boundary).length
                    overlap = target_shape.intersection(piece).area
                    distance = target_shape.distance(piece)
                    choices.append((shared > tolerance, shared, overlap,
                                    -distance, -target_shape.area, target, target_shape))
                if not choices:
                    continue
                *_, target, target_shape = max(choices, key=lambda item: item[:5])
                merged = target_shape.union(piece).buffer(0)
                # Small rings here are numerical remnants of overlapping IFC
                # space footprints, not intended shafts. Preserve only a
                # genuinely large explicit void.
                cleaned_parts = []
                for polygon in IFC._Analytical_evidence_polygons(merged):
                    holes = [list(ring.coords) for ring in polygon.interiors
                             if Polygon(ring).area >= .1]
                    cleaned_parts.append(Polygon(polygon.exterior.coords, holes))
                merged = unary_union(cleaned_parts) if cleaned_parts else merged
                target['footprint'] = mapping(merged)

        # A second closure pass catches numerical pinholes left where several
        # independently authored upper-space footprints meet.  These strips
        # are not meaningful shafts.  Only an explicitly authored void is
        # protected; every other residual is assigned to its nearest upper
        # neighbour so a lower room can never acquire an exterior ceiling.
        for lower_key, upper_key in zip(bands, bands[1:]):
            if abs(lower_key[1] - upper_key[0]) > max(tolerance, .01):
                continue
            lower = by_band[lower_key]
            upper = by_band[upper_key]
            residual = unary_union([shape(r['footprint']) for r in lower]).difference(
                unary_union([shape(r['footprint']) for r in upper]))
            if residual.is_empty or residual.area <= tolerance ** 2:
                continue
            protected_voids = []
            for source in records:
                if source.get('type') != 'IFCSPACE':
                    continue
                if source.get('z1', 0) <= upper_key[0] - .05 or source.get('z0', 0) >= upper_key[0] + .05:
                    continue
                role, _ = IFC._Analytical_semantics_role(source, context, config)
                label = (str(source.get('name', '')) + ' ' +
                         str(source.get('long_name', ''))).upper()
                if role in {'outdoor', 'void', 'roof', 'plenum', 'shaft',
                            'inaccessible', 'area_measurement'} or any(
                                word in label for word in
                                ('VOID', 'SHAFT', 'INACCESSIBLE', 'CEILING VOID')):
                    if source.get('footprint') is not None:
                        protected_voids.append(source['footprint'])
            if protected_voids:
                residual = residual.difference(unary_union(protected_voids))
            if residual.is_empty or residual.area <= tolerance ** 2:
                continue
            for piece in IFC._Analytical_evidence_polygons(residual):
                # This pass repairs numerical pinholes, not missing upper
                # storeys or atria spanning substantial floor area.
                if piece.area >= .1:
                    continue
                target = max(upper, key=lambda r: (
                    shape(r['footprint']).boundary.intersection(piece.boundary).length > tolerance,
                    shape(r['footprint']).boundary.intersection(piece.boundary).length,
                    -shape(r['footprint']).distance(piece),
                    shape(r['footprint']).area))
                target['footprint'] = mapping(
                    shape(target['footprint']).union(piece).buffer(0))
        return rooms

    @staticmethod
    def _Simplified_axis_regularize(rooms, settings):
        """Replace oblique internal cuts with a small, building-axis grid.

        IFC room footprints frequently contain a diagonal remnant of a wall
        junction.  Keeping that edge creates a diagonal analytical partition,
        and it is especially undesirable when the same remnant is exposed at
        several storeys.  This pass keeps the union of each floor band fixed,
        but partitions it with vertical and horizontal lines in the dominant
        building orientation.  The resulting boundaries are therefore either
        axis aligned or a short stair-step approximation of the source edge.
        """
        import math
        from collections import defaultdict
        from shapely.affinity import rotate
        from shapely.geometry import LineString, mapping, shape
        from shapely.ops import polygonize, unary_union

        if not rooms:
            return rooms
        tolerance = settings.get('tolerance', 1e-5)
        grid = max(float(settings.get('drafting_grid', .01)), tolerance * 10.0)

        # Estimate the principal orientation from all room edges.  Angles are
        # reduced modulo 90 degrees so the two orthogonal axes share one vote.
        votes = defaultdict(float)
        diagonal = 0.0
        total = 0.0
        for room in rooms:
            if room.get('roof_space'):
                continue
            polygon = shape(room['footprint'])
            for part in IFC._Analytical_evidence_polygons(polygon):
                rings = [part.exterior, *part.interiors]
                for ring in rings:
                    points = list(ring.coords)
                    for a, b in zip(points, points[1:]):
                        dx, dy = b[0] - a[0], b[1] - a[1]
                        length = math.hypot(dx, dy)
                        if length <= tolerance:
                            continue
                        total += length
                        angle = math.degrees(math.atan2(dy, dx)) % 90.0
                        votes[round(angle) % 90] += length
                        if abs(dx) > tolerance and abs(dy) > tolerance:
                            diagonal += length
        if not votes or total <= tolerance or diagonal / total < .03:
            return rooms
        angle = float(max(votes, key=votes.get))
        # A nearly axis-aligned model needs no rotation.  Keeping this explicit
        # avoids introducing floating point noise into an otherwise clean plan.
        if abs(angle) < .25 or abs(angle - 90.0) < .25:
            angle = 0.0

        bands = defaultdict(list)
        for room in rooms:
            if room.get('roof_space'):
                continue
            bands[(room['bottom'], room['top'], room.get('storey'))].append(room)

        for _, members in sorted(bands.items(), key=lambda item: item[0]):
            original = [shape(room['footprint']) for room in members]
            domain = unary_union(original)
            if domain.is_empty or domain.area <= tolerance ** 2:
                continue
            rotated = [rotate(p, -angle, origin=(0, 0)) for p in original]
            rotated_domain = rotate(domain, -angle, origin=(0, 0))
            minx, miny, maxx, maxy = rotated_domain.bounds
            # Coordinates are taken from the source vertices, rather than a
            # dense raster.  This keeps the stair-step simple and prevents a
            # performance regression on large IFC files.
            xs, ys = set(), set()
            for polygon in rotated:
                for part in IFC._Analytical_evidence_polygons(polygon):
                    rings = [part.exterior, *part.interiors]
                    for ring in rings:
                        for x, y in ring.coords:
                            xs.add(round(x / grid) * grid)
                            ys.add(round(y / grid) * grid)
            xs = sorted(x for x in xs if minx + tolerance < x < maxx - tolerance)
            ys = sorted(y for y in ys if miny + tolerance < y < maxy - tolerance)
            if not xs or not ys or len(xs) * len(ys) > 2500:
                continue
            extent = max(maxx - minx, maxy - miny, 1.0) + 2.0 * grid
            linework = [rotated_domain.boundary]
            for x in xs:
                linework.append(LineString([(x, miny - extent), (x, maxy + extent)]))
            for y in ys:
                linework.append(LineString([(minx - extent, y), (maxx + extent, y)]))
            atoms = [p for p in polygonize(unary_union(linework))
                     if rotated_domain.covers(p.representative_point()) and
                     p.intersection(rotated_domain).area > tolerance ** 2]
            if not atoms:
                continue
            assigned = defaultdict(list)
            for atom in atoms:
                overlaps = [atom.intersection(p).area for p in rotated]
                owner = max(range(len(rotated)), key=lambda i: overlaps[i])
                if overlaps[owner] <= tolerance ** 2:
                    continue
                assigned[owner].append(atom)
            if len(assigned) != len(members):
                # Never discard a usable source room merely to regularise a
                # boundary.  The caller retains the original band in this case.
                continue
            rebuilt = []
            for index, room in enumerate(members):
                polygon = unary_union(assigned[index])
                polygon = rotate(polygon, angle, origin=(0, 0)).buffer(0)
                if polygon.is_empty or polygon.area <= tolerance ** 2:
                    rebuilt = []
                    break
                rebuilt.append((room, polygon))
            if not rebuilt:
                continue
            rebuilt_domain = unary_union([p for _, p in rebuilt])
            if rebuilt_domain.symmetric_difference(domain).area > max(
                    tolerance ** 2, domain.area * 1e-7):
                continue
            for room, polygon in rebuilt:
                room['footprint'] = mapping(polygon)
        return rooms

    @staticmethod
    def _Simplified_grid_partition(rooms, settings, grid, bridge_gaps=False):
        """Redraw all floors on one building-oriented grid without losing room labels."""
        import math
        import numpy as np
        import shapely
        from shapely.errors import GEOSException
        from collections import defaultdict
        from shapely.geometry import shape, mapping
        from shapely.affinity import rotate
        from shapely.ops import unary_union
        votes = defaultdict(float)
        for room in rooms:
            for p in IFC._Analytical_evidence_polygons(shape(room['footprint'])):
                points = list(p.exterior.coords)
                for a,b in zip(points,points[1:]):
                    angle = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0])) % 90
                    votes[round(angle) % 90] += math.dist(a,b)
        angle = max(votes, key=votes.get) if votes else 0
        bands = defaultdict(list)
        for room in rooms:
            bands[room['bottom'],room['top'],room['storey']].append(room)
        output = []
        for (bottom,top,storey), members in sorted(bands.items()):
            polygons = [rotate(shape(r['footprint']), -angle, origin=(0,0)) for r in members]
            original_domain=unary_union(polygons)
            bounds = original_domain.bounds
            xs = np.arange(math.floor(bounds[0]/grid), math.ceil(bounds[2]/grid))*grid
            ys = np.arange(math.floor(bounds[1]/grid), math.ceil(bounds[3]/grid))*grid
            xx,yy = np.meshgrid(xs,ys)
            xx,yy = xx.ravel(), yy.ravel()
            labels = np.full(len(xx), -1, dtype=int)
            for index in sorted(range(len(members)), key=lambda i: (polygons[i].area,members[i]['id'])):
                inside = shapely.intersects_xy(polygons[index],xx+grid/2,yy+grid/2)
                labels[inside & (labels<0)] = index
            closing_radius=0.
            protected=[]
            if bridge_gaps:
                # Only fill bounded inter-room gaps. Never replace an entire
                # disconnected storey with its convex hull or bounding box.
                from scipy.ndimage import distance_transform_edt, label as label_components
                from collections import Counter
                from shapely.geometry import Polygon
                domain=original_domain
                closing_radius=min(.5,max(2*grid,settings['simplification']))
                closed=domain.buffer(closing_radius,join_style=2).buffer(-closing_radius,join_style=2)
                protected=[Polygon(ring) for part in IFC._Analytical_evidence_polygons(domain)
                           for ring in part.interiors if Polygon(ring).area>=.1]
                if protected:closed=closed.difference(unary_union(protected))
                mask=shapely.intersects_xy(closed,xx+grid/2,yy+grid/2)
                missing=(labels<0)&mask
                if missing.any() and (labels>=0).any():
                    image=labels.reshape(len(ys),len(xs))
                    nearest=distance_transform_edt(image<0,return_distances=False,return_indices=True)
                    sources=image[tuple(nearest)].ravel()
                    original_labels = image.copy()
                    labels[missing]=sources[missing]
                    # Correct only small, unambiguous gap components. Broad
                    # changes to the nearest-room raster can consume real
                    # rooms, so retain its assignments for larger gaps.
                    components, component_count = label_components(
                        missing.reshape(len(ys), len(xs)))
                    for component in range(1, component_count + 1):
                        mask = components == component
                        if mask.sum() * grid * grid > 1.0:
                            continue
                        adjacent = []
                        for neighbour, edge in (
                            (original_labels[:-1, :], mask[1:, :]),
                            (original_labels[1:, :], mask[:-1, :]),
                            (original_labels[:, :-1], mask[:, 1:]),
                            (original_labels[:, 1:], mask[:, :-1])):
                            adjacent.extend(neighbour[edge & (neighbour >= 0)].tolist())
                        counts = Counter(adjacent)
                        if len(counts) < 2:
                            continue
                        ranked = counts.most_common()
                        if ranked[0][1] > 1.5 * ranked[1][1]:
                            image[mask] = ranked[0][0]
            rectangles=defaultdict(list)
            active={}
            for row_index,row in enumerate(labels.reshape(len(ys),len(xs))):
                cuts=np.r_[0,np.flatnonzero(np.diff(row))+1,len(xs)]
                current={}
                for left,right in zip(cuts,cuts[1:]):
                    label=int(row[left])
                    if label<0:continue
                    key=(label,int(left),int(right))
                    rectangle=active.get(key,[xs[left],ys[row_index],xs[right-1]+grid,ys[row_index]+grid])
                    rectangle[3]=ys[row_index]+grid
                    current[key]=rectangle
                for key,rectangle in active.items():
                    if key not in current:rectangles[key[0]].append(rectangle)
                active=current
            for key,rectangle in active.items():rectangles[key[0]].append(rectangle)
            pieces=[]
            for index,room in enumerate(members):
                if not rectangles[index]:
                    continue
                boxes=shapely.box(*np.asarray(rectangles[index]).T)
                polygon=shapely.union_all(boxes,grid_size=grid).simplify(0)
                if protected:polygon=polygon.difference(unary_union(protected))
                for part in IFC._Analytical_evidence_polygons(polygon):
                    pieces.append([room,part])
            # Retrying on a coarse grid may erase a corner room or cut a
            # facade recess. Compare against the original occupied envelope;
            # interior wall-gap additions are allowed, but large losses at
            # the exterior are not.
            rebuilt_domain = unary_union([p for _, p in pieces]) if pieces else shapely.GeometryCollection()
            exterior_loss = original_domain.difference(rebuilt_domain)
            exterior_boundary = unary_union([part.exterior for part in IFC._Analytical_evidence_polygons(original_domain)])
            exterior_loss = exterior_loss.intersection(exterior_boundary.buffer(max(grid, settings['tolerance'] * 10)))
            allowed_exterior_loss = max(0.5, original_domain.area * 0.02)
            if grid >= 0.4 - settings['tolerance']:
                # Only the last, coarsest retry may accept a slightly larger
                # local edge loss; cell closure and ownership are still checked.
                allowed_exterior_loss = max(allowed_exterior_loss,
                                            min(0.75, original_domain.area * 0.04))
            if exterior_loss.area > allowed_exterior_loss:
                raise ValueError(
                    f'Grid redrawing would substantially alter the source exterior boundary: '
                    f'loss={exterior_loss.area:.3f}, domain={original_domain.area:.3f}, '
                    f'grid={grid:.3f}')
            pieces=IFC._Simplified_convex_reassign(pieces,top-bottom,settings)
            for room,p in pieces:
                if bridge_gaps:p=shapely.set_precision(p,grid)
                # Gap area is diagnostic only. Independently rotated and
                # snapped rings can make GEOS reject a difference even when
                # the accepted room partition and its exterior are valid.
                gap_area_unavailable = False
                try:
                    gap_area = float(p.difference(original_domain).area)
                except GEOSException:
                    try:
                        gap_area = float(shapely.difference(
                            shapely.make_valid(p),
                            shapely.make_valid(original_domain),
                            grid_size=grid).area)
                    except GEOSException:
                        gap_area = 0.0
                        gap_area_unavailable = True
                output.append(dict(room,id=f"{room['id']}:grid{len(output)}",
                    footprint=mapping(rotate(p,angle,origin=(0,0))),
                    gap_fill_area_m2=gap_area,
                    gap_fill_area_unavailable=gap_area_unavailable,
                    coarse_exterior_loss_m2=float(exterior_loss.area) if
                        exterior_loss.area > max(0.5, original_domain.area * 0.02) else 0.0,
                    gap_closing_radius_m=closing_radius))
        expected={r['source_space_id'] for r in rooms}
        represented={r['source_space_id'] for r in output}
        if len(represented)<.95*len(expected):
            raise ValueError('Grid redrawing would discard too many usable room identities')
        return output

    @staticmethod
    def _Simplified_component_collection(topology,tolerance):
        """Retain genuine connected CellComplexes without inventing bridges."""
        from topologicpy.Topology import Topology
        from topologicpy.Cluster import Cluster
        from topologicpy.Core import Core
        grouped=IFC._Analytical_native_cell_collection(Topology.Cells(topology))
        pending=[grouped];parts=[]
        while pending:
            part=pending.pop()
            if Topology.IsInstance(part,'CellComplex'):
                parts.append(part)
            elif Topology.IsInstance(part,'Cell'):
                complex=Core.CellComplex.ByCells([part],tolerance=tolerance)
                if not Topology.IsInstance(complex,'CellComplex'):
                    raise ValueError('A disconnected closed cell could not be retained as a CellComplex')
                parts.append(complex)
            elif Topology.IsInstance(part,'Cluster'):
                pending.extend(reversed(Cluster.Topologies(part)))
            else:
                raise ValueError('Disconnected partition contains an unsupported native topology')
        if not parts:raise ValueError('No closed spatial components could be retained')
        return parts[0] if len(parts)==1 else Cluster.ByTopologies(parts)

    @staticmethod
    def _Simplified_building(records, context, settings, progress=None, opening_records=None):
        from shapely.geometry import shape, mapping, box
        from shapely.ops import unary_union
        from shapely.errors import GEOSException
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.Core import Core
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Edge import Edge
        from copy import deepcopy
        failures, base_rooms, excluded = [], None, []
        best_disconnected=None
        roof_shape_applied = False
        roof_fit_rejection = None
        base_floor_rooms = None
        roof_rooms = []
        has_spaces = any(r['type']=='IFCSPACE' for r in records)
        role_config = IFC._Analytical_model_Config(role_overrides=settings['role_overrides'])
        protected_voids = []
        for source in records:
            if source.get('type') != 'IFCSPACE' or source.get('footprint') is None:
                continue
            role, _ = IFC._Analytical_semantics_role(source, context, role_config)
            label = (str(source.get('name', '')) + ' ' +
                     str(source.get('long_name', ''))).upper()
            if (role in {'void', 'shaft', 'outdoor', 'inaccessible'} or
                    any(word in label for word in ('VOID', 'SHAFT', 'INACCESSIBLE'))):
                protected_voids.append((source['z0'], source['z1'], source['footprint']))
        for attempt in range(4 if has_spaces else 5):
            roof_shape_applied=False
            roof_fit_rejection = None
            try:
                if attempt < 4:
                    if base_rooms is None:
                        base_floor_rooms, excluded = IFC._Simplified_layout(records, context, settings, 1)
                        # Roof spaces are a separate last pass. They are not
                        # allowed to alter the ordinary floor partition.
                        roof_rooms = IFC._Simplified_roof_layout(
                            records, context, settings, base_floor_rooms)
                        rooms = base_floor_rooms + roof_rooms
                    else:
                        floor_rooms = IFC._Simplified_grid_partition(
                            base_floor_rooms, settings,
                            max(.1,settings['drafting_grid']*2)*2**(attempt-1),bridge_gaps=True)
                        if attempt >= 3:
                            floor_rooms = IFC._Simplified_cleanup_resulting_rooms(
                                floor_rooms, records, settings, max_merges=3)
                        # Keep the roof layer independent of floor retries so
                        # a coarse floor grid cannot erase or subdivide it.
                        rooms = floor_rooms + roof_rooms
                    if base_rooms is None:
                        base_rooms = rooms
                else:
                    if base_rooms is None:
                        raise ValueError('No usable spatial layout for coarse reconstruction')
                    floor_bands = sorted({(r['bottom'], r['top'], r['storey']) for r in base_floor_rooms})
                    rooms = [dict(base_floor_rooms[0], id=f'simplified-storey-{i}', name=f'Simplified storey {i+1}',
                                  footprint=mapping(unary_union([shape(r['footprint']) for r in base_rooms
                                      if (r['bottom'],r['top'],r['storey'])==(low,high,storey) and not r.get('roof_space')])) ,
                                  bottom=low, top=high, storey=storey,
                                  source_space_id=f'merged-storey-{storey}')
                             for i,(low,high,storey) in enumerate(floor_bands)] + roof_rooms
                # Apply the common-wire cleanup to every floor band, including
                # roof spaces, before constructing any native 3D prisms.
                from topologicpy._SimplifiedNetwork import regularize
                rooms = regularize(rooms, settings, protected_voids)
                # Preserve every disconnected footprint component as a closed
                # prism rather than discarding the whole first layout. This
                # applies only where the native method cannot extrude a
                # MultiPolygon as a single cell.
                split_rooms = []
                for room in rooms:
                    footprint = shape(room['footprint'])
                    if footprint.geom_type == 'Polygon':
                        split_rooms.append(room)
                        continue
                    components = IFC._Analytical_evidence_polygons(footprint)
                    if not components or sum(p.area for p in components) < footprint.area - settings['tolerance']**2:
                        raise ValueError('A disconnected footprint cannot be represented by closed cells')
                    for component_index, component in enumerate(components):
                        split_rooms.append(dict(room,
                            id=f"{room['id']}:component{component_index+1}",
                            footprint=mapping(component), area=component.area))
                rooms = split_rooms
                # Preserve small isolated source rooms when every geometrically
                # evidenced shared-wall merge is impossible. A native prism and
                # final shared-cell validation must still succeed.
                small_isolated = [r for r in rooms if not IFC._Simplified_occupiable(
                    shape(r['footprint']), r['top']-r['bottom'], settings)]
                if any(shape(r['footprint']).area > 2.5 for r in small_isolated):
                    raise ValueError('Fragment reassignment left an unoccupiable room')
                if progress:
                    progress('simplified_assemble', attempt=attempt+1, cells=len(rooms))
                roof_envelope = IFC._Simplified_roof_envelope(records, rooms, settings)
                if roof_envelope:
                    # Keep the drafted room footprints, but node roof-plane
                    # intersections without rounding them to the drafting grid.
                    # Try the established assembly path only if the precise
                    # path fails; neither candidate may contain warped rings.
                    roof_errors = []
                    for exact in (True, False):
                        candidate_envelope = deepcopy(roof_envelope)
                        candidate_envelope['config']['exact_roof_noding'] = exact
                        sewing_tolerance = (min(settings['tolerance'], 1e-5)
                            if exact else max(settings['tolerance'], settings['drafting_grid']))
                        try:
                            candidate = IFC._Analytical_piecewise_shaped_complex(
                                rooms, candidate_envelope, sewing_tolerance, progress)
                            IFC._Analytical_validate_polygon_planarity(candidate)
                            # Optional optimization only: the already successful
                            # shaped roof remains the fallback, not a flat prism.
                            if exact and any(Edge.Length(e, mantissa=10) < 0.002
                                             for e in Topology.Edges(candidate)):
                                try:
                                    refined_envelope = deepcopy(candidate_envelope)
                                    refined_envelope['config']['reconcile_short_roof_seams'] = True
                                    refined = IFC._Analytical_piecewise_shaped_complex(
                                        rooms, refined_envelope, sewing_tolerance, progress)
                                    before, after = IFC._Analytical_verify_short_roof_candidate(
                                        candidate, refined, rooms, settings['tolerance'])
                                    candidate, candidate_envelope = refined, refined_envelope
                                    if progress:
                                        progress('short_roof_seams_accepted', before=before, after=after)
                                except Exception as exc:
                                    if progress:
                                        progress('short_roof_seams_retained', reason=str(exc))
                            topology = candidate
                            roof_envelope = candidate_envelope
                            roof_shape_applied = True
                            break
                        except (ValueError, RuntimeError, GEOSException) as exc:
                            roof_errors.append(('precise' if exact else 'legacy') + ': ' + str(exc))
                            if progress:
                                progress('simplified_roof_retry', exact_noding=exact,
                                         reason=str(exc))
                    if not roof_shape_applied:
                        roof_fit_rejection = '; '.join(roof_errors)
                        # Keep the existing regularised-prism fallback rather
                        # than publish a shaped roof with invalid export rings.
                        roof_envelope = None
                if not roof_envelope:
                    prisms = [IFC._Analytical_redraw_prism(shape(r['footprint']), r['bottom'], r['top'], settings['tolerance']) for r in rooms]
                    # OCC's CellsBuilder is sensitive to a large mixture of
                    # coincident floor and roof solids.  Sewing every prism in
                    # one native operation can terminate the Python process
                    # with a C++ exception instead of raising Python's
                    # ``RuntimeError``.  Assemble one vertical band at a
                    # time, then add roof cells last.  Each operation is
                    # smaller, and every intermediate result is already a
                    # valid collection of closed cells.
                    bands = {}
                    for index, room in enumerate(rooms):
                        if room.get('roof_space'):
                            continue
                        key = (room['bottom'], room['top'], room.get('storey'))
                        bands.setdefault(key, []).append(prisms[index])
                    roof_prisms = [prisms[index] for index, room in enumerate(rooms)
                                   if room.get('roof_space')]
                    topology = None
                    for key in sorted(bands):
                        group = bands[key]
                        if topology is None:
                            topology = group[0] if len(group) == 1 else \
                                IFC._Analytical_redraw_sew_cells(group, settings['tolerance'])
                        else:
                            existing = [topology] if Topology.IsInstance(topology, 'Cell') else Topology.Cells(topology)
                            topology = IFC._Analytical_redraw_sew_cells(
                                existing + group, settings['tolerance'])
                    if roof_prisms:
                        existing = [topology] if Topology.IsInstance(topology, 'Cell') else Topology.Cells(topology)
                        topology = IFC._Analytical_redraw_sew_cells(
                            existing + roof_prisms, settings['tolerance'])
                    if topology is None:
                        raise ValueError('No prism cells were generated')
                if Topology.IsInstance(topology, 'Cell'):
                    topology = Core.CellComplex.ByCells([topology], tolerance=settings['tolerance'])
                if not Topology.IsInstance(topology, 'CellComplex'):
                    topology=IFC._Simplified_component_collection(topology,settings['tolerance'])
                # The shortest edge is a fidelity diagnostic. A real short
                # edge must not discard otherwise closed, individually owned
                # cells. Reject only an edge below native modelling tolerance.
                minimum_edge = max(settings['tolerance'] * 0.5, 1e-7)
                if any(Edge.Length(e, mantissa=10) <= minimum_edge
                       for e in Topology.Edges(topology)):
                    raise ValueError('Partition retains edges below the modelling resolution')
                cells = Topology.Cells(topology)
                if len(cells) != len(rooms):
                    raise ValueError('Spatial partition changed cell count')
                if any(Face.Area(f, mantissa=10) < minimum_edge**2
                       for f in Topology.Faces(topology)):
                    raise ValueError('Partition retains microscopic boundary faces')
                used = set()
                for room in rooms:
                    p = shape(room['footprint'])
                    point = p.representative_point()
                    seed = [point.x, point.y, (room['bottom']+room['top'])/2]
                    matches = [i for i,c in enumerate(cells) if IFC._Analytical_validation_contains(c, seed, settings['tolerance'])]
                    if len(matches) != 1 or matches[0] in used:
                        raise ValueError('Ambiguous final cell ownership')
                    used.add(matches[0])
                    cell = cells[matches[0]]
                    Topology.SetDictionary(cell, dict(bim2bem_space_id=room['id'], TOPOLOGIC_name=room['name'], source_space_id=room['source_space_id']))
                    room['analytical_volume'] = Cell.Volume(cell, mantissa=8)
                    room['seed'] = seed
                    room['source_space_ids'] = sorted({r['source'] for r in records if r['type']=='IFCSPACE'
                        and min(r['z1'],room['top']) > max(r['z0'],room['bottom'])
                        and r['footprint'].intersection(p).area > settings['tolerance']**2})
                signatures = IFC._Analytical_persistence_geometry_signature(topology, settings['tolerance'])
                if not Topology.IsInstance(topology,'CellComplex'):
                    component_count=len(IFC._Analytical_model_Result(topology=topology).cell_complexes)
                    score=(len({r['source_space_id'] for r in rooms}),-component_count,-attempt)
                    if best_disconnected is None or score>best_disconnected[0]:
                        best_disconnected=(score,topology,deepcopy(rooms),cells,signatures,attempt,roof_shape_applied,roof_envelope,roof_fit_rejection)
                    reason='Spatial partition remains disconnected; retained a fully verified candidate'
                    failures.append(reason)
                    if progress:progress('simplified_retry',attempt=attempt+1,reason=reason)
                    continue
                break
            except (ValueError, RuntimeError, GEOSException) as exc:
                failures.append(str(exc))
                if progress:
                    progress('simplified_retry', attempt=attempt+1, reason=str(exc))
        else:
            if best_disconnected is None:
                raise ValueError('Simplified reconstruction exhausted coarse alternatives: '+'; '.join(failures))
            _,topology,rooms,cells,signatures,attempt,roof_shape_applied,roof_envelope,roof_fit_rejection=best_disconnected
        result = IFC._Analytical_model_Result(topology=topology, spaces=[dict(r) for r in rooms])
        result.editable_plan = dict(method='simplified_spatial_redraw', rooms=rooms, options=settings,
                                    excluded_source_spaces=excluded, reconstruction_attempt=attempt+1)
        source_volume = sum(r['footprint'].area*(r['z1']-r['z0']) for r in records if r['type']=='IFCSPACE')
        volume = sum(r['analytical_volume'] for r in rooms)
        result.statistics.update(method='simplified_spatial_redraw', rooms=len(rooms), analytical_volume=volume,
                                 geometry_verified=True, verified_shared_faces=signatures[2],
                                 reconstruction_attempt=attempt+1, topology_type=Topology.TypeAsString(topology),
                                 connected_partition=Topology.IsInstance(topology,'CellComplex'))
        result.statistics.update(minimum_edge_length=min(Edge.Length(e, mantissa=10) for e in Topology.Edges(topology)),
                                 minimum_face_area=min(Face.Area(f, mantissa=10) for f in Topology.Faces(topology)))
        if result.statistics['minimum_edge_length'] < 0.01:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                'SIMPLIFIED_SHORT_EDGES_RETAINED',
                'Verified closed cells retain edges shorter than 0.01 m; inspect these in the resulting model',
                'warning'))
        exterior_loss = max((r.get('coarse_exterior_loss_m2', 0.) for r in rooms), default=0.)
        if exterior_loss:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                'SIMPLIFIED_COARSE_EXTERIOR_LOSS',
                f'Coarse fallback changed up to {exterior_loss:.3f} m2 along a floor exterior; review the resulting footprint',
                'warning'))
        result.fidelity = dict(source_prismatic_volume=source_volume, analytical_volume=volume,
                               volume_difference=volume-source_volume, native_cell_coverage=1.,
                               excluded_source_spaces=excluded, merged_envelope=False,
                               coarsened_partition=attempt>0, simplified_storeys=attempt==4,
                               accessibility_basis='geometry_and_explicit_roles_only',
                                roof_surface_fit_applied=roof_shape_applied,
                                roof_facet_count=len(roof_envelope.get('facets', [])) if roof_shape_applied and roof_envelope else 0,
                                roof_shaped_cell_count=len(roof_envelope.get('shaped_room_ids', [])) if roof_shape_applied and roof_envelope else 0)
        if roof_fit_rejection:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                'SIMPLIFIED_ROOF_PLANAR_FALLBACK',
                'Shaped roof candidate rejected; retained regularised room prisms: '
                + roof_fit_rejection, 'warning'))
        result.statistics['connected_components']=len(result.cell_complexes)
        gap_area=sum(r.get('gap_fill_area_m2',0.) for r in rooms)
        gap_radius=max((r.get('gap_closing_radius_m',0.) for r in rooms),default=0.)
        result.fidelity.update(inter_room_gap_fill_area_m2=gap_area,gap_closing_radius_m=gap_radius,
                               connected_partition=Topology.IsInstance(topology,'CellComplex'),
                               retained_connected_components=len(result.cell_complexes))
        if not Topology.IsInstance(topology,'CellComplex'):
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('SIMPLIFIED_DISCONNECTED_COMPONENTS_RETAINED',
                f'Retained {len(result.cell_complexes)} verified CellComplex components; a single connected partition could not be reconstructed without inventing larger bridges', 'warning'))
        if gap_radius:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('SIMPLIFIED_INTER_ROOM_GAPS_ASSIGNED',
                f'Assigned {gap_area:.6g} m2 of grid/gap area to existing rooms using a {gap_radius:g} m closing radius; review footprint and volume fidelity', 'warning'))
        from topologicpy.Dictionary import Dictionary
        incidence = {}
        for cell in cells:
            identity = Dictionary.ValueAtKey(Topology.Dictionary(cell), 'bim2bem_space_id')
            for face in Topology.Faces(cell):
                incidence.setdefault(hash(face.shape), []).append((face, identity))
        native_faces = {}
        for index, face in enumerate(Topology.Faces(topology)):
            owners = [identity for member, identity in incidence.get(hash(face.shape), [])
                      if Topology.IsSame(face, member)]
            boundary_id = f'simplified-face-{index}'
            result.boundaries.append(dict(id=boundary_id, owners=owners,
                vertices=[Vertex.Coordinates(v) for v in Wire.Vertices(Face.ExternalBoundary(face))],
                holes=[[Vertex.Coordinates(v) for v in Wire.Vertices(w)] for w in Face.InternalBoundaries(face)],
                area=Face.Area(face), net_opaque_area=Face.Area(face),
                kind='internal' if len(owners)==2 else 'external', semantics_verified=False))
            native_faces[boundary_id] = face
            Topology.SetDictionary(face, {'bim2bem_boundary_id': boundary_id, 'owners': owners})
        reference_openings, fill_types = IFC._Simplified_opening_evidence(records if opening_records is None else opening_records)
        if reference_openings:
            opening_plan = dict(rooms=rooms, reference_openings=reference_openings,
                                fill_types=fill_types, removed_orphan_doors=[],
                                fidelity=result.fidelity)
            IFC._Analytical_redraw_openings(result, opening_plan, native_faces,
                                            IFC._Analytical_model_Config(
                                                role_overrides=settings['role_overrides']))
            result.editable_plan['reference_openings'] = opening_plan['reference_openings']
            result.editable_plan['fill_types'] = opening_plan['fill_types']
            result.editable_plan['removed_orphan_doors'] = opening_plan.get('removed_orphan_doors', [])
            result.fidelity['reference_openings'] = len(reference_openings)
            result.fidelity['mapped_reference_openings'] = len(result.openings)
        Topology.SetDictionary(topology, {'method':'simplified_spatial_redraw'})
        small_isolated = [r['name'] for r in rooms if not IFC._Simplified_occupiable(
            shape(r['footprint']), r['top']-r['bottom'], settings)]
        if small_isolated:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                'SIMPLIFIED_SMALL_ISOLATED_ROOMS_RETAINED',
                'Retained small rooms without evidenced shared-wall merges: '+', '.join(small_isolated),
                'warning'))
        if failures:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('SIMPLIFIED_COARSENED',
                f'Used reconstruction level {attempt+1}; previous attempts: '+ '; '.join(failures), 'warning'))
        result.diagnostics.append(IFC._Analytical_model_Diagnostic('SIMPLIFIED_APPROXIMATION',
            ('Prismatic spatial approximation with a simplified roof surface fit; '
             'shape, volume and room divisions may change. Apertures and thermal '
             'semantics are not reconstructed.') if roof_shape_applied else
            'Prismatic spatial approximation; shape, volume, roof detail and room divisions may change. Apertures and thermal semantics are not reconstructed.', 'warning'))
        return result

    @staticmethod
    def AnalyticalModel_old(file, options=None, coordinateFrame: str = "world",
                        verify: bool = True, progress=None):
        """Generate an experimental analytical spatial model from IFC evidence.

        Parameters
        ----------
        file : IFCModel or path
            Native parsed IFC model or IFC file path. The source is not modified.
        options : dict, optional
            Settings in metres: tolerance (1e-5), geometry_tolerance (0.02),
            drafting_grid (0.01), minimum_cell_height (0.4),
            minimum_fragment_area (0.03), include_outdoor (False),
            and role_overrides (source-space GUID or label to spatial role).
        coordinateFrame : str, optional
            'world' (default) or 'local'. World means native IFC engineering
            placements converted to metres, without GIS reprojection.
        verify : bool, optional
            Verify closed cell incidence and genuinely shared native faces.
        progress : callable, optional
            Receives the stage name and keyword details.

        Returns
        -------
        object
            A result with topology, cell_complexes, building_models, spaces,
            boundaries, boundary_patches, openings, editable_plan, fidelity,
            diagnostics, statistics, readiness and report(). Separate buildings
            have independent CellComplexes, including when they touch. Unusable
            buildings remain diagnostic entries while usable ones are retained.

        Notes
        -----
        The implementation is included in IFC.py and requires no external
        reconstruction engine, registration file or IfcOpenShell. Numerical and
        planar operations use TopologicPy's NumPy, SciPy and Shapely dependencies.
        Unsupported source conditions remain review items. Verified geometry is
        not certified IFC second-level boundary or energy-simulation readiness.
        """
        result = IFC._Analytical_api_analytical_model(
            file, options=options, coordinate_frame=coordinateFrame,
            verify=verify, progress=progress)
        for building in result.building_models:
            if building.editable_plan:
                building.editable_plan["building_id"] = building.building_id
        return result

    @staticmethod
    def AnalyticalModelByPlan_old(plan, options=None, coordinateFrame: str = "world",
                              verify: bool = True, progress=None):
        """Rebuild an edited analytical plan, retaining its own calculation origin.

        plan may be a result.editable_plan dictionary or its saved JSON path.
        Returns the same result contract as AnalyticalModel. Building partitions
        in a site plan are preserved; geometric checks are applied independently.
        """
        import json
        from pathlib import Path
        if coordinateFrame not in {"world", "local"}:
            raise ValueError("coordinateFrame must be 'world' or 'local'")
        if isinstance(plan, (str, Path)):
            plan = json.loads(Path(plan).read_text(encoding="utf-8"))
        if not isinstance(plan, dict):
            raise TypeError("plan must be a dictionary or a JSON path")
        if not plan.get("rooms") and not plan.get("buildings"):
            raise ValueError("plan contains no editable spatial geometry")
        config = IFC._Analytical_model_Config(**options) if isinstance(options, dict) else options or IFC._Analytical_model_Config()
        if not isinstance(config, IFC._Analytical_model_Config):
            raise TypeError("options must be an analytical configuration dictionary")
        result = IFC._Analytical_redraw_assemble(plan, config, progress)
        result.building_id = plan.get("building_id", result.building_id)
        for building in result.building_models:
            if verify and building.topology is not None:
                signature = IFC._Analytical_persistence_geometry_signature(building.topology, config.tolerance)
                building.statistics.update(geometry_verified=True, verified_cells=len(signature[0]), verified_shared_faces=signature[2])
        if result.buildings:
            result.statistics["geometry_verified"] = all(b.statistics.get("geometry_verified", False) for b in result.buildings)
        if coordinateFrame == "world":
            if result.buildings:
                result = IFC._Analytical_buildings_combine([IFC._Analytical_api_world(b) for b in result.buildings], [0., 0., 0.])
                result.statistics["geometry_verified"] = all(b.statistics.get("geometry_verified", False) for b in result.buildings)
            else:
                result = IFC._Analytical_api_world(result)
        return result

    @staticmethod
    def AnalyticalModelSave(model, directory, tolerance: float = 0.00001):
        """Save world-metre BREP, coordinate/provenance metadata and editable plan.

        Each building in a site has its own independently verified directory.
        Returns True after saving and checking usable geometry and apertures.
        Unusable buildings remain reported entries. Raises ValueError if native
        verification fails; no simulation is performed.
        """
        import json
        import math
        from pathlib import Path
        if not isinstance(model, IFC._Analytical_model_Result):
            raise TypeError("model must be an IFC analytical result")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if model.topology is None:
            raise ValueError("There is no analytical geometry to save")
        directory = Path(directory)
        IFC._Analytical_persistence_save_model(model, directory, tolerance)
        (directory/"report.json").write_text(json.dumps(model.report(), indent=2)+"\n", encoding="utf-8")
        (directory/"editable-plan.json").write_text(json.dumps(model.editable_plan, indent=2)+"\n", encoding="utf-8")
        return True

    @staticmethod
    def AnalyticalModelLoad_old(directory, tolerance: float = 0.00001,
                            coordinateFrame: str = "world"):
        """Restore a saved analytical result, with world coordinates by default.

        Restores room identities, apertures, boundary patches, editable plans and
        per-building results. Version-1 local BREP and version-2/3 world BREP
        metadata conventions are supported. The source IFC is not needed.
        """
        import math
        if coordinateFrame not in {"world", "local"}:
            raise ValueError("coordinateFrame must be 'world' or 'local'")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        return IFC._AnalyticalLoadResult(directory, tolerance, coordinateFrame)

    @staticmethod
    def _AnalyticalLoadResult(directory, tolerance, frame):
        import json
        from pathlib import Path
        directory = Path(directory)
        metadata = json.loads((directory/"building.metadata.json").read_text(encoding="utf-8"))
        if metadata.get("buildings"):
            models = []
            for entry in metadata["buildings"]:
                if entry.get("usable", True):
                    child = IFC._AnalyticalLoadResult(directory/entry["directory"], tolerance, frame)
                    child.building_id = entry["id"]
                else:
                    child = IFC._Analytical_model_Result(building_id=entry["id"],
                        diagnostics=[IFC._Analytical_model_Diagnostic("BUILDING_REQUIRES_REVIEW", "No saved geometry for this building", "warning")])
                models.append(child)
            origin = next((b.origin for b in models if b.topology is not None), metadata["origin"])
            result = IFC._Analytical_buildings_combine(models, [0., 0., 0.] if frame == "world" else origin)
            result.statistics["geometry_verified"] = all(b.statistics.get("geometry_verified", False) for b in models)
            return result
        topology = IFC._Analytical_persistence_load_model(directory, tolerance)
        signature = IFC._Analytical_persistence_geometry_signature(topology, tolerance)
        for space in metadata["spaces"]:
            expected = space["analytical_volume"]
            actual = signature[0].get(space["id"])
            if actual is None or abs(actual-expected) > max(.000001, abs(expected)*.00001):
                raise ValueError("Saved analytical room volume does not match its metadata")
        plan = json.loads((directory/"editable-plan.json").read_text(encoding="utf-8")) if (directory/"editable-plan.json").is_file() else {}
        report = json.loads((directory/"report.json").read_text(encoding="utf-8")) if (directory/"report.json").is_file() else {}
        result = IFC._Analytical_model_Result(topology=topology, origin=metadata["origin"], spaces=metadata["spaces"],
            boundaries=metadata["boundaries"], boundary_patches=metadata.get("boundary_patches", []),
            openings=metadata["openings"], fidelity=metadata.get("fidelity", {}), editable_plan=plan,
            diagnostics=[IFC._Analytical_model_Diagnostic(**d) for d in report.get("diagnostics", [])],
            energy=report.get("energy", {}),
            building_id=metadata.get("building_id", ""), statistics={**report.get("statistics", {}), "geometry_verified": True})
        result.statistics.update(verified_cells=len(signature[0]), verified_shared_faces=signature[2])
        if frame == "world":
            return IFC._Analytical_api_world(result) if any(result.origin) else result
        origin = plan.get("origin", result.statistics.get("calculation_origin", metadata["origin"]))
        if result.origin != origin:
            result.origin = [a-b for a, b in zip(result.origin, origin)]
            result = IFC._Analytical_api_world(result)
            result.origin = list(origin)
        result.statistics.update(topology_coordinate_frame="local_metres", calculation_origin=list(origin))
        return result


    # Analytical spatial reconstruction (experimental).
    # Implementation is included here; no external BIM2BEM package is required.
    _AnalyticalRelevantTypes = frozenset({
        "IFCWALL", "IFCWALLSTANDARDCASE", "IFCWALLELEMENTEDCASE", "IFCSLAB",
        "IFCSLABSTANDARDCASE", "IFCSLABELEMENTEDCASE", "IFCROOF", "IFCCURTAINWALL",
        "IFCSPACE", "IFCOPENINGELEMENT", "IFCDOOR", "IFCWINDOW", "IFCVIRTUALELEMENT"
    })

    @dataclass(frozen=True)
    class _Analytical_model_Config:
        tolerance: float = 1e-05
        repair_limit: float = 0.02
        max_regions: int = 5000
        max_planes: int = 150
        max_thickness: float = 1.5
        geometry_tolerance: float = 0.02
        drafting_grid: float = 0.01
        minimum_cell_height: float = 0.4
        minimum_fragment_area: float = 0.03
        include_outdoor: bool = False
        role_overrides: dict = field(default_factory=dict)

        def __post_init__(self):
            import math
            for key in ('tolerance', 'repair_limit', 'max_thickness', 'geometry_tolerance', 'drafting_grid', 'minimum_cell_height', 'minimum_fragment_area'):
                value = getattr(self, key)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'{key} must be finite and non-negative')
            if self.tolerance <= 0 or self.repair_limit < self.tolerance:
                raise ValueError('Require 0 < tolerance <= repair_limit')
            if self.max_thickness <= self.tolerance:
                raise ValueError('max_thickness must exceed tolerance')
            if self.max_planes < 6 or self.max_regions < 1:
                raise ValueError('Invalid arrangement resource limits')
            if min(self.geometry_tolerance, self.drafting_grid, self.minimum_cell_height, self.minimum_fragment_area) <= 0:
                raise ValueError('Geometry and spatial modelling thresholds must be positive')
            roles = {'room', 'atrium', 'shaft', 'stair', 'plenum', 'outdoor', 'void', 'roof', 'area_measurement'}
            if any((role not in roles for role in self.role_overrides.values())):
                raise ValueError('Unknown spatial role override')

    @dataclass
    class _Analytical_model_Diagnostic:
        code: str
        message: str
        severity: str = 'error'
        sources: list[str] = field(default_factory=list)

    @dataclass
    class _Analytical_model_Result:
        topology: Any = field(default=None, repr=False)
        diagnostics: list[IFC._Analytical_model_Diagnostic] = field(default_factory=list)
        spaces: list[dict] = field(default_factory=list)
        boundaries: list[dict] = field(default_factory=list)
        boundary_patches: list[dict] = field(default_factory=list)
        openings: list[dict] = field(default_factory=list)
        statistics: dict = field(default_factory=dict)
        origin: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
        energy: dict = field(default_factory=dict)
        fidelity: dict = field(default_factory=dict)
        editable_plan: dict = field(default_factory=dict, repr=False)
        buildings: list = field(default_factory=list, repr=False)
        building_id: str = ''

        @property
        def building_models(self):
            return self.buildings or ([self] if self.topology is not None or self.building_id else [])

        @property
        def cell_complexes(self):
            from topologicpy.Topology import Topology
            candidates = [b.topology for b in self.buildings] if self.buildings else [self.topology]
            from topologicpy.Cluster import Cluster
            result=[];pending=list(reversed(candidates))
            while pending:
                topology=pending.pop()
                if topology is None:continue
                if Topology.IsInstance(topology,'CellComplex'):
                    if not any(Topology.IsSame(topology,other) for other in result):result.append(topology)
                elif Topology.IsInstance(topology,'Cluster'):
                    pending.extend(reversed(Cluster.Topologies(topology)))
                elif Topology.IsInstance(topology,'Cell'):
                    # TPY geometry readers may unwrap a one-cell CompSolid.
                    # Expose that same closed component consistently to callers.
                    from topologicpy.Core import Core
                    component=Core.CellComplex.ByCells([topology],tolerance=1e-7)
                    if Topology.IsInstance(component,'CellComplex'):result.append(component)
            return result

        @property
        def readiness(self):
            geometry = bool(self.statistics.get('native_roundtrip_verified') or self.statistics.get('geometry_verified'))
            semantics = bool(self.boundaries) and all((b.get('semantics_verified', False) for b in self.boundaries))
            return {'stage': 'boundary_semantics_verified' if geometry and semantics else 'geometry_verified' if geometry else 'draft', 'geometry_verified': geometry, 'boundary_semantics_verified': geometry and semantics, 'simulation_ready': False, 'experimental': True}

        @property
        def valid(self):
            return self.topology is not None and (not any((d.severity == 'error' for d in self.diagnostics)))

        def report(self):
            from dataclasses import asdict
            return {'format_version': 1, 'readiness': self.readiness, 'building_id': self.building_id, 'buildings': [{'id': b.building_id, 'statistics': b.statistics, 'readiness': b.readiness, 'fidelity': b.fidelity, 'diagnostics': [asdict(d) for d in b.diagnostics]} for b in self.building_models], 'valid': self.valid, 'coordinate_frame': {'units': 'metres', 'world_origin': self.origin, 'metadata': self.statistics.get('topology_coordinate_frame', 'local_metres'), 'brep': self.statistics.get('brep_coordinate_frame')}, 'diagnostics': [asdict(d) for d in self.diagnostics], 'spaces': self.spaces, 'boundaries': self.boundaries, 'boundary_patches': self.boundary_patches, 'openings': self.openings, 'statistics': self.statistics, 'energy': self.energy, 'usable_model': self.topology is not None, 'fidelity': self.fidelity}

    @staticmethod
    def _Analytical_geometry_unit(v):
        import numpy as np
        v = np.asarray(v, dtype=float)
        length = np.linalg.norm(v)
        if not np.isfinite(length) or length < 1e-12:
            raise ValueError('Degenerate direction')
        return v / length

    @dataclass
    class _Analytical_geometry_Plane:
        normal: np.ndarray
        offset: float
        u: np.ndarray
        v: np.ndarray

        @classmethod
        def polygon(cls, points, tolerance):
            import numpy as np
            p = np.asarray(points, dtype=float)
            if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or (not np.isfinite(p).all()):
                raise ValueError('A surface requires at least three finite 3D vertices')
            n = IFC._Analytical_geometry_unit(np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0))
            n[np.abs(n) < 1e-12] = 0.0
            if next((x for x in n if abs(x) > 1e-10)) < 0:
                n = -n
            offset = float(n @ p[0])
            if np.max(np.abs(p @ n - offset)) > tolerance:
                raise ValueError('Non-planar surface')
            basis_axis = next((i for i in range(3) if abs(n[i]) <= np.min(np.abs(n)) + 1e-10))
            u = IFC._Analytical_geometry_unit(np.cross(np.eye(3)[basis_axis], n))
            return cls(n, offset, u, np.cross(n, u))

        def project(self, points):
            import numpy as np
            p = np.asarray(points, dtype=float)
            return np.column_stack((p @ self.u, p @ self.v))

        def lift(self, points):
            import numpy as np
            p = np.asarray(points, dtype=float)
            return p[:, :1] * self.u + p[:, 1:2] * self.v + self.offset * self.normal

        def shape(self, points):
            from shapely.geometry import Polygon
            return Polygon(self.project(points))

    @staticmethod
    def _Analytical_safe_wire(points, tolerance=1e-7, close=True):
        """Construct a wire only after rejecting a degenerate point ring.

        Drafting tolerances may be centimetres, but native wire construction
        must remain precise.  The ring is cleaned first and then constructed
        with a tight tolerance so short, valid roof edges are preserved while
        duplicate or zero-area rings are rejected explicitly.
        """
        import numpy as np
        from topologicpy.Vertex import Vertex
        from topologicpy.Wire import Wire
        if points is None:
            return None
        try:
            raw = [np.asarray(point, dtype=float) for point in points]
        except (TypeError, ValueError):
            return None
        if not raw or any(point.ndim != 1 or len(point) != 3 or
                          not np.isfinite(point).all() for point in raw):
            return None
        construction_tolerance = min(max(abs(float(tolerance)), 1e-9), 1e-7)
        cleaned = []
        for point in raw:
            if not cleaned or np.linalg.norm(point - cleaned[-1]) > construction_tolerance:
                cleaned.append(point)
        if close and len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= construction_tolerance:
            cleaned.pop()
        changed = True
        while changed and len(cleaned) > 3:
            changed = False
            for index in range(len(cleaned)):
                a = cleaned[index - 1]
                b = cleaned[index]
                c = cleaned[(index + 1) % len(cleaned)]
                span = max(float(np.linalg.norm(c - a)), construction_tolerance)
                if float(np.linalg.norm(np.cross(b - a, c - b))) <= construction_tolerance * span:
                    cleaned.pop(index)
                    changed = True
                    break
        if len(cleaned) < 3 or IFC._Analytical_geometry_area(cleaned) <= construction_tolerance ** 2:
            return None
        try:
            wire = Wire.ByVertices(
                [Vertex.ByCoordinates(*point.tolist()) for point in cleaned],
                close=close, tolerance=construction_tolerance)
        except (TypeError, ValueError, RuntimeError):
            return None
        return wire if wire is not None else None

    @staticmethod
    def _Analytical_geometry_clean_polygon(points, tolerance):
        import numpy as np
        p = [np.asarray(x, dtype=float) for x in points]
        if not p:
            return []
        out = [p[0]]
        for point in p[1:]:
            if np.linalg.norm(point - out[-1]) > tolerance:
                out.append(point)
        if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= tolerance:
            out.pop()
        changed = True
        while changed and len(out) > 3:
            changed = False
            for i in range(len(out)):
                a, b, c = (out[i - 1], out[i], out[(i + 1) % len(out)])
                if np.linalg.norm(np.cross(b - a, c - b)) <= tolerance * max(np.linalg.norm(c - a), tolerance):
                    out.pop(i)
                    changed = True
                    break
        if len(out) < 3:
            return []
        return out

    @staticmethod
    def _Analytical_geometry_face_key(points, tolerance):
        points = IFC._Analytical_geometry_clean_polygon(points, tolerance)
        return tuple(sorted((tuple((int(round(float(c) / tolerance)) for c in p)) for p in points)))

    @staticmethod
    def _Analytical_geometry_stable_id(prefix, points, tolerance):
        import hashlib
        return prefix + hashlib.sha256(repr(IFC._Analytical_geometry_face_key(points, tolerance)).encode()).hexdigest()[:16]

    @staticmethod
    def _Analytical_geometry_area(points):
        import numpy as np
        p = np.asarray(points)
        return float(np.linalg.norm(np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0)) / 2)

    @staticmethod
    def _Analytical_validation_contains(cell, coordinates, tolerance):
        """Query the native classifier without constructing a tiny tolerance box."""
        from topologicpy.Core import Core
        from topologicpy.Vertex import Vertex
        return int(Core.CellUtility.Contains(cell, Vertex.ByCoordinates(*coordinates), tolerance)) == 0

    @dataclass
    class _Analytical_evidence_Evidence:
        records: list = field(default_factory=list)
        entities: dict = field(default_factory=dict)
        origin: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
        statistics: dict = field(default_factory=dict)
        warnings: list = field(default_factory=list)
        context: dict = field(default_factory=dict)

    @staticmethod
    def _Analytical_evidence_normalise_step(text):
        """Strip comments; encode literal semicolons using lossless STEP Unicode.

        The native argument reader decodes the escape back to the original character.
        This avoids changing its fast semicolon splitter or losing valid DATA strings.
        """
        output, i, quoted = ([], 0, False)
        while i < len(text):
            if not quoted and text[i:i + 2] == '/*':
                end = text.find('*/', i + 2)
                if end < 0:
                    raise ValueError('Unterminated STEP comment')
                output.append('\n' * text[i:end + 2].count('\n') + ' ')
                i = end + 2
                continue
            c = text[i]
            if c == "'":
                if quoted and text[i:i + 2] == "''":
                    output.append("''")
                    i += 2
                    continue
                quoted = not quoted
            output.append('\\X2\\003B\\X0\\' if c == ';' and quoted else c)
            i += 1
        if quoted:
            raise ValueError('Unterminated STEP string')
        return ''.join(output)

    @staticmethod
    def _Analytical_evidence_ref(value):
        return value[1] if isinstance(value, tuple) and len(value) == 2 and (str(value[0]).upper() == 'REF') else None

    @staticmethod
    def _Analytical_evidence_polygons(geometry):
        if geometry.is_empty:
            return []
        if geometry.geom_type == 'Polygon':
            return [geometry]
        return [p for g in getattr(geometry, 'geoms', []) for p in IFC._Analytical_evidence_polygons(g)]

    @staticmethod
    def _Analytical_evidence_footprint(points, faces):
        """Project faces without duplicate overlay; condition GEOS in a local frame."""
        import numpy as np
        from shapely.geometry import MultiPoint, Polygon
        from shapely import make_valid, normalize
        from shapely.affinity import translate
        from shapely.errors import GEOSException
        from shapely.ops import unary_union

        def projected(origin):
            xy = np.asarray(points)[:, :2] - origin
            pieces = {}
            for ids in faces:
                if len(ids) < 3:
                    continue
                polygon = Polygon(xy[ids])
                if polygon.area > 1e-08:
                    for part in IFC._Analytical_evidence_polygons(make_valid(polygon)):
                        # Canonical WKB removes exact duplicates, including
                        # opposite winding, without changing any coordinates.
                        pieces.setdefault(normalize(part).wkb, part)
            return make_valid(unary_union(list(pieces.values()))) if pieces else None

        method = 'projected_faces'
        try:
            shape = projected(np.zeros(2))
        except GEOSException:
            # Near-coincident mesh edges can fail noding in world coordinates.
            # Translate this product only; do not snap, buffer or convexify it.
            origin = np.asarray(points)[0, :2]
            shape = projected(origin)
            if shape is not None:
                shape = make_valid(translate(shape, xoff=float(origin[0]), yoff=float(origin[1])))
            method = 'projected_faces_local_frame'
        if shape is not None and not shape.is_empty and shape.area > 0.001:
            return (shape, method)
        shape = MultiPoint(points[:, :2]).convex_hull
        return (shape, 'convex_hull_fallback')

    @staticmethod
    def _Analytical_evidence_aggregate_records(evidence):
        """Recover semantic construction parents from placed descendant bodies."""
        import numpy as np
        from shapely.ops import unary_union
        records = {r['id']: r for r in evidence.records}
        active = set()
        def resolve(identity):
            if identity in records:
                return records[identity]
            if identity in active:
                return None
            entity = evidence.entities.get(identity)
            if entity is None:
                return None
            active.add(identity)
            children = [resolve(i) for i in evidence.context['children'].get(identity, [])]
            active.remove(identity)
            children = [c for c in children if c is not None]
            if not children:
                return None
            points = np.concatenate([c['points'] for c in children])
            faces, offset = [], 0
            for child in children:
                faces.extend([[offset + i for i in f] for f in child['faces']])
                offset += len(child['points'])
            record = dict(id=identity, source=entity.args[0] or f'#{identity}', name=entity.args[2] or '',
                type=entity.type, long_name='', points=points, faces=faces,
                predefined_type=entity.args[8] if entity.type.startswith('IFCSLAB') and len(entity.args)>8 else None,
                footprint=unary_union([c['footprint'] for c in children]), method='aggregate_children',
                z0=float(points[:, 2].min()), z1=float(points[:, 2].max()),
                component_sources=sorted({i for c in children for i in c.get('component_sources', [c['source']])}))
            records[identity] = record
            evidence.records.append(record)
            return record
        recovered = []
        for entity in evidence.entities.values():
            if (entity.type.startswith(('IFCWALL', 'IFCSLAB')) or entity.type in {'IFCCURTAINWALL', 'IFCROOF', 'IFCCOVERING'}) and entity.id not in records:
                if resolve(entity.id) is not None:
                    recovered.append(entity.id)
        return recovered

    @staticmethod
    def _Analytical_evidence_read_evidence(path, progress=None, config=None):
        import hashlib
        from pathlib import Path
        import re
        import math
        import numpy as np
        from shapely.ops import unary_union
        from topologicpy.IFC import IFC, IFCModel, IFCFastEntity, IFCFastTopology
        config = config or IFC._Analytical_model_Config()
        output = IFC._Analytical_evidence_Evidence()
        if isinstance(path, IFCModel):
            model, raw = (path, None)
        else:
            raw = Path(path).read_bytes()
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('latin-1')
                output.warnings.append({'code': 'LEGACY_TEXT_ENCODING', 'message': 'Decoded legacy IFC text as Latin-1'})
            text = IFC._Analytical_evidence_normalise_step(text)
            model = IFC.Model(text, sourcePath=str(Path(path).resolve()), silent=True)
        if model is None:
            raise ValueError('Native IFC parser could not read the model')
        if raw is not None:
            expected = [int(m.group(1)) for stmt in text.split(';') if (m := re.match('\\s*#(\\d+)\\s*=', stmt))]
            if len(set(expected)) != len(expected) or set(expected) != set(model.entities):
                raise ValueError('Duplicate or skipped IFC entity records')
        output.entities = model.entities
        gross = {i: e for i, e in model.entities.items() if e.type != 'IFCRELVOIDSELEMENT'}
        approximated = set()
        for i, entity in list(gross.items()):
            visited = set()
            current = entity
            while current.type in {'IFCBOOLEANRESULT', 'IFCBOOLEANCLIPPINGRESULT'}:
                if current.id in visited:
                    break
                visited.add(current.id)
                current = gross.get(IFC._Analytical_evidence_ref(current.args[1]))
                if current is None:
                    break
            if current is not None and current is not entity and (current.type not in {'IFCBOOLEANRESULT', 'IFCBOOLEANCLIPPINGRESULT'}):
                gross[i] = IFCFastEntity(i, current.type, list(current.args))
                approximated.add(i)
        products = [e for e in model.entities.values() if e.type in IFC._AnalyticalRelevantTypes | {'IFCCOVERING', 'IFCPLATE', 'IFCPLATESTANDARDCASE', 'IFCWINDOWSTANDARDCASE', 'IFCDOORSTANDARDCASE', 'IFCCOLUMN', 'IFCCOLUMNSTANDARDCASE'}]
        # Component bodies may be the only solid geometry of a semantic parent.
        children = {}
        for relation in model.entities.values():
            if relation.type in {'IFCRELAGGREGATES', 'IFCRELNESTS'} and len(relation.args) > 5:
                parent = IFC._Analytical_evidence_ref(relation.args[4])
                children.setdefault(parent, []).extend(IFCFastTopology._refs_in_value(relation.args[5]))
        product_ids = {e.id for e in products}
        pending = [e.id for e in products if e.type.startswith(('IFCWALL', 'IFCSLAB')) or e.type in {'IFCROOF', 'IFCCURTAINWALL', 'IFCCOVERING'}]
        visited = set()
        while pending:
            parent = pending.pop()
            if parent in visited:
                continue
            visited.add(parent)
            for child_ref in children.get(parent, []):
                child_id = IFC._Analytical_evidence_ref(child_ref)
                child = model.entities.get(child_id)
                if child is None:
                    continue
                pending.append(child_id)
                if child_id not in product_ids:
                    products.append(child)
                    product_ids.add(child_id)

        filled = {IFC._Analytical_evidence_ref(e.args[5]) for e in model.entities.values() if e.type == 'IFCRELFILLSELEMENT' and len(e.args) > 5}
        omitted_details = []
        missing = []
        cache = {}
        scale = IFCFastTopology._coordinate_scale(gross, None)
        radii = [abs(float(e.args[0])) * scale for e in gross.values() if e.type == 'IFCCIRCLE' and e.args and isinstance(e.args[0], (float, int))]
        radii += [abs(float(e.args[1])) * scale for e in gross.values() if e.type == 'IFCCIRCLE' and len(e.args) > 1 and isinstance(e.args[1], (float, int))]
        radii += [abs(float(e.args[3])) * scale for e in gross.values() if e.type == 'IFCCIRCLEPROFILEDEF' and len(e.args) > 3 and isinstance(e.args[3], (float, int))]
        radius = max(radii, default=1.0)
        circle_sides = min(256, max(16, int(math.ceil(math.pi / math.acos(max(-1.0, 1 - min(config.geometry_tolerance / radius, 1.0)))))))
        for index, entity in enumerate(products):
            if progress and index % 25 == 0:
                progress('collect_reference_evidence', products=index, total=len(products))
            if IFC._Simplified_filling_kind(entity.type) and entity.id in filled:
                omitted_details.append(entity.id)
                continue
            try:
                mesh = IFCFastTopology.MeshDataByProduct(entity, gross, circleSides=circle_sides, scale=scale, placementCache=cache)
                if not mesh or not mesh.get('vertices'):
                    mesh = IFC._Analytical_evidence_tessellated(entity, gross, scale, cache)
                if not mesh or not mesh.get('vertices'):
                    missing.append({'id': entity.id, 'type': entity.type, 'reason': 'unsupported reference representation'})
                    continue
                points = np.asarray(mesh['vertices'], dtype=float)
                if points.ndim != 2 or points.shape[1] != 3 or (not np.isfinite(points).all()):
                    raise ValueError('Invalid reference coordinates')
                shape, method = IFC._Analytical_evidence_footprint(points, mesh.get('faces', []))
                if shape.is_empty or shape.area < 1e-05:
                    missing.append({'id': entity.id, 'type': entity.type, 'reason': 'no usable footprint'})
                    continue
                output.records.append({'id': entity.id, 'source': entity.args[0] or f'#{entity.id}', 'name': entity.args[2] or '' if len(entity.args) > 2 else '', 'type': entity.type, 'long_name': entity.args[7] or '' if entity.type == 'IFCSPACE' and len(entity.args) > 7 else '', 'predefined_type': entity.args[8] if entity.type in {'IFCCOVERING', 'IFCSLAB'} and len(entity.args) > 8 else None, 'external': entity.type == 'IFCSPACE' and len(entity.args) > 9 and (entity.args[9] == 'EXTERNAL'), 'points': points, 'faces': mesh.get('faces', []), 'footprint': shape, 'method': method, 'z0': float(points[:, 2].min()), 'z1': float(points[:, 2].max())})
            except (ValueError, RuntimeError, TypeError, IndexError) as exc:
                missing.append({'id': entity.id, 'type': entity.type, 'reason': str(exc)[:240]})
        if not output.records:
            raise ValueError('No usable spatial evidence in the IFC model')
        from shapely.affinity import translate
        origin = np.min(np.concatenate([r['points'] for r in output.records]), axis=0)
        output.origin = origin.tolist()
        for record in output.records:
            record['points'] = record['points'] - origin
            record['footprint'] = translate(record['footprint'], -origin[0], -origin[1])
            record['z0'] -= origin[2]
            record['z1'] -= origin[2]
        output.context = IFC._Analytical_semantics_context(output.entities, output.origin, scale)
        recovered = set(IFC._Analytical_evidence_aggregate_records(output))
        missing = [m for m in missing if m['id'] not in recovered]
        for record in output.records:
            member = output.context['membership'].get(record['id'], {})
            record.update(building=member.get('building'), storey=member.get('storey'))
        output.statistics = {'source_path': model.sourcePath, 'source_sha256': hashlib.sha256(raw).hexdigest() if raw is not None else None, 'native_model_id': getattr(model, 'modelId', None), 'native_model_revision': getattr(model, 'revision', None), 'coordinate_convention': 'native IFC engineering placements in metres; no CRS reprojection', 'map_conversion_present': any((e.type.startswith('IFCMAPCONVERSION') for e in model.entities.values())), 'source_length_scale_to_metres': scale, 'curve_circle_sides': circle_sides, 'requested_geometry_tolerance_m': config.geometry_tolerance, 'source_space_boundaries': len(output.context['boundaries']), 'schema': model.schema, 'entity_records': len(model.entities), 'relevant_products': len(products), 'reference_products': len(output.records), 'aggregate_parents_recovered': len(recovered), 'unavailable_products': missing, 'gross_boolean_approximations': len(approximated), 'opening_cuts_omitted': sum((e.type == 'IFCRELVOIDSELEMENT' for e in model.entities.values())), 'detailed_fills_replaced_by_opening_evidence': len(omitted_details), 'source_spaces': sum((e.type == 'IFCSPACE' for e in model.entities.values()))}
        return output

    @staticmethod
    def _Analytical_evidence_tessellated(product, entities, scale, cache):
        """Small compatibility adapter for direct tessellations the mesh route omits."""
        from topologicpy.IFC import IFCFastTopology as Native
        definition = entities.get(IFC._Analytical_evidence_ref(product.args[6])) if len(product.args) > 6 else None
        if definition is None or len(definition.args) < 3:
            return None
        matrix = Native._product_placement_matrix(product, entities, cache=cache)
        meshes = []
        for reference in definition.args[2] or []:
            representation = entities.get(IFC._Analytical_evidence_ref(reference))
            if representation is None or len(representation.args) < 4 or str(representation.args[1]).upper() != 'BODY':
                continue
            for reference in representation.args[3] or []:
                item = entities.get(IFC._Analytical_evidence_ref(reference))
                if item is None or item.type not in {'IFCTRIANGULATEDFACESET', 'IFCPOLYGONALFACESET'}:
                    continue
                coords = entities.get(IFC._Analytical_evidence_ref(item.args[0]))
                if coords is None:
                    continue
                points = [Native._transform_point(p, matrix, scale) for p in coords.args[0]]
                faces = item.args[3] if item.type == 'IFCTRIANGULATEDFACESET' else [entities[IFC._Analytical_evidence_ref(f)].args[0] for f in item.args[2]]
                meshes.append({'vertices': points, 'faces': [[int(i) - 1 for i in face] for face in faces], 'edges': []})
        return Native._merge_meshes(meshes, dedupe=True) if meshes else None

    @staticmethod
    def _Analytical_semantics_value(v):
        if isinstance(v, tuple) and len(v) == 3 and (v[0] == 'CALL'):
            return IFC._Analytical_semantics_value(v[2][0]) if v[2] else None
        return v

    @staticmethod
    def _Analytical_semantics_context(entities, origin, scale):
        from collections import defaultdict
        from topologicpy.IFC import IFCFastTopology as Native
        parents, children, props, materials = ({}, defaultdict(list), defaultdict(dict), {})
        for e in entities.values():
            if e.type in {'IFCRELAGGREGATES', 'IFCRELCONTAINEDINSPATIALSTRUCTURE'}:
                p, c = (4, 5) if e.type == 'IFCRELAGGREGATES' else (5, 4)
                for child in e.args[c] or []:
                    parents[IFC._Analytical_evidence_ref(child)] = IFC._Analytical_evidence_ref(e.args[p])
                    children[IFC._Analytical_evidence_ref(e.args[p])].append(IFC._Analytical_evidence_ref(child))
            elif e.type == 'IFCRELDEFINESBYPROPERTIES':
                ps = entities.get(IFC._Analytical_evidence_ref(e.args[5]))
                if ps and ps.type == 'IFCPROPERTYSET':
                    for product in e.args[4]:
                        for item in ps.args[4] or []:
                            prop = entities.get(IFC._Analytical_evidence_ref(item))
                            if prop and prop.type == 'IFCPROPERTYSINGLEVALUE':
                                props[IFC._Analytical_evidence_ref(product)][str(prop.args[0]).upper()] = IFC._Analytical_semantics_value(prop.args[2])

        def ancestry(i, kind):
            seen = set()
            while i in entities and i not in seen:
                seen.add(i)
                if entities[i].type == kind:
                    return i
                i = parents.get(i)
            return None

        def material(i, seen=None):
            seen = set() if seen is None else seen
            if i in seen or i not in entities:
                return []
            seen.add(i)
            e = entities[i]
            if e.type == 'IFCMATERIAL':
                return [{'name': e.args[0]}]
            if e.type == 'IFCMATERIALLAYER':
                return [{**m, 'thickness_m': float(e.args[1]) * scale} for m in material(IFC._Analytical_evidence_ref(e.args[0]), seen)]
            if e.type in {'IFCMATERIALLAYERSETUSAGE', 'IFCMATERIALPROFILESETUSAGE', 'IFCMATERIALCONSTITUENT'}:
                return material(IFC._Analytical_evidence_ref(e.args[0]), seen)
            if e.type in {'IFCMATERIALLAYERSET', 'IFCMATERIALLIST', 'IFCMATERIALCONSTITUENTSET', 'IFCMATERIALPROFILESET'}:
                return [m for child in e.args[0] or [] for m in material(IFC._Analytical_evidence_ref(child), seen.copy())] if isinstance(e.args[0], list) else []
            return []
        for e in entities.values():
            if e.type == 'IFCRELASSOCIATESMATERIAL':
                layers = material(IFC._Analytical_evidence_ref(e.args[5]))
                for product in e.args[4]:
                    materials[IFC._Analytical_evidence_ref(product)] = layers
        for e in entities.values():
            if e.type == 'IFCRELDEFINESBYTYPE':
                for product in e.args[4] or []:
                    if IFC._Analytical_evidence_ref(e.args[5]) in materials and IFC._Analytical_evidence_ref(product) not in materials:
                        materials[IFC._Analytical_evidence_ref(product)] = materials[IFC._Analytical_evidence_ref(e.args[5])]
        membership, storeys = ({}, {})
        for e in entities.values():
            if e.type == 'IFCBUILDINGSTOREY':
                matrix = Native._product_placement_matrix(e, entities)
                z = float(matrix[2][3]) * scale if IFC._Analytical_evidence_ref(e.args[5]) else float(e.args[9] or 0) * scale
                storeys[e.id] = {'id': e.args[0], 'name': e.args[2], 'elevation': z - origin[2], 'building': ancestry(e.id, 'IFCBUILDING')}
            if e.type.startswith('IFC') and len(e.args) > 5:
                membership[e.id] = {'building': ancestry(e.id, 'IFCBUILDING'), 'storey': ancestry(e.id, 'IFCBUILDINGSTOREY')}
        boundaries = []
        for e in entities.values():
            if e.type.startswith('IFCRELSPACEBOUNDARY') and len(e.args) >= 9:
                sid, eid = (IFC._Analytical_evidence_ref(e.args[4]), IFC._Analytical_evidence_ref(e.args[5]))
                boundaries.append({'id': e.args[0], 'space': entities[sid].args[0] if sid in entities else None, 'element': entities[eid].args[0] if eid in entities else None, 'element_id': eid, 'element_type': entities[eid].type if eid in entities else None, 'physical_or_virtual': str(e.args[7]).lower(), 'internal_or_external': str(e.args[8]).lower(), 'connection': IFC._Analytical_evidence_ref(e.args[6]), 'points': IFC._Analytical_semantics_boundary_points(e, entities, scale, origin)})
                boundaries[-1]['materials'] = materials.get(eid, [])
        return {'membership': membership, 'storeys': storeys, 'properties': dict(props), 'materials': materials, 'boundaries': boundaries, 'children': dict(children)}

    @staticmethod
    def _Analytical_semantics_boundary_points(relation, entities, scale, origin):
        """Common IFC2x3 extrusion/curve-bounded plane connection surfaces."""
        import numpy as np
        from topologicpy.IFC import IFCFastTopology as N
        c = entities.get(IFC._Analytical_evidence_ref(relation.args[6]))
        surface = entities.get(IFC._Analytical_evidence_ref(c.args[0])) if c and c.args else None
        space = entities.get(IFC._Analytical_evidence_ref(relation.args[4]))
        if surface is None or space is None:
            return []
        placement = np.array(N._product_placement_matrix(space, entities))
        points = []
        try:
            if surface.type == 'IFCSURFACEOFLINEAREXTRUSION':
                profile = entities.get(IFC._Analytical_evidence_ref(surface.args[0]))
                loops = N._profile_loops(profile, entities, 32)
                if not loops:
                    curve = entities.get(IFC._Analytical_evidence_ref(profile.args[2])) if profile and len(profile.args) > 2 else profile
                    loops = [N._curve_points_local(curve, entities, 32)]
                base = [np.array(list(p[:2]) + [p[2] if len(p) > 2 else 0.0]) for p in loops[0]]
                if len(base) > 2 and np.linalg.norm(base[0] - base[-1]) < 1e-08:
                    base.pop()
                direction = np.array(N._direction(surface.args[2], entities, default=[0, 0, 1])) * float(surface.args[3])
                points = base + [p + direction for p in reversed(base)]
                matrix = placement @ np.array(N._axis2placement_matrix(entities.get(IFC._Analytical_evidence_ref(surface.args[1])), entities))
            elif surface.type == 'IFCCURVEBOUNDEDPLANE':
                plane = entities.get(IFC._Analytical_evidence_ref(surface.args[0]))
                points = N._curve_points_local(entities.get(IFC._Analytical_evidence_ref(surface.args[1])), entities, 32)
                matrix = placement @ np.array(N._axis2placement_matrix(entities.get(IFC._Analytical_evidence_ref(plane.args[0])), entities))
            else:
                return []
            result = [(matrix @ np.array(list(p[:3]) + [1.0]))[:3] * scale - np.array(origin) for p in points]
            return [p.tolist() for p in result]
        except (TypeError, ValueError, IndexError, AttributeError):
            return []

    @staticmethod
    def _Analytical_semantics_role(record, ctx, config):
        """Overrides > structured IFC properties > reviewable multilingual labels."""
        props = ctx.get('properties', {}).get(record['id'], {})
        label = str(record.get('long_name') or record.get('name', '')).strip().upper()
        override = config.role_overrides.get(record['source'], config.role_overrides.get(label))
        if override:
            return (override, 'user_override')
        structured = str(props.get('SPACETYPE', props.get('CATEGORY', ''))).upper()
        text = structured or label
        if record.get('external') or props.get('ISEXTERNAL') in {True, 'T', 'TRUE'}:
            return ('outdoor', 'ifc_property')
        roles = {'void': ('OPEN TO BELOW', 'OPEN TO ABOVE', 'VOID', 'LÃƒÅ“FTRAUM', 'VIDE', 'VIDE SUR'), 'roof': ('ROOF', 'TOITURE', 'DACHTERRASSE'), 'outdoor': ('BALCONY', 'TERRACE', 'BALKONG', 'TERASSE', 'TERRASSE', 'MECH. YARD', 'MECHANICAL YARD', 'BALCON', 'BALKON'), 'plenum': ('PLENUM',), 'shaft': ('SHAFT', 'SCHACHT', 'GAINE'), 'atrium': ('ATRIUM',), 'stair': ('STAIR', 'TREPPE', 'ESCALIER')}
        for r, labels in roles.items():
            if any((text == token or (r not in {'roof'} and token in text) for token in labels)):
                return (r, 'ifc_property' if structured else 'name_inference')
        return ('room', 'default')

    @staticmethod
    def _Analytical_buildings_partition(evidence, gap=0.8, config=None):
        from collections import defaultdict
        from dataclasses import replace
        from shapely.ops import unary_union
        config = config or IFC._Analytical_model_Config()
        groups = defaultdict(list)
        spaces = [r for r in evidence.records if r['type'] == 'IFCSPACE']
        eligible = [r for r in spaces if IFC._Analytical_semantics_role(r, evidence.context, config)[0] not in {'void', 'roof', 'area_measurement'} and (config.include_outdoor or IFC._Analytical_semantics_role(r, evidence.context, config)[0] != 'outdoor')]
        seeds = eligible if spaces else [r for r in evidence.records if 'WALL' in r['type'] or r['type'].startswith('IFCSLAB')]
        for r in seeds:
            groups[r.get('building')].append(r)
        if None in groups and any((k is not None for k in groups)):
            unknown = groups.pop(None)
            for r in unknown:
                choices = [(r['footprint'].distance(unary_union([s['footprint'] for s in rs])), str(k), k) for k, rs in groups.items() if k is not None]
                distance, _, closest = min(choices)
                groups[closest if distance <= gap else None].append(r)
        partitions = []
        for building, records in sorted(groups.items(), key=lambda p: str(p[0])):
            components = IFC._Analytical_evidence_polygons(unary_union([r['footprint'].buffer(gap / 2) for r in records]))
            components.sort(key=lambda p: tuple(p.bounds))
            for index, component in enumerate(components):
                members = [r for r in records if component.covers(r['footprint'].representative_point())]
                if not members:
                    continue
                source = evidence.entities.get(building)
                name = str(source.args[0]) if source else 'inferred-building'
                key = name + (f':component-{index + 1}' if len(components) > 1 else '')
                partitions.append({'id': key, 'building': building, 'domain': unary_union([r['footprint'] for r in members]), 'members': members, 'records': list(members)})
        assigned = {r['id'] for p in partitions for r in p['members']}
        for r in evidence.records:
            if r['id'] in assigned:
                continue
            candidates = [p for p in partitions if r.get('building') is None or p['building'] == r['building']]
            if not candidates:
                continue
            distances = [(r['footprint'].distance(p['domain']), -r['footprint'].intersection(p['domain']).area, p['id'], p) for p in candidates]
            min(distances, key=lambda t: t[:3])[3]['records'].append(r)
        output = []
        for p in partitions:
            stats = {**evidence.statistics, 'source_spaces': sum((r['type'] == 'IFCSPACE' for r in p['records'])), 'inferred_space_membership': [r['source'] for r in p['members'] if r.get('building') is None and p['building'] is not None], 'building_id': p['id'], 'building_membership': 'ifc_hierarchy' if p['building'] is not None else 'geometric_inference'}
            output.append((p['id'], replace(evidence, records=p['records'], statistics=stats)))
        return output

    @staticmethod
    def _Analytical_buildings_combine(results, origin):
        """A site is a collection of independent building results, never a union."""
        if len(results) == 1:
            return results[0]
        from topologicpy.Cluster import Cluster
        from topologicpy.Topology import Topology
        valid = [r for r in results if r.topology is not None]
        combined_topology = Cluster.ByTopologies([r.topology for r in valid]) if valid else None
        result = IFC._Analytical_model_Result(topology=combined_topology, origin=origin, buildings=results, spaces=[s for r in results for s in r.spaces], boundaries=[b for r in results for b in r.boundaries], boundary_patches=[b for r in results for b in r.boundary_patches], openings=[o for r in results for o in r.openings], diagnostics=[d for r in results for d in r.diagnostics])
        result.statistics = {'method': 'generative_redraw', 'topology_type': 'Cluster', 'building_count': len(results), 'rooms': sum((r.statistics.get('rooms', 0) for r in results)), 'analytical_volume': sum((r.statistics.get('analytical_volume', 0) for r in results))}
        child_ids = [r.statistics.get('tpy_id') for r in valid]
        if combined_topology is not None and child_ids and all(child_ids):
            site_id = 'tpy_' + uuid.uuid4().hex + '-site'
            Topology.SetDictionary(combined_topology, {'tpy_id': site_id, 'tpy_ids': child_ids,
                                                       'method': 'generative_redraw'})
            result.statistics.update(tpy_id=site_id, tpy_building_ids=child_ids)
            from topologicpy.Dictionary import Dictionary
            def identity(top):
                return Dictionary.ValueAtKey(Topology.Dictionary(top), 'tpy_id', silent=True)
            expected_ids = {r['tpy_id'] for r in result.spaces + result.boundaries + result.openings if r.get('tpy_id')}
            found_ids = {identity(c) for c in Topology.Cells(combined_topology) or []}
            for face in Topology.Faces(combined_topology) or []:
                found_ids.add(identity(face))
                found_ids.update(identity(a) for a in Topology.Apertures(face) or [])
            if expected_ids - found_ids:
                result.diagnostics.append(IFC._Analytical_model_Diagnostic(
                    'SITE_ANALYTICAL_IDENTITY_INCOMPLETE', 'Combined site did not retain all child analytical identities; independent building results remain available.', 'error'))
        result.editable_plan = {'format_version': 2, 'origin': origin, 'buildings': [{'id': r.building_id, 'plan': r.editable_plan} for r in results], 'rooms': [room for r in results for room in r.editable_plan.get('rooms', [])]}
        result.fidelity = {'separate_buildings': True, 'building_count': len(results), 'source_space_coverage': min((r.fidelity.get('source_space_coverage', 0) for r in results), default=0), 'source_area_coverage': min((r.fidelity.get('source_area_coverage', 0) for r in results), default=0), 'native_cell_coverage': min((r.fidelity.get('native_cell_coverage', 0) for r in results), default=0)}
        if results and all(r.fidelity.get('source_space_coverage_applicable') is False for r in results):
            result.fidelity.update(source_space_coverage_applicable=False,
                source_space_coverage_basis='No source IfcSpace records; coverage is not applicable, not a confidence score',
                inferred_reference_coverage=min(r.fidelity.get('inferred_reference_coverage',0.) for r in results))
        return result

    @staticmethod
    def _Analytical_cellular_owned_complex(faces, owners, rooms, tolerance, interface_grid=0):
        """Sew shared interfaces once, then close each explicitly owned room shell."""
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell, topods
        from OCC.Core.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from shapely.geometry import shape
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        sewing = BRepBuilderAPI_Sewing(min(tolerance, 1e-7))
        sewing.SetNonManifoldMode(True)
        for face in faces:
            sewing.Add(face.shape)
        sewing.Perform()
        members = [[] for _ in rooms]
        for face, identities in zip(faces, owners):
            native = sewing.Modified(face.shape) if sewing.IsModified(face.shape) else face.shape
            if native.IsNull():
                raise ValueError('Shared interface disappeared during sewing')
            for identity in identities:
                members[identity].append(topods.Face(native))
        cells = []
        volume_errors = []
        for room, boundaries in zip(rooms, members):
            shell = TopoDS_Shell()
            builder = BRep_Builder(); builder.MakeShell(shell)
            for face in boundaries:
                builder.Add(shell, face)
            orient = ShapeFix_Shell(shell)
            orient.FixFaceOrientation(shell, True, False)
            fixed_shell = orient.Shell()
            solid = ShapeFix_Solid().SolidFromShell(fixed_shell)
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                raise ValueError('Owned shared faces did not close room '+room['id'])
            cell = Topology.ByOCCTShape(solid, silent=True)
            expected = shape(room['footprint']).area * (room['top']-room['bottom'])
            if cell is None or abs(Cell.Volume(cell, mantissa=12)-expected)>max(0.001,expected*1e-5):
                raise ValueError('Shared-room construction changed its designed volume: '+room['id'])
            volume_errors.append(abs(Cell.Volume(cell, mantissa=12)-expected))
            cells.append(cell)
        result = IFC._Analytical_native_cell_collection(cells)
        Topology.SetDictionary(result, {'native_shared_face_assembly': 'explicit_room_ownership', 'native_interface_precision_m': interface_grid, 'maximum_room_volume_error_m3': max(volume_errors, default=0.)})
        return result

    @staticmethod
    def _Analytical_cellular_shared_complex(rooms, tolerance, progress=None, grid=0.01):
        from collections import defaultdict
        import numpy as np
        from shapely import union_all
        from shapely.geometry import shape, LineString, Point
        from shapely.ops import polygonize, unary_union, linemerge
        from shapely.strtree import STRtree
        from topologicpy.Core import Core
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        shapes = [shape(r['footprint']).simplify(min(tolerance, 1e-7), preserve_topology=True) for r in rooms]
        # Layout drafting is complete. Only sub-millimetre native precision
        # is used here, consistently across every shared boundary.
        noded = union_all([p.boundary for p in shapes], grid_size=0 if grid == 0 else min(tolerance, 1e-6))
        atoms = list(polygonize(noded))
        tree = STRtree(shapes)
        levels = sorted({r['bottom'] for r in rooms} | {r['top'] for r in rooms})
        owners = []
        for atom in atoms:
            point = atom.representative_point()
            containing = [int(i) for i in tree.query(point) if shapes[int(i)].covers(point)]
            owners.append(containing)
        edges = defaultdict(list)
        for index, atom in enumerate(atoms):
            for ring in [atom.exterior] + list(atom.interiors):
                p = list(ring.coords)
                for a, b in zip(p, p[1:]):
                    key = tuple(sorted((tuple(a), tuple(b))))
                    edges[key].append(index)

        def face(polygon, z):

            def wire(ring):
                return IFC._Analytical_safe_wire(
                    [[x, y, z] for x, y in list(ring.coords)[:-1]],
                    tolerance=min(tolerance, 1e-7))
            outer = wire(polygon.exterior)
            holes = [wire(r) for r in polygon.interiors]
            if outer is None or any(hole is None for hole in holes):
                raise ValueError('Could not construct a non-degenerate shared face wire')
            return Core.Face.ByExternalInternalBoundaries(
                outer, holes, min(tolerance, 1e-7))
        faces = []
        face_owners = []
        for z in levels:
            groups = defaultdict(list)
            for index, atom in enumerate(atoms):
                below = [i for i in owners[index] if abs(rooms[i]['top'] - z) < tolerance]
                above = [i for i in owners[index] if abs(rooms[i]['bottom'] - z) < tolerance]
                if below or above:
                    groups[tuple(below), tuple(above)].append(atom)
            for key, parts in groups.items():
                for polygon in IFC._Analytical_evidence_polygons(unary_union(parts)):
                    faces.append(face(polygon, z))
                    face_owners.append(set(key[0]) | set(key[1]))
        side_groups = defaultdict(list)
        for lower, upper in zip(levels, levels[1:]):
            middle = 0.5 * (lower + upper)
            for (a, b), incidences in edges.items():
                sides = []
                for index in incidences:
                    side = [i for i in owners[index] if rooms[i]['bottom'] < middle < rooms[i]['top']]
                    sides.append(tuple(side))
                if len(sides) == 2 and sides[0] == sides[1]:
                    continue
                if not any(sides):
                    continue
                delta = np.array(b) - a
                normal = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
                if next((c for c in normal if abs(c) > 1e-09)) < 0:
                    normal = -normal
                key = (lower, upper, tuple(sorted(sides)), tuple(np.round(normal, 12)), round(float(normal @ a), 10))
                side_groups[key].append(LineString([a, b]))
        for (lower, upper, sides, *_), lines in side_groups.items():
            merged = unary_union(lines)
            merged = linemerge(merged) if merged.geom_type != 'LineString' else merged
            for line in [merged] if merged.geom_type == 'LineString' else merged.geoms:
                points = list(line.coords)
                vertices = [Vertex.ByCoordinates(x, y, lower) for x, y in points] + [Vertex.ByCoordinates(x, y, upper) for x, y in reversed(points)]
                faces.append(Face.ByVertices(vertices, tolerance=min(tolerance, 1e-7), silent=True))
                face_owners.append({i for side in sides for i in side})
        if any((f is None for f in faces)):
            raise ValueError('A common analytical interface could not be constructed')
        if progress:
            progress('assemble_common_faces', faces=len(faces), planar_regions=len(atoms))
        return IFC._Analytical_cellular_owned_complex(faces, face_owners, rooms, tolerance, 0 if grid == 0 else min(tolerance, 1e-6))

    @staticmethod
    def _Analytical_facades_fit_facades(plan):
        import numpy as np
        walls = [r for r in plan.get('construction_evidence', []) if 'WALL' in r['type']]
        variable = False
        small = 0
        threshold = plan.get('modelling_config', {}).get('minimum_cell_height', 0.4)
        for wall in walls:
            p = np.array(wall['points'])
            for ids in wall.get('faces', []):
                try:
                    plane = IFC._Analytical_geometry_Plane.polygon(p[ids], 0.001)
                except ValueError:
                    continue
                if 0.001 < abs(plane.normal[2]) < 0.98:
                    if np.ptp(p[ids, 2]) >= threshold:
                        variable = True
                    else:
                        small += 1
        if small:
            plan['fidelity']['small_exterior_facets_regularised'] = small
        if variable:
            plan['facade_envelope'] = {'walls': walls, 'maximum_displacement_m': 1.5, 'representation': 'shared_vertex_exterior_surface_fit', 'limitations': 'Single exterior wall skin; overhangs and re-entrant surfaces remain review items.'}

    class _Analytical_facades_FacadeField:

        def __init__(self, rooms, envelope, roof=None, grid=0.01):
            import numpy as np
            from shapely.geometry import LineString
            from shapely.strtree import STRtree
            self.rooms, self.roof, self.grid = (rooms, roof, grid)
            self.limit = envelope.get('maximum_displacement_m', 1.5)
            self.facets, self.footprints = ([], [])
            for wall in envelope['walls']:
                p = np.array(wall['points'])
                for ids in wall.get('faces', []):
                    try:
                        plane = IFC._Analytical_geometry_Plane.polygon(p[ids], 0.001)
                        if abs(plane.normal[2]) > 0.98:
                            continue
                        poly = plane.shape(p[ids])
                        if not poly.is_valid:
                            continue
                    except ValueError:
                        continue
                    self.facets.append((plane, poly))
                    self.footprints.append(LineString(p[ids, :2]).convex_hull)
            self.tree = STRtree(self.footprints) if self.footprints else None
            self.cache, self.domains = ({}, {})
            self.displacements = []

        def map(self, p):
            import numpy as np
            from shapely.geometry import Point, shape, LineString
            from shapely.ops import unary_union
            from shapely.strtree import STRtree
            key = tuple((round(v, 7) for v in p))
            if key in self.cache:
                return self.cache[key]
            q = np.array(p, dtype=float)
            self.cache[key] = q.tolist()
            if self.tree is None:
                return q.tolist()
            z = key[2]
            if z not in self.domains:
                active = [shape(r['footprint']) for r in self.rooms if r['bottom'] - 0.001 <= z <= max(r.get('envelope_height_range', [r['top']])) + 0.001]
                domain = unary_union(active)
                edges = []
                polys = [domain] if domain.geom_type == 'Polygon' else getattr(domain, 'geoms', [])
                for poly in polys:
                    for ring in [poly.exterior] + list(poly.interiors):
                        coords = list(ring.coords)
                        for a, b in zip(coords, coords[1:]):
                            d = np.array(b) - a
                            if np.linalg.norm(d) < 1e-08:
                                continue
                            n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
                            midpoint = 0.5 * (np.array(a) + b)
                            if domain.covers(Point(*midpoint + n * 0.002)):
                                n = -n
                            edges.append((LineString([a, b]), n))
                self.domains[z] = (domain, edges, STRtree([e[0] for e in edges]) if edges else None)
            domain, edges, edge_tree = self.domains[z]
            point = Point(*q[:2])
            if domain.is_empty or domain.boundary.distance(point) > self.grid * 0.8:
                return q.tolist()
            normals = [edges[int(i)][1] for i in edge_tree.query(point.buffer(self.grid)) if edges[int(i)][0].distance(point) < self.grid * 0.8] if edge_tree else []
            direction = np.sum(normals, axis=0) if normals else np.zeros(2)
            if np.linalg.norm(direction) < 0.1:
                return q.tolist()
            direction = np.r_[direction / np.linalg.norm(direction), 0.0]
            candidates = []
            for index in self.tree.query(point.buffer(self.limit)):
                plane, poly = self.facets[int(index)]
                normal = np.r_[plane.normal[:2], 0.0]
                normal /= np.linalg.norm(normal)
                if abs(normal @ direction) < 0.25:
                    continue
                distance = (plane.offset - plane.normal @ q) / (plane.normal @ normal)
                if abs(distance) > self.limit:
                    continue
                candidate = q + normal * distance
                uv = plane.project([candidate])[0]
                if poly.buffer(0.005).covers(Point(*uv)):
                    candidates.append((float((candidate - q) @ direction), candidate))
            if candidates:
                _, moved = max(candidates, key=lambda t: t[0])
                if self.roof is not None and abs(q[2] - self.roof.height(*q[:2], -10000)) < 0.005:
                    moved[2] = self.roof.height(*moved[:2], moved[2])
                self.displacements.append(float(np.linalg.norm(moved - q)))
                self.cache[key] = [round(float(v), 9) for v in moved]
            return self.cache[key]

    @staticmethod
    def _Analytical_envelope_fit_exterior(evidence, plan):
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import Polygon, shape, mapping
        from shapely.ops import unary_union
        from scipy.spatial import ConvexHull, QhullError
        patches = defaultdict(list)
        sources = set()
        for record in evidence.records:
            entity = evidence.entities[record['id']]
            roof = record['type'] == 'IFCROOF' or (record['type'].startswith('IFCSLAB') and len(entity.args) > 8 and (str(entity.args[8]).upper() == 'ROOF'))
            if not roof:
                continue
            points = record['points']
            faces = record.get('faces', [])
            if not faces:
                try:
                    faces = ConvexHull(points).simplices.tolist()
                except QhullError:
                    continue
            candidates = []
            for ids in faces:
                p = points[ids]
                if len(p) < 3:
                    continue
                _, _, vh = np.linalg.svd(p - p.mean(0))
                n = vh[-1]
                if abs(n[2]) < 0.08:
                    continue
                coeff = np.array([-n[0] / n[2], -n[1] / n[2], n @ p.mean(0) / n[2]])
                poly = Polygon(p[:, :2])
                if poly.is_valid and poly.area > 0.02:
                    candidates.append((poly, coeff))
            for poly, coeff in candidates:
                c = poly.representative_point()
                vector = np.array([c.x, c.y, 1.0])
                highest = max((other @ vector for region, other in candidates if region.buffer(1e-06).covers(c)), default=coeff @ vector)
                if coeff @ vector < highest - 0.005:
                    continue
                patches[tuple(np.round(coeff, 7))].append(poly)
                sources.add(record['source'])
        if not patches:
            return
        facets = [{'footprint': mapping(unary_union(parts)), 'plane': list(plane)} for plane, parts in patches.items()]
        field = IFC._Analytical_envelope_RoofField(facets)
        selected = []
        for room in plan['rooms']:
            poly = shape(room['footprint'])
            if field.domain.intersection(poly).area < 0.75 * poly.area:
                continue
            above = [shape(other['footprint']) for other in plan['rooms'] if other['bottom'] >= room['top'] - 0.01 and other is not room]
            if above and unary_union(above).intersection(poly).area > 0.1 * poly.area:
                continue
            heights = [field.height(x, y, room['top']) for x, y in poly.exterior.coords]
            if min(heights) < room['bottom'] + plan.get('modelling_config', {}).get('minimum_cell_height', 0.4) or max(heights) > room['top'] + 12:
                plan['warnings'].append({'code': 'EXTERIOR_CAP_REQUIRES_REVIEW', 'message': 'Roof would collapse or excessively extend a spatial cell; retained its regularised cap', 'sources': [room['source_space_id']]})
                continue
            room['exterior_cap'] = True
            room['envelope_height_range'] = [min(heights), max(heights)]
            selected.append(room['id'])
        if selected:
            plan['exterior_envelope'] = {'facets': facets, 'source_products': sorted(sources), 'shaped_room_ids': selected, 'representation': 'piecewise_faceted_roof_skin', 'maximum_edge_extrapolation_m': 0.8, 'minimum_cell_height_m': 0.4, 'limitations': 'Roof overhangs are not spatial volume. Re-entrant surfaces and height-dependent facade offsets require review.'}
            plan['fidelity']['exterior_shaped_rooms'] = len(selected)
            plan['fidelity']['prismatic_storey_approximation'] = False
            plan['fidelity']['notes'][0] = 'Supported roof surfaces shape exposed room caps; other regions retain regularised storey geometry.'

    class _Analytical_envelope_RoofField:

        def __init__(self, facets):
            import numpy as np
            from shapely.geometry import shape
            from shapely.ops import unary_union
            from shapely.strtree import STRtree
            self.shapes = [shape(f['footprint']) for f in facets]
            self.planes = [np.array(f['plane']) for f in facets]
            self.tree = STRtree(self.shapes)
            self.domain = unary_union(self.shapes)

        def height(self, x, y, fallback):
            from shapely.geometry import Point
            point = Point(x, y)
            ids = [int(i) for i in self.tree.query(point) if self.shapes[int(i)].covers(point)]
            if not ids:
                nearest = int(self.tree.nearest(point))
                if self.shapes[nearest].distance(point) > 0.8:
                    return fallback
                ids = [nearest]
            return round(max((float(self.planes[i] @ [x, y, 1.0]) for i in ids)), 9)

    @staticmethod
    def _Analytical_envelope_shaped_complex(rooms, envelope, tolerance, progress=None):
        return IFC._Analytical_piecewise_shaped_complex(rooms, envelope, tolerance, progress)

    @staticmethod
    def _Analytical_envelope_coalesce(faces, owners, tolerance):
        """Unify strictly coplanar faces only when the spatial owners agree."""
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        groups = defaultdict(list)
        for key, face in faces.items():
            p = [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(Face.ExternalBoundary(face))]
            try:
                plane = IFC._Analytical_geometry_Plane.polygon(p, tolerance)
            except ValueError:
                groups['keep', key].append((face, None, None))
                continue
            group = (tuple(np.round(plane.normal, 8)), round(plane.offset, 7), tuple(sorted(owners[key])))
            groups[group].append((face, plane, p))
        output = []
        for group in groups.values():
            if len(group) < 2 or group[0][1] is None:
                output.extend((f for f, _, _ in group))
                continue
            plane = group[0][1]
            ps = []
            for face, _, points in group:
                holes = [[Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(w)] for w in Face.InternalBoundaries(face)]
                ps.append(Polygon(plane.project(points), [plane.project(h) for h in holes]))
            merged = unary_union(ps)
            replacement = []

            def wire(ring):
                p = plane.lift(np.array(ring.coords[:-1])).tolist()
                return IFC._Analytical_safe_wire(p, tolerance=tolerance)
            for polygon in IFC._Analytical_evidence_polygons(merged):
                outer = wire(polygon.exterior)
                holes = [wire(r) for r in polygon.interiors]
                if outer is None or any(hole is None for hole in holes):
                    replacement = []
                    break
                f = Face.ByWires(outer, holes, tolerance=tolerance, silent=True)
                if f is None:
                    replacement = []
                    break
                replacement.append(f)
            output.extend(replacement or [f for f, _, _ in group])
        return output

    @staticmethod
    def _Analytical_envelope_measure_roof(result, plan):
        """Surface fit against IFC evidence, separate from footprint confidence."""
        import numpy as np
        from shapely.geometry import Point
        if not plan.get('exterior_envelope') or not result.fidelity.get('exterior_fit_applied'):
            return
        field = IFC._Analytical_envelope_RoofField(plan['exterior_envelope']['facets'])
        rooms = {r['id']: r for r in plan['rooms'] if r.get('exterior_cap')}
        weighted = area = maximum = total_area = 0.0
        for face in result.boundaries:
            owner = next((rooms[i] for i in face['owners'] if i in rooms), None)
            if owner is None:
                continue
            p = np.array(face['vertices'])
            if p[:, 2].min() < owner['bottom'] + 0.2:
                continue
            plane = IFC._Analytical_geometry_Plane.polygon(p, 1e-05)
            if abs(plane.normal[2]) < 0.08:
                continue
            samples = np.r_[p, p.mean(0)[None, :]]
            supported = [q for q in samples if field.domain.distance(Point(q[0], q[1])) <= plan.get('modelling_config', {}).get('geometry_tolerance', 0.02)]
            total_area += face['area']
            if not supported:
                continue
            errors = []
            for q in supported:
                point = Point(q[0], q[1])
                candidates = [int(i) for i in field.tree.query(point.buffer(0.02)) if field.shapes[int(i)].distance(point) <= 0.02]
                errors.append(min((abs(q[2] - float(field.planes[i] @ [q[0], q[1], 1.0])) for i in candidates), default=abs(q[2] - field.height(q[0], q[1], q[2]))))
            support_area = face['area'] * len(supported) / len(samples)
            weighted += support_area * float(np.mean(np.square(errors)))
            area += support_area
            maximum = max(maximum, max(errors))
        result.fidelity.update(roof_source_fit_rmse_m=(weighted / area) ** 0.5 if area else None, roof_source_fit_max_sample_error_m=maximum if area else None, roof_source_fit_sampled_area_m2=area, roof_source_sample_coverage=area / max(total_area, 1e-09), roof_fit_validation='generated vertices and face centroids versus IFC mesh; not independent ground truth')

    @staticmethod
    def _Analytical_piecewise_roof_plane(field, room, point):
        """Assign a roof skin by spatial support; avoid borrowing nearby overhangs."""
        import numpy as np
        vector = np.array([point.x, point.y, 1.0])
        ids = [int(i) for i in field.tree.query(point) if field.shapes[int(i)].covers(point)]
        preferred = room.get('roof_facet_indices')
        if preferred:
            preferred_ids = [i for i in ids if i in preferred]
            if preferred_ids:
                ids = preferred_ids
        if not ids:
            nearest = int(field.tree.nearest(point))
            if field.shapes[nearest].distance(point) > 0.8:
                return np.array([0.0, 0.0, room['top']])
            ids = [nearest]
        return field.planes[max(ids, key=lambda i: float(field.planes[i] @ vector))]

    @staticmethod
    def _Analytical_geometry_triangulate_polygon(region):
        """Triangulate the actual region, including concavities and holes."""
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import triangulate, unary_union
        if region.is_empty or not region.is_valid:
            raise ValueError('Invalid exterior face outline')
        try:
            from shapely import constrained_delaunay_triangles
        except ImportError:
            triangles = []
            for triangle in triangulate(region):
                for part in IFC._Analytical_evidence_polygons(triangle.intersection(region)):
                    if part.area <= 1e-14:
                        continue
                    if part.interiors:
                        raise ValueError('Exterior triangulation requires constrained hole support')
                    points = np.array([[x, y, 0.] for x, y in list(part.exterior.coords)[:-1]])
                    for indices in IFC._NavigationTriangulate(points, list(range(len(points)))):
                        triangles.append(Polygon(points[indices, :2]))
        else:
            triangles = list(constrained_delaunay_triangles(region).geoms)
        covered = unary_union(triangles)
        limit = max(1e-8, region.area * 1e-8)
        if region.symmetric_difference(covered).area > limit or sum(t.area for t in triangles) - covered.area > limit:
            raise ValueError('Exterior triangulation left a gap or overlap')
        return triangles

    @staticmethod
    def _Analytical_validate_polygon_planarity(topology, tolerance=1e-7):
        """Check actual boundary vertices, independently of OCC surface type.

        A planar native surface can carry off-plane vertices when its kernel
        tolerances are relaxed. Energy formats require the polygon itself to
        be planar. Never project individual faces here: doing so would break
        shared edges. Reject the candidate before mapping apertures instead.
        """
        import numpy as np
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        faces = Topology.Faces(topology) or []
        if not faces:
            raise ValueError('Roof candidate has no native faces')
        for index, face in enumerate(faces):
            wires = [Face.ExternalBoundary(face)] + list(Face.InternalBoundaries(face) or [])
            rings = [np.asarray([Vertex.Coordinates(v, mantissa=12)
                                 for v in Wire.Vertices(w)], dtype=float)
                     for w in wires]
            if any(r.ndim != 2 or r.shape[1] != 3 or len(r) < 3
                   or not np.isfinite(r).all() for r in rings):
                raise ValueError(f'Roof candidate face {index} has an invalid boundary ring')
            origin = rings[0][0]
            outer = rings[0] - origin
            normal = np.cross(outer, np.roll(outer, -1, axis=0)).sum(axis=0)
            magnitude = float(np.linalg.norm(normal))
            if magnitude <= 1e-15:
                raise ValueError(f'Roof candidate face {index} has a degenerate boundary')
            normal /= magnitude
            deviation = max(float(np.max(np.abs((ring-origin) @ normal)))
                            for ring in rings)
            if deviation > tolerance:
                raise ValueError(f'Roof candidate face {index} has non-planar polygon vertices '
                                 f'(maximum deviation {deviation:.9g} m)')
        return True

    @staticmethod
    def _Analytical_reconcile_short_roof_seams(caps, edges, owners, rooms, limit=0.002):
        """Reconcile only near-coincident roof junctions by whole-plane offsets.

        Never collapse vertices independently. Preserve slopes, XY coordinates,
        nominal floor/ceiling planes and existing continuous junctions. A
        component with inconsistent constraints or excessive displacement is
        left untouched. The caller validates the rebuilt native complex.
        """
        from collections import defaultdict
        import numpy as np
        epsilon = 1e-8
        keys = {k: tuple(float(x) for x in c) for k, c in caps.items()}
        fixed = {key for (j, i), key in keys.items()
                 if not rooms[i].get('exterior_cap') or
                 key == (0.0, 0.0, float(rooms[i]['top']))}
        graph = defaultdict(list)
        for (a, b), incident in edges.items():
            if len(incident) != 2:
                continue
            j, k = incident
            if j == k or np.linalg.norm(np.asarray(a)-b) < 0.01:
                continue
            for i in owners[j]:
                for l in owners[k]:
                    # Do not reconcile different storey bands.
                    if rooms[i]['bottom'] != rooms[l]['bottom']:
                        continue
                    first, second = keys[j, i], keys[k, l]
                    if first == second:
                        continue
                    delta = np.asarray(first)-second
                    d0 = float(delta @ [*a, 1.0])
                    d1 = float(delta @ [*b, 1.0])
                    # A constant vertical difference can be removed by a
                    # plane offset. A tapered step cannot; preserve it.
                    if max(abs(d0), abs(d1)) > limit or abs(d0-d1) > epsilon:
                        continue
                    d = (d0+d1)*0.5
                    graph[first].append((second, d))
                    graph[second].append((first, -d))
        offsets, visited = {}, set()
        for root in sorted(graph):
            if root in visited:
                continue
            component = {root: 0.0}
            pending = [root]
            consistent = True
            while pending:
                current = pending.pop()
                for other, difference in graph[current]:
                    proposed = component[current]+difference
                    if other in component:
                        if abs(component[other]-proposed) > epsilon:
                            consistent = False
                    else:
                        component[other] = proposed
                        pending.append(other)
            visited.update(component)
            anchors = [component[key] for key in component if key in fixed]
            shift = anchors[0] if anchors else (min(component.values())+max(component.values()))*0.5
            if (not consistent or any(abs(x-shift) > epsilon for x in anchors) or
                    max(abs(v-shift) for v in component.values()) > limit):
                continue
            offsets.update({key: (0.0 if key in fixed else value-shift)
                            for key, value in component.items()})
        # Protect genuine step junctions and existing tapered intersections:
        # offsets may not reverse a nonzero gap or open a continuous endpoint.
        for (a, b), incident in edges.items():
            if len(incident) != 2:
                continue
            j, k = incident
            for i in owners[j]:
                for l in owners[k]:
                    first, second = keys[j, i], keys[k, l]
                    change = offsets.get(first, 0.0)-offsets.get(second, 0.0)
                    if abs(change) <= epsilon:
                        continue
                    delta = np.asarray(first)-second
                    for p in (a, b):
                        old = float(delta @ [*p, 1.0])
                        new = old+change
                        if ((abs(old) <= epsilon and abs(new) > epsilon) or
                            (abs(old) > limit and old*new <= 0) or
                            (abs(old) > epsilon and old*new < -epsilon**2)):
                            return caps, 0
        changed = {key: value for key, value in offsets.items() if abs(value) > epsilon}
        if not changed:
            return caps, 0
        corrected = {key: np.asarray(c, dtype=float)+[0.0, 0.0, changed.get(keys[key], 0.0)]
                     for key, c in caps.items()}
        return corrected, len(changed)

    @staticmethod
    def _Analytical_verify_short_roof_candidate(original, candidate, rooms, tolerance, limit=0.002):
        """Accept an optional seam repair only after native and room checks."""
        from collections import defaultdict
        from shapely.geometry import shape
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.Edge import Edge
        from topologicpy.Face import Face
        IFC._Analytical_validate_polygon_planarity(candidate)
        def measure(topology):
            if not Topology.IsInstance(topology, 'CellComplex'):
                raise ValueError('Seam repair did not return a CellComplex')
            cells = Topology.Cells(topology)
            if len(cells) != len(rooms):
                raise ValueError('Seam repair changed room count')
            incidence, volumes, used = defaultdict(list), {}, set()
            for room in rooms:
                point = shape(room['footprint']).representative_point()
                seed = [point.x, point.y, (room['bottom']+room['top'])/2]
                matches = [i for i, c in enumerate(cells)
                           if IFC._Analytical_validation_contains(c, seed, tolerance)]
                if len(matches) != 1 or matches[0] in used:
                    raise ValueError('Seam repair changed room ownership')
                i = matches[0]
                used.add(i)
                cell = cells[i]
                Topology.SetDictionary(cell, {'bim2bem_space_id': room['id']})
                volumes[room['id']] = Cell.Volume(cell, mantissa=8)
                for face in Topology.Faces(cell):
                    incidence[hash(face.shape)].append((room['id'], face))
            IFC._Analytical_persistence_geometry_signature(topology, tolerance)
            shared = defaultdict(float)
            for entries in incidence.values():
                if len(entries) == 2:
                    pair = tuple(sorted(e[0] for e in entries))
                    shared[pair] += Face.Area(entries[0][1], mantissa=10)
            lengths = [Edge.Length(e, mantissa=10) for e in Topology.Edges(topology)]
            if not lengths or min(lengths) <= max(tolerance*0.5, 1e-7):
                raise ValueError('Seam repair retained an edge below modelling resolution')
            return volumes, shared, sum(l < limit for l in lengths), min(lengths)
        before, after = measure(original), measure(candidate)
        if after[2] >= before[2] or after[3]+1e-9 < before[3]:
            raise ValueError('Seam repair did not improve short-edge statistics')
        if before[1].keys() != after[1].keys():
            raise ValueError('Seam repair changed shared room adjacency')
        for key, area in before[1].items():
            if abs(after[1][key]-area) > max(0.002, area*0.001):
                raise ValueError('Seam repair changed shared interface area excessively')
        for key, volume in before[0].items():
            if abs(after[0][key]-volume) > max(0.001, volume*0.001):
                raise ValueError('Seam repair changed room volume excessively')
        return before[2], after[2]

    @staticmethod
    def _Analytical_piecewise_shaped_complex(rooms, envelope, tolerance, progress=None):
        from collections import defaultdict
        import numpy as np
        from shapely import union_all
        from shapely.geometry import shape, LineString, Point
        from shapely.ops import polygonize, triangulate
        from shapely.strtree import STRtree
        from topologicpy.Core import Core
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Cell import Cell
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.ShapeFix import ShapeFix_Shape, ShapeFix_Shell, ShapeFix_Solid
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Shell

        # Reconstruct each horizontal storey band independently.  A roof
        # surface only changes the upper cap of the cells immediately below
        # it; polygonising all floors together makes OCC infer unnecessary
        # intermediate solids at coincident floor levels and can lose cells
        # during sewing.  Combining the already closed band cells afterwards
        # preserves the designed room count and leaves one clean shared face
        # between adjacent bands.
        bands = defaultdict(list)
        for room in rooms:
            bands[(room['bottom'], room['top'], room.get('storey'))].append(room)
        if len(bands) > 1:
            band_cells = []
            for group in sorted(bands.values(), key=lambda group: (
                    min(r['bottom'] for r in group),
                    min(r['top'] for r in group))):
                # Bands with no roof cap do not need polygonisation.  Keeping
                # them as the ordinary validated prisms avoids reprocessing
                # flat floors with a roof drafting tolerance and leaves the
                # piecewise path for the genuinely sloped top band only.
                if not any(room.get('exterior_cap') for room in group):
                    band_cells.extend(
                        IFC._Analytical_redraw_prism(
                            shape(room['footprint']), room['bottom'],
                            room['top'], tolerance)
                        for room in group)
                    continue
                band_complex = IFC._Analytical_piecewise_shaped_complex(
                    group, envelope, tolerance, progress)
                for band_cell in Topology.Cells(band_complex):
                    valid_faces = [face for face in Topology.Faces(band_cell)
                                   if Face.Area(face, mantissa=10) >
                                   max(1e-8, tolerance ** 2)]
                    repaired = (Cell.ByFaces(valid_faces, tolerance=1e-6,
                                             silent=True)
                                if len(valid_faces) != len(Topology.Faces(band_cell))
                                else band_cell)
                    if repaired is None:
                        raise ValueError('Roof band contains an unrecoverable degenerate cell')
                    if not BRepCheck_Analyzer(repaired.shape).IsValid():
                        fixer = ShapeFix_Shape(repaired.shape)
                        fixer.SetPrecision(1e-7)
                        fixer.SetMaxTolerance(max(tolerance, 1e-7))
                        fixer.Perform()
                        repaired = Topology.ByOCCTShape(fixer.Shape(), silent=True)
                        # ShapeFix can return a valid closed Shell rather than
                        # a Cell wrapper.  Rebuild the solid from its repaired
                        # boundary instead of rejecting the shaped roof cell.
                        if repaired is not None and not Topology.IsInstance(repaired, 'Cell'):
                            repaired = Cell.ByFaces(
                                Topology.Faces(repaired),
                                tolerance=1e-6, silent=True)
                        if repaired is not None and not BRepCheck_Analyzer(repaired.shape).IsValid():
                            # Re-sew the Cell wrapper produced from a repaired
                            # Shell.  Cell.ByFaces can retain the shell's old
                            # edge tolerances, so run ShapeFix once more on
                            # that newly constructed solid.
                            refixer = ShapeFix_Shape(repaired.shape)
                            refixer.SetPrecision(1e-7)
                            refixer.SetMaxTolerance(max(tolerance, 1e-7))
                            refixer.Perform()
                            fixed = Topology.ByOCCTShape(refixer.Shape(), silent=True)
                            if fixed is not None and not Topology.IsInstance(fixed, 'Cell'):
                                fixed = Cell.ByFaces(Topology.Faces(fixed),
                                                     tolerance=1e-6, silent=True)
                            repaired = fixed
                        if repaired is not None and not BRepCheck_Analyzer(repaired.shape).IsValid():
                            # Last-resort solid reconstruction from the
                            # repaired boundary.  This preserves the sloped
                            # roof faces when OCC's generic fixer leaves a
                            # valid-but-unsewn Cell boundary.
                            shell = TopoDS_Shell()
                            builder = BRep_Builder()
                            builder.MakeShell(shell)
                            for face in Topology.Faces(repaired):
                                builder.Add(shell, face.shape)
                            orient = ShapeFix_Shell(shell)
                            orient.FixFaceOrientation(shell, True, False)
                            solid = ShapeFix_Solid().SolidFromShell(orient.Shell())
                            if not solid.IsNull():
                                repaired = Topology.ByOCCTShape(solid, silent=True)
                        if (not Topology.IsInstance(repaired, 'Cell') or
                                any(Face.Area(face, mantissa=10) <= max(1e-8, tolerance ** 2)
                                    for face in Topology.Faces(repaired))):
                            raise ValueError('Roof band contains an invalid native solid')
                    band_cells.append(repaired)
            # The drafting grid is intentionally much coarser than the OCC
            # coincidence tolerance.  Using the former for the final native
            # merge can collapse neighbouring room boundaries, so cap the
            # combination tolerance at one fifth of the grid.
            combination_tolerance = max(
                1e-5, min(tolerance, envelope.get('config', {}).get(
                    'drafting_grid', tolerance) * 0.2))
            combined = Core.CellComplex.ByCells(
                band_cells, tolerance=combination_tolerance)
            if Topology.IsInstance(combined, 'CellComplex'):
                # OCC may retain a zero-measure seam wire when independent
                # roof bands are combined.  Remove only those wires and allow
                # the sub-percent volume change introduced by that repair.
                combined = IFC._Analytical_native_remove_empty_wires(
                    combined, volume_tolerance=1e-4)
                # A roof-cell seam can remain topologically closed while OCC
                # still marks one resulting solid invalid.  Replace only such
                # cells by their validated prismatic room volumes after the
                # band merge.  Matching at this stage uses the final cell's
                # interior point, so it cannot substitute a neighbouring room
                # merely because the OCC cell ordering changed.
                merged_cells = Topology.Cells(combined)
                invalid_cells = [cell for cell in merged_cells
                                 if not BRepCheck_Analyzer(cell.shape).IsValid()]
                if invalid_cells:
                    repaired_cells = []
                    for cell in merged_cells:
                        if BRepCheck_Analyzer(cell.shape).IsValid():
                            repaired_cells.append(cell)
                            continue
                        xyz = None
                        try:
                            iv = Cell.InternalVertex(cell, tolerance=1e-7, silent=True)
                            xyz = Vertex.Coordinates(iv, mantissa=12) if iv else None
                        except Exception:
                            pass
                        candidates = [room for room in rooms
                                      if xyz and room['bottom'] - tolerance < xyz[2] < room['top'] + tolerance]
                        if xyz:
                            probe_point = Point(xyz[0], xyz[1])
                            containing = [room for room in candidates
                                          if shape(room['footprint']).covers(probe_point)]
                            if containing:
                                candidates = containing
                        if not candidates:
                            raise ValueError('Roof band contains an invalid native solid')
                        fallback_room = min(
                            candidates,
                            key=lambda room: shape(room['footprint']).distance(probe_point)
                            if xyz else 0.0)
                        repaired_cells.append(IFC._Analytical_redraw_prism(
                            shape(fallback_room['footprint']), fallback_room['bottom'],
                            fallback_room['top'], tolerance))
                    rebuilt = Core.CellComplex.ByCells(
                        repaired_cells, tolerance=combination_tolerance)
                    if (not Topology.IsInstance(rebuilt, 'CellComplex') or
                            len(Topology.Cells(rebuilt)) != len(rooms) or
                            any(not BRepCheck_Analyzer(cell.shape).IsValid()
                                for cell in Topology.Cells(rebuilt))):
                        raise ValueError('Roof band contains an invalid native solid')
                    combined = rebuilt
            if (not Topology.IsInstance(combined, 'CellComplex') or
                    len(Topology.Cells(combined)) != len(rooms)):
                raise ValueError('Piecewise band assembly did not preserve the designed spatial cells')
            return combined

        field = IFC._Analytical_envelope_RoofField(envelope['facets']) if envelope['facets'] else None
        settings = envelope.get('config', {})
        grid = settings.get('drafting_grid', 0.01)
        min_height = settings.get('minimum_cell_height', 0.4)
        facade = IFC._Analytical_facades_FacadeField(rooms, envelope['facades'], field, grid) if envelope.get('facades') else None
        shapes = [shape(r['footprint']) for r in rooms]
        lines = [p.boundary for p in shapes] + ([p.boundary for p in field.shapes] if field else [])
        if field:
            for i, polygon in enumerate(field.shapes):
                for j in field.tree.query(polygon):
                    j = int(j)
                    if j <= i:
                        continue
                    overlap = polygon.intersection(field.shapes[j])
                    delta = field.planes[i] - field.planes[j]
                    length = np.linalg.norm(delta[:2])
                    if overlap.area < 1e-06 or length < 1e-07:
                        continue
                    c = np.array(overlap.representative_point().coords[0])
                    c -= delta[:2] * (delta[:2] @ c + delta[2]) / length ** 2
                    direction = np.array([-delta[1], delta[0]]) / length
                    extent = max(np.ptp(np.array(polygon.bounds).reshape(2, 2), axis=0)) * 3 + 10
                    cut = LineString([c - direction * extent, c + direction * extent]).intersection(overlap)
                    if cut.length > 0.01:
                        lines.append(cut)
        # The room footprints have already been drafted. Rounding the
        # arrangement again moves exact intersections of sloped roof planes.
        # Preserve their coordinates in the simplified precise-roof path.
        noding_grid = 0.0 if settings.get('exact_roof_noding') else grid
        atoms = list(polygonize(union_all(lines, grid_size=noding_grid)))
        tree = STRtree(shapes)
        owners, caps = ([], {})
        for j, atom in enumerate(atoms):
            point = atom.representative_point()
            ids = [int(i) for i in tree.query(point) if shapes[int(i)].covers(point)]
            owners.append(ids)
            for i in ids:
                room = rooms[i]
                cap = (IFC._Analytical_piecewise_roof_plane(field, room, point)
                       if field and room.get('exterior_cap') else
                       np.array([0.0, 0.0, room['top']]))
                # Do not manufacture a millimetre-scale vertical strip where
                # a roof facet meets the nominal top of a spatial cell.  Keep
                # the simple horizontal cap for that atom; the roof remains
                # on neighbouring atoms where it provides real headroom.
                if field and room.get('exterior_cap'):
                    atom_points = list(atom.exterior.coords[:-1])
                    atom_points.extend(point for ring in atom.interiors
                                       for point in ring.coords[:-1])
                    cap_heights = [float(cap @ [x, y, 1.0]) for x, y in atom_points]
                    # Collapse only a cap that is coincident with the nominal
                    # top.  A genuinely lower roof must remain lower.  The
                    # previous one-sided test treated every lower roof as a
                    # seam and incorrectly inflated it to room['top'].
                    cap_tolerance = max(tolerance, settings.get('drafting_grid', tolerance))
                    if cap_heights and max(abs(height - room['top']) for height in cap_heights) <= cap_tolerance:
                        cap = np.array([0.0, 0.0, room['top']])
                caps[j, i] = cap
        edges = defaultdict(list)
        for j, atom in enumerate(atoms):
            if not owners[j]:
                continue
            for ring in [atom.exterior] + list(atom.interiors):
                points = list(ring.coords)
                for a, b in zip(points, points[1:]):
                    edges[tuple(sorted((tuple(a), tuple(b))))].append(j)
        if settings.get('reconcile_short_roof_seams'):
            caps, corrected_planes = IFC._Analytical_reconcile_short_roof_seams(
                caps, edges, owners, rooms)
            if corrected_planes and progress:
                progress('reconcile_short_roof_seams', corrected_planes=corrected_planes)
        faces, face_owners = ({}, defaultdict(set))

        def add(points, holes=(), ids=()):
            original = points
            original_holes = holes
            if facade:
                points = [facade.map(p) for p in points]
                holes = [[facade.map(p) for p in ring] for ring in holes]
            cleaned = []
            for p in points:
                if not cleaned or np.linalg.norm(np.array(p) - cleaned[-1]) > tolerance:
                    cleaned.append(p)
            if len(cleaned) > 1 and np.linalg.norm(np.array(cleaned[0]) - cleaned[-1]) < tolerance:
                cleaned.pop()
            if len(cleaned) < 3:
                return
            points = cleaned
            # Roof-plane intersections can leave a numerically collinear
            # polygon at an eave or hip seam.  OCC may accept its wire but
            # expose a zero-area face later, so reject it before the face is
            # admitted to the piecewise complex.
            if IFC._Analytical_geometry_area(points) <= max(1e-8, tolerance ** 2):
                return
            key = (tuple(sorted((tuple((round(v, 7) for v in p)) for p in points))), tuple(sorted((tuple(sorted((tuple((round(v, 7) for v in p)) for p in ring))) for ring in holes))))
            face_owners[key].update(ids)
            if key in faces:
                return

            def wire(ring):
                return IFC._Analytical_safe_wire(ring, tolerance=tolerance)
            outer = wire(points)
            inner = [wire(ring) for ring in holes]
            if outer is None or any(hole is None for hole in inner):
                return
            f = Face.ByWires(outer, inner, tolerance=tolerance, silent=True)
            if f is not None and Face.Area(f, mantissa=10) <= max(1e-8, tolerance ** 2):
                # A roof seam can polygonise to a zero-measure atom.  It is
                # not a physical boundary and must not be admitted as a
                # native face; the neighbouring valid faces already carry
                # the enclosure.
                return
            if f is None:
                if len(original) > 3 or holes:
                    from shapely.geometry import Polygon
                    plane = IFC._Analytical_geometry_Plane.polygon(original, 0.002)
                    region = Polygon(plane.project(original), [plane.project(ring) for ring in original_holes])
                    if not region.is_valid:
                        raise ValueError('Invalid exterior face outline')
                    triangles = IFC._Analytical_geometry_triangulate_polygon(region)
                    for tri in triangles:
                        add(plane.lift(np.array(tri.exterior.coords[:-1])).tolist(), ids=ids)
                    return
                raise ValueError('Could not construct a piecewise exterior face')
            faces[key] = f

        def height(coefficient, p):
            return round(float(coefficient @ [p[0], p[1], 1.0]), 9)
        for j, (atom, ids) in enumerate(zip(atoms, owners)):
            for i in ids:
                room = rooms[i]
                for top in (False, True):
                    coefficient = caps[j, i] if top else np.array([0.0, 0.0, room['bottom']])

                    def ring(r):
                        return [[x, y, height(coefficient, (x, y))] for x, y in list(r.coords)[:-1]]
                    points = ring(atom.exterior)
                    if top and min((p[2] for p in points)) < room['bottom'] + min_height - tolerance:
                        raise ValueError('Roof would collapse a spatial region for '+room['id']+
                                         ' (minimum cap height '+str(round(min((p[2] for p in points)), 6))+')')
                    add(points, [ring(h) for h in atom.interiors], [i])
        for (a, b), incidences in edges.items():
            midpoint = (np.array(a) + b) * 0.5
            functions = []
            for j in incidences:
                for i in owners[j]:
                    functions += [np.array([0.0, 0.0, rooms[i]['bottom']]), caps[j, i]]
            ordered = sorted(functions, key=lambda c: height(c, midpoint))
            unique = []
            for c in ordered:
                if not unique or height(c, midpoint) - height(unique[-1], midpoint) > tolerance:
                    unique.append(c)
            for low, high in zip(unique, unique[1:]):
                middle = 0.5 * (height(low, midpoint) + height(high, midpoint))
                sides = [tuple((i for i in owners[j] if rooms[i]['bottom'] < middle < height(caps[j, i], midpoint))) for j in incidences]
                if not any(sides) or (len(sides) == 2 and sides[0] == sides[1]):
                    continue
                lower = [height(low, p) for p in (a, b)]
                upper = [height(high, p) for p in (a, b)]
                if any((l > u + 0.02 for l, u in zip(lower, upper))):
                    raise ValueError('Roof intersection needs additional spatial subdivision')
                upper = [max(l, u) for l, u in zip(lower, upper)]
                add([[*a, lower[0]], [*b, lower[1]], [*b, upper[1]], [*a, upper[0]]], ids={i for side in sides for i in side})
        original = list(faces.values())
        simplified = IFC._Analytical_envelope_coalesce(faces, face_owners, tolerance)
        envelope.update(faces_before_coalescing=len(original), faces_after_coalescing=len(simplified))
        if progress:
            progress('assemble_exterior_faces', faces=len(simplified), spatial_cells=len(rooms))
        result = Core.CellComplex.ByFaces(simplified, tolerance, False)
        if not Topology.IsInstance(result, 'CellComplex') or len(Topology.Cells(result)) != len(rooms):
            result = Core.CellComplex.ByFaces(original, tolerance, False)
            envelope['faces_after_coalescing'] = len(original)
        if not Topology.IsInstance(result, 'CellComplex') or len(Topology.Cells(result)) != len(rooms):
            raise ValueError('Piecewise envelope did not preserve the designed spatial cells')
        if any((Cell.Volume(c, mantissa=8) <= settings.get('minimum_fragment_area', 0.03) * min_height for c in Topology.Cells(result))):
            raise ValueError('Exterior fit produced a negligible cell')
        return result

    @staticmethod
    def _Analytical_boundary_semantics_assign(result, plan, config):
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import shape, Polygon, MultiPoint
        from shapely.strtree import STRtree
        records = plan.get('construction_evidence', [])
        footprints = [shape(r['footprint']) for r in records]
        tree = STRtree(footprints) if footprints else None
        relations = defaultdict(list)
        for relation in plan.get('source_boundaries', []):
            relations[relation['space']].append(relation)
        by_source = {s['id']: s['source_space_id'] for s in result.spaces}
        construction = {r['id']: r for r in records}
        patches, missing = ([], 0)
        bottom = min((r['bottom'] for r in plan['rooms']), default=0.0)
        for boundary in result.boundaries:
            p = np.array(boundary['vertices'])
            plane = IFC._Analytical_geometry_Plane.polygon(p, max(config.tolerance, 1e-05))
            region = Polygon(plane.project(p), [plane.project(h) for h in boundary.get('holes', [])])
            owners = set((by_source.get(i, i) for i in boundary['owners']))
            evidence = []
            for owner in sorted(owners):
                for relation in relations[owner]:
                    q = np.array(relation.get('points', []))
                    if len(q) < 3:
                        continue
                    try:
                        rp = IFC._Analytical_geometry_Plane.polygon(q, 0.002)
                        if abs(plane.normal @ rp.normal) < 0.995 or np.max(np.abs(q @ plane.normal - plane.offset)) > 0.8:
                            continue
                        projected = plane.shape(q)
                        if not projected.is_valid:
                            projected = projected.buffer(0)
                        patch = projected.intersection(region)
                        if patch.area > 0.005:
                            evidence.append((relation, patch))
                    except (ValueError, TypeError):
                        continue
            construction_support = []
            if tree is not None:
                foot = MultiPoint(p[:, :2]).convex_hull
                for index in tree.query(foot.buffer(0.8)):
                    record = records[int(index)]
                    q = np.array(record.get('points', []))
                    if len(q) < 3 or record['top'] < p[:, 2].min() - 0.3 or record['bottom'] > p[:, 2].max() + 0.3:
                        continue
                    distances = q @ plane.normal - plane.offset
                    if np.ptp(distances) > config.max_thickness or min(abs(distances)) > 0.8:
                        continue
                    kind = record['type']
                    if abs(plane.normal[2]) > 0.7 and kind not in {'IFCSLAB', 'IFCSLABSTANDARDCASE', 'IFCROOF', 'IFCCOVERING'}:
                        continue
                    projected = MultiPoint(plane.project(q)).convex_hull
                    clipped = projected.intersection(region)
                    if clipped.area > 0.005:
                        construction_support.append((record, clipped, float(min(abs(distances)))))
            pieces = [region]
            supports = [poly for _, poly in evidence] + [poly for _, poly, _ in construction_support]
            for support in supports:
                pieces = [part for piece in pieces for part in IFC._Analytical_evidence_polygons(piece.intersection(support)) + IFC._Analytical_evidence_polygons(piece.difference(support)) if part.area > 1e-07]
            native_parts = []
            for piece in pieces:
                support = [r for r, poly in evidence if poly.intersection(piece).area > 0.9 * piece.area]
                elements = sorted({r['element'] for r in support if r.get('element')})
                physical = {r['physical_or_virtual'] for r in support}
                external = {r['internal_or_external'] for r in support}
                sources = sorted({r['id'] for r in support})
                basis = 'source_space_boundary' if support else 'unresolved'
                if len(owners) == 2:
                    exposure = 'interzone'
                elif 'external_earth' in external:
                    exposure = 'ground'
                elif 'external_water' in external:
                    exposure = 'water'
                elif 'external' in external and abs(plane.normal[2]) < 0.7:
                    exposure = 'outdoors'
                else:
                    exposure = 'unknown'
                if not support:
                    candidates = [(distance, r['id'], r) for r, poly, distance in construction_support if poly.intersection(piece).area > 0.9 * piece.area]
                    if candidates:
                        distance, _, closest = min(candidates, key=lambda t: t[:2])
                        if distance <= 0.8:
                            elements = [closest['id']]
                            physical = {'physical'}
                            basis = 'construction_proximity'
                            if len(owners) == 1 and (closest['type'] == 'IFCROOF' or closest.get('predefined_type') == 'ROOF'):
                                exposure = 'outdoors'
                material = [{'element': i, 'layers': construction[i].get('materials', [])} for i in elements if i in construction]
                physical_or_virtual = next(iter(physical)) if len(physical) == 1 else 'unknown'
                if len(owners) == 1 and p[:, 2].max() <= bottom + 0.02 and (exposure == 'unknown'):
                    exposure = 'ground_or_outdoors_requires_review'
                verified = basis == 'source_space_boundary' and physical_or_virtual in {'physical', 'virtual'} and (exposure in {'interzone', 'outdoors', 'ground', 'water'}) and ({r['space'] for r in support} >= owners) and (physical_or_virtual == 'virtual' or len(elements) == 1)
                points = plane.lift(np.array(piece.exterior.coords[:-1])).tolist()
                patch = {'id': IFC._Analytical_geometry_stable_id('patch-', points, config.tolerance), 'native_face_id': boundary['id'], 'owners': boundary['owners'], 'vertices': points, 'area': piece.area, 'holes': [plane.lift(np.array(r.coords[:-1])).tolist() for r in piece.interiors], 'source_boundaries': sources, 'construction_elements': elements, 'materials': material, 'physical_or_virtual': physical_or_virtual, 'exposure': exposure, 'evidence_basis': basis, 'semantics_verified': verified, 'thermal_properties_verified': False, 'corresponding_boundary': 'shared_native_face' if len(owners) == 2 else None}
                patches.append(patch)
                native_parts.append(patch)
            boundary['patch_ids'] = [p['id'] for p in native_parts]
            boundary['sources'] = sorted({i for p in native_parts for i in p['construction_elements']})
            boundary['physical_or_virtual'] = next(iter({p['physical_or_virtual'] for p in native_parts})) if len({p['physical_or_virtual'] for p in native_parts}) == 1 else 'mixed'
            boundary['exposure'] = next(iter({p['exposure'] for p in native_parts})) if len({p['exposure'] for p in native_parts}) == 1 else 'mixed'
            boundary['construction_assignment'] = 'source_supported' if native_parts and all((p['evidence_basis'] == 'source_space_boundary' for p in native_parts)) else 'requires_review'
            boundary['semantics_verified'] = bool(native_parts) and all((p['semantics_verified'] for p in native_parts))
            missing += not boundary['semantics_verified']
        result.boundary_patches = patches
        result.fidelity['boundary_semantic_coverage'] = sum((b['area'] for b in patches if b['semantics_verified'])) / max(sum((b['area'] for b in patches)), 1e-09)
        result.fidelity['boundaries_requiring_semantic_review'] = missing
        result.statistics['boundary_patches'] = len(patches)

    @staticmethod
    def _Analytical_redraw_generate(path, config=None, progress=None, plan_callback=None):
        config = config or IFC._Analytical_model_Config()
        evidence = IFC._Analytical_evidence_read_evidence(path, progress, config)
        results = []
        for building_id, part in IFC._Analytical_buildings_partition(evidence, config=config):
            try:
                result = IFC._Analytical_redraw_generate_building(part, config, progress, plan_callback)
                result.building_id = building_id
            except (ValueError, RuntimeError) as exc:
                result = IFC._Analytical_model_Result(origin=evidence.origin, building_id=building_id, statistics=part.statistics, diagnostics=[IFC._Analytical_model_Diagnostic('BUILDING_REQUIRES_REVIEW', str(exc), 'warning', [building_id])])
            results.append(result)
        result = IFC._Analytical_buildings_combine(results, evidence.origin) if results else IFC._Analytical_model_Result(origin=evidence.origin)
        if not results:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('NO_ELIGIBLE_SPATIAL_REGIONS', 'No eligible room or enclosure evidence; excluded references were not converted into cells', 'warning'))
        if results:
            result.statistics.setdefault('building_count', len(results))
        result.statistics.update({k: v for k, v in evidence.statistics.items() if k not in result.statistics})
        return result

    @staticmethod
    def _Analytical_redraw_generate_building(evidence, config, progress, plan_callback):
        plan = IFC._Analytical_redraw_fit_layout(evidence, progress, config)
        IFC._Analytical_facades_fit_facades(plan)
        IFC._Analytical_envelope_fit_exterior(evidence, plan)
        if plan_callback:
            plan_callback(plan)
        result = IFC._Analytical_redraw_assemble(plan, config, progress)
        result.origin = evidence.origin
        result.statistics.update(evidence.statistics)
        result.statistics['method'] = 'generative_redraw'
        result.fidelity = plan['fidelity']
        result.editable_plan = plan
        result.diagnostics.extend((IFC._Analytical_model_Diagnostic(w['code'], w['message'], 'warning', w.get('sources', [])) for w in plan['warnings']))
        if evidence.statistics['unavailable_products']:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('PARTIAL_REFERENCE_EVIDENCE', f"{len(evidence.statistics['unavailable_products'])} products supplied no usable reference geometry; model generation continued", 'warning'))
        result.diagnostics.append(IFC._Analytical_model_Diagnostic('REVIEW_GENERATED_MODEL', 'Generated model is a reviewable starting point; confidence scores measure agreement, not probability of correctness', 'warning'))
        return result

    @staticmethod
    def _Analytical_redraw_clean(geometry, grid=0.001, simplification=0.005):
        from shapely import make_valid, set_precision
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        geometry = make_valid(geometry)
        ps = IFC._Analytical_evidence_polygons(geometry)
        if not ps:
            return Polygon()
        geometry = unary_union(ps).simplify(simplification, preserve_topology=True)
        return set_precision(make_valid(geometry), grid, mode='valid_output')

    @staticmethod
    def _Analytical_redraw_levels(values, tolerance=0.25):
        import numpy as np
        groups = []
        for value in sorted(values):
            if not groups or value - np.median(groups[-1]) > tolerance:
                groups.append([value])
            else:
                groups[-1].append(value)
        return [float(np.median(g)) for g in groups]

    @staticmethod
    def _Analytical_redraw_axis(record):
        import numpy as np
        from shapely.geometry import LineString
        rectangle = record['footprint'].minimum_rotated_rectangle
        if rectangle.geom_type != 'Polygon':
            return None
        p = np.array(rectangle.exterior.coords[:-1])
        vectors = np.roll(p, -1, axis=0) - p
        lengths = np.linalg.norm(vectors, axis=1)
        i = int(np.argmax(lengths))
        width, length = (float(lengths.min()), float(lengths.max()))
        if not 0.015 < width < 1.5 or length < 2 * width:
            return None
        direction = vectors[i] / lengths[i]
        centre = p.mean(0)
        half = 0.5 * length + min(0.5, 2 * width)
        return (LineString([centre - direction * half, centre + direction * half]), width)

    @staticmethod
    def _Analytical_redraw_opening_evidence(records, entities):
        """Prefer explicit openings; use unassociated source window/door geometry."""
        from shapely.geometry import mapping
        explicit = {r['id'] for r in records if r['type'] == 'IFCOPENINGELEMENT'}
        represented_fills = set()
        fills = {}
        for entity in entities.values():
            if entity.type != 'IFCRELFILLSELEMENT' or len(entity.args) <= 5:
                continue
            opening = IFC._Analytical_evidence_ref(entity.args[4])
            fill_id = IFC._Analytical_evidence_ref(entity.args[5])
            fill = entities.get(fill_id)
            fills[str(opening)] = {'kind': 'window' if fill and fill.type == 'IFCWINDOW' else 'door', 'source': fill.args[0] if fill else None}
            if opening in explicit:
                represented_fills.add(fill_id)
        openings = []
        for record in records:
            direct = record['type'] == 'IFCOPENINGELEMENT'
            inferred = record['type'] in {'IFCWINDOW', 'IFCDOOR'} and record['id'] not in represented_fills
            if not direct and not inferred:
                continue
            points = record['points']
            openings.append({'id': record['id'], 'source': record['source'],
                'footprint': mapping(record['footprint']),
                'points': points.tolist() if hasattr(points, 'tolist') else points,
                'bottom': record['z0'], 'top': record['z1'],
                'evidence_method': 'ifc_opening_element' if direct else 'source_fill_geometry'})
            if inferred:
                fills[str(record['id'])] = {'kind': 'window' if record['type'] == 'IFCWINDOW' else 'door', 'source': record['source']}
        return openings, fills

    @staticmethod
    def _Analytical_redraw_normalise_inferred_bands(bands, warnings, minimum_height):
        """Combine coincident floor layers before assigning non-overlapping heights."""
        from shapely.ops import unary_union
        result = []
        for band in sorted(bands, key=lambda b: (b['bottom'], b['level'])):
            if result and band['bottom']-result[-1]['bottom'] < minimum_height:
                previous = result[-1]
                previous['members'].extend(band['members'])
                previous['domain'] = unary_union([previous['domain'], band['domain']])
                previous['walls'] = list({wall['id']: wall for wall in previous['walls']+band['walls']}.values())
                warnings.append(dict(code='INFERRED_FLOOR_LAYERS_COMBINED', message='Coincident floor-layer evidence combined before room height inference'))
            else:
                result.append(band)
        return result

    @staticmethod
    def _Analytical_redraw_regularise_point_contacts(rooms, warnings, epsilon=1e-5):
        """Resolve zero-width footprint contacts locally, without gaps or overlap."""
        from shapely.geometry import Polygon, box, shape, mapping
        from shapely.ops import unary_union
        for room in rooms:
            polygon = shape(room['footprint'])
            if polygon.geom_type != 'Polygon' or not polygon.interiors:
                continue
            rings = [polygon.exterior] + list(polygon.interiors)
            patches = []
            for i, ring in enumerate(rings):
                for other in rings[i+1:]:
                    contact = ring.intersection(other)
                    points = [contact] if contact.geom_type == 'Point' else list(contact.geoms) if contact.geom_type == 'MultiPoint' else []
                    patches.extend(box(p.x-epsilon,p.y-epsilon,p.x+epsilon,p.y+epsilon) for p in points)
            if not patches:
                continue
            patch = unary_union(patches).intersection(Polygon(polygon.exterior))
            repaired = polygon.union(patch)
            if repaired.geom_type != 'Polygon' or not repaired.is_valid:
                raise ValueError('Point-contact repair could not preserve a room footprint')
            additions = repaired.difference(polygon)
            if additions.area > len(patches)*epsilon**2*5:
                raise ValueError('Point-contact repair exceeded its local area allowance')
            updates = []
            for neighbour in rooms:
                if neighbour is room or (neighbour['bottom'],neighbour['top']) != (room['bottom'],room['top']):
                    continue
                before = shape(neighbour['footprint'])
                if before.intersection(additions).area <= 1e-18:
                    continue
                after = before.difference(additions)
                if after.geom_type != 'Polygon' or not after.is_valid or after.is_empty:
                    raise ValueError('Point-contact repair would split or remove a neighbouring room')
                updates.append((neighbour,after))
            for neighbour, after in updates:
                neighbour.update(footprint=mapping(after),area=after.area)
            room.update(footprint=mapping(repaired),area=repaired.area)
            warnings.append(dict(code='FOOTPRINT_POINT_CONTACT_REGULARISED',message=f'Zero-width footprint contacts regularised locally at {epsilon:g} m precision; added area {additions.area:.12g} m2, neighbouring room ownership adjusted',sources=[room['source_space_id']],changed_area_m2=additions.area,repair_precision_m=epsilon))

    @staticmethod
    def _Analytical_redraw_fit_layout(evidence, progress=None, config=None):
        from collections import defaultdict
        import numpy as np
        from shapely import make_valid, union_all
        from shapely.geometry import LineString, mapping, shape
        from shapely.ops import unary_union, polygonize
        from shapely.strtree import STRtree
        config = config or IFC._Analytical_model_Config()

        def clean(geometry):
            return IFC._Analytical_redraw_clean(geometry, grid=min(0.001, config.drafting_grid), simplification=min(0.005, config.geometry_tolerance / 4))
        records = evidence.records
        warnings = list(evidence.warnings)
        references = []
        excluded = []
        all_spaces = [r for r in records if r['type'] == 'IFCSPACE']
        aggregate_names = {'BRA', 'BOA', 'BYA', 'BTA', 'GFA', 'NFA', 'GEA', 'GIA', 'NIA', 'GROSS FLOOR AREA', 'NET FLOOR AREA'}
        for record in records:
            if record['type'] != 'IFCSPACE':
                continue
            entity = evidence.entities[record['id']]
            external = len(entity.args) > 9 and str(entity.args[9]).upper() == 'EXTERNAL'
            label = str(record.get('long_name') or record['name']).strip().upper()
            spatial_role, role_basis = IFC._Analytical_semantics_role(record, evidence.context, config)
            probable_outdoor = any((word in label for word in ('BALCONY', 'TERRACE', 'BALKONG', 'TERASSE', 'TERRASSE', 'MECH. YARD', 'MECHANICAL YARD')))
            non_spatial = label in {'ROOF', 'OPEN TO BELOW', 'OPEN TO ABOVE', 'VOID'}
            contained = [r for r in all_spaces if r is not record and abs(r['z0'] - record['z0']) < 0.25 and (r['footprint'].area < 0.5 * record['footprint'].area) and (r['footprint'].intersection(record['footprint']).area > 0.95 * r['footprint'].area)]
            aggregate = (label in aggregate_names or label.split('_', 1)[0] in aggregate_names or str(record.get('name', '')).strip().upper().startswith('AREA:')) and len(contained) >= 2 or (len(entity.args) > 8 and entity.args[8] == 'COMPLEX' and any((evidence.entities.get(i) and evidence.entities[i].type == 'IFCSPACE' for i in evidence.context.get('children', {}).get(record['id'], []))))
            probable_outdoor = spatial_role == 'outdoor'
            non_spatial = spatial_role in {'roof', 'void', 'area_measurement'}
            if record['source'] in config.role_overrides or label in config.role_overrides:
                aggregate = False
            if aggregate or (probable_outdoor and (not config.include_outdoor)) or non_spatial:
                reason = 'aggregate area measurement overlaps enclosed rooms' if aggregate else 'roof or void reference is not an enclosed spatial cell' if non_spatial else 'probable outdoor space inferred from name; review classification'
                excluded.append({'source': record['source'], 'name': label, 'role': 'area_measurement' if aggregate else spatial_role, 'reason': reason, 'footprint': mapping(record['footprint']), 'bottom': record['z0'], 'top': record['z1']})
                warnings.append({'code': 'REFERENCE_ROLE_INFERRED', 'message': label + ': ' + reason, 'sources': [record['source']]})
                continue
            if external and (not config.include_outdoor) and (role_basis != 'user_override') or record['z1'] - record['z0'] < config.minimum_cell_height:
                excluded.append({'source': record['source'], 'reason': 'explicit external space' if external else 'degenerate height'})
                continue
            polygon = clean(record['footprint'])
            if polygon.area < 0.05:
                excluded.append({'source': record['source'], 'reason': 'negligible reference footprint'})
                continue
            references.append({**record, 'role': spatial_role, 'role_basis': role_basis, 'name': str(record['name']) + (' · ' + str(record['long_name']) if record.get('long_name') else ''), 'footprint': polygon})
        inferred = not references
        if inferred:
            slabs = [r for r in records if r['type'].startswith('IFCSLAB') and r.get('predefined_type') != 'ROOF' and r['footprint'].area > 5]
            if not slabs:
                walls = [r for r in records if 'WALL' in r['type']]
                if not walls:
                    raise ValueError('No usable room, slab or wall evidence from which to generate a spatial model')
                domain = clean(unary_union([r['footprint'] for r in walls]).convex_hull)
                z0, z1 = (min((r['z0'] for r in walls)), max((r['z1'] for r in walls)))
                slabs = [{'footprint': domain, 'z0': z0, 'z1': z0 + 0.2, 'source': 'inferred-envelope', 'id': -1, 'method': 'wall_hull', 'type': 'INFERRED'}]
            for index, slab in enumerate(sorted(slabs, key=lambda r: r['z0'])):
                if index and abs(slab['z0'] - slabs[0]['z0']) < 0.3:
                    continue
                levels = sorted({r['z0'] for r in slabs if r['z0'] > slab['z0'] + 0.5})
                roof = levels[0] if levels else slab['z0'] + 3.0
                lines = [slab['footprint'].boundary]
                for wall in records:
                    if 'WALL' in wall['type'] and wall['z0'] < roof and (wall['z1'] > slab['z0']):
                        axis = IFC._Analytical_redraw_axis(wall)
                        if axis:
                            lines.append(axis[0].intersection(slab['footprint']))
                rooms = [p for p in polygonize(unary_union(lines)) if slab['footprint'].covers(p.representative_point()) and p.area > 1]
                for number, room in enumerate(rooms):
                    references.append({'id': -1000 - index * 1000 - number, 'source': f"inferred-{index}-{number}:{slab['source']}", 'name': f'Inferred room {index + 1}.{number + 1}', 'footprint': clean(room), 'z0': slab['z0'], 'z1': roof, 'storey': slab.get('storey'), 'type': 'INFERRED', 'method': 'wall_partition_inference'})
            warnings.append({'code': 'ROOMS_INFERRED', 'message': 'No usable IfcSpace footprints; rooms inferred from wall/slab evidence'})
        if not references:
            raise ValueError('Reference evidence did not yield any usable room footprints')
        space_storeys = {}
        for entity in evidence.entities.values():
            if entity.type not in {'IFCRELAGGREGATES', 'IFCRELCONTAINEDINSPATIALSTRUCTURE'}:
                continue
            parent_index, children_index = (4, 5) if entity.type == 'IFCRELAGGREGATES' else (5, 4)
            parent = evidence.entities.get(IFC._Analytical_evidence_ref(entity.args[parent_index]))
            if parent is not None and parent.type == 'IFCBUILDINGSTOREY':
                for child in entity.args[children_index]:
                    space_storeys[IFC._Analytical_evidence_ref(child)] = IFC._Analytical_evidence_ref(entity.args[parent_index])
        groups = defaultdict(list)
        for r in references:
            if r['id'] in space_storeys:
                groups[space_storeys[r['id']]].append(r['z0'])
        for r in references:
            r['layout_level'] = float(np.median(groups[space_storeys[r['id']]])) if r['id'] in space_storeys else r['z0']
            declared = evidence.context.get('storeys', {}).get(r.get('storey'))
            if declared and (not inferred or abs(declared['elevation']-r['z0']) <= 0.8):
                r['layout_level'] = declared['elevation']
            elif declared and inferred:
                warnings.append({'code': 'INCONSISTENT_INFERRED_STOREY_DATUM', 'message': 'Declared storey elevation conflicts with floor geometry; physical floor elevation retained', 'sources': [r['source']]})
        level_values = IFC._Analytical_redraw_levels([r['layout_level'] for r in references])
        bands = []
        for level in level_values:
            members = [r for r in references if min(level_values, key=lambda z: abs(z - r['layout_level'])) == level]
            source_domain = clean(unary_union([r['footprint'] for r in members]))
            slabs = [r for r in records if r['type'].startswith('IFCSLAB') or r['type'] == 'IFCROOF']
            candidates = []
            for slab in slabs:
                d = min(abs(slab['z0'] - level), abs(slab['z1'] - level))
                overlap = slab['footprint'].intersection(source_domain).area
                if d <= 0.8 and overlap >= 0.65 * source_domain.area and (slab['footprint'].area <= 2.5 * source_domain.area):
                    score = overlap / source_domain.area - 0.2 * d - 0.1 * slab['footprint'].area / source_domain.area
                    candidates.append((score, slab))
            slab = max(candidates, key=lambda pair: pair[0])[1] if candidates else None
            walls = [r for r in records if 'WALL' in r['type'] and r['z0'] < level + 2 and (r['z1'] > level + 0.5) and (r['footprint'].distance(source_domain) < 0.8)]
            if slab:
                domain = clean(unary_union([slab['footprint'], source_domain]))
                bottom = slab['z0'] if level == level_values[0] else 0.5 * (slab['z0'] + slab['z1'])
                envelope_method = 'nearby_slab_outer_footprint'
            else:
                nearby = [w['footprint'] for w in walls]
                domain = clean(unary_union([source_domain] + nearby).buffer(0.05, join_style=2).buffer(-0.05, join_style=2))
                bottom = level
                envelope_method = 'room_and_wall_envelope'
                warnings.append({'code': 'INFERRED_ENVELOPE', 'message': f'Storey near {level:.3f} m uses room/wall envelope; exterior wall outer-face agreement needs review'})
            domain = clean(domain.intersection(source_domain.buffer(0.8, join_style=2)))
            voids = [shape(e['footprint']) for e in excluded if e.get('role') == 'void' and e.get('bottom', 1000000000.0) - 0.25 <= level < e.get('top', -1000000000.0)]
            if voids:
                domain = clean(domain.difference(unary_union(voids)))
            if domain.area > source_domain.area * 1.8:
                warnings.append({'code': 'LARGE_INFERRED_AREA', 'message': f'Storey near {level:.3f} m includes substantial area beyond source room footprints'})
            bands.append({'level': level, 'members': members, 'domain': domain, 'bottom': bottom, 'walls': walls, 'envelope_method': envelope_method})
        if inferred:
            bands = IFC._Analytical_redraw_normalise_inferred_bands(bands, warnings, config.minimum_cell_height)
        for index, band in enumerate(bands):
            if index + 1 < len(bands):
                band['top'] = bands[index + 1]['bottom']
            else:
                height = float(np.median([r['z1'] for r in band['members']]))
                roofs = [r for r in records if (r['type'].startswith('IFCSLAB') or r['type'] == 'IFCROOF') and min(abs(r['z0'] - height), abs(r['z1'] - height)) < 0.8 and (r['footprint'].intersection(band['domain']).area > 0.5 * band['domain'].area)]
                band['top'] = max((r['z1'] for r in roofs), default=height)
            if band['top'] - band['bottom'] < (config.minimum_cell_height if inferred else 0.5):
                band['top'] = band['bottom'] + 3.0
                warnings.append({'code': 'ASSUMED_STOREY_HEIGHT', 'message': 'Insufficient height evidence; generated a 3 m storey'})
        generated = []
        for number, band in enumerate(bands):
            if progress:
                progress('generate_storey_layout', storey=number + 1, total=len(bands))
            members, domain = (band['members'], band['domain'])
            linework = [domain.boundary] + [r['footprint'].boundary for r in members]
            for wall in band['walls']:
                axis = IFC._Analytical_redraw_axis(wall)
                if axis:
                    linework.append(axis[0].intersection(domain))
            linework.extend(IFC._Analytical_redraw_gap_bisectors(members, domain))
            member_ids = {r['source'] for r in members}
            for boundary in evidence.context.get('boundaries', []):
                if boundary['space'] in member_ids and boundary.get('points'):
                    p = np.asarray(boundary['points'])
                    projected = LineString(p[:, :2])
                    if projected.length > 0.1:
                        linework.append(projected.intersection(domain))
            noded = union_all([line for line in linework if not line.is_empty], grid_size=config.drafting_grid)
            regions = [p for p in polygonize(noded) if domain.covers(p.representative_point()) and p.area > 1e-08]
            tree = STRtree([r['footprint'] for r in members])
            owned = defaultdict(list)
            for polygon in regions:
                ids = tree.query(polygon)
                scores = [(polygon.intersection(members[int(i)]['footprint']).area, members[int(i)]['source'], int(i)) for i in ids]
                if scores and max((s[0] for s in scores)) > 1e-08:
                    owner = max(scores, key=lambda s: (s[0], s[1]))[2]
                else:
                    owner = int(tree.nearest(polygon.representative_point()))
                owned[owner].append(polygon)
            for owner, pieces in sorted(owned.items(), key=lambda p: members[p[0]]['source']):
                reference = members[owner]
                fitted = make_valid(unary_union(pieces))
                core = fitted.buffer(-0.075, join_style=2).buffer(0.075, join_style=2)
                supported = unary_union([core, fitted.intersection(reference['footprint'])])
                trimmed = make_valid(fitted.intersection(supported))
                removed = fitted.area - trimmed.area
                if removed > config.drafting_grid ** 2:
                    warnings.append({'code': 'UNSUPPORTED_ROOM_BRANCH_OMITTED', 'message': f'Excluded {removed:.6f} square metres of narrow room extensions unsupported by source space geometry', 'sources': [reference['source']]})
                fitted = trimmed
                for part, polygon in enumerate(IFC._Analytical_evidence_polygons(fitted)):
                    if polygon.area < config.minimum_fragment_area:
                        warnings.append({'code': 'TINY_ROOM_FRAGMENT_OMITTED', 'message': 'Drafting fragment omitted from spatial cells', 'sources': [reference['source']]})
                        continue
                    intersection = polygon.intersection(reference['footprint']).area
                    union = polygon.union(reference['footprint']).area
                    iou = intersection / union if union else 0.0
                    source_height = reference['z1'] - reference['z0']
                    height = band['top'] - band['bottom']
                    height_agreement = max(0.0, 1 - abs(height - source_height) / max(height, source_height, 0.1))
                    score = (0.7 * iou + 0.3 * height_agreement) * (0.5 if inferred else 1.0)
                    identity = reference['source'] + (f':part{part + 1}' if len(IFC._Analytical_evidence_polygons(fitted)) > 1 else '')
                    ceilings = [r for r in records if r['type'] == 'IFCCOVERING' and r.get('predefined_type') == 'CEILING' and (r['z0'] > band['bottom'] + 0.4) and (r['z0'] < band['top'] + 0.3) and (r['footprint'].intersection(polygon).area > 0.5 * polygon.area)]
                    air_top = min([r['z0'] for r in ceilings], default=min(reference['z1'], band['top']))
                    generated.append({'id': identity, 'source_space_id': reference['source'], 'name': reference['name'] or identity, 'role': reference.get('role', 'room'), 'role_basis': reference.get('role_basis', 'geometric_inference'), 'air_top': air_top, 'air_volume': polygon.area * max(0.0, air_top - reference['z0']), 'air_volume_method': 'ceiling_or_source_height_prism_estimate', 'plenum_height': max(0.0, band['top'] - air_top), 'ceiling_sources': [r['source'] for r in ceilings], 'storey': number, 'footprint': mapping(polygon), 'bottom': band['bottom'], 'top': band['top'], 'reference_footprint': mapping(reference['footprint']), 'reference_bottom': reference['z0'], 'reference_top': reference['z1'], 'reference_method': reference['method'], 'envelope_method': band['envelope_method'], 'confidence': {'score': score, 'label': 'high' if score >= 0.85 else 'medium' if score >= 0.6 else 'low', 'footprint_iou': iou, 'height_agreement': height_agreement, 'meaning': 'heuristic agreement score; not a calibrated probability'}, 'reference_area': reference['footprint'].area, 'area': polygon.area, 'boundary_displacement_max_m': polygon.boundary.hausdorff_distance(reference['footprint'].boundary)})
        IFC._Analytical_redraw_tall_spaces(generated, warnings, config)
        IFC._Analytical_redraw_merge_service_spaces(generated, warnings, excluded, records)
        from shapely.geometry import Polygon
        occupied_storeys = {}
        repair_distance = min(0.005, config.geometry_tolerance / 4, config.drafting_grid / 2)
        for room in list(generated):
            original = shape(room['footprint'])
            repaired, repair = IFC._Analytical_redraw_remove_numerical_holes(original)
            repaired = repaired.simplify(repair_distance, preserve_topology=True)
            level = (room['bottom'], room['top'])
            occupied = occupied_storeys.get(level, Polygon())
            repaired = repaired.difference(occupied)
            occupied_storeys[level] = occupied.union(repaired)
            room['footprint'] = mapping(repaired)
            room['area'] = repaired.area
            if repair['holes_removed']:
                warnings.append({'code': 'NUMERICAL_FOOTPRINT_HOLES_REMOVED', 'message': f"Removed {repair['holes_removed']} numerical footprint holes totalling {repair['area_m2']:.12g} square metres", 'sources': [room['source_space_id']], **repair})
            changed_area = original.symmetric_difference(repaired).area
            if changed_area > 1e-9:
                warnings.append({'code': 'FOOTPRINT_REGULARISED_FOR_NATIVE_EXPORT', 'message': f'Building-scale footprint repair changed {changed_area:.9f} square metres', 'sources': [room['source_space_id']], 'changed_area_m2': changed_area, 'simplification_distance_m': repair_distance})
            parts = sorted(IFC._Analytical_evidence_polygons(repaired), key=lambda p: (-p.area, p.bounds))
            if not parts:
                if inferred and occupied.buffer(repair_distance).covers(original):
                    generated.remove(room)
                    warnings.append({'code': 'COVERED_INFERRED_FRAGMENT_ABSORBED', 'message': f'Inferred drafting fragment ({original.area:.9g} m2) is already covered by neighbouring cells in the same height band', 'sources': [room['source_space_id']]})
                    continue
                raise ValueError('Footprint repair removed a room: ' + room['id'])
            if len(parts) <= 1:
                continue
            generated.remove(room)
            for index, part in enumerate(parts):
                if part.area < config.minimum_fragment_area:
                    warnings.append({'code': 'TINY_ROOM_FRAGMENT_OMITTED', 'message': 'Disconnected numerical drafting fragment omitted', 'sources': [room['source_space_id']]})
                    continue
                generated.append({**room, 'id': room['id'] + (f':component{index + 1}' if index else ''), 'footprint': mapping(part), 'area': part.area, 'confidence': dict(room['confidence'])})
        IFC._Analytical_redraw_absorb_slivers(generated, warnings)
        IFC._Analytical_redraw_regularise_point_contacts(generated, warnings, min(config.drafting_grid/1000, max(config.tolerance, 1e-6)))
        represented = {r['source_space_id'] for r in generated} | {s['source'] for r in generated for s in r.get('absorbed_source_spaces', [])}
        missing = [{'source': r['source'], 'reason': 'fully overlapped or unassigned source footprint'} for r in references if r['source'] not in represented]
        reference_area = sum((r['footprint'].area for r in references))
        covered_area = sum((r['footprint'].intersection(unary_union([shape(g['footprint']) for g in generated if g['source_space_id'] == r['source'] or any((s['source'] == r['source'] for s in g.get('absorbed_source_spaces', [])))])).area for r in references if r['source'] in represented))
        fidelity = {'reference_spaces': len(references), 'represented_source_spaces': len(represented), 'source_space_coverage': len(represented) / len(references), 'source_area_coverage': covered_area / reference_area, 'excluded_source_spaces': excluded, 'unrepresented_source_spaces': missing, 'weighted_footprint_iou': sum((r['confidence']['footprint_iou'] * r['area'] for r in generated)) / max(sum((r['area'] for r in generated)), 1e-09), 'confidence_score': sum((r['confidence']['score'] * r['area'] for r in generated)) / max(sum((r['area'] for r in generated)), 1e-09), 'independent_ground_truth': False, 'prismatic_storey_approximation': True, 'drafting_grid_m': 0.01, 'notes': ['Roofs, split levels and tall spaces are regularised into storey prisms; review height changes.', 'Agreement is measured against usable IFC evidence, which may itself be inaccurate.', 'Construction-layer assignments and thermal exposure still require review.']}
        aliases = {}
        for reference in references:
            if reference['source'] in represented:
                continue
            for candidate in references:
                if candidate['source'] not in represented or abs(reference['z0'] - candidate['z0']) > 0.25:
                    continue
                overlap = reference['footprint'].intersection(candidate['footprint']).area
                union = reference['footprint'].union(candidate['footprint']).area
                if overlap / max(union, 1e-09) > 0.995 and abs(reference['z1'] - candidate['z1']) < 0.25:
                    aliases[reference['source']] = candidate['source']
                    break
        for room in generated:
            room['source_aliases'] = sorted((source for source, primary in aliases.items() if primary == room['source_space_id']))
        fidelity['coincident_source_aliases'] = aliases
        if aliases:
            warnings.append({'code': 'COINCIDENT_SOURCE_SPACES', 'message': f'{len(aliases)} coincident source-space records are represented as aliases, not overlapping cells'})
        excluded_ids = {r['source'] for r in excluded}
        total_source = sum((r['type'] == 'IFCSPACE' and r['source'] not in excluded_ids for r in records))
        fidelity['eligible_source_space_records'] = total_source or len(references)
        actual_space_records = evidence.statistics.get('source_spaces')
        if actual_space_records is None:
            actual_space_records = sum(e.type == 'IFCSPACE' for e in evidence.entities.values())
        fidelity['source_space_coverage_applicable'] = actual_space_records > 0
        if actual_space_records == 0:
            fidelity['source_space_coverage_basis'] = 'No source IfcSpace records; coverage is not applicable, not a confidence score'
            fidelity['inferred_reference_coverage'] = fidelity['source_space_coverage']
            fidelity['eligible_source_space_records'] = 0
            # Neutral coverage keeps legacy consumers from treating overlapping
            # inferred floor references as missing authoritative IFC rooms.
            fidelity['source_space_coverage'] = 1.0
        fidelity['source_geometry_availability'] = len(references) / max(total_source, len(references), 1)
        opening_evidence, fill_types = IFC._Analytical_redraw_opening_evidence(records, evidence.entities)
        inferred_openings = sum(r['evidence_method'] == 'source_fill_geometry' for r in opening_evidence)
        fidelity['opening_evidence_from_fill_geometry'] = inferred_openings
        if inferred_openings:
            warnings.append({'code': 'OPENINGS_FROM_SOURCE_FILL_GEOMETRY', 'message': f'{inferred_openings} window/door objects provide aperture evidence without usable IfcOpeningElement geometry'})
        return {'format_version': 1, 'method': 'generative_redraw', 'origin': evidence.origin, 'modelling_config': {'geometry_tolerance': config.geometry_tolerance, 'drafting_grid': config.drafting_grid, 'minimum_cell_height': config.minimum_cell_height, 'minimum_fragment_area': config.minimum_fragment_area}, 'source_boundaries': [b for b in evidence.context.get('boundaries', []) if b['space'] in represented], 'construction_evidence': [{'id': r['source'], 'type': r['type'], 'footprint': mapping(r['footprint']), 'predefined_type': r.get('predefined_type'), 'bottom': r['z0'], 'top': r['z1'], 'materials': evidence.context.get('materials', {}).get(r['id'], []), 'points': r['points'].tolist(), 'faces': r.get('faces', [])} for r in records if r['type'] != 'IFCSPACE' and r['type'] != 'IFCOPENINGELEMENT'], 'rooms': generated, 'openings': [], 'fidelity': fidelity, 'warnings': warnings, 'reference_openings': opening_evidence, 'fill_types': fill_types}

    @staticmethod
    def _Analytical_redraw_partition_wall_gaps(members, domain, reach=0.8):
        """Continue room partitions through wall thickness to the envelope.

        An unpartitioned exterior wall strip can wrap around many rooms and
        be assigned wholesale to one distant space. Subdivide only the gaps;
        room evidence remains unchanged and no wall-volume cells are created.
        """
        import math
        from shapely.geometry import LineString
        from shapely.ops import unary_union
        gaps = domain.difference(unary_union([r['footprint'] for r in members]))
        if gaps.is_empty:
            return []
        lines = []
        for record in members:
            polygons = list(IFC._Analytical_evidence_polygons(record['footprint']))
            rings = [ring for polygon in polygons for ring in [polygon.exterior] + list(polygon.interiors)]
            for ring in rings:
                coordinates = list(ring.coords)
                for a, b in zip(coordinates, coordinates[1:]):
                    dx, dy = b[0]-a[0], b[1]-a[1]
                    length = math.hypot(dx, dy)
                    if length < 1e-8:
                        continue
                    dx, dy = reach*dx/length, reach*dy/length
                    extension = LineString([(a[0]-dx, a[1]-dy), (b[0]+dx, b[1]+dy)]).intersection(gaps)
                    if not extension.is_empty:
                        lines.append(extension)
        return lines

    @staticmethod
    def _Analytical_redraw_tall_spaces(rooms, warnings, config):
        """Span explicitly identified atria/shafts without duplicating upper volume."""
        from shapely.geometry import mapping, shape
        for room in list(rooms):
            if room.get('role') not in {'atrium', 'shaft'} or room['reference_top'] < room['top'] + 0.4:
                continue
            levels = sorted({r['bottom'] for r in rooms} | {r['top'] for r in rooms})
            top = min(levels, key=lambda z: abs(z - room['reference_top']))
            if abs(top - room['reference_top']) > 0.4:
                warnings.append({'code': 'TALL_SPACE_REQUIRES_REVIEW', 'message': 'Tall-space height does not resolve to an analytical floor; retained storey extent', 'sources': [room['source_space_id']]})
                continue
            footprint = shape(room['footprint'])
            affected = [r for r in rooms if r is not room and r['bottom'] >= room['top'] - 0.01 and (r['bottom'] < top - 0.01) and (shape(r['footprint']).intersection(footprint).area > 0.001)]
            if any((r['top'] > top + 0.01 for r in affected)) or (room.get('role_basis') != 'user_override' and any((shape(r['reference_footprint']).intersection(footprint).area > 0.2 * r['reference_area'] for r in affected))):
                warnings.append({'code': 'TALL_SPACE_CONFLICT', 'message': 'Tall-space evidence conflicts with upper rooms; requires classification override', 'sources': [room['source_space_id']]})
                continue
            room['top'] = top
            room['air_top'] = room['reference_top']
            room['air_volume'] = room['area'] * (room['reference_top'] - room['reference_bottom'])
            for other in affected:
                rooms.remove(other)
                for index, poly in enumerate(IFC._Analytical_evidence_polygons(shape(other['footprint']).difference(footprint))):
                    if poly.area >= config.minimum_fragment_area:
                        rooms.append({**other, 'id': other['id'] + f':tall-cut-{index}', 'footprint': mapping(poly), 'area': poly.area})
            warnings.append({'code': 'TALL_SPACE_RECONSTRUCTED', 'message': 'Tall spatial cell spans analytical storeys; overlapping upper volume excluded', 'sources': [room['source_space_id']]})

    @staticmethod
    def _Analytical_redraw_gap_bisectors(members, domain):
        import numpy as np
        from shapely.geometry import LineString
        from shapely.strtree import STRtree
        edges = []
        for index, member in enumerate(members):
            for poly in IFC._Analytical_evidence_polygons(member['footprint']):
                p = np.asarray(poly.exterior.coords)
                for a, b in zip(p, p[1:]):
                    length = np.linalg.norm(b - a)
                    if length > 0.25:
                        edges.append((index, a, b, (b - a) / length))
        lines = []
        tree = STRtree([LineString([a, b]) for _, a, b, _ in edges]) if edges else None
        for i, (owner, a, b, direction) in enumerate(edges):
            line = LineString([a, b])
            for j in tree.query(line.buffer(0.8)):
                j = int(j)
                if j <= i or edges[j][0] == owner:
                    continue
                _, c, d, other = edges[j]
                if abs(float(direction @ other)) < 0.999:
                    continue
                normal = np.array([-direction[1], direction[0]])
                distance = float((c - a) @ normal)
                if not 0.005 < abs(distance) < 0.8:
                    continue
                lo, hi = (max(0.0, min((c - a) @ direction, (d - a) @ direction)), min(np.linalg.norm(b - a), max((c - a) @ direction, (d - a) @ direction)))
                if hi - lo > 0.2:
                    start = a + direction * (lo - 0.3) + normal * distance * 0.5
                    end = a + direction * (hi + 0.3) + normal * distance * 0.5
                    lines.append(LineString([start, end]).intersection(domain))
        return lines

    @staticmethod
    def _Analytical_redraw_remove_numerical_holes(geometry, area_tolerance=0.1):
        """Remove building-scale footprint voids below the usable-area threshold."""
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        parts = []
        count = 0
        area = 0.0
        for polygon in IFC._Analytical_evidence_polygons(geometry):
            holes = []
            for ring in polygon.interiors:
                hole_area = Polygon(ring).area
                if hole_area < area_tolerance:
                    count += 1
                    area += hole_area
                else:
                    holes.append(ring)
            parts.append(Polygon(polygon.exterior, holes))
        return unary_union(parts), {'holes_removed': count, 'area_m2': area, 'maximum_hole_area_m2': area_tolerance}

    @staticmethod
    def _Analytical_redraw_prism(polygon, bottom, top, tolerance):
        """Extrude the validated footprint without dropping holes or short edges."""
        from topologicpy.Core import Core
        from topologicpy.Vertex import Vertex
        from topologicpy.Wire import Wire
        from topologicpy.Face import Face
        from topologicpy.Cell import Cell
        from topologicpy.Topology import Topology
        # Drafting/sewing tolerance must not delete short, designed ring edges.
        construction_tolerance = min(abs(tolerance), 1e-7)
        polygon = polygon.simplify(construction_tolerance, preserve_topology=True)
        def wire(ring):
            return IFC._Analytical_safe_wire(
                [[x, y, bottom] for x, y in list(ring.coords)[:-1]],
                tolerance=construction_tolerance)
        outer = wire(polygon.exterior)
        holes = [wire(r) for r in polygon.interiors]
        if outer is None or any(hole is None for hole in holes):
            raise ValueError('Native footprint contains a degenerate boundary wire')
        face = Core.Face.ByExternalInternalBoundaries(
            outer, holes, construction_tolerance)
        if not Topology.IsInstance(face, 'Face') or abs(Face.Area(face, mantissa=10) - polygon.area) > max(1e-6, polygon.area * 1e-8):
            raise ValueError('Native footprint construction did not preserve its designed area and holes')
        cell = Cell.ByThickenedFace(face, thickness=top-bottom, bothSides=False, reverse=Face.Normal(face)[2] < 0, polyhedron=False, tolerance=construction_tolerance, silent=True)
        if Topology.IsInstance(cell, 'Cell') and getattr(cell, 'shape', None) is not None:
            from OCC.Core.BRepCheck import BRepCheck_Analyzer
            if not BRepCheck_Analyzer(cell.shape).IsValid():
                from OCC.Core.ShapeFix import ShapeFix_Shape
                fix = ShapeFix_Shape(cell.shape)
                fix.SetPrecision(construction_tolerance)
                fix.SetMaxTolerance(max(tolerance, construction_tolerance))
                fix.Perform()
                cell = Topology.ByOCCTShape(fix.Shape(), silent=True)
                if not BRepCheck_Analyzer(fix.Shape()).IsValid():
                    raise ValueError('Native prism has invalid boundary geometry')
        expected = polygon.area * (top-bottom)
        if not Topology.IsInstance(cell, 'Cell') or abs(Cell.Volume(cell, mantissa=10) - expected) > max(0.001, expected * 1e-5):
            raise ValueError('Native prism construction did not preserve its designed volume')
        return cell

    @staticmethod
    def _Analytical_native_cell_collection(cells):
        """Group native solids by shared face identity into genuine CellComplexes."""
        from topologicpy.Topology import Topology
        from topologicpy.Cluster import Cluster
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE
        from OCC.Core.TopoDS import TopoDS_CompSolid, topods
        from OCC.Core.BRep import BRep_Builder
        faces = TopTools_IndexedMapOfShape()
        owners = {}
        neighbours = [set() for _ in cells]
        for index, cell in enumerate(cells):
            explorer = TopExp_Explorer(cell.shape, TopAbs_FACE)
            while explorer.More():
                key = faces.Add(explorer.Current())
                explorer.Next()
                for other in owners.setdefault(key, set()):
                    if other != index:
                        neighbours[index].add(other)
                        neighbours[other].add(index)
                owners[key].add(index)
        remaining = set(range(len(cells)))
        parts = []
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            pending = [first]
            component = []
            while pending:
                index = pending.pop()
                component.append(index)
                more = neighbours[index] & remaining
                remaining.difference_update(more)
                pending.extend(sorted(more))
            if len(component) == 1:
                parts.append(cells[component[0]])
            else:
                builder = BRep_Builder()
                solid = TopoDS_CompSolid()
                builder.MakeCompSolid(solid)
                for index in sorted(component):
                    builder.Add(solid, topods.Solid(cells[index].shape))
                parts.append(Topology.ByOCCTShape(solid, silent=True))
        return parts[0] if len(parts) == 1 else Cluster.ByTopologies(parts)

    @staticmethod
    def _Analytical_native_remove_internal_partitions(cell):
        """Remove opposite coincident faces enclosing no volume inside a room."""
        import numpy as np
        from collections import defaultdict
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Cell import Cell
        faces = Topology.Faces(cell)
        groups = defaultdict(list)
        def ring_key(wire):
            return tuple(sorted(tuple(round(x, 8) for x in Vertex.Coordinates(v, mantissa=12)) for v in Wire.Vertices(wire)))
        for index, face in enumerate(faces):
            key = (ring_key(Face.ExternalBoundary(face)), tuple(sorted(ring_key(w) for w in Face.InternalBoundaries(face) or [])))
            groups[key].append(index)
        removed = set()
        for indices in groups.values():
            if len(indices) == 2:
                first, second = indices
                if float(np.dot(Face.Normal(faces[first]), Face.Normal(faces[second]))) < -0.999999:
                    removed.update(indices)
        if not removed:
            return cell, 0
        repaired = Cell.ByFaces([face for index, face in enumerate(faces) if index not in removed], tolerance=1e-6, silent=True)
        volume = Cell.Volume(cell, mantissa=12)
        if repaired is None or abs(Cell.Volume(repaired, mantissa=12) - volume) > max(0.001, abs(volume) * 1e-6):
            raise ValueError('Could not remove a zero-volume internal partition without changing its room')
        return repaired, len(removed)

    @staticmethod
    def _Analytical_native_remove_empty_wires(cell, volume_tolerance=None):
        """Remove empty or zero-area internal wires without filling real holes."""
        from OCC.Core.BRepTools import BRepTools_ReShape, breptools
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.BRepGProp import brepgprop
        from OCC.Core.GProp import GProp_GProps
        from OCC.Core.TopoDS import topods
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        reshape = BRepTools_ReShape()
        faces = TopExp_Explorer(cell.shape, TopAbs_FACE)
        removed = 0
        while faces.More():
            face = topods.Face(faces.Current()); faces.Next()
            properties = GProp_GProps()
            brepgprop.SurfaceProperties(face, properties)
            if abs(properties.Mass()) <= 1e-12:
                # A collapsed outer face is just as invalid as a collapsed
                # hole wire.  Remove it before native topology inspection;
                # keeping it creates the one-vertex faces seen at roof seams.
                reshape.Remove(face)
                removed += 1
                continue
            outside = breptools.OuterWire(face)
            wires = TopExp_Explorer(face, TopAbs_WIRE)
            while wires.More():
                wire = topods.Wire(wires.Current()); wires.Next()
                if wire.IsSame(outside):
                    continue
                edges = TopExp_Explorer(wire, TopAbs_EDGE)
                real = False
                while edges.More():
                    edge = topods.Edge(edges.Current()); edges.Next()
                    if not BRep_Tool.Degenerated(edge):
                        real = True
                        break
                zero_area = not real
                if real:
                    maker = BRepBuilderAPI_MakeFace(BRep_Tool.Surface(face), wire, True)
                    if maker.IsDone():
                        properties = GProp_GProps()
                        brepgprop.SurfaceProperties(maker.Face(), properties)
                        zero_area = abs(properties.Mass()) <= 1e-12
                if zero_area:
                    reshape.Remove(wire)
                    removed += 1
        if not removed:
            return cell
        cleaned = Topology.ByOCCTShape(reshape.Apply(cell.shape), silent=True)
        original_cells = [cell] if Topology.IsInstance(cell, 'Cell') else Topology.Cells(cell)
        cleaned_cells = [cleaned] if Topology.IsInstance(cleaned, 'Cell') else Topology.Cells(cleaned) if cleaned else []
        original_volume = sum(Cell.Volume(c, mantissa=12) for c in original_cells)
        cleaned_volume = sum(Cell.Volume(c, mantissa=12) for c in cleaned_cells)
        relative_tolerance = (1e-8 if volume_tolerance is None else
                              max(1e-8, float(volume_tolerance)))
        if (len(cleaned_cells) != len(original_cells) or
                abs(cleaned_volume-original_volume) > max(
                    1e-5, abs(original_volume) * relative_tolerance)):
            raise ValueError('Removing empty wires changed room volume')
        return cleaned

    @staticmethod
    def _Analytical_redraw_sew_cells(cells, tolerance):
        """Partition closed rooms once, retaining disconnected native components."""
        from OCC.Core.BOPAlgo import BOPAlgo_CellsBuilder
        from OCC.Core.TopTools import TopTools_ListOfShape, TopTools_IndexedMapOfShape
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopAbs import TopAbs_SOLID
        from topologicpy.Topology import Topology
        arguments = TopTools_ListOfShape()
        for cell in cells:
            arguments.Append(cell.shape)
        builder = BOPAlgo_CellsBuilder()
        builder.SetArguments(arguments)
        builder.SetFuzzyValue(min(tolerance, 1e-5))
        builder.SetRunParallel(False)
        builder.Perform()
        if builder.HasErrors():
            raise ValueError('Native shared-cell assembly failed')
        builder.AddAllToResult()
        builder.MakeContainers()
        # Do not fill small internal wires: they can be genuine shafts or voids.
        shared_shape = builder.Shape()
        solids = TopTools_IndexedMapOfShape()
        explorer = TopExp_Explorer(shared_shape, TopAbs_SOLID)
        result = []
        while explorer.More():
            solid = explorer.Current()
            explorer.Next()
            if not solids.Contains(solid):
                solids.Add(solid)
                result.append(Topology.ByOCCTShape(solid, silent=True))
        if len(result) < len(cells):
            raise ValueError('Native shared-cell assembly lost rooms')
        from topologicpy.Cell import Cell
        from topologicpy.Vertex import Vertex
        from topologicpy.Face import Face
        # MakerVolume can emit microscopic residual solids around coincident edges.
        # A real input room is never discarded: its interior seed protects it.
        seeds = [Vertex.Coordinates(Cell.InternalVertex(c, tolerance=1e-7, silent=True), mantissa=12) for c in cells]
        retained, residual_volume = [], 0.0
        for cell in result:
            volume = abs(Cell.Volume(cell, mantissa=12))
            if volume < 1e-6 and not any(IFC._Analytical_validation_contains(cell, seed, 1e-7) for seed in seeds):
                residual_volume += volume
            else:
                retained.append(cell)
        if len(retained) < len(cells):
            raise ValueError('Native shared-cell assembly lost rooms')
        if residual_volume > max(1e-5, sum(abs(Cell.Volume(c, mantissa=12)) for c in cells)*1e-8):
            raise ValueError('Native shared-cell assembly produced excessive residual volume')
        residual_count = len(result)-len(retained)
        # Apply wire repair once to the whole collection so shared face identity
        # is retained on both sides of every inter-room boundary.
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound
        compound = TopoDS_Compound()
        assembler = BRep_Builder(); assembler.MakeCompound(compound)
        for cell in retained:
            assembler.Add(compound, cell.shape)
        cleaned = IFC._Analytical_native_remove_empty_wires(Topology.ByOCCTShape(compound, silent=True))
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.ShapeFix import ShapeFix_Shape
        native_repair = False
        if not BRepCheck_Analyzer(cleaned.shape).IsValid():
            before = Topology.Cells(cleaned)
            from OCC.Core.ShapeBuild import ShapeBuild_ReShape
            context = ShapeBuild_ReShape()
            # Repair invalid solids only. A shared context propagates corrected
            # faces to their valid neighbours without reprocessing valid rooms.
            for cell in before:
                if BRepCheck_Analyzer(cell.shape).IsValid():
                    continue
                fix = ShapeFix_Shape(cell.shape)
                fix.SetContext(context)
                fix.SetPrecision(min(tolerance, 1e-7))
                fix.SetMaxTolerance(tolerance)
                fix.Perform()
            fixed_shape = context.Apply(cleaned.shape)
            fixed = Topology.ByOCCTShape(fixed_shape, silent=True)
            after = Topology.Cells(fixed) if fixed else []
            before_volumes = sorted(Cell.Volume(c, mantissa=12) for c in before)
            after_volumes = sorted(Cell.Volume(c, mantissa=12) for c in after)
            if len(after) != len(before) or any(abs(a-b)>max(1e-5,abs(a)*1e-8) for a,b in zip(before_volumes,after_volumes)) or not BRepCheck_Analyzer(fixed_shape).IsValid():
                raise ValueError('Native sewing repair could not preserve valid room solids')
            cleaned = fixed
            native_repair = True
        result = Topology.Cells(cleaned)
        repaired = []
        removed_faces = 0
        for cell in result:
            cell, removed = IFC._Analytical_native_remove_internal_partitions(cell)
            repaired.append(cell)
            removed_faces += removed
        topology = IFC._Analytical_native_cell_collection(repaired)
        # Do not let zero-measure contacts escape the sewing routine.  They
        # are not shared analytical boundaries and later tessellation cannot
        # triangulate them.  This check is deliberately inside the native
        # assembly path as well as in the higher-level model validation, so
        # ad-hoc callers cannot export a corrupt CellComplex.
        minimum_face_area = max(1e-8, max(tolerance * 10.0, .01) ** 2)
        # Explicitly supplied microscopic cells are protected inputs.  The
        # component-level sewing contract preserves them; only unowned
        # residual regions are filtered above.  Higher-level analytical model
        # construction still excludes non-occupiable source spaces.
        protected_small_input = any(abs(Cell.Volume(c, mantissa=12)) < minimum_face_area
                                    for c in cells)
        if not protected_small_input and any(Face.Area(face, mantissa=12) < minimum_face_area
                                             for face in Topology.Faces(topology)):
            raise ValueError('Native shared-cell assembly produced zero-area or microscopic faces')
        Topology.SetDictionary(topology, {'removed_zero_volume_internal_faces': removed_faces, 'numerical_residual_regions_removed': residual_count, 'numerical_residual_volume_m3': residual_volume, 'native_sewing_repaired': native_repair})
        return topology

    @staticmethod
    def _Analytical_redraw_remove_exterior_ledges(rooms, warnings, tolerance):
        """Align narrow exterior setbacks between touching floor bands without gaps.

        Trim the projecting envelope back to the adjoining floor outline.
        Interior partitions and substantial setbacks remain.
        Changes are transactional and bounded by the modelling tolerance.
        """
        from collections import defaultdict
        from shapely.geometry import shape, mapping, Polygon
        from shapely.ops import unary_union
        groups = defaultdict(list)
        for room in rooms:
            groups[room['bottom'], room['top']].append(room)
        polygons = {id(r): shape(r['footprint']) for r in rooms}
        original = dict(polygons)
        changes = 0
        for _ in range(len(groups)):
            changed = False
            envelopes = {level: unary_union([polygons[id(r)] for r in members])
                         for level, members in groups.items()}
            for level, members in groups.items():
                for other, envelope in envelopes.items():
                    if level == other or min(abs(level[1]-other[0]), abs(other[1]-level[0])) > 1e-7:
                        continue
                    current = unary_union([polygons[id(r)] for r in members])
                    missing = current.difference(envelope)
                    patches = [missing] if missing.geom_type == 'Polygon' else list(getattr(missing, 'geoms', []))
                    for patch in patches:
                        if patch.is_empty or patch.area <= 1e-18 or patch.geom_type != 'Polygon':
                            continue
                        # Only an exterior ledge, never an internal shaft or void.
                        exterior = unary_union([Polygon(p.exterior).boundary for p in
                            ([current] if current.geom_type == 'Polygon' else current.geoms)])
                        if patch.boundary.intersection(exterior).length <= 1e-9:
                            continue
                        if not patch.buffer(-tolerance/2).is_empty:
                            continue
                        updates = []
                        for room in members:
                            before = polygons[id(room)]
                            if before.intersection(patch).area <= 1e-18:
                                continue
                            after = before.difference(patch)
                            if after.geom_type != 'Polygon' or not after.is_valid or after.is_empty:
                                updates = []
                                break
                            if after.hausdorff_distance(before) > tolerance:
                                updates = []
                                break
                            updates.append((room, after))
                        if updates:
                            for room, after in updates:
                                polygons[id(room)] = after
                            changes += 1
                            changed = True
            if not changed:
                break
        if not changes:
            return
        for members in groups.values():
            ps = [polygons[id(r)] for r in members]
            if sum(p.area for p in ps)-unary_union(ps).area > 1e-8:
                raise ValueError('Exterior ledge removal would overlap room footprints')
        added = sum(polygons[id(r)].area-original[id(r)].area for r in rooms)
        volume = sum((polygons[id(r)].area-original[id(r)].area)*(r['top']-r['bottom']) for r in rooms)
        for room in rooms:
            poly = polygons[id(room)]
            room.update(footprint=mapping(poly), area=poly.area)
        warnings.append(dict(code='EXTERIOR_LEDGES_REMOVED', message=f'Narrow exterior ledges removed by aligning adjacent floor envelopes within {tolerance:g} m; {changes} patches, volume change {volume:.9g} m3', patches=changes, removed_area_m2=-added, removed_volume_m3=-volume, tolerance_m=tolerance))

    @staticmethod
    def _Analytical_redraw_assemble(plan, config=None, progress=None):
        from collections import defaultdict
        from shapely import make_valid
        from shapely.geometry import shape
        from shapely.ops import unary_union
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.CellComplex import CellComplex
        from topologicpy.Cluster import Cluster
        from topologicpy.Dictionary import Dictionary
        config = config or IFC._Analytical_model_Config()
        if plan.get('buildings'):
            results = []
            for entry in plan['buildings']:
                child = IFC._Analytical_redraw_assemble(entry['plan'], config, progress)
                child.building_id = entry['id']
                results.append(child)
            return IFC._Analytical_buildings_combine(results, plan.get('origin', [0.0, 0.0, 0.0]))
        if not plan.get('_exterior_ledge_cleanup_checked'):
            import copy
            candidate = copy.deepcopy(plan)
            candidate['_exterior_ledge_cleanup_checked'] = True
            warning_count = len(candidate.get('warnings', []))
            IFC._Analytical_redraw_remove_exterior_ledges(candidate['rooms'], candidate.setdefault('warnings', []), config.geometry_tolerance)
            if len(candidate['warnings']) > warning_count:
                try:
                    cleaned = IFC._Analytical_redraw_assemble(candidate, config, progress)
                    IFC._Analytical_persistence_geometry_signature(cleaned.topology)
                    metrics = [w for w in candidate['warnings'][warning_count:] if w['code'] == 'EXTERIOR_LEDGES_REMOVED']
                    cleaned.statistics['exterior_ledge_cleanup'] = metrics
                    for metric in metrics:
                        cleaned.diagnostics.append(IFC._Analytical_model_Diagnostic(metric['code'], metric['message'], 'warning'))
                    return cleaned
                except (ValueError, RuntimeError, TypeError):
                    plan.setdefault('warnings', []).append(dict(code='EXTERIOR_LEDGE_CLEANUP_REQUIRES_REVIEW', message='Exterior ledge cleanup could not preserve closed room solids; original geometry retained'))
        IFC._Analytical_redraw_refresh_fidelity(plan)
        result = IFC._Analytical_model_Result(origin=plan.get('origin', [0.0, 0.0, 0.0]))
        for warning in plan.get('warnings', []):
            if warning['code'] == 'EXTERIOR_LEDGE_CLEANUP_REQUIRES_REVIEW':
                result.diagnostics.append(IFC._Analytical_model_Diagnostic(warning['code'], warning['message'], 'warning'))
        cells = []
        common_only = (bool(plan.get('exterior_envelope') or plan.get('facade_envelope')) or len(plan['rooms']) > 1) and plan.get('assembly_strategy') != 'native_cells_no_attributes'
        by_level = defaultdict(list)
        for room in plan['rooms']:
            polygon = make_valid(shape(room['footprint']))
            by_level[room['bottom'], room['top']].append(polygon)
        for key, ps in by_level.items():
            if sum((p.area for p in ps)) - unary_union(ps).area > 0.0001:
                raise ValueError(f'Edited/generated room footprints overlap in storey {key}')
        for index, room in enumerate(plan['rooms']):
            if progress and index % 20 == 0:
                progress('construct_clean_cells', rooms=index, total=len(plan['rooms']))
            polygon = make_valid(shape(room['footprint']))
            try:
                cell = None if common_only else IFC._Analytical_redraw_prism(polygon, room['bottom'], room['top'], config.tolerance)
                expected = polygon.area * (room['top'] - room['bottom'])
                if not common_only and (not Topology.IsInstance(cell, 'Cell') or abs(Cell.Volume(cell, mantissa=8) - expected) > max(0.001, expected * 1e-05)):
                    raise ValueError('Native prism construction did not preserve its designed volume')
                if cell is not None:
                    Topology.SetDictionary(cell, {'bim2bem_space_id': room['id'], 'source_space_id': room['source_space_id'], 'TOPOLOGIC_name': room['name'] + ':' + str(index), 'confidence_score': room['confidence']['score']})
                cells.append(cell)
                result.spaces.append({'id': room['id'], 'name': room['name'] + ':' + str(index), 'source_space_id': room['source_space_id'], 'seed': [polygon.representative_point().x, polygon.representative_point().y, 0.5 * (room['bottom'] + room['top'])], 'analytical_volume': expected, 'source_volume': room['reference_area'] * (room['reference_top'] - room['reference_bottom']), 'confidence': room['confidence'], 'storey': room['storey']})
                result.spaces[-1].update({k: room[k] for k in ('role', 'role_basis', 'air_volume', 'air_volume_method', 'air_top', 'plenum_height', 'ceiling_sources', 'absorbed_source_spaces') if k in room})
            except (ValueError, RuntimeError, TypeError) as exc:
                result.diagnostics.append(IFC._Analytical_model_Diagnostic('CELL_REQUIRES_REVIEW', str(exc), 'warning', [room['id']]))
        if not cells:
            raise ValueError('Could not generate any closed native cells')

        def fallback_cells():
            if any((c is None for c in cells)):
                return [IFC._Analytical_redraw_prism(shape(r['footprint']), r['bottom'], r['top'], config.tolerance) for r in plan['rooms']]
            return cells
        if progress:
            progress('assemble_cell_complex', cells=len(cells))
        if plan.get('exterior_envelope') or plan.get('facade_envelope'):
            try:
                envelope = {**plan.get('exterior_envelope', {'facets': []}), 'facades': plan.get('facade_envelope'), 'config': plan.get('modelling_config', {})}
                topology = IFC._Analytical_envelope_shaped_complex(plan['rooms'], envelope, config.tolerance, progress)
            except (ValueError, RuntimeError) as exc:
                result.diagnostics.append(IFC._Analytical_model_Diagnostic('EXTERIOR_FIT_REQUIRES_REVIEW', str(exc) + '; retained regularised spatial cells', 'warning'))
                plan['fidelity']['exterior_fit_applied'] = False
                plan['fidelity']['prismatic_storey_approximation'] = True
                if common_only:
                    try:
                        topology = IFC._Analytical_cellular_shared_complex(plan['rooms'], config.tolerance, progress, grid=config.drafting_grid)
                    except (ValueError, RuntimeError) as shared_error:
                        result.diagnostics.append(IFC._Analytical_model_Diagnostic('SHARED_ASSEMBLY_REQUIRES_REVIEW', str(shared_error), 'warning'))
                        topology = IFC._Analytical_redraw_sew_cells(fallback_cells(), config.tolerance)
                else:
                    topology = CellComplex.ByCells(cells, tolerance=config.tolerance, silent=True)
            else:
                plan['fidelity']['exterior_fit_applied'] = True
                plan['fidelity'].update({k: envelope[k] for k in ('faces_before_coalescing', 'faces_after_coalescing') if k in envelope})
        elif plan.get('assembly_strategy') == 'native_cells_no_attributes':
            from topologicpy.Core import Core
            topology = Core.CellComplex.ByCells(cells, tolerance=config.tolerance)
        elif common_only and len(cells) == len(plan['rooms']):
            try:
                topology = IFC._Analytical_cellular_shared_complex(plan['rooms'], config.tolerance, progress, grid=0 if plan.get('modelling_config', {}).get('exact_shared_edges') else min(config.drafting_grid, 0.001))
            except (ValueError, RuntimeError) as exc:
                topology = IFC._Analytical_redraw_sew_cells(fallback_cells(), config.tolerance)
                result.diagnostics.append(IFC._Analytical_model_Diagnostic('SHARED_ASSEMBLY_REQUIRES_REVIEW', str(exc), 'warning'))
        else:
            from topologicpy.Core import Core
            topology = Core.CellComplex.ByCells(cells, tolerance=config.tolerance) if len(cells) == 1 else CellComplex.ByCells(cells, tolerance=config.tolerance, silent=True)
        if not Topology.IsInstance(topology, 'CellComplex') and len(cells) > 1:
            if not Topology.IsInstance(topology, 'Cluster') or not Topology.Cells(topology):
                topology = IFC._Analytical_redraw_sew_cells(fallback_cells(), config.tolerance)
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('DISCONNECTED_CELL_COLLECTION', 'Connected native CellComplexes and isolated closed cells retained as an editable collection', 'warning'))
        result.topology = topology
        result.statistics.update(rooms=len(cells), generated_rooms=len(plan['rooms']), analytical_volume=sum((r['analytical_volume'] for r in result.spaces)), topology_type=Topology.TypeAsString(topology), method='generative_redraw')
        removed_faces = Dictionary.ValueAtKey(Topology.Dictionary(topology), 'removed_zero_volume_internal_faces') or 0
        shared_assembly = Dictionary.ValueAtKey(Topology.Dictionary(topology), 'native_shared_face_assembly')
        if shared_assembly:
            metrics = {'method': shared_assembly, **{key: Dictionary.ValueAtKey(Topology.Dictionary(topology), key) for key in ('native_interface_precision_m', 'maximum_room_volume_error_m3')}}
            result.statistics['shared_face_assembly'] = metrics
            plan['fidelity']['shared_face_assembly'] = metrics
        sewing = {key: Dictionary.ValueAtKey(Topology.Dictionary(topology), key) for key in ('numerical_residual_regions_removed', 'numerical_residual_volume_m3', 'native_sewing_repaired')}
        if sewing['numerical_residual_regions_removed'] or sewing['native_sewing_repaired']:
            result.statistics['native_sewing'] = sewing
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('NATIVE_SEWING_REPAIRED', f"Native shared-room sewing repaired; removed {sewing['numerical_residual_regions_removed'] or 0} unowned microscopic regions ({sewing['numerical_residual_volume_m3'] or 0:.9g} m3)", 'warning'))
        if removed_faces:
            result.statistics['removed_zero_volume_internal_faces'] = removed_faces
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('ZERO_VOLUME_INTERNAL_PARTITIONS_REMOVED', f'Removed {removed_faces} opposite coincident internal faces; closed-room volumes retained', 'warning'))
        if progress:
            progress('identify_spatial_cells')
        IFC._Analytical_redraw_boundaries(result, plan, config, progress)
        result.fidelity = plan['fidelity']
        if progress:
            progress('classify_boundary_patches', native_faces=len(result.boundaries))
        IFC._Analytical_boundary_semantics_assign(result, plan, config)
        IFC._Analytical_envelope_measure_roof(result, plan)
        result.fidelity = plan['fidelity']
        result.fidelity['native_cell_coverage'] = result.statistics['rooms'] / len(plan['rooms'])
        result.fidelity['native_topology_connected'] = Topology.IsInstance(result.topology, 'CellComplex') or Topology.IsInstance(result.topology, 'Cell')
        result.editable_plan = plan
        dictionary = Dictionary.PythonDictionary(Topology.Dictionary(result.topology)) or {}
        Topology.SetDictionary(result.topology, {**dictionary, 'bim2bem_world_origin': result.origin, 'method': 'generative_redraw'})
        return result

    @staticmethod
    def _Analytical_redraw_refresh_fidelity(plan):
        """Re-measure agreement after manual edits; never retain stale fit scores."""
        from collections import defaultdict
        from shapely.geometry import shape
        from shapely.ops import unary_union
        grouped = defaultdict(list)
        references = {}
        weighted_iou = weighted_score = total = covered = reference_area = 0.0
        for room in plan['rooms']:
            fitted = shape(room['footprint'])
            original = shape(room['reference_footprint'])
            intersection, union = (fitted.intersection(original).area, fitted.union(original).area)
            iou = intersection / max(union, 1e-09)
            height = room['top'] - room['bottom']
            original_height = room['reference_top'] - room['reference_bottom']
            agreement = max(0.0, 1 - abs(height - original_height) / max(height, original_height, 0.1))
            reliability = 0.5 if room['reference_method'] == 'wall_partition_inference' else 0.7 if room['reference_method'] == 'convex_hull_fallback' else 1.0
            score = (0.7 * iou + 0.3 * agreement) * reliability
            room['area'] = fitted.area
            if 'air_top' in room:
                room['air_volume'] = fitted.area * max(0.0, room['air_top'] - room['reference_bottom'])
            room['confidence'].update(score=score, label='high' if score >= 0.85 else 'medium' if score >= 0.6 else 'low', footprint_iou=iou, height_agreement=agreement)
            room['boundary_displacement_max_m'] = fitted.boundary.hausdorff_distance(original.boundary)
            grouped[room['source_space_id']].append(fitted)
            references[room['source_space_id']] = original
            total += fitted.area
            weighted_iou += fitted.area * iou
            weighted_score += fitted.area * score
        for identity, original in references.items():
            reference_area += original.area
            covered += original.intersection(unary_union(grouped[identity])).area
        fidelity = plan['fidelity']
        aliases = fidelity.get('coincident_source_aliases', {})
        absorbed = {s['source'] for r in plan['rooms'] for s in r.get('absorbed_source_spaces', [])}
        represented_records = len(set(grouped) | absorbed | {source for source, primary in aliases.items() if primary in grouped})
        fidelity.update(weighted_footprint_iou=weighted_iou / max(total, 1e-09), confidence_score=weighted_score / max(total, 1e-09), source_area_coverage=covered / max(reference_area, 1e-09), represented_source_spaces=len(grouped), represented_source_records=represented_records, source_space_coverage=represented_records / max(fidelity.get('eligible_source_space_records', fidelity['reference_spaces']), 1), confidence_recomputed=True)

        if fidelity.get('source_space_coverage_applicable') is False:
            fidelity['inferred_reference_coverage'] = represented_records / max(fidelity['reference_spaces'], 1)
            fidelity['source_space_coverage'] = 1.0

    @staticmethod
    def _Analytical_redraw_absorb_slivers(rooms, warnings):
        """Reassign tiny drafting fragments across a shared edge, never leave holes."""
        from shapely.geometry import mapping, shape
        for room in sorted(list(rooms), key=lambda r: r['area']):
            drafting_fragment = room['area'] < 0.1 and room['reference_area'] > 20 * room['area']
            if room not in rooms or (room['area'] >= 0.03 and (not drafting_fragment)):
                continue
            polygon = shape(room['footprint'])
            candidates = []
            for other in rooms:
                if other is room or other['storey'] != room['storey'] or other['area'] < 0.03:
                    continue
                target = shape(other['footprint'])
                shared = polygon.boundary.intersection(target.boundary).length
                if shared > 0.001:
                    merged = polygon.union(target)
                    if merged.geom_type == 'Polygon' and merged.is_valid:
                        candidates.append((shared, other['id'], other, merged))
            if candidates:
                _, _, target, merged = max(candidates, key=lambda c: (c[0], c[1]))
                target['footprint'] = mapping(merged)
                target['area'] = merged.area
                target.setdefault('absorbed_fragments', []).append({'source': room['source_space_id'], 'area': polygon.area})
                rooms.remove(room)
                warnings.append({'code': 'DRAFTING_SLIVER_REASSIGNED', 'message': f'Reassigned a {polygon.area:.6f} m² fragment across its longest shared edge', 'sources': [room['source_space_id'], target['source_space_id']]})

    @staticmethod
    def _Analytical_redraw_boundaries(result, plan, config, progress=None):
        import numpy as np
        from shapely import make_valid
        from shapely.geometry import Polygon, mapping
        from shapely.ops import unary_union
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Dictionary import Dictionary
        cells = Topology.Cells(result.topology) if not Topology.IsInstance(result.topology, 'Cell') else [result.topology]
        from topologicpy.Cell import Cell
        assigned = set()
        for record in result.spaces:
            matched = [c for c in cells if IFC._Analytical_validation_contains(c, record['seed'], config.tolerance)]
            if len(matched) == 1:
                Topology.SetDictionary(matched[0], {'bim2bem_space_id': record['id'], 'TOPOLOGIC_name': record['name'], 'source_space_id': record['source_space_id']})
                assigned.add(next((i for i, c in enumerate(cells) if Topology.IsSame(c, matched[0]))))
                record['analytical_volume'] = Cell.Volume(matched[0], mantissa=8)
        unresolved_volume = 0.0
        for index, cell in enumerate(cells):
            if index in assigned:
                continue
            volume = Cell.Volume(cell, mantissa=8)
            unresolved_volume += volume
            points = np.array([Vertex.Coordinates(v, mantissa=10) for v in Topology.Vertices(cell)])
            height = float(points[:, 2].max() - points[:, 2].min())
            if height > config.tolerance and volume / height < 0.1:
                continue
            identity = f'review-native-region-{index:04d}'
            name = f'Review additional native region {index}'
            Topology.SetDictionary(cell, {'bim2bem_space_id': identity, 'TOPOLOGIC_name': name, 'source_space_id': '', 'role': 'unresolved_volume', 'confidence_score': 0.2})
            pieces = []
            for face in Topology.Faces(cell):
                if abs(Face.Normal(face)[2]) > 0.99:
                    p = [Vertex.Coordinates(v, mantissa=10)[:2] for v in Wire.Vertices(Face.ExternalBoundary(face))]
                    if len(p) < 3:
                        continue
                    polygon = make_valid(Polygon(p))
                    if polygon.area > 1e-06:
                        pieces.append(polygon)
            footprint = unary_union(pieces) if pieces else Polygon(points[:, :2]).convex_hull
            plan.setdefault('review_regions', []).append({'id': identity, 'footprint': mapping(footprint), 'bottom': float(points[:, 2].min()), 'top': float(points[:, 2].max()), 'role': 'unresolved_volume', 'volume': volume})
        if unresolved_volume:
            from topologicpy.Core import Core
            selected = [cell for index, cell in enumerate(cells) if index in assigned]
            if not selected:
                raise ValueError('Native assembly did not retain any cells identified by room seeds.')
            result.topology = IFC._Analytical_native_cell_collection(selected) if len(selected) > 1 else selected[0]
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('ADDITIONAL_NATIVE_REGIONS_OMITTED', f'{len(cells) - len(assigned)} residual regions ({unresolved_volume:.3f} m³) excluded from spatial cells', 'warning'))
        result.statistics['rooms'] = len(assigned)
        result.statistics['analytical_volume'] = sum((r['analytical_volume'] for r in result.spaces))
        plan['fidelity']['additional_native_regions'] = len(cells) - len(assigned)
        plan['fidelity']['unresolved_native_volume_m3'] = unresolved_volume
        plan['fidelity']['unresolved_native_volume_fraction'] = unresolved_volume / max(result.statistics['analytical_volume'], 1e-09)
        native_faces = {}
        # A collection of independent native cells has no indexed host graph.
        # Build exact face incidence once instead of invoking repeated searches.
        native_incidence = {}
        native_shapes = all(getattr(cell, 'shape', None) is not None for cell in cells)
        if native_shapes:
            retained_cells = [result.topology] if Topology.IsInstance(result.topology, 'Cell') else Topology.Cells(result.topology)
            for cell in retained_cells:
                for member in Topology.Faces(cell):
                    native_incidence.setdefault(hash(member.shape), []).append((member.shape, cell))
        if progress:
            progress('derive_native_boundaries', cells=len(cells))
        for face in Topology.Faces(result.topology):
            points = [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(Face.ExternalBoundary(face))]
            if native_shapes:
                adjacent = [cell for member, cell in native_incidence.get(hash(face.shape), []) if member.IsSame(face.shape)]
            else:
                adjacent = Topology.AdjacentTopologies(face, result.topology, topologyType='cell') or []
            if not adjacent and len(cells) == 1:
                adjacent = cells
            owners = [Dictionary.ValueAtKey(Topology.Dictionary(c), 'bim2bem_space_id') for c in adjacent]
            owners = [o for o in owners if o]
            bid = IFC._Analytical_geometry_stable_id('redraw-', points, min(config.tolerance, 1e-8))
            result.boundaries.append({'id': bid, 'vertices': points, 'owners': owners, 'sources': owners, 'holes': [[Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(w)] for w in Face.InternalBoundaries(face)], 'area': Face.Area(face, mantissa=8), 'net_opaque_area': Face.Area(face, mantissa=8), 'kind': 'internal' if len(owners) == 2 else 'external', 'exposure': 'interzone' if len(owners) == 2 else 'unknown', 'physical_or_virtual': 'physical', 'construction_assignment': 'requires_review'})
            Topology.SetDictionary(face, {'bim2bem_boundary_id': bid, 'owners': owners, 'exposure': 'requires_review'})
            native_faces[bid] = face
        result.statistics['boundaries'] = len(result.boundaries)
        result.statistics['shared_faces'] = sum((b['kind'] == 'internal' for b in result.boundaries))
        if progress:
            progress('project_reference_openings', native_faces=len(native_faces))
        IFC._Analytical_redraw_openings(result, plan, native_faces, config)

    @staticmethod
    def _Analytical_opening_normal(points, tolerance=1e-9):
        """Return a stable opening normal without invoking LAPACK/SVD.

        Some Windows NumPy/OCC combinations abort the whole interpreter in
        ``numpy.linalg.svd``.  Aperture placement only needs a normal for a
        nearly planar polygon, so a deterministic cross-product search is
        sufficient and keeps this safety-critical path pure Python.
        """
        import math
        import numpy as np
        points = [tuple(float(value) for value in point) for point in points]
        if len(points) < 3:
            return None
        origin = points[0]
        for index in range(1, len(points) - 1):
            ax = points[index][0] - origin[0]
            ay = points[index][1] - origin[1]
            az = points[index][2] - origin[2]
            for next_index in range(index + 1, len(points)):
                bx = points[next_index][0] - origin[0]
                by = points[next_index][1] - origin[1]
                bz = points[next_index][2] - origin[2]
                nx = ay * bz - az * by
                ny = az * bx - ax * bz
                nz = ax * by - ay * bx
                length = math.sqrt(nx * nx + ny * ny + nz * nz)
                if length <= tolerance:
                    continue
                normal = (nx / length, ny / length, nz / length)
                # Reject a genuinely non-planar opening rather than guessing
                # a host face from an unstable least-squares fit.
                if max(abs((point[0] - origin[0]) * normal[0] +
                           (point[1] - origin[1]) * normal[1] +
                           (point[2] - origin[2]) * normal[2])
                       for point in points) > max(tolerance * 100.0, 1e-6):
                    return None
                return np.asarray(normal, dtype=float)
        return None

    @staticmethod
    def _Analytical_redraw_openings(result, plan, native_faces, config):
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import Polygon, MultiPoint, shape
        from shapely.strtree import STRtree
        from topologicpy.Topology import Topology
        from topologicpy.Vertex import Vertex
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Context import Context
        from topologicpy.Aperture import Aperture
        all_boundary_z = [float(point[2]) for boundary in result.boundaries
                          for point in boundary.get('vertices', [])]
        absolute_bottom = min(all_boundary_z, default=0.0)
        bottom_face_tolerance = max(0.05, config.tolerance * 10.0)
        candidates = []
        for boundary in result.boundaries:
            try:
                plane = IFC._Analytical_geometry_Plane.polygon(boundary['vertices'], config.tolerance)
            except ValueError:
                continue
            points = np.asarray(boundary['vertices'])
            horizontal = np.array([-plane.normal[1], plane.normal[0], 0.0])
            distances = points @ horizontal
            origin = plane.normal * plane.offset
            segment = MultiPoint(points[:, :2]).convex_hull
            host = Polygon(plane.project(points), [plane.project(h) for h in boundary.get('holes', [])])
            is_absolute_bottom = (
                abs(float(plane.normal[2])) > 0.95 and
                float(np.ptp(points[:, 2])) <= bottom_face_tolerance and
                abs(float(np.mean(points[:, 2])) - absolute_bottom) <= bottom_face_tolerance)
            candidates.append((boundary, plane, host, horizontal, segment,
                               is_absolute_bottom))
        tree = STRtree([row[4] for row in candidates]) if candidates else None
        mapped, missing, removed_doors = (set(), [], [])
        suppressed_bottom_openings = []
        occupied = defaultdict(list)
        written_apertures = []
        for opening in plan.get('reference_openings', []):
            foot = shape(opening['footprint'])
            fill = plan.get('fill_types', {}).get(str(opening['id']), {'kind': 'void', 'source': opening['source']})
            is_door = fill['kind'] == 'door'
            if is_door:
                centre = foot.centroid
                z = 0.5 * (opening['bottom'] + opening['top'])
                orphan = False
                for room in plan['rooms']:
                    if not room['bottom'] < z < room['top']:
                        continue
                    polygon = shape(room['footprint'])
                    if not polygon.covers(centre):
                        continue
                    if polygon.boundary.distance(centre) > 0.3 and any((shape(p).buffer(0.01).covers(centre) for p in room.get('absorbed_internal_footprints', []))):
                        orphan = True
                    if polygon.boundary.distance(centre) > 0.3 and any((s.get('footprint') and shape(s['footprint']).boundary.distance(foot) < 0.1 for s in room.get('absorbed_source_spaces', []))):
                        orphan = True
                if orphan:
                    removed_doors.append({'source': opening['source'], 'door_id': fill['source'], 'reason': 'host_partition_removed'})
                    continue
            points = np.array(foot.convex_hull.exterior.coords[:-1]) if foot.convex_hull.geom_type == 'Polygon' else None
            if points is None or tree is None or opening['top'] - opening['bottom'] < 0.05:
                if is_door:
                    removed_doors.append({'source': opening['source'], 'door_id': fill['source'], 'reason': 'no_analytical_host'})
                else:
                    missing.append(opening['source'])
                continue
            rectangle = np.array(foot.minimum_rotated_rectangle.exterior.coords[:-1])
            vectors = np.roll(rectangle, -1, axis=0) - rectangle
            lengths = np.linalg.norm(vectors, axis=1)
            major_direction = vectors[np.argmax(lengths)] / max(lengths.max(), 1e-09)
            spatial_points = np.array(opening.get('points', [[x, y, z] for x, y in points for z in (opening['bottom'], opening['top'])]))
            opening_normal = IFC._Analytical_opening_normal(spatial_points,
                                                            config.tolerance)
            matches = []
            suppressed_match = False
            for index in tree.query(foot.buffer(0.8)):
                boundary, plane, host, direction, segment, is_absolute_bottom = candidates[int(index)]
                if opening_normal is not None and abs(plane.normal @ opening_normal) < 0.8:
                    continue
                if opening_normal is None and abs(plane.normal[2]) < 0.1 and (lengths.max() > 1.5 * lengths.min()) and (abs(float(direction[:2] @ major_direction)) < 0.8):
                    continue
                distance = abs(float(np.array([foot.centroid.x, foot.centroid.y, 0.5 * (opening['bottom'] + opening['top'])]) @ plane.normal - plane.offset))
                if distance > 0.8:
                    continue
                projected = MultiPoint(plane.project(spatial_points)).convex_hull
                clipped = projected.intersection(host)
                if clipped.area < 0.05:
                    continue
                if is_absolute_bottom:
                    # The absolute bottom slab is the ground enclosure of the
                    # analytical model.  Do not turn questionable IFC slab
                    # openings into holes in that face.
                    suppressed_match = True
                    continue
                score = distance + 0.05 * (1 - min(1.0, clipped.area / max(projected.area, 1e-09)))
                matches.append((score, distance, int(index), clipped, projected.area))
            if not matches:
                if suppressed_match:
                    suppressed_bottom_openings.append(opening['source'])
                    continue
                if is_door:
                    removed_doors.append({'source': opening['source'], 'door_id': fill['source'], 'reason': 'no_analytical_host'})
                else:
                    missing.append(opening['source'])
                continue
            best = min(matches, key=lambda m: m[0])
            best_plane = candidates[best[2]][1]
            for score, distance, index, clipped, reference_area in matches:
                boundary, plane, host, direction, _, _ = candidates[index]
                if np.linalg.norm(best_plane.normal - plane.normal) <= 1e-06:
                    if abs(best_plane.offset - plane.offset) > 0.02:
                        continue
                elif best_plane.normal @ plane.normal < 0.85 or distance > best[1] + 0.1:
                    continue
                for polygon in IFC._Analytical_evidence_polygons(clipped):
                    if polygon.interiors or any((polygon.intersection(p).area > 0.001 for p in occupied[boundary['id']])):
                        continue
                    try:
                        vertices = plane.lift(np.array(polygon.exterior.coords[:-1])).tolist()
                        projected_face = Face.ByVertices([Vertex.ByCoordinates(*p) for p in vertices], tolerance=min(config.tolerance, 1e-7), silent=True)
                        if projected_face is None:
                            continue
                        offset_faces = IFC._Analytical_offset_aperture_face(
                            projected_face, 0.001, min(config.tolerance, 1e-7))
                        if not offset_faces:
                            continue
                        fill = plan.get('fill_types', {}).get(str(opening['id']), {'kind': 'void', 'source': opening['source']})
                        for offset_face in offset_faces:
                            offset_vertices = [Vertex.Coordinates(v) for v in Wire.Vertices(Face.ExternalBoundary(offset_face))]
                            if native_faces.get(boundary['id']) is None:
                                continue
                            Topology.SetDictionary(offset_face, {'opening_id': fill['source'] or opening['source'], 'kind': fill['kind'], 'host_boundary_id': boundary['id'], 'projection_offset_m': 0.001})
                            result.openings.append({'id': fill['source'] or opening['source'], 'reference_opening_id': opening['source'], 'boundary_id': boundary['id'], 'vertices': offset_vertices, 'area': Face.Area(offset_face), 'kind': fill['kind'], 'owners': boundary['owners'], 'sources': [opening['source']] + ([opening['source_parent_opening']] if opening.get('source_parent_opening') else []), 'projection_distance_m': distance, 'projection_offset_m': 0.001, 'area_retention': min(1.0, Face.Area(offset_face) / reference_area)})
                            written_apertures.append((result.openings[-1], offset_face))
                            boundary['net_opaque_area'] -= Face.Area(offset_face)
                            occupied[boundary['id']].append(polygon)
                            mapped.add(opening['source'])
                    except (ValueError, RuntimeError, TypeError):
                        continue
            if opening['source'] not in mapped:
                if is_door:
                    removed_doors.append({'source': opening['source'], 'door_id': fill['source'], 'reason': 'no_analytical_host'})
                else:
                    missing.append(opening['source'])
        by_identity = defaultdict(list)
        for record, face in written_apertures:
            by_identity[record['id']].append((record, face))
        for identity, entries in by_identity.items():
            for index, (record, face) in enumerate(sorted(entries, key=lambda e: (e[0]['boundary_id'], e[0]['vertices']))):
                record['source_element_id'] = identity
                if len(entries) > 1:
                    record['id'] = f'{identity}:fragment{index + 1}'
                Topology.SetDictionary(face, {'opening_id': record['id'], 'source_element_id': identity, 'kind': record['kind'], 'host_boundary_id': record['boundary_id'], 'projection_offset_m': record['projection_offset_m']})
        removed_ids = {d['source'] for d in removed_doors}
        plan['reference_openings'] = [o for o in plan.get('reference_openings', []) if o['source'] not in removed_ids]
        previous = {d['source']: d for d in plan.get('removed_orphan_doors', [])}
        previous.update({d['source']: d for d in removed_doors})
        plan['removed_orphan_doors'] = list(previous.values())
        plan['fidelity']['removed_orphan_doors'] = plan['removed_orphan_doors']
        plan['fidelity']['reference_openings'] = len(plan.get('reference_openings', []))
        plan['fidelity']['mapped_reference_openings'] = len(mapped)
        plan['fidelity']['opening_mapping_coverage'] = len(mapped) / max(len(plan.get('reference_openings', [])), 1)
        plan['fidelity']['unmapped_openings'] = sorted(set(missing))
        plan['fidelity']['opening_fragment_count'] = len(result.openings)
        plan['fidelity']['suppressed_absolute_bottom_openings'] = sorted(set(suppressed_bottom_openings))
        plan['fidelity']['split_reference_openings'] = sum(
            len(entries) > 1 for entries in by_identity.values())
        attached_count = 0
        for record, face in written_apertures:
            host = native_faces[record['boundary_id']]
            if Aperture.ByTopologyContext(face, Context.ByTopologyParameters(host)) is None:
                raise ValueError(f"Could not attach analytical aperture {record['id']}")
            attached_count += 1
        plan['fidelity']['aperture_faces_attached'] = attached_count
        if missing:
            result.diagnostics.append(IFC._Analytical_model_Diagnostic('OPENINGS_REQUIRE_REVIEW', f'{len(set(missing))} reference openings could not be placed confidently; retained in editable plan', 'warning', sorted(set(missing))))

    @staticmethod
    def _Analytical_persistence_geometry_signature(topology, tolerance=1e-05):
        """Validate native incidence independently of coordinate fingerprints."""
        from collections import Counter, defaultdict
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Dictionary import Dictionary
        cells = [topology] if Topology.IsInstance(topology, 'Cell') else Topology.Cells(topology)
        native = bool(cells) and all(getattr(cell, 'shape', None) is not None for cell in cells)
        if native:
            from OCC.Core.TopTools import TopTools_IndexedMapOfShape
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.TopoDS import topods
            from OCC.Core.BRepCheck import BRepCheck_Analyzer
            native_faces = TopTools_IndexedMapOfShape()
            incidence = Counter()
            precise_faces = defaultdict(list)
        rooms, faces = ({}, defaultdict(list))
        for cell in cells:
            identity = Dictionary.ValueAtKey(Topology.Dictionary(cell), 'bim2bem_space_id')
            if not identity or identity in rooms:
                raise ValueError('Native persistence requires unambiguous room identities')
            if native and not BRepCheck_Analyzer(cell.shape).IsValid():
                raise ValueError('A generated room fails native solid validation')
            rooms[identity] = round(Cell.Volume(cell, mantissa=8), 6)
            edges = Counter()
            if native:
                native_edges = TopTools_IndexedMapOfShape()
            for face in Topology.Faces(cell):
                if native:
                    incidence[native_faces.Add(face.shape)] += 1
                    explorer = TopExp_Explorer(face.shape, TopAbs_EDGE)
                    while explorer.More():
                        edge = topods.Edge(explorer.Current()); explorer.Next()
                        if not BRep_Tool.Degenerated(edge):
                            edges[native_edges.Add(edge)] += 1
                else:
                    for edge in Topology.Edges(face):
                        coordinates = [Vertex.Coordinates(v, mantissa=10) for v in Topology.Vertices(edge)]
                        edges[tuple(sorted(tuple(round(c/tolerance) for c in p) for p in coordinates))] += 1
                points = [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(Face.ExternalBoundary(face))]
                faces[IFC._Analytical_geometry_face_key(points, tolerance)].append(face)
                if native:
                    epsilon = min(tolerance, 1e-8)
                    outer = IFC._Analytical_geometry_face_key(points, epsilon)
                    holes = tuple(sorted(IFC._Analytical_geometry_face_key([Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(w)], epsilon) for w in Face.InternalBoundaries(face)))
                    precise_faces[outer, holes].append(face)
            if any(count != 2 for count in edges.values()):
                raise ValueError('A generated room shell has invalid edge incidence')
        if native:
            if any(count > 2 for count in incidence.values()):
                raise ValueError('More than two rooms occupy an interface')
            if Topology.IsInstance(topology, 'CellComplex'):
                for entries in precise_faces.values():
                    if len(entries) == 2 and not entries[0].shape.IsSame(entries[1].shape):
                        raise ValueError('Coincident analytical interfaces are not topologically shared')
            shared = sum(count == 2 for count in incidence.values())
        else:
            shared = 0
            for entries in faces.values():
                if len(entries) > 2:
                    raise ValueError('More than two rooms occupy an interface')
                if len(entries) == 2:
                    if not Topology.IsSame(entries[0], entries[1]):
                        if Topology.IsInstance(topology, 'CellComplex'):
                            raise ValueError('Coincident analytical interfaces are not topologically shared')
                    else:
                        shared += 1
        return (rooms, {key: len(value) for key, value in faces.items()}, shared)

    @staticmethod
    def _Analytical_persistence_restore(topology, metadata, tolerance=1e-05):
        import numpy as np
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Vertex import Vertex
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Context import Context
        from topologicpy.Aperture import Aperture
        cells = [topology] if Topology.IsInstance(topology, 'Cell') else Topology.Cells(topology)
        bounds = []
        for cell in cells:
            coords = np.array([Vertex.Coordinates(v, mantissa=10) for v in Topology.Vertices(cell)])
            bounds.append((cell, coords.min(0), coords.max(0)))
        for room in metadata['spaces']:
            seed = np.array(room['seed'])
            matches = [cell for cell, low, high in bounds if np.all(seed >= low - tolerance) and np.all(seed <= high + tolerance) and IFC._Analytical_validation_contains(cell, seed, tolerance)]
            if len(matches) != 1:
                raise ValueError(f"Could not restore native room identity {room['id']}")
            Topology.SetDictionary(matches[0], {'bim2bem_space_id': room['id'], 'TOPOLOGIC_name': room['name'], 'source_space_id': room.get('source_space_id', room['id']), 'role': room.get('role', 'room'), 'confidence_score': room.get('confidence', {}).get('score', 0.0), **room.get('ifc_provenance', {}), **{k:room[k] for k in ('tpy_id','tpy_building_id','tpy_cellcomplex_id') if k in room}})
        boundary_records = {IFC._Analytical_geometry_face_key(b['vertices'], max(tolerance, 1e-6)): b for b in metadata['boundaries']}
        faces = {}
        for face in Topology.Faces(topology):
            points = [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(Face.ExternalBoundary(face))]
            record = boundary_records.get(IFC._Analytical_geometry_face_key(points, max(tolerance, 1e-6)))
            if record:
                faces[record['id']] = face
                Topology.SetDictionary(face, {'bim2bem_boundary_id': record['id'], 'owners': record['owners'], **record.get('ifc_provenance', {}), **{k:record[k] for k in ('tpy_id','tpy_building_id') if k in record}})
        # Restore component IDs from the persistent room-to-component relations,
        # rather than assuming a particular enumeration order after BREP reload.
        complexes = [topology] if Topology.IsInstance(topology, 'CellComplex') else (Topology.CellComplexes(topology, silent=True) or [])
        for cc in complexes:
            ids = {Dictionary.ValueAtKey(Topology.Dictionary(c), 'tpy_cellcomplex_id', silent=True)
                   for c in Topology.Cells(cc) or []}
            ids.discard(None)
            if len(ids) > 1:
                raise ValueError('Native persistence changed analytical component membership')
            if ids:
                ccid = next(iter(ids))
                current = Topology.Dictionary(cc)
                current = current if isinstance(current, dict) else (Dictionary.PythonDictionary(current) or {} if current is not None else {})
                Topology.SetDictionary(cc, {**current, **metadata.get('ifc_provenance', {}), 'tpy_id': ccid,
                    **({'tpy_building_id': metadata['tpy_id']} if metadata.get('tpy_id') else {})})
        restored_openings = 0
        for opening in metadata.get('openings', []):
            host = faces.get(opening['boundary_id'])
            if host is None:
                raise ValueError('An aperture host was lost in native persistence')
            face = Face.ByVertices([Vertex.ByCoordinates(*p) for p in opening['vertices']], tolerance=tolerance, silent=True)
            context = Context.ByTopologyParameters(host, 0.5, 0.5, 0.5)
            Topology.SetDictionary(face, {'opening_id': opening['id'], 'kind': opening['kind'], 'host_boundary_id': opening['boundary_id'], **{k:opening[k] for k in ('source_element_id','projection_offset_m') if k in opening}, **opening.get('ifc_provenance', {}), **{k:opening[k] for k in ('tpy_id','tpy_parent_id','tpy_building_id') if k in opening}})
            if Aperture.ByTopologyContext(face, context) is None:
                raise ValueError('An aperture could not be restored')
            restored_openings += 1
        root_ids = ({'tpy_id': metadata['tpy_id']} if metadata.get('tpy_id') else {})
        component_ids = sorted({room['tpy_cellcomplex_id'] for room in metadata['spaces'] if room.get('tpy_cellcomplex_id')})
        if component_ids and not Topology.IsInstance(topology, 'CellComplex'):
            root_ids['tpy_ids'] = component_ids
        root_dictionary = Topology.Dictionary(topology)
        root_dictionary = root_dictionary if isinstance(root_dictionary, dict) else (Dictionary.PythonDictionary(root_dictionary) or {} if root_dictionary is not None else {})
        Topology.SetDictionary(topology, {**root_dictionary, 'bim2bem_world_origin': metadata['origin'],
            'method': 'generative_redraw', **metadata.get('ifc_provenance', {}), **root_ids})
        return (topology, restored_openings)

    @staticmethod
    def _Analytical_persistence_save_model(result, directory, tolerance=1e-05):
        import json
        from pathlib import Path
        from topologicpy.Topology import Topology
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if result.buildings:
            return IFC._Analytical_persistence_save_buildings(result, directory, tolerance)
        signature = IFC._Analytical_persistence_geometry_signature(result.topology, tolerance)
        metadata = {'format_version': 2, 'origin': result.origin, 'geometry_coordinate_frame': 'ifc_world_metres', 'metadata_coordinate_frame': result.statistics.get('topology_coordinate_frame', 'local_metres'), 'world_from_local_translation': result.origin, 'spaces': result.spaces, 'boundaries': result.boundaries, 'boundary_patches': result.boundary_patches, 'openings': result.openings, 'fidelity': result.fidelity, 'building_id': result.building_id, 'ifc_provenance': result.statistics.get('ifc_source_provenance', {}), 'tpy_id': result.statistics.get('tpy_id')}
        path = directory / 'building.brep'
        clean = Topology.ByBREPString(Topology.BREPString(result.topology, silent=True), silent=True)
        exported = Topology.Translate(clean, *result.origin, transferDictionaries=False, silent=True)
        if exported is None or not Topology.ExportToBREP(exported, str(path), overwrite=True, silent=True):
            raise ValueError('Exact native BREP export failed')
        (directory / 'building.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        restored = Topology.ByBREPPath(str(path), silent=True)
        if restored is None:
            raise ValueError('Exact native BREP could not be reopened')
        restored = Topology.Translate(restored, *[-v for v in result.origin], transferDictionaries=False, silent=True)
        restored, apertures = IFC._Analytical_persistence_restore(restored, metadata, tolerance)
        if IFC._Analytical_persistence_geometry_signature(restored, tolerance) != signature or apertures != len(result.openings):
            raise ValueError('Native geometry/provenance round trip did not preserve the designed model')
        result.statistics.update(native_roundtrip_verified=True, persistence_format='BREP+JSON', brep_coordinate_frame='ifc_world_metres', verified_shared_faces=signature[2], native_cells_verified=len(signature[0]))

    @staticmethod
    def _Analytical_persistence_load_model(directory, tolerance=1e-05):
        """Reopen into the local calculation frame, with provenance and apertures.

        The standalone BREP is in IFC world coordinates. Version-1 BREP files were
        local already; the sidecar explicitly distinguishes both export conventions.
        """
        import json
        from pathlib import Path
        from topologicpy.Topology import Topology
        directory = Path(directory)
        metadata = json.loads((directory / 'building.metadata.json').read_text(encoding='utf-8'))
        if metadata.get('buildings'):
            from topologicpy.Cluster import Cluster
            return Cluster.ByTopologies([IFC._Analytical_persistence_load_model(directory / entry['directory'], tolerance) for entry in metadata['buildings'] if entry.get('usable', True)])
        topology = Topology.ByBREPPath(str(directory / 'building.brep'), silent=True)
        if topology is None:
            raise ValueError('Native BREP could not be read')
        if metadata.get('geometry_coordinate_frame') == 'ifc_world_metres':
            topology = Topology.Translate(topology, *[-v for v in metadata['origin']], transferDictionaries=False, silent=True)
        return IFC._Analytical_persistence_restore(topology, metadata, tolerance)[0]

    @staticmethod
    def _Analytical_persistence_save_buildings(result, directory, tolerance):
        """Each building is independently verifiable, even when their bounds overlap."""
        import json
        from topologicpy.Topology import Topology
        entries = []
        for index, building in enumerate(result.buildings):
            if building.topology is None:
                entries.append({'id': building.building_id, 'directory': None, 'usable': False})
                continue
            child = directory / 'buildings' / f'{index + 1:03d}'
            child.mkdir(parents=True, exist_ok=True)
            IFC._Analytical_persistence_save_model(building, child, tolerance)
            (child / 'report.json').write_text(json.dumps(building.report(), indent=2) + '\n', encoding='utf-8')
            (child / 'editable-plan.json').write_text(json.dumps(building.editable_plan, indent=2) + '\n', encoding='utf-8')
            entries.append({'id': building.building_id, 'directory': child.relative_to(directory).as_posix(), 'usable': True})
        clean = Topology.ByBREPString(Topology.BREPString(result.topology, silent=True), silent=True)
        world = Topology.Translate(clean, *result.origin, transferDictionaries=False, silent=True)
        if not Topology.ExportToBREP(world, str(directory / 'building.brep'), overwrite=True, silent=True):
            raise ValueError('Site collection export failed')
        metadata = {'format_version': 3, 'geometry_coordinate_frame': 'ifc_world_metres', 'origin': result.origin, 'buildings': entries, 'collection_type': 'independent_buildings'}
        (directory / 'building.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        result.statistics.update(native_roundtrip_verified=all((b.statistics.get('native_roundtrip_verified', False) for b in result.buildings)), brep_coordinate_frame='ifc_world_metres', persistence_format='independent_buildings+BREP+JSON', native_cells_verified=sum((b.statistics.get('native_cells_verified', 0) for b in result.buildings)))

    @staticmethod
    def _Analytical_api_analytical_model(source, options=None, coordinate_frame='world', verify=True, progress=None):
        """Return a reviewable Result with independent building CellComplexes.

        Accepts an IFC path or native IFCModel. Native import is unchanged. World
        coordinates are the public default; editable plans explicitly retain their
        own local calculation origin. No result is certified simulation-ready.
        """
        if coordinate_frame not in {'world', 'local'}:
            raise ValueError("coordinate_frame must be 'world' or 'local'")
        config = IFC._Analytical_model_Config(**options) if isinstance(options, dict) else options or IFC._Analytical_model_Config()
        if not isinstance(config, IFC._Analytical_model_Config):
            raise TypeError('options must be a Config or a dictionary of Config fields')
        try:
            result = IFC._Analytical_redraw_generate(source, config, progress)
        except (ValueError, RuntimeError, OSError) as exc:
            return IFC._Analytical_model_Result(diagnostics=[IFC._Analytical_model_Diagnostic('ANALYTICAL_RECONSTRUCTION_FAILED', str(exc), 'error')])
        models = result.buildings or [result]
        if verify:
            for building in models:
                if building.topology is None:
                    continue
                try:
                    signatures = IFC._Analytical_persistence_geometry_signature(building.topology, config.tolerance)
                    building.statistics.update(geometry_verified=True, verified_shared_faces=signatures[2], verified_cells=len(signatures[0]))
                except ValueError as exc:
                    building.diagnostics.append(IFC._Analytical_model_Diagnostic('GEOMETRY_REQUIRES_REVIEW', str(exc), 'warning'))
                    building.statistics['geometry_verified'] = False
            result.statistics['geometry_verified'] = all((b.statistics.get('geometry_verified', False) for b in models))
        if coordinate_frame == 'world':
            if result.buildings:
                result = IFC._Analytical_buildings_combine([IFC._Analytical_api_world(b) for b in result.buildings], [0.0, 0.0, 0.0])
                result.statistics['geometry_verified'] = all((b.statistics.get('geometry_verified', False) for b in result.buildings))
            else:
                result = IFC._Analytical_api_world(result)
        return result

    @staticmethod
    def _Analytical_api_world(result):
        from copy import deepcopy
        from dataclasses import replace
        if result.topology is None:
            return result
        from topologicpy.Topology import Topology
        origin = result.origin
        clean = Topology.ByBREPString(Topology.BREPString(result.topology, silent=True), silent=True)
        topology = Topology.Translate(clean, *origin, transferDictionaries=False, silent=True)
        if topology is None:
            raise ValueError('Could not restore IFC world placement')
        spaces, boundaries, openings, patches = (deepcopy(v) for v in (result.spaces, result.boundaries, result.openings, result.boundary_patches))
        for space in spaces:
            space['seed'] = [v + origin[i] for i, v in enumerate(space['seed'])]
            if 'air_top' in space:
                space['air_top'] += origin[2]
        for record in boundaries + openings + patches:
            record['vertices'] = [[v + origin[i] for i, v in enumerate(p)] for p in record['vertices']]
            if 'holes' in record:
                record['holes'] = [[[v + origin[i] for i, v in enumerate(p)] for p in ring] for ring in record['holes']]
        meta = {'origin': [0.0, 0.0, 0.0], 'spaces': spaces, 'boundaries': boundaries, 'openings': openings, 'ifc_provenance': result.statistics.get('ifc_source_provenance', {}), 'tpy_id': result.statistics.get('tpy_id')}
        topology, _ = IFC._Analytical_persistence_restore(topology, meta)
        return replace(result, topology=topology, origin=[0.0, 0.0, 0.0], spaces=spaces, boundaries=boundaries, openings=openings, boundary_patches=patches, statistics={**result.statistics, 'topology_coordinate_frame': 'ifc_world_metres', 'calculation_origin': origin})

    @staticmethod
    def NavigationModel(model, eyeHeight: float = 1.6, maxSlope: float = 45.0,
                        obstacleTypes=None, excludeTypes=None):
        """Extract an editable NavigationModel from a parsed IFC model.

        Coordinates are world metres. Roofs are excluded, containment determines
        storeys before elevation fallback, and openings cut host obstacles.
        maxSlope is the maximum slab walking slope in degrees. Stairs, ramps,
        landings and lifts remain separate connector descriptors. This method
        does not reparse the input model. See topologicpy.Navigation.
        """
        from topologicpy.Navigation import Navigation
        return Navigation._ByIFC(model, eyeHeight=eyeHeight, maxSlope=maxSlope,
                                 obstacleTypes=obstacleTypes, excludeTypes=excludeTypes)

    @staticmethod
    def ExportAnalyticalModel(result, path, overwrite=False, wallThickness=0.2,
                              slabThickness=0.2, roofThickness=0.2, tolerance=0.00001):
        """Export an AnalyticalModel result as IFC2X3 for IDA ICE; returns an export report."""
        return _AnalyticalIFCExporter.ExportToIFC(result, path, overwrite,
                    wallThickness, slabThickness, roofThickness, tolerance)

    @staticmethod
    def Export(
        model,
        path: str,
        overwrite: bool = False,
        preserveSourceFormatting: bool = True,
        validate: bool = True,
        updateModel: bool = True,
        silent: bool = False,
    ) -> str:
        """
        Exports an in-memory IFCModel to an IFC STEP Physical File.

        The method is intended for round-trip export of models created with
        ``IFC.ModelByPath`` and subsequently modified in memory. Unchanged STEP
        entity statements are preserved verbatim from the source file whenever
        possible. New or modified ``IFCFastEntity`` objects are serialized from
        their in-memory values.

        Parameters
        ----------
        model : IFCModel
            The input in-memory IFC model.
        path : str
            The output IFC file path. The ``.ifc`` extension is added when the
            input path has no extension.
        overwrite : bool , optional
            If set to True, an existing output file may be replaced atomically.
            Default is False.
        preserveSourceFormatting : bool , optional
            If set to True and the model has a readable ``sourcePath``, unchanged
            source entity statements are copied verbatim. This is the preferred
            round-trip mode because the current lightweight parser represents
            both quoted STEP strings and enumeration values as Python strings.
            Default is True.
        validate : bool , optional
            If set to True, validates entity ids and references before writing,
            reparses the temporary exported file, and verifies that its parsed
            entities match the in-memory model before replacing the destination.
            Default is True.
        updateModel : bool , optional
            If set to True after a successful export, updates ``model.sourcePath``
            and its preserved header and marks the model as clean. The model
            revision is not changed because export does not alter its entities.
            Default is True.
        silent : bool , optional
            If set to True, suppresses errors, warnings, and information messages.
            Default is False.

        Returns
        -------
        str
            The absolute exported IFC path, or None if the operation fails.

        Notes
        -----
        The exporter writes the existing parsed IFC model; it does not rebuild
        product geometry. It therefore preserves semantic relationships added by
        ``IFC.SemanticRelationshipsByGraph`` together with the original IFC
        entities and references.

        For source-backed models, unchanged entity statements are preserved
        exactly. For a model created only from a raw entity dictionary, generic
        serialization is used. The four relationship classes currently created
        by ``IFC.SemanticRelationshipsByGraph`` are serialized explicitly and do
        not depend on string/enumeration heuristics.
        """
        import datetime
        import math
        import os
        import re
        import uuid

        method_name = "IFC.Export"

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print(f"{method_name} - Error: Invalid IFCModel. Returning None.")
            return None

        if not isinstance(path, str) or not path.strip():
            if not silent:
                print(f"{method_name} - Error: Invalid output path. Returning None.")
            return None

        for value, name in (
            (overwrite, "overwrite"),
            (preserveSourceFormatting, "preserveSourceFormatting"),
            (validate, "validate"),
            (updateModel, "updateModel"),
        ):
            if not isinstance(value, bool):
                if not silent:
                    print(
                        f"{method_name} - Error: {name} must be a boolean. "
                        "Returning None."
                    )
                return None

        path = os.path.abspath(os.path.expanduser(path.strip()))
        root, extension = os.path.splitext(path)
        if not extension:
            path = root + ".ifc"

        parent = os.path.dirname(path) or os.getcwd()
        if not os.path.isdir(parent):
            if not silent:
                print(
                    f"{method_name} - Error: The output directory does not "
                    "exist. Returning None."
                )
            return None

        if os.path.exists(path) and not overwrite:
            if not silent:
                print(
                    f"{method_name} - Error: The output file already exists and "
                    "overwrite is False. Returning None."
                )
            return None

        entities = model.entities
        if not isinstance(entities, dict) or not entities:
            if not silent:
                print(f"{method_name} - Error: The model has no entities. Returning None.")
            return None

        def iter_references(value):
            if (
                isinstance(value, tuple)
                and len(value) == 2
                and value[0] == "REF"
            ):
                try:
                    yield int(value[1])
                except Exception:
                    return
                return

            if isinstance(value, (list, tuple)):
                for item in value:
                    yield from iter_references(item)

        def validation_error():
            seen_ids = set()
            global_ids = {}

            for entity_id, entity in entities.items():
                if not isinstance(entity_id, int) or entity_id <= 0:
                    return f"Invalid STEP id key: {entity_id!r}"
                if entity_id in seen_ids:
                    return f"Duplicate STEP id: #{entity_id}"
                seen_ids.add(entity_id)

                if not isinstance(entity, IFCFastEntity):
                    return f"Entity #{entity_id} is not an IFCFastEntity"
                if entity.id != entity_id:
                    return (
                        f"Entity dictionary key #{entity_id} does not match "
                        f"entity.id #{entity.id}"
                    )
                if not isinstance(entity.type, str) or not re.fullmatch(
                    r"IFC[A-Z0-9_]+",
                    entity.type.strip().upper(),
                ):
                    return f"Entity #{entity_id} has an invalid IFC type"
                if not isinstance(entity.args, list):
                    return f"Entity #{entity_id} args must be a list"

                for reference_id in iter_references(entity.args):
                    if reference_id not in entities:
                        return (
                            f"Entity #{entity_id} references missing entity "
                            f"#{reference_id}"
                        )

                if len(entity.args) > 1:
                    global_id = entity.args[0]
                    owner_references = list(iter_references(entity.args[1]))
                    owner_entity = (
                        entities.get(owner_references[0])
                        if len(owner_references) == 1
                        else None
                    )
                    is_ifc_root = (
                        isinstance(owner_entity, IFCFastEntity)
                        and owner_entity.type == "IFCOWNERHISTORY"
                    )
                    if (
                        is_ifc_root
                        and isinstance(global_id, str)
                        and len(global_id) == 22
                        and re.fullmatch(
                            r"[0-9A-Za-z_$]{22}",
                            global_id,
                        )
                    ):
                        previous = global_ids.get(global_id)
                        if previous is not None:
                            return (
                                f"Duplicate IFC GlobalId {global_id!r} on "
                                f"entities #{previous} and #{entity_id}"
                            )
                        global_ids[global_id] = entity_id

            return None

        if validate:
            error = validation_error()
            if error is not None:
                if not silent:
                    print(f"{method_name} - Error: {error}. Returning None.")
                return None

        source_data = None
        source_entities = {}
        source_statements = {}
        source_enum_tokens = set()
        source_header = None
        source_schema = None

        source_path = model.sourcePath
        if (
            preserveSourceFormatting
            and isinstance(source_path, str)
            and os.path.isfile(source_path)
        ):
            try:
                with open(source_path, "rb") as source_file:
                    source_data = source_file.read()

                source_text = source_data.decode("utf-8", errors="ignore")
                source_header, source_schema = IFC._step_header_and_schema(source_text)
                source_entities = IFCFastTopology.ParseBytes(
                    source_data,
                    silent=True,
                )
                source_enum_tokens = set(
                    re.findall(r"\.([A-Za-z][A-Za-z0-9_]*)\.", source_text)
                )
                source_enum_tokens = {
                    token.upper() for token in source_enum_tokens
                }

                for statement in IFCFastTopology._iter_step_statements(source_data):
                    match = IFCFastTopology._REC_HEAD_RE.match(statement)
                    if match is None:
                        continue
                    entity_id = int(match.group(1))
                    source_statements[entity_id] = (
                        statement.decode("utf-8", errors="ignore").strip() + ";"
                    )
            except Exception as error:
                source_data = None
                source_entities = {}
                source_statements = {}
                source_enum_tokens = set()
                if not silent:
                    print(
                        f"{method_name} - Warning: Could not preserve source "
                        f"statements ({error}). Falling back to serialization."
                    )

        def quote_step_string(value):
            return "'" + str(value).replace("\\", "\\\\").replace("'", "''") + "'"

        enum_argument_positions = {
            "IFCRELSPACEBOUNDARY": {7, 8},
            "IFCRELSPACEBOUNDARY1STLEVEL": {7, 8},
            "IFCRELSPACEBOUNDARY2NDLEVEL": {7, 8},
        }

        def serialize_number(value):
            if isinstance(value, int) and not isinstance(value, bool):
                return str(value)
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("IFC numeric values must be finite")
            text = repr(value)
            if text == "-0.0":
                text = "0.0"
            return text

        def serialize_value(value, entity_type=None, argument_index=None):
            if isinstance(value, IFCLogicalUnknown):
                return ".U."
            if value is None:
                return "$"
            if value == "*":
                return "*"
            if isinstance(value, bool):
                return ".T." if value else ".F."
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return serialize_number(value)

            if isinstance(value, tuple):
                if len(value) == 2 and value[0] == "REF":
                    return f"#{int(value[1])}"
                if len(value) == 3 and value[0] == "CALL":
                    call_name = str(value[1]).strip().upper()
                    call_args = value[2] if isinstance(value[2], list) else [value[2]]
                    return call_name + "(" + ",".join(
                        serialize_value(item) for item in call_args
                    ) + ")"
                return "(" + ",".join(
                    serialize_value(item) for item in value
                ) + ")"

            if isinstance(value, list):
                return "(" + ",".join(
                    serialize_value(item) for item in value
                ) + ")"

            if isinstance(value, str):
                token = value.strip()
                enum_positions = enum_argument_positions.get(
                    str(entity_type or "").upper(),
                    set(),
                )
                if argument_index in enum_positions:
                    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
                        raise ValueError(
                            f"Invalid IFC enumeration value {value!r}"
                        )
                    return f".{token.upper()}."

                if (
                    token.upper() in source_enum_tokens
                    and token == token.upper()
                    and re.fullmatch(r"[A-Z][A-Z0-9_]*", token)
                ):
                    return f".{token}."

                return quote_step_string(value)

            raise TypeError(
                f"Unsupported IFC STEP value type: {type(value).__name__}"
            )

        def serialize_entity(entity):
            entity_type = str(entity.type).strip().upper()
            arguments = ",".join(
                serialize_value(
                    value,
                    entity_type=entity_type,
                    argument_index=index,
                )
                for index, value in enumerate(entity.args)
            )
            return f"#{entity.id}={entity_type}({arguments});"

        header = model.header or source_header
        schema = (model.schema or source_schema or "IFC4").strip().upper()

        if isinstance(header, str) and header.strip():
            header = header.strip()
            header_upper = header.upper()
            if not header_upper.startswith("HEADER;"):
                header = "HEADER;\n" + header
            if not header.rstrip().upper().endswith("ENDSEC;"):
                header = header.rstrip() + "\nENDSEC;"
        else:
            timestamp = datetime.datetime.now(datetime.timezone.utc).replace(
                microsecond=0
            ).isoformat().replace("+00:00", "Z")
            output_name = os.path.basename(path)
            header = "\n".join([
                "HEADER;",
                "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');",
                (
                    "FILE_NAME("
                    + quote_step_string(output_name)
                    + ","
                    + quote_step_string(timestamp)
                    + ",(''),(''),'TopologicPy','TopologicPy','');"
                ),
                f"FILE_SCHEMA(('{schema}'));",
                "ENDSEC;",
            ])

        statements = []
        serialized_count = 0
        preserved_count = 0

        try:
            for entity_id in sorted(entities):
                entity = entities[entity_id]
                source_entity = source_entities.get(entity_id)
                source_statement = source_statements.get(entity_id)

                if (
                    source_statement is not None
                    and isinstance(source_entity, IFCFastEntity)
                    and source_entity.type == entity.type
                    and source_entity.args == entity.args
                ):
                    statements.append(source_statement)
                    preserved_count += 1
                else:
                    statements.append(serialize_entity(entity))
                    serialized_count += 1
        except Exception as error:
            if not silent:
                print(
                    f"{method_name} - Error: Could not serialize IFC entities "
                    f"({error}). Returning None."
                )
            return None

        step_text = "\n".join([
            "ISO-10303-21;",
            header,
            "DATA;",
            *statements,
            "ENDSEC;",
            "END-ISO-10303-21;",
            "",
        ])

        temporary_path = path + f".tmp-{uuid.uuid4().hex}"
        try:
            with open(temporary_path, "w", encoding="utf-8", newline="\n") as output_file:
                output_file.write(step_text)

            if validate:
                reparsed_entities = IFCFastTopology.Parse(
                    temporary_path,
                    silent=True,
                )
                if set(reparsed_entities) != set(entities):
                    raise ValueError(
                        "Reparsed STEP ids do not match the in-memory model"
                    )

                for entity_id, entity in entities.items():
                    reparsed = reparsed_entities.get(entity_id)
                    if reparsed is None:
                        raise ValueError(
                            f"Reparsed file is missing entity #{entity_id}"
                        )
                    if reparsed.type != entity.type or reparsed.args != entity.args:
                        raise ValueError(
                            f"Reparsed entity #{entity_id} does not match the "
                            "in-memory entity"
                        )

            os.replace(temporary_path, path)

        except Exception as error:
            try:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
            except Exception:
                pass
            if not silent:
                print(
                    f"{method_name} - Error: Could not export IFC ({error}). "
                    "Returning None."
                )
            return None

        if updateModel:
            model.sourcePath = path
            model.header = header
            model.schema = schema
            model.dirty = False

        if not silent:
            print(
                f"{method_name} - Information: Exported {len(entities)} entities "
                f"to {path}. Preserved {preserved_count} source statements and "
                f"serialized {serialized_count} statements."
            )

        return path

    @staticmethod
    def TopologiesByFile(
        file,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        clean: bool = False,
        ontology: bool = True,
        epsilon: float = 0.01,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        silent: bool = False,
        scale: Optional[float] = None,
        topologyType: str = None,
        circleSides: int = 24,
    ) -> list[Any]:
        """Imports an IFCModel or other IFC source through IFC.Topologies.

        Geometry defaults to metres. ``scale`` is a deprecated raw-coordinate
        override; ``topologyType`` and ``circleSides`` are passed through.
        Existing positional argument order is preserved.
        """
        model = IFC.Model(file, silent=silent)
        if model is None:
            return None
        return IFC.Topologies(
            model,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            clean=clean,
            scale=scale,
            circleSides=circleSides,
            topologyType=topologyType,
            ontology=ontology,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def TopologiesByPath(
        path: str,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        circleSides: int = 24,
        clean: bool = False,
        ontology: bool = True,
        epsilon: float = 0.0001,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        silent: bool = False,
        scale: Optional[float] = None,
        topologyType: str = None,
    ) -> list[Any]:
        """Parses an IFC path once and delegates to IFC.Topologies.

        Geometry defaults to metres. ``scale`` is a deprecated raw-coordinate
        override; ``topologyType`` and ``circleSides`` are passed through.
        Existing positional argument order is preserved.
        """
        model = IFC.ModelByPath(path, silent=silent)
        if model is None:
            return None
        return IFC.Topologies(
            model,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            circleSides=circleSides,
            clean=clean,
            scale=scale,
            topologyType=topologyType,
            ontology=ontology,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def FileByPath(path: str, silent: bool = False):
        """Returns the parsed IFC STEP entity dictionary found at the input path."""
        if not path or not isinstance(path, str) or not os.path.exists(path):
            if not silent:
                print("IFC.FileByPath - Error: Could not open the IFC file. Returning None.")
            return None
        return IFCFastTopology.Parse(path, silent=silent)

    @staticmethod
    def Model(file, sourcePath: str = None, silent: bool = False):
        """
        Returns an in-memory IFCModel from the input IFC source.

        This convenience method accepts an existing IFCModel, a parsed entity
        dictionary, a path, STEP text, or a serialisable IFC file-like object.
        Existing IFCModel inputs are returned unchanged.

        Parameters
        ----------
        file : IFCModel, dict, str, or file-like object
            The input IFC source.
        sourcePath : str , optional
            Source path associated with a raw entity dictionary or STEP text.
            Default is None.
        silent : bool , optional
            If True, suppresses errors and warnings. Default is False.

        Returns
        -------
        IFCModel
            The resulting in-memory model, or None if the input cannot be read.
        """
        if isinstance(file, IFCModel):
            return file

        if isinstance(file, dict):
            return IFC.ModelByEntities(
                file,
                sourcePath=sourcePath,
                silent=silent,
            )

        if isinstance(file, str):
            if os.path.exists(file):
                return IFC.ModelByPath(file, silent=silent)
            if "ISO-10303-21" in file:
                entities = IFCFastTopology.ParseText(file, silent=silent)
                header, schema = IFC._step_header_and_schema(file)
                return IFC.ModelByEntities(
                    entities,
                    sourcePath=sourcePath,
                    schema=schema,
                    header=header,
                    silent=silent,
                )

        text = IFCFastTopology._file_to_step_text(file)
        if text:
            entities = IFCFastTopology.ParseText(text, silent=silent)
            header, schema = IFC._step_header_and_schema(text)
            return IFC.ModelByEntities(
                entities,
                sourcePath=sourcePath,
                schema=schema,
                header=header,
                silent=silent,
            )

        if not silent:
            print("IFC.Model - Error: Could not read or parse the input IFC source. Returning None.")
        return None

    @staticmethod
    def ModelByEntities(
        entities,
        sourcePath: str = None,
        schema: str = None,
        header: str = None,
        silent: bool = False,
    ):
        """
        Wraps a parsed IFC entity dictionary in an IFCModel.

        The entity dictionary is retained by reference and is not copied.

        Parameters
        ----------
        entities : dict
            Parsed IFC entities keyed by STEP id.
        sourcePath : str , optional
            Original IFC source path. Default is None.
        schema : str , optional
            IFC schema identifier. Default is None.
        header : str , optional
            Preserved STEP HEADER section. Default is None.
        silent : bool , optional
            If True, suppresses errors and warnings. Default is False.

        Returns
        -------
        IFCModel
            The wrapped in-memory IFC model, or None if entities is invalid.
        """
        if isinstance(entities, IFCModel):
            return entities

        if not isinstance(entities, dict):
            if not silent:
                print(
                    "IFC.ModelByEntities - Error: entities must be a dictionary. "
                    "Returning None."
                )
            return None

        for key, entity in entities.items():
            if not isinstance(key, int) or not isinstance(entity, IFCFastEntity):
                if not silent:
                    print(
                        "IFC.ModelByEntities - Error: entities must be keyed by "
                        "integer STEP ids and contain IFCFastEntity values. "
                        "Returning None."
                    )
                return None

        try:
            return IFCModel(
                entities=entities,
                sourcePath=sourcePath,
                schema=schema,
                header=header,
            )
        except Exception as error:
            if not silent:
                print(
                    "IFC.ModelByEntities - Error: Could not create the IFCModel: "
                    f"{error}. Returning None."
                )
            return None

    @staticmethod
    def ModelByPath(path: str, silent: bool = False):
        """
        Parses an IFC STEP file once and returns an in-memory IFCModel.

        Parameters
        ----------
        path : str
            Path to the IFC STEP file.
        silent : bool , optional
            If True, suppresses errors and warnings. Default is False.

        Returns
        -------
        IFCModel
            The parsed in-memory IFC model, or None if parsing fails.
        """
        if not isinstance(path, str) or not path.strip() or not os.path.isfile(path):
            if not silent:
                print("IFC.ModelByPath - Error: Invalid IFC path. Returning None.")
            return None

        path = os.path.abspath(path)
        try:
            with open(path, "rb") as file:
                data = file.read()
        except Exception as error:
            if not silent:
                print(
                    "IFC.ModelByPath - Error: Could not read the IFC file: "
                    f"{error}. Returning None."
                )
            return None

        entities = IFCFastTopology.ParseBytes(data, silent=silent)
        if not isinstance(entities, dict) or not entities:
            if not silent:
                print("IFC.ModelByPath - Error: Could not parse IFC entities. Returning None.")
            return None

        text = data.decode("utf-8", errors="ignore")
        header, schema = IFC._step_header_and_schema(text)
        return IFC.ModelByEntities(
            entities,
            sourcePath=path,
            schema=schema,
            header=header,
            silent=silent,
        )

    @staticmethod
    def _model_from_input(file, sourcePath: str = None, silent: bool = False):
        """Returns an IFCModel while preserving existing model instances."""
        return IFC.Model(file, sourcePath=sourcePath, silent=silent)

    @staticmethod
    def _model_index(model, name: str):
        """Returns a lazily built IFCModel entity or relationship index."""
        if not isinstance(model, IFCModel):
            return None
        key = str(name or "").strip().lower()
        if key in model.indexes:
            return model.indexes[key]

        entities = model.entities
        if key == "by_type":
            result = {}
            for entity in entities.values():
                result.setdefault(entity.type, []).append(entity)
            for values in result.values():
                values.sort(key=lambda item: item.id)
        elif key == "by_global_id":
            result = {}
            for entity in entities.values():
                global_id = IFCFastTopology._root_attr(entity, 0)
                if global_id not in (None, "", "*"):
                    result[str(global_id)] = entity
        elif key == "relationships":
            result = sorted(
                (
                    entity
                    for entity in entities.values()
                    if str(entity.type or "").upper().startswith("IFCREL")
                ),
                key=lambda item: item.id,
            )
        elif key == "relationships_by_type":
            result = {}
            for relationship in IFC._model_index(model, "relationships"):
                result.setdefault(relationship.type, []).append(relationship)
        elif key == "products":
            result = IFCFastTopology.ProductsByEntities(entities)
        else:
            result = None

        model.indexes[key] = result
        return result

    @staticmethod
    def _model_metadata_cache(model, dictionaryMode: str = "basic") -> dict:
        """Returns a shared metadata cache for an IFCModel."""
        if not isinstance(model, IFCModel):
            return {}
        mode = str(dictionaryMode or "none").strip().lower()
        if mode not in {"all", "full"}:
            return {}
        if mode not in model.metadataCache:
            model.metadataCache[mode] = IFCFastTopology._entity_metadata_cache(
                model.entities,
                dictionaryMode=mode,
            )
        return model.metadataCache[mode]

    @staticmethod
    def _model_geometry_scale(model, scale=None):
        """Caches declared units separately from mesh and topology caches."""
        if scale is not None:
            return IFCFastTopology._validated_scale(scale)
        key = ("length_unit_scale",)
        if key not in model.metadataCache:
            model.metadataCache[key] = IFCFastTopology._length_unit_scale(model.entities)
        return model.metadataCache[key]

    @staticmethod
    def _import_geometry_scale(model, scale, silent=False):
        """Validates import units before geometry creation, following IFC errors."""
        try:
            return IFC._model_geometry_scale(model, scale)
        except (ValueError, TypeError, OverflowError) as error:
            if not silent:
                print(f"IFC - Error: {error}. Returning None.")
            return None

    @staticmethod
    def _model_mesh_data(
        model,
        entity,
        circleSides: int = 24,
        scale: Optional[float] = None,
    ):
        """Returns cached mesh data for one IFC product entity."""
        if not isinstance(model, IFCModel) or entity is None:
            return None
        scale = IFC._model_geometry_scale(model, scale)
        key = (int(entity.id), int(circleSides or 24), scale)
        if key not in model.meshCache:
            model.meshCache[key] = IFCFastTopology.MeshDataByProduct(
                entity,
                model.entities,
                circleSides=circleSides,
                scale=scale,
                placementCache=model.placementCache,
            )
        return model.meshCache[key]

    @staticmethod
    def _model_topology(
        model,
        entity,
        circleSides: int = 24,
        scale: Optional[float] = None,
        topologyType: str = None,
        clean: bool = False,
        epsilon: float = 0.01,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        copyTopology: bool = True,
        silent: bool = False,
    ):
        """Returns a cached geometry-only Topologic topology for one IFC entity."""
        if not isinstance(model, IFCModel) or entity is None:
            return None
        try:
            from topologicpy.Topology import Topology
        except Exception:
            return None

        scale = IFC._model_geometry_scale(model, scale)
        key = (
            int(entity.id),
            int(circleSides or 24),
            float(scale),
            str(topologyType or ""),
            bool(clean),
            float(epsilon),
            float(angTolerance),
            float(tolerance),
        )
        topology = model.topologyCache.get(key)
        if topology is None and key not in model.topologyCache:
            try:
                mesh = IFC._model_mesh_data(
                    model,
                    entity,
                    circleSides=circleSides,
                    scale=scale,
                )
                if not mesh or not mesh.get("vertices"):
                    model.topologyCache[key] = None
                    return None
                IFCFastTopology._validate_import_mesh(mesh)
                try:
                    topology = Topology.ByGeometry(
                        vertices=mesh.get("vertices") or [],
                        edges=mesh.get("edges") or [],
                        faces=mesh.get("faces") or [],
                        topologyType=topologyType,
                        tolerance=tolerance,
                        silent=True,
                    )
                except TypeError:
                    topology = Topology.ByGeometry(
                        vertices=mesh.get("vertices") or [],
                        edges=mesh.get("edges") or [],
                        faces=mesh.get("faces") or [],
                        tolerance=tolerance,
                        silent=True,
                    )
                if topology is not None and not Topology.IsInstance(topology, "Topology"):
                    raise ValueError("Native construction returned an invalid topology")
                if topology is not None and clean:
                    cleaned = IFCFastTopology._clean_topology(
                        topology, epsilon, angTolerance, tolerance, silent)
                    if Topology.IsInstance(cleaned, "Topology"):
                        topology = cleaned
            except Exception as error:
                if not silent:
                    print(f"IFC._model_topology - Warning: #{entity.id} ({entity.type}): "
                          f"{type(error).__name__}: {error}")
                return None
            model.topologyCache[key] = topology

        if topology is None or not copyTopology:
            return topology
        try:
            copied = Topology.Copy(topology)
            return copied if Topology.IsInstance(copied, "Topology") else topology
        except Exception:
            return topology

    @staticmethod
    def _mark_model_modified(model, geometry: bool = False):
        """Marks an IFCModel as modified and invalidates affected caches."""
        if isinstance(model, IFCModel):
            model.touch(geometry=geometry)
        return model

    @staticmethod
    def Entities(file, silent: bool = False):
        """
        Returns the parsed IFC STEP entity dictionary from the input IFC source.

        This method accepts:
        - an IFCModel,
        - a previously parsed IFC entity dictionary,
        - a path to an IFC file,
        - a STEP text string,
        - or an ifcopenshell file-like object that can be serialised to STEP text.

        Parameters
        ----------
        file : IFCModel, dict, str, or ifcopenshell.file-like object
            The input IFC source.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        dict
            A dictionary of parsed IFC entities keyed by STEP id. For IFCModel
            inputs, the model's underlying entity dictionary is returned directly.
            Returns None if parsing fails.
        """

        entities = IFC._entities_from_input(file, silent=silent)

        if entities is None:
            if not silent:
                print("IFC.Entities - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        if not isinstance(entities, dict):
            if not silent:
                print("IFC.Entities - Error: Parsed IFC entities are not stored in a valid dictionary. Returning None.")
            return None

        return entities
    
    @staticmethod
    def EntitiesByPath(path: str, silent: bool = False):
        """
        Returns the parsed IFC STEP entity dictionary from the IFC file at the input path.

        Parameters
        ----------
        path : str
            The input IFC file path.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        dict
            A dictionary of parsed IFC entities keyed by STEP id. Each value is an
            IFCFastEntity object. Returns None if parsing fails.
        """

        return IFC.Entities(path, silent=silent)


    @staticmethod
    def Object(file,
               globalId: str = None,
               ifcId: int = None,
               ifcKey: str = None,
               silent: bool = False):
        """
        Returns a dynamic IFCEntity wrapper for one IFC entity.

        Parameters
        ----------
        file : dict, str, or ifcopenshell.file-like object
            The input IFC source.
        globalId : str , optional
            The GlobalId of the IFC entity to retrieve.
        ifcId : int , optional
            The STEP id of the IFC entity to retrieve.
        ifcKey : str , optional
            The STEP key of the IFC entity to retrieve, e.g. "#123".
        silent : bool , optional
            If True, suppresses error and warning messages. Default is False.

        Returns
        -------
        IFCEntity
            A dynamic IFC entity wrapper. Returns None if the entity is not found.
        """

        model = IFC._model_from_input(file, silent=silent)
        entities = model.entities if isinstance(model, IFCModel) else None

        if entities is None or not isinstance(entities, dict):
            if not silent:
                print("IFC.Object - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        target = None

        if ifcId is not None:
            try:
                target = entities.get(int(ifcId))
            except Exception:
                target = None

        if target is None and ifcKey is not None:
            try:
                key = str(ifcKey).strip()
                if key.startswith("#"):
                    key = key[1:]
                target = entities.get(int(key))
            except Exception:
                target = None

        if target is None and isinstance(globalId, str) and len(globalId.strip()) > 0:
            target = IFC._model_index(model, "by_global_id").get(globalId.strip())

        if target is None:
            if not silent:
                print("IFC.Object - Error: Could not find the requested IFC entity. Returning None.")
            return None

        props = IFC.Properties(model, includeEmpty=True, silent=silent)
        prop_record = {}

        if isinstance(props, dict):
            records = props.get("entities", {})
            gid = IFCFastTopology._root_attr(target, 0)
            possible_keys = [
                gid,
                str(target.id),
                f"#{target.id}",
            ]

            for key in possible_keys:
                if key in records:
                    prop_record = records[key]
                    break

        return IFCEntity(target, entities=entities, properties=prop_record)

    @staticmethod
    def Objects(file,
                includeTypes: list = None,
                excludeTypes: list = None,
                includeEmpty: bool = True,
                silent: bool = False):
        """
        Returns dynamic IFCEntity wrappers for IFC entities in a file.

        Parameters
        ----------
        file : dict, str, or ifcopenshell.file-like object
            The input IFC source.
        includeTypes : list , optional
            IFC entity types to include. Default is None.
        excludeTypes : list , optional
            IFC entity types to exclude. Default is None.
        includeEmpty : bool , optional
            If True, include entities with no extracted property payload.
            Default is True.
        silent : bool , optional
            If True, suppresses error and warning messages. Default is False.

        Returns
        -------
        list
            A list of IFCEntity objects.
        """

        def _normalise_type(value):
            if value is None:
                return None
            value = str(value).strip().upper()
            return value if value else None

        def _normalise_type_set(values):
            if not values:
                return set()
            return set([_normalise_type(v) for v in values if _normalise_type(v)])

        model = IFC._model_from_input(file, silent=silent)
        entities = model.entities if isinstance(model, IFCModel) else None

        if entities is None or not isinstance(entities, dict):
            if not silent:
                print("IFC.Objects - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        include_set = _normalise_type_set(includeTypes)
        exclude_set = _normalise_type_set(excludeTypes)

        props = IFC.Properties(
            file,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            includeEmpty=includeEmpty,
            silent=silent,
        )

        records = {}
        if isinstance(props, dict):
            records = props.get("entities", {})

        objects = []

        for entity in sorted(entities.values(), key=lambda e: e.id):
            etype = _normalise_type(entity.type)

            if include_set and etype not in include_set:
                continue

            if exclude_set and etype in exclude_set:
                continue

            if not include_set:
                try:
                    if not IFCFastTopology._is_product_like(entity):
                        continue
                except Exception:
                    if etype is None or etype.startswith("IFCREL"):
                        continue

            gid = IFCFastTopology._root_attr(entity, 0)
            possible_keys = [
                gid,
                str(entity.id),
                f"#{entity.id}",
            ]

            record = {}
            for key in possible_keys:
                if key in records:
                    record = records[key]
                    break

            if not includeEmpty and not record:
                continue

            objects.append(IFCEntity(entity, entities=entities, properties=record))

        return objects

    @staticmethod
    def ObjectsByType(file,
                      ifcType: str,
                      includeEmpty: bool = True,
                      silent: bool = False):
        """
        Returns dynamic IFCEntity wrappers for entities of one IFC type.

        Example
        -------
        walls = IFC.ObjectsByType(file, "IfcWall")
        print(walls[0].FireRating)
        """

        if not isinstance(ifcType, str) or len(ifcType.strip()) < 1:
            if not silent:
                print("IFC.ObjectsByType - Error: The ifcType parameter is not a valid string. Returning None.")
            return None

        t = ifcType.strip().upper()
        if not t.startswith("IFC"):
            t = "IFC" + t.upper()

        return IFC.Objects(
            file,
            includeTypes=[t],
            includeEmpty=includeEmpty,
            silent=silent,
        )


    @staticmethod
    def AnalyticalFaces(
        model,
        circleSides: int = 24,
        scale: Optional[float] = None,
        angTolerance: float = 5.0,
        tolerance: float = 0.0001,
        silent: bool = False,
    ) -> list:
        """
        Returns analytical faces for IFC walls, slabs, and roofs.

        Exterior constructions are represented by their outer major face.
        Interior constructions are represented by a medial face halfway between
        their two major parallel faces.

        Classification first uses physical IfcRelSpaceBoundary relationships.
        If these are absent, common ``IsExternal`` property values and limited
        IFC type/name fallbacks are used. Ambiguous elements are skipped.

        Parameters
        ----------
        model : IFCModel
            The input in-memory IFC model.
        circleSides : int , optional
            Number of sides used to approximate circular IFC geometry. Default
            is 24.
        scale : float , optional
            Deprecated raw-coordinate multiplier. None converts IFC length units
            to metres; an explicit finite, positive value overrides conversion.
        angTolerance : float , optional
            Maximum angular deviation, in degrees, when pairing the two major
            parallel faces. Default is 5.0.
        tolerance : float , optional
            The desired geometric tolerance. Default is 0.0001.
        silent : bool , optional
            If True, errors, warnings, and summary information are suppressed.
            Default is False.

        Returns
        -------
        list
            A list of Face objects, or None if no analytical
            faces can be generated.

        Notes
        -----
        This proof of concept assumes each construction is predominantly a thin
        extrusion with two dominant approximately parallel faces.
        """
        import math

        from topologicpy.Face import Face
        from topologicpy.Topology import Topology
        from topologicpy.Vertex import Vertex

        method_name = "IFC.AnalyticalFaces"
        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print(f"{method_name} - Error: Invalid IFCModel. Returning None.")
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None

        construction_types = {
            "IFCWALL",
            "IFCWALLSTANDARDCASE",
            "IFCWALLELEMENTEDCASE",
            "IFCSLAB",
            "IFCSLABSTANDARDCASE",
            "IFCSLABELEMENTEDCASE",
            "IFCROOF",
        }
        boundary_types = {
            "IFCRELSPACEBOUNDARY",
            "IFCRELSPACEBOUNDARY1STLEVEL",
            "IFCRELSPACEBOUNDARY2NDLEVEL",
        }
        entities = model.entities
        metadata = IFC._model_metadata_cache(model, "full")

        def first_entity(value):
            refs = IFCFastTopology._refs_in_value(value)
            return IFCFastTopology._entity_from_ref(refs[0], entities) if refs else None

        def coordinates(vertex):
            if not Topology.IsInstance(vertex, "Vertex"):
                return None
            values = Vertex.Coordinates(vertex, mantissa=12)
            try:
                return [float(values[0]), float(values[1]), float(values[2])]
            except Exception:
                return None

        def dot(a, b):
            return sum(a[i] * b[i] for i in range(3))

        def normalise(vector):
            try:
                length = math.sqrt(sum(float(vector[i]) ** 2 for i in range(3)))
                if length <= tolerance:
                    return None
                return [float(vector[i]) / length for i in range(3)]
            except Exception:
                return None

        def as_bool(value):
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            if isinstance(value, str):
                value = value.strip().lower()
                if value in {"true", "yes", "1"}:
                    return True
                if value in {"false", "no", "0"}:
                    return False
            return None

        def entity_name(entity):
            values = []
            for index in (2, 4):
                try:
                    value = entity.args[index]
                except Exception:
                    value = None
                if isinstance(value, str) and value.strip():
                    values.append(value.strip())
            return " ".join(values)

        def predefined_type(entity):
            value = IFCFastTopology._ifc_predefined_type(entity)
            if isinstance(value, str) and value.strip():
                return value.strip().upper()
            if entity.type.startswith("IFCSLAB") and len(entity.args) > 8:
                value = entity.args[8]
                if isinstance(value, str):
                    return value.strip().upper()
            return ""

        # Physical space-boundary evidence by construction element.
        boundaries = {}
        spaces = {}
        for relation in entities.values():
            if relation.type not in boundary_types or len(relation.args) <= 8:
                continue
            space = first_entity(relation.args[4])
            element = first_entity(relation.args[5])
            if space is None or element is None or element.type not in construction_types:
                continue
            if str(relation.args[7] or "").upper() == "VIRTUAL":
                continue
            boundaries.setdefault(element.id, []).append(
                {
                    "space_id": space.id,
                    "status": str(relation.args[8] or "").upper(),
                }
            )
            spaces[space.id] = space

        def classify(entity):
            statuses = {
                record["status"]
                for record in boundaries.get(entity.id, [])
                if record["status"] in {"INTERNAL", "EXTERNAL"}
            }
            if statuses == {"INTERNAL"}:
                return "INTERIOR", "IfcRelSpaceBoundary"
            if statuses == {"EXTERNAL"}:
                return "EXTERIOR", "IfcRelSpaceBoundary"
            if len(statuses) > 1:
                return "MIXED", "IfcRelSpaceBoundary"

            name = entity_name(entity).upper()
            ptype = predefined_type(entity)
            if entity.type == "IFCROOF" or ptype in {"ROOF", "BASESLAB"}:
                return "EXTERIOR", "IFC type"
            if any(token in name for token in ("ROOF", "SLAB ON GRADE", "GROUND SLAB", "EXTERIOR SLAB")):
                return "EXTERIOR", "IFC name"

            for key, value in (metadata.get(entity.id, {}) or {}).items():
                if str(key).lower().endswith("_isexternal"):
                    value = as_bool(value)
                    if value is not None:
                        return ("EXTERIOR" if value else "INTERIOR"), "Pset IsExternal"

            if any(token in name for token in ("INTERIOR", "PARTITION", "FURRING")):
                return "INTERIOR", "IFC name"
            if any(token in name for token in ("EXTERIOR", "FOUNDATION")):
                return "EXTERIOR", "IFC name"
            return "UNKNOWN", "insufficient evidence"

        def face_record(face):
            area = Face.Area(face, mantissa=12)
            centroid = coordinates(Topology.Centroid(face, silent=True))
            normal = normalise(Face.Normal(face, outputType="xyz", mantissa=12))
            if not isinstance(area, (int, float)) or area <= tolerance * tolerance:
                return None
            if centroid is None or normal is None:
                return None
            return {
                "face": face,
                "area": float(area),
                "centroid": centroid,
                "normal": normal,
            }

        cos_tolerance = math.cos(math.radians(float(angTolerance)))

        def major_pair(topology):
            faces = Topology.Faces(topology, silent=True) or []
            records = [face_record(face) for face in faces]
            records = [record for record in records if record is not None]
            best = None
            best_score = None

            for i, a in enumerate(records[:-1]):
                for b in records[i + 1:]:
                    if abs(dot(a["normal"], b["normal"])) < cos_tolerance:
                        continue
                    normal = a["normal"]
                    offset_a = dot(normal, a["centroid"])
                    offset_b = dot(normal, b["centroid"])
                    separation = abs(offset_b - offset_a)
                    if separation <= tolerance:
                        continue
                    area_ratio = min(a["area"], b["area"]) / max(a["area"], b["area"])
                    score = (
                        min(a["area"], b["area"]) * (0.5 + 0.5 * area_ratio),
                        area_ratio,
                        -separation,
                    )
                    if best_score is None or score > best_score:
                        best_score = score
                        best = {
                            "a": a,
                            "b": b,
                            "normal": normal,
                            "offset_a": offset_a,
                            "offset_b": offset_b,
                            "thickness": separation,
                            "area_ratio": area_ratio,
                        }
            return best

        candidates = []
        model_points = []
        skipped = {
            "mixed": 0,
            "unknown": 0,
            "no_geometry": 0,
            "no_pair": 0,
            "failed": 0,
        }

        products = sorted(
            (
                entity for entity in entities.values()
                if entity.type in construction_types
                and IFCFastTopology._is_product_like(entity)
            ),
            key=lambda entity: entity.id,
        )

        for entity in products:
            classification, classification_source = classify(entity)
            if classification == "MIXED":
                skipped["mixed"] += 1
                continue
            if classification == "UNKNOWN":
                skipped["unknown"] += 1
                continue

            topology = IFC._model_topology(
                model,
                entity,
                circleSides=circleSides,
                scale=scale,
                topologyType=None,
                clean=True,
                epsilon=max(tolerance * 10.0, 0.001),
                angTolerance=0.1,
                tolerance=tolerance,
                copyTopology=True,
                silent=True,
            )
            if not Topology.IsInstance(topology, "Topology"):
                skipped["no_geometry"] += 1
                continue

            pair = major_pair(topology)
            if pair is None:
                skipped["no_pair"] += 1
                continue

            for vertex in Topology.Vertices(topology, silent=True) or []:
                point = coordinates(vertex)
                if point is not None:
                    model_points.append(point)

            candidates.append(
                {
                    "entity": entity,
                    "classification": classification,
                    "classification_source": classification_source,
                    "pair": pair,
                }
            )

        if not candidates:
            if not silent:
                print(f"{method_name} - Error: No construction faces could be prepared. Returning None.")
            return None

        model_centre = [
            0.5 * (
                min(point[i] for point in model_points)
                + max(point[i] for point in model_points)
            )
            for i in range(3)
        ] if model_points else [0.0, 0.0, 0.0]

        space_points = {}

        def space_point(space_id):
            if space_id in space_points:
                return space_points[space_id]
            entity = spaces.get(space_id)
            topology = IFC._model_topology(
                model,
                entity,
                circleSides=circleSides,
                scale=scale,
                topologyType="Cell",
                clean=False,
                tolerance=tolerance,
                copyTopology=False,
                silent=True,
            ) if entity is not None else None
            point = coordinates(Topology.Centroid(topology, silent=True)) \
                if Topology.IsInstance(topology, "Topology") else None
            space_points[space_id] = point
            return point

        def outer_face(candidate):
            entity = candidate["entity"]
            pair = candidate["pair"]
            a, b = pair["a"], pair["b"]
            normal = pair["normal"]
            ids = sorted({record["space_id"] for record in boundaries.get(entity.id, [])})
            points = [space_point(space_id) for space_id in ids]
            points = [point for point in points if point is not None]

            if points:
                distance_a = sum(abs(dot(normal, point) - pair["offset_a"]) for point in points)
                distance_b = sum(abs(dot(normal, point) - pair["offset_b"]) for point in points)
                if abs(distance_a - distance_b) > tolerance:
                    return (a["face"], "farthest from related IfcSpace") \
                        if distance_a > distance_b else (b["face"], "farthest from related IfcSpace")

            name = entity_name(entity).upper()
            ptype = predefined_type(entity)
            if entity.type == "IFCROOF" or ptype == "ROOF" or "ROOF" in name:
                selected = max((a, b), key=lambda record: record["centroid"][2])
                return selected["face"], "upper major face"
            if ptype == "BASESLAB" or "SLAB ON GRADE" in name or "GROUND SLAB" in name:
                selected = min((a, b), key=lambda record: record["centroid"][2])
                return selected["face"], "lower major face"

            distance_a = sum((a["centroid"][i] - model_centre[i]) ** 2 for i in range(3))
            distance_b = sum((b["centroid"][i] - model_centre[i]) ** 2 for i in range(3))
            return (a["face"], "farthest from model centre") \
                if distance_a >= distance_b else (b["face"], "farthest from model centre")

        def medial_face(pair):
            a, b = pair["a"], pair["b"]
            reference, opposite = (a, b) if a["area"] >= b["area"] else (b, a)
            normal = reference["normal"]
            reference_offset = dot(normal, reference["centroid"])
            opposite_offset = dot(normal, opposite["centroid"])
            distance = 0.5 * (reference_offset + opposite_offset) - reference_offset
            return Topology.Translate(
                Topology.Copy(reference["face"]),
                x=normal[0] * distance,
                y=normal[1] * distance,
                z=normal[2] * distance,
                transferDictionaries=False,
                silent=True,
            )

        result = []
        counts = {"INTERIOR": 0, "EXTERIOR": 0}

        for candidate in candidates:
            entity = candidate["entity"]
            pair = candidate["pair"]
            classification = candidate["classification"]

            if classification == "INTERIOR":
                face = medial_face(pair)
                role = "medial_surface"
                selection = "mid-plane of major face pair"
            else:
                source_face, selection = outer_face(candidate)
                face = Topology.Copy(source_face)
                role = "outer_surface"

            if not Topology.IsInstance(face, "Face"):
                skipped["failed"] += 1
                continue

            related_space_ids = sorted(
                {record["space_id"] for record in boundaries.get(entity.id, [])}
            )
            face = Topology.SetDictionary(
                face,
                {
                    "IFC_id": entity.id,
                    "IFC_key": f"#{entity.id}",
                    "IFC_type": IFCFastTopology._ifc_display_class(entity.type),
                    "IFC_type_upper": entity.type,
                    "IFC_global_id": IFCFastTopology._root_attr(entity, 0),
                    "IFC_name": IFCFastTopology._root_attr(entity, 2),
                    "IFC_predefined_type": predefined_type(entity),
                    "analytical_role": role,
                    "construction_classification": classification,
                    "classification_source": candidate["classification_source"],
                    "selection_method": selection,
                    "estimated_thickness": round(pair["thickness"], 8),
                    "major_face_area_similarity": round(pair["area_ratio"], 8),
                    "related_space_ids": related_space_ids,
                    "IFC_model_id": model.modelId,
                    "IFC_model_revision": model.revision,
                    "generated_by": method_name,
                },
                silent=True,
            )
            if Topology.IsInstance(face, "Face"):
                result.append(face)
                counts[classification] += 1
            else:
                skipped["failed"] += 1

        if not result:
            if not silent:
                print(f"{method_name} - Error: No analytical faces were generated. Returning None.")
            return None

        if not silent:
            print(
                f"{method_name} - Information: Generated {len(result)} faces: "
                f"{counts['EXTERIOR']} exterior outer surfaces and "
                f"{counts['INTERIOR']} interior medial surfaces."
            )
            print(
                f"{method_name} - Information: Skipped {skipped['no_geometry']} without geometry, "
                f"{skipped['no_pair']} without a major-face pair, {skipped['mixed']} mixed, "
                f"{skipped['unknown']} unclassified, and {skipped['failed']} failed generations."
            )

        return result


    @staticmethod
    def ThermalCellComplex(
        model,
        separatorTypes: list = None,
        margin: float = 0.5,
        circleSides: int = 24,
        scale: Optional[float] = None,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """
        Creates a proof-of-concept thermal CellComplex from an IFCModel.

        Construction elements are reduced to oversized zero-thickness analytical
        planes. The planes sequentially slice one enclosing cell. IfcSpace
        geometry is used only to provide interior seed vertices that select and
        label the resulting construction-derived cells.

        This proof of concept is intended for predominantly planar walls, slabs,
        roofs, curtain walls, and virtual elements. Each construction element is
        represented by a plane through its centroid, parallel to its largest face.
        The plane is enlarged sufficiently to cross the complete model enclosure.

        Parameters
        ----------
        model : IFCModel
            The input in-memory IFC model.
        separatorTypes : list , optional
            IFC types used as construction separators. Default is ["IfcWall",
            "IfcSlab", "IfcRoof", "IfcCurtainWall", "IfcVirtualElement"].
        margin : float , optional
            Padding added to the enclosing cell in output coordinate units
            (metres with automatic conversion). Default is 0.5.
        circleSides : int , optional
            Number of sides used for circular IFC geometry. Default is 24.
        scale : float , optional
            Deprecated raw-coordinate multiplier. None converts IFC length units
            to metres; an explicit finite, positive value overrides conversion.
        tolerance : float , optional
            The desired geometric tolerance. Default is 0.0001.
        silent : bool , optional
            If True, suppresses errors, warnings, and progress information.
            Default is False.

        Returns
        -------
        CellComplex
            The construction-derived thermal CellComplex, or None on failure.

        Notes
        -----
        This method deliberately extends each separator across the entire model.
        It can therefore over-partition non-convex or highly articulated buildings.
        Unwanted regions are discarded by selecting only cells containing an
        IfcSpace interior seed vertex.
        """
        import math

        from topologicpy.Cell import Cell
        from topologicpy.CellComplex import CellComplex
        from topologicpy.Face import Face
        from topologicpy.Topology import Topology
        from topologicpy.Vertex import Vertex

        method_name = "IFC.ThermalCellComplex"

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print(f"{method_name} - Error: Invalid IFCModel. Returning None.")
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None

        if not isinstance(margin, (int, float)) or margin < 0:
            if not silent:
                print(
                    f"{method_name} - Error: The margin parameter must be a "
                    "non-negative number. Returning None."
                )
            return None

        if separatorTypes is None:
            separatorTypes = [
                "IfcWall",
                "IfcSlab",
                "IfcRoof",
                "IfcCurtainWall",
                "IfcVirtualElement",
            ]
        elif not isinstance(separatorTypes, list):
            separatorTypes = [separatorTypes]

        # Shells are sufficient for extracting construction planes and avoid
        # unnecessarily reconstructing closed construction solids.
        separators = IFC.Topologies(
            model,
            includeTypes=separatorTypes,
            dictionaryMode="Basic",
            clean=False,
            circleSides=circleSides,
            scale=scale,
            topologyType="Shell",
            ontology=False,
            tolerance=tolerance,
            silent=True,
        ) or []

        # IfcSpace cells are used only as interior selectors. Their boundaries do
        # not participate in constructing the thermal CellComplex.
        spaces = IFC.Topologies(
            model,
            includeTypes=["IfcSpace"],
            dictionaryMode="Basic",
            clean=False,
            circleSides=circleSides,
            scale=scale,
            topologyType="Cell",
            ontology=False,
            tolerance=tolerance,
            silent=True,
        ) or []

        separators = [
            topology
            for topology in separators
            if Topology.IsInstance(topology, "Topology")
        ]
        spaces = [
            topology
            for topology in spaces
            if Topology.IsInstance(topology, "Cell")
        ]

        if not separators:
            if not silent:
                print(
                    f"{method_name} - Error: No construction separator geometry "
                    "was imported. Returning None."
                )
            return None
        if not spaces:
            if not silent:
                print(
                    f"{method_name} - Error: No valid IfcSpace cells were imported. "
                    "Returning None."
                )
            return None

        def _coordinates(vertex):
            values = Vertex.Coordinates(vertex, mantissa=12)
            if isinstance(values, list) and len(values) >= 3:
                return [float(values[0]), float(values[1]), float(values[2])]
            return None

        def _centroid(topology):
            vertex = Topology.Centroid(topology, silent=True)
            return vertex if Topology.IsInstance(vertex, "Vertex") else None

        def _normalise(vector):
            if not isinstance(vector, (list, tuple)) or len(vector) < 3:
                return None
            length = math.sqrt(sum(float(vector[i]) ** 2 for i in range(3)))
            if length <= tolerance:
                return None
            result = [float(vector[i]) / length for i in range(3)]

            # Opposite normals describe the same analytical plane. Canonicalise
            # their sign so coplanar elements can be deduplicated.
            for value in result:
                if abs(value) <= tolerance:
                    continue
                if value < 0:
                    result = [-component for component in result]
                break
            return result

        def _cells(topology):
            if Topology.IsInstance(topology, "Cell"):
                return [topology]
            result = Topology.Cells(topology, silent=True) or []
            return [cell for cell in result if Topology.IsInstance(cell, "Cell")]

        # Determine one enclosing axis-aligned cell from construction and space
        # geometry. This enclosure is intentionally larger than the building.
        model_vertices = []
        for topology in separators + spaces:
            model_vertices += Topology.Vertices(topology, silent=True) or []

        points = [_coordinates(vertex) for vertex in model_vertices]
        points = [point for point in points if point is not None]
        if not points:
            if not silent:
                print(
                    f"{method_name} - Error: Could not determine the model bounds. "
                    "Returning None."
                )
            return None

        x_min = min(point[0] for point in points) - margin
        x_max = max(point[0] for point in points) + margin
        y_min = min(point[1] for point in points) - margin
        y_max = max(point[1] for point in points) + margin
        z_min = min(point[2] for point in points) - margin
        z_max = max(point[2] for point in points) + margin

        width = x_max - x_min
        length = y_max - y_min
        height = z_max - z_min
        if min(width, length, height) <= tolerance:
            if not silent:
                print(
                    f"{method_name} - Error: The model bounds are degenerate. "
                    "Returning None."
                )
            return None

        enclosure_origin = Vertex.ByCoordinates(
            0.5 * (x_min + x_max),
            0.5 * (y_min + y_max),
            0.5 * (z_min + z_max),
        )
        enclosure = Cell.Prism(
            origin=enclosure_origin,
            width=width,
            length=length,
            height=height,
            placement="center",
            tolerance=tolerance,
        )
        if not Topology.IsInstance(enclosure, "Cell"):
            if not silent:
                print(
                    f"{method_name} - Error: Could not create the enclosing cell. "
                    "Returning None."
                )
            return None

        # Every cutter must cross the enclosure boundary. A square whose side is
        # four times the enclosure diagonal is safely larger in every orientation.
        diagonal = math.sqrt(width * width + length * length + height * height)
        cutter_size = max(4.0 * diagonal, 1.0)

        # Deduplication tolerances are intentionally looser than boolean tolerance:
        # normals are grouped by direction and offsets by model-space distance.
        normal_decimals = 6
        offset_tolerance = max(tolerance * 10.0, 1.0e-5)
        plane_keys = set()
        cutters = []

        for separator in separators:
            faces = Topology.Faces(separator, silent=True) or []
            faces = [face for face in faces if Topology.IsInstance(face, "Face")]
            if not faces and Topology.IsInstance(separator, "Face"):
                faces = [separator]
            if not faces:
                continue

            reference_face = max(
                faces,
                key=lambda face: Face.Area(face, mantissa=12) or 0.0,
            )
            normal = _normalise(
                Face.Normal(reference_face, outputType="xyz", mantissa=12)
            )
            origin = _centroid(separator)
            origin_coordinates = _coordinates(origin) if origin else None
            if normal is None or origin_coordinates is None:
                continue

            offset = sum(
                normal[index] * origin_coordinates[index]
                for index in range(3)
            )
            key = (
                round(normal[0], normal_decimals),
                round(normal[1], normal_decimals),
                round(normal[2], normal_decimals),
                int(round(offset / offset_tolerance)),
            )
            if key in plane_keys:
                continue
            plane_keys.add(key)

            cutter = Face.Rectangle(
                origin=origin,
                width=cutter_size,
                length=cutter_size,
                direction=normal,
                placement="center",
                tolerance=tolerance,
                silent=True,
            )
            if not Topology.IsInstance(cutter, "Face"):
                continue

            dictionary = Topology.Dictionary(separator, silent=True)
            if dictionary is not None:
                cutter = Topology.SetDictionary(cutter, dictionary, silent=True)
            cutters.append(cutter)

        if not cutters:
            if not silent:
                print(
                    f"{method_name} - Error: No analytical separator planes were "
                    "created. Returning None."
                )
            return None

        # Slice sequentially. A finite construction face can silently fail to split
        # a cell; sequential application lets us accept only cutters that actually
        # increase the number of regions.
        partition = enclosure
        successful_cutters = 0

        for cutter in cutters:
            before_count = len(_cells(partition))
            candidate = Topology.Slice(
                topologyA=partition,
                topologyB=cutter,
                tranDict=False,
                tolerance=tolerance,
                silent=True,
            )
            if not Topology.IsInstance(candidate, "Topology"):
                continue

            after_count = len(_cells(candidate))
            if after_count <= before_count:
                continue

            partition = candidate
            successful_cutters += 1

        partition_cells = _cells(partition)
        if len(partition_cells) < 2:
            if not silent:
                print(
                    f"{method_name} - Error: None of the {len(cutters)} analytical "
                    "separator planes divided the enclosure. Returning None."
                )
            return None

        # Select only regions occupied by IfcSpace seeds. More than one IfcSpace may
        # map to the same region when a required separator is absent; report and keep
        # that region only once.
        selected = []
        selected_indices = set()
        unmatched_spaces = 0
        duplicate_space_regions = 0

        for space in spaces:
            seed = Topology.InternalVertex(
                space,
                tolerance=tolerance,
                silent=True,
            )
            if not Topology.IsInstance(seed, "Vertex"):
                unmatched_spaces += 1
                continue

            containing_index = None
            for index, cell in enumerate(partition_cells):
                try:
                    if Vertex.IsInternal(
                        seed,
                        cell,
                        tolerance=tolerance,
                        silent=True,
                    ):
                        containing_index = index
                        break
                except Exception:
                    continue

            if containing_index is None:
                unmatched_spaces += 1
                continue
            if containing_index in selected_indices:
                duplicate_space_regions += 1
                continue

            cell = partition_cells[containing_index]
            dictionary = Topology.Dictionary(space, silent=True)
            if dictionary is not None:
                cell = Topology.SetDictionary(cell, dictionary, silent=True)

            selected.append(cell)
            selected_indices.add(containing_index)

        if not selected:
            if not silent:
                print(
                    f"{method_name} - Error: No partition cells contained an "
                    "IfcSpace seed. Returning None."
                )
            return None

        # result = CellComplex.ByCells(
        #     selected,
        #     transferDictionaries=True,
        #     tolerance=tolerance,
        #     silent=True,
        # )
        # if not Topology.IsInstance(result, "CellComplex"):
        #     if not silent:
        #         print(
        #             f"{method_name} - Error: The selected thermal cells did not "
        #             "form one connected CellComplex. Returning None."
        #         )
        #     return None


        if not silent:
            print(
                f"{method_name} - Information: Created a CellComplex with "
                f"{len(selected)} cells from {len(partition_cells)} partition regions."
            )
            print(
                f"{method_name} - Information: {successful_cutters} of "
                f"{len(cutters)} unique analytical separator planes produced a split."
            )
            if unmatched_spaces:
                print(
                    f"{method_name} - Warning: {unmatched_spaces} IfcSpace geometries "
                    "did not match a partition cell."
                )
            if duplicate_space_regions:
                print(
                    f"{method_name} - Warning: {duplicate_space_regions} IfcSpace "
                    "geometries mapped to a region already selected by another space."
                )

        return selected


    @staticmethod
    def Topologies(
        model,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        clean: bool = False,
        epsilon: float = 0.01,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        circleSides: int = 24,
        topologyType: str = None,
        scale: Optional[float] = None,
        source: str = None,
        ontology: bool = True,
        silent: bool = False,
    ):
        """Imports product geometry in metres from an already parsed IFCModel.

        Omit the deprecated ``scale`` argument to use project length units.
        Explicit ``scale`` overrides conversion with a positive raw-coordinate
        multiplier. Invalid declared units or scale values return None.
        """
        from topologicpy.Topology import Topology

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print("IFC.Topologies - Error: Could not resolve an IFCModel. Returning None.")
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None

        products = IFCFastTopology.ProductsByEntities(
            model.entities,
            includeTypes,
            excludeTypes,
        )
        metadata_cache = IFC._model_metadata_cache(model, dictionaryMode)
        source = source if source is not None else model.sourcePath
        result = []

        for product in products:
            try:
                topology = IFC._model_topology(
                    model,
                    product,
                    circleSides=circleSides,
                    scale=scale,
                    topologyType=topologyType,
                    clean=clean,
                    epsilon=epsilon,
                    angTolerance=angTolerance,
                    tolerance=tolerance,
                    copyTopology=True,
                    silent=silent,
                )
                if topology is None or not Topology.IsInstance(topology, "Topology"):
                    if not silent:
                        print(f"IFC.Topologies - Warning: Skipping #{product.id} "
                              f"({product.type}): No valid topology constructed.")
                    continue
            except Exception as error:
                if not silent:
                    print(f"IFC.Topologies - Warning: Skipping #{product.id} "
                          f"({product.type}): {type(error).__name__}: {error}")
                continue

            try:
                dictionary = IFCFastTopology._entity_dictionary(
                    product,
                    dictionaryMode=dictionaryMode,
                    metadataCache=metadata_cache,
                    ontology=ontology,
                    source=source,
                    generatedBy="IFC.Topologies",
                )
                if dictionary is not None:
                    annotated = Topology.SetDictionary(topology, dictionary, silent=True)
                    if Topology.IsInstance(annotated, "Topology"):
                        topology = annotated
                    else:
                        raise ValueError("Dictionary assignment returned an invalid topology")
            except Exception as error:
                if not silent:
                    print(f"IFC.Topologies - Warning: #{product.id} ({product.type}): "
                          f"Dictionary assignment failed: {type(error).__name__}: {error}")

            if ontology:
                try:
                    annotated = IFCFastTopology._annotate_topology_with_ontology(
                        topology,
                        entity=product,
                        source=source,
                        generatedBy="IFC.Topologies",
                        silent=True,
                    )
                    if Topology.IsInstance(annotated, "Topology"):
                        topology = annotated
                    else:
                        raise ValueError("Ontology annotation returned an invalid topology")
                except Exception as error:
                    if not silent:
                        print(f"IFC.Topologies - Warning: #{product.id} ({product.type}): "
                              f"Ontology annotation failed: {type(error).__name__}: {error}")
            try:
                if Topology.IsInstance(topology, "Topology"):
                    result.append(topology)
                elif not silent:
                    print(f"IFC.Topologies - Warning: Skipping #{product.id} "
                          f"({product.type}): Invalid final topology.")
            except Exception as error:
                if not silent:
                    print(f"IFC.Topologies - Warning: Skipping #{product.id} "
                          f"({product.type}): {type(error).__name__}: {error}")
        return result

    @staticmethod
    def TopologiesByEntities(
        entities,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        clean: bool = False,
        epsilon: float = 0.01,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        circleSides: int = 24,
        topologyType: str = None,
        scale: Optional[float] = None,
        source: str = None,
        ontology: bool = True,
        silent: bool = False,
    ):
        """Compatibility wrapper for IFC.Topologies using an entity dictionary."""
        model = IFC.ModelByEntities(
            entities,
            sourcePath=source,
            silent=silent,
        )
        if model is None:
            return None
        return IFC.Topologies(
            model,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            clean=clean,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            circleSides=circleSides,
            topologyType=topologyType,
            scale=scale,
            source=source,
            ontology=ontology,
            silent=silent,
        )
    
    @staticmethod
    def Triples(file,
                includeRels: list = None,
                excludeRels: list = None,
                subjectKey: str = "global_id",
                objectKey: str = "global_id",
                includeMetadata: bool = True,
                silent: bool = False):
        """
        Returns IFC relationship triples from the input IFC file.

        Each IfcRel* entity is converted into one or more explicit triples in
        the form:

        {
            "subject": ...,
            "predicate": ...,
            "object": ...
        }

        If includeMetadata is True, each triple also includes IFC ids, STEP keys,
        entity types, entity names, and relationship metadata.

        Parameters
        ----------
        file : dict, str, or ifcopenshell.file-like object
            The input IFC source.
        includeRels : list , optional
            A list of IFC relationship types to include. If None, all supported
            relationship types are included. Default is None.
        excludeRels : list , optional
            A list of IFC relationship types to exclude. Default is None.
        subjectKey : str , optional
            Identifier to use for the subject. Options are "global_id", "id",
            or "key". Default is "global_id".
        objectKey : str , optional
            Identifier to use for the object. Options are "global_id", "id",
            or "key". Default is "global_id".
        includeMetadata : bool , optional
            If set to True, additional metadata is included in each triple.
            Default is True.
        silent : bool , optional
            If set to True, error and warning messages are suppressed.
            Default is False.

        Returns
        -------
        list
            A list of dictionaries representing IFC relationship triples.
        """

        model = IFC._model_from_input(file, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print("IFC.Triples - Error: Could not resolve an IFCModel. Returning None.")
            return None
        cache_key = (
            tuple(sorted(str(value).upper() for value in (includeRels or []))),
            tuple(sorted(str(value).upper() for value in (excludeRels or []))),
            str(subjectKey or "global_id").lower(),
            str(objectKey or "global_id").lower(),
            bool(includeMetadata),
        )
        if cache_key in model.tripleCache:
            return model.tripleCache[cache_key]
        file = model

        def _normalise_type(value):
            if value is None:
                return None
            value = str(value).strip()
            if not value:
                return None
            return value.upper()

        def _normalise_type_set(values):
            if not values:
                return set()
            return set([_normalise_type(v) for v in values if _normalise_type(v)])

        def _display_type(ifc_type):
            return IFCFastTopology._ifc_display_class(ifc_type)

        def _entity_id(entity, key="global_id"):
            if entity is None:
                return None

            key = (key or "global_id").strip().lower()

            if key in ["id", "ifc_id", "step_id"]:
                return entity.id

            if key in ["key", "ifc_key", "step_key"]:
                return f"#{entity.id}"

            # Default: use GlobalId where possible, otherwise STEP key.
            gid = IFCFastTopology._root_attr(entity, 0)
            if gid not in [None, "", "*"]:
                return gid

            return f"#{entity.id}"

        def _entity_name(entity):
            try:
                return IFCFastTopology._root_attr(entity, 2)
            except Exception:
                return None

        def _refs(value):
            try:
                return IFCFastTopology._refs_in_value(value)
            except Exception:
                return []

        def _entity_from_ref(ref):
            try:
                return IFCFastTopology._entity_from_ref(ref, entities)
            except Exception:
                return None

        def _make_triple(subject_entity, predicate, object_entity, rel_entity, predicate_meta=None):
            if subject_entity is None or object_entity is None:
                return None

            triple = {
                "subject": _entity_id(subject_entity, subjectKey),
                "predicate": predicate,
                "object": _entity_id(object_entity, objectKey),
            }

            if includeMetadata:
                triple.update({
                    "subject_id": subject_entity.id,
                    "subject_key": f"#{subject_entity.id}",
                    "subject_type": _display_type(subject_entity.type),
                    "subject_name": _entity_name(subject_entity),

                    "object_id": object_entity.id,
                    "object_key": f"#{object_entity.id}",
                    "object_type": _display_type(object_entity.type),
                    "object_name": _entity_name(object_entity),

                    "relationship_id": rel_entity.id,
                    "relationship_key": f"#{rel_entity.id}",
                    "relationship_type": _display_type(rel_entity.type),
                    "relationship_global_id": IFCFastTopology._root_attr(rel_entity, 0),
                    "relationship_name": IFCFastTopology._root_attr(rel_entity, 2),
                })
                if isinstance(predicate_meta, dict):
                    for k, v in predicate_meta.items():
                        if v is not None:
                            triple[k] = v

            return triple

        # --------------------------------------------------------------
        # Parse once
        # --------------------------------------------------------------

        entities = model.entities

        if entities is None or not isinstance(entities, dict):
            if not silent:
                print("IFC.Triples - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        include_rel_set = _normalise_type_set(includeRels)
        exclude_rel_set = _normalise_type_set(excludeRels)

        # --------------------------------------------------------------
        # Relationship mapping
        #
        # Each entry maps:
        # relationship type -> (subject argument index, object argument index)
        #
        # Lists are automatically expanded, so one IfcRel can produce many
        # triples.
        # --------------------------------------------------------------

        relationship_map = {
            "IFCRELAGGREGATES": (4, 5),                         # RelatingObject -> RelatedObjects
            "IFCRELNESTS": (4, 5),                              # RelatingObject -> RelatedObjects
            "IFCRELCONTAINEDINSPATIALSTRUCTURE": (5, 4),        # RelatingStructure -> RelatedElements
            "IFCRELASSIGNSTOGROUP": (5, 4),                     # RelatingGroup -> RelatedObjects

            "IFCRELDEFINESBYPROPERTIES": (4, 5),                # RelatedObjects -> RelatingPropertyDefinition
            "IFCRELDEFINESBYTYPE": (4, 5),                      # RelatedObjects -> RelatingType

            "IFCRELASSOCIATESMATERIAL": (4, 5),                 # RelatedObjects -> RelatingMaterial
            "IFCRELASSOCIATESCLASSIFICATION": (4, 5),           # RelatedObjects -> RelatingClassification
            "IFCRELASSOCIATESDOCUMENT": (4, 5),                 # RelatedObjects -> RelatingDocument
            "IFCRELASSOCIATESAPPROVAL": (4, 5),                 # RelatedObjects -> RelatingApproval
            "IFCRELASSOCIATESCONSTRAINT": (4, 5),               # RelatedObjects -> RelatingConstraint

            "IFCRELVOIDSELEMENT": (4, 5),                       # RelatingBuildingElement -> RelatedOpeningElement
            "IFCRELFILLSELEMENT": (5, 4),                       # RelatedBuildingElement -> RelatingOpeningElement

            "IFCRELSPACEBOUNDARY": (4, 5),                      # RelatingSpace -> RelatedBuildingElement
            "IFCRELSPACEBOUNDARY1STLEVEL": (4, 5),
            "IFCRELSPACEBOUNDARY2NDLEVEL": (4, 5),

            "IFCRELCONNECTSELEMENTS": (4, 5),                   # RelatingElement -> RelatedElement
            # "IFCRELCONNECTSPATH ELEMENTS" removed: typo; correct key added below.
            "IFCRELCONNECTSPORTTOELEMENT": (4, 5),              # RelatingPort -> RelatedElement
            "IFCRELCONNECTSPORTS": (4, 5),                      # RelatingPort -> RelatedPort
            "IFCRELCONNECTSSTRUCTURALMEMBER": (4, 5),           # RelatingStructuralMember -> RelatedStructuralConnection
        }

        # Typo-safe duplicate for correct IFC spelling.
        relationship_map["IFCRELCONNECTSPATHELEMENTS"] = (4, 5)

        triples = []

        for rel in entities.values():
            rel_type = _normalise_type(rel.type)

            if rel_type is None or not rel_type.startswith("IFCREL"):
                continue

            if include_rel_set and rel_type not in include_rel_set:
                continue

            if exclude_rel_set and rel_type in exclude_rel_set:
                continue

            predicate_meta = IFCFastTopology._relationship_predicate_by_ifc_class(rel_type, defaultValue=_display_type(rel_type))
            predicate = predicate_meta.get("ontology_predicate", _display_type(rel_type))

            # ----------------------------------------------------------
            # Preferred path: known IFC relationship signatures.
            # ----------------------------------------------------------

            if rel_type in relationship_map:
                subject_index, object_index = relationship_map[rel_type]

                if subject_index >= len(rel.args) or object_index >= len(rel.args):
                    continue

                subject_refs = _refs(rel.args[subject_index])
                object_refs = _refs(rel.args[object_index])

                for subject_ref in subject_refs:
                    subject_entity = _entity_from_ref(subject_ref)

                    for object_ref in object_refs:
                        object_entity = _entity_from_ref(object_ref)
                        triple = _make_triple(subject_entity, predicate, object_entity, rel, predicate_meta)

                        if triple is not None:
                            triples.append(triple)

                continue

            # ----------------------------------------------------------
            # Fallback path:
            # For unsupported IfcRel* entities, inspect arguments after
            # the Root attributes and connect the first referenced entity
            # to all subsequent referenced entities.
            # ----------------------------------------------------------

            rel_refs = []
            for arg in rel.args[4:]:
                rel_refs.extend(_refs(arg))

            if len(rel_refs) < 2:
                continue

            subject_entity = _entity_from_ref(rel_refs[0])

            for object_ref in rel_refs[1:]:
                object_entity = _entity_from_ref(object_ref)
                triple = _make_triple(subject_entity, predicate, object_entity, rel, predicate_meta)

                if triple is not None:
                    triples.append(triple)


        model.tripleCache[cache_key] = triples
        return triples

    @staticmethod
    def _safe_resource_token(value: Any, prefix: str = "inst") -> Optional[str]:
        """
        Returns a compact resource token for IFC-derived identifiers.

        GlobalIds, STEP ids, and STEP keys are normalised into instance QNames.
        Existing QNames and absolute URIs are preserved.
        """
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        if text.startswith("<") and text.endswith(">"):
            return text
        if text.startswith("http://") or text.startswith("https://"):
            return "<" + text + ">"
        if ":" in text and not text.startswith("#"):
            return text
        safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", text).strip("_")
        if safe == "":
            safe = "item"
        if safe[0].isdigit():
            safe = "id_" + safe
        return f"{prefix}:{safe}"

    @staticmethod
    def RDFTriples(file,
                   includeRels: list = None,
                   excludeRels: list = None,
                   subjectKey: str = "global_id",
                   objectKey: str = "global_id",
                   includeInverse: bool = False,
                   namespacePrefix: str = "inst",
                   silent: bool = False) -> Optional[List[Tuple[str, str, str]]]:
        """
        Returns RDF-style triples from IFC relationships.

        Unlike IFC.Triples(), which returns metadata-rich relationship records,
        this method returns compact triples suitable for KnowledgeGraph.ByTriples
        and Reasoner.RDFGraphByTriples.
        """
        records = IFC.Triples(
            file,
            includeRels=includeRels,
            excludeRels=excludeRels,
            subjectKey=subjectKey,
            objectKey=objectKey,
            includeMetadata=True,
            silent=silent,
        )
        if records is None:
            return None

        triples = []
        for record in records:
            if not isinstance(record, dict):
                continue
            s = IFC._safe_resource_token(record.get("subject"), prefix=namespacePrefix)
            p = record.get("predicate") or record.get("ontology_predicate")
            o = IFC._safe_resource_token(record.get("object"), prefix=namespacePrefix)
            if s is None or p is None or o is None:
                continue
            triples.append((s, str(p), o))
            if includeInverse:
                inv = record.get("inverse_predicate")
                if inv not in [None, ""]:
                    triples.append((o, str(inv), s))
        return triples

    @staticmethod
    def KnowledgeGraphByFile(file,
                             includeRels: list = None,
                             excludeRels: list = None,
                             subjectKey: str = "global_id",
                             objectKey: str = "global_id",
                             includeInverse: bool = False,
                             namespacePrefix: str = "inst",
                             useRDFLib: bool = True,
                             silent: bool = False):
        """
        Returns a KnowledgeGraph built from IFC relationship RDF triples.
        """
        try:
            from topologicpy.KnowledgeGraph import KnowledgeGraph
        except Exception:
            try:
                from KnowledgeGraph import KnowledgeGraph
            except Exception:
                if not silent:
                    print("IFC.KnowledgeGraphByFile - Error: KnowledgeGraph.py is unavailable. Returning None.")
                return None
        triples = IFC.RDFTriples(
            file,
            includeRels=includeRels,
            excludeRels=excludeRels,
            subjectKey=subjectKey,
            objectKey=objectKey,
            includeInverse=includeInverse,
            namespacePrefix=namespacePrefix,
            silent=silent,
        )
        if triples is None:
            return None
        return KnowledgeGraph.ByTriples(triples, useRDFLib=useRDFLib, silent=silent)

    @staticmethod
    def Properties(file,
                   includeTypes: list = None,
                   excludeTypes: list = None,
                   keyMode: str = "global_id",
                   includeEmpty: bool = False,
                   silent: bool = False):
        """
        Extracts semantic properties, quantities, classifications, and materials
        from an IFC file.

        Parameters
        ----------
        file : dict, str, or ifcopenshell.file-like object
            The input IFC source.
        includeTypes : list , optional
            IFC entity types to include. If None, all product-like entities are
            included. Default is None.
        excludeTypes : list , optional
            IFC entity types to exclude. Default is None.
        keyMode : str , optional
            Entity key mode. Options are "global_id", "id", or "key".
            Default is "global_id".
        includeEmpty : bool , optional
            If True, entities with no extracted semantic payload are included.
            Default is False.
        silent : bool , optional
            If True, suppresses error and warning messages. Default is False.

        Returns
        -------
        dict
            A dictionary with two main keys:

            {
                "entities": {
                    "<entity_key>": {
                        "ifc_id": int,
                        "ifc_key": "#123",
                        "ifc_type": "IfcWall",
                        "global_id": "...",
                        "name": "...",
                        "properties": {...},
                        "type_properties": {...},
                        "quantities": {...},
                        "classifications": [...],
                        "materials": [...],
                        "type": {...}
                    }
                },
                "summary": {...}
            }
        """

        model = IFC._model_from_input(file, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print("IFC.Properties - Error: Could not resolve an IFCModel. Returning None.")
            return None
        cache_key = (
            tuple(sorted(str(value).upper() for value in (includeTypes or []))),
            tuple(sorted(str(value).upper() for value in (excludeTypes or []))),
            str(keyMode or "global_id").lower(),
            bool(includeEmpty),
        )
        if cache_key in model.propertyCache:
            return model.propertyCache[cache_key]
        file = model

        def _normalise_type(value):
            if value is None:
                return None
            value = str(value).strip().upper()
            return value if value else None

        def _normalise_type_set(values):
            if not values:
                return set()
            return set([_normalise_type(v) for v in values if _normalise_type(v)])

        def _display_type(ifc_type):
            return IFCFastTopology._ifc_display_class(ifc_type)

        def _root_attr(entity, index):
            try:
                return IFCFastTopology._root_attr(entity, index)
            except Exception:
                return None

        def _refs(value):
            try:
                return IFCFastTopology._refs_in_value(value)
            except Exception:
                return []

        def _entity_from_ref(ref):
            try:
                return IFCFastTopology._entity_from_ref(ref, entities)
            except Exception:
                return None

        def _entity_key(entity):
            if entity is None:
                return None

            mode = (keyMode or "global_id").strip().lower()

            if mode in ["id", "ifc_id", "step_id"]:
                return str(entity.id)

            if mode in ["key", "ifc_key", "step_key"]:
                return f"#{entity.id}"

            gid = _root_attr(entity, 0)
            if gid not in [None, "", "*"]:
                return str(gid)

            return f"#{entity.id}"

        def _entity_name(entity):
            value = _root_attr(entity, 2)
            return value if value not in [None, "", "*"] else None

        def _unwrap(value):
            """
            Converts STEP parser values into practical Python scalar/list forms.
            Handles IFC measure wrapper calls such as IFCLABEL('A') or
            IFCAREAMEASURE(12.3).
            """
            if value in [None, "*", "$"]:
                return None

            if isinstance(value, tuple):
                if len(value) == 3 and value[0] == "CALL":
                    args = value[2] or []
                    if len(args) == 1:
                        return _unwrap(args[0])
                    return [_unwrap(v) for v in args]
                if len(value) == 2 and value[0] == "REF":
                    ref_entity = _entity_from_ref(value)
                    if ref_entity is None:
                        return f"#{value[1]}"
                    return _entity_key(ref_entity)

            if isinstance(value, list):
                return [_unwrap(v) for v in value]

            return value

        def _property_name(entity):
            if entity is None or len(entity.args) < 1:
                return None
            name = entity.args[0]
            return str(name) if name not in [None, "", "*", "$"] else None

        def _property_value(prop):
            """
            Extracts values from common IfcProperty* entities.
            """
            if prop is None:
                return None

            ptype = _normalise_type(prop.type)

            # IfcPropertySingleValue(Name, Description, NominalValue, Unit)
            if ptype == "IFCPROPERTYSINGLEVALUE":
                return _unwrap(prop.args[2]) if len(prop.args) > 2 else None

            # IfcPropertyEnumeratedValue(Name, Description, EnumerationValues, EnumerationReference)
            if ptype == "IFCPROPERTYENUMERATEDVALUE":
                return _unwrap(prop.args[2]) if len(prop.args) > 2 else None

            # IfcPropertyListValue(Name, Description, ListValues, Unit)
            if ptype == "IFCPROPERTYLISTVALUE":
                return _unwrap(prop.args[2]) if len(prop.args) > 2 else None

            # IfcPropertyBoundedValue(Name, Description, UpperBoundValue, LowerBoundValue, SetPointValue, Unit)
            if ptype == "IFCPROPERTYBOUNDEDVALUE":
                return {
                    "upper": _unwrap(prop.args[2]) if len(prop.args) > 2 else None,
                    "lower": _unwrap(prop.args[3]) if len(prop.args) > 3 else None,
                    "set_point": _unwrap(prop.args[4]) if len(prop.args) > 4 else None,
                }

            # IfcPropertyTableValue(Name, Description, DefiningValues, DefinedValues, ...)
            if ptype == "IFCPROPERTYTABLEVALUE":
                return {
                    "defining": _unwrap(prop.args[2]) if len(prop.args) > 2 else None,
                    "defined": _unwrap(prop.args[3]) if len(prop.args) > 3 else None,
                }

            # IfcComplexProperty(Name, Description, UsageName, HasProperties)
            if ptype == "IFCCOMPLEXPROPERTY":
                nested = {}
                if len(prop.args) > 3:
                    for ref in _refs(prop.args[3]):
                        child = _entity_from_ref(ref)
                        child_name = _property_name(child)
                        if child_name:
                            nested[child_name] = _property_value(child)
                return nested

            return _unwrap(prop.args)

        def _quantity_name(entity):
            if entity is None or len(entity.args) < 1:
                return None
            name = entity.args[0]
            return str(name) if name not in [None, "", "*", "$"] else None

        def _quantity_value(quantity):
            """
            Extracts the numerical value from common IfcPhysicalSimpleQuantity
            subtypes. IFC simple quantities normally store the value at args[3].
            """
            if quantity is None:
                return None

            qtype = _normalise_type(quantity.type)

            if qtype in [
                "IFCQUANTITYLENGTH",
                "IFCQUANTITYAREA",
                "IFCQUANTITYVOLUME",
                "IFCQUANTITYCOUNT",
                "IFCQUANTITYWEIGHT",
                "IFCQUANTITYTIME",
            ]:
                return _unwrap(quantity.args[3]) if len(quantity.args) > 3 else None

            # IfcQuantityNumber is present in some IFC versions / exports.
            if qtype == "IFCQUANTITYNUMBER":
                return _unwrap(quantity.args[3]) if len(quantity.args) > 3 else None

            return _unwrap(quantity.args)

        def _merge_named_value(target, group_name, name, value):
            if group_name not in target:
                target[group_name] = {}
            target[group_name][name] = value

        def _classification_info(classification_entity):
            if classification_entity is None:
                return None

            ctype = _normalise_type(classification_entity.type)

            data = {
                "ifc_id": classification_entity.id,
                "ifc_key": f"#{classification_entity.id}",
                "ifc_type": _display_type(classification_entity.type),
            }

            # IfcClassificationReference(Location, Identification/ItemReference, Name, ReferencedSource, ...)
            if ctype == "IFCCLASSIFICATIONREFERENCE":
                data.update({
                    "location": _unwrap(classification_entity.args[0]) if len(classification_entity.args) > 0 else None,
                    "identification": _unwrap(classification_entity.args[1]) if len(classification_entity.args) > 1 else None,
                    "name": _unwrap(classification_entity.args[2]) if len(classification_entity.args) > 2 else None,
                })
                if len(classification_entity.args) > 3:
                    source = _entity_from_ref(classification_entity.args[3])
                    if source is not None:
                        data["source"] = _classification_info(source)
                return data

            # IfcClassification(Source, Edition, EditionDate, Name, ...)
            if ctype == "IFCCLASSIFICATION":
                data.update({
                    "source": _unwrap(classification_entity.args[0]) if len(classification_entity.args) > 0 else None,
                    "edition": _unwrap(classification_entity.args[1]) if len(classification_entity.args) > 1 else None,
                    "name": _unwrap(classification_entity.args[3]) if len(classification_entity.args) > 3 else None,
                })
                return data

            data["value"] = _unwrap(classification_entity.args)
            return data

        def _material_info(material_entity):
            if material_entity is None:
                return None

            mtype = _normalise_type(material_entity.type)

            data = {
                "ifc_id": material_entity.id,
                "ifc_key": f"#{material_entity.id}",
                "ifc_type": _display_type(material_entity.type),
            }

            if mtype == "IFCMATERIAL":
                data.update({
                    "name": _unwrap(material_entity.args[0]) if len(material_entity.args) > 0 else None,
                    "description": _unwrap(material_entity.args[1]) if len(material_entity.args) > 1 else None,
                    "category": _unwrap(material_entity.args[2]) if len(material_entity.args) > 2 else None,
                })
                return data

            if mtype == "IFCMATERIALLAYER":
                mat = _entity_from_ref(material_entity.args[0]) if len(material_entity.args) > 0 else None
                data.update({
                    "material": _material_info(mat),
                    "thickness": _unwrap(material_entity.args[1]) if len(material_entity.args) > 1 else None,
                    "is_ventilated": _unwrap(material_entity.args[2]) if len(material_entity.args) > 2 else None,
                    "name": _unwrap(material_entity.args[3]) if len(material_entity.args) > 3 else None,
                })
                return data

            if mtype == "IFCMATERIALLAYERSET":
                layers = []
                if len(material_entity.args) > 0:
                    for ref in _refs(material_entity.args[0]):
                        layer = _entity_from_ref(ref)
                        if layer is not None:
                            layers.append(_material_info(layer))
                data.update({
                    "layers": layers,
                    "name": _unwrap(material_entity.args[1]) if len(material_entity.args) > 1 else None,
                    "description": _unwrap(material_entity.args[2]) if len(material_entity.args) > 2 else None,
                })
                return data

            if mtype == "IFCMATERIALLAYERSETUSAGE":
                layer_set = _entity_from_ref(material_entity.args[0]) if len(material_entity.args) > 0 else None
                data.update({
                    "layer_set": _material_info(layer_set),
                    "layer_set_direction": _unwrap(material_entity.args[1]) if len(material_entity.args) > 1 else None,
                    "direction_sense": _unwrap(material_entity.args[2]) if len(material_entity.args) > 2 else None,
                    "offset_from_reference_line": _unwrap(material_entity.args[3]) if len(material_entity.args) > 3 else None,
                })
                return data

            if mtype == "IFCMATERIALLIST":
                mats = []
                if len(material_entity.args) > 0:
                    for ref in _refs(material_entity.args[0]):
                        mat = _entity_from_ref(ref)
                        if mat is not None:
                            mats.append(_material_info(mat))
                data["materials"] = mats
                return data

            data["value"] = _unwrap(material_entity.args)
            return data

        def _is_product_like(entity):
            try:
                return IFCFastTopology._is_product_like(entity)
            except Exception:
                if entity is None:
                    return False
                t = _normalise_type(entity.type)
                return t is not None and t.startswith("IFC") and not t.startswith("IFCREL")

        def _empty_record(entity):
            return {
                "ifc_id": entity.id,
                "ifc_key": f"#{entity.id}",
                "ifc_type": _display_type(entity.type),
                "global_id": _root_attr(entity, 0),
                "name": _entity_name(entity),
                "properties": {},
                "type_properties": {},
                "quantities": {},
                "type_quantities": {},
                "classifications": [],
                "materials": [],
                "type": None,
            }

        # --------------------------------------------------------------
        # Parse IFC once.
        # --------------------------------------------------------------

        entities = model.entities

        if entities is None or not isinstance(entities, dict):
            if not silent:
                print("IFC.Properties - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        include_type_set = _normalise_type_set(includeTypes)
        exclude_type_set = _normalise_type_set(excludeTypes)

        records = {}

        def _ensure_entity_record(entity):
            if entity is None:
                return None

            etype = _normalise_type(entity.type)

            if include_type_set and etype not in include_type_set:
                return None
            if exclude_type_set and etype in exclude_type_set:
                return None

            key = _entity_key(entity)
            if key is None:
                return None

            if key not in records:
                records[key] = _empty_record(entity)

            return records[key]

        # Initialise records for product-like entities.
        for entity in entities.values():
            if _is_product_like(entity):
                _ensure_entity_record(entity)

        # --------------------------------------------------------------
        # Extract IfcPropertySet and IfcElementQuantity content.
        # --------------------------------------------------------------

        property_sets = {}
        quantity_sets = {}

        for entity in entities.values():
            etype = _normalise_type(entity.type)

            # IfcPropertySet(GlobalId, OwnerHistory, Name, Description, HasProperties)
            if etype == "IFCPROPERTYSET":
                pset_name = _root_attr(entity, 2) or f"IfcPropertySet_{entity.id}"
                values = {}

                if len(entity.args) > 4:
                    for prop_ref in _refs(entity.args[4]):
                        prop = _entity_from_ref(prop_ref)
                        pname = _property_name(prop)

                        if pname:
                            values[pname] = _property_value(prop)

                property_sets[entity.id] = {
                    "name": pset_name,
                    "values": values,
                    "ifc_id": entity.id,
                    "ifc_key": f"#{entity.id}",
                }

            # IfcElementQuantity(GlobalId, OwnerHistory, Name, Description, MethodOfMeasurement, Quantities)
            elif etype == "IFCELEMENTQUANTITY":
                qset_name = _root_attr(entity, 2) or f"IfcElementQuantity_{entity.id}"
                values = {}

                if len(entity.args) > 5:
                    for q_ref in _refs(entity.args[5]):
                        q = _entity_from_ref(q_ref)
                        qname = _quantity_name(q)

                        if qname:
                            values[qname] = _quantity_value(q)

                quantity_sets[entity.id] = {
                    "name": qset_name,
                    "values": values,
                    "ifc_id": entity.id,
                    "ifc_key": f"#{entity.id}",
                }

        # --------------------------------------------------------------
        # IfcRelDefinesByProperties:
        #   args[4] = RelatedObjects
        #   args[5] = RelatingPropertyDefinition
        # --------------------------------------------------------------

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELDEFINESBYPROPERTIES":
                continue
            if len(rel.args) <= 5:
                continue

            related_refs = _refs(rel.args[4])
            definition_refs = _refs(rel.args[5])

            for definition_ref in definition_refs:
                definition = _entity_from_ref(definition_ref)
                if definition is None:
                    continue

                pset = property_sets.get(definition.id)
                qset = quantity_sets.get(definition.id)

                for related_ref in related_refs:
                    related = _entity_from_ref(related_ref)
                    record = _ensure_entity_record(related)

                    if record is None:
                        continue

                    if pset is not None:
                        record["properties"][pset["name"]] = dict(pset["values"])

                    if qset is not None:
                        record["quantities"][qset["name"]] = dict(qset["values"])

        # --------------------------------------------------------------
        # IfcRelDefinesByType:
        #   args[4] = RelatedObjects
        #   args[5] = RelatingType
        #
        # Also collect psets/qsets attached to type objects directly through
        # HasPropertySets, usually args[5] on IfcTypeObject derivatives.
        # --------------------------------------------------------------

        type_payload = {}

        def _type_payload(type_entity):
            if type_entity is None:
                return None

            key = _entity_key(type_entity)
            if key in type_payload:
                return type_payload[key]

            payload = {
                "ifc_id": type_entity.id,
                "ifc_key": f"#{type_entity.id}",
                "ifc_type": _display_type(type_entity.type),
                "global_id": _root_attr(type_entity, 0),
                "name": _entity_name(type_entity),
                "properties": {},
                "quantities": {},
            }

            # IFC TypeObject: HasPropertySets is commonly at args[5].
            possible_slots = [5, 6]
            for slot in possible_slots:
                if len(type_entity.args) <= slot:
                    continue
                for ref in _refs(type_entity.args[slot]):
                    definition = _entity_from_ref(ref)
                    if definition is None:
                        continue

                    pset = property_sets.get(definition.id)
                    qset = quantity_sets.get(definition.id)

                    if pset is not None:
                        payload["properties"][pset["name"]] = dict(pset["values"])

                    if qset is not None:
                        payload["quantities"][qset["name"]] = dict(qset["values"])

            type_payload[key] = payload
            return payload

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELDEFINESBYTYPE":
                continue
            if len(rel.args) <= 5:
                continue

            related_refs = _refs(rel.args[4])
            type_refs = _refs(rel.args[5])

            for type_ref in type_refs:
                type_entity = _entity_from_ref(type_ref)
                payload = _type_payload(type_entity)

                if payload is None:
                    continue

                for related_ref in related_refs:
                    related = _entity_from_ref(related_ref)
                    record = _ensure_entity_record(related)

                    if record is None:
                        continue

                    record["type"] = {
                        "ifc_id": payload["ifc_id"],
                        "ifc_key": payload["ifc_key"],
                        "ifc_type": payload["ifc_type"],
                        "global_id": payload["global_id"],
                        "name": payload["name"],
                    }

                    for pset_name, pset_values in payload["properties"].items():
                        record["type_properties"][pset_name] = dict(pset_values)

                    for qset_name, qset_values in payload["quantities"].items():
                        record["type_quantities"][qset_name] = dict(qset_values)

        # --------------------------------------------------------------
        # IfcRelAssociatesClassification:
        #   args[4] = RelatedObjects
        #   args[5] = RelatingClassification
        # --------------------------------------------------------------

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELASSOCIATESCLASSIFICATION":
                continue
            if len(rel.args) <= 5:
                continue

            classification_refs = _refs(rel.args[5])

            for classification_ref in classification_refs:
                classification = _entity_from_ref(classification_ref)
                info = _classification_info(classification)

                if info is None:
                    continue

                for related_ref in _refs(rel.args[4]):
                    related = _entity_from_ref(related_ref)
                    record = _ensure_entity_record(related)

                    if record is not None:
                        record["classifications"].append(info)

        # --------------------------------------------------------------
        # IfcRelAssociatesMaterial:
        #   args[4] = RelatedObjects
        #   args[5] = RelatingMaterial
        # --------------------------------------------------------------

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELASSOCIATESMATERIAL":
                continue
            if len(rel.args) <= 5:
                continue

            material_refs = _refs(rel.args[5])

            for material_ref in material_refs:
                material = _entity_from_ref(material_ref)
                info = _material_info(material)

                if info is None:
                    continue

                for related_ref in _refs(rel.args[4]):
                    related = _entity_from_ref(related_ref)
                    record = _ensure_entity_record(related)

                    if record is not None:
                        record["materials"].append(info)

        # --------------------------------------------------------------
        # Remove empty records unless requested.
        # --------------------------------------------------------------

        if not includeEmpty:
            filtered = {}

            for key, record in records.items():
                has_payload = bool(
                    record["properties"] or
                    record["type_properties"] or
                    record["quantities"] or
                    record["type_quantities"] or
                    record["classifications"] or
                    record["materials"] or
                    record["type"]
                )

                if has_payload:
                    filtered[key] = record

            records = filtered

        summary = {
            "entity_count": len(records),
            "property_entity_count": sum(1 for r in records.values() if r["properties"]),
            "type_property_entity_count": sum(1 for r in records.values() if r["type_properties"]),
            "quantity_entity_count": sum(1 for r in records.values() if r["quantities"]),
            "type_quantity_entity_count": sum(1 for r in records.values() if r["type_quantities"]),
            "classification_entity_count": sum(1 for r in records.values() if r["classifications"]),
            "material_entity_count": sum(1 for r in records.values() if r["materials"]),
            "property_set_count": len(property_sets),
            "quantity_set_count": len(quantity_sets),
        }

        result = {
            "entities": records,
            "summary": summary,
        }
        model.propertyCache[cache_key] = result
        return result






    @staticmethod
    def AccessGraph(
        model,
        viaConnectingElements: bool = False,
        semanticConnections: bool = True,
        spatialConnections: bool = False,
        dictionaryMode: str = "Full",
        scale: Optional[float] = None,
        circleSides: int = 24,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """
        Creates an access TGraph from an already parsed IFCModel.

        Only IfcSpace entities become principal graph vertices.

        The connecting elements are:

        - unfilled IfcOpeningElement entities;
        - IfcOpeningElement entities filled by IfcDoor or IfcDoorStandardCase;
        - IfcStairFlight entities;
        - IfcStair entities that are not decomposed into IfcStairFlight entities;
        - IfcRampFlight entities;
        - IfcRamp entities that are not decomposed into IfcRampFlight entities; and
        - IfcTransportElement entities identified as elevators or lifts.

        Door geometry is never imported. Door access uses the geometry of its
        IfcOpeningElement. Vertical-circulation elements use their own geometry.

        When semanticConnections is True, IfcRelSpaceBoundary relationships are
        used first. For decomposed stairs and ramps, boundaries associated with the
        parent assembly are also considered.

        When spatialConnections is True, connecting elements with fewer than two
        semantic space connections are tested geometrically against the IfcSpace
        cells using only the "overlaps" and "touches" spatial relationships.
        Completely isolated spaces are then tested directly against the other
        spaces using the same relationships.

        Parameters
        ----------
        model : IFCModel
            The parsed in-memory IFC model.
        viaConnectingElements : bool , optional
            If set to True, connecting elements become intermediate graph vertices.
            Otherwise, they become direct graph edges between adjacent spaces.
            Default is False.
        semanticConnections : bool , optional
            If set to True, connections are first derived from IFC semantic
            relationships. Default is True.
        spatialConnections : bool , optional
            If set to True, unresolved connecting elements and isolated spaces are
            tested using spatial relationships. Default is False.
        dictionaryMode : str , optional
            The dictionary import mode. This can be "None", "Basic", or "Full".
            It is case-insensitive. Default is "Full".
        scale : float , optional
            Deprecated raw-coordinate multiplier. Default is None, which converts
            IFC length units to metres. An explicit finite, positive value
            overrides automatic unit conversion and keeps legacy behavior.
        circleSides : int , optional
            The number of sides used to approximate circular geometry. Default is
            24.
        tolerance : float , optional
            The desired geometric tolerance. Default is 0.0001.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is
            False.

        Returns
        -------
        topologicpy.TGraph
            The resulting access graph.
        """
        import os
        from itertools import combinations

        from topologicpy.Dictionary import Dictionary
        from topologicpy.TGraph import TGraph
        from topologicpy.Topology import Topology
        from topologicpy.Vertex import Vertex

        # ------------------------------------------------------------------
        # Validate inputs
        # ------------------------------------------------------------------

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print("IFC.AccessGraph - Error: Invalid IFCModel. Returning None.")
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None
        entities = model.entities
        source = model.sourcePath

        if not isinstance(semanticConnections, bool):
            if not silent:
                print(
                    "IFC.AccessGraph - Error: semanticConnections must be a "
                    "boolean. Returning None."
                )
            return None

        if not isinstance(spatialConnections, bool):
            if not silent:
                print(
                    "IFC.AccessGraph - Error: spatialConnections must be a "
                    "boolean. Returning None."
                )
            return None

        if not isinstance(dictionaryMode, str):
            if not silent:
                print(
                    "IFC.AccessGraph - Error: dictionaryMode must be a string. "
                    "Returning None."
                )
            return None

        dictionary_mode = dictionaryMode.strip().lower()

        if dictionary_mode not in {"none", "basic", "full"}:
            if not silent:
                print(
                    "IFC.AccessGraph - Error: dictionaryMode must be one of "
                    "'None', 'Basic', or 'Full'. Returning None."
                )
            return None

        metadata_cache = IFC._model_metadata_cache(model, dictionary_mode)
        relationships = IFC._model_index(model, "relationships")

        # ------------------------------------------------------------------
        # Minimal helpers
        # ------------------------------------------------------------------

        def first_entity(value):
            references = IFCFastTopology._refs_in_value(value)
            if not references:
                return None
            return IFCFastTopology._entity_from_ref(
                references[0],
                entities,
            )

        def topology_by_entity(entity):
            return IFC._model_topology(
                model,
                entity,
                circleSides=circleSides,
                scale=scale,
                tolerance=tolerance,
                copyTopology=True,
                silent=True,
            )

        def entity_dictionary(entity):
            if dictionary_mode == "none":
                return {}

            dictionary = IFCFastTopology._entity_dictionary(
                entity,
                dictionaryMode=dictionary_mode,
                metadataCache=metadata_cache,
                ontology=False,
                source=source,
                generatedBy="IFC.AccessGraph",
            )

            if dictionary is None:
                return {}

            try:
                result = Dictionary.PythonDictionary(dictionary)
                return result if isinstance(result, dict) else {}
            except Exception:
                return {}

        def spans_two_levels(space_ids):
            elevations = []

            for space_id in space_ids:
                elevation = space_data[space_id]["elevation"]

                if not any(
                    abs(elevation - existing) <= tolerance
                    for existing in elevations
                ):
                    elevations.append(elevation)

            return len(elevations) >= 2

        # ------------------------------------------------------------------
        # Collect spaces
        # ------------------------------------------------------------------

        spaces = [
            entity
            for entity in entities.values()
            if entity.type == "IFCSPACE"
        ]

        # ------------------------------------------------------------------
        # Read decomposition relationships
        # ------------------------------------------------------------------

        parent_by_child = {}
        child_types_by_parent = {}

        for relationship in relationships:
            if relationship.type not in {
                "IFCRELAGGREGATES",
                "IFCRELNESTS",
            }:
                continue

            if len(relationship.args) < 6:
                continue

            parent = first_entity(relationship.args[4])

            if parent is None:
                continue

            for reference in IFCFastTopology._refs_in_value(
                relationship.args[5]
            ):
                child = IFCFastTopology._entity_from_ref(
                    reference,
                    entities,
                )

                if child is None:
                    continue

                parent_by_child[child.id] = parent.id
                child_types_by_parent.setdefault(
                    parent.id,
                    set(),
                ).add(child.type)

        # ------------------------------------------------------------------
        # Map openings to filling elements
        # ------------------------------------------------------------------

        filling_by_opening = {}

        for relationship in relationships:
            if relationship.type != "IFCRELFILLSELEMENT":
                continue

            if len(relationship.args) < 6:
                continue

            opening = first_entity(relationship.args[4])
            filling = first_entity(relationship.args[5])

            if opening is None or filling is None:
                continue

            if opening.type != "IFCOPENINGELEMENT":
                continue

            filling_by_opening[opening.id] = filling

        # ------------------------------------------------------------------
        # Build connecting-element records
        # ------------------------------------------------------------------

        connecting_elements = []

        for entity in entities.values():
            if entity.type != "IFCOPENINGELEMENT":
                continue

            filling = filling_by_opening.get(entity.id)

            if filling is None:
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "unfilled_opening",
                    "vertical": False,
                    "maximum_spaces": 2,
                    "filling": None,
                })
            elif filling.type in {
                "IFCDOOR",
                "IFCDOORSTANDARDCASE",
            }:
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "door",
                    "vertical": False,
                    "maximum_spaces": 2,
                    "filling": filling,
                })

        for entity in entities.values():
            if entity.type == "IFCSTAIRFLIGHT":
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "stair_flight",
                    "vertical": True,
                    "maximum_spaces": 2,
                    "filling": None,
                })

            elif (
                entity.type == "IFCSTAIR"
                and "IFCSTAIRFLIGHT"
                not in child_types_by_parent.get(entity.id, set())
            ):
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "stair",
                    "vertical": True,
                    "maximum_spaces": 2,
                    "filling": None,
                })

            elif entity.type == "IFCRAMPFLIGHT":
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "ramp_flight",
                    "vertical": True,
                    "maximum_spaces": 2,
                    "filling": None,
                })

            elif (
                entity.type == "IFCRAMP"
                and "IFCRAMPFLIGHT"
                not in child_types_by_parent.get(entity.id, set())
            ):
                connecting_elements.append({
                    "entity": entity,
                    "access_type": "ramp",
                    "vertical": True,
                    "maximum_spaces": 2,
                    "filling": None,
                })

            elif entity.type == "IFCTRANSPORTELEMENT":
                predefined_type = (
                    entity.args[8]
                    if len(entity.args) > 8
                    else None
                )
                name = IFCFastTopology._root_attr(entity, 2)
                object_type = (
                    entity.args[4]
                    if len(entity.args) > 4
                    else None
                )
                elevator_text = (
                    f"{predefined_type} {name} {object_type}"
                ).upper()

                if (
                    "ELEVATOR" in elevator_text
                    or "LIFT" in elevator_text
                ):
                    connecting_elements.append({
                        "entity": entity,
                        "access_type": "elevator",
                        "vertical": True,
                        "maximum_spaces": None,
                        "filling": None,
                    })

        # ------------------------------------------------------------------
        # Read semantic space boundaries
        # ------------------------------------------------------------------

        spaces_by_element = {}

        if semanticConnections:
            boundary_types = {
                "IFCRELSPACEBOUNDARY",
                "IFCRELSPACEBOUNDARY1STLEVEL",
                "IFCRELSPACEBOUNDARY2NDLEVEL",
            }

            for relationship in relationships:
                if relationship.type not in boundary_types:
                    continue

                if len(relationship.args) < 6:
                    continue

                space = first_entity(relationship.args[4])
                element = first_entity(relationship.args[5])

                if space is None or element is None:
                    continue

                if space.type != "IFCSPACE":
                    continue

                spaces_by_element.setdefault(
                    element.id,
                    set(),
                ).add(space.id)

        # ------------------------------------------------------------------
        # Create graph
        # ------------------------------------------------------------------

        graph = TGraph(
            directed=False,
            allowSelfLoops=False,
            allowParallelEdges=True,
            dictionary={
                "type": "AccessGraph",
                "source": source,
                "IFC_model_id": model.modelId,
                "IFC_model_revision": model.revision,
                "viaConnectingElements": viaConnectingElements,
                "semanticConnections": semanticConnections,
                "spatialConnections": spatialConnections,
                "dictionaryMode": dictionary_mode.title(),
            },
        )

        # ------------------------------------------------------------------
        # Convert spaces and create principal vertices
        # ------------------------------------------------------------------

        space_data = {}

        for space in spaces:
            topology = topology_by_entity(space)

            if not Topology.IsInstance(topology, "Topology"):
                if not silent:
                    print(
                        "IFC.AccessGraph - Warning: Could not import "
                        f"geometry for IfcSpace #{space.id}. Skipping."
                    )
                continue

            cell = Topology.SelfMerge(
                topology,
                tolerance=tolerance,
                silent=True,
            )

            if not Topology.IsInstance(cell, "Cell"):
                if not silent:
                    print(
                        "IFC.AccessGraph - Warning: SelfMerge could not "
                        f"produce a Cell for IfcSpace #{space.id}."
                    )

            vertex = Topology.InternalVertex(
                cell,
                tolerance=tolerance,
                silent=True,
            )

            if not Topology.IsInstance(vertex, "Vertex"):
                if not silent:
                    print(
                        "IFC.AccessGraph - Warning: Could not find an "
                        f"internal vertex for IfcSpace #{space.id}. Skipping."
                    )
                continue

            try:
                elevation = float(Vertex.Z(vertex))
            except Exception:
                elevation = 0.0

            dictionary = entity_dictionary(space)
            dictionary.update({
                "type": "space",
                "role": "space",
            })

            graph_index = graph.AddVertex(
                dictionary=dictionary,
                representation=vertex,
            )

            space_data[space.id] = {
                "entity": space,
                "cell": cell,
                "elevation": elevation,
                "graph_index": graph_index,
            }

        connected_space_ids = set()

        spatial_relationship_types = [
            "contains",
            "coveredBy",
            "covers",
            "crosses",
            "overlaps",
            "touches",
            "within"
        ]

        # ------------------------------------------------------------------
        # Process all connecting elements
        # ------------------------------------------------------------------

        for connector in connecting_elements:
            entity = connector["entity"]
            filling = connector["filling"]
            access_type = connector["access_type"]
            vertical = connector["vertical"]
            maximum_spaces = connector["maximum_spaces"]

            connector_type = IFCFastTopology._ifc_display_class(
                entity.type
            )

            semantic_element_ids = {entity.id}

            if filling is not None:
                semantic_element_ids.add(filling.id)

            parent_id = parent_by_child.get(entity.id)
            while parent_id is not None:
                if parent_id in semantic_element_ids:
                    break
                semantic_element_ids.add(parent_id)
                parent_id = parent_by_child.get(parent_id)

            adjacent_space_ids = set()

            if semanticConnections:
                for element_id in semantic_element_ids:
                    adjacent_space_ids.update(
                        spaces_by_element.get(element_id, set())
                    )

                adjacent_space_ids.intersection_update(
                    space_data.keys()
                )

            semantic_count = len(adjacent_space_ids)
            connector_topology = None
            needs_spatial_test = (
                len(adjacent_space_ids) < 2
                or (
                    vertical
                    and not spans_two_levels(adjacent_space_ids)
                )
            )

            if (
                viaConnectingElements
                or (
                    spatialConnections
                    and needs_spatial_test
                )
            ):
                connector_topology = topology_by_entity(entity)

            spatial_relationships = {}

            if (
                spatialConnections
                and needs_spatial_test
                and Topology.IsInstance(
                    connector_topology,
                    "Topology",
                )
            ):
                for space_id, data in space_data.items():
                    if space_id in adjacent_space_ids:
                        continue

                    relationship = Topology.SpatialRelationship(
                        data["cell"],
                        connector_topology,
                        include=spatial_relationship_types,
                        tolerance=tolerance,
                        silent=True,
                    )

                    if relationship is None:
                        continue

                    adjacent_space_ids.add(space_id)
                    spatial_relationships[space_id] = relationship

                    if maximum_spaces is not None:
                        if (
                            not vertical
                            and len(adjacent_space_ids) >= maximum_spaces
                        ):
                            break

                        if (
                            vertical
                            and len(adjacent_space_ids) >= maximum_spaces
                            and spans_two_levels(adjacent_space_ids)
                        ):
                            break

            if semantic_count > 0 and spatial_relationships:
                relationship_source = "semantic+spatial"
            elif semantic_count > 0:
                relationship_source = "semantic"
            elif spatial_relationships:
                relationship_source = "spatial"
            else:
                relationship_source = "none"

            adjacent_space_ids = sorted(adjacent_space_ids)

            if vertical:
                if not spans_two_levels(adjacent_space_ids):
                    if not silent:
                        print(
                            "IFC.AccessGraph - Warning: "
                            f"{connector_type} #{entity.id} does not connect "
                            "IfcSpace entities at two different elevations. "
                            "Not Skipping to Debug."
                        )
                    #continue

            filling_id = filling.id if filling is not None else None
            filling_type = (
                IFCFastTopology._ifc_display_class(filling.type)
                if filling is not None
                else None
            )

            if viaConnectingElements:
                if not adjacent_space_ids: # Still add an isolated vertex
                    if not silent:
                        print(
                            "IFC.AccessGraph - Warning: No adjacent "
                            f"IfcSpace found for {connector_type} "
                            f"#{entity.id}. Adding an isolated graph vertex."
                        )

                if not Topology.IsInstance(
                    connector_topology,
                    "Topology",
                ):
                    if not silent:
                        print(
                            "IFC.AccessGraph - Warning: Could not import "
                            f"geometry for {connector_type} "
                            f"#{entity.id}. Skipping."
                        )
                    continue

                connector_vertex = Topology.InternalVertex(
                    connector_topology,
                    tolerance=tolerance,
                    silent=True,
                )

                if not Topology.IsInstance(
                    connector_vertex,
                    "Vertex",
                ):
                    connector_vertex = Topology.Centroid(
                        connector_topology,
                        silent=True,
                    )

                if not Topology.IsInstance(
                    connector_vertex,
                    "Vertex",
                ):
                    if not silent:
                        print(
                            "IFC.AccessGraph - Warning: Could not create a "
                            f"representative vertex for {connector_type} "
                            f"#{entity.id}. Skipping."
                        )
                    continue

                dictionary = entity_dictionary(entity)
                dictionary.update({
                    "type": "connecting_element",
                    "role": "connecting_element",
                    "access_type": access_type,
                    "filling_id": filling_id,
                    "filling_type": filling_type,
                    "vertical": vertical,
                })

                connector_index = graph.AddVertex(
                    dictionary=dictionary,
                    representation=connector_vertex,
                )

                for space_id in adjacent_space_ids:
                    graph.AddEdge(
                        space_data[space_id]["graph_index"],
                        connector_index,
                        directed=False,
                        dictionary={
                            "type": "access",
                            "connector_id": entity.id,
                            "connector_type": connector_type,
                            "access_type": access_type,
                            "filling_id": filling_id,
                            "filling_type": filling_type,
                            "vertical": vertical,
                            "relationship_source": relationship_source,
                            "spatial_relationship":
                                spatial_relationships.get(space_id),
                        },
                    )

                    connected_space_ids.add(space_id)

            else:
                if len(adjacent_space_ids) < 2:
                    if not silent:
                        print(
                            "IFC.AccessGraph - Warning: "
                            f"{connector_type} #{entity.id} found only "
                            f"{len(adjacent_space_ids)} adjacent IfcSpace. "
                            "Skipping."
                        )
                    continue

                edge_dictionary = entity_dictionary(entity)
                edge_dictionary.update({
                    "type": "access",
                    "connector_id": entity.id,
                    "connector_type": connector_type,
                    "access_type": access_type,
                    "filling_id": filling_id,
                    "filling_type": filling_type,
                    "vertical": vertical,
                    "relationship_source": relationship_source,
                })

                for space_a, space_b in combinations(
                    adjacent_space_ids,
                    2,
                ):
                    if (
                        vertical
                        and abs(
                            space_data[space_a]["elevation"]
                            - space_data[space_b]["elevation"]
                        ) <= tolerance
                    ):
                        continue

                    graph.AddEdge(
                        space_data[space_a]["graph_index"],
                        space_data[space_b]["graph_index"],
                        directed=False,
                        dictionary=dict(edge_dictionary),
                        representation=connector_topology,
                    )

                    connected_space_ids.add(space_a)
                    connected_space_ids.add(space_b)

        # ------------------------------------------------------------------
        # Spatial fallback for completely isolated spaces
        # ------------------------------------------------------------------

        if spatialConnections:
            isolated_space_ids = [
                space_id
                for space_id in space_data
                if space_id not in connected_space_ids
            ]

            tested_pairs = set()

            for space_a in isolated_space_ids:
                cell_a = space_data[space_a]["cell"]

                for space_b, data_b in space_data.items():
                    if space_a == space_b:
                        continue

                    pair = tuple(sorted((space_a, space_b)))

                    if pair in tested_pairs:
                        continue

                    tested_pairs.add(pair)

                    relationship = Topology.SpatialRelationship(
                        cell_a,
                        data_b["cell"],
                        include=spatial_relationship_types,
                        tolerance=tolerance,
                        silent=True,
                    )

                    if relationship is None:
                        continue

                    graph.AddEdge(
                        space_data[space_a]["graph_index"],
                        data_b["graph_index"],
                        directed=False,
                        dictionary={
                            "type": "spatial_connection",
                            "relationship_source": "spatial",
                            "spatial_relationship": relationship,
                        },
                    )

                    connected_space_ids.add(space_a)
                    connected_space_ids.add(space_b)

        return graph

    @staticmethod
    def AccessGraphByPath(
        path: str,
        viaConnectingElements: bool = False,
        semanticConnections: bool = True,
        spatialConnections: bool = False,
        dictionaryMode: str = "Full",
        scale: Optional[float] = None,
        circleSides: int = 24,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """Parses an IFC path once and delegates to IFC.AccessGraph."""
        model = IFC.ModelByPath(path, silent=silent)
        if model is None:
            return None
        return IFC.AccessGraph(
            model,
            viaConnectingElements=viaConnectingElements,
            semanticConnections=semanticConnections,
            spatialConnections=spatialConnections,
            dictionaryMode=dictionaryMode,
            scale=scale,
            circleSides=circleSides,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def AdjacencyGraph(
        model,
        nodeTypes: list = None,
        connectingElementTypes: list = None,
        viaConnectingElements: bool = False,
        semanticConnections: bool = True,
        spatialConnections: bool = False,
        spatialRelationshipTypes: list = None,
        proximityValues: list = None,
        proximityLabels: list = None,
        useShortestDistance: bool = False,
        dictionaryMode: str = "Full",
        scale: Optional[float] = None,
        circleSides: int = 24,
        mantissa: int = 6,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """
        Creates a general-purpose IFC adjacency TGraph from semantic and spatial
        relationships.

        The entities specified by nodeTypes form the principal graph vertices.
        The entities specified by connectingElementTypes mediate semantic
        adjacency and are also included in the spatial relationship graph when
        spatialConnections is True.

        Semantic adjacency is derived from IFC relationship entities, including
        space boundaries, element connections, and distribution-port
        connections. Spatial adjacency is delegated entirely to
        TGraph.BySpatialRelationships and merged with the semantic graph by the
        persistent IFC_id stored on each topology.

        Parameters
        ----------
        model : IFCModel
            The parsed in-memory IFC model.
        nodeTypes : list , optional
            IFC types that constitute graph nodes. Type names are
            case-insensitive and common singular/plural aliases are accepted.
            Default is ["IfcSpace"].
        connectingElementTypes : list , optional
            IFC types that constitute connecting elements. Default is
            ["IfcWall", "IfcSlab"].
        viaConnectingElements : bool , optional
            If True, semantic connections pass through connecting-element
            vertices. If False, each semantic connecting element creates direct
            edges among its semantically associated nodes. When
            spatialConnections is True, selected connecting elements are still
            retained as graph vertices because they participate directly in the
            spatial relationship graph. Default is False.
        semanticConnections : bool , optional
            If True, IFC relationship entities are used to derive semantic
            adjacency. Default is True.
        spatialConnections : bool , optional
            If True, all geometric node and connecting-element topologies are
            passed together to TGraph.BySpatialRelationships and the resulting
            spatial graph is merged with the semantic graph. Default is False.
        spatialRelationshipTypes : list , optional
            Spatial relationships requested from
            TGraph.BySpatialRelationships. Supported values are "contains",
            "coveredBy", "covers", "crosses", "disjoint", "equals",
            "intersects", "overlaps", "touches", "within", and
            "proximity". This input is required when spatialConnections is
            True.
        proximityValues : list , optional
            Three numeric proximity thresholds passed to
            TGraph.BySpatialRelationships. Required when "proximity" is
            included in spatialRelationshipTypes.
        proximityLabels : list , optional
            Three labels corresponding to proximityValues. Required when
            "proximity" is included in spatialRelationshipTypes.
        useShortestDistance : bool , optional
            If True, TGraph.BySpatialRelationships uses
            Topology.ShortestDistance for proximity. If False, it uses its
            faster default distance calculation. Default is False.
        dictionaryMode : str , optional
            The IFC dictionary mode: "None", "Basic", or "Full". Default is
            "Full".
        scale : float , optional
            Deprecated raw-coordinate multiplier. None converts IFC length units
            to metres; an explicit finite, positive value overrides conversion.
        circleSides : int , optional
            The number of sides used to approximate circular geometry. Default
            is 24.
        mantissa : int , optional
            Coordinate and spatial-result rounding precision. Default is 6.
        tolerance : float , optional
            The desired geometric tolerance. Default is 0.0001.
        silent : bool , optional
            If True, error and warning messages are suppressed. Default is
            False.

        Returns
        -------
        topologicpy.TGraph
            The combined semantic and spatial adjacency graph.
        """
        import math
        import os
        from itertools import combinations

        from topologicpy.Cluster import Cluster
        from topologicpy.Dictionary import Dictionary
        from topologicpy.TGraph import TGraph
        from topologicpy.Topology import Topology
        from topologicpy.Vertex import Vertex

        method_name = "IFC.AdjacencyGraphBySemanticAndSpatialRelationships"

        # --------------------------------------------------------------
        # Validate inputs
        # --------------------------------------------------------------

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print(f"{method_name} - Error: Invalid IFCModel. Returning None.")
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None
        entities = model.entities
        source = model.sourcePath

        if nodeTypes is None:
            nodeTypes = ["IfcSpace"]
        elif not isinstance(nodeTypes, list):
            nodeTypes = [nodeTypes]

        if connectingElementTypes is None:
            connectingElementTypes = ["IfcWall", "IfcSlab"]
        elif not isinstance(connectingElementTypes, list):
            connectingElementTypes = [connectingElementTypes]

        for value, name in (
            (viaConnectingElements, "viaConnectingElements"),
            (semanticConnections, "semanticConnections"),
            (spatialConnections, "spatialConnections"),
            (useShortestDistance, "useShortestDistance"),
        ):
            if not isinstance(value, bool):
                if not silent:
                    print(
                        f"{method_name} - Error: {name} must be a boolean. "
                        "Returning None."
                    )
                return None

        dictionary_mode = str(dictionaryMode).strip().lower()
        if dictionary_mode not in {"none", "basic", "full"}:
            if not silent:
                print(
                    f"{method_name} - Error: dictionaryMode must be 'None', "
                    "'Basic', or 'Full'. Returning None."
                )
            return None

        relation_aliases = {
            "contains": "contains",
            "coveredby": "coveredBy",
            "covers": "covers",
            "crosses": "crosses",
            "disjoint": "disjoint",
            "equals": "equals",
            "intersects": "intersects",
            "overlaps": "overlaps",
            "touches": "touches",
            "within": "within",
            "proximity": "proximity",
        }

        spatial_include = []
        if spatialConnections:
            if not isinstance(spatialRelationshipTypes, list) or not spatialRelationshipTypes:
                if not silent:
                    print(
                        f"{method_name} - Error: spatialRelationshipTypes must "
                        "be a non-empty list when spatialConnections is True. "
                        "Returning None."
                    )
                return None

            for relation in spatialRelationshipTypes:
                key = "".join(
                    character
                    for character in str(relation or "").strip().lower()
                    if character.isalnum()
                )
                canonical = relation_aliases.get(key)
                if canonical is None:
                    if not silent:
                        print(
                            f"{method_name} - Error: Unsupported spatial "
                            f"relationship {relation!r}. Returning None."
                        )
                    return None
                if canonical not in spatial_include:
                    spatial_include.append(canonical)

        if "proximity" in spatial_include:
            if not isinstance(proximityValues, list) or len(proximityValues) != 3:
                if not silent:
                    print(
                        f"{method_name} - Error: proximityValues must contain "
                        "exactly three numeric thresholds. Returning None."
                    )
                return None
            if not isinstance(proximityLabels, list) or len(proximityLabels) != 3:
                if not silent:
                    print(
                        f"{method_name} - Error: proximityLabels must contain "
                        "exactly three labels. Returning None."
                    )
                return None
            try:
                proximityValues = [float(value) for value in proximityValues]
            except Exception:
                if not silent:
                    print(
                        f"{method_name} - Error: proximityValues must be "
                        "numeric. Returning None."
                    )
                return None
            if any(value < 0 for value in proximityValues):
                if not silent:
                    print(
                        f"{method_name} - Error: proximityValues cannot be "
                        "negative. Returning None."
                    )
                return None
            proximityLabels = [str(label) for label in proximityLabels]

        relationships = IFC._model_index(model, "relationships")

        # --------------------------------------------------------------
        # Resolve requested IFC types
        # --------------------------------------------------------------

        aliases = {
            "space": ["IFCSPACE"],
            "zone": ["IFCZONE"],
            "storey": ["IFCBUILDINGSTOREY"],
            "story": ["IFCBUILDINGSTOREY"],
            "wall": ["IFCWALL", "IFCWALLSTANDARDCASE", "IFCWALLELEMENTEDCASE"],
            "slab": ["IFCSLAB", "IFCSLABSTANDARDCASE", "IFCSLABELEMENTEDCASE"],
            "door": ["IFCDOOR", "IFCDOORSTANDARDCASE"],
            "window": ["IFCWINDOW", "IFCWINDOWSTANDARDCASE"],
            "opening": ["IFCOPENINGELEMENT"],
            "duct": ["IFCDUCTSEGMENT"],
            "pipe": ["IFCPIPESEGMENT"],
            "cable": ["IFCCABLESEGMENT"],
            "cablecarrier": ["IFCCABLECARRIERSEGMENT"],
            "ductfitting": ["IFCDUCTFITTING"],
            "pipefitting": ["IFCPIPEFITTING"],
            "cablefitting": ["IFCCABLEFITTING"],
            "port": ["IFCDISTRIBUTIONPORT"],
            "terminal": ["IFCFLOWTERMINAL"],
            "controller": ["IFCCONTROLLER"],
            "junctionbox": ["IFCJUNCTIONBOX"],
            "switch": ["IFCSWITCHINGDEVICE"],
            "outlet": ["IFCOUTLET"],
            "light": ["IFCLIGHTFIXTURE"],
            "pump": ["IFCPUMP"],
            "fan": ["IFCFAN"],
            "valve": ["IFCVALVE"],
            "boiler": ["IFCBOILER"],
            "transformer": ["IFCTRANSFORMER"],
        }

        def normalise_types(values):
            result = set()
            known_types = {
                str(entity.type).upper()
                for entity in entities.values()
                if getattr(entity, "type", None)
            }
            known_types.update(IFCFastTopology._PRODUCT_TYPES)

            for value in values:
                name = "".join(
                    character
                    for character in str(value or "").strip().lower()
                    if character.isalnum()
                )
                if not name:
                    continue

                base = name[3:] if name.startswith("ifc") else name
                candidates = [base]
                if base.endswith("ies"):
                    candidates.append(base[:-3] + "y")
                if base.endswith("es"):
                    candidates.append(base[:-2])
                if base.endswith("s"):
                    candidates.append(base[:-1])

                matched = False
                for candidate in candidates:
                    if candidate in aliases:
                        result.update(aliases[candidate])
                        matched = True
                        break

                if not matched:
                    # Prefer a candidate that is an actual IFC entity type.
                    # This safely resolves unlisted plurals such as "beams"
                    # without manufacturing invalid names such as IFCBEAMS.
                    for candidate in candidates:
                        ifc_type = ("ifc" + candidate).upper()
                        if ifc_type in known_types:
                            result.add(ifc_type)
                            matched = True
                            break

                if not matched:
                    # Preserve support for valid schema extensions or custom
                    # entity names that are not present in this particular model.
                    result.add(("ifc" + base).upper())
            return result

        node_type_set = normalise_types(nodeTypes)
        connector_type_set = normalise_types(connectingElementTypes)

        if not node_type_set:
            if not silent:
                print(f"{method_name} - Error: nodeTypes is empty. Returning None.")
            return None

        if node_type_set.intersection(connector_type_set):
            if not silent:
                print(
                    f"{method_name} - Error: nodeTypes and "
                    "connectingElementTypes overlap. Returning None."
                )
            return None

        nodes = {
            entity.id: entity
            for entity in entities.values()
            if entity.type in node_type_set
        }
        connectors = {
            entity.id: entity
            for entity in entities.values()
            if entity.type in connector_type_set
        }

        # --------------------------------------------------------------
        # Minimal IFC/topology helpers
        # --------------------------------------------------------------

        metadata_cache = IFC._model_metadata_cache(model, dictionary_mode)

        def referenced_entities(value):
            result = []
            for reference in IFCFastTopology._refs_in_value(value):
                entity = IFCFastTopology._entity_from_ref(reference, entities)
                if entity is not None:
                    result.append(entity)
            return result

        def python_dictionary(entity):
            if dictionary_mode == "none":
                return {}
            dictionary = IFCFastTopology._entity_dictionary(
                entity,
                dictionaryMode=dictionary_mode,
                metadataCache=metadata_cache,
                ontology=False,
                source=source,
                generatedBy=method_name,
            )
            if dictionary is None:
                return {}
            try:
                result = Dictionary.PythonDictionary(dictionary)
                return result if isinstance(result, dict) else {}
            except Exception:
                return {}

        def topology_by_entity(entity, role):
            topology = IFC._model_topology(
                model,
                entity,
                circleSides=circleSides,
                scale=scale,
                tolerance=tolerance,
                copyTopology=True,
                silent=True,
            )
            if not Topology.IsInstance(topology, "Topology"):
                return None
            if entity.type == "IFCSPACE":
                merged = Topology.SelfMerge(
                    topology,
                    tolerance=tolerance,
                    silent=True,
                )
                if Topology.IsInstance(merged, "Cell"):
                    topology = merged
            dictionary = python_dictionary(entity)
            dictionary.update({
                "IFC_id": entity.id,
                "IFC_type": IFCFastTopology._ifc_display_class(entity.type),
                "role": role,
            })
            return Topology.SetDictionary(topology, dictionary, silent=True)

        def representative_vertex(topology):
            if not Topology.IsInstance(topology, "Topology"):
                return None
            vertex = Topology.InternalVertex(
                topology,
                tolerance=tolerance,
                silent=True,
            )
            if not Topology.IsInstance(vertex, "Vertex"):
                vertex = Topology.Centroid(topology, silent=True)
            return vertex if Topology.IsInstance(vertex, "Vertex") else None

        # --------------------------------------------------------------
        # Derive semantic evidence
        # --------------------------------------------------------------

        connector_nodes = {connector_id: {} for connector_id in connectors}
        connector_links = {}
        direct_node_links = []

        def add_link(entity_a, entity_b, relationship=None):
            if entity_a is None or entity_b is None or entity_a.id == entity_b.id:
                return

            a_node = entity_a.id in nodes
            b_node = entity_b.id in nodes
            a_connector = entity_a.id in connectors
            b_connector = entity_b.id in connectors

            if not ((a_node or a_connector) and (b_node or b_connector)):
                return

            predicate_metadata = (
                IFCFastTopology._relationship_predicate_by_ifc_class(
                    relationship.type,
                    defaultValue=None,
                )
                if relationship is not None
                else {}
            )
            evidence = {
                "source": "semantic",
                "relationship_id": (
                    relationship.id if relationship is not None else None
                ),
                "relationship_type": (
                    relationship.type if relationship is not None else None
                ),
                "ontology_predicate": predicate_metadata.get(
                    "ontology_predicate"
                ),
                "inverse_predicate": predicate_metadata.get(
                    "inverse_predicate"
                ),
            }

            if a_node and b_node:
                direct_node_links.append((entity_a.id, entity_b.id, evidence))
            elif a_node and b_connector:
                connector_nodes[entity_b.id][entity_a.id] = evidence
            elif a_connector and b_node:
                connector_nodes[entity_a.id][entity_b.id] = evidence
            else:
                key = tuple(sorted((entity_a.id, entity_b.id)))
                connector_links.setdefault(key, []).append(evidence)

        if semanticConnections:
            opening_fillings = {}
            filling_openings = {}
            opening_hosts = {}
            port_owner = {}

            for relationship in relationships:
                if relationship.type == "IFCRELFILLSELEMENT" and len(relationship.args) > 5:
                    for opening in referenced_entities(relationship.args[4]):
                        for filling in referenced_entities(relationship.args[5]):
                            opening_fillings.setdefault(opening.id, []).append(filling)
                            filling_openings.setdefault(filling.id, []).append(opening)

                elif relationship.type == "IFCRELVOIDSELEMENT" and len(relationship.args) > 5:
                    for host in referenced_entities(relationship.args[4]):
                        for opening in referenced_entities(relationship.args[5]):
                            opening_hosts.setdefault(opening.id, []).append(host)

                elif relationship.type == "IFCRELCONNECTSPORTTOELEMENT" and len(relationship.args) > 5:
                    owners = referenced_entities(relationship.args[5])
                    if owners:
                        for port in referenced_entities(relationship.args[4]):
                            port_owner[port.id] = owners[0]

                elif relationship.type == "IFCRELNESTS" and len(relationship.args) > 5:
                    owners = referenced_entities(relationship.args[4])
                    if owners:
                        for child in referenced_entities(relationship.args[5]):
                            if child.type == "IFCDISTRIBUTIONPORT":
                                port_owner[child.id] = owners[0]

            boundary_types = {
                "IFCRELSPACEBOUNDARY",
                "IFCRELSPACEBOUNDARY1STLEVEL",
                "IFCRELSPACEBOUNDARY2NDLEVEL",
            }

            for relationship in relationships:
                relation_type = relationship.type

                if (
                    relation_type == "IFCRELCONTAINEDINSPATIALSTRUCTURE"
                    and len(relationship.args) > 5
                ):
                    # IFC stores RelatedElements at index 4 and the
                    # RelatingStructure at index 5. Preserve the semantic
                    # direction: structure --bot:containsElement--> element.
                    for structure in referenced_entities(relationship.args[5]):
                        for element in referenced_entities(relationship.args[4]):
                            add_link(structure, element, relationship)
                    continue

                if relation_type == "IFCRELAGGREGATES" and len(relationship.args) > 5:
                    for whole in referenced_entities(relationship.args[4]):
                        for part in referenced_entities(relationship.args[5]):
                            add_link(whole, part, relationship)
                    continue

                if relation_type in boundary_types and len(relationship.args) > 5:
                    for node in referenced_entities(relationship.args[4]):
                        for element in referenced_entities(relationship.args[5]):
                            candidates = [element]
                            if element.type == "IFCOPENINGELEMENT":
                                candidates += opening_fillings.get(element.id, [])
                                candidates += opening_hosts.get(element.id, [])
                            else:
                                candidates += filling_openings.get(element.id, [])
                            for candidate in candidates:
                                add_link(node, candidate, relationship)
                    continue

                if relation_type == "IFCRELCONNECTSPORTS" and len(relationship.args) > 5:
                    for port_a in referenced_entities(relationship.args[4]):
                        for port_b in referenced_entities(relationship.args[5]):
                            add_link(
                                port_owner.get(port_a.id, port_a),
                                port_owner.get(port_b.id, port_b),
                                relationship,
                            )
                    continue

                if relation_type == "IFCRELCONNECTSPORTTOELEMENT":
                    continue

                if relation_type in {
                    "IFCRELCONNECTSELEMENTS",
                    "IFCRELCONNECTSPATHELEMENTS",
                    "IFCRELCONNECTSWITHREALIZINGELEMENTS",
                } and len(relationship.args) > 6:
                    side_a = referenced_entities(relationship.args[5])
                    side_b = referenced_entities(relationship.args[6])
                    realizers = []
                    if (
                        relation_type == "IFCRELCONNECTSWITHREALIZINGELEMENTS"
                        and len(relationship.args) > 7
                    ):
                        realizers = [
                            item
                            for item in referenced_entities(relationship.args[7])
                            if item.id in connectors
                        ]

                    for entity_a in side_a:
                        for entity_b in side_b:
                            if realizers:
                                for realizer in realizers:
                                    add_link(entity_a, realizer, relationship)
                                    add_link(entity_b, realizer, relationship)
                            else:
                                add_link(entity_a, entity_b, relationship)
                    continue

                if relation_type.startswith("IFCRELCONNECTS") and len(relationship.args) > 5:
                    index_pairs = [(4, 5)]
                    if len(relationship.args) > 6:
                        index_pairs.append((5, 6))

                    for index_a, index_b in index_pairs:
                        for entity_a in referenced_entities(relationship.args[index_a]):
                            for entity_b in referenced_entities(relationship.args[index_b]):
                                add_link(
                                    port_owner.get(entity_a.id, entity_a),
                                    port_owner.get(entity_b.id, entity_b),
                                    relationship,
                                )

        # --------------------------------------------------------------
        # Build semantic graph vertices
        # --------------------------------------------------------------

        graph = TGraph(
            directed=False,
            allowSelfLoops=False,
            allowParallelEdges=True,
            dictionary={
                "type": "AdjacencyGraphBySemanticAndSpatialRelationships",
                "source": source,
                "IFC_model_id": model.modelId,
                "IFC_model_revision": model.revision,
                "nodeTypes": sorted(node_type_set),
                "connectingElementTypes": sorted(connector_type_set),
                "viaConnectingElements": viaConnectingElements,
                "semanticConnections": semanticConnections,
                "spatialConnections": spatialConnections,
                "spatialRelationshipTypes": list(spatial_include),
                "proximityValues": proximityValues,
                "proximityLabels": proximityLabels,
                "useShortestDistance": useShortestDistance,
                "dictionaryMode": dictionary_mode.title(),
            },
        )

        ordered_nodes = sorted(nodes.values(), key=lambda item: item.id)
        ordered_connectors = sorted(connectors.values(), key=lambda item: item.id)
        fallback_count = len(ordered_nodes) + (
            len(ordered_connectors)
            if viaConnectingElements or spatialConnections
            else 0
        )
        radius = max(1.0, fallback_count / (2.0 * math.pi))

        entity_graph_index = {}
        entity_vertex = {}
        spatial_topologies = []

        for position, node in enumerate(ordered_nodes):
            topology = topology_by_entity(node, "node")
            vertex = representative_vertex(topology)
            if vertex is None:
                angle = 2.0 * math.pi * position / max(1, fallback_count)
                vertex = Vertex.ByCoordinates(
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                    0.0,
                )

            dictionary = python_dictionary(node)
            dictionary.update({
                "type": "node",
                "role": "node",
                "IFC_id": node.id,
                "IFC_type": IFCFastTopology._ifc_display_class(node.type),
            })
            entity_graph_index[node.id] = graph.AddVertex(
                dictionary=dictionary,
                representation=vertex,
            )
            entity_vertex[node.id] = vertex

            if spatialConnections and Topology.IsInstance(topology, "Topology"):
                spatial_topologies.append(topology)

        create_connector_vertices = viaConnectingElements or spatialConnections
        if create_connector_vertices:
            offset = len(ordered_nodes)
            for position, connector in enumerate(ordered_connectors):
                topology = topology_by_entity(connector, "connecting_element")
                vertex = representative_vertex(topology)

                if vertex is None and viaConnectingElements:
                    adjacent_vertices = [
                        entity_vertex[node_id]
                        for node_id in connector_nodes.get(connector.id, {})
                        if node_id in entity_vertex
                    ]
                    if adjacent_vertices:
                        vertex = Topology.Centroid(
                            Cluster.ByTopologies(adjacent_vertices),
                            silent=True,
                        )

                if not Topology.IsInstance(vertex, "Vertex"):
                    angle = (
                        2.0
                        * math.pi
                        * (offset + position)
                        / max(1, fallback_count)
                    )
                    vertex = Vertex.ByCoordinates(
                        2.0 * radius * math.cos(angle),
                        2.0 * radius * math.sin(angle),
                        0.0,
                    )

                dictionary = python_dictionary(connector)
                dictionary.update({
                    "type": "connecting_element",
                    "role": "connecting_element",
                    "IFC_id": connector.id,
                    "IFC_type": IFCFastTopology._ifc_display_class(connector.type),
                })
                entity_graph_index[connector.id] = graph.AddVertex(
                    dictionary=dictionary,
                    representation=vertex,
                )
                entity_vertex[connector.id] = vertex

                if spatialConnections and Topology.IsInstance(topology, "Topology"):
                    spatial_topologies.append(topology)

        # --------------------------------------------------------------
        # Add semantic edges
        # --------------------------------------------------------------

        # Direct node-to-node semantic relationships are retained only when
        # connecting elements are not requested as intermediate vertices.
        if not viaConnectingElements:
            for node_a, node_b, evidence in direct_node_links:
                if node_a not in entity_graph_index or node_b not in entity_graph_index:
                    continue
                graph.AddEdge(
                    entity_graph_index[node_a],
                    entity_graph_index[node_b],
                    directed=False,
                    dictionary={
                        "type": "adjacency",
                        "relationship_source": "semantic",
                        "relationship_id": evidence["relationship_id"],
                        "relationship_type": evidence["relationship_type"],
                        "ontology_predicate": evidence["ontology_predicate"],
                        "inverse_predicate": evidence["inverse_predicate"],
                    },
                )

        if viaConnectingElements:
            for connector_id, linked_nodes in connector_nodes.items():
                if connector_id not in entity_graph_index:
                    continue
                for node_id, evidence in linked_nodes.items():
                    if node_id not in entity_graph_index:
                        continue
                    graph.AddEdge(
                        entity_graph_index[node_id],
                        entity_graph_index[connector_id],
                        directed=False,
                        dictionary={
                            "type": "adjacency",
                            "relationship_source": "semantic",
                            "relationship_id": evidence["relationship_id"],
                            "relationship_type": evidence["relationship_type"],
                            "ontology_predicate": evidence["ontology_predicate"],
                            "inverse_predicate": evidence["inverse_predicate"],
                        },
                    )

            for (connector_a, connector_b), evidence in connector_links.items():
                if (
                    connector_a not in entity_graph_index
                    or connector_b not in entity_graph_index
                ):
                    continue
                ontology_predicates = sorted({
                    item["ontology_predicate"]
                    for item in evidence
                    if item["ontology_predicate"] is not None
                })
                inverse_predicates = sorted({
                    item["inverse_predicate"]
                    for item in evidence
                    if item["inverse_predicate"] is not None
                })
                graph.AddEdge(
                    entity_graph_index[connector_a],
                    entity_graph_index[connector_b],
                    directed=False,
                    dictionary={
                        "type": "adjacency",
                        "relationship_source": "semantic",
                        "relationship_ids": [
                            item["relationship_id"]
                            for item in evidence
                            if item["relationship_id"] is not None
                        ],
                        "relationship_types": sorted({
                            item["relationship_type"]
                            for item in evidence
                            if item["relationship_type"] is not None
                        }),
                        "ontology_predicates": ontology_predicates,
                        "inverse_predicates": inverse_predicates,
                        "ontology_predicate": (
                            ontology_predicates[0]
                            if len(ontology_predicates) == 1
                            else None
                        ),
                        "inverse_predicate": (
                            inverse_predicates[0]
                            if len(inverse_predicates) == 1
                            else None
                        ),
                    },
                )

        else:
            for connector_id, linked_nodes in connector_nodes.items():
                adjacent_nodes = sorted(
                    node_id
                    for node_id in linked_nodes
                    if node_id in entity_graph_index
                )
                if len(adjacent_nodes) < 2:
                    continue

                connector = connectors[connector_id]
                relationship_ids = sorted({
                    evidence["relationship_id"]
                    for evidence in linked_nodes.values()
                    if evidence["relationship_id"] is not None
                })
                relationship_types = sorted({
                    evidence["relationship_type"]
                    for evidence in linked_nodes.values()
                    if evidence["relationship_type"] is not None
                })
                ontology_predicates = sorted({
                    evidence["ontology_predicate"]
                    for evidence in linked_nodes.values()
                    if evidence["ontology_predicate"] is not None
                })
                inverse_predicates = sorted({
                    evidence["inverse_predicate"]
                    for evidence in linked_nodes.values()
                    if evidence["inverse_predicate"] is not None
                })

                for node_a, node_b in combinations(adjacent_nodes, 2):
                    edge_dictionary = python_dictionary(connector)
                    edge_dictionary.update({
                        "type": "adjacency",
                        "relationship_source": "semantic",
                        "relationship_ids": relationship_ids,
                        "relationship_types": relationship_types,
                        "ontology_predicates": ontology_predicates,
                        "inverse_predicates": inverse_predicates,
                        "ontology_predicate": (
                            ontology_predicates[0]
                            if len(ontology_predicates) == 1
                            else None
                        ),
                        "inverse_predicate": (
                            inverse_predicates[0]
                            if len(inverse_predicates) == 1
                            else None
                        ),
                        "connecting_element_id": connector.id,
                        "connecting_element_type": (
                            IFCFastTopology._ifc_display_class(connector.type)
                        ),
                    })
                    graph.AddEdge(
                        entity_graph_index[node_a],
                        entity_graph_index[node_b],
                        directed=False,
                        dictionary=edge_dictionary,
                    )

        # --------------------------------------------------------------
        # Delegate all spatial work to TGraph.BySpatialRelationships
        # --------------------------------------------------------------

        if spatialConnections and spatial_topologies:
            spatial_graph = TGraph.BySpatialRelationships(
                *spatial_topologies,
                include=spatial_include,
                proximityValues=proximityValues,
                proximityLabels=proximityLabels,
                useShortestDistance=useShortestDistance,
                useInternalVertex=False,
                vertexIDKey="_spatial_index",
                edgeKeyFwd="relFwd",
                edgeKeyBwd="relBwd",
                connectsKey="connects",
                storeBREP=False,
                edgeColorKey="color",
                colorScale="viridis",
                directed=False,
                allowSelfLoops=False,
                exactDisjoint=False,
                maxDisjointPairs=0,
                useBVH=True,
                precomputeAABBs=True,
                mantissa=mantissa,
                tolerance=tolerance,
                silent=silent,
            )

            if isinstance(spatial_graph, TGraph):
                spatial_to_semantic = {}
                spatial_to_ifc = {}

                for vertex_record in TGraph.Vertices(spatial_graph):
                    if not isinstance(vertex_record, dict):
                        continue
                    dictionary = vertex_record.get("dictionary", {})
                    if not isinstance(dictionary, dict):
                        continue
                    ifc_id = dictionary.get("IFC_id")
                    try:
                        ifc_id = int(ifc_id)
                    except Exception:
                        continue
                    spatial_index = vertex_record.get("index")
                    semantic_index = entity_graph_index.get(ifc_id)
                    if semantic_index is not None:
                        spatial_to_semantic[spatial_index] = semantic_index
                        spatial_to_ifc[spatial_index] = ifc_id

                for edge_record in TGraph.Edges(spatial_graph):
                    if not isinstance(edge_record, dict):
                        continue
                    source_spatial_index = edge_record.get("src")
                    destination_spatial_index = edge_record.get("dst")
                    source = spatial_to_semantic.get(source_spatial_index)
                    destination = spatial_to_semantic.get(destination_spatial_index)
                    if source is None or destination is None:
                        continue

                    # Recover IFC identities by spatial-graph vertex index.
                    source_ifc_id = spatial_to_ifc.get(source_spatial_index)
                    destination_ifc_id = spatial_to_ifc.get(destination_spatial_index)
                    if source_ifc_id is None or destination_ifc_id is None:
                        continue

                    source_is_node = source_ifc_id in nodes
                    destination_is_node = destination_ifc_id in nodes
                    source_is_connector = source_ifc_id in connectors
                    destination_is_connector = destination_ifc_id in connectors

                    if viaConnectingElements:
                        # In via mode, selected nodes must never be joined
                        # directly. Keep node-connector and connector-connector
                        # relationships only.
                        if source_is_node and destination_is_node:
                            continue
                        if not (
                            (source_is_node and destination_is_connector)
                            or (source_is_connector and destination_is_node)
                            or (source_is_connector and destination_is_connector)
                        ):
                            continue

                    edge_dictionary = dict(edge_record.get("dictionary", {}))
                    for key in ("index", "src", "dst", "active"):
                        edge_dictionary.pop(key, None)
                    edge_dictionary["type"] = "adjacency"
                    edge_dictionary["relationship_source"] = "spatial"

                    graph.AddEdge(
                        source,
                        destination,
                        directed=bool(edge_record.get("directed", False)),
                        dictionary=edge_dictionary,
                        representation=edge_record.get("representation"),
                    )

        return graph



    @staticmethod
    def AdjacencyGraphByPath(
        path: str,
        nodeTypes: list = None,
        connectingElementTypes: list = None,
        viaConnectingElements: bool = False,
        semanticConnections: bool = True,
        spatialConnections: bool = False,
        spatialRelationshipTypes: list = None,
        proximityValues: list = None,
        proximityLabels: list = None,
        useShortestDistance: bool = False,
        dictionaryMode: str = "Full",
        scale: Optional[float] = None,
        circleSides: int = 24,
        mantissa: int = 6,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """Parses an IFC path once and delegates to IFC.AdjacencyGraph."""
        model = IFC.ModelByPath(path, silent=silent)
        if model is None:
            return None
        return IFC.AdjacencyGraph(
            model,
            nodeTypes=nodeTypes,
            connectingElementTypes=connectingElementTypes,
            viaConnectingElements=viaConnectingElements,
            semanticConnections=semanticConnections,
            spatialConnections=spatialConnections,
            spatialRelationshipTypes=spatialRelationshipTypes,
            proximityValues=proximityValues,
            proximityLabels=proximityLabels,
            useShortestDistance=useShortestDistance,
            dictionaryMode=dictionaryMode,
            scale=scale,
            circleSides=circleSides,
            mantissa=mantissa,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def DoorSpaceCardinalityReport(file,
                                   connectorTypes: list = None,
                                   includeOpenings: bool = True,
                                   includeWindows: bool = False,
                                   includeZeroSpaceConnectors: bool = True,
                                   highCardinalityThreshold: int = 2,
                                   silent: bool = False):
        """
        Returns a diagnostic report of door/opening-to-space cardinalities in an IFC file.

        The method inspects IfcRelSpaceBoundary relationships to determine how many
        IfcSpace entities are associated with each connector element. It also uses
        IfcRelFillsElement to resolve IfcOpeningElement entities to their filling
        elements, usually IfcDoor or IfcWindow.

        A correctly exported door connecting two rooms is normally expected to have
        a space_count of 2. Doors with one related space may indicate an external
        door, incomplete space boundaries, or an export issue. Doors with more than
        two related spaces are usually suspicious and are flagged as high_cardinality.

        Parameters
        ----------
        file : dict, str, or ifcopenshell.file-like object
            The input IFC source.
        connectorTypes : list , optional
            IFC connector types to include. If None, defaults to IfcDoor and,
            optionally, IfcOpeningElement and IfcWindow depending on the other
            parameters. Default is None.
        includeOpenings : bool , optional
            If set to True, unresolved IfcOpeningElement entities are included in
            the report. Default is True.
        includeWindows : bool , optional
            If set to True, IfcWindow and IfcWindowStandardCase are included.
            Default is False.
        includeZeroSpaceConnectors : bool , optional
            If set to True, connector elements found through IfcRelFillsElement are
            included even if no related IfcSpace was found. Default is True.
        highCardinalityThreshold : int , optional
            Cardinalities above this number are labelled high_cardinality.
            Default is 2.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default is False.

        Returns
        -------
        list
            A list of dictionaries. Each dictionary reports one connector element and
            the IfcSpace entities associated with it.
        """

        def _normalise_type(value):
            if value is None:
                return None
            value = str(value).strip().upper()
            return value if value else None

        def _normalise_type_set(values):
            if not values:
                return set()
            return set([_normalise_type(v) for v in values if _normalise_type(v)])

        def _display_type(ifc_type):
            return IFCFastTopology._ifc_display_class(ifc_type)

        def _root_attr(entity, index):
            try:
                return IFCFastTopology._root_attr(entity, index)
            except Exception:
                return None

        def _refs(value):
            try:
                return IFCFastTopology._refs_in_value(value)
            except Exception:
                return []

        def _entity_from_ref(ref):
            try:
                return IFCFastTopology._entity_from_ref(ref, entities)
            except Exception:
                return None

        def _entity_key(entity):
            if entity is None:
                return None
            gid = _root_attr(entity, 0)
            if gid not in [None, "", "*"]:
                return str(gid)
            return f"#{entity.id}"

        def _entity_name(entity):
            name = _root_attr(entity, 2)
            return name if name not in [None, "", "*"] else None

        def _entity_row(entity):
            return {
                "id": entity.id if entity is not None else None,
                "key": f"#{entity.id}" if entity is not None else None,
                "global_id": _root_attr(entity, 0) if entity is not None else None,
                "type": _display_type(entity.type) if entity is not None else None,
                "name": _entity_name(entity) if entity is not None else None,
            }

        def _status(space_count):
            if space_count <= 0:
                return "no_space_boundary"
            if space_count == 1:
                return "single_space"
            if space_count <= highCardinalityThreshold:
                return "ok"
            return "high_cardinality"

        # --------------------------------------------------------------
        # Parse IFC once.
        # --------------------------------------------------------------

        try:
            entities = IFC.Entities(file, silent=silent)
        except Exception:
            try:
                entities = IFC._entities_from_input(file, silent=silent)
            except Exception:
                entities = None

        if entities is None or not isinstance(entities, dict):
            if not silent:
                print("IFC.DoorSpaceCardinalityReport - Error: Could not read or parse the input IFC file. Returning None.")
            return None

        # --------------------------------------------------------------
        # Decide connector types.
        # --------------------------------------------------------------

        if connectorTypes is None:
            connectorTypes = ["IFCDOOR", "IFCDOORSTANDARDCASE"]
            if includeOpenings:
                connectorTypes += ["IFCOPENINGELEMENT"]
            if includeWindows:
                connectorTypes += ["IFCWINDOW", "IFCWINDOWSTANDARDCASE"]

        connector_type_set = _normalise_type_set(connectorTypes)

        boundary_types = {
            "IFCRELSPACEBOUNDARY",
            "IFCRELSPACEBOUNDARY1STLEVEL",
            "IFCRELSPACEBOUNDARY2NDLEVEL",
        }

        # --------------------------------------------------------------
        # Resolve opening <-> filling element relationships.
        #
        # IfcRelFillsElement:
        #   args[4] = RelatingOpeningElement
        #   args[5] = RelatedBuildingElement
        # --------------------------------------------------------------

        opening_to_fillings = {}
        filling_to_openings = {}

        for rel in entities.values():
            if _normalise_type(rel.type) != "IFCRELFILLSELEMENT":
                continue
            if len(rel.args) <= 5:
                continue

            opening_refs = _refs(rel.args[4])
            filling_refs = _refs(rel.args[5])

            for opening_ref in opening_refs:
                opening = _entity_from_ref(opening_ref)
                if opening is None:
                    continue

                for filling_ref in filling_refs:
                    filling = _entity_from_ref(filling_ref)
                    if filling is None:
                        continue

                    opening_to_fillings.setdefault(opening.id, [])
                    filling_to_openings.setdefault(filling.id, [])

                    if filling.id not in [f.id for f in opening_to_fillings[opening.id]]:
                        opening_to_fillings[opening.id].append(filling)

                    if opening.id not in [o.id for o in filling_to_openings[filling.id]]:
                        filling_to_openings[filling.id].append(opening)

        # --------------------------------------------------------------
        # Initialise connector records from entities and fill relationships.
        # --------------------------------------------------------------

        connector_records = {}

        def _ensure_record(connector):
            if connector is None:
                return None

            connector_type = _normalise_type(connector.type)

            if connector_type_set and connector_type not in connector_type_set:
                return None

            key = _entity_key(connector)
            if key is None:
                return None

            if key not in connector_records:
                connector_records[key] = {
                    "connector": connector,
                    "spaces": {},
                    "space_boundary_ids": set(),
                    "space_boundary_keys": set(),
                    "opening_elements": {},
                    "filling_elements": {},
                    "raw_boundary_elements": {},
                }

            return connector_records[key]

        for entity in entities.values():
            entity_type = _normalise_type(entity.type)
            if connector_type_set and entity_type in connector_type_set:
                _ensure_record(entity)

        for opening_id, fillings in opening_to_fillings.items():
            opening = entities.get(opening_id)
            if opening is not None:
                opening_record = _ensure_record(opening)
                if opening_record is not None:
                    for filling in fillings:
                        opening_record["filling_elements"][_entity_key(filling)] = filling

            for filling in fillings:
                filling_record = _ensure_record(filling)
                if filling_record is not None and opening is not None:
                    filling_record["opening_elements"][_entity_key(opening)] = opening

        # --------------------------------------------------------------
        # Traverse IfcRelSpaceBoundary.
        #
        # IfcRelSpaceBoundary:
        #   args[4] = RelatingSpace
        #   args[5] = RelatedBuildingElement
        # --------------------------------------------------------------

        for rel in entities.values():
            rel_type = _normalise_type(rel.type)

            if rel_type not in boundary_types:
                continue
            if len(rel.args) <= 5:
                continue

            space_refs = _refs(rel.args[4])
            element_refs = _refs(rel.args[5])

            if len(space_refs) < 1 or len(element_refs) < 1:
                continue

            spaces = []
            for space_ref in space_refs:
                space = _entity_from_ref(space_ref)
                if space is not None and _normalise_type(space.type) == "IFCSPACE":
                    spaces.append(space)

            if len(spaces) < 1:
                continue

            for element_ref in element_refs:
                element = _entity_from_ref(element_ref)
                if element is None:
                    continue

                # The raw boundary element may be an opening, door, wall, etc.
                possible_connectors = []

                if _normalise_type(element.type) == "IFCOPENINGELEMENT":
                    fillings = opening_to_fillings.get(element.id, [])
                    if fillings:
                        possible_connectors.extend(fillings)
                    if includeOpenings:
                        possible_connectors.append(element)
                else:
                    possible_connectors.append(element)

                    # If this element itself has related openings, keep them as metadata.
                    for opening in filling_to_openings.get(element.id, []):
                        if includeOpenings:
                            possible_connectors.append(opening)

                for connector in possible_connectors:
                    record = _ensure_record(connector)
                    if record is None:
                        continue

                    record["raw_boundary_elements"][_entity_key(element)] = element
                    record["space_boundary_ids"].add(rel.id)
                    record["space_boundary_keys"].add(f"#{rel.id}")

                    if _normalise_type(element.type) == "IFCOPENINGELEMENT" and connector.id != element.id:
                        record["opening_elements"][_entity_key(element)] = element

                    if _normalise_type(connector.type) == "IFCOPENINGELEMENT":
                        for filling in opening_to_fillings.get(connector.id, []):
                            record["filling_elements"][_entity_key(filling)] = filling

                    for space in spaces:
                        record["spaces"][_entity_key(space)] = space

        # --------------------------------------------------------------
        # Build report rows.
        # --------------------------------------------------------------

        rows = []

        for connector_key in sorted(connector_records.keys()):
            record = connector_records[connector_key]
            connector = record["connector"]

            spaces = list(record["spaces"].values())
            spaces.sort(key=lambda e: e.id)

            if len(spaces) == 0 and not includeZeroSpaceConnectors:
                continue

            openings = list(record["opening_elements"].values())
            openings.sort(key=lambda e: e.id)

            fillings = list(record["filling_elements"].values())
            fillings.sort(key=lambda e: e.id)

            raw_boundary_elements = list(record["raw_boundary_elements"].values())
            raw_boundary_elements.sort(key=lambda e: e.id)

            space_count = len(spaces)

            row = {
                "connector_id": connector.id,
                "connector_key": f"#{connector.id}",
                "connector_global_id": _root_attr(connector, 0),
                "connector_type": _display_type(connector.type),
                "connector_name": _entity_name(connector),

                "space_count": space_count,
                "status": _status(space_count),

                "space_ids": [s.id for s in spaces],
                "space_keys": [f"#{s.id}" for s in spaces],
                "space_global_ids": [_root_attr(s, 0) for s in spaces],
                "space_names": [_entity_name(s) for s in spaces],
                "spaces": [_entity_row(s) for s in spaces],

                "opening_ids": [o.id for o in openings],
                "opening_keys": [f"#{o.id}" for o in openings],
                "opening_global_ids": [_root_attr(o, 0) for o in openings],
                "opening_names": [_entity_name(o) for o in openings],

                "filling_ids": [f.id for f in fillings],
                "filling_keys": [f"#{f.id}" for f in fillings],
                "filling_global_ids": [_root_attr(f, 0) for f in fillings],
                "filling_names": [_entity_name(f) for f in fillings],

                "raw_boundary_element_ids": [e.id for e in raw_boundary_elements],
                "raw_boundary_element_keys": [f"#{e.id}" for e in raw_boundary_elements],
                "raw_boundary_element_types": [_display_type(e.type) for e in raw_boundary_elements],

                "space_boundary_count": len(record["space_boundary_ids"]),
                "space_boundary_ids": sorted(list(record["space_boundary_ids"])),
                "space_boundary_keys": sorted(list(record["space_boundary_keys"])),
            }

            rows.append(row)

        return rows


    @staticmethod
    def ElementTypes(file, includeCounts: bool = False, silent: bool = False):
        """Returns the IFC element/entity types found in the input IFC file, sorted alphabetically."""
        entities = IFC._entities_from_input(file, silent=silent)
        if entities is None:
            if not silent:
                print("IFC.ElementTypes - Error: Could not read the input IFC file. Returning None.")
            return None
        type_counts = {}
        for element in entities.values():
            element_type = IFC._display_type(element.type)
            type_counts[element_type] = type_counts.get(element_type, 0) + 1
        if includeCounts:
            return [{"type": key, "count": type_counts[key]} for key in sorted(type_counts.keys(), key=lambda x: x.lower())]
        return sorted(type_counts.keys(), key=lambda x: x.lower())

    @staticmethod
    def RelationshipTypes(file, includeCounts: bool = False, silent: bool = False):
        """Returns the IFC relationship entity types found in the input IFC file, sorted alphabetically."""
        entities = IFC._entities_from_input(file, silent=silent)
        if entities is None:
            if not silent:
                print("IFC.RelationshipTypes - Error: Could not read the input IFC file. Returning None.")
            return None
        type_counts = {}
        for element in entities.values():
            element_type = element.is_a()
            if element_type.lower().startswith("ifcrel"):
                type_counts[element_type] = type_counts.get(element_type, 0) + 1
        if includeCounts:
            return [{"type": key, "count": type_counts[key]} for key in sorted(type_counts.keys(), key=lambda x: x.lower())]
        return sorted(type_counts.keys(), key=lambda x: x.lower())

    @staticmethod
    def RelationshipTypesByGlobalId(file, globalId: str, includeCounts: bool = False, includeRelationshipIds: bool = False, silent: bool = False):
        """Returns the IFC relationship entity types associated with the IFC element identified by the input GlobalId."""
        if not isinstance(globalId, str) or len(globalId.strip()) < 1:
            if not silent:
                print("IFC.RelationshipTypesByGlobalId - Error: The input globalId parameter is not a valid string. Returning None.")
            return None
        entities = IFC._entities_from_input(file, silent=silent)
        if entities is None:
            if not silent:
                print("IFC.RelationshipTypesByGlobalId - Error: Could not read the input IFC file. Returning None.")
            return None
        target = None
        gid = globalId.strip()
        for entity in entities.values():
            if IFCFastTopology._root_attr(entity, 0) == gid:
                target = entity
                break
        if target is None:
            if not silent:
                print(f"IFC.RelationshipTypesByGlobalId - Error: Could not find an IFC element with GlobalId '{globalId}'. Returning None.")
            return None
        target_ref = ("REF", target.id)
        relationship_data = {}
        for entity in entities.values():
            rel_type = IFC._display_type(entity.type)
            if not rel_type.startswith("IfcRel") or not IFC._value_contains_ref(entity.args, target_ref):
                continue
            relationship_data.setdefault(rel_type, {"count": 0, "globalIds": []})
            relationship_data[rel_type]["count"] += 1
            if includeRelationshipIds:
                rel_gid = IFCFastTopology._root_attr(entity, 0)
                if rel_gid:
                    relationship_data[rel_type]["globalIds"].append(rel_gid)
        sorted_types = sorted(relationship_data.keys(), key=lambda x: x.lower())
        if includeRelationshipIds:
            return [{"type": rel_type, "count": relationship_data[rel_type]["count"], "globalIds": sorted(relationship_data[rel_type]["globalIds"], key=lambda x: x.lower())} for rel_type in sorted_types]
        if includeCounts:
            return [{"type": rel_type, "count": relationship_data[rel_type]["count"]} for rel_type in sorted_types]
        return sorted_types


    @staticmethod
    def RelationshipPredicateByIFCClass(ifcClass: str, defaultValue: Any = None):
        """
        Returns semantic predicate metadata for an IFC relationship class.

        Returns
        -------
        dict
            A dictionary containing ``ontology_predicate`` and, when known,
            ``inverse_predicate`` plus a normalized ``relationship`` label.
        """
        return IFCFastTopology._relationship_predicate_by_ifc_class(ifcClass, defaultValue=defaultValue)

    @staticmethod
    def OntologyClassByIFCClass(ifcClass: str, defaultValue: Any = "top:Element"):
        """Returns the TopologicPy ontology class for an IFC class."""
        return IFCFastTopology._ontology_class_by_ifc_class(ifcClass, defaultValue=defaultValue)

    @staticmethod
    def BrickClassByIFCClass(ifcClass: str, predefinedType: str = None, objectType: str = None, metadata: dict = None, defaultValue: Any = None):
        """Returns the closest Brick class for an IFC MEP class."""
        return IFCFastTopology._brick_class_by_ifc_class(
            ifcClass,
            predefinedType=predefinedType,
            objectType=objectType,
            metadata=metadata,
            defaultValue=defaultValue,
        )

    @staticmethod
    def BrickMappingTable(includeGeneric: bool = True, includeKeywordHints: bool = False):
        """Returns the curated IFC-to-Brick mapping table used by the IFC importer."""
        maps = IFCFastTopology._ifc_to_brick_maps()
        result = dict(maps["direct"])
        if includeGeneric:
            result.update(maps["generic"])
        if includeKeywordHints:
            result["__keyword_hints__"] = dict(maps["keyword"])
        return dict(sorted(result.items(), key=lambda item: item[0]))

    @staticmethod
    def ValidateBrickMappings(brickTTLPath: str = None, includeGeneric: bool = True, silent: bool = False):
        """
        Validates the mapped Brick classes against a Brick TTL/RDF file when supplied.

        If brickTTLPath is omitted or RDFLib is unavailable, this method still
        returns the unique mapped Brick terms but marks ontology validation as not run.
        """
        table = IFC.BrickMappingTable(includeGeneric=includeGeneric, includeKeywordHints=False)
        classes = sorted(set(v for v in table.values() if isinstance(v, str) and v.startswith("brick:")))
        result = {
            "mapping_count": len(table),
            "brick_class_count": len(classes),
            "brick_classes": classes,
            "checked_against_ttl": False,
            "valid": None,
            "missing": [],
        }
        if not brickTTLPath:
            return result
        if not os.path.exists(brickTTLPath):
            if not silent:
                print("IFC.ValidateBrickMappings - Warning: brickTTLPath does not exist. Validation skipped.")
            return result
        try:
            import rdflib
            from rdflib import URIRef
            g = rdflib.Graph()
            g.parse(brickTTLPath)
            base = "https://brickschema.org/schema/Brick#"
            missing = []
            for cls in classes:
                uri = URIRef(base + cls.split(":", 1)[1])
                if (uri, None, None) not in g and (None, None, uri) not in g:
                    missing.append(cls)
            result["checked_against_ttl"] = True
            result["missing"] = missing
            result["valid"] = len(missing) == 0
            return result
        except Exception as exc:
            if not silent:
                print(f"IFC.ValidateBrickMappings - Warning: validation failed: {exc}")
            return result



    @staticmethod
    def SemanticRelationshipsByGraph(
        model,
        graph,
        annotateGraph: bool = True,
        silent: bool = False,
    ) -> dict:
        """
        Creates missing in-memory IFC semantic relationship entities from an
        IFC adjacency TGraph.

        The input graph and IFCModel must refer to the same in-memory model.
        Each participating graph vertex must contain an ``IFC_id`` referring to
        an entity in that model. Existing IFC relationships are detected and are
        not duplicated.

        The method uses the following conservative mapping:

        - IfcSpace to non-space element -> IfcRelSpaceBoundary
        - IfcDistributionPort to IfcDistributionPort -> IfcRelConnectsPorts
        - IfcDistributionPort to element -> IfcRelConnectsPortToElement
        - element to element -> IfcRelConnectsElements

        Direct space-to-space relationships are not guessed. When a collapsed
        graph edge contains ``connecting_element_id``, ``connector_id``, or
        ``opening_id``, the method instead creates a space-to-connecting-element
        relationship for each endpoint.

        This method modifies only the returned in-memory entity dictionary. It
        does not write an IFC STEP file. IFC export support can subsequently
        serialise the returned ``entities`` dictionary.

        Parameters
        ----------
        model : IFCModel
            The mutable in-memory IFC model that owns the graph entities.
        graph : topologicpy.TGraph
            The input IFC adjacency TGraph. Its vertex dictionaries must contain
            valid ``IFC_id`` values.
        annotateGraph : bool , optional
            If set to True, graph-edge dictionaries are annotated with the IFC
            relationship ids, GlobalIds, and classes that were created or
            matched. The graph dictionary is also updated with a summary.
            Default is True.
        silent : bool , optional
            If set to True, error and warning messages are suppressed. Default
            is False.

        Returns
        -------
        dict
            A dictionary containing:

            - ``graph``: the optionally annotated input graph;
            - ``entities``: the parsed IFC entities plus inferred relationships;
            - ``relationshipEntities``: newly created IFCFastEntity objects;
            - ``addedRelationships``: readable records for created relationships;
            - ``existingRelationships``: graph candidates already represented in IFC;
            - ``skippedEdges``: graph edges that could not safely map to IFC;
            - ``summary``: counts by result and IFC relationship class.
        """
        import os
        import uuid

        from topologicpy.TGraph import TGraph

        method_name = "IFC.SemanticRelationshipsByGraph"

        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            if not silent:
                print(f"{method_name} - Error: Invalid IFCModel. Returning None.")
            return None

        if not isinstance(graph, TGraph):
            if not silent:
                print(
                    f"{method_name} - Error: The input graph is not a TGraph. "
                    "Returning None."
                )
            return None

        if not isinstance(annotateGraph, bool):
            if not silent:
                print(
                    f"{method_name} - Error: annotateGraph must be a boolean. "
                    "Returning None."
                )
            return None

        graph_dictionary = TGraph.Dictionary(graph)
        graph_model_id = graph_dictionary.get("IFC_model_id")
        graph_revision = graph_dictionary.get("IFC_model_revision")
        if graph_model_id not in (None, model.modelId):
            if not silent:
                print(
                    f"{method_name} - Error: The graph belongs to a different "
                    "IFCModel. Returning None."
                )
            return None
        if graph_revision is not None:
            try:
                graph_revision = int(graph_revision)
            except Exception:
                graph_revision = None
        if graph_revision is not None and graph_revision != model.revision:
            if not silent:
                print(
                    f"{method_name} - Error: The graph was created from model "
                    f"revision {graph_revision}, but the model is revision "
                    f"{model.revision}. Returning None."
                )
            return None

        source = model.sourcePath or f"IFCModel:{model.modelId}"
        entities = model.entities

        vertices = TGraph.Vertices(
            graph,
            asTopologic=False,
            active = True,
            silent=True,
        )
        edges = TGraph.Edges(
            graph,
            asTopologic=False,
            active=True,
            silent=True,
        )

        vertex_ifc_id = {}
        for vertex in vertices:
            if not isinstance(vertex, dict):
                continue
            index = vertex.get("index")
            dictionary = vertex.get("dictionary", {})
            if not isinstance(index, int) or not isinstance(dictionary, dict):
                continue
            try:
                ifc_id = int(dictionary.get("IFC_id"))
            except Exception:
                continue
            if ifc_id in entities:
                vertex_ifc_id[index] = ifc_id

        if not vertex_ifc_id:
            if not silent:
                print(
                    f"{method_name} - Error: No graph vertices contain valid IFC_id "
                    "values. Returning None."
                )
            return None

        def references(value):
            return [
                int(reference[1])
                for reference in IFCFastTopology._refs_in_value(value)
                if (
                    isinstance(reference, tuple)
                    and len(reference) == 2
                    and reference[0] == "REF"
                )
            ]

        def first_reference(value):
            values = references(value)
            return values[0] if values else None

        def entity_ref(entity_id):
            return ("REF", int(entity_id))

        def owner_history_ref(*candidate_entities):
            for entity in candidate_entities:
                args = getattr(entity, "args", None)
                if isinstance(args, list) and len(args) > 1:
                    owner_id = first_reference(args[1])
                    if owner_id is not None:
                        return entity_ref(owner_id)
            for entity in entities.values():
                if entity.type == "IFCOWNERHISTORY":
                    return entity_ref(entity.id)
            return None

        ifc_guid_alphabet = (
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"
        )

        def compressed_guid(key):
            value = uuid.uuid5(uuid.NAMESPACE_URL, key).int
            characters = []
            for _ in range(22):
                characters.append(ifc_guid_alphabet[value & 63])
                value >>= 6
            return "".join(reversed(characters))

        def normalised_pair(entity_a_id, entity_b_id):
            return tuple(sorted((int(entity_a_id), int(entity_b_id))))

        def boundary_signature(space_id, element_id):
            return ("SPACE_BOUNDARY", int(space_id), int(element_id))

        def port_signature(port_a_id, port_b_id):
            a, b = normalised_pair(port_a_id, port_b_id)
            return ("PORT_CONNECTION", a, b)

        def port_element_signature(port_id, element_id):
            return ("PORT_TO_ELEMENT", int(port_id), int(element_id))

        def element_signature(element_a_id, element_b_id):
            a, b = normalised_pair(element_a_id, element_b_id)
            return ("ELEMENT_CONNECTION", a, b)

        existing_signatures = {}

        boundary_types = {
            "IFCRELSPACEBOUNDARY",
            "IFCRELSPACEBOUNDARY1STLEVEL",
            "IFCRELSPACEBOUNDARY2NDLEVEL",
        }
        element_connection_types = {
            "IFCRELCONNECTSELEMENTS",
            "IFCRELCONNECTSPATHELEMENTS",
            "IFCRELCONNECTSWITHREALIZINGELEMENTS",
        }

        for relationship in entities.values():
            relationship_type = relationship.type
            args = relationship.args if isinstance(relationship.args, list) else []
            signature = None

            if relationship_type in boundary_types and len(args) > 5:
                space_id = first_reference(args[4])
                element_id = first_reference(args[5])
                if space_id is not None and element_id is not None:
                    signature = boundary_signature(space_id, element_id)

            elif relationship_type == "IFCRELCONNECTSPORTS" and len(args) > 5:
                port_a_id = first_reference(args[4])
                port_b_id = first_reference(args[5])
                if port_a_id is not None and port_b_id is not None:
                    signature = port_signature(port_a_id, port_b_id)

            elif (
                relationship_type == "IFCRELCONNECTSPORTTOELEMENT"
                and len(args) > 5
            ):
                port_id = first_reference(args[4])
                element_id = first_reference(args[5])
                if port_id is not None and element_id is not None:
                    signature = port_element_signature(port_id, element_id)

            elif relationship_type in element_connection_types and len(args) > 6:
                element_a_id = first_reference(args[5])
                element_b_id = first_reference(args[6])
                if element_a_id is not None and element_b_id is not None:
                    signature = element_signature(element_a_id, element_b_id)

            if signature is not None:
                existing_signatures.setdefault(signature, []).append(relationship)

        spatial_structure_types = {
            "IFCPROJECT",
            "IFCSITE",
            "IFCBUILDING",
            "IFCBUILDINGSTOREY",
            "IFCSPATIALZONE",
            "IFCZONE",
            "IFCSYSTEM",
        }

        def relationship_spec(entity_a, entity_b, directed=False):
            if entity_a is None or entity_b is None:
                return None, "missing IFC endpoint"
            if entity_a.id == entity_b.id:
                return None, "self relationship"

            type_a = entity_a.type
            type_b = entity_b.type
            a_is_space = type_a == "IFCSPACE"
            b_is_space = type_b == "IFCSPACE"
            a_is_port = type_a == "IFCDISTRIBUTIONPORT"
            b_is_port = type_b == "IFCDISTRIBUTIONPORT"

            if a_is_space and b_is_space:
                return None, "direct IfcSpace-to-IfcSpace relationship is unsupported"

            if a_is_space or b_is_space:
                space = entity_a if a_is_space else entity_b
                element = entity_b if a_is_space else entity_a
                if element.type in spatial_structure_types:
                    return None, "IfcRelSpaceBoundary requires a related element"
                return {
                    "type": "IFCRELSPACEBOUNDARY",
                    "signature": boundary_signature(space.id, element.id),
                    "entity_a": space,
                    "entity_b": element,
                }, None

            if a_is_port and b_is_port:
                port_a, port_b = entity_a, entity_b
                if not directed and port_a.id > port_b.id:
                    port_a, port_b = port_b, port_a
                return {
                    "type": "IFCRELCONNECTSPORTS",
                    "signature": port_signature(port_a.id, port_b.id),
                    "entity_a": port_a,
                    "entity_b": port_b,
                }, None

            if a_is_port or b_is_port:
                port = entity_a if a_is_port else entity_b
                element = entity_b if a_is_port else entity_a
                if element.type in spatial_structure_types:
                    return None, "IfcRelConnectsPortToElement requires an element"
                return {
                    "type": "IFCRELCONNECTSPORTTOELEMENT",
                    "signature": port_element_signature(port.id, element.id),
                    "entity_a": port,
                    "entity_b": element,
                }, None

            if type_a in spatial_structure_types or type_b in spatial_structure_types:
                return None, "IfcRelConnectsElements does not connect spatial structure entities"

            element_a, element_b = entity_a, entity_b
            if not directed and element_a.id > element_b.id:
                element_a, element_b = element_b, element_a
            return {
                "type": "IFCRELCONNECTSELEMENTS",
                "signature": element_signature(element_a.id, element_b.id),
                "entity_a": element_a,
                "entity_b": element_b,
            }, None

        def relationship_arguments(spec, edge_dictionary):
            relationship_type = spec["type"]
            entity_a = spec["entity_a"]
            entity_b = spec["entity_b"]
            signature = spec["signature"]

            global_id = compressed_guid(
                source + "|" + "|".join(str(value) for value in signature)
            )
            owner_history = owner_history_ref(entity_a, entity_b)

            evidence = (
                edge_dictionary.get("relFwd")
                or edge_dictionary.get("relationship_type")
                or edge_dictionary.get("relationship_source")
                or "graph adjacency"
            )
            name = "TopologicPy inferred relationship"
            description = f"Inferred from {evidence}"

            if relationship_type == "IFCRELSPACEBOUNDARY":
                return global_id, [
                    global_id,
                    owner_history,
                    name,
                    description,
                    entity_ref(entity_a.id),
                    entity_ref(entity_b.id),
                    None,
                    "PHYSICAL",
                    "INTERNAL",
                ]

            if relationship_type == "IFCRELCONNECTSPORTS":
                return global_id, [
                    global_id,
                    owner_history,
                    name,
                    description,
                    entity_ref(entity_a.id),
                    entity_ref(entity_b.id),
                    None,
                ]

            if relationship_type == "IFCRELCONNECTSPORTTOELEMENT":
                return global_id, [
                    global_id,
                    owner_history,
                    name,
                    description,
                    entity_ref(entity_a.id),
                    entity_ref(entity_b.id),
                ]

            return global_id, [
                global_id,
                owner_history,
                name,
                description,
                None,
                entity_ref(entity_a.id),
                entity_ref(entity_b.id),
            ]

        next_entity_id = model.nextEntityId
        relationship_entities = []
        added_relationships = []
        existing_relationships = []
        skipped_edges = []
        created_signatures = {}
        edge_annotations = {}

        for edge in edges:
            if not isinstance(edge, dict):
                continue

            edge_index = edge.get("index")
            edge_dictionary = edge.get("dictionary", {})
            if not isinstance(edge_dictionary, dict):
                edge_dictionary = {}

            relation_values = []
            for key in (
                "relFwd",
                "relBwd",
                "relationship_type",
                "relationship_types",
            ):
                value = edge_dictionary.get(key)
                if isinstance(value, list):
                    relation_values.extend(value)
                elif value is not None:
                    relation_values.append(value)

            if any(str(value).strip().lower() == "disjoint" for value in relation_values):
                skipped_edges.append({
                    "edge_index": edge_index,
                    "reason": "disjoint spatial relationship",
                })
                continue

            source_ifc_id = vertex_ifc_id.get(edge.get("src"))
            destination_ifc_id = vertex_ifc_id.get(edge.get("dst"))

            if source_ifc_id is None or destination_ifc_id is None:
                skipped_edges.append({
                    "edge_index": edge_index,
                    "reason": "one or both graph endpoints lack a valid IFC_id",
                })
                continue

            candidate_pairs = []
            connector_id = None
            for key in (
                "connecting_element_id",
                "connector_id",
                "opening_id",
            ):
                try:
                    value = edge_dictionary.get(key)
                    if value is not None:
                        value = int(value)
                    if value in entities:
                        connector_id = value
                        break
                except Exception:
                    continue

            source_entity = entities.get(source_ifc_id)
            destination_entity = entities.get(destination_ifc_id)

            if (
                source_entity is not None
                and destination_entity is not None
                and source_entity.type == "IFCSPACE"
                and destination_entity.type == "IFCSPACE"
                and connector_id is not None
            ):
                candidate_pairs.extend([
                    (source_ifc_id, connector_id),
                    (destination_ifc_id, connector_id),
                ])
            else:
                candidate_pairs.append((source_ifc_id, destination_ifc_id))

            edge_created = []
            edge_existing = []

            for entity_a_id, entity_b_id in candidate_pairs:
                entity_a = entities.get(entity_a_id)
                entity_b = entities.get(entity_b_id)
                spec, reason = relationship_spec(
                    entity_a,
                    entity_b,
                    directed=bool(edge.get("directed", False)),
                )

                if spec is None:
                    skipped_edges.append({
                        "edge_index": edge_index,
                        "source_ifc_id": entity_a_id,
                        "destination_ifc_id": entity_b_id,
                        "reason": reason,
                    })
                    continue

                signature = spec["signature"]
                matched = existing_signatures.get(signature, [])
                if matched:
                    records = []
                    for relationship in matched:
                        record = {
                            "edge_index": edge_index,
                            "relationship_id": relationship.id,
                            "global_id": IFCFastTopology._root_attr(
                                relationship,
                                0,
                            ),
                            "relationship_type": (
                                IFCFastTopology._ifc_display_class(
                                    relationship.type
                                )
                            ),
                            "source_ifc_id": spec["entity_a"].id,
                            "destination_ifc_id": spec["entity_b"].id,
                        }
                        existing_relationships.append(record)
                        records.append(record)
                    edge_existing.extend(records)
                    continue

                if signature in created_signatures:
                    relationship = created_signatures[signature]
                    record = {
                        "edge_index": edge_index,
                        "relationship_id": relationship.id,
                        "global_id": IFCFastTopology._root_attr(relationship, 0),
                        "relationship_type": IFCFastTopology._ifc_display_class(
                            relationship.type
                        ),
                        "source_ifc_id": spec["entity_a"].id,
                        "destination_ifc_id": spec["entity_b"].id,
                    }
                    existing_relationships.append(record)
                    edge_existing.append(record)
                    continue

                global_id, args = relationship_arguments(spec, edge_dictionary)
                relationship = IFCFastEntity(
                    id=next_entity_id,
                    type=spec["type"],
                    args=args,
                )
                next_entity_id += 1

                entities[relationship.id] = relationship
                relationship_entities.append(relationship)
                created_signatures[signature] = relationship
                existing_signatures.setdefault(signature, []).append(relationship)

                record = {
                    "edge_index": edge_index,
                    "relationship_id": relationship.id,
                    "global_id": global_id,
                    "relationship_type": IFCFastTopology._ifc_display_class(
                        relationship.type
                    ),
                    "source_ifc_id": spec["entity_a"].id,
                    "source_ifc_type": IFCFastTopology._ifc_display_class(
                        spec["entity_a"].type
                    ),
                    "destination_ifc_id": spec["entity_b"].id,
                    "destination_ifc_type": IFCFastTopology._ifc_display_class(
                        spec["entity_b"].type
                    ),
                    "relationship_source": edge_dictionary.get(
                        "relationship_source"
                    ),
                    "spatial_relationship": edge_dictionary.get("relFwd"),
                }
                added_relationships.append(record)
                edge_created.append(record)

            if edge_created or edge_existing:
                edge_annotations[edge_index] = {
                    "created": edge_created,
                    "existing": edge_existing,
                }

        if annotateGraph:
            for edge_index, annotation in edge_annotations.items():
                if not isinstance(edge_index, int):
                    continue
                edge_record = next(
                    (
                        item
                        for item in edges
                        if isinstance(item, dict)
                        and item.get("index") == edge_index
                    ),
                    None,
                )
                if edge_record is None:
                    continue
                dictionary = dict(edge_record.get("dictionary", {}))

                created = annotation["created"]
                existing = annotation["existing"]
                all_records = created + existing

                dictionary["IFC_semantic_relationship_status"] = (
                    "created" if created else "existing"
                )
                dictionary["IFC_semantic_relationship_ids"] = [
                    record["relationship_id"] for record in all_records
                ]
                dictionary["IFC_semantic_relationship_global_ids"] = [
                    record["global_id"] for record in all_records
                ]
                dictionary["IFC_semantic_relationship_types"] = [
                    record["relationship_type"] for record in all_records
                ]
                graph.SetEdgeDictionary(edge_index, dictionary)

            graph_dictionary = TGraph.Dictionary(graph)
            graph_dictionary.update({
                "inferredIFCRelationships": True,
                "inferredIFCRelationshipCount": len(relationship_entities),
                "matchedExistingIFCRelationshipCount": len(
                    existing_relationships
                ),
                "skippedIFCEdgeCount": len(skipped_edges),
            })
            graph.SetDictionary(graph_dictionary)

        if relationship_entities:
            model.nextEntityId = next_entity_id
            IFC._mark_model_modified(model, geometry=False)
            if annotateGraph:
                graph_dictionary = TGraph.Dictionary(graph)
                graph_dictionary["IFC_model_id"] = model.modelId
                graph_dictionary["IFC_model_revision"] = model.revision
                graph.SetDictionary(graph_dictionary)

        counts_by_type = {}
        for relationship in relationship_entities:
            display_type = IFCFastTopology._ifc_display_class(relationship.type)
            counts_by_type[display_type] = counts_by_type.get(display_type, 0) + 1

        summary = {
            "source": model.sourcePath,
            "IFC_model_id": model.modelId,
            "IFC_model_revision": model.revision,
            "graph_vertex_count": len(vertices),
            "graph_edge_count": len(edges),
            "created_relationship_count": len(relationship_entities),
            "matched_existing_relationship_count": len(existing_relationships),
            "skipped_edge_count": len(skipped_edges),
            "created_by_type": counts_by_type,
        }

        if not silent:
            print(
                f"{method_name} - Created {len(relationship_entities)} IFC "
                f"relationship entities; matched {len(existing_relationships)} "
                f"existing relationships; skipped {len(skipped_edges)} edges."
            )

        return {
            "model": model,
            "graph": graph,
            "entities": model.entities,
            "relationshipEntities": relationship_entities,
            "addedRelationships": added_relationships,
            "existingRelationships": existing_relationships,
            "skippedEdges": skipped_edges,
            "summary": summary,
        }

    @staticmethod
    def TGraphByPath(
        path: str,
        importMode: str = "topology",
        clean: bool = False,
        storeBREP: bool = False,
        useInternalVertex: bool = False,
        includeTypes: list = None,
        strictIncludeTypes: bool = True,
        excludeTypes: list = None,
        includeRels: list = None,
        excludeRels: list = None,
        dictionaryMode: str = "basic",
        xMin: float = -0.5,
        yMin: float = -0.5,
        zMin: float = -0.5,
        xMax: float = 0.5,
        yMax: float = 0.5,
        zMax: float = 0.5,
        vertexColorKey: str = "color",
        edgeColorKey: str = "color",
        colorScale: str = "viridis",
        epsilon: float = 0.01,
        angTolerance: float = 0.1,
        tolerance: float = 0.0001,
        silent: bool = False,
    ):
        """
        Creates a TGraph from an IFC path.

        This method is the IFC-owned wrapper around the previous TGraph.ByIFCPath
        workflow. It keeps graph construction available from IFC.py while allowing
        TGraph.py to remain focused on graph operations.
        """
        if not path or not isinstance(path, str) or not os.path.exists(path):
            if not silent:
                print("IFC.TGraphByPath - Error: the input path parameter is not a valid path. Returning None.")
            return None
        try:
            from topologicpy.TGraph import TGraph
        except Exception:
            try:
                from TGraph import TGraph
            except Exception as exc:
                if not silent:
                    print(f"IFC.TGraphByPath - Error: Could not import TGraph. {exc} Returning None.")
                return None
        return TGraph.ByIFCPath(
            path,
            importMode=importMode,
            clean=clean,
            storeBREP=storeBREP,
            useInternalVertex=useInternalVertex,
            includeTypes=includeTypes,
            strictIncludeTypes=strictIncludeTypes,
            excludeTypes=excludeTypes,
            includeRels=includeRels,
            excludeRels=excludeRels,
            dictionaryMode=dictionaryMode,
            xMin=xMin,
            yMin=yMin,
            zMin=zMin,
            xMax=xMax,
            yMax=yMax,
            zMax=zMax,
            vertexColorKey=vertexColorKey,
            edgeColorKey=edgeColorKey,
            colorScale=colorScale,
            epsilon=epsilon,
            angTolerance=angTolerance,
            tolerance=tolerance,
            silent=silent,
        )

    @staticmethod
    def ExportReferenceView(
        model: Any, path: str, schema: str = "IFC4", mvd: str = "RV1.2",
        project_name: str = "TopologicPy Project", site_name: str = "Default Site",
        building_name: str = "Default Building", storey_name: str = "Level 0",
        length_unit: str = "METRE", angle_unit: str = "RADIAN", area_unit: str = "SQUARE_METRE", volume_unit: str = "CUBIC_METRE",
        use_sweeps: bool = True, use_tessellation_fallback: bool = True, transfer_dictionaries: bool = True, validate: bool = True, silent: bool = False) -> str:
        """Export a TopologicPy-authored model to an IFC4 Reference View-compatible IFC."""
        global IFCReferenceViewExporter, IFCExportConfig
        if IFCExportConfig is None or IFCReferenceViewExporter is None:
            try:
                from topologicpy.ifc.exporter import IFCReferenceViewExporter, IFCExportConfig
            except ImportError:
                if not silent:
                    print("IFC.ExportReferenceView - Error: Install topologicpy[ifc] to use the optional exporter. Returning None.")
                return None
        if IFCExportConfig is None or IFCReferenceViewExporter is None:
            if not silent:
                print("IFC.ExportReferenceView - Error: Could not import topologicpy.ifc.exporter. Returning None.")
            return None
        cfg = IFCExportConfig(
            schema=schema, mvd=mvd, project_name=project_name, site_name=site_name, building_name=building_name, storey_name=storey_name,
            units={"length": length_unit, "angle": angle_unit, "area": area_unit, "volume": volume_unit},
            use_sweeps=use_sweeps, use_tessellation_fallback=use_tessellation_fallback, transfer_dictionaries=transfer_dictionaries, validate=validate, silent=silent)
        exporter = IFCReferenceViewExporter(cfg)
        exporter.export(model=model, path=path)
        return path

    @staticmethod
    def Summary(model, silent: bool = False) -> dict:
        """Returns a cached compact summary of an IFCModel."""
        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            return None
        cache_key = "default"
        if cache_key in model.summaryCache:
            return model.summaryCache[cache_key]
        entities = model.entities
        products = IFCFastTopology.ProductsByEntities(entities)
        type_counts = {}
        product_counts = {}
        rep_counts = {}
        item_counts = {}
        for entity in entities.values():
            type_counts[entity.type] = type_counts.get(entity.type, 0) + 1
            if entity.type == "IFCSHAPEREPRESENTATION":
                rep_id = IFCFastTopology._as_string(
                    entity.args[1] if len(entity.args) > 1 else None
                )
                rep_type = IFCFastTopology._as_string(
                    entity.args[2] if len(entity.args) > 2 else None
                )
                rep_counts[(rep_id, rep_type)] = rep_counts.get((rep_id, rep_type), 0) + 1
                for reference in IFCFastTopology._refs_in_value(
                    entity.args[3] if len(entity.args) > 3 else None
                ):
                    item = IFCFastTopology._entity_from_ref(reference, entities)
                    if item is not None:
                        item_counts[item.type] = item_counts.get(item.type, 0) + 1
        for product in products:
            product_counts[product.type] = product_counts.get(product.type, 0) + 1
        result = {
            "model_id": model.modelId,
            "revision": model.revision,
            "source": model.sourcePath,
            "schema": model.schema,
            "entity_count": len(entities),
            "product_count": len(products),
            "entity_type_counts": dict(sorted(type_counts.items())),
            "product_type_counts": dict(sorted(product_counts.items())),
            "shape_representation_counts": {
                str(key): value
                for key, value in sorted(rep_counts.items(), key=lambda item: str(item[0]))
            },
            "representation_item_counts": dict(sorted(item_counts.items())),
        }
        model.summaryCache[cache_key] = result
        return result

    @staticmethod
    def MeshData(
        model,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        circleSides: int = 24,
        scale: Optional[float] = None,
        ontology: bool = True,
        silent: bool = False,
    ) -> dict:
        """Returns aggregated mesh data in metres using IFCModel geometry caches.

        Omit the deprecated ``scale`` argument to use project length units.
        Explicit ``scale`` overrides conversion with a positive raw-coordinate
        multiplier. Invalid declared units or scale values return None.
        """
        model = IFC._model_from_input(model, silent=silent)
        if not isinstance(model, IFCModel):
            return None
        scale = IFC._import_geometry_scale(model, scale, silent=silent)
        if scale is None:
            return None
        products = IFCFastTopology.ProductsByEntities(
            model.entities,
            includeTypes,
            excludeTypes,
        )
        metadata_cache = IFC._model_metadata_cache(model, dictionaryMode)
        vertices, edges, faces, vertex_dictionaries, product_ranges = [], [], [], [], []
        for product in products:
            mesh = IFC._model_mesh_data(
                model,
                product,
                circleSides=circleSides,
                scale=scale,
            )
            if not mesh or not mesh.get("vertices"):
                continue
            dictionary = IFCFastTopology._entity_dictionary(
                product,
                dictionaryMode,
                metadataCache=metadata_cache,
                ontology=ontology,
                source=model.sourcePath,
                generatedBy="IFC.MeshData",
            )
            v0, e0, f0 = len(vertices), len(edges), len(faces)
            product_vertices = mesh.get("vertices") or []
            vertices.extend(product_vertices)
            vertex_dictionaries.extend([dictionary] * len(product_vertices))
            edges.extend([[a + v0, b + v0] for a, b in (mesh.get("edges") or [])])
            faces.extend([[index + v0 for index in face] for face in (mesh.get("faces") or [])])
            product_ranges.append({
                "id": product.id,
                "type": product.type,
                "global_id": IFCFastTopology._root_attr(product, 0),
                "name": IFCFastTopology._root_attr(product, 2),
                "start": v0,
                "end": len(vertices),
                "edge_start": e0,
                "edge_end": len(edges),
                "face_start": f0,
                "face_end": len(faces),
            })
        return {
            "vertices": vertices,
            "edges": edges,
            "faces": faces,
            "vertex_dictionaries": vertex_dictionaries,
            "product_ranges": product_ranges,
        }

    @staticmethod
    def SummaryByPath(path: str, silent: bool = False) -> dict:
        """Parses an IFC path once and delegates to IFC.Summary."""
        model = IFC.ModelByPath(path, silent=silent)
        return IFC.Summary(model, silent=silent) if model is not None else None

    @staticmethod
    def MeshDataByPath(
        path: str,
        includeTypes: list = [],
        excludeTypes: list = [],
        dictionaryMode: str = "basic",
        circleSides: int = 24,
        scale: Optional[float] = None,
        ontology: bool = True,
        silent: bool = False,
    ) -> dict:
        """Parses an IFC path once and delegates to IFC.MeshData."""
        model = IFC.ModelByPath(path, silent=silent)
        if model is None:
            return None
        return IFC.MeshData(
            model,
            includeTypes=includeTypes,
            excludeTypes=excludeTypes,
            dictionaryMode=dictionaryMode,
            circleSides=circleSides,
            scale=scale,
            ontology=ontology,
            silent=silent,
        )

    @staticmethod
    def _entities_from_input(file, silent: bool = False):
        if isinstance(file, IFCModel):
            return file.entities
        if isinstance(file, dict):
            return file
        if isinstance(file, str):
            if os.path.exists(file):
                return IFCFastTopology.Parse(file, silent=silent)
            if "ISO-10303-21" in file:
                return IFCFastTopology.ParseText(file, silent=silent)
            return None
        text = IFCFastTopology._file_to_step_text(file)
        if text:
            return IFCFastTopology.ParseText(text, silent=silent)
        return None

    @staticmethod
    def _step_header_and_schema(text: str):
        """Returns the preserved STEP HEADER section and first IFC schema name."""
        if not isinstance(text, str) or not text:
            return None, None

        upper = text.upper()
        header_start = upper.find("HEADER;")
        data_start = upper.find("DATA;")
        header = None

        if header_start >= 0 and data_start > header_start:
            header = text[header_start:data_start].strip()

        search_text = header if header is not None else text
        match = re.search(
            r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'",
            search_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        schema = match.group(1).strip().upper() if match else None
        return header, schema

    @staticmethod
    def _display_type(entity_type: str) -> str:
        return IFCFastTopology._ifc_display_class(entity_type) or str(entity_type or "")

    @staticmethod
    def _value_contains_ref(value, ref) -> bool:
        if value == ref:
            return True
        if isinstance(value, list):
            return any(IFC._value_contains_ref(v, ref) for v in value)
        if isinstance(value, tuple):
            return any(IFC._value_contains_ref(v, ref) for v in value)
        return False


    # Navigation extraction and IFC mesh adapters.

    _NavigationBoxTriangles = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]

    @staticmethod
    def _NavigationTopSurfaces(vertices, triangles):
        """Merge coplanar upward triangles; preserve inner rings and sloping planes."""
        from collections import defaultdict
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        from shapely import make_valid
        from topologicpy.Navigation import Navigation
        groups = defaultdict(list)
        v = np.asarray(vertices, dtype=float)
        for face in triangles:
            p = v[list(face)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if n[2] <= Navigation._NavigationTolerance:
                continue
            a, b = (-n[0] / n[2], -n[1] / n[2])
            c = p[0, 2] - a * p[0, 0] - b * p[0, 1]
            poly = Polygon(p[:, :2])
            if poly.area > Navigation._NavigationTolerance * Navigation._NavigationTolerance:
                groups[round(a, 6), round(b, 6), round(float(c), 5)].append(poly)
        return [(p, plane) for plane, items in groups.items() for p in Navigation._Polygons(make_valid(unary_union(items)))]

    @staticmethod
    def _NavigationSection(mesh, z):
        """Horizontal solid section, respecting nested void contours."""
        import numpy as np
        from shapely.geometry import Polygon, LineString, box, GeometryCollection
        from shapely.ops import unary_union, polygonize
        from topologicpy.Navigation import Navigation
        if not mesh or z < mesh['bounds'][0][2] - Navigation._NavigationTolerance or z > mesh['bounds'][1][2] + Navigation._NavigationTolerance:
            return GeometryCollection()
        if mesh.get('bounding_box'):
            from shapely.geometry import box
            lo, hi = mesh['bounds']
            return box(lo[0], lo[1], hi[0], hi[1])
        v = np.asarray(mesh['vertices'])
        lines = []
        z += Navigation._NavigationTolerance * 0.13
        for tri in mesh['triangles']:
            p = v[tri]
            hits = []
            for i, j in [(0, 1), (1, 2), (2, 0)]:
                if p[i, 2] <= z < p[j, 2] or p[j, 2] <= z < p[i, 2]:
                    t = (z - p[i, 2]) / (p[j, 2] - p[i, 2])
                    hits.append(tuple((p[i] + t * (p[j] - p[i]))[:2]))
            if len(hits) == 2 and hits[0] != hits[1]:
                lines.append(LineString(hits))
        if not lines:
            return GeometryCollection()
        parts = list(polygonize(unary_union(lines)))
        rings = [Polygon(p.exterior) for p in parts]
        kept = [p for p in parts if sum((r.covers(p.representative_point()) for r in rings)) % 2 == 1]
        return unary_union(kept)

    @staticmethod
    def _NavigationExtract(model, filename='IFC navigation', eyeHeight=1.6, maxSlope=45.0, obstacleTypes=None, excludeTypes=None):
        import math
        from shapely.geometry import box
        from shapely.ops import unary_union
        from shapely import make_valid
        from topologicpy.Navigation import Navigation
        parsed = IFC._NavigationRead(model)
        meshes = parsed['meshes']
        objects = parsed['objects']
        storeys = parsed['storeys']
        storeys.sort(key=lambda s: s['elevation'])
        has_ifc_storeys = bool(storeys)

        def assigned(obj, z):
            ident = parsed['container'](obj.id())
            if ident is not None:
                if parsed['entities'][ident].type == 'IFCBUILDINGSTOREY':
                    return str(ident)
                storey = parsed['ancestor'](ident, {'IFCBUILDINGSTOREY'})
                if storey is not None:
                    return str(storey)
            if has_ifc_storeys:
                return min(storeys, key=lambda s: abs(s['elevation'] - z))['id']
            key = f'z:{round(z, 2)}'
            if not any((s['id'] == key for s in storeys)):
                storeys.append({'id': key, 'name': f'Level {z:g} m', 'elevation': z})
            return key

        def assembly(obj):
            return str(parsed['ancestor'](obj.id(), {'IFCSTAIR', 'IFCRAMP'}) or obj.id())

        def opening_cut(ident, z):
            from shapely.geometry import box
            parts = []
            for opening in parsed['voids'].get(ident, []):
                m = meshes.get(opening)
                if m and m['bounds'][0][2] - Navigation._NavigationTolerance <= z <= m['bounds'][1][2] + Navigation._NavigationTolerance:
                    lo, hi = m['bounds']
                    parts.append(box(lo[0], lo[1], hi[0], hi[1]))
            return unary_union(parts)
        surfaces = []
        connectors = []
        lifts = []
        doors = []
        obstacles = []
        for ident, mesh in meshes.items():
            obj = objects[ident]
            typ = obj.is_a()
            z = mesh['bounds'][0][2]
            sid = assigned(obj, z)
            if any((obj.is_a(t) for t in excludeTypes or [])):
                continue
            parent_roof = parsed['ancestor'](ident, {'IFCROOF'}) is not None
            is_roof = obj.is_a('IfcRoof') or getattr(obj, 'PredefinedType', None) == 'ROOF' or parent_roof
            tops = IFC._NavigationTopSurfaces(mesh['vertices'], mesh['triangles']) if obj.is_a('IfcSlab') or obj.is_a('IfcStairFlight') or obj.is_a('IfcStair') or obj.is_a('IfcRampFlight') or obj.is_a('IfcRamp') else []
            if obj.is_a('IfcSlab') and (not is_roof):
                kind = 'landing' if getattr(obj, 'PredefinedType', None) == 'LANDING' else 'floor'
                for poly, plane in tops:
                    data = Navigation._Surface(poly, plane, sid, kind, str(ident))
                    if kind == 'floor':
                        if math.degrees(math.atan(math.hypot(*plane[:2]))) <= maxSlope:
                            surfaces.append(data)
                    else:
                        connectors.append({**data, 'group': assembly(obj), 'type': 'stair'})
            elif obj.is_a('IfcStairFlight') or obj.is_a('IfcStair'):
                if obj.is_a('IfcStair') and bool(parsed['children'].get(ident)):
                    continue
                for poly, plane in tops:
                    if abs(plane[0]) + abs(plane[1]) < 0.01:
                        connectors.append({**Navigation._Surface(poly, plane, sid, 'tread', str(ident)), 'group': assembly(obj), 'type': 'stair'})
            elif obj.is_a('IfcRampFlight') or obj.is_a('IfcRamp'):
                if obj.is_a('IfcRamp') and bool(parsed['children'].get(ident)):
                    continue
                if tops:
                    connectors.append({'type': 'ramp', 'group': assembly(obj), 'source': str(ident), 'storey': sid, 'surfaces': [Navigation._Surface(p, pl, sid, 'ramp', str(ident)) for p, pl in tops]})
            elif obj.is_a('IfcTransportElement') and (getattr(obj, 'PredefinedType', None) == 'ELEVATOR' or any((t in (str(obj.Name) + ' ' + str(getattr(obj, 'ObjectType', ''))).lower() for t in ['lift', 'elevator']))):
                lifts.append({'source': str(ident), 'bounds': mesh['bounds'], 'storey': sid})
            elif obj.is_a('IfcDoor'):
                doors.append({'source': str(ident), 'bounds': mesh['bounds'], 'storey': sid})
            elif not is_roof and (not any((obj.is_a(t) for t in ['IfcOpeningElement', 'IfcSpace', 'IfcAnnotation', 'IfcBuildingElementProxy']))):
                if obstacleTypes is None or any((obj.is_a(t) for t in obstacleTypes)):
                    obstacles.append({**mesh, 'source_id': ident})
            elif obj.is_a('IfcBuildingElementProxy') and (obstacleTypes is None or any((obj.is_a(t) for t in obstacleTypes))):
                obstacles.append({**mesh, 'source_id': ident})
        cuts = {}

        def cut(z):
            key = round(z, 4)
            if key not in cuts:
                cuts[key] = unary_union([IFC._NavigationSection(m, z).difference(opening_cut(m['source_id'], z)) for m in obstacles])
            return cuts[key]
        levels = set()
        for s in surfaces + [c for c in connectors if c.get('kind') == 'landing']:
            p = Navigation._Shape(s).representative_point()
            levels.add((s['storey'], round(Navigation._Height(s, p.x, p.y), 3)))
        walking_cuts = []
        for sid, z in levels:
            for p in Navigation._Polygons(make_valid(cut(z + 0.1))):
                walking_cuts.append(Navigation._Surface(p, [0, 0, z], sid, 'obstacle'))
        raw_faces = []
        for s in surfaces:
            p = Navigation._Shape(s).representative_point()
            z = Navigation._Height(s, p.x, p.y)
            raw_faces.extend((Navigation._Surface(part, s['plane'], s['storey'], source=s['source']) for part in Navigation._Polygons(Navigation._Shape(s).difference(opening_cut(int(s['source']), z)))))
        return {'_walkable_faces': raw_faces, '_obstacle_meshes': obstacles, '_void_meshes': {k: [meshes[i] for i in ids if i in meshes] for k, ids in parsed['voids'].items()}, 'storeys': sorted(storeys, key=lambda s: s['elevation']), 'connectors': connectors, 'lifts': lifts, 'doors': doors, 'obstacles': walking_cuts}

    @staticmethod
    def _NavigationBoxMesh(bounds):
        lo, hi = bounds
        x, y, z = lo
        X, Y, Z = hi
        return {'vertices': [[x, y, z], [X, y, z], [X, Y, z], [x, Y, z], [x, y, Z], [X, y, Z], [X, Y, Z], [x, Y, Z]], 'triangles': IFC._NavigationBoxTriangles, 'bounds': bounds, 'bounding_box': True}

    @staticmethod
    def _NavigationTriangulate(vertices, face):
        import numpy as np
        ids = list(face)
        if len(ids) < 3:
            return []
        if len(ids) == 3:
            return [ids]
        pts = np.asarray([vertices[i] for i in ids])
        normal = np.sum(np.cross(pts, np.roll(pts, -1, axis=0)), axis=0)
        axis = int(np.argmax(np.abs(normal)))
        p = np.delete(pts, axis, axis=1)
        cross = lambda a, b, c: float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        area = sum((p[i, 0] * p[(i + 1) % len(p), 1] - p[(i + 1) % len(p), 0] * p[i, 1] for i in range(len(p))))
        sign = 1 if area >= 0 else -1
        remaining = list(range(len(ids)))
        out = []
        while len(remaining) > 3:
            found = False
            for k, b in enumerate(remaining):
                a, c = (remaining[k - 1], remaining[(k + 1) % len(remaining)])
                turn = sign * cross(p[a], p[b], p[c])
                if abs(turn) < 1e-12:
                    remaining.pop(k)
                    found = True
                    break
                if turn < 0:
                    continue
                if any((all((sign * cross(p[u], p[v], p[j]) >= -1e-12 for u, v in [(a, b), (b, c), (c, a)])) for j in remaining if j not in [a, b, c])):
                    continue
                out.append([ids[a], ids[b], ids[c]])
                remaining.pop(k)
                found = True
                break
            if not found:
                return []
        if len(remaining) == 3:
            out.append([ids[i] for i in remaining])
        return out

    @staticmethod
    def _NavigationOrientPrisms(vertices, faces):
        import numpy as np
        faces = [list(f) for f in faces]
        v = np.asarray(vertices)
        i = 0
        while i + 1 < len(faces):
            bottom, top = faces[i:i + 2]
            n = len(bottom)
            if n < 3 or len(top) != n or i + n + 2 > len(faces):
                i += 1
                continue
            delta = v[top[::-1]] - v[bottom]
            if np.max(np.abs(delta - delta.mean(axis=0))) > 1e-07 or np.linalg.norm(delta.mean(axis=0)) < 1e-10:
                i += 1
                continue
            allowed = set(bottom + top)
            sides = faces[i + 2:i + n + 2]
            if any((len(f) != 4 or not set(f) <= allowed for f in sides)):
                i += 1
                continue
            pts = v[bottom]
            normal = np.sum(np.cross(pts, np.roll(pts, -1, axis=0)), axis=0)
            if np.dot(normal, delta.mean(axis=0)) > 0:
                faces[i] = bottom[::-1]
                faces[i + 1] = top[::-1]
            else:
                for k in range(i + 2, i + n + 2):
                    faces[k] = faces[k][::-1]
            i += n + 2
        return faces

    class _NavigationProduct:

        def __init__(self, entity):
            self.entity = entity
            self.type = entity.type
            self.Name = entity.args[2] if len(entity.args) > 2 else ''
            self.ObjectType = entity.args[4] if len(entity.args) > 4 else ''

        def id(self):
            return self.entity.id

        def is_a(self, name=None):
            if name is None:
                return 'Ifc' + self.type[3:].title().replace('Standardcase', 'StandardCase').replace('Stairflight', 'StairFlight').replace('Rampflight', 'RampFlight').replace('Openingelement', 'OpeningElement').replace('Furnishingelement', 'FurnishingElement').replace('Transportelement', 'TransportElement').replace('Buildingelementproxy', 'BuildingElementProxy').replace('Wallstandardcase', 'WallStandardCase').replace('Slabstandardcase', 'SlabStandardCase')
            name = name.upper()
            if name == 'IFCOPENINGELEMENT':
                return self.type in {'IFCOPENINGELEMENT', 'IFCOPENINGSTANDARDCASE', 'IFCVOIDINGFEATURE', 'IFCFEATUREELEMENTSUBTRACTION'}
            if name == 'IFCFURNISHINGELEMENT':
                return self.type in {'IFCFURNISHINGELEMENT', 'IFCFURNITURE', 'IFCSYSTEMFURNITUREELEMENT'}
            return self.type == name or (name in {'IFCWALL', 'IFCSLAB', 'IFCDOOR', 'IFCWINDOW'} and self.type.startswith(name))

        @property
        def PredefinedType(self):
            return self.entity.args[8] if len(self.entity.args) > 8 and self.type in {'IFCSLAB', 'IFCSLABSTANDARDCASE', 'IFCSLABELEMENTEDCASE', 'IFCROOF', 'IFCTRANSPORTELEMENT'} else None

    @staticmethod
    def _NavigationRead(model):
        import math
        from collections import defaultdict
        import numpy as np
        if model is None:
            raise ValueError('TopologicPy could not parse this IFC file.')
        entities = IFC.Entities(model, silent=True)

        def ref(value):
            return entities.get(value[1]) if isinstance(value, tuple) and len(value) == 2 and (str(value[0]).upper() == 'REF') else None

        def refs(values):
            return [e for v in values or [] if (e := ref(v)) is not None]
        parents = {}
        contained = {}
        children = defaultdict(list)
        voids = defaultdict(list)
        for e in entities.values():
            if len(e.args) < 6:
                continue
            if e.type in {'IFCRELAGGREGATES', 'IFCRELNESTS'}:
                parent = ref(e.args[4])
                if parent:
                    for child in refs(e.args[5]):
                        parents[child.id] = parent.id
                        children[parent.id].append(child.id)
            elif e.type == 'IFCRELCONTAINEDINSPATIALSTRUCTURE':
                target = ref(e.args[5])
                if target:
                    for child in refs(e.args[4]):
                        contained[child.id] = target.id
            elif e.type == 'IFCRELVOIDSELEMENT':
                host, opening = (ref(e.args[4]), ref(e.args[5]))
                if host and opening:
                    voids[host.id].append(opening.id)

        def ancestor(ident, types):
            seen = set()
            while ident not in seen:
                seen.add(ident)
                parent = parents.get(ident)
                if parent is None:
                    return None
                if entities[parent].type in types:
                    return parent
                ident = parent

        def container(ident):
            seen = set()
            while ident not in seen:
                seen.add(ident)
                if ident in contained:
                    return contained[ident]
                if ident not in parents:
                    return None
                ident = parents[ident]
            return None
        prefixes = {'EXA': 1e+18, 'PETA': 1000000000000000.0, 'TERA': 1000000000000.0, 'GIGA': 1000000000.0, 'MEGA': 1000000.0, 'KILO': 1000.0, 'HECTO': 100.0, 'DECA': 10, 'DECI': 0.1, 'CENTI': 0.01, 'MILLI': 0.001, 'MICRO': 1e-06, 'NANO': 1e-09, None: 1}

        def numeric(v):
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, tuple) and len(v) == 3:
                return numeric(v[2][0])
            return float(v)

        def unit(e, seen=None):
            seen = set() if seen is None else seen
            if e is None or e.id in seen:
                raise ValueError('Invalid IFC length unit')
            seen.add(e.id)
            if e.type == 'IFCSIUNIT':
                return prefixes.get(e.args[2], 1)
            if e.type in {'IFCCONVERSIONBASEDUNIT', 'IFCCONVERSIONBASEDUNITWITHOFFSET'}:
                measure = ref(e.args[3])
                return numeric(measure.args[0]) * unit(ref(measure.args[1]), seen)
            raise ValueError('Unsupported IFC length unit')
        scale = 1.0
        angle_scale = 1.0
        for assignment in entities.values():
            if assignment.type == 'IFCUNITASSIGNMENT':
                for u in refs(assignment.args[0]):
                    if len(u.args) > 1 and u.args[1] == 'LENGTHUNIT':
                        scale = unit(u)
                    elif len(u.args) > 1 and u.args[1] == 'PLANEANGLEUNIT':
                        angle_scale = unit(u)
        placement_cache = {}

        def direction(value, default):
            e = ref(value)
            v = np.array(e.args[0] if e else default, dtype=float)
            v = np.pad(v, (0, 3 - len(v)))
            length = np.linalg.norm(v)
            return v / length if length else np.array(default, dtype=float)

        def axis(value):
            e = ref(value)
            matrix = np.eye(4)
            if e is None:
                return matrix
            point = ref(e.args[0])
            p = list(point.args[0]) if point else [0, 0, 0]
            matrix[:3, 3] = (p + [0, 0, 0])[:3]
            if e.type == 'IFCAXIS2PLACEMENT2D':
                x = direction(e.args[1] if len(e.args) > 1 else None, [1, 0, 0])
                z = np.array([0, 0, 1])
                y = np.cross(z, x)
            else:
                z = direction(e.args[1] if len(e.args) > 1 else None, [0, 0, 1])
                x = direction(e.args[2] if len(e.args) > 2 else None, [1, 0, 0])
                y = np.cross(z, x)
                y /= max(np.linalg.norm(y), 1e-12)
                x = np.cross(y, z)
            matrix[:3, :3] = np.column_stack([x, y, z])
            return matrix

        def placement(value, seen=None):
            e = ref(value)
            if e is None:
                return np.eye(4)
            if e.id in placement_cache:
                return placement_cache[e.id]
            seen = set() if seen is None else seen
            if e.id in seen:
                return np.eye(4)
            seen.add(e.id)
            matrix = placement(e.args[0], seen) @ axis(e.args[1])
            placement_cache[e.id] = matrix
            return matrix
        storeys = []
        for e in entities.values():
            if e.type == 'IFCBUILDINGSTOREY':
                z = placement(e.args[5])[2, 3] * scale if ref(e.args[5]) else float(e.args[9] or 0) * scale
                storeys.append({'id': str(e.id), 'name': e.args[2] or f'Storey {len(storeys) + 1}', 'elevation': float(z)})
        represented_types = sorted({e.type for e in entities.values() if len(e.args) > 6 and (definition := ref(e.args[6])) is not None and (definition.type == 'IFCPRODUCTDEFINITIONSHAPE')})
        data = IFC.MeshData(model, includeTypes=represented_types, excludeTypes=['IfcSpace', 'IfcAnnotation'], dictionaryMode='none', ontology=False, silent=True)
        if not data:
            raise ValueError('TopologicPy could not extract IFC geometry.')

        def curve_points(e):
            if e is None:
                return []
            if e.type == 'IFCPOLYLINE':
                return [(list(p.args[0]) + [0, 0, 0])[:3] for p in refs(e.args[0])]
            if e.type == 'IFCCOMPOSITECURVE':
                result = []
                for segment in refs(e.args[0]):
                    points = curve_points(ref(segment.args[2]))
                    if segment.args[1] is False:
                        points = points[::-1]
                    if result and points and (np.linalg.norm(np.array(result[-1]) - points[0]) < 1e-07):
                        points = points[1:]
                    result.extend(points)
                return result
            if e.type == 'IFCTRIMMEDCURVE':
                basis = ref(e.args[0])
                if basis is None or basis.type != 'IFCCIRCLE':
                    return []
                matrix = axis(basis.args[0])
                radius = float(basis.args[1])

                def parameter(values):
                    for value in values:
                        point = ref(value)
                        if point is not None:
                            p = np.linalg.inv(matrix) @ np.array([*(list(point.args[0]) + [0, 0, 0])[:3], 1])
                            return math.atan2(p[1], p[0])
                        try:
                            return numeric(value) * angle_scale
                        except (ValueError, TypeError):
                            continue
                    return 0.0
                start, end = (parameter(e.args[1]), parameter(e.args[2]))
                sense = e.args[3] is not False
                if sense:
                    while end < start:
                        end += 2 * math.pi
                else:
                    while end > start:
                        end -= 2 * math.pi
                angles = np.linspace(start, end, max(2, int(math.ceil(abs(end - start) / (math.pi / 12))) + 1))
                return [(matrix @ np.array([radius * math.cos(t), radius * math.sin(t), 0, 1]))[:3].tolist() for t in angles]
            return []
        imported = {p['id'] for p in data['product_ranges']}
        for e in entities.values():
            if len(e.args) < 7:
                continue
            definition = ref(e.args[6])
            if definition is None or definition.type != 'IFCPRODUCTDEFINITIONSHAPE':
                continue
            bodies = [r for r in refs(definition.args[2]) if str(r.args[1]).upper() == 'BODY']
            for representation in bodies:
                for item in refs(representation.args[3]):
                    direct = False
                    verts = []
                    faces = []
                    matrix = placement(e.args[5])
                    if item.type in {'IFCPOLYGONALFACESET', 'IFCTRIANGULATEDFACESET'} and e.id not in imported:
                        coords = ref(item.args[0])
                        verts = [(matrix @ np.array([*p, 1]))[:3].tolist() for p in coords.args[0]]
                        if item.type == 'IFCPOLYGONALFACESET':
                            faces = [[int(i) - 1 for i in f.args[0]] for f in refs(item.args[2])]
                        else:
                            faces = [[int(i) - 1 for i in f] for f in item.args[3]]
                        direct = True
                    elif item.type == 'IFCEXTRUDEDAREASOLID' and e.id not in imported:
                        profile = ref(item.args[0])
                        curve = ref(profile.args[2]) if profile and profile.type == 'IFCARBITRARYCLOSEDPROFILEDEF' else None
                        if curve is None or curve.type != 'IFCCOMPOSITECURVE':
                            continue
                        points = curve_points(curve)
                        if len(points) > 1 and np.linalg.norm(np.array(points[0]) - points[-1]) < 1e-07:
                            points = points[:-1]
                        if len(points) < 3:
                            continue
                        n = len(points)
                        vector = direction(item.args[2], [0, 0, 1]) * float(item.args[3])
                        matrix = matrix @ axis(item.args[1])
                        local = points + [(np.array(p) + vector).tolist() for p in points]
                        verts = [(matrix @ np.array([*p, 1]))[:3].tolist() for p in local]
                        faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
                    if not verts:
                        continue
                    verts = [[c * scale for c in p] for p in verts]
                    start = len(data['vertices'])
                    face_start = len(data['faces'])
                    data['vertices'].extend(verts)
                    data['faces'].extend([[i + start for i in f] for f in faces])
                    data['product_ranges'].append({'id': e.id, 'start': start, 'end': len(data['vertices']), 'face_start': face_start, 'face_end': len(data['faces']), 'tessellated': direct})

        def has_extrusion(entity):
            stack = [ref(entity.args[6])]
            seen = set()

            def walk(value):
                target = ref(value)
                if target is not None:
                    stack.append(target)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        walk(item)
            while stack:
                item = stack.pop()
                if item is None or item.id in seen:
                    continue
                seen.add(item.id)
                if item.type == 'IFCEXTRUDEDAREASOLID':
                    return True
                walk(item.args)
            return False
        meshes = {}
        objects = {}
        original_vertices = original_triangles = 0
        for product in data['product_ranges']:
            ident = product['id']
            obj = IFC._NavigationProduct(entities[ident])
            start, end = (product['start'], product['end'])
            verts = data['vertices'][start:end]
            if not verts:
                continue
            faces = [[i - start for i in f] for f in data['faces'][product['face_start']:product['face_end']]]
            bounds = [np.min(verts, axis=0).tolist(), np.max(verts, axis=0).tolist()]
            if obj.is_a('IfcFurnishingElement') or obj.is_a('IfcOpeningElement'):
                if ident in meshes:
                    bounds = [np.minimum(meshes[ident]['bounds'][0], bounds[0]).tolist(), np.maximum(meshes[ident]['bounds'][1], bounds[1]).tolist()]
                meshes[ident] = IFC._NavigationBoxMesh(bounds)
                objects[ident] = obj
                original_vertices += len(verts)
                original_triangles += sum((max(0, len(f) - 2) for f in faces))
                continue
            if not product.get('tessellated') and has_extrusion(entities[ident]):
                faces = IFC._NavigationOrientPrisms(verts, faces)
            triangles = [t for face in faces for t in IFC._NavigationTriangulate(verts, face)]
            if not triangles:
                continue
            v = np.asarray(verts)
            volume = sum((float(np.dot(v[t[0]], np.cross(v[t[1]], v[t[2]]))) for t in triangles))
            if volume < 0:
                triangles = [t[::-1] for t in triangles]
            if ident in meshes:
                previous = meshes[ident]
                offset = len(previous['vertices'])
                previous['vertices'].extend(verts)
                previous['triangles'].extend([[i + offset for i in t] for t in triangles])
                previous['bounds'] = [np.minimum(previous['bounds'][0], bounds[0]).tolist(), np.maximum(previous['bounds'][1], bounds[1]).tolist()]
            else:
                meshes[ident] = {'vertices': list(verts), 'triangles': triangles, 'bounds': bounds}
            objects[ident] = obj
            original_vertices += len(verts)
            original_triangles += sum((max(0, len(f) - 2) for f in faces))
        for ident, mesh in list(meshes.items()):
            if objects[ident].is_a('IfcFurnishingElement') or objects[ident].is_a('IfcOpeningElement'):
                meshes[ident] = IFC._NavigationBoxMesh(mesh['bounds'])
        return {'model': model, 'entities': entities, 'meshes': meshes, 'objects': objects, 'storeys': storeys, 'parents': parents, 'children': children, 'voids': voids, 'container': container, 'ancestor': ancestor, 'scale': scale, 'ref': ref, 'placement': placement, 'original_vertices': original_vertices, 'original_triangles': original_triangles}

    @staticmethod
    def _Analytical_redraw_merge_service_spaces(rooms, warnings, excluded=(), constructions=()):
        """Close small internal pockets and absorb explicitly named service rooms."""
        import numpy as np
        from shapely.geometry import Polygon, LineString, mapping, shape
        from shapely.ops import unary_union, polygonize
        from shapely.strtree import STRtree
        import re
        for band in sorted({(r['storey'], r['bottom'], r['top']) for r in rooms}):
            members = [r for r in rooms if (r['storey'], r['bottom'], r['top']) == band]
            original_shapes = {r['id']: shape(r['footprint']) for r in members}
            reference_shapes = {r['id']: shape(r['reference_footprint']) for r in members}
            reference_tree = STRtree([reference_shapes[r['id']] for r in members])
            domain = unary_union([shape(r['footprint']) for r in members])
            protected = unary_union([shape(e['footprint']) for e in excluded if e.get('role') in {'void', 'atrium', 'shaft', 'outdoor'} and e.get('footprint') and (e.get('bottom', 1000000000.0) < max((r['top'] for r in members))) and (e.get('top', -1000000000.0) > min((r['bottom'] for r in members)))])
            for poly in IFC._Analytical_evidence_polygons(domain):
                for ring in poly.interiors:
                    gap = Polygon(ring)
                    obstacles = [r['footprint'] for r in constructions if ('WALL' in r['type'] or 'COLUMN' in r['type']) and r['z0'] < band[2] and (r['z1'] > band[1]) and Polygon(poly.exterior).buffer(-0.01).covers(r['footprint']) and r['footprint'].intersects(gap)]
                    construction_fill = bool(obstacles) and gap.intersection(unary_union(obstacles)).area >= 0.8 * gap.area
                    if gap.area > 6 and (not construction_fill) or gap.intersection(protected).area > 1e-06:
                        continue
                    refs = [{'footprint': shape(r['footprint'])} for r in members]
                    lines = [gap.boundary] + IFC._Analytical_redraw_gap_bisectors(refs, gap)
                    reach = gap.length
                    for ref_record in refs:
                        for rp in IFC._Analytical_evidence_polygons(ref_record['footprint']):
                            coords = np.asarray(rp.exterior.coords)
                            for a, b in zip(coords, coords[1:]):
                                length = np.linalg.norm(b - a)
                                if length > 0.01:
                                    d = (b - a) / length
                                    lines.append(LineString([a - reach * d, b + reach * d]).intersection(gap))
                    for piece in polygonize(unary_union(lines)):
                        if not gap.covers(piece.representative_point()) or piece.area < 1e-10:
                            continue
                        point = piece.representative_point()
                        nearest = [members[int(i)] for i in reference_tree.query_nearest(point, all_matches=True)]
                        target = min(nearest, key=lambda r: (-original_shapes[r['id']].boundary.intersection(piece.boundary).length, r['id']))
                        merged = unary_union([shape(target['footprint']), piece])
                        target['footprint'] = mapping(merged)
                        target['area'] = merged.area
                        target.setdefault('absorbed_internal_footprints', []).append(mapping(piece))
                    warnings.append({'code': 'INTERNAL_CONSTRUCTION_FOOTPRINT_ABSORBED' if construction_fill else 'INTERNAL_POCKET_ABSORBED', 'message': f'Assigned enclosed {gap.area:.6f} square metre pocket to adjacent rooms', 'sources': [r['source_space_id'] for r in members if shape(r['footprint']).distance(gap) < 0.001]})
        tokens = {'CLOSET', 'STORAGE', 'STORE', 'STOREROOM', 'RISER', 'SHAFT', 'EQUIPMENT', 'KOTT', 'KLESKOTT', 'BOD', 'LAGER', 'SCHACHT', 'ABSTELLRAUM'}
        for room in sorted(list(rooms), key=lambda r: (r['area'], r['id'])):
            if room not in rooms or room['area'] > 6:
                continue
            words = set(re.findall('[A-Z]+', room.get('name', '').upper()))
            if not words.intersection(tokens) and room.get('role') not in {'storage', 'closet', 'riser', 'equipment', 'shaft'}:
                continue
            polygon = shape(room['footprint'])
            candidates = []
            for other in rooms:
                if other is room or other['storey'] != room['storey'] or other['area'] < 1.5 * room['area']:
                    continue
                if abs(other['bottom'] - room['bottom']) > 0.001 or abs(other['top'] - room['top']) > 0.001:
                    continue
                target = shape(other['footprint'])
                shared = polygon.boundary.intersection(target.boundary).length
                merged = polygon.union(target)
                if shared > 0.1 and merged.geom_type == 'Polygon':
                    candidates.append((shared, other['area'], other['id'], other, merged))
            if not candidates:
                continue
            _, _, _, target, merged = max(candidates, key=lambda c: c[:3])
            target['footprint'], target['area'] = (mapping(merged), merged.area)
            original = unary_union([shape(target['reference_footprint']), shape(room['reference_footprint'])])
            target['reference_footprint'], target['reference_area'] = (mapping(original), original.area)
            target.setdefault('absorbed_source_spaces', []).extend([{'source': room['source_space_id'], 'name': room.get('name', ''), 'area': room['area'], 'footprint': room['footprint'], 'bottom': room['bottom'], 'top': room['top']}] + room.get('absorbed_source_spaces', []))
            target.setdefault('absorbed_internal_footprints', []).extend(room.get('absorbed_internal_footprints', []))
            rooms.remove(room)
            warnings.append({'code': 'SERVICE_SPACE_ABSORBED', 'message': 'Merged small service space into adjacent larger room', 'sources': [room['source_space_id'], target['source_space_id']]})





# Analytical IFC exchange implementation
def _analytical_export_elements(topology):
    from topologicpy.Topology import Topology
    cells=[topology] if Topology.IsInstance(topology,'Cell') else Topology.Cells(topology)
    if not Topology.IsInstance(topology,'Cell'):yield 'building',topology,None
    for cell in cells:yield 'cell',cell,'bim2bem_space_id'
    for face in Topology.Faces(topology):
        yield 'face',face,'bim2bem_boundary_id'
        for aperture in Topology.Apertures(face) or []:yield 'aperture',aperture,'opening_id'


def _analytical_export_unit(v):
    import numpy as np
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("Degenerate direction")
    return v / length

@dataclass
class _AnalyticalExportPlane:
    normal: np.ndarray
    offset: float
    u: np.ndarray
    v: np.ndarray

    @classmethod
    def polygon(cls, points, tolerance):
        import numpy as np
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError("A surface requires at least three finite 3D vertices")
        centred=p-p.mean(axis=0)
        n = _analytical_export_unit(np.sum(np.cross(centred, np.roll(centred, -1, axis=0)), axis=0))
        n[np.abs(n) < 1e-12] = 0.
        # A canonical sign makes deduplication independent of winding.
        if next(x for x in n if abs(x) > 1e-10) < 0:
            n = -n
        offset = float(n @ p[0])
        if np.max(np.abs(p @ n - offset)) > tolerance:
            raise ValueError("Non-planar surface")
        basis_axis = next(i for i in range(3) if abs(n[i]) <= np.min(np.abs(n))+1e-10)
        u = _analytical_export_unit(np.cross(np.eye(3)[basis_axis], n))
        return cls(n, offset, u, np.cross(n, u))

    def project(self, points):
        import numpy as np
        p = np.asarray(points, dtype=float)
        return np.column_stack((p @ self.u, p @ self.v))

    def lift(self, points):
        import numpy as np
        p = np.asarray(points, dtype=float)
        return p[:, :1] * self.u + p[:, 1:2] * self.v + self.offset * self.normal

    def shape(self, points):
        from shapely.geometry import Polygon
        return Polygon(self.project(points))


def _analytical_shading_panels(records,triangulate=False):
    """Hole-free panels for formats without polygon holes; retain provenance."""
    from topologicpy.EnergyModel import EnergyModel
    import numpy as np
    from shapely.geometry import Polygon
    result=[]
    for r in records:
        plane=_AnalyticalExportPlane.polygon(r['vertices'],1e-7)
        polygon=Polygon(plane.project(r['vertices']),[plane.project(h) for h in r.get('holes',[])])
        pieces=EnergyModel._ExportTriangles2D(polygon) if polygon.interiors or triangulate else [plane.project(r['vertices'])]
        retained=[];residual=0.;queue=list(pieces)
        while queue:
            p=queue.pop(0);shape=Polygon(p)
            rounded=np.asarray([[round(float(x),12) for x in point] for point in plane.lift(p)])
            try:
                o,u,v,n=EnergyModel._GEMFrame(rounded)
                # A diagonal halves a narrow rectangle's hydraulic width.
                stable=Polygon(np.column_stack(((rounded-o)@u,(rounded-o)@v))).is_valid and shape.area>1e-12 and 2*shape.area/max(shape.length,1e-30)>5e-7
            except ValueError:stable=False
            if stable:retained.append(p)
            elif len(p)>3:queue[:0]=EnergyModel._ExportTriangles2D(shape)
            else:residual+=shape.area
        if residual>max(1e-8,polygon.area*1e-8,1e-6*polygon.length) or not retained:raise ValueError('Shading tessellation lost source area: '+r['id'])
        pieces=retained
        for i,p in enumerate(pieces):
            identity=r['id'] if len(pieces)==1 else r['id']+'_panel'+str(i+1)
            result.append(dict(r,id=identity,vertices=plane.lift(p).tolist(),holes=[],
                dictionary={**r['dictionary'],'shading_id':identity,'source_shading_id':r['id'],'tessellation_precision_residual_area_m2':residual}))
    return result

"""IFC2x3 TC1 analytical exchange for IDA ICE. No IFC/Honeybee dependency.

Copyright (C) 2026 Wassim Jabi. SPDX-License-Identifier: LGPL-3.0-or-later
The same class is distributed as topologicpy.IDAICE.IDAICE.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid


class _AnalyticalIFCExporter:
    @staticmethod
    def ExportToIFC(result, path, overwrite=False, wallThickness=0.2,
                    slabThickness=0.2, roofThickness=0.2, tolerance=0.00001):
        """Write a new IFC2X3 model from an IFC.AnalyticalModel result.

        Returns an export report; raises on failure without replacing the target.
        Uses native cells and exact recorded ownership, never nearest-space
        matching. Default thicknesses are metres and explicitly assumed when
        no suitable source layer stack is available. Source topology is unchanged.
        Prismatic spaces are trimmed to derived room-side wall/slab surfaces;
        other shapes retain their native BREP and are flagged for review.
        No HVAC, schedule or thermophysical certification is implied.
        Optional IfcOpenShell is useful for independent testing, never imported.
        """
        for value in (wallThickness, slabThickness, roofThickness, tolerance):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Thicknesses and tolerance must be finite positive numbers.')
        target = Path(path).absolute()
        if not target.suffix: target = target.with_suffix('.ifc')
        if target.suffix.lower() != '.ifc': raise ValueError('Expected an .ifc destination.')
        if target.exists() and not overwrite: raise FileExistsError(target)
        if not target.parent.is_dir(): raise ValueError('Destination folder does not exist.')
        offset = getattr(result, 'origin', [0, 0, 0]) if getattr(result, 'statistics', {}).get('topology_coordinate_frame', 'local_metres') == 'local_metres' else [0, 0, 0]
        writer = _AnalyticalIFCExporter._Writer(tolerance, offset)
        report = writer.build(result, wallThickness, slabThickness, roofThickness)
        content = writer.document()
        # Parse independently of our serializer before replacing the destination.
        from topologicpy.IFC import IFC
        with tempfile.TemporaryDirectory(prefix='ida-ifc-', dir=target.parent) as directory:
            candidate = Path(directory)/'analytical.ifc'
            candidate.write_text(content, encoding='ascii')
            parsed = IFC.ModelByPath(str(candidate), silent=True)
            if parsed is None: raise RuntimeError('Native IFC parser rejected the export.')
            for kind, key in [('IfcSpace', 'spaces'), ('IfcWallStandardCase', 'walls'), ('IfcWindow', 'windows'), ('IfcDoor', 'doors'), ('IfcOpeningElement', 'openings')]:
                actual = len(IFC.ObjectsByType(parsed, kind, silent=True) or [])
                if kind == 'IfcWallStandardCase': actual += len(IFC.ObjectsByType(parsed, 'IfcWall', silent=True) or [])
                if actual != report[key]: raise RuntimeError('IFC round-trip count mismatch: '+kind)
            report['validation'] = {'native_parse': True, 'counts_verified': True,
                                    'ida_ice_verified': False, 'schema_certified': False}
            if overwrite: os.replace(candidate, target)
            else:
                with target.open('xb') as stream:
                    try: stream.write(candidate.read_bytes())
                    except BaseException:
                        stream.close(); target.unlink(missing_ok=True); raise
        return report

    class _Writer:
        def __init__(self, tol, origin=(0, 0, 0)):
            self.tol = tol
            self.rows = []
            self.types = {}
            self.materials = {}
            self.type_products = {}
            self.report = dict(schema='IFC2X3', target='IDA ICE 4.8 / 5.x beta',
                buildings=0, storeys=0, spaces=0, walls=0, slabs=0, roofs=0,
                windows=0, doors=0, openings=0, unfilled_openings=0, faces=0, virtual_boundaries=0,
                warnings=[], space_geometry=[], construction_assumptions=[],
                application_verified=False, simulation_ready=False)
            person = self.add('IFCPERSON', '$', self.s('Jabi'), self.s('Wassim'), '$', '$', '$', '$', '$')
            org = self.add('IFCORGANIZATION', '$', self.s('TopologicPy'), '$', '$', '$')
            actor = self.add('IFCPERSONANDORGANIZATION', person, org, '$')
            app = self.add('IFCAPPLICATION', org, self.s('1.0'), self.s('TopologicPy IFC export'), self.s('TopologicPy'))
            self.owner = self.add('IFCOWNERHISTORY', actor, app, '$', '.ADDED.', '$', '$', '$', str(int(time.time())))
            self.world = self.axis([0, 0, 0])
            self.context = self.add('IFCGEOMETRICREPRESENTATIONCONTEXT', '$', self.s('Model'), '3', self.n(min(tol,1e-7)), self.world, '$')
            units = self.add('IFCUNITASSIGNMENT', self.seq([
                self.add('IFCSIUNIT', '*', '.LENGTHUNIT.', '$', '.METRE.'),
                self.add('IFCSIUNIT', '*', '.AREAUNIT.', '$', '.SQUARE_METRE.'),
                self.add('IFCSIUNIT', '*', '.VOLUMEUNIT.', '$', '.CUBIC_METRE.'),
                self.add('IFCSIUNIT', '*', '.PLANEANGLEUNIT.', '$', '.RADIAN.')]))
            self.project = self.add('IFCPROJECT', self.guid('project'), self.owner, self.s('TopologicPy analytical model'), '$', '$', '$', '$', self.seq([self.context]), units)
            self.site_placement = self.placement('$', list(origin))
            self.site = self.add('IFCSITE', self.guid('site'), self.owner, self.s('Analytical site'), '$', '$', self.site_placement, '$', '$', '.ELEMENT.', '$', '$', '$', '$', '$')
            self.aggregate(self.project, [self.site])

        def add(self, kind, *args):
            self.rows.append(f'#{len(self.rows)+1}={kind}('+','.join(args)+');')
            return '#'+str(len(self.rows))

        @staticmethod
        def s(value):
            value = str(value).replace('\\', '\\\\').replace("'", "''")
            return "'"+''.join(c if 32 <= ord(c) < 127 and c != ';' else '\\X2\\'+c.encode('utf-16-be').hex().upper()+'\\X0\\' for c in value)+"'"

        @staticmethod
        def seq(values): return '('+','.join(values)+')'

        @staticmethod
        def n(value):
            value = float(value)
            if not math.isfinite(value): raise ValueError('Nonfinite coordinate/property.')
            out = f'{value:.10f}'.rstrip('0')
            return out if '.' in out else out+'.'

        def guid(self, key):
            number = uuid.uuid5(uuid.NAMESPACE_URL, 'topologicpy/ida-ifc/'+key).int
            alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$'
            out = ''
            for _ in range(22): out = alphabet[number % 64]+out; number //= 64
            return self.s(out)

        def point(self, p, precision=10):
            for v in p:self.n(v)
            return self.add('IFCCARTESIANPOINT',self.seq([self.n(v) if precision==10 else format(float(v),f'.{precision}f') for v in p]))
        def direction(self, p): return self.add('IFCDIRECTION', self.seq([self.n(v) for v in p]))
        def axis(self, origin, z=(0, 0, 1), x=(1, 0, 0)):
            return self.add('IFCAXIS2PLACEMENT3D', self.point(origin), self.direction(z), self.direction(x))
        def placement(self, parent, origin, z=(0, 0, 1), x=(1, 0, 0)):
            return self.add('IFCLOCALPLACEMENT', parent, self.axis(origin, z, x))
        def aggregate(self, parent, children):
            if children: self.add('IFCRELAGGREGATES', self.guid('aggregate/'+parent+'/'+','.join(children)), self.owner, '$', '$', parent, self.seq(children))
        def contain(self, storey, children):
            if children: self.add('IFCRELCONTAINEDINSPATIALSTRUCTURE', self.guid('contain/'+storey), self.owner, '$', '$', self.seq(children), storey)

        def properties(self, product, values, name='TopologicSpace_Dictionary'):
            props = []
            for key, value in sorted(values.items()):
                if value is None: continue
                if isinstance(value, bool): typed = 'IFCBOOLEAN('+('.T.' if value else '.F.')+')'
                elif isinstance(value, (int, float)): typed = 'IFCREAL('+self.n(value)+')'
                elif isinstance(value, str): typed = 'IFCTEXT('+self.s(value)+')'
                else: typed = 'IFCTEXT('+self.s(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')))+')'
                props.append(self.add('IFCPROPERTYSINGLEVALUE', self.s(key), '$', typed, '$'))
            if props:
                pset = self.add('IFCPROPERTYSET', self.guid(product+'/'+name), self.owner, self.s(name), '$', self.seq(props))
                self.add('IFCRELDEFINESBYPROPERTIES', self.guid('properties/'+pset), self.owner, '$', '$', self.seq([product]), pset)

        def provenance(self, product, records, kind):
            """Only exact references to authoritative native TPY identities."""
            ids=set()
            for raw, data in records:
                if isinstance(data,dict) and data.get('tpy_id'):
                    ids.add(data['tpy_id']);continue
                candidates=self._tpy_refs.get((kind,str(raw)),[])
                if kind=='aperture' and isinstance(data,dict) and data.get('boundary_id'):
                    host=str(data['boundary_id'])
                    candidates=[d for d in candidates if str(d.get('host_boundary_id'))==host]
                if candidates:
                    ids.update(d['tpy_id'] for d in candidates)
                else:
                    self.warn('TPY_REFERENCE_UNMATCHED',str(raw),'No verified native TPY '+kind+' reference; no provenance association invented.')
            if ids:
                self.properties(product, {'TPY_IDs':sorted(ids)}, 'TopologicSpace_TPYReference')

        def polyline(self, ring, close=True):
            points = list(ring)
            if close: points = points+[points[0]]
            return self.add('IFCPOLYLINE', self.seq([self.point(p) for p in points]))

        def shape(self, body, rep='SweptSolid', extra=()):
            representation = self.add('IFCSHAPEREPRESENTATION', self.context, self.s('Body'), self.s(rep), self.seq([body]))
            return self.add('IFCPRODUCTDEFINITIONSHAPE', '$', '$', self.seq([representation]+list(extra)))

        def extrude(self, ring, depth, holes=(), position=None):
            from shapely.geometry import Polygon
            serialized=Polygon([[float(self.n(c)) for c in p] for p in ring],
                [[[float(self.n(c)) for c in p] for p in hole] for hole in holes])
            if not serialized.is_valid or serialized.area <= self.tol**2 or depth <= self.tol:
                raise ValueError('IFC extrusion has a collapsed or invalid serialized profile.')
            outer = self.polyline(ring)
            if holes:
                profile = self.add('IFCARBITRARYPROFILEDEFWITHVOIDS', '.AREA.', '$', outer, self.seq([self.polyline(h) for h in holes]))
            else: profile = self.add('IFCARBITRARYCLOSEDPROFILEDEF', '.AREA.', '$', outer)
            return self.add('IFCEXTRUDEDAREASOLID', profile, position or self.world, self.direction([0, 0, 1]), self.n(depth))

        def brep(self, faces, origin):
            refs = []
            for outer, holes in faces:
                bounds = []
                for index, ring in enumerate([outer]+list(holes)):
                    loop = self.add('IFCPOLYLOOP', self.seq([self.point([p[i]-origin[i] for i in range(3)]) for p in ring]))
                    bounds.append(self.add('IFCFACEOUTERBOUND' if index == 0 else 'IFCFACEBOUND', loop, '.T.'))
                refs.append(self.add('IFCFACE', self.seq(bounds)))
            return self.shape(self.add('IFCFACETEDBREP', self.add('IFCCLOSEDSHELL', self.seq(refs))), 'Brep')

        def boundary(self, space, element, identity, virtual=False, external=False, native_id=None):
            refs=sorted({d['tpy_id'] for d in self._tpy_refs.get(('face',str(native_id)),[])})
            self.add('IFCRELSPACEBOUNDARY', self.guid(identity), self.owner, self.s('Analytical first-level boundary'),
                self.s(json.dumps(refs,separators=(',',':'))) if refs else '$', space, element, '$', '.VIRTUAL.' if virtual else '.PHYSICAL.', '.EXTERNAL.' if external else '.INTERNAL.')

        def construction(self, product, key, name, layers, thickness, axis='AXIS2', offset=0.):
            signature = (key, name, tuple((l['name'], l['thickness']) for l in layers))
            if signature not in self.materials:
                layerrefs = []
                for layer in layers:
                    mat = self.add('IFCMATERIAL', self.s(layer['name']))
                    layerrefs.append(self.add('IFCMATERIALLAYER', mat, self.n(layer['thickness']), '.U.'))
                layer_set = self.add('IFCMATERIALLAYERSET', self.seq(layerrefs), self.s(name))
                self.materials[signature] = layer_set
            layer_set = self.materials[signature]
            usage = self.add('IFCMATERIALLAYERSETUSAGE', layer_set, '.'+axis+'.', '.POSITIVE.', self.n(offset))
            self.add('IFCRELASSOCIATESMATERIAL', self.guid('material/'+product), self.owner, '$', '$', self.seq([product]), usage)
            if signature not in self.types:
                if key == 'wall':
                    typ = self.add('IFCWALLTYPE', self.guid('type/'+str(signature)), self.owner, self.s(name), '$', '$', '$', '$', '$', '$', '.NOTDEFINED.')
                else:
                    typ = self.add('IFCSLABTYPE', self.guid('type/'+str(signature)), self.owner, self.s(name), '$', '$', '$', '$', '$', '$', '.ROOF.' if key == 'roof' else '.FLOOR.')
                self.types[signature] = typ
                self.add('IFCRELASSOCIATESMATERIAL', self.guid('typemat/'+typ), self.owner, '$', '$', self.seq([typ]), layer_set)
            self.type_products.setdefault(self.types[signature], []).append(product)

        @staticmethod
        def dictionary(shape):
            from topologicpy.Topology import Topology
            from topologicpy.Dictionary import Dictionary
            d = Topology.Dictionary(shape, silent=True)
            return dict(d) if isinstance(d, dict) else Dictionary.PythonDictionary(d, silent=True) or {}

        @staticmethod
        def native_faces(cell):
            from topologicpy.Topology import Topology
            from topologicpy.Face import Face
            from topologicpy.Wire import Wire
            from topologicpy.Vertex import Vertex
            def ring(w): return [Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(w)]
            return [(ring(Face.ExternalBoundary(f)), [ring(w) for w in Face.InternalBoundaries(f) or []]) for f in Topology.Faces(cell)]

        def warn(self, code, identity, detail):
            self.report['warnings'].append(dict(code=code, id=identity, detail=detail))

        def layers(self, record, evidence, default, kind):
            candidates = [evidence[s] for s in record.get('sources', []) if s in evidence]
            stacks = []
            for candidate in candidates:
                layers = []
                for layer in candidate.get('materials', []):
                    if not isinstance(layer, dict): continue
                    thickness = layer.get('thickness_m', layer.get('thickness', layer.get('LayerThickness', 0)))
                    if isinstance(thickness, (int, float)) and math.isfinite(thickness) and thickness > self.tol:
                        layers.append(dict(name=str(layer.get('name') or layer.get('material') or 'Unnamed source material'), thickness=float(thickness)))
                if layers: stacks.append(layers)
            if stacks and all(s == stacks[0] for s in stacks):
                layers = stacks[0]
                thickness = sum(l['thickness'] for l in layers)
                name = 'Source '+kind+' / '+' / '.join(l['name'] for l in layers)+' / '+hashlib.sha256(json.dumps(layers, sort_keys=True).encode()).hexdigest()[:10]
                return name, layers, thickness, 'source_layer_stack'
            name = f'ASSUMED {kind} {default*1000:g}mm - map in IDA ICE'
            layers = [dict(name='UNSPECIFIED - thermal properties require mapping', thickness=default)]
            self.report['construction_assumptions'].append(dict(boundary=record['id'], type=kind, thickness_m=default,
                basis='missing_or_conflicting_source_layers', source_elements=record.get('sources', [])))
            return name, layers, default, 'assumed'

        def build(self, result, wall_t, slab_t, roof_t):
            import numpy as np
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            from topologicpy.Topology import Topology
            usable = [b for b in result.building_models if b.topology is not None]
            if not usable: raise ValueError('No usable analytical building.')
            for bi, building in enumerate(usable):
                prefix = f'building/{bi}/{building.building_id}'
                
                from collections import defaultdict
                self._tpy_refs=defaultdict(list)
                for kind,shape,key in _analytical_export_elements(building.topology):
                    d=self.dictionary(shape)
                    if d.get('tpy_id'):
                        alias=(kind,str(d.get(key) if key else building.building_id))
                        if not any(x['tpy_id']==d['tpy_id'] for x in self._tpy_refs[alias]):self._tpy_refs[alias].append(d)
                cells = [building.topology] if Topology.IsInstance(building.topology, 'Cell') else Topology.Cells(building.topology)
                source_spaces = {r['id']: r for r in building.spaces}
                rooms = {}
                for cell in cells:
                    d = self.dictionary(cell); identity = d.get('bim2bem_space_id')
                    if identity not in source_spaces or identity in rooms: raise ValueError('Missing or duplicate native space identity.')
                    faces = self.native_faces(cell)
                    pts = [p for ring, _ in faces for p in ring]
                    low, high = min(p[2] for p in pts), max(p[2] for p in pts)
                    floors = [Polygon([(p[0], p[1]) for p in ring], [[(p[0], p[1]) for p in hole] for hole in holes])
                        for ring, holes in faces if max(abs(p[2]-low) for p in ring) < self.tol]
                    if not floors: raise ValueError('Space has no horizontal floor: '+str(identity))
                    footprint = unary_union(floors).simplify(self.tol, preserve_topology=True)
                    if footprint.geom_type != 'Polygon' or not footprint.is_valid: raise ValueError('Invalid/disconnected room footprint: '+str(identity))
                    top_faces = [Polygon([(p[0], p[1]) for p in ring], [[(p[0],p[1]) for p in h] for h in holes])
                        for ring,holes in faces if max(abs(p[2]-high) for p in ring)<self.tol]
                    top_shape = unary_union(top_faces)
                    is_prism = bool(top_faces) and footprint.symmetric_difference(top_shape).area < self.tol**2
                    for ring,holes in faces:
                        q=np.array(ring); n=np.zeros(3)
                        for j in range(len(q)): n+=np.cross(q[j],q[(j+1)%len(q)])
                        length=np.linalg.norm(n)
                        if length and self.tol < abs(n[2]/length) < 1-self.tol: is_prism=False
                    rooms[identity] = dict(record=source_spaces[identity], dictionary=d, faces=faces, footprint=footprint,
                        low=low, high=high, prismatic=is_prism)
                origin = [min(r['footprint'].bounds[0] for r in rooms.values()), min(r['footprint'].bounds[1] for r in rooms.values()), min(r['low'] for r in rooms.values())]
                bp = self.placement(self.site_placement, origin)
                b = self.add('IFCBUILDING', self.guid(prefix), self.owner, self.s(building.building_id or f'Building {bi+1}'), '$', '$', bp, '$', '$', '.ELEMENT.', '0.', '0.', '$')
                self.aggregate(self.site, [b]); self.report['buildings'] += 1
                self.provenance(b, [(building.building_id, self.dictionary(building.topology))], 'building')
                # Actual level geometry determines storeys; retain source labels.
                levels = sorted({round(r['low'], 5) for r in rooms.values()})
                storeys = {}; contents = {}; aggregates = {}
                for si, level in enumerate(levels):
                    sp = self.placement(bp, [0, 0, level-origin[2]])
                    st = self.add('IFCBUILDINGSTOREY', self.guid(prefix+'/level/'+str(level)), self.owner,
                        self.s('Storey '+str(si+1)), '$', '$', sp, '$', '$', '.ELEMENT.', self.n(level-origin[2]))
                    storeys[level] = (st, sp); contents[level] = []; aggregates[level] = []
                    self.report['storeys'] += 1
                self.aggregate(b, [s[0] for s in storeys.values()])
                for identity, r in rooms.items(): r['level'] = min(levels, key=lambda z: abs(z-r['low']))
                evidence = {e['id']: e for e in getattr(building, 'editable_plan', {}).get('construction_evidence', [])}
                wall_regions = []; floor_cuts = {}; ceiling_cuts = {}; hosts = {}
                boundaries = list(building.boundaries)
                self.report['faces'] += len(boundaries)
                # Merge collinear wall fragments by native ownership, plane and
                # material evidence before creating walls. Tiny imprints should
                # not become hundreds of separately imported short walls.
                groups = {}
                for record in boundaries:
                    p = np.array(record['vertices'], dtype=float)
                    normal = np.zeros(3)
                    for i in range(len(p)): normal += np.cross(p[i], p[(i+1) % len(p)])
                    norm = np.linalg.norm(normal)
                    if norm < self.tol**2: raise ValueError('Degenerate analytical boundary.')
                    normal /= norm
                    owners = [o for o in record['owners'] if o in rooms]
                    if not owners: raise ValueError('Boundary lacks a native room owner.')
                    virtual = record.get('physical_or_virtual') == 'virtual'
                    if virtual:
                        hosts[record['id']] = dict(virtual=True, owners=owners)
                        self.report['virtual_boundaries'] += 1
                        continue
                    vertical = abs(normal[2]) < self.tol
                    if vertical:
                        if normal[0] < -self.tol or (abs(normal[0]) <= self.tol and normal[1] < 0): normal = -normal
                        plane = float(p[0]@normal)
                        key = (tuple(sorted(owners)), tuple(round(float(v), 5) for v in normal), round(plane, 5),
                               tuple(sorted(record.get('sources', []))), record.get('physical_or_virtual'))
                        groups.setdefault(key, []).append((record, p, normal))
                    else:
                        self.horizontal(record, p, normal, rooms, storeys, contents, origin, prefix,
                            evidence, slab_t, roof_t, wall_t, hosts, floor_cuts, ceiling_cuts)
                for group in groups.values():
                    self.wall(group, rooms, storeys, contents, origin, prefix, evidence, wall_t, hosts, wall_regions)
                # Write derived clear spaces after all construction geometry exists.
                for identity, room in rooms.items():
                    level = room['level']; st, sp = storeys[level]
                    local_origin = [origin[0], origin[1], level]
                    footprint = room['footprint']; low = room['low']; high = room['high']
                    adjusted = footprint
                    if room['prismatic']:
                        strips = [poly for owners, poly in wall_regions if identity in owners]
                        if strips: adjusted = footprint.difference(unary_union(strips)).simplify(self.tol, preserve_topology=True)
                        low += floor_cuts.get(identity, 0); high -= ceiling_cuts.get(identity, 0)
                        if adjusted.geom_type != 'Polygon' or adjusted.is_empty or not adjusted.is_valid or adjusted.area <= max(self.tol**2,footprint.area*1e-10) or high <= low+self.tol:
                            self.warn('CLEAR_SPACE_UNSUPPORTED',identity,'Construction offsets collapse or disconnect the room. Native analytical BREP retained without room-side offsets.')
                            room['prismatic']=False
                            adjusted=footprint;low=room['low'];high=room['high']
                    if room['prismatic']:
                        ring = [[x-origin[0], y-origin[1]] for x,y in adjusted.exterior.coords[:-1]]
                        holes=[[[x-origin[0],y-origin[1]] for x,y in h.coords[:-1]] for h in adjusted.interiors]
                        if holes:self.warn('SPACE_FOOTPRINT_HOLES',identity,'Holes are retained in IFC but legacy IDA may ignore them; review before simulation.')
                        try:body = self.extrude(ring, high-low,holes)
                        except ValueError as error:
                            if 'collapsed or invalid serialized profile' not in str(error):raise
                            self.warn('SERIALIZED_CLEAR_SPACE_UNSUPPORTED',identity,
                                'Construction offsets cannot be serialized as a valid clear-space profile. Exact native analytical BREP retained without room-side offsets.')
                            room['prismatic']=False;adjusted=footprint;low=room['low'];high=room['high']
                    if room['prismatic']:
                        fp = self.add('IFCSHAPEREPRESENTATION', self.context, self.s('FootPrint'), self.s('Curve2D'), self.seq([self.polyline(ring)]+[self.polyline(h) for h in holes]))
                        representation = self.shape(body, extra=[fp]); rp = self.placement(sp,[0,0,low-level])
                        volume = adjusted.area*(high-low)
                        mode = 'derived_clear_prism'
                    else:
                        representation = self.brep(room['faces'], local_origin); rp = self.placement(sp,[0,0,0])
                        volume = room['record'].get('analytical_volume'); mode = 'native_brep_requires_review'
                        self.warn('COMPLEX_SPACE', identity, 'Native BREP retained; room-side thickness offsets not applied. IDA may simplify the shape.')
                    r = room['record']; name = room['dictionary'].get('TOPOLOGIC_name') or r.get('name') or identity
                    product = self.add('IFCSPACE', self.guid(prefix+'/space/'+str(identity)), self.owner, self.s(name), '$', '$', rp,
                        representation, self.s(r.get('role', 'room')), '.ELEMENT.', '.INTERNAL.', '$')
                    room['product'] = product; aggregates[level].append(product); self.report['spaces'] += 1
                    self.properties(product, {'geometry_mode': mode, 'simulation_ready':False}, 'TopologicSpace_ExportInfo')
                    self.provenance(product, [(identity, room['dictionary'])], 'cell')
                    quantities=[self.add('IFCQUANTITYAREA',self.s('NetFloorArea'),'$','$',self.n(adjusted.area))]
                    if volume is not None:quantities.append(self.add('IFCQUANTITYVOLUME',self.s('NetVolume'),'$','$',self.n(volume)))
                    quantity=self.add('IFCELEMENTQUANTITY',self.guid('quantities/'+product),self.owner,self.s('BaseQuantities'),'$','$',self.seq(quantities))
                    self.add('IFCRELDEFINESBYPROPERTIES',self.guid('quantityrel/'+product),self.owner,'$','$',self.seq([product]),quantity)
                    self.report['space_geometry'].append(dict(building=bi+1, id=identity, name=str(name), mode=mode,
                        analytical_volume_m3=r.get('analytical_volume'), exported_volume_m3=volume,
                        exported_floor_area_m2=adjusted.area, source_storey=r.get('storey')))
                    if any(math.dist(a,b) < .5 for a,b in zip(adjusted.exterior.coords, list(adjusted.exterior.coords)[1:])):
                        self.warn('SHORT_SPACE_EDGE', identity, 'Footprint has edges shorter than 0.5 m; IDA may merge vertices.')
                for record in boundaries:
                    host = hosts[record['id']]
                    for owner in host['owners']:
                        self.boundary(rooms[owner]['product'], host.get('product', '$'), prefix+'/boundary/'+str(record['id'])+'/'+str(owner),
                            host.get('virtual', False), len(host['owners']) == 1, native_id=record['id'])
                seen_openings=set()
                for opening in building.openings:
                    if opening['id'] in seen_openings: raise ValueError('Duplicate opening identity: '+str(opening['id']))
                    seen_openings.add(opening['id'])
                    self.opening(opening, hosts, rooms, storeys, contents, prefix)
                for level, (st, _) in storeys.items():
                    self.aggregate(st, aggregates[level]); self.contain(st, contents[level])
            source_shading=getattr(result,'shading_surfaces',[])
            shading=_analytical_shading_panels(source_shading,triangulate=True)
            if shading:
                products=[]
                for record in shading:
                    bounds=[]
                    for i,ring in enumerate([record['vertices']]+record.get('holes',[])):
                        loop=self.add('IFCPOLYLOOP',self.seq([self.point(p,precision=12) for p in ring]))
                        bounds.append(self.add('IFCFACEOUTERBOUND' if i==0 else 'IFCFACEBOUND',loop,'.T.'))
                    face=self.add('IFCFACE',self.seq(bounds))
                    connected=self.add('IFCCONNECTEDFACESET',self.seq([face]))
                    surface=self.add('IFCFACEBASEDSURFACEMODEL',self.seq([connected]))
                    if record['dictionary'].get('glazing_geometry'):
                        colour=self.add('IFCCOLOURRGB','$','0.','1.','1.')
                        rendering=self.add('IFCSURFACESTYLERENDERING',colour,'1.','$','$','$','$','$','$','.NOTDEFINED.')
                        style=self.add('IFCSURFACESTYLE',self.s('Transparent source glazing context'),'.BOTH.',self.seq([rendering]))
                        assignment=self.add('IFCPRESENTATIONSTYLEASSIGNMENT',self.seq([style]))
                        self.add('IFCSTYLEDITEM',surface,self.seq([assignment]),'$')
                    representation=self.shape(surface,'SurfaceModel')
                    product=self.add('IFCBUILDINGELEMENTPROXY',self.guid('shading/'+str(record['id'])),self.owner,
                        self.s(record['id']),self.s('Exterior shading surface from original IFC'),self.s('ExteriorShading'),
                        self.placement(self.site_placement,[0,0,0]),representation,'$','.ELEMENT.')
                    self.properties(product,{'IsExternal':True,'surface_role':'exterior_shading'}, 'TopologicSpace_ExportInfo')
                    self.provenance(product, [(record['id'], record['dictionary'])], 'shade')
                    products.append(product)
                self.contain(self.site,products)
                group=self.add('IFCGROUP',self.guid('exterior-shading-group'),self.owner,self.s('Exterior shading surfaces'),'$',self.s('ExteriorShading'))
                self.add('IFCRELASSIGNSTOGROUP',self.guid('exterior-shading-members'),self.owner,'$','$',self.seq(products),'$',group)
            self.report['shading_surfaces']=len(shading)
            self.report['source_shading_surfaces']=len(source_shading)
            if self.report['walls'] < 4:
                self.warn('FEW_WALLS', 'site', 'Fewer than four physical wall products; legacy IDA import may reject this model.')
            for typ, products in self.type_products.items():
                self.add('IFCRELDEFINESBYTYPE', self.guid('typeof/'+typ), self.owner, '$', '$', self.seq(products), typ)
            return self.report

        def wall(self, group, rooms, storeys, contents, origin, prefix, evidence, default, hosts, strips):
            import numpy as np
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            record, first, normal = group[0]
            tangent = np.array([normal[1], -normal[0], 0.])
            base = first[0]
            polygons = [Polygon([(float((v-base)@tangent), float(v[2])) for v in p]) for _,p,_ in group]
            merged = unary_union(polygons)
            pieces = list(merged.geoms) if hasattr(merged, 'geoms') else [merged]
            owners = record['owners']; room = rooms[owners[0]]
            level = room['level']; st, sp = storeys[level]
            name, layers, thickness, basis = self.layers(record, evidence, default, 'wall')
            for pi, poly in enumerate(pieces):
                if poly.interiors: raise ValueError('Wall gross outline contains an unsupported hole.')
                a,z0,b,z1 = poly.bounds
                # A prism wall is exact for rectangular vertical analytical faces.
                rectangular = abs(poly.area-(b-a)*(z1-z0)) <= max(self.tol, poly.area*1e-7)
                anchor = base+tangent*a; anchor[2] = z0
                left = np.array([-tangent[1], tangent[0], 0.])
                offset = -thickness/2
                if len(owners) == 1:
                    # Determine inward direction from the owning native footprint.
                    from shapely.geometry import Point
                    mid = anchor+tangent*(b-a)/2
                    probe = mid+left*max(self.tol*10, .001)
                    inward = rooms[owners[0]]['footprint'].covers(Point(probe[0],probe[1]))
                    offset = 0 if inward else -thickness
                placement = self.placement(sp, [anchor[0]-origin[0],anchor[1]-origin[1],z0-level], x=tangent)
                axis = self.add('IFCSHAPEREPRESENTATION', self.context, self.s('Axis'), self.s('Curve2D'), self.seq([self.polyline([[0,0],[b-a,0]],False)]))
                rectangle = [[0,offset],[b-a,offset],[b-a,offset+thickness],[0,offset+thickness]]
                if rectangular:
                    body = self.extrude(rectangle,z1-z0)
                else:
                    outline=[[x-a,-(z-z0)] for x,z in poly.exterior.coords[:-1]]
                    body=self.extrude(outline,thickness,position=self.axis([0,offset,0],z=(0,1,0)))
                    self.warn('NONRECTANGULAR_WALL',record['id'],'Wall profile retained as an arbitrary swept solid; verify IDA simplification.')
                representation = self.shape(body, extra=[axis])
                product = self.add('IFCWALLSTANDARDCASE' if rectangular else 'IFCWALL', self.guid(prefix+'/wall/'+str(record['id'])+'/'+str(pi)), self.owner,
                    self.s(name+' / '+str(record['id'])), '$', '$', placement, representation, '$')
                contents[level].append(product); self.report['walls'] += 1
                self.construction(product, 'wall', name, layers, thickness, offset=offset)
                self.properties(product, {'IsExternal':len(owners)==1,'Reference':name}, 'Pset_WallCommon')
                self.properties(product, {'thickness_basis':basis, 'thickness_m':thickness, 'construction_mapping_required':True}, 'TopologicSpace_ExportInfo')
                coords = [anchor+tangent*x+left*y for x,y in rectangle]
                strips.append((owners, Polygon([(p[0],p[1]) for p in coords])))
                contributing = []
                for r,p,n in group:
                    projected = Polygon([(float((v-base)@tangent),float(v[2])) for v in p])
                    if poly.intersection(projected).area > self.tol**2:
                        contributing.append((r['id'], {}))
                        hosts[r['id']] = dict(product=product, placement=placement, owners=owners, anchor=anchor,
                            tangent=tangent,left=left,thickness=thickness,offset=offset,length=b-a,low=z0,high=z1,level=level)

                self.provenance(product, contributing, 'face')

        def horizontal(self, record, points, normal, rooms, storeys, contents, origin, prefix,
                       evidence, slab_t, roof_t, wall_t, hosts, floors, ceilings):
            import numpy as np
            owners = record['owners']; room = rooms[owners[0]]
            horizontal = abs(normal[2]) > 1-self.tol
            center_z = float(np.mean(points[:,2]))
            inclined_wall = abs(normal[2]) < .70710678
            top = not inclined_wall and len(owners)==1 and center_z > (room['low']+room['high'])/2
            kind = 'wall' if inclined_wall else ('roof' if top else 'slab')
            name,layers,thickness,basis = self.layers(record,evidence,wall_t if inclined_wall else (roof_t if top else slab_t),kind)
            level = room['level']; st,sp = storeys[level]
            if normal[2]<0: points = points[::-1]; normal = -normal
            x = points[1]-points[0]; x /= np.linalg.norm(x)
            y = np.cross(normal,x); anchor = points[0]
            ring = [[float((p-anchor)@x),float((p-anchor)@y)] for p in points]
            # External analytical surfaces describe the outer enclosure; shared
            # slab planes are centre surfaces. Construction extends into rooms.
            offset = -thickness if top else (0 if len(owners)==1 else -thickness/2)
            if inclined_wall and len(owners)==1:
                toward=np.array(room['record']['seed'])-anchor
                offset=0 if toward@normal>0 else -thickness
            placement = self.placement(sp,[anchor[0]-origin[0],anchor[1]-origin[1],anchor[2]-level],z=normal,x=x)
            holes = [[[float((np.array(p)-anchor)@x),float((np.array(p)-anchor)@y)] for p in h] for h in record.get('holes',[])]
            body = self.extrude(ring,thickness,holes,position=self.axis([0,0,offset]))
            args=[self.guid(prefix+'/'+kind+'/'+str(record['id'])),self.owner,self.s(name+' / '+str(record['id'])),'$','$',placement,self.shape(body),'$']
            if not inclined_wall:args.append('.ROOF.' if top else '.FLOOR.')
            product = self.add('IFCWALL' if inclined_wall else 'IFCSLAB',*args)
            contents[level].append(product); self.report['walls' if inclined_wall else ('roofs' if top else 'slabs')]+=1
            self.construction(product,kind,name,layers,thickness,axis='AXIS3',offset=offset)
            self.properties(product,{'IsExternal':len(owners)==1,'Reference':name},'Pset_WallCommon' if inclined_wall else 'Pset_SlabCommon')
            self.properties(product,{'thickness_basis':basis}, 'TopologicSpace_ExportInfo')
            self.provenance(product, [(record['id'], {})], 'face')
            hosts[record['id']] = dict(product=product,placement=placement,owners=owners,panel=True,
                anchor=anchor,x=x,y=y,offset=offset,thickness=thickness,ring=ring,level=level)
            if horizontal:
                for owner in owners:
                    r=rooms[owner]; cut=thickness if len(owners)==1 else thickness/2
                    if abs(center_z-r['low'])<self.tol: floors[owner]=max(floors.get(owner,0),cut)
                    elif abs(center_z-r['high'])<self.tol: ceilings[owner]=max(ceilings.get(owner,0),cut)
            else: self.warn('INCLINED_ENCLOSURE',record['id'],'Inclined wall/slab/roof retained. Check imported enclosure and adjacent space simplification.')

        @staticmethod
        def unfilled(opening):
            return str(opening.get('kind','window')).strip().lower() in {'void','hole','opening','air','airboundary','air_boundary'}

        def record_unfilled(self, void, opening):
            self.provenance(void, [(opening['id'], opening)], 'aperture')
            self.properties(void, {'opening_kind':'unfilled','construction_mapping_required':False}, 'TopologicSpace_ExportInfo')
            self.report['openings']+=1
            self.report['unfilled_openings']+=1

        def opening(self, opening, hosts, rooms, storeys, contents, prefix):
            import numpy as np
            host=hosts.get(opening.get('boundary_id'))
            if not host or host.get('virtual'):
                self.warn('OPENING_NOT_EXPORTED',opening['id'],'Opening lacks a supported vertical wall host; native TPY retains it.')
                return
            if host.get('panel'):
                self.panel_opening(opening,host,contents,prefix)
                return
            points=np.array(opening['vertices'],dtype=float); anchor=host['anchor']; tangent=host['tangent']
            xs=[float((p-anchor)@tangent) for p in points]; zs=[float(p[2]-anchor[2]) for p in points]
            lowx,highx=min(xs),max(xs); lowz,highz=min(zs),max(zs)
            if lowx < -self.tol or highx > host['length']+self.tol or lowz < -self.tol or highz > host['high']-host['low']+self.tol:
                raise ValueError('Opening extends outside its wall: '+str(opening['id']))
            if highx-lowx <= self.tol or highz-lowz <= self.tol: raise ValueError('Degenerate opening.')
            from shapely.geometry import Polygon
            if self.unfilled(opening):
                polygon=Polygon(zip(xs,zs))
                if not polygon.is_valid or polygon.area<=self.tol**2:raise ValueError('Invalid unfilled wall opening: '+str(opening['id']))
                depth=host['thickness']; y=host['offset']
                op=self.placement(host['placement'],[0,y+depth,0],z=[0,-1,0],x=[1,0,0])
                geom=self.shape(self.extrude(list(polygon.exterior.coords)[:-1],depth))
                void=self.add('IFCOPENINGELEMENT',self.guid(prefix+'/void/'+str(opening['id'])),self.owner,self.s(opening['id']),'$','$',op,geom,'$')
                self.add('IFCRELVOIDSELEMENT',self.guid(prefix+'/voidrel/'+str(opening['id'])),self.owner,'$','$',host['product'],void)
                self.record_unfilled(void,opening)
                return
            if abs(Polygon(zip(xs,zs)).area-(highx-lowx)*(highz-lowz)) > self.tol:
                self.warn('OPENING_RECTANGULARISED',opening['id'],'IDA-oriented bounding rectangle replaces a nonrectangular opening.')
            depth=host['thickness']; y=host['offset']
            op=self.placement(host['placement'],[lowx,y,lowz])
            rect=[[0,0],[highx-lowx,0],[highx-lowx,depth],[0,depth]]
            geom=self.shape(self.extrude(rect,highz-lowz))
            void=self.add('IFCOPENINGELEMENT',self.guid(prefix+'/void/'+str(opening['id'])),self.owner,self.s(opening['id']), '$','$',op,geom,'$')
            self.add('IFCRELVOIDSELEMENT',self.guid(prefix+'/voidrel/'+str(opening['id'])),self.owner,'$','$',host['product'],void)
            isdoor=opening.get('kind','window').lower()=='door'; typ='IFCDOOR' if isdoor else 'IFCWINDOW'
            fillplacement=self.placement(op,[0,0,0])
            fillgeom=self.shape(self.extrude(rect,highz-lowz))
            fill=self.add(typ,self.guid(prefix+'/opening/'+str(opening['id'])),self.owner,self.s(opening['id']), '$','$',fillplacement,
                fillgeom,'$',self.n(highz-lowz),self.n(highx-lowx))
            self.add('IFCRELFILLSELEMENT',self.guid(prefix+'/fillrel/'+str(opening['id'])),self.owner,'$','$',void,fill)
            contents[host['level']].append(fill)
            common='Pset_DoorCommon' if isdoor else 'Pset_WindowCommon'
            self.properties(fill,{'IsExternal':len(host['owners'])==1,'Reference':'UNSPECIFIED door' if isdoor else 'UNSPECIFIED glazing'},common)
            self.provenance(void, [(opening['id'], opening)], 'aperture')
            self.provenance(fill, [(opening['id'], opening)], 'aperture')
            self.properties(fill,{'construction_mapping_required':True}, 'TopologicSpace_ExportInfo')
            # IFC2x3 styles supply stable names for IDA's mapping interface.
            stylename='UNSPECIFIED door - map in IDA ICE' if isdoor else 'UNSPECIFIED glazing - map in IDA ICE'
            if isdoor:
                style=self.add('IFCDOORSTYLE',self.guid(prefix+'/doorstyle/'+str(opening['id'])),self.owner,self.s(stylename),'$','$','$','$','$','.NOTDEFINED.','.NOTDEFINED.','.F.','.F.')
            else:
                style=self.add('IFCWINDOWSTYLE',self.guid(prefix+'/windowstyle/'+str(opening['id'])),self.owner,self.s(stylename),'$','$','$','$','$','.NOTDEFINED.','.NOTDEFINED.','.F.','.F.')
            self.add('IFCRELDEFINESBYTYPE',self.guid('style/'+fill),self.owner,'$','$',self.seq([fill]),style)
            self.report['doors' if isdoor else 'windows']+=1; self.report['openings']+=1

        def panel_opening(self, opening, host, contents, prefix):
            import numpy as np
            from shapely.geometry import Polygon
            p=np.array(opening['vertices']);anchor=host['anchor']
            coords=[(float((v-anchor)@host['x']),float((v-anchor)@host['y'])) for v in p]
            polygon=Polygon(coords)
            if not polygon.is_valid or polygon.area<=self.tol**2:raise ValueError('Invalid panel opening: '+str(opening['id']))
            if not Polygon(host['ring']).buffer(self.tol).covers(polygon):raise ValueError('Opening outside roof/slab host: '+str(opening['id']))
            if self.unfilled(opening):
                op=self.placement(host['placement'],[0,0,host['offset']])
                void=self.add('IFCOPENINGELEMENT',self.guid(prefix+'/void/'+str(opening['id'])),self.owner,self.s(opening['id']),'$','$',op,
                    self.shape(self.extrude(list(polygon.exterior.coords)[:-1],host['thickness'])),'$')
                self.add('IFCRELVOIDSELEMENT',self.guid(prefix+'/voidrel/'+str(opening['id'])),self.owner,'$','$',host['product'],void)
                self.record_unfilled(void,opening)
                return
            a,b,c,d=polygon.bounds
            if abs(polygon.area-(c-a)*(d-b))>self.tol:
                self.warn('OPENING_RECTANGULARISED',opening['id'],'Panel opening exported as a local-plane bounding rectangle.')
            rect=[[0,0],[c-a,0],[c-a,d-b],[0,d-b]]
            op=self.placement(host['placement'],[a,b,host['offset']])
            void=self.add('IFCOPENINGELEMENT',self.guid(prefix+'/void/'+str(opening['id'])),self.owner,self.s(opening['id']),'$','$',op,
                self.shape(self.extrude(rect,host['thickness'])),'$')
            self.add('IFCRELVOIDSELEMENT',self.guid(prefix+'/voidrel/'+str(opening['id'])),self.owner,'$','$',host['product'],void)
            door=opening.get('kind','window').lower()=='door'
            fill=self.add('IFCDOOR' if door else 'IFCWINDOW',self.guid(prefix+'/opening/'+str(opening['id'])),self.owner,self.s(opening['id']),'$','$',self.placement(op,[0,0,0]),
                self.shape(self.extrude(rect,host['thickness'])),'$',self.n(d-b),self.n(c-a))
            self.add('IFCRELFILLSELEMENT',self.guid(prefix+'/fillrel/'+str(opening['id'])),self.owner,'$','$',void,fill)
            contents[host['level']].append(fill)
            self.properties(fill,{'Reference':'UNSPECIFIED panel opening - map in IDA ICE','IsExternal':len(host['owners'])==1},'Pset_DoorCommon' if door else 'Pset_WindowCommon')
            self.provenance(void, [(opening['id'], opening)], 'aperture')
            self.provenance(fill, [(opening['id'], opening)], 'aperture')
            self.properties(fill,{'construction_mapping_required':True}, 'TopologicSpace_ExportInfo')
            style=self.add('IFCDOORSTYLE' if door else 'IFCWINDOWSTYLE',self.guid(prefix+'/panelstyle/'+str(opening['id'])),self.owner,
                self.s('UNSPECIFIED panel opening - map in IDA ICE'),'$','$','$','$','$','.NOTDEFINED.','.NOTDEFINED.','.F.','.F.')
            self.add('IFCRELDEFINESBYTYPE',self.guid('style/'+fill),self.owner,'$','$',self.seq([fill]),style)
            self.report['doors' if door else 'windows']+=1;self.report['openings']+=1

        def document(self):
            return "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('TopologicSpace IDA ICE analytical exchange; beta'),'2;1');\nFILE_NAME('analytical.ifc','',('Wassim Jabi'),('TopologicPy'),'TopologicPy','TopologicSpace','');\nFILE_SCHEMA(('IFC2X3'));\nENDSEC;\nDATA;\n"+'\n'.join(self.rows)+'\nENDSEC;\nEND-ISO-10303-21;\n'
