# Copyright (C) 2026
# Wassim Jabi <wassim.jabi@gmail.com>
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free Software
# Foundation, either version 3.0 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

from topologicpy.Core import Core
import shutil
import math
from collections import OrderedDict
import os
from os.path import exists
from datetime import datetime, timezone
import warnings

class EnergyModel:
    '''
    @staticmethod
    def ByOSMFile(file):
        """
        Creates an EnergyModel from the input OSM file path.

        Parameters
        ----------
        path : string
            The path to the input .OSM file.

        Returns
        -------
        openstudio.openstudiomodelcore.Model
            The OSM model.

        """
        if not file:
            print("EnergyModel.ByOSMFile - Error: The input path is not valid. Returning None.")
            return None
        osModel = file.read()
        if osModel.isNull():
            print("EnergyModel.ByOSMFile - Error: The openstudio model is null. Returning None.")
            return None
        else:
            osModel = osModel.get()
        return osModel

    '''

    @staticmethod
    def _ExportDictionary(topology):
        """Read the topology dictionary without interpreting thermal values."""
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary
        d = Topology.Dictionary(topology, silent=True)
        return d if isinstance(d, dict) else (Dictionary.PythonDictionary(d, silent=True) or {} if d is not None else {})

    @staticmethod
    def _ExportMetadata(dictionary, idKey='tpy_id', nameKey='TPY_name'):
        """Return only lightweight analytical references and operational labels.

        No IFC source property sets or complete topology dictionaries are copied.
        Source IDs are not inferred from names or IFC GlobalIds.
        """
        d = dictionary or {}
        result = {key: d[key] for key in ('bim2bem_space_id', 'bim2bem_boundary_id',
                    'opening_id', 'host_boundary_id', 'shading_id', 'building_id',
                    'kind', 'physical_or_virtual', 'glazing_geometry', 'surface_role',
                    'source_shading_id', 'tpy_parent_id', 'tpy_ids', 'tpy_building_id', 'tpy_cellcomplex_id') if d.get(key) is not None}
        if 'tpy_ids' in result:
            raw = result['tpy_ids']
            if isinstance(raw, str):
                import json
                try: raw = json.loads(raw)
                except (ValueError, TypeError): raw = [raw]
            if not isinstance(raw, (list, tuple, set)): raw = [raw]
            result['tpy_ids'] = sorted({str(v) for v in raw if v is not None and str(v).strip()})
        from topologicpy.SpaceClassification import get_key
        uid = get_key(d, idKey) if idKey else None
        if isinstance(uid, (str, int)) and not isinstance(uid, bool) and str(uid).strip():
            result['tpy_id'] = str(uid)
        elif idKey and not result.get('tpy_parent_id') and not result.get('tpy_ids'):
            warnings.warn('Energy export: input topology has no valid source ID for '+str(idKey)+'. Unresolved references are omitted.', RuntimeWarning, stacklevel=2)
        name = get_key(d,nameKey) if nameKey else None
        if name is not None and str(name).strip():
            result['tpy_name'] = str(name) # legacy external identity metadata
            result['TPY_name'] = str(name)
        # Preserve only selected classification fields, not all IFC properties.
        for k in ('TPY_type','TPY_role','TPY_typeSource','TPY_typeConfidence','TPY_conditioning'):
            v=get_key(d,k)
            if v is not None: result[k]=v
        return result

    @staticmethod
    def _SetOSMetadata(obj, dictionary, parent=None, idKey='tpy_id', nameKey='TPY_name'):
        import json
        metadata = EnergyModel._ExportMetadata(dictionary, idKey, nameKey)
        if parent is not None:
            from topologicpy.SpaceClassification import get_key
            uid = get_key(parent, idKey)
            if uid is not None and str(uid).strip():
                metadata['tpy_parent_id'] = str(uid)
        properties = obj.additionalProperties()
        for key, value in metadata.items():
            if not isinstance(value, (str, bool, int, float)):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            if properties.setFeature(key, value) is False:
                raise ValueError('OpenStudio rejected identity feature: ' + key)
        # OpenStudio's native gbXML translator recognises its CAD object ID
        # property. Keep tpy_id independently so that split/paired objects can
        # have separate native handles but still trace to one analytical face.
        cad_id = metadata.get('tpy_id') or metadata.get('tpy_parent_id')
        setter = getattr(obj, 'setCadObjectId', None)
        if cad_id and callable(setter) and setter(str(cad_id)) is False:
            raise ValueError('OpenStudio rejected CAD source reference: ' + str(cad_id))


    @staticmethod
    def _ImportOpenStudio(methodName: str = "EnergyModel", silent: bool = False):
        """
        Imports OpenStudio without attempting to install it. Returns None if unavailable.
        """
        try:
            import openstudio
            return openstudio
        except Exception:
            if not silent:
                warnings.warn(f"{methodName} - Error: Could not import openstudio. Please install openstudio manually. Returning None.")
            return None

    @staticmethod
    def _OptionalGet(opt, default=None):
        """
        Safely unwraps OpenStudio optional values and option-like objects.
        """
        try:
            if opt is None:
                return default
            if hasattr(opt, "is_initialized"):
                return opt.get() if opt.is_initialized() else default
            if hasattr(opt, "isNull"):
                return default if opt.isNull() else opt.get()
            if hasattr(opt, "get") and callable(getattr(opt, "get", None)):
                return opt.get()
            return opt
        except Exception:
            return default

    @staticmethod
    def _OSPath(path_str, openstudio):
        """
        Converts a string path to an OpenStudio path object when the binding exposes one.
        """
        if path_str is None:
            return None
        for candidate in (
            lambda p: openstudio.openstudioutilitiescore.toPath(p),
            lambda p: openstudio.toPath(p),
            lambda p: openstudio.path(p),
        ):
            try:
                return candidate(path_str)
            except Exception:
                pass
        return path_str

    @staticmethod
    def _SQLValue(value):
        """Escape a value inside an SQLite single-quoted literal."""
        value = str(value)
        if '\x00' in value:
            raise ValueError('SQL names cannot contain NUL characters.')
        return value.replace("'", "''")

    @staticmethod
    def _FloorLevels(levels, tolerance):
        """Cluster sorted elevations without transitive drift."""
        values = sorted(float(z) for z in levels)
        if not math.isfinite(tolerance) or tolerance <= 0 or not all(math.isfinite(z) for z in values):
            raise ValueError('Floor elevations and tolerance must be finite; tolerance must be positive.')
        result = []
        for z in values:
            if not result or z - result[-1] > tolerance:
                result.append(z)
        return result

    @staticmethod
    def _SQLFile(model):
        """
        Returns the initialized OpenStudio SQL file attached to the model, or None.
        """
        try:
            sql_opt = model.sqlFile()
        except Exception:
            return None
        return EnergyModel._OptionalGet(sql_opt, None)

    @staticmethod
    def _VectorOfString(optional_vector):
        """
        Safely converts an OpenStudio OptionalVectorString-like result to a list.
        """
        value = EnergyModel._OptionalGet(optional_vector, [])
        try:
            return list(value)
        except Exception:
            return []

    @staticmethod
    def _ObjectName(model_object, fallback=""):
        """
        Safely returns an OpenStudio object's name.
        """
        try:
            return EnergyModel._OptionalGet(model_object.name(), fallback)
        except Exception:
            return fallback

    @staticmethod
    def _RenderingColorRGB(model_object, default=None):
        """
        Safely returns [red, green, blue] rendering values for an OpenStudio object.
        """
        if default is None:
            default = [255, 255, 255]
        try:
            color = EnergyModel._OptionalGet(model_object.renderingColor(), None)
            if color is None:
                return list(default)
            return [
                color.renderingRedValue(),
                color.renderingGreenValue(),
                color.renderingBlueValue(),
            ]
        except Exception:
            return list(default)

    @staticmethod
    def ByOSMPath(path: str):
        """
        Creates an EnergyModel from the input OSM file path.
        """
        openstudio = EnergyModel._ImportOpenStudio("EnergyModel.ByOSMPath")
        if openstudio is None:
            return None

        if not isinstance(path, str) or not path:
            print("EnergyModel.ByOSMPath - Error: The input path is not valid. Returning None.")
            return None
        if not os.path.exists(path):
            print("EnergyModel.ByOSMPath - Error: The input path does not exist. Returning None.")
            return None

        try:
            translator = openstudio.osversion.VersionTranslator()
            osmPath = EnergyModel._OSPath(path, openstudio)
            osModel_opt = translator.loadModel(osmPath)
            osModel = EnergyModel._OptionalGet(osModel_opt, None)
        except Exception:
            osModel = None

        if osModel is None:
            print("EnergyModel.ByOSMPath - Error: The OpenStudio model is null or could not be loaded. Returning None.")
            return None
        return osModel

    @staticmethod
    def _TemplateMapping(templatePath):
        import json
        from pathlib import Path
        if templatePath:
            path=Path(templatePath).with_suffix('.space_types.json')
            if path.is_file():
                data=json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(data,dict) or not isinstance(data.get('mapping',{}),dict):
                    raise ValueError('Invalid space-type sidecar: '+str(path))
                return data
        return {}

    @staticmethod
    def _DefaultSpaceType(model, requested=None, templatePath=None):
        """Select an explicit/declared fallback without guessing between types."""
        names=EnergyModel.SpaceTypeNames(model)
        if requested is None:
            requested=EnergyModel._TemplateMapping(templatePath).get('default_space_type')
            if requested is None:
                st=EnergyModel._OptionalGet(model.getBuilding().spaceType())
                if st is not None:requested=EnergyModel._ObjectName(st)
            if requested is None:
                for legacy in ('189.1-2009 - Office - WholeBuilding - Lg Office - CZ4-8','Generic Room'):
                    if legacy in names:requested=legacy;break
            if requested is None and len(names)==1:requested=names[0]
        if requested not in names:
            raise ValueError('EnergyModel - Specify a valid defaultSpaceType or a Building default. Available types: '+str(sorted(names)))
        return requested

    @staticmethod
    def _ImportSpaceTypeLibraries(model, paths, openstudio):
        """Import resource-only space types. No geometry or HVAC is cloned."""
        for path in paths or []:
            vt=openstudio.osversion.VersionTranslator()
            source=EnergyModel._OptionalGet(vt.loadModel(openstudio.path(str(path))))
            if source is None:
                raise ValueError('Cannot load additional OSM template: '+str(path))
            if source.getSpaces() or source.getThermalZones():
                raise ValueError('Additional template must be geometry-free: '+str(path))
            for st in sorted(source.getSpaceTypes(),key=lambda obj:obj.nameString()):
                name=st.nameString()
                if model.getSpaceTypeByName(name).is_initialized():
                    raise ValueError('Duplicate imported space-type name: '+name+'; use the MixedUse seed or distinct library names.')
                cloned=EnergyModel._OptionalGet(st.clone(model).to_SpaceType())
                if cloned is None:raise RuntimeError('Could not clone space type '+name)
                # One primary building envelope: never silently substitute a
                # source template assembly on one side of a shared interface.
                cloned.resetDefaultConstructionSet()
                cloned.additionalProperties().setFeature('TPY_sourceTemplate',os.path.basename(str(path)))

    @staticmethod
    def ResolveSpaceTypes(building, model, spaceTypeMap: dict = None,
                          spaceTypeOverrides: dict = None, defaultSpaceType: str = None,
                          spaceTypeKey: str = 'TPY_type', spaceNameKey: str = 'TPY_name',
                          autoClassify: bool = True, conditioningMap: dict = None,
                          unclassifiedPolicy: str = 'warn', heatingTemp: float = 20.,
                          coolingTemp: float = 25., spaceTypeAliases: dict = None,
                          spaceClassificationMap: dict = None, templatePath: str = None,
                          _cells=None):
        """
        Resolve topology space classifications against an OpenStudio template.

        Parameters
        ----------
        building : Cell, CellComplex, or Cluster
            Building topology with optional canonical/legacy dictionaries.
        model : OpenStudio Model or str
            The target model or OSM seed path.
        spaceTypeMap : dict, optional
            Canonical category to exact target SpaceType name.
        spaceTypeOverrides : dict, optional
            Exact space ID or name to canonical category or exact SpaceType name.
        defaultSpaceType : str, optional
            Fallback SpaceType. None selects the template-declared default.
        spaceTypeKey, spaceNameKey : str, optional
            Dictionary lookup keys. TPY_ defaults and legacy aliases supported.
        autoClassify : bool, optional
            Infer classifications and use automatic reduced conditioning policies.
        conditioningMap : dict, optional
            Category-specific mode and temperature override.
        unclassifiedPolicy : str, optional
            Warn, error, or fallback for unresolved spaces.
        heatingTemp, coolingTemp : float, optional
            Base continuous heating and cooling setpoints in Celsius.
        spaceTypeAliases, spaceClassificationMap : dict, optional
            Custom label and classification code mappings.
        templatePath : str, optional
            Optional path for associated JSON mapping if passing a loaded Model.

        Returns
        -------
        dict
            JSON-serializable assignments, evidence, decision status, counts
            and area coverage. Does not modify the topology or template model.
            Floor-area estimates use horizontal/downward faces; the exporter
            updates areas with actual OpenStudio floor areas.
        """
        import json
        from pathlib import Path
        from topologicpy.Topology import Topology
        from topologicpy.Face import Face
        from topologicpy.SpaceClassification import classify, conditioning, get_key, normalize, summarize
        if unclassifiedPolicy not in ('warn','error','fallback'):
            raise ValueError('unclassifiedPolicy must be warn, error or fallback.')
        if isinstance(model,(str,os.PathLike)):
            templatePath=str(model)
            model=EnergyModel.ByOSMPath(templatePath)
        if model is None:raise ValueError('ResolveSpaceTypes requires an OpenStudio model or OSM path.')
        fallback=EnergyModel._DefaultSpaceType(model,defaultSpaceType,templatePath)
        types=list(model.getSpaceTypes())
        named={st.nameString():st for st in types}
        # Template metadata and exact standards-designations are primary;
        # use exact canonical aliases only, not substring fuzzy search.
        from collections import defaultdict
        by_category=defaultdict(list); category_by_name={}
        for st in types:
            props=st.additionalProperties()
            meta=EnergyModel._OptionalGet(props.getFeatureAsString('TPY_category'))
            standard=EnergyModel._OptionalGet(st.standardsSpaceType())
            cat=classify({'TPY_type':meta or standard or st.nameString()},
                         spaceTypeAliases,infer=False)['category']
            # Known legacy library labels whose semantics are explicit.
            if cat=='Unclassified' or cat=='Office':
                if standard and str(standard).startswith('WholeBuilding'):cat='Office'
                legacy={'Conference':'MeetingRoom','IT_Room':'ITRoom','Elec/MechRoom':'MechanicalRoom',
                        'Restroom':'Restroom','Circulation':'Corridor','Generic Room':'Unclassified'}
                cat=legacy.get(standard,legacy.get(st.nameString(),cat))
            if cat!='Unclassified':
                by_category[cat].append(st.nameString());category_by_name[st.nameString()]=cat
        side=EnergyModel._TemplateMapping(templatePath)
        mapping={**side.get('mapping',{}),**(spaceTypeMap or {})}
        for cat,target in mapping.items():
            category_by_name.setdefault(target,cat)
        for cat,target in mapping.items():
            if target not in named:
                raise ValueError('Space-type mapping '+str(cat)+' refers to missing template type '+str(target))
        cells=_cells if _cells is not None else ([building] if Topology.IsInstance(building,'Cell') else Topology.SubTopologies(building,'Cell') or [])
        records=[]
        for i,cell in enumerate(cells):
            d=EnergyModel._ExportDictionary(cell)
            dec=classify(d,spaceTypeAliases,spaceClassificationMap,spaceTypeOverrides,spaceTypeKey,spaceNameKey,autoClassify)
            category=dec['category'];raw=dec.get('raw_type')
            target=None; status='unresolved'; candidates=[]
            if raw in named:
                target=raw;category=category_by_name.get(raw,category);status='resolved'
                if dec['source'] in ('explicit_type','user_override'):
                    dec['confidence']='explicit' 
            elif category in mapping:
                target=mapping[category];status='resolved'
            elif category in by_category:
                candidates=sorted(by_category[category])
                if len(candidates)==1:target=candidates[0];status='resolved'
            # Legacy office 'Office' is a broad use, not automatically Open/Closed.
            # It can fall back to the declared office average explicitly.
            policy=conditioning(category,heatingTemp,coolingTemp,conditioningMap,
                                  get_key(d,'TPY_conditioning'),autoClassify)
            if category=='Outdoor':
                status='outdoor'; target='TPY Unconditioned No Loads'
            elif target is None and policy['mode']=='unconditioned':
                target='TPY Unconditioned No Loads'
                status='resolved' if category!='Unclassified' else 'fallback'
            elif target is None:
                status='fallback';target=fallback
            # An explicit override to an absent exact template name must fail;
            # silently replacing a manual choice with an office is dangerous.
            if dec['source']=='user_override' and status=='fallback':
                raise ValueError('Unresolved explicit space type override: '+str(raw))
            area=None
            try:
                if _cells is not None:raise AttributeError('area measured after export')
                area=0.
                faces=Topology.SubTopologies(cell,'Face') or []
                normals=EnergyModel._ExportFaceNormals(faces)
                for face,normal in zip(faces,normals):
                    if float(normal[2])<-.5:area+=float(Face.Area(face))*abs(float(normal[2]))
            except (ValueError,RuntimeError,TypeError,AttributeError):
                area=None
            def parsed_evidence(key,default):
                value=get_key(d,key,default)
                if isinstance(value,str):
                    try:return json.loads(value)
                    except (ValueError,TypeError):return default
                return value
            records.append({**dec,'category':category,'space_index':i,
                            'ifc_use_evidence':parsed_evidence('TPY_spaceEvidence',{}),
                            'contributing_space_evidence':parsed_evidence('TPY_contributingSpaceEvidence',[]),
                            'space_name':str(get_key(d,spaceNameKey or 'name') or 'SPACE_'+f'{i:04d}'),
                            'space_id':str(d.get('bim2bem_space_id') or get_key(d,'TPY_id') or i),
                            'ifc_global_id':d.get('ifc_source_global_id') or d.get('source_space_id'),
                            'assigned_space_type':target,'status':status,
                            'template_candidates':candidates,'conditioning':policy,'floor_area_m2':area})
        fallback_records=[r for r in records if r['status']=='fallback']
        if fallback_records:
            msg=f"EnergyModel: {len(fallback_records)} of {len(records)} spaces unresolved; fallback '{fallback}'. Review TPY_spaceClassificationReport."
            if unclassifiedPolicy=='error':
                raise ValueError(msg+' '+str([(r['space_name'],r['category']) for r in fallback_records[:20]]))
            if unclassifiedPolicy=='warn':warnings.warn(msg,RuntimeWarning,stacklevel=2)
        out=summarize(records);out['default_space_type']=fallback
        return out

    @staticmethod
    def ByTopology(building,
                shadingSurfaces  = None,
                osModelPath : str = None,
                weatherFilePath : str = None,
                designDayFilePath  : str = None,
                floorLevels : list = None,
                buildingName : str = "TopologicBuilding",
                buildingType : str = "Commercial",
                northAxis : float = 0.0,
                glazingRatio : float = 0.0,
                coolingTemp : float = 25.0,
                heatingTemp : float = 20.0,
                defaultSpaceType : str = None,
                spaceNameKey : str = "TPY_name",
                spaceTypeKey : str = "TPY_type",
                mantissa : int = 6,
                tolerance : float = 0.0001,
                seamTolerance : float = 0.001,
                idKey: str = "tpy_id",
                nameKey: str = "TPY_name",
                spaceTypeMap: dict = None,
                spaceTypeOverrides: dict = None,
                autoClassify: bool = True,
                conditioningMap: dict = None,
                unclassifiedPolicy: str = "warn",
                returnReport: bool = False,
                spaceTypeAliases: dict = None,
                spaceClassificationMap: dict = None,
                additionalTemplatePaths: list = None,
                idealLoadsMode: str = "explicit",
                ventilationPersonBasis: str = "scheduled"):
        """
            Creates an EnergyModel from the input topology and parameters.

        Parameters
        ----------
        building : CellComplex or Cell
            The input building topology.
        shadingSurfaces : Topology , optional
            The input topology for shading surfaces. Default is None.
        osModelPath : str , optional
            The path to the template OSM file. Default is "./assets/EnergyModel/OSMTemplate-OfficeBuilding-3.11.0.osm".
        weatherFilePath : str , optional
            The input energy plus weather (epw) file. Default is "./assets/EnergyModel/GBR_London.Gatwick.037760_IWEC.epw".
        designDayFilePath : str , optional
            The input design day (ddy) file path. Default is "./assets/EnergyModel/GBR_London.Gatwick.037760_IWEC.ddy".
        floorLevels : list , optional
            The list of floor level Z heights including the lowest most and the highest most levels. If set to None, this method will attempt to
            find the floor levels from the horizontal faces of the input topology.
        buildingName : str , optional
            The desired name of the building. Default is "TopologicBuilding".
        buildingType : str , optional
            The building type. Default is "Commercial".
        defaultSpaceType : str , optional
            Fallback space type name. None uses the template Building default or its
            sidecar default. The legacy Large Office name is supported in older office seeds.
            Unclassified and unmatched assignments are reported.
        northAxis : float , optional
            The counter-clockwise angle in degrees from the positive Y-axis representing the direction of the north axis. Default is 0.0.
        glazingRatio : float , optional
            The glazing ratio (ratio of windows to wall) to use for exterior vertical walls that do not have apertures. If you do not wish to use a glazing ratio, set it to 0. Default is 0.
        coolingTemp : float , optional
            The desired temperature in degrees at which the cooling system should activate. Default is 25.0.
        heatingTemp : float , optional
            The desired temperature in degrees at which the heating system should activate. Default is 20.0.
        spaceNameKey : str , optional
            The dictionary key to use to find the space name value. Default is "TPY_name".
        spaceTypeKey : str , optional
            The dictionary key to use to find the space type value. Default is "TPY_type".
        mantissa : int , optional
            The number of decimal places to round the result to. Default is 6.
        tolerance : float , optional
            The desired tolerance. Default is 0.0001.
        seamTolerance : float , optional
            Maximum vertical seam gap to reconcile in metres. Points keep their
            XY coordinates and move by at most half this value. Default 0 disables
            regularisation. A value of 0.001 can avoid fragmented OSM roof-end
            surfaces. Adjustments are recorded in the building's additional properties.

        spaceTypeMap : dict, optional
            Canonical functional category to exact template space-type name.
        spaceTypeOverrides : dict, optional
            Space ID, IFC GlobalId or exact room name to canonical category or
            exact template space type. Overrides take priority.
        autoClassify : bool, optional
            Infer from IFC evidence/name/role when no explicit type is available.
            Default True; False disables inference and automatic reduced policies.
        conditioningMap : dict, optional
            Category to mode or dict(mode, heating, cooling). Default policies
            are illustrative reduced setpoints for circulation and no ideal system
            for voids, shafts and other explicitly unconditioned spaces.
        unclassifiedPolicy : str, optional
            "warn" (default), "error", or "fallback". Fallback is always reported.
        returnReport : bool, optional
            If True return (model, assignment_report); otherwise return model.
            The JSON report is also persisted in the OSM Building properties.
        spaceTypeAliases : dict, optional
            Additional multilingual labels to canonical categories.
        spaceClassificationMap : dict, optional
            IFC classification codes/labels to canonical categories.
        additionalTemplatePaths : list, optional
            Geometry-free OSM libraries from which missing space types and their
            dependent loads/schedules are cloned. Primary envelope set retained;
            ambiguous duplicate categories require an explicit mapping.
        idealLoadsMode : str, optional
            "explicit" (default) creates a sensible unlimited ZoneHVACIdealLoadsAirSystem
            with the space-type outdoor air specification, no recovery, economizer
            or humidity control. "implicit" preserves the previous template behavior.
        ventilationPersonBasis : str, optional
            "scheduled" (default) uses occupancy-scheduled per-person ventilation;
            "design" uses design population. Applies to explicit systems only.

        Returns
        -------
        openstudio.openstudiomodelcore.Model or tuple
            The created OSM model, optionally paired with an assignment report.

        """
        if idealLoadsMode not in ("explicit", "implicit"):
            raise ValueError("idealLoadsMode must be explicit or implicit.")
        if ventilationPersonBasis not in ("scheduled", "design"):
            raise ValueError("ventilationPersonBasis must be scheduled or design.")
        if idealLoadsMode == "implicit" and ventilationPersonBasis != "scheduled":
            raise ValueError("ventilationPersonBasis is only configurable for explicit ideal loads.")
        from topologicpy.IdealLoads import configure
        geometry_mantissa = max(12, int(mantissa))
        if spaceNameKey in ("TPY_name","TOPOLOGIC_name"):
            spaceNameKey = nameKey
        import math
        import os
        import warnings
        import json
        from topologicpy.SpaceClassification import get_key, summarize

        from topologicpy.Vertex import Vertex
        from topologicpy.Wire import Wire
        from topologicpy.Face import Face
        from topologicpy.Cell import Cell
        from topologicpy.Topology import Topology
        from topologicpy.Dictionary import Dictionary

        def getKeyName(d, keyName):
            if d is None or keyName is None:
                return None
            try:
                keys = Dictionary.Keys(d)
            except Exception:
                return None
            for key in keys:
                if str(key).lower() == str(keyName).lower():
                    return key
            return None

        def createUniqueName(name, nameList, number):
            if name is None:
                return None
            name = str(name)
            occupied = set(nameList)
            if name not in occupied:
                return name
            while True:
                candidate = name + "_" + f"{number:04d}"
                if candidate not in occupied:
                    return candidate
                number += 1

        def getFloorLevels(building):
            from topologicpy.Vertex import Vertex
            from topologicpy.Cell import Cell
            from topologicpy.CellComplex import CellComplex

            if Topology.IsInstance(building, "CellComplex"):
                d = CellComplex.Decompose(building)
                hf = d['bottomHorizontalFaces'] + d['internalHorizontalFaces'] + d['topHorizontalFaces']
            elif Topology.IsInstance(building, "Cell"):
                d = Cell.Decompose(building)
                hf = d['bottomHorizontalFaces'] + d['topHorizontalFaces']
            elif Topology.IsInstance(building, "Cluster"):
                hf = []
                for cell in Topology.Cells(building):
                    d = Cell.Decompose(cell)
                    hf.extend(d['bottomHorizontalFaces'] + d['topHorizontalFaces'])
            else:
                return None
            levels = [Vertex.Z(Topology.Centroid(f), mantissa=geometry_mantissa) for f in hf]
            levels = sorted(list(set(levels)))
            return levels

        def safe_optional_get(opt):
            try:
                if opt and opt.is_initialized():
                    return opt.get()
            except Exception:
                pass
            return None

        def safe_name(model_object, fallback=""):
            try:
                name_opt = model_object.name()
                if name_opt.is_initialized():
                    return name_opt.get()
            except Exception:
                pass
            return fallback

        def surface_tilt_degrees(osSurface, openstudio):
            try:
                up = openstudio.Vector3d(0, 0, 1)
                dot = osSurface.outwardNormal().dot(up)
                dot = max(-1.0, min(1.0, dot))
                return math.degrees(math.acos(dot))
            except Exception:
                return 90.0

        def vertex_coordinates(vertices):
            return [tuple(Vertex.Coordinates(v, mantissa=geometry_mantissa)) for v in vertices]

        def coordinates_to_point3d_list(coordinates, openstudio):
            return [openstudio.Point3d(*p) for p in EnergyModel._OSMCleanRing(coordinates)]

        def vertices_to_point3d_list(vertices, openstudio):
            coordinates = [(x, y, export_vertex_map.get((x, y, z), z))
                           for x, y, z in vertex_coordinates(vertices)]
            return coordinates_to_point3d_list(coordinates, openstudio)

        def can_triangulate(coordinates):
            points = coordinates_to_point3d_list(coordinates, openstudio)
            if len(points) < 3:
                return False
            try:
                local = openstudio.Transformation.alignFace(points).inverse()*points
                return bool(openstudio.computeTriangulation(list(local)[::-1], []))
            except (RuntimeError, ValueError):
                return False

        def orient_surface_vertices(points, face_normal, surface_obj, openstudio):
            try:
                osFaceNormal = openstudio.Vector3d(face_normal[0], face_normal[1], face_normal[2])
                osFaceNormal.normalize()
                if osFaceNormal.dot(surface_obj.outwardNormal()) < 1e-6:
                    surface_obj.setVertices(list(reversed(points)))
            except Exception:
                pass

        def os_path(path_str, openstudio):
            try:
                return openstudio.openstudioutilitiescore.toPath(path_str)
            except Exception:
                pass
            try:
                return openstudio.toPath(path_str)
            except Exception:
                pass
            try:
                return openstudio.path(path_str)
            except Exception:
                pass
            raise RuntimeError(f"EnergyModel.ByTopology - Could not convert path to OpenStudio path: {path_str}")

        def first_or_none(seq):
            try:
                return seq[0] if len(seq) > 0 else None
            except Exception:
                return None

        def unique_apertures(face):
            """Return one export aperture for each geometric opening.

            With the PythonOCC backend, ``Topology.Apertures(face)`` can expose
            the same logical aperture twice: once through the native aperture
            collection and once through the aperture topology stored as face
            content.  They are different wrapper objects, so ``IsSame`` is not
            sufficient here.  The boundary coordinates are the authoritative
            identity for an exported gbXML sub-surface.
            """
            unique = []
            seen = {}
            for aperture in Topology.Apertures(face) or []:
                boundary = Face.ExternalBoundary(aperture)
                vertices = Wire.Vertices(boundary) if boundary is not None else []
                coordinates = tuple(sorted(
                    tuple(round(value, 9) for value in Vertex.Coordinates(vertex, mantissa=9))
                    for vertex in (vertices or [])
                ))
                if len(coordinates) < 3:
                    continue
                if coordinates in seen:
                    index = seen[coordinates]
                    previous = EnergyModel._ExportDictionary(unique[index])
                    current = EnergyModel._ExportDictionary(aperture)
                    # Prefer the wrapper with an explicit ID; never silently
                    # discard different identified openings at the same geometry.
                    if previous.get(idKey) and current.get(idKey) and str(previous[idKey]) != str(current[idKey]):
                        raise ValueError('Coincident source apertures have different analytical IDs.')
                    if not previous.get(idKey) and current.get(idKey):
                        unique[index] = aperture
                    continue
                seen[coordinates] = len(unique)
                unique.append(aperture)
            return unique

        if not math.isfinite(seamTolerance) or seamTolerance < 0:
            raise ValueError("EnergyModel.ByTopology - seamTolerance must be finite and non-negative.")
        openstudio = EnergyModel._ImportOpenStudio("EnergyModel.ByTopology")
        if openstudio is None:
            return None

        if not osModelPath:
            osModelPath = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "EnergyModel", "OSMTemplate-OfficeBuilding-3.11.0.osm")
            if not os.path.isfile(osModelPath):
                legacy=osModelPath.replace("-3.11.0.osm","-3.10.0.osm")
                if os.path.isfile(legacy): osModelPath=legacy
        if not weatherFilePath:
            weatherFilePath = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "EnergyModel", "GBR_London.Gatwick.037760_IWEC.epw")
        if not designDayFilePath:
            designDayFilePath = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "EnergyModel", "GBR_London.Gatwick.037760_IWEC.ddy")

        if not os.path.exists(osModelPath):
            raise FileNotFoundError(f"EnergyModel.ByTopology - OSM template not found: {osModelPath}")
        weatherFilePath = os.path.abspath(weatherFilePath)
        if not os.path.exists(weatherFilePath):
            raise FileNotFoundError(f"EnergyModel.ByTopology - Weather file not found: {weatherFilePath}")
        if not os.path.exists(designDayFilePath):
            raise FileNotFoundError(f"EnergyModel.ByTopology - Design day file not found: {designDayFilePath}")

        if not any(Topology.IsInstance(building, kind) for kind in ("CellComplex", "Cell", "Cluster")) or (Topology.IsInstance(building, "Cluster") and not Topology.Cells(building)):
            warnings.warn("EnergyModel.ByTopology - Error: The input building has no valid closed cells. Returning None.")
            return None

        # Load OSM safely
        osmFile = os_path(osModelPath, openstudio)
        translator = openstudio.osversion.VersionTranslator()
        model_opt = translator.loadModel(osmFile)
        osModel = EnergyModel._OptionalGet(model_opt, None)
        if osModel is None:
            raise RuntimeError(f"EnergyModel.ByTopology - Could not load OSM template: {osModelPath}")

        if osModel.getSpaces() or osModel.getThermalZones():
            raise ValueError("EnergyModel.ByTopology - The selected OSM must be a geometry-free seed.")
        # Load EPW safely
        epwFile = os_path(weatherFilePath, openstudio)
        epw_opt = openstudio.openstudioutilitiesfiletypes.EpwFile.load(epwFile)
        osEPWFile = EnergyModel._OptionalGet(epw_opt, None)
        if osEPWFile is not None:
            openstudio.model.WeatherFile.setWeatherFile(osModel, osEPWFile)
        else:
            raise RuntimeError(f"EnergyModel.ByTopology - Could not load EPW weather file: {weatherFilePath}")

        # Load DDY safely
        ddyFile = os_path(designDayFilePath, openstudio)
        ddy_opt = openstudio.openstudioenergyplus.loadAndTranslateIdf(ddyFile)
        ddyModel = EnergyModel._OptionalGet(ddy_opt, None)
        if ddyModel is not None:
            for existing in list(osModel.getObjectsByType(openstudio.IddObjectType("OS:SizingPeriod:DesignDay"))):
                existing.remove()
            for ddy in ddyModel.getObjectsByType(openstudio.IddObjectType("OS:SizingPeriod:DesignDay")):
                osModel.addObject(ddy.clone())
        else:
            raise RuntimeError(f"EnergyModel.ByTopology - Could not load DDY design day file: {designDayFilePath}")
        
        primary_default=EnergyModel._DefaultSpaceType(osModel,defaultSpaceType,osModelPath)
        declared_dcs=EnergyModel._OptionalGet(osModel.getBuilding().defaultConstructionSet())
        declared_dss=EnergyModel._OptionalGet(osModel.getBuilding().defaultScheduleSet())
        primary_dcs=[declared_dcs] if declared_dcs is not None else sorted(osModel.getDefaultConstructionSets(),key=lambda x:x.nameString())
        primary_dss=[declared_dss] if declared_dss is not None else sorted(osModel.getDefaultScheduleSets(),key=lambda x:x.nameString())
        if not primary_dcs or not primary_dss:
            raise RuntimeError("EnergyModel.ByTopology - Primary template requires a construction and schedule set.")
        EnergyModel._ImportSpaceTypeLibraries(osModel,additionalTemplatePaths,openstudio)
        defaultSpaceType=primary_default
        osBuilding = osModel.getBuilding()
        if osBuilding is None:
            raise RuntimeError("EnergyModel.ByTopology - Could not retrieve Building object from OSM template.")

        if not floorLevels:
            floorLevels = getFloorLevels(building)
        if not floorLevels or len(floorLevels) < 2:
            raise RuntimeError("EnergyModel.ByTopology - Could not derive valid floor levels from the input topology.")

        floorLevels = EnergyModel._FloorLevels(floorLevels, tolerance)
        numberOfStories = len(floorLevels) - 1
        if numberOfStories < 1:
            raise RuntimeError("EnergyModel.ByTopology - The derived number of stories is less than 1.")

        osBuilding.setStandardsNumberOfStories(numberOfStories)

        floor_to_floor_height = (max(floorLevels) - min(floorLevels)) / numberOfStories if numberOfStories > 0 else 3.0
        if floor_to_floor_height <= tolerance:
            floor_to_floor_height = 3.0
        osBuilding.setNominalFloortoFloorHeight(floor_to_floor_height)

        defaultConstructionSets = primary_dcs
        if len(defaultConstructionSets) < 1:
            raise RuntimeError("EnergyModel.ByTopology - No DefaultConstructionSet found in OSM template.")
        osBuilding.setDefaultConstructionSet(defaultConstructionSets[0])

        defaultScheduleSets = primary_dss
        if len(defaultScheduleSets) < 1:
            raise RuntimeError("EnergyModel.ByTopology - No DefaultScheduleSet found in OSM template.")
        osBuilding.setDefaultScheduleSet(defaultScheduleSets[0])

        EnergyModel._SetOSMetadata(osBuilding, EnergyModel._ExportDictionary(building), idKey=idKey, nameKey=nameKey)
        osBuilding.setName(buildingName)
        try:
            osBuilding.setStandardsBuildingType(buildingType)
        except Exception:
            pass

        defaultSpaceTypeOpt = osModel.getSpaceTypeByName(defaultSpaceType)
        if not defaultSpaceTypeOpt.is_initialized():
            availableSpaceTypes = []
            for st in osModel.getSpaceTypes():
                try:
                    n = st.name()
                    if n.is_initialized():
                        availableSpaceTypes.append(n.get())
                except Exception:
                    pass
            raise RuntimeError(
                "EnergyModel.ByTopology - Could not find the requested SpaceType "
                f"'{defaultSpaceType}' in the OSM template. Available SpaceTypes: {availableSpaceTypes}"
            )
        defaultSpaceTypeObj = defaultSpaceTypeOpt.get()
        osBuilding.setSpaceType(defaultSpaceTypeObj)

        for storyNumber in range(numberOfStories):
            osBuildingStory = openstudio.model.BuildingStory(osModel)
            osBuildingStory.setName("STORY_" + str(storyNumber))
            osBuildingStory.setNominalZCoordinate(floorLevels[storyNumber])
            osBuildingStory.setNominalFloortoFloorHeight(floorLevels[storyNumber+1] - floorLevels[storyNumber])

        try:
            osBuilding.setNorthAxis(northAxis)
        except Exception:
            pass

        thermostats={}
        def thermostat_for(heating,cooling):
            key=(heating,cooling)
            if key not in thermostats:
                limits=openstudio.model.ScheduleTypeLimits(osModel)
                limits.setName("TPY Temperature Limits "+str(len(thermostats)+1))
                limits.setUnitType("Temperature")
                hs=openstudio.model.ScheduleConstant(osModel)
                hs.setName("TPY Heating "+str(heating)+" C")
                hs.setScheduleTypeLimits(limits); hs.setValue(heating)
                cs=openstudio.model.ScheduleConstant(osModel)
                cs.setName("TPY Cooling "+str(cooling)+" C")
                cs.setScheduleTypeLimits(limits); cs.setValue(cooling)
                obj=openstudio.model.ThermostatSetpointDualSetpoint(osModel)
                obj.setName("TPY Thermostat "+str(heating)+"/"+str(cooling))
                obj.setHeatingSetpointTemperatureSchedule(hs)
                obj.setCoolingSetpointTemperatureSchedule(cs)
                thermostats[key]=obj
            return thermostats[key]

        osBuildingStorys = list(osModel.getBuildingStorys())
        osBuildingStorys.sort(key=lambda x: safe_optional_get(x.nominalZCoordinate()) if safe_optional_get(x.nominalZCoordinate()) is not None else -1e12)

        if len(osBuildingStorys) < 1:
            raise RuntimeError("EnergyModel.ByTopology - No BuildingStory objects were created.")

        interiorHorizontalConstruction = None
        try:
            dcs = defaultConstructionSets[0]
            interior_surface_cons_opt = dcs.defaultInteriorSurfaceConstructions()
            if interior_surface_cons_opt.is_initialized():
                isc = interior_surface_cons_opt.get()
                floor_con_opt = isc.floorConstruction()
                roof_con_opt = isc.roofCeilingConstruction()
                if floor_con_opt.is_initialized():
                    interiorHorizontalConstruction = floor_con_opt.get()
                elif roof_con_opt.is_initialized():
                    interiorHorizontalConstruction = roof_con_opt.get()
        except Exception:
            interiorHorizontalConstruction = None

        osSpaces = []
        spaceNames = []

        if Topology.IsInstance(building, "CellComplex") or Topology.IsInstance(building, "Cluster"):
            building_cells = Topology.SubTopologies(building, "Cell")
        else:
            building_cells = [building]

        assignment_report=EnergyModel.ResolveSpaceTypes(
            building,osModel,spaceTypeMap=spaceTypeMap,spaceTypeOverrides=spaceTypeOverrides,
            defaultSpaceType=defaultSpaceType,spaceTypeKey=spaceTypeKey,
            spaceNameKey=spaceNameKey,autoClassify=autoClassify,conditioningMap=conditioningMap,
            unclassifiedPolicy=unclassifiedPolicy,heatingTemp=heatingTemp,coolingTemp=coolingTemp,
            spaceTypeAliases=spaceTypeAliases,spaceClassificationMap=spaceClassificationMap,
            templatePath=osModelPath, _cells=building_cells)
        assignments=assignment_report["assignments"]
        if any(a["category"]=="Outdoor" for a in assignments):
            raise ValueError("EnergyModel.ByTopology - Outdoor/roof-only cells cannot be thermal volumes. Remove them from the analytical model first; shared boundaries must be reconstructed.")
        if any(a["assigned_space_type"]=="TPY Unconditioned No Loads" for a in assignments):
            if not osModel.getSpaceTypeByName("TPY Unconditioned No Loads").is_initialized():
                st=openstudio.model.SpaceType(osModel);st.setName("TPY Unconditioned No Loads")
                st.setStandardsSpaceType("Unconditioned")
                oa=openstudio.model.DesignSpecificationOutdoorAir(osModel);oa.setOutdoorAirMethod("Sum")
                oa.setOutdoorAirFlowperPerson(0);oa.setOutdoorAirFlowperFloorArea(0)
                oa.setOutdoorAirFlowRate(0);oa.setOutdoorAirFlowAirChangesperHour(0)
                st.setDesignSpecificationOutdoorAir(oa)
        export_vertex_map, regularisation = EnergyModel._OSMVerticalSeams(
            [Vertex.Coordinates(v, mantissa=geometry_mantissa) for v in Topology.Vertices(building)], seamTolerance)
        export_polygons = {}
        native_interfaces = {}
        air_surfaces = []
        void_approximations = []
        for spaceNumber, buildingCell in enumerate(building_cells):
            osSpace = openstudio.model.Space(osModel)
            osSpaceZ = Vertex.Z(Topology.CenterOfMass(buildingCell), mantissa=geometry_mantissa)

            # Assign by the room base rather than its centre (which can lie
            # on an upper storey for double-height rooms).
            from bisect import bisect_right
            cell_zs = [Vertex.Z(v, mantissa=geometry_mantissa) for v in Topology.Vertices(buildingCell)]
            base_z = min(cell_zs) if cell_zs else osSpaceZ
            story_index = max(0, min(numberOfStories-1, bisect_right(floorLevels, base_z+tolerance)-1))
            selectedStory = min(osBuildingStorys, key=lambda story: abs(
                (safe_optional_get(story.nominalZCoordinate()) or 0.0)-floorLevels[story_index]))

            osSpace.setBuildingStory(selectedStory)

            cellDictionary = Topology.Dictionary(buildingCell)
            keys = Dictionary.Keys(cellDictionary) if cellDictionary is not None else []

            assignment=assignments[spaceNumber]
            osSpaceName=createUniqueName(assignment["space_name"],spaceNames,1) or "SPACE_" + "{:04d}".format(spaceNumber)
            chosenSpaceTypeObj=EnergyModel._OptionalGet(osModel.getSpaceTypeByName(assignment["assigned_space_type"]))
            if chosenSpaceTypeObj is None:
                raise RuntimeError("EnergyModel.ByTopology - Resolved space type not present: "+str(assignment))
            assignment["osm_space_name"]=osSpaceName
            if cellDictionary is not None:
                source_id=Dictionary.ValueAtKey(cellDictionary,'bim2bem_space_id',silent=True)
                if source_id:osSpace.additionalProperties().setFeature('bim2bem_space_id',str(source_id))
            EnergyModel._SetOSMetadata(osSpace, EnergyModel._ExportDictionary(buildingCell), idKey=idKey, nameKey=nameKey)
            osSpace.setName(osSpaceName)
            spaceNames.append(osSpaceName)
            if not osSpace.setSpaceType(chosenSpaceTypeObj):
                raise ValueError("OpenStudio rejected resolved space type: "+assignment["assigned_space_type"])
            props=osSpace.additionalProperties()
            for key,value in {
                "TPY_type":assignment["category"],"TPY_typeSource":assignment["source"],
                "TPY_typeConfidence":assignment["confidence"],
                "TPY_resolvedSpaceType":assignment["assigned_space_type"],
                "TPY_conditioning":assignment["conditioning"]["mode"],
                "TPY_assignmentStatus":assignment["status"],
                "TPY_name":osSpaceName,
                "TPY_spaceAssignment":json.dumps(assignment,ensure_ascii=False,sort_keys=True),
            }.items():
                props.setFeature(key,value)
            if assignment["category"] in {"Void","Shaft","Plenum","Lift","Attic"}:
                osSpace.setPartofTotalFloorArea(False)

            sourceFaces = Topology.SubTopologies(buildingCell, "Face") or []
            face_normals = dict(zip([id(f) for f in sourceFaces], EnergyModel._ExportFaceNormals(sourceFaces)))
            cellFaces = []
            for sourceFace in sourceFaces:
                ring = Wire.Vertices(Face.ExternalBoundary(sourceFace)) or []
                holes = Face.InternalBoundaries(sourceFace) or []
                source_apertures = unique_apertures(sourceFace)
                aperture_records = []
                for aperture in source_apertures:
                    ad = Topology.Dictionary(aperture)
                    ad = ad if isinstance(ad, dict) else Dictionary.PythonDictionary(ad) or {}
                    ap = vertex_coordinates(Wire.Vertices(Face.ExternalBoundary(aperture)) or [])
                    aperture_records.append((aperture, ap, ad))
                voids = [(ap, ad) for _, ap, ad in aperture_records if EnergyModel._IsUnfilledOpening(ad.get('kind'))]
                coords = vertex_coordinates(ring)
                hole_coords = [vertex_coordinates(Wire.Vertices(w) or []) for w in holes]
                # Canonicalize the outer boundary so the two owners of an
                # internal face reuse the same export subdivision.
                if coords:
                    start = min(range(len(coords)), key=lambda i: coords[i])
                    forward = [coords[(start+i)%len(coords)] for i in range(len(coords))]
                    reverse = [coords[(start-i)%len(coords)] for i in range(len(coords))]
                    coords = min(forward, reverse)
                if voids:
                    def mapped(points): return [(x,y,export_vertex_map.get((x,y,z),z)) for x,y,z in points]
                    patches = EnergyModel._ExportAirBoundaryPatches(mapped(coords), [mapped(h) for h in hole_coords],
                        [(mapped(ap), ad) for ap, ad in voids], tolerance=max(1e-7, min(tolerance, 1e-5)))
                    assigned = [[] for _ in patches]
                    for aperture, ap, ad in aperture_records:
                        if not EnergyModel._IsUnfilledOpening(ad.get('kind')):
                            projected, _ = EnergyModel._ProjectOpeningToHost(mapped(ap), mapped(coords), tolerance)
                            assigned[EnergyModel._OpeningPatchIndex(projected, patches, tolerance=tolerance)].append(aperture)
                    cellFaces.extend((sourceFace, loop, data, assigned[i]) for i,(loop,data) in enumerate(patches))
                    continue
                key = (tuple(sorted(coords)), tuple(sorted(tuple(sorted(h)) for h in hole_coords)), bool(source_apertures))
                if key not in export_polygons:
                    export_polygons[key] = EnergyModel._OSMExportLoops(
                        coords, hole_coords, export_vertex_map,
                        bool(source_apertures), can_triangulate)
                loops, collapsed = export_polygons[key]
                if collapsed:
                    regularisation['collapsed_surfaces'] = regularisation.get('collapsed_surfaces', 0) + 1
                cellFaces.extend((sourceFace, loop, None, source_apertures) for loop in loops)
            if cellFaces:
                for faceNumber, (buildingFace, export_ring, air_data, hosted_apertures) in enumerate(cellFaces):
                    osFacePoints = coordinates_to_point3d_list(export_ring, openstudio)
                    if len(osFacePoints) < 3 or EnergyModel._OptionalGet(openstudio.getArea(osFacePoints), 0.0) <= 1e-10:
                        raise ValueError("EnergyModel.ByTopology - Degenerate non-collapsed export surface.")
                    osSurface = openstudio.model.Surface(osFacePoints, osModel)

                    faceNormal = face_normals[id(buildingFace)]
                    orient_surface_vertices(osFacePoints, faceNormal, osSurface, openstudio)
                    osSurface.setSpace(osSpace)

                    fd = Topology.Dictionary(buildingFace)
                    fd = fd if isinstance(fd, dict) else Dictionary.PythonDictionary(fd) or {}
                    EnergyModel._SetOSMetadata(osSurface, air_data if air_data is not None else fd, parent=fd if air_data is not None else None, idKey=idKey, nameKey=nameKey)
                    if fd.get('bim2bem_boundary_id'):osSurface.additionalProperties().setFeature('bim2bem_boundary_id',str(fd['bim2bem_boundary_id']))
                    owners = fd.get('owners')
                    if isinstance(owners, (list, tuple)) and len(owners) in (1, 2):
                        faceCells = [None]*len(owners)
                    elif Topology.IsInstance(building, 'Cell'):
                        faceCells = [building]
                    else:
                        faceCells = Topology.AdjacentTopologies(buildingFace, building, topologyType="cell")
                    if not isinstance(faceCells, list):
                        faceCells = []
                    tilt = surface_tilt_degrees(osSurface, openstudio)
                    space_name = safe_name(osSpace, f"SPACE_{spaceNumber:04d}")

                    if len(faceCells) == 2:
                        key = (fd.get('bim2bem_boundary_id'), tuple(sorted(tuple(round(v, geometry_mantissa) for v in p) for p in export_ring)))
                        native_interfaces.setdefault(key, []).append(osSurface)

                    if len(faceCells) == 1:  # Exterior surfaces
                        native_dictionary = Topology.Dictionary(buildingFace)
                        native_dictionary = native_dictionary if isinstance(native_dictionary, dict) else Dictionary.PythonDictionary(native_dictionary) or {}
                        face_zs = [Vertex.Z(v) for v in Topology.SubTopologies(buildingFace, "Vertex")]
                        condition = EnergyModel._ExteriorBoundaryCondition(native_dictionary, min(floorLevels), face_zs, osSurface.outwardNormal().z(), tolerance, bool(Topology.Apertures(buildingFace)))
                        osSurface.setOutsideBoundaryCondition(condition)
                        if tilt > 135:
                            osSurface.setSurfaceType("Floor")
                            osSurface.setName(space_name + "_BottomHorizontalSlab_" + str(faceNumber))
                            # Elevated soffits/cantilevers are exposed floors.
                            # The basal-floor assumption follows building levels,
                            # not the arbitrary zero of the IFC coordinate frame.
                        elif tilt < 45:
                            osSurface.setSurfaceType("RoofCeiling")
                            osSurface.setName(space_name + "_TopHorizontalSlab_" + str(faceNumber))

                        else:
                            osSurface.setSurfaceType("Wall")
                            osSurface.setName(space_name + "_ExternalVerticalFace_" + str(faceNumber))

                            faceDictionary = Topology.Dictionary(buildingFace)
                            apertures = Topology.Apertures(buildingFace)
                            if not apertures:
                                faceGlazingRatio = None
                                if faceDictionary is not None:
                                    try:
                                        fd_py=faceDictionary if isinstance(faceDictionary,dict) else Dictionary.PythonDictionary(faceDictionary) or {}
                                        faceGlazingRatio=get_key(fd_py,'TPY_glazing_ratio')
                                    except Exception:
                                        faceGlazingRatio = None
                                try:
                                    faceGlazingRatio = float(faceGlazingRatio) if faceGlazingRatio is not None else None
                                except Exception:
                                    faceGlazingRatio = None
                                if faceGlazingRatio is not None and faceGlazingRatio >= 0.01:
                                    try:
                                        osSurface.setWindowToWallRatio(faceGlazingRatio)
                                    except Exception:
                                        pass
                                elif glazingRatio > 0.01:
                                    try:
                                        osSurface.setWindowToWallRatio(glazingRatio)
                                    except Exception:
                                        pass

                    else:  # Interior surfaces
                        if tilt > 135:
                            osSurface.setSurfaceType("Floor")
                            osSurface.setName(space_name + "_InternalHorizontalFace_" + str(faceNumber))
                            if interiorHorizontalConstruction is not None:
                                try:
                                    osSurface.setConstruction(interiorHorizontalConstruction)
                                except Exception:
                                    pass
                        elif tilt < 40:
                            osSurface.setSurfaceType("RoofCeiling")
                            osSurface.setName(space_name + "_InternalHorizontalFace_" + str(faceNumber))
                            if interiorHorizontalConstruction is not None:
                                try:
                                    osSurface.setConstruction(interiorHorizontalConstruction)
                                except Exception:
                                    pass
                        else:
                            osSurface.setSurfaceType("Wall")
                            osSurface.setName(space_name + "_InternalVerticalFace_" + str(faceNumber))

                    if air_data is not None:
                        properties = osSurface.additionalProperties()
                        properties.setFeature('topologicpy_opening_kind', 'void')
                        if air_data.get('opening_id') is not None:
                            properties.setFeature('bim2bem_opening_id', str(air_data['opening_id']))
                        air_surfaces.append(osSurface)

                    # Keep the source host and project only export coordinates
                    # within the modelling tolerance before SDK construction.
                    for apertureFace in hosted_apertures:
                        aperture_boundary = Face.ExternalBoundary(apertureFace)
                        aperture_vertices = Topology.SubTopologies(aperture_boundary, "Vertex") if aperture_boundary is not None else []
                        if not aperture_vertices or len(aperture_vertices) < 3:
                            continue
                        original_points = vertices_to_point3d_list(aperture_vertices, openstudio)
                        projected, correction = EnergyModel._ProjectOpeningToHost(
                            [(p.x(), p.y(), p.z()) for p in original_points],
                            [(p.x(), p.y(), p.z()) for p in osSurface.vertices()], tolerance)
                        osSubSurfacePoints = coordinates_to_point3d_list(projected, openstudio)
                        osSubSurface = openstudio.model.SubSurface(osSubSurfacePoints, osModel)
                        host_normal = osSurface.outwardNormal()
                        orient_surface_vertices(osSubSurfacePoints, [host_normal.x(), host_normal.y(), host_normal.z()], osSubSurface, openstudio)
                        ad = Topology.Dictionary(apertureFace)
                        ad = ad if isinstance(ad, dict) else Dictionary.PythonDictionary(ad) or {}
                        kind = str(ad.get('kind') or '').lower()
                        if EnergyModel._IsUnfilledOpening(kind):
                            raise ValueError('Unfilled opening must be exported as an air-boundary surface.')
                        if kind == 'door':
                            subtype = 'Door'
                        elif kind == 'window':
                            subtype = 'Skylight' if osSurface.surfaceType() == 'RoofCeiling' else 'FixedWindow'
                        else:
                            subtype = 'Door' if len(faceCells) != 1 else 'FixedWindow'
                        osSubSurface.setSubSurfaceType(subtype)
                        if not osSubSurface.setSurface(osSurface):
                            raise ValueError('OpenStudio rejected a hosted aperture.')
                        properties = osSubSurface.additionalProperties()
                        EnergyModel._SetOSMetadata(osSubSurface, ad, parent=fd, idKey=idKey, nameKey=nameKey)
                        if correction:
                            import json
                            properties.setFeature('topologicpy_geometry_correction', json.dumps(correction, sort_keys=True))
                        if ad.get('opening_id'):
                            properties.setFeature('bim2bem_opening_id', str(ad['opening_id']))
                        if fd.get('bim2bem_boundary_id'):
                            properties.setFeature('bim2bem_boundary_id', str(fd['bim2bem_boundary_id']))

            osThermalZone = openstudio.model.ThermalZone(osModel)
            cellVolume = Cell.Volume(buildingCell, mantissa=geometry_mantissa)
            set_volume=getattr(osSpace,'setVolume',None)
            if cellVolume is not None and callable(set_volume):
                if not set_volume(float(cellVolume)):raise ValueError('OpenStudio rejected the native room volume.')
            if cellVolume is not None:
                try:
                    osThermalZone.setVolume(cellVolume)
                except Exception:
                    pass
            osThermalZone.setName(osSpaceName + "_THERMAL_ZONE")
            policy=assignment["conditioning"]
            conditioned=policy["mode"]!="unconditioned"
            osThermalZone.setUseIdealAirLoads(conditioned and idealLoadsMode == "implicit")
            if cellVolume is not None:
                try:
                    osThermalZone.setVolume(cellVolume)
                except Exception:
                    pass
            if conditioned:
                osThermalZone.setThermostatSetpointDualSetpoint(thermostat_for(policy["heating"],policy["cooling"]))
            osThermalZone.additionalProperties().setFeature("TPY_conditioning",policy["mode"])
            osSpace.setThermalZone(osThermalZone)
            if conditioned and idealLoadsMode == "explicit":
                system = configure(osModel, osThermalZone, osSpace, person_basis=ventilationPersonBasis)
                assignment["ideal_loads_system"] = system.nameString()
            assignment["ideal_loads_mode"] = idealLoadsMode if conditioned else "unconditioned"

            osSpaces.append(osSpace)

        # Native shared interfaces already establish adjacency. Asking the SDK
        # to intersect/rematch them can split valid boundaries and open shells.
        EnergyModel._ConformExportEdges(osModel)
        for interface_key, pair in native_interfaces.items():
            if len(pair) != 2 or not pair[0].setAdjacentSurface(pair[1]):
                raise ValueError(f"Could not preserve a native shared surface pair: count={len(pair)}, key={interface_key}, surfaces={[(p.nameString(),p.grossArea()) for p in pair]}")
            def subkey(sub): return tuple(sorted(tuple(round(x,9) for x in (v.x(),v.y(),v.z())) for v in sub.vertices()))
            others = {subkey(sub):sub for sub in pair[1].subSurfaces()}
            for sub in pair[0].subSurfaces():
                other = others.get(subkey(sub))
                if other is None or not sub.setAdjacentSubSurface(other):
                    raise ValueError("Could not preserve a native internal opening pair.")

        if air_surfaces:
            air_construction = openstudio.model.ConstructionAirBoundary(osModel)
            air_construction.setName('TopologicPy Unfilled Opening Air Boundary')
            # No invented airflow rate. The simulation author must specify
            # inter-zone mixing or airflow network parameters as appropriate.
            if not air_construction.setAirExchangeMethod('None'):
                raise ValueError('OpenStudio rejected the air-boundary exchange method.')
            air_handles = {str(s.handle()) for s in air_surfaces}
            paired_count = 0
            for surface in air_surfaces:
                adjacent = EnergyModel._OptionalGet(surface.adjacentSurface())
                reverse = EnergyModel._OptionalGet(adjacent.adjacentSurface()) if adjacent is not None else None
                props = surface.additionalProperties()
                if (surface.outsideBoundaryCondition() == 'Surface' and adjacent is not None and
                        str(adjacent.handle()) in air_handles and reverse is not None and
                        str(reverse.handle()) == str(surface.handle())):
                    if not surface.setConstruction(air_construction):
                        raise ValueError('OpenStudio rejected the air-boundary construction.')
                    props.setFeature('topologicpy_void_treatment', 'paired_air_boundary')
                    paired_count += 1
                else:
                    props.setFeature('topologicpy_void_treatment', 'opaque_approximation')
                    data = {key: EnergyModel._OptionalGet(props.getFeatureAsString(key))
                            for key in ('tpy_id','tpy_parent_id','bim2bem_opening_id')}
                    void_approximations.append(EnergyModel._VoidApproximation(data, surface.nameString(), surface.outsideBoundaryCondition(), surface.grossArea()))
            if paired_count:
                warnings.warn('Paired interior voids use air boundaries; specify inter-zone airflow before simulation.', RuntimeWarning)
            if void_approximations:
                warnings.warn(EnergyModel._VoidApproximationWarning(void_approximations), RuntimeWarning)

        if shadingSurfaces:
            osShadingGroup = openstudio.model.ShadingSurfaceGroup(osModel)
            for faceIndex, shadingFace in enumerate(Topology.SubTopologies(shadingSurfaces, "Face")):
                boundary = Face.ExternalBoundary(shadingFace)
                if boundary is None:
                    continue
                shadingVertices = Topology.SubTopologies(boundary, "Vertex")
                if not shadingVertices or len(shadingVertices) < 3:
                    continue

                facePoints = vertices_to_point3d_list(shadingVertices, openstudio)
                aShadingSurface = openstudio.model.ShadingSurface(facePoints, osModel)
                EnergyModel._SetOSMetadata(aShadingSurface, EnergyModel._ExportDictionary(shadingFace), idKey=idKey, nameKey=nameKey)

                faceNormal = Face.Normal(shadingFace, mantissa=geometry_mantissa)
                try:
                    osFaceNormal = openstudio.Vector3d(faceNormal[0], faceNormal[1], faceNormal[2])
                    osFaceNormal.normalize()
                    if osFaceNormal.dot(aShadingSurface.outwardNormal()) < 0:
                        aShadingSurface.setVertices(list(reversed(facePoints)))
                except Exception:
                    pass

                aShadingSurface.setName("SHADINGSURFACE_" + str(faceIndex))
                aShadingSurface.setShadingSurfaceGroup(osShadingGroup)

        # Surface matching can change the orientation of paired geometry.
        # OpenStudio's scene translator requires every sub-surface to use its
        # host's outward normal; otherwise it may omit the whole host wall.
        for surface in osModel.getSurfaces():
            for sub_surface in surface.subSurfaces():
                if sub_surface.outwardNormal().dot(surface.outwardNormal()) < 0:
                    if not sub_surface.setVertices(list(reversed(sub_surface.vertices()))):
                        raise ValueError("EnergyModel.ByTopology - Could not align an opening with its host surface.")
        for surface in osModel.getSurfaces():
            parent = surface.additionalProperties().getFeatureAsString('tpy_id')
            for opening in surface.subSurfaces():
                props = opening.additionalProperties()
                if not props.getFeatureAsString('tpy_id').is_initialized() and parent.is_initialized():
                    props.setFeature('tpy_parent_id', parent.get())
                    setter = getattr(opening, 'setCadObjectId', None)
                    if callable(setter): setter(parent.get())
        osModel.getBuilding().additionalProperties().setFeature('topologicpy_export_regularisation', json.dumps(regularisation))
        if void_approximations:
            osModel.getBuilding().additionalProperties().setFeature('topologicpy_void_approximations', json.dumps(void_approximations, ensure_ascii=False))
        for record,space in zip(assignments,osSpaces):
            record["floor_area_m2"]=float(space.floorArea())
            space.additionalProperties().setFeature("TPY_spaceAssignment",json.dumps(record,ensure_ascii=False,sort_keys=True))
        assignment_report=summarize(assignments)
        assignment_report.update(ideal_loads_mode=idealLoadsMode, ventilation_person_basis=ventilationPersonBasis,
                                 default_space_type=defaultSpaceType,template=os.path.basename(str(osModelPath)),
                                 additional_templates=[os.path.basename(str(x)) for x in additionalTemplatePaths or []])
        osModel.getBuilding().additionalProperties().setFeature("TPY_spaceClassificationReport",
            json.dumps(assignment_report,ensure_ascii=False,sort_keys=True))
        osModel.purgeUnusedResourceObjects()
        return (osModel,assignment_report) if returnReport else osModel

    @staticmethod
    def ExplicitIdealLoads(model, ventilationPersonBasis="scheduled", returnReport=False):
        """Return a clone with legacy implicit ideal loads made explicit.

        Existing explicit systems are validated and preserved; unsupported HVAC,
        multiple spaces per zone and unsupported controls raise ValueError.
        The input OSM is never modified.
        """
        from topologicpy.IdealLoads import migrate
        result, report = migrate(model, ventilationPersonBasis)
        return (result, report) if returnReport else result

    @staticmethod
    def ColumnNames(model, reportName, tableName):
        """
        Returns the list of column names given an OSM model, report name, and table name.
        """
        sql = EnergyModel._SQLFile(model)
        if sql is None:
            return []
        query = "SELECT ColumnName FROM tabulardatawithstrings WHERE ReportName = '" + EnergyModel._SQLValue(reportName) + "' AND TableName = '" + EnergyModel._SQLValue(tableName) + "'"
        columnNames = EnergyModel._VectorOfString(sql.execAndReturnVectorOfString(query))
        return list(OrderedDict((x, 1) for x in columnNames).keys())

    @staticmethod
    def DefaultConstructionSets(model):
        """
        Returns the default construction sets in the input OSM model.
        """
        try:
            sets = list(model.getDefaultConstructionSets())
        except Exception:
            sets = []
        names = [EnergyModel._ObjectName(aSet, "") for aSet in sets]
        return [sets, names]
    
    @staticmethod
    def DefaultScheduleSets(model):
        """
        Returns the default schedule sets found in the input OSM model.
        """
        try:
            sets = list(model.getDefaultScheduleSets())
        except Exception:
            sets = []
        names = [EnergyModel._ObjectName(aSet, "") for aSet in sets]
        return [sets, names]
    
    @staticmethod
    def _OSMCleanRing(coordinates, remove_collinear=True):
        """Clean only exact duplicates/collinear points, without moving vertices.

        The optional raw ring retains collinear constraints for triangulation
        and shared-boundary bookkeeping. A snapped, collapsed ring may contain
        fewer than three vertices; its caller decides whether it can be omitted.
        """
        ring = []
        for point in coordinates:
            p = tuple(float(v) for v in point)
            if not ring or p != ring[-1]:
                ring.append(p)
        if len(ring) > 1 and ring[0] == ring[-1]:
            ring.pop()
        if not remove_collinear or len(ring) < 3:
            return ring
        keep = list(range(len(ring)))
        progress = True
        while progress and len(keep) > 3:
            progress = False
            for k, index in enumerate(keep):
                a, p, b = ring[keep[k-1]], ring[index], ring[keep[(k+1) % len(keep)]]
                d = [b[i]-a[i] for i in range(3)]
                q = [p[i]-a[i] for i in range(3)]
                length2 = sum(v*v for v in d)
                t = sum(q[i]*d[i] for i in range(3))/length2 if length2 else 0
                if 0 <= t <= 1 and sum((q[i]-t*d[i])**2 for i in range(3)) <= 1e-24:
                    keep.pop(k)
                    progress = True
                    break
        def corner(k):
            a, b, c = [ring[keep[(k+i) % len(keep)]] for i in range(3)]
            u = [b[i]-a[i] for i in range(3)]
            v = [c[i]-a[i] for i in range(3)]
            return sum((u[i]*v[j]-u[j]*v[i])**2 for i, j in [(0, 1), (1, 2), (2, 0)])
        start = max(range(len(keep)), key=corner)
        return [ring[i] for i in keep[start:]+keep[:start]]

    @staticmethod
    def _OSMExportLoops(coordinates, holes, vertex_map, has_apertures, can_triangulate):
        """Return export polygons after applying the shared vertical seam map.

        Keep source coordinates in exact mode. In regularised mode choose the
        subdivision from the *regularised* polygon, and omit only faces that
        genuinely collapse under the requested seam adjustment. No native
        TopologicPy geometry is changed by this export operation.
        """
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        def mapped(points):
            return [(x, y, vertex_map.get((x, y, z), z)) for x, y, z in points]
        raw = mapped(coordinates)
        mapped_holes = [mapped(h) for h in holes]
        changed = raw != list(coordinates) or any(a != b for a, b in zip(mapped_holes, holes))
        ring = EnergyModel._OSMCleanRing(raw, remove_collinear=False)
        hole_rings = [EnergyModel._OSMCleanRing(h, remove_collinear=False) for h in mapped_holes]
        if len(set(ring)) < 3:
            if changed and not has_apertures:
                return [], True
            raise ValueError("EnergyModel.ByTopology - Export face has fewer than three distinct points.")
        xyz = np.asarray(ring, dtype=float)
        centre = xyz.mean(axis=0)
        _, _, axes = np.linalg.svd(xyz-centre, full_matrices=False)
        def project(points):
            return (np.asarray(points, dtype=float)-centre)@axes[:2].T
        projected = project(ring)
        outer = Polygon(projected)
        if outer.area <= 1e-10:
            # A vertical step can collapse to a line when both endpoints are
            # mapped to exactly the same position. This is an intentional
            # export-only consequence of seam regularisation, not lost input.
            if changed and not has_apertures and np.linalg.matrix_rank(xyz-centre, tol=1e-12) < 2:
                return [], True
            raise ValueError("EnergyModel.ByTopology - Degenerate non-collapsed export face.")
        if not outer.is_valid:
            raise ValueError("EnergyModel.ByTopology - Invalid export polygon.")
        valid_holes = []
        for h in hole_rings:
            if len(set(h)) < 3:
                raise ValueError("EnergyModel.ByTopology - Seam adjustment collapsed an internal boundary.")
            valid_holes.append(h)
        region = Polygon(projected, [project(h) for h in valid_holes])
        if not region.is_valid:
            raise ValueError("EnergyModel.ByTopology - Invalid export region with internal boundaries.")
        if has_apertures:
            # Hosted apertures must stay attached to one gross parent. Check
            # renderability, but never cut the parent into opening panels.
            if len(ring) > 3 and not can_triangulate(ring):
                cleaned = EnergyModel._OSMCleanRing(ring, remove_collinear=True)
                candidate = Polygon(project(cleaned)) if len(cleaned) >= 3 else Polygon()
                if (len(cleaned) >= 3 and candidate.is_valid and
                    candidate.symmetric_difference(outer).area <= max(1e-10, outer.area*1e-10) and
                    can_triangulate(cleaned)):
                    return [cleaned], False
                raise ValueError('EnergyModel.ByTopology - Hosted aperture parent cannot be rendered by OpenStudio without subdivision.')
            return [ring], False

        # This is the OpenStudio triangulator's own point-coincidence
        # threshold (metres), not a relaxation of TopologicPy's tolerance.
        # Exact mode retains these short edges. Do not merge their triangles
        # into n-gons that the downstream triangulator may collapse.
        sdk_tolerance = 0.001
        def short_edge(points):
            p = np.asarray(points, dtype=float)
            return bool(np.any(np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1) < sdk_tolerance))
        has_short_edges = any(short_edge(p) for p in [ring]+valid_holes)
        # Concavity does not imply non-planarity. A simple polygon without
        # unhosted holes is a single OpenStudio Surface whenever the SDK can
        # render it. Keep the original vertices (including shared-edge
        # constraints) rather than introducing artificial diagonal boundaries.
        # Preserve genuine sub-millimetre steps, even when the preview
        # triangulator cannot render the exact polygon.
        planar = float(np.max(np.abs((xyz-centre) @ axes[-1]))) <= 1e-7
        if not valid_holes and planar:
            if len(ring) == 3 or can_triangulate(ring):
                return [ring], False
            cleaned = EnergyModel._OSMCleanRing(ring)
            candidate = Polygon(project(cleaned)) if len(cleaned) >= 3 else Polygon()
            if (candidate.is_valid and candidate.symmetric_difference(outer).area <=
                    max(1e-10, outer.area*1e-10) and can_triangulate(cleaned)):
                return [cleaned], False
            if has_short_edges:
                # The SDK's visualization triangulator may collapse genuine
                # sub-millimetre steps. Its failure is not non-planarity.
                # Preserve the exact source polygon in the OSM, rather than
                # forcing a diagonal subdivision or losing enclosure geometry.
                warnings.warn('OpenStudio preview triangulator rejected a planar short-edge polygon; preserving the exact polygon in OSM. Review its rendering and simulation translation.', RuntimeWarning)
                return [ring], False

        # Constrained triangulation uses boundary vertices. Reuse the exact
        # original (or explicitly snapped) 3D points rather than round-trip
        # through a newly constructed native Face and its tolerances.
        source_points = {}
        for points in [ring]+valid_holes:
            for uv, p in zip(project(points), points):
                source_points[tuple(uv)] = tuple(p)
        def unproject(loop):
            return [source_points.get(tuple(uv), tuple(centre+np.asarray(uv)@axes[:2])) for uv in loop]
        # Subdivision is a last resort for actual holes or SDK-incompatible
        # polygons, not a preferred surface representation.
        # Otherwise recombine adjacent pieces as far as the SDK allows. Only
        # valid, hole-free unions are accepted, and each union is tested with
        # the same coordinate cleaning used for the final OpenStudio surface.
        triangles = EnergyModel._ExportTriangles2D(region, merge_small=False)
        if has_short_edges:
            loops = [unproject(loop) for loop in triangles]
        else:
            loops = EnergyModel._OSMMergeExportPatches(
                triangles, unproject,
                lambda points: not short_edge(points) and can_triangulate(points))
        patches = [Polygon(project(loop)) for loop in loops]
        merged = unary_union(patches)
        budget = max(1e-7, region.area*1e-7)
        if not loops or merged.symmetric_difference(region).area > budget or sum(p.area for p in patches)-merged.area > budget:
            raise ValueError("EnergyModel.ByTopology - Export subdivision changes the surface area or fills its holes.")
        return loops, False

    @staticmethod
    def _VoidApproximation(data, identifier, boundary_condition, area):
        # Record a geometrically retained void closed by an opaque thermal patch.
        return dict(export_surface=str(identifier), tpy_id=data.get('tpy_id'),
                    tpy_parent_id=data.get('tpy_parent_id'), opening_id=data.get('bim2bem_opening_id'),
                    boundary_condition=str(boundary_condition), area_m2=float(area),
                    treatment='opaque_approximation', airflow_modelled=False)

    @staticmethod
    def _VoidApproximationWarning(records):
        ids = {r.get('tpy_id') or r.get('opening_id') or r['export_surface'] for r in records}
        return (f'{len(ids)} unfilled opening source(s) retained as opaque thermal patches '
                f'({len(records)} exported surface references). No exterior/unresolved airflow is modelled; '
                'review these approximations before simulation.')

    @staticmethod
    def _IsUnfilledOpening(kind):
        """Explicit unfilled opening semantics; generic apertures remain glazing."""
        return str(kind or '').strip().lower().replace('_', '').replace(' ', '').replace('-', '') in {
            'void', 'hole', 'opening', 'air', 'airboundary', 'unfilled', 'unfilledopening'}

    @staticmethod
    def _ExportAirBoundaryPatches(coordinates, holes, openings, tolerance=1e-7):
        """Partition a gross planar host into opaque and air-boundary polygons.

        openings is a list of (3D ring, metadata) pairs, one per explicit void.
        The partition is independent of host winding, uses exact source points,
        and retains the entire original enclosure (no change of room volume).
        This is an export-only operation. The caller pairs both room sides and
        assigns an air construction, not a door/window, to the void patches.
        """
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        def canonical(points):
            points = [tuple(round(float(v), 12) for v in p) for p in points]
            if len(points) > 1 and points[0] == points[-1]: points.pop()
            k = min(range(len(points)), key=points.__getitem__)
            return min(points[k:]+points[:k], [points[(k-i)%len(points)] for i in range(len(points))])
        outer = canonical(coordinates)
        if len(outer) < 3: raise ValueError('Air-boundary host has fewer than three vertices.')
        xyz = np.array(outer); centre = xyz.mean(axis=0)
        _, _, axes = np.linalg.svd(xyz-centre, full_matrices=False)
        normal = axes[-1]
        if max(abs((xyz-centre)@normal)) > tolerance:
            raise ValueError('Air-boundary host is not planar.')
        # Use the two remaining Cartesian axes, avoiding a lossy 3D rotation.
        drop = int(np.argmax(abs(normal))); keep = [i for i in range(3) if i != drop]
        def project(points): return [tuple(float(p[i]) for i in keep) for p in points]
        source = {}
        def remember(points):
            for p, uv in zip(points, project(points)): source.setdefault(uv, tuple(p))
        def lift(loop):
            result = []
            for uv in loop:
                if tuple(uv) in source: result.append(source[tuple(uv)]); continue
                p = centre.copy(); p[keep] = uv
                p[drop] = centre[drop] - ((p[keep]-centre[keep])@normal[keep])/normal[drop]
                result.append(tuple(round(float(v), 12) for v in p))
            return canonical(result)
        remember(outer)
        holes = [canonical(h) for h in holes]
        for h in holes: remember(h)
        host = Polygon(project(outer), [project(h) for h in holes])
        if not host.is_valid or host.area <= 1e-12: raise ValueError('Invalid air-boundary host polygon.')
        patches, air = [], []
        budget = max(1e-10, host.area*1e-10)
        for points, data in openings:
            ring = canonical(points)
            if len(ring)<3 or max(abs((np.array(ring)-centre)@normal)) > tolerance:
                raise ValueError('Unfilled opening is not coplanar with its host.')
            poly = Polygon(project(ring))
            if not poly.is_valid or poly.area <= 1e-12 or poly.difference(host).area > budget:
                raise ValueError('Invalid or out-of-host unfilled opening.')
            if any(poly.intersection(p).area > budget for p in patches):
                raise ValueError('Overlapping unfilled openings.')
            # Duplicate native references are removed by callers; distinct
            # source openings must not silently become one air boundary.
            remember(ring); patches.append(poly); air.append((ring, data))
        remainder = host.difference(unary_union(patches))
        opaque = []
        parts = [remainder] if remainder.geom_type == 'Polygon' else list(getattr(remainder, 'geoms', []))
        for part in parts:
            if part.is_empty: continue
            if part.geom_type != 'Polygon' or not part.is_valid: raise ValueError('Invalid opaque remainder around an unfilled opening.')
            if not part.interiors:
                opaque.append(lift(list(part.exterior.coords)[:-1]))
            else:
                loops = EnergyModel._ExportTriangles2D(part, merge_small=False)
                opaque.extend(EnergyModel._OSMMergeExportPatches(loops, lift, lambda p: True))
        result = [(p, None) for p in opaque] + air
        polygons = [Polygon(project(p)) for p, _ in result]
        union = unary_union(polygons)
        if (not result or any(not p.is_valid for p in polygons) or
                union.symmetric_difference(host).area > budget or
                sum(p.area for p in polygons)-union.area > budget):
            raise ValueError('Air-boundary partition changed enclosure coverage.')
        return sorted(result, key=lambda item: (item[1] is not None, item[0]))

    @staticmethod
    def _ProjectOpeningToHost(points, host_points, tolerance=1e-5):
        """Project export-only opening coordinates onto a planar host, within tolerance.

        Reject degenerate or genuinely non-coplanar geometry; retain vertex order.
        Returns coordinates and optional auditable numerical correction metadata.
        """
        import numpy as np
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Opening projection requires a positive finite tolerance.')
        p = np.asarray(points, dtype=float)
        h = np.asarray(host_points, dtype=float)
        if (p.ndim != 2 or h.ndim != 2 or p.shape[1:] != (3,) or h.shape[1:] != (3,)
                or len(p) < 3 or len(h) < 3 or not np.isfinite(p).all() or not np.isfinite(h).all()):
            raise ValueError('Invalid opening or host coordinates.')
        centre = h.mean(axis=0)
        _, singular, axes = np.linalg.svd(h-centre, full_matrices=False)
        if singular[1] <= 1e-12:
            raise ValueError('Degenerate opening host plane.')
        normal = axes[-1]
        if np.max(np.abs((h-centre) @ normal)) > tolerance:
            raise ValueError('Opening host is non-planar beyond modelling tolerance.')
        offsets = (p-centre) @ normal
        distance = float(np.max(np.abs(offsets)))
        if distance > tolerance:
            raise ValueError(f'Opening deviates from its host by {distance:.9g} m, exceeding {tolerance:.9g} m.')
        projected = p-offsets[:, None]*normal
        from shapely.geometry import Polygon
        polygon = Polygon((projected-centre) @ axes[:2].T)
        if not polygon.is_valid or polygon.area <= 1e-12:
            raise ValueError('Opening projection produced a degenerate or invalid polygon.')
        correction = None
        if distance > 1e-10:
            correction = {'method': 'orthogonal_host_plane_projection',
                          'max_displacement_m': distance, 'tolerance_m': tolerance,
                          'export_area_m2': float(polygon.area)}
        return [tuple(float(v) for v in row) for row in projected], correction

    @staticmethod
    def _OpeningPatchIndex(points, patches, tolerance=1e-7):
        """Find a single opaque patch containing an ordinary hosted opening."""
        import numpy as np
        from shapely.geometry import Polygon
        p = np.asarray(points, dtype=float)
        centre = p.mean(axis=0)
        _, _, axes = np.linalg.svd(p-centre, full_matrices=False)
        def polygon(ring): return Polygon((np.asarray(ring)-centre)@axes[:2].T)
        opening = polygon(p)
        if not opening.is_valid or opening.area <= 0: raise ValueError('Invalid hosted opening.')
        candidates = [i for i, (ring, data) in enumerate(patches) if data is None and
                      max(abs((np.asarray(ring)-centre)@axes[-1])) <= tolerance and
                      polygon(ring).buffer(tolerance).covers(opening)]
        if len(candidates) != 1:
            raise ValueError('Ordinary opening crosses the subdivision around an unfilled opening; cannot preserve its host unambiguously.')
        return candidates[0]

    @staticmethod
    def _OSMMergeExportPatches(loops, unproject, accepts):
        """Greedily remove artificial partition edges without changing coverage.

        All polygons belong to one source face. No merge across source faces,
        rooms, constructions or aperture hosts is performed here. Use exact
        projected unions; retain the original 3D boundary coordinates through
        the caller's unproject mapping. Rejected unions leave both patches
        untouched. Deterministic longest-shared-edge priority favours large
        contiguous polygons, with triangles retained only when necessary.
        """
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        import heapq

        # Operate directly in the original projection, avoiding numerical
        # changes from a 3D round trip during boundary matching and merging.
        patches = {i: Polygon(loop) for i, loop in enumerate(loops)}
        # Preserve the unmodified triangle rings in case no merge is accepted.
        rings = {i: unproject(loop) for i, loop in enumerate(loops)}
        keys = list(patches)
        tree = STRtree([patches[i] for i in keys])
        neighbours = {i: set() for i in keys}
        queue = []

        def enqueue(i, j):
            if i == j or j in neighbours[i]:
                return
            a, b = patches[i], patches[j]
            shared = a.boundary.intersection(b.boundary).length
            if shared <= 1e-9:
                return
            neighbours[i].add(j)
            neighbours[j].add(i)
            heapq.heappush(queue, (-shared, min(i, j), max(i, j)))

        for i in keys:
            for index in tree.query(patches[i], predicate='intersects'):
                j = keys[int(index)]
                if j > i:
                    enqueue(i, j)

        next_id = len(keys)
        while queue:
            _, i, j = heapq.heappop(queue)
            if i not in patches or j not in patches:
                continue
            a, b = patches[i], patches[j]
            union = a.union(b)
            if (union.geom_type != 'Polygon' or not union.is_valid or
                    union.interiors or abs(union.area-a.area-b.area) >
                    max(1e-12, (a.area+b.area)*1e-10)):
                continue
            candidate = unproject(list(union.exterior.coords)[:-1])
            if not accepts(candidate):
                continue
            # A previously rejected union may become admissible after a
            # neighbouring polygon is merged. Reconsider its new adjacency.
            adjacent = (neighbours[i] | neighbours[j]) - {i, j}
            for k in adjacent:
                neighbours[k].discard(i)
                neighbours[k].discard(j)
            for k in (i, j):
                del patches[k], rings[k], neighbours[k]
            k = next_id
            next_id += 1
            patches[k] = union
            rings[k] = candidate
            neighbours[k] = set()
            for other in sorted(adjacent):
                enqueue(k, other)
        return [rings[i] for i in sorted(rings)]

    @staticmethod
    def _OSMVerticalSeams(coordinates, tolerance=0.001):
        """Reconcile only near-coincident vertical seams with shared coordinates."""
        from collections import defaultdict
        groups = defaultdict(set)
        for x, y, z in coordinates:
            groups[(x, y)].add(z)
        result = {}; adjusted = 0; maximum = 0.0
        for (x, y), values in groups.items():
            clusters = []
            for z in sorted(values):
                if clusters and z-clusters[-1][0] <= tolerance:
                    clusters[-1].append(z)
                else:
                    clusters.append([z])
            for cluster in clusters:
                if len(cluster) < 2:
                    continue
                target = (cluster[0]+cluster[-1])/2
                for z in cluster:
                    result[(x, y, z)] = target
                    maximum = max(maximum, abs(target-z)); adjusted += 1
        return result, {'method':'shared_vertical_seam_regularisation', 'tolerance_m':tolerance,
                        'adjusted_vertices':adjusted,'maximum_displacement_m':maximum}

    @staticmethod
    def _ExteriorBoundaryCondition(dictionary, lowest_level, elevations, normal_z, tolerance=1e-5, has_openings=False):
        """Use explicit exposure evidence, then the shared basal-floor assumption.

        Negative IFC coordinates alone do not establish contact with ground.
        Unknown wall exposure remains the existing outdoor assumption; the
        analytical model retains its unresolved-exposure review information.
        """
        import json
        record = dictionary.get('analytical_record', {})
        if isinstance(record, str):
            try:
                record = json.loads(record)
            except (ValueError, TypeError):
                record = {}
        exposure = str(record.get('exposure', dictionary.get('exposure', 'unknown'))).lower()
        if exposure in {'ground', 'external_earth', 'earth'}:
            return 'Ground'
        if exposure in {'outdoors', 'external', 'air'}:
            return 'Outdoors'
        return 'Ground' if not has_openings and normal_z < -0.707 and elevations and max(elevations) <= lowest_level+tolerance else 'Outdoors'

    @staticmethod
    def _CleanGBXMLPolyLoops(xml, tolerance=1e-7):
        """Remove only redundant points, preserving polygon geometry and winding.

        Conforming CellComplex faces can contain many collinear seam vertices.
        Some gbXML consumers derive a plane from the first three points, so
        those seam vertices must not be carried into their polygon loops.
        """
        from xml.dom import minidom
        document = minidom.parseString(xml)
        changed = False
        try:
            for loop in document.getElementsByTagName('*'):
                if loop.localName != 'PolyLoop':
                    continue
                nodes = [n for n in loop.childNodes if n.nodeType == n.ELEMENT_NODE and n.localName == 'CartesianPoint']
                points = []
                for node in nodes:
                    values = [float(''.join(t.data for t in c.childNodes if t.nodeType == t.TEXT_NODE))
                              for c in node.childNodes if c.nodeType == c.ELEMENT_NODE and c.localName == 'Coordinate']
                    if len(values) not in (2, 3) or not all(math.isfinite(v) for v in values):
                        raise ValueError('gbXML contains an invalid polygon coordinate.')
                    points.append(tuple(values + [0.0] * (3-len(values))))
                if len(points) < 3:
                    raise ValueError('gbXML contains an incomplete polygon loop.')
                keep = list(range(len(points)))
                # Re-test neighbours after each removal. Only remove a point
                # on the segment joining its neighbours, never a reversal or
                # a genuine bend. Coordinates themselves are never rounded.
                progress = True
                while progress and len(keep) > 3:
                    progress = False
                    for k, index in enumerate(keep):
                        a, p, b = points[keep[k-1]], points[index], points[keep[(k+1) % len(keep)]]
                        d = tuple(b[i]-a[i] for i in range(3))
                        q = tuple(p[i]-a[i] for i in range(3))
                        length2 = sum(v*v for v in d)
                        if length2 <= tolerance*tolerance:
                            redundant = sum(v*v for v in q) <= tolerance*tolerance
                        else:
                            t = sum(q[i]*d[i] for i in range(3))/length2
                            redundant = 0 <= t <= 1 and sum((q[i]-t*d[i])**2 for i in range(3)) <= tolerance*tolerance
                        if redundant:
                            keep.pop(k); progress = True; changed = True
                            break
                # Decimal gbXML coordinates can turn an exactly collinear
                # seam into a tiny, almost-collinear bend. Preserve that bend,
                # but start the loop at its strongest consecutive triangle so
                # first-three-point plane calculations remain well conditioned.
                def corner_area2(k):
                    a, b, c = [points[keep[(k+j) % len(keep)]] for j in range(3)]
                    u = [b[i]-a[i] for i in range(3)]
                    v = [c[i]-a[i] for i in range(3)]
                    return sum((u[i]*v[j]-u[j]*v[i])**2 for i, j in [(0, 1), (1, 2), (2, 0)])
                start = max(range(len(keep)), key=corner_area2)
                if corner_area2(start) == 0:
                    raise ValueError('gbXML contains a degenerate polygon loop.')
                if start:
                    keep = keep[start:] + keep[:start]
                    changed = True
                # Guard the area and winding of every simplified loop.
                import numpy as np
                def area_vector(indices):
                    p = np.asarray([points[i] for i in indices], dtype=float)
                    p -= p.mean(axis=0)
                    return np.cross(p, np.roll(p,-1,axis=0)).sum(axis=0)*0.5
                original_area = area_vector(range(len(points)))
                new_area = area_vector(keep)
                if float(original_area @ new_area) <= 0 or np.linalg.norm(original_area-new_area) > max(1e-9, np.linalg.norm(original_area)*1e-7):
                    keep = list(range(len(points)))
                    start = 0
                retained = set(keep)
                for index, node in enumerate(nodes):
                    if index not in retained:
                        loop.removeChild(node); node.unlink()
                if start:
                    for index in keep:
                        loop.appendChild(nodes[index])
            return document.toxml() if changed else xml
        finally:
            document.unlink()

    @staticmethod
    def _CommitExport(source, destination, overwrite):
        """Publish a staged file; no-clobber mode also protects concurrent writers."""
        if overwrite:
            os.replace(source, destination)
        else:
            # Both files are on the same filesystem. A hard link is atomic
            # and fails if the destination already exists.
            os.link(source, destination)

    @staticmethod
    def _ExportStaged(model, path, overwrite, gbxml):
        import tempfile
        from pathlib import Path
        from xml.etree import ElementTree
        method = 'EnergyModel.ExportToGBXML' if gbxml else 'EnergyModel.ExportToOSM'
        openstudio = EnergyModel._ImportOpenStudio(method)
        if openstudio is None:
            return None
        if not isinstance(path, str) or not path:
            warnings.warn(method + ' - Invalid output path.')
            return None
        suffix = '.xml' if gbxml else '.osm'
        if not path.lower().endswith(suffix):
            path += suffix
        target = Path(path)
        try:
            if not overwrite and (target.exists() or target.is_symlink()):
                raise FileExistsError(str(target))
            # A private staging directory keeps all SDK writes away from the
            # destination, including when the SDK returns False after writing.
            with tempfile.TemporaryDirectory(dir=target.parent, prefix='.topologicpy-export-') as folder:
                staged = Path(folder) / target.name
                os_path = EnergyModel._OSPath(str(staged), openstudio)
                if gbxml:
                    translator = openstudio.gbxml.GbXMLForwardTranslator()
                    try:
                        result = translator.modelToGbXML(model, os_path)
                    except TypeError:
                        result = translator.modelToGbXML(model, str(staged))
                else:
                    try:
                        result = model.save(os_path, True)
                    except TypeError:
                        result = model.save(str(staged), True)
                if not result or not staged.is_file() or staged.stat().st_size == 0:
                    raise IOError('OpenStudio did not produce a successful export.')
                if gbxml:
                    xml = EnergyModel._CleanGBXMLForModel(model, staged.read_text(encoding='utf-8'))
                    if ElementTree.fromstring(xml).tag.rsplit('}', 1)[-1] != 'gbXML':
                        raise ValueError('Invalid gbXML document root.')
                    staged.write_text(xml, encoding='utf-8', newline='\n')
                else:
                    # Reopen using the SDK, not merely a filename/size check.
                    if EnergyModel.ByOSMPath(str(staged)) is None:
                        raise ValueError('OpenStudio could not reopen the staged OSM.')
                EnergyModel._CommitExport(staged, target, overwrite)
                return result
        except Exception as error:
            warnings.warn(f'{method} - Error: {error}. Returning None.')
            return None

    @staticmethod
    def ExportToGBXML(model, path, overwrite=False):
        """Export gbXML transactionally, preserving an existing file on failure."""
        return EnergyModel._ExportStaged(model, path, overwrite, True)

    @staticmethod
    def ExportToOSM(model, path, overwrite=False):
        """Export OSM transactionally, preserving an existing file on failure."""
        return EnergyModel._ExportStaged(model, path, overwrite, False)

    @staticmethod
    def GBXMLString(model):
        """
        Returns the GBXML string of the input OSM model.
        """
        openstudio = EnergyModel._ImportOpenStudio("EnergyModel.GBXMLString")
        if openstudio is None:
            return None
        try:
            xml = openstudio.gbxml.GbXMLForwardTranslator().modelToGbXMLString(model)
            return EnergyModel._CleanGBXMLForModel(model, xml)
        except Exception as e:
            warnings.warn(f"EnergyModel.GBXMLString - Error: Could not create GBXML string ({e}). Returning None.")
            return None
    
    @staticmethod
    def Query(model,
              reportName: str = "HVACSizingSummary",
              reportForString: str = "Entire Facility",
              tableName: str = "Zone Sensible Cooling",
              columnName: str = "Calculated Design Load",
              rowNames: list = None,
              units: str = "W"):
        """
        Queries the model for values.
        """
        if rowNames is None:
            rowNames = []
        elif not isinstance(rowNames, list):
            rowNames = [rowNames]

        sqlFile = EnergyModel._SQLFile(model)
        if sqlFile is None:
            return []

        def doubleValueFromQuery(sqlFile, reportName, reportForString, tableName, columnName, rowName, units):
            query = (
                "SELECT Value FROM tabulardatawithstrings WHERE "
                "ReportName='" + EnergyModel._SQLValue(reportName) + "' AND "
                "ReportForString='" + EnergyModel._SQLValue(reportForString) + "' AND "
                "TableName = '" + EnergyModel._SQLValue(tableName) + "' AND "
                "RowName = '" + EnergyModel._SQLValue(rowName) + "' AND "
                "ColumnName= '" + EnergyModel._SQLValue(columnName) + "' AND "
                "Units='" + EnergyModel._SQLValue(units) + "'"
            )
            try:
                osOptionalDoubleValue = sqlFile.execAndReturnFirstDouble(query)
                if osOptionalDoubleValue.is_initialized():
                    return osOptionalDoubleValue.get()
            except Exception:
                pass
            return None

        return [doubleValueFromQuery(sqlFile, reportName, reportForString, tableName, columnName, rowName, units) for rowName in rowNames]
    
    @staticmethod
    def ReportNames(model):
        """
        Returns the report names found in the input OSM model.
        """
        sql = EnergyModel._SQLFile(model)
        if sql is None:
            return []
        reportNames = EnergyModel._VectorOfString(sql.execAndReturnVectorOfString("SELECT ReportName FROM tabulardatawithstrings"))
        return list(OrderedDict((x, 1) for x in reportNames).keys())

    @staticmethod
    def RowNames(model, reportName, tableName):
        """
        Returns the list of row names given an OSM model, report name, and table name.
        """
        sql = EnergyModel._SQLFile(model)
        if sql is None:
            return []
        query = "SELECT RowName FROM tabulardatawithstrings WHERE ReportName = '" + EnergyModel._SQLValue(reportName) + "' AND TableName = '" + EnergyModel._SQLValue(tableName) + "'"
        rowNames = EnergyModel._VectorOfString(sql.execAndReturnVectorOfString(query))
        return list(OrderedDict((x, 1) for x in rowNames).keys())

    @staticmethod
    def Run(model, weatherFilePath: str = None, osBinaryPath: str = None, outputFolder: str = None, removeFiles: bool = False):
        """
        Runs an energy simulation.
        """
        import subprocess
        import time

        openstudio = EnergyModel._ImportOpenStudio("EnergyModel.Run")
        if openstudio is None:
            return None
        if model is None:
            warnings.warn("EnergyModel.Run - Error: The input model is None. Returning None.")
            return None

        def deleteOldFiles(path):
            EnergyModel._CleanupSimulationRuns(path)

        if not weatherFilePath:
            weatherFilePath = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "EnergyModel", "GBR_London.Gatwick.037760_IWEC.epw")
        if not os.path.exists(weatherFilePath):
            warnings.warn(f"EnergyModel.Run - Error: Weather file not found: {weatherFilePath}. Returning None.")
            return None

        if not osBinaryPath:
            osBinaryPath = shutil.which("openstudio")
        if not osBinaryPath:
            warnings.warn("EnergyModel.Run - Error: Could not find the OpenStudio executable. Returning None.")
            return None

        utcnow = datetime.now(timezone.utc)
        timestamp = utcnow.strftime("UTC-%Y-%m-%d-%H-%M-%S")
        if not outputFolder:
            outputFolder = os.path.join(os.path.expanduser("~"), "EnergyModels")

        if removeFiles:
            deleteOldFiles(outputFolder)

        import tempfile
        import re
        run_directory = None
        try:
            os.makedirs(outputFolder, exist_ok=True)
            outputFolder = tempfile.mkdtemp(prefix='topologicpy-' + timestamp + '-', dir=os.path.abspath(outputFolder))
            run_directory = outputFolder
            with open(os.path.join(outputFolder, '.topologicpy-simulation'), 'x', encoding='utf-8') as marker:
                marker.write('TopologicPy simulation v1\n')
            try:
                building_name = model.getBuilding().name().get()
            except Exception:
                building_name = "TopologicBuilding"

            building_name = re.sub(r'[^A-Za-z0-9_.-]', '_', str(building_name)).strip(' .')[:120] or 'TopologicBuilding'
            # Avoid Windows reserved names, traversal and ambiguous device paths.
            if building_name.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}:
                building_name = 'building-' + building_name
            osmPath = os.path.join(outputFolder, building_name + ".osm")
            oswPath = os.path.join(outputFolder, building_name + ".osw")

            try:
                saved = model.save(EnergyModel._OSPath(osmPath, openstudio), True)
            except TypeError:
                saved = model.save(osmPath, True)
            if not saved or not os.path.isfile(osmPath) or not os.path.getsize(osmPath):
                raise IOError('Could not save simulation seed OSM.')

            workflow = model.workflowJSON()
            try:
                workflow.setSeedFile(EnergyModel._OSPath(osmPath, openstudio))
            except TypeError:
                workflow.setSeedFile(osmPath)

            try:
                workflow.setWeatherFile(EnergyModel._OSPath(weatherFilePath, openstudio))
            except TypeError:
                workflow.setWeatherFile(weatherFilePath)

            try:
                saved = workflow.saveAs(EnergyModel._OSPath(oswPath, openstudio))
            except TypeError:
                saved = workflow.saveAs(oswPath)
            if saved is False or not os.path.isfile(oswPath) or not os.path.getsize(oswPath):
                raise IOError('Could not save simulation workflow.')

            cmd = [osBinaryPath, "run", "-w", oswPath]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                warnings.warn("EnergyModel.Run - Error: OpenStudio simulation failed. " + (result.stderr or result.stdout or "")[-4000:])
                return None

            sqlPath = os.path.join(outputFolder, "run", "eplusout.sql")
            if not os.path.exists(sqlPath):
                warnings.warn("EnergyModel.Run - Error: Simulation SQL file was not created. Returning None.")
                return None

            try:
                osSqlFile = openstudio.SqlFile(EnergyModel._OSPath(sqlPath, openstudio))
            except TypeError:
                osSqlFile = openstudio.SqlFile(sqlPath)
            model.setSqlFile(osSqlFile)
            return model
        except Exception as error:
            warnings.warn(f'EnergyModel.Run - Error: {error}. Returning None.')
            return None
        finally:
            if run_directory is not None:
                try:
                    with open(os.path.join(run_directory, '.topologicpy-completed'), 'x', encoding='utf-8') as marker:
                        marker.write('TopologicPy simulation finished v1\n')
                except OSError as error:
                    warnings.warn(f'EnergyModel.Run - Could not mark run as finished: {error}')

    @staticmethod
    def _CleanupSimulationRuns(path):
        """Only remove old, marked, non-linked runs created by this version."""
        import time
        import re
        from pathlib import Path
        root = Path(path)
        if not root.is_dir() or root.is_symlink() or getattr(root, 'is_junction', lambda: False)():
            return
        cutoff = time.time() - 30 * 86400
        try:
            entries = list(root.iterdir())
        except OSError as error:
            warnings.warn(f'EnergyModel.Run - Could not enumerate simulation folder: {error}')
            return
        for entry in entries:
            try:
                if not re.fullmatch(r'topologicpy-UTC-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-[A-Za-z0-9_]+', entry.name):
                    continue
                if entry.is_symlink() or not entry.is_dir() or getattr(entry, 'is_junction', lambda: False)():
                    continue
                marker = entry / '.topologicpy-simulation'
                if marker.is_symlink() or not marker.is_file() or marker.read_text(encoding='utf-8') != 'TopologicPy simulation v1\n':
                    continue
                finished = entry / '.topologicpy-completed'
                if finished.is_symlink() or not finished.is_file() or finished.read_text(encoding='utf-8') != 'TopologicPy simulation finished v1\n':
                    continue
                if max(entry.stat().st_mtime, marker.stat().st_mtime, finished.stat().st_mtime) >= cutoff:
                    continue
                # Do not delete a run containing links or junctions.
                if any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)() for p in entry.rglob('*')):
                    continue
                shutil.rmtree(entry)
            except (OSError, UnicodeError) as error:
                warnings.warn(f'EnergyModel.Run - Cleanup skipped {entry}: {error}')

    @staticmethod
    def SpaceDictionaries(model):
        """
        Return the space dictionaries found in the input OSM model.
        """
        try:
            types = list(model.getSpaceTypes())
        except Exception:
            types = []
        names = []
        colors = []
        for aType in types:
            names.append(EnergyModel._ObjectName(aType, ""))
            colors.append(EnergyModel._RenderingColorRGB(aType))
        return {"types": types, "names": names, "colors": colors}
    
    @staticmethod
    def SpaceTypes(model):
        """
        Return the space types found in the input OSM model.
        """
        try:
            return list(model.getSpaceTypes())
        except Exception:
            return []
    
    @staticmethod
    def SpaceTypeNames(model):
        """
        Return the space type names found in the input OSM model.
        """
        try:
            types = list(model.getSpaceTypes())
        except Exception:
            types = []
        return [EnergyModel._ObjectName(aType, "") for aType in types]
    
    @staticmethod
    def SpaceColors(model):
        """
        Return the space colors found in the input OSM model.
        """
        try:
            types = list(model.getSpaceTypes())
        except Exception:
            types = []
        return [EnergyModel._RenderingColorRGB(aType) for aType in types]
    
    @staticmethod
    def SqlFile(model):
        """
        Returns the SQL file found in the input OSM model.
        """
        return EnergyModel._SQLFile(model)
    
    @staticmethod
    def TableNames(model, reportName):
        """
        Returns the table names found in the input OSM model and report name.
        """
        sql = EnergyModel._SQLFile(model)
        if sql is None:
            return []
        query = "SELECT TableName FROM tabulardatawithstrings WHERE ReportName='" + EnergyModel._SQLValue(reportName) + "'"
        tableNames = EnergyModel._VectorOfString(sql.execAndReturnVectorOfString(query))
        return list(OrderedDict((x, 1) for x in tableNames).keys())

    @staticmethod
    def Topologies(model, tolerance=0.0001):
        """
        Returns the topologies found in the input OSM model.
        """
        if model is None:
            return {"cells": [], "apertures": [], "shadingFaces": []}

        from topologicpy.Vertex import Vertex
        from topologicpy.Edge import Edge
        from topologicpy.Wire import Wire
        from topologicpy.Face import Face
        from topologicpy.Shell import Shell
        from topologicpy.Cell import Cell
        from topologicpy.Cluster import Cluster
        from topologicpy.Dictionary import Dictionary
        from topologicpy.Aperture import Aperture
        from topologicpy.Context import Context
        from topologicpy.Topology import Topology

        def point_xyz(point):
            values = []
            for name in ("x", "y", "z"):
                attr = getattr(point, name, None)
                if callable(attr):
                    values.append(attr())
                elif attr is not None:
                    values.append(attr)
                else:
                    values.append(None)
            if all(v is not None for v in values):
                return values
            try:
                return [point[0], point[1], point[2]]
            except Exception:
                return [None, None, None]

        def transform_topology(topology, osTransformation):
            if topology is None:
                return None
            try:
                osTranslation = osTransformation.translation()
                osMatrix = osTransformation.rotationMatrix()
                return Core.TopologyUtility.Transform(
                    topology,
                    osTranslation.x(), osTranslation.y(), osTranslation.z(),
                    osMatrix[0, 0], osMatrix[0, 1], osMatrix[0, 2],
                    osMatrix[1, 0], osMatrix[1, 1], osMatrix[1, 2],
                    osMatrix[2, 0], osMatrix[2, 1], osMatrix[2, 2],
                )
            except Exception:
                return topology

        def surfaceToFace(surface):
            try:
                surfaceVertices = list(surface.vertices())
            except Exception:
                return None
            if not surfaceVertices or len(surfaceVertices) < 3:
                return None

            surfaceEdges = []
            n = len(surfaceVertices)
            for i in range(n):
                j = (i + 1) % n
                sx, sy, sz = point_xyz(surfaceVertices[i])
                ex, ey, ez = point_xyz(surfaceVertices[j])
                if None in [sx, sy, sz, ex, ey, ez]:
                    continue
                sv = Vertex.ByCoordinates(sx, sy, sz)
                ev = Vertex.ByCoordinates(ex, ey, ez)
                edge = Edge.ByStartVertexEndVertex(sv, ev, tolerance=tolerance, silent=True)
                if edge:
                    surfaceEdges.append(edge)

            if len(surfaceEdges) < 3:
                return None
            surfaceWire = Wire.ByEdges(surfaceEdges, tolerance=tolerance)
            if surfaceWire is None:
                return None
            return Face.ByWires(surfaceWire, [], tolerance=tolerance)

        def addApertures(face, face_apertures):
            if face is None or not isinstance(face_apertures, list):
                return face
            for aperture in face_apertures:
                if aperture is None:
                    continue
                cen = Topology.CenterOfMass(aperture)
                try:
                    params = Face.ParametersAtVertex(face, cen)
                    u = params[0]
                    v = params[1]
                    w = 0.5
                except Exception:
                    u = 0.5
                    v = 0.5
                    w = 0.5
                context = Context.ByTopologyParameters(face, u, v, w)
                if context is not None:
                    _ = Aperture.ByTopologyContext(aperture, context)
            return face

        try:
            spaces = list(model.getSpaces())
        except Exception:
            spaces = []
        try:
            shadingSurfaces = list(model.getShadingSurfaces())
        except Exception:
            shadingSurfaces = []

        cells = []
        apertures = []
        shadingFaces = []

        for aShadingSurface in shadingSurfaces:
            shadingFace = surfaceToFace(aShadingSurface)
            if shadingFace is None:
                continue
            try:
                group = EnergyModel._OptionalGet(aShadingSurface.shadingSurfaceGroup(), None)
                if group is not None:
                    space = EnergyModel._OptionalGet(group.space(), None)
                    if space is not None:
                        shadingFace = transform_topology(shadingFace, space.transformation())
            except Exception:
                pass
            if shadingFace is not None:
                shadingFaces.append(shadingFace)

        for count, aSpace in enumerate(spaces):
            try:
                osTransformation = aSpace.transformation()
            except Exception:
                osTransformation = None
            try:
                surfaces = list(aSpace.surfaces())
            except Exception:
                surfaces = []

            spaceFaces = []
            for aSurface in surfaces:
                aFace = surfaceToFace(aSurface)
                if aFace is None:
                    continue
                if osTransformation is not None:
                    aFace = transform_topology(aFace, osTransformation)
                if aFace is None:
                    continue

                surface_apertures = []
                try:
                    subSurfaces = list(aSurface.subSurfaces())
                except Exception:
                    subSurfaces = []

                for aSubSurface in subSurfaces:
                    aperture = surfaceToFace(aSubSurface)
                    if aperture is None:
                        continue
                    if osTransformation is not None:
                        aperture = transform_topology(aperture, osTransformation)
                    if aperture is None:
                        continue
                    apertures.append(aperture)
                    surface_apertures.append(aperture)

                addApertures(aFace, surface_apertures)
                spaceFaces.append(aFace)

            spaceFaces = [x for x in spaceFaces if Topology.IsInstance(x, "Face")]
            if len(spaceFaces) == 0:
                continue
            spaceCell = Cell.ByFaces(spaceFaces, tolerance=tolerance)
            if not spaceCell:
                spaceCell = Shell.ByFaces(spaceFaces, tolerance=tolerance)
            if not Topology.IsInstance(spaceCell, "Cell"):
                spaceCell = Cluster.ByTopologies(spaceFaces)

            if Topology.IsInstance(spaceCell, "Topology"):
                keys = ["TPY_id", "TPY_name", "TPY_type", "TPY_color"]
                try:
                    spaceID = str(aSpace.handle()).replace("{", "").replace("}", "")
                except Exception:
                    spaceID = str(count)
                spaceName = EnergyModel._ObjectName(aSpace, "SPACE_" + str(count))
                spaceTypeName = "Unknown"
                color = [255, 255, 255]

                try:
                    spaceType = EnergyModel._OptionalGet(aSpace.spaceType(), None)
                    if spaceType is not None:
                        spaceTypeName = EnergyModel._ObjectName(spaceType, "Unknown")
                        color = EnergyModel._RenderingColorRGB(spaceType)
                except Exception:
                    pass

                values = [spaceID, spaceName, spaceTypeName, color]
                d = Dictionary.ByKeysValues(keys, values)
                spaceCell = Topology.SetDictionary(spaceCell, d)
                cells.append(spaceCell)

        return {"cells": cells, "apertures": apertures, "shadingFaces": shadingFaces}

    @staticmethod
    def Units(model, reportName, tableName, columnName):
        """
        Returns the units string found in the input OSM model, report name, table name, and column name.
        """
        sql = EnergyModel._SQLFile(model)
        if sql is None:
            return None
        query = "SELECT Units FROM tabulardatawithstrings WHERE ReportName = '" + EnergyModel._SQLValue(reportName) + "' AND TableName = '" + EnergyModel._SQLValue(tableName) + "' AND ColumnName = '" + EnergyModel._SQLValue(columnName) + "'"
        try:
            units = sql.execAndReturnFirstString(query)
            if units.is_initialized():
                return units.get()
        except Exception:
            pass
        print("EnergyModel.Units - Error: Could not retrieve the units. Returning None.")
        return None
    
    @staticmethod
    def Version(check: bool = True, silent: bool = False):
        """
        Returns the OpenStudio SDK version number.
        """
        openstudio = EnergyModel._ImportOpenStudio("EnergyModel.Version", silent=silent)
        if openstudio is None:
            return None

        result = getattr(openstudio, "openStudioVersion", None)
        if callable(result):
            result = result()
        else:
            if not silent:
                print("EnergyModel.Version - Error: Could not retrieve the OpenStudio SDK version number. Returning None.")
            return None
        if check is True:
            from topologicpy.Helper import Helper
            result = Helper.CheckVersion("openstudio", result, silent=silent)
        return result

    @staticmethod
    def _ExportTriangles2D(region, merge_small=True):
        """Constrained triangulation with exact boundary, hole and overlap checks."""
        from shapely import constrained_delaunay_triangles
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        if not region.is_valid:
            raise ValueError("Cannot triangulate an invalid export polygon.")
        mesh=constrained_delaunay_triangles(region)
        patches=[part for part in mesh.geoms if part.area>1e-14]
        # Do not export microscopic triangles as independent gbXML surfaces.
        # They are usually produced at a small concave notch or at rounded IFC
        # coordinates and are visually unstable in downstream viewers. Merge
        # each small patch into the neighbouring patch sharing the longest
        # boundary. The union is checked against the original region below, so
        # this changes only the subdivision, never the covered area.
        minimum_patch_area = 0.02
        changed = True
        while merge_small and changed and len(patches) > 1:
            changed = False
            small = [p for p in patches if p.area < minimum_patch_area]
            if not small:
                break
            tiny = min(small, key=lambda p: p.area)
            candidates=[]
            for other in patches:
                if other is tiny:
                    continue
                shared=tiny.boundary.intersection(other.boundary).length
                if shared > 1e-9:
                    candidates.append((shared, other))
            if not candidates:
                break
            neighbour=max(candidates,key=lambda item:item[0])[1]
            merged_patch=tiny.union(neighbour)
            if merged_patch.geom_type != 'Polygon' or merged_patch.interiors:
                break
            patches.remove(tiny); patches.remove(neighbour); patches.append(merged_patch)
            changed = True
        result=[list(part.exterior.coords)[:-1] for part in patches]
        merged=unary_union(patches)
        budget=max(1e-9,region.area*1e-9)
        if not result or merged.symmetric_difference(region).area>budget or sum(p.area for p in patches)-merged.area>budget:
            raise ValueError("Export triangulation failed exact area/overlap validation.")
        return result

    @staticmethod
    def _ExportFaceNormals(faces):
        """Orient a closed shell using shared edge incidence and signed volume."""
        import numpy as np
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        loops, normals, incidences = [], [], {}
        for index, face in enumerate(faces):
            rings = []
            for wire in [Face.ExternalBoundary(face)] + (Face.InternalBoundaries(face) or []):
                ring = np.asarray([Vertex.Coordinates(v, mantissa=10) for v in Wire.Vertices(wire)], dtype=float)
                normal = np.sum(np.cross(ring-ring.mean(0), np.roll(ring, -1, axis=0)-ring.mean(0)), axis=0)
                if not rings:
                    length = np.linalg.norm(normal)
                    if length < 1e-12: raise ValueError("Degenerate export face normal.")
                    normals.append(normal/length)
                elif normal@normals[-1] > 0:
                    ring = ring[::-1]
                rings.append(ring)
                keys = [tuple(round(float(v), 9) for v in p) for p in ring]
                for a, b in zip(keys, keys[1:]+keys[:1]):
                    if a == b: continue
                    incidences.setdefault(tuple(sorted((a,b))), []).append((index, 1 if a < b else -1))
            loops.append(rings)
        neighbours = [[] for _ in faces]
        for edge, owners in incidences.items():
            if len(owners) != 2:
                raise ValueError("Export shell has a non-conforming edge.")
            (a, da), (b, db) = owners
            neighbours[a].append((b, -da*db)); neighbours[b].append((a, -da*db))
        signs = {}
        origin = np.mean([p for rings in loops for p in rings[0]], axis=0)
        for first in range(len(faces)):
            if first in signs: continue
            signs[first] = 1; pending = [first]; component = []
            while pending:
                current = pending.pop(); component.append(current)
                for other, ratio in neighbours[current]:
                    expected = signs[current]*ratio
                    if other in signs:
                        if signs[other] != expected: raise ValueError("Export shell is not consistently orientable.")
                    else: signs[other] = expected; pending.append(other)
            volume = 0.
            for index in component:
                for ring in loops[index]:
                    p = ring-origin
                    volume += signs[index]*sum(float(p[0]@np.cross(p[j],p[j+1])) for j in range(1,len(p)-1))/6
            if abs(volume) < 1e-10: raise ValueError("Export shell has negligible signed volume.")
            if volume < 0:
                for index in component: signs[index] *= -1
        return [(normals[i]*signs[i]).tolist() for i in range(len(faces))]

    @staticmethod
    def _ConformExportEdges(model):
        """Retain common edge subdivisions after planar polygon preparation."""
        import numpy as np
        from scipy.spatial import cKDTree
        openstudio = EnergyModel._ImportOpenStudio("EnergyModel._ConformExportEdges")
        tolerance = 1e-9
        surfaces = list(model.getSurfaces())
        if not surfaces:
            return
        points = np.unique(np.round(np.array([[v.x(),v.y(),v.z()] for s in surfaces for v in s.vertices()]),12),axis=0)
        tree = cKDTree(points)
        for surface in surfaces:
            source = np.round(np.array([[v.x(),v.y(),v.z()] for v in surface.vertices()]),12)
            ring = []
            for a, b in zip(source, np.roll(source,-1,axis=0)):
                d = b-a; length2 = float(d@d)
                if length2 < 1e-18: continue
                candidates = points[tree.query_ball_point((a+b)*.5, np.sqrt(length2)*.5+1e-10)]
                t = ((candidates-a)@d)/length2
                distance = np.linalg.norm(candidates-a-t[:,None]*d,axis=1)
                keep = (t>1e-12)&(t<1-1e-12)&(distance<1e-10)
                interior = candidates[keep]
                ordered = interior[np.argsort(t[keep])] if len(interior) else []
                for p in [a]+list(ordered):
                    if not ring or np.linalg.norm(p-ring[-1]) > tolerance: ring.append(p)
            if len(ring)>1 and np.linalg.norm(ring[0]-ring[-1]) <= tolerance: ring.pop()
            if len(ring)<3: raise ValueError("Edge conformity collapsed an export surface.")
            def strength(i):
                a,b,c=[ring[(i+j)%len(ring)] for j in range(3)]
                return float(np.linalg.norm(np.cross(b-a,c-a)))
            start=max(range(len(ring)),key=strength)
            ring=ring[start:]+ring[:start]
            if not surface.setVertices([openstudio.Point3d(*p.tolist()) for p in ring]):
                raise ValueError("Could not preserve conforming export edges.")
        model.getBuilding().additionalProperties().setFeature('topologicpy_conforming_export', True)

    @staticmethod
    def _GBXMLIdentityForModel(model, xml):
        """Transfer lightweight OSM source references into native gbXML elements.

        OpenStudio translates its own names/gbXML IDs, not TopologicPy keys.
        Resolve the corresponding SDK object by that exact exported identifier,
        then read the source ID from its properties. For an interior surface or
        opening, retain the source references of both SDK sides. XML object IDs
        remain unique even when several panels reference the same topology.
        """
        from xml.etree import ElementTree as ET
        from collections import defaultdict
        import json
        root = ET.fromstring(xml)
        ns = root.tag.split('}')[0] + '}' if root.tag.startswith('{') else ''
        if ns:
            ET.register_namespace('', ns[1:-1])
        ET.register_namespace('xsi', 'http://www.w3.org/2001/XMLSchema-instance')
        def tag(name): return ns + name
        def value(obj, key):
            if hasattr(obj, 'hasAdditionalProperties') and not obj.hasAdditionalProperties():
                return None
            return EnergyModel._OptionalGet(obj.additionalProperties().getFeatureAsString(key))
        def refs(obj):
            ids = {value(obj, 'tpy_id') or value(obj, 'tpy_parent_id')}
            raw = value(obj, 'tpy_ids')
            if raw:
                try: parsed = json.loads(raw)
                except (ValueError, TypeError): parsed = raw
                if isinstance(parsed, list): ids.update(parsed)
                elif isinstance(parsed, (str, int)): ids.add(parsed)
            return {str(v) for v in ids if v is not None and str(v).strip()}
        def escaped(name):
            name = str(name)
            if name and name[0].isdigit(): name = 'id_' + name
            return name.translate(str.maketrans({c:'_' for c in ' ()[]{}/\\:;'}))
        def set_name(el, name):
            if name is None: return
            node = el.find(tag('Name'))
            if node is None: node = ET.SubElement(el, tag('Name'))
            node.text = str(name)
        def transfer(elements, objects, adjacent=None):
            objects = list(objects)
            expected = {str(o.handle()) for o in objects if refs(o) or value(o, 'tpy_name')}
            if not expected:
                return
            index = defaultdict(dict)
            names = defaultdict(dict)
            for obj in objects:
                getter = getattr(obj, 'gbXMLId', None)
                sdk_id = EnergyModel._OptionalGet(getter()) if callable(getter) else None
                key = escaped(sdk_id or obj.nameString())
                handle = str(obj.handle())
                index[key][handle] = obj
                names[obj.nameString()][handle] = obj
                getter = getattr(obj, 'displayName', None)
                display = EnergyModel._OptionalGet(getter()) if callable(getter) else None
                if display: names[str(display)][handle] = obj
            seen = set()
            for el in elements:
                matches = index.get(el.get('id'), {})
                if not matches:
                    matches = names.get(el.findtext(tag('Name')), {})
                if len(matches) > 1:
                    if expected.intersection(matches):
                        raise ValueError('Ambiguous gbXML SDK object: ' + str(el.get('id')))
                    continue
                if not matches: continue
                obj = next(iter(matches.values()))
                sides = [obj]
                if adjacent:
                    getter = getattr(obj, adjacent, None)
                    other = EnergyModel._OptionalGet(getter()) if callable(getter) else None
                    if other is not None: sides.append(other)
                ids = set()
                for side in sides:
                    seen.add(str(side.handle())); ids.update(refs(side))
                if ids:
                    for child in list(el.findall(tag('CADObjectId'))): el.remove(child)
                    primary = value(obj, 'tpy_id') or value(obj, 'tpy_parent_id')
                    ordered = ([str(primary)] if primary else []) + sorted(ids - ({str(primary)} if primary else set()))
                    for uid in ordered:
                        ET.SubElement(el, tag('CADObjectId')).text = uid
                set_name(el, value(obj, 'tpy_name'))
            missing = expected - seen
            if missing:
                labels = [o.nameString() for o in objects if str(o.handle()) in missing]
                raise ValueError('gbXML lost SDK source identities: ' + ', '.join(labels[:8]))
        transfer(root.findall('.//' + tag('Space')), model.getSpaces())
        surfaces = root.findall('.//' + tag('Surface'))
        transfer([s for s in surfaces if s.get('surfaceType') != 'Shade'], model.getSurfaces(), 'adjacentSurface')
        transfer([s for s in surfaces if s.get('surfaceType') == 'Shade'], model.getShadingSurfaces())
        transfer(root.findall('.//' + tag('Opening')), model.getSubSurfaces(), 'adjacentSubSurface')
        # The gbXML 7.03 Building element does not allow CADObjectId. Put its
        # exact source references in a schema-permitted Description instead of
        # overloading the IFC GlobalId attribute or changing the SDK ID graph.
        buildings = root.findall('.//' + tag('Building'))
        building = model.getBuilding()
        ids = refs(building)
        if ids and len(buildings) != 1:
            raise ValueError('Cannot resolve OpenStudio building identity in gbXML.')
        if len(buildings) == 1:
            el = buildings[0]
            set_name(el, value(building, 'tpy_name'))
            if ids:
                desc = el.find(tag('Description'))
                if desc is None: desc = ET.SubElement(el, tag('Description'))
                text = 'TopologicPy source IDs: ' + json.dumps(sorted(ids), ensure_ascii=False)
                desc.text = '\n'.join(v for v in (desc.text, text) if v)
        return ET.tostring(root, encoding='unicode')

    @staticmethod
    def _CleanGBXMLForModel(model, xml):
        """Remove sub-millimetre seam vertices from every exported PolyLoop.

        The native OpenStudio model can be conforming while still containing
        collinear IFC seam vertices. Some gbXML viewers triangulate those
        unnecessary vertices across hosted openings. Cleaning the serialized
        loops preserves the geometry and aperture elements while preventing
        that viewer-side triangulation.
        """
        # Ensure an SDK translator does not silently turn an air construction
        # into an opaque floor/wall in the direct OpenStudio gbXML path.
        from xml.etree import ElementTree as ET
        from collections import Counter
        # A translator may accept a lightweight model without the SDK's
        # inspection methods (for example, an external translator adapter).
        # Preserve geometric cleanup in that case. Native OpenStudio models
        # still receive the full air-boundary and identity checks below.
        if not all(callable(getattr(model, name, None)) for name in
                   ('getSurfaces', 'getSpaces', 'getShadingSurfaces',
                    'getSubSurfaces', 'getBuilding')):
            return EnergyModel._CleanGBXMLPolyLoops(xml, tolerance=0.001)
        air = [s for s in model.getSurfaces() if hasattr(s, 'isAirWall') and s.isAirWall()]
        if air:
            root = ET.fromstring(xml)
            ns = {'g': 'http://www.gbxml.org/schema'}
            def key(points): return tuple(sorted(tuple(round(float(v), 5) for v in p) for p in points))
            source = Counter(key([(v.x(),v.y(),v.z()) for v in s.vertices()]) for s in air)
            found = Counter()
            for surface in root.findall('.//g:Campus/g:Surface', ns):
                points = [[float(c.text) for c in p.findall('g:Coordinate',ns)] for p in surface.findall('g:PlanarGeometry/g:PolyLoop/g:CartesianPoint',ns)]
                k = key(points)
                if k in source:
                    if len(surface.findall('g:AdjacentSpaceId',ns)) != 2:
                        raise ValueError('gbXML air boundary lost its two adjacent spaces.')
                    surface.set('surfaceType','Air'); found[k] += 1
            if set(found) != set(source) or any(n != 1 for n in found.values()):
                raise ValueError('OpenStudio gbXML translator did not preserve all air-boundary polygons.')
            xml = ET.tostring(root, encoding='unicode')
        return EnergyModel._CleanGBXMLPolyLoops(EnergyModel._GBXMLIdentityForModel(model, xml), tolerance=0.001)

    @staticmethod
    def _GEMFrame(points):
        """GEM panel frame: BHoM/IES_Toolkit CoordinateSystem convention.

        Convention adapted from BHoM contributors, copyright 2015-2026,
        LGPL-3.0-or-later, commit 3224b736d3a9fbab1b8cde6de2ef19949025f52f.
        https://github.com/BHoM/IES_Toolkit/blob/develop/IES_Adapter/Query/CoordinateSystem.cs
        """
        import numpy as np
        p=np.asarray(points,dtype=float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all():
            raise ValueError('GEM requires finite polygon vertices.')
        centre=p.mean(axis=0)
        n=np.cross(p-centre,np.roll(p,-1,axis=0)-centre).sum(axis=0)
        length=float(np.linalg.norm(n))
        if length<1e-13:raise ValueError('Degenerate GEM panel.')
        n/=length
        if abs(n[2])>1-1e-12:
            u=np.array([-1.,0.,0.]);v=np.cross(n,u)
        else:
            v=np.array([0.,0.,1.])-n[2]*n;v/=np.linalg.norm(v);u=np.cross(v,n)
        coordinates=np.column_stack(((p-centre)@u,(p-centre)@v))
        origin=centre+coordinates[:,0].min()*u+coordinates[:,1].min()*v
        return origin,u,v,n

    @staticmethod
    def _GEMRooms(model,roomNameKey='TPY_name',roomIdKey='bim2bem_space_id',apertureTypeKey='kind',shadingSurfaces=None,idKey='tpy_id',nameKey='TPY_name'):
        """Extract native cells directly, or spaces from an existing OpenStudio model."""
        import hashlib
        import numpy as np
        from topologicpy.Topology import Topology
        from topologicpy.Cell import Cell
        from topologicpy.Face import Face
        from topologicpy.Wire import Wire
        from topologicpy.Vertex import Vertex
        from topologicpy.Dictionary import Dictionary
        def dictionary(t):
            d=Topology.Dictionary(t,silent=True)
            return d if isinstance(d,dict) else Dictionary.PythonDictionary(d,silent=True) or {}
        if roomNameKey in ('TPY_name','TOPOLOGIC_name'): roomNameKey = nameKey
        from topologicpy.SpaceClassification import get_key
        def ring(w):return [Vertex.Coordinates(v,mantissa=12) for v in Wire.Vertices(w)]
        def identity(d,points):
            return str((d.get(roomIdKey) if roomIdKey != 'bim2bem_space_id' else None) or d.get(idKey) or d.get(roomIdKey) or d.get('source_space_id') or 'space-'+hashlib.sha256(repr(sorted(tuple(p) for p in points)).encode()).hexdigest()[:16])
        rooms=[]
        if Topology.IsInstance(model,'Cell') or Topology.IsInstance(model,'CellComplex') or Topology.IsInstance(model,'Cluster'):
            if not type(Core.Backend()).__module__.startswith('topologicpy.pythonocc_backend'):
                raise ValueError('Direct GEM export requires PythonOCC.')
            if shadingSurfaces is None:
                shadingSurfaces=[]
                for f in Topology.Faces(model):
                    fd=dictionary(f)
                    if fd.get('surface_role')=='exterior_shading':
                        shadingSurfaces.append(dict(id=str(fd.get('shading_id') or 'shade-'+hashlib.sha256(repr(sorted(tuple(p) for p in ring(Face.ExternalBoundary(f)))).encode()).hexdigest()[:16]),vertices=ring(Face.ExternalBoundary(f)),holes=[ring(w) for w in Face.InternalBoundaries(f) or []],dictionary=fd))
            cells=[model] if Topology.IsInstance(model,'Cell') else Topology.Cells(model)
            for cell in cells:
                d=dictionary(cell);faces=Topology.Faces(cell)
                normals=EnergyModel._ExportFaceNormals(faces);panels=[]
                rid=identity(d,[Vertex.Coordinates(v,mantissa=12) for v in Topology.Vertices(cell)])
                for i,(face,normal) in enumerate(zip(faces,normals)):
                    attributes=dictionary(face);points=ring(Face.ExternalBoundary(face))
                    if np.dot(EnergyModel._GEMFrame(points)[3],normal)<0:points.reverse()
                    openings=[]
                    seen_openings=set()
                    for j,aperture in enumerate(Topology.Apertures(face) or []):
                        ad=dictionary(aperture)
                        if Face.InternalBoundaries(aperture):raise ValueError('GEM opening polygons must not contain holes.')
                        kind=str(ad.get(apertureTypeKey,'window')).lower()
                        if kind not in {'window','aperture','door','hole','airboundary','air','void','opening'}:
                            raise ValueError('Unsupported GEM opening kind: '+kind)
                        opening_vertices=ring(Face.ExternalBoundary(aperture))
                        # A shared Topologic aperture can be returned once for
                        # every coincident face instance of a sewn cell.  GEM
                        # treats those copies as overlapping openings on one
                        # parent face, so retain one canonical polygon only.
                        opening_key=tuple(sorted(tuple(round(float(c),9) for c in point)
                                                 for point in opening_vertices))
                        if opening_key in seen_openings:
                            continue
                        seen_openings.add(opening_key)
                        openings.append(dict(id=str(ad.get('opening_id') or f'{rid}:face{i}:opening{j}'),
                            type=1 if kind=='door' else 2 if kind in {'hole','airboundary','air','void','opening'} else 0,
                            vertices=opening_vertices,dictionary=ad))
                    panels.append(dict(id=str(attributes.get('bim2bem_boundary_id') or f'{rid}:face{i}'),
                        vertices=points,holes=[ring(w) for w in Face.InternalBoundaries(face) or []],
                        area=abs(Face.Area(face,mantissa=12)),openings=openings,dictionary=attributes))
                rooms.append(dict(id=rid,name=str(get_key(d,roomNameKey) or rid),dictionary=d,
                    volume=Cell.Volume(cell,mantissa=12),faces=panels))
        elif hasattr(model,'getSpaces'):
            def coordinates(vertices,transform):
                return [[p.x(),p.y(),p.z()] for p in (transform*v for v in vertices)]
            def properties(item):
                prop=item.additionalProperties();value=prop.getFeatureAsString('topologicpy_dictionary')
                import json
                legacy = json.loads(value.get()) if value.is_initialized() else {}
                result = {}
                for key in ('tpy_id','tpy_name','tpy_parent_id','tpy_ids','kind','physical_or_virtual','glazing_geometry','surface_role',
                            'bim2bem_space_id','bim2bem_boundary_id','opening_id','host_boundary_id','shading_id','building_id','source_shading_id','tpy_building_id','tpy_cellcomplex_id'):

                    v=prop.getFeatureAsString(key)
                    if key == 'glazing_geometry' and hasattr(prop, 'getFeatureAsBoolean'):
                        flag = EnergyModel._OptionalGet(prop.getFeatureAsBoolean(key))
                        if flag is not None:
                            result[key] = bool(flag)
                            continue
                    if v.is_initialized():
                        result[key] = v.get()
                        if key == 'tpy_ids':
                            try: result[key] = json.loads(result[key])
                            except (ValueError, TypeError): result[key] = [result[key]]
                    elif key in legacy: result[key]=legacy[key]
                if idKey in legacy and 'tpy_id' not in result: result['tpy_id']=legacy[idKey]
                if nameKey in legacy and 'tpy_name' not in result: result['tpy_name']=legacy[nameKey]
                if idKey != 'tpy_id' and 'tpy_id' in result: result[idKey]=result['tpy_id']
                if nameKey != 'tpy_name' and 'tpy_name' in result: result[nameKey]=result['tpy_name']
                return result
            if shadingSurfaces is None:
                shadingSurfaces=[]
                for shade in model.getShadingSurfaces():
                    group=shade.shadingSurfaceGroup()
                    transform=group.get().transformation() if group.is_initialized() else None
                    pts=shade.vertices() if transform is None else [transform*p for p in shade.vertices()]
                    shadingSurfaces.append(dict(id=shade.nameString(),vertices=[[p.x(),p.y(),p.z()] for p in pts],holes=[],dictionary={'surface_role':'exterior_shading', **properties(shade)}))
            for space in model.getSpaces():
                d=properties(space);sid=space.additionalProperties().getFeatureAsString(roomIdKey)
                rid=str((sid.get() if sid.is_initialized() and roomIdKey != 'bim2bem_space_id' else None) or d.get(idKey) or (sid.get() if sid.is_initialized() else str(space.handle())))
                transform=space.transformation();panels=[]
                for surface in space.surfaces():
                    sd=properties(surface);bid=surface.additionalProperties().getFeatureAsString('bim2bem_boundary_id')
                    openings=[]
                    for opening in surface.subSurfaces():
                        ad=properties(opening);aid=opening.additionalProperties().getFeatureAsString('bim2bem_opening_id')
                        openings.append(dict(id=aid.get() if aid.is_initialized() else str(opening.handle()),
                            type=1 if 'Door' in opening.subSurfaceType() else 0,
                            vertices=coordinates(opening.vertices(),transform),dictionary=ad))
                    panels.append(dict(id=bid.get() if bid.is_initialized() else str(surface.handle()),
                        vertices=coordinates(surface.vertices(),transform),holes=[],openings=openings,dictionary=sd))
                rooms.append(dict(id=rid,name=str(d.get(nameKey) or space.nameString()),dictionary=d,volume=float(space.volume()),faces=panels))
        else:raise TypeError('GEM export expects a Cell, CellComplex, Cluster of cells, or OpenStudio model.')
        if not rooms:raise ValueError('GEM export contains no rooms.')
        if len({r['id'] for r in rooms})!=len(rooms):raise ValueError('GEM export has duplicate room identifiers.')
        if shadingSurfaces is not None:
            inputs = shadingSurfaces if isinstance(shadingSurfaces, (list, tuple)) else [shadingSurfaces]
            normalized = []
            for item in inputs:
                if isinstance(item, dict):
                    normalized.append(item)
                    continue
                if Topology.IsInstance(item, 'Face'):
                    faces = [item]
                elif Topology.IsInstance(item, 'Topology'):
                    faces = Topology.Faces(item) or []
                else:
                    raise TypeError('GEM shading inputs must be faces, topologies or dictionaries.')
                if not faces:
                    raise ValueError('GEM shading topology contains no faces.')
                for f in faces:
                    fd = dictionary(f)
                    normalized.append(dict(id=fd.get('shading_id'), vertices=ring(Face.ExternalBoundary(f)),
                        holes=[ring(w) for w in Face.InternalBoundaries(f) or []], dictionary=fd))
            for shade in normalized:
                attributes = shade.get('dictionary', {})
                if not isinstance(attributes, dict):
                    raise ValueError('GEM shading dictionary must be a dictionary.')
                points = shade.get('vertices')
                EnergyModel._GEMFrame(points)
                holes = shade.get('holes', [])
                if not isinstance(holes, (list, tuple)):
                    raise ValueError('GEM shading holes must be a sequence of polygons.')
                for hole in holes:
                    EnergyModel._GEMFrame(hole)
                sid = str(shade.get('id') or attributes.get('shading_id') or 'shade-'+hashlib.sha256(
                    repr(sorted(tuple(float(c) for c in p) for p in points)).encode()).hexdigest()[:16])
                # Keep only metadata consumed by the encoder, not full IFC dictionaries.
                data = EnergyModel._ExportMetadata(attributes, idKey, nameKey)
                if idKey and data.get('tpy_id'): data[idKey] = data['tpy_id']
                if nameKey and data.get('tpy_name'): data[nameKey] = data['tpy_name']
                data.update(surface_role='exterior_shading', is_external=True)
                rooms.append(dict(id=sid,name=str(data.get('tpy_name') or sid),dictionary=data,volume=0.,kind='shade',
                    faces=[dict(id=sid,vertices=points,holes=holes,openings=[],dictionary=data)]))
        if len({r['id'] for r in rooms})!=len(rooms):raise ValueError('Duplicate GEM room/shading identity.')
        for room in rooms:
            room['dictionary'] = EnergyModel._ExportMetadata(room['dictionary'], idKey, nameKey)
            for face in room['faces']:
                face['dictionary'] = EnergyModel._ExportMetadata(face['dictionary'], idKey, nameKey)
                for opening in face['openings']:
                    opening['dictionary'] = EnergyModel._ExportMetadata(opening['dictionary'], idKey, nameKey)
        return sorted(rooms,key=lambda r:(r.get('kind')=='shade',r['id']))

    @staticmethod
    def _GEMEncode(rooms,mantissa=12,tolerance=1e-4):
        """Serialize gross GEM parent polygons with child window, door and hole loops."""
        import math
        import unicodedata
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.geometry.polygon import orient
        from shapely.ops import unary_union
        if not isinstance(mantissa,int) or not 9<=mantissa<=15 or not math.isfinite(tolerance) or tolerance<=0:
            raise ValueError('Use mantissa 9-15 and a finite positive GEM tolerance in metres.')
        def number(x):return f'{float(x):.{mantissa}f}'
        lines=['COM GEM data file exported by TopologicPy','ANT'];mapping=[];prepared=[]
        for index,room in enumerate(rooms,1):
            is_shade=room.get('kind')=='shade'
            gid=('SH' if is_shade else 'TP')+f'{index:06d}'
            name=' '.join(unicodedata.normalize('NFKD',room['name']).encode('ascii','ignore').decode().split())[:180] or 'Space'
            label=gid+' '+name;panels=[];panel_map=[];precision_residual=0.
            for face in room['faces']:
                origin,u,v,n=EnergyModel._GEMFrame(face['vertices'])
                def project(points):
                    p=np.asarray(points,dtype=float)
                    if not np.isfinite(p).all() or np.max(np.abs((p-origin)@n))>tolerance:
                        raise ValueError('Non-planar or misplaced GEM geometry: '+face['id'])
                    return np.column_stack(((p-origin)@u,(p-origin)@v))
                def lift(points):
                    p=np.asarray(points,dtype=float)
                    return (origin+p[:,:1]*u+p[:,1:2]*v).tolist()
                host=Polygon(project(face['vertices']),[project(h) for h in face.get('holes',[])])
                if not host.is_valid or host.area<=1e-13:raise ValueError('Invalid GEM host polygon: '+face['id'])
                if 'area' in face and abs(host.area-face['area'])>max(1e-5,host.area*1e-7,tolerance*host.length):
                    raise ValueError('GEM requires polygonal planar faces; tessellate curves explicitly before export.')
                # GEM stores the gross parent surface once. Windows, doors and
                # holes are subordinate opening polygons, never cuts or panels.
                # In particular, preserve true internal Face boundaries as
                # type-2 (hole) child records instead of triangulating the host.
                gross=Polygon(project(face['vertices']))
                if not gross.is_valid or gross.area<=1e-13:
                    raise ValueError('Invalid GEM parent boundary: '+face['id'])
                if not host.is_valid or host.area<=1e-13:
                    raise ValueError('Invalid GEM parent with holes: '+face['id'])
                fd=face['dictionary']
                source_openings=[]
                for opening in face['openings']:
                    polygon=Polygon(project(opening['vertices']))
                    if not polygon.is_valid or polygon.area<=1e-13:
                        raise ValueError('Invalid GEM opening: '+opening['id'])
                    if not gross.buffer(tolerance).covers(polygon):
                        raise ValueError('GEM opening extends outside its parent face: '+opening['id'])
                    source_openings.append((opening,polygon))
                structural_holes=[]
                for hole_number,hole in enumerate(face.get('holes',[])):
                    polygon=Polygon(project(hole))
                    if not polygon.is_valid or polygon.area<=1e-13:
                        raise ValueError('Invalid GEM internal boundary: '+face['id'])
                    if not gross.buffer(tolerance).covers(polygon):
                        raise ValueError('GEM hole extends outside its parent face: '+face['id'])
                    # When the same opening is represented both as an aperture
                    # and an internal wire, the aperture carries its type.
                    matching=next((i for i,(_,existing) in enumerate(source_openings)
                                   if polygon.symmetric_difference(existing).area<=max(1e-8,polygon.area*1e-8)),None)
                    if matching is not None:
                        structural_holes.append(matching)
                        continue
                    structural_holes.append(len(source_openings))
                    source_openings.append((dict(id=f"{face['id']}:hole{hole_number}",
                        type=2,vertices=hole,dictionary={'tpy_parent_id':fd.get('tpy_id')}),polygon))
                if source_openings:
                    polygons=[polygon for _,polygon in source_openings]
                    overlap=sum(p.area for p in polygons)-unary_union(polygons).area
                    if overlap>max(1e-8,tolerance*sum(p.length for p in polygons)):
                        raise ValueError('GEM parent has overlapping openings: '+face['id'])
                subfaces=[dict(type=opening['type'],vertices=opening['vertices'])
                          for opening,_ in source_openings]
                submap=[dict(id=opening['id'],dictionary=opening['dictionary'],area_m2=polygon.area)
                        for opening,polygon in source_openings]
                boundary=face['vertices']
                if not subfaces and (str(fd.get('physical_or_virtual','')).upper()=='VIRTUAL'
                                     or is_shade and fd.get('glazing_geometry')):
                    subfaces.append(dict(type=2,vertices=boundary))
                    submap.append(dict(id=face['id']+':air',dictionary={'tpy_parent_id':fd.get('tpy_id')},area_m2=gross.area))
                # Only actual inner boundary wires affect the room shell. An
                # ordinary hosted aperture does not subtract room volume.
                # This index list is internal validation metadata, not GEM syntax.
                panels.append(dict(vertices=boundary,openings=subfaces,structural_holes=structural_holes))
                for opening_index, row in enumerate(submap, 1):
                    row['opening_index'] = opening_index
                panel_map.append(dict(id=face['id'],surface_index=len(panels),dictionary=fd,area_m2=gross.area,
                                      openings=submap))
            vertices=[];lookup={};indices=[]
            for face in panels:
                ids=[]
                for point in face['vertices']:
                    key=tuple(round(float(x),mantissa) for x in point)
                    if key not in lookup:lookup[key]=len(vertices)+1;vertices.append(key)
                    ids.append(lookup[key])
                indices.append(ids)
            lines+=['LAYER','64' if is_shade else '1','COLOUR','65280' if is_shade else '0','CATEGORY','1','TYPE','4' if is_shade else '1','SUBTYPE','0' if is_shade else '2001','COLOURRGB','65280' if is_shade else '16711690','IES '+label,f'{len(vertices)} {len(panels)}']
            lines+=[' '.join(number(x) for x in p) for p in vertices]
            for panel,ids in zip(panels,indices):
                lines+=[' '.join(map(str,[len(ids)]+ids)),str(len(panel['openings']))]
                rounded_boundary=np.asarray([vertices[i-1] for i in ids])
                origin,u,v,n=EnergyModel._GEMFrame(rounded_boundary)
                if is_shade:
                    original_boundary=np.asarray(panel['vertices'])
                    original_polygon=Polygon(np.column_stack(((original_boundary-origin)@u,(original_boundary-origin)@v)))
                    rounded_polygon=Polygon(np.column_stack(((rounded_boundary-origin)@u,(rounded_boundary-origin)@v)))
                    precision_residual += original_polygon.symmetric_difference(rounded_polygon).area
                for opening in panel['openings']:
                    p=np.asarray(opening['vertices'])-origin
                    xy=np.column_stack((p@u,p@v))
                    lines.append(f"{len(xy)} {opening['type']}")
                    lines+=[' '.join(number(x) for x in q) for q in xy]
            mapping.append(dict(kind='shade' if is_shade else 'room',record_index=index,id=room['id'],gem_id=gid,gem_name=label,name=room['name'],
                dictionary=room['dictionary'],volume_m3=room['volume'],faces=panel_map,precision_residual_area_m2=precision_residual))
            prepared.append(dict(kind='shade' if is_shade else 'room',name=label,faces=panels,volume=room['volume'],source_opening_sides=sum(len(f['openings']) for f in room['faces']),precision_residual_area_m2=precision_residual))
        return '\n'.join(lines)+'\n',mapping,prepared

    @staticmethod
    def _GEMRead(text):
        """Read the supported polygonal GEM subset, rejecting incomplete records."""
        import numpy as np
        records = [(n, line.strip()) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
        i = 0
        rooms = []
        tags = {'LAYER','COLOUR','CATEGORY','TYPE','SUBTYPE','COLOURRGB'}
        def fail(message):
            line = records[i-1][0] if i else 1
            return ValueError(f'Invalid GEM at line {line}: {message}')
        def take(context):
            nonlocal i
            if i >= len(records):
                raise fail('Truncated record; expected '+context)
            value = records[i][1]; i += 1
            return value
        def integers(context, count=None):
            value = take(context)
            try:
                result = list(map(int, value.split()))
            except ValueError as error:
                raise fail('Expected integer '+context) from error
            if not result or count is not None and len(result) != count:
                raise fail('Invalid '+context)
            return result
        def coordinates(count, dimension, context):
            if count > len(records)-i:
                raise fail(f'{context} declares {count} vertices, but only {len(records)-i} records remain')
            result = []
            for _ in range(count):
                value = take(context)
                try:
                    p = list(map(float, value.split()))
                except ValueError as error:
                    raise fail('Invalid '+context) from error
                if len(p) != dimension or not np.isfinite(p).all():
                    raise fail('Invalid or non-finite '+context)
                result.append(p)
            return np.asarray(result)
        while i < len(records):
            line = records[i][1]
            if line.startswith('COM ') or line in {'ANT','CAT'}:
                i += 1; continue
            if line == 'SITE':
                i += 1
                value = take('SITE value')
                if value in tags or value.startswith('IES ') or value in {'ANT','CAT','SITE'}:
                    raise fail('Missing SITE value')
                continue
            metadata = {}
            while i < len(records) and records[i][1] in tags:
                tag = take('metadata tag')
                if tag in metadata:
                    raise fail('Duplicate metadata tag '+tag)
                metadata[tag] = str(integers(tag+' value', 1)[0])
            if metadata.get('TYPE','1') not in {'1','4'}:
                raise fail('Unsupported GEM TYPE '+metadata['TYPE'])
            shade = metadata.get('TYPE') == '4'
            line = take('IES room or shading header')
            if not line.startswith('IES ') or not line[4:].strip():
                raise fail('Expected IES header')
            name = line[4:]
            nv,nf = integers('vertex and panel counts',2)
            if nv < 3 or nf < 1 or (not shade and (nv < 4 or nf < 4)):
                raise fail('Invalid vertex/panel counts')
            points = coordinates(nv,3,'vertex table')
            if nf > (len(records)-i)//2:
                raise fail('Truncated panel table')
            faces = []
            for _ in range(nf):
                indices = integers('panel indices')
                if indices[0]<3 or indices[0]!=len(indices)-1 or any(j<1 or j>nv for j in indices[1:]) or len(set(indices[1:]))!=indices[0]:
                    raise fail('Invalid panel indices')
                boundary = points[np.array(indices[1:])-1]
                try:
                    origin,u,v,n = EnergyModel._GEMFrame(boundary)
                except ValueError as error:
                    raise fail(str(error)) from error
                count = integers('opening count',1)[0]
                if count<0 or count>(len(records)-i)//4:
                    raise fail('Invalid or truncated opening count')
                openings=[]
                for _ in range(count):
                    vertices,kind=integers('opening vertex count and type',2)
                    if vertices<3 or kind not in {0,1,2}:
                        raise fail('Invalid opening type or vertex count')
                    xy=coordinates(vertices,2,'opening coordinates')
                    openings.append(dict(type=kind,vertices=(origin+xy[:,:1]*u+xy[:,1:2]*v).tolist()))
                faces.append(dict(vertices=boundary.tolist(),openings=openings))
            rooms.append(dict(kind='shade' if shade else 'room',name=name,faces=faces))
        if not any(r['kind']=='room' for r in rooms):
            raise ValueError('No GEM rooms were found.')
        return rooms

    @staticmethod
    def _GEMCheck(actual,expected=None,tolerance=1e-4):
        """Validate saved loops, closure, volumes, host coverage and opening geometry."""
        import numpy as np
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('GEM tolerance must be finite and positive.')
        if expected is not None and len(actual)!=len(expected):raise ValueError('GEM room count changed.')
        maximum_volume_error=0.;maximum_opening_area_error=0.;maximum_opening_overlap=0.;open_count=0;face_count=0;volumes=[]
        shade_count=0
        for ri,room in enumerate(actual):
            if room.get('kind')=='shade':
                if expected is not None:
                    source=expected[ri]
                    if source.get('kind')!='shade' or source['name']!=room['name'] or len(source['faces'])!=len(room['faces']):raise ValueError('GEM changed shading identity or type.')
                for fi,face in enumerate(room['faces']):
                    p=np.asarray(face['vertices']);o,u,v,n=EnergyModel._GEMFrame(p)
                    gross=Polygon(np.column_stack(((p-o)@u,(p-o)@v)))
                    if np.max(np.abs((p-o)@n))>tolerance or not gross.is_valid or gross.area<=1e-13:
                        raise ValueError('Invalid GEM shading polygon.')
                    shade_openings=[]
                    for opening in face['openings']:
                        a=np.asarray(opening['vertices'])
                        sub=Polygon(np.column_stack(((a-o)@u,(a-o)@v)))
                        if opening['type']!=2 or not sub.is_valid or sub.area<=1e-13 or np.max(np.abs((a-o)@n))>tolerance or not gross.buffer(tolerance).covers(sub):
                            raise ValueError('Invalid GEM transparent shading opening.')
                        shade_openings.append(sub)
                    overlap=sum(sub.area for sub in shade_openings)-unary_union(shade_openings).area
                    maximum_opening_overlap=max(maximum_opening_overlap,overlap)
                    if overlap>max(1e-8,tolerance*sum(sub.length for sub in shade_openings)):
                        raise ValueError('GEM shading openings overlap.')
                    if expected is not None:
                        originals=source['faces'][fi]['openings']
                        if len(originals)!=len(face['openings']):raise ValueError('GEM changed transparent shading.')
                        for original,opening in zip(originals,face['openings']):
                            if original['type']!=opening['type'] or np.shape(original['vertices'])!=np.shape(opening['vertices']) or np.max(np.abs(np.asarray(original['vertices'])-opening['vertices']))>tolerance:raise ValueError('GEM changed transparent shading geometry.')
                    if expected is not None and (np.shape(source['faces'][fi]['vertices'])!=p.shape or np.max(np.abs(np.asarray(source['faces'][fi]['vertices'])-p))>tolerance):raise ValueError('GEM changed shading geometry.')
                    shade_count+=1
                continue
            if expected is not None and expected[ri].get('kind')=='shade':raise ValueError('GEM shading was converted to a room.')
            if expected is not None and (room['name']!=expected[ri]['name'] or len(room['faces'])!=len(expected[ri]['faces'])):
                raise ValueError('GEM room identity or face count changed.')
            # Gross panel loops alone cannot describe a room with a true
            # inner boundary (e.g. a floor surrounding an adjacent shaft).
            # GEM represents such loops as child openings; recover the net
            # shell without cutting the parent or subtracting ordinary windows.
            gross_rings = [np.asarray(f['vertices'], dtype=float) for f in room['faces']]
            candidates = {}
            known = set()
            infer = expected is None or any('structural_holes' not in f for f in expected[ri]['faces'])
            for fi, (face, ring) in enumerate(zip(room['faces'], gross_rings)):
                o,u,v,n = EnergyModel._GEMFrame(ring)
                parent = Polygon(np.column_stack(((ring-o)@u,(ring-o)@v)))
                indices = (range(len(face['openings'])) if infer else
                           expected[ri]['faces'][fi]['structural_holes'])
                for oi in indices:
                    if not 0 <= oi < len(face['openings']):
                        raise ValueError(f'GEM room {room["name"]}: lost a structural hole on panel {fi+1}.')
                    hole = np.asarray(face['openings'][oi]['vertices'], dtype=float)
                    poly = Polygon(np.column_stack(((hole-o)@u,(hole-o)@v)))
                    if (not poly.is_valid or poly.area <= 1e-13 or
                        np.max(np.abs((hole-o)@n)) > tolerance or
                        not parent.buffer(tolerance).covers(poly)):
                        raise ValueError(f'GEM room {room["name"]}: invalid opening on panel {fi+1}.')
                    # A full-face virtual aperture is not an inner boundary.
                    if infer and (parent.symmetric_difference(poly).area <= 1e-12 or
                                  parent.boundary.intersection(poly.boundary).length > tolerance):
                        continue
                    if np.dot(EnergyModel._GEMFrame(hole)[3], n) > 0:
                        hole = hole[::-1]
                    candidates[(fi,oi)] = hole
                    if not infer:
                        known.add((fi,oi))
            def shell_check(edge_tolerance, use_candidates=True):
                from scipy.spatial import cKDTree
                # Source-free validation first checks the gross shell. Only
                # fully matched, oppositely directed child loops can supply
                # missing incidences; a hosted opening alone proves nothing.
                active_candidates=candidates if use_candidates else {}
                vertices=np.unique(np.round(np.vstack(gross_rings+list(active_candidates.values())),12),axis=0)
                tree=cKDTree(vertices)
                representatives={}
                for vi,point in enumerate(vertices):
                    if vi not in representatives:
                        for j in tree.query_ball_point(point,edge_tolerance):
                            representatives.setdefault(j,vi)
                def key(point):
                    _, index=tree.query(point)
                    return representatives[int(index)]
                def incidences(ring):
                    result=[]
                    for a,b in zip(ring,np.roll(ring,-1,axis=0)):
                        d=b-a; length2=float(d@d)
                        if length2<1e-24 or key(a)==key(b):
                            return None
                        t=(vertices-a)@d/length2
                        mask=(t>1e-10)&(t<1-1e-10)&(np.linalg.norm(vertices-a-t[:,None]*d,axis=1)<=edge_tolerance)
                        chain=np.vstack((a,vertices[mask][np.argsort(t[mask])],b))
                        for x,y in zip(chain,chain[1:]):
                            x,y=key(x),key(y)
                            if x!=y:
                                result.append((tuple(sorted((x,y))),1 if x<y else -1))
                    return result
                edges={}
                def add(items):
                    for edge,sign in items:
                        edges.setdefault(edge,[]).append(sign)
                for fi,ring in enumerate(gross_rings):
                    items=incidences(ring)
                    if items is None:
                        return None,f'collapsed edge on panel {fi+1}'
                    add(items)
                selected=set()
                for ident,ring in active_candidates.items():
                    items=incidences(ring)
                    if not items:
                        if ident in known:
                            return None,f'collapsed structural hole on panel {ident[0]+1}'
                        continue
                    if ident in known or (infer and len({edge for edge,_ in items})==len(items) and
                         all(edges.get(edge)==[-sign] for edge,sign in items)):
                        add(items)
                        selected.add(ident)
                bad=[(edge,values) for edge,values in edges.items() if len(values)!=2 or sum(values)!=0]
                if not edges or bad:
                    examples=[(vertices[a].tolist(),vertices[b].tolist(),values) for (a,b),values in bad[:3]]
                    return None,f'{len(bad)} unmatched or misoriented edge segments; examples: {examples}'
                return selected,''
            selected,reason=None,''
            # Avoid letting ordinary apertures influence a valid gross shell
            # during source-free validation. Try them only if needed.
            for edge_tolerance in dict.fromkeys((min(tolerance,1e-8),tolerance)):
                if infer:
                    selected,reason=shell_check(edge_tolerance,use_candidates=False)
                    if selected is not None:
                        break
                selected,reason=shell_check(edge_tolerance)
                if selected is not None:
                    break
            if selected is None:
                raise ValueError(f'Saved GEM room shell is not closed and consistently oriented: {room["name"]}; {reason}.')
            vertices=np.unique(np.round(np.vstack(gross_rings+[candidates[k] for k in sorted(selected)]),12),axis=0)
            centre=vertices.mean(axis=0);volume=0.;surface_area=0.
            for fi,face in enumerate(room['faces']):
                p=np.asarray(face['vertices']);o,u,v,n=EnergyModel._GEMFrame(p)
                if np.max(np.abs((p-o)@n))>tolerance:raise ValueError('Saved GEM panel is non-planar.')
                polygon=Polygon(np.column_stack(((p-o)@u,(p-o)@v)))
                if not polygon.is_valid or polygon.area<1e-13:raise ValueError('Saved GEM panel is invalid.')
                surface_area += polygon.area
                q=p-centre
                volume+=sum(float(q[0]@np.cross(q[j],q[j+1])) for j in range(1,len(q)-1))/6
                # Inner rings have the opposite orientation and therefore
                # subtract their signed contribution from the gross panel.
                for oi in range(len(face['openings'])):
                    if (fi,oi) not in selected:
                        continue
                    hole=candidates[(fi,oi)]
                    surface_area-=Polygon(np.column_stack(((hole-o)@u,(hole-o)@v))).area
                    h=hole-centre
                    volume+=sum(float(h[0]@np.cross(h[j],h[j+1])) for j in range(1,len(h)-1))/6
                subpolygons=[]
                for opening in face['openings']:
                    a=np.asarray(opening['vertices']);sub=Polygon(np.column_stack(((a-o)@u,(a-o)@v)))
                    if not sub.is_valid or sub.area<1e-13 or np.max(np.abs((a-o)@n))>tolerance or not polygon.buffer(tolerance).covers(sub):
                        raise ValueError('Saved GEM opening is invalid or outside its host.')
                    subpolygons.append(sub)
                overlap=sum(s.area for s in subpolygons)-unary_union(subpolygons).area
                maximum_opening_overlap=max(maximum_opening_overlap,overlap)
                if overlap>max(1e-8,tolerance*sum(s.length for s in subpolygons)):raise ValueError('Saved GEM openings overlap beyond export tolerance.')
                face_count+=1;open_count+=len(face['openings'])
                if expected is not None:
                    source=expected[ri]['faces'][fi]
                    if len(source['vertices'])!=len(p) or np.max(np.abs(np.asarray(source['vertices'])-p))>tolerance:raise ValueError('GEM panel coordinates changed.')
                    if len(source['openings'])!=len(face['openings']):raise ValueError('GEM lost an opening.')
                    for source_opening,opening in zip(source['openings'],face['openings']):
                        if source_opening['type']!=opening['type'] or np.shape(source_opening['vertices'])!=np.shape(opening['vertices']) or np.max(np.abs(np.asarray(source_opening['vertices'])-opening['vertices']))>tolerance:
                            raise ValueError('GEM opening type or placement changed.')
                        original=np.asarray(source_opening['vertices'])-o
                        original=Polygon(np.column_stack((original@u,original@v)))
                        delivered=np.asarray(opening['vertices'])-o
                        delivered=Polygon(np.column_stack((delivered@u,delivered@v)))
                        error=original.symmetric_difference(delivered).area
                        maximum_opening_area_error=max(maximum_opening_area_error,error)
                        if error>max(1e-8,original.area*1e-8,tolerance*original.length):raise ValueError('GEM changed an opening area.')
            if volume<=1e-10:raise ValueError('Saved GEM room has non-positive volume.')
            if expected is not None:
                if room['name']!=expected[ri]['name'] or len(room['faces'])!=len(expected[ri]['faces']):raise ValueError('GEM room identity or face count changed.')
                error=abs(volume-expected[ri]['volume'])
                maximum_volume_error=max(maximum_volume_error,error)
                if error>max(1e-5,abs(expected[ri]['volume'])*1e-8,tolerance*surface_area):raise ValueError('GEM changed the source room volume.')
            volumes.append(volume)
        return dict(passed=True,validator='TopologicPy direct GEM loop validation',spaces=sum(r.get('kind')!='shade' for r in actual),shading_surfaces=shade_count,
            surfaces=face_count,openings=open_count,volume_m3=sum(volumes),maximum_volume_error_m3=maximum_volume_error,
            maximum_opening_area_error_m2=maximum_opening_area_error,source_opening_sides=sum(r['source_opening_sides'] for r in expected) if expected else None,
            shading_precision_residual_area_m2=sum(r.get('precision_residual_area_m2',0.) for r in expected) if expected else None,
            tolerance_m=tolerance,maximum_opening_overlap_area_m2=maximum_opening_overlap,source_compared=expected is not None,ies_import_verified=False,scope='Serialized geometry, shell closure, volumes, hosted openings and source coverage; no IES simulation certification.')

    @staticmethod
    def GEMString(model,roomNameKey='TPY_name',roomIdKey='bim2bem_space_id',apertureTypeKey='kind',mantissa=12,tolerance=1e-4,shadingSurfaces=None,idKey='tpy_id',nameKey='TPY_name'):
        """Return IES GEM geometry from native cells or an OpenStudio model.

        Coordinates must be in metres. Requires polygonal planar faces and closed
        rooms. Native export uses PythonOCC, NumPy and Shapely, without Honeybee
        or OpenStudio translation. Raises on unsupported or invalid geometry.
        Tagged free exterior-shading faces, or shadingSurfaces, become TYPE 4
        geometry. No constructions, schedules, HVAC or simulation settings are transferred.
        """
        rooms=EnergyModel._GEMRooms(model,roomNameKey,roomIdKey,apertureTypeKey,shadingSurfaces,idKey,nameKey)
        text,_,expected=EnergyModel._GEMEncode(rooms,mantissa,tolerance)
        EnergyModel._GEMCheck(EnergyModel._GEMRead(text),expected,tolerance)
        return text

    @staticmethod
    def ValidateGEM(data,model=None,roomNameKey='TPY_name',roomIdKey='bim2bem_space_id',apertureTypeKey='kind',mantissa=12,tolerance=1e-4,shadingSurfaces=None,idKey='tpy_id',nameKey='TPY_name'):
        """Validate a GEM path or string; optionally compare with its source model."""
        from pathlib import Path
        text=Path(data).read_text(encoding='utf-8') if isinstance(data,Path) or isinstance(data,str) and '\n' not in data and '\r' not in data and not data.startswith(('COM ', 'IES ', 'ANT', 'CAT', 'SITE', 'LAYER', 'TYPE')) else data
        actual=EnergyModel._GEMRead(text)
        expected=None
        if model is not None:
            rooms=EnergyModel._GEMRooms(model,roomNameKey,roomIdKey,apertureTypeKey,shadingSurfaces,idKey,nameKey)
            original,mapping,expected=EnergyModel._GEMEncode(rooms,mantissa,tolerance)
        return EnergyModel._GEMCheck(actual,expected,tolerance)

    @staticmethod
    def ExportToGEM(model,path,overwrite=False,roomNameKey='TPY_name',roomIdKey='bim2bem_space_id',apertureTypeKey='kind',mantissa=12,tolerance=1e-4,writeMapping=True,silent=False,raiseErrors=False,shadingSurfaces=None,idKey='tpy_id',nameKey='TPY_name'):
        """Write validated IES geometry and an optional .gem.json provenance map.

        Accepts native cells/CellComplexes or an OpenStudio model. Returns True
        on success and None on failure, matching other file exporters. Existing
        files are protected unless overwrite=True. Set raiseErrors=True for
        detailed failures. The source model and dictionaries are not modified.
        GEM is geometry-only and requires acceptance testing in IES VE.
        """
        import json
        import tempfile
        from pathlib import Path
        pending=[];committed=[];backups={}
        try:
            target=Path(path)
            if not str(path):raise ValueError('Provide a GEM output path.')
            if target.suffix.lower()!='.gem':target=Path(str(target)+'.gem')
            sidecar=Path(str(target)+'.json');targets=[target]+([sidecar] if writeMapping else [])
            if not overwrite and any(p.exists() or p.is_symlink() for p in targets):raise FileExistsError('GEM or mapping file already exists; use overwrite=True.')
            rooms=EnergyModel._GEMRooms(model,roomNameKey,roomIdKey,apertureTypeKey,shadingSurfaces,idKey,nameKey)
            text,mapping,expected=EnergyModel._GEMEncode(rooms,mantissa,tolerance)
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=target.parent,suffix='.gem',delete=False) as stream:
                pending.append(Path(stream.name));stream.write(text)
            reopened=EnergyModel._GEMRead(pending[0].read_text(encoding='utf-8'))
            validation=EnergyModel._GEMCheck(reopened,expected,tolerance)
            validation.update(reopened=True,source_geometry_preserved=True)
            if writeMapping:
                if hasattr(model, 'getBuilding'):
                    prop = model.getBuilding().additionalProperties()
                    building_meta = {}
                    for key in ('tpy_id', 'tpy_name', 'tpy_ids'):
                        v = EnergyModel._OptionalGet(prop.getFeatureAsString(key))
                        if v is not None:
                            if key == 'tpy_ids':
                                try: v = json.loads(v)
                                except (ValueError, TypeError): v = [v]
                            building_meta[key] = v
                else:
                    building_meta = EnergyModel._ExportMetadata(EnergyModel._ExportDictionary(model),idKey,nameKey)
                building_id = building_meta.get('tpy_id')
                def refs(record):
                    d=record.get('dictionary') or {}
                    return {k:v for k,v in d.items() if k in ('tpy_id','tpy_parent_id','tpy_ids','tpy_name','tpy_building_id','tpy_cellcomplex_id')}
                def compact(record, parent=None):
                    row={k:v for k,v in record.items() if k not in ('dictionary','faces','openings')}
                    row.update(refs(record))
                    if parent is not None and parent.get('tpy_id'):
                        row.setdefault('tpy_parent_id',parent['tpy_id'])
                    for key in ('faces','openings'):
                        if key in record: row[key]=[compact(child,row) for child in record[key]]
                    return row
                data=dict(format='TopologicPy GEM mapping',version=3,position_index_base=1,geometry_only=True,
                    tpy_id=building_id, tpy_name=building_meta.get('tpy_name'), tpy_ids=building_meta.get('tpy_ids', []), units='metres',validation=validation,
                    rooms=[compact(r) for r in mapping if r['kind']=='room'],
                    shading_surfaces=[compact(r) for r in mapping if r['kind']=='shade'])
                with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=target.parent,suffix='.json',delete=False) as stream:
                    pending.append(Path(stream.name));json.dump(data,stream,ensure_ascii=False,indent=2)
            for p in targets:
                if p.is_symlink():
                    raise ValueError('GEM export does not overwrite symbolic links.')
                backups[p]=p.read_bytes() if p.exists() else None
            for source,destination in zip(pending,targets):
                if not overwrite and destination.exists():raise FileExistsError('GEM output appeared during export.')
                EnergyModel._CommitExport(source,destination,overwrite);committed.append(destination)
            return True
        except Exception as error:
            for destination in reversed(committed):
                try:
                    if backups[destination] is None:
                        destination.unlink(missing_ok=True)
                    else:
                        with tempfile.NamedTemporaryFile(dir=destination.parent,delete=False) as restore:
                            restore_path=Path(restore.name)
                            restore.write(backups[destination])
                        try:
                            os.replace(restore_path,destination)
                        finally:
                            restore_path.unlink(missing_ok=True)
                except OSError as rollback_error:
                    warnings.warn(f'GEM rollback failed for {destination}: {rollback_error}')
            if raiseErrors:raise
            if not silent:warnings.warn('EnergyModel.ExportToGEM - '+str(error))
            return None
        finally:
            for temporary in pending:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    warnings.warn(f'GEM temporary cleanup failed: {cleanup_error}')




        
        
