# Copyright (C) 2026 Wassim Jabi
"""Deterministic, template-independent BIM space classification.

No IFC geometry, OpenStudio, language model, or network dependencies. All names
are positive whole-token matches; ambiguous matches are retained for review.
Canonical keys use TPY_; the historic TOPOLOGIC_ prefix is read as an alias.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

# English plus German, French, Spanish and Italian. Specific compounds precede
# their generic terms by longest phrase; comparable conflicting matches are
# explicitly ambiguous. Site vocabulary can be supplied as aliasMap.
_ALIASES = {
    "Office": "office|büro|bureau|oficina|ufficio",
    "OpenOffice": "open office|open plan office|open plan|großraumbüro|grossraumburo|bureau paysager|bureau ouvert|oficina abierta|oficina diáfana|ufficio aperto|ufficio open space",
    "ClosedOffice": "closed office|private office|individual office|einzelbüro|büro einzel|bureau individuel|bureau privé|despacho|oficina privada|ufficio singolo|ufficio privato",
    "MeetingRoom": "meeting room|conference room|conference|meeting|boardroom|seminar room|besprechungsraum|konferenzraum|sitzungszimmer|salle de réunion|salle de conférence|sala de reuniones|sala de conferencias|sala riunioni|sala conferenze",
    "Bedroom": "bedroom|schlafzimmer|chambre à coucher|chambre|dormitorio|habitación dormitorio|dormitorio principal|camera da letto|camera matrimoniale",
    "LivingRoom": "living room|lounge|wohnzimmer|séjour|salon|sala de estar|salón|soggiorno|salotto",
    "Kitchen": "kitchen|küche|cuisine|cocina|cucina",
    "DiningRoom": "dining room|dining|esszimmer|speisezimmer|salle à manger|comedor|sala da pranzo",
    "Bathroom": "bathroom|bad|badezimmer|salle de bain|salle de bains|cuarto de baño|baño|bagno|sala da bagno|services sanitaires",
    "Corridor": "corridor|circulation|hallway|flur|gang|korridor|couloir|dégagement|pasillo|circulación|corridoio|disimpegno",
    "Stair": "stair|stairs|staircase|stairwell|treppe|treppenhaus|escalier|cage escalier|escalera|caja de escalera|scala|vano scala",
    "Lobby": "lobby|entrance hall|reception|foyer|empfang|eingangshalle|hall d entrée|accueil|vestíbulo|recepción|ingresso|atrio ingresso",
    "Lift": "lift|elevator|aufzug|fahrstuhl|ascenseur|ascensor|ascensore",
    "Atrium": "atrium|atriumhalle|patio interior|atrium intérieur|atrio",
    "Restroom": "wc|w c|toilet|toilets|restroom|lavatory|sanitary room|toilette|toiletten|sanitärraum|sanitär|sanitaires|toilettes|aseo|aseos|servicio higiénico|servicios higiénicos|servizi igienici|gabinetto",
    "BreakRoom": "break room|breakroom|staff room|staff lounge|pausenraum|aufenthaltsraum|salle de pause|salle du personnel|sala de descanso|sala de personal|sala relax|sala del personale",
    "Storage": "storage|store room|storeroom|store|lagerraum|abstellraum|lager|réserve|stockage|local de rangement|almacén|trastero|ripostiglio|deposito",
    "MechanicalRoom": "mechanical room|mech room|plant room|mechanical|hvac room|technikraum|heizungsraum|maschinenraum|local technique|local mécanique|sala de máquinas|cuarto técnico|locale tecnico|centrale termica",
    "ElectricalRoom": "electrical room|elec room|electrical|elektroraum|elektroverteiler|local électrique|cuarto eléctrico|sala eléctrica|locale elettrico|cabina elettrica",
    "ITRoom": "it room|it_room|server room|server|data room|comms room|serverraum|edv raum|salle informatique|local informatique|salle serveurs|sala de servidores|cuarto de servidores|sala server|locale informatico",
    "Classroom": "classroom|teaching room|klassenzimmer|unterrichtsraum|salle de classe|aula|sala de clase|aula didattica",
    "LectureTheatre": "lecture theatre|lecture hall|auditorium|hörsaal|amphithéâtre|anfiteatro|aula magna|auditorio",
    "Studio": "studio|design studio|art studio|atelier|entwurfsstudio|estudio|laboratorio di progettazione",
    "Library": "library|reading room|bibliothek|lesesaal|bibliothèque|salle de lecture|biblioteca|sala de lectura|sala lettura",
    "Laboratory": "laboratory|lab|labor|laboratoire|laboratorio",
    "Gymnasium": "gymnasium|gym|sports hall|turnhalle|sporthalle|gymnase|salle de sport|gimnasio|palestre|palestra",
    "PatientRoom": "patient room|patient bedroom|patient ward|patientenzimmer|kranken zimmer|krankenzimmer|chambre patient|chambre de malade|habitación paciente|habitación hospitalaria|camera degenti|camera paziente",
    "OperatingTheatre": "operating theatre|operating room|surgery theatre|op saal|operationssaal|bloc opératoire|salle d opération|salle opératoire|quirófano|sala operatoria",
    "ConsultationRoom": "consultation room|examination room|exam room|treatment room|behandlungsraum|untersuchungsraum|salle de consultation|salle d examen|consulta|consultorio|ambulatorio|sala visite",
    "WaitingRoom": "waiting room|waiting area|wartezimmer|wartebereich|salle d attente|sala de espera|sala d attesa",
    "NursesStation": "nurses station|nurse station|pflege station|pflegestützpunkt|poste infirmier|control de enfermería|postazione infermieri",
    "Retail": "retail|sales area|shop|shop floor|verkaufsfläche|laden|geschäft|surface de vente|magasin|tienda|zona de ventas|negozio|area vendita",
    "Restaurant": "restaurant|dining hall|cafeteria|canteen|mensa|kantine|speisesaal|réfectoire|cantine|restaurante|cafetería|ristorante|refettorio",
    "CommercialKitchen": "commercial kitchen|restaurant kitchen|catering kitchen|großküche|gewerbeküche|cuisine professionnelle|cocina industrial|cocina comercial|cucina professionale",
    "HotelGuestRoom": "guest room|hotel room|hotel bedroom|hotelzimmer|gästezimmer|chambre d hôtel|habitación de hotel|camera d albergo|camera hotel",
    "Laundry": "laundry|laundry room|waschküche|wäscherei|buanderie|blanchisserie|lavandería|lavanderia",
    "Warehouse": "warehouse|distribution center|lagerhalle|logistikhalle|entrepôt|almacén logístico|nave logística|magazzino",
    "Workshop": "workshop|work shop|industrial workshop|werkstatt|atelier industriel|taller|officina",
    "Parking": "parking|car park|parkhaus|tiefgarage|parking souterrain|aparcamiento|estacionamiento|parcheggio|autorimessa",
    "Garage": "garage|car garage|garage privé|garaje|box auto",
    "Attic": "attic|loft space|dachboden|speicher|combles|grenier|ático|desván|sottotetto|soffitta",
    "Void": "void|open to below|open to above|luftraum|vide sur|vide|vacío|doble altura vacío|vuoto|vuoto su",
    "Shaft": "shaft|service shaft|schacht|gaine|gaine technique|patinillo|conducto vertical|cavedio|vano tecnico",
    "Plenum": "plenum|ceiling plenum|deckenhohlraum|faux plafond plénum|plénum|plenum de techo|controsoffitto plenum",
    "Outdoor": "outdoor|external space|open air|balcony|terrace|balkon|terrasse|außenbereich|balcon|espace extérieur|balcón|terraza|espacio exterior|balcone|terrazza|spazio esterno",
    "Unconditioned": "unconditioned|unheated|unbeheizt|non chauffé|sin climatizar|non climatizzato",
    "Unclassified": "unclassified|unknown|generic room|room|space|raum|pièce|sala|habitación|locale",
}
CANONICAL_TYPES = tuple(_ALIASES)
# 'Room' in a bare name is not evidence of use. Do not match placeholder aliases
# by containment (e.g. patient room or 'Room 101').
ROLE_TYPES = {"stair":"Stair", "atrium":"Atrium", "shaft":"Shaft",
              "plenum":"Plenum", "void":"Void", "outdoor":"Outdoor",
              "roof":"Outdoor", "area_measurement":"Outdoor"}
UNCONDITIONED = {"Void", "Shaft", "Plenum", "Outdoor", "Unconditioned",
                 "Garage", "Parking", "Attic", "Lift"}
REDUCED = {"Corridor":(18.,28.),"Stair":(16.,30.),"Restroom":(18.,28.),
           "Lobby":(18.,28.),"Storage":(16.,30.),"Warehouse":(16.,30.),
           "MechanicalRoom":(15.,30.),"ElectricalRoom":(15.,30.),"ITRoom":(18.,25.)}

def normalize(value):
    """Normalise case, accents and punctuation without removing word boundaries."""
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))


def get_key(data, key, default=None):
    """Case-insensitive canonical lookup with TOPOLOGIC_ legacy-key alias."""
    if not key:
        return default
    d = {str(k).casefold():v for k,v in (data or {}).items()}
    k = str(key).casefold()
    if k in d:
        return d[k]
    if k.startswith("tpy_"):
        return d.get("topologic_"+k[4:], default)
    if k.startswith("topologic_"):
        return d.get("tpy_"+k[10:], default)
    return default


def canonicalize(data):
    """Add canonical keys and remove old prefix keys in a copy (canonical wins)."""
    out = dict(data or {})
    for k,v in list(out.items()):
        if str(k).upper().startswith("TOPOLOGIC_"):
            new = "TPY_"+str(k)[10:]
            if not any(str(x).casefold()==new.casefold() for x in out):
                out[new] = v
            out.pop(k)
    return out


def _alias_index(aliasMap=None):
    return _cached_alias_index(tuple(sorted((str(k),str(v)) for k,v in (aliasMap or {}).items())))

@lru_cache(maxsize=32)
def _cached_alias_index(alias_items):
    exact = {}
    phrases = {}
    for category, aliases in _ALIASES.items():
        for alias in [category, *aliases.split("|")]:
            n = normalize(alias)
            exact.setdefault(n, set()).add(category)
            if category != "Unclassified":
                phrases.setdefault(n, set()).add(category)
    if alias_items:
        for alias, category in alias_items:
            if category not in CANONICAL_TYPES:
                raise ValueError("Unknown canonical space type in aliasMap: "+str(category))
            n = normalize(alias)
            exact[n] = {category}
            phrases[n] = {category}
    return exact, phrases


def _matches(value, index, exact_only=False):
    n = normalize(value)
    if not n:
        return set()
    exact, phrases = index
    if n in exact:
        return exact[n]
    if exact_only:
        return set()
    # Discard a match wholly contained within a more specific phrase, but
    # preserve independent matches ('office / lab') as ambiguity.
    hits = []
    hay = " "+n+" "
    for phrase, categories in phrases.items():
        q = " "+phrase+" "
        start = hay.find(q)
        while start != -1:
            hits.append((start, start+len(q), categories))
            start = hay.find(q,start+1)
    return {c for a,b,cats in hits if not any(x<=a and y>=b and (x<a or y>b)
                                             for x,y,_ in hits)
            for c in cats}


def _values(value):
    if value is None: return []
    if isinstance(value,(list,tuple,set)): return [str(v) for v in value if v is not None and str(v).strip()]
    if isinstance(value,(str,int,float)) and str(value).strip(): return [str(value)]
    return []


def classify(data, aliasMap=None, classificationMap=None, overrides=None,
             spaceTypeKey="TPY_type", spaceNameKey="TPY_name", infer=True):
    """Return category, source, confidence, evidence, candidates and raw type.

    Explicit user overrides are keyed by stable space ID, source GlobalId,
    canonical TPY_id/tpy_id, or exact room name. A noncanonical override is
    retained as a requested template name. No geometry-based guess is made for
    anonymous rooms. Ambiguous evidence is returned as Unclassified rather
    than arbitrarily selecting a category.
    """
    d = dict(data or {})
    index = _alias_index(aliasMap)
    classmap = {normalize(k):v for k,v in (classificationMap or {}).items()}
    for value in classmap.values():
        if value not in CANONICAL_TYPES:
            raise ValueError("Unknown canonical space type in classificationMap: "+str(value))
    def decision(cats, source, evidence, confidence, raw=None):
        cats = set(cats)-{"Unclassified"}
        ordered = sorted(cats)
        return {"category":ordered[0] if len(ordered)==1 else "Unclassified",
                "source":source if len(ordered)<=1 else "ambiguous_"+source,
                "confidence":confidence if len(ordered)==1 else "unresolved",
                "evidence":list(evidence),"candidates":ordered,"raw_type":raw}
    for identity in [d.get("bim2bem_space_id"), d.get("ifc_source_global_id"),
                     d.get("source_space_id"),get_key(d,"TPY_id"),get_key(d,spaceNameKey or "name")]:
        if identity is not None and str(identity) in (overrides or {}):
            raw = str(overrides[str(identity)])
            cats = _matches(raw,index,True)
            return decision(cats,"user_override",[raw],"explicit",raw)
    raw = get_key(d,spaceTypeKey or "type")
    existing_source=str(get_key(d,"TPY_typeSource",""))
    if normalize(raw)=="unclassified" and (existing_source.startswith("ambiguous_") or existing_source=="conflicting_source_spaces"):
        vals=get_key(d,"TPY_typeCandidates",[])
        if isinstance(vals,str):
            try:vals=json.loads(vals)
            except (ValueError,TypeError):vals=[]
        return {"category":"Unclassified","source":existing_source,"confidence":"unresolved",
                "evidence":list(vals),"candidates":list(vals),"raw_type":None}
    if raw and normalize(raw) not in {"unclassified","unknown","room","generic room","space"}:
        raw = str(raw)
        # If this is an existing IFC classification, preserve its provenance
        # rather than upgrading it to a manually authored certainty.
        src = get_key(d,"TPY_typeSource") or "explicit_type"
        conf = get_key(d,"TPY_typeConfidence") or "explicit"
        stored=get_key(d,"TPY_typeEvidence",[raw])
        if isinstance(stored,str):
            try:stored=json.loads(stored)
            except (ValueError,TypeError):stored=[stored]
        evs=stored if isinstance(stored,list) else [raw]
        return decision(_matches(raw,index,True),src,evs,conf,raw)
    if not infer:
        return decision(set(),"disabled",[],"unresolved")
    ev = get_key(d,"TPY_spaceEvidence",{})
    if isinstance(ev,str):
        try: ev=json.loads(ev)
        except (TypeError,ValueError): ev={}
    if not isinstance(ev,dict): ev={}
    classifications = _values(ev.get("classifications"))
    for source, values, confidence in (
        ("ifc_classification",classifications,"high"),
        ("ifc_type",_values(ev.get("space_type")),"high"),
        ("ifc_object_type",_values(ev.get("object_type")),"high"),
        ("ifc_property",_values(ev.get("occurrence_use")),"high"),
        ("ifc_type_property",_values(ev.get("type_use")),"high"),
        ("ifc_long_name",_values(ev.get("long_name"))+_values(d.get("IFC_long_name")),"medium"),
        ("space_name",_values(get_key(d,spaceNameKey or "name"))+_values(ev.get("name")),"medium"),
        ("ifc_description",_values(ev.get("description")),"low"),
    ):
        cats=set()
        for v in values:
            mapped=classmap.get(normalize(v)) if source=="ifc_classification" else None
            cats.update({mapped} if mapped else _matches(v,index))
        cats.discard("Unclassified")
        if cats:
            return decision(cats,source,values,confidence)
    role = str(get_key(d,"TPY_role",d.get("role",""))).casefold()
    if role in ROLE_TYPES:
        return decision({ROLE_TYPES[role]},"spatial_role",[role],"medium")
    return decision(set(),"unclassified",[],"unresolved",str(raw) if raw else None)


def conditioning(category, heating=20., cooling=25., overrides=None,
                 source_value=None, enabled=True):
    """Return explicit zone conditioning decision with validated temperatures.

    Defaults are illustrative continuous setpoints. Reduced policies never
    increase heating or reduce cooling relative to the caller's base settings.
    Override values: dict(mode='conditioned'|'reduced'|'unconditioned',
    heating=..., cooling=...) or a mode string. No invented HVAC capacity.
    """
    heating,cooling=float(heating),float(cooling)
    if not all(math.isfinite(v) for v in (heating,cooling)) or heating>=cooling:
        raise ValueError("Heating and cooling setpoints must be finite and heating < cooling.")
    mode="conditioned"
    if enabled and category in UNCONDITIONED:
        mode="unconditioned"
    elif enabled and category in REDUCED:
        mode="reduced"
        h,c=REDUCED[category]
        heating,cooling=min(heating,h),max(cooling,c)
    explicit = (overrides or {}).get(category)
    if explicit is None and source_value:
        explicit=source_value
    if explicit is not None:
        # Topologic dictionaries may serialize nested Python mappings as JSON.
        if isinstance(explicit,str):
            explicit = json.loads(explicit) if explicit.lstrip().startswith("{") else {"mode":explicit}
        if not isinstance(explicit,dict): raise TypeError("conditioning override must be a mode or dict")
        mode=explicit.get("mode",mode)
        heating=float(explicit.get("heating",heating))
        cooling=float(explicit.get("cooling",cooling))
    if mode not in {"conditioned","reduced","unconditioned"}:
        raise ValueError("Invalid conditioning mode: "+str(mode))
    if not all(math.isfinite(v) for v in (heating,cooling)) or heating>=cooling:
        raise ValueError("Invalid conditioning setpoints for "+str(category))
    return {"mode":mode,"heating":None if mode=="unconditioned" else heating,
            "cooling":None if mode=="unconditioned" else cooling}


def summarize(records):
    """Count and floor-area coverage for resolved and fallback space assignments."""
    counts=Counter(r["category"] for r in records)
    by_type=Counter(r.get("assigned_space_type") or "Unassigned" for r in records)
    by_status=Counter(r.get("status","classified") for r in records)
    area=sum(r.get("floor_area_m2") or 0. for r in records)
    resolved=[r for r in records if r.get("status")=="resolved"]
    ra=sum(r.get("floor_area_m2") or 0. for r in resolved)
    return {"spaces":len(records),"by_category":dict(sorted(counts.items())),
            "by_space_type":dict(sorted(by_type.items())),"by_status":dict(sorted(by_status.items())),
            "floor_area_m2":area,"resolved_count":len(resolved),
            "resolved_count_fraction":len(resolved)/len(records) if records else None,
            "resolved_area_fraction":ra/area if area else None,"assignments":records}
