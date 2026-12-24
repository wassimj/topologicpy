# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit sensible ideal-load HVAC policy shared by EnergyModel and ThermalModel.

OpenStudio is imported lazily. This policy is designed for one Space per
ThermalZone and does not model real HVAC equipment or energy consumption.
"""
from __future__ import annotations
import warnings

def _optional(value):
    return value.get() if hasattr(value, "is_initialized") and value.is_initialized() else (None if hasattr(value, "is_initialized") else value)

def _check(ok, name):
    if ok is False:
        raise ValueError("OpenStudio rejected " + name)

def space_outdoor_air(space):
    oa = _optional(space.designSpecificationOutdoorAir())
    st = _optional(space.spaceType())
    if oa is None and st is not None:
        oa = _optional(st.designSpecificationOutdoorAir())
    return oa

def configure(model, zone, space, oa=None, person_basis="scheduled", name=None):
    """Attach the TPY sensible, unlimited ideal system to an otherwise empty zone."""
    import openstudio as o
    if person_basis not in ("scheduled", "design"):
        raise ValueError("person_basis must be scheduled or design")
    if list(zone.equipment()):
        raise ValueError("Refusing to replace existing zone equipment: " + zone.nameString())
    zone.setUseIdealAirLoads(False)
    if oa is None:
        oa = space_outdoor_air(space)
    one = o.model.ScheduleConstant(model)
    one.setName("TPY_Ideal_AlwaysOn_" + zone.nameString())
    one.setValue(1.)
    if oa is None:
        oa = o.model.DesignSpecificationOutdoorAir(model)
        oa.setName("TPY_Ideal_ZeroOA_" + zone.nameString())
        _check(oa.setOutdoorAirMethod("Sum"), "zero OA method")
        for setter in ("setOutdoorAirFlowperPerson", "setOutdoorAirFlowperFloorArea",
                       "setOutdoorAirFlowRate", "setOutdoorAirFlowAirChangesperHour"):
            _check(getattr(oa, setter)(0.), setter)
        _check(oa.setOutdoorAirFlowRateFractionSchedule(one), "zero OA schedule")
    if oa.outdoorAirMethod().casefold() not in ("sum", "maximum"):
        raise ValueError("Unsupported outdoor air method: " + oa.outdoorAirMethod())
    _check(space.setDesignSpecificationOutdoorAir(oa), "space OA assignment")
    ideal = o.model.ZoneHVACIdealLoadsAirSystem(model)
    ideal.setName(name or "TPY_Ideal_" + zone.nameString())
    for setter, value in (
        ("setHeatingLimit", "NoLimit"), ("setCoolingLimit", "NoLimit"),
        ("setOutdoorAirEconomizerType", "NoEconomizer"), ("setHeatRecoveryType", "None"),
        ("setHumidificationControlType", "None"), ("setDehumidificationControlType", "None"),
        ("setDemandControlledVentilationType", "OccupancySchedule" if person_basis == "scheduled" else "None"),
        ("setAvailabilitySchedule", one), ("setHeatingAvailabilitySchedule", one),
        ("setCoolingAvailabilitySchedule", one), ("setDesignSpecificationOutdoorAirObject", oa)):
        _check(getattr(ideal, setter)(value), setter)
    _check(ideal.addToThermalZone(zone), "ideal loads zone attachment")
    zone.additionalProperties().setFeature("TPY_idealLoadsPolicy", "sensible_explicit_v03")
    return ideal

def check_model(model):
    """Reject parallel HVAC/airflow mechanisms outside the supported ideal scope."""
    for getter in ("getAirLoopHVACs", "getZoneMixings", "getZoneCrossMixings",
                   "getZoneVentilationDesignFlowRates", "getZoneVentilationWindandStackOpenAreas",
                   "getFanZoneExhausts", "getZoneHVACExhaustFans"):
        if hasattr(model, getter) and list(getattr(model, getter)()):
            raise ValueError("Unsupported HVAC/airflow in ThermalModel: " + getter)
    getter = getattr(model, "getOptionalAirflowNetworkSimulationControl", None)
    if getter is not None and _optional(getter()) is not None:
        raise ValueError("ThermalModel does not support AirflowNetwork.")

def inspect_zone(zone, space, policy="legacy"):
    """Validate actual ideal HVAC settings; return serializable audit and actual OA object.

    The legacy policy preserves the v0.2 assumption for implicit systems and
    warns. Strict mode demands explicit equipment for every conditioned zone.
    Unsupported explicit systems always fail instead of silently approximating.
    """
    if policy not in ("legacy", "strict"):
        raise ValueError("hvacPolicy must be legacy or strict")
    thermostat = _optional(zone.thermostatSetpointDualSetpoint())
    eq = list(zone.equipment())
    implicit = bool(zone.useIdealAirLoads())
    systems = [_optional(x.to_ZoneHVACIdealLoadsAirSystem()) for x in eq]
    if any(x is None for x in systems) or len(systems) > 1 or (implicit and systems):
        raise ValueError("Unsupported or multiple HVAC systems in " + zone.nameString())
    if thermostat is None:
        if implicit or systems:
            raise ValueError("Ideal loads without a supported dual setpoint in " + zone.nameString())
        return {"mode": "unconditioned", "person_basis": "scheduled", "system": None}, None
    if implicit:
        msg = ("Implicit ideal loads in " + zone.nameString() +
               ": using legacy space OA assumption; migrate or use strict HVAC validation.")
        if policy == "strict":
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        return {"mode": "implicit_legacy", "person_basis": "scheduled", "system": None}, space_outdoor_air(space)
    if not systems:
        msg="Thermostat without ideal-load equipment in "+zone.nameString()+": assuming ideal sensible demand for legacy extraction."
        if policy=="strict":raise ValueError(msg)
        warnings.warn(msg,RuntimeWarning,stacklevel=3)
        return {"mode":"assumed_ideal_legacy","person_basis":"scheduled","system":None},space_outdoor_air(space)
    s = systems[0]
    settings = {k: getattr(s, k)() for k in (
        "heatingLimit", "coolingLimit", "outdoorAirEconomizerType", "heatRecoveryType",
        "humidificationControlType", "dehumidificationControlType", "demandControlledVentilationType")}
    expected = {"heatingLimit": "NoLimit", "coolingLimit": "NoLimit",
                "outdoorAirEconomizerType": "NoEconomizer", "heatRecoveryType": "None",
                "humidificationControlType": "None", "dehumidificationControlType": "None"}
    bad = [k+"="+str(settings[k]) for k,v in expected.items() if settings[k] != v]
    dcv = settings["demandControlledVentilationType"]
    if dcv not in ("None", "OccupancySchedule"):
        bad.append("demandControlledVentilationType="+str(dcv))
    # Only always-on availability is within the matching native solver scope.
    from topologicpy.ThermalResources import schedule_record
    for key in ("availabilitySchedule", "heatingAvailabilitySchedule", "coolingAvailabilitySchedule"):
        sched = _optional(getattr(s, key)())
        if sched is not None:
            tmp = {}
            rec = tmp[schedule_record(sched, tmp)]
            profiles = [rec[k] for k in ("default", "holiday", "summer", "winter")] + [r["day"] for r in rec["rules"]]
            if any(abs(v-1.) > 1e-9 for day in profiles for v in day[1]):
                bad.append(key+" is not always on")
    if bad:
        raise ValueError("Unsupported ideal HVAC in " + zone.nameString()+": "+", ".join(bad))
    oa = _optional(s.designSpecificationOutdoorAirObject())
    return {"mode": "explicit", "system": s.nameString(), "settings": settings,
            "person_basis": "scheduled" if dcv=="OccupancySchedule" else "design",
            "outdoor_air": oa.nameString() if oa is not None else None}, oa

def migrate(model, person_basis="scheduled"):
    """Clone an assembled model, upgrading implicit ideal loads without altering source."""
    check_model(model)
    m = model.clone().to_Model()
    report = []
    for zone in m.getThermalZones():
        spaces = list(zone.spaces())
        if len(spaces) != 1 or zone.multiplier()!=1 or spaces[0].multiplier()!=1:
            raise ValueError("Ideal-load migration requires one unmultiplied space per zone.")
        space = spaces[0]
        if zone.useIdealAirLoads():
            if _optional(zone.thermostatSetpointDualSetpoint()) is None:
                raise ValueError("Implicit ideal loads require a dual-setpoint thermostat.")
            configure(m, zone, space, person_basis=person_basis)
        audit, _ = inspect_zone(zone, space, "strict")
        report.append({"zone":zone.nameString(), **audit})
    return m, report
