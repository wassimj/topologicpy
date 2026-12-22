# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional EnergyPlus reference workflow for ThermalModel."""
import datetime as dt
import sqlite3
from pathlib import Path

HEATING="Zone Ideal Loads Supply Air Sensible Heating Energy"
COOLING="Zone Ideal Loads Supply Air Sensible Cooling Energy"


def prepare_energyplus(model,calendarYear=2001):
    """Clone the assembled OSM and request hourly ideal sensible supply loads.

    Office/other seed ideal loads need to be present. Supply-side sensible loads
    include outdoor air treatment; heat recovery, economizer and humidity
    controls should be disabled or explicitly reconciled for a fair comparison.
    """
    import openstudio as o
    m=model.clone().to_Model()
    for name in (HEATING,COOLING,"Zone Mean Air Temperature"):
        v=o.model.OutputVariable(name,m)
        v.setKeyValue("*");v.setReportingFrequency("Hourly")
    m.getOutputSQLite().setOptionType("SimpleAndTabular")
    sim=m.getSimulationControl()
    sim.setRunSimulationforSizingPeriods(False)
    sim.setRunSimulationforWeatherFileRunPeriods(True)
    m.getYearDescription().setCalendarYear(calendarYear)
    return m


def hourly_reference(sqlPath,weather):
    """Read a full building hourly sensible-load series from EnergyPlus SQLite.

    All ideal system keys are summed. Refuses missing, partial, duplicate or
    non-hourly weather-run data. Uses the weather calendar for timestamp
    alignment, since typical EPWs are often assembled from different years.
    """
    path=Path(sqlPath).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    if weather.get("interval_seconds",3600)!=3600:raise ValueError("Hourly weather required.")
    stamps=[r["timestamp"] for r in weather["records"]]
    expected=[dt.datetime.fromisoformat(t) for t in stamps]
    if not expected:raise ValueError("Empty reference weather.")
    year=expected[0].year
    result={"timestamps":stamps}
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as con:
        for key,var in (("heating_w",HEATING),("cooling_w",COOLING)):
            rows=con.execute("""
                SELECT t.Month,t.Day,t.Hour,t.Minute,t.Interval,
                    SUM(r.Value),COUNT(DISTINCT d.KeyValue),COUNT(*)
                FROM ReportData r
                JOIN ReportDataDictionary d ON d.ReportDataDictionaryIndex=r.ReportDataDictionaryIndex
                JOIN Time t ON t.TimeIndex=r.TimeIndex
                JOIN EnvironmentPeriods e ON e.EnvironmentPeriodIndex=t.EnvironmentPeriodIndex
                WHERE lower(d.Name)=lower(?) AND lower(d.ReportingFrequency)='hourly'
                    AND d.Units='J' AND t.WarmupFlag=0 AND e.EnvironmentType=3
                GROUP BY t.TimeIndex ORDER BY t.TimeIndex
                """,(var,)).fetchall()
            if len(rows)!=len(expected):raise ValueError("Missing/partial hourly EnergyPlus variable: "+var)
            actual=[];values=[];count=rows[0][6]
            for month,day,hour,minute,interval,value,keys,n in rows:
                if hour not in range(1,25) or minute not in (0,60) or interval!=60 or keys!=count or n!=count:
                    raise ValueError("Ambiguous, duplicate or nonhourly EnergyPlus data.")
                actual.append(dt.datetime(year,month,day)+dt.timedelta(hours=hour-1))
                values.append(float(value)/3600.)
            if actual!=expected:raise ValueError("EnergyPlus weather-run time alignment differs.")
            result[key]=values
    return result
