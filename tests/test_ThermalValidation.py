import sqlite3
import pytest
from topologicpy.ThermalValidation import hourly_reference, HEATING, COOLING

def test_hourly_sql_alignment(tmp_path):
    p=tmp_path/"eplusout.sql"
    con=sqlite3.connect(p)
    con.executescript("""
    CREATE TABLE ReportDataDictionary(ReportDataDictionaryIndex INTEGER, KeyValue TEXT, Name TEXT, ReportingFrequency TEXT, Units TEXT);
    CREATE TABLE Time(TimeIndex INTEGER, Month INTEGER, Day INTEGER, Hour INTEGER, Minute INTEGER, Interval INTEGER, WarmupFlag INTEGER, EnvironmentPeriodIndex INTEGER);
    CREATE TABLE EnvironmentPeriods(EnvironmentPeriodIndex INTEGER, EnvironmentType INTEGER);
    CREATE TABLE ReportData(ReportDataDictionaryIndex INTEGER, TimeIndex INTEGER, Value REAL);
    INSERT INTO EnvironmentPeriods VALUES(1,3);
    INSERT INTO Time VALUES(1,1,1,1,0,60,0,1);
    INSERT INTO Time VALUES(2,1,1,2,0,60,0,1);
    """)
    con.executemany("INSERT INTO ReportDataDictionary VALUES(?,?,?,?,?)",
        [(1,"A",HEATING,"Hourly","J"),(2,"B",HEATING,"Hourly","J"),(3,"A",COOLING,"Hourly","J"),(4,"B",COOLING,"Hourly","J")])
    con.executemany("INSERT INTO ReportData VALUES(?,?,?)",[(i,j,3600*i*j) for i in range(1,5) for j in (1,2)])
    con.commit();con.close()
    w=dict(records=[dict(timestamp="2001-01-01T00:00:00"),dict(timestamp="2001-01-01T01:00:00")])
    r=hourly_reference(p,w)
    assert r["heating_w"]==[3.,6.]
    assert r["cooling_w"]==[7.,14.]
    with pytest.raises(ValueError):hourly_reference(p,dict(records=w["records"][1:]))
