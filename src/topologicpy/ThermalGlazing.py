# Copyright (C) 2026 Wassim Jabi
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reduced-order, energy-conserving equivalent glazing optics.

Normal properties: published EnergyPlus SimpleGlazingSystem correlations
(Steps 1, 4 and 5). Angle dependence: normalized coated-glass clear/bronze
fits from the same engineering reference, a reduced surrogate for the
28-bin simple-glazing angular algorithm. No building-specific calibration.
https://bigladdersoftware.com/epx/docs/25-2/engineering-reference/window-calculation-module.html
"""
import math
from functools import lru_cache
import numpy as np

SOURCE="EnergyPlus 25.2 Engineering Reference, Window Calculation Module; simplified normal correlations and coated-glass angular surrogate"

def _val(x,name,lo,hi):
    if isinstance(x,bool):raise ValueError(name)
    x=float(x)
    if not math.isfinite(x) or not lo<=x<=hi:raise ValueError("Invalid "+name)
    return x

def normal_properties(record):
    """Return dimensionless normal T, R, A, inward fraction; ensure T+R+A=1.

    U is whole-window U (W/m²K); SHGC includes inward absorbed solar.
    Explicit normal optical properties can override correlation estimates.
    With incomplete optical data use the equivalent simple-glazing inference.
    """
    g=_val(record["shgc"],"SHGC",0,1)
    if "u_w_m2k" not in record:raise ValueError("Angular glazing requires explicit whole-window u_w_m2k.")
    u=_val(record["u_w_m2k"],"glazing U",1e-6,100.)
    w=min(1.,max(0.,(u-3.4)/1.1))
    low=.41040*g if g<=.15 else .085775*g*g+.963954*g-.084958
    high=.939998*g*g+.20332*g if g<.7206 else 1.30415*g-.30515
    estimated=(1-w)*low+w*high
    t=_val(record["solar_transmittance"],"solar transmittance",0,g) if record.get("solar_transmittance") is not None else min(g,max(0.,estimated))
    d=g-t
    # Equivalent summer films estimated using the published normal correlations.
    ufilm=min(6.99,max(.2,u))
    rw_i=1/(.359073*math.log(ufilm)+6.949915) if ufilm<5.85 else 1/(1.788041*ufilm-2.886625)
    rw_o=1/(.025342*ufilm+29.163853)
    core=max(0.,1/ufilm-rw_i-rw_o)
    ri_low=1/(199.8208128*d**3-90.639733*d*d+19.737055*d+6.766575)
    ri_high=1/(29.436546*d**3-21.943415*d*d+9.945872*d+7.426151)
    ro_low=1/(5.763355*d+20.541528);ro_high=1/(2.225824*d+20.57708)
    ri=(1-w)*ri_low+w*ri_high;ro=(1-w)*ro_low+w*ro_high
    f=(ro+.5*core)/(ro+core+ri)
    constrained=False
    if record.get("solar_reflectance") is not None:
        r=_val(record["solar_reflectance"],"solar reflectance",0,1-t)
        a=1-t-r
        if d>a+1e-9:raise ValueError("Normal SHGC exceeds transmitted plus absorbed solar.")
        f=d/a if a>1e-12 else 0.
    else:
        # Rare extreme/simple indices may require a bound for a passive optical budget.
        fmin=d/(1-t) if t<1 else 0.
        if record.get("inward_fraction") is not None:
            f=_val(record["inward_fraction"],"inward fraction",0,1)
            if f+1e-12<fmin:raise ValueError("Explicit inward fraction conflicts with SHGC.")
            if f==0. and d>0.:raise ValueError("Positive absorbed gain requires positive inward fraction.")
        elif f<fmin: f=fmin;constrained=True
        a=d/f if f>0 else 0.
        r=max(0.,1-t-a);a=1-t-r
    if record.get("inward_fraction") is not None:
        explicit=_val(record["inward_fraction"],"inward fraction",0,1)
        if abs(t+a*explicit-g)>1e-8:raise ValueError("Explicit inward fraction conflicts with SHGC.")
        f=explicit
    return {"normal_transmittance":t,"normal_reflectance":r,"normal_absorptance":a,
            "inward_fraction":f,"shgc":g,"u_w_m2k":u,
            "curve":"clear" if t>.645 else "bronze",
            "source":SOURCE,"explicit_transmittance":record.get("solar_transmittance") is not None,
            "explicit_reflectance":record.get("solar_reflectance") is not None,
            "passivity_bound_applied":constrained,"film_u_clamped":u!=ufilm}

# Coated-glass normalized angular regressions, listed in order of increasing cos(theta).
# Reflectance-fit coefficients represent normalized T+R; subtract normalized T.
_T=np.array([[-.002,2.813,-2.341,-.05725,.599],[-.0015,3.355,-3.840,1.460,.0288]])
_R=np.array([[.997,-1.868,6.513,-7.862,3.225],[.999,-.563,2.043,-2.532,1.054]])

def angular_properties(cosine, t0, r0, clear):
    """Vectorised incident-angle fractions (T, R, A), exactly bounded.

    Normalize published fit endpoints so that normal values are retained
    exactly and grazing incidence has zero transmission/absorption.
    """
    x=np.clip(np.asarray(cosine,dtype=float),0.,1.)
    k=np.asarray(clear,dtype=int)
    tcoef=_T[k];rcoef=_R[k]
    def poly(a):
        return ((((a[...,4]*x+a[...,3])*x+a[...,2])*x+a[...,1])*x+a[...,0])
    tr=poly(tcoef);rr=poly(rcoef)-tr
    tmin=tcoef[...,0];tmax=tcoef.sum(axis=-1)
    rmin=rcoef[...,0]-tmin;rmax=rcoef.sum(axis=-1)-tmax
    t=np.asarray(t0)*np.clip((tr-tmin)/(tmax-tmin),0.,1.)
    rf=np.clip((rr-rmax)/(rmin-rmax),0.,1.)
    r=np.asarray(r0)+(1-np.asarray(r0))*rf
    t=np.minimum(t,1-r)
    return t,r,np.maximum(0.,1-t-r)

@lru_cache(maxsize=512)
def diffuse_properties(tilt_cos,t0,r0,clear):
    """Isotropic sky and reflected-ground optical coefficients, separately.

    Integrate over the outward hemisphere with projected-solid-angle weight
    2*mu dmu. The fraction of azimuth above the horizon is analytic.
    Normalize each sector separately and apply geometric view factors in
    the caller. Gauss-Legendre quadrature is precomputed once per surface.
    """
    z=max(-1.,min(1.,float(tilt_cos)))
    x,w=np.polynomial.legendre.leggauss(48);mu=(x+1)/2;weight=w*mu
    h=math.sqrt(max(0.,1-z*z))*np.sqrt(1-mu**2)
    if abs(z)==1:p=np.full_like(mu,1. if z>0 else 0.)
    else:p=np.arccos(np.clip(-mu*z/np.maximum(h,1e-15),-1,1))/math.pi
    t,r,a=angular_properties(mu,t0,r0,clear)
    def average(f):
        ww=f*weight;total=ww.sum()
        if total<=1e-12:return (0.,1.,0.)
        return tuple(float(ww@v/total) for v in (t,r,a))
    return average(p),average(1-p)
