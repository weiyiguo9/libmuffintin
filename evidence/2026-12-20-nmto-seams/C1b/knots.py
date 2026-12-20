"""One-sided occupied jets of all shell knots on three rays. No SCF or tree."""
from pathlib import Path
from types import SimpleNamespace
from copy import copy
from dataclasses import replace
from math import comb
import csv

import numpy as np
from scipy.interpolate import make_interp_spline
from pymuffintin.mto._radial_spline import endpoint_derivatives
from pymuffintin.mto.usw import real_spherical_harmonics
from seams import diamond, ROOT as C1, waves

root = Path(__file__).parent
base = diamond()
ev = base.ev
control = np.load(root/"control.npz")
traces = np.load(C1/"traces.npz")
rays = traces["directions"][:3]
mesh = ev.radial_samples[0,0].mesh_radii
a,s = ev.muffin_tin_radii[0],ev.potential_sphere_radii[0]
extra = (mesh[-3:-1]+mesh[-2:])/2
points = [(str(i), mesh[i]) for i in range(700,720)] + [
    ("m1",extra[0]), ("m2",extra[1]), ("720",s)]
points.sort(key=lambda pair:pair[1])
labels = [k if k not in ("704","720") else {"704":"a","720":"s"}[k] for k,_ in points]
cases = ("stored","stored4","ode","ode4")
phase_rows = {}
# Symmetry charts are identical for all four variants at the same radius.
for label, (_,r) in zip(labels,points):
    ids,d,x,shift = base.orbit(0,rays,"a")
    center = ev.site_fractional[ids]*base.L
    shift = -np.floor((center+r*d)/base.L)*base.L
    x = center+r*d+shift
    Y = real_spherical_harmonics(d,ev.channels)*np.exp(1j*(shift@base.g.k))[:,None]
    phase_rows[label] = (ids,d,x,shift,Y)

def spline(site,l,case):
    z = ev.radial_samples[site,l]
    if case == "stored":
        return z.large_interpolant
    b = z.boundary_values
    if case.startswith("ode"):
        grid = control["r"]
        values = control["ode_poly"][site,l]*b[:,None]
        left = control["accurate_left"][site,l]*b[:,None]
    else:
        grid = mesh
        values = z.large
        left = endpoint_derivatives(mesh,values,right=False)
    n = 4 if case.endswith("4") else 2
    knots = np.r_[np.repeat(grid[0],6),np.sort(np.r_[grid[1:-1],extra if n==4 else []]),
                  np.repeat(grid[-1],6)]
    jet = control["free_jet"][:,site,l]*b
    return make_interp_spline(grid,values,k=5,t=knots,axis=-1,
                              bc_type=([(1,left[:,0]),(2,left[:,1])],
                                       [(m,jet[m]) for m in range(1,n+1)]))

def neighbor_function(fit,hard):
    # Only the shell control is defined by inward integration. A penetrating
    # hard sphere is frozen; no seam claim at the synthetic inner boundary.
    def evaluate(x,nu):
        if np.all(x<=a):
            return hard(x,nu)
        if np.all(x>a):
            return fit(x,nu)
        values = np.empty((3,len(x)))
        inside = x<=a
        values[:,inside] = hard(x[inside],nu)
        values[:,~inside] = fit(x[~inside],nu)
        return values
    return evaluate

def variant(case):
    fits = {key:spline(*key,case) for key in ev.radial_samples}
    new = copy(base)
    new.ev = replace(ev,radial_samples={
        k:SimpleNamespace(large_interpolant=neighbor_function(fits[k],z.large_interpolant)
                          if case.startswith("ode") else fits[k],
                          continuation=z.continuation,boundary_values=z.boundary_values)
        for k,z in ev.radial_samples.items()})
    return new,fits

def local(r, fits):
    # Independently form both branches; no kink or jump identity in the measurement.
    g = base.g
    A = np.zeros((8,2,6,4,32),complex)
    # For a comparison at simple knots only: direct BSpline basis evaluation,
    # as opposed to the derivative splines used to form each side of A.
    radial5 = np.zeros((8,4,32),complex)
    for site in range(8):
        for l in (0,1):
            z = ev.radial_samples[site,l]
            fit = fits[site,l]
            cols = np.array([0] if l==0 else [1,2,3])
            idx = 4*site+cols
            row = 4*site+l
            js,hs = waves(r,g.reference_energy,l,5)
            if r not in (a,s):
                delta5 = (fit(r,nu=5)-fit(np.nextafter(r,-np.inf),nu=5))/z.boundary_values
                radial5[site,cols] = np.einsum("e,ecb->cb",delta5,base.lag[:,idx])
            derivs = [fit.derivative(m) for m in range(6)]
            for side in (0,1):
                hard = r<a or (r==a and side==0)
                w = -2*(g.reference_hankel[row]*js if hard else g.reference_regular[row]*hs)
                own = w[:,:,None]*base.source[idx]
                if not (r==s and side==1):
                    x = np.nextafter(r,-np.inf) if side==0 else r
                    aug = np.stack([der(x) for der in derivs])/z.boundary_values
                    for i,e in enumerate(ev.interstitial_energies):
                        j,h = waves(r,e,l,5)
                        if hard:
                            subtract = j/waves(a,e,l,0)[0][0,0]
                        else:
                            c1,c2 = z.continuation.coefficients[i]
                            subtract = (c1*j+c2*h)/z.boundary_values[i]
                        aug[:,i] -= subtract[:,0]
                    own += np.einsum("me,ecb->mcb",aug,base.lag[:,idx])
                A[site,side][:,cols,:] = own
    return A,radial5

def measure(label,r,model,fits):
    ids,d,x,shift,Y = phase_rows[label]
    own,d5 = local(r,fits)
    bg = model.background(x,d,ids,shift,5)
    psi = bg[None]+np.einsum("pc,psmcb->smpb",Y,own[ids])
    def cross(v,w):
        return ((v@model.P)*w.conj()).sum(axis=-1).real
    den = np.stack([sum(comb(m,j)*cross(psi[:,j],psi[:,m-j]) for j in range(m+1))
                    for m in range(6)],axis=-1)
    den = den.reshape(2,3,-1,6).mean(axis=2)
    chk = 2*cross(np.einsum("pc,pcb->pb",Y,d5[ids]),psi[0,0]).reshape(3,-1).mean(axis=-1)
    return den,chk

all_sides = np.full((len(cases),len(points),2,3,6),np.nan)
all_diff = np.full((len(cases),len(points),3),np.nan)
for ci,case in enumerate(cases):
    print("CASE",case,"; normals bond, antibond, generic")
    model,fits = variant(case)
    for i,(label,(_,r)) in enumerate(zip(labels,points)):
        if case.startswith("ode") and r<=a:
            continue
        if case=="stored" and label in ("a","s"):
            sides = np.stack([traces[label+"_"+side][:3] for side in ("inside","outside")])
        elif label in ("m1","m2") and not case.endswith("4"):
            # No interface here in the original polynomial span.
            continue
        else:
            sides,chk = measure(label,r,model,fits)
            if label not in ("a","s"):
                all_diff[ci,i] = sides[1,:,5]-sides[0,:,5]-chk
        all_sides[ci,i] = sides
        print("%s %.12f"%(label,r),"J5",sides[1,:,5]-sides[0,:,5])
    j = all_sides[ci,:,1]-all_sides[ci,:,0]
    print("s orders 3:5\n",j[-1,:,3:])
    interior = [i for i,label in enumerate(labels) if label not in ("a","s")]
    print("interior max absolute jumps through four",np.nanmax(abs(j[interior,:,:5]),axis=(0,1)))
    print("max abs direct vs knot identity",np.nanmax(abs(all_diff[ci])))
    for region,select in [
        ("last four hard",np.arange(4)),
        ("shell 705:719",[labels.index(str(i)) for i in range(705,720)]),
        ("shell 705:717",[labels.index(str(i)) for i in range(705,718)]),
        ("shell 718:719 + extras",[labels.index(k) for k in ("718","719","m1","m2")]),
    ]:
        if not np.isfinite(j[select]).any():
            continue
        v = abs(j[select,:,5])
        print(region,"abs median",np.nanmedian(v,axis=0),"max",np.nanmax(v,axis=0))
jumps = all_sides[:,:,1]-all_sides[:,:,0]
np.savez(root/"jets.npz", cases=cases, labels=labels, radii=[r for _,r in points],
         directions=rays, sides=all_sides, jumps=jumps, identity_residual=all_diff)
with (root/"knots.csv").open("w",newline="") as f:
    out = csv.writer(f)
    out.writerow(["knot","r_bohr","ray",*[f"{case}_J5" for case in cases]])
    for i,(label,(_,r)) in enumerate(zip(labels,points)):
        for j,ray in enumerate(("bond","antibond","generic")):
            values = [0. if label in ("m1","m2") and not case.endswith("4")
                      else jumps[ci,i,j,5] for ci,case in enumerate(cases)]
            out.writerow([label,r,ray,*["" if np.isnan(v) else v for v in values]])
