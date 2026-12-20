"""Resolve the C1 vs C1b projected shell control, including the last-node transfer."""
from pathlib import Path
import numpy as np
from seams import ROOT as C1, diamond
from pymuffintin.mto.usw import real_spherical_harmonics
root = Path(__file__).parent
model = diamond()
ev = model.ev
traces = np.load(C1/"traces.npz")
d = traces["directions"][:3]
op = ev._symmetry_operations()
rot = np.linalg.inv(ev.symmetry.rotations[op]).transpose(0,2,1)
centers = np.einsum("oi,oij->oj",-ev.symmetry.translations[op],rot) % 1.
diff = centers[:,None]-ev.site_fractional
sites = np.argmin(np.linalg.norm(diff-np.rint(diff),axis=2),axis=1)
rays = d @ rot
x = centers[:,None] @ ev.direct_lattice + ev.potential_sphere_radii[0]*rays
wrapped = x % ev.direct_lattice[0,0]
phase = np.exp(1j*((wrapped-x) @ ev.k_cartesian[0]))
Y = real_spherical_harmonics(rays.reshape(-1,3),ev.channels).reshape(*rays.shape[:2],4)
psi = ev.basis_values(wrapped.reshape(-1,3),0)[0].reshape(*phase.shape,32)
ids,ds,points,shift = model.orbit(0,d,"s")
print("max abs deltas site/direction/chart center/point/phase")
print(abs(ids.reshape(3,-1).T-sites[:,None]).max(),abs(ds.reshape(3,-1,3).transpose(1,0,2)-rays).max(),
      abs(centers-ev.site_fractional[sites]).max(),abs(points.reshape(3,-1,3).transpose(1,0,2)-wrapped).max(),
      abs(np.exp(1j*(shift@model.g.k)).reshape(3,-1).T-phase).max())
samples = np.load(root/"control.npz")
rows = np.load(C1/"outer_third.npy").reshape(8,2,3,3)
last = 2090487.2634190056*(samples["raw"]-samples["ode_poly"])[...,-2]
rows = np.concatenate((rows,last[:,:,None,:]),axis=2)
proj = np.stack([rows[site,c.l] @ model.lag[:,4*site+j] for site in range(8)
                 for j,c in enumerate(ev.channels)]).reshape(8,4,4,32)
terms = np.einsum("odc,ocjb,od->odjb",Y,proj[sites],phase)
print("C1 method (stored, ideal, free, last-node)")
print(2*np.einsum("odjb,odb->odj",terms@model.P,psi.conj()).real.mean(axis=0))
raw = ev.basis_values(points,0)[0]
angles = real_spherical_harmonics(ds,ev.channels)*np.exp(1j*(shift@model.g.k))[:,None]
direct = np.einsum("pc,mpce,epcb->mpb",angles,rows.transpose(2,0,1,3)[:,ids][:,:,[0,1,1,1]],
                   model.lag.reshape(3,8,4,32)[:,ids])
print("max abs orbital and jump differences",
      abs(raw.reshape(3,-1,32).transpose(1,0,2)-psi).max(),
      abs(direct.reshape(4,3,-1,32).transpose(2,1,0,3)-terms).max())
print("direct production orbit (stored, ideal, free, last-node)")
print(2*((direct@model.P)*raw.conj()).sum(axis=-1).real.reshape(4,3,-1).mean(axis=2).T)
print("C1 original measured jump",traces["s_observed"][:3,0])
