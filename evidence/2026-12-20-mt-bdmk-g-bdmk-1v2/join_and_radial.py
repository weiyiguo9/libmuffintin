"""Local analytic jumps and radial scales. No field, adaptive projection or gate norm."""
from math import pi
import numpy as np
from scipy.optimize import brentq
from bdmk_fixture import load_diamond
from pymuffintin.mto.usw import real_spherical_harmonics

ev,P=load_diamond()
L=ev.direct_lattice[0,0]
nsite=len(ev.site_fractional)
a=ev.muffin_tin_radii[0]
s=ev.potential_sphere_radii[0]
nc=len(ev.channels)
n=nc*nsite
lag=ev.results[0].lagrange_matrices
energies=ev.interstitial_energies
ref=ev.periodic_samples[0][0].geometry.reference_energy
print("energies and reference",energies, ref)
K=np.linalg.inv(ev.results[0].green)
invB=np.stack([sample.boundary_inverse for sample in ev.periodic_samples[0]])
J=-2/a**2 * invB
print("max matrix kink moments",
      abs((K@lag).sum(axis=0)).max(),abs((energies[:,None,None]*(K@lag)).sum(axis=0)).max())
ja=2*((energies-ref)[:,None,None]*(J@lag)).sum(axis=0)
js=np.empty_like(ja)
roots=[]
rvals=np.array([ev.radial_samples[0,0].mesh_radii[0],.05,.10,.20,.28,.30,.35,.40,.45,.50,.6,.75,1.])
mean=np.zeros((2,len(rvals)))
slope=0.
for i in range(nsite):
    for m,c in enumerate(ev.channels):
        l=c.l
        j=i*nc+m
        z=ev.radial_samples[i,l]
        u=z.large_interpolant
        A=l*(l+1)
        third=((6+A)/s**2-2*energies)*u(s,nu=1)+(4*energies/s-4*A/s**3)*u(s)
        js[j]=((third-u(s,nu=3))/z.boundary_values)@lag[:,j,:]
        # Ideal angular average of only the local active harmonics:
        # omit the smooth background and all cross terms with that background.
        B=lag[:,j,:]/z.boundary_values[:,None]
        w=u(rvals).T @ B
        mean[l]+=np.einsum("ij,ij->i",w@P[0],w.conj()).real/(4*pi*nsite)
        if l==0:
            slope+=2*np.real((u(rvals[0],nu=1)@B)@P[0]@w[0].conj())/(4*pi*nsite)
            for k,row in enumerate(z.large):
                j0=np.flatnonzero((row[:-1]*row[1:]<0)&(z.mesh_radii[:-1]<1.0))
                roots.extend(brentq(lambda r:u(r)[k],*z.mesh_radii[t:t+2]) for t in j0)
print("s zero count, range, median", len(roots),min(roots),max(roots),np.median(roots))
print("on-site s density slope at rmin",slope)
print("r, on-site s, on-site p trace")
for r,m0,m1 in zip(rvals,*mean): print("%.9g %.9g %.9g"%(r,m0,m1))

# Analytic derivative jumps at exact radii for the three admission rays
# and the directions of previously printed hard-surface discrepancies.
rot=ev.symmetry.rotations
targets=ev.symmetry.translations % 1.
delta=targets[:,None,:]-ev.site_fractional
site=np.argmin(np.linalg.norm(delta-np.rint(delta),axis=2),axis=1)
center=ev.site_fractional[site]*L
directions=np.array([[1.,1.,1.],[-1.,-1.,-1.],[1.,2.,3.],
  [.992193524825341,.7923275555250969,.6214667446529798],
  [1.3628788257313715,.013528226873114613,.004569899411512545],
  [1.3629221538849765,.009260695124900648,-.00018029205449304988]])
d=directions/np.linalg.norm(directions,axis=1)[:,None]
rays=d@rot.transpose(0,2,1)
Y=real_spherical_harmonics(rays.reshape(-1,3),ev.channels).reshape(len(rot),len(d),nc)
jumps=[]
for R,rows in [(a,ja),(s,js)]:
    x=center[:,None,:]+R*rays
    wrapped=x%L
    phase=np.exp(1j*((wrapped-x)@ev.k_cartesian[0]))
    dj=np.einsum('mic,mcb->mib',Y,rows.reshape(nsite,nc,n)[site])*phase[...,None]
    u=ev.basis_values(wrapped.reshape(-1,3),0)[0].reshape(dj.shape)
    dn3=2*np.einsum("mib,mib->mi",dj@P[0],u.conj()).real.mean(axis=0)
    jumps.append(dn3)
    print("R, analytic density third derivative jump (bond,antibond,generic,35,36,565)",R,dn3)

# A truncated cubic with those angular jump amplitudes, not the evaluator.
# Compute the scalar transfer to the same three logged displacements at p=12.
p=12
theta=pi*(np.arange(p)+.5)/p
t=(1-np.cos(theta))/2
bw=(-1.)**np.arange(p)*np.sin(theta)
h=L/16
for ray,x in enumerate(directions[3:],3):
    start=np.floor(x/h)*h
    v=bw[None,:]/((x-start)[:,None]/h-t)
    v/=v.sum(axis=1)[:,None]
    box=np.stack(np.meshgrid(t,t,t,indexing="ij"),axis=-1)*h+start
    q=np.maximum(np.linalg.norm(box,axis=-1)-a,0.)**3
    point=max(np.linalg.norm(x)-a,0.)**3
    transfer=(np.einsum("ijk,i,j,k",q,*v)-point)/6
    print("truncated-cubic factor and signed prediction",ray,transfer,transfer*jumps[0][ray])
