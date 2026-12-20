"""C1b: attribute the outer radial residual on the C1 eight-carbon field."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline
from bdmk_fixture import ARCHIVE
from pymuffintin.mto.usw import real_spherical_harmonics
from seams import diamond, ROOT as C1, FACT, free_jet

root = Path(__file__).parent
model = diamond()
ev = model.ev
well = np.load(C1/"potential.npz")
traces = np.load(C1/"traces.npz")
E = ev.interstitial_energies
r = ev.radial_samples[0,0].continuation.radii
a, s = r[[0,-1]]
# Index the normalized waves by (site, l, energy); solve all as one array.
shape = (8,2,3)
ell = np.array([0,2])[:,None]
with np.load(ARCHIVE) as archive:
    end = np.array([[archive[f"radial.{site}.{l}.outer_derivatives"]
                     for l in (0,1)] for site in range(8)])
radials = [ev.radial_samples[site,l] for site in range(8) for l in (0,1)]
b = np.stack([z.boundary_values for z in radials]).reshape(shape)
stored = np.stack([z.large[:,-17:] for z in radials]).reshape(*shape,17)/b[...,None]
outer = end/b[...,None]
u, du, ddu = stored[...,-1], outer[...,0], outer[...,1]
jet = free_jet(s, E, np.arange(2)[:,None], u, du)
inside = np.array([[z.large_interpolant(a, nu=k) for k in (1,2)]
                   for z in radials]).transpose(0,2,1).reshape(*shape,2)/b[...,None]
# The Taylor coefficients reconstruct the degree-seven tail, not an interpolation
# through sampled values. Its outer pin is zero. Use kinetic E throughout.
coef = well["tail_at_a"]/np.array([1,1,2,6,24,120,720,5040])
def tail(x):
    if x == s:
        return np.zeros((8,1,1))
    return np.polynomial.polynomial.polyval(x-a,coef.T)[:,None,None]

def matrix(x,v):
    A = np.empty((*shape,2,2))
    A[...,0,0], A[...,0,1] = 1/x, 2
    A[...,1,0], A[...,1,1] = ell/(2*x*x)+v-E, -1/x
    return A

def step(x,z,v):
    # Forward transition on both columns of the identity. Invert below:
    # RK4 stepping with negative h is NOT the inverse of native RK4.
    h = z-x
    L, M, R = matrix(x,tail(x)), matrix((x+z)/2,v), matrix(z,tail(z))
    I = np.eye(2)
    k1 = L
    k2 = M @ (I+h/2*k1)
    k3 = M @ (I+h/2*k2)
    k4 = R @ (I+h*k3)
    return I+h/6*(k1+2*k2+2*k3+k4)

def integrate():
    # P=ru, Q=ru'/2; normalized by stored b. Two inverse RK maps
    # and two accurate ODE controls, each with identical terminal state.
    ends = np.stack((s*u, s*du/2),axis=-1)
    states = {name:np.empty((17,*shape,2)) for name in
              ("rk_rv","rk_poly","ode_rv","ode_poly")}
    for path in states.values():
        path[-1] = ends
    mid = []
    for j in reversed(range(16)):
        x,z = r[j:j+2]
        h = z-x
        vl,vr = tail(x),tail(z)
        vm = (x*vl+z*vr)/(x+z)
        vp = tail((x+z)/2)
        mid.append(np.stack((vm[:,0,0],vp[:,0,0])))
        for name, value in (("rk_rv",vm), ("rk_poly",vp)):
            path = states[name]
            path[j] = np.linalg.solve(step(x,z,value),path[j+1,...,None])[...,0]
        def rhs(t,y):
            linear = ((z-t)*x*vl+(t-x)*z*vr)/(h*t)
            A = np.stack((matrix(t,linear),matrix(t,tail(t))))
            return (A @ y.reshape(2,*shape,2,1)).ravel()
        initial = np.stack([states[name][j+1] for name in ("ode_rv","ode_poly")])
        sol = solve_ivp(rhs, (z,x), initial.ravel(), method="DOP853",
                        max_step=h/4, rtol=1e-12, atol=1e-14)
        if not sol.success:
            raise RuntimeError(sol.message)
        states["ode_rv"][j],states["ode_poly"][j] = sol.y[:,-1].reshape(2,*shape,2)
    return states,np.stack(mid[::-1])

paths, mid = integrate()
waves = {name:path[...,0].transpose(1,2,3,0)/r for name,path in paths.items()}
waves["stored"] = stored
state_a = paths["ode_poly"][0]
ua, dua = state_a[...,0]/a, 2*state_a[...,1]/a
control_left = np.stack((dua,(ell/a**2+2*(tail(a)-E))*ua-2*dua/a),axis=-1)
print("radii",r)
print("penultimate rV vs true midpoint relative to V0 (site 0)",mid[-1,:,0],
      "delta",mid[-1,0,0]-mid[-1,1,0])
print("max midpoint |delta V| over sites by interval",abs(mid[:,0]-mid[:,1]).max(axis=1))
print("terminal free curvature minus clamp max",abs(jet[2]-ddu).max())
print("endpoint continuation minus native value/slope (max abs normalized)")
from seams import waves as free_waves
errors = []
for z in radials:
    cont = z.continuation
    wave = []
    for i,e in enumerate(E):
        j,h = free_waves(s,e,cont.l,1)
        A,B = cont.coefficients[i]
        wave.append((A*j+B*h)[:,0]/z.boundary_values[i])
    errors.append(wave)
print(abs(np.array(errors).reshape(*shape,2)-np.stack((u,du),axis=-1)).max(axis=(0,1,2)))

diffs = {
    "archive - inverse native map": stored-waves["rk_rv"],
    "RV midpoint at RK4 fixed": waves["rk_rv"]-waves["rk_poly"],
    "RK4 on polynomial": waves["rk_poly"]-waves["ode_poly"],
    "RK4 on linear RV": waves["rk_rv"]-waves["ode_rv"],
    "linear RV at accurate integration": waves["ode_rv"]-waves["ode_poly"],
    "all sample mismatch": stored-waves["ode_poly"],
}
print("normalized by u0(a); rows are site 0 l=0,1; columns are energies")
for name,err in diffs.items():
    print(name, "max last-interior, max whole shell",abs(err[...,-2]).max(),abs(err).max())
    print(err[0,...,-2])
print("last-panel endpoint state inferred from stored last pair and native forward map")
x = r[-2]
T = step(x,s,(x*tail(x)+s*tail(s))/(x+s))
p0 = x*stored[...,-2]
q0 = (s*u-T[...,0,0]*p0)/T[...,0,1]
slope = 2*(T[...,1,0]*p0+T[...,1,1]*q0)/s
print("max abs normalized inferred vs supplied slope",abs(slope-du).max())
print("C1 fit recovered from seven-degree Taylor data at a; V0",well["V0"])

# A restricted global quintic is the unique clamped spline on [a,s]
# given its actual first two derivatives at a. Isolate the contribution
# from changing each group of values/jets with the linear spline map.
def end_high(values,left,right):
    def bc(x):
        return [(1,x[...,0]),(2,x[...,1])]
    spl = make_interp_spline(r,values,axis=-1,k=5,bc_type=(bc(left),bc(right)))
    return np.stack([spl.derivative(m)(s) for m in (3,4,5)])
zero = np.zeros_like(inside)
parts = {name:-end_high(err,zero,zero) for name,err in diffs.items()}
parts["left slope/curvature"] = -end_high(np.zeros_like(stored),inside-control_left,zero)
parts["right curvature"] = -end_high(np.zeros_like(stored),zero,outer-np.moveaxis(jet[1:3],0,-1))
parts["ideal interpolation residual"] = jet[3:]-end_high(
    waves["ode_poly"],control_left,np.moveaxis(jet[1:3],0,-1))
parts["ideal interpolation residual"][2] -= 2*well["dv"][:,1,None,None]*u

# Density transfer uses the same fixed common jets (including overlap)
# as C1. The two alternative splits of the samples are not additive.
rays = traces["directions"][:3]
ids,d,points,shift = model.orbit(0,rays,"s")
Y = real_spherical_harmonics(d,ev.channels)*np.exp(1j*(shift@model.g.k))[:,None]
common = model.background(points,d,ids,shift,2)+np.einsum(
    "pc,pmcb->mpb",Y,model.local["s"][0][ids,1,:3])
def density(rows):
    orb = np.einsum("pc,mpce,epcb->mpb",Y,rows[:,ids][:,:,[0,1,1,1]],
                    model.lag.reshape(3,8,4,32)[:,ids])
    cross = 2*((orb @ model.P)[:,None]*common.conj()[None]).sum(axis=-1).real
    return np.stack((cross[0,0],cross[1,0]+4*cross[0,1],
                     cross[2,0]+5*cross[1,1]+10*cross[0,2])).reshape(3,3,-1).mean(axis=-1).T
projected = {name:density(val) for name,val in parts.items()}
print("signed density contributions to radial residual; rows bond, antibond, generic; m=3,4,5")
for key,values in projected.items():
    print(key,"\n",values)
net = sum(projected[key] for key in ("all sample mismatch","left slope/curvature",
                                    "right curvature","ideal interpolation residual"))
print("C1 radial column\n",traces["s_radial"][:3])
print("sum minus C1 radial\n",net-traces["s_radial"][:3])
np.savez(root/"control.npz", r=r, raw=stored, b=b, left=inside, right=outer,
         free_jet=jet, accurate_left=control_left, midpoint=mid,
         **{key:value for key,value in waves.items() if key!="stored"})
np.savez(root/"attribution.npz",**projected)
