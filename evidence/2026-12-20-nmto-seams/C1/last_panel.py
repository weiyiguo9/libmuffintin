"""How much of the s third jump is from the final interior sample alone?

Not a solve or a new spline choice. Expand the shell ODE one panel from
the archived Cauchy data; transfer the sampled-value discrepancy through
the *existing* clamped interpolation linear functional, holding all other
data fixed. Also contract the two shell-only controls from prepare.py.
"""
from math import factorial
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import make_interp_spline
from bdmk_fixture import load_diamond
from pymuffintin.mto.usw import real_spherical_harmonics

root = Path(__file__).parent
ev, P = load_diamond()
tail = np.load(root/"potential.npz")["tail_at_a"]
controls = np.load(root/"outer_third.npy")
r = ev.radial_samples[0,0].mesh_radii
a, s = r[-17], r[-1]
step = r[-2]-s
cardinal = np.zeros_like(r)
cardinal[-2] = 1.
bc = [(1, 0.), (2, 0.)]
weight = -make_interp_spline(r, cardinal, k=5, bc_type=(bc,bc))(s, 3)
print("s-h, h, d[(u0'''-u_spline''')]/du(s-h)", r[-2], -step, weight)
rows, errors = {}, []
for i, ((site,l), z) in enumerate(ev.radial_samples.items()):
    # Q(s+t), y=(s+t)u, y''=Q y. Taylor coefficients, not derivatives.
    v = Polynomial(tail[site]/[factorial(j) for j in range(8)])(Polynomial([s-a,1.]))
    Q = [(-1)**j*(j+1)*l*(l+1)/s**(j+2) + (2*v.coef[j] if 3 <= j <= 7 else 0.)
         for j in range(15)]
    Q[0] -= 2*ev.interstitial_energies
    y = [s*z.large[:,-1], z.large[:,-1]+s*z.large_interpolant(s, 1)]
    for n in range(15):
        y.append(sum(Q[j]*y[n-j] for j in range(n+1))/((n+2)*(n+1)))
    implied = sum(c*step**j for j,c in enumerate(y))/r[-2]
    delta = (z.large[:,-2]-implied)/z.boundary_values
    errors.append(delta)
    rows[site,l] = np.vstack([controls[i,1:], weight*delta])
    if site == 0:
        print("l",l,"normalized last-sample discrepancy",delta,
              "normalized |last Taylor term|",abs(y[-1]*step**16/r[-2]/z.boundary_values))
        print("transfer",weight*delta)
print("max absolute normalized last-sample discrepancy",np.max(np.abs(errors)))
lag = ev.results[0].lagrange_matrices
proj = np.stack([rows[site,c.l] @ lag[:,4*site+j] for site in range(8)
                 for j,c in enumerate(ev.channels)]).reshape(8,4,3,32)
traces = np.load(root/"traces.npz")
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
terms = np.einsum("odc,ocjb,od->odjb",Y,proj[sites],phase)
psi = ev.basis_values(wrapped.reshape(-1,3),0)[0].reshape(*phase.shape,32)
contributions = 2*np.einsum("odjb,odb->odj",terms@P[0],psi.conj()).real.mean(axis=0)
print("rows bond / antibond / generic; columns actual, ideal shell, free, last-node only, actual - ideal - last-node")
actual = traces["s_observed"][:3,0]
print(np.column_stack([actual,contributions,actual-contributions[:,0]-contributions[:,2]]))
