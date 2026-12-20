"""Recover the model jets omitted from diamond.npz; no band or tree solve."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline
import libmuffintin as mt
from bdmk_fixture import ARCHIVE, load_diamond
from nmto_cubic import cubic_diamond_input
from pymuffintin.mto import potential
from pymuffintin.mto._radial_spline import clamped_radial_spline

root = Path(__file__).parent
print("fixture", ARCHIVE, sha256(ARCHIVE.read_bytes()).hexdigest())
native = Path(mt.__file__).parent / "_native.abi3.so"
print("native", native, sha256(native.read_bytes()).hexdigest())
ev, _ = load_diamond()
problem = cubic_diamond_input()
field = potential.build_nmto_potential(
    mt, problem.initial_density, problem.settings.xc,
    angular_order=problem.settings.xc_angular_order,
)
ref, radials, _, _, samples = potential.sample_nmto_radials(
    mt, field, problem.radial_equations, ev.energies, ev.channels,
    ev.direct_lattice, ev.site_fractional, ev.muffin_tin_radii,
    problem.settings.matrix_angular_order, omt_radii=ev.potential_sphere_radii,
)
print("V0", ref.constant, "max free-energy difference",
      abs(ev.energies-ref.constant-ev.interstitial_energies).max())
print("max abs large-sample difference from fixture",
      max(abs(r.large-ev.radial_samples[key].large).max() for key, r in radials.items()))
print("site, S'''(a-), v'''(a+), v'''(s-), delta V'''(a), delta V'''(s)")
dv = []
jets = []
for site, tail in enumerate(ref.shell_splines):
    r = samples.field.radii[site]
    # Doc 01 MT interpolation convention; native solver gets a nodal well.
    inner = clamped_radial_spline(r, samples.field.spherical[site])
    a, s = ref.shell_knots[site][[0, -1]]
    left, right, outer = inner(r[-1], 3), tail(a, 3), tail(s, 3)
    dv.append([right-left, -outer])
    print(site, *map(float, (left, right, outer, *dv[-1])))
    jets.append([tail(a, i) for i in range(8)])
np.savez(root/"potential.npz", dv=dv, tail_at_a=jets, V0=ref.constant)

# Local diagnostic: integrate backwards on [a,s] from the recorded value/slope.
# Hold that data fixed, compare clamped quintics through the resulting 17
# values with and without the shell. Endpoint matching at a is local here.
def defect(z, tail):
    r = z.continuation.radii
    ell = z.continuation.l
    E = ev.interstitial_energies
    value = z.large[:, -1]
    slope = z.large_interpolant(r[-1], 1)
    def rhs(x, y):
        Q = ell*(ell+1)/x**2 - 2*E
        if tail is not None:
            Q = Q + 2*tail(x)
        return np.r_[y[3:], Q*y[:3] - 2*y[3:]/x]
    result = solve_ivp(rhs, (r[-1], r[0]), np.r_[value, slope], method="DOP853",
                       t_eval=r[::-1], max_step=(r[-1]-r[0])/64, atol=1e-14, rtol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    y = result.y[:, ::-1]
    def bc(i):
        return [(1, y[3:, i]), (2, rhs(r[i], y[:, i])[3:])]
    fit = make_interp_spline(r, y[:3], k=5, axis=-1, bc_type=(bc(0), bc(-1)))
    return (free3-fit(r[-1], 3))/z.boundary_values

rows = []
for (site, ell), z in ev.radial_samples.items():
    r = z.mesh_radii[-1]
    u = z.large_interpolant
    L = ell*(ell+1)
    E = ev.interstitial_energies
    free3 = ((L+6)/r**2-2*E)*u(r, 1)+(4*E/r-4*L/r**3)*u(r)
    rows.append([(free3-u(r, 3))/z.boundary_values,
                 defect(z, ref.shell_splines[site]), defect(z, None)])
rows = np.array(rows)
print("s normalized radial third jumps before L: fixture, shell-only ODE + quintic, free + quintic")
print("site 0 (l, case, node)\n", rows[:2])
print("all sites max abs by case", abs(rows).max(axis=(0, 2)))
print("max abs fixture minus shell-only", abs(rows[:, 0]-rows[:, 1]).max())
np.save(root/"outer_third.npy", rows)
