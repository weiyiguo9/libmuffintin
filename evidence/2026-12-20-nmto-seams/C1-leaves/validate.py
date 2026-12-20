"""Single-box comparison only. No adaptive projection, gate quadrature or global score."""
from dataclasses import replace
from math import comb, factorial
from time import perf_counter

import numpy as np
from mpi4py import MPI
from scipy.optimize import brentq
from scipy.stats import qmc

from bdmk_fixture import load_diamond
from pymuffintin.mto.usw import real_spherical_harmonics
from transfer import L, M, NODES, OUT, RADII, SITES, cube, cuts, residual, unit_samples

CASES = [(4, (2, 1, 1)), (4, (3, 0, 0)), (4, (1, 1, 13)), (4, (0, 1, 4)),
         (5, (7, 3, 30)), (6, (13, 0, 0)), (6, (16, 0, 0))]
WITNESSES = {
    (2, 1, 1): [[.992193524825341, .7923275555250969, .6214667446529798],
                [1.1093088152623594, .7202238199564395, .4549132512234013]],
    (3, 0, 0): [[1.3628788257313715, .013528226873114613, .004569899411512545]],
}


def free_jet(r, l, energy, value, slope):
    """Ordinary derivatives of f from y = r f, y'' = Q y."""
    f = [value, slope]
    y = [r*value, value + r*slope]
    q = [l*(l+1)/r**2 - 2*energy] + [
        (-1)**j * factorial(j+1)*l*(l+1)/r**(j+2) for j in range(1, 4)]
    for n in range(4):
        y.append(sum(comb(n, j)*q[j]*y[n-j] for j in range(n+1)))
        f.append((y[-1] - (n+2)*f[-1])/r)
    return np.stack(f[3:])


def orbital_rows(ev):
    """Out minus in; angular functions and lattice phases applied later."""
    a, s = RADII
    e = ev.interstitial_energies
    ref = ev.periodic_samples[0][0].geometry.reference_energy
    lag = ev.results[0].lagrange_matrices
    kink = np.linalg.inv(ev.results[0].green)
    layer = -2/a**2 * np.stack([v.boundary_inverse for v in ev.periodic_samples[0]])
    reg = 2/a**2 * kink - layer
    nc = len(ev.channels)
    rows = np.empty((2, 3, len(SITES), nc, len(SITES)*nc), complex)
    for site in range(len(SITES)):
        for c, channel in enumerate(ev.channels):
            j = site*nc+c
            radial = ev.radial_samples[site, channel.l]
            u = radial.large_interpolant
            p = free_jet(a, channel.l, e, 0., 1.)
            pref = free_jet(a, channel.l, ref, 0., 1.)
            hard = (p[:, :, None]*reg[:, j] + pref[:, None, None]*layer[:, j])
            knot = radial.regional_radii[-1]
            fifth = u(np.nextafter(knot, np.inf), nu=5) - u(np.nextafter(knot, -np.inf), nu=5)
            hard[2, :, j] += fifth / radial.boundary_values
            rows[0, :, site, c] = np.einsum("meb,ebd->md", hard, lag)
            edge = radial.mesh_radii[-1]
            free = free_jet(s, channel.l, e, u(edge), u(edge, nu=1))
            shell = free - np.stack([u(edge, nu=m) for m in M])
            rows[1, :, site, c] = (shell / radial.boundary_values) @ lag[:, j]
    return rows


def anchor(d, r):
    """In box widths, the sphere point closest to the centre, by clipped scaling."""
    center = d/2
    def point(t):
        return np.clip(t*center, center-.5, center+.5)
    t = brentq(lambda x: np.linalg.norm(point(x))-r, 0., 2.)
    return point(t)/r


def local_jump(ev, P, rows, site, j, direction, ops):
    rot = ev.symmetry.rotations[ops]
    frac = (rot @ SITES[site]) + ev.symmetry.translations[ops]
    dr = frac[:, None] - SITES
    ids = np.argmin(np.linalg.norm(dr - np.rint(dr), axis=2), axis=1)
    rays = rot @ direction
    y = real_spherical_harmonics(rays, ev.channels)
    delta = np.einsum("pc,mpcb->mpb", y, rows[j][:, ids])

    # A centred second difference of a C2 orbital includes h*[psi''']/6.
    step = .001
    x = SITES[ids]*L + rays*(RADII[j] + step*np.array([-1, 0, 1])[:, None, None])
    wrapped = x % L
    psi = ev.basis_values(wrapped.reshape(-1, 3), 0)[0].reshape(3, len(ops), -1)
    psi *= np.exp(1j*((x - wrapped) @ ev.k_cartesian[0]))[..., None]
    lo, val, hi = psi
    first = (hi-lo)/(2*step)
    second = ((hi-val) + (lo-val))/step**2 - step*delta[0]/6
    jet = [val, first, second]
    dp = delta @ P[0]
    return 2*ev.k_weights[0]*np.array([
        sum(comb(m, k)*np.sum(dp[k-3]*jet[m-k].conj()).real for k in range(3, m+1))
        for m in M])


def stats(e, h):
    return np.array([np.max(abs(e)), np.sqrt(np.mean(e[:1024]**2)*h**3)])


def main():
    comm = MPI.COMM_WORLD
    rank = comm.rank
    ev, P = load_diamond()
    all_ops = np.unique(ev.symmetry_operation_indices)
    ops = all_ops[rank::comm.size]
    local_ev = replace(ev, symmetry_operation_indices=ops)
    rows = orbital_rows(ev)
    sobol = qmc.Sobol(3, scramble=True, seed=817).random_base2(10)
    extras = cube(np.array([.002, .5, .998])).reshape(-1, 3)
    if rank == 0:
        print("ranks / total operations / k weights", comm.size, len(all_ops), ev.k_weights)
        print("stats order = sampled absolute peak, volume L2; ratio = predicted/direct")
    for level, ijk in CASES:
        start = perf_counter()
        h = L/2**level
        old = np.array(WITNESSES.get(ijk, [])).reshape(-1, 3)/h - ijk
        probes = np.vstack((sobol, extras, old))
        local = np.vstack((NODES, probes))
        seams = cuts(level, np.array([ijk]))
        factors, amps = [], []
        if rank == 0:
            print(f"\nL{level} {ijk}  cuts={len(seams)} points={len(local)}")
        for _, site, j, *offset in seams:
            d = np.array(offset)
            ray = anchor(d, RADII[j]/h)
            partial = local_jump(ev, P, rows, site, j, ray, ops)
            jump = comm.allreduce(partial) / len(all_ops)
            unit = np.stack([residual(unit_samples(local, d, RADII[j], h, m), probes) for m in M])
            amps.append(jump)
            factors.append(unit)
            if rank == 0:
                print(f" site={site} R={RADII[j]:g} ray={ray} J345={jump}")
                print("  individual peak,L2 (not added in norm)", [stats(v, h).tolist() for v in jump[:,None]*unit])
                if ijk == (2, 1, 1) and site == j == 0:
                    print("  historical coordinate control (gate.log then gate-fix.log):")
                    print("  r", np.linalg.norm((ijk+old)*h, axis=1), "cubic factors", unit[0,-2:])
                    print("  predictions with old J3=-0.95048517", -.95048517*unit[0,-2:])
        prediction = np.einsum("im,imp->p", amps, factors)
        if rank == 0:
            print(" signed sum stats", stats(prediction, h))
        values = local_ev.density((ijk+local)*h, P)*len(ops)
        total = comm.reduce(values, root=0)
        if rank == 0:
            density = total/len(all_ops)
            actual = residual(density, probes)
            p, q = stats(prediction, h), stats(actual, h)
            print(" direct stats", q, "ratio", p/q, "elapsed_s", round(perf_counter()-start, 2))
            worst = np.argmax(abs(actual))
            print(" direct peak local", probes[worst], "direct,pred", actual[worst], prediction[worst])
            if len(old):
                print(" witnesses direct", actual[-len(old):], "pred", prediction[-len(old):])
            np.savez_compressed(OUT/("L%d_%d_%d_%d.npz"%(level, *ijk)), probes=probes,
                                density=density, actual=actual, prediction=prediction,
                                cuts=seams, jumps=amps, unit_residuals=factors)


if __name__ == "__main__":
    main()
