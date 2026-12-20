"""Signed site traces for the eight-C diamond archive. See README.md for use."""
from functools import cache
from math import comb, factorial, pi
from pathlib import Path

import numpy as np
from bdmk_fixture import load_diamond
from pymuffintin.mto.usw import real_spherical_harmonics

ROOT = Path(__file__).parent
KEYS = ("fourier", "radial", "basis", "potential")
FACT = np.array([factorial(i) for i in range(7)])
C0, C1 = (4*pi)**-.5, (3/(4*pi))**.5


def over_r(f, r):
    """Ordinary derivatives of f(r)/r, derivative index first."""
    z = np.empty_like(f)
    z[0] = f[0]/r
    for m in range(1, len(f)):
        z[m] = (f[m]-m*z[m-1])/r
    return z


def waves(r, e, l, order):
    """Elementary s,p functions differentiated directly (not kink identities)."""
    q = np.sqrt(complex(-2*e))
    m = np.arange(order+1)[:, None]
    plus, minus = q**m*np.exp(q*r), (-q)**m*np.exp(-q*r)
    cosh = (plus+minus)/2
    j = over_r((plus-minus)/(2*q), r)
    h = -over_r(minus if e < 0 else cosh, r)
    if l == 1:
        h = over_r(h, r) + (q*h if e < 0 else -2*e*j)
        j = over_r(cosh-j, r)/q**2
    return j.real, h.real


def free_jet(r, e, l, u, du):
    """Differentiate y''=Qy for y=r*u, using endpoint value and derivative."""
    y = [r*u, u+r*du]
    for n in range(4):
        y.append(sum(comb(n,j)*((-1)**j*factorial(j+1)*l*(l+1)/r**(j+2)
                                - (2*e if j == 0 else 0))*y[n-j] for j in range(n+1)))
    return over_r(np.stack(y), r)


def p(r, e, l):
    L = l*(l+1)
    q, dq, ddq = L/r**2-2*e, -2*L/r**3, 6*L/r**4
    return np.array([q+6/r**2, 2*dq-4*q/r-24/r**3,
                     q*q+3*ddq-10*dq/r+20*q/r**2+120/r**4])


def compose(f, r, dot, l):
    """Ray derivatives of f(|x+t*d|)/|x+t*d|^l; dot=x.d."""
    if l:
        f = over_r(f, r)
    h = [f[0]]
    for j in range(1, len(f)):
        f = over_r(f[1:], r)
        h.append(f[0])
    return along(h, dot, len(h)-1)


def along(h, dot, order):
    # Variable |x+t*d|^2/2 has increment dot*t + t^2/2.
    return np.stack([sum(FACT[m]/(FACT[m-2*b]*FACT[b]*2**b)*dot**(m-2*b)*h[m-b]
                         for b in range(m//2+1)) for m in range(order+1)])


def sp(s, p_wave, xyz, d):
    """Solid harmonics times radial s and p/r jets, fixture order s,y,z,x."""
    result = np.empty((*s.shape, 4))
    result[..., 0] = C0*s
    result[..., 1:] = C1*p_wave[..., None]*xyz[..., [1, 2, 0]]
    n = np.arange(1, len(s)).reshape((-1,)+(1,)*s.ndim)
    result[1:, ..., 1:] += C1*n*p_wave[:-1, ..., None]*d[..., [1, 2, 0]]
    return result


def neighbour(ev, site, disp, d, order, hard):
    """Other-centre augmentation and, inside a, the reference layer replacement."""
    r = np.linalg.norm(disp, axis=1)
    dot = (disp*d).sum(axis=1)
    g = ev.periodic_samples[0][0].geometry
    a = ev.muffin_tin_radii[site]
    aug, replace = [], []
    for l in (0, 1):
        z = ev.radial_samples[site, l]
        u = np.stack([z.large_interpolant(r, nu=m) for m in range(order+1)])
        for i, e in enumerate(ev.interstitial_energies):
            j, h = waves(r, e, l, order)
            if hard:
                u[:, i] = u[:, i]/z.boundary_values[i]-j/waves(a, e, l, 0)[0][0, 0]
            else:
                A, B = z.continuation.coefficients[i]
                u[:, i] = (u[:, i]-A*j-B*h)/z.boundary_values[i]
        aug.append(compose(u, r, dot, l))
        if hard:
            j, h = waves(r, g.reference_energy, l, order)
            col = 4*site+l
            replace.append(compose(-2*(g.reference_hankel[col]*j-g.reference_regular[col]*h),
                                   r, dot, l))
    return sp(*aug, disp, d), (sp(*replace, disp, d) if hard else None)


def own(ev, site, seam, dv, cinv, lag, dinv):
    """Two direct one-sided jets, formula rows, and independent component checks."""
    g = ev.periodic_samples[0][0].geometry
    e, star = ev.interstitial_energies, g.reference_energy
    a, s = ev.muffin_tin_radii[site], ev.potential_sphere_radii[site]
    r = a if seam == "a" else s
    shape = (6, 4, lag.shape[-1])
    layer, free, radial = (np.zeros((2, *shape), complex) for _ in range(3))
    terms = {name:np.zeros((3, *shape[1:]), complex) for name in (*KEYS, "moment_residual")}
    checks = {}
    for c, chan in enumerate(ev.channels):
        row = 4*site+c
        l = chan.l
        z = ev.radial_samples[site, l]
        b = z.boundary_values
        M = lag[:, row]
        CL = np.einsum("ei,eib->eb", cinv[:, row], lag)
        j_star, h_star = waves(r, star, l, 5)
        for side in (0, 1):
            inside = seam == "a" and side == 0
            w = -2*(g.reference_hankel[row]*j_star if inside else g.reference_regular[row]*h_star)
            layer[side, :, c] = w*CL.sum(axis=0)
            if seam == "s" and side:
                continue
            # The left quintic piece at a differs from the right in 5th derivative.
            x = np.nextafter(r, -np.inf) if inside else r
            spline = z.large_interpolant
            u = np.stack([spline.derivative(m)(x) for m in range(6)])
            radial[side, :, c] = (u/b) @ M
            for i, energy in enumerate(e):
                j, h = waves(r, energy, l, 5)
                A, B = z.continuation.coefficients[i]
                sub = j/j[0] if inside else (A*j+B*h)/b[i]
                free[side, :, c] -= sub*M[i]

        # Formula path: endpoint ODE, raw BSpline evaluation, divided differences.
        u = z.large_interpolant
        if seam == "a":
            left = np.nextafter(r, -np.inf)
            J = -2/a**2*CL
            pi_node = np.stack([p(a, v, l) for v in e], axis=1)
            exact_layer = pi_node @ J
            terms["fourier"][:, c] = (p(a, star, l)[:, None]-pi_node) @ J
            terms["moment_residual"][2, c] = -4*(e-star)**2 @ J
            terms["basis"][2, c] = 8/a**2*dinv[row]
            terms["radial"][2, c] = ((u(r, 5)-u(left, 5))/b) @ M
            checks.setdefault("layer minus node layer", []).append(
                layer[1, 3:, c]-layer[0, 3:, c]-exact_layer-terms["fourier"][:, c])
            checks.setdefault("node layer plus free", []).append(
                exact_layer+free[1, 3:, c]-free[0, 3:, c]-terms["basis"][:, c])
            represented = radial[1, 3:, c]-radial[0, 3:, c]
        else:
            cont = free_jet(r, e, l, u(r), u(r, 1))
            terms["radial"][:, c] = ((cont[3:]-np.stack([u(r, m) for m in (3,4,5)]))/b) @ M
            represented = -radial[0, 3:, c]-free[0, 3:, c]
            checks.setdefault("continuation", []).append(-free[0, 3:, c]-(cont[3:]/b)@M)
        checks.setdefault("radial total", []).append(represented-terms["radial"][:, c])
        model = 2*dv*(u(r)/b) @ M
        terms["potential"][2, c] = model
        terms["radial"][2, c] -= model
    return layer+free+radial, terms, checks


class Diamond:
    def __init__(self):
        ev, matrices = load_diamond()
        self.ev = ev
        self.P = matrices[0]*ev.k_weights[0]
        samples = ev.periodic_samples[0]
        g = samples[0].geometry
        self.g = g
        self.lag = ev.results[0].lagrange_matrices
        ci = np.stack([sample.boundary_inverse for sample in samples])
        self.source = (ci @ self.lag).sum(axis=0)
        self.fourier = sum(((sample.energy-g.reference_energy)/(g.kinetic_energies-g.reference_energy))[:, None]
                           * (sample.fourier_coefficients @ L) for sample, L in zip(samples, self.lag))
        e = ev.interstitial_energies
        weights = np.array([1/np.prod(v-np.delete(e,i)) for i,v in enumerate(e)])
        dinv = np.linalg.inv(np.einsum("i,ijk->jk", weights, ev.results[0].green))
        dv = np.load(ROOT/"potential.npz")["dv"]
        self.local = {}
        self.checks = {}
        for idx, seam in enumerate(("a", "s")):
            results = [own(ev, i, seam, dv[i,idx], ci, self.lag, dinv) for i in range(8)]
            self.local[seam] = (np.stack([v[0] for v in results]),
                                {k:np.stack([v[1][k] for v in results]) for k in results[0][1]})
            self.checks[seam] = {k:np.abs([v[2][k] for v in results]).max(axis=(0,1,3))
                                 for k in results[0][2]}
        self.L = ev.direct_lattice[0,0]
        ops = ev._symmetry_operations()
        self.rot = np.linalg.inv(ev.symmetry.rotations[ops]).transpose(0,2,1)
        self.trans = ev.symmetry.translations[ops]

    def orbit(self, site, directions, seam):
        """Inverse space-group action as in evaluator.density; fixed wrapped chart."""
        f = self.ev.site_fractional
        centers = np.einsum("oi,oij->oj", f[site]-self.trans, self.rot) % 1
        delta = centers[:,None]-f
        sites = np.argmin(np.linalg.norm(delta-np.rint(delta),axis=2), axis=1)
        d = (directions @ self.rot).transpose(1,0,2).reshape(-1,3)
        ids = np.tile(sites, len(directions))
        r = (self.ev.muffin_tin_radii if seam == "a" else self.ev.potential_sphere_radii)[site]
        x = f[ids]*self.L+r*d
        shift = -np.floor(x/self.L)*self.L
        return ids, d, x+shift, shift

    def background(self, points, d, ids, shift, order):
        """Differentiate the finite plane waves and every non-own image."""
        g = self.g
        phase = np.exp(1j*(points @ g.wave_vectors.T))
        freq = 1j*(d @ g.wave_vectors.T)
        result = np.empty((order+1, len(d), len(self.source)), complex)
        for m in range(order+1):
            result[m] = phase @ self.fourier
            phase *= freq
        del phase, freq
        trans = g.translations
        bloch = np.exp(1j*(trans @ g.k))
        kappa = np.sqrt(-2*g.reference_energy)
        layers = np.empty_like(result)
        for site, center in enumerate(g.sites):
            cols = slice(4*site, 4*site+4)
            dx = points[:, None]-center-trans
            r = np.linalg.norm(dx, axis=-1)
            dot = (dx*d[:,None]).sum(axis=2)
            other = (ids[:,None] != site) | (shift[:,None] != trans).any(axis=2)
            # Exterior decaying h_0 and h_1=-h_0' for all images.
            H = [-np.exp(-kappa*r)/r]
            H.append(-H[0]*(kappa+1/r)/r)
            for j in range(1,order+1):
                H.append((kappa**2*H[j-1]-(2*j+1)*H[j])/r**2)
            ref = sp(along(H,dot,order), -along(H[1:],dot,order), dx, d[:,None])
            layers[:, :, cols] = (-2*g.reference_regular[cols]
                                   *np.einsum("mptc,pt,t->mpc",ref,other,bloch))
            for hard, mask in [(True,r <= g.radii[site]),
                               (False,(r > g.radii[site]) & (r <= self.ev.potential_sphere_radii[site]))]:
                rows, im = np.nonzero(other & mask)
                if len(rows) == 0:
                    continue
                aug, correction = neighbour(self.ev, site, dx[rows,im], d[rows], order, hard)
                if hard:
                    layers[:, rows, cols] += correction*bloch[im,None]
                result[:, rows] += np.einsum("mepc,ecb->mpb", aug, self.lag[:,cols])*bloch[im,None]
        return result+layers @ self.source

    def measure(self, site, directions, seam, *, traces=False):
        """Use complete jets for measurement or only common orders 0–2 for the map."""
        nops = len(self.rot)
        order = 5 if traces else 2
        own_sides, sources = self.local[seam]
        pieces = []
        for start in range(0, len(directions), 3):
            ids, d, points, shift = self.orbit(site,directions[start:start+3],seam)
            angular = real_spherical_harmonics(d,self.ev.channels)*np.exp(1j*(shift @ self.g.k))[:,None]
            bg = self.background(points,d,ids,shift,order)
            psi = bg[None]+np.einsum("pc,psmcb->smpb", angular, own_sides[ids,:,:order+1])
            common = psi[0,:3]
            block = {}
            def average(a):
                return a.reshape(*a.shape[:-1],-1,nops).mean(axis=-1).swapaxes(-1,-2)
            def product(a,b):
                return np.sum((a @ self.P)*b.conj(),axis=-1).real
            for key, rows in sources.items():
                jumps = np.einsum("pc,pmcb->mpb",angular,rows[ids])
                block[key] = average(2*np.stack([
                    sum(comb(m,j)*product(jumps[m-3-j],common[j]) for j in range(m-2))
                    for m in (3,4,5)]))
            block["representation"] = block["fourier"]+block["radial"]
            block["total"] = sum(block[key] for key in KEYS)
            if traces:
                # No jump identities: full product rule separately on each side.
                density = np.stack([sum(comb(m,j)*product(psi[:,j],psi[:,m-j])
                                        for j in range(m+1)) for m in range(6)], axis=1)
                block["inside"], block["outside"] = average(density)
                block["observed"] = block["outside"][:,3:]-block["inside"][:,3:]
                block["closure"] = block["observed"]-block["total"]
            pieces.append(block)
        return {key:np.concatenate([v[key] for v in pieces]) for key in pieces[0]}


@cache
def diamond():
    return Diamond()


def density_jumps(site, directions):
    """Unscaled 192-operation average. Each result[seam][key] is (n,3) for m=3,4,5.

    site: zero-based archive site. directions: (n,3) Cartesian unit vectors.
    seam: 'a' or 's'. Keys: total, representation (=fourier+radial), basis,
    potential. 'moment_residual' is a separate frozen-coefficient scenario.
    These are traces of the named sphere, not sums over crossing spheres.
    """
    model = diamond()
    return {seam:model.measure(site, np.asarray(directions,float), seam) for seam in ("a","s")}
