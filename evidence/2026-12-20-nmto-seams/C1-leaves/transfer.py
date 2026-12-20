"""Unit-jump transfer, with exact periodic incidences and cubic symmetry compression."""
import csv
from math import factorial
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize
from scipy.special import roots_legendre

OUT = Path(__file__).resolve().parent
with np.load(Path("tests/data/bdmk/diamond.npz")) as data:
    L = data["direct_lattice"][0, 0]
    SITES = data["site_fractional"]
    RADII = (data["muffin_tin_radii"][0], data["potential_sphere_radii"][0])

P = 12
M = (3, 4, 5)
theta = np.pi * (np.arange(P) + .5) / P
roots = (1 - np.cos(theta)) / 2
bw = (-1.) ** np.arange(P) * np.sin(theta)


def cube(t):
    return np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1)


NODES = cube(roots).reshape(-1, 3)


def cardinal(t):
    delta = np.asarray(t)[..., None] - roots
    hit = delta == 0
    v = bw / np.where(hit, 1., delta)
    v = np.where(hit.any(axis=-1, keepdims=True), hit, v)
    return v / v.sum(axis=-1, keepdims=True)


def residual(values, probes):
    """First 12³ samples are nodal values in ijk order; remainder is direct."""
    a, b, c = cardinal(probes).transpose(1, 0, 2)
    interpolated = np.einsum("ijk,pi,pj,pk->p", values[:P**3].reshape((P,)*3), a, b, c)
    return interpolated - values[P**3:]


def cuts(level, boxes):
    """Each row: box index, site, radius index, twice signed centre offset in h."""
    side = 2**level
    centres = np.rint(SITES * side).astype(int)
    rows = []
    for site, atom in enumerate(centres):
        d = (2*(boxes - atom) + 1 + side) % (2*side) - side
        lo = np.linalg.norm(abs(d) - 1, axis=1) * (L / (2*side))
        hi = np.linalg.norm(abs(d) + 1, axis=1) * (L / (2*side))
        for j, radius in enumerate(RADII):
            sel = np.flatnonzero((lo < radius) & (radius < hi))
            rows.append(np.column_stack((sel, np.full(len(sel), site), np.full(len(sel), j), d[sel])))
    return np.concatenate(rows)


def unit_samples(local, d, radius, h, m):
    dist = np.linalg.norm(local + (d - 1)/2, axis=-1) * h
    return np.maximum(dist - radius, 0.)**m / factorial(m)


def tensor_interp(grid, v):
    tmp = grid @ v.reshape(P, -1)
    tmp = grid @ tmp.reshape(len(grid), P, P)
    return tmp @ grid.T


gl, weights = roots_legendre(48)
gl = (gl + 1)/2
weights /= 2
peak_grid = (1 - np.cos(np.arange(37) * np.pi / 36))/2
GL, PK = cardinal(gl), cardinal(peak_grid)
GL3, PK3 = cube(gl), cube(peak_grid)
W = weights[:, None, None] * weights[None, :, None] * weights

# Differentiation at interpolation nodes: the derivatives are polynomials too.
diff = roots[:, None] - roots
D = (bw[None, :]/bw[:, None]) / (diff + np.eye(P))
np.fill_diagonal(D, 0.)
np.fill_diagonal(D, -D.sum(axis=1))


def plane(h, m):
    def term(x):
        return np.maximum(x - .5, 0.)**m / factorial(m)

    v = term(roots)
    # Piecewise GL integrates the squared degree-11 polynomial on each side.
    x = np.r_[gl/2, .5 + gl/2]
    err = cardinal(x) @ v - term(x)
    xpk = np.linspace(0, 1, 20001)
    centre = 0. if m == 4 else float(cardinal(.5) @ v)
    return (centre*h**m, np.max(abs(cardinal(xpk) @ v - term(xpk)))*h**m,
            np.sqrt(np.tile(weights/2, 2) @ err**2) * h**(m+1.5))


def factor(h, radius, offset, m):
    # Use box widths throughout optimization; physical units restored below.
    r = radius/h
    def term(x):
        return np.maximum(np.linalg.norm(x + offset, axis=-1) - r, 0.)**m / factorial(m)

    v = term(NODES).reshape(P, P, P)
    err = tensor_interp(GL, v) - term(GL3)
    norm = np.sqrt(np.sum(W * err**2))
    e = abs(tensor_interp(PK, v) - term(PK3))
    idx = np.argwhere(e == maximum_filter(e, size=3))
    idx = idx[np.argsort(e[tuple(idx.T)])[::-1][:6]]
    point = peak_grid[idx[0]]
    scale = peak = e.max()
    if peak:
        tensors = np.stack((v, np.einsum("ai,ijk->ajk", D, v), D @ v, v @ D.T))

        def objective(x):
            a, b, c = cardinal(x)
            y = np.einsum("nijk,i,j,k->n", tensors, a, b, c)
            dist = np.linalg.norm(x + offset)
            excess = max(dist - r, 0.)
            y[0] -= excess**m / factorial(m)
            y[1:] -= excess**(m-1) / factorial(m-1) * (x + offset)/dist
            return -abs(y[0])/scale, -np.sign(y[0])*y[1:]/scale

        for start in peak_grid[idx]:
            sol = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=[(0., 1.)]*3)
            if -sol.fun*scale > peak:
                peak, point = -sol.fun*scale, sol.x
    return peak*h**m, norm*h**(m+1.5), point


def geometry():
    print("L, radii, sites", L, RADII, SITES)
    fields = ("id", "level", "radius", "multiplicity", "i", "j", "k", "offset_h",
              "max_normal", "h_over_R", "m", "peak", "l2", "x", "y", "z",
              "plane_center", "plane_peak", "plane_l2")
    records, index = [], {}
    start = 0
    for level in (4, 5, 6):
        side, h = 2**level, L/2**level
        boxes = np.indices((side,)*3).reshape(3, -1).T
        rows = cuts(level, boxes)
        b, site, rad = rows[:, :3].T
        counts = np.bincount(b, minlength=len(boxes))
        both = np.intersect1d(b[rad == 0], b[rad == 1])
        sites = np.unique(b*len(SITES) + site)
        multi = np.count_nonzero(np.bincount(sites//len(SITES)) > 1)
        print(f"L{level} boxes={np.count_nonzero(counts)} a={len(set(b[rad==0]))} "
              f"s={len(set(b[rad==1]))} both={len(both)} multisite={multi} "
              f"incidences={len(b)} histogram(incidences)={np.bincount(counts)[1:].tolist()}")
        keys = np.column_stack((rad, np.sort(abs(rows[:, 3:])//2, axis=1)))
        unique, inverse, mult = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        # A factor id joins the three m-rows in factors.csv to every oriented incidence.
        index[f"L{level}"] = np.column_stack((boxes[b], rows[:, 1:], start + inverse)).astype(np.int32)
        for m in M:
            centre, planar_peak, planar_l2 = plane(h, m)
            print(f"  m={m} plane centre={centre:.7g} peak={planar_peak:.7g} L2={planar_l2:.7g}")
            for j, radius in enumerate(RADII):
                ids = np.flatnonzero(unique[:, 0] == j)
                values = []
                for i in ids:
                    off = unique[i, 1:]
                    length = np.linalg.norm(off+.5)
                    pk, l2, pt = factor(h, radius, off, m)
                    records.append((start+i, level, radius, mult[i], *off, length-radius/h,
                                    (off[-1]+.5)/length, h/radius, m, pk, l2, *pt,
                                    centre, planar_peak, planar_l2))
                    values.append([pk, l2])
                values = np.array(values)
                all_values = np.repeat(values, mult[ids], axis=0)
                q = np.quantile(all_values, [0,.1,.5,.9,1], axis=0)
                worst = unique[ids[values.argmax(axis=0)], 1:]
                print(f"    R={radius:g} n={len(all_values)} types={len(ids)} "
                      f"pk/plane_pk={np.round(q[:,0]/planar_peak,5)} "
                      f"L2/plane_L2={np.round(q[:,1]/planar_l2,5)} "
                      f"worst(pk,L2)={worst.tolist()}")
        start += len(unique)
    with (OUT/"factors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(records)
    np.savez_compressed(OUT/"incidences.npz", **index)


if __name__ == "__main__":
    geometry()
