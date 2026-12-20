"""Frozen source multipliers -> signed local residuals -> balanced, orbit-wise counts."""
import csv
from itertools import groupby
from math import sqrt

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

from orbits import topology
from transfer import (D, GL, GL3, L, NODES, OUT, P, PK, PK3, RADII, W, cardinal,
                      peak_grid, tensor_interp)

PEAK = 5.e-7 * .000919148/.00247223133
NORM = float(np.load(OUT/"norm.npz")["norm"])
TARGET = 1.e-7*NORM
with (OUT/"scenarios.csv").open() as stream:
    table = list(csv.reader(stream))[1:]
names = [row[0] for row in table]
scales = np.array([row[1:] for row in table], float)
boxes, sizes, parents, children, closure, base, nuclear = topology()


def combined_peak(e, v, offset, radius, coeff):
    """Optimize the signed sum, not the sum of the single-cut maxima."""
    magnitudes = abs(e)
    scale = magnitudes.max()
    if scale == 0.:
        return 0.
    idx = np.argwhere(magnitudes == maximum_filter(magnitudes, size=3))
    idx = idx[np.argsort(magnitudes[tuple(idx.T)])[::-1][:6]]
    tensors = np.stack((v, np.einsum("ai,ijk->ajk", D, v), D@v, v@D.T))
    def objective(x):
        a, b, c = cardinal(x)
        y = np.einsum("nijk,i,j,k->n", tensors, a, b, c)
        dr = x + offset
        r = np.linalg.norm(dr, axis=1)
        t = np.maximum(r-radius, 0.)
        u, v4, w = coeff.T
        y[0] -= np.sum(t**3*(u+t*(v4+t*w)))
        slope = t**2*(3*u+t*(4*v4+5*t*w))
        y[1:] -= (slope/r) @ dr
        return -abs(y[0])/scale, -np.sign(y[0])*y[1:]/scale
    peak = scale
    for start in peak_grid[idx]:
        result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=[(0., 1.)]*3)
        peak = max(peak, -result.fun*scale)
    return peak


def scores(key, rows):
    h = L/2**boxes[key][0]
    which = rows[:, 7].astype(int)
    offset = (rows[:, 8:11]-1)/2
    radius = np.array(RADII)[which]/h
    jumps = scales[:, :6].reshape(-1, 2, 3)[:, which, :] * rows[:, 17:20]
    jumps[:, :, 2] += scales[:, 6, None]*rows[:, 20] + scales[:, 7+which]*rows[:, 21]
    coeff, inverse = np.unique(jumps * [h**3/6, h**4/24, h**5/120], axis=0, return_inverse=True)

    def terms(x):
        return np.stack([np.maximum(np.linalg.norm(x + d, axis=-1)-r, 0.)
                         for d, r in zip(offset, radius)])

    def exact(t, coeff):
        # Rows are cuts. The remaining axes index tensor-grid points.
        u, v, w = coeff.reshape((len(rows), 3) + (1,)*(t.ndim-1)).swapaxes(0, 1)
        return np.sum(t**3*(u+t*(v+t*w)), axis=0)

    nodes, gl, pk = terms(NODES), terms(GL3), terms(PK3)
    result = np.zeros((len(coeff), 2))
    for i, amps in enumerate(coeff):
        if not amps.any():
            continue
        nodal = exact(nodes, amps).reshape((P,)*3)
        l2e = tensor_interp(GL, nodal) - exact(gl, amps)
        pke = tensor_interp(PK, nodal) - exact(pk, amps)
        result[i] = (combined_peak(pke, nodal, offset, radius, amps),
                     np.sqrt(h**3*np.sum(W*l2e**2)))
    return result[inverse]


def evaluate():
    values = np.zeros((len(names), len(boxes), 2))
    with (OUT/"scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("key level i j k size cuts scenario peak l2".split())
        rows = np.loadtxt(OUT/"jumps.csv", delimiter=",", skiprows=1)
        for key, items in groupby(rows, key=lambda row: int(row[0])):
            group = np.array(list(items))
            level, c = boxes[key]
            values[:, key] = scores(key, group)
            for name, pair in zip(names, values[:, key]):
                writer.writerow((key, level, *c, sizes[key], len(group), name, *pair))
    return values


def leaves(split):
    return {k for k in boxes if k not in split and (k not in parents or parents[k] in split)}


def cost(keys):
    return 7*sum(sizes[k] for k in keys)


def design(name, criterion, data, steps):
    peak, norm = data.T
    square = norm**2 * np.array(list(sizes[k] for k in boxes))
    savings = {k: square[k]-sum(square[c] for c in children[k]) for k in boxes}
    split = base | nuclear
    direct, balance = set(), set()
    iteration = 0
    while True:
        active = sorted(leaves(split))
        p, q = peak[active].max(), sqrt(square[active].sum())
        if iteration == 0:
            print(name, criterion, "start: peak, relative L2", p, q/NORM)
        choices = [k for k in active if boxes[k][0] < 6 and peak[k] > 0.]
        if criterion == "peak":
            marks = {k for k in choices if peak[k] > PEAK}
        else:
            if q <= TARGET or not choices:
                break
            def marginal(k):
                forced = closure[k] - split
                return sum(savings[j] for j in forced)/cost(forced)
            best = max(choices, key=marginal)
            if marginal(best) <= 0.:
                break
            marks = {best}
        if not marks:
            break
        added = set.union(*(closure[k] for k in marks)) - split
        direct.update(marks)
        balance.update(added - marks)
        split.update(added)
        iteration += 1
        steps.writerow((name, criterion, iteration, p, q/NORM, sorted(marks),
                        sorted(added - marks), 512+cost(split)))
    population = [sum(sizes[k] for k in active if boxes[k][0] == level) for level in (3,4,5,6)]
    direct_by_level = [cost(k for k in direct if boxes[k][0] == l) for l in (3,4,5)]
    total = sum(population)
    print(f"  total={total}, /8={total/8:g} net direct by L3/4/5={direct_by_level} "
          f"balance={cost(balance)} final L3/4/5/6={population} peak={p:.6g} rel_L2={q/NORM:.6g}")
    return (name, criterion, 512+cost(base), cost(nuclear), cost(direct), cost(balance),
            total, total/8, total-23136, *population, p, q/NORM)


if __name__ == "__main__":
    print("peak scale, density norm, L2 budget", PEAK, NORM, TARGET)
    print("base, nuclear increments", 512+cost(base), cost(nuclear))
    values = evaluate()
    with (OUT/"counts.csv").open("w", newline="") as stream, (OUT/"marks.csv").open("w", newline="") as track:
        writer = csv.writer(stream)
        steps = csv.writer(track)
        writer.writerow("scenario criterion base nucleus surface_direct balance total per_atom delta_geometry L3 L4 L5 L6 peak rel_l2".split())
        steps.writerow("scenario criterion wave before_peak before_rel_l2 direct_keys balance_keys after_leaves".split())
        for name, data in zip(names, values):
            for criterion in ("peak", "L2"):
                writer.writerow(design(name, criterion, data, steps))
