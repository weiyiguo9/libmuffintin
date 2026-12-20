"""Scale of the leading potential-induced sixth term on the eight-C geometry only."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

import transfer as t

HERE = Path(__file__).resolve().parent
PEAK = 5.e-7*.000919148/.00247223133


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def joint(rows, jumps, level):
    """Sum the signed residuals before maximizing when there are several cuts."""
    if len(rows) == 1:
        return abs(jumps[0])*rows[0]["unit"]
    h = t.L/2**level
    offsets = np.array([r["d"] for r in rows])/2 - .5
    radii = np.array([t.RADII[r["seam"]] for r in rows])/h
    coeff = np.asarray(jumps)*h**6/720

    def profile(x):
        return sum(a*np.maximum(np.linalg.norm(x+d,axis=-1)-r, 0.)**6
                   for a,d,r in zip(coeff, offsets, radii))

    v = profile(t.NODES).reshape((t.P,)*3)
    peak_grid = abs(t.tensor_interp(t.PK, v)-profile(t.PK3))
    scale = peak_grid.max()
    tensors = np.stack((v, np.einsum("ai,ijk->ajk",t.D,v), t.D@v, v@t.D.T))
    def objective(x):
        a,b,c = t.cardinal(x)
        y = np.einsum("nijk,i,j,k->n",tensors,a,b,c)
        vec = offsets+x
        r = np.linalg.norm(vec,axis=1)
        z = np.maximum(r-radii,0.)
        y[0] -= coeff @ z**6
        y[1:] -= (6*coeff*z**5/r) @ vec
        return -abs(y[0])/scale, -np.sign(y[0])*y[1:]/scale

    ids = np.argwhere(peak_grid == maximum_filter(peak_grid, size=3))
    starts = ids[np.argsort(peak_grid[tuple(ids.T)])[::-1][:6]]
    peak = scale
    for x in t.peak_grid[starts]:
        res = minimize(objective, x, method="L-BFGS-B", jac=True, bounds=[(0.,1.)]*3)
        peak = max(peak,-res.fun*scale)
    return peak


def main():
    current_d3 = np.load(HERE.parent/"C1"/"potential.npz")["dv"].mean(axis=0)
    fit = defaultdict(list)
    for r in read(HERE/"fit-sites.csv"):
        if r["cell"] == "conventional" and r["space"] != "current":
            fit[r["space"]].append([float(r["jump_d4_a"]),float(r["jump_d4_s"])])
    factors = {(int(r["level"]),float(r["radius"]),tuple(int(r[k]) for k in "ijk")):
               float(r["peak"]) for r in read(HERE/"factors6.csv")}
    groups = defaultdict(list)
    cross = [[],[]]
    for r in read(t.OUT/"jumps.csv"):
        level, key, j = (int(r[k]) for k in ("level","key","radius_idx"))
        u = float(r["potential5"])/(4*current_d3[j])
        cross[j].append(u)
        if level not in (4,5):
            continue
        d = np.array([int(r[k]) for k in ("dx2","dy2","dz2")])
        factor = factors[level,t.RADII[j],tuple(sorted(abs(d)//2))]
        groups[level,key].append(dict(seam=j,site=int(r["site"]),d=d,unit=factor,
                                      cross=u,size=int(r["size"])))
    print("Historical scale", PEAK, "mean original d3",current_d3)
    for j in range(2):
        print("R", t.RADII[j], "frozen effective cross range", min(cross[j]),max(cross[j]))
    with (HERE/"sixth-cuts.csv").open("w",newline="") as cstream, (HERE/"sixth-sum.csv").open("w",newline="") as bstream:
        cw, bw = csv.writer(cstream), csv.writer(bstream)
        cw.writerow("space level key size site radius cross mean_d4 J6 unit_peak peak".split())
        bw.writerow("space level key size cuts_included peak".split())
        for space, sites in fit.items():
            d4 = np.mean(sites,axis=0)
            print(space, "signed mean d4", d4)
            which = (1,) if space == "outer-c3" else (0,1)
            for j in which:
                print(" R",t.RADII[j],"J6 envelope",np.sort(4*d4[j]*np.array([min(cross[j]),max(cross[j])])))
            for level in (4,5):
                distributions = defaultdict(list)
                for (l,key), group in groups.items():
                    if l != level:
                        continue
                    rows = [r for r in group if r["seam"] in which]
                    if not rows:
                        continue
                    jumps = []
                    size = rows[0]["size"]
                    for r in rows:
                        j = r["seam"]
                        amp = 4*d4[j]*r["cross"]
                        pk = abs(amp)*r["unit"]
                        cw.writerow((space,level,key,size,r["site"],t.RADII[j],r["cross"],d4[j],amp,r["unit"],pk))
                        jumps.append(amp)
                        distributions["as"[j]].extend([pk]*size)
                    total = joint(rows,jumps,level)
                    bw.writerow((space,level,key,size,len(rows),total))
                    distributions["joint"].extend([total]*size)
                for tag, vals in distributions.items():
                    print(" L",level,tag,"peak median/90/max",np.quantile(vals,[.5,.9,1]),
                          "pct > scale", 100*np.mean(np.asarray(vals)>PEAK))


if __name__ == "__main__":
    main()
