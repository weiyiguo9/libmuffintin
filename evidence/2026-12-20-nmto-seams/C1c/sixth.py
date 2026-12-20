"""Extend the original transfer distribution, retaining its incidence IDs."""
import csv
from pathlib import Path
import numpy as np
import transfer as t

HERE = Path(__file__).resolve().parent
with (t.OUT/"factors.csv").open() as f:
    source = list(csv.DictReader(f))
with (HERE/"factors6.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=source[0].keys())
    writer.writeheader()
    for level in (4, 5):
        h = t.L/2**level
        _, p0, q0 = t.plane(h, 6)
        print("Level", level, "width", h, "axis plane: centre 0, peak", p0, "L2", q0)
        for r in t.RADII:
            rows = [d for d in source if int(d["level"]) == level and float(d["radius"]) == r and d["m"] == "3"]
            values, offsets, weights = [], [], []
            for d in rows:
                off = np.array([int(d[k]) for k in "ijk"])
                p, q, point = t.factor(h, r, off, 6)
                writer.writerow(dict(d, m=6, peak=p, l2=q, x=point[0], y=point[1], z=point[2],
                                     plane_center=0., plane_peak=p0, plane_l2=q0))
                values.append([p,q])
                offsets.append(off)
                weights.append(int(d["multiplicity"]))
            values = np.asarray(values)
            all_values = np.repeat(values, weights, axis=0)
            stats = np.quantile(all_values, [0, .1, .5, .9, 1], axis=0)
            print("R", r, "cases", len(rows), "incidences", len(all_values),
                  "worst (peak,L2)", np.array(offsets)[values.argmax(axis=0)].tolist())
            print("  q0/10/50/90/100: peak,L2,peak/plane,L2/plane")
            print(np.column_stack((stats, stats/[p0,q0])))
