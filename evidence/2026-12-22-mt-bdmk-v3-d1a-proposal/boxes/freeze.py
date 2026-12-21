"""V3-D1a preparation only. No evaluator imports, fixture loading or rescoring."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
L = 6.740879853675
CONTROL = "f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631"
SAVED = [(4,2,1,1), (4,3,0,0), (4,1,1,13), (4,0,1,4), (5,7,3,30),
         (6,13,0,0), (6,16,0,0)]
EXTRA = [(3,0,0,5), (4,0,1,2), (4,0,1,3), (4,0,2,2)]


def rows(path):
    with (ARCHIVE/path).open() as stream:
        return list(csv.DictReader(stream))


def box(row):
    return tuple(int(row[k]) for k in ("level","i","j","k"))


def freeze():
    fixture = Path("tests/data/bdmk/diamond.npz")
    if sha256(fixture.read_bytes()).hexdigest() != CONTROL:
        raise ValueError("not the archived C1-leaves control")
    print("control SHA-256", CONTROL)
    old = {box(r): r for r in rows("C1d/probes.csv")}
    drivers = {box(r): r for r in rows("C1d/drivers.csv") if r["policy"] == "peak"}
    prior = {box(r): r for r in rows("C1c/scores.csv") if r["code"] == "0000"}
    local, xyz, weights, offsets = [], [], [], [0]
    plan = []
    for n, b in enumerate(SAVED + EXTRA, 1):
        level, *ijk = b
        h = L / 2**level
        if b in SAVED:
            file = ARCHIVE/"C1-leaves"/("L%d_%d_%d_%d.npz" % b)
            with np.load(file, allow_pickle=False) as archive:
                # Only this member is read. In particular, do not score 'actual'.
                u = archive["probes"]
            if n == 1:
                common = u[:1051]
            if not np.array_equal(u[:1051], common) or len(u) != 1051 + {1:2,2:1}.get(n,0):
                raise ValueError(f"unexpected archived coordinates: {file}")
        else:
            u = common
        local.append(u)
        xyz.append((np.asarray(ijk) + u)*h)
        weights.append(np.where(np.arange(len(u)) < 1024, h**3/1024, 0.))
        offsets.append(offsets[-1] + len(u))
        for side in ("before", "after"):
            before = side == "before"
            reuse = before and b in SAVED
            if b in SAVED:
                mode = "current_model" if before else "moment_model"
                forecast = ("saved_probes", old[b][mode+"_peak"], old[b][mode+"_l2"])
            elif before:
                forecast = ("whole_box_C1c", prior[b]["peak"], prior[b]["l2"])
            else:
                forecast = ("whole_box_C1d", drivers[b]["M_peak"], "")
            plan.append([n,*b,side,"archived" if reuse else "planned",len(u),
                         0 if reuse else 1728+len(u),
                         old[b]["current_direct_peak"] if reuse else "",
                         old[b]["current_direct_l2"] if reuse else "",*forecast])
        print(n, b, "probe slice", offsets[-2], offsets[-1], "h", h)
    np.savez_compressed(HERE/"probes.npz", boxes=np.array(SAVED+EXTRA), offsets=offsets,
                        local=np.vstack(local), xyz_bohr=np.vstack(xyz),
                        weights_bohr3=np.concatenate(weights))
    with (HERE/"plan.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("id level i j k side status probes new_points peak l2 forecast_rule forecast_peak forecast_l2".split())
        w.writerows(plan)
    for name in ("probes.npz","plan.csv"):
        print(name, sha256((HERE/name).read_bytes()).hexdigest())
    for side in ("before","after"):
        jobs = [r for r in plan if r[5]==side and r[6]=="planned"]
        npts = sum(r[8] for r in jobs)
        print(side, "new boxes / points / raw images", len(jobs), npts, 192*npts)


if __name__ == "__main__":
    freeze()
