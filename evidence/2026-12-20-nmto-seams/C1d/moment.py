"""Post-C1c diagnostic, fixed before running these rows. No adaptive projection.

Keep C1c's 563 incidences, both policies and stopping scales. M replaces only
the a Fourier term by the moment residual; I sets it to zero. S is the single
attribution control, unchanged s with no a jump at all. Compare the marked
orbits with/without each order at fixed geometry, not a search for a better
policy. Use the seven saved interpolation residual arrays for probe forecasts.
"""
import csv
from importlib.util import module_from_spec, spec_from_file_location
from itertools import groupby
from pathlib import Path

import numpy as np

import counts as model
from transfer import L, RADII
from validate import anchor, stats

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"C1c"
spec = spec_from_file_location("c1", HERE.parent/"C1"/"seams.py")
c1 = module_from_spec(spec)
spec.loader.exec_module(c1)


def hard_jets(site, rays):
    a = c1.density_jumps(site, rays)["a"]
    # The density Fourier term includes the mixed products. Replace the whole
    # term, not just the fifth orbital derivative nor the radial residual.
    ideal = a["radial"] + a["basis"] + a["potential"]
    return ideal, a["moment_residual"]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def directions():
    rows = np.loadtxt(model.OUT/"jumps.csv", delimiter=",", skiprows=1)
    hard = rows[:,7] == 0
    with (HERE/"hard.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow("key level site nx ny nz radial5 basis5 potential5 ideal5 moment_residual5 moment5".split())
        for site in np.unique(rows[hard,6]).astype(int):
            idx = np.flatnonzero(hard & (rows[:,6] == site))
            ideal, moment = hard_jets(site, rows[idx,11:14])
            for i, e, m in zip(idx,ideal,moment):
                r = rows[i]
                writer.writerow((int(r[0]),int(r[1]),site,*r[11:14],e[2]-r[20]-r[21],
                                 r[20],r[21],e[2],m[2],e[2]+m[2]))
            # Local working columns for the existing signed transfer routine:
            # hard rep345 slots = ideal jets, basis5 slot = moment replacement.
            rows[idx,17:20] = ideal
            rows[idx,20] = moment[:,2]
            rows[idx,21] = 0.
    print("hard incidence reps", hard.sum())
    for tag, x in [("ideal",rows[hard,19]), ("residual",rows[hard,20]),
                   ("first moment",rows[hard,19]+rows[hard,20])]:
        print(tag, "a fifth jump min/max", x.min(), x.max())
    return rows


# Only M, I and S enter policy selection. Other columns are orbit-local
# decompositions for the original decisions, never separate tree designs.
def selector(a5, moment, s3, s4, s5):
    return [0,0,a5,s3,s4,s5,moment,0,s5]


MASKS = {
    "M":selector(1,1,1,1,1), "I":selector(1,0,1,1,1), "S":selector(0,0,1,1,1),
    "a5":selector(1,1,0,0,0), "s3":selector(0,0,1,0,0),
    "s4":selector(0,0,0,1,0), "s5":selector(0,0,0,0,1),
    "no_s3":selector(1,1,0,1,1), "no_s4":selector(1,1,1,0,1),
    "no_s5":selector(1,1,1,1,0),
}


def scores(rows):
    values = {key: np.zeros((len(model.boxes),2)) for key in MASKS}
    old = {int(r["key"]): [float(r["peak"]),float(r["l2"])]
           for r in read(OLD/"scores.csv") if r["code"]=="0000"}
    for k, items in groupby(rows, key=lambda r:int(r[0])):
        group = np.array(list(items))
        # Reuse the existing full-s score verbatim if no hard seam is present.
        todo = list(MASKS)
        if np.all(group[:,7]==1):
            for label in ("M","I","S"):
                values[label][k] = old[k]
                todo.remove(label)
        model.scales = np.array([MASKS[label] for label in todo],float)
        for name, v in zip(todo,model.scores(k,group)):
            values[name][k] = v
    return values


class Marks:
    def __init__(self):
        self.by_policy = {(tag,policy):[] for tag in ("M","I","S") for policy in ("peak","L2")}

    def writerow(self,row):
        self.by_policy[row[:2]].append(row[2:])


def attribution(values, decisions):
    size = np.array([model.sizes[k] for k in model.boxes])
    start = model.base | model.nuclear
    initial = sorted(model.leaves(start))
    for label in ("a5","S","M"):
        peak,norm = values[label][initial].T
        print("before surface splits",label,"peak",peak.max(),"relL2",
              np.sqrt(size[initial]@norm**2)/model.NORM)
    # Allocate each cross term half to each component. These are signed
    # contributions to integrated squared error, not sums of component norms.
    energy = {name: size*v[:,1]**2 for name,v in values.items()}
    shares = np.stack([.5*(energy["M"]+energy[name]-energy[other])
                       for name,other in zip(("a5","s3","s4","s5"),("S","no_s3","no_s4","no_s5"))])
    with (HERE/"drivers.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow("policy wave key level i j k size role before_rel_l2 after_leaves".split()
                        + [x+"_peak" for x in MASKS]
                        + "a5_gain s3_gain s4_gain s5_gain".split())
        for policy in ("peak","L2"):
            for wave,p,q,marks,balance,count in decisions.by_policy["M",policy]:
                for k in marks+balance:
                    level, box = model.boxes[k]
                    gain = shares[:,k]-shares[:,sorted(model.children[k])].sum(axis=1)
                    writer.writerow((policy,wave,k,level,*box,size[k],
                                     "direct" if k in marks else "balance",q,count,
                                     *(v[k,0] for v in values.values()),*gain))
                    print(policy,"L",level,box,"size",size[k],"M,a5,S,drop3,4,5 peaks",
                          [round(values[x][k,0]*1.e7,5) for x in ("M","a5","S","no_s3","no_s4","no_s5")],
                          "gain shares",np.round(gain/gain.sum(),4))


def compare(values):
    prior = read(OLD/"response.csv")
    decisions = Marks()
    with (HERE/"rows.csv").open("w",newline="") as dest, (HERE/"marks.csv").open("w",newline="") as trace:
        writer, steps = csv.writer(dest), csv.writer(trace)
        writer.writerow(["case", *list(prior[0])[1:-1]])
        steps.writerow("case policy wave before_peak before_rel_l2 direct_keys balance_keys after_leaves".split())
        for tag in ("0000","M","I","1000","S"):
            for policy in ("peak","L2"):
                if tag in ("0000","1000"):
                    r = next(r for r in prior if r["code"]==tag and r["criterion"]==policy)
                    writer.writerow(list(r.values())[:-1])
                else:
                    writer.writerow(model.design(tag,policy,values[tag],decisions))
                    for step in decisions.by_policy[tag,policy]:
                        steps.writerow((tag,policy,*step))
    attribution(values,decisions)


def probes():
    with (HERE/"probes.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["level","i","j","k"]+[label+"_"+metric
            for label in ("current_direct","current_model","moment_model","a5","s")
            for metric in ("peak","l2")])
        for path in sorted(model.OUT.glob("L*_*.npz")):
            level,*box = map(int,path.stem[1:].split("_"))
            h = L/2**level
            with np.load(path) as saved:
                a = np.zeros_like(saved["actual"])
                s = np.zeros_like(a)
                for cut,jump,units in zip(saved["cuts"],saved["jumps"],saved["unit_residuals"]):
                    _,site,j,*d = cut
                    if j == 0:
                        ray = anchor(np.array(d), RADII[0]/h)
                        ideal, residual = hard_jets(int(site),ray[None,:])
                        a += (ideal+residual)[0] @ units
                    else:
                        # Keep the original validation's local s amplitudes.
                        s += jump @ units
                vectors = [saved["actual"],saved["prediction"],a+s,a,s]
                writer.writerow([level,*box,*np.concatenate([stats(e,h) for e in vectors])])


if __name__ == "__main__":
    print("peak scale, absolute L2 budget, masked norm",model.PEAK,model.TARGET,model.NORM)
    compare(scores(directions()))
    probes()
