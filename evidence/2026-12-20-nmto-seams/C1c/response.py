"""Extend the frozen C1-leaves table. Bit = 1 removes Ra, Rs, Pa, Ps in order."""
from ast import literal_eval
from collections import defaultdict
import csv
from itertools import groupby, product
from pathlib import Path

import numpy as np

import counts as model

HERE = Path(__file__).resolve().parent
OLD = model.OUT
cases = ["".join(x) for x in product("01", repeat=4)]
prior = {"S0": "0000", "S1": "1100", "S3": "1101"}


def load(name):
    with (OLD/name).open() as stream:
        return list(csv.DictReader(stream))


def scales(code):
    a, s, p, q = (1-int(i) for i in code)
    return [a,a,a,s,s,s,1,p,q]


def orbit_scores():
    data = {code: np.zeros((len(model.boxes), 2)) for code in cases}
    for r in load("scores.csv"):
        if r["scenario"] in prior:
            data[prior[r["scenario"]]][int(r["key"])] = [float(r["peak"]), float(r["l2"])]
    rows = np.loadtxt(OLD/"jumps.csv", delimiter=",", skiprows=1)
    with (HERE/"scores.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow("code key level i j k size peak l2".split())
        for key, items in groupby(rows, key=lambda row: int(row[0])):
            group = np.array(list(items))
            radii = set(group[:, 7])
            def signature(code):
                return tuple(c for j,c in enumerate(code) if j%2 in radii)
            existing = {signature(code): data[code][key] for code in prior.values()}
            new = {signature(code): code for code in cases if signature(code) not in existing}
            if new:
                # Reuse the original signed interpolant, quadrature and optimizer.
                model.scales = np.array([scales(code) for code in new.values()], float)
                existing.update(zip(new, model.scores(key, group)))
            level, c = model.boxes[key]
            for code in cases:
                data[code][key] = existing[signature(code)]
                writer.writerow([code,key,level,*c,model.sizes[key],*data[code][key]])
    return data


class Decisions:
    def __init__(self):
        self.rows = defaultdict(list)

    def writerow(self, row):
        self.rows[row[:2]].append(row[2:])


def near_decisions(policy, data, row, steps):
    start = model.base | model.nuclear
    marks = {key for step in steps for key in step[3]}
    expanded = start.union(*(model.closure[k] for k in marks))
    active = model.leaves(expanded)
    if policy == "peak":
        for key in sorted(marks | active):
            ratio = data[key,0] / model.PEAK
            if not .95 <= ratio <= 1.05 or model.boxes[key][0] == 6:
                continue
            if key in marks:
                other = start.union(*(model.closure[k] for k in marks-{key}))
                delta = -model.cost(expanded-other)
            else:
                delta = model.cost(model.closure[key]-expanded)
            if delta:
                yield key, "split" if key in marks else "kept", ratio, delta
    else:
        if steps and 1. <= steps[-1][2]/1.e-7 <= 1.05:
            last = steps[-1]
            yield last[3][0], "before last", last[2]/1.e-7, -model.cost(last[3]+last[4])
        ratio = float(row[-1])/1.e-7
        if .95 <= ratio <= 1.:
            # Next orbit at the existing decision point, not a second run.
            square = {k: v[1]**2*model.sizes[k] for k,v in enumerate(data)}
            gain = {k: v-sum(square[c] for c in model.children[k]) for k,v in square.items()}
            def marginal(k):
                forced = model.closure[k]-expanded
                return sum(gain[j] for j in forced)/model.cost(forced)
            key = max((k for k in sorted(active) if model.boxes[k][0]<6 and data[k,0]>0.), key=marginal)
            yield key, "after last; next", ratio, model.cost(model.closure[key]-expanded)


def run():
    data = orbit_scores()
    decisions = Decisions()
    for r in load("marks.csv"):
        if r["scenario"] in prior:
            decisions.writerow((prior[r["scenario"]], r["criterion"], int(r["wave"]),
                               float(r["before_peak"]), float(r["before_rel_l2"]),
                               literal_eval(r["direct_keys"]), literal_eval(r["balance_keys"]),
                               int(r["after_leaves"])))
    previous = load("counts.csv")
    saved = {(prior[r["scenario"]], r["criterion"]): list(r.values())[2:]
             for r in previous if r["scenario"] in prior}
    with (HERE/"response.csv").open("w", newline="") as out, (HERE/"edges.csv").open("w", newline="") as near, (HERE/"marks.csv").open("w", newline="") as waves:
        results, edges, trace = map(csv.writer, (out, near, waves))
        results.writerow(["code", *list(previous[0])[1:], "within_5pct"])
        edges.writerow("code policy key level i j k size position ratio marginal_leaves".split())
        trace.writerow("code policy wave before_peak before_rel_l2 direct_keys balance_keys after_leaves".split())
        for code in cases:
            for policy in ("peak","L2"):
                if (code,policy) in saved:
                    row = (code,policy,*saved[code,policy])
                else:
                    row = model.design(code,policy,data[code],decisions)
                steps = decisions.rows[code,policy]
                for step in steps:
                    trace.writerow((code,policy,*step))
                flags = list(near_decisions(policy,data[code],row,steps))
                for k,position,ratio,delta in flags:
                    level,c = model.boxes[k]
                    edges.writerow([code,policy,k,level,*c,model.sizes[k],position,ratio,delta])
                results.writerow((*row, ";".join(str(k) for k,*_ in flags)))


if __name__ == "__main__":
    run()
