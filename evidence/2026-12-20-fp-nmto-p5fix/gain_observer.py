"""Observe both selectors on the same native fit rows; no additional SCF steps."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from pymuffintin.mto import omt, potential, scf
from pymuffintin.mto.density import uniform_grid

spec = importlib.util.spec_from_file_location(
    "pymuffintin.mto.omt_before", Path(__file__).with_name("omt_a8a111e.py")
)
before = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = before
spec.loader.exec_module(before)


def radius_groups(d):
    radii = np.sort(d)
    groups = []
    for r in radii:
        if not groups or r - groups[-1][0] > 1e-10:
            groups.append([float(r), 1])
        else:
            groups[-1][1] += 1
    return groups


def hit_counts(kw):
    points = np.concatenate([kw["interstitial_points"], kw["sphere_points"]])
    weights = np.concatenate([kw["interstitial_weights"], kw["sphere_weights"]])
    samples = []
    for site, rows, delta in omt.sphere_images(
        points, kw["lattice"], kw["centers"], kw["hard_radii"], kw["potential_radii"]
    ):
        r = np.linalg.norm(delta, axis=1)
        interstitial = rows < len(kw["interstitial_points"])
        keep = (weights[rows] > 0) & (r > kw["hard_radii"][site] + 1e-10) & (
            r < kw["potential_radii"][site] - 1e-10)
        samples.append(dict(
            site=site + 1,
            raw_hits=[int(interstitial.sum()), int((~interstitial).sum())],
            raw_radii=len(radius_groups(r)), unique_bits=len(np.unique(r[keep])),
            it=radius_groups(r[keep & interstitial]), mt=radius_groups(r[keep & ~interstitial]),
            distinct=len(radius_groups(r[keep])),
        ))
    return samples


def profile(module, fit, kw, table):
    original = module._control_map

    def observe(design, weights):
        counts = sys._getframe(1).f_locals["free_counts"]
        T, sv, unsupported = original(design, weights)
        rank = int(np.sum(sv > max(design.shape) * np.finfo(float).eps * sv[0]))
        gains = np.sum(np.abs(T), axis=1)
        offsets = np.cumsum([0, 1, *counts])
        groups = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
        table.append(dict(controls=counts, shape=design.shape, rank=rank,
                          gains=[np.max(gains[s], initial=0.0) for s in groups],
                          reject=[bool(unsupported[s].any()) for s in groups]))
        return T, sv, unsupported

    with patch.object(module, "_control_map", observe):
        return fit(**kw)


@pytest.fixture(autouse=True)
def gain_observer(request, monkeypatch):
    if not request.node.nodeid.startswith("tests/test_nmto_diamond.py"):
        return
    state = {}
    solve = scf._solve_nmto_iteration
    fit = potential.fit_omt_shells

    def step(problem, *args, **kw):
        state.update(n_g=len(problem.g_vectors), grid=uniform_grid(problem.g_vectors)[0],
                     volume=abs(np.linalg.det(problem.lattice)), sites=problem.site_ids)
        return solve(problem, *args, **kw)

    def observe_fit(**kw):
        state.update(samples=hit_counts(kw), exterior=len(kw["interstitial_points"]),
                     before=[], revised=[])
        profile(before, before.fit_omt_shells, kw, state["before"])
        result = profile(omt, fit, kw, state["revised"])
        print("\nPROFILE", json.dumps(state, default=lambda v: v.tolist(), allow_nan=False))
        return result

    monkeypatch.setattr(scf, "_solve_nmto_iteration", step)
    monkeypatch.setattr(potential, "fit_omt_shells", observe_fit)
