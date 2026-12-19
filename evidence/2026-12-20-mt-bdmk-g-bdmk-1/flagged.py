"""D1b observation 2: stop on the sampled 3,200-leaf tree, before splitting."""
from time import perf_counter
from unittest.mock import patch

import numpy as np
from bdmk_fixture import load_diamond
from pymuffintin.coulomb import projection
from pymuffintin.mto.mt_bdmk_projection import project_nmto_density

tol = 1.e-7
evaluator, matrices = load_diamond()


def classify(field):
    tree = field.tree
    tail = projection._tail_rms(field.coefficients)
    marked = tail > tol
    # Mirror the boolean balance closure in AdaptiveTree.refine without
    # constructing or evaluating its children. All current levels are < 6.
    split = marked.copy()
    while True:
        needed = tree._coarse[split[tree._fine] & ~split[tree._coarse]]
        if not needed.size:
            break
        split[needed] = True

    # Integer cell indices and fractional dyadic atom positions make
    # closed-box contacts exact. Other than nearest images, even the
    # closest possible point of these boxes is farther away than s.
    side = (1 << tree.levels)[:, None, None]
    center = (tree.indices[:, None, :] + .5) / side
    d = center - evaluator.site_fractional
    delta = abs(d - np.rint(d))
    lo = tree.width * np.linalg.norm(np.maximum(delta - .5 / side, 0.), axis=-1)
    hi = tree.width * np.linalg.norm(delta + .5 / side, axis=-1)
    a = evaluator.muffin_tin_radii
    s = evaluator.potential_sphere_radii
    contact = (lo == 0.).any(axis=1)
    hard = ((lo <= a) & (hi >= a)).any(axis=1)
    outer = ((lo <= s) & (hi >= s)).any(axis=1)
    interior = (hi < a).any(axis=1) & ~(contact | hard | outer)
    exterior = (lo > s).all(axis=1)
    other = ~(contact | hard | outer | interior | exterior)
    classes = {
        "a nucleus": contact,
        "b hard": hard,
        "c outer": outer,
        "d interior": interior,
        "e exterior": exterior,
        "b & c": hard & outer,
        "b | c": hard | outer,
        "other": other,
    }
    for label, mask in (("tail", marked), ("balance_only", split & ~marked), ("split", split)):
        print(label, int(mask.sum()), "by level", np.bincount(tree.levels[mask]).tolist())
        print("class,count,peak/tol,leaf,level,ijk")
        for name, group in classes.items():
            selected = np.flatnonzero(mask & group)
            if not selected.size:
                print(name, "0,-,-,-,-", sep=",")
                continue
            i = selected[np.argmax(tail[selected])]
            print(name, len(selected), f"{tail[i] / tol:.10g}", i, tree.levels[i],
                  tuple(tree.indices[i].tolist()), sep=",")
        retained = np.count_nonzero(mask & (contact | interior | exterior))
        print("a+d+e =", retained, "3200 + 7*(a+d+e) =", 3200 + 7 * retained)


sample = projection._sample_leaves
start = perf_counter()


def sample_to_3200(tree, density, order, symmetry, previous):
    count = len(tree.levels)
    print("sampling", count, "by level", np.bincount(tree.levels).tolist())
    if count > 3200:
        raise RuntimeError("projection did not visit 3200 leaves")
    field = sample(tree, density, order, symmetry, previous)
    print(f"projection elapsed {perf_counter() - start:.2f} s")
    if count == 3200:
        classify(field)
        raise SystemExit(0)
    return field


with patch.object(projection, "_sample_leaves", sample_to_3200):
    project_nmto_density(evaluator, matrices, order=12, tolerance=tol, max_level=6)
