"""A6: two-site, fixed-coefficient moving-image diagnostic (evt-0135)."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from bdmk_fixture import _load_archive
from nmto_d1a_trace import real_layers
from pymuffintin.mto.periodic import _vectors_within


N = 32
D = 2 * N  # integer grid units per cell, with odd coordinates at midpoints
centers = np.array([[0, 0, 0], [D // 4] * 3])
odd = range(1, D, 2)
bulk = np.array(list(product(odd, repeat=3)))
uv = np.array([*product(odd, repeat=2), (0, 0), (D // 4, D // 4)])
planes = [(x, axis) for x in (N, N + D // 4) for axis in range(3)]
faces = np.vstack([np.insert(uv, axis, x, axis=1) for x, axis in planes])
normal = np.repeat(np.eye(3, dtype=int)[[axis for _, axis in planes]], len(uv), axis=0)


def moving_layers(g):
    # Duplicate each face point for its two limiting stencils, never perturb x.
    q = np.vstack((bulk, faces, faces))
    dx = q[:, None, :] - centers
    cells = (dx + N) // D
    ties = dx == N
    assert not ties[:len(bulk)].any() and np.all(ties[len(bulk):].sum(axis=(1, 2)) == 1)
    cells[-len(faces):] -= ties[-len(faces):]  # lower limit; upper is floor(dx + 1/2)
    points = (q / D) @ g.lattice
    width = len(g.channels)
    layers = np.empty((2, len(points), len(centers) * width), complex)
    for site in range(len(centers)):
        cols = slice(site * width, (site + 1) * width)
        for cell in np.unique(cells[:, site], axis=0):
            select = np.all(cells[:, site] == cell, axis=1)
            # real_layers uses exp(i k.T) with the absolute image translation.
            images = g.translations + cell @ g.lattice
            layers[:, select, cols] = real_layers(points[select], g, images)[:, :, cols]
    return layers


def maps(ev, q):
    lookup = np.full((D, D, D), -1)
    lookup[tuple(q.T)] = np.arange(len(q))
    indices, signs = [], []
    for op in ev._symmetry_operations():
        r = ev.symmetry.rotations[op]
        t = ev.symmetry.translations[op]
        shift = np.rint(D * t).astype(int)
        assert np.max(abs(shift / D - t)) < 1e-12 and np.array_equal(r.T @ r, np.eye(3))
        target = ((q - shift) @ r) % D
        ids = lookup[tuple(target.T)]
        assert np.all(ids >= 0)
        indices.append(ids)
        if q is faces:
            signs.append(np.sum((normal @ r) * normal[ids], axis=1))
    return np.array(indices), np.array(signs)


def density(ev, matrix, q, layers):
    g = ev.periodic_samples[0][0].geometry
    values = layers if g.moment is not None else layers[0]
    large, small = ev.basis_values((q / D) @ g.lattice, 0, reference_values=values)
    rho = ev.k_weights[0] * (np.sum((large @ matrix) * large.conj(), axis=1)
                             + np.sum((small @ matrix) * small.conj(), axis=(1, 2))).real
    assert np.isfinite(rho).all()
    return rho


def report(label, ref, fixed, moved, jump, face_error):
    peak = np.max(abs(ref))
    print(label, "36 bohr bulk peak", peak)
    for name, rho in (("fixed27", fixed), ("moving27", moved)):
        delta = rho - ref
        i = np.argmax(abs(delta))
        print(name, "relative L2", np.linalg.norm(delta) / np.linalg.norm(ref),
              "abs max", abs(delta[i]), "at", bulk[i] / D)
    print("moving27 max one-sided error vs 36 on faces", np.max(abs(face_error)))
    i = np.argmax(abs(jump))
    print("jump RMS", np.sqrt(np.mean(jump**2)), "abs max", abs(jump[i]),
          "relative to bulk peak", abs(jump[i]) / peak, "at", faces[i] / D)
    print("max abs jump by plane", np.max(abs(jump.reshape(len(planes), -1)), axis=1))


root = Path(sys.argv[1])
record = json.loads((root / "images.jsonl").read_text().splitlines()[-1])
assert record["mode"] == "rehearsal" and record["name"] == "COMPLETE"
print("Density in e/bohr^3; coordinates fractional. Grid points", len(bulk))
print("Planes (coordinate in grid units, axis)", planes, "points per plane", len(uv))
for split, stem, key in (("reference", "control", "control_sha256"),
                         ("first-moment", "first-moment", "candidate_sha256")):
    archive = root / (stem + ".npz")
    digest = sha256(archive.read_bytes()).hexdigest()
    assert digest == record[key]
    ev, (matrix,) = _load_archive(archive, split, legacy=split == "reference")
    (samples,) = ev.periodic_samples
    g = samples[0].geometry
    assert np.array_equal(ev.site_fractional, centers / D)
    assert np.array_equal(g.lattice, np.eye(3) * g.lattice[0, 0])
    assert np.max(g.radii) < g.lattice[0, 0] / 4
    assert g.lattice_radius == 12 and len(g.translations) == 27
    print(split, digest, "k", g.k, "symmetries", len(ev._symmetry_operations()))
    b, _ = maps(ev, bulk)
    f, sign = maps(ev, faces)
    assert np.all(abs(sign) == 1)
    q = np.vstack((bulk, faces))
    extended = _vectors_within(g.lattice, np.zeros(3), 36.)
    assert len(extended) == 619
    full = density(ev, matrix, q, real_layers((q / D) @ g.lattice, g, extended))
    ref, edge = np.split(full, [len(bulk)])
    fixed = density(ev, matrix, bulk, real_layers((bulk / D) @ g.lattice, g))
    moving = density(ev, matrix, np.vstack((q, faces)), moving_layers(g))
    moved, right, left = np.split(moving, [len(bulk), len(q)])
    jump = right - left
    offset = (right + left) / 2 - edge
    report("raw", ref, fixed, moved, jump, abs(offset) + abs(jump) / 2)
    # Symmetry operations reversing the normal exchange the two traces.
    projected = (sign * jump[f]).mean(axis=0)
    report("projected", ref[b].mean(axis=0), fixed[b].mean(axis=0), moved[b].mean(axis=0),
           projected, abs(offset[f].mean(axis=0)) + abs(projected) / 2)
