"""evt-0137: first crossing of the two-site projected relative L2 target."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from bdmk_fixture import _load_archive
from nmto_d1a_trace import real_layers
from pymuffintin.mto.periodic import _vectors_within


root = Path(sys.argv[1])
archive = root / "first-moment.npz"
record = json.loads((root / "images.jsonl").read_text().splitlines()[-1])
digest = sha256(archive.read_bytes()).hexdigest()
assert record["mode"] == "rehearsal" and digest == record["candidate_sha256"]
ev, (matrix,) = _load_archive(archive, "first-moment", legacy=False)
(samples,) = ev.periodic_samples
g = samples[0].geometry
assert g.moment is not None and np.array_equal(g.lattice, np.eye(3) * g.lattice[0, 0])
assert np.array_equal(ev.site_fractional, [[0., 0., 0.], [.25, .25, .25]])
print("first-moment", digest, "k", g.k)

# In grid units all centers, displacements and squared-distance ties are exact.
D = 64
q = np.array(list(product(range(1, D, 2), repeat=3)), dtype=np.int32)
x = (q / D) @ g.lattice
dx = q[:, None, :] - (ev.site_fractional * D).astype(np.int32)
nearest = (dx + D // 2) // D
local = dx - D * nearest
sym = []
for op in ev._symmetry_operations():
    r, t = ev.symmetry.rotations[op], ev.symmetry.translations[op]
    shift = np.rint(D * t).astype(int)
    assert np.max(abs(shift / D - t)) < 1e-12
    mapped = ((q - shift) @ r) % D
    assert np.all(mapped % 2 == 1)
    sym.append(np.ravel_multi_index((mapped // 2).T, (D // 2,) * 3))
sym = np.array(sym)
assert len(sym) == 4

images = _vectors_within(g.lattice, np.zeros(3), 36.)
assert len(images) == 619
reference = real_layers(x, g, images)
large, small = ev.basis_values(x, 0, reference_values=reference)
large_p = large @ matrix
rho = ev.k_weights[0] * (np.sum(large_p * large.conj(), axis=1)
                         + np.sum((small @ matrix) * small.conj(), axis=(1, 2))).real
norm = np.linalg.norm(rho[sym].mean(axis=0))
print("points", len(x), "operations", len(sym), "36 bohr reference norm", norm)

# At fixed C, L, P only the large component changes. Contract each node's
# inverse and Lagrange matrix once, separately for W and its energy derivative.
weights = np.stack([s.boundary_inverse for s in samples]) @ ev.results[0].lagrange_matrices
w0 = weights.sum(axis=0)
w1 = sum((s.energy - g.reference_energy) * w for s, w in zip(samples, weights, strict=True))


def below_target(name, count, layers):
    diff = layers - reference
    delta = diff[0] @ w0 + diff[1] @ w1
    residual = ev.k_weights[0] * np.sum((2 * large_p + delta @ matrix) * delta.conj(),
                                        axis=1).real
    error = np.linalg.norm(residual[sym].mean(axis=0)) / norm
    assert np.isfinite(error)
    print(name, count, error)
    return error < 1e-7


def add_image(layers, offset):
    # Offset is either one common lattice vector or one per (point, site).
    cells = nearest + offset
    width = len(g.channels)
    for site in range(len(g.sites)):
        cols = slice(site * width, (site + 1) * width)
        translation = cells[:, site] @ g.lattice
        phase = np.exp(1j * (translation @ g.k))
        home = real_layers(x - translation, g, np.zeros((1, 3)))
        layers[:, :, cols] += home[:, :, cols] * phase[None, :, None]


def ranked_offsets(offsets, limit):
    # Stable integer ordering preserves the lexicographic tie break.
    flat = local.reshape(-1, 3)
    indices = np.empty((len(flat), limit), dtype=np.int16)
    shifts = D * offsets
    squared = np.sum(shifts**2, axis=1, dtype=np.int32)
    for start in range(0, len(flat), 2048):
        block = slice(start, start + 2048)
        y = flat[block]
        d2 = squared + np.sum(y**2, axis=1, dtype=np.int32)[:, None] - 2 * (y @ shifts.T)
        order = np.argsort(d2, axis=1, kind="stable")[:, :limit]
        # Every offset outside [-3,3]^3 is at least 3.5 cell lengths away.
        assert np.all(d2[np.arange(len(y)), order[:, -1]] < (3.5 * D)**2)
        indices[block] = order
    return indices.reshape(*local.shape[:2], limit)


offsets = np.array(list(product(range(-3, 4), repeat=3)), dtype=np.int32)
shell = np.sum(offsets**2, axis=1)
layers = np.zeros_like(reference)
print("family, count per source, projected relative L2")
for s in range(7):
    for offset in offsets[shell == s]:
        add_image(layers, offset)
    count = np.count_nonzero(shell <= s)
    if count == 27:
        cube = layers.copy()
        print("shell 27 4.134226049433787e-07 (evt-0136)")
    elif below_target("shell", count, layers):
        break

for name, pool, base in (("nearest", offsets, 0), ("cube+nearest", offsets[shell > 3], 27)):
    layers = np.zeros_like(reference) if base == 0 else cube.copy()
    ranks = ranked_offsets(pool, 81 - base)
    for i in range(ranks.shape[-1]):
        add_image(layers, pool[ranks[:, :, i]])
        if below_target(name, base + i + 1, layers):
            break
