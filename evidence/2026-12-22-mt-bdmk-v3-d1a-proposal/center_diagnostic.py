"""Two-site saved-image diagnostic, not the eight-carbon V3-D1a gate."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import bdmk_fixture
from nmto_d1a_images import _boundary_probes, _symmetry_charts
from nmto_d1a_report import IMAGE_FLAG, make_probes
from nmto_d1a_trace import real_layers
from pymuffintin.mto.periodic import _vectors_within
from pymuffintin.mto.periodic_density import nearest_sites, real_spherical_harmonics_with_gradients


def clipped_p_term(ev, points):
    """Only replace the atomic p radial factor u(r0) by u(r0)*r/r0 at roundoff displacements."""
    lattice = ev.direct_lattice
    dx, sites = nearest_sites(points, lattice, ev.site_fractional, ev.muffin_tin_radii)
    radius = np.linalg.norm(dx, axis=1)
    tiny = (sites >= 0) & (radius > 0) & (radius < 1e-12)
    print("near-center points, max r [bohr]:", tiny.sum(), radius[tiny].max())
    lag = ev.results[0].lagrange_matrices
    delta = np.zeros((len(points), lag.shape[-1]), dtype=complex)
    cols = np.flatnonzero([c.l == 1 for c in ev.channels])
    for site, center in enumerate(ev.site_fractional @ lattice):
        ids = np.flatnonzero(tiny & (sites == site))
        if not len(ids):
            continue
        y, _ = real_spherical_harmonics_with_gradients(dx[ids], ev.channels)
        phase = np.exp(1j * ((points[ids] - dx[ids] - center) @ ev.k_cartesian[0]))
        z = ev.radial_samples[site, 1]
        radial = z.large[:, 0] / z.boundary_values
        scale = radius[ids] / z.mesh_radii[0] - 1
        delta[ids] = np.einsum("p,pc,e,ecb->pb", phase * scale, y[:, cols], radial,
                               lag[:, site * len(ev.channels) + cols])
    return delta


def diagnose(split, ev, matrices, logged):
    print("\n", split, sep="")
    g = ev.periodic_samples[0][0].geometry
    assert len(g.sites) == 2 and g.lattice_radius == 12 and g.usw_split == split
    endpoints, pairs = _boundary_probes(ev.site_fractional)
    wrapped, _, _ = make_probes(ev)
    n = len(wrapped)
    orig = _symmetry_charts(ev, wrapped, endpoints)
    # Here the two sites are exactly (0,0,0) and (1/4,1/4,1/4).
    shifts = ev.symmetry.translations
    exact = np.rint(4 * shifts) / 4
    assert np.max(abs(exact - shifts)) < 1e-12
    ideal = replace(ev, symmetry=replace(ev.symmetry, translations=exact))
    canonical = _symmetry_charts(ideal, wrapped, endpoints)
    boundary = orig.copy()
    side = canonical[:, n:]
    on_face = (side == 0) | (side == g.lattice[0, 0])
    boundary[:, n:][on_face] = side[on_face]
    print("changed side selections:", (abs(boundary - orig) > 0.5 * g.lattice[0, 0]).sum())
    points, index = np.unique(np.stack((orig, boundary, canonical)).reshape(-1, 3),
                              axis=0, return_inverse=True)
    index = index.reshape(3, *orig.shape[:2])
    near = clipped_p_term(ev, points)
    images = _vectors_within(g.lattice, np.zeros(3), 36.)
    short = real_layers(points, g)
    tail = real_layers(points, g, images[np.linalg.norm(images, axis=1) > 12.])
    # Same two finite sums and fixed C, L, P as the rehearsal. No new solve.
    print("bohr variant          max_abs[e/bohr^3] relative_max    non_corner_abs    worst pair [fractional]")
    corners = np.all((endpoints == 0) | (endpoints == 1), axis=1)
    noncorner = ~np.all(corners[pairs], axis=1)
    for cutoff, real in ((12, short), (36, short + tail)):
        large, small = ev.basis_values(points, 0, reference_values=real if g.moment else real[0])
        small_sq = np.sum((small @ matrices[0]) * small.conj(), axis=(1, 2))
        for label, which, basis in (("original", 0, large), ("face-only", 1, large),
                                    ("p-only", 0, large + near), ("exact-shift", 2, large)):
            raw = ev.k_weights[0] * (np.sum((basis @ matrices[0]) * basis.conj(), axis=1) + small_sq).real
            sym = raw[index[which]].mean(axis=0)
            err = np.abs(sym[n:][pairs[:, 1]] - sym[n:][pairs[:, 0]])
            peak = err.max()
            rel = peak / np.max(np.abs(sym))
            print(f"{cutoff:4} {label:15} {peak:.10e} {rel:.10e} {err[noncorner].max():.10e}",
                  endpoints[pairs[err.argmax()]].tolist())
            assert np.isfinite(sym).all()
            if label == "original":
                key = f"image_{cutoff}_boundary_one_sided_symmetry_mismatch_max_abs"
                assert abs(peak - logged["images " + split, key]) <= 1e-12
            if cutoff == 36:
                print("  above original diagnostic flag:", bool(rel > IMAGE_FLAG))


path = Path(sys.argv[1])
log = [json.loads(row) for row in (path / "images.jsonl").read_text().splitlines()]
assert log[-1]["mode"] == "rehearsal" and log[-1]["name"] == "COMPLETE"
values = {(row["section"], row["name"]): row.get("value") for row in log}
for split, stem, key in (("reference", "control", "control_sha256"),
                         ("first-moment", "first-moment", "candidate_sha256")):
    archive = path / (stem + ".npz")
    digest = sha256(archive.read_bytes()).hexdigest()
    assert digest == log[-1][key]
    print(archive, digest)
    evaluator, p = bdmk_fixture._load_archive(archive, split, legacy=split == "reference")
    diagnose(split, evaluator, p, values)
