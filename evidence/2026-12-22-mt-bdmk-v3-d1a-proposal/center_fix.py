"""evt-0133: check the two archived rehearsal fields without a new solve."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from bdmk_fixture import _load_archive
from nmto_d1a_images import _boundary_probes, _symmetry_charts, image_diagnostic
from nmto_d1a_report import Report, make_probes
from pymuffintin.mto.electrons import interpolate_nmto_basis
from pymuffintin.mto.periodic import evaluate_energy_nodes
from pymuffintin.mto.usw import free_radial_ratio, real_spherical_harmonics


def check_center(ev):
    # Atom zero is the origin. On +x the angles are fixed and all l>0
    # contributions to the atomic solution vanish at the origin.
    direction = np.array([[1., 0., 0.]])
    angular = real_spherical_harmonics(direction, ev.channels)[0]
    fraction = np.array([0., 1e-11, 0.5, 1.])
    r0 = ev.radial_samples[0, 1].mesh_radii[0]
    radii = fraction * r0
    points = radii[:, None] * direction
    nodes = evaluate_energy_nodes(ev.periodic_samples[0], points)
    for col, channel in enumerate(ev.channels):
        l = channel.l
        z = ev.radial_samples[0, l]
        assert z.inverse_speed_of_light == 0 and z.mesh_radii[0] == r0
        first = z.large[:, 0] / z.boundary_values
        free = np.stack([free_radial_ratio(l, e, radii, ev.muffin_tin_radii[0])
                         for e in ev.interstitial_energies])
        nodes[:, :, col] += angular[col] * (first[:, None] * fraction**l - free)
    expected = interpolate_nmto_basis(nodes, ev.results[0].lagrange_matrices)
    actual, _ = ev.basis_values(points, 0)
    error = np.max(np.abs(actual - expected))
    print("center basis max abs:", error)
    assert error <= 1e-11


def check_images(ev, matrices):
    wrapped, _, shifted = make_probes(ev)
    endpoints, _ = _boundary_probes(ev.site_fractional)
    charts = _symmetry_charts(ev, wrapped, endpoints)[:, len(wrapped):]
    inward = np.where(endpoints == 1, -1, 1)
    expected = []
    for op in ev._symmetry_operations():
        # In this diamond fixture shifts are exact multiples of 1/4.
        shift = np.rint(4 * ev.symmetry.translations[op]) / 4
        rotation = ev.symmetry.rotations[op]
        x = (endpoints - shift) @ rotation
        side = np.where(inward @ rotation < 0, 1 - (-x % 1), x % 1)
        expected.append(side @ ev.direct_lattice)
    error = np.max(np.abs(charts - expected))
    print("boundary chart max abs [bohr]:", error)
    assert error <= 1e-12

    points = np.vstack((wrapped, shifted.reshape(-1, 3)))
    with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
        report = Report(Path(folder) / "images.jsonl", "rehearsal")
        with report.stream:
            image_diagnostic(ev, matrices, points, report)
        rows = map(json.loads, report.path.read_text().splitlines())
        values = {row["name"]: row.get("value") for row in rows}
    for radius in (12, 36):
        mismatch = values[f"image_{radius}_boundary_one_sided_symmetry_mismatch_relative"]
        print(f"{radius} bohr relative one-sided density mismatch:", mismatch)
        if radius == 36:
            assert mismatch <= 1e-8


root = Path(sys.argv[1])
record = json.loads((root / "images.jsonl").read_text().splitlines()[-1])
assert record["mode"] == "rehearsal" and record["name"] == "COMPLETE"
for split, stem, key in (("reference", "control", "control_sha256"),
                         ("first-moment", "first-moment", "candidate_sha256")):
    archive = root / (stem + ".npz")
    digest = sha256(archive.read_bytes()).hexdigest()
    assert digest == record[key]
    print(split, digest)
    ev, matrices = _load_archive(archive, split, legacy=split == "reference")
    assert len(ev.site_fractional) == 2 and ev.periodic_samples[0][0].geometry.lattice_radius == 12
    check_center(ev)
    check_images(ev, matrices)
print("PASS")
