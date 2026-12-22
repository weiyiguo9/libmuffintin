"""Eight-site first-moment + nearest-25 diagnostic only (evt-0140)."""

from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import bdmk_fixture as fixture
from nmto_d1a_trace import _angular, _hankel, _regular, real_layers
from pymuffintin.mto.periodic import PeriodicUswGeometry


TAG = "diagnostic-first-moment-nearest25"
OFFSETS = np.array(list(product(range(-2, 3), repeat=3)))
SQUARED = np.sum(OFFSETS**2, axis=1)


class Nearest25(PeriodicUswGeometry):
    """Cubic, equal-radius s,p sources and one irreducible k point."""

    def __post_init__(self, shared):
        if self.usw_split == TAG:
            object.__setattr__(self, "usw_split", "first-moment")
        super().__post_init__(shared)
        assert self.moment is not None and shared is None
        assert np.array_equal(self.lattice, self.lattice[0, 0] * np.eye(3))
        assert np.all(self.radii == self.radii[0])
        # Image membership changes across a sphere. Project the same pair
        # evaluated below, rather than a center-selected addition theorem.
        z, weights = np.polynomial.legendre.leggauss(64)
        phi = (np.arange(128) + .5) * (2 * np.pi / 128)
        sine = np.sqrt(1 - z**2)[:, None]
        directions = np.column_stack(((sine * np.cos(phi)).ravel(),
                                      (sine * np.sin(phi)).ravel(), np.repeat(z, 128)))
        projection = _angular(directions, self.channels).T * np.repeat(weights * np.pi / 64, 128)
        trace = np.concatenate([projection @ self.reference_values(site + a * directions)
                                for site, a in zip(self.sites, self.radii, strict=True)], axis=1)
        object.__setattr__(self, "reference_boundary", trace[0])
        object.__setattr__(self, "moment", self.moment._replace(boundary=trace[1]))

    def reference_values(self, points, *, k_cartesian=None):
        if k_cartesian is not None:
            assert np.array_equal(k_cartesian, self.k[None])
        size = self.lattice[0, 0]
        phase = np.exp(1j * (OFFSETS @ self.lattice @ self.k))
        a = self.radii[:1]
        energy = self.reference_energy
        j, je = _regular(energy, a)
        h, he = _hankel(energy, a)
        degrees = [c.l for c in self.channels]
        delta = (points[:, None] - self.sites).reshape(-1, 3) / size
        layers = np.empty((2, len(delta), len(degrees)), complex)
        for start in range(0, len(delta), 4096):
            block = slice(start, start + 4096)
            cells = np.floor(delta[block] + .5)
            local = delta[block] - cells
            # At least 26 members of the 3-cube lie strictly within 2.5 L;
            # nothing outside the 5-cube can enter. Omit common |local|^2.
            keys = SQUARED - 2 * (local @ OFFSETS.T)
            ids = np.argsort(keys, axis=1, kind="stable")[:, :25]
            phases = phase[ids] * np.exp(1j * (cells @ self.lattice @ self.k))[:, None]
            dx = ((local[:, None] - OFFSETS[ids]) * size).reshape(-1, 3)
            r = np.linalg.norm(dx, axis=1)
            angular = _angular(dx / np.where(r == 0, 1., r)[:, None], self.channels)
            outside, outside_dot = _hankel(energy, np.maximum(r, a))
            value = j * outside
            derivative = je * outside + j * outside_dot
            inside = r < a
            if np.any(inside):
                regular, regular_dot = _regular(energy, r[inside])
                value[:, inside] = h * regular
                derivative[:, inside] = he * regular + h * regular_dot
            for layer, radial in zip(layers, (value, derivative), strict=True):
                waves = (angular * radial[degrees].T).reshape(len(ids), 25, -1)
                layer[block] = -2 * np.einsum("pt,ptc->pc", phases, waves)
        pair = layers.reshape(2, len(points), -1)
        return pair if k_cartesian is None else pair[None]


def load_candidate(path):
    # The diagnostic tag deliberately fails the ordinary archive loader.
    with patch.object(fixture, "PeriodicUswGeometry", Nearest25):
        return fixture._load_archive(path, TAG, legacy=False)


def exercise_layer(report):
    rehearsal = Path.home() / "tmp/nmto-lead-archive/V3-D1a/rehearsal/first-moment.npz"
    old, _ = fixture.load_first_moment(rehearsal)
    g = old.periodic_samples[0][0].geometry
    points = np.array([[0., 0., 0.], [.2371, .4234, .6107], [-.1023, .0338, .6971],
                       [1.2371, -.5766, .6107]]) @ g.lattice
    actual = Nearest25.reference_values(g, points)
    translations = np.array(list(product(range(-4, 5), repeat=3)))
    expected = np.empty_like(actual)
    for site, center in enumerate(g.sites):
        cols = slice(site * 4, site * 4 + 4)
        for p, point in enumerate(points):
            distances = np.linalg.norm((point - center) / g.lattice[0, 0] - translations, axis=1)
            images = translations[np.argsort(distances, kind="stable")[:25]] @ g.lattice
            expected[:, p, cols] = real_layers(point[None], g, images)[:, 0, cols]
    for i, name in enumerate(("W", "W_dot")):
        report.compare("two-site direct " + name, actual[i], expected[i], 2e-9)


def run(out):
    import libmuffintin._native as native
    from check_nmto_d1a import _invariants
    from nmto_d1a_report import NATIVE_SHA256, REPLAY_ATOL, REPLAY_RTOL, Report
    from pymuffintin.mto import scf

    assert sha256(Path(native.__file__).read_bytes()).hexdigest() == NATIVE_SHA256
    assert sha256(fixture.ARCHIVE.read_bytes()).hexdigest() == fixture.UNTAGGED_CONTROL_SHA256
    report = Report(out / "solve.jsonl", "diagnostic")
    report.section = "nearest25"
    exercise_layer(report)
    candidate = out / "candidate.npz"
    with TemporaryDirectory(dir=out) as tmp:
        raw = Path(tmp) / "solve.npz"
        with patch.object(scf, "PeriodicUswGeometry", Nearest25):
            fixture.freeze(raw, usw_split="first-moment")
        with np.load(raw) as data:
            arrays = dict(data)
        for key, array in arrays.items():
            report.finite(key, array)
        arrays.update(usw_split=TAG, moving_image_count=25)
        with candidate.open("xb") as stream:
            np.savez_compressed(stream, allow_pickle=False, **arrays)
    print("candidate sha256", sha256(candidate.read_bytes()).hexdigest())
    ev, matrices = load_candidate(candidate)
    g = ev.periodic_samples[0][0].geometry
    for name, trace in (("B_star", g.reference_boundary), ("B_star_dot", g.moment.boundary)):
        report.record(name + " max adjoint defect", np.max(abs(trace - trace.conj().T)))
    replay = ev.raw_density(arrays["replay_points"], matrices)
    stored = arrays["replay_raw_density"]
    report.absolute("scaled replay", (replay - stored) / (REPLAY_ATOL + REPLAY_RTOL * abs(stored)),
                    np.zeros_like(stored), 1.)
    _invariants(candidate, ev, matrices, report)
    with np.load(fixture.ARCHIVE) as control:
        de = arrays["eigenvalues"][:, :16] - control["eigenvalues"][:, :16]
        report.record("occupied window max abs change Ha", np.max(abs(de)))
    report.stream.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
