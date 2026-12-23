"""One non-gate fixed-27 first-moment solve for the paired D2 study."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import libmuffintin._native as native
import numpy as np

import bdmk_fixture as fixture
from check_nmto_d1a import _invariants
from nmto_d1a_report import NATIVE_SHA256, REPLAY_ATOL, REPLAY_RTOL, Report


out = Path(sys.argv[1])
candidate = out / "first-moment.npz"
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert revision == "828c9f8d3322c03634865e4d564484225b8e205d"
assert not subprocess.check_output(["git", "status", "--porcelain"])
assert sha256(Path(native.__file__).read_bytes()).hexdigest() == NATIVE_SHA256
assert sha256(fixture.ARCHIVE.read_bytes()).hexdigest() == fixture.UNTAGGED_CONTROL_SHA256
print("pymuffintin", revision, "native", native.__file__, NATIVE_SHA256)
print("control", fixture.ARCHIVE, fixture.UNTAGGED_CONTROL_SHA256)
report = Report(out / "solve.jsonl", "diagnostic")
with report.stream:
    report.section = "fixed27"
    fixture.freeze(candidate, usw_split="first-moment")
    digest = sha256(candidate.read_bytes()).hexdigest()
    ev, matrices = fixture.load_first_moment(candidate)
    for samples in ev.periodic_samples:
        g = samples[0].geometry
        assert len(g.sites) == 8 and g.lattice_radius == 12 and len(g.translations) == 27
        assert g.usw_split == "first-moment"
    with np.load(candidate) as data, np.load(fixture.ARCHIVE) as control:
        for key in data.files:
            report.finite(key, data[key])
        replay = ev.raw_density(data["replay_points"], matrices)
        saved = data["replay_raw_density"]
        scaled = (replay - saved) / (REPLAY_ATOL + REPLAY_RTOL * abs(saved))
        report.absolute("scaled replay", scaled, np.zeros_like(saved), 1.)
        _invariants(candidate, ev, matrices, report)
        shift = data["eigenvalues"][:, :16] - control["eigenvalues"][:, :16]
        report.record("first 16 max abs shift Ha", np.max(abs(shift)))
    report.emit("COMPLETE", candidate_sha256=digest)
