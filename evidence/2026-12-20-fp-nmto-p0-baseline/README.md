# fp-nmto P0 baseline packet

Copied from the review packet `/tmp/nmto-lead/P0/` (not durable).
The local commit named below, `a39ce34`, landed on pymuffintin `main` as
`b1f408299c7615d446bdcbb0a992bd7f47b26cd2`; fixtures and
`tests/test_nmto_baseline.py` live there under `tests/data/nmto/`.
Not copied: `stage.patch`, the two-dot `stat.txt`, and the staged data.
`capture.py` and `freeze.py` were `staging/tests/` in the packet.

---


Local fp-nmto commit a39ce34c096f0bb91e3bf96ea858b765d5dc792e, not pushed.
The numerical source was pristine pymuffintin c65361493bb14d0d54525005c623ee9d9a3dfb86
with the isolated libmuffintin f79d2ceeb3f24bbd2961af637466254523938d76 wheel.
This is reference generation, not an R1, I1 or S1 gate result.

- stage.patch is the requested format-patch against origin/main. While P0
  was running origin/main advanced to 31dd5e4 (DMK). The requested two-dot
  stat.txt therefore includes the reverse of that unrelated commit.
  stage-only-stat.txt uses the common base c653614 and shows P0 alone.
- environment.md, build.log, freeze.txt, shared-freeze.txt and deps.txt
  document the fixed Python and native environment.
- preflight.log includes the stale shared module check, the initial
  checkpoint and continuity capture, and the failed two-iteration attempt.
  staging/tests/freeze.py is that original, superseded script. Its
  atomic_start and continuity outputs were kept, not regenerated.
- tests.log contains the successful capture and the focused input tests.
  staging/tests/capture.py is the revision-specific observer; it copies
  original solver locals on return, before MPI window teardown, without
  replacing any computation. It uses the same inputs except for raising
  max-iterations from 2 to 60. Thresholds remain 1 Ha and 1 density RMS.
- history.tsv has one row per iteration, including the first, for every
  route and rank count. The last column measures the interval to the
  energy callback, including any mixing after the preceding callback.
  The wall times below include the entire SCF call on rank zero, including
  observation, MPI window teardown and restart creation, not input parsing.

| Route | MPI | Steps | SCF wall (s) | Mean (s/step) | Final E_tot (Ha/cell) |
|---|---:|---:|---:|---:|---:|
| spherical-mt | 1 | 4 | 57.324 | 14.331 | -75.41573512271798 |
| spherical-mt | 2 | 4 | 32.265 | 8.066 | -75.41573512271798 |
| omt | 1 | 4 | 46.585 | 11.646 | -75.30785681278005 |
| omt | 2 | 4 | 30.742 | 7.686 | -75.30785681278005 |

All four SCF calls together took 166.916 s. The last absolute energy
changes were 0.508608 and 0.477376 Ha and the last RMS values were 0.105381
and 0.105202, respectively. They satisfy the specified short-run criteria,
not production convergence. The largest unprojected anti-Hermitian norms
were 2.44e-15 (spherical-mt) and 0.0398741 (OMT); record only.

The two TOMLs and shared compressed checkpoint take 146661 bytes.
The four SCF archives take 455320 bytes and continuity.npz 1342 bytes.
All are small test dependencies and live in tests/data/nmto, so a replay
does not need the orphan harness branch. For the ledger, the run commands
and logs are here; no harness files were edited.
