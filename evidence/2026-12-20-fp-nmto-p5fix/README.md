# fp-nmto P5 fit_omt_shells fix (evt-0110)

Copied from `/tmp/nmto-lead/P5fix/` (not durable). The packet's own
`README.md` is saved here as `report.md`; the other files keep their
names. The packet was reviewed on local commits `c1fc26f`, `a8a111e`,
`1e53dfd`, and `050eb7b` on `8335e95`; they landed on pymuffintin `main`
as `c71c4fc` (fix) and `a11aac7` (tests).

- `report.md`: selection rule, why 15, results, Galerkin pointer.
- `measurements.md`: first-step tails, bands, and the primitive OMT
  comparison; MEASURE rows from `tests.log` (29 serial, 7 per rank on
  two MPI ranks, pre-commit tree on `8335e95`).
- `review.md`: dense gains, per-level joint gains, primitive tails by
  revision, sampling geometry; `review-tests.log` (12 passed) and
  `resolved-tests.log` (the original dense run, 1 failed 1 passed, see
  `review.md` §1). `review.patch` and `stage.patch` are the reviewed
  diffs; `omt_a8a111e.py` and `gain_observer.py` drive the selector
  comparison.
- `galerkin.md`: design estimate only, not scheduled.

Relative links in the copies point into `/tmp/nmto-lead/`:
`../regression/*` is `../2026-12-20-fp-nmto-p5-regression/`, and
`../P5/gate.log` is `../2026-12-20-fp-nmto-s1v2/gate.log`. The absolute
link to `tests/nmto_cubic.py` is the file landed in `a11aac7`.

`landing-tests.log` (added with evt-0112) is the landing-commit run on
`a11aac7`, header with the SHA and commands, output copied from the
retained terminal transcript without a rerun: 31 serial passed and 7
passed on each of two MPI ranks.
