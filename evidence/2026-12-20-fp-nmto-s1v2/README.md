# fp-nmto G-FPNMTO-S1v2 run (evd-0032)

Copied from `/tmp/nmto-lead/P5/` (not durable). `gate.log` holds the
original S1 preregistration, the revised preregistration under the
2026-12-20 user decision, and the single formal run on the local `P5` tip
`57363f6`. `p4-energy.txt` is the native-knot `P4` single-step energy the
run wrote and compared against; the `P4` source was a `git archive` of
`308638e` and is not copied. `runner-edit.patch` is the runner and
fixture-README change folded into `db71d71`; `S1-report.md` and
`revised-tests.log` record the result and the focused tests. The
pre-run risk analysis is `../2026-12-20-fp-nmto-p5-s1-hold/S1.md`.

## Q2 step-size diagnostic (evd-0033; not a gate run, no verdict)

`q2_steps.py` reruns the S1 Q2 continuity probe with the registered
one-sided five-point quartics at h = 4e-3, 2e-3, 1e-3, and 5e-4 bohr;
`q2-steps.md` is its full output (written with `tee`), including the
command.

## P5 landing (evt-0106)

`landing-tests.log` records the focused tests on the landed `main` commit
`8335e95` (53 serial; 11 per rank on two ranks). No gate was rerun.
