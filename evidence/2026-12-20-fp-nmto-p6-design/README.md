# fp-nmto P6 design note (plan.v3, evt-0114)

`design.md` is the reviewed P6 design, copied verbatim from
`/tmp/nmto-lead/P6/design.md` (not durable). It lives here rather than in
`plans/pymuffintin-fp-nmto/` because a plan directory holds only
`plan.vN.md` and reference data the plan needs. `plan.v3.md` summarizes it
and carries the two review changes the note itself does not: the
whole-shell raw moment uses the exact per-mode angular mean
$`4\pi e^{i\mathbf{G}\cdot\mathbf{R}} j_0(|\mathbf{G}| r)`$ instead of
Lebedev points, and root-only assembly is acceptable in P6. Where the note
and plan.v3 differ, plan.v3 governs.

The note's links `../P5fix/review.md` and `../P5fix/measurements.md`
resolve to `../2026-12-20-fp-nmto-p5fix/`.

## Trial-space diagnostic (evt-0116)

`trial-space.md` is the design diagnostic behind the pre-run revision of
`G-FPNMTO-F1` and the fixed degree-seven trial space; `trial_space.py`,
`trial_projection.py`, and `trial-space.jsonl` are its script, scratch
projection, and unrounded output. `records.md` holds the unscored
first-step records of the first P6 implementation (local `2131563`, full
native-mesh quintic space) against `a11aac7`. Copied from
`/tmp/nmto-lead/P6/`. Not copied: the `records/` captures (`.npz`, JSON,
observer scripts) and the packet's `stage.patch`; links to them, and to
`../P5fix/`, point into `/tmp/nmto-lead/` (`../P5fix/` is
`../2026-12-20-fp-nmto-p5fix/` here). No F1 quantity was run.
