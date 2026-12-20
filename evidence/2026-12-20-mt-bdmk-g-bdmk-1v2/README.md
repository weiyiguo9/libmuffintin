# mt-bdmk G-BDMK-1v2 run (evd-0034)

Copied from `/tmp/nmto-lead/D1b/` (not durable).

- `gate-fix.log`: the single formal G-BDMK-1v2 run, with revisions,
  wheel and fixture hashes, the fixed quadrature, environment, and
  command at the top. The runner `tests/check_bdmk_1.py` at `6f2f65b` is
  byte-identical to `../2026-12-20-mt-bdmk-g-bdmk-1/check_bdmk_1.py`, so
  it prints the original G-BDMK-1 label.
- `sanity-fix.md`: input admission before the run, not gate quantities
  (N_occ, regional N_rep, occupied band range, OMT controls, surface
  jumps). Its `surfaces.py` and `surfaces.log` links resolve in
  `../2026-12-20-mt-bdmk-g-bdmk-1/` (script byte-identical).
- `tests-fix.log`: fixture generation with its sha256 and the two
  projection tests.
- `surfaces-fix.log`: full surface-probe output behind `sanity-fix.md`.

The earlier aborted start is `../2026-12-20-mt-bdmk-g-bdmk-1v2-abort/`
(evt-0108).

## Failure analysis (evd-0035)

`analysis-fix.md` analyses the logged evd-0034 output: recovered split
geometry, error location, leaf-count attainability, and the regularity of
the represented density at $a_R$ and $s_R$. No new tree projection, gate
quadrature, or gate score. Each `.log` begins with its exact command and
sits beside its script: `split_geometry`, `orbit_tails`, `balance_counts`,
`join_and_radial`, and `cusp_model` (a manufactured model with no project
code).
