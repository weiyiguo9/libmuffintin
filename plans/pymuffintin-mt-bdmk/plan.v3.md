# OMT on Box-DMK: measure accuracy and cost before choosing a density representation

- Workstream ID: `pymuffintin-mt-bdmk`
- Plan version: 3
- Approval: research direction adopted by the user 2026-12-22 and `V3-D1a` alone authorized within a stated scope, no run or landing authorized beyond that scope (`evt-0129`: derivation, acceptance proposal, implementation, local development tests, and local commits; formal numerical runs wait for the user's approval of the criteria; no merge, push, or later stage; proposed in `evt-0128`)
- Supersedes on adoption: [v2](plan.v2.md) and the remaining execution order and acceptance policy of [v1](plan.v1.md). Retain the landed kernels and the mathematics of v1 sections 1.1–1.2 except where specified below.
- Repositories: `weiyiguo9/pymuffintin` `1e02beb` (plus doc 02 at `471ee96`); paired `weiyiguo9/libmuffintin` `03e4fc1` for the frozen input. These are provenance, not a claim about an installed extension.
- Status source: false; state lives in `ledger.md` and `STATUS.md`.

## 1. Decision and starting point

**How expensive is it to put the whole OMT valence density on the tree at a
useful accuracy?** Keep that path even if it proves expensive. Measure it
first; later compare a local decomposition on the same physical problem.
Neither a cheap direct projection nor a speedup from local corrections is
assumed. Do not redesign ordinary MT to answer this question.

Use the eight-carbon periodic cubic diamond case, active shells
($a_R=1.4$, $s_R=1.75$ bohr), three energy nodes, Schrödinger channels
and LDA-PW92. Start from [the frozen input description](https://github.com/weiyiguo9/pymuffintin/blob/1e02beb/tests/data/bdmk/README.md)
and `tests/nmto_cubic.py`. This is a corrected **first step**, not a
converged state. The post-P6 archive has $N_{\mathrm{occ}}=32$ and an unscaled
regional count of 32.18803439. Neither is the tree's integration reference.

- Reuse D0, D1a, D2a and D3x (tree/DMK, projection, analytic electrostatics,
  XC overlay). D1b landed **unaccepted** at `1e02beb`. `G-BDMK-1` and
  `G-BDMK-1v2` remain FAIL (evd-0029, evd-0034). In the latter, the next
  partition needed 8,352 leaves; it was not sampled. That run predates
  the current fixture. Do not rerun either gate.
- At finite cutoff the represented OMT density is generally only $C^2$ at
  both seams. The [first-moment model](../../evidence/2026-12-20-nmto-seams/C1d/README.md)
  gives 15,072 → 8,128 leaves by peak and 12,832 → 6,784 by global $L^2$.
  These are separate frozen-coefficient forecasts, not new solves,
  interchangeable errors or budgets. The model omits the 15 interior
  spline knots. See [ADR-0008](../../decisions/ADR-0008-omt-fit-and-octree-open-decisions.md)
  A2, A4–A5 and B1–B6 for the outstanding decisions.

## 2. Public choices and limits

Keep the existing SCF driver. `full-potential` selects a complete route:
`regional-fft` (unchanged default and comparator), `double-augmentation`
(separate, deferred), or `mt-bdmk`. Only the last has a density choice.
Target input, **not executable today**:

```toml
[task.scf.nmto]
full-potential = "mt-bdmk"
reference-potential = "omt"
potential-radius-scale = 1.25

[task.scf.nmto.bdmk]
density = "global-tree"
```

| DMK reference | `global-tree` | `local-decomposition` |
|---|---|---|
| `omt` | First implementation, active-shell Schrödinger only | Second experiment after the cost report |
| `spherical-mt` | Out of scope | Deferred |

Reference construction and density representation are independent choices,
not a promise that every pair works. Validate Python and TOML consistently.
Reject unavailable combinations before solving; reject a DMK table on other
routes. No fallback, no new generic solver menu. A frozen driver does not
enable SCF. Record the actual recipe and settings in results. Keep existing
`regional-fft` inputs working; do not implement DA, scalar-relativistic DMK,
general lattices, open boundaries, PBE or lossless tree restart here.

## 3. Work order

The prefix `V3-` distinguishes these steps from historical D1b, D2a, D3x
and the old D4. Finish and report one authorized step at a time.

### V3-D1. Improve the upstream OMT representation, one change at a time

These are FP-NMTO changes, not DMK algorithms. Keep the original frozen
input as a control; never silently reinterpret its stored boundary data
with a new evaluator. Use the same external input, energy nodes, basis,
cutoffs and P6 degree-seven, two-free-mode fit. Recompute the affected
radials, boundary data, basis, corrections, bands, occupations and density
for each candidate. Do not subtract jumps from a frozen density and call
that a corrected solve.

1. **V3-D1a, first and independent: hard-sphere first energy moment.**
   Start from [doc 02](https://github.com/weiyiguo9/pymuffintin/blob/471ee96/doc/02_periodic_nmto_seams.md)
   sections 1.2 and 3.1. For $\delta_i=\epsilon_i-\epsilon_*$ and
   $R_j=(t_q-\epsilon_j)^{-1}$, use the split

   ```math
   W_*+\delta_i\partial_\epsilon W_*
   \quad\text{in real space},\qquad
   R_i-R_*-\delta_i R_*^2=\delta_i^2 R_i R_*^2
   \quad\text{in reciprocal space}.
   ```

   Replace, do not add to, the old residual. Use the same split in
   `PeriodicUswGeometry.sample`, the real layer and trace, analytic energy
   derivative, inverse and slopes, `evaluate_energy_nodes` and shared
   geometry/node arrays in `scf.py`. Cover the actual density and matrix
   consumers, not just point evaluation. Account for shared regional paths
   explicitly. No change to radial integration, splines or the fit.
   Check consistent boundary and energy derivatives and cancellation of the
   third/fourth Fourier jumps; do not require zero fifth jump or unchanged
   finite-cutoff bands. Report the band window, occupied and represented
   charge, local errors and cost separately.
2. **V3-D1b, independent native change:** let pymuffintin supply the
   polynomial OMT well at the arithmetic RK midpoints of shell panels.
   Keep the native linear $rV$ rule for ordinary panels and callers without
   these data. The homogeneous and energy-sensitivity stages must use the
   same potential. Recompute boundary jets. Compare with the continuous
   well and unchanged ordinary path, not a tighter integration of the old
   reconstructed well. Pair and pin both source revisions and the build.
3. **V3-D1c, only after D1b:** assess the outer interpolation on consistent
   samples. The enriched quintic is a candidate, not a required change.
   Measure what happens across the whole shell, including internal knots;
   do not trade smaller endpoint jumps for worse leaf errors. No change
   to the fitted potential space or additional energy nodes without a new
   decision. See [the radial controls](../../evidence/2026-12-20-nmto-seams/C1b/README.md).

For D1a use the seven [saved boxes and probes](../../evidence/2026-12-20-nmto-seams/C1d/probes.csv)
plus the four [surviving-orbit representatives](../../evidence/2026-12-20-nmto-seams/C1d/drivers.csv):
L3 `(0,0,5)` and L4 `(0,1,2)`, `(0,1,3)`, `(0,2,2)`. Fix the extra probe
coordinates and scoring rule before evaluating either side; use identical
direct-vs-interpolated peak and weighted $L^2$ comparisons before and after.
The four are post hoc diagnostics. These eleven boxes test attribution,
not total leaves. See the [archive index](../../evidence/2026-12-20-nmto-seams/README.md)
for the saved arrays. At handoff identify the exact upstream revision to
freeze for D2. Perfect smoothness is not a prerequisite for measuring cost.

### V3-D2. Measure `omt` + `global-tree`

Preserve `tests/check_bdmk_1.py` as the historical check. Use a separately
specified study without its 4,096-leaf abort. Compare the original post-P6
input and the selected rebuilt input with their own matching evaluators.
Hold geometry, probe rule, marking policy, hardware and parallelism fixed.
Keep the slower baseline. If only one can be measured, report that result
without claiming a speedup.

- Start with first-kind Chebyshev $p=12$, `max_level=6`, projection target
  $10^{-7}$, symmetry and 2:1 balance. Retain local cusp refinement. Freeze
  the marking rule before sampling: the current tail indicator can miss
  a surface peak. Record independent violations and unresolved leaves at
  the cap; never use the indicator itself as a certificate.
- Compare the unscaled tree with the direct orbital evaluator on independent
  spherical/interstitial quadrature. Use the same $r\ge0.2a_R$ mask for
  relative volume-weighted $L^2$ and relative max (reference peak on the
  same set). Integrate charge over the **whole** cell before normalization.
  Keep the v2 accuracy comparisons ($10^{-7}$, $5\times10^{-7}$ and
  $10^{-7}$ e/cell respectively) separate from cost. A report at missed
  accuracy is useful, but is not an equal-accuracy comparison.
- Record final and intermediate samples, leaves per level and per atom,
  balance overhead, projection time, independent reference time separately,
  and peak memory. Set physical memory/time limits before the run. If they
  bind, report the last fully sampled tree and next requested partition,
  not a completed solve. The old leaf budget is a reference line only.

### V3-D3. Close electrostatics, then the SCF loop

**D3a: Poisson.** Reuse the approved frozen D2 polynomial. The initial
DMK tolerance is $10^{-7}$, independent of the projection target. Record
the actual compensation projection and tail cutoffs; `solve_electrostatics`
currently shares `tolerance` with the Gaussian cutoff. Do not resample
orbitals at $10^{-10}$ or derive `charge_tolerance` from the looser DMK
setting. Keep the v1 section 1.2 sign, self, image, gauge and energy conventions.

- Distinguish occupation, regional projection, independent quadrature and
  raw tree counts. For the physical solve, propose one valence factor
  $N_{\mathrm{occ}}/N_{\mathrm{tree,raw}}$ before both exponent cases.
  Confirm the normalization and charge bounds before execution. Keep the
  same-solve extended cores unscaled. No per-exponent renormalization,
  fitted background or removal of a large net charge.
- Check the analytic neutral cell against independent Ewald, then the
  frozen system at $\alpha_R$ and $2\alpha_R$ on one common partition
  resolving both compensations. Check charge **before** mean removal,
  `ZeroCellMean` including the local shift, potential at fixed probes,
  electrostatic energy per atom, `coulomb` and `madelung` including cross
  terms. Common-tree cancellation alone cannot verify the energy.

**D3b: integration.** Wire the existing XC overlay, extended cores,
physical field to OMT fit, full-potential matrix correction, occupations,
density update and conservative union-tree mixing. Use the actual DMK
potential and input density for energy accounting. No regional substitution.
Compare in order: frozen potential with identical reference matrices,
one corrected step, then matched SCF with `regional-fft` on the same
upstream revision, basis, cell, $k$ mesh, temperature, functional and gauge.

Report the four valence and four conduction bands around the gap per
$k$, maximum discrepancy in meV, total-energy difference in meV/atom,
iteration history, Poisson time, time per step, total wall time and peak
memory. State reference limitations. **Neither 1 meV nor 1 meV/atom is
a pass condition.** No 0.3 meV reference-convergence prerequisite.
Nonconvergence is an outcome, not a converged energy comparison.

### V3-D4. Compare `local-decomposition` only after a separate decision

Use the same OMT orbitals and core data. In both representations,

```math
\rho_{\mathrm{tree}}=n_v-\sum_R p_R+\sum_R g_R,\qquad
\rho_R^{\mathrm{loc}}=n_{c,R}-Z_R\delta_R+p_R-g_R .
```

`global-tree` sets $p_R=0$; it still includes core/nuclear compensation.
The second path extracts a localized valence contribution. A hard-sphere
subtraction alone does not remove the outer seam. Specify angular moments,
overlap cross terms without double counting, local potentials and energies,
physical-density XC and matrix reconstruction before coding. Compare the
**reconstructed** density and total costs, including local work, at matched
achieved accuracy. Do not make DA or plain MT a dependency.

## 4. Execution and acceptance

| Hard correctness checks | Measurements, not pass criteria |
|---|---|
| Finite results, correct occupations, charge conservation, pre-removal neutrality, gauge, electrostatic accounting and solver correctness against declared references | Leaf count (including 4,096), timings, memory, SCF behavior, band and total-energy discrepancies versus regional FFT |

A cost study is not a gate. Preserve its settings and one row per planned
case. A run that fails an invariant, aborts or leaves accuracy unresolved
must say so. Do not tune the calculation until it meets a cost target.

The old, unrun `G-BDMK-2` and `G-BDMK-3` proposals do not govern v3.
Before each numerical stage, fix the input, reference, comparison metric,
resource budget and stopping rule. For correctness checks, agree on bounds
and register new IDs in [gates.md](../../gates.md) before the first run;
do not recycle a changed contract or infer a bound from the solver knob.
In particular, settle the Ewald and compensation-invariance error budgets
at the new working precision before D3a. Obtain separate run authorization.
One approved run per contract; stop on pass, otherwise use only its
predeclared diagnostic budget and hand off. No sweeps or automatic retries.

Record stage decisions in [the ledger](../../ledger.md). For a gate include
both relevant source revisions, native build provenance when used, exact
command, log and verdict. Keep one reviewable change per stage. A plan,
a numerical run, acceptance, landing and publication are separate decisions.
