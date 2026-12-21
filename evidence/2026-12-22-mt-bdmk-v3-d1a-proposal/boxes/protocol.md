# V3-D1a · Eleven local density measurements for approval

**Prepared only. Neither side has been evaluated for this stage.**
This is an attribution measurement, not a gate or a leaf-count test.
Approve this protocol and authorize execution separately. The seven
historical controls are existing evidence; the four additional boxes
were selected **post hoc** from C1d. Their probe coordinates and the
rule below are fixed before any new evaluation. Do not repeat any of
the seven controls.

[Frozen coordinates](probes.npz) · [22 planned rows](plan.csv) ·
[Preparation](freeze.py) · [Preparation log](freeze.log) ·
[Future measurement driver, not run](measure.py)

## 1. Question and inputs

Does putting the hard-sphere first energy moment into the real layer,
with the matching reciprocal, boundary, derivative and matrix changes,
reduce local errors on the recomputed field? Do boxes previously
attributed to the outer seam retain error? Compare independent **first
corrected steps**, not a density with a Taylor term subtracted.

* **Before:** use the original old-split worktree at pymuffintin
  `1e02bebca7b5a8cfb2d91446685bf8510458d8eb`, with its unchanged
  `tests/bdmk_fixture.py::load_diamond()` and
  `tests/data/bdmk/diamond.npz`. SHA-256
  `f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631`.
  The fixture was generated on the continuous fit at `da5b8bf` with
  libmuffintin `03e4fc1`; the old evaluator reconstructs its matching
  envelopes. It is not the older failed-gate fixture.
* **After:** #7 supplies a separate immutable archive, its SHA-256, exact
  clean pymuffintin revision, native revision/build digest and generation
  record. Use that revision's first-moment evaluator and matching stored
  data. Recompute the affected radials, boundary data, basis, corrections,
  band solve, occupations and unscaled matrices upstream. Do not change
  the radial algorithm, sampled well, spline recipe or fit. Never load
  the control matrices with the new split. No generation in this packet.
* **Required interface, proposed to #7:** in the candidate worktree
  `tests/bdmk_fixture.py`, `load_first_moment(path: Path)` returns
  `(PeriodicNmtoBasisEvaluator, unweighted_density_matrices)`, same
  structure as the control. It must check the first-moment split
  identity of the supplied archive and rebuild only the matching
  evaluator, not regenerate an input. Retain `.density(points, matrices)`
  and replaceable `symmetry_operation_indices`. The driver selects one
  side per process launch. This is a requested interface, not a claim
  that the loader or archive exists. Resolve the binding and pin both
  inputs before starting **either** side. No implicit default split.
* **Same problem:** eight-C conventional diamond, the neutral-atom start
  and corrected regional-FFT step of `tests/nmto_cubic.py`, LDA-PW92,
  Schrödinger s,p, radii 1.4/1.75 bohr, P6 degree-seven fit with two
  free modes, energy nodes −0.35, 0.25, 0.85 Ha, reference −1 Ha,
  half-shifted 2×2×2 mesh, field/USW cutoffs 4/9 inverse bohr, lattice
  sum radius 12 bohr. Use all 192 operations and the evaluator's k
  weights, before charge rescaling. Band window, occupations, represented
  charge and solve cost belong in the upstream record, not these norms.

## 2. Coordinates fixed without density sampling

Cell origin zero, Cartesian axes in lattice order, width
$L=6.740879853675$ bohr. At level $l$ the tuple $(i,j,k)$ is the
zero-based **lower corner index** in the positive periodic cell,
not a Morton row, an orbit ID, a signed offset or a nearest-site frame.
With $h=L/2^l$ the half-open box is $h((i,j,k)+[0,1)^3)$; evaluate
$x=h((i,j,k)+u)$ in bohr. Do not rotate, reflect or recenter probes.
For instance L5 (7,3,30) uses positive cell z, not a negative index.

The arrays in `probes.npz` are `boxes` (level,i,j,k), `offsets`,
`local` (dimensionless u), `xyz_bohr` (physical x) and
`weights_bohr3` (physical volume weight). For one-based ID n the
zero-based half-open point slice is `offsets[n-1]:offsets[n]`.
The physical positions, not a fresh random sequence, are authoritative.

| ID | Level (i,j,k) | Point slice | Cut sites, zero-based | Purpose |
|---:|---|---|---|---|
| 1 | 4 (2,1,1) | 0:1053 | 0:a, 4:a+s | Old 35; several interfering seams |
| 2 | 4 (3,0,0) | 1053:2105 | 0:a+s | Old 36; nearly axial, spans full shell |
| 3 | 4 (1,1,13) | 2105:3156 | 0:a | Isolated oblique hard cut |
| 4 | 4 (0,1,4) | 3156:4207 | 0:s, 4:s | Shared outer cuts |
| 5 | 5 (7,3,30) | 4207:5258 | 0:s | Periodic outer cut |
| 6 | 6 (13,0,0) | 5258:6309 | 0:a | Isolated fine hard cut |
| 7 | 6 (16,0,0) | 6309:7360 | 0:s | Isolated fine outer cut |
| 8 | 3 (0,0,5) | 7360:8411 | 0:s | Post hoc key 5; coarse outer cap, both policies |
| 9 | 4 (0,1,2) | 8411:9462 | 0:a, 4:s | Post hoc key 25; peak policy only |
| 10 | 4 (0,1,3) | 9462:10513 | 0:a+s, 4:s | Post hoc key 26; both policies |
| 11 | 4 (0,2,2) | 10513:11564 | 0:a+s, 4:a+s | Post hoc key 36; both policies |

IDs 1–7 copy the `probes` member of each matching
[`C1-leaves/L*.npz`](../../C1-leaves/) verbatim. Their identical first
1,051 local rows were checked when freezing. IDs 8–11 use exactly this
common block, mapped to the four fixed boxes. It comprises:

1. 1,024 interior scrambled Sobol points, originally
   `qmc.Sobol(3, scramble=True, seed=817).random_base2(10)`. Do not
   regenerate them from a seed or choose points from the new results.
2. 27 points in the tensor product of {0.002, 0.5, 0.998}, ij indexing,
   last coordinate fastest. These augment the peak only.
3. Only on the original IDs 1 and 2, retain their two and one historical
   witnesses respectively, also peak-only. Keep **both** coordinates
   of old 35. Add no extra witnesses on IDs 8–11.

SHA-256 of `probes.npz`:
`a1444dad3290296b2aeb88add0db01b7a758547e3797aa15aa24beecb6cd00cd`.
SHA-256 of `plan.csv`:
`7606e143306f9811e73196add7d5494e837b2582c3d6a7cebfedff8083db01de`.

## 3. Identical paired measurement

For each fresh box and side, evaluate the same symmetry-projected real
valence density directly at the 1,728 tensor nodes and separately at all
fixed probes in one batch. At index $j=0,\ldots,11$ the increasing
first-kind root is $t_j=(1-\cos((j+1/2)\pi/12))/2$. Use ij indexing
with z fastest. Each node and probe is averaged over operations before
interpolation; four MPI ranks take the sorted unique operation indices
in stride four, reduce the 48-operation averages with their weights and
divide by 192. No adaptive call, inter-box fit or orbit multiplier.

Use the degree-11 tensor barycentric interpolant of the nodal values,
one polynomial per box, weights proportional to
$(-1)^j\sin((j+1/2)\pi/12)$. At probe n define the signed error
$e_n=I_{11}\rho(x_n)-\rho(x_n)$. The two reports per box and side are

```math
P=\max_{n\ \mathrm{over\ all\ probes}} |e_n|,\qquad
Q=\sqrt{\sum_n w_n e_n^2},\qquad
w_n=\begin{cases}h^3/1024&0\le n<1024,\\0&\mathrm{otherwise}.\end{cases}
```

The driver evaluates Q as in the archive, square root of the mean of
the first 1,024 squared errors times $h^3$ inside the root. P is a
sampled maximum in e/bohr³ and Q an absolute physical L2 in
e/bohr$^{3/2}$. There is **no radial exclusion, relative denominator,
nuclear mask or global quadrature** in this local comparison. The
0.28-bohr mask from other work is not the saved rule. Compare before
and after side by side and report signed changes after minus before in
both quantities. Each side takes its own maximum on the same set.
No numerical improvement, ratio, cost or leaf threshold is required.

### Why seven archived controls are valid

The current control file's SHA-256 agrees with the original
[validation log](../../C1-leaves/validate.log) at the same revision.
The [original driver](../../C1-leaves/validate.py) and
[interpolator](../../C1-leaves/transfer.py) specify the same nodes,
signed error, symmetry average, probe order, mask and weights.
[C1d/probes.csv](../../C1d/probes.csv) reports their full-precision
`current_direct_peak` and `current_direct_l2`. Copy those two fields,
not `current_model_*`, for IDs 1–7 before. No old scores need to be
recomputed. The four new controls and all eleven after rows remain
unmeasured. A different control hash or evaluator is not authorization
to replace the seven historical values or evaluate them again.

## 4. Forecasts fixed before new sampling

All table entries are **peak / physical L2 in units of 1e-7**, not ratios.
The first column of values is historical direct evidence. The other
columns are frozen-coefficient model expectations only. Unrounded values
and source rule are in [plan.csv](plan.csv). A dash is unavailable,
not zero. No forecasts were recomputed.

| ID | Archived before | Current model | First-moment model |
|---:|---:|---:|---:|
| 1 | 5.063 / .3539 | 5.312 / .3308 | .7530 / .05750 |
| 2 | 7.902 / .5392 | 5.642 / .3848 | 1.075 / .06279 |
| 3 | 3.926 / .2381 | 3.517 / .2205 | .3898 / .02830 |
| 4 | 1.812 / .09104 | 1.424 / .07272 | 1.424 / .07272 |
| 5 | .1264 / .002259 | .1082 / .002231 | .1082 / .002231 |
| 6 | .08101 / .0007943 | .08204 / .0008049 | .0006720 / .000008893 |
| 7 | .02432 / .0002739 | .02165 / .0002230 | .02165 / .0002230 |
| 8 | — | 5.696 / .1794 | 5.696 / — |
| 9 | — | 5.139 / .1926 | 2.296 / — |
| 10 | — | 3.608 / .1517 | 3.608 / — |
| 11 | — | 5.573 / .3067 | 2.488 / — |

* **1–7:** C1d's model figures refer to exactly these probes. Look for
  reduction on the isolated hard cuts (3,6) and mixed cuts (1,2);
  the outer-only controls (4,5,7) are unchanged in the model, not
  constrained to remain so after a solve. Old 36 already showed a
  factor 1.40 mismatch on both current norms.
* **8–11:** [C1d/drivers.csv](../../C1d/drivers.csv) contains repeated
  policy rows; take the four distinct keys, not seven independent boxes.
  `M_peak` uses a dense whole-box search with local optimization,
  **not this probe maximum**. C1d stores no per-box post-fix weighted
  L2 forecast for them. The gain columns are changes in integrated
  squared error for whole orbit splits, not per-leaf L2. The displayed
  current comparators are [C1c/scores.csv](../../C1c/scores.csv) code
  0000 (whole-box peak and GL48³ L2), not saved direct controls. These
  four comparisons test the predicted pattern and scale, not equality
  to a different sampling rule. No model-informed peak search is added.
* **Interpretation:** IDs 8 and 10 should retain substantial outer-seam
  error, and 9 and 11 should improve but retain it. In C1d removing
  the hard term entirely gave the same marks as the first moment.
  None of the original seven represented these predicted splits.
  The four are selected on this outcome, not an unbiased validation
  sample. They cannot identify an individual derivative order from
  a measured net residual.

## 5. Budget, reporting and stopping rule

One comparison, four single-threaded MPI ranks, one box at a time.
No nesting, Rayon or concurrent sides. No fixture build is budgeted here.

| Side | Reused | New | Nodes | Probes | Density points | Raw symmetry images |
|---|---:|---:|---:|---:|---:|---:|
| Before | 7 | 4 | 6,912 | 4,204 | 11,116 | 2,134,272 |
| After | 0 | 11 | 19,008 | 11,564 | 30,572 | 5,869,824 |
| Total | 7 | 15 | 25,920 | 15,768 | 41,688 | 8,004,096 |

Historical timings were 32.79–46.48 s/box at four ranks (including
the old local model work). Allow about 2–3 min for the four controls
and 6–9 min for eleven at unchanged speed; the extra layer could cost
more. Reserve **30 min total wall time, 4 GiB total resident memory**
for this proposed measurement. At most 2,781 points per operation:
a complex 32-column layer is about 1.36 MiB per rank. Node, angular,
NUFFT and library workspaces dominate. Plan for several hundred MiB
per rank, reserve 1 GiB/rank; candidate runtime and RSS are estimates,
not measured. Monitor the allocation externally; the driver records
per-box elapsed time and the largest rank's process high-water RSS on
macOS, not aggregate RSS.

1. Wait for lead/user approval and a separate go-ahead. Pin the
   matching inputs, split labels, clean revisions, build and run commands
   first. Confirm the upstream physical input, occupations and charge
   record is available. If identity, provenance or a required invariant
   is unresolved, stop; do not substitute another input.
2. Run before once, then after once. [plan.csv](plan.csv) is the immutable
   22-row manifest. Each side writes 11 rows keyed by ID, level, ijk and
   side to its own new directory, including reuse status. Save new raw
   values (nodes then direct probes) and signed residuals by ID to avoid
   repeating the work. Retain both logs, cost and revisions. Compare
   paired rows, not totals or orbit-weighted sums.
3. Stop immediately on an execution failure, nonfinite data, unexpected
   input, or exhaustion of the resource allocation. Preserve completed
   rows and mark remaining manifest rows aborted/not run in the report.
   An unresolved result is unresolved. No retry, sweep, extra probes,
   threshold adjustment, rerun of closed work, or automatic next stage.
   Otherwise stop after the 15 new measurements even if the forecasts
   disagree. Zero extra numerical diagnostic runs. The previous factor-two
   modeling stop is **not** an acceptance criterion for this measurement.

### Proposed launch contract — do not execute now

Use a fresh zsh in the pinned matching worktree for each side. Select
the old `pymuffintin-mt-bdmk` worktree for before and the pinned #7
worktree for after. The candidate path, digest and full revision are
mandatory future handoff values, not supplied by this packet.

```sh
unalias python python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 MPI4PY_RC_THREADS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
packet=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/boxes
# Only the matching command, after explicit authorization:
mpiexec -n 4 /opt/homebrew/bin/python3 -S -u -m mpi4py "$packet/measure.py" before
mpiexec -n 4 /opt/homebrew/bin/python3 -S -u -m mpi4py "$packet/measure.py" after "${MOMENT_ARCHIVE:?}" "${MOMENT_SHA256:?}" "${MOMENT_REVISION:?}"
```

## 6. Limits and clarification of plan.v3

The seven coordinates are not in the linked C1d CSV; the actual arrays
are in the full local archive. The four are **model-marked** parents,
not measured surviving leaves, and key 25 was marked only by the peak
policy. The archived validation has no full-cell mask. The four available
forecasts use another peak search, not matched probe scores. These
distinctions resolve the plan's shorthand without changing its box list.

The finite probes can miss extrema, particularly the grazing L3 cut.
The two-seam model omits 15 interior spline knots, smooth remainders
and angular variation. A rebuilt solution also changes common orbital
traces, boundary data and occupations. These eleven selected boxes do
not establish total leaves, a global relative norm, charge conservation,
matrix correctness, a converged state or any band/energy accuracy.
4,096 leaves, 1 meV bands and 1 meV/atom are observational references
only. No gate or harness changes. Report the exact candidate revision
at handoff; this protocol does not authorize D1b, D2 or any landing.
