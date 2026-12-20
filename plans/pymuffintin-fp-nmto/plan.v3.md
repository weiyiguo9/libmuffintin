# FP-NMTO stage P6: continuous constrained OMT fit (`pymuffintin-fp-nmto`)

- Workstream ID: `pymuffintin-fp-nmto`
- Plan version: 3
- Approval: root fix decided by the user 2026-12-20 (`evt-0113`); the implementation authorization of `evt-0087` continues
- Supersedes: `plans/pymuffintin-fp-nmto/plan.v2.md` by adding stage `P6` and gate `G-FPNMTO-F1`. Everything plan.v2 keeps in force stays in force, including the `P0–P5` deliverables, `G-FPNMTO-R1` (closed, `evd-0027`), `G-FPNMTO-I1v2` (closed, `evd-0031`), and `G-FPNMTO-S1v2` (FAIL, `evd-0032`, accepted by the user, `evt-0105`). Closed gates are not rerun.
- Repository: `weiyiguo9/pymuffintin` (`main` at `a11aac7329a89db1c64d5629efba01f66454cf1b`, `P5` with the `fit_omt_shells` fix of `evt-0110`), paired with `weiyiguo9/libmuffintin` (`main` at `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`)
- Reviewed design: `evidence/2026-12-20-fp-nmto-p6-design/design.md` (the "note" below) and, for the trial space and the `G-FPNMTO-F1` revision, `trial-space.md` in the same directory; this plan summarizes them and governs where they differ
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: registered `evt-0114`; revised in place before the first `G-FPNMTO-F1` run per `evt-0116`: the shell trial space is fixed at one degree-seven polynomial per active shell (§2.1), the integration orders follow it (§2.2), and F1 Q1–Q3 are restated for it (§4) with the bounds unchanged. The trial space awaits the user's confirmation before landing.

## 1. Why P6

The `P5` shell fit, including the `evt-0110` repair, takes the coarse FFT
grid and the native sphere samples as the quadrature of its least-squares
objective. The `evt-0110` limitation records the consequences on the
tracked fixtures: tails that follow which directions the grid samples at
each radius, symmetry-equivalent primitive-cell sites differing by up to
0.42 Ha at a knot, and a gain bound that limits amplification without addressing
either. The user's decision (2026-12-20, `evt-0113`), verbatim:

> 做 是需要根治的 这是早期的公式推导有问题导致的

The lead's reading: the early derivation posed the fit as a sum over grid
samples instead of the continuous least-squares problem; `P6` re-derives
it and corrects the documentation.

## 2. Stage P6

### 2.1 Objective and trial space (note §1.1–1.2)

Outside the hard balls the target is the finite raw Fourier
reconstruction $U$ (`raw_components[0]`); inside $H_{JT}$ it is the
exported MT field $M_J$, split into its spherical part $S_J$ and
non-spherical part $D_J = M_J - S_J$, interpolated as in
`RegionalScalarSampler`. The superposed reference is
$V_{\mathrm{ref}} = V_0 + \sum_{RT} f_R$, so inside a ball it is
$S_J + \sum_R [v_R]$, not $S_J$ alone. The fit minimizes the cell
integral of the squared error of the superposed reference:

```math
\mathcal{J} = \frac{1}{\Omega}\left\{\int_{I=1} (U - V_0 - v)^2\,d^3x
  + \sum_{JT} \int_{H_{JT}\cap\mathrm{cell}} (D_J - v)^2\,d^3x \right\},
\qquad v = \sum_R [v_R] .
```

Unknowns are one $V_0$ and two free coefficients per active shell, with
no symmetry tying. Each active shell carries one degree-seven polynomial,
independent of the native radial mesh (evt-0116, trial-space note §4).
With $w = s - a$ and $x = (r - a)/w$:

```math
\begin{aligned}
H_0 &= (1-x)^3(1 + 3x + 6x^2), \quad
H_1 = x(1-x)^3(1 + 3x), \quad
H_2 = \tfrac12 x^2 (1-x)^3,\\
v(r) &= (S(a) - V_0)H_0 + w S'(a) H_1 + w^2 S''(a) H_2
  + x^3(1-x)^3\,[c_0 + c_1(2x - 1)] .
\end{aligned}
```

The quintic Hermite lift carries the $C^2$ pins at $a_R$ from the fixed
inner stencil, the tail and two derivatives vanish at $s_R$, and the two
bubble modes set the mean and tilt of the correction; the background
variation is $I - \sum[H_0]$. The own hard-sphere interior stays fixed
at $S_R$; $s_R = a_R$ keeps the zero-width convention (no tail).
Stationarity gives the symmetric system $Gz = d$ of note §1.2, with
$G$ purely geometric and $d$ the field moments.

Why not the native mesh: the first `P6` implementation (local
`2131563`, every native interior knot free) reproduced equivalent sites
to 1.2e-5 and 3.2e-5 Ha, but its minimiser carries an endpoint layer at
$s$. On the conventional cell the tail is still −0.209 Ha one panel
(0.024 bohr) before $s$, with peak slope 13.5 Ha/bohr and curvature
1198 Ha/bohr² in that panel; on the primitive cell 12.3 and 419. An
$L^2$ fit with endpoint pins on a fine mesh has no smooth limit: a
mismatch $A$ resolved in a layer $\delta$ costs $A^2\delta$ but gives a
slope $A/\delta$. The fixed space is a model choice with a measured cost:
continuous RMS +6.10 % (primitive) and +8.16 % (conventional) against
the native-mesh fit, with peak curvature 145 and 81 Ha/bohr². Relative to OMTA
(Zwierzycki and Andersen, arXiv:0808.0105 §2) the objective is the same
and the trial space is not: there is no pointwise spherical-residual
condition and no separate zero-cell-mean constraint.

Trial-space scope: the user has been asked whether the decision also
covers the fixed hard-sphere interior (standard OMTA varies the whole
well). `P6` keeps the current trial space until the user says otherwise;
a change is a plan revision.

### 2.2 Integrals (note §2)

- **Geometry blocks, exact for the spline space.** Enumerate every
  intersecting image, including translations of the same site.
  For the degree-seven space, concentric products use 9-point
  Gauss–Legendre per panel; two-centre (bipolar) products use the
  azimuth-integrated $2\pi r t / d$ form with GL9 outer × GL5 inner after
  splitting at every bound change; indicator moments are the
  whole-shell integral minus hard-ball intersections. The scaled system
  $D^{-1} G D^{-1}$ is solved with `tensor.eigh` / `tensor.solve`; a
  nonfinite entry, nonpositive diagonal, or
  $\lambda_{\min} \le n\,\epsilon_{\mathrm{mach}}\,\lambda_{\max}$ is an
  error. The solve never shifts, pseudoinverts, thins, or anchors.
- **Field moments, split, never a sampled step.** For each shell basis
  function $f$, $m_R(f) = \int_{\mathrm{shell}} f U + \sum_{JT}
  \int_{\mathrm{shell}\cap H_{JT}} f (D_J - U)$: the smooth raw field on the
  whole shell, minus the same raw field and plus the MT non-spherical part
  on each lens.
  - Whole shell (review change, replaces the note's Lebedev rule): per
    mode the exact angular mean $4\pi e^{i\mathbf{G}\cdot\mathbf{R}}
    j_0(|\mathbf{G}| r)$, then radial GL11 on each smooth native panel
    (subdivided to the note §2.4 panel scale).
  - Raw lens subtraction: cap coordinates $(r, z, \phi)$ with GL in $r$
    and $z$ and an even periodic trapezoid in $\phi$, sampled by
    single-thread type-2 FINUFFT at requested precision 1e-13; cap radial
    GL $K_{\mathrm{wave}} + 6$.
  - MT lens addition: the rotated-frame ring mean of $D_J$ with analytic
    angular integration; GL $\ell_{\max} + 5$ inner, $\max(12, \ell_{\max}
    + 8)$ outer per split panel.
  - Production orders for degree seven: concentric Gram GL9, bipolar
    GL9 × GL5, whole-shell radial GL11, raw lens (GL r, GL z, azimuths)
    (29, 12, 24) primitive and (25, 10, 20) conventional, MT lens (12, 7),
    MT norm GL7. The note's Lebedev column and quintic orders no longer
    apply.
- **Global moments.** $\int_I U = \mathcal{I}(U)$, the exact analytic
  interstitial integral of the same finite raw series (not the masked
  $G = 0$). The continuous RMS uses $\langle Y, Y\rangle$ from a linear
  Fourier convolution plus orthonormal MT norms. Shell-less `omt` solves
  $V_0 = \mathcal{I}(U)/|I|$. The masked-mean `spherical-mt` recipe and
  LAPW are unchanged.

### 2.3 What is deleted, what stays (note §3)

- Deleted: the `P5fix` selection (`_control_map`, `_thin_knots`, the gain
  limit of 15, per-site halving), the sampled design and weight clipping,
  the interstitial-mean anchor and its diagnostic, and
  `maximum_absolute_residual`. No gain threshold, thinning, or per-site
  choice of free dimension; the native panels serve radial sampling and
  matrix integrals only.
- `fit_omt_shells` takes the interstitial first moment, per-site shell
  moments of the degree-seven basis, and the field second moment instead of
  point, value, and weight arrays. No compatibility wrapper.
  `mto/omt.py` owns the assembled problem; regional Fourier and MT
  integration may live in `mto/omt_projection.py`, which has no selector
  or solve.
- Kept: `OmtShellReference`, periodic tail evaluation,
  `shell_left_controls`, the fixed jets, native radial meshes, the ODE
  clamp, the analytic free continuation, the matrix FFT and sphere samples
  (none enters the fit), and the single raw-export version check. No
  change to the native ABI, `regional.py`, or `tensor.py`.
- Annotations: `nmto.recipe.reference_constant = "continuous-l2"` for
  `omt`; `shell_fit` and `shell_control_policy` name the fixed
  degree-seven trial space for active shells (not `"c2-quintic"` /
  `"full-mesh-galerkin-v1"`), `"none"` otherwise.
  `nmto.scf.reference_fit_rms_hartree` becomes the continuous cell RMS.
  Diagnostics report scaled-Gram eigenvalue extrema instead of sample
  singular values. Old checkpoints are not reinterpreted.

### 2.4 Parallelism (note §5.2, review change)

One MPI level through `NmtoParallel`; one thread per rank. Root-only
assembly of the geometry blocks and moments is acceptable in `P6`; the
distributed block layout of note §5.2 is not required. Serial and MPI
results and the existing parity tests must agree.

### 2.5 Documentation and tests

- pymuffintin `doc/01_continuous_omt_fit.md` becomes the canonical
  derivation (constrained first variation, summed potential inside a ball,
  the continuous projection, relation to OMTA), linked from `README.md`.
  The README sections that describe the sampled fit are replaced, matrix
  samples are distinguished from fit moments, and the hydrogen RMS wording
  is updated.
- Tests migrate per note §5.3. The S1v2 runner `tests/check_nmto_s1.py`
  calls the replaced fit API and is retired with an explicit history
  pointer to its recorded revision; its input files and the continuity
  probe stay. The F1 runner `tests/check_nmto_f1.py` runs outside default
  pytest. One targeted unit test (not a gate) covers a nonzero off-axis
  lens moment of $t^4 K_4$ along [111].
- `P6` does not regenerate or overwrite mt-bdmk fixtures; frozen BDMK
  input provenance is coordinated with that workstream.

## 3. Milestone acceptance

| ID | Deliverable and acceptance |
|---|---|
| P6 | Continuous constrained OMT fit of §2 replaces the sampled fit and the `P5fix` selection; `doc/01_continuous_omt_fit.md`. `G-FPNMTO-F1` passes in one run on the `P6` landing commit, which is pushed on PASS only. |

## 4. Gate

Each criterion was checked for well-posedness by the implementer before
registration (note §4), because three plan.v1 criteria were not.

All comparisons use the tail $v_R$, not $V_0 + v_R$: the maximum absolute
difference over the whole closed shell interval per site, from the
degree-seven tail difference evaluated at both endpoints and all real
interior stationary points (roots of the degree-six derivative). $V_0$ is
reported separately. No
fitted shifts, rescaling, site averaging, or forced equivalences.
Nonfinite values, a failed solve, or a changed problem do not pass.

```text
G-FPNMTO-F1  class=A (after P6, one run on the P6 landing commit; push on PASS only)
  Q1: independent radial projection. One site in a cubic box of side 6 bohr,
      a = 1, s = 1.5 bohr, x = (r - a)/(s - a); the 17 geometric nodes are
      evaluation points, not trial knots; target U = g(r) + h(r) K4(n) on the
      shell with
      g = C - 0.4 (1 - x)^3 (1 + 2x + x^3) + 8 x^3 (1 - x)^3 (2x - 1)^2 Ha
      (degree eight, so not exactly representable; neither jet changes),
      C = 0.2 Ha, h = 16 x^3 (1 - x)^3,
      K4 = sum_i n_i^4 - 3/5; U = C outside the potential sphere; spherical
      interior carrying the exact g(a), g'(a), g''(a) pins; V0 variable with
      the exterior volume term. The field enters through its shell moments
      and exact exterior integrals, not an FFT truncation of a compact
      radial function.
  ref: independent 1D solve: one degree-seven Legendre polynomial on [a, s]
       with an independent scalar V0, the same six endpoint equations, and the
       exterior volume term, solved by constrained QR / weighted least squares
       (not the production Hermite lift or Gram), minimizing
       4 pi int_a^s r^2 (g - V0 - v)^2 dr + (Omega - 4 pi s^3/3)(C - V0)^2
       with 16-point GL (exact for this polynomial integrand)
  bound: max over the whole tail [a, s] of |v - v_1D| <= 1e-10 Ha

  Q2: symmetry and cell representation on one manufactured diamond field.
      Conventional side A = 6.740879853675 bohr; fcc primitive rows
      (A/2)(0,1,1) and cyclic permutations; sites 0 and (A/4)(1,1,1) and the
      four fcc translations of the pair in the conventional cell; in both
      cells a = 1.4, s = 1.75 bohr, 16 geometric shell panels, and the same
      705-node interior mesh ending at a (log increment log(1.25)/16); no
      site tying; the 16 panels are sampling only, and both cells fit two
      free coefficients per active site. U_0 = 0.2 Ha and, for all
      signed/permuted conventional
      triples n with |n|^2 in {3, 8, 11, 16}, G = 2 pi n / A,
      U_G = 0.02 exp(-|n|^2/10) (1/8) sum_{j=1..8} exp(-i G.R_j) Ha; the same
      physical list in the primitive reciprocal basis; G and -G retained.
      Interior target in both cells: the field's finite MT projection
      M_{J,lm}(t) = 4 pi i^l sum_G U_G exp(i G.J) j_l(|G| t) Y*_lm(G^) through
      l = 4 with complete multiplets (monopole only for G = 0), generated
      independently at each centre and passed through the common interpolation
      and jet stencil. Identical origin, angular conventions, raw bandwidth
      envelope 4, and integration orders in both cells.
  ref: exact diamond symmetry of the unique minimiser (an invariance check,
       not an independent solver; a common biased projection could pass)
  bound: largest pairwise site-tail difference within each cell <= 1e-10 Ha;
         largest mapped primitive/conventional tail difference and
         |Delta V0| <= 1e-9 Ha

  Q3: quadrature stability on the two tracked first-step inputs,
      tests/test_nmto_baseline.py:diamond_input("omt", ...) (2 C, KH, six
      panels, 459 modes) and tests/nmto_cubic.py:cubic_diamond_input()
      (8 C, Schroedinger, sixteen panels, 341 modes). First-step field built
      once per input; raw coefficients, knots, pins, MT data, cut geometry,
      solver, and NUFFT precision reused. The production rule against all
      integration orders doubled jointly, with the exact j0 angular mean at
      both and no Lebedev order. Production orders for degree seven:
      concentric Gram GL9, bipolar GL9 x GL5, whole-shell radial GL11, raw
      lens (GL r, GL z, azimuths) (29, 12, 24) primitive and (25, 10, 20)
      conventional, MT lens (12, 7), MT norm GL7. No change to the FFT layout,
      radial representation, XC, or matrix angular order; no SCF at the
      doubled orders.
  ref: the doubled-order result (a dependent convergence comparator, neither
       exact nor independent)
  bound: max(|Delta V0|, max_R ||Delta v_R||_inf) <= 1e-7 Ha for each input
```

Logged with the outcome: scaled-Gram spectrum and condition, and the Q3
moment changes.

Unscored records (note §4), on the same first-step inputs:

- Pairwise $v_R$ differences within each crystallographic orbit, with site
  and radius of the maximum, beside the input asymmetry: the coefficient
  norm of $U_{QG} e^{i(QG)\cdot\tau} - U_G$ under each mapping, the
  interstitial RMS of the difference via $\mathcal{I}(|\Delta U|^2)/|I|$,
  and the mapped MT channel residual and pin differences. Exact equality
  on these grids is not a legitimate gate.
- For both cells, `P6` against unmodified `a11aac7` in the same native
  environment: first corrected step, unnormalized $N_{\mathrm{rep}}$ and
  $N_{\mathrm{occ}}$, sorted bands at matched k with the maximum change,
  native total energy per atom and per cell, $V_0$, and the continuous RMS
  labelled apart from the old sampled RMS. Archived baselines are reused;
  missing ones, notably the cubic first-step energy, are captured only
  after authorization.

One formal run. A failing scored quantity gets at most the inherited
plan.v1 §5 diagnostics, then `DIGIT / HANDOFF` to the user; no bound is
revised and no new threshold is added.
