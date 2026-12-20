# FP-NMTO reference decoupling and radial quintic B-spline upgrade (`pymuffintin-fp-nmto`)

- Workstream ID: `pymuffintin-fp-nmto`
- Plan version: 1
- Approval: implementation authorized 2026-12-20 (user, `evt-0087`; per-stage commit, lead review, fast-forward push)
- Supersedes: none
- Repository: `weiyiguo9/pymuffintin` (`main` at `c65361493bb14d0d54525005c623ee9d9a3dfb86`), paired with `weiyiguo9/libmuffintin` (`main` at `f79d2ceeb3f24bbd2961af637466254523938d76`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: implementation authorized 2026-12-20 (`evt-0087`); revised in place per `evt-0085` and `evt-0086` before authorization; `G-FPNMTO-R1` stop-iteration condition added in place before its first run per `evt-0091`; dated note on §2.3 item 1 per `evt-0117`.
Splits the initial monolithic `P0–P7` draft into two focused workstreams: this
in-place decoupling, MTO code cleanup, unmasked interstitial potential export,
and radial regularity plan (`pymuffintin-fp-nmto`) and the end-to-end Chebyshev
adaptive Box–DMK full-potential plan (`plans/pymuffintin-mt-bdmk/plan.v1.md`).
Double augmentation is deferred and omitted from active code paths.

## Objective

Decouple reference-potential construction (`spherical-mt` and `omt`) and
occupation-free periodic NMTO orbital evaluation from `libmuffintin` regional
field objects while evolving existing `pymuffintin.mto` types in place,
eliminating duplicated and per-iteration redundant MTO computations, and then
landing two isolated post-equivalence numerical upgrades before `mt-bdmk` `D3`:
unmasked interstitial potential reconstruction with true interstitial-mean $V_0$
(`P4`) and a single ODE-clamped degree $5$ ($C^4$) radial spline representation
(`P5`).

## 1. Engineering principles and scope boundaries

- Evolve existing modules in place; do not add a `recipe.py` capability-matrix
  framework, an `fp/` subpackage, or multi-layer wrapper dataclasses
  (`ReferenceInput`, `BasisState`, `RouteWorkspace`) with compatibility shims.
- Expose only actively targeted routes in `NmtoScfSettings`:
  `full_potential: Literal["regional-fft", "mt-bdmk"] = "regional-fft"` plus
  an optional `bdmk: BdmkSettings | None = None` sub-table. Reject `bdmk`
  options when `full_potential == "regional-fft"`; reject `mt-bdmk` cleanly at
  input validation until `pymuffintin-mt-bdmk` lands.
- Reuse existing native array kernels in `libmuffintin._native`: both
  `solve_scalar_radial_block` and `solve_core_radial_block` already operate on
  raw `(potential_values, mesh_first, mesh_increment, ...)` arrays (with
  `potential_values` storing $\mathrm{Re}(v_{00})/\sqrt{4\pi}$ including $-Z/r$,
  smooth at $a_R$) and require no new Rust FFI for radial or core solves.
- Keep existing Input-V3 checkpoint loading for crystal geometry,
  `CoreStation`, and iteration-1 initial density; relax `NmtoScfInput` so
  `field_layout` and `g_vectors` are required solely when
  `full_potential == "regional-fft"`.
- Separate behavior-preserving refactoring and dead-code removal (`P0–P3`,
  class R) strictly from the two behavior-changing numerical upgrades: unmasked
  interstitial export plus true interstitial-mean $V_0$ (`P4`, class A, touching
  `libmuffintin` and `pymuffintin` in isolated commits) and the radial degree
  $5$ B-spline upgrade (`P5`, class A). Preserve the `if not shells:` branch in
  `full_potential.py` and the legacy masked interstitial projection through `P3`
  so `G-FPNMTO-R1` tests pure refactoring equivalence.

## 2. Mathematical contracts

### 2.1 Radii, reference potentials, and Hamiltonian accounting

Non-overlapping hard spheres $a_R$ remain the screening, kink, and atomic
augmentation spheres. Potential spheres $s_R \ge a_R$ define the radial solve
domain when `reference_potential == "omt"`. Distinguish three provenance facts:
requesting `omt`, having an active shell ($\max_R (s_R - a_R) > 0$), and having
intersecting potential spheres ($\max_{i,j}[(s_i + s_j)/d_{ij} - 1] > 0$
including periodic images).

Through `P3`, freeze the legacy `regional-fft` interstitial convention:
`libmuffintin` exports sphere-masked Fourier coefficients
$`\tilde{V}_{\mathrm{masked}}(\mathbf{G})`$ of
$`\Theta_I(\mathbf{r})\,V(\mathbf{r})`$, `spherical-mt` uses
$`V_0 = \tilde{V}_{\mathrm{masked}}(\mathbf{0}) = \Omega^{-1}\int_I V(\mathbf{r})\,\mathrm{d}^3r`$,
and `sample_potential_fields` inverse-FFTs the masked spectrum.

In `P4` (a dedicated behavior-changing step after `P3` and before `mt-bdmk`
`D3`), eliminate step-function $\Theta_I$ Gibbs ringing and restore the physical
interstitial mean without disturbing LAPW's masked operator path:

**1. `libmuffintin` unmasked export (`raw_components`):** Keep existing masked
`components` intact for LAPW. Expose `ScfPotentialBuild.electrostatic.raw_electrostatic`
(`crates/mt-dft/src/hartree.rs:77-81, 707`) and add an unmasked Fourier
transform of the full-grid XC potential evaluated right before multiplying by
`step = theta[point]` in `crates/mt-dft/src/xc_field.rs:493` (across both
complete and MPI-blocked `potential_blocks` paths). Export their sum as a
versioned `raw_components` entry in `RegionalPotential.export_interstitial()`.

**2. `pymuffintin` true interstitial mean and unringed sampling:** For
`spherical-mt`, replace $`\tilde{V}_{\mathrm{masked}}(\mathbf{0})`$ with the
true interstitial volume average

```math
V_0 = \frac{\tilde{V}_{\mathrm{masked}}(\mathbf{0})}{\Theta_0} = \frac{1}{\lvert I \rvert}\int_I V(\mathbf{r})\,\mathrm{d}^3r, \qquad \Theta_0 = 1 - \frac{1}{\Omega}\sum_R \frac{4\pi}{3} a_R^3,
```

computed directly from the masked $\mathbf{G} = \mathbf{0}$ coefficient so
smooth pseudopotential values inside $B_R$ do not leak into $V_0$. Switch
`sample_potential_fields` (`mto/full_potential.py`) to inverse-FFT
`raw_components`, removing sphere-boundary Gibbs ringing from both
$\Delta H_{\mathbf{k}}$ and `fit_omt_shells` interstitial samples, and record
`"nmto.recipe.interstitial_projection": "raw"` (versus `"masked"` prior to
`P4`) together with `"nmto.recipe.reference_constant": "interstitial-mean"` for
`spherical-mt` so old and new checkpoints are never conflated.

Both full-potential routes consume identical reference problems at physical
energy nodes $E_n$ (interstitial kinetic energy $E_n - V_0$) and return only
the nonorthogonal full-potential matrix correction $\Delta H_{\mathbf{k}}$ at
each irreducible Bloch wavevector $\mathbf{k}$:

```math
H_{\mathbf{k}} = H_{\mathbf{k}}^{\mathrm{ref}} + \Delta H_{\mathbf{k}}, \qquad S_{\mathbf{k}} = S_{\mathbf{k}}^{\mathrm{ref}}, \qquad H_{\mathbf{k}}^{\mathrm{orth}} = X_{\mathbf{k}}^{\dagger} H_{\mathbf{k}} X_{\mathbf{k}}.
```

Reference subtraction remains per orbital piece: $V - V_0$ on envelopes and
free continuations, and $V - V_0 - v_R$ on radial solutions of well $R$
(including shell tails penetrating neighboring hard spheres). Shell additions
to the physical orbital carry $(u - u_0)/u_0(a_R)$, whereas reference
subtraction for well $R$ acts on $u / u_0(a_R)$. Record the pre-symmetrization
anti-Hermitian residual $`\lVert \Delta H_{\mathbf{k}} - \Delta H_{\mathbf{k}}^{\dagger} \rVert_F`$
before the final Hermitian projection.

### 2.2 Pre-normalization charge and overlap diagnostics

Before `scf.py` scales the represented valence density by
$N_{\mathrm{occ}} / N_{\mathrm{rep}}$, record $N_{\mathrm{rep}}$ and the
projection charge discrepancy $\Delta N_{\mathrm{proj}} = N_{\mathrm{rep}} - N_{\mathrm{occ}}$.
Because `regional-fft`'s `valence.electron_count()` includes interstitial
Fourier-fit aliasing in addition to basis overlap mismatch, do not equate
$\Delta N_{\mathrm{proj}}$ directly to
$`\Delta N_{\mathrm{quad}} = \sum_{\mathbf{k}} w_{\mathbf{k}}\,\mathrm{Tr}\!\left[P_{\mathbf{k}}(S_{\mathbf{k}}^{\mathrm{quad}} - S_{\mathbf{k}}^{\mathrm{kink}})\right]`$;
expose an optional helper to evaluate $`S_{\mathbf{k}}^{\mathrm{quad}}`$ on the
$\Delta H_{\mathbf{k}}$ quadrature when diagnosing OMT overlap separately from
density projection.

### 2.3 Degree-5 radial B-splines and sphere-boundary regularity (`P5`)

**1. Route-dependent regularity at $a_R$:** An order $N = 2$ NMTO cancels kink
and higher free-Helmholtz jumps up to $C^4$ across $a_R$ **only on `omt` sites
with an active shell ($s_R > a_R$)** where $V_{\mathrm{eff},R}$ is $C^2$ across
$a_R$ and $s_R$. On `spherical-mt` or shell-less sites ($s_R = a_R$),
$V_{\mathrm{sph},R}(a_R) \neq V_0$ produces an energy-independent jump
$`\Delta(r u)''(a_R) = 2\bigl(V_0 - V_{\mathrm{sph},R}(a_R)\bigr)(r u)(a_R)`$
that $\sum_n L_n = I$ does not cancel, leaving orbitals and densities only $C^1$
at $a_R$.

> Note (2026-12-20, evt-0117): the $C^4$ statement for active-shell `omt` sites, repeated in the `G-FPNMTO-S1` Q2 reference of §5, is corrected: at finite Fourier cutoff the *represented* `"schroedinger"` active-shell OMT density is generically $C^2$, not $C^4$, at both $a_R$ and $s_R$. At $a_R$ the reference layer and the node energies differ, leaving a third-derivative jump that a truncated Fourier correction cannot cancel; at $s_R$ the quintic's third derivative is unconstrained. On the eight-carbon fixture the symmetry-averaged third-derivative jumps are about −0.99, −0.64, −0.85 e/bohr⁶ at 1.4 bohr and −0.19, −0.07, −0.14 e/bohr⁶ at 1.75 bohr (bond, antibond, generic; evd-0035). The text above is kept as written.

**2. Constrained degree-5 shell fit (`omt.py`):** Represent each active shell
tail $v_R(r)$ on $[a_R, s_R]$ in a degree $5$ B-spline basis with multiplicity
$6$ open boundary knots and $m \ge 0$ simple interior knots (dimension $m + 6$),
subject to six linear endpoint constraints:

```math
v_R^{(j)}(a_R) = \left(V_{\mathrm{sph},R} - V_0\right)^{(j)}(a_R), \qquad v_R^{(j)}(s_R) = 0, \qquad j = 0, 1, 2.
```

Extract $`V'_{\mathrm{sph},R}(a_R)`$ and $`V''_{\mathrm{sph},R}(a_R)`$ from a
fixed one-sided five-point exponential-mesh stencil on the pinned interior
`potential_values` up to $a_R$, pass them into `fit_omt_shells`, and feed the
exact resulting spline values on the extended mesh $[a_R, s_R]$ into
`solve_scalar_radial_block`. Triangular elimination of the three left and three
right boundary control points keeps the joint $(V_0, c_{\mathrm{shell}})$ fit an
unconstrained linear least-squares solve for all $m \ge 0$ (reducing at $m = 0$
to the unique two-point quintic Hermite tail). Port legacy tests off `fit_omt`
onto `fit_omt_shells` and delete the dead `fit_omt` path.

**3. Single clamped radial spline + analytic $u_0$ (`density.py`, `shell.py`, `regional.py`):**
Do **not** build two separate un-clamped splines on $[r_0, s_R]$ and $[a_R, s_R]$,
whose independent not-a-knot end errors break derivative continuity at $a_R$ and
$s_R$. Instead:
- fit **one** degree $5$ B-spline for $u(r)$ on $[r_0, s_R]$ (keeping $a_R$ as
  an interior knot), clamped at $s_R$ using $u'(s_R)$ from the solver boundary
  jet and $u''(s_R)$ from the radial ODE at $s_R$ (and clamped at $r_0$ via the
  five-point origin stencil);
- store the `(A, B)` coefficients on `FreeContinuation` (`shell.py`) and
  evaluate $u_0(r) = A j_l + B n_l$ **analytically** on $[a_R, s_R]$, deleting
  `ScalarRadialSamples.shell_interpolant`;
- upgrade `RegionalScalarSampler` (`regional.py`) from `np.interp` to degree $5$
  B-spline radial evaluation with explicit clamping at $[r_0, R_{\mathrm{MT}}]$
  boundaries.

**4. Koelling–Harmon regularity breaks:** Under
`radial_equation = "scalar-koelling-harmon"`, native code uses
$`m^{-1}(r) = \bigl[2 + (E - V_{\mathrm{eff}}(r))/c^2\bigr]^{-1}`$. At the outer
match radius ($s_R$ for active shells, $a_R$ when $s_R = a_R$), two $O(c^{-2})$
breaks remain: the four-component small-component density vanishes outside the
match sphere ($C^{-1}$ step), and flux matching $`\frac{1}{2} u'_0 = m^{-1} u'`$
introduces a $C^0$ slope corner whenever $E \neq V_0$. Both vanish under
`"schroedinger"`; their atom-centered split belongs to `pymuffintin-mt-bdmk`
`D3b`.

## 3. Module changes and targeted MTO cleanups

```text
../libmuffintin/crates/
├── mt-dft/src/{hartree,xc_field}.rs  P4: retain unmasked XC FFT alongside raw_electrostatic
└── mt-python/src/{regional,potential_blocks}.rs  P4: versioned raw_components in export_interstitial

src/pymuffintin/
├── regional.py              reuse periodic_density.nearest_sites; P5 clamped degree-5 spline
└── mto/
    ├── scf.py               full_potential/bdmk settings; unified radial call; drop redundant
    │                        initial eigensolve; cache PeriodicUswGeometry & NmtoParallel once
    │                        per SCF run; replace object.__new__ shared-window reconstruction
    │                        with packed k-major arrays; single timing context; record Delta N_proj;
    │                        P4: V_0 = V_masked(0) / Theta_0 and interstitial_projection annotation
    ├── potential.py         split regional export sampling from pure-array OMT fit + radial solve;
    │                        collapse triplicate 7-entry jet task loops into one solver routine
    ├── shell.py             BoundaryJets.kink_radii alias; retain (A, B) on FreeContinuation
    ├── usw.py               canonical spherical harmonics (+ gradients), Bessel family, and
    │                        cached Gaunt table shared by usw.py, periodic.py, periodic_density.py,
    │                        and regional.py (eliminating 3x triplicate implementations)
    ├── periodic.py          batch PeriodicUswSample.evaluate across energy nodes in one NUFFT;
    │                        hoist k-independent (site, translation, l) work in reference_values
    ├── periodic_density.py  decouple PeriodicNmtoBasisEvaluator from bands/occupations; evaluate
    │                        radial splines and _free_radial_ratio per (site, l) instead of per m
    ├── full_potential.py    consume occupation-free evaluator; accumulate MPI partials per rank
    │                        instead of (n_tasks, n_k, N, N); share uniform grid helper with
    │                        density.py; keep `if not shells:` branch in P3; log anti-Hermitian norm;
    │                        P4: inverse-FFT raw_components in sample_potential_fields
    ├── density.py           delete unused 170-line NmtoBasisEvaluator (and its 3rd _nearest_sites);
    │                        precompute symmetry permutation/phase/rotation tables once per run;
    │                        P5: single clamped degree-5 B-spline for u(r), drop shell_interpolant
    ├── omt.py               vectorize pair-image/point loops; P5: constrained degree-5 B-spline
    │                        in fit_omt_shells + delete legacy fit_omt
    └── _radial_spline.py    P5: ~60-line SciPy BSpline helper (ODE-clamped interp + Hermite nullspace)
```

## 4. Milestones (commit order)

| ID | Deliverable | Acceptance |
|---|---|---|
| P0 | Freeze baseline fixtures (`spherical-mt` and intersecting-shell `omt` single-step / short-SCF inputs at 1 and 2 MPI ranks, plus `"schroedinger"` and KH sphere-crossing continuity probes) | Baseline reference values recorded before code edits |
| P1 | Add `full_potential` and optional `bdmk` validation to `NmtoScfSettings` / Input-V3 TOML; hoist `NmtoParallel` and timing context in `scf.py`; update `recipe_annotations` | Focused `tests/test_nmto_scf_input.py` checks pass; invalid combinations fail before allocation |
| P2 | Split regional field sampling from pure-array reference/radial solve in `potential.py`; collapse triplicate radial/jet loops; unify spherical harmonics, Bessels, and Gaunt tables; vectorize `omt.py` image loops; add `BoundaryJets.kink_radii` | `G-FPNMTO-R1` holds on $V_0$, `BoundaryJets`, radial samples, and `OmtShellReference` |
| P3 | Make `PeriodicNmtoBasisEvaluator` occupation-free; delete dead `NmtoBasisEvaluator`; remove redundant initial eigensolve; cache `PeriodicUswGeometry` and symmetry tables across iterations; optimize `reference_values`, `(site, l)` grouping, packed MPI arrays, and per-rank `full_potential.py` reduction; batch `PeriodicUswSample.evaluate` across energies; record $\Delta N_{\mathrm{proj}}$ and anti-Hermitian norm | `G-FPNMTO-R1` passes end-to-end on single-step and SCF fixtures (1-rank vs 1-rank, 2-rank vs 2-rank) |
| P4 | Export unmasked `raw_components` (`raw_electrostatic + raw_xc`) from `libmuffintin`; switch `spherical-mt` $V_0$ to $`\tilde{V}_{\mathrm{masked}}(\mathbf{0})/\Theta_0`$ and `sample_potential_fields` to `raw_components`; record `nmto.recipe.interstitial_projection = "raw"` | `G-FPNMTO-I1` passes exact interstitial-mean check, complete-vs-blocked parity, and frozen-potential reciprocal-cutoff band-convergence comparison |
| P5 | Add `mto/_radial_spline.py`; upgrade `fit_omt_shells` (with interior-stencil $`V_{\mathrm{sph}}^{(1,2)}(a_R)`$), single ODE-clamped $u(r)$ spline + analytic $u_0(r)$ in `density.py`/`shell.py`, and clamped spline in `regional.py`; delete legacy `fit_omt` | `G-FPNMTO-S1` passes on named analytic shell fit, `"schroedinger"` active-shell $C^4$ continuity across $a_R$ and $s_R$, and single-step `regional-fft` OMT convergence |

## 5. Acceptance gates and diagnostics

```text
G-FPNMTO-R1  class=R (after P3, before P4)
             Q: V_0, BoundaryJets, H_ref, S_ref, Delta H_k, corrected eigenvalues,
                unnormalized N_rep, and total energy on the P0 spherical-mt and
                intersecting-shell omt fixtures, comparing 1-rank to 1-rank baseline
                and 2-rank MPI to 2-rank MPI baseline separately
             ref: P0 baseline at pymuffintin c6536149 / libmuffintin f79d2cee
             bound: |Delta E_tot| <= 1e-9 Ha; scaled Frobenius error
                    ||A - B||_F / max(1, ||B||_F) <= 1e-10 (floor 1e-12) on matrices
                    and jets; |Delta N_rep| <= 1e-10 e/cell; pre-symmetrization
                    ||Delta H_k - Delta H_k^H||_F recorded; every compared run
                    stops at the baseline stop iteration (4 SCF steps) in all four
                    runs (spherical-mt and omt, 1 and 2 ranks)

G-FPNMTO-I1  class=A (after P4, before P5)
             Q1: V_0 = V_masked(0) / Theta_0 on a constant-interstitial test field,
                 plus complete-build vs MPI-blocked raw_components parity in libmuffintin
             ref: exact interstitial constant C; complete-build raw_components
             bound: |V_0 - C| <= 1e-14 Ha; max |raw_complete - raw_blocked| <= 1e-11 Ha
             Q2: frozen-potential target band replay (4+4 valence/conduction window,
                 fixed physical density and radial wells) across a 3-point field
                 G-cutoff ladder (G_1 < G_2 < G_ref) on diamond comparing raw vs masked
                 interstitial reconstruction
             ref: respective G_ref band eigenvalues (and raw vs masked agreement at G_ref)
             bound: max_band |eps_raw(G_1) - eps_raw(G_ref)|
                    <= 0.5 * max_band |eps_masked(G_1) - eps_masked(G_ref)|;
                    max_band |eps_raw(G_2) - eps_raw(G_ref)| <= 0.5 meV;
                    max_band |eps_raw(G_ref) - eps_masked(G_ref)| <= 1.0 meV

G-FPNMTO-S1  class=A (after P5)
             Q1: max abs error and endpoint residuals of constrained degree-5 B-spline
                 shell fit on v_test(r) = (1 - x)^3 (1 + 3x + 6x^2) exp(-r),
                 x = (r - a)/(s - a), over 17 exponential knots on [a, s] = [1.0, 1.5] bohr
             ref: exact v_test(r) and analytic j=0,1,2 values at a and s
             bound: max abs interior error <= 1e-8 Ha; endpoint residual <= 1e-13 (j=0),
                    <= 1e-12 (j=1), <= 1e-10 (j=2)
             Q2: jumps of n(r), dn/dr, and d^2n/dr^2 across BOTH a_R and s_R on the
                 non-relativistic ("schroedinger") 3-node periodic OMT probe with active
                 shell (a_R = 1.0, s_R = 1.5 bohr), measured via one-sided 5-point
                 stencils at step h = 1e-3 bohr on each side of a_R and s_R
             ref: 0 (C^4 orbital and density continuity with single clamped u spline
                  and analytic u_0)
             bound: |Delta n| <= 1e-13 bohr^-3; |Delta(dn/dr)| <= 1e-10 bohr^-4;
                    |Delta(d^2n/dr^2)| <= 1e-8 bohr^-5
             Q3: single-step OMT total energy difference between P5 degree-5 spline
                 and dense-knot (4x shell knots) P4 piecewise-linear reference on the
                 P0 intersecting-shell fixture
             ref: 4x-knot P4 OMT single-step total energy
             bound: |Delta E_tot| <= 1e-4 Ha/atom
```

Diagnostics (at most two before `DIGIT / HANDOFF`):
1. Freeze `OmtShellReference` and `ScalarRadialSamples` from baseline to isolate
   radial/reference construction (`P2`) from orbital batching, geometry caching,
   and $\Delta H_{\mathbf{k}}$ assembly (`P3`).
2. Compare 1-rank against 2-rank outputs on the failing stage to separate
   MPI packing/reduction defects from kernel algebra.

## 6. Boundaries

- No new kinetic-energy operator or overlap replacement ($S_{\mathbf{k}} = S_{\mathbf{k}}^{\mathrm{ref}}$
  is unchanged).
- No Chebyshev octree or Gaussian compensation changes in this workstream; the
  only `libmuffintin` change is the additive `P4` unmasked `raw_components`
  interstitial export (leaving LAPW's masked `components` untouched).
- Run focused MTO and MPI tests per `AGENTS.md`, never full `pytest tests/ -q`
  after localized milestones.
