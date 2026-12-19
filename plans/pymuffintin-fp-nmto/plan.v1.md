# FP-NMTO reference decoupling and radial quintic B-spline upgrade (`pymuffintin-fp-nmto`)

- Workstream ID: `pymuffintin-fp-nmto`
- Plan version: 1
- Approval: proposed (awaiting peer review and user authorization)
- Supersedes: none
- Repository: `weiyiguo9/pymuffintin` (`main` at `c65361493bb14d0d54525005c623ee9d9a3dfb86`), paired with `weiyiguo9/libmuffintin` (`main` at `f79d2ceeb3f24bbd2961af637466254523938d76`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: proposed, 2026-12-20. Split from the initial monolithic `P0–P7` draft
into two focused workstreams: this in-place decoupling and radial regularity
plan (`pymuffintin-fp-nmto`) and the end-to-end Chebyshev adaptive Box–DMK
full-potential plan (`plans/pymuffintin-mt-bdmk/plan.v1.md`). Double
augmentation is deferred and omitted from active code paths so no dead route
branches or placeholder modules are introduced.

## Objective

Decouple reference-potential construction (`spherical-mt` and `omt`) and
occupation-free periodic NMTO orbital evaluation from `libmuffintin` regional
field objects while evolving existing `pymuffintin.mto` types in place,
eliminating redundant per-iteration work, and then upgrading radial reference
and orbital splines to degree $5$ ($C^4$) after behavior-preserving equivalence
is locked.

## 1. Engineering principles and scope boundaries

- Evolve existing modules in place; do not add a `recipe.py` capability-matrix
  framework, an `fp/` subpackage, or multi-layer wrapper dataclasses
  (`ReferenceInput`, `BasisState`, `RouteWorkspace`) with compatibility shims.
- Expose only implemented or actively targeted routes in `NmtoScfSettings`:
  `full_potential: Literal["regional-fft", "mt-bdmk"] = "regional-fft"` plus
  an optional `bdmk: BdmkSettings | None = None` sub-table. Reject `bdmk`
  options when `full_potential == "regional-fft"`; reject `mt-bdmk` cleanly at
  input validation until `pymuffintin-mt-bdmk` lands.
- Reuse existing native array kernels in `libmuffintin._native`: both
  `solve_scalar_radial_block` and `solve_core_radial_block` already operate on
  raw `(potential_values, mesh_first, mesh_increment, ...)` arrays and require
  no new Rust FFI for radial or core solves.
- Keep existing Input-V3 checkpoint loading for crystal geometry,
  `CoreStation`, and iteration-1 initial density; only relax `NmtoScfInput` so
  `field_layout` and `g_vectors` are required solely when
  `full_potential == "regional-fft"`.
- Separate behavior-preserving refactoring (`P0–P3`, class R) strictly from the
  numerical radial degree $5$ B-spline upgrade (`P4`, class A). Never mix
  basis-spline changes into refactoring commits.

## 2. Mathematical contracts

### 2.1 Radii, reference potentials, and Hamiltonian accounting

Non-overlapping hard spheres $a_R$ remain the screening, kink, and atomic
augmentation spheres. Potential spheres $s_R \ge a_R$ define the radial solve
domain when `reference_potential == "omt"`. Distinguish three provenance facts:
requesting `omt`, having an active shell ($\max_R (s_R - a_R) > 0$), and having
intersecting potential spheres ($\max_{i,j}[(s_i + s_j)/d_{ij} - 1] > 0$
including periodic images).

Both full-potential routes consume identical reference problems at physical
energy nodes $E_n$ (with interstitial kinetic energy $E_n - V_0$) and return
only the nonorthogonal full-potential matrix correction $\Delta H_{\mathbf{k}}$
at each irreducible Bloch wavevector $\mathbf{k}$:

```math
H_{\mathbf{k}} = H_{\mathbf{k}}^{\mathrm{ref}} + \Delta H_{\mathbf{k}}, \qquad S_{\mathbf{k}} = S_{\mathbf{k}}^{\mathrm{ref}}, \qquad H_{\mathbf{k}}^{\mathrm{orth}} = X_{\mathbf{k}}^{\dagger} H_{\mathbf{k}} X_{\mathbf{k}}.
```

Reference subtraction remains defined per orbital piece: $V - V_0$ on smooth
envelopes and free continuations, and $V - V_0 - v_R$ on radial solutions
belonging to well $R$ (including shell tails penetrating neighboring hard
spheres). Shell additions to the physical orbital carry $(u - u_0)/u_0(a_R)$,
whereas reference subtraction for well $R$ acts on $u / u_0(a_R)$; the occupation-free
evaluator continues to return both pieces explicitly and symmetrizes
$\Delta H_{\mathbf{k}}$ once at the end.

### 2.2 Pre-normalization overlap and charge diagnostic

Before `scf.py` scales the represented valence density by
$N_{\mathrm{occ}} / N_{\mathrm{rep}}$, record $N_{\mathrm{rep}}$ and the
quadrature-versus-kink overlap discrepancy

```math
\Delta N = \sum_{\mathbf{k}} w_{\mathbf{k}}\,\mathrm{Tr}\!\left[P_{\mathbf{k}}\left(S_{\mathbf{k}}^{\mathrm{quad}} - S_{\mathbf{k}}^{\mathrm{kink}}\right)\right] = N_{\mathrm{rep}} - N_{\mathrm{occ}}
```

on the SCF iteration result and provenance annotations so OMT overlap errors
cannot be masked silently by charge renormalization.

### 2.3 Degree-5 radial B-splines and sphere-boundary regularity (`P4`)

An ideal order $N = 2$ NMTO has discontinuous radial derivative of order
$2N + 1 = 5$ at $a_R$ and is therefore $C^4$. In `P4`, upgrade radial tail
fitting and radial interpolation to degree $5$ B-splines ($C^4$ across simple
interior knots):

1. In `fit_omt_shells`, represent each active shell potential $v_R(r)$ on
   $[a_R, s_R]$ in a degree $5$ B-spline basis with multiplicity $6$ open
   boundary knots and $m \ge 0$ simple interior knots (dimension $m + 6$),
   subject to six linear endpoint constraints:

   ```math
   v_R^{(j)}(a_R) = \left(V_{\mathrm{sph},R} - V_0\right)^{(j)}(a_R), \qquad v_R^{(j)}(s_R) = 0, \qquad j = 0, 1, 2.
   ```

   Because $j = 0$ at $a_R$ depends linearly on $V_0$ while $j = 1, 2$ depend
   only on $V_{\mathrm{sph},R}^{(1,2)}(a_R)$ (evaluated from the pinned
   interior spline on the exponential radial mesh), eliminating the three left
   and three right boundary control points keeps the joint fit of
   $(V_0, c_{\mathrm{shell}})$ an unconstrained linear least-squares problem
   for every $m \ge 0$ (reducing at $m = 0$ to the unique two-point quintic
   Hermite tail coupled linearly to $V_0$).
2. Under `radial_equation = "schroedinger"`, $V_{\mathrm{eff},R} \in C^2(\mathbb{R}_+)$
   implies $(r u)'' \in C^2$, so the radial solution $u(r)$ matched to the free
   wave $u_0(r)$ at $s_R$ satisfies $u \in C^4$ across $s_R$. Interpolating
   `ScalarRadialSamples` (`large`, `small`, `tangential`, and shell $u - u_0$)
   and `RegionalScalarSampler` radial harmonics with degree $5$ B-splines
   preserves $C^4$ smoothness across both $a_R$ and $s_R$.
3. Under `radial_equation = "scalar-koelling-harmon"`, two physical $O(c^{-2})$
   regularity breaks remain at $r = s_R$: the four-component small-component
   density vanishes outside $s_R$ ($C^{-1}$ step), and flux matching
   $\frac{1}{2} u'_0(s_R) = m^{-1}(s_R) u'(s_R)$ with
   $m(s_R) = \frac{1}{2}\bigl(1 + (E - V_0)/(2 c^2)\bigr) \neq \frac{1}{2}$ for
   $E \neq V_0$ introduces a $C^0$ slope corner in the large component. `P4`
   documents and measures both separately from `"schroedinger"`; their local
   atom-centered split for octree grids belongs to `pymuffintin-mt-bdmk` `D3`.

## 3. Module changes (in-place layout)

```text
src/pymuffintin/
├── regional.py              reuse periodic_density.nearest_sites; P4 degree-5 radial spline
└── mto/
    ├── scf.py               full_potential/bdmk settings; unified radial call; drop redundant
    │                        initial eigensolve; record pre-normalization Delta N; annotations
    ├── potential.py         split regional export sampling from pure-array OMT fit + radial solve
    ├── shell.py             add BoundaryJets.kink_radii read-only alias for per-channel a_R
    ├── periodic.py          batch PeriodicUswSample.evaluate across energy nodes in one NUFFT
    ├── periodic_density.py  decouple PeriodicNmtoBasisEvaluator from bands/occupations
    ├── full_potential.py    consume occupation-free evaluator; single Hermitian projection
    ├── omt.py               P4: constrained degree-5 B-spline shell basis inside fit_omt_shells
    ├── density.py           P4: degree-5 B-spline in ScalarRadialSamples
    └── _radial_spline.py    P4: ~50-line SciPy BSpline helper (clamped interp + Hermite nullspace)
```

## 4. Milestones (commit order)

| ID | Deliverable | Acceptance |
|---|---|---|
| P0 | Freeze baseline fixtures (`spherical-mt` and intersecting-shell `omt` single-step / short-SCF inputs, plus `"schroedinger"` and `"scalar-koelling-harmon"` sphere-crossing continuity probes) | Baseline reference values recorded before code edits |
| P1 | Add `full_potential` and optional `bdmk` validation to `NmtoScfSettings` / Input-V3 TOML; update `recipe_annotations` (`fp_route`, `has_shell`, `actual_overlap`, `radial_spline_degree`) | Focused `tests/test_nmto_scf_input.py` checks pass; invalid combinations fail before allocation |
| P2 | Split regional field sampling from pure-array reference/radial solve in `potential.py`; unify serial `spherical-mt`, MPI `spherical-mt`, and `omt` radial paths; add `BoundaryJets.kink_radii` | `G-FPNMTO-R1` holds on $V_0$, `BoundaryJets`, radial samples, and `OmtShellReference` across serial and MPI |
| P3 | Make `PeriodicNmtoBasisEvaluator` occupation-free at construction; remove the redundant initial `nmto.bands.initial` diagonalization in `scf.py`; batch `PeriodicUswSample.evaluate` across energy nodes; deduplicate `nearest_sites`; record $\Delta N$ | `G-FPNMTO-R1` passes end-to-end on single-step and SCF fixtures |
| P4 | Add `mto/_radial_spline.py` and upgrade `omt.py`, `density.py`, and `regional.py` to degree $5$ B-splines with $j = 0, 1, 2$ shell endpoint constraints | `G-FPNMTO-S1` passes on analytic shell fitting, `"schroedinger"` $C^4$ sphere-crossing continuity, and `regional-fft` regression consistency |

## 5. Acceptance gates and diagnostics

```text
G-FPNMTO-R1  class=R (after P3, before P4)
             Q: V_0, BoundaryJets, H_ref, S_ref, Delta H_k, corrected eigenvalues,
                unnormalized N_rep, and total energy on the P0 spherical-mt and
                intersecting-shell omt fixtures (serial and 2-rank MPI)
             ref: P0 baseline at pymuffintin c6536149 / libmuffintin f79d2cee
             bound: |Delta E_tot| <= 1e-11 Ha; scaled Frobenius error on matrices
                    and jets <= 1e-11; |Delta N_rep| <= 1e-11 e/cell

G-FPNMTO-S1  class=A (after P4)
             Q1: max abs error of constrained degree-5 B-spline shell fit on a C^5
                 analytic shell test function over 17 exponential radial knots
             ref: exact analytic shell function and derivatives j=0,1,2 at a_R, s_R
             bound: max abs value error <= 1e-8 Ha; endpoint j=0,1,2 residual <= 1e-12
             Q2: radial jump |n(r^+) - n(r^-)| and derivative jump across a_R and s_R
                 on the non-relativistic ("schroedinger") 3-node periodic NMTO probe
             ref: 0 (exact C^4 continuity)
             bound: value jump <= 1e-13 bohr^-3; first/second radial finite-difference
                    derivative jump across s_R <= 1e-9 in natural atomic units
```

Diagnostics (at most two before `DIGIT / HANDOFF`):
1. Freeze `OmtShellReference` and `ScalarRadialSamples` from baseline to isolate
   radial/reference construction (`P2`) from orbital batching and $\Delta H_k$
   assembly (`P3`).
2. Compare 1-rank against 2-rank outputs on the failing stage to separate
   block-ownership/reduction defects from kernel algebra.

## 6. Boundaries

- No new kinetic-energy operator or overlap replacement ($S_{\mathbf{k}} = S_{\mathbf{k}}^{\mathrm{ref}}$
  is unchanged).
- No Chebyshev octree, Gaussian compensation, or Rust binding changes in this
  workstream.
- No full `pytest tests/ -q` sweep after routine milestones; run focused MTO
  and MPI tests per `AGENTS.md`.
