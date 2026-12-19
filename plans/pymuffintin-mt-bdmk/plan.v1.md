# End-to-end Chebyshev adaptive Box-DMK full-potential NMTO (`pymuffintin-mt-bdmk`)

- Workstream ID: `pymuffintin-mt-bdmk`
- Plan version: 1
- Approval: proposed (awaiting peer review and user authorization; starts after `pymuffintin-fp-nmto` P4)
- Supersedes: none
- Repository: `weiyiguo9/pymuffintin` (`main` at `c65361493bb14d0d54525005c623ee9d9a3dfb86`), paired with `weiyiguo9/libmuffintin` (`main` at `f79d2ceeb3f24bbd2961af637466254523938d76`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: proposed, 2026-12-20. Companion to `plans/pymuffintin-fp-nmto/plan.v1.md`.
Replaces the earlier Legendre leaf prototype in `src/pymuffintin/coulomb/` (which
has zero external callers outside `tests/test_*dmk*.py`) with an end-to-end
first-kind Chebyshev adaptive octree Box–DMK solver and couples it to FP-NMTO
via overlappable reference-density subtraction and Gaussian multipole
compensation. No Voronoi partition, value-and-derivative interpolation,
non-overlapping compensation spheres, or mandatory LRI step is required.

## Objective

Represent the smooth periodic valence density residual and output electrostatic
potential on a shared 2:1-balanced first-kind Chebyshev octree, close total
electrostatic energy and full-potential matrix elements with overlappable
atom-centered reference/compensation charges decoupled from $a_R$ and $s_R$,
and validate cubic-cell periodic FP-NMTO SCF against `regional-fft`.

## 1. Mathematical contracts

### 1.1 End-to-end first-kind Chebyshev leaf representation

Every cubic leaf box $B$ of width $h_B$ uses first-kind Chebyshev interior
nodes $\xi_j = -\cos\bigl((2j + 1)\pi / (2p)\bigr) \in (-1, 1)$ along each
Cartesian axis and stores tensor-product Chebyshev coefficients $c_{abc}$
multiplying $T_a(\xi_x)\,T_b(\xi_y)\,T_c(\xi_z)$ obtained directly by separable
DCT-II (no Chebyshev-to-Legendre transform):

1. **Exact charge and zero-mean projection:** Using the closed-form integral
   vector $w_a = \int_{-1}^{1} T_a(\xi)\,\mathrm{d}\xi = 2 / (1 - a^2)$ for
   even $a$ and $0$ for odd $a$, the leaf charge is

   ```math
   Q_B = \left(\frac{h_B}{2}\right)^3 \sum_{a,b,c} w_a\,w_b\,w_c\,c_{abc},
   ```

   and periodic mean removal updates only $c_{000} \leftarrow c_{000} - \bar{\rho}$
   since $T_0(\xi) = 1$.
2. **Same-tree input and output (`LeafDensity` / `LeafField`):** Multilevel
   equivalent-source and target-local interpolation use Chebyshev nodes rather
   than high-order Gauss–Legendre Lagrange nodes. One periodic DMK solve outputs
   Chebyshev coefficients of $V_{\mathrm{tree}}$ on the same octree, so XC,
   $\Delta H_{\mathbf{k}}$, and OMT radial reference sampling evaluate
   $V_{\mathrm{tree}}$ locally on leaves without re-running DMK or FINUFFT.
3. **Coefficient-space $L^2$ inner product and lossless Pulay mixing:** Using
   the constant $p \times p$ Gram matrix

   ```math
   M_{aa'} = \int_{-1}^{1} T_a(\xi)\,T_{a'}(\xi)\,\mathrm{d}\xi =
   \begin{cases}
   \dfrac{1}{1 - (a + a')^2} + \dfrac{1}{1 - (a - a')^2}, & a + a'\ \text{even},\\[6pt]
   0, & a + a'\ \text{odd},
   \end{cases}
   ```

   and exact dyadic parent-to-child polynomial refinement matrices $R_\pm$ onto
   the union leaf set of two adaptive trees, `density_rms` and Pulay mixing
   inner products close algebraically without lossy grid re-projection or
   history resets.
4. **Separable 1D kernel integrals:** Smooth Gaussian convolutions and leaf
   Fourier transforms retain internal one-dimensional Gauss–Legendre quadrature
   simply by replacing `legvander` with `chebvander`.

### 1.2 Overlappable Poisson decomposition and electrostatic energy closure

With electron number density $n(\mathbf{r}) \ge 0$ and electrostatic potential
$V_{\mathrm{es}}(\mathbf{r})$ felt by an electron, define per site $R$

```math
f_R(\mathbf{r}) = n_{c,R}(|\mathbf{r} - \mathbf{R}|) - Z_R\,\delta(\mathbf{r} - \mathbf{R}) + p_R(\mathbf{r}),
```

where $p_R$ is an optional localized valence reference density ($p_R = 0$ in
the initial milestone) and $g_R$ is a smooth Gaussian compensation density
matching the active multipole moments of $f_R$. Split the periodic neutral
source as

```math
\rho_{\mathrm{tree}}(\mathbf{r}) = n_v(\mathbf{r}) - \sum_R p_R(\mathbf{r}) + \sum_R g_R(\mathbf{r}), \qquad \rho_R^{\mathrm{loc}}(\mathbf{r}) = f_R(\mathbf{r}) - g_R(\mathbf{r}),
```

```math
V_{\mathrm{es}} = G * \rho_{\mathrm{tree}} + \sum_R G * \rho_R^{\mathrm{loc}}.
```

- Compensation charges $g_R$ may overlap freely and are decoupled from $a_R$
  and $s_R$; Gaussian tails are truncated strictly by error tolerance
  ($\Gamma(l + 3/2, \alpha_R r_{\mathrm{cut}}^2)/\Gamma(l + 3/2) \le \varepsilon$,
  not at $r = a_R$).
- Total electrostatic energy includes the tree term
  $\frac{1}{2}\int_{\Omega} \rho_{\mathrm{tree}} V_{\mathrm{tree}}\,\mathrm{d}\mathbf{r}$,
  the cross coupling $\sum_R \int_{\Omega} \rho_R^{\mathrm{loc}} V_{\mathrm{tree}}\,\mathrm{d}\mathbf{r}$,
  exact radial/pairwise $\frac{1}{2}\sum_{R,R'} E_{RR'}^{\mathrm{loc-loc}}$
  including overlapping periodic images, nuclear self-energy subtraction, and
  the periodic $G = 0$ convention consistent with `assemble_scf_energy`. Both
  $V_{\mathrm{es}}$ and $E_{\mathrm{es}}$ must be invariant under changing the
  compensation width $\alpha_R$.

### 1.3 Koelling–Harmon local regularity split (`D3b`)

After `pymuffintin-fp-nmto` `P4`, non-relativistic (`"schroedinger"`) NMTO
densities are $C^4$ across $a_R$ and $s_R$ and are sampled directly on the
Chebyshev octree (`D1–D3a`). For `"scalar-koelling-harmon"`, avoid octree
over-refinement on sphere surfaces $r = s_R$ by feeding the tree a $C^4$
auxiliary radial continuation across $s_R$ while integrating the localized
$O(c^{-2})$ difference (both the four-component small-component density/matrix
term inside $s_R$ and the flux-matched large-component slope residual) on
atom-centered radial–Lebedev grids.

## 2. Component reuse and module layout

```text
src/pymuffintin/
├── coulomb/
│   ├── tree.py               unify AdaptiveTree + _build_hierarchy into one O(N_leaf)
│   │                         hash hierarchy with 2:1 balance completion and union refinement
│   ├── density.py            switch LeafDensity/LeafField in place to 1st-kind Chebyshev + DCT-II
│   ├── projection.py         add project_adaptive_density (level-batched Chebyshev sampling + tail check)
│   ├── kernels.py            vectorize erf/erfc (scipy.special); add BDMK local Gaussian table support
│   ├── dmk.py                update reference solver to Chebyshev leaves
│   ├── fast_dmk.py           Chebyshev target locals + vectorized/separable local remainder
│   └── fast_periodic_dmk.py  return Chebyshev V_tree on the source tree; exact w_a neutrality check
└── mto/
    └── mt_bdmk.py            overlappable (f_R, g_R) split, electrostatic energy closure,
                              level-batched orbital/XC/Delta H integration, Pulay tree mixer, SCF glue

../libmuffintin/crates/mt-python/
└── (thin addition, ~25 lines) batch evaluate_xc_points over muffintin_dft::evaluate_xc_point
```

Reuse without new wrappers:
- `libmuffintin._native.solve_core_radial_block` and `solve_scalar_radial_block`
  on spherical radial averages of $V_{\mathrm{es}} + V_{\mathrm{xc}}$;
- existing checkpoint `CoreStation` and iteration-1 startup sampled via
  `RegionalScalarSampler`;
- occupation-free `PeriodicNmtoBasisEvaluator` evaluated level-by-level on
  concatenated `(N_level_boxes * p^3, 3)` Chebyshev node batches so FINUFFT is
  called once per `(level, k)` rather than per leaf box.

## 3. Milestones (commit order)

| ID | Deliverable | Acceptance |
|---|---|---|
| D0 | Switch `coulomb/` in place to first-kind Chebyshev leaves, unified $O(N_{\mathrm{leaf}})$ 2:1-balanced hash tree, vectorized `scipy.special.erfc`, and same-tree potential output `LeafField` | Existing `tests/test_*dmk*.py` adapted to Chebyshev pass at $10^{-10}$ against analytic/Ewald references |
| D1 | Add `project_adaptive_density` with level-batched `PeriodicNmtoBasisEvaluator` sampling and union-tree $L^2$ algebra; benchmark on a frozen `"schroedinger"` periodic NMTO density | `G-BDMK-1` passes on leaf count, pointwise/integral reconstruction error, and charge conservation |
| D2 | Implement overlappable $(f_R, g_R)$ decomposition ($p_R = 0$ first) and periodic electrostatic energy closure in `mto/mt_bdmk.py` | `G-BDMK-2` passes invariance under $\alpha_R$ on $V_{\mathrm{es}}$ and $E_{\mathrm{es}}$ |
| D3 | Expose batch `evaluate_xc_points` in `mt-python`; wire $\Delta H_{\mathbf{k}}$, core states, total energy, and coefficient-space Pulay mixing for cubic-cell periodic FP-NMTO SCF (`D3a`: `"schroedinger"`, `D3b`: `"scalar-koelling-harmon"` local split) | `G-BDMK-3` passes frozen-potential band replay and full SCF agreement against `regional-fft` |
| D4 | Replace near-field Duffy fallback with separable Box–DMK local Gaussians + asymptotic correction; evaluate short-plane-wave translations / `PeriodicDMK` FFI (`v0.4-emto-nmto`) for triclinic cells and adaptive-grid ISDF-THC via `providers.Orbitals` | Wall-time reduction recorded at unchanged `D0–D3` accuracy; pair-density ISDF rank/error study |

## 4. Acceptance gates and diagnostics

```text
G-BDMK-1  class=A (after D1)
          Q: adaptive Chebyshev tree reconstruction of frozen 3-node cubic-cell
             "schroedinger" NMTO valence density (spherical-mt and intersecting omt)
          ref: direct PeriodicNmtoBasisEvaluator evaluation on an independent
               high-order spherical + interstitial test point set
          bound: relative L2 and max-norm error away from nuclei <= 1e-7 at
                 target tol=1e-7; integrated leaf charge matches independent
                 quadrature within 1e-8 e/cell

G-BDMK-2  class=A (after D2)
          Q: V_es(r) at fixed nuclear-interior, shell, and interstitial probes
             plus total electrostatic energy E_es under a 2x change of Gaussian
             compensation width alpha_R on a neutral multi-atom cubic cell with
             overlapping g_R tails
          ref: value at baseline alpha_R (and Ewald reference for analytic source)
          bound: max |Delta V_es| <= 1e-9 Ha; |Delta E_es| <= 1e-9 Ha/atom;
                 net tree charge neutrality residual <= 1e-12 e/cell

G-BDMK-3  class=A (after D3)
          Q1: frozen-potential target valence/conduction band eigenvalues (4+4
              window) using identical ReferenceState and H_ref, S_ref
          Q2: converged cubic-cell FP-NMTO SCF total energy per atom (spherical-mt
              and omt, first "schroedinger" in D3a, then KH in D3b)
          ref: converged regional-fft route at matched basis, k-mesh, smearing,
               and XC functional
          bound: Q1 max band difference <= 1e-3 eV (3.67e-5 Ha) or within
                 regional-fft grid convergence; Q2 |Delta E_tot| <= 1 meV/atom
                 (3.67e-5 Ha/atom)
```

Diagnostics (at most two before `DIGIT / HANDOFF`):
1. Replay `mt-bdmk` $\Delta H_{\mathbf{k}}$ and energy on the frozen converged
   `regional-fft` potential and density to separate quadrature/Poisson errors
   from SCF mixing or radial-feedback drift.
2. Sweep $\alpha_R \to 2\alpha_R$ at fixed density to separate $(f_R, g_R)$
   compensation/cross-energy bugs from tree polynomial truncation.

## 5. Boundaries

- Initial SCF support targets cubic periodic cells (`FastPeriodicDmk`);
  non-cubic primitive cells (such as oblique 2-atom diamond) must use their
  cubic conventional cell at matched k-point density until `D4`
  lands triclinic periodic support, and non-cubic cells fail fast at input
  validation.
- Open-boundary (OOO/PPO) NMTO requires matching free-space/slab envelope and
  energy boundary conditions and is not claimed merely by swapping `FastPeriodicDmk`
  for `FastDmk`.
