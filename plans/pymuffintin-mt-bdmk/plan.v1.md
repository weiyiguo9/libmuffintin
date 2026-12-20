# End-to-end Chebyshev adaptive Box-DMK full-potential NMTO (`pymuffintin-mt-bdmk`)

- Workstream ID: `pymuffintin-mt-bdmk`
- Plan version: 1
- Approval: implementation authorized 2026-12-20 (user, `evt-0087`; `D0` runs in parallel with `pymuffintin-fp-nmto` `P0–P3`; `D1a` and `D2a` need no evaluator and may run ahead; `D1b` and the `G-BDMK-1`/`G-BDMK-2` runs need its `P3` evaluator; `D3x` (LDA-PW92 radial-window XC overlay, analytic tests) may land ahead; the rest of `D3` and `G-BDMK-3` require `P4–P5`)
- Supersedes: none
- Repository: `weiyiguo9/pymuffintin` (`main` at `c65361493bb14d0d54525005c623ee9d9a3dfb86`), paired with `weiyiguo9/libmuffintin` (`main` at `f79d2ceeb3f24bbd2961af637466254523938d76`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: implementation authorized 2026-12-20 (`evt-0087`); revised in place per `evt-0085` and `evt-0086` before authorization; `D3` binding route corrected in place per `evt-0089`; landed `D0` rules, the `D1a`/`D1b` split, and `D2a` sequencing recorded in place per `evt-0093` and `evt-0094`; `D3x` sequencing per `evt-0097`; dated note on §1.3 item 1 per `evt-0117`.
Companion to `plans/pymuffintin-fp-nmto/plan.v1.md`. Upgrades
`src/pymuffintin/coulomb/` (and its callers in `tests/test_*dmk*.py`,
`benchmarks/benchmark_dmk_crossover.py`, `experiment/*dmk*.py`, and `README.md`)
in place from the earlier Legendre prototype to a struct-of-arrays,
first-kind Chebyshev adaptive octree Box–DMK solver with separable local
remainder tables, and couples it to FP-NMTO via overlappable reference-density
subtraction, `ZeroCellMean` gauge closure, and atom-centered XC/relativistic
overlays.

## Objective

Represent the smooth periodic valence density residual and solved electrostatic
potential on a shared 2:1-balanced first-kind Chebyshev octree, close the
`ZeroCellMean` electrostatic potential, `madelung`/`coulomb` energy terms, core
states, and LDA full-potential matrix elements with overlappable atom-centered
reference/compensation charges decoupled from $a_R$ and $s_R$, and validate
cubic-cell periodic FP-NMTO SCF against `regional-fft`.

## 1. Mathematical contracts

### 1.1 End-to-end first-kind Chebyshev octree and separable near field

Every cubic leaf box $B$ of width $h_B$ uses first-kind Chebyshev interior
nodes $\xi_j = -\cos\bigl((2j + 1)\pi / (2p)\bigr) \in (-1, 1)$ along each axis
and stores tensor-product Chebyshev coefficients $c_{abc}$ multiplying
$`T_a(\xi_x)\,T_b(\xi_y)\,T_c(\xi_z)`$ obtained directly via separable DCT-II:

**1. Exact charge and pre-removal neutrality check:** With
$`w_a = \int_{-1}^{1} T_a(\xi)\,\mathrm{d}\xi = 2 / (1 - a^2)`$ for even $a$ and
$0$ for odd $a$, the leaf charge is

```math
Q_B = \left(\frac{h_B}{2}\right)^3 \sum_{a,b,c} w_a\,w_b\,w_c\,c_{abc}.
```

Record and bound the pre-projection net cell charge residual
$\lvert \sum_B Q_B \rvert$ against the tree quadrature tolerance before
enforcing exact periodic neutrality via $c_{000} \leftarrow c_{000} - \bar{\rho}$
(replacing `FastPeriodicDmk`'s $64\varepsilon$ hard error, which rejects
quadrature-projected densities).

**2. Same-tree input/output (`LeafField`) and separable local tables in `D0`:**
One periodic Box–DMK solve evaluates $V_{\mathrm{tree}}$ at all leaf Chebyshev
nodes and stores its Chebyshev coefficients on the same octree so XC,
$\Delta H_{\mathbf{k}}$, and OMT reference sampling evaluate $V_{\mathrm{tree}}$
locally without re-running DMK or FINUFFT. Because evaluating
$N_{\mathrm{leaf}} p^3$ targets makes per-target 24-chart 3D Duffy quadrature
prohibitive, `D0` replaces the Duffy near-field loop with precomputed
scale-invariant one-dimensional/tensor Chebyshev neighbor tables (or fine-scale
separable local Gaussians plus asymptotic node correction), and selects proxy
`interpolation_order` (or short plane-wave translations) consistently with the
requested solver `tolerance`. Landed `D0` rules: with $`s = \sqrt{-\log \varepsilon}`$
for solver tolerance $\varepsilon$, the Gaussian band of a level with width $h$
covers inverse scales $`[s/(4h),\, s/(2h)]`$ with band cutoff $4h$; a leaf
pair's local tail is cut at $2H$, where $H$ is the width at the pair's last
common level; proxy order is $`\max(p,\, 2\lceil -\log_{10}\varepsilon \rceil)`$;
the near field uses separable Chebyshev tail tables (one-dimensional moments on
geometric panels in inverse Gaussian scale, reused across levels), with Duffy
quadrature kept only in the direct oracles; and free-space targets outside the
root box use the analytic $\mathrm{erf}$ kernel on the root proxy charges.

**3. Coefficient-space $L^2$ algebra, Pulay mixing, and coarsening:** Using the
constant $p \times p$ Gram matrix

```math
M_{aa'} = \int_{-1}^{1} T_a(\xi)\,T_{a'}(\xi)\,\mathrm{d}\xi =
\begin{cases}
\dfrac{1}{1 - (a + a')^2} + \dfrac{1}{1 - (a - a')^2}, & a + a'\ \text{even},\\[6pt]
0, & a + a'\ \text{odd},
\end{cases}
```

and exact dyadic parent-to-child refinement matrices $`R_{\pm}`$ onto the union
of 2:1-balanced trees (which remains 2:1-balanced), `density_rms` and Pulay
mixing of the composite state $`(\rho_{\mathrm{tree}}, n_{\mathrm{loc}})`$ close
algebraically. After each mix step, coarsen any eight sibling leaves whose tail
Chebyshev norm falls below $`0.1\,\tau_{\mathrm{tree}}`$ while preserving 2:1
balance, and enforce an explicit `max_level` ceiling around nuclear positions so
uncompensated higher-order cusps cannot refine unboundedly.

### 1.2 Overlappable Poisson split, `ZeroCellMean` gauge, and energy terms

With electron density $n(\mathbf{r}) \ge 0$ and electron electrostatic
potential $V_{\mathrm{es}}(\mathbf{r})$, define per site $R$

```math
f_R(\mathbf{r}) = n_{c,R}(|\mathbf{r} - \mathbf{R}|) - Z_R\,\delta(\mathbf{r} - \mathbf{R}) + p_R(\mathbf{r}),
```

where $p_R$ is an optional localized valence reference density ($p_R = 0$ in
`D2–D3`) and $g_R$ is a smooth Gaussian compensation charge matching the active
multipole moments of $f_R$, with tails retained up to
$\Gamma(l + 3/2, \alpha_R r_{\mathrm{cut}}^2)/\Gamma(l + 3/2) \le \varepsilon$
independently of $a_R$ and $s_R$:

```math
\rho_{\mathrm{tree}}(\mathbf{r}) = n_v(\mathbf{r}) - \sum_R p_R(\mathbf{r}) + \sum_R g_R(\mathbf{r}), \qquad \rho_R^{\mathrm{loc}}(\mathbf{r}) = f_R(\mathbf{r}) - g_R(\mathbf{r}).
```

**1. Exact `ZeroCellMean` potential gauge:** `FastPeriodicDmk` returns
$V_{\mathrm{tree}}$ with zero cell average, whereas each radially integrated
free-space local potential $`V_R^{\mathrm{loc}} = G * \rho_R^{\mathrm{loc}}`$
carries cell integral
$`-\frac{2\pi}{3}\int \rho_R^{\mathrm{loc}}(\mathbf{r})\,\lvert\mathbf{r}-\mathbf{R}\rvert^2\,\mathrm{d}^3r`$.
To match `libmuffintin`'s `HartreeGauge::ZeroCellMean` (`hartree.rs:552`) and
keep fixed NMTO energy nodes $E_n$ and $V_{\mathrm{es}}$ independent of
$\alpha_R$, add the exact $G = 0$ gauge shift:

```math
V_{\mathrm{es}}(\mathbf{r}) = V_{\mathrm{tree}}(\mathbf{r}) + \sum_R \left[ V_R^{\mathrm{loc}}(\mathbf{r}) + \frac{2\pi}{3\Omega} \int \rho_R^{\mathrm{loc}}(\mathbf{r}')\,\lvert\mathbf{r}' - \mathbf{R}\rvert^2\,\mathrm{d}^3r' \right].
```

**2. Consistent `coulomb` and `madelung` inputs to `assemble_scf_energy`:**
Evaluated on the **input** density of each SCF step (matching
`evaluate_total_energy`), compute total electrostatic energy

```math
E_{\mathrm{es}} = \frac{1}{2}\int_{\Omega} \rho_{\mathrm{tree}}\,V_{\mathrm{tree}}\,\mathrm{d}^3r + \sum_R \int_{\Omega} \rho_R^{\mathrm{loc}}\,V_{\mathrm{tree}}\,\mathrm{d}^3r + \frac{1}{2}\sum_{R,R'} E_{RR'}^{\mathrm{loc-loc}} - \sum_R E_R^{\mathrm{self}}
```

(including overlapping periodic-image $`\rho_R^{\mathrm{loc}}`$–$`\rho_{R'}^{\mathrm{loc}}`$
integrals and the local potential shift couplings) together with the
electron-potential contraction
$`\text{coulomb} = \int_{\Omega} (n_v + n_c)\,V_{\mathrm{es}}\,\mathrm{d}^3r`$
(evaluating $`n_{c,R}\cdot(-Z_R/r)`$ radially on each site's exponential mesh)
and $\text{madelung} = 2 E_{\mathrm{es}} - \text{coulomb}$, so
$\frac{1}{2}(\text{madelung} - \text{coulomb}) = E_{\mathrm{es}} - \int n_e V_{\mathrm{es}}$.

### 1.3 Sphere-surface regularity split, XC overlay, core extension, and symmetry

1. **Direct tree vs local radial split:** Only `"schroedinger"` `omt` with
   active shells ($s_R > a_R$) has $C^4$ valence orbitals and density across
   both $a_R$ and $s_R$ (`D1`, `D3a`). Both `"scalar-koelling-harmon"` ($C^{-1}$
   small-component step and $C^0$ flux-matched slope corner at $s_R$) and
   `spherical-mt` ($C^1$ jump $\Delta(ru)''$ at $a_R$) use a smooth $C^4$
   auxiliary radial continuation on the octree plus an atom-centered
   radial–Lebedev difference integral (`D3b`), avoiding $O(h^2)$ surface
   refinement blowup.

   > Note (2026-12-20, evt-0117): the $C^4$ statement for `"schroedinger"` active shells is corrected: at finite Fourier cutoff the *represented* `"schroedinger"` active-shell OMT density is generically $C^2$, not $C^4$, at both $a_R$ and $s_R$. At $a_R$ the reference layer and the node energies differ, leaving a third-derivative jump that a truncated Fourier correction cannot cancel; at $s_R$ the quintic's third derivative is unconstrained. On the eight-carbon fixture the symmetry-averaged third-derivative jumps are about −0.99, −0.64, −0.85 e/bohr⁶ at 1.4 bohr and −0.19, −0.07, −0.14 e/bohr⁶ at 1.75 bohr (bond, antibond, generic; evd-0035). The text above is kept as written.

2. **Nonlinear XC overlay (`lda-pw92` first):** Because $E_{\mathrm{xc}}[n_v + n_c]$
   and $V_{\mathrm{xc}}[n_v + n_c]$ are nonlinear and $n_c$ is localized on the
   exponential radial mesh, evaluate XC via a smooth radial partition-of-unity
   window $w_R(r)$ supported inside $a_R$: integrate $`(1 - \sum_R w_R)\,\varepsilon_{\mathrm{xc}}(n_v)`$
   on Chebyshev leaves and $`\sum_R w_R\,\varepsilon_{\mathrm{xc}}(n_v + n_{c,R})`$
   on atom-centered exponential–Lebedev grids, using the batch
   `evaluate_xc_points` PyO3 binding over `muffintin_dft::evaluate_scalar_xc_points`,
   the nonmagnetic point route shared with the `regional-fft` interstitial
   block (same density clamp; `pbe` input takes explicit derivative fields).
   Scope `D3` acceptance (`G-BDMK-3`) to `lda-pw92`; `pbe` requires verified
   tree+radial `DensityJet2` gradients/Hessians and is deferred beyond `D3`.
3. **Core mesh extension, symmetry, and restart:** Before calling
   `solve_core_radial_block`, extend each site's spherical average of
   $V_{\mathrm{es}} + V_{\mathrm{xc}}$ from $a_R$ to
   $r_{\max} = \max(4 a_R, 40 n^2 / Z_R)$ with the $C^1$ tail bridge of
   `core_station.rs:243-303`, and assemble $n_{c,R}(r)$ on that extended mesh.
   When `symmetry=True` reduces the k-mesh to the IBZ, symmetrize
   leaf node values over the active crystal point-group star (fixing and
   activating the currently unused symmetry path of
   `PeriodicNmtoBasisEvaluator.density`). Set `restart_checkpoint = None` (with
   full provenance annotations on `NmtoScfResult`) until lossless Chebyshev-tree
   checkpointing is added.

## 2. Component reuse and module layout

```text
src/pymuffintin/
├── tensor.py                 bound _contract_expression LRU cache size
├── coulomb/
│   ├── tree.py               struct-of-arrays Morton-ordered dyadic hash tree; unify
│   │                         AdaptiveTree + _build_hierarchy + 2:1 balance completion,
│   │                         union refinement, and sibling coarsening
│   ├── density.py            1st-kind Chebyshev LeafField/LeafDensity + DCT-II + w_a / M_aa'
│   ├── projection.py         vectorized project_density + project_adaptive_density
│   │                         (level-batched Chebyshev sampling, tail indicator, max_level)
│   ├── kernels.py            single _make_gaussian_band; vectorized scipy.special.erf/erfc;
│   │                         closed-form per-level local kernel + 1D Chebyshev local tables
│   ├── dmk.py                update free-space reference solver to Chebyshev leaves
│   ├── fast_dmk.py           level-batched array contractions (no per-cell Python dict loops),
│   │                         once-built Chebyshev barycentric matrices, separable near field
│   └── fast_periodic_dmk.py  return Chebyshev V_tree LeafField on source tree; pre-removal
│                             charge diagnostic; update tests, benchmarks/, and experiment/
└── mto/
    └── mt_bdmk.py            overlappable (f_R, g_R) split + ZeroCellMean shift + coulomb/madelung
                              energy closure, radial-window XC overlay, C^1-extended core adapter,
                              IBZ leaf-star symmetrization, union-tree Pulay mixer, SCF glue

../libmuffintin/crates/mt-python/
└── batch evaluate_xc_points(functional, density) binding over muffintin_dft::evaluate_scalar_xc_points
```

## 3. Milestones (commit order)

| ID | Deliverable | Acceptance |
|---|---|---|
| D0 | Upgrade `coulomb/` (and `tests/`, `benchmarks/`, `experiment/` callers) to struct-of-arrays Morton tree, 1st-kind Chebyshev `LeafField`, level-batched translations, separable Chebyshev near-field tables, and `tolerance`-matched proxy order | Adapted `tests/test_*dmk*.py` pass at solver `tolerance = 1e-8` (and `1e-10` with matched proxy/PW order) against analytic/Ewald references |
| D1a | Evaluator-independent: adaptive projection of a callable with `max_level` cap, exact tree symmetrization for signed axis permutations with dyadic translations, union-tree $L^2$ algebra, and sibling coarsening; bound `tensor.py` cache | Focused synthetic tests (no gate) |
| D1b | Wire level-batched `PeriodicNmtoBasisEvaluator` sampling into the `D1a` projection (needs `pymuffintin-fp-nmto` `P3`) | `G-BDMK-1` passes on frozen `"schroedinger"` active-shell OMT valence density |
| D2 | Implement overlappable $(f_R, g_R)$ decomposition ($p_R = 0$), `ZeroCellMean` potential gauge shift, and `coulomb`/`madelung` electrostatic energy closure in `mto/mt_bdmk.py` (`D2a`: on analytic sources, ahead of `D1b`) | after `D1b` provides the Q2 system, `G-BDMK-2` passes both mandatory Ewald reference check and $\alpha_R \to 2\alpha_R$ invariance |
| D3 | Expose batch `evaluate_xc_points` (`lda-pw92`) in `mt-python`; wire radial-window XC overlay, extended-mesh core solve, natural physical $V_0$ (interstitial volume mean $`\lvert I \rvert^{-1}\int_I V`$ for `spherical-mt` or least-squares fit to physical $V$ for `omt`, matching `pymuffintin-fp-nmto` `P4`), $\Delta H_{\mathbf{k}}$, and union-tree Pulay SCF (`D3a`: `"schroedinger"` active-shell OMT; `D3b`: KH and `spherical-mt` local radial split) | `G-BDMK-3` passes frozen-potential band replay and cubic-cell SCF total-energy comparison against post-`P5` `regional-fft` (`interstitial_projection = "raw"`) |
| D4 | Short plane-wave translations / `PeriodicDMK` FFI (`v0.4-emto-nmto`) for high-accuracy and triclinic cells; adaptive-grid ISDF-THC pair-density prototype via `providers.Orbitals` | Wall-time scaling and pair-density ISDF rank/error study recorded |

## 4. Acceptance gates and diagnostics

```text
G-BDMK-1  class=A (after D1b)
          Q: adaptive Chebyshev tree reconstruction (p = 12, target tol = 1e-7,
             max_level = 6) of frozen 3-node cubic-cell "schroedinger" OMT valence
             density with active shells (s_R > a_R)
          ref: direct PeriodicNmtoBasisEvaluator evaluation on an independent
               high-order spherical (r >= 0.2 a_R) + interstitial test point set
          bound: relative L2 error <= 1e-7 and relative max error on r >= 0.2 a_R
                 <= 5e-7; pre-projection integrated leaf charge matches independent
                 quadrature within 1e-7 e/cell; total leaf count <= 4096

G-BDMK-2  class=A (after D2 and D1b, run at tree/DMK tolerance = 1e-10)
          Q1: V_es(r) at fixed nuclear-interior, shell, and interstitial probes and
              total E_es, coulomb, and madelung on an analytic neutral multi-center
              Gaussian + point-nucleus cubic lattice with overlapping g_R tails
          ref: independent Ewald lattice sum in ZeroCellMean gauge
          bound: max |Delta V_es| <= 1e-8 Ha; |Delta E_es| <= 1e-8 Ha/atom;
                 pre-mean-removal net tree charge residual <= 1e-8 e/cell
          Q2: change of V_es(r), E_es, coulomb, and madelung under alpha_R -> 2 alpha_R
              on the frozen D1b OMT valence + core + nuclear system
          ref: baseline alpha_R values
          bound: max |Delta V_es| <= 1e-8 Ha; |Delta E_es| <= 1e-8 Ha/atom

G-BDMK-3  class=A (after D3 and pymuffintin-fp-nmto P4-P5; LDA-PW92, ZeroCellMean gauge)
          Prereq study: verify post-P5 regional-fft (interstitial_projection="raw")
                        convergence wrt G-cutoff and angular order to <= 0.3 meV on
                        bands and total energy/atom
          Q1: frozen-potential target valence/conduction band eigenvalues (4+4 window)
              using identical ReferenceState and H_ref, S_ref
          Q2: converged cubic-cell FP-NMTO SCF total energy per atom (D3a:
              "schroedinger" active-shell OMT; D3b: KH active-shell OMT and
              spherical-mt with natural interstitial-mean V_0 = |I|^-1 int_I V)
          ref: converged post-P5 regional-fft (interstitial_projection="raw") at
               matched basis, k-mesh, temperature, and LDA-PW92
          bound: Q1 max band difference <= 1.0 meV (3.67e-5 Ha);
                 Q2 |Delta E_tot| <= 1.0 meV/atom (3.67e-5 Ha/atom)
```

Diagnostics (at most two before `DIGIT / HANDOFF`):
1. Replay `mt-bdmk` $V_{\mathrm{es}}$, $V_{\mathrm{xc}}$, $\Delta H_{\mathbf{k}}$,
   and `coulomb`/`madelung` on the frozen converged `regional-fft` density to
   separate Poisson/XC quadrature differences from SCF mixing or radial
   feedback.
2. Sweep $\alpha_R \to 2\alpha_R$ and compare $V_{\mathrm{es}}$ cell mean against
   Ewald on a two-ion test cell to isolate `ZeroCellMean` gauge or
   $\rho_R^{\mathrm{loc}}$ cross-term defects from tree polynomial truncation.

## 5. Boundaries

- `D0–D3` target cubic periodic cells (`FastPeriodicDmk`, e.g. conventional
  8-atom cubic diamond at matched k-point density); non-cubic cells fail fast
  at input validation until `D4`.
- `D3` gates `lda-pw92` only; `pbe` and lossless Chebyshev-tree restart files
  remain separate follow-ups.
- Open-boundary (OOO/PPO) NMTO requires matching free-space/slab envelope and
  energy boundary conditions and is not claimed by swapping `FastPeriodicDmk`
  for `FastDmk`.
