# FP-NMTO acceptance gates after the I1 and S1 findings (`pymuffintin-fp-nmto`)

- Workstream ID: `pymuffintin-fp-nmto`
- Plan version: 2
- Approval: gate revision decided by the user 2026-12-20 (`evt-0101`); the implementation authorization of `evt-0087` continues
- Supersedes: `plans/pymuffintin-fp-nmto/plan.v1.md` for the `P4` and `P5` acceptance gates only: `G-FPNMTO-I1` becomes `G-FPNMTO-I1v2` and `G-FPNMTO-S1` becomes `G-FPNMTO-S1v2`. Every other part of plan.v1 stays in force, including the `P0–P5` deliverables, conventions, boundaries, and `G-FPNMTO-R1` (closed, `evd-0027`).
- Repository: `weiyiguo9/pymuffintin` (`main` at `5087a28ddb3b482e2dd8c7ae5ad2eb75db3f4b68`, `P3`; `P4` at `fp-nmto` `937185f` and `P5` at `0412034`, both unpushed), paired with `weiyiguo9/libmuffintin` (`main` at `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: dated note after §3 per `evt-0117`.

## 1. Why the gates change

`G-FPNMTO-I1` failed only on Q2 criterion 3, raw versus masked bands at
`G_ref` (`evd-0028`). The user attributes the disagreement to the old
masked treatment of the sphere-surface potential, so agreement with the
masked route is no longer an acceptance criterion for the raw route.

`G-FPNMTO-S1` was not run: its Q3 reference, the `P4` piecewise-linear fit
with four times the shell knots, has 53 columns and rank 22 on the fixed
`P0` quadrature (`evt-0100`), so it does not define a converged reference.

The user's words (2026-12-20), verbatim:

> 问题一 合并 我觉得这是旧代码球面势没处理好的问题
>
> 问题2 看另外两条
>
> 问题3 先不管 解决问题一二再说。。。

The `evd-0028` FAIL record is unchanged; it remains the result of
`G-FPNMTO-I1`.

## 2. Milestone acceptance

| ID | Acceptance (replaces the plan.v1 column) |
|---|---|
| P4 | `G-FPNMTO-I1v2` passes the exact interstitial-mean check, complete-vs-blocked parity, and the raw cutoff-convergence criteria; raw vs masked at `G_ref` is recorded |
| P5 | `G-FPNMTO-S1v2` passes the named analytic shell fit and `"schroedinger"` active-shell $C^4$ continuity across $a_R$ and $s_R$; the single-step energy difference against native-knot `P4` is recorded |

## 3. Gates

Quantities, references, and bounds not named as record-only are those of
plan.v1, unchanged.

```text
G-FPNMTO-I1v2  class=A (after P4, on the P4 landing commit; replaces G-FPNMTO-I1)
               Q1: V_0 = V_masked(0) / Theta_0 on a constant-interstitial test field,
                   plus complete-build vs MPI-blocked raw_components parity in libmuffintin
               ref: exact interstitial constant C; complete-build raw_components
               bound: |V_0 - C| <= 1e-14 Ha; max |raw_complete - raw_blocked| <= 1e-11 Ha
               Q2: frozen-potential target band replay (4+4 valence/conduction window,
                   fixed physical density and radial wells) across a 3-point field
                   G-cutoff ladder (G_1 < G_2 < G_ref) on diamond comparing raw vs masked
                   interstitial reconstruction
               ref: respective G_ref band eigenvalues
               bound (scored): max_band |eps_raw(G_1) - eps_raw(G_ref)|
                               <= 0.5 * max_band |eps_masked(G_1) - eps_masked(G_ref)|;
                               max_band |eps_raw(G_2) - eps_raw(G_ref)| <= 0.5 meV
               record only (unscored): max_band |eps_raw(G_ref) - eps_masked(G_ref)|

G-FPNMTO-S1v2  class=A (after P5; replaces G-FPNMTO-S1)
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
               record only (unscored): single-step OMT total energy difference per atom
                   between the P5 degree-5 spline and the native-knot P4 piecewise-linear
                   fit on the P0 intersecting-shell fixture
```

The plan.v1 diagnostics list still applies to a failing scored quantity.

> Note (2026-12-20, evt-0117): the $C^4$ wording of the `P5` acceptance row and the `G-FPNMTO-S1v2` Q2 reference is corrected: at finite Fourier cutoff the *represented* `"schroedinger"` active-shell OMT density is generically $C^2$, not $C^4$, at both $a_R$ and $s_R$. At $a_R$ the reference layer and the node energies differ, leaving a third-derivative jump that a truncated Fourier correction cannot cancel; at $s_R$ the quintic's third derivative is unconstrained. On the eight-carbon fixture the symmetry-averaged third-derivative jumps are about −0.99, −0.64, −0.85 e/bohr⁶ at 1.4 bohr and −0.19, −0.07, −0.14 e/bohr⁶ at 1.75 bohr (bond, antibond, generic; evd-0035). The text above is kept as written. The registered Q2 bounds and the S1v2 record (evd-0032, evd-0033, evt-0105) are unchanged.
