# Box-DMK octree projection rerun on post-P5 NMTO (`pymuffintin-mt-bdmk`)

- Workstream ID: `pymuffintin-mt-bdmk`
- Plan version: 2
- Approval: rerun decided by the user 2026-12-20 (`evt-0107`); the implementation authorization of `evt-0087` continues
- Supersedes: `plans/pymuffintin-mt-bdmk/plan.v1.md` for the `D1b` prerequisite and its acceptance gate only: `G-BDMK-1` becomes `G-BDMK-1v2`, and `D1b` with its gate runs on post-`P5` `main` instead of the fp-nmto `P3` evaluator. Every other part of plan.v1 stays in force, including the landed `D0`, `D1a`, `D2a`, and `D3x`, the `G-BDMK-2` and `G-BDMK-3` definitions, and the in-place notes recorded in its Status line.
- Repository: `weiyiguo9/pymuffintin` (`main` at `8335e95839f99f4b1f099ce1ca5bc6069ac344c3`, fp-nmto `P5`; `D1b` at `mt-bdmk` `09fcac6`, unpushed, to be rebased), paired with `weiyiguo9/libmuffintin` (`main` at `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`)
- Status source: false; state lives in `STATUS.md` and `ledger.md`

Status: dated note on §1 per `evt-0117`.

## 1. Why the gate is rerun

`G-BDMK-1` ran once on the fp-nmto `P3` evaluator and failed on the leaf
budget (`evd-0029`). The diagnostics (`evd-0030`) found slope and curvature
jumps of the `P3` density at $a_R$ and $s_R$, with 2112 of the 2176 direct
refinement marks on those sphere surfaces. Plan.v1 §1.3 relies on the
`"schroedinger"` active-shell density being $C^4$ across both surfaces, which
fp-nmto `P5` addresses; `P5` is on `main` at `8335e95` (`evt-0106`). The
stored `D1b` fixture cannot be read back after `P5` changed the radial
sample constructor, so it is regenerated on post-`P5` code.

> Note (2026-12-20, evt-0117): the premise above, that the active-shell density is $C^4$ across both surfaces after `P5`, is corrected: at finite Fourier cutoff the *represented* `"schroedinger"` active-shell OMT density is generically $C^2$, not $C^4$, at both $a_R$ and $s_R$. At $a_R$ the reference layer and the node energies differ, leaving a third-derivative jump that a truncated Fourier correction cannot cancel; at $s_R$ the quintic's third derivative is unconstrained. On the eight-carbon fixture the symmetry-averaged third-derivative jumps are about −0.99, −0.64, −0.85 e/bohr⁶ at 1.4 bohr and −0.19, −0.07, −0.14 e/bohr⁶ at 1.75 bohr (bond, antibond, generic; evd-0035). The text above is kept as written.

The user's words (2026-12-20), verbatim:

> 继续，重新生成算例并重跑

`evd-0029` and `evd-0030` are unchanged; they remain the result of
`G-BDMK-1`.

## 2. Milestone acceptance

| ID | Deliverable and acceptance (replaces the plan.v1 row) |
|---|---|
| D1b | Rebase `mt-bdmk` onto post-`P5` `main`; regenerate the frozen eight-carbon cubic diamond fixture on post-`P5` code; wire level-batched `PeriodicNmtoBasisEvaluator` sampling into the `D1a` projection. `G-BDMK-1v2` passes on that fixture. |

`G-BDMK-2` keeps its plan.v1 definition; its Q2 system is the regenerated
post-`P5` `D1b` fixture, so it runs after `G-BDMK-1v2`.

## 3. Gate

The quantity, reference, and bounds are those of plan.v1 `G-BDMK-1`,
unchanged. Only the prerequisite and the fixture's source revision change.

```text
G-BDMK-1v2  class=A (after D1b on post-P5 main; replaces G-BDMK-1)
            prerequisite: pymuffintin main at fp-nmto P5 (8335e95) or later; the frozen
                          fixture is regenerated on that code
            Q: adaptive Chebyshev tree reconstruction (p = 12, target tol = 1e-7,
               max_level = 6) of frozen 3-node cubic-cell "schroedinger" OMT valence
               density with active shells (s_R > a_R)
            ref: direct PeriodicNmtoBasisEvaluator evaluation on an independent
                 high-order spherical (r >= 0.2 a_R) + interstitial test point set
            bound: relative L2 error <= 1e-7 and relative max error on r >= 0.2 a_R
                   <= 5e-7; pre-projection integrated leaf charge matches independent
                   quadrature within 1e-7 e/cell; total leaf count <= 4096
```

One formal run. A failure gets at most the two plan.v1 §4 diagnostics, then
`DIGIT / HANDOFF` to the user; no bound is revised.
