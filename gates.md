# Acceptance gates

A gate is a quantity, a reference, and a bound fixed before the first run.
Bounds are never revised after a result is seen; a different bound is a new
gate ID recorded with an event in `ledger.md`. Unit-test tolerances inside
the crates on `main` are not gates and are not listed here.

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-FRA-DFT-1 | `fra-lapw` | shifted hydrogen SCF charge (class A), retained FRA selection and two finite bands at Gamma and X | one electron, explicit FRA task | absolute error < 1e-9 electron; exact route, successful two-step smoke workflow and band solve | `crates/mt-runtime/tests/single_dft_scf.rs`, `fra_first_variation_runs_shifted_scf_and_frozen_bands` | PASS, evd-0037; one run, at most three diagnostic computations on failure |
| G-H2-LDA-1 | `h2-lda` | HOMO eigenvalue, LDA-PW92, matched box | periodic PySCF, `examples/h2_dft/periodic-reference.json` | 1e-3 Ha | `examples/h2_dft/compare.py` | closed, evd-0001 |
| G-H2-LDA-2 | `h2-lda` | total energy, matched box | same | 2e-2 Ha | `examples/h2_dft/compare.py` | closed, evd-0001 |
| G-H2-HF-0 | `h2-hf` | exchange, eigenvalue, and total identity residuals | 0 | 1e-8 Ha | `crates/mt-runtime/tests/gamma_valence_hf.rs` | open, evt-0010 |
| G-H2-HF-1 | `h2-hf` | $\lvert E_x + E_H/2 \rvert$ at the converged product basis | 0 | 5e-4 Ha | `compare.py` HF mode (planned) | open, evt-0010 |
| G-H2-HF-2 | `h2-hf` | $E_H$, box 8, field 18 | periodic PySCF RHF `exxdiv=None` | 5e-4 Ha | same | open, evt-0010 |
| G-H2-HF-3 | `h2-hf` | total energy, box 8 | same | 2e-3 Ha | same | open, evt-0010 |
| G-H2-HF-4 | `h2-hf` | HOMO, box 8 | same | 1e-3 Ha | same | open, evt-0010 |
| G-H2-HF-5 | `h2-hf` | $E_x$, sharp Spencer–Alavi kernel, box 12 | isolated PySCF RHF, −0.6585914 Ha | 1e-3 Ha | same | open, evt-0010 |
| G-KR-HF | `kr-hf` | frozen-SRA total energy | GTO 4c-DC-HF, −2788.884 Ha | none set | `examples/relativistic_hf/` | open; 1.2 Ha gap as reported 2026-09-05 |
| G-CTF-D1 to D6 | `ctf-rs` | each upstream driver's own metric, class R | pinned cc4s/ctf `f69cbb46` | upstream tolerance, unchanged | ctf-rs `docs/validation.md`, WSL 1/2/4; native runtime at D6 | closed, evd-1002 to evd-1008 (ctf-rs 354cf7d) |
| G-CTF-S1 | `ctf-rs` | the eight sparse drivers and five `test_sparse.py` semantics of `plans/ctf-rs/plan.v3.md` section 3, batches S1a to S1c, class R | same | same | ctf-rs `docs/validation.md` section per batch; WSL 1/2/4 once per batch; the S1 set once native at 1/2/4 | PASS, evd-1019, plan.v4 all13 WSL1/2/4 and full WSL; run d5861de, records 3dafffc |
| G-CTF-S1d | `ctf-rs` | `sparse_einsum_hadamard` and `sparse_scaled_expression` after the sparse Hadamard-index elimination of `plans/ctf-rs/plan.v4.md` section 4, class R | dense Rust computation of the same expression; the source step is pinned `contraction.cxx:5417-5527` | sum(abs(diff)) < 1e-14, the source file's own `allclose` | ctf-rs `docs/validation.md` "S1d and S1 close"; WSL 1/2/4 once, native 1/2/4 once | PASS, evd-1019, d5861de, WSL/native1/2/4 once |
| G-CTF-S1-CK7 | `ctf-rs` | `upstream_checkpoint_sparse` at the source default n=7, class R | the source six-decimal text round trip | norm2(v−u) < 1e-7·n·n·0.1·n = 3.43e-6 | same; WSL 1/2/4 once, native 1/2/4 once | PASS, evd-1019, d5861de, WSL/native1/2/4 once; replaces n3 HANDOFF |
| G-CTF-S1-AMG | `ctf-rs` | `upstream_algebraic_multigrid` at WSL 1/2/4 on the plan.v4 close tree, class R | the twice-smoothed Jacobi residual | rnorm < rnorm_alt | same; inside the one S1-set WSL run | PASS, evd-1019, d5861de, WSL1/2/4 once; native evd-1018 not repeated |
| G-CTF-A1 | `ctf-rs` | every gating driver after the audit remediation of `plans/ctf-rs/plan.v5.md`, class R; a changed result fails the refactor | pinned cc4s/ctf `f69cbb46` | upstream tolerance, unchanged | the full `scripts/acceptance-wsl.sh` with the S1 targets added, once at 1/2/4; native build once; the S1 set once native at 1/2/4 | PASS on macOS, evd-0025 (ctf-rs 7ffd5f2, 622/622, every baseline quantity reproduced); WSL and native reruns pending on MSI |
| G-CTF-C1 | `ctf-rs` | the six C1 items of `plans/ctf-rs/plan.v3.md` section 4: C1.1 model I/O roundtrip (class A, printed-precision bound stated before the run), C1.2 to C1.4 class R reruns, C1.5 native runtime | same; C1.1 ref = in-memory coefficients | upstream tolerance, unchanged; C1.1 as stated | ctf-rs `docs/validation.md` "C1 close"; full `scripts/acceptance-wsl.sh` 1/2/4 once; native build once; C1.5 native at 1/2/4 once | accepted, evt-0066 |
| G-CTF-R1 | `ctf-rs` | every D1 to D6 acceptance driver after the rsmpi binding change, class R | pinned cc4s/ctf `f69cbb46` | upstream tolerance, unchanged | ctf-rs `docs/validation.md` "rsmpi binding"; `scripts/acceptance-wsl.sh` 1/2/4 once; native build once; D6 native set once | passed, evd-1013 (ctf-rs 2b68406) |
| G-CTF-T1 | `ctf-tiled` | block-sparse tile contraction against the dense path, six rows of `plans/ctf-tiled/plan.v1.md` section 4, class A | dense contraction of the zero-padded data | 1e-12 × max abs of the dense result; present-tile set exact | ctf-rs `docs/validation.md` "T1 block-sparse tiles"; WSL 1/2/4 once | proposed, draft plan |
| G-CTF-T2 to T4 | `ctf-tiled` | norm filter, `PairList` distribution, R-join; contracts in plan section 4 | T1 results and the supercell-folded reference | as in the plan; ε fixed at authorization | same | proposed, after T1 |
| G-HFI-1 | `hf-input` | lowered HF spec vs hand-built spec, six rows in `plans/hf-input/plan.v1.md` | the hand-built spec | exact (`PartialEq`) | `crates/mt-runtime/tests/input_exact_exchange.rs` (planned) | proposed |
| G-HFI-2 | `hf-input` | `hf_energy_terms_ha total`, converted `h2_hf` example, A0 settings | the `h2-hf` A0 log on `main` | 1e-10 Ha | `examples/h2_dft/compare.py` HF mode | proposed |
| G-FPNMTO-R1 | `pymuffintin-fp-nmto` | $V_0$, `BoundaryJets`, $H_{\mathrm{ref}}$, $S_{\mathrm{ref}}$, $\Delta H_{\mathbf{k}}$, corrected eigenvalues, unnormalized $N_{\mathrm{rep}}$, and $E_{\mathrm{tot}}$ after `P0–P3` (1-rank vs 1-rank, 2-rank vs 2-rank), class R | `P0` baseline at pymuffintin `c6536149` / libmuffintin `f79d2cee` | 1e-9 Ha on $E_{\mathrm{tot}}$; scaled Frobenius 1e-10 (floor 1e-12); 1e-10 e/cell; same stop iteration (4) in all four runs | `tests/check_nmto_r1.py` at 1 and 2 MPI ranks | closed, evd-0027 |
| G-FPNMTO-I1 | `pymuffintin-fp-nmto` | exact interstitial mean $`V_0 = \tilde{V}_{\mathrm{masked}}(\mathbf{0})/\Theta_0`$, complete-vs-blocked `raw_components` parity, and frozen-potential 3-cutoff (`G_1 < G_2 < G_ref`) target-band convergence (`raw` vs `masked`, `P4`), class A | exact constant $C$, complete-build `raw_components`, and `G_ref` eigenvalues | $`\lvert V_0 - C \rvert \le 1\text{e-14}`$ Ha; parity 1e-11 Ha; `raw` error $\le 0.5\times$ `masked` at `G_1`, $\le 0.5$ meV at `G_2`, `raw` vs `masked` $\le 1.0$ meV at `G_ref` | `libmuffintin` export test + `tests/test_periodic_nmto.py` / diamond replay (planned) | FAIL, evd-0028; superseded by G-FPNMTO-I1v2 (plan.v2, evt-0101) |
| G-FPNMTO-S1 | `pymuffintin-fp-nmto` | constrained degree $5$ shell fit on named $v_{\mathrm{test}}$, active-shell `"schroedinger"` OMT $C^4$ continuity across $a_R$ and $s_R$ (`h = 1e-3` bohr 5-pt stencil), and 1-step OMT energy vs 4x-knot `P4` (`P5`), class A | exact $v_{\mathrm{test}}$, 0 jump across $a_R, s_R$, and 4x-knot `P4` reference | fit 1e-8 Ha (endpoints 1e-13/1e-12/1e-10); jumps 1e-13/1e-10/1e-8; 1-step energy 1e-4 Ha/atom | `tests/test_omt.py` and continuity probe (planned) | not run; superseded by G-FPNMTO-S1v2 (plan.v2, evt-0101); $`C^4`$ wording corrected by dated note (evt-0117) |
| G-FPNMTO-I1v2 | `pymuffintin-fp-nmto` | as `G-FPNMTO-I1` with Q2 raw vs masked at `G_ref` recorded, not scored (`P4`, plan.v2), class A | exact constant $C$, complete-build `raw_components`, and raw `G_ref` eigenvalues | $`\lvert V_0 - C \rvert \le 1\text{e-14}`$ Ha; parity 1e-11 Ha; `raw` error $\le 0.5\times$ `masked` at `G_1`, $\le 0.5$ meV at `G_2` | I1 runner on the `P4` landing commit | closed, evd-0031 (PASS; P4 landing 308638e) |
| G-FPNMTO-S1v2 | `pymuffintin-fp-nmto` | as `G-FPNMTO-S1` Q1 and Q2; single-step OMT energy vs native-knot `P4` recorded, not scored (`P5`, plan.v2), class A | exact $v_{\mathrm{test}}$ and 0 jump across $a_R, s_R$ | fit 1e-8 Ha (endpoints 1e-13/1e-12/1e-10); jumps 1e-13/1e-10/1e-8 | S1 runner on `P5` | FAIL, evd-0032 (Q2 d2n/dr2 jump at a_R; diagnostic evd-0033); P5 accepted by user decision with the FAIL on record (evt-0105); $`C^4`$ wording corrected by dated note (evt-0117) |
| G-FPNMTO-F1 | `pymuffintin-fp-nmto` | `P6` continuous constrained OMT fit with one degree-seven polynomial per active shell (plan.v3, revised before the first run, evt-0116): Q1 independent radial projection on a single-site $`g(r) + h(r)K_4`$ target whose radial part includes $`8x^3(1-x)^3(2x-1)^2`$ Ha, with variable $V_0$ and exterior volume term; Q2 diamond symmetry and primitive/conventional representation on a manufactured Fourier field with its finite MT projection through $`\ell = 4`$, two free coefficients per active site; Q3 quadrature stability on the two tracked first-step inputs, production degree-seven orders vs all orders doubled jointly (exact $j_0$ at both, no Lebedev), class A | Q1 independent degree-seven Legendre polynomial with independent $V_0$, the six endpoint equations and exterior volume term, constrained QR; Q2 exact symmetry of the unique minimiser (not an independent solver); Q3 the doubled-order result (dependent comparator) | Q1 $`\max_{[a,s]} \lvert v - v_{\mathrm{1D}} \rvert \le 1\text{e-10}`$ Ha; Q2 within-cell site tails 1e-10 Ha, mapped tails and $`\lvert \Delta V_0 \rvert`$ 1e-9 Ha; Q3 $`\max(\lvert \Delta V_0 \rvert, \max_R \lVert \Delta v_R \rVert_\infty) \le 1\text{e-7}`$ Ha per input | `tests/check_nmto_f1.py`, one run on the `P6` landing commit; push on PASS only | PASS, evd-0036 on da5b8bf, landed on main unchanged (evt-0120); revised before the run (evt-0116) |
| G-BDMK-1 | `pymuffintin-mt-bdmk` | adaptive 1st-kind Chebyshev tree reconstruction (`p=12`, `tol=1e-7`, `max_level=6`) of frozen cubic-cell `"schroedinger"` active-shell OMT valence density, class A | direct `PeriodicNmtoBasisEvaluator` on independent high-order test points ($`r \ge 0.2\,a_R`$) | rel $L^2 \le 1\text{e-7}$, rel max $\le 5\text{e-7}$ on $`r \ge 0.2\,a_R`$; pre-proj charge 1e-7 e/cell; leaves $\le 4096$ | `tests/test_dmk_projection.py` / `tests/test_mt_bdmk.py` (planned) | FAIL, evd-0029 (diagnostics evd-0030); superseded by G-BDMK-1v2 (mt-bdmk plan.v2, evt-0107) |
| G-BDMK-1v2 | `pymuffintin-mt-bdmk` | as `G-BDMK-1`, on post-`P5` `main` (fp-nmto `8335e95` or later) with the frozen fixture regenerated on that code (mt-bdmk plan.v2), class A | direct `PeriodicNmtoBasisEvaluator` on post-`P5` code, independent high-order test points ($`r \ge 0.2\,a_R`$) | rel $L^2 \le 1\text{e-7}$, rel max $\le 5\text{e-7}$ on $`r \ge 0.2\,a_R`$; pre-proj charge 1e-7 e/cell; leaves $\le 4096$ | `tests/check_bdmk_1.py` on the rebased `mt-bdmk` branch | FAIL, evd-0034 (leaf budget, 8352 > 4096; aborted start evt-0108; diagnostics evd-0035) |
| G-BDMK-2 | `pymuffintin-mt-bdmk` | `ZeroCellMean` $V_{\mathrm{es}}(\mathbf{r})$, $E_{\mathrm{es}}$, `coulomb`, and `madelung` at DMK `tol=1e-10` vs Ewald and under $\alpha_R \to 2\alpha_R$, class A | analytic Ewald lattice sum (`Q1`) and baseline $\alpha_R$ (`Q2`) | $\lvert \Delta V_{\mathrm{es}} \rvert \le 1\text{e-8}$ Ha, $\lvert \Delta E_{\mathrm{es}} \rvert \le 1\text{e-8}$ Ha/atom, pre-removal neutrality 1e-8 e/cell | `tests/test_mt_bdmk.py` (planned) | proposed |
| G-BDMK-3 | `pymuffintin-mt-bdmk` | frozen-potential target band window (4+4) and converged cubic-cell LDA-PW92 FP-NMTO SCF total energy/atom (`D3a` `"schroedinger"` OMT, `D3b` KH OMT and `spherical-mt`), class A | post-`P5` `regional-fft` (`interstitial_projection="raw"`) converged to $\le 0.3$ meV at natural $V_0$, `ZeroCellMean` gauge, matched basis, k-mesh, temperature, and LDA-PW92 | bands 1.0 meV; $\lvert \Delta E_{\mathrm{tot}} \rvert \le 1.0$ meV/atom | `tests/test_mt_bdmk.py` (planned) | proposed |
## Discipline

### G-MT-XC-1 (2026-10-21; class A)

State: closed, evd-0026 (2026-10-22).

Fixed manufactured cubic density and orders specified in mt-xc-angular plan.v2.
LDA-PW92 and PBE: maximum forbidden coefficient and cubic l=4 relation
residual <= 5e-10 Ha; all coefficients versus fixed order 59 <= 1e-8 Ha;
XC energy and density-potential integral versus order 59 <= 1e-8 Ha;
full versus block coefficients and both integrals <= 1e-10 Ha. All outputs
must remain finite. Focused test: `xc_field::tests::lebedev_cubic_xc_preserves_symmetry_and_matches_reference`.
Existing quadrature, core-continuation and input/API assertions retain their
own bounds. One integrated focused run, no post-pass numerical checks.

Every gate run follows Stop That Digit
(`~/.codex/skills/stop-that-digit/SKILL.md`):

- The contract is fixed first: quantity, units, reference, bound, class
  (R refactor, A algorithm, P parameter), budget.
- A difference inside the bound is closed even when unexplained. No
  roundoff proof, no extra precision, no sweep, no second backend.
- A failure gets at most the diagnostics its plan names, each stating the
  two explanations it separates, then `DIGIT / HANDOFF`.
- A study (parameter ladder) is a closed row list with a stopping rule and
  carries no verdict of its own; the verdict is a separate verify step.
- Bounds are not derived from noise, SCF residuals, or a wish for
  reassurance. `NaN`, non-convergence, and wrong electron counts fail
  regardless of the bound.

## Evidence entry

```text
## <date> · evd-NNNN · <workstream> <gate IDs> · main <sha>
DIGIT / PASS|FAIL|HANDOFF
Q: <quantity> (<unit>); class: <R|A|P>; ref: <reference>
bound: <b>; Delta: <d>; d: <Delta/bound>
command: <exact command>
log: <path on main or under evidence/>
scope: <what this run proves and what stays open>
```
