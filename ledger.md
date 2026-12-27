# Ledger

Append-only, newest last. `evt` entries record state changes, `evd` entries
record gate runs in the form given in `gates.md`. A wrong entry is
superseded by a later entry that names it; nothing is edited or deleted.

## 2026-09-08 · evt-0001 · harness initialized · actor: claude

Orphan `harness` branch created from the `graft-rs` model with the reduced
record set of `README.md` and ADR-0001. No gate is claimed by this entry.

## 2026-09-08 · evt-0002 · scratch plans and decisions imported · actor: claude

Imported from the git-excluded `scratch/` of the `main` checkout, bodies
unchanged, each with a header naming its workstream, approval, and source:
`v0.1-lapw-foundation` (accepted, historical, closed), `v0.2-isdf-thc`
(accepted; M-A to M-Kc closed on `main`, M-L open), `v0.3-mto-family`
(draft), `v0.4-emto-nmto` (draft), `ctf-slate-binding` (draft), `h2-hf`
(proposed). Design notes imported as ADR-0002 (orbital configuration V2,
closed 2026-08-24), ADR-0003 (MTO density, Poisson, and kinetic axes,
superseded 2026-08-27 by the v0.3 and v0.4 plans), and ADR-0004
(relativistic core–valence exchange, recorded 2026-08-28). Scratch evidence
imported under `evidence/` with its original dates. Approval states are the
ones the source files carried; no plan was accepted by this import.

## 2026-09-07 · evd-0001 · h2-lda G-H2-LDA-1 G-H2-LDA-2 · main a1fdb87 (XC change), recorded through 9c870eb860f07e27abd34b761b90154450cd4adc

```text
DIGIT / PASS
Q: HOMO eigenvalue, total energy (Ha); class: A; ref: examples/h2_dft/periodic-reference.json (10 Bohr box)
bound: 1e-3 / 2e-2; Delta: 1.71e-4 / 8.12e-4; d: 0.17 / 0.04
command: cargo run --release -p libmuffintin-runtime --features fft-fftw --example h2_dft -- <out> 10 6 18 137035.9895 78
log: examples/h2_dft/results/box10-field18-grid78-step.log (main)
scope: box 10, orbital cutoff 6, field cutoff 18, truncated-step interstitial XC. The
0.8 mHa total residual was decomposed on main (examples/h2_dft/README.md): orbital
cutoff 6 to 7 removes 0.74 mHa, field cutoff is converged to 0.1 mHa, PySCF-side
errors are below 0.02 mHa. No HF or Kr claim.
```

## 2026-09-08 · evt-0003 · h2-hf plan.v1 proposed · actor: claude

`plans/h2-hf/plan.v1.md` written as Stop That Digit contracts (steps A0,
A1, A1v, A2, B, Bv; gates G-H2-HF-0 to G-H2-HF-5). Reference data in
`plans/h2-hf/pyscf-rhf-references.json`. Awaiting the user's acceptance
event before Codex starts; no run has been made.

## 2026-09-08 · evt-0004 · kr-hf registered as open · actor: claude

Workstream registered without a plan on record. State as reported on
2026-09-05 and not re-verified here: converged frozen-SRA Kr total
−2787.682 Ha against GTO 4c-DC-HF −2788.884 Ha; the VV exchange sector is
0.82 Ha too weak, CV 0.12 Ha too strong, CC matches after the smoothed
Spencer–Alavi kernel change; every run used box 8 and omega 0.8. The `h2-hf`
workstream is the sector-targeted test for this gap.

## 2026-09-08 · evt-0005 · ctf-slate-binding superseded · actor: user

The CTF/SLATE binding plan is retired. Its role is taken by the standalone
`ctf-rs` repository (`~/tmp/ctf-rs`, a Rust port of cc4s CTF pinned at
`f69cbb46e23bc2f39cda5722ce096f56301dab4f`) with its own coverage inventory
and validation record; nothing from it is tracked on this branch. The plan
file stays as history with a superseded header.

## 2026-09-08 · evt-0006 · ctf-rs plan.v1 proposed; ctf-slate-binding frozen · actor: user

The user asked for the dense-first order to live here as a plan rather than
as an edit of ctf-rs `docs/coverage.md`. `plans/ctf-rs/plan.v1.md` (B0, D1 to
D6, S1; class R contracts against the pinned upstream) awaits acceptance.
`plans/ctf-slate-binding/plan.v1.md` is frozen: superseded, no further edits.
This restates evt-0005 with the new plan path.

- state: ctf-rs = proposed
- note: ctf-rs = plan.v1 dense-first; per-run evidence stays in ctf-rs docs/validation.md
- state: ctf-slate-binding = frozen
- note: ctf-slate-binding = superseded by plans/ctf-rs/plan.v1.md

## 2026-09-08 · evt-0007 · STATUS.md generated from ledger state lines · actor: claude

`update-status.py` renders STATUS.md from `- state:` and `- note:` lines in
this ledger, the plan headers, and the main tip. The current states are
restated here so the generator has a complete input; nothing changes state.

- state: v0.1-lapw-foundation = closed
- note: v0.1-lapw-foundation = superseded by v0.2
- state: v0.2-isdf-thc = active (M-A to M-Kc closed, M-L open)
- note: v0.2-isdf-thc = first M-L probe in evidence/2026-08-28-ml0-adaptive-rank-probe/
- state: v0.3-mto-family = draft, not authorized
- state: v0.4-emto-nmto = draft, not authorized
- note: v0.4-emto-nmto = inherits v0.3
- state: h2-lda = closed 2026-09-07
- note: h2-lda = evd-0001; gates in examples/h2_dft/README.md on main
- state: h2-hf = proposed
- note: h2-hf = awaiting user acceptance before Codex starts
- state: kr-hf = open
- note: kr-hf = 1.2 Ha total-energy gap in the VV sector as reported 2026-09-05; box and omega axes untested

## 2026-09-08 · evt-0008 · ctf-rs plan.v1 accepted · actor: user

The user accepted `plans/ctf-rs/plan.v1.md` and handed it to Codex on MSI
(`D:/projects/ctf-rs`, harness mirror read-only). Authorized: B0, then D1 to
D6 in order; S1 stays deferred. Milestone closes and handoffs arrive as
ctf-rs commits plus `docs/validation.md` sections and are recorded here as
`evd` entries with the ctf-rs SHA.

- state: ctf-rs = active: B0 authorized, D1 to D6 in order; S1 deferred
- note: ctf-rs = plan.v1 accepted 2026-09-08; Codex on MSI executes; evidence in ctf-rs docs/validation.md

## 2026-09-08 · evt-0009 · two-writer protocol adopted · actor: user

Codex on MSI may now write harness records itself instead of handing lines
back: it commits on `harness-msi` in `D:/projects/libmuffintin-harness` with
ledger IDs from 1001, pushes that branch, and the Mac merges it into
`harness`. `ledger.md` and `STATUS.md` are union-merged and `STATUS.md` is
regenerated after each merge (README "Two writers"). The ctf-rs milestone
records of evt-0008 therefore arrive as `evd-1xxx` entries.

## 2026-09-08 · evd-1001 · ctf-rs B0 bookkeeping close · ctf-rs 4eb0a4b5e6efbde23446ac2a8093c5769a1315e2

```text
DIGIT / FAIL
milestone: B0; commit: 4eb0a4b5e6efbde23446ac2a8093c5769a1315e2
validation.md section: B0 sparse WIP disposition and expression inventory (2026-09-08)
Q: distributed_sparse_search_cache exact i64 results, layouts and cache statistics; class: R; ref: pinned f69cbb46
bound: exact; observed: WIP compilation failed before runtime (missing s/c/z GEMM declarations and five f64-to-usize mismatches)
runs: WSL compilation attempt before 1/2/4 execution; native not applicable
open: none; prescribed fallback retained f22da3a on wip/sparse-search-cache and returned delivery branch to da5354b
command: cargo test --test distributed_sparse_search_cache
```

- state: ctf-rs = B0 closed
- note: ctf-rs = rejected sparse cache WIP retained on its branch; expression rows reconciled; D1 next
## 2026-09-08 · evt-0010 · h2-hf plan.v1 accepted · actor: user

`plans/h2-hf/plan.v1.md` is accepted and immutable. Codex on the Mac
executes it against `main` at 69dafb8: deliverables 1 to 4, then steps A0,
A1, A1v, A2, B, Bv as Stop That Digit contracts. Gates G-H2-HF-0 to 5 are
open with the bounds fixed in `gates.md`. Verify steps arrive as `evd`
entries from evd-0002; the closing `evt` carries `closed` or `handoff`.

- state: h2-hf = active: deliverables 1 to 4, then A0 to Bv in order
- note: h2-hf = plan.v1 accepted 2026-09-08; Codex on the Mac executes; logs in examples/h2_dft/results/hf-*.log

## 2026-09-08 · evd-1002 · ctf-rs D1 dense scaling close · ctf-rs 43a06586567a20e3c533c8ab59656bd83eee318e

```text
DIGIT / PASS
milestone: D1; commit: 43a06586567a20e3c533c8ab59656bd83eee318e
validation.md section: D1 dense scaling and strip close (2026-09-08)
Q: scaling exact strip, virtual and packed checks; scalar; diag_sym; weigh_4D; dft; class: R; ref: pinned f69cbb46
bound: exact for integer/index/layout; upstream per driver otherwise; observed: all within
runs: scaling exact checks once on final source; WSL driver world/parity at 1/2/4 once; native compile/link
open: none
command: cargo test --test scaling; MPI runner cargo test --test upstream_scalar --test upstream_diag_sym --test upstream_weigh4d --test upstream_dft
```

- state: ctf-rs = D1 closed
- note: ctf-rs = dense scaling, virtual traversal, strip/restore and packed indexed scaling closed; D2 next
## 2026-09-08 · evd-0002 · h2-hf G-H2-HF-0 · main f65c193b03bfa941573b4c689605185b922ee219

```text
DIGIT / HANDOFF
Q: exchange/eigenvalue/total identity residuals (Ha); class: A; ref: 0
bound: 1e-8; Delta: unavailable because no outer iteration completed
checks: process killed with exit 137 at 515 plane waves, spinor dimension 1030; runs: 1
unresolved: can A0 complete within the local 24 GB resource boundary?
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0.log
log: examples/h2_dft/results/hf-a0.log (main)
scope: A0 stopped under the immutable plan's resource-kill rule. A1, A1v, A2,
B, and Bv were not run; no downstream evidence entry is claimed.
```

## 2026-09-08 · evt-0011 · h2-hf handed off at A0 · actor: codex

All four deliverables were committed on `main`, but A0 was killed before its
first completed outer iteration. Per plan.v1, the spinor dimension is recorded
and numerical execution stops without spending a diagnostic row or starting a
downstream study.

- state: h2-hf = handoff: can A0 complete within the local 24 GB resource boundary?
- note: h2-hf = evd-0002; deliverables complete on main; A1 through Bv not run

## 2026-09-08 · evd-1005 · ctf-rs D4 shared infrastructure close · ctf-rs 3acda59

```text
DIGIT / PASS
milestone: D4; commit: 3acda59
validation.md section: D4 shared infrastructure close (2026-09-08)
Q: exact memcontrol, timer, util, four-type SYR and flop-counter checks; class: R; ref: pinned f69cbb46
bound: exact integer/index/layout/BLAS/flop checks and timer invariants; observed: all within
runs: WSL world/parity at 1/2/4 once; mpi_low_memory_bench 0.002395 s once at four ranks; native compile/link
open: none
command: MPI runner cargo test for three D4 drivers; mpirun -n 4 release mpi_low_memory_bench; acceptance-native.ps1 -BuildOnly
```

- state: ctf-rs = D4 closed
- note: ctf-rs = process memory budgets, low-memory path, timers, util, four-type SYR and flop snapshots closed; D5 next

## 2026-09-08 · evt-0011 · hf-input proposed; ADR-0005 recorded · actor: user

The user decided that Hartree–Fock enters through the same input file and
`dft-scf` task as DFT, as `xc.kind = "exact-exchange"`, with the driver
family chosen from `xc`, `relativity`, and the core channels
(`decisions/ADR-0005-hf-is-an-xc-kind-of-dft-scf.md`). The refactor is
`plans/hf-input/plan.v1.md`: schema, lowering, an exact spec-equality test,
and the two HF examples reduced to input files plus printing. Gates G-HFI-1
and G-HFI-2 are class R. It starts after `h2-hf` closes or hands off;
`h2-hf` deliverables 1 and 2 are already on `main` (465be6e, 3ef6bca).

- state: hf-input = proposed
- note: hf-input = ADR-0005; starts after h2-hf is closed or handoff; no physics gates

## 2026-09-08 · evd-1003 · ctf-rs D2 optimized redistribution close · ctf-rs e2e60f96f7442e85ddc71aca0f62686503b8e68d

```text
DIGIT / PASS
milestone: D2; commit: e2e60f96f7442e85ddc71aca0f62686503b8e68d
validation.md section: D2 optimized dense redistribution close (2026-09-08)
Q: readwrite_test; readall_test; repack; permute_multiworld NS; reduce_bcast; subworld_gemm; class: R; ref: pinned f69cbb46
bound: upstream per driver; observed: all within
runs: WSL world/parity at 1/2/4 once; bench_redistribution 0.000077 s and bench_nosym_transp 0.000656 s once at four ranks; native compile/link
open: none
command: MPI runner cargo test for the six D2 drivers; mpirun -n 4 each release benchmark once
```

- state: ctf-rs = D2 closed
- note: ctf-rs = DGTOG ROR, block/global reshuffle, transpose, slice and packed padding closed; D3 next

## 2026-09-08 · evd-1004 · ctf-rs D3 dense contraction close · ctf-rs 00a4d12

```text
DIGIT / PASS
milestone: D3; commit: 00a4d12
validation.md section: D3 dense contraction close (2026-09-08)
Q: gemm_4D all branches; weigh_4D; sy_times_ns; ccsdt_t3_to_t2; ccsdt_map_test; multi_tsr_sym; seven studies/fast_* drivers; class: R; ref: pinned f69cbb46
bound: upstream per driver; observed: all within
runs: WSL world/parity at 1/2/4 once; native compile/link
open: none
command: MPI runner cargo test for the thirteen D3 drivers; acceptance-native.ps1 -BuildOnly
```

- state: ctf-rs = D3 closed
- note: ctf-rs = replication, four-type folded panels, automatic compressed contraction/sum planning and seven fast studies closed; D4 next
## 2026-09-08 · evt-0012 · h2-hf handoff ID collision superseded · actor: codex

The h2-hf handoff entry above reused `evt-0011` after that ID had been assigned
concurrently to the hf-input proposal. This append-only correction supersedes
the h2-hf entry's heading ID as `evt-0012`; its evidence, state, and unresolved
question remain unchanged.

- state: h2-hf = handoff: can A0 complete within the local 24 GB resource boundary?
- note: h2-hf = evd-0002; deliverables complete on main; A1 through Bv not run

## 2026-09-08 · evt-0013 · h2-hf handoff question answered: time, not memory · actor: claude

Two probes of the A0 command (`evidence/2026-09-08-h2-hf-a0-probe/`)
replace the unresolved question of evd-0002/evt-0012. Peak RSS was 2.06 GB
on the 24 GB machine; the process ran one core inside
`spinor_mpb::contract_interstitial_selections` (`fft-fftw` variant, one
TBLIS einsum per band pair, threads waiting at barriers). With timings on,
the first MPB rebuild spent 49.7 s in `vv.mt_contraction` and was still in
`vv.interstitial` after 300 s; the Fock loop may rebuild 40 times per outer
iteration, and `h2_hf.rs` prints nothing until the driver returns, so the
4400 s silence was expected behavior of a slow path, not a hang or a kill
for memory. A0 resumes unchanged once the rebuild is fast enough to finish
the run; no bound, row, or setting of plan.v1 changes.

- state: h2-hf = handoff: A0 blocked by the fft-fftw interstitial MPB contraction (>300 s per rebuild, one core); memory peak 2.1 GB
- note: h2-hf = evd-0002 handoff re-read by evt-0013; perf fix on main needed before A0 can complete

## 2026-09-08 · evt-0014 · h2-hf resumes after a perf fix on main · actor: user

The user authorized a performance commit on `main` before A0 is rerun:
batch the `fft-fftw` variant of `spinor_mpb::contract_interstitial_selections`
per left band (the non-fftw variant already batches 64 selections per
einsum) and name where `vv.mt_contraction` spends its 49.7 s. Acceptance
is class R only: the `gamma_valence_hf` identities stay at 1e-8 and the
fftw and non-fftw vertices agree to 1e-10. Codex on the Mac executes, then
resumes plan.v1 at A0 with the exact evd-0002 command; the plan is
unchanged. Codex writes `evd-0003`+ and `evt-0015`+.

- state: h2-hf = active: perf fix on the fft-fftw interstitial contraction, then A0 to Bv as in plan.v1
- note: h2-hf = evt-0013 diagnosis; Codex on the Mac executes; evd-0003+ / evt-0015+

## 2026-09-08 · evd-1006 · ctf-rs D5 native interface close · ctf-rs 36fe4f7

```text
DIGIT / PASS
milestone: D5; commit: 36fe4f7
validation.md section: D5 native interface and FFT close (2026-09-08)
Q: partition, algebra, vector/scalar, common helpers, FFT/DFT and endomorphism/function drivers; class: R; ref: pinned f69cbb46
bound: exact interface checks and upstream per-driver numerical bounds; observed: all within
runs: WSL world/parity at 1/2/4 once; native compile/link
open: none
command: MPI runner cargo test for the twelve D5 drivers; acceptance-native.ps1 -BuildOnly
```

- state: ctf-rs = D5 closed
- note: ctf-rs = native partition/value/algebra/common interfaces and FFT/DFT drivers closed; D6 next

## 2026-09-08 · evd-1007 · ctf-rs D6 native runtime handoff · ctf-rs 17402f3c8cfbbfd3467d8092682ae77eabe4fbfb

```text
DIGIT / HANDOFF
milestone: D6; commit: 17402f3c8cfbbfd3467d8092682ae77eabe4fbfb
validation.md section: D6 dense drivers and native runtime handoff (2026-09-08)
Q: dense test_suite subset, eleven examples, dense low-memory path, two informational benchmarks and native dense runtime; class: R; ref: pinned f69cbb46
bound: upstream per driver; observed: all WSL values within, native produced no value
runs: WSL world/parity at 1/2/4 once; benchmarks once at four ranks; native compile/link passed; native runtime stopped before first driver
open: can Microsoft MPI mpiexec be installed so the native 1/2/4-rank dense runtime can execute?
command: MPI runner cargo test for D6 drivers; acceptance-native.ps1 -BuildOnly; acceptance-native.ps1 -D6Only
```

- state: ctf-rs = D6 handoff: d4_blas_flops never executed because mpiexec was not found
- note: ctf-rs = D6 code and WSL 1/2/4 closed; native compile/link passed; install Microsoft MPI launcher before the one remaining runtime gate

## 2026-09-08 · evd-0003 · h2-hf FFTW interstitial batching · main 44fd1886a60bc6ee2b1ecb8cf303ab6cc4abc644

```text
DIGIT / PASS
Q: exchange/eigenvalue/total identity residuals (Ha); class: R; ref: gamma_valence_hf fixture
bound: 1e-8 unchanged; Delta: every residual passed the existing assertions
checks: focused test once without and once with fft-fftw; runs: 2; numerical verification closed

DIGIT / PASS
Q: first-build interstitial vertex coefficients; class: R; ref: non-fftw build
bound: 1e-10 absolute; Delta: 0; d: 0
checks: 432 complex coefficients, no key mismatches; comparisons: 1; numerical verification closed

STUDY / REPORT
Q: first-rebuild vv.interstitial seconds; class: P; ref: >300 s before
bound: none; observed: >564 s after, first rebuild incomplete at 600 s process cap
context: vv.mt_contraction was 49.667629 s before and 35.201104 s after
commands: cargo test -p libmuffintin-runtime --test gamma_valence_hf; cargo test -p libmuffintin-runtime --features fft-fftw --test gamma_valence_hf; gawk coefficient comparison recorded in the evidence README
log: evidence/2026-09-08-h2-hf-fft-batching/timing-after.log
scope: coefficient dumps and their exact comparison command are in evidence/2026-09-08-h2-hf-fft-batching/. The temporary test hook and timing example were never committed.
```

## 2026-09-08 · evd-0004 · h2-hf G-H2-HF-0 rerun · main 44fd1886a60bc6ee2b1ecb8cf303ab6cc4abc644, recorded through a5bd71dbc9a604c094ee60abfa1ab8541fce24a5

```text
DIGIT / HANDOFF
Q: exchange/eigenvalue/total identity residuals (Ha); class: A; ref: 0
bound: 1e-8; Delta: unavailable because no outer iteration completed
checks: exact A0 rerun reached the authorized 1800 s wall limit; runs: 1
unresolved: what performance change beyond per-left-band projection batching is needed for A0 to return within 30 minutes?
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0.log
supervisor: /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s
log: examples/h2_dft/results/hf-a0.log (main)
timing log: evidence/2026-09-08-h2-hf-fft-batching/timing-after.log
scope: A0 stopped under the user-authorized wall-time rule. A1, A1v, A2, B, and Bv were not run; no downstream evidence entry is claimed.
```

## 2026-09-08 · evt-0015 · h2-hf handed off after bounded A0 rerun · actor: codex

The requested `fft-fftw` projection batching is on `main` and passed both
class-R checks. Its single timing probe still did not complete the first MPB
rebuild, and the unchanged committed A0 example did not return within the
authorized 30-minute wall limit. Numerical execution therefore stops before
A1 without changing plan.v1.

- state: h2-hf = handoff: what performance change beyond per-left-band projection batching is needed for A0 to return within 30 minutes?
- note: h2-hf = evd-0003 batching checks passed; evd-0004 A0 timed handoff; A1 through Bv not run

## 2026-09-08 · evt-0016 · h2-hf: the rebuild selects all 1030² band pairs · actor: claude

Answers the evt-0015 handoff question. A scratch build printed the size
at the start of `vv.interstitial`: 1 060 900 selections (1030²), 3 809 raw
components, 515 product waves, a 21³ pair FFT grid
(`evidence/2026-09-08-h2-hf-a0-probe/README.md`, "After the batching
commit"). `rebuild_exchange` on the Gamma valence path selects every
`(left_band, right_band)` pair of the spinor window; the relaxed-core frame
already restricts `left_band` to occupied bands. The perf change needed is
that restriction on the valence path, with the same occupation criterion
the exchange assembly uses; it removes roughly 97 % of the pairs at the A0
settings (about 30 bands carry a nonzero Fermi tail at 1 mHa) and more if
the assembly ignores tails below its own threshold. `vv.mt_contraction`
scales with the same selection list.

- state: h2-hf = handoff: rebuild_exchange builds 1030² pair vertices; restrict left bands to occupied, then rerun A0
- note: h2-hf = evt-0016 diagnosis; next perf task not yet assigned

## 2026-09-08 · evt-0017 · h2-hf perf fix assigned to the herdr claude-worker pane · actor: user

The user assigned the evt-0016 change (restrict `rebuild_exchange` left
bands to occupied bands on the Gamma valence path) and the A0 to Bv rerun
to the Claude session in the herdr `claude-worker` pane on the Mac. Task
text: the session scratchpad file `worker-task-h2-hf-perf.md`. Class R
acceptance only for the change; plan.v1 unchanged. The worker writes
evd-0005+ and evt-0018+.

- state: h2-hf = active: perf fix (occupied left bands) by claude-worker, then A0 to Bv as in plan.v1
- note: h2-hf = evt-0016 diagnosis; claude-worker executes; evd-0005+ / evt-0018+

## 2026-09-08 · evd-0005 · h2-hf occupied left bands · main 78b84917cb961d2265009582ff39df2d8c6070a8

```text
DIGIT / PASS
Q: exchange/eigenvalue/total identity residuals (Ha); class: R; ref: gamma_valence_hf fixture
bound: 1e-8 unchanged; Delta: every residual passed the existing assertions
checks: focused test once without and once with fft-fftw; runs: 2; numerical verification closed

DIGIT / PASS
Q: fixture total_energy and exchange_energy (Ha); class: R; ref: the same fixture at a5bd71d
bound: 1e-10; Delta: 0; d: 0
checks: total -5.32924235801359503e-1 and exchange -1.71511931745922745e-5 before and after, in both builds; runs: 2 before and 3 after, one after run repeated to confirm the incremental rebuild; numerical verification closed

STUDY / REPORT
Q: first-rebuild selection count and vv.interstitial seconds at the A0 settings; class: P; ref: 1 060 900 and >420 s
bound: none; observed: 39 140 selections (38 occupied left bands of 1030) and vv.interstitial 27.281 s
context: vv.mt_contraction fell from 35.201 s to 0.613 s and the whole first vv.mpb_rebuild took 28.658 s
commands: cargo test -p libmuffintin-runtime --test gamma_valence_hf; cargo test -p libmuffintin-runtime --features fft-fftw --test gamma_valence_hf; the A0 command against a scratch timing copy of the example
log: evidence/2026-09-08-h2-hf-a0-probe/timing-occupied.log
scope: `build_spinor_mpb_exchange` requires every square-layout column, so the
call moved to `contract_selected_spinor_mpb_exchange_with_operators`, the
crate-internal VV consumer the relaxed-core frame already uses, with
`assemble_coulomb` in the caller. Both routes end in the same
`contract_rectangular_exchange` over an auxiliary basis independent of the
selection list, which is why the fixture energies are bit identical. The A0
gate value under a5bd71d is unavailable because that build never returned.
The temporary fixture print, the scratch example, and the selection-count
print were never committed.
```

## 2026-09-08 · evt-0018 · h2-hf perf fix committed, A0 rerun · actor: claude

The evt-0016 restriction is on `main` at 78b8491 and passed both class-R
checks with zero change in the fixture energies. The first MPB rebuild at
the A0 settings dropped from an unfinished 1 060 900-vertex build to 39 140
vertices in 28.7 s, and the committed A0 example now returns in 251 s.

- state: h2-hf = active: A0 rerun after the occupied-left-band perf fix
- note: h2-hf = evd-0005 class-R checks passed; A0 verify next

## 2026-09-08 · evd-0006 · h2-hf G-H2-HF-0 A0 identity handoff · main 78b84917cb961d2265009582ff39df2d8c6070a8, recorded through 05b6d520f7c04c7855abf655a3731b90f141771b

```text
DIGIT / HANDOFF
Q: valence eigenvalue identity residual (Ha); class: A; ref: 0
bound: 1e-8; Delta: 3.4089473164444770e-4; d: 3.4e4
checks: the exchange and total identity gates are never reached, the driver returns on the first one that fails; runs: 1 + the 3 diagnostics plan.v1 lists for A0
diagnostic 1: --fock-max-iterations 256 gives the identical residual, so the Fock iteration limit is not the cause
diagnostic 2: orbital 3 / product 3 fails the same identity at 1.4380668996653856e-4, so it does not change which identity fails
diagnostic 3: the gamma_valence_hf fixture at product_g_max 4 holds every identity at 1e-8, so the driver itself is sound at that product cutoff
unresolved: is the 3.4e-4 residual only the example's own 1e-5 Fock exit tolerance showing through the 2e-8 identity gate, or a defect of the two-site setup under fractional occupation tails?
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0.log
supervisor: /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s
log: examples/h2_dft/results/hf-a0.log and hf-a0-diag1-fock256.log, hf-a0-diag2-orb3prod3.log, hf-a0-diag3-fixture-productg4.log (main)
scope: A0 returned in 251 s and failed its gate; the driver errors before the
example prints hf_energy_terms_ha, so the row has no E, HOMO, E_H, or E_x.
Diagnostic 3 does not separate a two-site setup error from a driver defect
under fractional occupation tails: the fixture carries one fully occupied
band while A0 spreads 38 fractionally occupied bands over the 1 mHa tail. The
example exits its Fock loop at fock_density_tolerance 1e-5 and
fock_feedback_tolerance 1e-5 Ha; the fixture that passes at 1e-8 exits at
1e-7 and 1e-8 Ha. A1, A1v, A2, B, and Bv were not run and claim no evidence.
Nothing in plan.v1 authorizes moving the tolerance, so the plan stops here.
```

## 2026-09-08 · evt-0019 · h2-hf handed off on the A0 identity gate · actor: claude

The perf fix answered the evt-0016 wall-time question and A0 is now a
numerical result rather than a timeout. It fails plan.v1's class-A digit,
its three listed diagnostics are recorded in evd-0006, and the plan stops
before A1 without any tolerance being changed.

- state: h2-hf = handoff: A0 fails the valence eigenvalue identity at 3.4e-4 against 1e-8; is that the example's 1e-5 Fock exit tolerance or a two-site defect?
- note: h2-hf = evd-0005 perf checks passed; evd-0006 A0 handoff; A1 through Bv not run

## 2026-09-08 · evt-0020 · h2-hf Fock exit tolerance fix authorized, assigned to claude-worker · actor: claude

The user accepted the evt-0019 handoff reading: evd-0006 diagnostic 1
(Fock limit doubled) reproduced the 3.4e-4 residual to every digit, so the
Fock loop exits normally at the example's 1e-5 density and feedback
tolerances, which the passing fixture sets to 1e-7 and 1e-8. The user
authorized one fix(examples) commit adopting the fixture's Fock exit
tolerances (solver settings plan.v1 does not fix; every bound stays as
written) and one rerun of A0 under the unchanged A0 contract: a pass
continues A1 through Bv, a failure is a driver defect handoff. The
claude-worker pane executes; its records continue at evt-0021 and evd-0007.

- state: h2-hf = active: A0 rerun with the fixture's Fock exit tolerances (claude-worker)
- note: h2-hf = evt-0019 handoff accepted as an example defect; plan.v1 bounds unchanged
## 2026-09-08 · evd-1008 · ctf-rs D6 native runtime close · ctf-rs 354cf7dc1e2f675d8ed88352e6f579aa70185970

```text
DIGIT / PASS
milestone: D6; commit: 354cf7dc1e2f675d8ed88352e6f579aa70185970
validation.md section: D6 dense drivers and native runtime close (2026-09-08)
Q: dense test_suite subset, eleven examples, dense low-memory path, two informational benchmarks and native dense runtime; class: R; ref: pinned f69cbb46
bound: exact or upstream per driver; observed: all within
runs: WSL world/parity at 1/2/4 once; benchmarks once at four ranks; native compile/link once; native runtime at 1/2/4 once after Microsoft MPI installation
open: none
command: MPI runner cargo test for D6 drivers; acceptance-native.ps1 -BuildOnly; acceptance-native.ps1 -D6Only
```

This entry supersedes the native-runtime HANDOFF in evd-1007 after the required
Microsoft MPI launcher became available; no acceptance bound or fixture changed.

- state: ctf-rs = D6 closed
- note: ctf-rs = D6 WSL and native 1/2/4 passed; dense-first objective complete; S1 not started

## 2026-09-08 · evd-0007 · h2-hf G-H2-HF-0 A0 identity handoff after the Fock exit tolerance fix · main 30cc770931069be0527ff2f31424efb09001d1f7, recorded through 815fe4c028e97e197ea73dd301069f29da42ade3

```text
DIGIT / HANDOFF
Q: valence eigenvalue identity residual (Ha); class: A; ref: 0
bound: 1e-8; Delta: 1.6477445782814293e-7; d: 16.5
checks: the gates run in the order electron count, exchange identity, valence eigenvalue identity, total identity, so the exchange identity passed the driver 2e-8 check without printing its value and the total identity was never reached; runs: 1
budget: the single diagnostic the rerun contract allowed was conditional on the run stopping at the Fock iteration limit; the driver reaches its identity gate only after the Fock loop has converged, so no diagnostic was authorized and none was spent
unresolved: the residual is no longer the example's Fock exit tolerance showing through the gate, so the eigenvalue identity of the two site Gamma valence path does not close at 1e-8 for reasons inside the driver
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0.log
supervisor: /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s
log: examples/h2_dft/results/hf-a0.log (main); the evd-0006 run is preserved as examples/h2_dft/results/hf-a0-fock1e-5.log
scope: 30cc770 adopts the gamma_valence_hf fixture's fock_density_tolerance
1e-7 and fock_feedback_tolerance 1e-8 Ha in crates/mt-runtime/examples/h2_hf.rs
and changes nothing else; FOCK_MAX_ITERATIONS stays 128 and every plan.v1 bound
stays as written. The rerun moved the residual by a factor of 2069 and still
fails, so the evt-0019 question is answered in the negative: the 1e-5 exit
tolerance was most of the 3.4e-4, but 1.6e-7 survives it. The driver returns
before the example prints hf_energy_terms_ha, so this row has no E, HOMO, E_H,
E_x, and no printed Fock iteration count; the wall time is 282 s measured from
the output directory to the log, not from an hf_final line. A1, A1v, A2, B, and
Bv were not run and claim no evidence.
```

## 2026-09-08 · evt-0021 · h2-hf handed off again on the A0 identity gate · actor: claude

The evt-0020 authorization is spent. The fix landed as one fix(examples)
commit, the A0 rerun used the unchanged evd-0002 command, and A0 still fails
its class A digit at 1.6477445782814293e-7 against 1e-8. The residual is
16.5 times the bound and 16.5 times the 1e-8 Ha feedback tolerance the Fock
loop exited on, so it is not a residue of the exit setting that was changed.
Per evt-0020 this is a driver defect and was not investigated further.

- state: h2-hf = handoff: A0 still fails the valence eigenvalue identity, now at 1.6e-7 against 1e-8, with the example's Fock exit tolerances at the fixture's values
- note: h2-hf = evd-0007 supersedes the evd-0006 reading; main 30cc770 fix and 815fe4c docs; A1 through Bv not run

## 2026-09-08 · evt-0022 · h2-hf second Fock exit tolerance step authorized, assigned to claude-worker · actor: claude

Orchestrator reading of evd-0007, accepted by the user: the valence
eigenvalue identity residual tracks the example's Fock exit tolerance
(feedback 1e-5 to 1e-8 moved it from 3.409e-4 to 1.648e-7, a factor 2069
for a factor 1000), with a prefactor of 16 to 34 between the residual and
the feedback tolerance. The evt-0021 inference "16.5 times the feedback
tolerance, therefore not a residue" divides two different quantities and
does not follow. The driver-side finding is a contract mismatch, not
two-site physics: the Gamma valence path gates its identities at a fixed
2e-8 regardless of the caller's exit tolerances, while the relaxed-core
path gates at fock_feedback_tolerance and the KH+SOC path at
max(2e-8, N_val * feedback); the Gate error also returns before the
iteration diagnostics are recorded, so the actual exit residuals are never
printed. Both are deferred to the hf-input refactor (plans/hf-input). The
user authorized one more fix(examples) commit, density 1e-9 and feedback
1e-10, and one A0 rerun under the unchanged A0 contract with a prediction
fixed before the run: residual in [1e-9, 4e-9], at least 40 times below
1.648e-7; a residual within a factor 3 of 1.648e-7 is a floor and a
genuine driver defect. A pass continues A1 through Bv. The claude-worker
pane executes; its records continue at evt-0023 and evd-0008.

- state: h2-hf = active: second A0 rerun, Fock exit tolerances 1e-9 / 1e-10, prediction 1e-9 to 4e-9 (claude-worker)
- note: h2-hf = evd-0007 read as a convergence residue; driver gate versus exit tolerance mismatch deferred to hf-input

## 2026-09-08 · evd-0008 · h2-hf G-H2-HF-0 A0 wall cap handoff at Fock exit tolerances 1e-9 / 1e-10 · main 08f7c21c9e71b0382363ae32d0347f3ce38abbd3, recorded through 421a44750468e8d34a375a6dea387f07fa82da4e

```text
DIGIT / HANDOFF
Q: valence eigenvalue identity residual (Ha); class: A; ref: 0
bound: 1e-8; Delta: unavailable, no outer iteration completed
prediction: untested; the run produced no residual, so it neither confirms the predicted 1e-9 to 4e-9 nor shows a floor near 1.6477e-7
checks: killed by the supervisor at the 1800 s cap, exit 124, after writing only its two header lines; runs: 1
budget: plan.v1 diagnostic 1 was conditional on the run ending in a Fock not-converged error; it ended in a wall clock kill, so no diagnostic was authorized and none was spent
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0.log
supervisor: /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s
log: examples/h2_dft/results/hf-a0.log (main), two lines, header only; the evd-0007 run is preserved as examples/h2_dft/results/hf-a0-fock1e-8.log
scope: 08f7c21c9e71b0382363ae32d0347f3ce38abbd3 sets FOCK_DENSITY_TOLERANCE 1e-9 and
FOCK_FEEDBACK_TOLERANCE_HARTREE 1e-10 in crates/mt-runtime/examples/h2_hf.rs
with a two line comment and changes nothing else; FOCK_MAX_ITERATIONS stays 128
and every plan.v1 bound stays as written. This is not the plan.v1 memory kill
case: the command, the plane wave dimension and the spinor basis are identical
to the evd-0007 run, which reached the identity gate in 282 s, and the only
change is the exit tolerance, so the loop was still inside its first Fock cycle
when the cap arrived. The loop's own limit is above the cap, since
FOCK_MAX_ITERATIONS is 128 and evd-0005 measured one exchange rebuild at these
settings at 28.7 s; what the loop would have done with more time is not
claimed. A1, A1v, A2, B, and Bv were not run and claim no evidence.
```

## 2026-09-08 · evt-0023 · h2-hf handed off on the A0 wall cap · actor: claude

The evt-0022 authorization is spent. The fix landed as one fix(examples)
commit and the A0 rerun used the unchanged evd-0002 command, but the run was
killed at the 1800 s cap without completing an outer iteration. evd-0008
therefore answers neither the evt-0022 prediction nor the residue versus floor
question: no residual was produced. Per the assignment the failure was not
investigated.

- state: h2-hf = handoff: A0 at Fock exit tolerances 1e-9 / 1e-10 was killed at the 1800 s cap with no residual; can the Fock loop reach 1e-10 Ha within the cap at the A0 dimension, or does the residue versus floor test need a longer cap or an intermediate tolerance?
- note: h2-hf = evd-0008; prediction untested, no diagnostic authorized; main 08f7c21 fix and 421a447 docs; A1 through Bv not run

## 2026-09-08 · evt-0024 · v0.2-isdf-thc M-L implementation closed; cross-code acceptance deferred · actor: user

The plan header imported on 2026-09-08 still said "M-L open" because it was
copied from the scratch plan last modified 2026-08-27; the M-L deliverables
landed on main between 2026-08-29 and 2026-09-03: frozen spinor product
input 9ae3d3f, spinor THC Coulomb bridge 24a2d42, bounded Sm THC lane on
the SPEX snapshot b45d9b9 (8670401), MLDUMP HDF5 payloads 9880886 and
045bb26 plus the CoQuí Cholesky ERI writer, frozen-orbital ISDF exchange
3700ee4, core-aware four-sector THC bdfff88 with the exact-MPB sector gates
7b2c7a5, frozen core-valence actions d145dff, explicit Dirac product modes
760ce03. External evidence: evidence/2026-08-28-thc-smdy-experiment/RESULTS.md
(THC against LCUT=6 SPEX, tight rank 7.1 to 7.3 orbitals) and the ML0
weighted-QRCP rank probe (verdict PASS). Deferred, not claimed: the span
principal-angle metric of doc 08, the Dy bcc demo (no DFT input,
tests/dy_bcc_material_evidence.toml), and an independent cross-code number
for the magnetic plus SOC 4c first-variation case. Successor workstream:
hf-thc-scf (THC exchange inside the Fock loop), to be proposed.

- state: v0.2-isdf-thc = closed (M-L implementation closed 2026-09-08; cross-code acceptance deferred)
- note: v0.2-isdf-thc = deferred: span metric, Dy bcc demo, magnetic+SOC 4c cross-code; successor hf-thc-scf

## 2026-09-08 · evt-0025 · h2-hf pair-FFT perf and pair-level MPI authorized, assigned to the codex pane · actor: claude

The user chose speed over a fourth tolerance step. The evd-0008 cap kill
came from a Fock loop whose rebuild costs 28.7 s, of which 27.3 s is the
serial fft-fftw interstitial pair correlation: 234,840 transforms of 21³ per
rebuild on one core, two forward and one inverse per pair and spin. Work
authorized, in order: (1) perf(runtime), cache the per-orbital spectra and
sum spins before one inverse transform, rayon over left bands with one plan
per worker; (2) rerun A0 with the exact evd-0002 command under a 75 minute
cap so the loop reaches its own verdict, with a Progress-level per-iteration
residual print; (3) feat(runtime), pair-level MPI under an optional `mpi`
feature per ADR-0006. The Stop That Digit contracts are fixed in the brief;
the codex pane w1:p2 executes; records continue at evt-0026 and evd-0009;
timing logs go to evidence/2026-09-08-h2-hf-pair-fft-perf/.

- state: h2-hf = active: pair-FFT perf, then A0 to the loop's own limit, then pair-level MPI (codex pane)
- note: h2-hf = evd-0008 cap kill traced to the serial pair FFT; ADR-0006 fixes MPI at pair level

## 2026-09-08 · evt-0026 · h2-hf pair-FFT implementation started · actor: codex

Verified clean main at 421a44750468e8d34a375a6dea387f07fa82da4e and clean
harness at 96fb7fdadf0200076a07401f1bb5e3329603f27b, including evt-0025 and
ADR-0006. Task 1 uses the brief's fixed class-R bounds: fixture identities
1e-8 Ha, fixture energy preservation 1e-10 Ha, and maximum absolute A0
interstitial vertex difference 1e-10. Budget: two fixture runs before and
two after, two vertex dumps, two after timings; no failure diagnostics.
No push is authorized.

- state: h2-hf = active: capturing pair-FFT baseline and implementing spectrum caching
- note: h2-hf = evt-0025 fixed contracts; task 2 and MPI wait for task 1

## 2026-09-08 · evd-0009 · h2-hf pair-FFT preservation and timing · main 814003278024a560de4fef737749015215b36b74

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identity residuals (Ha); class: R; ref: fixture
bound: 1e-8; Delta: maximum 3.42933147157165052e-16
Q: fixture total and exchange energy preservation (Ha); class: R; ref: 421a447
bound: 1e-10; Delta: 0 for both energies with and without fft-fftw
Q: maximum absolute first-rebuild A0 interstitial vertex difference; class: R; ref: 421a447 fft-fftw
bound: 1e-10; Delta: 6.50521335639941991e-19 over 20,157,100 finite entries
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw -- --nocapture
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf -- --nocapture
command: /opt/homebrew/bin/python3 compare_vertices.py /tmp/h2-hf-perf-before.bin /tmp/h2-hf-perf-after.bin 1e-10
log: evidence/2026-09-08-h2-hf-pair-fft-perf/{fixture-before-fftw,fixture-before-direct,fixture-after-fftw,fixture-after-direct,fixture-compare,vertex-compare}.log
scope: fixed task-1 gates closed. Four fixture runs, two vertex dumps, two changed timing samples (one overlaps the changed dump); seven numerical executions total. No diagnostics.
```

The README in that evidence directory records the exact scratch build/run
commands, environment, and log mapping. First-rebuild class-P report-only
timings (`vv.interstitial` / `vv.mpb_rebuild` seconds): old evd-0005 reference
27.281043 / 28.657877; captured 421a447 one-thread baseline 34.261638 /
37.398714; changed one-thread 21.380939 / 24.576575; changed ten-thread
9.604797 / 11.903934. Transform count is 234,840 before versus 41,276 after.
The right-spectrum cache uses 305,242,560 bytes at A0 and disjoint right-band
chunks above 4,000,000,000 bytes. MPI remains unimplemented and unrun.

## 2026-09-08 · evt-0027 · h2-hf pair-FFT gates closed, A0 own-limit run started · actor: codex

Task 1 closed at evd-0009. Main adds Progress residual output in `7efe82c`
and the default-quiet `--verbosity` option in `ca2e5ed`. A0 retains the exact
evd-0002 numerical settings, adds `--verbosity 1`, and is supervised by
`/opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 4500s`. Class A:
three identities against zero within 1e-8 Ha; validity requires convergence,
finite energies, and electron count 2 within 1e-8. One run, no diagnostics.
The existing cap-1800 log is retained as `hf-a0-fock1e-10-cap1800.log`.

- state: h2-hf = active: pair-FFT passed; A0 rerun to the existing 128-iteration limit
- note: h2-hf = evd-0009 closed; A0 one run under 4500 s, no diagnostics; MPI conditional on outcome

## 2026-09-08 · evt-0028 · h2-hf A0 passed, A1 base row started · actor: codex

A0 outcome (a): converged in 8 outer iterations, 7 Fock iterations each,
56 rebuilds, driver wall 1934.680438 s (supervisor wall 1935.39 s), exit 0.
Maximum three-identity residual across all outer iterations is
1.7276811092870048e-9 Ha; final exchange/eigenvalue/total residuals are
0 / 7.2523410887814777e-10 / 7.2523409500035996e-10 Ha. All are below
1e-8 Ha, all reported energies are finite, and final electron count is
2.0000000000000058. A0 is closed; no A0 diagnostic or repeat is authorized.
The first-outer eigenvalue residual 1.7276809149979755e-9 fits evt-0022's
prediction; the final residual is below its predicted interval.

Proceed to the immutable A1 base row: orbital 5, field 12, product 6,
product lmax 4, overlap tolerance 1e-4, common box-8 settings. This is class P,
report-only hartree_exchange against zero with no study bound; every run
still requires converged finite output, electron count 2 within 1e-8, and
the three identities within 1e-8 Ha. One execution per authorized row,
supervised at 1800 s, no added diagnostics.

- state: h2-hf = active: A0 passed; A1 base row under 1800 s cap
- note: h2-hf = A0 outcome a; no further A0 checks; downstream study follows plan.v1

## 2026-09-08 · evd-0010 · h2-hf A0 pass and A1 base resource handoff · main ca2e5ed, recorded through 35c200cdcc8283c3ad6744267a7bbd49684045af

```text
DIGIT / PASS
Q: driver exchange/eigenvalue/total identity residuals (Ha); class: A; ref: 0
bound: 1e-8; Delta: maxima 0 / 1.7276809149979755e-9 / 1.7276811092870048e-9
checks: converged, finite energies; final electron_count=2.0000000000000058 within 1e-8 of 2; exit 0
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 4500s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1 2>&1 | tee examples/h2_dft/results/hf-a0.log
log: examples/h2_dft/results/hf-a0.log (main)
scope: A0 outcome (a), closed; one run, no diagnostics. E=-0.59291354371542793, HOMO=-0.12617886551775270, E_H=0.37293092552423746, E_x=-0.023151590595997563 Ha; final identities=0 / 7.2523410887814777e-10 / 7.2523409500035996e-10 Ha; hartree_exchange=0.16331387216612117 Ha. Eight outer iterations, seven Fock iterations each, 56 total rebuilds; driver wall=1934.680438 s, supervisor wall=1935.39 s.

DIGIT / HANDOFF
Q: A1 base hartree_exchange (Ha); class: P; ref: 0
bound: none (study); Delta: unavailable
checks: no completed outer iteration or converged result; required three identities within 1e-8 Ha and final electron count 2 within 1e-8 not established
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a1-row1 --box 8 --orbital-g 5 --field-g 12 --product-g 6 --product-lmax 4 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1 2>&1 | tee examples/h2_dft/results/hf-a1-row1.log
log: examples/h2_dft/results/hf-a1-row1.log (main)
scope: one run, supervisor exit 124 at 1800.83 s; two completed Fock iterations. Last density=1.0988849307297540e-4 and feedback=1.3734823798679154e-4 Ha. No diagnostic; no convergence-floor claim.
unresolved: the A1 base row cannot finish within its authorized 1800 s cap.
```

The first-outer A0 eigenvalue residual fits evt-0022's [1e-9, 4e-9]
prediction and is 95.37 times below 1.6477445782814293e-7. The final residual
is below that predicted interval. This is not an external-energy or
product-basis-completeness pass. Main preserves the old A0 log under
`hf-a0-fock1e-10-cap1800.log`. All exact scratch commands and timing logs
remain in `evidence/2026-09-08-h2-hf-pair-fft-perf/`.

## 2026-09-08 · evt-0029 · h2-hf handed off at the A1 base cap · actor: codex

A0 and Task 1 remain closed. Stop at the A1 resource-budget handoff;
A1 rows 2–10, A1v, A2, B, Bv, and Task 3 pair-level MPI were not run.
No MPI implementation or rank-count evidence is claimed. The brief used
nine numerical executions: four fixtures, two vertex dumps, one separate
timing, A0, and A1 base. Two changed timing samples include the changed dump.
No numerical diagnostics, repeated passes, or pushes were performed.

- state: h2-hf = handoff: A0 passed; A1 base exceeds the authorized 1800 s cap
- note: h2-hf = evd-0009 and evd-0010; main 35c200c; downstream rows and MPI unrun

## 2026-09-08 · evt-0030 · h2-hf A1 cap traced to the uncached Gamma exchange rebuild; profile and conditional cache assigned, MPI held · actor: claude

evd-0010 closed A0 (identities 0 / 7.3e-10 / 7.3e-10 Ha, 8 outer × 7 Fock
iterations, 1935 s) and stopped A1 row 1 at the 1800 s cap after two Fock
iterations, about 900 s each at orbital 5, product G 6, product l 4. After
the pair-FFT perf the A0 rebuild is 11.9 s of a 34.5 s Fock iteration, so
the pair transforms are no longer the largest term. Reading of the code:
`rebuild_exchange` in the Gamma valence path calls `build_spinor_mpb` and
`assemble_coulomb` on every Fock iteration, while the relaxed-core, scalar,
and second-variation paths keep a `CoreExchangeCache` /
`ScalarExchangeCache` / `SecondVariationExchangeCache` of compiled bases and
Coulomb operators across the Fock iterations of one outer step.
`compile_spinor_mpb_basis` and `build_spinor_mpb_from_basis` already split
the spinor build. Assigned to the codex pane: phase timers for the Gamma
Fock iteration, a timed A0 and A1 row 1 (class P), and, only if basis
compile plus Coulomb assembly is at least 30 percent of an A1 Fock
iteration, a `GammaExchangeCache` on the existing pattern with class R
checks, then A1 row 1 again under the plan cap. The pair-level MPI task of
evt-0025 is held until the profile is read, because it addresses only the
vertex build. Records continue at evt-0031 and evd-0011.

- state: h2-hf = active: Gamma Fock phase profile at A0 and A1 row 1, conditional exchange cache, then A1 (codex pane); MPI held
- note: h2-hf = A0 closed by evd-0010; A1 row 1 900 s per Fock iteration; Gamma path rebuilds basis and Coulomb every iteration

## 2026-09-08 · evt-0031 · h2-hf Gamma profiling started · actor: codex

Verified clean main `35c200cdcc8283c3ad6744267a7bbd49684045af` and clean
harness `17c615f72330343bd6b2f5fc7c7096415068ef78`, including evt-0030.
Task A changes only Gamma phase timers. Task B is class P, report-only:
two example runs at A0 (240 s cap) and A1 base (2400 s cap), with verbosity 2.
Task C is authorized only if A1 basis compilation plus Coulomb assembly
accounts for at least 30 percent of a completed Fock iteration. If enabled,
its fixed class-R bounds are fixture identities 1e-8 Ha, fixture energy
preservation 1e-10 Ha, and A0 E/HOMO/E_H/E_x preservation 1e-10 Ha against
evd-0010, with identities still within 1e-8. Budget: two fixtures before,
two after, one A0 at 2400 s; no failure diagnostics. MPI remains held.

- state: h2-hf = active: adding Gamma timers for the two bounded profiles
- note: h2-hf = evt-0030 conditional cache contract; no push; MPI held

## 2026-09-08 · evd-0011 · h2-hf Gamma phase profiles · main 79623b8b4765b76ce6341be30716f9052a4b339d

```text
STUDY / REPORT
Q: completed Fock phase seconds and shares; class: P; ref: none
bound: none; budget: two runs, A0 cap 240 s and A1 base cap 2400 s
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 240s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/gamma-profile-a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
log: evidence/2026-09-08-h2-hf-gamma-profile/a0.stdout.log and a0.stderr.log
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 2400s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/gamma-profile-a1 --box 8 --orbital-g 5 --field-g 12 --product-g 6 --product-lmax 4 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
log: evidence/2026-09-08-h2-hf-gamma-profile/a1.stdout.log and a1.stderr.log
scope: A0 iterations 1 and 2 and A1 iteration 1 tabulated in the evidence README; neither profile is a plan row or SCF acceptance result. Both exited 124 at their caps (240.12 and 2400.31 s). Build passed; one static review of the delegated timer-only changes; no numerical tests beyond the two requested profile runs.
```

A0 iteration totals: 17.479391 and 15.698071 s. MPB: 8.108799 / 7.799805 s;
contraction: 4.875244 / 4.592004 s. A1 iteration total: 482.082668 s;
contraction: 290.551110 s (60.270%); MPB: 151.026190 s (31.328%);
spinor solve: 10.895720 s (2.260%); Coulomb assembly: 8.563591 s (1.776%).
The A1 vertex rebuild is 143.437000 s, so compile plus Coulomb is
151.026190 − 143.437000 + 8.563591 = 16.152781 s, **3.351%**, below 30%.
Task C is skipped. There are no Task C fixture checks or A0 rerun results.

## 2026-09-08 · evt-0032 · h2-hf cache condition failed; advance to the prescribed A1 retry · actor: codex

The fixed 30% cache threshold was not met (evd-0011: 3.351%). No cache,
contraction, pair-FFT, or MPI implementation is made. Task D reruns A1 base
once with its unchanged numerical settings and 1800 s cap, preserving the
prior log as `hf-a1-row1-cap1800.log`. A repeated base-row cap stops the task;
the budget does not authorize a diagnostic or extension.

- state: h2-hf = active: profile complete; cache skipped; A1 base retry under 1800 s cap
- note: h2-hf = evd-0011 compile plus Coulomb 3.351% below 30%; MPI held

## 2026-09-08 · evd-0012 · h2-hf A1 base profiled retry handoff · main 79623b8b4765b76ce6341be30716f9052a4b339d, recorded through 10f6b3925ed32fb4c84564c50dae3a84d47b50d1

```text
DIGIT / HANDOFF
Q: A1 base hartree_exchange (Ha); class: P; ref: 0
bound: none (study); Delta: unavailable
checks: supervisor exit 124 at 1800.76 s; three completed Fock iterations and no completed outer iteration; required finite converged energies, three identities within 1e-8 Ha, and final electron count 2 within 1e-8 not established
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a1-row1 --box 8 --orbital-g 5 --field-g 12 --product-g 6 --product-lmax 4 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1 2>&1 | tee examples/h2_dft/results/hf-a1-row1.log
log: examples/h2_dft/results/hf-a1-row1.log (main); prior evd-0010 log preserved as hf-a1-row1-cap1800.log
scope: one Task D run, no diagnostics. Last density residual 6.3664758060341759e-5; feedback residual 7.9480430635287458e-5 Ha. No convergence-floor claim.
unresolved: A1 base still cannot finish within its authorized 1800 s cap.
```

The controlling profile (evd-0011) measured basis compilation 7.589190 s
plus Coulomb assembly 8.563591 s = 16.152781 s of 482.082668 s, or 3.351%,
below the fixed 30% cache threshold. Contraction was 290.551110 s (60.270%).
Task C was skipped; there are no new fixture or A0 rerun results, and no
after-cache A0 wall time. The earlier A0 pass remains closed.

## 2026-09-08 · evt-0033 · h2-hf profile handed off after repeated A1 base cap · actor: codex

Task A timer-only change is main `79623b8`; main `10f6b39` records the profile
and retry and preserves the prior cap log. Task B completed its two capped
class-P profiles. Task C was skipped by its fixed condition. Task D stopped
on the repeated base-row cap, as explicitly required. A1 rows 2–10, A1v,
A2, B, and Bv were not run. MPI remains held; no MPI work was started.
Three numerical executions total, no diagnostics or repeated acceptance
checks, and no pushes.

- state: h2-hf = handoff: A1 base still exceeds 1800 s; Gamma cache condition not met
- note: h2-hf = evd-0011/0012; compile plus Coulomb 3.351%, contraction 60.270%; main 10f6b39; MPI held

## 2026-09-08 · evt-0034 · h2-hf A1 time read from the Gamma profile: exchange contraction, then vertex projection; BLAS-3 perf assigned, MPI still held · actor: claude

evd-0011 answers evt-0030 in the negative for the cache (basis compile plus
Coulomb assembly is 3.4 percent of an A1 Fock iteration) and names the
terms: `gamma.rebuild.contraction` 290.6 s of 482.1 s (60 percent) and
`gamma.rebuild.mpb` 151.0 s (31 percent, vertices 143.4 s) at A1 row 1;
at A0 the same two are 4.9 s and 8.1 s of 17.5 s. The A1 profile ran at
3.1 cores on average (user 7362 s over 2400 s wall). Reading of the code:
`CoulombVertexContractor::weighted_occupied_quadratic_sum`
(crates/mt-coulomb/src/operator.rs) gathers every (occupied, target)
vertex into one [n_aux, n_occ·n_target] tensor by a strided scatter (about
5 GB at A1), runs `einsum("ab,bj->aj")` through TBLIS, copies the result
and a conjugated weighted copy of the columns back to host, and finishes
with `einsum("aoi,aoj->ij")`; nothing is chunked, and the plain matrix
products do not go through the threaded faer matmul rstsr provides. The
interstitial projection at A1 has the same shape (`vv.interstitial.gemm`,
[pairs, n_raw] × [n_raw, n_pw] per chunk of 64). Assigned to the codex
pane: perf on both, per occupied band, threaded matmul, no multi-GB
intermediates, with class R checks against the first-rebuild exchange
feedback and evd-0010's A0 energies. Feasibility, stated for the user's
decision: at the exit tolerances A0's 1e-8 identity gate forced (evt-0022),
a run costs 56 rebuilds; even at a fifth of today's A1 iteration the A1
study is about 1.5 hours per row and A2 and B grow with product G and box,
so the ladder needs either a per-row identity bound below 1e-8 for study
rows (plan v2) or more machines running rows in parallel. MPI stays held.

- state: h2-hf = active: BLAS-3 perf on the exchange contraction and vertex projection (codex pane); ladder feasibility decision pending
- note: h2-hf = evd-0011 profile: contraction 60 percent, vertices 30 percent of an A1 Fock iteration at 3 cores

## 2026-09-08 · evt-0035 · h2-hf contraction and projection performance work started · actor: codex

Verified clean main `10f6b3925ed32fb4c84564c50dae3a84d47b50d1` and clean
harness `7864b80eacdc04a9157859d9534badf524de5c32`, including evt-0034.
The fixed class-R contracts are fixture identities within 1e-8 Ha; fixture
total/exchange energies within 1e-10 Ha of 10f6b39; maximum absolute
first-rebuild band-space feedback difference within 1e-10 of 10f6b39; and
A0 E/HOMO/E_H/E_x within 1e-10 Ha of evd-0010, with identities within 1e-8.
Budget: two baseline fixtures, two after Task 1, two after Task 2; two feedback
dumps; one A0 at 2400 s; one report-only A1 timing at 1200 s. A failure
hands off without diagnostics. MPI remains held; no A1 ladder or push.

- state: h2-hf = active: BLAS-3 contraction implementation and baseline capture
- note: h2-hf = evt-0034 fixed preservation bounds and finite run budget; MPI and ladder held

## 2026-09-08 · evt-0036 · h2-hf Task 1 fixture gates passed, projection stage started · actor: codex

The Task 1-only scratch snapshot passed the two prescribed fixture runs,
with and without fft-fftw. Class R: maximum identity residual
4.83771009363032078e-16 Ha against 1e-8; total/exchange energy differences
from 10f6b39 are 0 / 4.20128341838132968e-19 Ha against 1e-10. These
stage-specific passes are closed. The first-rebuild baseline feedback dump
contains one 1030-by-1030 k block (1,060,900 complex entries).
Proceed to Task 2: the existing FFTW-only projection uses the same borrowed
RSTSR/faer matmul route with 256 right bands per projection chunk; the
spectrum cache and Rayon structure remain unchanged.

- state: h2-hf = active: Task 1 fixtures closed; checking Task 2 projection
- note: h2-hf = fixed six-fixture budget; no extra diagnostics; MPI and ladder held

## 2026-09-08 · evt-0037 · h2-hf staged fixtures and feedback preservation closed · actor: codex

Task 2 passed its two prescribed fixture runs; its total/exchange differences
and maximum identity residual equal the accepted Task 1 values in evt-0036.
The after-both first-rebuild feedback comparison passed over all 1,060,900
finite entries: maximum absolute difference 1.21430643318376497e-16 against
the fixed 1e-10 bound, reference 10f6b39. Six fixture executions and both
feedback dumps are complete; none will be repeated.
Run the single A0 preservation check under 2400 s, comparing E/HOMO/E_H/E_x
to evd-0010 within 1e-10 Ha and retaining the plan's 1e-8 identities, then
the one report-only A1 timing under 1200 s. No A1 ladder, MPI, or diagnostics.

- state: h2-hf = active: fixtures and feedback passed; final A0 and A1 timing remain
- note: h2-hf = eight numerical executions used; two authorized runs remain

## 2026-09-08 · evt-0038 · h2-hf A0 preservation passed; final A1 timing started · actor: codex

The single A0 run exited 0, converged in eight outer iterations and 56 Fock
iterations, and took 1166.331817 driver seconds (1166.76 supervisor seconds).
Class-R absolute differences from evd-0010 for E/HOMO/E_H/E_x are
1.22124532708767219e-15 / 1.76803016671556179e-14 /
2.52575738102223113e-14 / 3.95516952522712018e-15 Ha, all below 1e-10.
Maximum driver identity residual is 1.72767455897115951e-9 Ha, below 1e-8;
final electron-count error is 5.32907051820075139e-15. This pass is closed.
Run only the remaining class-P first-iteration A1 timing under 1200 s,
including whole-run user/real utilization. It is not an A1 ladder row.

- state: h2-hf = active: all contraction preservation gates passed; A1 timing remains
- note: h2-hf = nine numerical executions used; final report-only timing running; no further checks

## 2026-09-08 · evd-0013 · h2-hf Task 1 contraction fixture preservation · main 16ff43682537c752902ecbb1440f43ae612b8d55

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identities (Ha); class: R; ref: fixture
bound: 1e-8; Delta: maximum 4.83771009363032078e-16
Q: fixture total/exchange energy preservation (Ha); class: R; ref: 10f6b39
bound: 1e-10; Delta: 0 / 4.20128341838132968e-19 in both feature variants
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw -- --nocapture
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf -- --nocapture
log: evidence/2026-09-08-h2-hf-contraction-perf/fixture-before-{fftw,direct}.log and fixture-task1-{fftw,direct,compare}.log
scope: two baseline and two Task 1-only scratch fixture executions; temporary prints only, no assertion changes. Source snapshot and environment are documented in the evidence README. Pass closed; no repeat or diagnostic.
```

## 2026-09-08 · evd-0014 · h2-hf Task 2 fixtures and full feedback preservation · main 700fa1f7c1ba467edff41363f8b5f51d2ee9589d

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identities (Ha); class: R; ref: fixture
bound: 1e-8; Delta: maximum 4.83771009363032078e-16
Q: fixture total/exchange energies (Ha); class: R; ref: 10f6b39
bound: 1e-10; Delta: 0 / 4.20128341838132968e-19 in both feature variants
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw -- --nocapture
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf -- --nocapture
log: evidence/2026-09-08-h2-hf-contraction-perf/fixture-task2-{fftw,direct,compare}.log
scope: two after-both fixture runs; stage-specific acceptance closed.

DIGIT / PASS
Q: every entry of first-rebuild band-space exchange feedback; class: R; ref: 10f6b39
bound: 1e-10 absolute; Delta: maximum 1.21430643318376497e-16
command: /opt/homebrew/bin/python3 compare_feedback.py feedback-before.bin feedback-after.bin
log: evidence/2026-09-08-h2-hf-contraction-perf/feedback-{before,after,compare}.log and feedback-{before,after}.bin
scope: one ordered 1030-by-1030 k block, 1,060,900 finite complex entries; two scratch first-feedback probes, each under 2400 s, both exit 0. Exact build/run commands are in the evidence README. Pass closed, no diagnostics.
```

## 2026-09-08 · evd-0015 · h2-hf A0 full-run preservation · main 700fa1f7c1ba467edff41363f8b5f51d2ee9589d, recorded through 5f40aac4c88cb36805fcba1d7494a6bec22a3514

```text
DIGIT / PASS
Q: A0 E/HOMO/E_H/E_x (Ha); class: R; ref: evd-0010
bound: 1e-10; Delta: 1.22124532708767219e-15 / 1.76803016671556179e-14 / 2.52575738102223113e-14 / 3.95516952522712018e-15
checks: converged, finite energies; maximum driver identity residual 1.72767455897115951e-9 Ha <= 1e-8; final electron-count error 5.32907051820075139e-15
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 2400s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 2>&1 | tee examples/h2_dft/results/hf-a0-contract.log
command: /opt/homebrew/bin/python3 ../libmuffintin-harness/evidence/2026-09-08-h2-hf-contraction-perf/compare_a0.py examples/h2_dft/results/hf-a0-contract.log
log: examples/h2_dft/results/hf-a0-contract.log (main); evidence/2026-09-08-h2-hf-contraction-perf/a0-compare.log
scope: one run, exit 0, eight outer iterations and 56 Fock iterations. Driver wall 1166.331817 s, supervisor 1166.76 s; reference driver wall 1934.680438 s. Preservation pass closed, no diagnostic; no new external-energy or product-basis acceptance claim.
```

## 2026-09-08 · evd-0016 · h2-hf A1 first-iteration timing and utilization · main 700fa1f7c1ba467edff41363f8b5f51d2ee9589d

```text
STUDY / REPORT
Q: first-iteration contraction/MPB/Fock seconds and whole-run user/real; class: P; ref: evd-0011
bound: none; before: 290.551110 / 151.026190 / 482.082668 s, about 3.1 cores; after: 179.435197 / 96.477896 / 313.415279 s, 3.213291 cores
command: RAYON_NUM_THREADS=10 DYLD_LIBRARY_PATH="$(brew --prefix fftw)/lib" /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1200s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/contract-a1-timing --box 8 --orbital-g 5 --field-g 12 --product-g 6 --product-lmax 4 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
log: evidence/2026-09-08-h2-hf-contraction-perf/a1-timing.stdout.log, a1-timing.stderr.log, a1-summary.log
scope: one report-only run, cap exit 124; user 3857.62 s / real 1200.52 s, system 195.48 s. RSTSR/faer has a ten-thread pool; observed whole-run utilization does not establish sustained ten-core execution. No extra profiling was authorized or run. This is not a ladder row.
```

## 2026-09-08 · evt-0039 · h2-hf BLAS-3 performance task completed; ladder policy still held · actor: codex

Both scoped performance changes and their requested evidence are complete:
`16ff436` per-occupied-band faer GEMMs with 1 GB target tiles; `700fa1f`
256-right-band projection matmul with resident theta; `5f40aac` examples
records. All class-R gates passed; the report-only timing is recorded as
measured, including limited average core utilization. Ten numerical executions
used the exact budget, with no diagnostics or repeated acceptance checks.
MPI and the A1 ladder remain held. No push was performed.

- state: h2-hf = handoff: BLAS-3 perf gates closed; A1 tolerance-policy decision pending
- note: h2-hf = evd-0013 through evd-0016; A1 iteration 313.415279 s at 3.213 average cores; main 5f40aac; MPI held

## 2026-09-08 · evt-0040 · h2-hf pair-level MPI released (user decision), assigned to the codex pane · actor: user

The user chose to build the MPI layer now to cut wall time, with Snellius
job submission as the target, before deciding the A1 tolerance policy.
ADR-0006's first step is refined on the evd-0011 profile: occupied left
bands are distributed across ranks, each rank builds and contracts only its
own pair vertices, and one Allreduce of the band-space feedback per k
replaces any vertex allgather; binding rule unchanged (rsmpi `mpi` 0.8,
binary initializes at Funneled, library only checks `is_initialized`).
The codex pane executes with class R rank-independence checks and a class
P timing at ranks 1, 2, 4 on the Mac; Snellius runs are documented, not
executed, in this task. The A1 ladder stays held pending the tolerance
policy. Records continue at evt-0041 and evd-0017.

- state: h2-hf = active: pair-level MPI feature (codex pane); A1 ladder held pending the tolerance policy
- note: h2-hf = MPI released by the user for Snellius wall time; ADR-0006 first step refined to local contraction plus Allreduce

## 2026-09-08 · evt-0041 · h2-hf bounded pair-level MPI implementation started · actor: codex

Verified clean main `5f40aac4c88cb36805fcba1d7494a6bec22a3514` and clean
harness `476237f1f96f5937ca4b453f73b67208c5e117f6`, including evt-0040 and
the refined ADR-0006. The optional `mpi` feature uses safe rsmpi 0.8 over
mpi-sys 0.2; the binary owns `MPI_Init_thread` at Funneled and the library
never initializes or finalizes MPI. Distribution is round-robin over occupied
left bands; vertices and contractions stay local and one band-feedback
Allreduce per k restores identical SPMD state.

Fixed class-R contracts: fixture identities within 1e-8 for no feature,
one-process mpi feature, and `mpirun -n 2`; maximum first-rebuild feedback
difference for ranks 2 and 4 versus rank 1 within 1e-12; A0 rank-2
E/HOMO/E_H/E_x within 1e-10 Ha of evd-0010, identities within 1e-8, and
identical rank-final state. Class-P timing list: A1 first Fock iteration at
(1,10), (2,5), and (4,2), 900 s cap each. Budget: three fixtures, three
feedback dumps, one A0, three A1 timings; no diagnostics. The A1 ladder is
held and no push is authorized.

- state: h2-hf = active: implementing occupied-band MPI and fixed rank-count gates
- note: h2-hf = evt-0040; ten-run budget; A1 ladder held; no push

## 2026-09-08 · evt-0042 · h2-hf three fixture ranks passed; feedback dumps started · actor: codex

The complete three-run fixture set passed: ordinary default build, one-process
`fft-fftw,mpi`, and the MPI-enabled test binary under `mpirun -n 2` with
five Rayon threads per rank. The fixture initializes MPI at Funneled under
the feature and retains its Universe; the two-rank command launches the
already built test binary, not Cargo. Every rank ran the one exact fixture
and passed its unchanged 1e-8 identity assertions. This class-R set is closed.

Proceed to the one-build feedback dumps at ranks 1, 2, and 4. Only rank zero
writes the first-rebuild post-Allreduce block; all ranks stop together after
a scratch-only barrier. Compare ranks 2 and 4 with rank 1 over every finite
entry at the fixed 1e-12 absolute bound. No diagnostics or repeat on failure.

- state: h2-hf = active: fixture MPI gate passed; first-feedback rank dumps running
- note: h2-hf = three of ten executions complete; A1 ladder held; no push

## 2026-09-08 · evd-0017 · h2-hf MPI fixture identities · main 33a761d032540972126e6e7bdb6fb8b4f364b9ab, recorded through a0218d3577798187dc34c174162df77d57226db8

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identity residuals; class: R; ref: fixture
bound: 1e-8; Delta: every unchanged assertion passed
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf -- --nocapture
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw,mpi -- --nocapture
command: RAYON_NUM_THREADS=5 /opt/homebrew/bin/mpirun -n 2 target/release/deps/gamma_valence_hf-5a476f84e231c5b9 --exact gamma_hydrogen_rebuilds_full_vv_feedback_and_rejects_stale_orbitals --nocapture --test-threads=1
log: evidence/2026-09-08-h2-hf-mpi/fixture-default.log, fixture-mpi-n1.log, fixture-mpi-n2.log
scope: three runs; the feature-gated fixture initializes MPI at Funneled, registers world, and retains Universe. The two-rank command launches the built test binary, not two Cargo processes. Identity gate closed; no additional fixture check.
```

## 2026-09-08 · evd-0018 · h2-hf first-feedback probe execution handoff · main 33a761d032540972126e6e7bdb6fb8b4f364b9ab

```text
DIGIT / HANDOFF
Q: every first-rebuild band-space feedback entry at n=2 and n=4 versus n=1; class: R; ref: n=1
bound: 1e-12 absolute; Delta: unavailable
command: RAYON_NUM_THREADS=10 H2_MPI_FEEDBACK_DUMP=/Users/zerozaki07/tmp/libmuffintin-harness/evidence/2026-09-08-h2-hf-mpi/feedback-n1.bin /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 900s /opt/homebrew/bin/mpirun -n 1 /tmp/h2-hf-mpi-probe-target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/mpi-feedback-n1 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
log: evidence/2026-09-08-h2-hf-mpi/feedback-n1.log and feedback-n1.bin
checks: rank zero flushed one 1030-by-1030 block with 1,060,900 complex entries after the first Allreduce; scratch process then bypassed Universe drop and MPI_Finalize through process::exit, so Open MPI returned exit 1. n=2 and n=4 were not run.
runs: one feedback probe; no diagnostic or replacement run authorized
unresolved: obtain clean MPI finalization for a first-rebuild-only probe without exceeding the fixed run budget.
```

## 2026-09-08 · evt-0043 · h2-hf MPI numerical acceptance handed off at the scratch probe · actor: codex

Implementation is on main: `f189669` optional binding, `33a761d` occupied-band
distribution and Allreduce, `88b212d` Snellius documentation, and `a0218d3`
the fixture/pass and probe/handoff record. The production example retains its
Universe and finalizes normally; the defect is confined to the untracked
first-rebuild hook. Stop That Digit forbids accepting an execution failure,
and the task permits no failure diagnostic. Therefore n=2/n=4 feedback,
n=2 A0, and n=1/n=2/n=4 A1 timing are unrun. The A1 ladder remains held.
Four numerical executions total; no push.

- state: h2-hf = handoff: MPI implementation built and fixtures pass; scratch first-feedback probe did not finalize
- note: h2-hf = evd-0017/0018; main a0218d3; rank-independence, A0, and timings unrun; A1 ladder held

## 2026-09-08 · evt-0044 · h2-hf MPI handoff answered: probe defect is the scratch exit, remaining rank checks re-authorized · actor: claude

Reviewed main `f189669`, `33a761d`, `88b212d`, `a0218d3` (no attribution
trailers; default-off `mpi` feature; binary-only Funneled initialization;
world-only setter via `SimpleCommunicator::world()` instead of `FromRaw`,
accepted as the first step since rsmpi's owning constructor would free
`MPI_COMM_WORLD`; round-robin occupied bands, local vertices, one Allreduce
per k; rank-zero output with an exact final-state agreement check). Both
branches are pushed at these tips. Ruling on evd-0018: the exit-1 came from
the untracked scratch hook calling `process::exit(0)` after its dump, which
skips the retained `Universe` drop and therefore `MPI_Finalize`; the
committed example finalizes normally. `feedback-n1.bin` was flushed after
the completed Allreduce and stands as the rank-1 reference; no rerun of
n=1. The hook is to return an error after the dump and the scratch main is
to map that error to a normal return, so every rank drops its `Universe`.
The unchanged contracts of evt-0041 are re-authorized with a budget of six
runs: n=2 and n=4 feedback dumps against `feedback-n1.bin` (1e-12, exit
code 0 required), A0 under `mpirun -n 2` against evd-0010 (1e-10, identities
1e-8, identical rank-final state), and the class P A1 first-iteration
timings at (1,10), (2,5), (4,2). No diagnostics; a failure hands off with
the value. Separately noted for the user's decision: the A0 trajectory in
evd-0010 shows every outer iteration restarting the Fock loop from the
exchange-free bands with `previous_global_feedback = None`, so outer
iterations 2..8 each spend seven rebuilds re-converging an already known
fixed point; loosening the exit tolerance from 1e-9 to 1e-7 would save one
inner iteration in seven. That reading supersedes the feasibility sentence
of evt-0034; the candidate lever is a warm start across outer iterations,
not a plan v2 on tolerances.

- state: h2-hf = active: MPI rank-independence, A0 n=2, and A1 timings re-authorized (codex pane); A1 ladder held
- note: h2-hf = evd-0018 answered: scratch-hook exit only; six runs re-authorized; warm-start reading supersedes evt-0034 feasibility

## 2026-09-08 · evd-0019 · h2-hf rank-two first-feedback mismatch · main a0218d3577798187dc34c174162df77d57226db8, recorded through c46223c

```text
DIGIT / HANDOFF
Q: every first-rebuild band-space feedback entry at n=2 versus n=1; class: R; ref: evidence/2026-09-08-h2-hf-mpi/feedback-n1.bin accepted by evt-0044
bound: 1e-12 absolute; Delta: maximum 2.91207674214817233e-2 at (k=0,row=0,column=3)
command: RAYON_NUM_THREADS=5 H2_MPI_FEEDBACK_DUMP=/Users/zerozaki07/tmp/libmuffintin-harness/evidence/2026-09-08-h2-hf-mpi/feedback-n2.bin /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 900s /opt/homebrew/bin/mpirun -n 2 /tmp/h2-hf-mpi-probe-target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/mpi-feedback-n2 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
command: /opt/homebrew/bin/python3 compare_feedback.py feedback-n1.bin feedback-n2.bin | tee compare-feedback-n2.log
log: evidence/2026-09-08-h2-hf-mpi/feedback-n2.log, feedback-n2.bin, and compare-feedback-n2.log
checks: the scratch-only hook returned through main on both ranks, both retained Universes finalized, mpirun exited 0, and all 1,060,900 entries were finite and compared
runs: one of six re-authorized numerical runs; no diagnostic
unresolved: rank-two feedback is not rank-independent within the fixed bound. Per the stop rule, n=4 feedback, n=2 A0, and n=1/n=2/n=4 A1 timings are unrun; the A1 ladder remains held.
```

## 2026-09-08 · evt-0045 · h2-hf MPI continuation handed off on rank-two feedback · actor: codex

Evt-0044 authorized the scratch-only finalization fix and six remaining runs.
The hook now returns an error after dumping on every rank, and the scratch
example maps that probe error to a normal return so its retained Universe is
dropped. The first authorized run, n=2 with five Rayon threads per rank,
finalized normally and exited 0. Its first-rebuild feedback differs from the
accepted rank-one reference by `2.91207674214817233e-02` at
`(k=0,row=0,column=3)`, exceeding the fixed absolute `1e-12` bound. The
contract authorizes no diagnostics, so n=4 feedback, n=2 A0, and all three A1
timings were not run. The A1 ladder remains held. Main documentation is
`c46223c`; no push.

- state: h2-hf = handoff: rank-two first-rebuild feedback fails the fixed rank-independence bound; A1 ladder held
- note: h2-hf = evd-0019; one of six re-authorized runs used; n=4/A0/A1 unrun; no diagnostics; main c46223c

## 2026-09-08 · evt-0046 · h2-hf rank-two feedback mismatch is band gauge, not distribution; contract re-posed on the spectrum · actor: claude

Read of evd-0019 from the two dumps: the diagonal of the n=2 block agrees
with n=1 to 1.6e-15 and the sorted eigenvalues agree to 9.9e-16, while
off-diagonal entries such as (0,3) differ by 2.9e-2 with equal Frobenius
norm per degenerate block. That is a unitary rotation inside degenerate
band subspaces (Kramers pairs plus cubic-box degeneracies), whose gauge the
eigensolver does not reproduce across thread counts (ten threads at n=1,
five per rank at n=2). The distributed sum is therefore the same operator;
the evt-0041 quantity "every band-space entry" was ill-posed for degenerate
bands, and that was the coordinator's error in the brief. Re-posed
contract, fixed before any further run: Q = sorted eigenvalues of each
first-rebuild band-feedback block, ref n=1, bound 1e-12 absolute, class R,
checked by `evidence/2026-09-08-h2-hf-mpi/compare_feedback_spectrum.py`.
On the existing dumps n=2 passes (`compare-feedback-spectrum-n2.log`,
maximum 9.853e-16); no rerun. Remaining runs re-authorized under the
otherwise unchanged evt-0041 contracts: n=4 dump with the spectrum check,
A0 under `mpirun -n 2` against evd-0010, and the A1 first-iteration timings
at (1,10), (2,5), (4,2). Five runs, no diagnostics. Main `c46223c` and this
harness tip are pushed.

- state: h2-hf = active: MPI n=4 spectrum check, A0 n=2, and A1 timings re-authorized (codex pane); A1 ladder held
- note: h2-hf = evd-0019 read as band gauge; spectrum contract fixed; n=2 passes at 9.9e-16

## 2026-09-08 · evd-0020 · h2-hf rank-four feedback spectrum pass · main c46223c673c6a5e1d3595f2a7e7205cddf8b9260, recorded through b282484

```text
DIGIT / PASS
Q: sorted eigenvalues of each first-rebuild band-feedback block at n=4 versus n=1; class: R; ref: evidence/2026-09-08-h2-hf-mpi/feedback-n1.bin
bound: 1e-12 absolute; Delta: maximum 5.62050406216485499e-16
command: RAYON_NUM_THREADS=2 H2_MPI_FEEDBACK_DUMP=/Users/zerozaki07/tmp/libmuffintin-harness/evidence/2026-09-08-h2-hf-mpi/feedback-n4.bin /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 900s /opt/homebrew/bin/mpirun -n 4 /tmp/h2-hf-mpi-probe-target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/mpi-feedback-n4 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 2
command: /opt/homebrew/bin/python3 compare_feedback_spectrum.py feedback-n1.bin feedback-n4.bin | tee compare-feedback-spectrum-n4.log
log: evidence/2026-09-08-h2-hf-mpi/feedback-n4.log, feedback-n4.bin, and compare-feedback-spectrum-n4.log
checks: mpirun exit 0; one 1030-dimensional feedback block; spectrum comparison passed. The existing n=2 dump separately passes at maximum 9.85322934354826430e-16 under evt-0046 with no rerun.
runs: one; spectrum contract closed without diagnostics or repeats
```

## 2026-09-08 · evd-0021 · h2-hf MPI A0 cap handoff · main c46223c673c6a5e1d3595f2a7e7205cddf8b9260, recorded through b282484

```text
DIGIT / HANDOFF
Q: A0 E/HOMO/E_H/E_x (Ha) and three identity residuals (Ha); class: R; ref: evd-0010
bound: 1e-10 for E/HOMO/E_H/E_x and 1e-8 for identities; Delta: unavailable
command: RAYON_NUM_THREADS=5 /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s /opt/homebrew/bin/mpirun -n 2 target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0-mpi-n2 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1
log: examples/h2_dft/results/hf-a0-mpi-n2.log on main b282484
checks: the 1800 s supervisor cap returned exit 124 before convergence, final energies, identities, driver wall_s, or the example's rank-agreement check. Forty exchange rebuilds completed; supervisor wall was 1800.12 s. compare_a0.py was not run.
runs: one; no diagnostic or repeat
unresolved: the rank-two MPI A0 acceptance quantities were not produced within the fixed cap. The three A1 timings are unrun under the stop rule; the A1 ladder remains held.
```

## 2026-09-08 · evt-0047 · h2-hf spectrum gates pass; MPI A0 handed off at the fixed cap · actor: codex

The re-posed spectrum contract passes for both remaining rank counts: the
existing rank-two dump differs from rank one by at most
`9.85322934354826430e-16`, and the new rank-four dump by at most
`5.62050406216485499e-16`, both below the absolute `1e-12` bound. The
rank-four launcher finalized normally and exited 0. The next authorized run,
A0 at two ranks and five Rayon threads per rank, completed 40 exchange
rebuilds but reached its 1800 s cap before producing final acceptance
quantities or executing the example's rank-agreement check. It returned exit
124 with supervisor wall 1800.12 s. Per the fixed stop rule, no comparison,
diagnostic, repeat, or A1 timing followed. Two of five authorized runs were
used; the A1 ladder remains held. Main documentation is `b282484`; no push.

- state: h2-hf = handoff: MPI feedback spectrum passes at n=2/n=4; A0 n=2 exceeds the fixed 1800 s cap; A1 ladder held
- note: h2-hf = evd-0020/0021; two of five runs used; A1 timings unrun; no diagnostics; main b282484

## 2026-09-08 · evt-0048 · h2-hf MPI rank checks read; A0 under two ranks deferred behind the warm start, which the user authorized · actor: user

Reviewed main `b282484` and harness `6aabfd1` (records only, no trailers);
both pushed. Reading of evd-0020/0021: the spectrum contract passes at n=2
(9.9e-16) and n=4 (5.6e-16), so the distributed first rebuild is the same
operator at every rank count. The A0 run under `mpirun -n 2` with five
threads per rank completed 40 rebuilds in 1800 s, 45 s per rebuild against
20.8 s at one process with ten threads (evd-0010, 1166 s / 56). On one
ten-core machine splitting cores across ranks halves the threads of every
redundant phase and shares the memory bandwidth, so a per-node loss was
expected; the feature's value is on nodes where ranks add cores, which is
what the A1 timing table is for. Its residual trajectory tracks evd-0010 to
about 1e-13 relative at every printed iteration, which is a reading, not a
stamp. The user authorized the warm start (evt-0044 reading) and assigned it
to the codex pane ahead of the remaining MPI runs: Gamma valence path only,
carry the final mixed global feedback across outer iterations and seed the
inner loop with one spinor solve, fixed point unchanged; class R fixture
identities 1e-8, A0 energies within 2e-8 Ha of evd-0010 (twice the outer
exit tolerance, the reason a changed inner path can end elsewhere inside
that floor), identities 2e-8; class P rebuild count with the pre-stated
prediction 12 to 24; two runs, no diagnostics. After it lands, the MPI A1
first-iteration timings at (1,10), (2,5), (4,2) and the A0 two-rank stamp
against the warm-start A0 log at 1e-10 with the cap raised to 3600 s.

- state: h2-hf = active: Fock-loop warm start (codex pane); MPI A1 timings and two-rank A0 stamp queued behind it; A1 ladder held
- note: h2-hf = MPI spectrum passes at n=2 and n=4; two-rank A0 45 s per rebuild on one machine; warm start authorized by the user

## 2026-09-08 · evd-0022 · h2-hf Gamma valence warm-start fixture pass and A0 cap handoff · main a5d52b3, recorded through 199eb49

The pre-run prediction was 12–24 exchange rebuilds and 7–9 outer iterations.
A result at or above 40 rebuilds was fixed as a handoff before execution.

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identity residuals; class: R; ref: crates/mt-runtime/tests/gamma_valence_hf.rs
bound: 1e-8; Delta: every unchanged assertion passed
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw
log: evidence/2026-09-08-h2-hf-warm-start/fixture-fftw.log
checks: one release fft-fftw fixture passed
runs: one; fixture contract closed

DIGIT / HANDOFF
Q: A0 E/HOMO/E_H/E_x and three driver identities (Ha); class: R; ref: evd-0010
bound: 2e-8 absolute for energies and identities; Delta: unavailable
command: RAYON_NUM_THREADS=10 /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 1800s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0-warm --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1
log: evidence/2026-09-08-h2-hf-warm-start/a0.stdout.log and examples/h2_dft/results/hf-a0-warm.log on main
checks: ten-thread supervisor exit 124 at 1800.24 s before convergence, final electron count, or final energy and identity output
runs: one; no diagnostic or repeat
unresolved: A0 did not produce the class-R quantities within the fixed cap

DIGIT / HANDOFF
Q: A0 exchange_rebuilds, outer_iterations, wall_s; class: P; ref: 56, 8, 1166.331817 s
bound: report-only, with 12–24 rebuild prediction and mandatory handoff at 40 or more; Delta: 43 completed rebuilds, 7 completed outer iterations with outer 8 in progress, final driver wall_s unavailable
checks: supervisor wall 1800.24 s; rebuild threshold exceeded
runs: same A0 run; no diagnostic or repeat
unresolved: the warm start did not reduce rebuilds below the predeclared handoff threshold
```

## 2026-09-08 · evt-0049 · h2-hf warm start landed; A0 handed off at 43 rebuilds and the fixed cap · actor: codex

Main `a5d52b3` carries the final mixed Gamma valence global-basis feedback
between outer iterations and applies it once to the fresh H0/S bands before
the ordinary rebuild and CDIIS path. The first outer iteration, fixed-point
criteria, tolerances, gates, mixer, and other HF paths are unchanged. The
authorized fft-fftw fixture passed. The ten-thread A0 run then completed 43
rebuilds through outer iteration 8, above the predeclared 40-rebuild handoff
threshold, and reached the 1800 s cap before convergence or final acceptance
output. It exited 124 at supervisor wall 1800.24 s. The two-run budget is
exhausted; no diagnostic, repeat, MPI work, MPI-evidence edit, or A1-ladder
run followed. Main records are `199eb49`; no push.

- state: h2-hf = handoff: Gamma warm-start fixture passes, but A0 reaches 43 rebuilds and the 1800 s cap; A1 ladder held
- note: h2-hf = evd-0022; two-run budget exhausted; final A0 energies unavailable; main 199eb49; MPI evidence untouched

## 2026-09-08 · evt-0050 · h2-hf warm start read: the starting point moved, the CDIIS start-up still costs three iterations; follow-up assigned · actor: claude

Reviewed main `a5d52b3` (17 lines, Gamma path only, doc/23 sentence
updated) and `199eb49`; harness `05c31f4`; all pushed. Reading of
evd-0022 (`hf-a0-warm.log`): the warm start takes effect, outer 2 starts
at density residual 1.0e-4 instead of 1.2e-3 and outer 7 at 2.9e-8, yet
the inner loops still take 6, 6, 6, 5, 5, 5 iterations, 43 rebuilds by
outer 8 iteration 3 against 52 at the same point in evd-0010. The
trajectory shows why: `FeedbackMixer` runs `startup_steps` = 2 damped
mixes at weight 0.5 that are not pushed into the history, then one plain
step with a one-record history, and only then extrapolates; at outer 7 the
residual sits at 2.9e-8, 1.7e-8, 1.9e-8 for three iterations and then
drops to 3.1e-9 and 9.8e-13 in two. The pre-run prediction of 12 to 24
rebuilds assumed the inner loop converges in one or two steps from a close
start and was wrong for that reason. Wall time is not readable from this
run: the machine carried a Zoom call with screen sharing during it (load
average 71 over 15 minutes on 10 cores), and the 42 s per rebuild against
20.8 s in evd-0010 is that load, not the change. Follow-up assigned to the
codex pane under the same authorization: in warm-started inner loops
construct the mixer with zero start-up steps so extrapolation begins at
the second record; cold outer 1 unchanged. Prediction stated now: A0 at 22
to 34 rebuilds. Same class R contracts as evt-0048 (fixture 1e-8; A0
energies within 2e-8 Ha of evd-0010; identities 2e-8), cap raised to
3600 s because of the shared machine, load average recorded before and
after the run as context.

- state: h2-hf = active: warm-start mixer follow-up (codex pane); MPI A1 timings and two-rank A0 stamp queued behind it; A1 ladder held
- note: h2-hf = evd-0022 read: warm start effective, CDIIS start-up costs three iterations per outer; wall polluted by machine load

## 2026-09-09 · evd-0023 · h2-hf zero-start-up warm-loop fixture and A0 pass · main 762c210, recorded through 9d64c5d

The pre-run prediction was 22–34 exchange rebuilds, 7–9 outer iterations,
and 2–4 iterations per warm inner loop. A result at or above 40 rebuilds was
fixed as a handoff before execution.

```text
DIGIT / PASS
Q: fixture exchange/eigenvalue/total identity residuals; class: R; ref: crates/mt-runtime/tests/gamma_valence_hf.rs
bound: 1e-8; Delta: every unchanged assertion passed
command: cargo test --release -p libmuffintin-runtime --test gamma_valence_hf --features fft-fftw
log: evidence/2026-09-08-h2-hf-warm-start/fixture-warm2-fftw.log
checks: one release fft-fftw fixture passed
runs: one; fixture contract closed

DIGIT / PASS
Q: A0 E/HOMO/E_H/E_x and three driver identities (Ha); class: R; ref: evd-0010
bound: 2e-8 absolute for energies and identities; Delta: 2.48245868306185002e-13 / 3.09803882547754483e-9 / 1.62302338235775778e-10 / 8.68805014042628443e-10 for E/HOMO/E_H/E_x
command: RAYON_NUM_THREADS=10 /usr/bin/time -p /opt/homebrew/bin/gtimeout --signal=TERM --kill-after=10s 3600s target/release/examples/h2_hf /tmp/libmuffintin-h2-hf/a0-warm2 --box 8 --orbital-g 4 --field-g 12 --product-g 4 --product-lmax 2 --overlap-tolerance 1e-4 --exchange-coulomb periodic-finite-body --lexp 14 --speed-of-light 137035.9895 --rmt 0.65 --verbosity 1
log: evidence/2026-09-08-h2-hf-warm-start/a0-warm2.stdout.log and compare-a0-warm2.log; examples/h2_dft/results/hf-a0-warm2.log on main
checks: finite converged result; exit 0; maximum identity 4.76458923703848569e-9; electron-count error 6.66133814775093924e-15
runs: one; class-R contract closed

DIGIT / PASS
Q: A0 exchange_rebuilds, outer_iterations, per-outer Fock iterations, wall_s; class: P; ref: evd-0010 and evd-0022
bound: report-only, with 22–34 rebuild prediction and mandatory handoff at 40 or more; result: 32 rebuilds, 8 outer iterations, 7 / 5 / 4 / 4 / 3 / 3 / 3 / 3 iterations, wall_s 1228.894974
checks: rebuild and outer-count predictions passed; first warm loop took 5 iterations, one above the report-only 2–4 prediction; all later warm loops took 3–4; supervisor wall 1229.77 s
load: before 10.78 / 28.99 / 37.53; after 27.81 / 27.57 / 28.24
runs: same A0 run; closed without diagnostics or repeats
```

## 2026-09-09 · evt-0051 · h2-hf zero-start-up warm-loop follow-up passes · actor: codex

Main `762c210` sets `startup_steps` to zero only for warm-started Gamma
valence `CommutatorDiis` and `QuasiNewtonDiis` loops. Cold outer iteration 1,
the carried-feedback history boundary, configured damping and history, all
gates and tolerances, spec structs, and other HF paths remain unchanged. The
authorized fft-fftw fixture passed. The ten-thread A0 run converged in 32
rebuilds over eight outer iterations, with per-outer counts
7 / 5 / 4 / 4 / 3 / 3 / 3 / 3. Its energies pass the fixed 2e-8 Ha bounds,
the maximum identity is `4.76458923703848569e-9`, and the electron-count
error is `6.66133814775093924e-15`. Driver wall is 1228.894974 s and
supervisor wall is 1229.77 s, with load averages recorded in evd-0023. Two
of two runs were used. Numerical verification is closed; no diagnostic,
repeat, MPI work, MPI-evidence edit, or A1-ladder run followed. Main records
are `9d64c5d`; no push.

- state: h2-hf = active: zero-start-up Gamma warm loop accepted; MPI A1 timings and two-rank A0 stamp remain queued; A1 ladder held
- note: h2-hf = evd-0023; A0 passes in 32 rebuilds and 8 outers; first warm loop 5 iterations, later loops 3–4; main 9d64c5d

## 2026-09-09 · evt-0051 · ctf-rs plan.v2 proposed: one breaking change to rsmpi ownership; ADR-0007; gate G-CTF-R1 · actor: claude

Read-only comparison of the three MPI users (libmuffintin `main`,
rustnumgum/fftw `fe731a02`, ctf-rs `origin/master` `f2039d3`): one
`mpi-sys` 0.2.4 per build, three ownership models. ctf-rs's
`Runtime::initialize` calls `MPI_Init` at Single and asserts MPI is
uninitialized, so it cannot share a process with a host `Universe`. The
user's direction: unify initialization and communicator ownership under
rsmpi in one breaking change; hand-written wrappers may coexist; keep the
thread markers and check the provided level; no libffi; MPI-IO and any
variable-count reduce-scatter stay on `mpi::ffi`; explicit `close` stays the
only collective free. Recorded as `plans/ctf-rs/plan.v2.md` (proposed,
supersedes v1, whose D1 to D6 are closed) and ADR-0007, which supersedes the
ADR-0006 lines on raw-handle crossing and on a raw adopt constructor. Gate
G-CTF-R1 added: class R, upstream tolerances unchanged, WSL 1/2/4 once,
native build once, D6 native set once. No code was changed and no test was
run. The Mac clone `~/tmp/ctf-rs` is stale (`f22da3a`, diverged) and is not
the baseline. `update-status.py` now orders state lines by entry date and
then number; before this the MSI id range always won, so this entry's
state would not have appeared in `STATUS.md`.

- state: ctf-rs = plan.v2 proposed: R1 rsmpi binding (one breaking change) before S1; awaiting acceptance
- note: ctf-rs = D1 to D6 closed under v1; R1 gate G-CTF-R1 proposed; executor MSI at origin/master f2039d3

## 2026-09-09 · evt-0052 · h2-hf warm-loop acceptance ID collision superseded · actor: claude

The codex entry "h2-hf zero-start-up warm-loop follow-up passes" above
reused `evt-0051` after that ID had been assigned concurrently to the
ctf-rs plan.v2 proposal by another Mac writer. This append-only correction
supersedes the h2-hf entry's heading ID as `evt-0052`; its evidence
(evd-0023), state, and note remain unchanged. Two Claude sessions and one
codex pane now write this worktree on the Mac; each is to read the ledger
tail immediately before appending.

- state: h2-hf = active: zero-start-up Gamma warm loop accepted; MPI A1 timings and two-rank A0 stamp remain queued; A1 ladder held
- note: h2-hf = evd-0023; A0 passes in 32 rebuilds and 8 outers; main 9d64c5d

## 2026-09-09 · evt-0053 · h2-hf warm-start step closed at 32 rebuilds; precision state; herdr callbacks blocked · actor: claude

Reviewed main `762c210` (mixer start-up override for warm loops only,
doc/23 sentence) and `9d64c5d`; both pushed with harness. Reading of
evd-0023: the A0 run needs 32 rebuilds (7/5/4/4/3/3/3/3) against 56 in
evd-0010, a 43 percent cut at the same tolerances and gates, with energies
inside the outer floor (largest deviation HOMO 3.1e-9 Ha) and identities at
4.8e-9. Wall 1229 s is not comparable: load average 28 to 37 on ten cores
throughout; at the idle 20.8 s per rebuild of evd-0010 the run would be
about 11 minutes, and an A1 row at 313 s per rebuild about 2.8 hours on
this machine. Precision state for the user: the driver identities hold at
1e-9 at A0; the physical numbers at A0's smoke settings (orbital 4, product
4, l 2) are E −0.5929, HOMO −0.1262, E_H 0.3729, E_x −0.0232 against the
plan's box-8 reference −0.8124, −0.2641, 0.5951, −0.2976, and the
hartree_exchange identity misses by 0.163 Ha; no row at A1 settings has
completed, so whether that miss is product-basis convergence or a defect is
still the open question A1 and A1v were written to answer. Coordination
constraint: the herdr client on this machine is at protocol 22 and the
running server at 20 after an upgrade, so `claude-report` callbacks and
`herdr agent prompt` dispatches fail until the server is restarted, which
ends every pane; the user will decide when. MPI-4 (A1 first-iteration
timings at (1,10), (2,5), (4,2) and the two-rank A0 stamp against
`hf-a0-warm2.log` at 1e-10) and the A1 ladder wait on that and on the
tolerance-policy decision, which the warm start has narrowed to: run the
ten A1 rows as written, in parallel where machines allow.

- state: h2-hf = held: warm start closed (32 rebuilds); MPI-4 and the A1 ladder wait for the herdr restart and the row-placement decision
- note: h2-hf = A0 smoke numbers 0.2 Ha from the box-8 reference, hartree_exchange 0.163 Ha; nothing at A1 settings yet; herdr protocol 22 vs 20

## 2026-09-09 · evt-0054 · ctf-rs plan.v2 accepted; R1 rsmpi binding assigned to Codex on MSI · actor: user

The user accepted `plans/ctf-rs/plan.v2.md` ("deploy the migration to
rsmpi on MSI, the whole migration") and ADR-0007 with it; gate G-CTF-R1 is
accepted. Executor: Codex on MSI in `D:/projects/ctf-rs` at `origin/master`
`f2039d3`, clean at assignment; the Mac clone stays out of it. Execution
follows Stop That Digit exactly as the plan writes it: R1 as one commit
series in the plan's order, the class R acceptance runs once each
(`scripts/acceptance-wsl.sh` at 1, 2, 4 ranks, `scripts/acceptance-native.ps1
-BuildOnly`, the D6 native runtime set at 1, 2, 4), at most the three named
diagnostics per failing driver, then `DIGIT / HANDOFF`; no tolerance,
metric, fixture, or driver change; no dual API; no push of ctf-rs without a
separate request. Records: ctf-rs `docs/validation.md` section "rsmpi
binding"; on `harness-msi` (after `git merge github/harness`) evd-1009 and
the next free evt in the MSI range, pushed to `github/harness-msi`; the Mac
merges. Because the Mac's herdr server is down for an upgrade, the report
channel is that push, not `claude-report`.

- state: ctf-rs = active: R1 rsmpi binding (Codex on MSI); G-CTF-R1 accepted
- note: ctf-rs = plan.v2 accepted 2026-09-09; executor MSI at f2039d3; report by harness-msi push

## 2026-09-09 · evd-1009 · ctf-rs R1 rsmpi binding acceptance handoff · ctf-rs 813d90a8f76a4f67e21c5b28340d014f4ce2dfc3

Gate `G-CTF-R1`, accepted plan.v2 and ADR-0007. Implementation ends at
`f072971`; validation/ownership records end at `813d90a`. The ordered local
master series starts after `f2039d3`; ctf-rs was not pushed. All 184 driver
entry points changed mechanically; no algorithm, metric, tolerance, fixture,
driver body, or acceptance-script changes. Host communicator ownership and
Universe lifetimes are explicit; no Runtime, libffi, or collective Drop.

```text
DIGIT / HANDOFF
Q: each WSL driver's existing metric and invariants; class: R
ref: pinned upstream f69cbb46; bound: upstream per driver, unchanged
Delta: cyclic_reshuffle, two ranks, rank 1 local offset 0: actual 0,
       expected -5; absolute difference 5 against exact bound 0
checks: all 175 one-rank drivers completed; eight two-rank drivers passed,
        ninth cyclic_reshuffle failed; rank 4 and subsequent local/7-rank calls not reached
runs: acceptance-wsl.sh once (its own 1/2/4 loop); script exit 1 after the
      failed launcher's blocked MPI peers were terminated
diagnostics: one computation, named diagnostic 1 at two ranks; both ranks
             size 2, Funneled, main-thread check passed; same mismatch before
             explicit close/drop; 60-second supervisor exit 124 after panic
scope: no numerical repair, baseline rerun, sweep, changed bound, or repeated pass
open: what R1-scoped resolution is authorized for cyclic_reshuffle's exact
      replica/layout mismatch (0 versus -5) with correct rank/thread setup?

DIGIT / PASS
Q: native Windows GNU compile/link of all tests and examples; class: R
ref: plan.v2 build gate; bound: compile/link success, exit 0
Delta: no compile/link failure; numerical delta not applicable
runs: acceptance-native.ps1 -BuildOnly once

DIGIT / PASS
Q: native D6 drivers' existing metrics and invariants; class: R
ref: pinned upstream f69cbb46; bound: exact or upstream per driver, unchanged
Delta: all unchanged assertions passed; emitted numerical deltas retained in log
checks: 50 dense drivers at each of 1/2/4 ranks and four local scaling tests passed
runs: acceptance-native.ps1 -D6Only once; each rank once; exit 0; no diagnostics
closed: native numerical verification; overall R1 remains HANDOFF
```

Exact commands, run from `D:/projects/ctf-rs`:

```powershell
wsl -d Ubuntu-26.04 -- bash -lc 'cd /mnt/d/projects/ctf-rs && bash scripts/sync-wsl.sh && cd /home/xylxp/ctf-rs-work && bash -x scripts/acceptance-wsl.sh > /mnt/d/projects/runs/ctf-rs-r1/wsl.log 2>&1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -BuildOnly > D:/projects/runs/ctf-rs-r1/native-build.log 2>&1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -D6Only > D:/projects/runs/ctf-rs-r1/native-d6.log 2>&1
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1/diagnostic-1.sh > D:/projects/runs/ctf-rs-r1/diagnostic-1.log 2>&1
```

Logs and commands remain under `D:/projects/runs/ctf-rs-r1/`; `commands.md`
records the diagnostic instrumentation and exact nested command, the tooling
quoting correction before its one execution, stale Linux copy cleanup, and the
single keepalive startup. Temporary diagnostic printing was removed from the
Linux work copy; delivery source was not instrumented. ctf-rs
`docs/validation.md` section "rsmpi binding" carries these stamps. Total:
three acceptance-script invocations, one named diagnostic computation, no
repeated passing driver at the same platform/rank configuration.

## 2026-09-09 · evt-1001 · ctf-rs R1 implementation recorded with WSL gate handoff · actor: codex

The ordered R1 commit series is local on MSI master through `813d90a`.
Native build and the native D6 1/2/4 set pass. WSL one-rank acceptance passes,
but two-rank cyclic_reshuffle fails exactly with 0 instead of -5; the named
initialization diagnostic reproduces it with valid rank/thread setup. Per the
immutable plan, no numerical or driver repair followed and R1 is not closed.
S1 has not started. Evidence is evd-1009; this harness-msi push is the report
channel, not claude-report, and no ctf-rs push was made.

- state: ctf-rs = handoff: R1 rsmpi implementation committed; WSL two-rank cyclic_reshuffle fails exact 0 versus -5; native build and D6 1/2/4 pass; S1 held
- note: ctf-rs = evd-1009; local master 813d90a; one named diagnostic, valid Funneled/main-thread setup; no numerical repair or ctf-rs push

## 2026-09-09 · evt-0055 · ctf-rs R1 handoff answered: two-rank cyclic_reshuffle is an MPI-layer translation defect; diagnostic 3 sharpened on Context::exchange, fix and one rerun authorized · actor: claude

Merged `harness-msi` c10b6d3 (evd-1009, evt-1001) into `harness`. Reading
of the handoff: R1 changed only the MPI layer (`src/ffi/mpi.rs`),
`Context` construction, and the test and example mains; no reshuffle,
pack, or unpack code changed, and 175 one-rank drivers plus eight
two-rank drivers pass, including `custom_reduce` (user operation),
`ctr_2d` (broadcast and root Reduce), and `contract_remap`. A two-rank
value of 0 where −5 is expected at rank 1 offset 0 therefore comes from a
wrapper whose two-rank form the passing drivers do not exercise; the
cyclic reshuffle reaches MPI through `Context::exchange`, whose rsmpi form
(`all_to_all_into` for counts, `all_to_all_varcount_into` with
`Partition`/`PartitionMut` for byte payloads) is the first candidate. The
other wrappers read faithful to their raw predecessors: `redistribute_ror`
still issues raw Isend/Irecv, `send_receive`, `replace_wire`, `split`, and
`reduce_monoid` map argument for argument. Ruling: diagnostic 2 does not
apply to a mid-run wrong value and is not run; diagnostic 3 is run as the
plan names it, sharpened to a per-call trace of counts and bucket hashes
in `exchange` at 813d90a and at f2039d3 on the failing test at two ranks;
the first divergent line names the wrapper. A translation defect so found
is R1-scoped and is fixed in one `fix(mpi)` commit, followed by the R1
acceptance rerun once as plan.v2 section 4 states. Identical traces are a
handoff with the traces. The report channel is `claude-report` again (the
Mac herdr server was restarted to 0.9.0, protocol 22); the harness-msi
push stays the durable record.

- state: ctf-rs = active: R1 diagnostic 3 on Context::exchange, fix and one acceptance rerun authorized (Codex on MSI)
- note: ctf-rs = evd-1009 handoff read as an MPI-layer translation defect; exchange is the first candidate; S1 held

## 2026-09-09 · evd-1010 · ctf-rs R1 diagnostic 3 identical exchange traces and baseline failure · ctf-rs 622ef106fdff963e1f8f3d3e43a28b98f9162182

Executed evt-0055 / BRIEF-2's sharpened diagnostic on scratch archives of
candidate `813d90a` and raw-MPI baseline `f2039d3`, with separate WSL target
directories. Delivery source was not instrumented. Only the bool/complex/Word
calls were omitted to select i8; no assertions, layouts, initialization,
splits, or cleanup changed. The five original R1 commits stand.

```text
DIGIT / HANDOFF
Q: per-call/rank send_counts, recv_counts and sent/received bucket FNV-1a-64
   hashes in Comm::exchange; existing exact i8 cyclic_reshuffle assertions
class: R; ref: f2039d3; candidate: 813d90a
bound: exact trace equality and unchanged exact driver bound 0
Delta: zero differing fields across two trace rows, call 0 at ranks 0 and 1
driver result: both revisions fail rank 1 local offset 0, actual 0, expected -5;
               absolute difference 5 against exact bound 0
runs: two total, one two-rank diagnostic run per revision; no repeats
exits: candidate 124 at the 60-second supervisor after panic; baseline 101
       after the same assertion panic and MPI process failure
finding: identical traces, no first divergent line, no wrapper named for repair;
         the pre-R1 baseline reproduces the same driver failure
scope: no wrapper fix, no further diagnostics, diagnostic 2 not applicable
open: what scope is authorized for the baseline failure with identical
      exchange traces, rather than an R1 wrapper translation defect?
```

Both attached traces contain these same complete tuples, sorted by call/rank:

```text
call=0 rank=0 send_counts=[10, 0] recv_counts=[10, 0] sent_hashes=[3bc129cffea72d2d, cbf29ce484222325] received_hashes=[3bc129cffea72d2d, cbf29ce484222325]
call=0 rank=1 send_counts=[0, 10] recv_counts=[0, 10] sent_hashes=[cbf29ce484222325, 4a98c824fe6e7321] received_hashes=[cbf29ce484222325, 4a98c824fe6e7321]
```

Attachments: [candidate trace](evidence/2026-09-09-ctf-rs-r1-2/current.trace),
[baseline trace](evidence/2026-09-09-ctf-rs-r1-2/baseline.trace),
[candidate log](evidence/2026-09-09-ctf-rs-r1-2/current.log),
[baseline log](evidence/2026-09-09-ctf-rs-r1-2/baseline.log),
[commands and instrumentation](evidence/2026-09-09-ctf-rs-r1-2/commands.md),
[exact nested commands](evidence/2026-09-09-ctf-rs-r1-2/diagnostic-3.sh).
Raw logs are UTF-16 PowerShell output; extraction joined wrapped whitespace
across each full tuple without dropping counts or hashes. Originals remain
under `D:/projects/runs/ctf-rs-r1-2/`.

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1-2/diagnostic-3.sh current > D:/projects/runs/ctf-rs-r1-2/current.log 2>&1
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1-2/diagnostic-3.sh baseline > D:/projects/runs/ctf-rs-r1-2/baseline.log 2>&1
```

The script builds the single test without execution first, then runs it once
with `mpirun --oversubscribe -n 2`, a 60-second timeout and five-second kill
grace. The existing keepalive was reused; no diagnostic processes remain.
This establishes the baseline failure, not global R1 behavioral equivalence.

## 2026-09-09 · evd-1011 · ctf-rs R1 conditional acceptance rerun not executed · ctf-rs 622ef106fdff963e1f8f3d3e43a28b98f9162182

```text
DIGIT / HANDOFF
Q: G-CTF-R1 acceptance; class: R; ref: pinned upstream f69cbb46
bound: upstream metrics/tolerances unchanged; Delta: no new acceptance value
runs: zero acceptance reruns in CTF-R1-2
reason: BRIEF-2 mandates handoff for identical diagnostic traces; evd-1010
        identifies no translation fix, so the after-a-fix rerun is not triggered
closed evidence: evd-1009 native build and D6 1/2/4 passes remain closed;
                 no new pass or full R1 closure is claimed
```

## 2026-09-09 · evt-1002 · ctf-rs R1 diagnostic 3 hands off identical traces · actor: codex

The two authorized computations produced identical exchange traces and the
same exact i8 failure at `813d90a` and `f2039d3`. Per BRIEF-2's identical-trace
branch, no `fix(mpi)` commit or acceptance rerun was made, and numerical work
stopped. ctf-rs `622ef10` only adds the finding/stamps to "rsmpi binding" in
validation.md, without rewriting the five R1 commits or pushing ctf-rs.
Both traces and raw logs accompany evd-1010; evd-1011 records the untriggered
rerun. This harness-msi push is the durable report; claude-report is notified
after the pushed tip is known.

- state: ctf-rs = handoff: R1 diagnostic 3 traces identical at 813d90a and f2039d3; both fail exact 0 versus -5; no wrapper fix or acceptance rerun; S1 held
- note: ctf-rs = evd-1010 and evd-1011; two diagnostic runs; local master 622ef10; baseline failure reproduced; traces attached; no ctf-rs push

## 2026-09-09 · evt-0056 · ctf-rs R1 faithful on cyclic_reshuffle; the two-rank failure predates R1 and is opened as B1 against the ungated formatting commit · actor: claude

Merged `harness-msi` ecfc4a8 (evd-1010, evd-1011, evt-1002). Reading:
diagnostic 3 gives identical `Context::exchange` traces at 813d90a and at
the raw-MPI baseline f2039d3, and both fail the same exact assertion
(rank 1 offset 0, 0 against −5). R1 therefore reproduces the baseline on
this driver and is not the cause; no wrapper translation is at fault. The
baseline itself is the regression: the D6 close 354cf7d passed the WSL
gate at 1, 2, 4 ranks (evd-1008), and the following commit f2039d3,
labelled "style: finalize restored Rust formatting", changed 64 files
with 6605 insertions and 2256 deletions including `src/tensor.rs`,
`src/mapping.rs`, `src/map_tensor.rs`, and `src/context.rs`, and was never
gated. Opened as item B1 under the ctf-rs workstream with a fixed budget:
one two-rank run of `tests/cyclic_reshuffle.rs` at 354cf7d; if it passes,
a non-whitespace diff of f2039d3 on the redistribute path names the hunk
and one run with that hunk reverted verifies the naming; then one `fix`
commit restoring the 354cf7d semantics on top of 622ef10, and the R1
acceptance once in full (the WSL script running past every driver at 1,
2, 4, native build, D6 native set). A pass closes R1 and B1 together. If
354cf7d also fails, handoff. Lesson recorded: a commit labelled style
with thousands of changed lines is not exempt from the gate; the
executor is to run the WSL gate on every commit that reaches master.

- state: ctf-rs = active: B1 bisect of the ungated formatting commit f2039d3, then the R1 acceptance rerun (Codex on MSI)
- note: ctf-rs = R1 faithful on cyclic_reshuffle (identical traces); failure predates R1; suspect f2039d3; S1 held

## 2026-09-09 · evt-0057 · ctf-rs B1 bisect stopped by the user; the two-rank cyclic_reshuffle defect is to be fixed directly · actor: user

The user stopped the B1 bisect ("fix the bug directly, do not look for
the commit; I broke it"). The history search of evt-0056 is withdrawn;
what it produced so far (354cf7d not passing in today's environment, the
683bfd8 endpoint not building without three BLAS declarations) is noted
here and not pursued. The executor now finds the defect in the current
tree from the failing assertion along the redistribute path (tensor,
mapping, glb_cyclic_reshuffle, dgtog_redist), with `Context::exchange`
already cleared by evd-1010, fixes it as one commit on top of 622ef10
without touching the test, confirms the single test at 1, 2, 4 ranks
once, and then runs the R1 acceptance once in full. A pass closes R1; B1
closes with the fix. Stop That Digit unchanged for the gates.

- state: ctf-rs = active: direct fix of the two-rank cyclic_reshuffle defect, then the R1 acceptance rerun (Codex on MSI)
- note: ctf-rs = bisect withdrawn by the user; fix in the current tree; R1 faithful per evd-1010; S1 held

## 2026-09-09 · evd-1012 · ctf-rs direct replica-restoration fix and single-test confirmation · ctf-rs a558e30c57bcb0e12abf18c8d2906237d41ccf90

The withdrawn B1 bisect scratch trees, build patches and target directories
were discarded without further history investigation.

Current-tree inspection and one scratch-only two-rank diagnostic identified
missing replica restoration in `Tensor::redistribute`. Both optimized paths
(equal-phase block reshuffle and DGTOG ROR) return primary-layer-only buffers;
the public Tensor layout requires values on every owning rank. In the first
failing `[3,5]` cyclic-to-unmapped transition, rank 1 has `receive_root=false`,
receive counts `[10,5]` and 15 valid but unpopulated local slots, so offset 0
contains 0 instead of key 0's i8 value -5. Rank 0 unpacks correctly; the MPI
exchange remains cleared by evd-1010.

Fix `a558e30` changes only `src/tensor.rs`: after either optimized path, group
ranks by mapped physical residues, order by original rank so the canonical
owner is subgroup rank 0, broadcast that local block and explicitly close
the subgroup. This restores scalar/partial/full replicas and preserves zero
padding, low-level primary-only primitives and the legacy path. No test,
driver, fixture, tolerance or acceptance script changed. The fix is on top
of `622ef10`, with no rewritten commits and no ctf-rs push.

```text
DIGIT / PASS
Q: cyclic_reshuffle exact values/padding/replicas, virtual phases, empty/scalar,
   i8/bool/complex/non-Copy Wire, world/parity contexts; class: R
ref: unchanged test assertions; bound: exact equality, 0
Delta: before fix rank 1 offset 0 difference 5, actual 0 versus expected -5;
       after fix all unchanged assertions pass, exact difference 0
runs: one pre-fix two-rank diagnostic, supervisor exit 124 after assertion panic;
      one post-fix confirmation at each of 1/2/4 ranks, exit 0
closed: single-test confirmation, no further diagnostics after the fix
```

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1-4/diagnostic.sh
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1-4/confirm.sh
```

Logs: `D:/projects/runs/ctf-rs-r1-4/diagnostic.log` and `confirmation.log`.
The scripts and `commands.md` beside them give exact nested commands and
scratch instrumentation. Only scratch code was instrumented, not delivery
source. The existing keepalive was reused.

## 2026-09-09 · evd-1013 · ctf-rs full R1 acceptance passes after replica restoration · ctf-rs 2b684061b7f5bf2699d646ec4113c04084789f71

Implementation `a558e30`, records `2b68406`, gate G-CTF-R1 under plan.v2 and
BRIEF-4. All prescribed scripts ran unchanged, including the WSL script's
complete selection and post-loop checks.

```text
DIGIT / PASS
Q: every WSL driver's own metric and required invariants; class: R
ref: pinned upstream f69cbb46; bound: exact or upstream per driver, unchanged
Delta: all unchanged assertions passed; emitted numerical values preserved in log
checks: all 175 MPI drivers at each of 1/2/4 ranks, followed by all prescribed
        library/local checks and the seven-rank Strassen invocation
runs: acceptance-wsl.sh once, each configured rank set once; exit 0

DIGIT / PASS
Q: native Windows GNU compile/link of all tests/examples; class: R
ref: plan.v2 native build gate; bound: successful compile/link, exit 0
Delta: no compile/link failure; numerical delta not applicable
runs: acceptance-native.ps1 -BuildOnly once

DIGIT / PASS
Q: native D6 drivers' own metrics/invariants; class: R
ref: pinned upstream f69cbb46; bound: exact or upstream per driver, unchanged
Delta: all unchanged assertions passed; emitted numerical values preserved in log
checks: 50 dense drivers at each of 1/2/4 ranks, plus four local scaling tests;
        150 driver PASS stamps, 151 target executions
runs: acceptance-native.ps1 -D6Only once, each rank set once; exit 0
closed: G-CTF-R1 and direct replica-restoration defect; no post-gate diagnostics
```

Exact commands (native commands from `D:/projects/ctf-rs`):

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-r1-4/acceptance.sh
$env:CARGO_BUILD_JOBS='2'
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -BuildOnly > D:\projects\runs\ctf-rs-r1-4\native-build.log 2>&1"
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -D6Only > D:\projects\runs\ctf-rs-r1-4\native-d6.log 2>&1"
```

Logs stay outside source under `D:/projects/runs/ctf-rs-r1-4/`: `wsl.log`,
`native-build.log`, `native-d6.log`; `commands.md` and `acceptance.sh` retain
the exact nested commands. ctf-rs validation.md "rsmpi binding" records
the stamps and coverage.md's phase 1 row now records R1 acceptance.

Scope caveat: the separate `dgtog_redistribution` target is not selected by
the prescribed runtime scripts; its root-only Tensor scalar assertion
conflicts with the replica-populated contract explicitly required by
cyclic_reshuffle. It was left unchanged as instructed, and no runtime pass
is claimed for it. Low-level primary-only primitive semantics are unchanged.

## 2026-09-09 · evt-1003 · ctf-rs R1 closes after direct Tensor replica restoration · actor: codex

The missing public-layer replica fill is fixed in `a558e30`, the unchanged
cyclic_reshuffle test passes its separate 1/2/4 confirmation, and the full
prescribed R1 acceptance passes without skipping any WSL driver. Numerical
verification is closed. One diagnostic, three single-test confirmations and
three acceptance-script invocations were used; no extra post-pass check was
run. Records are `2b68406`; no ctf-rs push or S1 implementation followed.
The non-gated root-only Tensor test conflict is explicitly recorded in evd-1013.
This harness-msi push is the durable record; claude-report is notified after
the pushed tip is known.

- state: ctf-rs = R1 closed: replica restoration fixed; cyclic_reshuffle 1/2/4 and full WSL/native acceptance pass; S1 not started
- note: ctf-rs = evd-1012 and evd-1013; fix a558e30, local records 2b68406; no ctf-rs push; non-gated dgtog_redistribution assertion conflict recorded

## 2026-09-09 · evt-0058 · ctf-rs R1 closed: rsmpi binding accepted; replica-fill defect fixed; ctf-rs push and the dgtog_redistribution test contract await the user · actor: claude

Merged `harness-msi` 4b291a2 (evd-1012, evd-1013, evt-1003). Gate
G-CTF-R1 passed: all 175 WSL drivers at 1, 2, 4 ranks plus the local and
seven-rank checks, the native build, and the D6 native set at 1, 2, 4,
each once, on ctf-rs `2b68406` (fix `a558e30` on top of the five R1
commits). The defect behind the two-rank `cyclic_reshuffle` failure was
not in MPI at all: `Tensor::redistribute`'s two optimized paths (the
equal-phase block reshuffle and the DGTOG ROR path) returned
primary-layer-only storage and left every replica slot at the additive
identity, so a rank that owns a copy but is not the receive root saw
zeros. The fix groups ranks by their mapped physical residues, broadcasts
the canonical owner's block inside each replica subgroup, and closes the
subgroup; 23 lines in `src/tensor.rs`, no test or tolerance change. R1
and B1 are closed together. Two items for the user: `docs/validation.md`
notes that the non-gated `dgtog_redistribution` test asserts the old
root-only scalar contract and now contradicts `cyclic_reshuffle`'s
replica contract; the coordinator's recommendation is to update that
assertion to the replica contract as a `test(...)` commit and run it once
at 1, 2, 4. And ctf-rs `2b68406` is unpushed on MSI; the README requires a
separate request to push. Next under plan.v2 is S1 (sparse automatic
planning) as written in plan.v1 section 3, and the ADR-0007 consequence
for libmuffintin (`set_hf_mpi_communicator` versus taking a `&Universe`)
is a later decision.

- state: ctf-rs = R1 closed (G-CTF-R1 passed, evd-1013); ctf-rs 2b68406 unpushed pending the user's request; dgtog_redistribution test contract open; S1 next
- note: ctf-rs = replica-fill defect in Tensor::redistribute fixed by a558e30; 175 drivers at 1/2/4, native build, D6 native all pass

## 2026-09-09 · evt-0059 · integrate periodic full-potential NMTO with Python MPI · actor: codex

User authorized integrating the retained diamond production worktree into
pymuffintin main and publishing the paired native array bindings. Source
pymuffintin is f4261a9 plus its retained periodic/full-potential changes;
target is 456f8e0 plus the already verified MPI XC/core/radial blocks.
Native target is 9d64c5d; only the source radial inverse-mass export is
imported, not unrelated HF work. Source worktrees remain untouched.

Verification is a bounded integration check: existing periodic mathematical
tests keep their original tolerances; serial production versus integrated
serial/MPI bands, occupations and regional density use rtol=1e-10,
atol=1e-12 and finite outputs. Run focused tests and 1/4-rank cases once
after integration; failures get at most three discriminating computations.
No diamond basis study, SPEX build or material-accuracy acceptance this slice.

- state: nmto-periodic-mpi = integrating production periodic/full-potential path with Python-owned shared-memory MPI
- note: nmto-periodic-mpi = user authorized main publication; focused numerical equivalence only, not material acceptance

## 2026-09-09 · evt-0059 · ctf-rs pushed to GitHub at 2b68406 on the user's request; dgtog_redistribution test contract assigned · actor: user

The user requested the ctf-rs push ("pull ctf-rs back, then push") and
the test-contract change ("assert the replica contract, one test commit,
1/2/4 once"), and ruled that merging `harness-msi` into `harness` is
enough for STATUS (no ordering change). The MSI checkout
`D:/projects/ctf-rs` had no remote at all, so the eight commits
f2039d3..2b68406 travelled as a git bundle to the Mac clone
`~/tmp/ctf-rs`, whose own diverged commit f22da3a (sparse search-cache
WIP, 2026-09-08) is kept on branch `wip/sparse-search-cache-20260908`;
master was reset to 2b68406 and pushed to `rustnumgum/ctf-rs` (public)
with the Mac's gh credentials: `f2039d3..2b68406 master -> master`. The
MSI checkout now has `origin` = the GitHub URL and `origin/master` at
2b68406. The `dgtog_redistribution` replica-contract test change is
assigned to Codex on MSI (evd-1014, evt-1004 expected); the Mac pushes
it the same way when it lands.

- state: ctf-rs = active: dgtog_redistribution test onto the replica contract (Codex on MSI); R1 pushed at 2b68406; S1 next
- note: ctf-rs = GitHub master 2b68406; Mac WIP kept on wip/sparse-search-cache-20260908; MSI origin remote added
## 2026-09-09 · evd-1014 · dgtog_redistribution replica-contract test passes · ctf-rs b9990fa5b7e67fb105a9dc55da5f36d65be9d8b8

BRIEF-5's authorized test-only change is `cccd5e8`: the scalar now asserts
`[29]` on every replica instead of zero on nonroots, and the local-storage
helper asserts `key + 11` on every valid global key, zero only for padding.
All empty/high-order and other exact assertions remain. No `src/` file or
low-level root-only primitive test changed. Records `b9990fa` replace the
obsolete validation.md "Scope note" with this outcome; no ctf-rs push.

```text
DIGIT / PASS
Q: every assertion of tests/dgtog_redistribution.rs under the replica contract
class: R; ref: test committed at cccd5e8; bound: exact equality, 0
Delta: every assertion passed, exact difference 0
checks: populated replicas, padding, virtual/scalar/empty/high-order storage,
        world and parity contexts at each configured rank count
runs: WSL 1/2/4 once each, three runs total; exit 0; no diagnostics
closed: dgtog_redistribution contract; no full R1 or native rerun
```

Exact command:

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-dgtog-test/confirm.sh
```

Log: `D:/projects/runs/ctf-dgtog-test/confirmation.log`. The adjacent
`confirm.sh` and `commands.md` retain the exact nested commands: sync to the
Linux work copy, compile the single test with `--no-run`, then run it once
per rank using `mpirun --oversubscribe -n 1/2/4` under a 60-second supervisor.
The existing keepalive was reused. Prior G-CTF-R1 passes remain closed.

## 2026-09-09 · evt-1004 · dgtog_redistribution test contract closes · actor: codex

The public Tensor replica contract is now stated by the formerly root-only
test and passes the authorized three runs. Test commit `cccd5e8`, records
`b9990fa`; no source change, additional diagnostic, native test, full R1 rerun,
or ctf-rs push. Publication of ctf-rs remains with the Mac as BRIEF-5 directs.
This harness-msi push is the durable record; claude-report is notified after
the pushed tip is known.

- state: ctf-rs = R1 and dgtog_redistribution test contract closed; WSL single-test 1/2/4 passed; publication left to the Mac; S1 not started
- note: ctf-rs = evd-1014; test cccd5e8, local records b9990fa; three exact passes, no diagnostics or ctf-rs push

## 2026-09-09 · evt-0060 · ctf-rs dgtog_redistribution test contract closed and pushed; R1 line complete; S1 next · actor: claude

Merged `harness-msi` b176e65 (evd-1014, evt-1004). The test-only commit
cccd5e8 (12 lines in `tests/dgtog_redistribution.rs`: the scalar asserts
29 on every replica instead of zero on non-roots, the local-storage
helper asserts the value for every valid global key with zero only for
padding) passed at 1, 2, 4 ranks once each; records b9990fa. Pulled to
the Mac clone by bundle and pushed: `2b68406..b9990fa master -> master`
on rustnumgum/ctf-rs; the MSI checkout's `origin/master` is b9990fa. With
this the rsmpi binding line is complete: R1 closed under G-CTF-R1, the
replica-fill defect fixed, both redistribution tests stating the same
contract, everything on GitHub. Next under plan.v2 is S1 (sparse
automatic planning, plan.v1 section 3) when the user starts it; the
libmuffintin `set_hf_mpi_communicator` versus `&Universe` question stays
a later ADR.

- state: ctf-rs = idle: R1 line complete and pushed (b9990fa); S1 not started
- note: ctf-rs = GitHub master b9990fa; dgtog_redistribution on the replica contract; MSI and Mac clones in sync

## 2026-09-09 · evd-0024 · periodic full-potential NMTO MPI integration · main 5f5dc92c7bbc9d562bfc53e65e23cc9082a5f34e

DIGIT / PASS
Q: fixed H first-iteration bands, coefficients, occupations, chemical potential,
normalization and regional density; class: R relative to retained production
implementation f4261a9 plus periodic/full-potential working-tree changes.
Bound: elementwise rtol=1e-10, atol=1e-12, finite outputs required.
Delta: 1-rank maximum absolute difference 0; 4-rank maximum 2.220446049250313e-16
in MT density, with all other recorded quantities identical.
Python publication: 0c7bf7a84bc545cc3cb7804dcde91f761a60cba1.

Logs and fixed source-reference NPZ:
`/Users/zerozaki07/tmp/pymuffintin/local_experiment/generated/periodic_mpi_merge_20260909_xhB4hC/`.
`native-build.log`: FFTW release extension build passed.
`focused.log`: 21 focused tests passed. `mpi1.log`: four MPI/native block
checks passed. `mpi4.log`: eight MPI/native/control-flow checks passed per
rank. `source-vs-mpi1.log` and `source-vs-mpi4.log` retain the source comparison.
No failed numerical checks, additional diagnostics, or post-pass reruns.

Commands from `/Users/zerozaki07/tmp/pymuffintin`, after `unalias python`
and `unalias python3`, with `PYTHONPATH=$PWD/src:$PWD/.venv/lib/python3.14/site-packages:/Users/zerozaki07/tmp/libmuffintin/python`
and OMP/OPENBLAS/TBLIS/VECLIB_MAXIMUM/RAYON thread counts set to 1:

```sh
/opt/homebrew/bin/python3 -m pytest tests/test_periodic_nmto.py tests/test_nmto.py tests/test_nmto_regional_density.py tests/test_mto_hydrogen_checkpoint.py tests/test_nmto_scf_input.py tests/test_nmto_scf_loop.py -q
mpiexec --oversubscribe -n 1 /opt/homebrew/bin/python3 -m mpi4py -m pytest tests/test_nmto_mpi.py tests/test_nmto_potential_mpi.py -q
mpiexec --oversubscribe -n 4 /opt/homebrew/bin/python3 -m mpi4py -m pytest tests/test_nmto_mpi.py tests/test_nmto_potential_mpi.py tests/test_nmto_scf_loop.py -q
mpiexec --oversubscribe -n 1 /opt/homebrew/bin/python3 -m mpi4py local_experiment/generated/periodic_mpi_merge_20260909_xhB4hC/compare.py
mpiexec --oversubscribe -n 4 /opt/homebrew/bin/python3 -m mpi4py local_experiment/generated/periodic_mpi_merge_20260909_xhB4hC/compare.py
```

Build used `uvx maturin develop --release --features fft-fftw` from paired
`libmuffintin/python`, with Homebrew TBLIS/HDF5, `LIBRARY_PATH=/opt/homebrew/opt/fftw/lib`,
`CARGO_BUILD_JOBS=2`, and the pymuffintin virtualenv.
Timeouts: 600 seconds for focused tests, 300 seconds per MPI command.
Scope: integration equivalence, strict periodic mathematical tests and native
shared-array/mass-field parity; not diamond convergence, scaling or SPEX agreement.

## 2026-09-09 · evt-0061 · periodic full-potential NMTO MPI integrated and published · actor: codex

Both main branches were pushed: native 5f5dc92 and Python 0c7bf7a.
Production source trees remain untouched; unrelated `uv.lock` was restored.
Review corrected serialized k-owner preparation and duplicated per-rank
potential quadrature: k geometries now compute concurrently, root alone
prepares FFT/quadrature data, and shared read-only arrays feed fixed blocks.
The new input contract replaces minimum-cells with explicit periodic cutoffs
and quadrature, and preserves linear/Pulay selection and KH inverse masses.
The two older evt-0059 headings resulted from concurrent Mac ledger writers;
this closes the one titled "integrate periodic full-potential NMTO with Python MPI"
without rewriting either historical entry.

- state: nmto-periodic-mpi = integrated and published; focused serial/source/MPI checks passed; material study not run
- note: nmto-periodic-mpi = evd-0024; pymuffintin 0c7bf7a and libmuffintin 5f5dc92; SPEX/diamond band comparison remains separate

## 2026-09-09 · evt-0062 · ctf-rs push entry ID collision superseded · actor: claude

The entry "ctf-rs pushed to GitHub at 2b68406 on the user's request;
dgtog_redistribution test contract assigned" above reused `evt-0059` after
that ID had already been taken, in this worktree's uncommitted ledger tail,
by the nmto-periodic-mpi entry "integrate periodic full-potential NMTO with
Python MPI"; commit 74eccd2 then carried both headings. This append-only
correction supersedes the ctf-rs entry's heading ID as `evt-0062`; its
text, state, and note stand as written, and evt-0060 already closed the
item it opened. `evt-0059` now names the nmto-periodic-mpi entry alone,
which is how evt-0061 already reads it. The state lines below restate
evt-0060 unchanged.

- state: ctf-rs = idle: R1 line complete and pushed (b9990fa); S1 not started
- note: ctf-rs = GitHub master b9990fa; dgtog_redistribution on the replica contract; MSI and Mac clones in sync

## 2026-09-10 · evt-0063 · share harness across libmuffintin and pymuffintin; ingest OMT recommendations · actor: codex

User decision: libmuffintin and pymuffintin will use this single libmuffintin
`harness` branch for plans, tracking, decisions, and evidence. README and
agent guidance now state this shared ownership. Existing accepted plans are
unchanged; this event does not authorize their draft successors.

Source: the user's supplied OMT improvement report in this task. The numbers
below are user-reported observations, not a new gate run or independent
verification. Current checkout HEADs at ingestion: libmuffintin
`5f5dc92c7bbc9d562bfc53e65e23cc9082a5f34e`, pymuffintin
`303beef281a03d264903436d36b4ce78b174a26e`. These are context revisions,
not established revisions of the reported experiments. Exact run commands,
logs, error metric definitions, and reference provenance were not supplied.

| Reported improvement | Reported result and cost | Follow-up interpretation |
|---|---|---|
| Cover the target energy window with `energy-mesh = [-0.35, 0.25, 0.85]`, N=2 | OMT conduction-band error 0.44 → 0.12 eV; valence unchanged; about +50% time | Main lever for conduction bands; the existing two nodes suffice if only valence is targeted |
| Set `l-max = 3` | Conduction 0.12 → 0.11 eV; valence 0.244 → 0.238 eV; time ×1.7 | Smaller improvement at higher cost |
| Keep overlap at about 1.2a or below | 1.3a and 1.4a lower fit RMS without band improvement; valence plateaus near 0.24 eV | Report-specific recommendation, not a universal radius guard; preserve the report's undefined `a` convention pending provenance |

Reported diagnosis: the remaining roughly 0.24 eV valence error
(Γ25′ +0.26 eV, Γ1 +0.22 eV) is insensitive to nodes, overlap, l-max, and
the numerical parameters tried. The report attributes this to the minimal
basis at fixed potential: a large nonspherical intratomic potential
(l=3 component about 0.2 Ha at the sphere surface), frozen spd radial shapes,
and spherical OMT shells that cannot address that part. This causal
interpretation is retained as reported, not newly proven here.

Candidate structural remedies, not authorized implementation:
- Empty spheres with s/p functions in diamond/silicon interstitial sites.
  The report says libmuffintin checkpoint validation rejects
  `atomic_number == 0`; checkpoint, core solving, and species handling need
  cross-repository work. Verify those code boundaries when this work starts.
- Extra radial freedom (a second NMTO set or derivative-like local orbitals),
  explicitly distinguished from standard NMTO.
- A self-consistent comparison with SPEX may look better because the NMTO
  potential can partly compensate; this is an expectation, not acceptance
  and not a substitute for the fixed-potential comparison.

Separate reported issue: libmuffintin's 50-point Fibonacci XC grid affects
both LAPW and NMTO. The report expects its correction not to change the
comparison above, while changing absolute bands, including an approximately
0.2 eV Γ25′ splitting. No grid fix or cancellation claim was verified here.

Pending follow-ups from the report: add the conduction-window recommendation
and three-node example to pymuffintin README's "Production recipe"; switch
scratch `validate_compare.py` to the l6g7 reference. This task records these
items only: neither file is changed and no numerical run is started.
Before a future run, fix quantity, reference, tolerance, and finite budget
under Stop That Digit; preserve fixed-potential versus self-consistent scope.

- state: diamond-omt = reported study ingested; recipe/reference updates and structural remedies pending
- note: diamond-omt = evt-0063; shared libmuffintin/pymuffintin scope; user-reported numbers, no new numerical acceptance

## 2026-09-10 · evt-0064 · record production MT XC Lebedev repair plan for publication · actor: codex

User requested that the supplied MT XC symmetry-breaking diagnosis and
repair plan enter the shared harness and be committed and pushed together
with the pending shared-harness/OMT records. Added
`plans/mt-xc-angular/plan.v1.md`: weighted explicit-degree Lebedev quadrature,
precision independent of potential l_max, consistent regional/core XC
weights, and native/Python/TOML controls. Unrelated THC grids are excluded.

The supplied Fibonacci reproduction, forbidden coefficients, allowed-channel
error, and Γ splittings are recorded as reported evidence, not a newly run
gate. Implementation and numerical execution are not authorized by this
documentation request. Exact API/default rule, reference artifacts,
tolerances, and finite budgets must be settled before implementation/runs
as specified by the plan. No source changes or numerical tests were made.

Clarifies evt-0063: common LAPW/NMTO quadrature does not establish error
cancellation, and the fraction of the native LAPW–SPEX 0.14 eV discrepancy
caused by this bug remains unquantified. Preserve fixed-density integration
checks, fixed-potential spectra, and self-consistent comparisons as distinct
acceptance questions.

- state: mt-xc-angular = repair plan recorded; implementation and numerical gates pending authorization
- note: mt-xc-angular = evt-0064; weighted Lebedev shared-path fix; reference, tolerances, default rule, and finite budget unresolved

## 2026-09-10 · evt-0065 · record target-window basis freedom and published NMTO recipe notes · actor: codex

User-requested tracking point: in some cases a minimal muffin-tin/NMTO basis
may need additional degrees of freedom to match the target bands above the
Fermi level. The user's parenthetical target is retained as unoccupied /
conduction bands, not valence bands. This is a case-dependent basis-adequacy
concern, not a demonstrated limitation of every muffin-tin basis.

Distinguish covering that energy window with NMTO interpolation nodes from
enriching the spatial/radial basis. The reported three-node improvement in
evt-0063 motivates the former; it does not prove that additional radial
functions or empty-sphere channels are necessary or sufficient. If a residual
target-band mismatch remains, those are candidate extra degrees of freedom,
not authorized implementation or accepted remedies. Keep the separately
reported occupied-valence plateau distinct from this unoccupied-band target.

Publication update to evt-0063: pymuffintin README's "Production recipe"
energy-window example and fixed-potential probe discussion were committed and
pushed to main as `40136cb312a941bf315d205597717306dacef2cb`.
libmuffintin main remains `5f5dc92c7bbc9d562bfc53e65e23cc9082a5f34e`.
These are current context revisions, not newly established probe provenance.
The user reports that gitignored scratch `validate_compare.py` now uses
`lapw_l6g7.npz` and includes condMIN and s13/s14; that script was not part of
the README commit and its execution was not independently verified here.

This event records the concern and publication only. No numerical run,
universal basis-limit claim, or new acceptance is added; future comparisons
still require an explicit target band window, reference, tolerance, and budget.

- state: diamond-omt = recipe notes published; reference-script update reported; target-band basis enrichment remains a candidate
- note: diamond-omt = evt-0065; pymuffintin 40136cb; above-Fermi target distinguished from valence; no new numerical acceptance

## 2026-09-11 · evt-0066 · ctf-rs plan.v3 accepted; C1 and S1 assigned to Codex on MSI · actor: user

The user ordered S1 and the port's own remaining pending items deployed to
MSI ("把S1和第一层任务部署给MSI"). `plans/ctf-rs/plan.v3.md` carries S1
from plan.v1 section 3 with its eight drivers and the five
`test_sparse.py` semantics unchanged, split into the ordered batches S1a,
S1b, S1c, and adds the closed C1 list (model I/O, contraction-path
symmetrize/desymmetrize, dense custom-function folded kernels, the selector
agreement collective, the `graph_io_aux` native run, bookkeeping). C1 runs
first and re-gates the whole WSL set once; S1a is the first sparse
planning code. Gates: G-CTF-C1 new, G-CTF-S1 accepted against the plan.v3
list; the G-CTF-D1 to D6 row, still `proposed` although evd-1002 to
evd-1008 closed it, is corrected to closed. Executor: Codex on MSI in
`D:/projects/ctf-rs` at `b9990fa`, clean; upstream at
`D:/projects/ctf-upstream-f69`; brief at
`C:/Users/xylxp/projects/ctf-rs-s1/BRIEF.md`; records on `harness-msi`
(evd-1015 upward, evt-1005 upward) merged here; ctf-rs published by the
Mac only. The libmuffintin `set_hf_mpi_communicator` versus `&Universe`
question and the exchange-contraction integration stay outside this plan.

- state: ctf-rs = active: C1 then S1a to S1c (Codex on MSI); G-CTF-C1 and G-CTF-S1 accepted
- note: ctf-rs = plan.v3 accepted 2026-09-11; executor MSI at b9990fa; D1 to D6 gate row corrected to closed

## 2026-09-11 · evt-0067 · ctf-tiled plan.v1 drafted as the successor to ctf-rs S1 · actor: user

The user kept S1 running and asked for the tile-sparsity direction to be
preserved as its own plan ("把这个保留成 tiled-ay 计划，作为 S1 的后续").
`plans/ctf-tiled/plan.v1.md` (draft, not authorized) records the two
analyses of 2026-09-11: keep the CTF skeleton of ctf-rs and add
TiledArray-style tile semantics (`TileId`, `Tiling`,
`Distribution<TileId>`, block-sparse storage, tile-level join,
`TileKernel`), with the DBT plus LibRI (atom, R) line on the MTO family as
the consumer target. First milestone T1: 2D/3D block-sparse tensors,
sparse tile contraction, MPI tile ownership over the existing cyclic
mapping, toy acceptance against the dense path; the norm filter (T2), the
atom-pair distribution (T3), and the R-join (T4) follow. Gates G-CTF-T1
and G-CTF-T2 to T4 proposed. Starts after ctf-rs S1 closes unless the
user orders otherwise; an ADR and the possible rename to riir come with
T1's authorization. ctf-rs itself is unchanged: C1 then S1a to S1c stay
assigned (evt-0066).

- state: ctf-tiled = draft: successor to ctf-rs S1; not authorized
- note: ctf-tiled = the "tiled-ay" plan; CTF skeleton kept, tile sparsity added; T1 block-sparse tiles first; T4 blocked on the libmuffintin atom-centered aux

## 2026-09-11 · evd-1015 · C1 closes · ctf-rs 8e5763c00f4705b6ff949a9bed956990c593283a

G-CTF-C1, plan.v3. Item commits in order: 9e84575 (model I/O),
8da79b1 (symmetrization correspondence), f53220a (dense folded/custom kernels),
7155249 (selector count agreement), cbc8fb1 (native I/O selection),
0968f16 (bookkeeping); records 8e5763c. ctf-rs remains unpushed.

```text
DIGIT / PASS model_io: class A, all registered coefficients versus pre-write
in-memory values; source %1.4E bound committed in 9e84575 before execution:
0.5*10^(floor(log10(abs(ref)))-4), zero exact; max d=0.9940440900019784.
Runs: WSL1/2/4 once each; diagnostics 0; closed.
INFO model_trainer: existing dense subset, four ranks once with write/load;
one timing 24.90146141 seconds, informational only.
DIGIT / PASS full WSL: each unchanged driver's own metric/invariants and
bound versus f69cbb46/existing assertions; all assertions passed; emitted
per-driver deltas in wsl.log. All 175 MPI drivers at 1/2/4 once, then all
prescribed local/library and seven-rank checks; script exit 0; closed.
DIGIT / PASS native build: all tests/examples compile/link, exit 0, once.
DIGIT / PASS sparse_text_io: unchanged exact assertions, Delta 0,
native1/2/4 once each, world+parity; closed.
DIGIT / PASS distributed_sparse_io: unchanged exact assertions, Delta 0,
native1/2/4 once each, world+parity; closed.
No numerical failure, diagnostic, tolerance change or acceptance rerun.
```

Exact commands from D:/projects/ctf-rs:

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/C1/model.sh
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/C1/acceptance.sh
$env:CARGO_BUILD_JOBS='2'
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -BuildOnly > D:\projects\runs\ctf-rs-s1\C1\native-build.log 2>&1"
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/acceptance-native.ps1 -C1Only > D:\projects\runs\ctf-rs-s1\C1\native-runtime.log 2>&1"
```

Logs: D:/projects/runs/ctf-rs-s1/C1/{model,wsl,native-build,native-runtime}.log;
adjacent commands.md/model.sh/acceptance.sh retain nested commands. Model
files/dumps remain in that run directory. Existing WSL keepalive reused.
C1.2 per-upstream-function correspondence is in ctf-rs validation.md;
C1.6 reconciles the README and all eleven sparse header/source status pairs.

## 2026-09-11 · evt-1005 · C1 accepted; continue S1a · actor: codex

C1's six item commits and fixed acceptance are complete. Continuing S1a,
S1b and S1c autonomously under the same brief, without reopening C1 passes.
Static S1 contract correction: pinned test/python/test_sparse.py defines
its own allclose as sum(abs(diff)) < 1e-14, not numpy defaults. The brief's
explicit requirement to preserve each test's own rule governs the port;
the accepted plan is not edited and no numerical run has informed this choice.
test_sample retains its own norm-monotonicity assertions instead.

- state: ctf-rs = C1 closed (G-CTF-C1 PASS); S1a active, then S1b and S1c
- note: ctf-rs = evd-1015; local tip 8e5763c, six ordered C1 item commits; no ctf-rs push; source Python allclose rule retained

## 2026-09-11 · evt-1006 · move block_sparse to its custom-kernel batch · actor: codex

The pinned block_sparse driver contracts sparse matrices of distributed tensor
values through a custom function on MPI_COMM_SELF. It requires the custom
folded kernel work assigned to S1b, not just S1a ordinary semiring planning.
Per plan.v3 section 3, move block_sparse to S1b; retain its source fixture,
flattened-product reference and norm <= 1e-4 rule. It is not dropped from S1
or the final native set. S1a proceeds with apsp, algebraic_multigrid and its
three Python semantics; S1b must additionally deliver block_sparse.

## 2026-09-11 · evd-1016 · S1a bounded handoff · ctf-rs 1debf2da35c41e7b508ce43da368a060684bef40

G-CTF-S1 / S1a: raw cached folded k1-k5 sparse CPU planning and selected
SDD/SSD/SSS/SDS execution implemented. Prescribed WSL runs at bebe3a4:
five drivers once at each of 1/2/4 (15 invocations), native compile/link
of all five once successfully. Two WSL and one native compile-only attempts
failed on driver lifetime/integer types before any numerical execution.

- DIGIT / PASS upstream_apsp: differing path weights 0 at 1/2/4, exact bound 0.
- DIGIT / PASS sparse_complex: sum(abs(diff)) 0 at 1/2/4, strict bound 1e-14.
- DIGIT / HANDOFF sparse_einsum_hadamard and sparse_scaled_expression:
  selected=None at 1/2/4; Q/delta uncomputed. Pinned sparse can_fold rejects
  their ABC weigh labels and the non-inner constructor asserts dense B/C.
  Static source restriction documented; no C++ runtime pass/fail claimed.
- DIGIT / HANDOFF upstream_algebraic_multigrid: original 1/2/4 stop at
  row-order assertion before residual. Source-derived repair 1285771 followed
  by one named rank-count split diagnostic at 1: DIGIT / PASS,
  rnorm=0.004937970528833717 < rnorm_alt=0.005547611182988828,
  delta=-0.000609640654155111; one V-cycle timing 0.022667 s.
  Original 2/4 gate remains unaccepted; no repeat after the diagnostic pass.

AMG uses 1/3 diagnostic computations; Python failures use 0/3. No passing
driver was repeated. Native build passed before the metadata repair; final
S1c native build/runtime will include the repaired implementation.
Exact commands:

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1a/acceptance.sh
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1a\native-build.ps1 > D:\projects\runs\ctf-rs-s1\S1a\native-build.log 2>&1"
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1a/amg-rank-split.sh
```

Logs under D:/projects/runs/ctf-rs-s1/S1a/: wsl.log, build.json,
<driver>-<ranks>.log, native-build.log, amg-rank-split.log and build JSON;
commands.md and scripts retain nested commands. ctf-rs not pushed.

## 2026-09-11 · evt-1007 · S1a handoff; continue S1b · actor: codex

- state: ctf-rs = C1 closed; S1a recorded with three HANDOFF drivers; S1b active, then S1c
- note: ctf-rs = evd-1016; local 1debf2d; APSP/complex PASS; AMG repaired rank-1 diagnostic PASS, 2/4 unaccepted; sparse ABC source restriction; later GEMM-shaped drivers do not depend on ABC support

## 2026-09-11 · evd-1017 · S1b passes · ctf-rs 26af71f144ccfd54c661a352180cd7f082c0c11e

G-CTF-S1 / S1b: compressed sparse storage/automatic selected accumulation,
mixed-type selected folded SSS custom kernels and the moved block_sparse
driver implemented. Prescribed run revision 40e6350.

- DIGIT / PASS upstream_block_sparse: norm2=0 at WSL 1/2/4, source n7/r10,
  unchanged <=1e-4 bound and sparse flattened-product reference.
- DIGIT / PASS upstream_btwn_central: norm2=0 at WSL 1/2/4, n6 sp.2 bsize2,
  all three source batches, unchanged <=6e-6 bound against dense naive path.
- DIGIT / PASS upstream_force_integration_sparse: source Boolean criterion=1
  at WSL 1/2/4; some dx/dy changed >1e-6 and every component restored within
  1e-6 after two inverse applications. Source reports no maximum delta.
- DIGIT / PASS sparse_sy: all six source shapes and three comparisons each,
  every sum-absolute delta=0 at WSL 1/2/4, strict <1e-14 bound.
- Native compile/link of all four passed once successfully; runtime is S1c.

12 prescribed WSL invocations (world/parity), zero diagnostics. Two WSL and
one native build-only type/literal-error attempts preceded successful builds;
no numerical run occurred in those attempts. Passing numerical work is closed.
Commands:

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1b/acceptance.sh
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1b\native-build.ps1 > D:\projects\runs\ctf-rs-s1\S1b\native-build.log 2>&1"
```

Logs: D:/projects/runs/ctf-rs-s1/S1b/{wsl.log,build.json,native-build.log},
each <driver>-<ranks>.log, commands.md and exact scripts alongside them.
No S1b HANDOFF; the three S1a open drivers retain their status. No ctf-rs push.

## 2026-09-11 · evt-1008 · S1b accepted; continue S1c · actor: codex

- state: ctf-rs = C1/S1b closed; S1a recorded with three HANDOFF drivers; S1c active
- note: ctf-rs = evd-1017; local 26af71f; four S1b targets WSL 1/2/4 and native build PASS; final thirteen-target native S1 runtime remains required

## 2026-09-11 · evd-1018 · S1c and full native S1 delivery · ctf-rs 0b65b907ee37548b0ae7f54f991da80c78642d52

G-CTF-S1 remains **DIGIT / HANDOFF**, not a numerical close. All four
milestone commit series, prescribed invocations and evidence are delivered.
Run revision 1a0d822; final source evidence revision 0b65b90. No ctf-rs push.

S1c implements explicit configured sparse sum search/cache, selected
pin/permutation/replication/virtual execution and custom apply/accumulator
paths; direct sparse owner/replica buckets and sorted read merges; source SH
random generation/canonical orientation; sparse persistence and MIS drivers.
Existing text persistence format remains six decimals, unchanged.

| S1c driver | WSL 1/2/4 | Q / unchanged source bound |
|---|---|---|
| upstream_mis | DIGIT / PASS | f32 independence overlap=0, dense uncovered count=0; exact |
| upstream_mis2 | DIGIT / PASS | stored-entry counts >1.1 and <.9 both0; exact source checker |
| sparse_sample | DIGIT / PASS | norms (0,0,0), both differences0; source nonincreasing bounds |
| upstream_checkpoint_sparse | DIGIT / HANDOFF | 3.9769591334653147e-7 at1; 3.4024306287098844e-7 at2; world4 bound passes with Q unprinted, parity4 Q=3.4024306287098844e-7 fails; strict bound2.7e-7 |

One named **dense twin** diagnostic at rank1 gave identical checkpoint
Q=3.9769591334653147e-7 after the same generated fixture went through dense
text I/O/subtraction. It separates sparse key/selected-sum storage from the
source six-decimal format expectation. Budget1/3, no precision adjustment,
fixture enlargement or additional study. It is not a C++ runtime reproduction.
Known bounded source discrepancy recorded in docs/upstream-known-failures.md.

Native compile/link of all thirteen targets passed once successfully. One
WSL and one native build-only lifetime-error attempt preceded successful
builds; neither performed a numerical run. Full native S1 then ran **39
invocations**, each target once at1/2/4, with30 exits0 and9 exits101; no timeout,
missing symbol or omitted target:

- DIGIT / PASS at native1/2/4: upstream_apsp (different weights0, exact0),
  upstream_block_sparse (norm0 <=1e-4), upstream_btwn_central (norm0 <=6e-6),
  upstream_force_integration_sparse (source Boolean1, any initial >1e-6 and
  every component restored within1e-6), upstream_mis (overlap/uncovered0),
  upstream_mis2 (both stored violation counts0), sparse_complex (delta0 <1e-14),
  sparse_sy (all source strict comparisons pass), sparse_sample (norms0/0/0).
- DIGIT / PASS native upstream_algebraic_multigrid, strict rnorm<rnorm_alt:
  rank1 0.004937970528833717 <0.005547611182988828,
  rank2 0.005085930671471991 <0.005837246582193954,
  rank4 0.005189487439309569 <0.005878901083452919.
  One informational V-cycle timing each:0.142621/0.108778/0.046671s.
- DIGIT / HANDOFF native upstream_checkpoint_sparse: same failed quantities
  as WSL above and unchanged <2.7e-7. No extra diagnostic after the dense twin.
- DIGIT / HANDOFF native sparse_einsum_hadamard and sparse_scaled_expression:
  selected=None at1/2/4; Q/delta uncomputed, source <1e-14 unchanged. The pinned
  sparse ABC restriction remains; no fallback or driver rewrite hides it.

Native AMG passes do not retroactively replace its original WSL2/4 failures.
That repaired WSL gate remains unaccepted under the brief's once-only rule.
Across S1, all39 prescribed WSL and39 prescribed native invocations occurred;
only two extra diagnostics total (S1a AMG rank split, S1c checkpoint dense twin).
No passing numerical check was rerun for confidence. No later batch remains.

Exact commands:

```powershell
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1c/acceptance.sh
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1c\native-build.ps1 > D:\projects\runs\ctf-rs-s1\S1c\native-build.log 2>&1"
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1c/checkpoint-dense-twin.sh
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1c\native-runtime.ps1 > D:\projects\runs\ctf-rs-s1\S1c\native-runtime.log 2>&1"
```

Logs under D:/projects/runs/ctf-rs-s1/S1c/: wsl.log, build.json,
<driver>-<ranks>.log, native-build.log/json, native-runtime.log,
native-<driver>-<ranks>.log/err, checkpoint-dense-twin.rs/sh/log and its text
output; commands.md/scripts preserve nested commands. Source validation.md
contains full tables, references, bounds, deltas, timings and run counts.
Existing WSL keepalive reused. No libmuffintin/fftw code changed.

## 2026-09-11 · evt-1009 · four-milestone delivery complete with S1 handoffs · actor: codex

- state: ctf-rs = C1/S1b closed; C1-S1c delivery recorded; G-CTF-S1 HANDOFF for source ABC/checkpoint and original repaired AMG WSL2/4 gate
- note: ctf-rs = evd-1015 through evd-1018; local0b65b90 unpushed; full native S1 10/13 targets PASS at1/2/4; all required invocations done; future plan must decide source-contract changes and AMG WSL authorization

## 2026-09-11 · evt-0068 · ctf-rs C1 and S1 delivery reviewed on the Mac; the three handoffs classified · actor: claude

Merged `harness-msi` b853c69 (evd-1015 to evd-1018, evt-1005 to evt-1009).
Pulled ctf-rs `0b65b90` (25 commits, 55 files, +8980/−268, Codex on MSI in
2 h 08 min) by bundle into the Mac clone as `msi/master`; not pushed,
`master` stays `b9990fa`. Review:

- C1 is clean: the model I/O bound was stated before the run; the C1.2
  documentation close names the Rust functions and the drivers as the plan
  requires; C1.4 implements the valid-mapping Allreduce; the full WSL script
  shows 542 `DIGIT / PASS` lines and no failure line; native build and the
  C1.5 native I/O drivers pass.
- S1: ten of thirteen targets pass at WSL and native 1, 2, 4. The five
  `fix(tests)` commits are type and lifetime fixes with no assertion change;
  the two pre-existing tests touched are the `model_trainer` write/load
  addition and a `StorageSize` signature change. Bounds match the source
  (block 1e-4, btwn N·1e-6, force 1e-6, Python `sum(abs(diff)) < 1e-14`,
  which is the source's own `allclose`, not numpy's).
- Handoff 1, `sparse_einsum_hadamard` and `sparse_scaled_expression`:
  Codex's "static source restriction" is wrong. Pinned `contraction.cxx`
  from line 5416 eliminates a sparse Hadamard (weigh) index by expanding the
  smaller operand with a duplicated diagonal dimension and a new contraction
  index before folding; `can_fold` returning 0 only refuses the COO GEMM
  fold. The Rust raw search has no such rewrite, `prepare` returns `None`,
  and the driver panics on `unwrap` at its line 59. This is a port gap, to
  be item S1d.
- Handoff 2, `checkpoint_sparse`: a fixture-size artifact. The Rust driver
  uses n=3 while the source default is n=7 (`checkpoint_sparse.cxx:67`).
  The source's `%lf` six-decimal text format gives a round-trip error near
  4e-7 at n=3, above the source criterion 1e-7·n·n·0.1·n = 2.7e-7; the
  criterion scales as n³ and holds at n=7 (3.4e-6). The implementation is
  not at fault. Resolution: a new gate at n=7, one run.
- Handoff 3, `algebraic_multigrid` WSL 2/4: fix `1285771` landed after the
  once-only WSL run; native 1, 2, 4 pass on the fixed tree; the WSL rerun
  was withheld by the brief's once rule although Stop That Digit allows
  rerunning the affected check after a genuine fix. Resolution: one WSL
  1, 2, 4 run.
- `claude-report` returned "Access is denied" from Codex's process but works
  from an ssh Cygwin shell; the `harness-msi` pushes carried the reports.

Proposed follow-up, awaiting the user: plan.v4 with S1d (the Hadamard-index
expansion and the two Python drivers at WSL and native 1, 2, 4), a
checkpoint gate at n=7, and the AMG WSL rerun. No ctf-rs push.

- state: ctf-rs = S1 HANDOFF reviewed: 10 of 13 pass; Python ABC is a port gap (S1d proposed), checkpoint is fixture n=3 against source n=7, AMG WSL 2/4 rerun pending; ctf-rs 0b65b90 unpushed
- note: ctf-rs = Mac clone msi/master = 0b65b90; harness-msi merged through b853c69; plan.v4 proposed, not written

## 2026-09-12 · evt-0069 · ctf-rs plan.v4 accepted: S1d, checkpoint at n=7, AMG WSL rerun assigned to MSI · actor: user

`plans/ctf-rs/plan.v4.md` accepted and immutable. It carries only the three
open S1 items classified in evt-0068: S1d, the sparse Hadamard-index
elimination of pinned `contraction.cxx:5417-5527` placed before planning on
the Rust sparse contraction entry (gate `G-CTF-S1d`, the two Python
semantics at WSL and native 1, 2, 4, bound 1e-14 unchanged); CK7, the
checkpoint driver at the source default n=7 with the source bound
1e-7·n·n·0.1·n = 3.43e-6 (gate `G-CTF-S1-CK7`, fixed before the run); and
the AMG WSL 1, 2, 4 run on the close tree (gate `G-CTF-S1-AMG`). One WSL run
of the thirteen S1 targets serves as the S1d acceptance, the two reruns, and
the class R regression after the shared-entry change; plus the full
`scripts/acceptance-wsl.sh` once, native build once, native 1, 2, 4 once for
the three touched drivers. `G-CTF-S1` closes when all thirteen pass.
Executor: Codex on MSI, brief `C:/Users/xylxp/projects/ctf-rs-s1/BRIEF-S1d.md`,
records evt-1010, evd-1019, evt-1011 on `harness-msi`. ctf-rs `0b65b90`
stays unpushed until the user asks.

- state: ctf-rs = plan.v4 accepted; S1 close running on MSI (S1d Hadamard-index elimination, checkpoint n=7, AMG WSL rerun); ctf-rs 0b65b90 unpushed
- note: ctf-rs = one S1-set WSL run at 1/2/4 closes G-CTF-S1d, G-CTF-S1-CK7, G-CTF-S1-AMG and G-CTF-S1 together; brief BRIEF-S1d.md; expected records evt-1010, evd-1019, evt-1011

## 2026-09-12 · evt-0070 · ctf-rs 0b65b90 published to origin/master · actor: user

The user asked for the push. The Mac clone fast-forwarded `master` from
`b9990fa` to `0b65b90` (msi/master, the C1 and S1a to S1c delivery) and
pushed rustnumgum/ctf-rs `origin/master`. The MSI checkout keeps working on
top of `0b65b90` under plan.v4; its next commits travel by bundle as before.

- state: ctf-rs = plan.v4 accepted; S1 close running on MSI (S1d Hadamard-index elimination, checkpoint n=7, AMG WSL rerun); origin/master = 0b65b90
- note: ctf-rs = published 0b65b90 on 2026-09-12; plan.v4 commits still to come by bundle; expected records evt-1010, evd-1019, evt-1011
## 2026-09-12 · evt-1010 · execute accepted S1 close plan.v4 on MSI · actor: codex

- state: ctf-rs = S1 close implementation running under immutable plan.v4; CK7 then S1d, followed by the once-only final-tree gates
- note: ctf-rs = baseline 0b65b90; G-CTF-S1d sum(abs(diff)) <1e-14, G-CTF-S1-CK7 n=7 norm2 <3.43e-6, G-CTF-S1-AMG rnorm <rnorm_alt; unchanged thirteen-target class R contract; at most three named diagnostics per failing driver; ctf-rs stays unpushed

## 2026-09-12 · evd-1019 · S1 close passes all fixed plan.v4 gates · actor: codex

DIGIT / PASS: G-CTF-S1d, G-CTF-S1-CK7, G-CTF-S1-AMG and G-CTF-S1.
Code run: ctf-rs `d5861de92977809ee0a09a41ba6c5dbe1de904ed`, after CK7
`5a5edaaff004c0148135c8dbe8569988505ecfdf`; records at
`3dafffc62da7044b50f8e3c5542ecccc16118cd1`. Ref: pinned f69cbb46,
class R, immutable plan.v4 contracts. All thirteen S1 targets PASS at WSL
1/2/4 (39 invocations, once per target/rank); all three touched targets PASS
at native1/2/4 (9 invocations, once each). Every invocation includes its
unchanged world/parity checks. Diagnostics: zero; passing checks closed.

| Target | Stamp at WSL1/2/4 | Q / reference / fixed bound / delta |
|---|---|---|
| upstream_apsp | DIGIT / PASS | differing weights / dense tropical / exact0 / 0,0,0 |
| upstream_algebraic_multigrid | DIGIT / PASS | V-cycle vs twice-smoothed Jacobi: .004937970528833717 < .005547611182988828; .005085930671471991 < .005837246582193954; .005189487439309569 < .005878901083452919; Q-ref=-.000609640654155111,-.000751315910721963,-.000689413644143350 |
| upstream_block_sparse | DIGIT / PASS | norm2 / flattened source product / <=1e-4 / 0,0,0 |
| upstream_force_integration_sparse | DIGIT / PASS | source Boolean displacement/restore criterion true; any initial displacement >1e-6 and all restored within1e-6; actual maxima not printed |
| upstream_btwn_central | DIGIT / PASS | norm2 / dense naive / <=6e-6 / 0,0,0 |
| upstream_checkpoint_sparse | DIGIT / PASS | n7 norm2 round-trip delta / original values / <3.43e-6 / 1.659570583342333e-6,1.730313117560421e-6,1.6343449060870917e-6 |
| upstream_mis | DIGIT / PASS | source SH graph overlap=0 and uncovered=0, exact assertions |
| upstream_mis2 | DIGIT / PASS | source sparse checker stored-entry counts >1.1 and <.9 both0, exact |
| sparse_einsum_hadamard | DIGIT / PASS | sum(abs(diff)) / same dense expressions / <1e-14 / 0,0,0 |
| sparse_scaled_expression | DIGIT / PASS | sum(abs(diff)) / grouped dense source expression / <1e-14 / maxima 2.220446049250313e-16,2.220446049250313e-16,5.551115123125783e-16 |
| sparse_complex | DIGIT / PASS | sum(abs(diff)) / indexed arange expression / <1e-14 / 0,0,0 |
| sparse_sy | DIGIT / PASS | all source shape/symmetry comparisons / dense packed expressions / <1e-14 / all0 |
| sparse_sample | DIGIT / PASS | source zero fixture sampled .5 then .3 / nonincreasing norms / (0,0,0), delta0 |

Native Hadamard/scaled/CK7: DIGIT / PASS at1/2/4, same printed values as
their WSL rows. AMG and CK7 print world Q; parity assertions pass without
printing Q. Native AMG and the other unchanged native targets are not rerun.
Native `scripts/acceptance-native.ps1 -BuildOnly` once: exit0, no missing
MS-MPI symbol. Full `scripts/acceptance-wsl.sh` once: exit0, 542 DIGIT / PASS
lines, no failure line; all prescribed rank1/2/4 and local checks completed.

Exact commands (PowerShell, cwd D:/projects/ctf-rs):

```powershell
$env:CARGO_BUILD_JOBS='2'
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\ctf-rs\scripts\acceptance-native.ps1 -BuildOnly > D:\projects\runs\ctf-rs-s1\S1d\native-build.log 2>&1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1d\native-executables.ps1
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1d/acceptance.sh
wsl -d Ubuntu-26.04 -- bash /mnt/d/projects/runs/ctf-rs-s1/S1d/full-wsl.sh
cmd.exe /d /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\projects\runs\ctf-rs-s1\S1d\native-runtime.ps1 > D:\projects\runs\ctf-rs-s1\S1d\native-runtime.log 2>&1"
```

Logs under `D:/projects/runs/ctf-rs-s1/S1d/`: `<target>-<ranks>.log`
contains exact command, output, stamp and exit; native counterparts
`native-<target>-<ranks>.{command.txt,log,err}`; `wsl.log`, `full-wsl.log`,
`native-build.log`, `native-runtime.log`, artifact manifests and commands.md.
ctf-rs validation.md "S1d and S1 close" has full contracts and per-target
run counts. The n3 checkpoint history moved there; false static-source ABC
restriction withdrawn and replaced by the source preplanning rewrite.

## 2026-09-12 · evt-1011 · close S1 under plan.v4 · actor: codex

- state: ctf-rs = S1 closed; G-CTF-S1d, G-CTF-S1-CK7, G-CTF-S1-AMG and G-CTF-S1 PASS at evd-1019
- note: ctf-rs = CK7 5a5edaa, S1d d5861de, records 3dafffc; all13 WSL1/2/4 plus touched native1/2/4 and full WSL/native build PASS once; zero diagnostics; no HANDOFF question; ctf-rs remains unpushed, existing keepalive322 reused, libmuffintin/fftw code untouched

## 2026-09-12 · evt-0071 · ctf-rs S1 close reviewed on the Mac; plan.v3 and plan.v4 scope complete · actor: claude

Merged `harness-msi` 221a97f (evt-1010, evd-1019, evt-1011). Pulled ctf-rs
`3dafffc` (three commits on `0b65b90`, 9 files, +510/−142, Codex on MSI in
58 min from prompt to push) by bundle into the Mac clone as `msi/master`;
not pushed, `origin/master` stays `0b65b90`. Review:

- CK7 `5a5edaa` changes exactly the constant `N` and the `DIGIT` line; the
  bound stays the source expression. Q at n=7 is 1.63e-6 to 1.73e-6 against
  3.43e-6 (d about 0.5), the value the round-trip estimate predicted.
- S1d `d5861de` is the source rewrite as plan.v4 section 4 specifies:
  weigh labels found per label, the last one eliminated per pass, the size
  rule with `max(nnz or size, min(sz1, sz2))` and X = A only when A is
  sparse and (B dense or A_sz < B_sz), the axis duplicated in place with the
  fresh label on the new axis and the original label kept, the other
  operand relabeled, recursion until no label is shared. The diagonal
  placement is a key remap of owned pairs into a cyclic distribution
  followed by a distributed write. Three entries carry it (`Tensor` with
  sparse A, `SparseTensor` with sparse A and B, and the custom-function
  variant); planner and kernels untouched. The two drivers changed only
  their call sequence. Nit, not a gate matter: a `None` selection panics
  through `expect` instead of returning an error.
- Records `3dafffc`: both wrong known-failure sections removed, the n=3
  history moved to `validation.md`, coverage and inventory rows corrected,
  `sparse-search.md` no longer calls weigh labels source-ineligible.
- Runs: 39 WSL and 9 native invocations, one per target and rank; the full
  WSL script once with 542 `DIGIT / PASS` and no failure line, the same
  count as the C1 close; zero diagnostics. AMG WSL values equal the S1c
  native values to every printed digit.

With G-CTF-S1 passed the plan.v3 objective holds: the README scope of
ctf-rs (a CPU/MPI port of pinned `f69cbb46` without CUDA, Python, or C++
compatibility) is complete. Open outside the ctf-rs plans: the libmuffintin
`set_hf_mpi_communicator` versus `&Universe` ADR, the ADR-0006 exchange
contraction through ctf-rs, and the `ctf-tiled` T1 authorization.

- state: ctf-rs = S1 closed and reviewed; plan.v3 and plan.v4 scope complete; origin/master = 0b65b90, 3dafffc fetched on the Mac and unpushed
- note: ctf-rs = port scope of the README complete at 3dafffc; next decisions are the ctf-tiled T1 authorization and the libmuffintin &Universe ADR

## 2026-09-12 · evt-0072 · ctf-rs 3dafffc published; global audit of the port started · actor: user

The user asked for the push and then a global audit. The Mac clone
fast-forwarded `master` to `3dafffc` and pushed rustnumgum/ctf-rs
`origin/master`. The audit covers the completed port at that revision:
upstream coverage against the inventory, code dead weight, the ADR-0007 MPI
contract, test and acceptance-script consistency, documentation consistency,
and the compiler and clippy warning inventory on the Mac.

- state: ctf-rs = S1 closed; port scope complete; origin/master = 3dafffc; global audit running on the Mac
- note: ctf-rs = audit findings to follow as evt-0073

## 2026-09-12 · evt-0073 · ctf-rs global audit complete; plan.v5 remediation proposed · actor: claude

Audit of ctf-rs `3dafffc`, read-only, on the Mac (rustc 1.97.1, Homebrew
Open MPI) plus five parallel reviews against the pinned upstream tree. Full
list: `evidence/2026-09-12-ctf-rs-audit/findings.md`. Summary, high items
first:

- Acceptance scripts: 17 `[[test]]` targets are in neither script (the
  thirteen S1 targets among them); both scripts batch every MPI target into
  one `cargo test` per rank count with no `--no-fail-fast` and no per-target
  record, so one failing binary voids the rest of a run; one driver prints
  `PASS` without the `DIGIT / ` prefix.
- Dead weight: the sparse 2D panel state machine is written seven times
  across `sparse_2d.rs` and `sparse_contract_general.rs` (about 550 lines
  for one generic executor of about 150); three executors have no caller
  and no test (`contract_sparse_dense_from_selected` and two
  `sparse_functions.rs` peers); the S1d recursion is triplicated.
- Documents: the closing commit left README, `native-windows.md`,
  `sparse-output.md`, two inventory rows, and one coverage row stating the
  three S1 handoffs; `automatic-planning.md` keeps a sentence its own
  boundary note retracts; four inventory rows name the removed
  `src/runtime.rs`; `validation.md` (3,008 lines, 163 sections) has no
  index and is not chronological.
- MPI contract: compliant on every ADR-0007 rule (no init or finalize, no
  `Drop`, `ManuallyDrop` on the split communicator, no libffi, thread level
  checked, markers present); gaps are `#[must_use]` not firing through
  `Option<Context>` on `split` (verified), no `SAFETY:` comments, and one
  hand-rolled non-blocking exchange rsmpi could cover.
- Coverage: complete at file level; the one undisclosed scope limit is the
  expression layer's automatic multi-term chain ordering, which has no Rust
  equivalent.
- Clean: bounds printed by drivers equal the code, RNG rank-seeded, no
  ignored or tautological tests, no dead error variants, builds on macOS.

`plans/ctf-rs/plan.v5.md` proposed with the closed remediation list (six
items, class R close), gate `G-CTF-A1` proposed. Nothing changed in ctf-rs.

- state: ctf-rs = S1 closed; port scope complete; audit done (evt-0073); plan.v5 remediation proposed, awaiting acceptance; origin/master = 3dafffc
- note: ctf-rs = audit findings in evidence/2026-09-12-ctf-rs-audit/findings.md; six remediation items A1.1 to A1.6; next decisions are plan.v5 acceptance and ctf-tiled T1

## 2026-09-12 · evt-0074 · ctf-rs plan.v5 accepted; remediation executed on the Mac with subagents · actor: user

The user's instruction: make the changes on this Mac with a few subagents,
Claude reviews, test, commit. plan.v5 is accepted with that executor. The
Mac links against Homebrew OpenBLAS and ScaLAPACK once the macOS link names
are added (audit A5 was too generous: `cargo check` passed but the link did
not); the Mac then runs the regression of section 1, and the WSL and native
runs on MSI follow when the user asks. ctf-rs is committed on the Mac and
pushed only on the user's word.

- state: ctf-rs = plan.v5 accepted; audit remediation A1.1 to A1.6 in progress on the Mac; origin/master = 3dafffc
- note: ctf-rs = executor Claude + subagents on ~/tmp/ctf-rs; regression on macOS first, MSI WSL/native later on request

## 2026-09-12 · evd-0025 · ctf-rs G-CTF-A1 · ctf-rs 7ffd5f2 (records at b87301a)

```text
DIGIT / PASS
Q: every gating driver's own quantity; class: R; ref: pinned cc4s/ctf f69cbb46 through the drivers' unchanged assertions
bound: unchanged per driver; Delta: none; 577 baseline DIGIT lines reproduced identically (wall-clock fields stripped), 6 lines added by the two newly passing targets
command: CARGO_TARGET_DIR=~/.cache/ctf-rs-audit-target CTF_ACCEPTANCE_LOG_DIR=<dir> bash scripts/acceptance-wsl.sh   (macOS 15.7.3, rustc 1.97.1, Homebrew Open MPI 5.0.10, OpenBLAS, ScaLAPACK)
log: evidence/2026-09-12-ctf-rs-audit/{baseline-run.log,final-run.log,baseline-digits.norm,final-digits.norm,compare.sh}
scope: baseline e9b6bba 617/623 (the six failures were d4_memcontrol without a macOS branch and model_io without its argument, both fixed); final 7ffd5f2 622/622 at 1, 2, 4 ranks plus the seven-rank Strassen check, five lib filters and 46 local targets; cargo check, rustdoc under -D warnings and scripts/check-targets.sh clean; acceptance-native.ps1 parses on MSI but is not executed; the WSL and native runs of plan.v5 section 1 stay pending on MSI
```

## 2026-09-12 · evt-0075 · ctf-rs plan.v5 executed on the Mac; A1.1 to A1.6 landed; regression passed · actor: claude

Five subagents in disjoint git worktrees (scripts, hygiene, sparse
refactor, ffi and SAFETY, documents), reviewed and fast-forward merged in
the order hygiene, ffi, scripts, memcontrol, sparse, documents; 34 commits
`3dafffc..b87301a`, 41 files, about +2,100/−1,300 lines. Beyond the plan's
list: macOS link names and a `build.rs` Homebrew search path (audit A5 was
too generous, the link had never been tried), a macOS `memcontrol` branch
after the pinned `__MACH__` code, and a temporary default output directory
for `model_io`. Deviations recorded in `docs/validation.md` "A1 audit
remediation": two shared panel executors instead of one (sparse-output and
dense-output combine differently), and the clippy style classes left as
they are. One agent over-shared an operand helper and caught the resulting
panic itself through the mandated driver run before any numerical check;
the fix was squashed into its commit. ctf-rs stays unpushed until the user
asks; the WSL and native runs on MSI follow on request.

- state: ctf-rs = plan.v5 closed on macOS (G-CTF-A1 PASS, evd-0025); port scope complete and audited; master b87301a unpushed; WSL and native reruns pending on MSI
- note: ctf-rs = 34 commits since 3dafffc; the Mac is now a full acceptance host; open: push, MSI reruns, clippy style classes, ctf-tiled T1 decision

## 2026-09-12 · evt-0076 · ctf-rs b87301a published to origin/master · actor: user

The user asked for the push. rustnumgum/ctf-rs `origin/master` moved from
`3dafffc` to `b87301a` (the 34 plan.v5 commits). The MSI checkout
`D:/projects/ctf-rs` is still at `3dafffc` and fetches the new tip before
any WSL or native rerun.

- state: ctf-rs = plan.v5 closed on macOS (G-CTF-A1 PASS, evd-0025); port scope complete and audited; origin/master = b87301a; WSL and native reruns pending on MSI
- note: ctf-rs = open: MSI reruns of plan.v5 section 1, clippy style classes, ctf-tiled T1 decision

## 2026-10-21 · evt-0077 · mt-xc-angular implementation authorized · actor: user

Live libmuffintin main `5f5dc92c7bbc9d562bfc53e65e23cc9082a5f34e` still uses
Fibonacci in both regional XC paths and core XC averaging. Implement weighted
positive-rule Lebedev, explicit algebraic order in native/Python/TOML, and
the paired pymuffintin transport; leave other angular grids unchanged.
The user requests one focused verification, not the historical diamond SCF
or SPEX comparison. Plan v2 fixes this bounded acceptance scope.

- state: mt-xc-angular = implementation in progress; targeted regression authorized
- note: mt-xc-angular = default order at least max(29, 2L); unsupported explicit rules fail; G-MT-XC-1 fixed before running

## 2026-10-22 · evd-0026 · mt-xc-angular G-MT-XC-1 · main 5f5dc92 plus uncommitted repair

```text
DIGIT / PASS
Q: fixed cubic-density MT coefficients, cubic symmetry, XC energy and density-potential integral (Ha); class: A
ref: exact cubic invariants and fixed Lebedev order 59; full/block equivalence
bound: symmetry 5e-10; reference 1e-8; full/block 1e-10
Delta: LDA symmetry 6.451657058804733e-16, reference 4.1178865872737447e-13, full/block 0
Delta: PBE symmetry 5.198222438708796e-16, reference 3.3617827271958944e-11, full/block 0
max d: 0.0033617827271958944
libmuffintin: 5f5dc92c7bbc9d562bfc53e65e23cc9082a5f34e plus this uncommitted repair
pymuffintin: 40136cb312a941bf315d205597717306dacef2cb plus this uncommitted repair
env: TBLIS_DIR=$(brew --prefix tblis); LIBRARY_PATH=$(brew --prefix fftw)/lib; HDF5_DIR=$(brew --prefix hdf5)
commands (cwd /Users/zerozaki07/tmp/libmuffintin):
  cargo test -p libmuffintin-core --lib grid::angular::tests -- --nocapture
  cargo test -p libmuffintin-dft --features fft-fftw --lib -- xc_field::tests core_potential::tests --nocapture
  cargo test -p libmuffintin-runtime --features fft-fftw --test single_dft_scf -- xc_ --nocapture
  cargo check -p libmuffintin-runtime --features fft-fftw --all-targets
  cargo rustc -p libmuffintin-python --features fft-fftw -- -C link-arg=-undefined -C link-arg=dynamic_lookup
python env: PYTHONPATH=/tmp/libmuffintin-lebedev.GcCNiV:/Users/zerozaki07/tmp/pymuffintin/src:/Users/zerozaki07/tmp/pymuffintin/.venv/lib/python3.14/site-packages; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1; RAYON_NUM_THREADS=2
python command (after unalias python; unalias python3):
  /opt/homebrew/bin/python3 -m pytest --import-mode=importlib -q /Users/zerozaki07/tmp/libmuffintin/python/tests/test_regional_stations.py::test_regional_density_roundtrip_and_potential_station /Users/zerozaki07/tmp/pymuffintin/tests/test_nmto_scf_input.py /Users/zerozaki07/tmp/pymuffintin/tests/test_nmto_scf_loop.py /Users/zerozaki07/tmp/pymuffintin/tests/test_nmto_potential_mpi.py
logs: evidence/2026-10-22-mt-xc-angular-{rust,python}.log
checks: 5 grid, 16 XC/core, 2 TOML tests passed; runtime all-target check passed; 16 Python tests passed using newly built native binary in an isolated package
scope: one numerical acceptance run; build prerequisites corrected before running pending checks, passing checks not repeated; no SCF, diamond spectrum, SPEX, or multi-rank acceptance
```

Initial DFT-test compilation exposed two stale `SolvedBoundCoreState` test
fixtures, updated to the existing `SolvedCoreState` fields without changing
core production code. FFTW/HDF5 Homebrew discovery and macOS Python dynamic
lookup required the explicit environment/link arguments recorded above.
Runtime all-target compilation retains unrelated unused-import warnings.
The isolated Python package contains the current `python/libmuffintin/__init__.py`
and `target/debug/libmuffintin_python.dylib` copied as `_native.abi3.so`;
no existing installed extension was overwritten.

## 2026-10-22 · evt-0078 · mt-xc-angular scoped repair and validation complete · actor: codex

Production regional full/block XC and associated core averages now use
weighted Lebedev, with optional order controls through Rust, Python and
native/pymuffintin TOML. Unrelated angular grids and workspace MSRV are
unchanged. Main-agent integration review completed once; G-MT-XC-1 is
closed by evd-0026. Code, paired Python changes and harness records remain
uncommitted; no push or installation was requested.

- state: mt-xc-angular = implemented; targeted regression passed (evd-0026); uncommitted
- note: mt-xc-angular = historical diamond checkpoint, Γ splitting and SPEX attribution remain untested; rebuild/install the paired native extension before production use

## 2026-10-22 · evt-0079 · mt-xc-angular paired main publication · actor: user

The user requested commit and push. Published libmuffintin main
`31609e5df4863528aa796eaf4e193b8e20dabdea` (Lebedev XC repair), preceded by
the test-fixture-only prerequisite `73c293758843945ce7f87832785b4fac22db9182`,
and pymuffintin main `a266b0a7b806046203eb8081b5f0197721d73a40` (order
transport). Both repositories use their configured weiyiguo9 Git identity
and `gitwg` SSH origin. Local HEAD, origin/main and `git ls-remote` agree
for both repositories; both code worktrees are clean. No force push, new
numerical run or installation was performed. The committed source trees
are the previously tested repair recorded in evd-0026.

- state: mt-xc-angular = published to both main branches; G-MT-XC-1 closed (evd-0026)
- note: mt-xc-angular = libmuffintin 31609e5; pymuffintin a266b0a; rebuild/install still needed; historical diamond and SPEX validation deferred

## 2026-10-22 · evt-0080 · commit-message guidance task opened and completed · actor: user

The user requested the proposed AGENTS.md update in libmuffintin, based on
main `31609e5df4863528aa796eaf4e193b8e20dabdea`. Replace the 1–3 sentence
body limit with explanatory paragraphs, a typical 120–250 word range for
non-trivial changes, factual validation reporting, and actual 72-column
body wrapping. Keep the other commit conventions and code unchanged.
This documentation-only task is complete; no numerical gate was run and
no commit or push was requested.

## 2026-10-22 · evt-0081 · commit-message guidance publication · actor: user

The user requested commit and push. Published libmuffintin main
`d5dee7c426fa87874ca42a0d5e077498d8aecd8e` with the AGENTS.md guidance
from evt-0080. The commit changes only that file and uses the configured
repo-local Git identity. No code, tests, or numerical acceptance changed.
The unrelated local XC Rust log is excluded from the harness publication.

## 2026-12-20 · evt-0082 · scale commit bodies to the work; pymuffintin harness guidance · actor: claude

The user requested commit-message bodies sized by how much a commit
does, superseding the typical 120–250 word range from evt-0080, in the
AGENTS.md of libmuffintin, pymuffintin, and this branch. Code repos:
small changes get one or two sentences, focused changes one or two
paragraphs, large changes one bullet per part closing with a `Tests:`
bullet. This branch carries a version adapted to record commits.

pymuffintin AGENTS.md also gains the shared-harness section (this branch
is its only harness, per evt-0063; records name repository and
revision) and, by user decision, its own numbered `doc/` sequence
independent of libmuffintin's. Base revisions: libmuffintin main
`d5dee7c426fa87874ca42a0d5e077498d8aecd8e`, pymuffintin main
`a266b0a7b806046203eb8081b5f0197721d73a40`. Documentation only; no gate
run; no commit or push requested.

## 2026-12-20 · evt-0083 · commit-body guidance publication · actor: user

The user requested commit and push of the evt-0082 changes together with
all other uncommitted changes in both repositories. Published
pymuffintin main `c65361493bb14d0d54525005c623ee9d9a3dfb86` (three
commits: ignore AGENTS.local.md, adopted guidance with the shared
harness, commit-body scaling) and libmuffintin main
`f79d2ceeb3f24bbd2961af637466254523938d76` (commit-body scaling), plus
this branch's AGENTS.md. The whitespace-only difference in
`evidence/2026-10-22-mt-xc-angular-rust.log`, excluded in evt-0081, is
now committed. No code, tests, or numerical acceptance changed.

## 2026-12-20 · evt-0084 · split FP-NMTO decoupling and all-Chebyshev MT-BDMK plans · actor: agy

Finalized the FP-NMTO architecture review against pymuffintin main
`c65361493bb14d0d54525005c623ee9d9a3dfb86` and libmuffintin main
`f79d2ceeb3f24bbd2961af637466254523938d76` into two lean workstreams:
`plans/pymuffintin-fp-nmto/plan.v1.md` (in-place reference/orbital
decoupling `P0–P3`, redundant initial eigensolve removal, pre-norm
$\Delta N$ diagnostic, and post-equivalence degree $5$ radial B-spline
upgrade `P4`) and `plans/pymuffintin-mt-bdmk/plan.v1.md` (in-place
first-kind Chebyshev octree Box–DMK replacing the standalone Legendre
prototype in `coulomb/`, overlappable $(f_R, g_R)$ Gaussian compensation
and electrostatic energy closure, cubic-cell `"schroedinger"` SCF first,
then Koelling–Harmon local regularity split). Double augmentation and
multi-layer wrapper abstractions are omitted in favor of evolving
existing `pymuffintin` modules and reusing native radial/core/XC array
kernels. Proposed gates `G-FPNMTO-R1`, `G-FPNMTO-S1`, and `G-BDMK-1` to
`G-BDMK-3` are registered in `gates.md`; no code changed and no gate has
been run.

- state: pymuffintin-fp-nmto = proposed: in-place reference/orbital decoupling (P0–P3) + degree-5 radial B-spline upgrade (P4); awaiting peer review and authorization
- note: pymuffintin-fp-nmto = pymuffintin c6536149, libmuffintin f79d2cee; DA omitted; P0–P3 gated by G-FPNMTO-R1 before P4 B-spline upgrade
- state: pymuffintin-mt-bdmk = proposed: all-Chebyshev adaptive Box-DMK + overlappable Gaussian compensation FP-NMTO SCF; starts after pymuffintin-fp-nmto P4
- note: pymuffintin-mt-bdmk = replaces standalone Legendre prototype in coulomb/ with 1st-kind Chebyshev leaves; schroedinger cubic SCF first, then KH local split

## 2026-12-20 · evt-0085 · fold Claude Fable peer-review fixes and codebase cleanups into both proposed plans · actor: claude-fable-5-2, agy

Claude Fable (`claude-fable-5-2`, `xhigh`, Herdr `wN:p4`) audited
`plans/pymuffintin-fp-nmto/plan.v1.md`, `plans/pymuffintin-mt-bdmk/plan.v1.md`,
and `gates.md` (`1437233`) against pymuffintin `c6536149` and
libmuffintin `f79d2cee`. It endorsed the two-workstream split, in-place
evolution without wrapper layers, native radial/core reuse, and the
all-Chebyshev + $(f_R, g_R)$ design, while identifying missing physics
contracts, unrealistic gate bounds, and 20+ roundabout/dead-code items.
Revised both `proposed` plans and `gates.md` in place:

- `pymuffintin-fp-nmto`: restrict $C^4$ across $a_R$ to active-shell
  `omt` (`spherical-mt` has an uncancelled $C^1$ jump $\Delta(ru)''$ at
  $a_R$); replace the two-spline `large_interpolant`/`shell_interpolant`
  split with one ODE-clamped degree $5$ spline for $u(r)$ plus analytic
  $u_0(r)$ on $[a_R, s_R]$; feed interior-stencil $V_{\mathrm{sph}}^{(1,2)}(a_R)$
  into `fit_omt_shells`; keep `full_potential.py`'s `if not shells:`
  branch in class-R `P3`; separate $\Delta N_{\mathrm{proj}}$ from
  $\Delta N_{\mathrm{quad}}$ and freeze the masked $G=0$ rule for $V_0$; absorb
  deletion of dead `NmtoBasisEvaluator` and legacy `fit_omt`, across-SCF
  caching of `PeriodicUswGeometry` and symmetry tables, packed MPI
  arrays, and deduplication of triplicate harmonics/Bessels/Gaunts; fix
  `G-FPNMTO-R1` and `G-FPNMTO-S1` bounds.
- `pymuffintin-mt-bdmk`: add the `HartreeGauge::ZeroCellMean` constant
  shift $+\frac{2\pi}{3\Omega}\int \rho_R^{\mathrm{loc}} r^2\,\mathrm{d}^3r$
  per site and full `coulomb`/`madelung` closure; move separable
  Chebyshev near-field tables, struct-of-arrays Morton tree, and
  `benchmarks/`/`experiment/` caller updates into `D0`; route both KH
  and `spherical-mt` through the `D3b` local radial split; specify
  radial-window LDA-PW92 XC overlay, $C^1$-bridged core mesh extension
  to $\max(4a_R, 40n^2/Z_R)$, IBZ star symmetrization, sibling
  coarsening, and `max_level`; tighten `G-BDMK-1..3` with mandatory
  Ewald checks and fixed numeric bounds.

- state: pymuffintin-fp-nmto = proposed (revised per evt-0085 Fable review): in-place MTO decoupling/cleanup (P0–P3) + single clamped degree-5 spline & analytic u_0 (P4); awaiting authorization
- note: pymuffintin-fp-nmto = pymuffintin c6536149, libmuffintin f79d2cee; C^4 scoped to active-shell omt; absorbs dead NmtoBasisEvaluator/fit_omt removal, USW caching, and harmonic/Bessel/Gaunt dedup
- state: pymuffintin-mt-bdmk = proposed (revised per evt-0085 Fable review): SoA 1st-kind Chebyshev Box-DMK + ZeroCellMean (f_R, g_R) closure + LDA radial-window XC SCF; starts after pymuffintin-fp-nmto P4
- note: pymuffintin-mt-bdmk = separable near field in D0; mandatory Ewald + alpha_R invariance in G-BDMK-2; schroedinger active-shell OMT in D3a, KH/spherical-mt local radial split in D3b

## 2026-12-20 · evt-0086 · add post-P3 unmasked interstitial potential export and true interstitial-mean V_0 milestone · actor: user, agy

Per user decision resolving the masked interstitial $V_0$ and Gibbs
ringing question left open in `evt-0085`, inserted a dedicated
behavior-changing milestone `P4` into `plans/pymuffintin-fp-nmto/plan.v1.md`
(strictly after class-R `P3` and before `pymuffintin-mt-bdmk` `D3`,
shifting the degree $5$ radial B-spline upgrade to `P5`):

- `libmuffintin`: keep step-masked `components` intact for LAPW, expose
  `raw_electrostatic` (`hartree.rs:77-81`) plus an unmasked FFT of the
  full-grid XC potential prior to step multiplication (`xc_field.rs:493`,
  both complete and MPI-blocked paths) as a versioned `raw_components`
  entry in `RegionalPotential.export_interstitial()`.
- `pymuffintin`: switch `spherical-mt` $V_0$ to the true interstitial
  volume average $\tilde{V}_{\mathrm{masked}}(\mathbf{0})/\Theta_0$ with
  $\Theta_0 = 1 - \sum_R \frac{4\pi}{3}a_R^3/\Omega$, reconstruct
  `sample_potential_fields` from `raw_components` to eliminate sphere
  Gibbs ringing in $\Delta H_{\mathbf{k}}$ and OMT fitting, and record
  `nmto.recipe.interstitial_projection = "raw"`.
- Registered `G-FPNMTO-I1` in `gates.md` (exact constant-interstitial
  mean, complete-vs-blocked parity, and 3-cutoff frozen-potential diamond
  band convergence comparing `raw` against `masked`) and updated
  `G-BDMK-3` in `plans/pymuffintin-mt-bdmk/plan.v1.md` to reference
  post-`P5` `regional-fft` (`interstitial_projection = "raw"`) with the
  natural interstitial-mean / physical-fit $V_0$.

- state: pymuffintin-fp-nmto = proposed (updated per evt-0086): P0–P3 class-R decoupling/cleanup, P4 unmasked raw_components + V_0 = V_masked(0)/Theta_0, P5 single clamped degree-5 spline; awaiting authorization
- note: pymuffintin-fp-nmto = pymuffintin c6536149, libmuffintin f79d2cee; P4 adds additive raw_components export without touching LAPW masked fields, gated by G-FPNMTO-I1
- state: pymuffintin-mt-bdmk = proposed (updated per evt-0086): SoA 1st-kind Chebyshev Box-DMK + ZeroCellMean (f_R, g_R) closure + LDA radial-window XC SCF; D3 references post-P5 raw regional-fft
- note: pymuffintin-mt-bdmk = natural interstitial-mean / physical-LS V_0 aligned with P4 raw regional-fft in G-BDMK-3

## 2026-12-20 · evt-0087 · pymuffintin-fp-nmto and pymuffintin-mt-bdmk implementation authorized · actor: user, claude-fable-5-2, claude-opus-5-5

The user authorized implementation of both plans, as revised in place per
`evt-0085` and `evt-0086`, in a message to the lead session (Claude Fable
`claude-fable-5-2`, Herdr `wN:p4`), verbatim:

> 你可以开两个codex 同时利用本工作区另一个claude作为子代理 来帮你写这两个计划了 你负责review， per stage commit and push

Staffing:

- Codex thread "FP-NMTO P0-P5": pymuffintin side of
  `pymuffintin-fp-nmto` in worktree branch `fp-nmto`, starting at `P0`.
- Codex thread "MT-BDMK D0-D3": pymuffintin side of
  `pymuffintin-mt-bdmk` in worktree branch `mt-bdmk`, starting at `D0`
  in parallel with fp-nmto `P0–P3`.
- Claude Opus (`claude-opus-5-5`, subagent of the lead): every
  libmuffintin change of both plans (first the additive `P4`
  `raw_components` export, later the `D3` `evaluate_xc_points` binding)
  and every harness record.
- The lead reviews each stage. Landing: per-stage commit, review, rebase
  on `origin/main`, fast-forward push to `main`, never force; harness
  records go to `harness` directly.

`D0` touches only `coulomb/` and its callers; `D1–D2` still consume the
occupation-free `PeriodicNmtoBasisEvaluator` from fp-nmto `P3`, and `D3`
requires `P4–P5`. Baseline: pymuffintin `c6536149`, libmuffintin
`f79d2cee`; `G-FPNMTO-R1` is pinned to the native extension installed in
the pymuffintin `.venv` from libmuffintin `f79d2cee`, which stays
untouched until fp-nmto reaches `P4`.

- state: pymuffintin-fp-nmto = in progress: P0 baseline fixtures (Codex fp-nmto); libmuffintin half of P4 (additive raw_components) in parallel (Claude Opus)
- note: pymuffintin-fp-nmto = authorized evt-0087; per-stage commit, lead review, ff push; G-FPNMTO-R1 pinned to .venv native at libmuffintin f79d2cee
- state: pymuffintin-mt-bdmk = in progress: D0 Chebyshev Box-DMK coulomb/ upgrade (Codex mt-bdmk), parallel with fp-nmto P0–P3
- note: pymuffintin-mt-bdmk = authorized evt-0087; D1–D2 need fp-nmto P3 evaluator; D3 needs P4–P5; evaluate_xc_points binding by Claude Opus

## 2026-12-20 · evt-0088 · fp-nmto P4 libmuffintin half landed: unmasked raw_components export · actor: claude-opus-5-5, claude-fable-5-2

libmuffintin `main` fast-forwarded `f79d2cee` → `03a62cf5228ba438ad48625a818090339e6f2154`
(`feat(dft): export unmasked interstitial potential coefficients`) after
lead review. `RegionalPotential.export_interstitial()` keeps the masked
`components` and adds `raw_components` (`complex128[4,n_g]` on the same
`g_vectors`: raw Weinert $V_H + V_{\mathrm{nuc}}$ plus the pre-step XC
kernel transform) with `raw_components_version = 1`; doc 21 states the
semantics. The blocked interstitial XC worker now returns the unmasked
kernel value and the root assembly forms $\theta V_{xc}$, with unchanged
signatures and unchanged masked products. Focused checks: complete versus
in-process blocked build parity is exactly 0 for LDA-PW92 and PBE (the
`G-FPNMTO-I1` Q1 bound is 1e-11 Ha; the full gate, including a 2-rank
MPI run and the pymuffintin half, is not yet run). A diagnostic on the
diamond-C atomic start (not a gate; `G_cut` 4/8/12 bohr⁻¹) found the
plane-wave-continued density positive inside the spheres (min ≈ 0.19,
no clamping) and a raw XC interstitial max error of 5.3e-4 / 3.9e-6 /
5.7e-8 Ha against the pointwise kernel, versus 0.56 / 0.42 / 0.37 Ha for
the masked series. Pre-existing on `main` and untouched: the
`test_mto_exports.py` key-set failure (`small_radial_samples`),
`cargo fmt --check` drift in four `mt-runtime` files, and
`clippy -D warnings` failures in mt-symmetry/mt-sphere under rustc 1.97.
This supersedes the `evt-0087` note on the `G-FPNMTO-R1` pin: the
FP-NMTO writer runs against an isolated detached libmuffintin worktree at
`f79d2cee` with venv `pymuffintin-fp-nmto-venv`; that venv is rebuilt
from libmuffintin `main` only at pymuffintin `P4`.

- state: pymuffintin-fp-nmto = in progress: P0 baseline (Codex fp-nmto); libmuffintin P4 raw_components landed at 03a62cf, pymuffintin P4 waits for the P3 gate
- note: pymuffintin-fp-nmto = G-FPNMTO-R1 pinned to isolated f79d2cee worktree + pymuffintin-fp-nmto-venv; venv rebuilt from libmuffintin main only at P4

## 2026-12-20 · evt-0089 · mt-bdmk D3 libmuffintin half landed: batch evaluate_xc_points binding · actor: claude-opus-5-5, claude-fable-5-2

libmuffintin `main` fast-forwarded `03a62cf5` → `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`
(`feat(python): add batch evaluate_xc_points over the regional xc kernel`)
after lead review. `libmuffintin.evaluate_xc_points(functional, density)`
returns `(energy_density, potential)`: $n\varepsilon_{xc}$ in Ha/bohr³ and
the spin average $(v_\uparrow + v_\downarrow)/2$ in Ha, from `(n,)` density
for `lda-pw92` or field-major `(10, n)` derivative fields for `pbe`; doc 21
states units and spin convention. Plan deviation: the binding wraps the new
`muffintin_dft::evaluate_scalar_xc_points`, which shares the nonmagnetic
point route `scalar_xc_point` with the `regional-fft` interstitial block
(same negative-density clamp), not `muffintin_dft::evaluate_xc_point` as
plan v1 said; `pbe` is accepted with explicit derivatives, and `G-BDMK-3`
still gates `lda-pw92` only. The two plan v1 mentions are corrected in
place at the lead's instruction, as an exception to the immutable-plan
rule: the correction names the wrapped function and changes no scope,
milestone, or gate. Focused checks: the Rust and Python tests match the
blocked interstitial kernel for LDA-PW92 and PBE and reject bad shapes and
NaN input. `STATUS.md` code baseline lags at `03a62cf` on purpose: it
renders the shared checkout's local `main`, which is not fast-forwarded
because that checkout's installed `_native.abi3.so` predates
`evaluate_xc_points` and `import libmuffintin` would fail there.
`origin/main` is `03e4fc1`.

## 2026-12-20 · evt-0090 · fp-nmto P0 closed: periodic reference fixtures landed · actor: codex, claude-fable-5-2, claude-opus-5-5

pymuffintin `main` fast-forwarded to `b1f408299c7615d446bdcbb0a992bd7f47b26cd2`
(`test(mto): freeze periodic fp-nmto reference fixtures`) after lead
review. Reference generation, not a gate run. Source: pristine pymuffintin
`c6536149` with the isolated libmuffintin `f79d2cee` build (release,
`fft-fftw`, venv `pymuffintin-fp-nmto-venv`). `tests/data/nmto/` holds the
diamond `spherical-mt` and intersecting-shell `omt` inputs, the shared
start checkpoint, 4-step short-SCF trajectories at 1 and 2 MPI ranks, and
the continuity probe, checked by `tests/test_nmto_baseline.py`. Stop
criteria 1 Ha energy change and density RMS 1, linear mixing β 0.3; the
iteration budget was raised from 2 to 60 because the 2-iteration attempt
raised non-convergence, and all four runs stop at step 4. 1- and 2-rank
trajectories are byte-identical. Final $E_{\mathrm{tot}}$:
−75.41573512271798 Ha (`spherical-mt`), −75.30785681278005 Ha (`omt`);
regression references, not converged energies (last $|\Delta E|$ 0.51 and
0.48 Ha). Largest unprojected anti-Hermitian norm, record only: 2.44e-15
(`spherical-mt`) and 0.0398741 Ha (`omt`). The four SCF calls took
166.9 s. Logs, environment notes, and capture scripts:
`evidence/2026-12-20-fp-nmto-p0-baseline/`.

- state: pymuffintin-fp-nmto = in progress: P0 closed at pymuffintin b1f4082; P1–P3 next (Codex fp-nmto); libmuffintin P4 raw_components landed at 03a62cf

## 2026-12-20 · evt-0091 · G-FPNMTO-R1 requires the baseline stop iteration · actor: claude-fable-5-2, claude-opus-5-5

Before its first run, `G-FPNMTO-R1` also requires every compared run to
stop at the `P0` stop iteration (4 SCF steps) in all four runs
(`spherical-mt` and `omt`, 1 and 2 ranks), so each per-step quantity
compares the same SCF state. The energy, matrix, and charge bounds are
unchanged. Added to the `gates.md` row and the plan v1 R1 block in place;
no R1 result has been seen.

- note: pymuffintin-fp-nmto = G-FPNMTO-R1 pinned to isolated f79d2cee worktree + pymuffintin-fp-nmto-venv (rebuilt from libmuffintin main only at P4); R1 also requires stop at iteration 4 in all four runs

## 2026-12-20 · evt-0092 · mt-bdmk D0 in progress: shared Morton tree and Chebyshev fields landed · actor: codex, claude-fable-5-2, claude-opus-5-5

Two `D0` parts landed on pymuffintin `main` after lead review:
`31dd5e4fcc26c693a69876891af0e6e50d14e435`
(`feat(coulomb)!: share a balanced morton octree across dmk solvers`) and
`13947017f3be2e90be98730aa647b5a321bab915`
(`feat(coulomb)!: move dmk solvers to tree-wide chebyshev fields`).
Remaining before `D0` closes: memory blocking over Gaussian nodes in the
level sweeps, bounded exterior-target accuracy for the free-space solver,
separable near-field tables with same-tree output, and the `D0` accuracy
and wall-time check at solver tolerance 1e-8 and 1e-10. No mt-bdmk gate
has been run.

- state: pymuffintin-mt-bdmk = in progress: D0 (Codex mt-bdmk); D0a 31dd5e4 + D0b 1394701 landed; Gaussian-node memory blocking, free-space exterior accuracy, separable near-field tables, 1e-8/1e-10 check remain
- note: pymuffintin-mt-bdmk = D3 evaluate_xc_points binding landed at libmuffintin 03e4fc1 (lda-pw92 gated, pbe accepted); D1–D2 need fp-nmto P3 evaluator; D3 needs P4–P5

## 2026-12-20 · evt-0093 · mt-bdmk D0 closed: same-tree solves with separable tails · actor: codex, claude-fable-5-2, claude-opus-5-5

`D0` closed with pymuffintin `main` commits `31dd5e4` (D0a), `1394701`
(D0b), and `b026b777e9db798f402c7114938d1ad651dc843b` (D0c,
`feat(coulomb)!: solve on source leaves with separable tails`), each after
lead review. Acceptance was the plan's test-level check, not a harness
gate. References: closed-form potentials of exactly representable
densities on a graded tree, and the direct Ewald oracle. Max abs error at
solver tolerance 1e-8 / 1e-10: open same-tree 1.93e-11 / 2.19e-13;
exterior targets through 16 cell widths 2.28e-12 / 1.45e-14; periodic
same-tree 9.64e-12 / 4.10e-14; periodic vs Ewald 3.80e-12 / 1.53e-14;
local tail vs analytic prism 2.50e-14 / 2.45e-14. Wall time for 8 leaves
at $p = 4$ (512 nodes), setup included, at 1e-8: open 10.101 s → 0.030 s,
periodic 13.995 s → 0.085 s. Scale record, periodic same-tree solve,
$p = 12$, tolerance 1e-7, single-threaded: 512 leaves 10.25 s (sweeps
2.96 s, tail 6.83 s), peak RSS 0.295 GiB; 4096 leaves 87.66 s (sweeps
25.29 s, tail 58.87 s), peak RSS 1.040 GiB. The landed band, cutoff,
proxy-order, near-field, and exterior-target rules are recorded in plan v1
§1.1 item 2 in place. Logs and the instrumented scale script:
`evidence/2026-12-20-mt-bdmk-d0/`.

## 2026-12-20 · evt-0094 · mt-bdmk D1 split; D1a landed; D2a starts ahead of D1b · actor: codex, claude-fable-5-2, claude-opus-5-5

`D1` is split into `D1a`, evaluator-independent (adaptive projection of a
callable, exact tree symmetrization for signed axis permutations with
dyadic translations, sibling coarsening, union-tree algebra, tensor cache
bound), and `D1b` (wire `PeriodicNmtoBasisEvaluator`, run `G-BDMK-1`;
blocked on fp-nmto `P3`). `D1a` landed on pymuffintin `main` after lead
review as `2511f369a92308f9f354a3a8180d9d7a3fd684b2`
(`perf(tensor): bound the contraction expression cache`) and
`26cd26feb777a3468b7ce550edaaabe82740d89d`
(`feat(coulomb): project and mix densities on adaptive leaf grids`).
Synthetic check only, not `G-BDMK-1`: conventional diamond cell, 192
operations, $p = 12$, tolerance 1e-7, `max_level` 6: relative $L^2$
3.475e-10, relative max 6.258e-10, charge error 1.721e-10 e/cell, 1856
leaves, 64 leaves unresolved at level 6 (cusps, reported explicitly).
`D2a` (electrostatics in `mto/mt_bdmk.py` on analytic sources) starts
ahead of `D1b`; `G-BDMK-2` stays unrun until `D1b` provides its Q2
system. This deviates from the plan header ("`D1–D2` need its `P3`
evaluator"): only `D1b` and the gate runs need it. The plan v1 header,
the `D1`/`D2` milestone rows, and the `G-BDMK-1`/`G-BDMK-2` timing lines
are adjusted in place; bounds are unchanged.

- state: pymuffintin-mt-bdmk = in progress: D0 closed (b026b77); D1a landed (2511f36, 26cd26f); D2a electrostatics on analytic sources (Codex mt-bdmk); D1b blocked on fp-nmto P3
- note: pymuffintin-mt-bdmk = D3 evaluate_xc_points binding landed at libmuffintin 03e4fc1 (lda-pw92 gated, pbe accepted); G-BDMK-1/2 run after D1b; D3 needs P4–P5; no mt-bdmk gate run yet

## 2026-12-20 · evt-0095 · fp-nmto P1 and P2 landed · actor: codex, claude-fable-5-2, claude-opus-5-5

`P1` landed on pymuffintin `main` after lead review as
`9c6eff2` (`feat(mto): validate the nmto full-potential route before
setup`) and `0aead655f214106b2d18ef336aca297cba4b213a`
(`refactor(mto): reuse mpi communicators across nmto scf iterations`).
`P2` was approved with four follow-ups (direct harmonic tests, the
`BoundaryJets` field rename to `kink_radii`, one timing-phase rule for
serial and MPI, and an R1 verdict restricted to the registered
quantities) and landed as `e1e39eada9d5960819476e7f92146fa50cc2585c`
through `bfe79f1016f6cc9a934069a8022feb50f0d8ad53` (eight commits,
including the replay runner `tests/check_nmto_r1.py`). Development
comparison against the `P0` baseline, not a gate run: scaled matrices
4.03e-13, $E_{\mathrm{tot}}$ 4.26e-14 Ha, $N_{\mathrm{rep}}$ 7.64e-14
e/cell, and all four trajectories stop at iteration 4. `G-FPNMTO-R1`
runs after `P3`.

- state: pymuffintin-fp-nmto = in progress: P0–P2 landed (P2 at bfe79f1); P3 next (Codex fp-nmto); libmuffintin P4 raw_components landed at 03a62cf

## 2026-12-20 · evd-0027 · pymuffintin-fp-nmto G-FPNMTO-R1 · pymuffintin 5087a28 / libmuffintin f79d2ce

```text
DIGIT / PASS
Q: V_0, BoundaryJets fields, H_ref, S_ref, Hermitian Delta H_k, corrected eigenvalues,
   unnormalized N_rep, and E_tot per SCF step on the P0 spherical-mt and omt fixtures,
   1-rank vs 1-rank and 2-rank vs 2-rank; class: R
ref: P0 like-rank archives tests/data/nmto/{spherical-mt,omt}-mpi{1,2}.npz
     (pymuffintin c65361493bb14d0d54525005c623ee9d9a3dfb86 / libmuffintin f79d2cee)
bound: scaled Frobenius <= 1e-10 (floor 1e-12) per k matrix and per jet field;
       |Delta E_tot| <= 1e-9 Ha; |Delta N_rep| <= 1e-10 e/cell; stop iteration 4 in all four runs
Delta (scaled H_ref, S_ref, Delta H, eigenvalues, V_0; |Delta E_tot| Ha; |Delta N_rep| e/cell; stop):
  spherical-mt 1 rank: 3.209e-13, 2.507e-13, 5.550e-14, 4.417e-14, 3.331e-16; 4.263e-14; 6.040e-14; 4
  omt          1 rank: 2.254e-14, 2.595e-14, 2.019e-14, 9.983e-15, 1.110e-16; 2.842e-14; 7.105e-15; 4
  spherical-mt 2 rank: 3.783e-13, 2.939e-13, 4.163e-14, 5.927e-14, 1.110e-16; 2.842e-14; 1.599e-14; 4
  omt          2 rank: 3.034e-14, 3.507e-14, 2.021e-14, 2.776e-14, 5.551e-17; 1.421e-14; 2.665e-14; 4
  jet fields: max 3.653e-15 (spherical-mt 1 rank, radial_derivatives)
max d: 3.783e-13 scaled (spherical-mt 2 rank, H_ref)
record only: peak pre-projection ||Delta H_k - Delta H_k^H||_F 2.39e-15 (spherical-mt), 0.0399 Ha (omt), unchanged from P0
pymuffintin: 5087a28ddb3b482e2dd8c7ae5ad2eb75db3f4b68 (P3 landing: 5c91fa6, 5087a28)
libmuffintin: f79d2ceeb3f24bbd2961af637466254523938d76 (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv
wheel sha256: 51a2016a8fb374ca83af60bf53e14ad3b82eeff60edf957d2385badb86e77173
installed extension sha256: 8e086aa9193b650abdc00cfc0c92edc0f1c275ac9a2b2fb17ba07031d9c7c9d6
env: OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1; PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto, ranks 1 then 2):
  mpiexec -n {1,2} /opt/homebrew/bin/python3 -S -u -m mpi4py tests/check_nmto_r1.py
log: evidence/2026-12-20-fp-nmto-r1/gate.log (landing.md, landing-tests.log alongside)
scope: one run per rank count on the landing commit; earlier P2/P3 working-tree replays were development checks, not evidence
```

## 2026-12-20 · evt-0096 · fp-nmto P3 closed by G-FPNMTO-R1; P4 started · actor: codex, claude-fable-5-2, claude-opus-5-5

`P3` landed on pymuffintin `main` after lead review as
`5c91fa647c06581682422e801d3fce86b8baa090`
(`perf(mto): batch periodic reference layers and energy transforms`) and
`5087a28ddb3b482e2dd8c7ae5ad2eb75db3f4b68`
(`perf(mto)!: share periodic basis work across the scf run`), and is
closed by `G-FPNMTO-R1` (evd-0027). After the rebase, 21 serial and 10
two-rank focused tests passed. `P2` is the eight commits `e1e39ea` through
`bfe79f1` recorded in evt-0095. `P4` started: the native extension is
rebuilt from libmuffintin `03e4fc1` in a venv separate from the R1 venv
`pymuffintin-fp-nmto-venv`; `G-FPNMTO-I1` is pending.

- state: pymuffintin-fp-nmto = in progress: P0–P3 landed, G-FPNMTO-R1 closed (evd-0027); P4 started (native from libmuffintin 03e4fc1 in a separate venv), G-FPNMTO-I1 pending
- note: pymuffintin-fp-nmto = libmuffintin P4 raw_components landed at 03a62cf; R1 ran on pymuffintin-fp-nmto-venv (f79d2cee); P4 uses a separate venv on libmuffintin 03e4fc1

## 2026-12-20 · evt-0097 · mt-bdmk D2a and D3x landed; D1b started · actor: codex, claude-fable-5-2, claude-opus-5-5

`D2a` landed on pymuffintin `main` after lead review as
`443a8b49ee5bbbf7d6107d429d46fda8de99e80f`
(`feat(mto): close periodic electrostatics on the input density`).
Analytic unit tests only, no gate: potential vs Ewald up to 1.80e-12 Ha,
energy 9.76e-12 Ha/atom, $\alpha_R \to 2\alpha_R$ change 7.83e-13 Ha.
`D3x` landed after lead review as
`506cc2a1802821911e961fb96c604e934b63582f`
(`feat(mto): integrate lda-pw92 with a radial xc overlay`): analytic
tests at 1e-8 Ha against the native
`evaluate_xc_points` from libmuffintin `03e4fc1` in venv
`pymuffintin-mt-bdmk-venv`. This runs ahead of the plan header's
"`D3` requires `P4–P5`"; only the rest of `D3` and `G-BDMK-3` need them,
and the header is adjusted in place. `D1b` started and will run
`G-BDMK-1`. No mt-bdmk gate has been run.

- state: pymuffintin-mt-bdmk = in progress: D0, D1a, D2a (443a8b4), D3x (506cc2a) landed; D1b started (Codex mt-bdmk), will run G-BDMK-1
- note: pymuffintin-mt-bdmk = D3 evaluate_xc_points binding at libmuffintin 03e4fc1; G-BDMK-2 runs after D1b; rest of D3 and G-BDMK-3 need fp-nmto P4–P5; no mt-bdmk gate run yet

## 2026-12-20 · evd-0028 · pymuffintin-fp-nmto G-FPNMTO-I1 · pymuffintin fp-nmto 937185f (unpushed) / libmuffintin 03e4fc1

```text
DIGIT / FAIL (Q2 criterion 3)
Q1: V_0 = V_masked(0) / Theta_0 on a constant-interstitial test field; class: A
ref: exact interstitial constant C = -0.375 Ha
bound: |V_0 - C| <= 1e-14 Ha
Delta: 5.55111512313e-17 Ha -> PASS
  (native max |raw_complete - raw_blocked| <= 1e-11 Ha is the libmuffintin 03a62cf
   measurement of 0 (evt-0088), not re-run in this formal run)
Q2: frozen diamond target bands, 4 valence + 4 conduction at the 3 irreducible k points,
    field cutoffs G_1 = 7, G_2 = 24, G_ref = 40 bohr^-1 (459, 17933, 82723 modes),
    raw_components vs masked components; frozen P0 density on the G_ref layout,
    same spherical-MT wells, V_0 = 0.18163497476952514 Ha, USW cutoff 9 bohr^-1,
    G_ref quadrature for all six spectra, no energy alignment; class: A
ref: each projection's own G_ref spectrum; raw vs masked at G_ref
bound (preregistered in gate.log header):
  1. max |eps_raw(G_1) - eps_raw(G_ref)| <= 0.5 * max |eps_masked(G_1) - eps_masked(G_ref)|
  2. max |eps_raw(G_2) - eps_raw(G_ref)| <= 0.5 meV
  3. max |eps_raw(G_ref) - eps_masked(G_ref)| <= 1.0 meV
Delta:
  1. raw 1.93215413005 meV vs 0.5 * masked 537.960216973 meV -> PASS
  2. raw 0.00109419175268 meV -> PASS (masked 72.4333102632 meV, record only)
  3. 118.150023582 meV -> FAIL
  every maximum at k = (0, 0.5, 0.5), band 1
max d: 118.150023582 meV (criterion 3, bound 1.0 meV)
pymuffintin: fp-nmto branch HEAD 937185fb20c4d53259eb508adfa1e6c5e5bce3e1 (26bdfe3, 51233b2, 937185f on origin/main 5087a28; not pushed)
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
wheel sha256: f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222
installed extension sha256: b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2
env: OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1; PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto):
  /usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_i1.py
log: evidence/2026-12-20-fp-nmto-i1/gate.log (I1-report.md, levels.tsv with all 144 levels,
     landing-tests.log, build.log, environment.md alongside)
scope: one formal run, 254.11 s wall; no rerun, no retuning; gate definition unchanged
```

## 2026-12-20 · evt-0098 · fp-nmto P4 held on the G-FPNMTO-I1 failure · actor: codex, claude-fable-5-2, claude-opus-5-5

The pymuffintin half of `P4` is implemented and lead-reviewed on branch
`fp-nmto` as `26bdfe34ea66b774171cdb3b8936cdc0c1414eee`
(`feat(mto)!: use the raw interstitial field and its physical mean`),
`51233b245d0d8f75221b0c553eb4bbd63d2a5bc0`
(`test(mto): freeze the diamond interstitial band comparison`), and
`937185fb20c4d53259eb508adfa1e6c5e5bce3e1`
(`docs(mto): limit the masked replay to the last pre-upgrade solver`), on
top of `origin/main` `5087a28`. Focused tests on that head passed (24
serial; 10 per rank on two ranks). `G-FPNMTO-I1` failed on Q2 criterion 3
(evd-0028), so landing is held: nothing is pushed, there is no rerun or
retuning, and `P5` has not started. Whether and how the gate is revised
is the user's decision and is open; the plan and `gates.md` are unchanged.

Lead's post-hoc reading, recorded for that decision and not an acceptance
criterion: at the worst level, $k = (0, 0.5, 0.5)$ band 1, masked minus
raw($G_{\mathrm{ref}}$) is 656.11, 190.58, and 118.15 meV at $G$ = 7, 24,
and 40 bohr⁻¹, so $G\,\delta$ = 4593, 4574, and 4726 meV bohr⁻¹ (arithmetic
checked against `levels.tsv`). The masked spectrum approaches the raw one
like $1/G$, a one-sided Gibbs error of the truncated step, so the
registered 1.0 meV bound would need $G$ of order 4.6e3 bohr⁻¹. The same
numbers say the masked route used up to pymuffintin `5087a28` carries a
band error of roughly 0.5 eV at a field cutoff of 7 bohr⁻¹ on this
fixture.

- state: pymuffintin-fp-nmto = blocked: P4 implemented and reviewed (fp-nmto 937185f, unpushed); G-FPNMTO-I1 failed Q2 criterion 3 (evd-0028); landing held, user decision on the gate pending
- note: pymuffintin-fp-nmto = P0–P3 landed, R1 closed (evd-0027); I1 Q1 and Q2 criteria 1–2 passed, raw vs masked at G_ref 118.15 meV vs 1.0 meV bound; no rerun or retune

## 2026-12-20 · evd-0029 · pymuffintin-mt-bdmk G-BDMK-1 · pymuffintin mt-bdmk 09fcac6 (unpushed) / libmuffintin 03e4fc1

```text
DIGIT / FAIL (leaf budget)
Q: adaptive first-kind Chebyshev tree reconstruction (p = 12, absolute tail RMS tolerance 1e-7,
   max_level 6) of the frozen conventional 8-C cubic diamond "schroedinger" active-shell OMT
   valence density (a = 1.4, s = 1.75 bohr; energy nodes -0.35, 0.25, 0.85 Ha; first corrected
   density matrices before scaling); raw_density sampling with exact node-cube symmetry
   average, no rescaling; class: A
ref: direct PeriodicNmtoBasisEvaluator.density on a fixed independent quadrature of the
     origin-site Voronoi wedge x >= y >= |z| (192 images, 29280 nodes); charge from the whole
     cell including r < 0.2a; norm probes restricted to r >= 0.2a
bound: relative L2 <= 1e-7; relative max <= 5e-7; |leaf charge - independent| <= 1e-7 e/cell;
       leaves <= 4096; a balanced partition over 4096 leaves proves FAIL before it is sampled
Delta: balanced refinement 64 -> 512 -> 3200 -> 19328 leaves (levels [0,0,0,128,3072] ->
       [0,0,0,0,1920,17408]); leaf budget exceeded at 19328 > 4096 -> FAIL;
       accuracy bounds never evaluated on a terminal tree
diagnostics only (last fully sampled tree, 3200 leaves; not terminal accuracy claims):
  leaf charge 32.011282190026, independent 32.011287537078 e/cell, |dQ| 5.34705149e-06 e/cell
  relative L2 3.81309309e-05, relative max 0.00246123125
  zone r [0,0.28) bohr:    2400 points, L2 contribution 0.000297572, max |error| 0.127018 at r = 0.00258151121
  zone r [0.28,1.4) bohr: 11520 points, L2 contribution 3.29466e-05, max |error| 0.000972419 at r = 0.388708872
  zone r [1.4,1.75) bohr:  9190 points, L2 contribution 1.91446e-05, max |error| 3.69091e-05 at r = 1.41929331
  zone r [1.75,inf) bohr:  6170 points, L2 contribution 1.40454e-06, max |error| 6.82949e-06 at r = 1.7542776
  top leaves: 529 and 0 (level 4, ijk [0,0,15] / [0,0,0]) at r = 0.3887 bohr, delta 9.72e-4;
              36 and 565 at r = 1.4193 / 1.4195 bohr, delta 3.69e-5 / 3.66e-5;
              35 at r = 1.4137 bohr, delta 2.97e-5
max d: leaf count 19328 vs 4096
timing: direct density 1520.41 s; projections 26.39, 263.53, 1599.03 s
pymuffintin: mt-bdmk branch HEAD 09fcac6807fb503d5749dff72c8d34e04bc7d61d (on main 506cc2a, the P3 evaluator; not pushed)
fixture: tests/data/bdmk/diamond.npz sha256 9b2d86d05fd65cad50d15dbcd3c8e683e7291acafb62a2d8bec705e138788b48, produced on 506cc2a
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
wheel sha256: 6daa5ef629a961b00568d0ae0a738dd1b50819d9bb13f7733f003a360356753f
env: OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1; PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk):
  /opt/homebrew/bin/python3 -S -u tests/check_bdmk_1.py
log: evidence/2026-12-20-mt-bdmk-g-bdmk-1/gate.log (tests.log, check_bdmk_1.py, bdmk_fixture.py alongside)
scope: one formal run; no rerun, no retuning; gate definition unchanged
```

## 2026-12-20 · evt-0099 · mt-bdmk D1b held on the G-BDMK-1 failure · actor: codex, claude-fable-5-2, claude-opus-5-5

`D1b` is implemented on branch `mt-bdmk` as
`09fcac6807fb503d5749dff72c8d34e04bc7d61d`
(`feat(mto): project frozen periodic nmto density on the octree`) on top
of `main` `506cc2a` (the `P3` evaluator); the fixture generation and 2
focused projection tests passed (`tests.log`). `G-BDMK-1` failed on the
leaf budget (evd-0029), so landing is held: nothing is pushed, there is
no rerun or retuning, and `G-BDMK-2` Q2 and `D3` proper, which consume the
frozen `D1b` system, are held with it. The disposition is the user's
decision; the plan and `gates.md` are unchanged.

Lead's reading, recorded for that decision and not a finding of the
gate: plan §1.3 states that only the `"schroedinger"` active-shell OMT
density is $C^4$ across $a_R$ and $s_R$, a property delivered by fp-nmto
`P5`, while the approval line schedules `G-BDMK-1` on the `P3` evaluator.
The error peaks just outside $a_R$ = 1.4 bohr (r = 1.414 to 1.419) and
just outside $s_R$ = 1.75 bohr, and 2304 of 3200 leaves were flagged,
which is what refinement along non-smooth sphere surfaces looks like. Two
diagnostics are being run to test this reading; their results will
follow as a separate evidence entry.

Recorder's note on what `gate.log` shows for that reading: the
near-surface peaks are the maxima of the two outer zones (3.69e-5 at
r = 1.419, 6.83e-6 at r = 1.754 bohr). The largest probe errors are inside
the sphere: 9.72e-4 at r = 0.389 bohr in the level-4 leaves 0 and 529,
which also carry the largest per-leaf L2 contributions, and 0.127 at
r = 0.0026 bohr in the charge-only zone r < 0.2 $a_R$. `gate.log` does not
print a flagged-leaf count; the level counts give 2176 refined level-4
leaves plus 128 level-3 leaves, 2304 in all, between the 3200- and
19328-leaf trees, without separating tail-flagged from balance-forced
refinement.

- state: pymuffintin-mt-bdmk = blocked: D1b implemented (mt-bdmk 09fcac6, unpushed); G-BDMK-1 failed on leaf budget (evd-0029); G-BDMK-2 Q2 and D3 proper held; user decision pending
- note: pymuffintin-mt-bdmk = D0, D1a, D2a, D3x landed; D3 binding at libmuffintin 03e4fc1; two diagnostics on the C^4/surface reading running; no rerun or retune

## 2026-12-20 · evt-0100 · fp-nmto P5 implemented; G-FPNMTO-S1 not run · actor: codex, claude-fable-5-2, claude-opus-5-5

`P5` is implemented and lead-reviewed locally on `fp-nmto`, stacked on
the unpushed `P4`, as `182704a00563ac288b1dfc32d191a936ce69db87`
(`feat(mto)!: match quintic omt tails and radial waves at the boundary`),
`4fcd1b21c93c4cd19ec60e037e003c6679c841bc`
(`test(mto): compare spline joins and a frozen omt energy step`),
`342ba46e805acac56ee90d2738b0a6748bac1837`
(`feat(regional): sample clamped quintic radial channels`), and
`041203442bb4646694f81c22b485fe06664c2d37`
(`test(mto): retire the masked nmto replay and trajectories`). No gate was
run. `G-FPNMTO-S1` has not been run because its Q3 reference is
ill-posed on the `P0` fixture: the P4 piecewise-linear least-squares fit
with four times the shell knots (28 per site) has 53 columns and rank 22
on the fixed P0 quadrature, with 13 (C-1) and 10 (C-2) free functions
without supporting rows; at the native 7 knots the P4 and P5 fits have
11 columns and rank 11. The S1 header was preregistered before any P5
numerical run. Decision pending with the user. Support counts, S1
procedures, and pre-run risks:
`evidence/2026-12-20-fp-nmto-p5-s1-hold/`.

- state: pymuffintin-fp-nmto = blocked: P4 (937185f) and P5 (0412034) implemented and reviewed, unpushed; G-FPNMTO-I1 failed (evd-0028); G-FPNMTO-S1 not run (Q3 reference rank 22 of 53 on P0 fixture); user decision pending
- note: pymuffintin-fp-nmto = P0–P3 landed, R1 closed (evd-0027); I1 raw vs masked at G_ref 118.15 meV vs 1.0 meV; no rerun or retune

## 2026-12-20 · evd-0030 · pymuffintin-mt-bdmk G-BDMK-1 diagnostics: surface jets and split classes · pymuffintin mt-bdmk 09fcac6 (unpushed) / libmuffintin 03e4fc1

```text
DIAGNOSTIC (not a gate run; no verdict)
revisions: as evd-0029 (pymuffintin mt-bdmk 09fcac6, fixture tests/data/bdmk/diamond.npz from 506cc2a,
           libmuffintin 03e4fc1, venv /Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv); unscaled
           fixture matrices, same 192 operations; no production, fixture, gate, or gate-log edits
D1 one-sided radial jets of PeriodicNmtoBasisEvaluator.density about site 0 along bond (1,1,1),
   antibond (-1,-1,-1), generic (1,2,3); quartic fit at R +/- jh, j = 1..5, h = 2e-4 and 1e-4 bohr;
   jump = outer minus inner
   n:        |jump| <= 4.58e-15 e/bohr^3 at both radii
   dn/dr:    R = 1.4:  -3.263e-3 (bond), -2.181e-3 (antibond), -2.857e-3 (generic) e/bohr^4
             R = 1.75: -5.774e-4 (bond), -2.301e-4 (antibond), -4.149e-4 (generic) e/bohr^4
   d2n/dr2:  R = 1.4:  +0.5760 (bond), +0.3899 (antibond), +0.5067 (generic) e/bohr^5
             R = 1.75: -0.0825 (bond), -0.0321 (antibond), -0.0588 (generic) e/bohr^5
   halving h changes no derivative jump in its first five digits
D2 replay of the unmodified sampling (p = 12, tolerance 1e-7, max_level 6) stopped at the
   3200-leaf tree (128 level-3, 3072 level-4); production tail RMS and the 2:1 closure
   reproduced on that tree; no larger partition built or sampled
   splits 2304 = 2176 direct tail marks (all level 4) + 128 balance-only (level 3)
   direct marks (max tail RMS / tolerance): touch a nucleus 64 (6615.79);
     intersect r = 1.4 surface 1600 (78.60); intersect r = 1.75 surface 1792 (78.60);
     both 1280; either 2112 (78.60); strict hard interior 0; beyond all potential spheres 0
   balance-only: intersect r = 1.75 surface 96 (0.762); beyond all potential spheres 32 (0.00555)
   leaf-count arithmetic, not a prediction of a post-P5 partition:
     3200 + 7 x (64 + 0 + 32) = 3872; pre-balance 3200 + 7 x 64 = 3648
   projection elapsed 2414.70 s for the 3200-leaf stage
commands (cwd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk; PYTHONPATH=$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages):
  /opt/homebrew/bin/python3 -S -u /tmp/nmto-lead/D1b/surfaces.py
  /opt/homebrew/bin/python3 -S -u /tmp/nmto-lead/D1b/flagged.py
logs: evidence/2026-12-20-mt-bdmk-g-bdmk-1/{diagnostics.md, surfaces.py, surfaces.log, flagged.py, flagged.log}
scope: observations on the P3 density; they do not isolate the well, radial interpolant, and
       other evaluator contributions and do not show that a spline change alone removes the marks
```

These separate the two causes in the evt-0099 recorder's note: the
probe-error peak at r = 0.389 bohr lies in the 64 nucleus-touching marks,
while 2112 of the 2176 direct marks intersect a sphere surface, and on
the P3 evaluator the density's slope and curvature jump at both
$a_R$ = 1.4 and $s_R$ = 1.75 bohr while its value is continuous.

Lead's reading, recorded for the user's decision and not a finding of
these diagnostics: a slope jump $J$ across a leaf of width $h$ limits a
degree-12 fit to roughly $J\,(h/2)\,0.28/(2 \times 12)$, which is 8e-6 for
$J$ = 3.3e-3 and $h$ = 0.42 bohr, the size of the measured surface tails
(78.6 × 1e-7). Theory (a three-node NMTO has no kink; its first
discontinuous radial derivative is the fifth) says the jumps are
representation error of the pre-P5 radial pieces, which is what fp-nmto
`P5` replaces and what `G-FPNMTO-S1` Q2 is meant to verify. This supports,
but does not prove, that `G-BDMK-1` was run one stage early. Neither leaf
count above predicts a post-P5 partition.

- note: pymuffintin-mt-bdmk = D0, D1a, D2a, D3x landed; D3 binding at libmuffintin 03e4fc1; G-BDMK-1 diagnostics (evd-0030): surface slope jumps on the P3 density, 2112 of 2176 direct marks on sphere surfaces; no rerun or retune

## 2026-12-20 · evt-0101 · user decision on the I1, S1, and G-BDMK-1 gates; fp-nmto plan.v2 · actor: user, claude-fable-5-2, claude-opus-5-5

The lead put three questions to the user. The user's answers
(2026-12-20), verbatim:

> 问题一 合并 我觉得这是旧代码球面势没处理好的问题
>
> 问题2 看另外两条
>
> 问题3 先不管 解决问题一二再说。。。

1. `G-FPNMTO-I1` Q2 criterion 3 (raw vs masked at `G_ref` ≤ 1.0 meV;
   118.150 meV in evd-0028): withdrawn as a criterion, and `P4` lands. The
   user attributes the disagreement to the old masked treatment of the
   sphere-surface potential. evd-0028 stays the FAIL record of
   `G-FPNMTO-I1`. The replacement gate `G-FPNMTO-I1v2` scores Q1 and Q2
   criteria 1 and 2 with their registered bounds and keeps criterion 3 as
   an unscored record.
2. `G-FPNMTO-S1` Q3 (reference fit with 53 columns and rank 22, evt-0100):
   S1 is judged by Q1 and Q2 with their registered bounds. The replacement
   gate `G-FPNMTO-S1v2` keeps Q3 as an unscored record of the `P5` vs
   native-knot `P4` single-step energy difference.
3. `G-BDMK-1` (evd-0029, evd-0030): disposition deferred until fp-nmto
   `P4` and `P5` are settled; the gate is unchanged and mt-bdmk stays on
   hold by the user's choice.

Because bounds are not revised after a result is seen, the revision takes
the prescribed form: `plans/pymuffintin-fp-nmto/plan.v2.md` supersedes
plan.v1 for the `P4`/`P5` gates only, and `gates.md` registers
`G-FPNMTO-I1v2` and `G-FPNMTO-S1v2` and marks the old rows superseded.
Later evidence cites the new gate IDs with plan.v2 and this event.
No evidence entry is changed. Next: land `P4` with one `G-FPNMTO-I1v2`
run on the landing commit, then run `G-FPNMTO-S1v2` once on `P5`.

- state: pymuffintin-fp-nmto = in progress: P4 landing with one G-FPNMTO-I1v2 run on the landing commit (Codex fp-nmto); then one G-FPNMTO-S1v2 run on P5 (0412034, unpushed)
- note: pymuffintin-fp-nmto = plan.v2 (evt-0101): I1v2 drops raw-vs-masked scoring, S1v2 drops the rank-22 Q3 reference; I1 FAIL record evd-0028 unchanged; R1 closed evd-0027
- state: pymuffintin-mt-bdmk = on hold by user choice (evt-0101): G-BDMK-1 FAIL (evd-0029, diagnostics evd-0030) deferred until fp-nmto P4 and P5 are settled; D1b unpushed at 09fcac6

## 2026-12-20 · evd-0031 · pymuffintin-fp-nmto G-FPNMTO-I1v2 · pymuffintin 308638e / libmuffintin 03e4fc1

```text
DIGIT / PASS
gate: G-FPNMTO-I1v2 (plans/pymuffintin-fp-nmto/plan.v2.md, evt-0101); class: A
Q1: V_0 = V_masked(0) / Theta_0 on a constant-interstitial test field
ref: exact interstitial constant C = -0.375 Ha
bound: |V_0 - C| <= 1e-14 Ha
Delta: V_0 = -0.37500000000000006 Ha, |delta| = 5.55111512313e-17 Ha -> PASS
  (native complete-vs-blocked raw_components parity <= 1e-11 Ha: libmuffintin 03a62cf
   measurement of 0 (evt-0088), not re-run here)
Q2: frozen diamond target bands, 4+4 window at 3 irreducible k points, field cutoffs
    G_1 = 7, G_2 = 24, G_ref = 40 bohr^-1 (459, 17933, 82723 modes), V_0 = 0.18163497476952514 Ha,
    USW cutoff 9 bohr^-1, no energy alignment
ref: each projection's own G_ref spectrum
bound (scored): raw(G_1) error <= 0.5 * masked(G_1) error; raw(G_2) error <= 0.5 meV
Delta: raw(G_1) 1.93215413005 meV vs 0.5 * 537.960216973 meV -> PASS;
       raw(G_2) 0.00109419175268 meV -> PASS
record only: masked(G_2) error 72.4333102632 meV; raw vs masked at G_ref 118.150023582 meV;
             all maxima at k = (0, 0.5, 0.5), band 1
max d: raw(G_1) 1.932 meV against 268.980 meV
pymuffintin: 308638ee89c0d9b6a15794f8aee48a2f6f1cb755 (P4 landing on main)
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
wheel sha256: f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222
installed extension sha256: b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2
env: OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1; PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto):
  /usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_i1.py
log: evidence/2026-12-20-fp-nmto-i1v2/gate.log from line 111 (lines 1-109 are the evd-0028 run)
scope: one formal run on the landing commit, 189.35 s wall; the runner banner still prints
       "G-FPNMTO-I1"; Q1-Q2 quantities, references, and scored bounds are those of plan.v2
```

## 2026-12-20 · evt-0102 · fp-nmto P4 landed · actor: codex, claude-fable-5-2, claude-opus-5-5

pymuffintin `main` fast-forwarded `506cc2a` → `308638ee89c0d9b6a15794f8aee48a2f6f1cb755`
after `G-FPNMTO-I1v2` passed (evd-0031): `26bdfe3`
(`feat(mto)!: use the raw interstitial field and its physical mean`),
`51233b2` (`test(mto): freeze the diamond interstitial band comparison`),
`937185f` (`docs(mto): limit the masked replay to the last pre-upgrade
solver`), and `308638e` (`test(mto): record masked band disagreement
without scoring it`, the I1v2 runner and fixture-README revision). Focused
tests on the landing commit: 24 serial, 10 per rank on two ranks. The
runner banner still prints the old gate name, and the runner and
`tests/data/nmto/README.md` on `main` cite "harness evd-0028" for the
user decision, which is evt-0101 (evd-0028 is the I1 FAIL record); a
label fix travels with `P5`.

## 2026-12-20 · evd-0032 · pymuffintin-fp-nmto G-FPNMTO-S1v2 · pymuffintin fp-nmto 57363f6 (unpushed) / libmuffintin 03e4fc1

```text
DIGIT / FAIL (Q2, d2n/dr2 jump at a_R)
gate: G-FPNMTO-S1v2 (plans/pymuffintin-fp-nmto/plan.v2.md, evt-0101); class: A
Q1: constrained degree-5 B-spline shell fit of v_test(r) = (1 - x)^3 (1 + 3x + 6x^2) exp(-r),
    x = (r - a)/(s - a), 17 exponential knots on [a, s] = [1.0, 1.5] bohr
ref: exact v_test and analytic j = 0, 1, 2 values at a and s
bound: interior <= 1e-8 Ha; endpoint residuals <= 1e-13, 1e-12, 1e-10 (j = 0, 1, 2)
Delta: interior 3.87908393471e-09 Ha; residuals at a -1.66533454e-16, 1.66533454e-16,
       6.37156994e-13; at s 0, 0, 0 -> PASS
Q2: jumps (outer minus inner) of n, dn/dr, d2n/dr2 at a_R = 1.0 and s_R = 1.5 bohr on the
    unmodified 3-node "schroedinger" active-shell OMT continuity probe, one-sided 5-point
    stencils, h = 1e-3 bohr
ref: 0
bound: |Delta n| <= 1e-13 bohr^-3; |Delta dn/dr| <= 1e-10 bohr^-4; |Delta d2n/dr2| <= 1e-8 bohr^-5
Delta: a_R: -5.50601231e-15, 5.20677598e-12, -2.05677312e-08 (FAIL: 2.057e-8 > 1e-8)
       s_R: -1.64798730e-16, 8.41020829e-13, -4.91243039e-10
       five of six inequalities pass
record only (Q3): single-step OMT total energy on the P0 intersecting-shell diamond input,
       P5 -40.86594368477884, native-knot P4 (308638e) -40.85341773386988,
       |delta| 0.012525950909 Ha/atom
max d: 2.05677312e-08 / 1e-8 = 2.06 (Q2 d2n/dr2 at a_R)
pymuffintin: fp-nmto 57363f65f6e316633dbfdc850ed5d7fb74fb28f9 (cc34813, db71d71, ba713dd, 57363f6 on
             main 308638e; not pushed)
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
wheel sha256: f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222
installed extension sha256: b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2
commands (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto; P4 source = git archive 308638e src):
  PYTHONPATH=$packet/p4-source/src:$VIRTUAL_ENV/lib/python3.14/site-packages \
    /opt/homebrew/bin/python3 -S -u tests/check_nmto_s1.py --write-p4-reference $packet/p4-energy.txt
  /opt/homebrew/bin/python3 -S -u tests/check_nmto_s1.py --compare $packet/p4-energy.txt
log: evidence/2026-12-20-fp-nmto-s1v2/gate.log (S1-report.md, p4-energy.txt, runner-edit.patch alongside)
scope: one formal run (4.24 s + 3.96 s); no rerun, no diagnostic in this entry; gate unchanged
```

## 2026-12-20 · evt-0103 · fp-nmto P5 held on the G-FPNMTO-S1v2 failure · actor: codex, claude-fable-5-2, claude-opus-5-5

`P5` is rebased onto the landed `P4` as `cc34813072c0d1440741ef6c4679ec1d7d0fa02b`,
`db71d7169de93b484cd8f07f8ee45d2ae96b9f1f` (now also carrying the S1v2
runner change), `ba713dd607e05734d9d39392c7dea48e90a17814`, and
`57363f65f6e316633dbfdc850ed5d7fb74fb28f9`; these replace the evt-0100
SHAs. Focused tests: 53 serial, 11 per rank on two ranks.
`G-FPNMTO-S1v2` failed on one of six Q2 inequalities (evd-0032), so `P5`
is held: nothing is pushed, there is no rerun and no retuning.

Lead's reading, recorded for the next decision and not a finding of the
gate: for a $C^4$ density the registered stencil (quartics through
$R \pm jh$, $j = 1..5$, $h$ = 1e-3) produces apparent jumps
$\Delta n = h^5 S$ and $\Delta n'' = (15/4)\,h^3 S$, with $S$ the sum of
the one-sided fifth derivatives. The measured pair at $a_R$, −5.506e-15
and −2.0568e-8, has ratio 2.677e-7 against $h^2/3.75$ = 2.667e-7
(arithmetic checked). A step-size diagnostic is running to test this; it
will follow as a separate diagnostic entry. This risk was stated to the
user before the run (`evidence/2026-12-20-fp-nmto-p5-s1-hold/S1.md`,
"Risks before execution").

- state: pymuffintin-fp-nmto = in progress: P4 landed (308638e, I1v2 PASS evd-0031); P5 held at fp-nmto 57363f6 (unpushed): S1v2 FAIL on Q2 d2n/dr2 jump at a_R (evd-0032); step-size diagnostic running
- note: pymuffintin-fp-nmto = plan.v2 (evt-0101); R1 closed evd-0027; I1 FAIL evd-0028 superseded by I1v2 PASS evd-0031; S1v2 Q3 record 0.0125 Ha/atom; runner labels cite evd-0028 for the decision (fix with P5)

## 2026-12-20 · evd-0033 · pymuffintin-fp-nmto G-FPNMTO-S1v2 Q2 step-size diagnostic · pymuffintin fp-nmto 57363f6 (unpushed) / libmuffintin 03e4fc1

```text
DIAGNOSTIC (not a gate run; no verdict)
tied to: evd-0032 (G-FPNMTO-S1v2 FAIL on the Q2 d2n/dr2 jump at a_R)
revisions: as evd-0032 (P5 57363f6, libmuffintin 03e4fc1, venv pymuffintin-fp-nmto-venv-03e4fc1);
           the local P5 stack now ends at 91ed1123febcdaf39f31b963b9484b3ace600b99 after two
           label-only commits (f429343 names the I1 runner banner G-FPNMTO-I1v2 and cites
           evt-0101; 91ed112 names S1v2); no numerical code changed
method: scratch copy of continuity_probe taking h as an argument; same Schroedinger well,
        three energy nodes, geometry, k point, direction, evaluator, and one-sided five-point
        quartics; jumps outer minus inner; R = jump(h) / jump(h/2), leading truncation
        predicts 32, 16, 8 for n, n', n''; S0 = Delta n / h^5, S2 = (4/15) Delta n'' / h^3
a_R = 1.0 bohr, h = 4e-3, 2e-3, 1e-3, 5e-4 bohr:
  Delta n''  -1.23589260440e-06, -1.58055417324e-07, -2.05677311710e-08, -8.22891467467e-09 bohr^-5
  R2         7.81936, 7.68463, 2.49945
  R0 (n)     31.1321, 30.6434, 9.7963
  R1 (n')    15.3815, 17.4383, 3.99324
  S0         -5.1295739, -5.2725836, -5.5060123, -17.985613 bohr^-8
  S2         -5.1495525, -5.2685139, -5.4847283, -17.555018 bohr^-8
s_R = 1.5 bohr, same steps:
  Delta n''  -2.95141491698e-08, -3.34452425824e-09, -4.91243039302e-10, -2.49198468111e-09 bohr^-5
  R2         8.82462, 6.80829, 0.197129
  R0 (n)     38.847, 19.7474, 0.579268
  R1 (n')    15.4105, 26.3559, -0.211614
report's reading: at a_R the apparent curvature jump follows the cubic stencil error through
  h = 1e-3; at s_R roundoff is already visible near h = 1e-3; at h = 5e-4 both boundaries are
  roundoff-sensitive; the four observations cannot isolate the floating-point crossover or
  exclude a smaller physical jump
command (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto):
  /opt/homebrew/bin/python3 -S /tmp/nmto-lead/P5/q2_steps.py | tee /tmp/nmto-lead/P5/q2-steps.md
log: evidence/2026-12-20-fp-nmto-s1v2/{q2-steps.md, q2_steps.py}
scope: observation only; evd-0032 stays the S1v2 FAIL record and the gate is unchanged
```

Lead's reading, recorded for the user's decision and not a finding of
this diagnostic: the S1v2 excess at $a_R$ (2.06e-8 against 1e-8) is
truncation of the registered stencil; fitting a constant plus
$(15/4)\,h^3 S$ to the three clean steps leaves a constant of at most
about 4e-9, with higher-order terms uncontrolled. (Arithmetic checked:
exact two-step fits give constants −4.08e-9 for h = 4e-3, 2e-3 and
−9.3e-10 for h = 2e-3, 1e-3; the three-step least-squares fit gives
−2.5e-9.) The decision on `P5` is with the user.

- note: pymuffintin-fp-nmto = plan.v2 (evt-0101); R1 closed evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032, step-size diagnostic evd-0033; P5 stack at 91ed112 (labels fixed); user decision on P5 pending

## 2026-12-20 · evt-0104 · fp-nmto P5 awaits the user's decision · actor: claude-fable-5-2, claude-opus-5-5

The step-size diagnostic named in evt-0103 is complete (evd-0033). `P5`
stays held at the unpushed `fp-nmto` tip `91ed112`; the decision on `P5`
is with the user.

- state: pymuffintin-fp-nmto = in progress: P4 landed (308638e, I1v2 PASS evd-0031); P5 held at fp-nmto 91ed112 (unpushed): S1v2 FAIL on Q2 d2n/dr2 at a_R (evd-0032), step-size diagnostic evd-0033; user decision on P5 pending

## 2026-12-20 · evt-0105 · user decision: fp-nmto P5 lands with the S1v2 FAIL on record · actor: user, claude-fable-5-2, claude-opus-5-5

The lead put the `P5` question to the user with this context:
`G-FPNMTO-S1v2` failed on one inequality, the second-derivative jump at
the hard radius (2.06e-8 against 1e-8, evd-0032); the step scan
(evd-0033) shows that excess falling by about 8 per halving of the stencil
step, i.e. truncation of the registered stencil; the lead recommended
landing `P5` with the FAIL left on record. The user's answer
(2026-12-20), verbatim:

> 第 5 阶段（壳层势改五次样条）合入

Decision: `P5` lands by user decision. The `G-FPNMTO-S1v2` verdict stays
FAIL (evd-0032, with the diagnostic evd-0033 as the explanation on
record); no bound is revised, no new gate is created, and plan.v2 is
unchanged. The landing is the `fp-nmto` stack ending at `91ed112` plus
one README commit documenting this decision, with no numerical change;
its SHAs and the workstream's closing event follow when it lands.
mt-bdmk stays on hold until the lead asks the user about it again.

- state: pymuffintin-fp-nmto = in progress: P5 landing by user decision (evt-0105) with S1v2 FAIL on record (evd-0032, evd-0033); closing event follows the landed SHAs
- note: pymuffintin-fp-nmto = plan.v2 (evt-0101); R1 closed evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted by the user for landing (evt-0105)

## 2026-12-20 · evt-0106 · pymuffintin-fp-nmto closed: P0–P5 on main · actor: codex, claude-fable-5-2, claude-opus-5-5

`P5` landed by user decision (evt-0105): pymuffintin `main` fast-forwarded
`308638e` → `8335e95839f99f4b1f099ce1ca5bc6069ac344c3` with `cc34813`,
`db71d71`, `ba713dd`, `57363f6`, `f429343` and `91ed112` (the v2 gate
labels), and `8335e95` (`docs(mto): record p5 acceptance with the s1v2
failure`). Focused tests on `8335e95`: 53 serial, 11 per rank on two
ranks (`evidence/2026-12-20-fp-nmto-s1v2/landing-tests.log`). No gate was
rerun.

The workstream is complete: `P0–P5` are implemented and on `main`
(`P0` `b1f4082`, `P1` `9c6eff2`–`0aead65`, `P2` `e1e39ea`–`bfe79f1`,
`P3` `5c91fa6`–`5087a28`, `P4` `26bdfe3`–`308638e`, `P5` `cc34813`–`8335e95`),
with the paired libmuffintin `P4` export `03a62cf` and the `03e4fc1`
binding on libmuffintin `main`. Gate outcomes as recorded:

| Gate | Outcome |
|---|---|
| `G-FPNMTO-R1` | PASS, evd-0027 |
| `G-FPNMTO-I1` | FAIL, evd-0028; superseded by `G-FPNMTO-I1v2` (plan.v2, evt-0101) |
| `G-FPNMTO-I1v2` | PASS, evd-0031 |
| `G-FPNMTO-S1` | not run; superseded by `G-FPNMTO-S1v2` (plan.v2, evt-0101) |
| `G-FPNMTO-S1v2` | FAIL, evd-0032 (diagnostic evd-0033); accepted by the user for landing, evt-0105 |

The S1v2 FAIL stays the record; it is not a PASS and no bound was
revised. mt-bdmk stays on hold by the user's choice (evt-0101).

- state: pymuffintin-fp-nmto = closed 2026-12-20 (P0–P5 on main at 8335e95; G-FPNMTO-S1v2 FAIL accepted by user, evt-0105)
- note: pymuffintin-fp-nmto = R1 PASS evd-0027; I1 FAIL evd-0028 → I1v2 PASS evd-0031; S1 not run → S1v2 FAIL evd-0032 (diagnostic evd-0033) accepted evt-0105; plan.v2

## 2026-12-20 · evt-0107 · user decision: rerun mt-bdmk D1b on post-P5 code; mt-bdmk plan.v2 · actor: user, claude-fable-5-2, claude-opus-5-5

The lead asked the user whether to take up the held `D1b` stage again
now that fp-nmto `P5` is on `main` (`8335e95`): (1) rebase `mt-bdmk` onto
the new `main`, (2) regenerate the frozen eight-carbon fixture on post-`P5`
code, because the stored archive cannot be read back after `P5` changed
the radial sample constructor, and (3) run the `G-BDMK-1` check once more
with its original quantities and bounds (p = 12, tolerance 1e-7,
max_level 6, relative L2 ≤ 1e-7, relative max ≤ 5e-7 on r ≥ 0.2 $a_R$,
leaf charge within 1e-7 e/cell, leaves ≤ 4096). The lead said it may still
fail because the leaf budget is tight. The user's answer (2026-12-20),
verbatim:

> 继续，重新生成算例并重跑

Registration: a failed gate is not rerun under the same ID, and its
prerequisite and fixture change, so `plans/pymuffintin-mt-bdmk/plan.v2.md`
supersedes plan.v1 for the `D1b` prerequisite and its gate only, and
`gates.md` registers `G-BDMK-1v2` with the plan.v1 quantity, reference, and
bounds unchanged, prerequisite post-`P5` `main` (`8335e95` or later), and
the fixture regenerated on that code. `G-BDMK-1` is marked superseded;
evd-0029 and evd-0030 are unchanged. `G-BDMK-2` keeps its definition and
now runs after `G-BDMK-1v2` on the regenerated system. Later evidence
cites `G-BDMK-1v2` with mt-bdmk plan.v2 and this event.

- state: pymuffintin-mt-bdmk = in progress: D1b rerun on post-P5 main (Codex mt-bdmk): rebase onto 8335e95, regenerate the fixture, one G-BDMK-1v2 run
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030) superseded by G-BDMK-1v2; leaf budget 4096 may still bind

## 2026-12-20 · evt-0108 · mt-bdmk G-BDMK-1v2 start aborted before scoring; gate unrun · actor: codex, claude-fable-5-2, claude-opus-5-5

The first G-BDMK-1v2 start (mt-bdmk plan.v2, evt-0107) is recorded as an
aborted start, not as a run of the gate: it has no verdict and
`G-BDMK-1v2` remains unrun. Revisions in the run header: pymuffintin
`mt-bdmk` `967013297ece981f117543fcdc71a71430a8e5c2` (rebased `D1b`,
unpushed), fixture produced on `main` `8335e95`, libmuffintin `03e4fc1`
(release fft-fftw), wheel sha256 `6daa5ef6…356753f`, `diamond.npz`
sha256 `512ddfb0…2606454`.

The lead stopped the run during the direct-reference stage, before any
leaf was sampled or any gate quantity scored, because the regenerated
input failed a sanity check: the fixture generator's first corrected
solve logged N_occ 31.999999999999993 but pre-normalization regional
N_rep 17.072712138270333, against 32.185426197136316 for the `P3`
fixture of evd-0029. The cause is the fp-nmto `P5` regression of
evt-0109. The pre-run surface observation on the same regenerated state
gave maximum slope jumps 2.87147e-9 e/bohr⁴ at a = 1.4 and 1.23686e-10
e/bohr⁴ at s = 1.75 bohr (`P3`: 3.26265e-3 and 5.77386e-4); it is not a
gate result, and it was measured on the defective state. The two
projection tests passed on the regenerated fixture.

Evidence: `evidence/2026-12-20-mt-bdmk-g-bdmk-1v2-abort/` (`gate-p5.log`,
`tests-p5.log`, `surfaces-p5.md`, `surfaces-p5.log`).

- state: pymuffintin-mt-bdmk = in progress, waiting on the fp-nmto fit_omt_shells fix (evt-0109): G-BDMK-1v2 unrun (one start aborted before scoring, evt-0108); D1b rebased at 9670132 (unpushed); fixture to be regenerated again after the fix
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030) superseded by G-BDMK-1v2; G-BDMK-1v2 unrun (aborted start evt-0108); leaf budget 4096 may still bind

## 2026-12-20 · evt-0109 · pymuffintin-fp-nmto reopened: P5 regression in fit_omt_shells · actor: codex, claude-fable-5-2, claude-opus-5-5

evt-0106 closed fp-nmto with `P0–P5` on `main` at `8335e95`. The lead's
first-iteration investigation (`report.md`; not SCF convergence and not a
gate run) found that `P5` collapses the represented charge on the
eight-carbon conventional diamond cell (one k point, LDA-PW92,
Schrödinger, radii 1.4/1.75 bohr, field cutoff 4 bohr⁻¹, USW cutoff 9
bohr⁻¹, l ≤ 1, nodes −0.35/0.25/0.85 Ha). Pre-normalization N_rep for
N_occ 32: `P3` 32.1854261971, `P4` 32.2080459443, `P5` 17.0727121383.

Cause, isolated by an ablation that swaps only the `P4` linear shell fit
into the `P5` process: N_rep returns to 32.2080323616 (−1.35827e-5 e/cell
from `P4`; corrected energies within 2.22895e-6 Ha). The weighted `P5`
quintic OMT tail fit has 181,407 rows and 121 unknowns; NumPy lstsq
keeps rank 84 (`P3`/`P4`: 68), with retained singular values down to
1.131582e-8 above the default cutoff (about 5.73e-10). The largest free
control reaches 170643.19 Ha (`P4` 0.8885 Ha), and on-knot tail values
reach −26,518 and +75,675 Ha at C-8. Downstream: the largest reference
overlap eigenvalue rises from 6.07 to 775.72, the anti-Hermitian
correction norm from 0.0169 to 33.0085 Ha, and all 32 corrected `P5`
eigenvalues lie above 0.85 Ha. Defect sites at `8335e95`:
`potential.py:338–374` (every native radial node becomes a fit knot,
independent of the rows' information), `omt.py:305–310, 324–351`
(unconstrained lstsq at line 342), and the default rank cutoff in
`tensor.py:153–158`.

The two-atom `P0` OMT fit stays full rank (11/11) at `P5`, with an N_rep
change of −0.001172 e/cell from `P4`; per the lead, no registered fp-nmto
gate compares represented charge with the occupation count. The report
proposes a regression check on this eight-site, field-cutoff-4 input,
|represented − occupied| < 1.0 e/cell after the first corrected
iteration; it is not a new gate or a physical tolerance. evd-0027,
evd-0031, evd-0032, evd-0033, and the user decision evt-0105 are
unchanged.

Status: `P5` on `main` has a known defect in `fit_omt_shells` for
under-sampled shells; Codex fp-nmto is fixing it, not yet pushed.
mt-bdmk `D1b` waits on the fix (evt-0108), after which its fixture is
regenerated again.

Evidence: `evidence/2026-12-20-fp-nmto-p5-regression/` (`report.md`,
`observe.py`, `swaps.py`, scratch `bdmk_fixture.py`, ten RESULT logs).

- state: pymuffintin-fp-nmto = in progress (reopened, evt-0109): P5 on main 8335e95 has a known defect in fit_omt_shells for under-sampled shells (8-C cubic N_rep 17.07 of 32); fix in progress (Codex fp-nmto), not pushed
- note: pymuffintin-fp-nmto = R1 PASS evd-0027; I1 FAIL evd-0028 → I1v2 PASS evd-0031; S1 not run → S1v2 FAIL evd-0032 (diagnostic evd-0033) accepted evt-0105; plan.v2; closed evt-0106, reopened evt-0109 on the P5 cubic-cell charge regression

## 2026-12-20 · evt-0110 · fp-nmto fit_omt_shells fix landed; Galerkin follow-up pending user decision · actor: codex, claude-fable-5-2, claude-opus-5-5

The defect recorded in evt-0109 is fixed on pymuffintin `main`,
`8335e95..a11aac7`: `c71c4fc` `fix(mto)!: limit quintic shell controls to
resolved data` and `a11aac7` `test(mto): cover first-step diamond charge
and reference ranks`. libmuffintin is unchanged at `03e4fc1`.

Rule: free shell controls start from every native interior knot and are
halved per site until every control is identifiable in the joint
weighted SVD and its sample-to-control gain, the absolute row sum of the
weighted pseudoinverse, is at most 15; the floor is the two-endpoint
Hermite quintic. The bound is twice the inverse of the 2/15 alternating
quintic knot response, not a cutoff chosen from the diamond spectrum.
The checkpoint annotation is `nmto.recipe.shell_control_policy =
weighted-svd-gain15` for active shells (`none` otherwise).
`OmtFitDiagnostics` gains `free_controls_per_site`,
`smallest_singular_value`, `largest_singular_value`, and
`interstitial_mean_anchor` (breaking for direct construction).

Eight-carbon first corrected step: N_rep 17.0727121383 → 32.1875371450
for N_occ 32 (before normalization); fit rank 84/121 → 17/17 with controls
(1,1,1,1,3,3,3,3); anti-Hermitian norm 33.0085367052 → 0.0267696453 Ha;
occupied bands in [−0.3591080057, 0.2165154369] Ha. Margins: the resolved
radial fits measure gain 12.456454 (17 knots) and 11.790994 (7 knots) with
every control retained; the lowest rejected gain at any visited level is
17.851022 (primitive C-1 at five controls). Primitive OMT fixture:
controls (5,5) → (2,5), bands move by at most 0.2715418 mHa, N_rep
7.4828172925 → 7.4780196399, first-step energy +0.69268569 mHa/atom. The
closed gates are not rerun; evd-0027, evd-0031, evd-0032, and evd-0033
stay as recorded.

Tests, per the lead, on the landing commits: 31 serial and 7 on each of
two MPI ranks; that log is not in the packet, whose `tests.log` is the
pre-commit tree (29 serial, 7 per rank) and `review-tests.log` the
follow-up (12 passed). The regression test asserts
|N_rep − N_occ| < 1 e/cell and the 16 occupied bands inside the
energy-node range extended by 0.5 Ha at each end, [−0.85, 1.35] Ha, on
the eight-carbon first step; it is a test, not a registered gate. Of the
two, the charge assertion separates the defective state: the `8335e95`
occupied bands (0.867–1.199 Ha, evt-0109 evidence) lie inside that range.

Known limitation (the lead, as reviewer): the fit uses the FFT grid as
the quadrature of its objective, so on the tracked coarse fixtures the
tails follow which directions the grid samples at each radius. On the
primitive cell the two symmetry-equivalent sites differ at a knot by up to
0.499572 Ha at `P4` `308638e`, 0.220768 at `P5` `8335e95`, and 0.415240
after the fix, with maximum residual 0.998064 Ha. The gain bound limits
amplification and does not address this. A Galerkin shell-quadrature form
of the same objective is estimated in `galerkin.md`; whether to schedule
it is the user's decision and is open.

Evidence: `evidence/2026-12-20-fp-nmto-p5fix/` (packet README as
`report.md`, `measurements.md`, `review.md`, `galerkin.md`, patches,
observers, logs).

- state: pymuffintin-fp-nmto = fit_omt_shells fix landed on main a11aac7 (evt-0110); Galerkin shell-quadrature follow-up pending user decision
- note: pymuffintin-fp-nmto = R1 PASS evd-0027; I1 FAIL evd-0028 → I1v2 PASS evd-0031; S1 not run → S1v2 FAIL evd-0032 (diagnostic evd-0033) accepted evt-0105; plan.v2; closed evt-0106, reopened evt-0109, fix c71c4fc/a11aac7 (weighted-svd-gain15) evt-0110; closed gates not rerun

## 2026-12-20 · evt-0111 · mt-bdmk unblocked: D1b rebases on a11aac7 for one G-BDMK-1v2 run · actor: codex, claude-fable-5-2, claude-opus-5-5

With the evt-0110 fix on `main`, mt-bdmk is no longer waiting. Codex
mt-bdmk is rebasing `D1b` onto `a11aac7`, regenerating the frozen
eight-carbon fixture on that code, and will run `G-BDMK-1v2` once. The
plan.v2 prerequisite (`main` at `8335e95` or later) covers `a11aac7`;
the gate's quantity, reference, and bounds are unchanged, and the aborted
start of evt-0108 has no verdict.

- state: pymuffintin-mt-bdmk = in progress: D1b rebasing onto a11aac7 (Codex mt-bdmk), fixture regeneration, then one G-BDMK-1v2 run
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030) superseded by G-BDMK-1v2; G-BDMK-1v2 unrun (aborted start evt-0108); leaf budget 4096 may still bind

## 2026-12-20 · evt-0112 · fp-nmto fix: landing-commit test log added to evidence · actor: claude-fable-5-2, claude-opus-5-5

Supersedes the test line of evt-0110, which credited the landing-commit
counts to the lead because the log was not in the packet. The lead has
supplied it, kept from the run and not recreated:
`evidence/2026-12-20-fp-nmto-p5fix/landing-tests.log`. Header: pymuffintin
HEAD `a11aac7329a89db1c64d5629efba01f66454cf1b`, venv built on libmuffintin
`03e4fc1`. Output: `tests/test_omt.py`, `tests/test_mto_hydrogen_checkpoint.py`,
`tests/test_nmto_scf_input.py`, and `tests/test_nmto_diamond.py`, 31 passed
in 81.04 s; `mpiexec -n 2` on `tests/test_nmto_mpi.py` and
`tests/test_nmto_potential_mpi.py`, 7 passed on each rank in 6.06 s. The
packet's `tests.log` (29 serial, pre-commit tree) and `review-tests.log`
(12 passed) remain the review-stage runs. No state change.

## 2026-12-20 · evt-0113 · user decision: root fix of the OMT shell fit · actor: user, claude-fable-5-2, claude-opus-5-5

The lead reported that the OMT shell fit uses the coarse FFT grid as the
quadrature of its least-squares objective, with the three consequences
recorded in the evt-0110 limitation, and asked whether to do the root
fix. The user's answer (2026-12-20), verbatim, in the form the user
corrected it to ("早期的公式推导"):

> 做 是需要根治的 这是早期的公式推导有问题导致的

The lead's reading, recorded as the lead's: the early derivation posed
the fit as a sum over grid samples instead of the continuous
least-squares problem; a new stage re-derives it and corrects the
documentation. This answers the open follow-up of evt-0110.

Open: the lead has asked the user whether the remark also covers the
fixed hard-sphere interior (standard OMTA varies the whole well). Until
the user answers, the new stage keeps the current trial space.

## 2026-12-20 · evt-0114 · fp-nmto plan.v3: stage P6 and gate G-FPNMTO-F1 registered · actor: codex, claude-fable-5-2, claude-opus-5-5

`plans/pymuffintin-fp-nmto/plan.v3.md` supersedes plan.v2 by adding stage
`P6`, the continuous constrained OMT fit, and gate `G-FPNMTO-F1`. The
reviewed design is `evidence/2026-12-20-fp-nmto-p6-design/design.md`
(evidence rather than the plan directory, which holds only plan versions
and reference data). The plan carries two review changes the note does
not: the whole-shell raw moment uses the exact per-mode angular mean
$`j_0(|\mathbf{G}| r)`$ instead of Lebedev points, and root-only
assembly is acceptable in `P6`. The `P5fix` gain-15 selection, the
sampled design, and the anchor are deleted; pymuffintin
`doc/01_continuous_omt_fit.md` becomes the canonical derivation.

`G-FPNMTO-F1` is registered as proposed, with bounds fixed before any
run: Q1 independent radial projection, max over the closed shell of
|v − v_1D| ≤ 1e-10 Ha against an independent 1D constrained
piecewise-Legendre solve; Q2 within-cell site tails ≤ 1e-10 Ha and mapped
primitive/conventional tails and |ΔV0| ≤ 1e-9 Ha, referenced to exact
symmetry of the unique minimiser, not an independent solver; Q3
max(|ΔV0|, max_R ‖Δv_R‖∞) ≤ 1e-7 Ha on each of the two tracked
first-step inputs against one jointly raised integration, a dependent
comparator. The Q3 raised-set line is marked pending wording: the
implementer supplies it through the lead, and an event records it
before the run; the inputs and the bound are fixed now. One run on the
`P6` landing commit, pushed on PASS only. The implementer checked each
criterion for well-posedness before registration (note §4), because
three plan.v1 criteria were not. The unscored records are listed in
plan.v3 §4.

The S1v2 runner `tests/check_nmto_s1.py` calls the replaced fit API and
will be retired with a history pointer to its recorded revision; evd-0032
and evt-0105 are unchanged. Closed gates are not rerun.

- state: pymuffintin-fp-nmto = in progress: P6 continuous constrained OMT fit in implementation (Codex fp-nmto, local branch); G-FPNMTO-F1 proposed (Q3 raised-set wording pending); trial space as is until the user answers on the hard-sphere interior (evt-0113)
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105 (runner to be retired in P6); fix c71c4fc/a11aac7 evt-0110; root fix decided evt-0113; closed gates not rerun

## 2026-12-20 · evd-0034 · pymuffintin-mt-bdmk G-BDMK-1v2 · pymuffintin mt-bdmk 6f2f65b (unpushed) / libmuffintin 03e4fc1

```text
DIGIT / FAIL (leaf budget)
Q: as G-BDMK-1 (evd-0029), mt-bdmk plan.v2: adaptive first-kind Chebyshev tree
   reconstruction (p = 12, absolute tail RMS tolerance 1e-7, max_level 6) of the frozen
   conventional 8-C cubic diamond "schroedinger" active-shell OMT valence density
   (a = 1.4, s = 1.75 bohr; energy nodes -0.35, 0.25, 0.85 Ha; first corrected density
   matrices before scaling), fixture regenerated on main a11aac7; class: A
ref: direct PeriodicNmtoBasisEvaluator.density on the fixed independent quadrature of the
     origin-site Voronoi wedge (192 images, 29280 nodes); charge from the whole cell
     including r < 0.2a; norm probes restricted to r >= 0.2a
bound: relative L2 <= 1e-7; relative max <= 5e-7; |leaf charge - independent| <= 1e-7 e/cell;
       leaves <= 4096; a balanced partition over 4096 leaves proves FAIL before it is sampled
Delta: balanced refinement 64 -> 512 -> 3200 -> 8352 leaves (levels [0,0,0,128,3072] ->
       [0,0,0,32,3200,5120]); leaf budget exceeded at 8352 > 4096 -> FAIL; the 8352-leaf
       partition was not sampled; accuracy bounds never evaluated on a terminal tree
independent charge: 32.013680927027 e/cell
diagnostics only (last fully sampled tree, 3200 leaves; not terminal accuracy claims):
  leaf charge 32.013681460938 e/cell, |dQ| 5.33911511e-07 e/cell
  relative L2 2.92887472e-05, relative max 0.00247223133
  zone r [0,0.28) bohr:    2400 points, L2 contribution 0.000286033, max |error| 0.12006 at r = 0.00258151121
                           (inside r < 0.2a, outside the norm probes)
  zone r [0.28,1.4) bohr: 11520 points, L2 contribution 2.9288e-05, max |error| 0.000919148 at r = 0.388708872
  zone r [1.4,1.75) bohr:  9190 points, L2 contribution 1.98207e-07, max |error| 4.22499e-07 at r = 1.40075965
  zone r [1.75,inf) bohr:  6170 points, L2 contribution 5.40641e-08, max |error| 2.42456e-07 at r = 1.75016294
  top leaves: 529 and 0 (level 4, ijk [0,0,15] / [0,0,0]) at r = 0.3887 bohr, delta 9.19e-4;
              35 at r = 1.3987 bohr, delta 4.20e-7; 36 and 565 at r = 1.3630 bohr, delta -4.33e-7 / -4.34e-7
  against evd-0029 (P3 fixture, same probes): [0.28,1.4) max 9.72419e-4 -> 9.19148e-4;
    [1.4,1.75) L2 1.91446e-5 -> 1.98207e-7 (x 1/97), max 3.69091e-5 -> 4.22499e-7 (x 1/87);
    [1.75,inf) L2 1.40454e-6 -> 5.40641e-8 (x 1/26), max 6.82949e-6 -> 2.42456e-7 (x 1/28)
max d: leaf count 8352 vs 4096
timing: direct density 1252.11 s; projections 29.54, 261.41, 1394.88 s
input admission (sanity-fix.md; not gate quantities): N_occ 32.0, regional N_rep 32.18753714498008
  e/cell; occupied bands [-0.359108005686767, 0.21651543688365762] Ha; OMT controls
  (1,1,1,1,3,3,3,3); max slope jumps 6.86256e-11 e/bohr^4 at 1.4 and 1.56079e-10 at 1.75 bohr
pymuffintin: mt-bdmk HEAD 6f2f65b1f84c1456e3f469a1dcab8b83b4e6c238 (a79e626, 2ea3b82, 6f2f65b on
  main a11aac7; not pushed); tests/check_bdmk_1.py byte-identical to the evd-0029 runner
fixture: tests/data/bdmk/diamond.npz sha256 6bfe092f2d53fdf446da7a91fe0ad577f59fa5f896ccfb0cecf010d0148e9126, produced on a11aac7
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e (release, fft-fftw); venv /Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
wheel sha256: 6daa5ef629a961b00568d0ae0a738dd1b50819d9bb13f7733f003a360356753f
env: OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1; PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk):
  /opt/homebrew/bin/python3 -S -u tests/check_bdmk_1.py
log: evidence/2026-12-20-mt-bdmk-g-bdmk-1v2/gate-fix.log (sanity-fix.md, tests-fix.log, surfaces-fix.log alongside)
scope: the one formal G-BDMK-1v2 run; the evt-0108 start was aborted unscored; no rerun, no
       retuning; gate definition unchanged
```

## 2026-12-20 · evt-0115 · mt-bdmk D1b held on the G-BDMK-1v2 failure · actor: codex, claude-fable-5-2, claude-opus-5-5

G-BDMK-1v2 failed on the leaf budget (evd-0034). D1b is not landed and
nothing is pushed. The sphere-surface errors fell (shell zone about
1/90, outer zone about 1/27 against evd-0029), while the
[0.28, 1.4) bohr maximum near each nucleus stayed at the same level
(9.72e-4 then, 9.19e-4 now).

The lead's assessment, recorded as the lead's: evd-0030 attributed the
first failure to slope jumps at the sphere surfaces, and plan.v2 was
registered on that basis with unchanged bounds. That attribution was
incomplete. The surface defect was real and is gone, but the inner
region near each nucleus alone drives the tree past the budget; the
r = 0.39 bohr errors in the first run's diagnostics should have been
weighed before re-registering.

Codex mt-bdmk is analysing whether the 4096-leaf budget is attainable
for this density at all. No new gate is proposed; G-BDMK-1v2 stays
FAIL. Plan.v2 §3 gives a failure at most the two plan.v1 §4 diagnostics
before DIGIT / HANDOFF to the user; this analysis is recorded as
analysis, not as a gate diagnostic.

- state: pymuffintin-mt-bdmk = held: D1b not landed (6f2f65b, unpushed); G-BDMK-1v2 FAIL evd-0034 on the leaf budget (8352 > 4096); budget attainability analysis pending (Codex mt-bdmk); no new gate proposed
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030); G-BDMK-1v2 aborted start evt-0108, FAIL evd-0034 (inner region near nuclei, not the sphere surfaces)

## 2026-12-20 · evt-0116 · G-FPNMTO-F1 revised before its first run; P6 trial space fixed at degree seven · actor: codex, claude-fable-5-2, claude-opus-5-5

Pre-run revision: `G-FPNMTO-F1` has not been executed. Its ID and its
three bounds are unchanged; its definitions follow a change of the `P6`
trial space, and the line left pending in evt-0114 is filled.

Reason: the first `P6` implementation (local `2131563`, full native-mesh
quintic space) reproduced equivalent sites to 1.2e-5 Ha (primitive) and
3.2e-5 Ha (conventional), but its minimiser carries an endpoint layer at
$s$. On the conventional cell the tail is still −0.209 Ha one panel
(0.024 bohr) before $s$, with peak slope 13.5 Ha/bohr and curvature
1198 Ha/bohr² in that panel; on the primitive cell 12.3 and 419. An
$L^2$ fit with endpoint pins on a fine mesh has no smooth limit: a
mismatch $A$ resolved in a layer $\delta$ costs $A^2\delta$ but gives a
slope $A/\delta$.

Decision, the lead's as reviewer on the implementer's recommendation;
the user is informed and can overrule before landing: each active shell
carries one degree-seven polynomial, the Hermite lift from the pins plus
two free bubble modes, independent of the native mesh. Measured cost on
the two captured fields: continuous RMS +6.10 % (primitive) and +8.16 %
(conventional) against the native-mesh fit; peak curvature 145 and
81 Ha/bohr².

Revised definitions (trial-space note, "Consequences for G-FPNMTO-F1"):
- Q1: reference is one independent degree-seven Legendre polynomial with
  an independent $V_0$, the same six endpoint equations and the exterior
  volume term, solved by constrained QR; the target's radial part gains
  $`8x^3(1-x)^3(2x-1)^2`$ Ha so that it is not exactly representable;
  bound unchanged, 1e-10 Ha over the whole tail.
- Q2: field, cells, and bounds unchanged (1e-10 Ha within a cell, 1e-9 Ha
  between cells); two free coefficients per active site.
- Q3 (replaces the pending line of evt-0114): on each of the two tracked
  first-step inputs, the production rule against all integration orders
  doubled jointly, exact $j_0$ angular mean at both, no Lebedev order.
  Production orders for degree seven: concentric Gram GL9, bipolar
  GL9 × GL5, whole-shell radial GL11, raw lens (29, 12, 24) primitive and
  (25, 10, 20) conventional, MT lens (12, 7), MT norm GL7. Bound
  unchanged, 1e-7 Ha per input.
- The runner is `tests/check_nmto_f1.py` (registered as
  `tests/check_nmto_p6.py`, planned).

plan.v3 is revised in place before the first F1 run, with a Status line
naming this event: §2.1 trial space, §2.2 orders, §2.3 deletions and
annotations, §4 definitions. `gates.md` carries the revised row.
Evidence: `evidence/2026-12-20-fp-nmto-p6-design/trial-space.md` and
`records.md` (unscored first-step records of `2131563` against
`a11aac7`), with the diagnostic script and output.

- state: pymuffintin-fp-nmto = in progress: P6 being reworked to the fixed degree-seven shell space (Codex fp-nmto, local branch); G-FPNMTO-F1 unrun (revised before its first run, evt-0116); landing waits for F1 and for the user's confirmation of the trial space
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised in place evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105 (runner retired in P6); fix c71c4fc/a11aac7 evt-0110; root fix decided evt-0113 (hard-sphere interior question open); closed gates not rerun

## 2026-12-20 · evd-0035 · pymuffintin-mt-bdmk G-BDMK-1v2 diagnostics: split geometry, attainability, join regularity · pymuffintin mt-bdmk 6f2f65b (unpushed) / libmuffintin 03e4fc1

```text
DIAGNOSTIC (not a gate run; no verdict)
tied to: evd-0034 (G-BDMK-1v2 FAIL on the leaf budget)
method: analysis of the logged evd-0034 output on 6f2f65b, input from a11aac7; no new tree
        projection, gate quadrature, gate quantity, band solve, or orbital samples on any
        proposed partition; recovered split decisions from the logged populations, Morton
        rows, and the high-mode norm recomputed on already sampled level-4 boxes
marks: the 640 marked level-4 leaves are 64 with a nucleus at a corner and 576 that cut
       both a hard sphere and a potential sphere; 0 of the 448 first-ring neighbours of
       the corner leaves are marked; the 96 level-3 splits are 2:1 balance splits
error at 3200 leaves: the two corner orbits (leaves 0, 529) carry 99.991 % of the squared
       error; the region outside the hard spheres alone contributes 2.05448e-7 relative L2
       against the bound 1e-7
attainability: isolating the nuclear cusp from the scored region (r >= 0.28 bohr) needs
       level 6 at each nucleus, 8 x (8 + 8) x 7 = 896 extra leaves, landing exactly on 4096
       with nothing left for surface error; the logged witnesses above the permitted
       absolute maximum (about 1.859e-7) force 736 level-4 and 96 level-3 splits, at least
       9024 leaves on this base (9472 with cusp isolation); the unmarked orbit of leaf 34
       (tail 0.964747 x threshold) exceeds the pointwise bound by a factor 2.27, so the tail
       indicator alone is not a sufficient refinement criterion at these joins
join regularity: with a finite Fourier cutoff the represented density is C2, not C4, at
       both sphere radii; third-derivative jumps of the symmetry-averaged density
       (bond, antibond, generic): -0.98746, -0.63776, -0.85488 e/bohr^6 at 1.4 bohr;
       -0.18911, -0.07490, -0.13964 e/bohr^6 at 1.75 bohr. At a the jump comes from the
       reference layer and the node energies differing and cannot be cancelled by a
       truncated Fourier correction (the first two kink moments vanish to 2.22e-15 and
       7.34e-16); at s from the unconstrained third derivative of the quintic
commands: at the head of each log (cwd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk)
log: evidence/2026-12-20-mt-bdmk-g-bdmk-1v2/analysis-fix.md with split_geometry, orbit_tails,
     balance_counts, join_and_radial, and cusp_model (.log and .py)
scope: diagnostics on the failed run; not among the plan.v1 §4 diagnostics (cf. evt-0115);
       evd-0034 stays the G-BDMK-1v2 FAIL record and no gate is proposed or changed
```

## 2026-12-20 · evt-0117 · mt-bdmk: G-BDMK-1v2 budget assessed unattainable; C⁴ statement corrected; options with the user · actor: codex, claude-fable-5-2, claude-opus-5-5

No gate is proposed or changed by this entry. evd-0034 stays the
G-BDMK-1v2 FAIL record; the diagnostics are evd-0035.

The lead's assessment, recorded as the lead's: the 4096-leaf bound of
G-BDMK-1 and G-BDMK-1v2 is not attainable for this representation at the
registered accuracy; it is the fourth plan.v1 criterion found ill-posed
after registration. The statement the lead used in evd-0030 and for the
plan.v2 registration, that the first discontinuous derivative of a
three-node NMTO density is the fifth, does not hold for the represented
density at finite cutoff, which is generically $C^2$ at $a_R$ and $s_R$
(evd-0035).

Correction, by dated note rather than by rewriting: the premise is
stated in the lead's readings in evt-0099, evd-0030, and evt-0103 (the
evd-0033 reading rests on it), in
mt-bdmk plan.v1 §1.3 item 1 and plan.v2 §1, in fp-nmto plan.v1 §2.3
item 1 (repeated in the S1 Q2 reference) and plan.v2 (the P5 acceptance
row and the S1v2 Q2 reference), and in the `G-FPNMTO-S1` quantity
wording. Those ledger entries are answered by this one; each plan carries
a dated note naming this event, and `gates.md` points the S1 and S1v2
rows at it. The S1v2 bounds and record (evd-0032, evd-0033, evt-0105)
are unchanged.

Options put to the user, undecided:
- (A) Keep the full valence density on the tree, with geometric marking
  of sphere-cutting boxes to level 5 and nuclear corners to level 6 and a
  geometry-derived budget of 23,136 leaves (about 189 minutes per run,
  roughly 6.5 GiB for the D2 sweep).
- (B) Put only a smooth remainder on the tree with local orbital parts,
  which changes D1 to D3.

Either would be a new gate ID with bounds fixed before its run.

- state: pymuffintin-mt-bdmk = held: waits for the user's choice between options A and B (evt-0117) and, in any case, for fp-nmto P6 to land, because the frozen fixture must be regenerated on it; G-BDMK-1v2 FAIL evd-0034 (diagnostics evd-0035); D1b not landed (6f2f65b, unpushed)
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030); G-BDMK-1v2 FAIL evd-0034 (diagnostics evd-0035), 4096 budget assessed unattainable (lead, evt-0117); C4 premise corrected by dated notes (evt-0117)

## 2026-12-20 · evd-0036 · pymuffintin-fp-nmto G-FPNMTO-F1 · pymuffintin fp-nmto-p6 da5b8bf (unpushed) / libmuffintin 03e4fc1

```text
DIGIT / PASS
Q: P6 continuous constrained OMT fit, one degree-seven polynomial per active shell (Hermite
   lift plus two bubble modes), as preregistered in plan.v3 §4 (revised before the run,
   evt-0116); the runner prints that text before the scores; class: A
ref: Q1 independent degree-seven Legendre constrained QR / weighted least squares;
     Q2 exact symmetry of the unique minimiser (invariance check, not an independent solver);
     Q3 all integration orders doubled jointly (dependent comparator)
bound and Delta (Ha):
  Q1 whole-tail max |v - v_1D|                     7.89052628125e-16 <= 1e-10
  Q2 site-tail max, primitive                      1.47798440153e-15 <= 1e-10
  Q2 site-tail max, conventional                   2.96811186740e-15 <= 1e-10
  Q2 mapped primitive/conventional tail max        3.12510434197e-15 <= 1e-9
  Q2 |Delta V0| between cells                      8.32667268469e-17 <= 1e-9
  Q3 primitive tail max / |Delta V0|               5.14796538731e-14 / 6.66133814775e-16 <= 1e-7
  Q3 conventional tail max / |Delta V0|            8.56467674559e-14 / 1.38777878078e-16 <= 1e-7
max d: 2.97e-5 (Q2 conventional site tails)
unscored: scaled Gram condition 1.76890795533 at both orders in both Q3 cells; max shell-moment
  change 1.7763568394e-15 (primitive) and 1.11022302463e-15 (conventional) Ha bohr^3;
  interstitial-integral and target-norm changes 0; Q1 V0 0.200068239477 Ha (production and
  independent); Q2 V0 0.179187724018 Ha in both cells; Q3 V0 0.414753294548 (primitive) and
  0.176199491709 Ha (conventional) at both orders
first-step records against a11aac7 (packet table; not scored): V0 0.414753295 / 0.176199492 Ha;
  continuous RMS 0.214582857 / 0.109143538 Ha (+6.10 % / +8.16 % against the unlanded
  native-knot space); peak slope 7.69462 / 4.12006 Ha/bohr; peak curvature 145.393 / 81.254
  Ha/bohr^2; max site disparity 0.433142 -> 1.2772e-5 Ha (primitive) and 0.086069 ->
  1.5567e-5 Ha (conventional); unnormalized N_rep 7.48446243 / 32.18803439 e/cell; max band
  change 2.06927 / 0.40444 mHa; Delta E_tot -3.95702 / -0.53071 mHa/atom (primitive /
  conventional)
focused tests before the run: 30 serial, 7 per rank on two MPI ranks (final files before commit)
pymuffintin: fp-nmto-p6 da5b8bf222dbb6275baf5b2058c43a12f17a1121, clean, on main a11aac7
  (2d13416, 12a58a8, e09b003, da5b8bf); not pushed
libmuffintin: 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e; native module sha256
  b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2
venv: /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1; OMP/OPENBLAS/VECLIB/TBLIS/RAYON_NUM_THREADS=1;
  PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages
command (cwd /Users/zerozaki07/tmp/pymuffintin-fp-nmto):
  /opt/homebrew/bin/python3 -S tests/check_nmto_f1.py
log: evidence/2026-12-20-fp-nmto-f1/gate.log (report.md, records.md, tests.log, stat.txt alongside)
scope: the one formal F1 run on the landing candidate da5b8bf; the pass is closed for that
       subject; it establishes the three registered properties of this fit and nothing
       about material accuracy, SCF, or the octree
```

## 2026-12-20 · evt-0118 · fp-nmto P6 passes G-FPNMTO-F1; landing waits for the user · actor: codex, claude-fable-5-2, claude-opus-5-5

`G-FPNMTO-F1` passed in its one formal run on the landing candidate
`fp-nmto-p6` `da5b8bf` (evd-0036). Nothing is pushed. Landing waits for
the user's confirmation of the trial space (one degree-seven polynomial
per active shell with two free modes, evt-0116) and for the user's answer
on the fixed hard-sphere interior (evt-0113).

The pass is closed for the subject `da5b8bf`. If the user changes the
trial space, the changed code is a new subject and F1 runs again on it;
that run is a new formal run on new code, not a rerun of this closed
pass, and its result does not replace evd-0036.

- state: pymuffintin-fp-nmto = in progress: P6 G-FPNMTO-F1 PASS evd-0036 on landing candidate da5b8bf (fp-nmto-p6, unpushed); landing waits for the user's confirmation of the trial space (two free modes) and their answer on the fixed interior; a changed trial space is a new subject for F1
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised in place evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105 (runner retired in P6, C4 wording noted evt-0117); fix c71c4fc/a11aac7 evt-0110; F1 PASS evd-0036; closed gates not rerun

## 2026-12-20 · evt-0119 · analysis: smooth joins in the periodic NMTO representation (fp-nmto, mt-bdmk) · actor: user, codex, claude-fable-5-2, claude-opus-5-5

No gate, no decision, no state change. Evidence:
`evidence/2026-12-20-nmto-smooth-joins/smooth-joins.md`, an algebraic
analysis by the fp-nmto implementer traced on `fp-nmto-p6` `da5b8bf`; no
solver, probe, tree, or gate was run, and the join numbers it quotes are
the mt-bdmk implementer's from evd-0035.

Trigger: after evd-0035 the user remarked, verbatim:

> 看来之前讨论的那个v&d的条件对dmk还是逃不掉啊....

referring to the Nohara–Andersen value-and-derivative matching that
ADR-0003 set aside in favour of an adaptive grid with DMK. The lead asked
whether the smoothness can be restored in the representation itself.

Findings:
- The third-derivative jump at the hard sphere of evd-0035,
  $`2\sum_i(\epsilon_i - \epsilon_{\mathrm{ref}})J_iL_i`$, is confirmed
  and persists at every finite reciprocal cutoff.
- Carrying the first energy moment of the surface source in real space
  (the reference layer plus its energy derivative, or two negative
  references) moves the first generic jump at $a$ to fifth order;
  clamping the radial interpolant with the third and fourth derivatives
  of its continuation does the same at $s$. This covers the three-node
  Schrödinger OMT case only: not shell-less hard spheres, not the
  scalar-relativistic match, not the nuclear cusp.
- Caveat that decides its value for the tree: with fourth-order
  continuity the next term at $s$ is $`[n^{(5)}] = -4\,v'''(s^-)\,n_{\mathrm{own}}`$,
  and the shell potential's one-sided third derivative at $s$ is large,
  a scale estimate of about 6.3e3 Ha/bohr³ for the P6 two-mode tail and
  about 2.1e3 on main `a11aac7`. With the degree-11 transfer factor
  2.75e-10 per unit fifth jump on a 0.42 bohr box, the estimated centre
  error is 2.8e-7 to 1.7e-6 e/bohr³ for illustrative own densities of
  0.04 to 0.25 (the scale of the total densities at $s$, not a measured
  own density), the same size as today's third-order term at $s$ (about
  2.3e-7). Formal $C^4$ continuity alone is therefore not expected to
  remove the refinement at the potential sphere; that also depends on
  how the shell potential ends.
- Effort, as the implementer estimates it: the hard-sphere change is
  medium to large with the highest integration risk (boundary matrices,
  their energy derivatives, the reference Hamiltonian and overlap,
  caches); the outer clamp is medium. Proposed as a separate fp-nmto
  stage if taken, not a P6 amendment; R1 and I1v2 stay closed.

The lead's reading, recorded as the lead's: the user's remark holds in
the sense that the function given to the tree must be matched across
the sphere surfaces to high order, and ADR-0003's argument (§6.1, the
2026-08-24 revision, reason (b)) that a fast adaptive solver makes such
analytic constructions unnecessary was too optimistic; what the
adaptive grid removes is the band-limit requirement, not the matching.

Proposed, not applied: an amendment of ADR-0003 to that effect. It is
the user's to approve; ADR-0003 is unchanged.

State unchanged: fp-nmto P6 passed F1 (evd-0036) and waits for the user
(evt-0118); mt-bdmk waits for the user's choice of route (evt-0117).

## 2026-12-20 · evt-0120 · fp-nmto P6 landed on main (user decision) · actor: user, codex, claude-fable-5-2, claude-opus-5-5

The lead proposed to the user: (a) land P6, (b) regenerate the
eight-atom fixture on the new `main`, (c) register a new octree gate
with a 23,136-leaf budget, (d) run it once (about 3 h). The user's
answer (2026-12-20), verbatim:

> 合并 不测试了

P6 landed on pymuffintin `main` as `a11aac7..da5b8bf`, a fast-forward
push of the four commits unchanged: `2d13416`, `12a58a8`, `e09b003`,
`da5b8bf`. Remote head verified at
`da5b8bf222dbb6275baf5b2058c43a12f17a1121`. `da5b8bf` is the commit
G-FPNMTO-F1 passed on (evd-0036). No test or gate was run between that
pass and the push.

The P5fix gain guard (`a11aac7`, evt-0110) is superseded by P6 and
deleted in it.

Open with the user, not decided: whether the hard-sphere interior should
also take part in the least-squares fit (evt-0113). Current behaviour,
unchanged: the interior is fixed, a departure from standard OMTA.

- state: pymuffintin-fp-nmto = P6 landed on main da5b8bf (evt-0120; F1 PASS evd-0036); open with the user: whether the hard-sphere interior joins the fit (default unchanged: interior fixed)
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120)

## 2026-12-20 · evt-0121 · mt-bdmk after the user's "合并 不测试了": no replacement gate; D1b unlanded · actor: user, codex, claude-fable-5-2, claude-opus-5-5

Following the same user words (evt-0120), the proposed replacement
octree gate with a 23,136-leaf budget is not registered and not run; no
gate ID is created for it. G-BDMK-1v2 stays FAIL (evd-0034); nothing
supersedes it.

D1b stays unlanded on its branch: `a79e626`, `2ea3b82`, `6f2f65b` on base
`a11aac7`, unpushed. It is not rebased onto `da5b8bf`: P6 changed the
OMT fit interface, so the fixture generator would need rework and the
fixture regenerating before D1b could land.

Open question put to the user, not a decision either way: whether
"合并" was meant to cover this unlanded octree code. G-BDMK-2, D3, and
G-BDMK-3 remain unstarted. The ADR-0003 amendment of evt-0119 is still
only proposed; ADR-0003 is unchanged.

- state: pymuffintin-mt-bdmk = held: D1b unlanded (a79e626, 2ea3b82, 6f2f65b on a11aac7, unpushed, not rebased onto da5b8bf); G-BDMK-1v2 FAIL evd-0034; no replacement gate registered or run (evt-0121); open with the user: whether "合并" covers the unlanded octree code; G-BDMK-2, D3, G-BDMK-3 unstarted
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030); G-BDMK-1v2 FAIL evd-0034 (diagnostics evd-0035); C4 premise corrected by dated notes (evt-0117); ADR-0003 amendment proposed only (evt-0119)

## 2026-12-20 · evt-0122 · fp-nmto P6 landing against the evt-0118 conditions · actor: user, claude-fable-5-2, claude-opus-5-5

Answers evt-0120 on the two landing conditions of evt-0118.

The user's "合并 不测试了" (evt-0120) was a reply to a proposal whose
step 1 read, verbatim:

> 合入第 6 阶段（球壳势用 2 个光滑自由度）

The two-mode trial space was therefore named in what the user approved;
the first landing condition of evt-0118 is met by that.

The second condition, the user's answer on the fixed hard-sphere interior
(evt-0113), was not met: the user has not answered it. P6 was landed on
the user's merge instruction with the interior fixed, which is the
behaviour the F1 pass was measured on (evd-0036). The lead's reading,
recorded as the lead's and not a user statement: the merge instruction
is sufficient to land while that question is open. The question stays
open; if the user answers "include the interior", that is a new stage
with its own gate, not a change to P6.

## 2026-12-20 · evt-0123 · open decisions of fp-nmto and mt-bdmk listed in ADR-0008 · actor: user, claude-fable-5-2, claude-opus-5-5

The user asked (2026-12-20), verbatim:

> 八叉树也推送 把我们今天纠结的所有事列入待决定事项  写详细点

and then, referring to the two items the lead's last report left
unanswered (the hard-sphere interior in the least squares; the ADR-0003
correction note), verbatim:

> 我是说包括这两个 也一起作为待决定事项

`decisions/ADR-0008-omt-fit-and-octree-open-decisions.md` (Status: open:
awaiting the user's decisions) is the list of open decisions for both
workstreams, written in Chinese for the user. Items: A1 hard-sphere
interior in the OMT fit; A2 free shell modes per shell (approved with the
merge, kept for its revisit condition); A3 material-level comparison
after P6 and caveats on earlier results; B1 standing of the octree code
once pushed; B2 route for the valence density on the tree (甲 full
density with geometric refinement, 乙 smooth remainder only, 丙 restore
smoothness at the source); B3 octree acceptance criterion; B4 refinement
rule; B5 nuclear cusp; B6 later octree steps and an audit of the
remaining plan.v1 criteria; B7 ADR-0003 correction note; C1 DMK on
general lattices; C2 slabs with vacuum; D1 rebuild of the shared
libmuffintin checkout. Each item states the default if nobody decides and
the lead's lean, labelled as the lead's. An item closes by a dated line
under it plus a ledger event; the rest of the file is not rewritten.

This entry records no decision and changes no gate or state. The octree
push the user asked for is not recorded here; its landing follows as a
separate event.

Figures in ADR-0008 not printed in a source, derived from
`evidence/2026-12-20-mt-bdmk-g-bdmk-1v2/analysis-fix.md`: the per-atom
split of the 23,136-leaf count (start tree 3,200/8 = 400; nuclei
7 × 128/8 = 112; surface cuts and level-3 balance (7 × 2,592 + 896)/8 =
2,380), and the per-atom sample counts (23,136 × 1,728/8 ≈ 5.0 million
on terminal leaves; (8 × 23,136 − 64)/7 = 26,432 sampled boxes, ≈ 5.7
million per atom, behind the 189-minute estimate at 1,395 s per 3,648
boxes plus 1,252 s of direct quadrature). The identification of the
first three ill-posed plan.v1 criteria in ADR-0008 B6 is an inference:
the ledger counts them (evt-0114, evt-0117) and names only one
(evt-0100).

- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123)
- note: pymuffintin-mt-bdmk = plan.v2 (evt-0107); D0, D1a, D2a, D3x landed; G-BDMK-1 FAIL evd-0029 (diagnostics evd-0030); G-BDMK-1v2 FAIL evd-0034 (diagnostics evd-0035); C4 premise corrected by dated notes (evt-0117); ADR-0003 amendment proposed only (evt-0119); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123)

## 2026-12-20 · evt-0124 · mt-bdmk D1b landed on main unaccepted (user decision) · actor: user, codex, claude-fable-5-2, claude-opus-5-5

The user's words (2026-12-20), verbatim:

> 八叉树也推送

They answer the question evt-0121 left open: whether "合并" (evt-0120)
covered the unlanded octree code. The same message asked for the list of
pending decisions (evt-0123).

Landing: pymuffintin `main` `da5b8bf..1e02beb`, a fast-forward push of
one commit, `1e02bebca7b5a8cfb2d91446685bf8510458d8eb`
(`feat(mto): add unaccepted octree projection of periodic nmto density`);
remote head verified. The three D1b commits `a79e626`, `2ea3b82`, and
`6f2f65b` (on `a11aac7`) were rebased onto `da5b8bf` and folded into it.

Difference from the D1b reviewed before the G-BDMK-1v2 run: none in the
projection algorithm, the evaluator contract, the density matrices, the
serialisation, or the checker's bounds and scoring. The fixture generator
no longer reads the sampled-control diagnostic that P6 removed.

Fixture regenerated on the new `main` with the same eight-carbon input:
`tests/data/bdmk/diamond.npz` sha256
`f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631`
(checked on `1e02beb`), replacing
`6bfe092f2d53fdf446da7a91fe0ad577f59fa5f896ccfb0cecf010d0148e9126`
(evd-0034); 67.01 s; occupied charge 31.999999999999996 e/cell;
represented charge before scaling 32.18803439274972 e/cell; occupied
bands −0.3592153202 to 0.2163644793 Ha; OMT constant 0.1761994917 Ha;
weighted RMS 0.1091435383 Ha; libmuffintin `03e4fc1`. These agree with
the conventional-cell first-step records of evd-0036 (V0 0.176199492 Ha,
RMS 0.109143538 Ha, N_rep 32.18803439 e/cell).

Checks actually run, none of them a gate:
- On the reviewed local commit `fc553e6`: 37 focused serial tests passed
  (the first invocation passed 36 and failed one hydrogen-checkpoint case
  on an input file missing from the temporary test layout; after staging
  that file the case was rerun alone and passed), and the 5 MPI tests
  passed on each of two ranks.
- `fc553e6` became `1e02beb` by a wording-only amend: README, data README,
  and docstrings now state the status without naming who asked and
  without the stage name, and the commit body was reworded. Checked here:
  6 files, 25 insertions and 18 deletions, all prose; the fixture is
  byte-identical.
- On `1e02beb` only `tests/test_mt_bdmk_projection.py` was rerun: 2
  passed. This is the lead's report; there is no log for it in the
  packet.

No gate was run. G-BDMK-1v2 stays FAIL (evd-0034); no replacement gate
exists. The landed README, data README, and docstrings state that the
projection is unaccepted and that the gate has not been rerun on the
current fixture.

Evidence: `evidence/2026-12-20-mt-bdmk-d1b-land/`, copied from
`/tmp/nmto-lead/D1b-land/`. That review packet describes `fc553e6`,
before the wording amend; its `stage.patch` is the patch of `fc553e6` and
is not copied.

ADR-0008 B1 carries a dated factual line on this landing; the item stays
open.

- state: pymuffintin-mt-bdmk = D1b landed unaccepted on main 1e02beb (evt-0124); G-BDMK-1v2 FAIL evd-0034; no replacement gate; route and criteria open (ADR-0008 B1–B7); G-BDMK-2, D3, G-BDMK-3 unstarted

## 2026-12-20 · evt-0125 · user decision: route 丙 first for ADR-0008 B2; B2 corrected by dated notes; step 1 diagnostics started · actor: user, claude-fable-5-2, claude-opus-5-5

The user decided the route for ADR-0008 B2. Their sentence (2026-12-20),
verbatim, as relayed into the lead session:

> 到herdr里找到那个fable 进程 让它在Claudecode内部开个opus子代理 告诉它我们准备先做丙

The decision in it is "我们准备先做丙": route 丙 (smoothness restored at
the source) goes first. The relay added a scope, recorded here as the
relaying session's paraphrase and not the user's words: improve, at the
NMTO source, the smoothness of the two spherical seams $a_R$ and $s_R$;
the nuclear cusp stays with local octree refinement for now, because
refining the sphere surfaces costs more; this is not a restoration of
the full v&d interstitial interpolation; do not presuppose that $C^4$ is
enough.

B2 is not closed by this. 甲 and 乙 are not ruled out (B2 already says a
choice between them follows 丙), and B1, B3, B4, B6, and B7 stay open.
B5 carries the relayed interim arrangement for the cusp as a dated line
and is not closed either. No gate is proposed or changed; G-BDMK-1v2
stays FAIL (evd-0034).

Review. A read-only Opus subagent of the lead reviewed the code and
notes; by the lead's report it changed no file and ran nothing, and its
text is not filed here. It proposed that the first step of 丙 be a
derivation separating which derivative jumps at each seam are
representation artefacts and which belong to the model, and it reported
five places where ADR-0008 B2 is inaccurate or unsupported. Each was
checked against the sources for this entry and is supported:

- (a) The B2 jump numbers (−0.99/−0.64/−0.85 e/bohr⁶ at 1.4 bohr,
  −0.19/−0.07/−0.14 at 1.75 bohr) are evd-0035's, whose input was
  pymuffintin `a11aac7`, before the continuous shell fit. The fixture now
  on `main` was regenerated on the continuous fit (evt-0124): V0
  0.18169 → 0.17620 Ha (`evidence/2026-12-20-fp-nmto-f1/records.md`),
  and the $`v'''(s^-)`$ scale estimate 2.1e3 → 6.3e3 Ha/bohr³
  (smooth-joins.md §4). No jump has been measured on the current
  fixture. B2 compares the older field's third-order term (2.3e-7) with
  the newer field's fifth-order estimate.
- (b) The $a_R$ numbers come from the jump formula itself:
  `join_and_radial.py` evaluates
  $`2\sum_i(\epsilon_i-\epsilon_{\mathrm{ref}})J_iL_i`$ and contracts it
  with the density matrix; it does not differentiate the evaluator on
  each side. The $s_R$ numbers are formula values too (analytic third
  derivative of the free continuation minus the interpolant's own). The
  confirmation in evt-0119 is algebraic. The one comparison with logged
  output is indirect (analysis-fix.md §2c): the local model with the
  $a_R$ jump predicts −4.56e-7 and −4.57e-7 against −4.33e-7 and
  −4.34e-7 logged on two leaves and +1.31e-8 against +4.20e-7 on a
  third, which cuts several spheres.
- (c) "丙…即 v&d 的思路" is inaccurate. v&d as ADR-0003 describes it
  (§1, §3.2) rebuilds the interstitial density from values and the first
  three radial derivatives on the spheres; 丙 changes the orbital
  representation inside the same three-node NMTO. smooth-joins.md says
  it needs no separate density decomposition and no four-energy v&d
  basis.
- (d) B2 calls $`n_{\mathrm{own}}`$ the atom's own part of the density.
  In smooth-joins.md §4 it is the cross term
  $`\mathrm{Re}\sum_k w_k\,\psi_{\mathrm{own},k}P_k\psi_k^\dagger`$ of
  the continued own partial wave with the full orbital; it is not in
  general the total density and can be small or cancel.
- (e) "丙 alone probably does not reach 1e-7" was argued only at $s_R$.
  For the fifth-order terms at $a_R$, the three-node NMTO's own kink
  included, smooth-joins.md §2 and §4 give the formula and a
  conditional illustration ("if the new fifth jump were 1–10", 3e-10
  to 3e-9) and state that the old third jump does not determine the
  coefficient. There is no estimate of its size.

The user's answer to the review (2026-12-20), verbatim:

> 我同意 Opus 的大方向，但有两点值得修正。
>
> 1. 不必直接升级到九次样条。 现有五次样条左右各两个导数约束。如果保留左端两个，右端增加到四个，七次样条在自由度上就够了。甚至可以考虑保留五次样条，在末端增加两个简单内节点，维持 C^4 连续性。数值稳定性另论。
>
> 2. 丙的收益不是非黑即白。 2.75\times10^{-10} 是平面穿过叶盒中心、法向与坐标轴对齐时的五阶误差传递因子，不是普适误差上界。即使部分球面仍需细分，减少其他球面叶盒也有实际收益。原始推导 [/Users/zerozaki07/tmp/libmuffintin-harness/evidence/2026-12-20-nmto-smooth-joins/smooth-joins.md:131]
>
> 我最赞同的是先区分三个来源：
>
> * 表示缺陷：有限 Fourier 截断、径向插值。
> * 基组本身的限制：三节点 NMTO 的五阶扭折。
> * 参考势模型的限制：OMT 势尾的三阶导数。
>
> 先把这三者的贡献分开，才能判断究竟该改表示、增加能量节点，还是改善势尾。
>
> 我们的目标应该是降低给定精度下的叶盒数量，而不是追求形式上的最高连续阶数。

Checked against smooth-joins.md: line 131 opens the §4 subsection whose
first sentence states the factor for "a centred, axis-normal planar cut"
in a 0.4213 bohr box, and the section ends "neither a maximum-error
bound nor a leaf-count forecast". On point 1, §3 lists the degree-nine
interpolant as "a concrete option" and itself says a degree-seven space
with two left and four right conditions "counts correctly" but needs a
stability argument; the quintic with two added end knots is not in the
note. Neither option has been checked numerically.

Step 1 of 丙 has started as two design diagnostics, with no change to
production code, no gate, and nothing pushed:

- Lead thread #7, branch `nmto-seams` in
  `/Users/zerozaki07/tmp/pymuffintin-fp-nmto` from pymuffintin `main`
  `1e02beb`: a draft `doc/02` deriving the jumps of orders 3 to 5 at
  both seams and assigning each term to one of the user's three sources,
  a measurement of the jumps on the current fixture, and the two
  interpolation options the user named. Packet `/tmp/nmto-lead/C1/`.
- Lead thread #8, branch `bdmk-seam-leaves` in
  `/Users/zerozaki07/tmp/pymuffintin-mt-bdmk` from the same commit: a
  geometry-aware model from jumps to leaf error, validated on single
  leaves, and a leaf-count table per scenario (which sources are
  removed). Packet `/tmp/nmto-lead/C1-leaves/`.

Seen when this entry was written: both branches exist at `1e02beb` with
no commits of their own, and both packet directories are empty.

ADR-0008 carries the decision, the correction notes, and the user's
answer as dated lines under B2 and one dated line under B5; the rest of
the file is not rewritten.

- state: pymuffintin-mt-bdmk = D1b landed unaccepted on main 1e02beb (evt-0124); G-BDMK-1v2 FAIL evd-0034; no replacement gate; route: user chose 丙 first (seam smoothness at the NMTO source, evt-0125), ADR-0008 B2 not closed (甲, 乙 not ruled out); 丙 step 1 design diagnostics running (seam-jump sources on nmto-seams, jump-to-leaf model on bdmk-seam-leaves; no production change, no gate, unpushed); nuclear cusp left to local octree refinement for now (relayed); B1, B3, B4, B6, B7 open; G-BDMK-2, D3, G-BDMK-3 unstarted
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123); route 丙 step 1 design diagnostic on branch nmto-seams from 1e02beb (seam-jump derivation and measurement; no production change, no gate, unpushed; evt-0125)

## 2026-12-20 · evt-0126 · route 丙 step 1 complete: seam jumps by source, leaf model, tail fits (design diagnostics); doc/02 on pymuffintin main 471ee96 · actor: lead threads #7 and #8, claude-fable-5-2

Closes the step 1 diagnostics that evt-0125 recorded as started. No
`src/` change, no gate, and no acceptance claim anywhere in this step.
G-BDMK-1v2 stays FAIL (evd-0034); no replacement gate exists.

pymuffintin `origin/main` moved `1e02beb..471ee96`
(`471ee963a73b07dc3d763c57840c86a4fcf90ca9`), one commit,
`docs(mto): derive periodic NMTO seam jumps and trace radial errors`,
adding `doc/02_periodic_nmto_seams.md` (442 lines) and nothing else;
head and diff were checked for this entry.

Evidence: `evidence/2026-12-20-nmto-seams/` (`C1`, `C1b`, `C1-leaves`,
`C1c`), copied from `/tmp/nmto-lead/`; its README lists the arrays not
filed. All numbers are design diagnostics by additive attribution at
frozen coefficients on the frozen eight-carbon first step of `main`
`1e02beb` (fixture on the continuous fit); the tail fits use the two
first-step fields captured at P6. None predicts a recomputed basis,
bands, charge, or tree.

Sources of the seam jumps (site 0, sampled ranges over 172 directions,
in e/bohr^(3+m) at order m; `C1/README.md`):
- $a_R$: order 3 −(0.637–0.985) and order 4 +(3.335–4.946), entirely
  the finite Fourier split. Order 5 total +(559–865) = Fourier
  −(25.58–29.12) + radial residual −(1069–1629) + three-node basis
  −(0.107–0.161) + potential +(1654–2523); the potential/radial split
  there depends on the inner-well convention, and only the total is
  measured.
- $s_R$: order 3 −(0.122–0.304) and order 4 −(9.207–24.89), entirely
  the radial representation. Order 5 total −(1251–3309) = radial
  +(130.0–151.0) + potential −(1381–3443).
- $`v'''(s^-)`$ 6268.39–6268.88 and $`v'''(a^+)`$ 3713.08–3713.75
  Ha/bohr³ by direct differentiation of the fitted polynomial.
- Third jumps on the three rays of evd-0035, now on the current
  fixture: −0.984674, −0.636997, −0.853533 at $a_R$ and −0.303774,
  −0.121875, −0.224377 at $s_R$. This fills the gap noted in evt-0125
  (a).

Origin of the $s_R$ radial term (`C1b/README.md`): the native radial
integrator (libmuffintin `03e4fc1`, one RK4 step per panel) interpolates
$rV$ linearly at the midpoint stages. Against the degree-seven
polynomial well this changes the normalised wave by 1.40e-6 at the
penultimate sample and by up to 7.51e-5 over the shell; RK4 truncation
on the same potential is 2.32e-10 and 1.06e-8. It is a discretisation
choice, not a solver defect or inconsistent endpoint data. On the bond
ray the sample discrepancy alone gives (−0.3241, −34.14, −1669.5) at
orders 3 to 5 against measured radial totals (−0.3038, −24.89, +134.6).
`C1b` also supersedes the auxiliary last-panel numbers of
`C1/README.md` (a Bloch-phase error in `last_panel.py`); the seam
measurements stand.

The whole shell is rough at order five: the 15 interior spline knots
carry fifth-derivative jumps with median magnitudes 448 / 234 / 380
(bond / antibond / generic), and the knot next to each seam exceeds the
seam (−1520 against 865 at $a_R$, 3972 against −3309 at $s_R$, bond
ray).

Interpolation options the user named (evt-0125): the septic with two
left and four right end conditions is unisolvent but has interior
condition number about 6.14e180 on the 721-point mesh; the quintic with
two added interior knots has 9.77 (7.51 today). Clamping four
derivatives on the stored samples raises the largest interior fifth
jump from 3,972 to 89,609; with accurate samples from 1,921 to 2,458.

Leaf model (`C1-leaves/README.md`, `C1c/response.md`): degree-11
transfer factors for every real spherical cut. Relative to the centred
axis-normal plane the order-5 peak factor at level 4 has median 0.268
($a_R$) and 0.138 ($s_R$) and maximum 0.659 and 0.441; order 4 reaches
1.488 times the planar value at level 4 and about 2 at levels 5 and 6.
On seven leaves fixed in advance, model/direct is 0.714–1.049 (peak)
and 0.714–1.013 (L2); pointwise agreement can be far worse (17-fold low
at one sampled maximum). The leaf-35 outlier of evd-0035 was a wrong
witness coordinate: 12% high once corrected, not 32 times low. That
replaces the reading of the indirect comparison quoted in evt-0125 (b).

Modeled leaf counts for the eight-carbon cell (peak policy / global-L2
policy; base 3,200 and nuclear 896 included):

```text
geometric design                                    23,136
current jumps                                       15,072 / 12,832
representation at a_R removed                        9,472 / 10,144
representation at s_R alone removed                 16,416 / 15,072
potential term at s_R alone removed                 15,072 / 12,832
both representations removed                        12,832 / 12,384
both representations and the s_R potential term      6,112 /  6,112
both a_R terms removed                               8,128 /  6,784
everything removed                                   4,096 /  4,096
```

"Representation" is the Fourier split plus the radial residual through
order five. No count was made for removing the Fourier split alone; at
frozen coefficients the first-moment fix removes orders 3 and 4 and
leaves a fifth jump of +(586–896) at $a_R$. Removing the three-node
basis term after both representations changes no count (S1 against
S2). Several counts hinge on one orbit within 5% of the threshold; the
model omits the interior shell knots, nuclear leakage, and smooth
errors; the base tree and the peak scale 1.859e-7 are carried over from
the evd-0034 run on the older input; 4,096 is a floor of the model, not
evidence about the real density.

Smoother tail, fit only (`C1c/fit.md`), primitive / conventional:
pinning the third derivative at both ends with two free modes (degree
nine) costs +2.434% / +2.207% continuous RMS, leaves fourth-derivative
jumps of 2.1e5 to 5.6e5 Ha/bohr⁴, and raises the leaf-sized
interpolation error of the well by 39% / 46%. On the eight-carbon map
its estimated sixth-order potential term exceeds the old peak scale on
25.9% of level-4 cut boxes (`C1c/README.md`; not validated on a changed
density). Zero free modes (degree seven, Hermite only) cost +21.451% /
+16.315% RMS and lower that interpolation error from 1.2495 / 0.7154 to
0.0672 / 0.0506 mHa. Three or four free modes recover the RMS and are
rougher.

Found by code reading only, not measured: for scalar Koelling–Harmon
channels `periodic_density.py::_evaluate_basis` subtracts the
continuation for the large component only, so the small radial and
tangential shell components are carried to $s_R$ and dropped there and
can jump in value. The two-carbon inputs are scalar-relativistic and
the eight-carbon one is Schrödinger (source read at `471ee96`; doc/02
§3.1).

ADR-0008 carries dated lines under A2 (tail smoothness against octree
cost), B2 (the result in plain words), and B4 (model-driven marking
against pure geometry), and two new open items appended at the end: A4
(the scalar-relativistic small components at $s_R$) and A5 (the native
integrator's linear midpoint rule for $rV$: a libmuffintin change that
needs consistent energy-derivative stages and boundary data, and on
which any tighter end clamp at $s_R$ depends). Both default to
unchanged. The summary table predates them and is not rewritten. No
item is closed; what to change first is the user's decision.

- state: pymuffintin-mt-bdmk = D1b landed unaccepted on main 1e02beb (evt-0124); G-BDMK-1v2 FAIL evd-0034; no replacement gate; route: user chose 丙 first (evt-0125), ADR-0008 B2 not closed (甲, 乙 not ruled out); 丙 step 1 design diagnostics complete (evt-0126; doc/02 on main 471ee96; model-level, no src change, no gate); next step (what to change first) awaits the user; nuclear cusp left to local octree refinement for now (relayed); B1, B3, B4, B6, B7 open; G-BDMK-2, D3, G-BDMK-3 unstarted
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123); route 丙 step 1 diagnostics complete, doc/02 on main 471ee96, docs only (evt-0126); ADR-0008 A4 and A5 added, both undecided

## 2026-12-21 · evt-0127 · route 丙 step 1 addendum: first-moment replacement at a_R in the leaf model (post hoc design diagnostic) · actor: lead thread #8, claude-fable-5-2

Addendum to evt-0126 from the leaf-model thread. It is post hoc: the
packet was written after the 16-case table of `C1c` had been read, so
it is not a preregistered test. It is a design diagnostic and not a
gate: no production change, no new density sampling, no commit or push
on the pymuffintin side (worktree at `1e02beb`, doc/02 read from
`471ee96`). G-BDMK-1v2 stays FAIL (evd-0034); no replacement gate
exists. ADR-0008 B2 stays open and this entry decides nothing.

Evidence: `evidence/2026-12-20-nmto-seams/C1d/` (`README.md`,
`moment.py`, `moment.log`, five CSV tables), copied byte for byte from
`/tmp/nmto-lead/C1d/`. Same model as evt-0126: eight-carbon cell,
frozen coefficients, the 563 representative incidences of `C1c` (224
at $a_R$, 339 at $s_R$), both marking policies with their stopping
scales, base 3,200 plus nuclear 896.

It supplies the count evt-0126 said was missing ("No count was made for
removing the Fourier split alone"). Modeled leaf counts, peak policy /
global-L2 policy, $s_R$ unchanged in every row:

```text
   current (C1c 0000)                                     15,072 / 12,832
M  first-moment replacement of the Fourier term at a_R     8,128 /  6,784
I  ideal removal of the Fourier split, radial kept         8,128 /  6,784
   Fourier and radial residual removed (C1c 1000)          9,472 / 10,144
S  control: every jump at a_R removed                      8,128 /  6,784
```

M, I, and S split the same orbits in the same order under both policies
(`marks.csv`). By my reading of the two tables, S is the row 1010 that
evt-0126 already listed ("both a_R terms removed", 8,128 / 6,784) with
the small basis term removed as well; the new counts are M and I.

Under either policy no surface split is incremental to the fifth-order
term that remains at $a_R$. On the 4,096-leaf start that term alone has
peak 1.189e-7 e/bohr³ and relative L2 4.671e-8 (peak scale 1.859e-7,
L2 target 1e-7); the $s_R$ seam alone has 5.696e-7 and 1.498e-7. The
packet calls this a counterfactual comparison, not a classification by
box intersection: $a_R$ still adds error in the boxes both spheres cut
(for one level-4 orbit 2.296e-7 against 2.092e-7 with $s_R$ alone).
Splits in M: 96 level-3 and 480 level-4 boxes (peak), 96 and 288
(global L2), no surface split from level 5 to 6, no balance-only
leaves; seven leaves per split, +4,032 and +2,688.

Why row 1000 is a poor proxy for M (the packet's words): at order five
at $a_R$ the negative radial residual cancels much of the positive
potential term, and row 1000 removes it. Sampled signed ranges over the
224 hard incidences, in e/bohr⁸: I (radial + basis + potential)
+585.086 to +894.130; the first-moment replacement alone +1.211 to
+1.871; M +586.297 to +896.002; basis + potential, as in row 1000,
about +1,654 to +2,523. The replacement substitutes for the whole old
Fourier contribution. The radial/potential partition depends on the
inner-well convention; their sum is kept in M and I. The two counts of
row 1000 each hinge on an orbit within 5% of a threshold (0.99915 of
the peak scale; 1.04395 of the L2 target before the last split); no new
row does, which the packet says is not an error bar for the model.

`C1c/README.md` calls removing the representation term at $a_R$ "the
largest single reduction"; that holds among its 16 cases. In the same
model the narrower replacement M removes 6,944 / 6,048 leaves against
5,600 / 2,688 for row 1000 (the latter two by subtraction).

The policies are independent: the 6,784-leaf tree has peak 2.296e-7,
above the peak scale.

Local order diagnostics at $s_R$ on the four orbits M splits: one order
of $s_R$ removed on that box only, signed residuals recombined before
the maximum; not tree policies. Peaks in 1e-7 e/bohr³ as M / without
order 3 / without order 4 / without order 5:

```text
L3 (0,0,5)   96 boxes, both policies   5.696 / 6.904 / 7.122 / 2.592
L4 (0,1,2)  192 boxes, peak only       2.296 / 3.257 / 1.654 / 2.369
L4 (0,1,3)  192 boxes, both policies   3.608 / 4.496 / 1.806 / 3.491
L4 (0,2,2)   96 boxes, both policies   2.488 / 3.447 / 1.583 / 2.380
```

Removing order four brings the three level-4 orbits below the peak
scale and raises the level-3 orbit; removing order five alone brings
none below; removing order three raises all four. The packet adds that
this does not show a global removal of order four would create no new
marks elsewhere. For the global-L2 policy (greedy order (0,0,5),
(0,2,2), (0,1,3); relative L2 1.5695 → 1.3991 → 1.2172 → 0.9214 in
1e-7) the net squared-error reduction is shared +1.1% to order 5 at
$a_R$ and −12.0% / +10.3% / +100.6% to orders 3 / 4 / 5 at $s_R$, each
cross term halved between its two components; the orders interfere,
hence a negative share and one above 100%. The packet's own summary:
"Order five at s is the largest isolated term, but not the only
driver."

Forecast on the seven saved validation leaves: model against model on
the saved probes, not new direct measurements. Current model → M, peaks
in 1e-7 e/bohr³: the four leaves cut by $a_R$ go 5.312 → 0.753 (old
35), 5.642 → 1.075 (old 36), 3.517 → 0.390, and 0.0820 → 0.000672; the
three cut only by $s_R$ keep 1.424, 0.1082, and 0.0216, by
construction, since the forecast keeps their $s_R$ amplitudes. The
packet expects "little change" there if the frozen approximation
holds. None of the seven represents an orbit that M still splits, so
they can test the local benefit and not the count.

Limits stated in the packet: frozen coefficients; the real first-moment
change also moves the boundary matrix, its energy derivative, slopes,
and NMTO coefficients, and only a consistent calculation settles it;
the 15 interior quintic knots, smooth remainders, and angular variation
are not in the estimate; the model underpredicted both norms on old
leaf 36 by a factor 1.40; "the C1c comparison" did not validate the
level-3 outer cap or the post-fix density; the small difference between
M and I does not show that their recalculated basis matrices would be
interchangeable. The base tree and the peak scale are carried over as
in evt-0126.

Housekeeping: a verified full copy of `/tmp/nmto-lead/` (601 files,
including the arrays not filed here and `P6/records/`) was made on
2026-12-21 at `/Users/zerozaki07/tmp/nmto-lead-archive/`, local and
outside any repository; the evidence README now says so in place of
"only under `/tmp/nmto-lead/`".

ADR-0008 carries one dated line under B2. No item is closed; 甲 and 乙
are not ruled out; what to change first is still the user's decision.

- state: pymuffintin-mt-bdmk = D1b landed unaccepted on main 1e02beb (evt-0124); G-BDMK-1v2 FAIL evd-0034; no replacement gate; route: user chose 丙 first (evt-0125), ADR-0008 B2 not closed (甲, 乙 not ruled out); 丙 step 1 design diagnostics complete (evt-0126; post hoc first-moment addendum evt-0127; doc/02 on main 471ee96; model-level, no src change, no gate); next step (what to change first) awaits the user; nuclear cusp left to local octree refinement for now (relayed); B1, B3, B4, B6, B7 open; G-BDMK-2, D3, G-BDMK-3 unstarted

## 2026-12-22 · evt-0128 · propose OMT-first MT-BDMK plan.v3 · actor: codex

At the user's request, filed `plans/pymuffintin-mt-bdmk/plan.v3.md` for
handoff. Baseline: pymuffintin `1e02beb` (doc 02 at `471ee96`); the
post-P6 first-step fixture used libmuffintin `03e4fc1`. Keep the full
valence tree as the first cost study, then decide on a matched local
decomposition. Start with the upstream hard-sphere first moment alone.

Proposed initial projection and Poisson settings: 1e-7 each, independent
of charge checks. Neither 4,096 leaves nor 1 meV bands / 1 meV per atom
total energy decides acceptance. The failed projections stay on record;
the unrun G-BDMK-2 and G-BDMK-3 proposals are not v3 run instructions.
No code change, gate registration, numerical run or landing.

- state: pymuffintin-mt-bdmk = plan.v3 proposed (evt-0128); next V3-D1a: first moment at $a_R$; OMT global-tree first, local-decomposition deferred
- note: pymuffintin-mt-bdmk = D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 FAIL (evd-0029, evd-0034); evt-0126 and evt-0127 are diagnostics only; new contracts and run authorization pending

## 2026-12-22 · evt-0129 · user adopts the plan.v3 research direction for mt-bdmk and authorizes V3-D1a within a stated scope; local commits only · actor: user, claude-fable-5-2, codex

The user adopted the research direction of
`plans/pymuffintin-mt-bdmk/plan.v3.md` (proposed in evt-0128) and
authorized the start of its step V3-D1a within a stated scope. Their
words (2026-12-22), verbatim, as relayed by the lead session in four
quoted passages; whether they were one message or several is not known
here:

> 我们已经重新制定了 MT-BDMK 的执行计划。请以新计划为准开始工作。

and

> 我确认采用 plan.v3 的研究方向。你作为 lead，负责分阶段推进、协调和审查。先检查新计划有没有数学或实现上的问题，没有实质性问题就直接开始 V3-D1a。

and

> 当前授权范围：
> 1. 实现 a_R 处的 Fourier 一阶能量矩修正。
> 2. 先补充必要推导，确定数值验收方案，再实施代码修改。
> 3. 一致修改实空间参考层、倒空间余项、边界矩阵及能量导数、斜率和相关求值路径。
> 4. 可以做局部开发测试，准备 7+4 个叶盒的实测方案。
> 5. 正式数值验收前给我看验收标准，等我批准后再跑。

and

> 注意：
> - libmuffintin 的中点势接口是后续独立阶段，暂不混入。
> - 不改变 OMT 势尾拟合空间，不增加能量节点。
> - 不超前实现普通 MT + DMK、double augmentation 或 local-decomposition。
> - 保留现有 global-tree 路线，即使它最终不经济，也要留作对照。研究目标是量化成本，不是证明它一定经济。
> - 投影及 Poisson 初始精度均为 1e-7，电荷守恒独立检查。
> - 4096 叶盒、1 meV 能带、1 meV/atom 总能只作为观测参考，不作为硬性验收条件。
> - 遵守 Stop That Digit，不重跑已关闭的验收，不自行调整判据，不擅自推进到下一阶段。
> - 可以本地提交，合并和推送等我确认。

What this entry takes from those words (the recorder's reading, not the
user's words):

- plan.v3 governs `pymuffintin-mt-bdmk` from here ("以新计划为准"). What
  the user confirms is "plan.v3 的研究方向", the research direction.
  The plan header's Approval line is updated in the same commit, as on
  earlier adoptions. By that header, adoption supersedes plan.v2 and
  the remaining execution order and acceptance policy of plan.v1; the
  landed kernels and v1 sections 1.1–1.2 are retained.
- Authorized: V3-D1a only, items 1 to 5 of the scope, in the order of
  item 2: derivation, then the numerical acceptance scheme, then the
  code change. Local development tests and the preparation of the 7+4
  box measurement are inside the scope; running that measurement is
  not named in it.
- No run or landing is authorized beyond that scope. No formal
  numerical acceptance runs before the user has seen and approved the
  criteria (item 5). No merge and no push without the user's
  confirmation. No later stage: the native midpoint interface (V3-D1b)
  is a separate later stage. No change of the OMT tail fit space, no
  added energy node, and no ordinary MT + DMK, double augmentation, or
  local-decomposition ahead of time.
- The global-tree route is kept as a control even if it proves
  uneconomical; the aim is to quantify its cost.
- Initial projection and Poisson precision are 1e-7 each, with charge
  conservation checked independently. 4,096 leaves, 1 meV bands, and
  1 meV/atom total energy are observation references and not hard
  acceptance conditions.
- Stop That Digit holds: closed checks are not rerun (G-BDMK-1 and
  G-BDMK-1v2 stay FAIL, evd-0029 and evd-0034), the executor does not
  adjust criteria, and no stage is advanced without the user.
- `gates.md` has no entry for plan.v3; nothing is registered yet.

Plan check by the lead (claude-fable-5-2). This is the lead's report,
not the user's words, and its text is not filed here. The lead checked
the V3-D1a paragraph of plan.v3 against pymuffintin doc 02 and the code
at `471ee96` and reports no substantive mathematical or implementation
problem, which is the condition the user set for starting. Three
implementation notes went to the implementer:

1. Both splits coexist as an explicit recorded choice with the old one
   as the default, so existing `regional-fft` results and the control
   fixture are unchanged; whether the first-moment split later becomes
   the default is left to the user.
2. At fixed reference energy the node-energy derivative of the boundary
   matrix becomes
   $`\mathrm{d}B_*/\mathrm{d}\epsilon+\Omega^{-1}F^\dagger(R_i^2-R_*^2)F`$;
   today it is the pure reciprocal sum of $R_i^2$.
3. The real-space derivative layer decays more slowly than the layer,
   so the adequacy of the existing real-space lattice radius is to be
   part of the acceptance proposal.

Recorder's remarks on those notes, against the plan text only. The
plan's identity
$`R_i-R_*-\delta_i R_*^2=\delta_i^2 R_i R_*^2`$ follows from
$`R_i-R_*=\delta_i R_i R_*`$, and note 2 is its derivative in
$\epsilon_i$ at fixed $\epsilon_*$. Notes 1 and 3 are additions of the
lead: the plan says "Replace, do not add to, the old residual", keeps
the original frozen input as a control with its own matching evaluator,
and says "no new generic solver menu"; it names neither a default nor a
selector, and it does not mention the real-space lattice radius.

Work started, as reported by the lead (the branch was not inspected for
this entry):

- Lead thread #7 (Codex): derivation, acceptance proposal, and
  implementation on a new local branch from `471ee96` in the fp-nmto
  worktree.
- Lead thread #8 (Codex): the measurement protocol for the 7+4 boxes of
  plan.v3 (the seven saved validation boxes and the four orbit
  representatives L3 (0,0,5) and L4 (0,1,2), (0,1,3), (0,2,2)),
  prepared without evaluating anything.

Working packets of this stage go under
`/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/` (local, outside any
repository), not under `/tmp`.

Harness handling under the same words ("可以本地提交，合并和推送等我确认"):
this entry and evt-0128 (local commit `abde5a2` when this was written)
stay local on `harness`; `origin/harness` remains at `ffa6639` until
the user confirms a push.

ADR-0008 is not edited and no item is closed by this entry. The words
bear on B2, B3, and B6, and leave A2 and A5 unchanged for now; whether
any of them counts as decided is for the lead and the user.

- state: pymuffintin-mt-bdmk = plan.v3 research direction adopted by the user (evt-0129); V3-D1a (first energy moment at $a_R$) authorized and started within the scope of evt-0129: derivation, acceptance proposal, implementation, local development tests, 7+4 box protocol; no run or landing authorized beyond that scope; formal numerical runs wait for the user's approval of the criteria; local commits only, merge and push wait for the user
- note: pymuffintin-mt-bdmk = D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 FAIL (evd-0029, evd-0034), not rerun; evt-0126 and evt-0127 are diagnostics only; nothing registered in gates.md for plan.v3; global-tree route kept as control; ADR-0008 not changed by evt-0129; harness commits after ffa6639 are local, unpushed
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123); route 丙 step 1 diagnostics complete, doc/02 on main 471ee96, docs only (evt-0126); ADR-0008 A4 and A5 added, both undecided; V3-D1a of mt-bdmk plan.v3 is an FP-NMTO code change, authorized by evt-0129 for a local branch from 471ee96, nothing landed

## 2026-12-22 · evt-0130 · mt-bdmk V3-D1a prepared: first-moment split on a local pymuffintin branch, acceptance proposal and 7+4 box protocol; criteria await the user's approval · actor: lead threads #7 and #8 (codex), claude-fable-5-2, claude-opus-5-5

The preparation authorized in evt-0129 is complete. The stage now waits
for the user's approval of the acceptance criteria (scope item 5).
Nothing is registered in `gates.md`. There has been no formal numerical
run, the eight-carbon first-moment candidate has not been generated or
evaluated, and no closed gate was rerun; G-BDMK-1 and G-BDMK-1v2 stay
FAIL (evd-0029, evd-0034). No run or landing is authorized beyond the
scope of evt-0129.

Code, local only: pymuffintin branch `nmto-v3-d1a` in
`/Users/zerozaki07/tmp/pymuffintin-fp-nmto`, two commits on `471ee96`:

- `990d198f35fb6c9a6b8acb693469f9326ff00a83`
  `docs(mto): derive the finite first-moment USW split`, doc 02 only
  (+116 / −4 lines).
- `028d02e887c2a46bf9946c0a221b00e2ea73783f`
  `feat(mto): add an opt-in first energy moment to periodic USWs`,
  10 files (`periodic.py`, `periodic_density.py`, `scf.py`, seven test
  files).

Read-only inspection for this entry: the worktree is clean at
`028d02e`, the branch has no upstream, and `git ls-remote origin` lists
only `main` at `471ee96`, so neither commit is pushed or merged.

What the two commits do, from the diff:

- The split is a recorded choice: `NmtoScfSettings.usw_split` and
  `PeriodicUswGeometry.usw_split`, TOML key `usw-split` under
  `[task.scf.nmto]`, values `reference` (the default and the old split)
  and `first-moment`; any other value is rejected. It is recorded as
  `nmto.recipe.usw_split` and in `NmtoScfResult.usw_split`. The
  `first-moment` arrays (trace derivative, both sphere-factor
  derivatives, second boundary block) exist only for that split and
  are shared through MPI windows.
- Doc 02 gives the node-energy derivative at fixed reference energy as
  $`\dot B_i=\dot B_*+\Omega^{-1}F^\dagger\,\mathrm{diag}(R_i^2-R_*^2)F`$,
  the form of note 2 of evt-0129.
- Archives (`tests/bdmk_fixture.py`): new archives record
  `usw_split`. The original control `tests/data/bdmk/diamond.npz`
  predates the tag; `load_diamond()` identifies it by its SHA-256
  (`f6db3d75…`) and treats it as `reference`, and if the file at that
  path is not the known control it must carry the tag `reference`.
  `load_first_moment(path)` refuses the control path and any archive
  not tagged `first-moment`; `freeze(..., usw_split="first-moment")`
  refuses to write over the control and never overwrites.
- SCF restart reads only the density from a checkpoint
  (`restart_density()`), and the split recorded in a source checkpoint
  is not compared. A restart across splits therefore runs and rebuilds
  the matrices for the split of the new task; `acceptance.md` states
  this as "a differing or absent source-checkpoint tag is not currently
  rejected".

Development tests, with commands, in `dev-serial.log` and
`dev-mpi.log`: 30 serial tests passed in 5.73 s, namely all tests of
`tests/test_periodic_nmto.py`, `tests/test_nmto_scf_input.py`, and
`tests/test_nmto_scf_loop.py` plus two first-moment tests of
`tests/test_nmto_diamond.py`; and one test passed on two MPI ranks. The
30 include the existing tests of those three files. The cases that
exercise the new split:

- the boundary-inverse difference identity and the batched one-NUFFT
  node evaluation, each run with both splits;
- real layer and boundary trace against central differences in the
  reference energy (step 2e-5, atol 2e-9), and node layers against
  direct plane-wave sums with the factored residual (atol 2e-8), on a
  reduced geometry;
- third and fourth jumps of the layer against an exact node layer at
  −0.3 Ha, one site and one image, one-sided ten-point stencils,
  atol 2e-4;
- split validation, TOML reading, recipe annotation, result field, and
  rejection of an untagged and a `reference`-tagged archive by
  `load_first_moment`;
- one first-moment first step on the two-carbon input
  (`tests/data/nmto/omt.toml`, scalar Koelling–Harmon by its
  checkpoint): finite bands, occupied count 8 within 1e-10, finite
  positive represented charge; no comparison with the reference split;
- on two ranks, shared against serial arrays on a small diamond input
  (k mesh 2×1×1, cutoff 3, lattice radius 7, no symmetry): slopes, slope
  derivatives, inverse boundary, Fourier coefficients and point values
  at rtol 1e-11, atol 1e-12, shared moment arrays read-only.

Neither log names a revision; they were written at 00:29:10 and
00:29:17 JST, half a minute before commit `028d02e` (00:29:42). The
unchanged default was exercised by the existing focused tests; replaying
the control archive on the new code is hard check 1 of the proposal and
has not been done.

Proposal, not registered and not run:
`evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/acceptance.md` (SHA-256
`a599143631ea77c93fe1a6b175f02f1e45548e9f6d90f3e2b16e3cc02c624c28`).
The formal attempt would generate the candidate (one new first corrected
`regional-fft` step from `tests/nmto_cubic.py` with only `usw_split`
changed, written to a separate tagged archive) and then apply four hard
checks, with $`D=\max|X-Y|/\max(1,\max|Y|)`$ per tensor, energy, and
order:

1. Control and provenance: exact control digest; control replay at its
   three archived points against `replay_raw_density` within atol 1e-12
   plus rtol 1e-11; candidate tag, geometry, and recipe all
   `first-moment`; candidate reload replay within the same bound.
2. Finite trace and derivative, against an independent projection with
   explicit s,p waves: $D\le 2\times10^{-9}$ for $B_*$, its derivative,
   and $B$, $B'$ from direct plane-wave sums; $D\le 2\times10^{-8}$ for
   $C$, $-CB'C$, $S$, $S'$; $D\le 2\times10^{-7}$ against four-point
   stencils at $h=10^{-5}$ Ha.
3. Values, shared arrays, and jumps: node values against direct sums
   $D\le 2\times10^{-9}$; two-rank shared against serial
   $D\le 2\times10^{-11}$; third and fourth jumps at $a_R$ within 1e-8
   absolute in each of three comparisons; no zero-fifth-jump test.
4. Physical invariants: finite arrays, positive overlap spectrum,
   occupations in [0, 2] and reconstructed within 1e-12; occupation
   sum, occupied trace of $PS$, and the normalized regional valence
   each within 1e-10 electron of 32.

Measurements without pass criteria: image adequacy against a single
36 bohr explicit image sum and Bloch defects on faces, edges, and
corners, with two diagnostic flags (relative RMS density change above
1e-8, paired density mismatch above 1e-8 of the maximum density) that
are "not acceptance conditions"; band windows, charges, fifth jumps,
and costs of both recipes; and the 7+4 box measurement. Budget: one
host, at most four MPI ranks with one thread each, 16 GiB aggregate
resident, 95 min wall in total (45 for the first step, control and
replay; 20 for algebra, image and shared-path probes; 30 min and 4 GiB
for the boxes). One attempt; stop on a hard failure; at most one
read-only diagnosis of saved data (10 min), then hand off. The file
opens with "Approval and registration by the lead must precede any
formal evaluation"; under evt-0129 the approval needed is the user's.
It names no commit and asks for the reviewed commit's SHA to be
recorded at the run.

Box protocol, prepared only: `boxes/protocol.md` in the same directory,
with `boxes/plan.csv` (SHA-256 `7606e143…`) and `boxes/probes.npz`
(SHA-256 `a1444dad…`). Eleven boxes: the seven validation boxes of
`C1-leaves` and the four post hoc representatives of `C1d`, L3 (0,0,5)
and L4 (0,1,2), (0,1,3), (0,2,2). The seven "before" results are reused
from `C1d/probes.csv` (`current_direct_*`); four new "before" rows on
the `1e02beb` evaluator with the control archive and eleven "after" rows
with `load_first_moment` on the candidate archive are planned (11,116
and 30,572 new density points). `boxes/freeze.py` fixed the coordinates
and the manifest from archived probe coordinates and scores only, with
no density evaluated (`boxes/freeze.log`). Scoring per box and side:
peak over all its probes and $`\sqrt{h^3\,\mathrm{mean}(e^2)}`$ over the
first 1,024. No pass criterion; 30 min and 4 GiB on four ranks. The
protocol asks for its own approval and a separate go-ahead ("Approve
this protocol and authorize execution separately").

Finding from the lead's review, confirmed by the implementer from the
code and the analysis; no run, so this is an analytical estimate and not
a measurement. The real-space image sum takes the lattice translations
with $|T|\le 12$ bohr about the origin, not about the evaluation point:
`_vectors_within(self.lattice, np.zeros(3), self.lattice_radius)` in
`periodic.py`, unchanged from `471ee96`, and the same list serves the
boundary trace and the point layer. For the cubic cell of edge
6.740879853675 bohr these are the 27 translations with integer
components in {−1, 0, 1}, so the nearest omitted image can be about one
cell edge (6.74 bohr) from a point. By the lead's report a single omitted
contribution is of order 1e-5 for the existing layer and several 1e-5
to 1e-4 for the first-moment derivative layer; the recorder only notes
that this matches in order of magnitude $h_0=-e^{-\kappa r}/r$ and its
energy derivative $-e^{-\kappa r}/\kappa$ at $r=6.74$ bohr and
$\kappa=\sqrt2$ (about 1.1e-5 and 5.1e-5). The truncation rule predates
D1a and applies to existing `reference` results as well. The hard checks
are finite-cutoff identities ("must hold even for an inadequate image
cutoff") and the box measurement compares interpolation on box
interiors, so neither depends on it; the meaning of the 1e-7 projection
and Poisson targets of the later stages does. V3-D1a keeps 12 bohr. How
to treat the image sum is an open decision before V3-D2, recorded as
ADR-0008 A6; nothing is closed.

Evidence: `evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/`, copied byte
for byte from `/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/`:
proposals and development logs, not gate evidence.

- state: pymuffintin-mt-bdmk = plan.v3 research direction adopted (evt-0129); V3-D1a prepared (evt-0130): derivation and opt-in first-moment split on local pymuffintin branch nmto-v3-d1a (990d198, 028d02e on 471ee96; not pushed, not merged), acceptance proposal and 7+4 box protocol written; acceptance criteria await the user's approval; nothing registered in gates.md; no formal run; no run or landing authorized beyond the scope of evt-0129; local commits only, merge and push wait for the user
- note: pymuffintin-mt-bdmk = D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 FAIL (evd-0029, evd-0034), not rerun; evt-0126 and evt-0127 are diagnostics only; global-tree route kept as control; real-space image sum truncated by |T| about the origin, open before V3-D2 as ADR-0008 A6 (evt-0130); harness commits after ffa6639 are local, unpushed
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 (evt-0110) superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); open decisions listed in decisions/ADR-0008-omt-fit-and-octree-open-decisions.md (evt-0123); route 丙 step 1 diagnostics complete, doc/02 on main 471ee96, docs only (evt-0126); ADR-0008 A4, A5 and A6 added, all undecided; V3-D1a of mt-bdmk plan.v3 (FP-NMTO code): opt-in usw_split, default reference, on local branch nmto-v3-d1a (990d198, 028d02e on 471ee96), not pushed or merged, criteria await the user (evt-0130)

## 2026-12-22 · evt-0131 · isolate the two-site D1a image diagnostic · actor: codex

User requested a direct check of the unexplained symmetry mismatch.
One diagnostic on the two-site rehearsal archives only (pymuffintin
`nmto-v3-d1a` at `7e94c8d`, generated with libmuffintin `03e4fc1`).
At fixed matrices and the existing 12 and 36 bohr probes compare
the original charts, boundary-side correction alone, regular near-zero
atomic p behavior alone, and exact quarter-cell translations for this
structure. Replay the two stored maximum absolute pair discrepancies
per split within 1e-12 e/bohr³. Use the proposal's 1e-8 relative flag
on the 36 bohr one-sided symmetry mismatch to distinguish the causes.
No band solve, eight-site evaluation, formal gate or production edit.

## 2026-12-22 · evt-0132 · separate center artifacts from the image cutoff in rehearsal · actor: codex

One run of evt-0131 on pymuffintin `nmto-v3-d1a` `7e94c8d`, using the
two-site `03e4fc1` rehearsal data at fixed matrices. Script and output:
`evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/center_diagnostic.{py,log}`.
The archived four absolute maxima replayed within 1e-12 e/bohr³.

Maximum one-sided symmetry density mismatch relative to the fixed probe
peak, reference / first moment:

| Image radius | Original | Correct integer face coordinates only | Regular atomic p limit only | Exact fixture translations |
|---|---|---|---|---|
| 12 bohr | 4.01e-5 / 3.42e-5 | 2.10e-5 / 8.12e-5 | 1.64e-5 / 6.31e-5 | 2.10e-5 / 8.12e-5 |
| 36 bohr | 4.18e-5 / 4.20e-5 | 1.67e-17 / 2.69e-16 | 2.68e-16 / 5.38e-16 | 1.67e-17 / 2.69e-16 |

Seven distinct near-center points had nonzero offsets up to 5.71e-15 bohr.
The original exact-zero branch leaves the atomic p wave at its first
mesh value there. Replacing only that factor by its linear continuation
to zero removes the 36 bohr anomaly. Independently, using exact one-sided
face positions or the fixture's quarter translations does so as well.
At 12 bohr even the noncorner errors persist. No general rounding rule,
production patch, eight-site result or approval follows. A6 remains open.

```sh
cd /Users/zerozaki07/tmp/pymuffintin-fp-nmto
set -o pipefail
unalias python
unalias python3
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
/opt/homebrew/bin/python3 -S -u "$dir/center_diagnostic.py" ../nmto-lead-archive/V3-D1a/rehearsal 2>&1 | tee "$dir/center_diagnostic.log"
```

- note: pymuffintin-mt-bdmk = evt-0132 two-site diagnostic only on 7e94c8d; fix one-sided probe mapping before interpreting image results; A6 open, D1a formal approval pending; historical G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034)

## 2026-12-22 · evt-0133 · repair near-center waves and one-sided probes · actor: codex

The user requested a fix, a merge into pymuffintin main and publication
of main and the libmuffintin harness. Start from nmto-v3-d1a 7e94c8d.
Keep the 12 bohr image set, frozen archives, default split and scalar
relativistic path unchanged. This is not approval of the eight-site run.

One focused two-site regression on both evt-0132 archives, checked against
their recorded SHA-256 digests. On the positive x axis at 0, 1e-11, 1/2
and 1 times the first mesh radius, require large-component basis values
within 1e-11 absolute of the first-sample regular radial law plus the
unchanged interstitial and subtraction terms. Compare boundary charts
against exact quarter translations within 1e-12 bohr. Require the 36 bohr
one-sided relative density mismatch at most 1e-8; report 12 bohr only.
Require finite values. Stop on pass; on failure diagnose once, do not
relax bounds or run a formal gate.

## 2026-12-22 · evt-0134 · land the opt-in split and center fixes on main · actor: codex

Per the user's instruction, fast-forwarded pymuffintin main to
nmto-v3-d1a and pushed main (471ee96 to 828c9f8 on origin). This includes
the opt-in split, the prepared driver, regular submesh Schrödinger waves
(3710794) and one-sided face selection (828c9f8). The user also authorized
publication of the harness history since ffa6639. This supersedes the
local-only publication hold, not the hold on formal acceptance.

One evt-0133 regression on that tree before commit, using the unchanged
two-site archives from libmuffintin 03e4fc1. No native solve. Both
archive digests matched. The maximum basis error was 1.34e-15 and the
maximum chart error was 4.45e-15 bohr (rounded up).

| Frozen split | Relative one-sided mismatch, 12 bohr | 36 bohr |
|---|---:|---:|
| reference | 2.1012e-5 | 8.0360e-16 |
| first-moment | 8.1169e-5 | 1.2115e-15 |

The focused regression passed. The 12 bohr image truncation is still
visible; the extended sum is a fixed-matrix diagnostic, not a new default.
No eight-site candidate, 7+4 box measurements or gate run.

```sh
cd /Users/zerozaki07/tmp/pymuffintin-fp-nmto
set -o pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
/opt/homebrew/bin/python3 -S -u "$dir/center_fix.py" ../nmto-lead-archive/V3-D1a/rehearsal 2>&1 | tee "$dir/center_fix.log"
```

- state: pymuffintin-mt-bdmk = plan.v3 adopted (evt-0129); V3-D1a implementation landed on pymuffintin main 828c9f8 (evt-0134), opt-in, not accepted; proposal and 7+4 box protocol await approval, no V3-D1a gate registered or run
- note: pymuffintin-mt-bdmk = Two-site center and chart regression passed (evt-0134); A6 image cutoff remains open before V3-D2. D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034); global-tree retained as control.
- note: pymuffintin-fp-nmto = plan.v3 (evt-0114, revised evt-0116); R1 PASS evd-0027; I1v2 PASS evd-0031; S1v2 FAIL evd-0032 accepted evt-0105; P5fix c71c4fc/a11aac7 superseded by P6; F1 PASS evd-0036; P6 landed da5b8bf (evt-0120); ADR-0008 A4, A5, A6 open; mt-bdmk V3-D1a opt-in first-moment split and center fixes landed on main 828c9f8, default reference, not formally accepted (evt-0134)

## 2026-12-23 · evt-0135 · specify the moving 27 image comparison · actor: codex

User-requested A6 design diagnostic on pymuffintin main 828c9f8, not a
gate. Use both hash-matched two-site rehearsal archives of evt-0134,
keeping the solved matrices, Fourier part, augmentation and weights fixed.
For each source, center the 3 by 3 by 3 stencil on the nearest periodic
image of that source, with the Bloch phase of each absolute translation.
Compare to the fixed 36 bohr real sum, with fixed 12 bohr as control.

On the 32 cubed midpoint grid report the sampled relative density L2
error and peak absolute error. On each of the six half-cell switching
planes use the 32 by 32 transverse midpoints plus the two projected atom
centers. Compare density limits at the same point with the two distinct
stencils. Transform the direction of approach along with the point.
Report RMS and maximum absolute jumps, with maximum relative to the
sampled bulk peak of the 36 bohr field. Report both raw and projected
densities. Use 1e-8 as the prior concern flag for relative L2 or relative
peak jump, not an acceptance threshold. One finite-data run, no parameter
sweep, new solve, eight-site calculation or production change.

## 2026-12-23 · evt-0136 · measure moving-image errors and switching jumps · actor: codex

One diagnostic run as specified in evt-0135, pymuffintin main 828c9f8,
two-site archives from libmuffintin 03e4fc1. Both digests matched. No
native solve. The 36 bohr reference uses 619 translations. Both sites
lie within a quarter cell of one another in each coordinate, and the
hard radii are below a quarter cell. Thus on the two home hard spheres
the moving stencil is the fixed 27 stencil. The 36 bohr comparison only
changes real sums during evaluation, not the solved matrices.

Density projected over the four archived operations. Bulk errors use
32,768 midpoints. Jumps use 6,156 paired traces. Absolute columns are
in electrons per cubic bohr; relative peak jump uses the sampled bulk
peak of the 36 bohr field, not the local density at the jump.

| Split | Fixed relative L2 | Moving relative L2 | Moving max abs error | Jump RMS | Jump max abs | Relative peak jump |
|---|---:|---:|---:|---:|---:|---:|
| reference | 1.74240e-5 | 6.65940e-8 | 2.39084e-8 | 4.90406e-9 | 1.91110e-8 | 2.18240e-8 |
| first-moment | 7.38153e-5 | 4.13423e-7 | 1.45722e-7 | 2.93039e-8 | 1.10174e-7 | 1.26134e-7 |

Moving reduces relative L2 by factors of 262 and 179 respectively.
Both the remaining L2 errors and relative jumps exceed the 1e-8 concern
level. The first-moment raw peak jump is 1.15733e-7 before averaging.
The projected peak is at fractional (0.171875, 0.5, 0.171875) or an
equivalent point. The six planes lie at 1/2 and 3/4 along each axis,
so they coincide with dyadic faces from level two onward in this cell.
No conclusion about actual tree cost or a new default. A6 remains open.

```sh
cd /Users/zerozaki07/tmp/pymuffintin
set -o pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
/opt/homebrew/bin/python3 -S -u "$dir/moving27.py" ../nmto-lead-archive/V3-D1a/rehearsal 2>&1 | tee "$dir/moving27.log"
```

- note: pymuffintin-mt-bdmk = A6 open: two-site moving 27 improves first-moment relative L2 by 179 times vs fixed 27 but leaves 4.13e-7 relative L2 and 1.10e-7 absolute peak jump (evt-0136); no production change or formal gate. D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034).

## 2026-12-23 · evt-0137 · specify minimum image counts on the two-site field · actor: codex

User-requested cutoff study, not a gate. Use the first-moment rehearsal
archive and the same 32 cubed midpoint grid, four-operation density
projection, 36 bohr fixed reference and frozen solve as evt-0136
(pymuffintin 828c9f8, archive from libmuffintin 03e4fc1). Count images
per source per point, including the nearest image. Stop each ordered
family at its first finite projected relative L2 strictly below 1e-7:

1. Complete shells about the nearest source image, squared integer
   offset length 0 through 6 (1, 7, 19, 27, 33, 57, 81 images).
2. Nearest images by actual point-to-image distance, 1 through 81.
3. Retain the original moving cube of 27 and add nearest omitted images
   one by one through 81 total.

Reuse the evt-0136 value for the identical 27 cube. Order exact distance
ties lexicographically by translation. Check that the searched offset
cube includes all potentially selected images. No monotonicity assumption
or extrapolation to other stencils. One run, no additional convergence
tests, no switch-plane or peak-error gate, no new solve or code change
in pymuffintin.

## 2026-12-23 · evt-0138 · record the three first-moment image-count crossings · actor: codex

One evt-0137 run on pymuffintin main 828c9f8, using the hash-matched
two-site first-moment archive from libmuffintin 03e4fc1. For each source
and point, use the absolute translation for the Bloch phase. Contract
the real-layer differences with the archived inverses and Lagrange
matrices before taking the quadratic density change. The reference is
the 619-translation sum at the same frozen coefficients.

| Ordered family | Last count above target | Relative L2 | First count below target | Relative L2 |
|---|---:|---:|---:|---:|
| Complete centered shells | 33 | 1.17531e-7 | 57 | 2.58518e-8 |
| Nearest by point-to-image distance | 24 | 1.13635e-7 | 25 | 9.41155e-8 |
| Moving 27 plus nearest omitted | 29 | 1.04266e-7 | 30 | 7.75975e-8 |

The nearest 25 need not be a subset of the original moving 27. The two
distance-ranked methods can introduce additional switching surfaces
inside dyadic boxes. Only the complete centered shells keep the previous
switching geometry. These are sampled bulk minima within each family,
not bounds on the jumps, tree cost or a re-solved density. No change to
the default or gate status.

```sh
cd /Users/zerozaki07/tmp/pymuffintin
set -o pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
/opt/homebrew/bin/python3 -S -u "$dir/image_counts.py" ../nmto-lead-archive/V3-D1a/rehearsal 2>&1 | tee "$dir/image_counts.log"
```

- note: pymuffintin-mt-bdmk = A6 open: two-site frozen first-moment relative L2 below 1e-7 at nearest 25, moving cube plus 3 or complete centered shells of 57 (evt-0138); switch jumps not measured for these stencils. D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034).

## 2026-12-23 · evt-0139 · scope the move to an eight-site moving cutoff · actor: codex

The user requested continuing with a moving cutoff. The pending D1a
proposal fixes the original 12 bohr control and changes only the split;
it does not define a moving-cutoff comparison. The eight-site input has
pairs separated by half a lattice period along a Cartesian axis, unlike
the two-site rehearsal. The complete-shell switching planes for those
pairs pass through the target centers, so the image set at a center is
not the image set everywhere on its hard sphere. Resolve the stencil and
comparison scope separately from formal gate registration.

## 2026-12-23 · evt-0140 · define the combined nearest-25 eight-carbon diagnostic · actor: codex

The user selected the nearest 25 and **only** a new first-moment
candidate versus the original fixed control, measuring their combined
effect, not acceptance. Do not open the D1a formal packet. Use clean
pymuffintin main 828c9f8 and the pinned libmuffintin 03e4fc1 native
module of evt-0130. Keep the cubic input, first corrected regional-fft
step, 32 valence electrons, active shells and all other settings.

Select 25 per source by actual distance, breaking ties by lexicographic
translation, including the phase of the absolute translation. Project
both pointwise real layers on each home hard sphere (64 Gauss-Legendre
latitudes by 128 azimuthal midpoints). Use these traces and their energy
derivatives in the existing finite kink/slope prescription. No manual
Hermitian averaging of the traces. Report their adjoint defects. This
defines an experimental finite representation, not a proof that the
piecewise moving waves satisfy the homogeneous interior equation.

Before the solve, check the new layer implementation on the separate
two-site rehearsal geometry against direct image sums (D at most 2e-9,
including energy derivatives). One eight-site candidate, separate archive
tag, with matching replay (absolute 1e-12 plus relative 1e-11). Require
finite arrays, positive overlap and represented count, Fermi occupations
in [0,2] within 1e-12, weighted occupations, trace of PS and normalized
regional valence within 1e-10 of 32. These are diagnostic safeguards.

Compare occupied spectra and the 11 evt-0130 boxes using the original
frozen coordinates and metrics. Keep the 7 historical control rows; use
the digest-pinned fixed archive for the 4 remaining controls, never
regenerate it. Measure all 11 candidate rows. Peak and weighted L2 are
measurements only, not gate conditions. The earlier single-change
forecasts do not apply. No tree count, second solve or follow-on stage.
One thread per process; 45 minutes and 16 GiB for setup and solve;
30 minutes, four ranks and 4 GiB for boxes. On failure stop, preserve
results and allow at most 10 minutes of read-only diagnosis. No retry.

## 2026-12-23 · evt-0141 · measure the combined nearest-25 candidate on eleven boxes · actor: codex

One diagnostic run of evt-0140. Pymuffintin main
828c9f8d3322c03634865e4d564484225b8e205d plus the two local diagnostic
drivers below, libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e,
native module SHA-256
b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2.
The new archive is tagged diagnostic-first-moment-nearest25 and is
deliberately not accepted by the ordinary fixed-image reader. No
production changes or V3-D1a formal evaluation.

The two-site direct comparisons for the new real layer and derivative
were 3.12e-17 and 2.08e-17. The eight-site regional-fft solve completed
once. Reload agreed at all three stored points. The smallest overlap
eigenvalue was 2.08952; occupations were in range. Weighted occupations,
trace of PS and normalized regional valence were within 2.14e-14 of 32;
the unnormalized represented valence was 32.17512283. The first 16 bands
spanned -0.35903001 to 0.21641108 Ha; the maximum absolute change from
the frozen control was 0.000226461 Ha (6.16 meV), not a gate.

The maximum elementwise adjoint defects of the projected reference
boundary matrix and its energy derivative were 9.79e-9 and 8.19e-8.
With switching sheets crossing hard spheres, neither exact reciprocity
nor the interior regular-wave slope relation is established. These
observations are not an error estimate against an eight-site 36 bohr
solve. No such solve was performed.

Control: frozen reference split and fixed 12 bohr images, SHA-256
f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631.
Rows 1–7 reuse the historical values at 1e02beb. Rows 8–11 were measured
on the same frozen control using the current reader. All 11 after rows
use the new candidate, the original frozen probes and 192 operations.
Peak P in units of 1e-7 electrons per cubic bohr, physical L2 Q in units
of 1e-8 electrons per bohr to the power 3/2; deltas are after minus before.

| ID | Level (i,j,k) | P before | P after | Delta P | Q before | Q after | Delta Q |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 (2,1,1) | 5.06325 | 1.48801 | -3.57525 | 3.538566 | 1.024445 | -2.514121 |
| 2 | 4 (3,0,0) | 7.90160 | 2.94987 | -4.95173 | 5.392171 | 2.459114 | -2.933056 |
| 3 | 4 (1,1,13) | 3.92590 | 0.90118 | -3.02472 | 2.380567 | 0.639909 | -1.740657 |
| 4 | 4 (0,1,4) | 1.81155 | 1.81030 | -0.00125 | 0.910361 | 0.910613 | +0.000252 |
| 5 | 5 (7,3,30) | 0.12640 | 0.12638 | -0.00002 | 0.022590 | 0.022597 | +0.000007 |
| 6 | 6 (13,0,0) | 0.08101 | 0.01753 | -0.06348 | 0.007943 | 0.000825 | -0.007118 |
| 7 | 6 (16,0,0) | 0.02432 | 0.03341 | +0.00910 | 0.002739 | 0.002952 | +0.000213 |
| 8 | 3 (0,0,5) | 3.12578 | 3.12059 | -0.00519 | 1.625686 | 1.626150 | +0.000464 |
| 9 | 4 (0,1,2) | 5.80908 | 1.56917 | -4.23991 | 1.975862 | 0.625015 | -1.350847 |
| 10 | 4 (0,1,3) | 4.22271 | 4.22336 | +0.00065 | 1.919280 | 1.803026 | -0.116254 |
| 11 | 4 (0,2,2) | 5.05954 | 2.69442 | -2.36511 | 3.512482 | 2.118122 | -1.394360 |

Six of the seven boxes crossing hard spheres had substantial peak
reductions. ID 10 had little peak change. The fine outer-only ID 7 got
worse at a small absolute scale. Seven to four boxes above the historical
1.86e-7 peak guide is descriptive only: these are selected local probes,
not a new density threshold, global tree count or split-only effect.

Setup/solve/reload: 102.13 s, peak RSS 1,289,568,256 bytes. Boxes:
773.89 s, four MPI ranks, largest observed per-rank peak RSS 457,129,984
bytes. Logs, tagged archive and per-box arrays are under
`/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/diagnostic-nearest25/`.

| Output | SHA-256 |
|---|---|
| `candidate.npz` | `0d63cdb055b60f99b237ac4ae63312e92e62d2478ae5e43e546d7a860f001636` |
| `solve.jsonl` | `0e288a9a8f56b311afa84b36ac447e57619c9528061c32c67a2d263fbed70c91` |
| `boxes/paired.csv` | `46a81bbe26239d84ff00dc2e91679e1198d1b0a77cd384dc0cf703b4b745f5b8` |

```sh
cd /Users/zerozaki07/tmp/pymuffintin
set -eo pipefail
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
out=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/diagnostic-nearest25
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/$dir:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir "$out"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/opt/homebrew/bin/timeout -k 5s 2700s /usr/bin/time -l /opt/homebrew/bin/python3 -S -u "$dir/nearest25.py" "$out" 2>&1 | tee "$out/solve.log"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/opt/homebrew/bin/timeout -k 5s 1800s /usr/bin/time -l /opt/homebrew/bin/mpiexec -n 4 /opt/homebrew/bin/python3 -S -u -m mpi4py "$dir/nearest25_boxes.py" "$out" 2>&1 | tee "$out/boxes.log"
```

- state: pymuffintin-mt-bdmk = V3-D1a implementation on main 828c9f8, not accepted; one separate combined first-moment plus nearest-25 diagnostic completed on eight sites and 11 boxes (evt-0141). The original fixed-image D1a proposal remains unrun, no V3-D1a gate registered.
- note: pymuffintin-mt-bdmk = A6 open: six hard-cut boxes improve in the combined diagnostic; moving cutoff boundary consistency and global cost unresolved. No production cutoff change. D1b landed unaccepted at 1e02beb; G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034).

## 2026-12-23 · evt-0142 · scope the fixed-27 comparison and paired D2 study · actor: codex

The user requested the missing first-moment plus fixed 27 comparison
followed directly by the full-tree D2 cost study, before D1b and D1c.
Both sides of D2 will use the 12 bohr fixed sum (27 translations),
their own boundary data and their matching evaluators. This measures
the cost of projecting the finite-cutoff densities, not the error of
approximating an infinite lattice sum. No moving-image reader, Poisson,
new fit or production change. Use pymuffintin main 828c9f8 and the
same 03e4fc1 native build as evt-0141 for the single new candidate.

The original 7 control rows plus the 4 additional fixed control rows
are now available in the before side of evt-0141. Reuse all eleven
without resampling. Before CSV SHA-256:
`75d1bbe62b20fac52fdcec76d0378035c6a4b6fcb0ca69f4fea618ce66bff854`.
The new after side uses the same frozen probes, archived measurement
driver, 192 symmetry operations and four ranks. Report paired changes,
not a global count extrapolated from eleven boxes.

## 2026-12-23 · evt-0143 · freeze the non-gate study and resource limits · actor: codex

The user explicitly selected the fixed-27 comparison without formal
acceptance, then D2 directly. No formal packet or gate is opened.
Use a fresh output location for one original cubic first-moment solve
on 828c9f8 with the native module and unmodified control digests of
evt-0141. Retain the diagnostic safeguards of evt-0140 for finite data,
candidate replay, overlap, occupations and electron counts; no moving
layers or new projected boundary. Report the same 16-band change and
the 11 local interpolation errors. Stop on an execution, provenance or
invariant failure. One serial solve (45 min, 16 GiB), one four-rank
after measurement (30 min, 4 GiB), one thread per rank, no retries.

D2: measure the original reference first, then the new first-moment
archive, on the same host in separate four-rank jobs with one thread per
rank. Each gets 120 min and 16 GiB aggregate RSS. Use the unmodified
production first-kind Chebyshev projection with order 12, marking
absolute coefficient-tail RMS above 1e-7 at all sites including cusps,
periodic 2:1 balance, symmetry, and max level 6. No 4096 stop. Record
rounds, nodes, balance and symmetry additions, unresolved leaves, wall
times, memory and last completed versus requested trees if interrupted.

Use the independent quadrature of tests/check_bdmk_1.py and the direct
orbital evaluator specific to each input. Compare relative volume L2
against 1e-7, maximum error divided by the reference peak against 5e-7,
both outside r < 0.2a, and whole-cell unscaled charge difference against
1e-7 electrons. A miss is a measurement, not permission to retune; no
equal-accuracy speedup claim on a miss. No numerical repeats or D3.

## 2026-12-23 · evt-0144 · complete fixed-27 control comparison and start D2 · actor: codex

Non-gate comparison on pymuffintin main
828c9f8d3322c03634865e4d564484225b8e205d and libmuffintin
03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e. Native module SHA-256
`b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2`.
One first-moment archive with 12 bohr and 27 translations. The first
16 eigenvalues differed from the control by at most 0.00023068238 Ha
(6.28 meV); unnormalized regional valence 32.17513054. Archive replay
matched. The minimum overlap eigenvalue was 2.08955. Weighted occupations,
trace of PS and normalized regional charge were within 5.69e-14 of 32.
Solve and reload 65.04 s, maximum RSS 1,715,732,480 bytes. After boxes
483.27 s on four ranks, sampled aggregate RSS peak 1,286,992 KiB.

Same definitions and control rows as evt-0141. P in units of 1e-7
electrons per cubic bohr, Q in units of 1e-8 electrons per bohr to the
power 3/2. Deltas are after minus before. No moving images on either side.

| ID | Level (i,j,k) | P before | P after | Delta P | Q before | Q after | Delta Q |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 (2,1,1) | 5.06325 | 1.47659 | -3.58667 | 3.538566 | 1.023777 | -2.514789 |
| 2 | 4 (3,0,0) | 7.90160 | 2.94740 | -4.95420 | 5.392171 | 2.459275 | -2.932896 |
| 3 | 4 (1,1,13) | 3.92590 | 0.90250 | -3.02340 | 2.380567 | 0.639623 | -1.740943 |
| 4 | 4 (0,1,4) | 1.81155 | 1.81138 | -0.00017 | 0.910361 | 0.910167 | -0.000194 |
| 5 | 5 (7,3,30) | 0.12640 | 0.12637 | -0.00003 | 0.022590 | 0.022585 | -0.000005 |
| 6 | 6 (13,0,0) | 0.08101 | 0.00243 | -0.07858 | 0.007943 | 0.000310 | -0.007633 |
| 7 | 6 (16,0,0) | 0.02432 | 0.02431 | -0.00001 | 0.002739 | 0.002738 | -0.000001 |
| 8 | 3 (0,0,5) | 3.12578 | 3.12492 | -0.00086 | 1.625686 | 1.625478 | -0.000208 |
| 9 | 4 (0,1,2) | 5.80908 | 1.56888 | -4.24020 | 1.975862 | 0.624611 | -1.351251 |
| 10 | 4 (0,1,3) | 4.22271 | 4.22082 | -0.00189 | 1.919280 | 1.802642 | -0.116638 |
| 11 | 4 (0,2,2) | 5.05954 | 2.69412 | -2.36541 | 3.512482 | 2.118139 | -1.394343 |

The 7 to 4 change in local peaks above the historical 1.86e-7 guide also
occurs without moving images. The coarse mixed ID 10 still shows almost
no peak improvement. This is not an independent global error estimate.
The first-moment input for D2 is frozen here; A6 remains distinct.

Output root `/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/diagnostic-fixed27/`:
`solve.log`, `solve.jsonl`, `boxes.log`, `boxes/after/`, `boxes/paired.csv`
and `first-moment.npz`. Candidate SHA-256
`ab99b0657c42432b701194b279faaae24cdbff83cea3e8eac2d343d87f6693df`,
paired CSV `61a5a1401a5ab5cb8aab0b2030adf969f59659e38625c1a2264bad8c895c6b60`.

```sh
cd /Users/zerozaki07/tmp/pymuffintin
set -eo pipefail
packet=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
out="$packet/diagnostic-fixed27"
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir "$out"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/opt/homebrew/bin/timeout -k 5s 2700s /usr/bin/time -l /opt/homebrew/bin/python3 -S -u "$dir/fixed27.py" "$out" 2>&1 | tee "$out/solve.log"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export PYTHONPATH="$PYTHONPATH:$PWD/$dir"
/bin/zsh "$dir/study_mpi.zsh" 1800 4096 "$dir/fixed27_boxes.py" "$out" ab99b0657c42432b701194b279faaae24cdbff83cea3e8eac2d343d87f6693df 2>&1 | tee "$out/boxes.log"
```

D2 started on the fixed reference. Each rank evaluates at most 8192
points per raw batch. Rank zero runs the production adaptive tree, with
the historical budget abort removed from the experiment, not the old
test. The independent direct reference splits 192 operations across
ranks after projection. Terminal fields are saved before that reference.

- state: pymuffintin-mt-bdmk = Fixed-27 diagnostic complete (evt-0144), paired V3-D2 cost study started as requested (evt-0143). No formal D1a run, production changes or Poisson.

## 2026-12-23 · evt-0145 · finish the paired full-tree D2 cost study · actor: codex

Completed one projection and one independent reference per input under
evt-0143. Pymuffintin 828c9f8, frozen arrays only, no native solve in D2.
Control SHA-256 `f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631`;
first-moment input from evt-0144. Both jobs completed within budget.
[Paired cost and accuracy rows](evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/d2_cost.csv).

| Input | Completed partitions | L4 / L5 / L6 | Leaves per atom | Tail / symmetry / balance splits | Final / cumulative raw samples | Projection / direct reference / wall (s) | Sampled aggregate peak RSS (GiB) |
|---|---|---|---:|---|---|---|---:|
| reference | 64 → 512 → 3200 → 13280 → 13728 | 2784 / 10432 / 512 | 1716 | 1824 / 9 / 128 | 23721984 / 27095040 | 1877.83 / 394.23 / 2273.93 | 2.10 |
| first-moment | 64 → 400 → 3200 → 10592 → 11040 | 3168 / 7360 / 512 | 1380 | 1424 / 9 / 144 | 19077120 / 21786624 | 1735.19 / 328.35 / 2065.64 | 2.62 |

The peak RSS column is a two-second process-tree sum, not a simultaneous
hardware high-water mark. Projection includes refinement, orbital work,
symmetry, interpolation and MPI; it excludes polynomial storage and
independent quadrature. Each input used 29280 independent quadrature
points (5621760 raw evaluations), including 26880 outside the norm mask's
excluded ball. Charges use the unscaled full cell.

| Input | Relative L2 | Relative peak | Tree / direct electrons | Absolute charge error | Peak violations, probes / representative leaves |
|---|---:|---:|---|---:|---|
| reference | 1.20158e-7 | 1.00214e-6 | 32.0134493846 / 32.0134493979 | 1.33301e-8 | 46 / 2 |
| first-moment | 8.20656e-8 | 6.83881e-7 | 32.0003926655 / 32.0003926799 | 1.44433e-8 | 2 / 1 |

All peak violations occurred on representative leaves whose tails were
within the marking target. Both trees separately retained 64 unresolved
level-6 leaves. First-moment reduced leaves by 19.6% and observed
projection wall time by 7.6%. It met the L2 and charge comparisons but
missed the peak comparison. Reference missed both density comparisons.
Neither result establishes equal-accuracy speedup, infinite-image error
or agreement of unscaled charge with 32. No retries or follow-on stages.

Under `/Users/zerozaki07/tmp/nmto-lead-archive/V3-D2-fixed27/`:

| Artifact | SHA-256 |
|---|---|
| `reference/run.log` | `fc82955164a0e127ab6bd011d14755d48ff405ed9ca501db4d1dcd6b7cb720d0` |
| `reference/tree.npz` | `0a237b87226888050de0735283def1fdb06a82bd97b53cbbcf60306161991b69` |
| `first-moment/run.log` | `53acf33a1002bdba93c9d73373674476aae41e2d4106cbf6dbd6ae2364a29d06` |
| `first-moment/tree.npz` | `f3428b22d58fe348c5f90f3cf0bfca093d49974f5779c6d1458eaa1018ca5802` |

Commands, in order (same environment for both):

```sh
cd /Users/zerozaki07/tmp/pymuffintin
set -eo pipefail
packet=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a
dir=../libmuffintin-harness/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal
out="$packet/diagnostic-fixed27"
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PYTHONPATH="$PWD/src:$PWD/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
root=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D2-fixed27
case_name=reference
mkdir "$root"
mkdir "$root/$case_name"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/bin/zsh "$dir/study_mpi.zsh" 7200 16384 "$dir/d2_cost.py" "$case_name" "$out/first-moment.npz" "$root/$case_name" 2>&1 | tee "$root/$case_name/run.log"
root=/Users/zerozaki07/tmp/nmto-lead-archive/V3-D2-fixed27
case_name=first-moment
mkdir "$root/$case_name"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/bin/zsh "$dir/study_mpi.zsh" 7200 16384 "$dir/d2_cost.py" "$case_name" "$out/first-moment.npz" "$root/$case_name" 2>&1 | tee "$root/$case_name/run.log"
```

- state: pymuffintin-mt-bdmk = Paired D2 cost study complete on 828c9f8 (evt-0145): reference 13728 leaves vs first-moment 11040, both fixed 27. First-moment meets relative L2 and charge comparisons but misses relative peak. No formal D1a gate or D3.
- note: pymuffintin-mt-bdmk = Both trees retain 64 unresolved level-6 leaves; independent peak violations were on leaves below the tail marking target. A6 open. D1b landed unaccepted at 1e02beb; historical G-BDMK-1 and G-BDMK-1v2 remain FAIL (evd-0029, evd-0034).

## 2026-12-27 · evt-0146 · investigate GitHub math rendering · actor: codex

The user reported literal TeX in the CoQui factorization in doc 18.
GitHub's rendered HTML for libmuffintin main at 03a62cf reproduces it.
Check the tracked reader documentation for missed or altered formulas.

## 2026-12-27 · evt-0147 · close the GitHub math rendering pass · actor: codex

Fast-forwarded libmuffintin main to the published 03e4fc1. The local
documentation changes protect Markdown-sensitive TeX, separate math from
prose and restore missing command prefixes. The initial comparison
identified 21 unrecognized inline expressions, plus altered TeX.

Checked the 29 reader-facing Markdown files using GitHub's rendered
HTML for unchanged pages and its GFM preview for all 18 edited files.
The 1,799 inline and 259 display expressions matched the source and all
2,058 produced MathML using GitHub's component in Chrome. No numerical
gate or publication.

## 2026-12-27 · evt-0148 · publish GitHub math fixes · actor: codex

At the user's request, committed the 18 documentation files checked
in evt-0147 and pushed libmuffintin main from 03e4fc1 to 10df556.

## 2026-12-27 · evt-0149 · extend the GitHub math guidance · actor: codex

Apply the lessons from evt-0147 to the repository instructions for
libmuffintin at 10df556 and pymuffintin at 828c9f8.

## 2026-12-27 · evt-0150 · align both repositories' math rules · actor: codex

The local AGENTS.md changes on the evt-0149 baselines give the same
inline syntax and GitHub preview instructions. GitHub's GFM endpoint
preserved the literal examples and all four corresponding TeX payloads
when rendered as math. No numerical gate.

## 2026-12-27 · evt-0151 · publish the shared math rules · actor: codex

At the user's request, committed and pushed the AGENTS.md changes from
evt-0150 to libmuffintin main at 5ca5163 and pymuffintin main at 831210c.

## 2026-12-28 · evt-0152 · document the Python production paths · actor: codex

Start from pymuffintin main at 831210c and the libmuffintin documentation
at 5ca5163. Follow the native numbered documentation layout for the
implemented application workflows. Exclude test cases and research probes.

## 2026-12-28 · evt-0153 · complete the production documentation · actor: codex

Local documentation on pymuffintin main at 831210c adds docs 03–07:
periodic waves, kink interpolation, full-potential corrections, regional
SCF with a diamond restart example, and fixed-orbital exchange. The README
indexes the chapters. Three Mermaid diagrams show the branching paths.

GitHub GFM preview preserved all 772 math payloads across the edited
pages after protecting inline TeX in docs 01–04. Checked local links and
example syntax. No solver run, numerical gate or publication.

## 2026-12-28 · evt-0154 · reorder the NMTO chapters · actor: codex

At the user's request, reorder the local documentation of evt-0153 on
pymuffintin main at 831210c so the wave and kink derivations precede
their use in the radial seam analysis.

## 2026-12-28 · evt-0155 · align chapter numbers and links · actor: codex

On the evt-0154 baseline, periodic waves are now doc 02, kink and NMTO
matrices doc 03, and radial seams doc 04. Historical references to doc 02
at 471ee96 still name the seam analysis. Checked chapter order, 35 local
chapter links and GitHub rendering of the affected paragraphs.

## 2026-12-28 · evt-0156 · prepare the Python documentation for publication · actor: codex

The user requests a commit and push of the production documentation
and chapter renumbering from evt-0153 and evt-0155 on pymuffintin main
at 831210c.

## 2026-12-28 · evt-0157 · publish the Python production documentation · actor: codex

Committed the nine Markdown files as pymuffintin cbd7ffe and pushed
main from 831210c. The remote main ref matches cbd7ffe and the Python
worktree is clean. No numerical gate.

## 2026-12-28 · evt-0158 · start FRA-LAPW for DFT · actor: codex

The user authorizes Kutepov FRA on libmuffintin main at 5ca5163e:
positive-energy plane waves, Dirac matching, bands, DFT SCF, runtime
input and documentation. Keep SRA available. HF and product bases are
out of scope. Remove private SPEX source anchors from the docs.

- state: fra-lapw = implementing DFT

## 2026-12-28 · evd-0037 · fra-lapw G-FRA-DFT-1 · main 5ca5163e + local FRA edits

DIGIT / PASS
Q: integrated shifted-mesh hydrogen SCF charge; class A; ref: 1 electron
bound: 1e-9 electron absolute; Delta < 1e-9, d < 1 (assertion only)
command: `set -o pipefail; export TBLIS_DIR="$(brew --prefix tblis)" CARGO_PROFILE_TEST_DEBUG=0 RAYON_NUM_THREADS=2; cargo test --locked -p libmuffintin-sphere -p libmuffintin-envelope -p libmuffintin-operators -p libmuffintin-dft -p libmuffintin-runtime --lib --test core_dirac --test projection --test sra_nonrelativistic_limit --test single_dft_scf --test spinor_product_input -- fra_ sra_ spinor_spec:: spinor_projection_preserves recipe_compiles_without_manual_spinor signed_kappa_energies spherical_reference_is_added full_spinor_ collinear_bz_and_transverse physical_pq_matches one_physics_seam 2>&1 | tee ../libmuffintin-harness/evidence/2026-12-28-fra-dft.log | tail -100`
log: `evidence/2026-12-28-fra-dft.log`
scope: 28 focused tests passed. The Input V3 FRA workflow retained its
mode through two smoke iterations, solved two finite bands at Gamma and
X, and rejected spinor product input. The fixture uses deliberately
loose SCF thresholds; no material convergence or FlapwMBPT agreement
is inferred. No further numerical checks.

## 2026-12-28 · evt-0159 · complete FRA-LAPW for DFT · actor: codex

Local libmuffintin changes on 5ca5163e add the user's `approximation`
selector under `spinor-first-variation`. Omitted or `sra` keeps SRA;
`fra` enables positive-energy interstitial spinors, two-component
boundary matching, confined orbitals and consistent four-component
fields. HF and product bases remain SRA-only. FFTW DFT compiled
(`cargo check --locked -p libmuffintin-dft --lib --features fft-fftw`).
Removed private SPEX source anchors and checked affected mathematics
with GitHub's Markdown renderer.

- state: fra-lapw = DFT implemented locally; G-FRA-DFT-1 passed
- note: fra-lapw = evd-0037; no material or cross-code accuracy claim

## 2026-12-28 · evt-0160 · start the NMTO density routes chapter · actor: codex

Document routes A, B and C for pymuffintin main at cbd7ffe. Assess
test-only use of whole-valence projection from the paired cost study
(evt-0145), without changing the solver or running a numerical gate.

## 2026-12-28 · evt-0161 · document whole-valence projection as test-only · actor: codex

Local pymuffintin chapter 08 and the README on cbd7ffe distinguish
direct projection (A), local subtraction (B) and upstream orbital
regularity (C). The test-only designation concerns A, not the DMK
kernel. The paired study measured projection, not Poisson or SCF.
Checked the affected GitHub Markdown rendering and local chapter links.
No new numerical run, gate or change to the authorized plan.

## 2026-12-28 · evt-0161 · prepare FRA-LAPW publication · actor: codex

The user requests a commit and push of the FRA DFT implementation and
documentation cleanup from evt-0159 on libmuffintin main at 5ca5163e.

## 2026-12-28 · evt-0162 · disambiguate the FRA publication request · actor: codex

This entry supersedes the second evt-0161 heading, "prepare FRA-LAPW
publication", after concurrent appends. Use evt-0162 for the user's
request to publish evt-0159. The NMTO chapter entry retains evt-0161.

## 2026-12-28 · evt-0163 · publish FRA-LAPW for DFT · actor: codex

Pushed libmuffintin main from 5ca5163e through 5462c22 (private SPEX
anchor cleanup) to ceaccf9 (FRA-LAPW and documentation). The remote
main ref matches ceaccf9. Numerical evidence remains evd-0037.

- state: fra-lapw = DFT published on main at ceaccf9

## 2026-12-28 · evt-0164 · prepare chapter 08 for publication · actor: codex

The user requests publication of the chapter and README from evt-0161
on pymuffintin main and of the shared harness branch.

## 2026-12-28 · evt-0165 · publish chapter 08 · actor: codex

Pushed pymuffintin main from cbd7ffe to 1e24285. Chapter 08 and the
README describe the test-only whole-valence projection and the paired
cost study in evt-0145. No solver changes or new numerical gate.

## 2026-12-28 · evt-0166 · remove development labels from the derivations · actor: codex

The user requests a readability edit to libmuffintin doc/ on ceaccf9.
Replace development-stage identifiers with the corresponding methods
and interfaces; retain schema versions and technical cross-references.

## 2026-12-28 · evt-0167 · describe calculations instead of milestones · actor: codex

Updated eleven numbered documents locally on libmuffintin ceaccf9.
Replaced internal progress labels with operation names, removed the
staging graph and release checklist, and aligned the relaxed-core mixing
description with the total-density mixer in hf_scf.rs. Checked affected
math payloads in GitHub's Markdown preview. No code or numerical gate.

## 2026-12-28 · evt-0168 · prepare the documentation push · actor: codex

Publish only the eleven libmuffintin documents from evt-0167 on main.

## 2026-12-28 · evt-0169 · publish the documentation cleanup · actor: codex

Pushed libmuffintin main from ceaccf9 to 38a8a38. The remote ref matches
and the main worktree is clean. No ledger layout change.

## 2026-12-28 · evt-0170 · start the PDE explanation in chapter 08 · actor: codex

Explain the spherical and overlapping muffin-tin interfaces and the
cost of approximating their density on cut cells for numerical PDE
readers. Documentation only on pymuffintin main at 1e24285.

## 2026-12-28 · evt-0171 · explain the two MT interface mechanisms · actor: codex

Local pymuffintin chapter 08 on 1e24285 and its SVG distinguish the
spherical potential step from the two OMT representation defects.
The cut-cell model describes density interpolation, not a Poisson
error estimate. Checked the affected GitHub math and tables, local
links and SVG rendering. No numerical run or change to the study.

## 2026-12-28 · evt-0172 · prepare the interface explanation for publication · actor: codex

The user requests a commit and push of the revised pymuffintin
chapter 08 and the accompanying schematic from evt-0171.

## 2026-12-28 · evt-0173 · publish the interface explanation · actor: codex

Pushed pymuffintin main from 1e24285 to f1ff15f. The revised chapter
and doc/figures/08_nmto_interfaces.svg are in the same commit.

## 2026-12-28 · evt-0175 · investigate the kink identity display · actor: codex

The user reports a missing end of the cases environment in chapter 03
on pymuffintin f1ff15f. Check the GitHub rendering without changing the
NMTO identity.

## 2026-12-28 · evt-0176 · split the kink moments into two displays · actor: codex

Local chapter 03 on pymuffintin f1ff15f now gives the lower moments
and the highest moment separately. The GitHub preview preserved all
eight affected expressions, which rendered in MathJax.

## 2026-12-28 · evt-0177 · clarify radial channels and slope cancellation · actor: codex

Add a short explanation for readers of chapter 08 who know PDEs but
not muffin-tin orbitals. Documentation only on pymuffintin f1ff15f.

## 2026-12-28 · evt-0178 · explain the MT partition and tree interpolation · actor: codex

Local chapter 08 on pymuffintin f1ff15f distinguishes hard spheres
from overlapping wells, explains radial slope cancellation, and defines
the balanced octree, Chebyshev interpolation and tail criterion.
GitHub preserved all formula payloads and local MathJax rendered them.
No new numerical run.
