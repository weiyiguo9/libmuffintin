# Acceptance gates

A gate is a quantity, a reference, and a bound fixed before the first run.
Bounds are never revised after a result is seen; a different bound is a new
gate ID recorded in the workstream's [event stream](ledger.md). Unit-test
tolerances inside the crates on `main` are not gates and are not listed here.

## Gate index

| Workstream | Gate IDs / ranges | Records |
|---|---|---|
| `fra-lapw` | `G-FRA-DFT-1` | [gates/fra-lapw.md](gates/fra-lapw.md) |
| `h2-lda` | `G-H2-LDA-1`, `G-H2-LDA-2` | [gates/h2-lda.md](gates/h2-lda.md) |
| `h2-hf` | `G-H2-HF-0`, `G-H2-HF-1`, `G-H2-HF-2`, `G-H2-HF-3`, `G-H2-HF-4`, `G-H2-HF-5` | [gates/h2-hf.md](gates/h2-hf.md) |
| `kr-hf` | `G-KR-HF` | [gates/kr-hf.md](gates/kr-hf.md) |
| `ctf-rs` | `G-CTF-D1 to D6`, `G-CTF-S1`, `G-CTF-S1d`, `G-CTF-S1-CK7`, `G-CTF-S1-AMG`, `G-CTF-A1`, `G-CTF-C1`, `G-CTF-R1` | [gates/ctf-rs.md](gates/ctf-rs.md) |
| `ctf-tiled` | `G-CTF-T1`, `G-CTF-T2 to T4` | [gates/ctf-tiled.md](gates/ctf-tiled.md) |
| `hf-input` | `G-HFI-1`, `G-HFI-2` | [gates/hf-input.md](gates/hf-input.md) |
| `pymuffintin-fp-nmto` | `G-FPNMTO-R1`, `G-FPNMTO-I1`, `G-FPNMTO-S1`, `G-FPNMTO-I1v2`, `G-FPNMTO-S1v2`, `G-FPNMTO-F1` | [gates/pymuffintin-fp-nmto.md](gates/pymuffintin-fp-nmto.md) |
| `pymuffintin-mt-bdmk` | `G-BDMK-1`, `G-BDMK-1v2`, `G-BDMK-2`, `G-BDMK-3` | [gates/pymuffintin-mt-bdmk.md](gates/pymuffintin-mt-bdmk.md) |
| `mt-xc-angular` | `G-MT-XC-1` | [gates/mt-xc-angular.md](gates/mt-xc-angular.md) |

## Discipline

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

Append a gate-run evidence entry with:

`python3 update-status.py append <workstream> evd ...`

Use the evidence fields and order documented in `README.md`. Record the
gate ID(s), quantity and unit, class, reference, fixed bound, measured
difference and verdict, `main` revision, exact command, log path, and scope.
The append command owns the per-workstream evidence identity; do not use
the former global `evd-NNNN` IDs.
