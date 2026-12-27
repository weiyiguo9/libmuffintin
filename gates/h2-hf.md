# Acceptance gates: `h2-hf`

[Workstream](../ledgers/h2-hf/ledger.md) · [All gates](../gates.md)

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-H2-HF-0 | `h2-hf` | exchange, eigenvalue, and total identity residuals | 0 | 1e-8 Ha | `crates/mt-runtime/tests/gamma_valence_hf.rs` | open, evt-0010 |
| G-H2-HF-1 | `h2-hf` | $\lvert E_x + E_H/2 \rvert$ at the converged product basis | 0 | 5e-4 Ha | `compare.py` HF mode (planned) | open, evt-0010 |
| G-H2-HF-2 | `h2-hf` | $E_H$, box 8, field 18 | periodic PySCF RHF `exxdiv=None` | 5e-4 Ha | same | open, evt-0010 |
| G-H2-HF-3 | `h2-hf` | total energy, box 8 | same | 2e-3 Ha | same | open, evt-0010 |
| G-H2-HF-4 | `h2-hf` | HOMO, box 8 | same | 1e-3 Ha | same | open, evt-0010 |
| G-H2-HF-5 | `h2-hf` | $E_x$, sharp Spencer–Alavi kernel, box 12 | isolated PySCF RHF, −0.6585914 Ha | 1e-3 Ha | same | open, evt-0010 |
