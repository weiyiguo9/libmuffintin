# Acceptance gates: `h2-lda`

[Workstream](../ledgers/h2-lda/ledger.md) · [All gates](../gates.md)

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-H2-LDA-1 | `h2-lda` | HOMO eigenvalue, LDA-PW92, matched box | periodic PySCF, `examples/h2_dft/periodic-reference.json` | 1e-3 Ha | `examples/h2_dft/compare.py` | closed, evd-0001 |
| G-H2-LDA-2 | `h2-lda` | total energy, matched box | same | 2e-2 Ha | `examples/h2_dft/compare.py` | closed, evd-0001 |
