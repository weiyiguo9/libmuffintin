# Acceptance gates: `fra-lapw`

[Workstream](../ledgers/fra-lapw/ledger.md) · [All gates](../gates.md)

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-FRA-DFT-1 | `fra-lapw` | shifted hydrogen SCF charge (class A), retained FRA selection and two finite bands at Gamma and X | one electron, explicit FRA task | absolute error < 1e-9 electron; exact route, successful two-step smoke workflow and band solve | `crates/mt-runtime/tests/single_dft_scf.rs`, `fra_first_variation_runs_shifted_scf_and_frozen_bands` | PASS, evd-0037; one run, at most three diagnostic computations on failure |
