# Acceptance gates: `hf-input`

[Workstream](../ledgers/hf-input/ledger.md) · [All gates](../gates.md)

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-HFI-1 | `hf-input` | lowered HF spec vs hand-built spec, six rows in `plans/hf-input/plan.v1.md` | the hand-built spec | exact (`PartialEq`) | `crates/mt-runtime/tests/input_exact_exchange.rs` (planned) | proposed |
| G-HFI-2 | `hf-input` | `hf_energy_terms_ha total`, converted `h2_hf` example, A0 settings | the `h2-hf` A0 log on `main` | 1e-10 Ha | `examples/h2_dft/compare.py` HF mode | proposed |
