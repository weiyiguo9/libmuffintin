# Acceptance gates: `ctf-tiled`

[Workstream](../ledgers/ctf-tiled/ledger.md) · [All gates](../gates.md)

| ID | Workstream | Quantity | Reference | Bound | Enforced by (on `main`) | State |
|---|---|---|---|---|---|---|
| G-CTF-T1 | `ctf-tiled` | block-sparse tile contraction against the dense path, six rows of `plans/ctf-tiled/plan.v1.md` section 4, class A | dense contraction of the zero-padded data | 1e-12 × max abs of the dense result; present-tile set exact | ctf-rs `docs/validation.md` "T1 block-sparse tiles"; WSL 1/2/4 once | proposed, draft plan |
| G-CTF-T2 to T4 | `ctf-tiled` | norm filter, `PairList` distribution, R-join; contracts in plan section 4 | T1 results and the supercell-folded reference | as in the plan; ε fixed at authorization | same | proposed, after T1 |
