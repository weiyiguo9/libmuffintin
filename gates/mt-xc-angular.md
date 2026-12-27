# Acceptance gate: `mt-xc-angular`

[Workstream](../ledgers/mt-xc-angular/ledger.md) · [All gates](../gates.md)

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
