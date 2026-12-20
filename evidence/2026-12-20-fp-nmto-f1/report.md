# P6 · fixed whole-shell fit · local review

Branch `fp-nmto-p6`, base `a11aac7329a89db1c64d5629efba01f66454cf1b`. The history introduces the fixed trial space directly. **No F1 execution, push or harness edits.**

- `2d134160acee65c7207e16e01a685b1305560c2a` fix(mto)!: project OMT wells onto a fixed whole-shell space
- `12a58a8b92947daff419db34190c2534c7591115` test(mto): cover fixed shell projections and prepare F1
- `e09b003ca5056b0f35d49e270e8247c2f05cda8e` docs(mto): derive the constrained continuous shell projection
- `da5b8bf222dbb6275baf5b2058c43a12f17a1121` test(mto): retire the sampled S1v2 runner

[Patch](stage.patch) · [Stat](stat.txt) · [Tests](tests.log) · [First steps](records.md) · [Trial-space diagnostic](trial-space.md) · [Original design](design.md)

## Implementation relative to the design

The continuous objective, fixed interiors, same-raw cell moments, periodic overlaps and lens corrections stand. The approved change replaces the native-knot trial space by a single degree-seven polynomial. `omt.SHELL_FREE_MODES = 2` is the sole production choice, with no per-site or runtime override. Geometry, field moments, residual and reconstruction all use the same Bernstein representation of H₀,H₁,H₂ and the two bubbles. The background multiplies I minus the sum of H₀. Native internal shell points enter only radial sampling and the separate matrix integral. No variable-interior model.

The recipe names `continuous-l2`, `c2-hermite-degree-7` and `fixed-2-bubble-galerkin-v1`. Root assembles the fit once per field, broadcasting the result to radial workers. No new threads or nested parallelism. Geometry is assembled per fit, not cached between SCF iterations. See [doc 01](/Users/zerozaki07/tmp/pymuffintin-fp-nmto/doc/01_continuous_omt_fit.md).

## F1 definitions for review, unrun

- Q1: add 8 x³(1−x)³(2x−1)² Ha to g. Independent degree-seven Legendre polynomial plus variable background, six endpoint equations, GL16 and constrained QR/least squares including exterior volume. Maximum tail error ≤1e−10 Ha.
- Q2: same diamond Fourier field and complete MT projection through l=4; site maxima ≤1e−10 Ha, mapped tail and constant differences ≤1e−9 Ha. All full-interval comparisons include endpoints and real stationary points of degree at most six.
- Q3: compare one fixed exported field per input at production and all orders doubled jointly. Whole-shell radial GL11→22 with analytic j₀ angular mean, no Lebedev. Raw lens (r,z,azimuth) (29,12,24)→(58,24,48) primitive and (25,10,20)→(50,20,40) conventional. MT lens (t,w) (12,7)→(24,14); concentric GL9→18; bipolar and indicator GL9×5→18×10; MT norm GL7→14. Same geometric cuts and NUFFT precision. Require max of |ΔV₀| and whole-tail max |Δv| ≤1e−7 Ha per input.
- Proposed command: `/opt/homebrew/bin/python3 -S tests/check_nmto_f1.py` under the [test environment](tests.log) without the pytest observer. Not run. No Q2 field or raised-order Q3 comparison used in development.

## Focused checks and unscored observations

30 serial tests passed in 77.17 s; seven passed per MPI rank in 5.64 s. Tests ran on the final files before commit (base HEAD in log). The resampling test covers 2, 7 and 17 nodes. MPI compares fit constants, RMS and active coefficients exactly. Downstream band/density checks keep the established tolerances.

| Quantity | Primitive | Conventional |
| --- | ---: | ---: |
| V₀ (Ha) | 0.414753295 | 0.176199492 |
| Continuous RMS (Ha) | 0.214582857 | 0.109143538 |
| RMS cost vs unlanded native-knot space | +6.10% | +8.16% |
| Peak absolute slope (Ha/bohr) | 7.69462 | 4.12006 |
| Peak absolute curvature (Ha/bohr²) | 145.393 | 81.254 |
| Max site disparity a11aac7 → P6 (Ha) | 0.433142 → 1.2772e−5 | 0.086069 → 1.5567e−5 |
| Unnormalized N_rep (e/cell) | 7.48446243 | 32.18803439 |
| Max absolute band change vs a11aac7 (mHa) | 2.06927 | 0.40444 |
| ΔE_tot vs a11aac7 (mHa/atom) | −3.95702 | −0.53071 |

Main's full-interval disparity can exceed the old node-only figure (0.415 Ha for primitive diamond). The current mismatches are comparable to the input-field asymmetry: hard-value pin differences 1.165e−5 and 9.029e−6 Ha, maximum mapped interstitial RMS 7.65e−5 and 1.92e−4 Ha. This is not an exact-symmetry claim. The model does not enforce monotonicity. The P5fix sampled RMS and the P6 continuous RMS measure different objectives; percentage costs above use the continuous native-knot diagnostic.

## Provenance

Native `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`; venv `/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1`; native module SHA256 `b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2`. The [observer](fixed/p6_records.py) captured both P6 first steps in the serial run. The [postprocessor](fixed/compare.py) read those captures: `/opt/homebrew/bin/python3 -S /tmp/nmto-lead/P6/fixed/compare.py` under the logged PYTHONPATH. [Records](records.md) include both versions' native-node tails, per-site extrema, all bands, energy, mapped discrepancies and input field asymmetries. Sources: [a11aac7 cubic](records/baseline-cubic.log), [unchanged primitive first step](../P5fix/review-tests.log), [main spline reconstruction](trial-space.jsonl).

The [previous unlanded patch](native-knot/stage.patch) and its original test log and tables are preserved in `native-knot/`. Prior field captures remain in `records/`; current ones are in `fixed/`. The previous trial-space script uses the old internal geometry API.
