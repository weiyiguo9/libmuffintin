# P5fix review — local only

Branch `fp-nmto-p5fix` on origin/main `8335e95839f99f4b1f099ce1ca5bc6069ac344c3`.

- c1fc26f18b16b8c4c36b6d3fdaa10f0e65e5e3b2 fix(mto)!: limit quintic shell controls to resolved data
- a8a111e68e14b1a2f14eb398e806380474097120 test(mto): cover first-step diamond charge and reference ranks
- 1e53dfdb57f82aad02dd28ecd518bf6f9570818b test(mto): check dense weighted shell control retention
- 050eb7bb0cc7a4074d0fca7fb7386f9a58a4e3cc fix(mto): select shell controls from the weighted design alone

[Patch](stage.patch) · [Stat](stat.txt) · [Test log](tests.log) · [All tail and band values](measurements.md)

**Review follow-up:** [Dense tests, all gains, sample counts and historical primitive tails](review.md) · [Incremental patch](review.patch) · [Follow-up log](review-tests.log) · [Galerkin estimate](galerkin.md)

## Selection rule

The native extension supplies candidate knots and integration panels, not a mandatory count. Begin with every interior knot; the weighted design determines which controls are supported, without a count of floating-point distances. Thin by equally spaced candidate indices with both endpoints retained. Solve for the common background and free controls together. Rebuild the pinned left controls for the current knot spacing every time; the last three are zero. Sphere rows independent of every unknown are omitted from the SVD but retained in residual diagnostics.

For diagonal weights W and design A, one thin SVD of B = √W A gives the transfer T = B⁺ √W, mapping the sampled RHS to controls. Reject controls with a numerical null-space component (row-space projection from retained right singular vectors, rank cutoff max(B.shape) × machine epsilon × σ_max). Also reject any control with absolute row sum of T above 15. Thus for accepted free controls, a perturbation bounded by δ in **every** sampled RHS can move no coefficient by more than 15δ. This includes the effect of the shared constant and overlapping images. The nonnegative B-splines form a partition of unity, so the tail lies inside the control hull. Its pinned controls also depend on the physical input jets; this stability guarantee is relative to the supplied data, not a universal absolute bound in Ha.

Why 15: alternating controls on an equally spaced cardinal quintic mesh give the knot response (1 − 26 + 66 − 26 + 1)/120 = 2/15. Allow twice its inverse gain for a measured value minus a fitted background. This explicit error budget is independent of the cubic data, not a cutoff between its singular values. Numerical rank alone admitted gains of many orders of magnitude.

Halve the offending sites' free counts, rounding down; if only the background is unsupported, thin all sites. Each reduction removes at least one free control. At zero free controls the unique two-endpoint Hermite quintic remains. If even the scalar column is unobservable or has excessive gain (e.g. all observations just above the hard boundary), fit the constant to the positive-weight interstitial observations alone and flag `interstitial_mean_anchor`. No unsupported free coefficient is returned. A positive interstitial weight is required. Neither diamond case needed the anchor.

`OmtFitDiagnostics` records `free_controls_per_site`, `smallest_singular_value`, `largest_singular_value` and the anchor flag. The checkpoint annotation `nmto.recipe.shell_control_policy` is `weighted-svd-gain15` for active shells, `none` otherwise. Existing recipe fields and fit signatures remain. Direct diagnostics construction now needs these fields. The native hard-sphere index is computed from the exponential mesh and hard radius. Sampling and quadrature still use the original mesh and panels, not the selected spline breakpoints.

## Results

- **Eight C:** controls (1,1,1,1,3,3,3,3), rank 17/17, σ_min 0.2054291962, σ_max 13.6424865807. N_occ = 32, N_rep = 32.1875371450 e/cell before normalization (previously 17.0727121383). The 16 occupied bands span [-0.3591080057, 0.2165154369] Ha. Peak pre-projection ‖ΔH − ΔH†‖F = 0.0267696453 Ha (previously 33.0085367052). The grid still samples equivalent sites differently. This is not evidence of material convergence.
- **Two C, OMT:** controls (2,5), rank 8/8 instead of 11/11. C-1 lost three controls despite full algebraic rank, because of the gain bound. Max band change 0.0002715418278 Ha. N_rep 7.4828172925 → 7.4780196399. First-step total −40.86594368477884 → -40.86525099909105 Ha/atom, a change of +0.69268569 mHa/atom. All primitive 8 × 8 overlap matrices on both routes are full rank.
- **Analytic Q1 unit test:** retained all 15 free controls; peak error 3.87908399803e-9 Ha (previously 3.87908393471e-9 Ha). All endpoint bounds held. The sparse manufactured test recovered the exact tails between observations to 1e-12 Ha. No S1v2 gate execution.

The common input for #6 is [tests/nmto_cubic.py](/Users/zerozaki07/tmp/pymuffintin-fp-nmto/tests/nmto_cubic.py), `from nmto_cubic import cubic_diamond_input` when running from tests. It transcribes the other worktree's `bdmk_fixture._problem()` without changing that file.

29 serial tests passed in 80.59 s, 7 on each of two MPI ranks in 6.16 s. [evidence.py](evidence.py) observed the same serial test invocations to collect the tables. Tests ran on the edited tree before commit (base SHA in log), with the existing 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e venv. No fixture regeneration, new quadrature, change to the global tensor solver or push.

## Possible follow-up, not implemented

The [Galerkin design estimate](galerkin.md) replaces fit rows by shell integrals with no volume partition, including the cost of resolving quintic products and evaluating the field. The present fix requires no new field evaluations.
