# P6 hold · shell trial space and the endpoint layers

**Design diagnostic only. No F1 execution, SCF iteration, field build, radial solve or band solve.** The endpoint study reconstructs previously fitted functions. The only new field fits are the six requested finite-dimensional projections per captured field. No repository changes.

**Recommendation: fix two free modes per active shell, independent of the native mesh.** This gives a single septic (degree seven) with a quintic Hermite lift and two free moments: mean and tilt. This is the smallest member allowing independent inward/outward redistribution. It is a model choice with a real RMS cost, not a threshold picked to meet a gate. Do not land the native-knot fit or run the current F1 unchanged.

## 1. Findings

- **Outer layer.** At C-1 in conventional diamond, the largest slope in the last three panels is **13.487** versus **2.838** in the rest of the shell. The largest curvature is **1,198.18** versus **364.97** Ha/bohr². Both outer maxima lie *in the final panel* (1.73265 and 1.74270 bohr); the large curvature just before the last three panels at 1.6755 is part of the preceding oscillation. The final 6.92% of shell width carries **29.84%** of the net rise to zero. The primitive C-1 final panel is 18.25% of shell width and carries **50.60%** of the rise. Its peak outer slope/curvature are **12.284 / 419.18**, versus **4.500 / 175.59** in the first half. The splines do reach the zero jet exactly, but this is not a uniform smoothness bound.
- **Inner end.** There is a smaller inner transition, not evidence that the pins follow the unconstrained target. Conventional C-1 starts at slope **1.488**, curvature **−3.526**, but reaches curvature magnitude **107.68** only 0.00684 bohr into the shell and slope **2.619** at 1.41648 bohr. In the primitive cell the pinned slope is **2.236**, yet the net rise across the first 0.05305 bohr is only 0.00751 Ha (mean slope **0.141**); the inner curvature magnitude reaches **175.59** at 1.45803 bohr. With only six native panels the two ends can interact. Neither the unconstrained trace nor a refinement rate can be inferred from these two different input fields.
- **Main is not uniformly smoother.** The old 1/3-control conventional sites have peak curvatures 50.85–73.52, but primitive C-2 kept five controls and already had inner/outer peak curvatures **484.62 / 594.84**. Data-driven thinning was not a regularity principle.
- **RMS is not independent of dimension.** Relative to the P6 native fit, K=0 increases continuous RMS by 27.28% / 23.39% (primitive / conventional), K=1 by 9.49% / 14.62%, and K=2 by 6.10% / 8.16%. K=2 removes 30.51% / 23.15% of the **squared** residual of the Hermite-only fit. There is a substantial common residual, but these measurements alone do not isolate how much is angular contrast. At larger K the RMS changes more slowly while the end layer returns. For example, in the primitive cell K=4 is 1.20 mHa above P6 RMS with curvature 374; K=6 is 3.68 mHa **below** it with curvature 785. The global spaces are nested in K, not generally nested with the native piecewise quintics.
- **Not a proof about density or the octree.** This is a physical-space potential diagnostic. A steep C² transition can leave a rapidly varying density curvature even without a literal jump. No fixed-density or kinetic cancellation was assumed; a density estimate would require the radial solutions, orbital composition and their derivatives. I would not assert harmlessness on these data.

## 2. Continuous fit cost versus regularity

All slopes and curvatures below are absolute suprema, in Ha/bohr and Ha/bohr². RMS is the square root of the cell integral of squared error divided by cell volume. V₀ is solved jointly each time. Summary peaks take the maximum over sites. “Terminal share” is $|v(r_{N-1})|/|v(a)|$ for C-1, not a total-variation measure. The [per-site appendix](#6-all-site-polynomial-maxima-and-native-node-values) contains both maxima and every native-node value.

### Primitive · 2 C

| Space | RMS (Ha) | Δ RMS vs P6 (mHa) | Δ RMS (%) | V₀ (Ha) | max abs slope | max abs curvature | C-1 v at penultimate node | Terminal share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K=0 | 0.257421618 | 55.1696 | 27.28 | 0.366060026 | 4.1370 | 32.686 | -0.029724 | 3.20 |
| K=1 | 0.221440013 | 19.1880 | 9.49 | 0.401019507 | 6.6924 | 90.380 | -0.116522 | 12.08 |
| K=2 | 0.214582857 | 12.3309 | 6.10 | 0.414753295 | 7.6946 | 145.393 | -0.209629 | 21.44 |
| K=3 | 0.206040301 | 3.7883 | 1.87 | 0.423263376 | 9.3789 | 260.672 | -0.362005 | 36.70 |
| K=4 | 0.203456196 | 1.2042 | 0.60 | 0.428440611 | 10.8121 | 374.109 | -0.458641 | 46.25 |
| K=6 | 0.198567566 | -3.6844 | -1.82 | 0.434740287 | 14.7135 | 785.298 | -0.551192 | 55.23 |
| P6 native | 0.202251976 | 0.0000 | 0.00 | 0.429029748 | 12.2844 | 419.181 | -0.502092 | 50.60 |

### Conventional · 8 C

| Space | RMS (Ha) | Δ RMS vs P6 (mHa) | Δ RMS (%) | V₀ (Ha) | max abs slope | max abs curvature | C-1 v at penultimate node | Terminal share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K=0 | 0.124506003 | 23.6008 | 23.39 | 0.154310995 | 3.0030 | 24.116 | -0.001438 | 0.22 |
| K=1 | 0.115653950 | 14.7488 | 14.62 | 0.166590815 | 3.5572 | 42.704 | -0.003887 | 0.57 |
| K=2 | 0.109143538 | 8.2383 | 8.16 | 0.176199492 | 4.1201 | 81.254 | -0.011009 | 1.60 |
| K=3 | 0.106821018 | 5.9158 | 5.86 | 0.179379032 | 4.6838 | 123.526 | -0.020370 | 2.95 |
| K=4 | 0.104689287 | 3.7841 | 3.75 | 0.182758509 | 5.5749 | 197.534 | -0.037827 | 5.45 |
| K=6 | 0.102667099 | 1.7619 | 1.75 | 0.185836393 | 7.4490 | 405.308 | -0.085611 | 12.28 |
| P6 native | 0.100905198 | 0.0000 | 0.00 | 0.188528321 | 13.4867 | 1198.180 | -0.208801 | 29.84 |

K=2 shifts V₀ by −14.28 / −12.33 mHa from P6. It reduces peak curvature from **419.18 to 145.39** and **1,198.18 to 81.25**; peak slope moves to about 76% and 77% of the shell width from the inner edge, rather than 87% and 95%. The last native step carries **21.44% / 1.60%** of the net rise. There is still a reversal in primitive C-1 (−0.7430 to −0.7713 Ha over two neighbouring nodes). The recommendation is not a monotonicity constraint. K=1 is smoother but its single symmetric bubble cannot adjust where it puts its correction; K=0 fits only the shared constant. K≥3 admits more oscillation and a narrower terminal layer. There is no evidence here that minimizing RMS alone picks a useful physical roll-off.

## 3. Captured spline extrema by endpoint region

Each cell is **magnitude @ radius** (bohr). “Rest” excludes the stated end window except at the shared boundary. Windows use the same **native** knots in both versions, not the coarsened main breakpoints. Extrema include endpoints, internal knots and real zeros of the next derivative on each polynomial segment; they are not finite differences of the sample table.

### Primitive · 2 C

First three: [1.40000, 1.56524758]; last three: [1.56524758, 1.75000] bohr. There are only six panels, so the first and last windows are each other’s complements.

**Maximum absolute slope · Ha/bohr**

| Version / site | First 3 | Rest after first 3 | Last 3 | Rest before last 3 |
| --- | ---: | ---: | ---: | ---: |
| main · C-1 | 2.8297 @ 1.443433 | 9.9766 @ 1.663087 | 9.9766 @ 1.663087 | 2.8297 @ 1.443433 |
| main · C-2 | 7.3168 @ 1.481468 | 14.0556 @ 1.708408 | 14.0556 @ 1.708408 | 7.3168 @ 1.481468 |
| P6 · C-1 | 4.4996 @ 1.485392 | 12.2843 @ 1.704816 | 12.2843 @ 1.704816 | 4.4996 @ 1.485392 |
| P6 · C-2 | 4.4998 @ 1.485393 | 12.2844 @ 1.704816 | 12.2844 @ 1.704816 | 4.4998 @ 1.485393 |

**Maximum absolute curvature · Ha/bohr²**

| Version / site | First 3 | Rest after first 3 | Last 3 | Rest before last 3 |
| --- | ---: | ---: | ---: | ---: |
| main · C-1 | 89.795 @ 1.501495 | 176.838 @ 1.713339 | 176.838 @ 1.713339 | 89.795 @ 1.501495 |
| main · C-2 | 484.620 @ 1.564206 | 594.843 @ 1.681696 | 594.843 @ 1.681696 | 484.620 @ 1.564206 |
| P6 · C-1 | 175.594 @ 1.457992 | 419.178 @ 1.730990 | 419.178 @ 1.730990 | 175.594 @ 1.457992 |
| P6 · C-2 | 175.617 @ 1.457993 | 419.181 @ 1.730990 | 419.181 @ 1.730990 | 175.617 @ 1.457993 |

### Conventional · 8 C

First three: [1.40000, 1.45981783]; last three: [1.67829160, 1.75000] bohr. The middle ten panels belong to both complements.

**Maximum absolute slope · Ha/bohr**

| Version / site | First 3 | Rest after first 3 | Last 3 | Rest before last 3 |
| --- | ---: | ---: | ---: | ---: |
| main · C-1 | 1.4879 @ 1.400000 | 4.1932 @ 1.622493 | 2.7625 @ 1.678292 | 4.1932 @ 1.622493 |
| main · C-2 | 1.4879 @ 1.400000 | 4.3143 @ 1.623796 | 2.8742 @ 1.678292 | 4.3143 @ 1.623796 |
| main · C-3 | 1.4879 @ 1.400000 | 4.3134 @ 1.623787 | 2.8734 @ 1.678292 | 4.3134 @ 1.623787 |
| main · C-4 | 1.4879 @ 1.400000 | 4.3145 @ 1.623798 | 2.8744 @ 1.678292 | 4.3145 @ 1.623798 |
| main · C-5 | 1.4880 @ 1.400000 | 3.7513 @ 1.669984 | 3.6818 @ 1.678292 | 3.7513 @ 1.669984 |
| main · C-6 | 1.4880 @ 1.400000 | 3.7619 @ 1.669514 | 3.6851 @ 1.678292 | 3.7619 @ 1.669514 |
| main · C-7 | 1.4880 @ 1.400000 | 3.7586 @ 1.669679 | 3.6844 @ 1.678292 | 3.7586 @ 1.669679 |
| main · C-8 | 1.4880 @ 1.400000 | 3.7792 @ 1.668918 | 3.6927 @ 1.678292 | 3.7792 @ 1.668918 |
| P6 · C-1 | 2.6192 @ 1.416503 | 13.4867 @ 1.732648 | 13.4867 @ 1.732648 | 2.8384 @ 1.678292 |
| P6 · C-2 | 2.6182 @ 1.416507 | 13.4856 @ 1.732648 | 13.4856 @ 1.732648 | 2.8383 @ 1.678292 |
| P6 · C-3 | 2.6182 @ 1.416507 | 13.4856 @ 1.732648 | 13.4856 @ 1.732648 | 2.8383 @ 1.678292 |
| P6 · C-4 | 2.6182 @ 1.416507 | 13.4856 @ 1.732648 | 13.4856 @ 1.732648 | 2.8383 @ 1.678292 |
| P6 · C-5 | 2.6166 @ 1.416512 | 13.4861 @ 1.732648 | 13.4861 @ 1.732648 | 2.8384 @ 1.678292 |
| P6 · C-6 | 2.6166 @ 1.416512 | 13.4861 @ 1.732648 | 13.4861 @ 1.732648 | 2.8384 @ 1.678292 |
| P6 · C-7 | 2.6166 @ 1.416512 | 13.4861 @ 1.732648 | 13.4861 @ 1.732648 | 2.8384 @ 1.678292 |
| P6 · C-8 | 2.6166 @ 1.416512 | 13.4861 @ 1.732648 | 13.4861 @ 1.732648 | 2.8384 @ 1.678292 |

**Maximum absolute curvature · Ha/bohr²**

| Version / site | First 3 | Rest after first 3 | Last 3 | Rest before last 3 |
| --- | ---: | ---: | ---: | ---: |
| main · C-1 | 17.852 @ 1.432718 | 50.850 @ 1.696821 | 50.850 @ 1.696821 | 46.371 @ 1.678292 |
| main · C-2 | 19.930 @ 1.433566 | 52.824 @ 1.697264 | 52.824 @ 1.697264 | 47.870 @ 1.678292 |
| main · C-3 | 19.916 @ 1.433561 | 52.810 @ 1.697261 | 52.810 @ 1.697261 | 47.860 @ 1.678292 |
| main · C-4 | 19.934 @ 1.433568 | 52.827 @ 1.697264 | 52.827 @ 1.697264 | 47.873 @ 1.678292 |
| main · C-5 | 16.065 @ 1.419726 | 73.523 @ 1.717864 | 73.523 @ 1.717864 | 34.932 @ 1.635577 |
| main · C-6 | 14.822 @ 1.419585 | 73.328 @ 1.717706 | 73.328 @ 1.717706 | 34.551 @ 1.634747 |
| main · C-7 | 15.253 @ 1.419638 | 73.405 @ 1.717761 | 73.405 @ 1.717761 | 34.689 @ 1.635039 |
| main · C-8 | 13.228 @ 1.419363 | 73.160 @ 1.717504 | 73.160 @ 1.717504 | 34.195 @ 1.633608 |
| P6 · C-1 | 107.684 @ 1.406758 | 1198.180 @ 1.742696 | 1198.180 @ 1.742696 | 364.971 @ 1.675504 |
| P6 · C-2 | 107.562 @ 1.406760 | 1198.079 @ 1.742696 | 1198.079 @ 1.742696 | 364.937 @ 1.675504 |
| P6 · C-3 | 107.562 @ 1.406760 | 1198.079 @ 1.742696 | 1198.079 @ 1.742696 | 364.937 @ 1.675504 |
| P6 · C-4 | 107.562 @ 1.406760 | 1198.079 @ 1.742696 | 1198.079 @ 1.742696 | 364.937 @ 1.675504 |
| P6 · C-5 | 107.377 @ 1.406761 | 1198.124 @ 1.742696 | 1198.124 @ 1.742696 | 364.952 @ 1.675504 |
| P6 · C-6 | 107.377 @ 1.406761 | 1198.124 @ 1.742696 | 1198.124 @ 1.742696 | 364.952 @ 1.675504 |
| P6 · C-7 | 107.377 @ 1.406761 | 1198.124 @ 1.742696 | 1198.124 @ 1.742696 | 364.952 @ 1.675504 |
| P6 · C-8 | 107.377 @ 1.406761 | 1198.124 @ 1.742696 | 1198.124 @ 1.742696 | 364.952 @ 1.675504 |

## 4. What I would implement

An unpenalized volume norm does not control boundary traces. A mismatch of amplitude $A$ corrected in a layer of width $\delta$ costs order $A^2\delta$ in squared volume error at fixed radius, but can produce slopes of order $A/\delta$ and curvatures of order $A/\delta^2$. Thus the constrained spaces can have a perfectly good **L²** limit without a smooth limit satisfying their endpoint jets. A large slope at one resolution does not prove a particular divergent rate; the mechanism is enough to reject the native mesh as a physical regularizer.

For each active shell write $w=s-a$, $x=(r-a)/w$. Keep the identical physical pins, and use

```math
\begin{aligned}
H_0&=(1-x)^3(1+3x+6x^2),\\
H_1&=x(1-x)^3(1+3x),\qquad H_2=\tfrac12 x^2(1-x)^3,\\
v(r)&=(S(a)-V_0)H_0+wS'(a)H_1+w^2S''(a)H_2\\
&\quad+x^3(1-x)^3[c_0+c_1(2x-1)] .
\end{aligned}
```

The fixed dimension is specified by two endpoint-compatible radial moments, not a minimum of this table. The positive bubble controls an average; the tilted bubble changes the first moment independently. Neither basis function introduces a length tied to the radial spacing. At fixed physical radii, target and pins the continuous minimizer is invariant under **resampling** the radial mesh. With convergent represented fields, jets and snapped radii and a nonsingular limiting Gram, the coefficients and derivatives converge by finite-dimensional continuity. A shrinking physical shell or divergent input jet is a different problem. Keep the existing zero-width convention; do not invent a constant-width transition in bohr.

### Changes to the implementation and derivation

- `omt.py`: one open degree-7 Bernstein panel per active site, eight local functions, first three and last three pinned. Degree-elevate the Hermite lift above and use the two bubble columns as the free map. Feed the **same** map to all Gram, indicator, RHS and residual contractions. In particular the background variation in this parametrization is $I-\sum[H_0]$; **do not** degree-elevate the spline while retaining the old three-entry background vector without also changing the free coordinates. A Bernstein representation using the first three degree-7 controls and free middle controls is equivalent if its own endpoint formulas and background derivative are used consistently. Keep the original native panels separately for radial sampling and matrix integrals. The fit does not choose them. No gain threshold, angle-based thinning or per-site K.
- `omt_projection.py`: use the same one-panel basis for field moments, keeping all native MT **field** breakpoints, image cuts and the exact Fourier spherical mean. Keep the full cell term and the MT norm. Replace quintic-dependent orders as below. `potential.py` should still evaluate the result on the native extended mesh. `scf.py` should distinguish the new fixed septic trial space in the recipe rather than recording `c2-quintic` / `full-mesh-galerkin-v1`. Adjust tests pinning the old free counts, basis moment sizes, and refinement in **fit knots**; refine only sampling at fixed physical space when testing mesh independence. No claim that the present radial/band tests have passed for this proposed change.
- Doc 01: retain the continuous objective, distinction from unrestricted OMTA and rotated-lens derivation. Replace the native-knot trial-space argument, pin elimination, first variation and order table with the formulas above. Explain why an L² fit with endpoint pins alone is not a smoothness guarantee. At fixed K the condition is vanishing residual against two weighted shell moments plus the constrained background variation. State what still changes on field/mesh refinement.

### Consequences for G-FPNMTO-F1, before registration or execution

- **Q1:** replace the piecewise 17-knot Legendre reference by one independent degree-7 Legendre polynomial, an independent scalar $V_0$, the same six endpoint equations and exterior volume, solved by constrained QR/WLS. The currently proposed $g-C=-0.4(1-x)^3(1+2x+x^3)$ is degree six and exactly representable already for K=1. It would test reproduction but no longer discriminate a genuine best approximation. I propose adding $8x^3(1-x)^3(2x-1)^2$ Ha to $g$ before registration. This is degree eight, changes neither jet and leaves the cubic harmonic term unchanged. GL16 is still exact for the polynomial reference. Retain the $10^{-10}$ Ha whole-tail bound. The 17 nodes may remain evaluation points, not trial knots.
- **Q2:** keep the same diamond-symmetric Fourier data, complete projected MT multiplets, two independent cell solves and bounds. The 16 native shell panels are sampling only; both cells fit two coefficients per active site. For all comparisons find stationary points from degree-six derivative polynomials, not quartics.
- **Q3:** same two captured-input definitions, same $10^{-7}$ Ha maximum per fixture, double every production rule jointly. Degree seven needs GL9 for concentric mass (degree 16), GL9 outer × GL5 inner for bipolar products (degrees ≤17 and ≤8), GL11 for the full-shell radial term with the degree-12 wave approximation, raw cap radial GL $K_{\rm wave}+6$ with polar and even azimuth counts unchanged, MT inner GL $\ell_{\max}+5$. Keep MT outer GL $\max(12,\ell_{\max}+8)$, MT norm GL7, analytic interstitial moments, support splits and exact $j_0$. In particular raw lens counts become (29,12,24) primitive and (25,10,20) conventional; MT counts (12,7) on both. $K_{\rm wave}$ is the cap approximation order, not the free dimension. These are proposed revisions only. No gate or raised-order comparison was run.

## 5. Methods and provenance

- P6 `2131563`: the original [primitive](records/p6-primitive.npz) and [conventional](records/p6-cubic.npz) captures store the fitted knots, coefficients, hard jets and raw/MT field arrays. P6 RMS and $V_0$ come directly from the original JSON records. Main `a11aac7`: [P5fix profiles](../P5fix/review-tests.log) retain the selected breakpoints and full-precision native-node values. The values at those breakpoints plus the shared interior slope/curvature and zero outer slope/curvature uniquely specify the clamped quintic. I interpolated these saved values, **not** the original field samples. Maximum reconstruction discrepancy at all archived node values was $3.33\times10^{-16}$ Ha in each cell. No old least-squares problem was rerun.
- For the polynomial diagnostic only, use one common degree-11 Bernstein panel, large enough for every requested K. Elevate the Hermite lift exactly and use shifted Jacobi polynomials $P_k^{(6,6)}(2x-1)$ for $p_k$; this changes coordinates only. Their natural weight matches the squared bubble, not a new objective weight. Project each saved field **once** into this common moment basis, then restrict the background plus bubble columns to K=0,1,2,3,4,6. Solve the diagonally scaled Gram problem jointly for all sites and the background. This is one continuous objective with no radial or angular smoothing penalty.
- For degree 11 the concentric and bipolar rules are GL13 and GL13 × GL7. The Fourier mean uses GL13 in radius with the P6 subpanel bandwidth; the raw cap uses $K_{\rm wave}+8$ in radius; the MT lens inner order is $\ell_{\max}+7$. These offsets preserve the same integration degree for a higher-order test polynomial. This is neither Q3 nor a doubled-order check. Extrema of the global polynomials use analytic roots in the centred coordinate $2x-1$.
- [Diagnostic](trial_space.py) · [scratch projection, degree-dependent changes only](trial_projection.py) · [unrounded output](trial-space.jsonl). Command from the `fp-nmto-p6` worktree, unchanged `03e4fc1` venv:

```sh
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P6
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
set -x
/opt/homebrew/bin/python3 -S "$packet/trial_space.py" > "$packet/trial-space.jsonl"
```

## 6. All-site polynomial maxima and native-node values

Radii in bohr. Derivative magnitudes in Ha/bohr and Ha/bohr². Tails in Ha are relative to the single $V_0$ for that row's space. “P6” denotes the original native-mesh spline and not a member of the global polynomial family.

### Primitive · 2 C

| Space / site | max abs slope | r at max | max abs curvature | r at max |
| --- | ---: | ---: | ---: | ---: |
| K=0 · C-1 | 4.137000 | 1.55305840 | 32.685694 | 1.66931306 |
| K=0 · C-2 | 4.136914 | 1.55305656 | 32.684740 | 1.66931252 |
| K=1 · C-1 | 6.692362 | 1.63424655 | 90.378516 | 1.70457458 |
| K=1 · C-2 | 6.692433 | 1.63424767 | 90.380308 | 1.70457494 |
| K=2 · C-1 | 7.694610 | 1.66657872 | 145.392655 | 1.71848358 |
| K=2 · C-2 | 7.694624 | 1.66657794 | 145.391577 | 1.71848329 |
| K=3 · C-1 | 9.378812 | 1.69307119 | 260.667812 | 1.72886878 |
| K=3 · C-2 | 9.378907 | 1.69307152 | 260.671954 | 1.72886890 |
| K=4 · C-1 | 10.812035 | 1.70410650 | 374.108895 | 1.73322617 |
| K=4 · C-2 | 10.812058 | 1.70410623 | 374.107480 | 1.73322607 |
| K=6 · C-1 | 14.713434 | 1.72011239 | 785.297705 | 1.73928046 |
| K=6 · C-2 | 14.713478 | 1.72011226 | 785.296581 | 1.73928042 |
| P6 · C-1 | 12.284346 | 1.70481578 | 419.177810 | 1.73099025 |
| P6 · C-2 | 12.284436 | 1.70481584 | 419.181389 | 1.73099027 |

#### Primitive · 2 C · C-1

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.92925271 | -0.96421219 | -0.97794597 | -0.98645606 | -0.99163329 | -0.99793297 | -0.99222243 |
| 1.453047142 | -0.80182132 | -0.89035891 | -0.83757683 | -0.97564805 | -0.87754077 | -0.95054822 | -0.98471685 |
| 1.508104283 | -0.62050302 | -0.89882820 | -0.74303015 | -0.86485742 | -0.88687398 | -0.83164465 | -0.79944870 |
| 1.565247584 | -0.38968458 | -0.80600039 | -0.77132821 | -0.62968451 | -0.67150619 | -0.71747121 | -0.74236249 |
| 1.624556092 | -0.16777311 | -0.48831104 | -0.64090762 | -0.65077188 | -0.58499318 | -0.54195865 | -0.52424607 |
| 1.686111847 | -0.02972351 | -0.11652156 | -0.20962940 | -0.36200523 | -0.45864141 | -0.55119227 | -0.50209213 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Primitive · 2 C · C-2

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.92924106 | -0.96420054 | -0.97793433 | -0.98644441 | -0.99162164 | -0.99792132 | -0.99221078 |
| 1.453047142 | -0.80180616 | -0.89034611 | -0.83756735 | -0.97564439 | -0.87754204 | -0.95055797 | -0.98472359 |
| 1.508104283 | -0.62048791 | -0.89882392 | -0.74303432 | -0.86486739 | -0.88688303 | -0.83164805 | -0.79945328 |
| 1.565247584 | -0.38967349 | -0.80600653 | -0.77133675 | -0.62968785 | -0.67150772 | -0.71747766 | -0.74236820 |
| 1.624556092 | -0.16776784 | -0.48831929 | -0.64090875 | -0.65077411 | -0.58499882 | -0.54196077 | -0.52424856 |
| 1.686111847 | -0.02972251 | -0.11652426 | -0.20962760 | -0.36201018 | -0.45864181 | -0.55119591 | -0.50209584 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

### Conventional · 8 C

| Space / site | max abs slope | r at max | max abs curvature | r at max |
| --- | ---: | ---: | ---: | ---: |
| K=0 · C-1 | 3.003044 | 1.55651781 | 24.116404 | 1.67042361 |
| K=0 · C-2 | 3.003044 | 1.55651781 | 24.116404 | 1.67042361 |
| K=0 · C-3 | 3.003044 | 1.55651781 | 24.116404 | 1.67042361 |
| K=0 · C-4 | 3.003044 | 1.55651781 | 24.116404 | 1.67042361 |
| K=0 · C-5 | 3.002977 | 1.55651816 | 24.115935 | 1.67042401 |
| K=0 · C-6 | 3.002977 | 1.55651816 | 24.115935 | 1.67042401 |
| K=0 · C-7 | 3.002977 | 1.55651816 | 24.115935 | 1.67042401 |
| K=0 · C-8 | 3.002977 | 1.55651816 | 24.115935 | 1.67042401 |
| K=1 · C-1 | 3.557179 | 1.61866443 | 42.702993 | 1.69972893 |
| K=1 · C-2 | 3.557138 | 1.61866339 | 42.702191 | 1.69972861 |
| K=1 · C-3 | 3.557138 | 1.61866339 | 42.702191 | 1.69972861 |
| K=1 · C-4 | 3.557138 | 1.61866339 | 42.702191 | 1.69972861 |
| K=1 · C-5 | 3.557214 | 1.61866725 | 42.704272 | 1.69972979 |
| K=1 · C-6 | 3.557214 | 1.61866725 | 42.704272 | 1.69972979 |
| K=1 · C-7 | 3.557214 | 1.61866725 | 42.704272 | 1.69972979 |
| K=1 · C-8 | 3.557214 | 1.61866725 | 42.704272 | 1.69972979 |
| K=2 · C-1 | 4.120064 | 1.66992627 | 81.253698 | 1.71988732 |
| K=2 · C-2 | 4.119889 | 1.66992492 | 81.249014 | 1.71988696 |
| K=2 · C-3 | 4.119889 | 1.66992492 | 81.249014 | 1.71988696 |
| K=2 · C-4 | 4.119889 | 1.66992492 | 81.249014 | 1.71988696 |
| K=2 · C-5 | 4.119956 | 1.66992385 | 81.249264 | 1.71988658 |
| K=2 · C-6 | 4.119956 | 1.66992385 | 81.249264 | 1.71988658 |
| K=2 · C-7 | 4.119956 | 1.66992385 | 81.249264 | 1.71988658 |
| K=2 · C-8 | 4.119956 | 1.66992385 | 81.249264 | 1.71988658 |
| K=3 · C-1 | 4.683837 | 1.68988304 | 123.525540 | 1.72781668 |
| K=3 · C-2 | 4.683613 | 1.68988291 | 123.519487 | 1.72781669 |
| K=3 · C-3 | 4.683613 | 1.68988291 | 123.519487 | 1.72781669 |
| K=3 · C-4 | 4.683613 | 1.68988291 | 123.519487 | 1.72781669 |
| K=3 · C-5 | 4.683780 | 1.68988389 | 123.525875 | 1.72781704 |
| K=3 · C-6 | 4.683780 | 1.68988389 | 123.525875 | 1.72781704 |
| K=3 · C-7 | 4.683780 | 1.68988389 | 123.525875 | 1.72781704 |
| K=3 · C-8 | 4.683780 | 1.68988389 | 123.525875 | 1.72781704 |
| K=4 · C-1 | 5.574943 | 1.70512046 | 197.533640 | 1.73366157 |
| K=4 · C-2 | 5.574583 | 1.70511993 | 197.518748 | 1.73366142 |
| K=4 · C-3 | 5.574583 | 1.70511993 | 197.518748 | 1.73366142 |
| K=4 · C-4 | 5.574583 | 1.70511993 | 197.518748 | 1.73366142 |
| K=4 · C-5 | 5.574708 | 1.70511948 | 197.521160 | 1.73366126 |
| K=4 · C-6 | 5.574708 | 1.70511948 | 197.521160 | 1.73366126 |
| K=4 · C-7 | 5.574708 | 1.70511948 | 197.521160 | 1.73366126 |
| K=4 · C-8 | 5.574708 | 1.70511948 | 197.521160 | 1.73366126 |
| K=6 · C-1 | 7.449010 | 1.72065479 | 405.308295 | 1.73950340 |
| K=6 · C-2 | 7.448443 | 1.72065451 | 405.273802 | 1.73950332 |
| K=6 · C-3 | 7.448443 | 1.72065451 | 405.273802 | 1.73950332 |
| K=6 · C-4 | 7.448443 | 1.72065451 | 405.273802 | 1.73950332 |
| K=6 · C-5 | 7.448642 | 1.72065428 | 405.281467 | 1.73950324 |
| K=6 · C-6 | 7.448642 | 1.72065428 | 405.281467 | 1.73950324 |
| K=6 · C-7 | 7.448642 | 1.72065428 | 405.281467 | 1.73950324 |
| K=6 · C-8 | 7.448642 | 1.72065428 | 405.281467 | 1.73950324 |
| P6 · C-1 | 13.486733 | 1.73264771 | 1198.180138 | 1.74269638 |
| P6 · C-2 | 13.485619 | 1.73264768 | 1198.079148 | 1.74269637 |
| P6 · C-3 | 13.485619 | 1.73264768 | 1198.079148 | 1.74269637 |
| P6 · C-4 | 13.485619 | 1.73264768 | 1198.079148 | 1.74269637 |
| P6 · C-5 | 13.486118 | 1.73264769 | 1198.123890 | 1.74269637 |
| P6 · C-6 | 13.486118 | 1.73264769 | 1198.123890 | 1.74269637 |
| P6 · C-7 | 13.486118 | 1.73264769 | 1198.123890 | 1.74269637 |
| P6 · C-8 | 13.486118 | 1.73264769 | 1198.123890 | 1.74269637 |

#### Conventional · 8 C · C-1

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66543587 | -0.67771569 | -0.68732437 | -0.69050391 | -0.69388339 | -0.69696127 | -0.69965320 |
| 1.419661849 | -0.63618406 | -0.64978668 | -0.65525528 | -0.66425697 | -0.65597983 | -0.65090238 | -0.65683744 |
| 1.439599832 | -0.60423776 | -0.62546979 | -0.61057087 | -0.64290922 | -0.59825001 | -0.59352383 | -0.61575550 |
| 1.459817828 | -0.56701218 | -0.60445601 | -0.55518893 | -0.61507662 | -0.54714028 | -0.56900560 | -0.57590796 |
| 1.480319769 | -0.52305132 | -0.58411567 | -0.49928614 | -0.57061607 | -0.51978735 | -0.55289244 | -0.53734036 |
| 1.501109643 | -0.47198760 | -0.56054262 | -0.45377375 | -0.50989992 | -0.50702773 | -0.51109749 | -0.50097232 |
| 1.522191493 | -0.41447153 | -0.52958342 | -0.42514227 | -0.44396647 | -0.48650390 | -0.45225088 | -0.46315430 |
| 1.543569421 | -0.35206657 | -0.48780434 | -0.41282403 | -0.38864701 | -0.44346860 | -0.40944544 | -0.42824972 |
| 1.565247584 | -0.28710343 | -0.43333752 | -0.40907697 | -0.35615685 | -0.38345882 | -0.39350326 | -0.38974087 |
| 1.587230199 | -0.22248790 | -0.36653474 | -0.40119512 | -0.34773621 | -0.32926118 | -0.37791426 | -0.36188059 |
| 1.609521542 | -0.16145504 | -0.29034199 | -0.37558949 | -0.35059350 | -0.30366812 | -0.33394126 | -0.32300982 |
| 1.632125949 | -0.10726234 | -0.21029043 | -0.32294352 | -0.34145507 | -0.30796950 | -0.27628275 | -0.30534703 |
| 1.655047816 | -0.06281307 | -0.13397957 | -0.24321555 | -0.29723213 | -0.31164882 | -0.25488450 | -0.26128135 |
| 1.678291601 | -0.03020068 | -0.06990503 | -0.14871691 | -0.21038561 | -0.26797396 | -0.27517481 | -0.25929966 |
| 1.701861827 | -0.01016347 | -0.02545723 | -0.06281890 | -0.10214480 | -0.15825940 | -0.24090827 | -0.20514707 |
| 1.725763077 | -0.00143826 | -0.00388701 | -0.01100916 | -0.02037036 | -0.03782749 | -0.08561061 | -0.20880126 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-2

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66543587 | -0.67771569 | -0.68732437 | -0.69050391 | -0.69388339 | -0.69696127 | -0.69965320 |
| 1.419661849 | -0.63618406 | -0.64978663 | -0.65525560 | -0.66425713 | -0.65598133 | -0.65090636 | -0.65685161 |
| 1.439599832 | -0.60423776 | -0.62546944 | -0.61057273 | -0.64291024 | -0.59825657 | -0.59353590 | -0.61576641 |
| 1.459817828 | -0.56701218 | -0.60445502 | -0.55519325 | -0.61507930 | -0.54715117 | -0.56901828 | -0.57591835 |
| 1.480319769 | -0.52305132 | -0.58411376 | -0.49929274 | -0.57062068 | -0.51979816 | -0.55289962 | -0.53734721 |
| 1.501109643 | -0.47198760 | -0.56053962 | -0.45378125 | -0.50990583 | -0.50703426 | -0.51110042 | -0.50097777 |
| 1.522191493 | -0.41447153 | -0.52957937 | -0.42514851 | -0.44397215 | -0.48650491 | -0.45225314 | -0.46315683 |
| 1.543569421 | -0.35206657 | -0.48779945 | -0.41282677 | -0.38865038 | -0.44346589 | -0.40944710 | -0.42824952 |
| 1.565247584 | -0.28710343 | -0.43333217 | -0.40907465 | -0.35615597 | -0.38345508 | -0.39350128 | -0.38973799 |
| 1.587230199 | -0.22248790 | -0.36652942 | -0.40118746 | -0.34773001 | -0.32925744 | -0.37790723 | -0.36187485 |
| 1.609521542 | -0.16145504 | -0.29033720 | -0.37557769 | -0.35058237 | -0.30366279 | -0.33393185 | -0.32300233 |
| 1.632125949 | -0.10726234 | -0.21028658 | -0.32293005 | -0.34144105 | -0.30795974 | -0.27627402 | -0.30533642 |
| 1.655047816 | -0.06281307 | -0.13397690 | -0.24320341 | -0.29721845 | -0.31163381 | -0.25487462 | -0.26127029 |
| 1.678291601 | -0.03020068 | -0.06990354 | -0.14870852 | -0.21037547 | -0.26795740 | -0.27515923 | -0.25928479 |
| 1.701861827 | -0.01016347 | -0.02545666 | -0.06281503 | -0.10213983 | -0.15824804 | -0.24089055 | -0.20513345 |
| 1.725763077 | -0.00143826 | -0.00388692 | -0.01100844 | -0.02036937 | -0.03782450 | -0.08560334 | -0.20878400 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-3

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66543587 | -0.67771569 | -0.68732437 | -0.69050391 | -0.69388339 | -0.69696127 | -0.69965320 |
| 1.419661849 | -0.63618406 | -0.64978663 | -0.65525560 | -0.66425713 | -0.65598133 | -0.65090636 | -0.65685161 |
| 1.439599832 | -0.60423776 | -0.62546944 | -0.61057273 | -0.64291024 | -0.59825657 | -0.59353590 | -0.61576641 |
| 1.459817828 | -0.56701218 | -0.60445502 | -0.55519325 | -0.61507930 | -0.54715117 | -0.56901828 | -0.57591835 |
| 1.480319769 | -0.52305132 | -0.58411376 | -0.49929274 | -0.57062068 | -0.51979816 | -0.55289962 | -0.53734721 |
| 1.501109643 | -0.47198760 | -0.56053962 | -0.45378125 | -0.50990583 | -0.50703426 | -0.51110042 | -0.50097777 |
| 1.522191493 | -0.41447153 | -0.52957937 | -0.42514851 | -0.44397215 | -0.48650491 | -0.45225314 | -0.46315683 |
| 1.543569421 | -0.35206657 | -0.48779945 | -0.41282677 | -0.38865038 | -0.44346589 | -0.40944710 | -0.42824952 |
| 1.565247584 | -0.28710343 | -0.43333217 | -0.40907465 | -0.35615597 | -0.38345508 | -0.39350128 | -0.38973799 |
| 1.587230199 | -0.22248790 | -0.36652942 | -0.40118746 | -0.34773001 | -0.32925744 | -0.37790723 | -0.36187485 |
| 1.609521542 | -0.16145504 | -0.29033720 | -0.37557769 | -0.35058237 | -0.30366279 | -0.33393185 | -0.32300233 |
| 1.632125949 | -0.10726234 | -0.21028658 | -0.32293005 | -0.34144105 | -0.30795974 | -0.27627402 | -0.30533642 |
| 1.655047816 | -0.06281307 | -0.13397690 | -0.24320341 | -0.29721845 | -0.31163381 | -0.25487462 | -0.26127029 |
| 1.678291601 | -0.03020068 | -0.06990354 | -0.14870852 | -0.21037547 | -0.26795740 | -0.27515923 | -0.25928479 |
| 1.701861827 | -0.01016347 | -0.02545666 | -0.06281503 | -0.10213983 | -0.15824804 | -0.24089055 | -0.20513345 |
| 1.725763077 | -0.00143826 | -0.00388692 | -0.01100844 | -0.02036937 | -0.03782450 | -0.08560334 | -0.20878400 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-4

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66543587 | -0.67771569 | -0.68732437 | -0.69050391 | -0.69388339 | -0.69696127 | -0.69965320 |
| 1.419661849 | -0.63618406 | -0.64978663 | -0.65525560 | -0.66425713 | -0.65598133 | -0.65090636 | -0.65685161 |
| 1.439599832 | -0.60423776 | -0.62546944 | -0.61057273 | -0.64291024 | -0.59825657 | -0.59353590 | -0.61576641 |
| 1.459817828 | -0.56701218 | -0.60445502 | -0.55519325 | -0.61507930 | -0.54715117 | -0.56901828 | -0.57591835 |
| 1.480319769 | -0.52305132 | -0.58411376 | -0.49929274 | -0.57062068 | -0.51979816 | -0.55289962 | -0.53734721 |
| 1.501109643 | -0.47198760 | -0.56053962 | -0.45378125 | -0.50990583 | -0.50703426 | -0.51110042 | -0.50097777 |
| 1.522191493 | -0.41447153 | -0.52957937 | -0.42514851 | -0.44397215 | -0.48650491 | -0.45225314 | -0.46315683 |
| 1.543569421 | -0.35206657 | -0.48779945 | -0.41282677 | -0.38865038 | -0.44346589 | -0.40944710 | -0.42824952 |
| 1.565247584 | -0.28710343 | -0.43333217 | -0.40907465 | -0.35615597 | -0.38345508 | -0.39350128 | -0.38973799 |
| 1.587230199 | -0.22248790 | -0.36652942 | -0.40118746 | -0.34773001 | -0.32925744 | -0.37790723 | -0.36187485 |
| 1.609521542 | -0.16145504 | -0.29033720 | -0.37557769 | -0.35058237 | -0.30366279 | -0.33393185 | -0.32300233 |
| 1.632125949 | -0.10726234 | -0.21028658 | -0.32293005 | -0.34144105 | -0.30795974 | -0.27627402 | -0.30533642 |
| 1.655047816 | -0.06281307 | -0.13397690 | -0.24320341 | -0.29721845 | -0.31163381 | -0.25487462 | -0.26127029 |
| 1.678291601 | -0.03020068 | -0.06990354 | -0.14870852 | -0.21037547 | -0.26795740 | -0.27515923 | -0.25928479 |
| 1.701861827 | -0.01016347 | -0.02545666 | -0.06281503 | -0.10213983 | -0.15824804 | -0.24089055 | -0.20513345 |
| 1.725763077 | -0.00143826 | -0.00388692 | -0.01100844 | -0.02036937 | -0.03782450 | -0.08560334 | -0.20878400 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-5

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66542685 | -0.67770667 | -0.68731534 | -0.69049488 | -0.69387436 | -0.69695224 | -0.69964417 |
| 1.419661849 | -0.63617345 | -0.64977618 | -0.65524534 | -0.66424768 | -0.65597250 | -0.65090061 | -0.65686235 |
| 1.439599832 | -0.60422645 | -0.62545919 | -0.61056361 | -0.64290522 | -0.59825408 | -0.59354238 | -0.61577526 |
| 1.459817828 | -0.56700090 | -0.60444673 | -0.55518766 | -0.61508177 | -0.54715738 | -0.56903196 | -0.57592925 |
| 1.480319769 | -0.52304063 | -0.58410888 | -0.49929219 | -0.57063004 | -0.51981032 | -0.55291150 | -0.53735590 |
| 1.501109643 | -0.47197790 | -0.56053905 | -0.45378602 | -0.50991874 | -0.50704741 | -0.51110780 | -0.50098753 |
| 1.522191493 | -0.41446311 | -0.52958329 | -0.42515767 | -0.44398464 | -0.48651525 | -0.45225928 | -0.46316528 |
| 1.543569421 | -0.35205957 | -0.48780735 | -0.41283855 | -0.38865984 | -0.44347255 | -0.40945539 | -0.42825845 |
| 1.565247584 | -0.28709789 | -0.43334292 | -0.40908694 | -0.35616209 | -0.38345990 | -0.39351141 | -0.38974625 |
| 1.587230199 | -0.22248375 | -0.36654148 | -0.40119832 | -0.34773461 | -0.32926319 | -0.37791638 | -0.36188341 |
| 1.609521542 | -0.16145215 | -0.29034889 | -0.37558583 | -0.35058799 | -0.30367108 | -0.33393853 | -0.32301028 |
| 1.632125949 | -0.10726049 | -0.21029646 | -0.32293504 | -0.34144925 | -0.30796989 | -0.27628006 | -0.30534476 |
| 1.655047816 | -0.06281204 | -0.13398399 | -0.24320569 | -0.29722854 | -0.31164327 | -0.25488275 | -0.26127776 |
| 1.678291601 | -0.03020020 | -0.06990761 | -0.14870909 | -0.21038469 | -0.26796365 | -0.27516881 | -0.25929304 |
| 1.701861827 | -0.01016332 | -0.02545826 | -0.06281497 | -0.10214521 | -0.15825049 | -0.24089725 | -0.20514032 |
| 1.725763077 | -0.00143824 | -0.00388718 | -0.01100839 | -0.02037061 | -0.03782482 | -0.08560494 | -0.20879172 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-6

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66542685 | -0.67770667 | -0.68731534 | -0.69049488 | -0.69387436 | -0.69695224 | -0.69964417 |
| 1.419661849 | -0.63617345 | -0.64977618 | -0.65524534 | -0.66424768 | -0.65597250 | -0.65090061 | -0.65686235 |
| 1.439599832 | -0.60422645 | -0.62545919 | -0.61056361 | -0.64290522 | -0.59825408 | -0.59354238 | -0.61577526 |
| 1.459817828 | -0.56700090 | -0.60444673 | -0.55518766 | -0.61508177 | -0.54715738 | -0.56903196 | -0.57592925 |
| 1.480319769 | -0.52304063 | -0.58410888 | -0.49929219 | -0.57063004 | -0.51981032 | -0.55291150 | -0.53735590 |
| 1.501109643 | -0.47197790 | -0.56053905 | -0.45378602 | -0.50991874 | -0.50704741 | -0.51110780 | -0.50098753 |
| 1.522191493 | -0.41446311 | -0.52958329 | -0.42515767 | -0.44398464 | -0.48651525 | -0.45225928 | -0.46316528 |
| 1.543569421 | -0.35205957 | -0.48780735 | -0.41283855 | -0.38865984 | -0.44347255 | -0.40945539 | -0.42825845 |
| 1.565247584 | -0.28709789 | -0.43334292 | -0.40908694 | -0.35616209 | -0.38345990 | -0.39351141 | -0.38974625 |
| 1.587230199 | -0.22248375 | -0.36654148 | -0.40119832 | -0.34773461 | -0.32926319 | -0.37791638 | -0.36188341 |
| 1.609521542 | -0.16145215 | -0.29034889 | -0.37558583 | -0.35058799 | -0.30367108 | -0.33393853 | -0.32301028 |
| 1.632125949 | -0.10726049 | -0.21029646 | -0.32293504 | -0.34144925 | -0.30796989 | -0.27628006 | -0.30534476 |
| 1.655047816 | -0.06281204 | -0.13398399 | -0.24320569 | -0.29722854 | -0.31164327 | -0.25488275 | -0.26127776 |
| 1.678291601 | -0.03020020 | -0.06990761 | -0.14870909 | -0.21038469 | -0.26796365 | -0.27516881 | -0.25929304 |
| 1.701861827 | -0.01016332 | -0.02545826 | -0.06281497 | -0.10214521 | -0.15825049 | -0.24089725 | -0.20514032 |
| 1.725763077 | -0.00143824 | -0.00388718 | -0.01100839 | -0.02037061 | -0.03782482 | -0.08560494 | -0.20879172 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-7

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66542685 | -0.67770667 | -0.68731534 | -0.69049488 | -0.69387436 | -0.69695224 | -0.69964417 |
| 1.419661849 | -0.63617345 | -0.64977618 | -0.65524534 | -0.66424768 | -0.65597250 | -0.65090061 | -0.65686235 |
| 1.439599832 | -0.60422645 | -0.62545919 | -0.61056361 | -0.64290522 | -0.59825408 | -0.59354238 | -0.61577526 |
| 1.459817828 | -0.56700090 | -0.60444673 | -0.55518766 | -0.61508177 | -0.54715738 | -0.56903196 | -0.57592925 |
| 1.480319769 | -0.52304063 | -0.58410888 | -0.49929219 | -0.57063004 | -0.51981032 | -0.55291150 | -0.53735590 |
| 1.501109643 | -0.47197790 | -0.56053905 | -0.45378602 | -0.50991874 | -0.50704741 | -0.51110780 | -0.50098753 |
| 1.522191493 | -0.41446311 | -0.52958329 | -0.42515767 | -0.44398464 | -0.48651525 | -0.45225928 | -0.46316528 |
| 1.543569421 | -0.35205957 | -0.48780735 | -0.41283855 | -0.38865984 | -0.44347255 | -0.40945539 | -0.42825845 |
| 1.565247584 | -0.28709789 | -0.43334292 | -0.40908694 | -0.35616209 | -0.38345990 | -0.39351141 | -0.38974625 |
| 1.587230199 | -0.22248375 | -0.36654148 | -0.40119832 | -0.34773461 | -0.32926319 | -0.37791638 | -0.36188341 |
| 1.609521542 | -0.16145215 | -0.29034889 | -0.37558583 | -0.35058799 | -0.30367108 | -0.33393853 | -0.32301028 |
| 1.632125949 | -0.10726049 | -0.21029646 | -0.32293504 | -0.34144925 | -0.30796989 | -0.27628006 | -0.30534476 |
| 1.655047816 | -0.06281204 | -0.13398399 | -0.24320569 | -0.29722854 | -0.31164327 | -0.25488275 | -0.26127776 |
| 1.678291601 | -0.03020020 | -0.06990761 | -0.14870909 | -0.21038469 | -0.26796365 | -0.27516881 | -0.25929304 |
| 1.701861827 | -0.01016332 | -0.02545826 | -0.06281497 | -0.10214521 | -0.15825049 | -0.24089725 | -0.20514032 |
| 1.725763077 | -0.00143824 | -0.00388718 | -0.01100839 | -0.02037061 | -0.03782482 | -0.08560494 | -0.20879172 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

#### Conventional · 8 C · C-8

| r (bohr) | K=0 | K=1 | K=2 | K=3 | K=4 | K=6 | P6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.400000000 | -0.66542685 | -0.67770667 | -0.68731534 | -0.69049488 | -0.69387436 | -0.69695224 | -0.69964417 |
| 1.419661849 | -0.63617345 | -0.64977618 | -0.65524534 | -0.66424768 | -0.65597250 | -0.65090061 | -0.65686235 |
| 1.439599832 | -0.60422645 | -0.62545919 | -0.61056361 | -0.64290522 | -0.59825408 | -0.59354238 | -0.61577526 |
| 1.459817828 | -0.56700090 | -0.60444673 | -0.55518766 | -0.61508177 | -0.54715738 | -0.56903196 | -0.57592925 |
| 1.480319769 | -0.52304063 | -0.58410888 | -0.49929219 | -0.57063004 | -0.51981032 | -0.55291150 | -0.53735590 |
| 1.501109643 | -0.47197790 | -0.56053905 | -0.45378602 | -0.50991874 | -0.50704741 | -0.51110780 | -0.50098753 |
| 1.522191493 | -0.41446311 | -0.52958329 | -0.42515767 | -0.44398464 | -0.48651525 | -0.45225928 | -0.46316528 |
| 1.543569421 | -0.35205957 | -0.48780735 | -0.41283855 | -0.38865984 | -0.44347255 | -0.40945539 | -0.42825845 |
| 1.565247584 | -0.28709789 | -0.43334292 | -0.40908694 | -0.35616209 | -0.38345990 | -0.39351141 | -0.38974625 |
| 1.587230199 | -0.22248375 | -0.36654148 | -0.40119832 | -0.34773461 | -0.32926319 | -0.37791638 | -0.36188341 |
| 1.609521542 | -0.16145215 | -0.29034889 | -0.37558583 | -0.35058799 | -0.30367108 | -0.33393853 | -0.32301028 |
| 1.632125949 | -0.10726049 | -0.21029646 | -0.32293504 | -0.34144925 | -0.30796989 | -0.27628006 | -0.30534476 |
| 1.655047816 | -0.06281204 | -0.13398399 | -0.24320569 | -0.29722854 | -0.31164327 | -0.25488275 | -0.26127776 |
| 1.678291601 | -0.03020020 | -0.06990761 | -0.14870909 | -0.21038469 | -0.26796365 | -0.27516881 | -0.25929304 |
| 1.701861827 | -0.01016332 | -0.02545826 | -0.06281497 | -0.10214521 | -0.15825049 | -0.24089725 | -0.20514032 |
| 1.725763077 | -0.00143824 | -0.00388718 | -0.01100839 | -0.02037061 | -0.03782482 | -0.08560494 | -0.20879172 |
| 1.750000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
