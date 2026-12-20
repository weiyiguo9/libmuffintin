# P5fix review follow-up · 050eb7b · local only

The two dense radial fits retain every free control. On the primitive diamond, C-1 at five controls has gain **17.851022**, 2.851 over the limit despite rank 11/11. Removing the exact-distance cap changes neither diamond's selection path. The primitive-cell oscillations predate P5fix; the new fit **increases** the maximum site disagreement relative to P5. The coefficient bound does not imply angular convergence or symmetry.

[Review patch](review.patch) · [Full stack](stage.patch) · [Initial dense measurements](resolved-tests.log) · [Follow-up tests and per-level profiles](review-tests.log) · [Galerkin estimate](galerkin.md)

## 1. Resolved radial least squares

One site, Q1 target and endpoint jets, geometric knots on [1, 1.5] bohr. Each open panel has 20 Gauss–Legendre points with r² dr weights; the exterior panel [1.5, 2] has 20 more and a zero target. Error is the maximum absolute tail error at the 4,095 interior grid points. Gain is the largest absolute row sum of the sample-to-control map, not a condition number.

| Knots | Rows | Rank | Controls retained | V₀ gain | Max site gain | Max error (Ha) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 340 | 16/16 | 15/15 | 1.021745 | 12.456454 | 1.918107e-9 |
| 7 | 140 | 6/6 | 5/5 | 1.043096 | 11.790994 | 6.854671e-7 |

The original run tested both against 1e-8 Ha. Only the coarse-grid error assertion failed, with all controls present. Per clarification the committed 7-knot case checks retention only; the error remains recorded here. The 17-knot case retains its 1e-8 Ha assertion. These measurements give margins of 2.544 and 3.209 below 15, not a universal guarantee for other geometries, weights or meshes.

## 2. Joint gains at every visited level

Site entries are **free count: maximum absolute row sum**. × means unsupported, to be reduced on the next step. Rank counts the background column; singular values retained above max(matrix shape) × machine epsilon × σ_max. A deficient system's gains describe the pseudoinverse, not identifiability. The selector also rejects coordinates outside the row space. Dense references: 15: 12.456454 and 5: 11.790994.

### Conventional · 1,247 design rows

| Step | Rank | V₀ | C-1 | C-2 | C-3 | C-4 | C-5 | C-6 | C-7 | C-8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 84/121 | 1.003462 | 15: 39179718 × | 15: 216337.62 × | 15: 216337.61 × | 15: 216337.61 × | 15: 2541648.4 × | 15: 2541648.8 × | 15: 2541648.8 × | 15: 2541648.8 × |
| 2 | 56/57 | 1.009692 | 7: 1426725.1 × | 7: 21404.265 × | 7: 21404.265 × | 7: 21404.265 × | 7: 1319.4790 × | 7: 1319.4790 × | 7: 1319.4790 × | 7: 1319.4790 × |
| 3 | 25/25 | 1.017546 | 3: 103.631898 × | 3: 29.397130 × | 3: 29.397130 × | 3: 29.397130 × | 3: 9.187674 | 3: 9.187674 | 3: 9.187674 | 3: 9.187674 |
| 4 | 17/17 | 1.042124 | 1: 5.030973 | 1: 6.718972 | 1: 6.718972 | 1: 6.718972 | 3: 9.191733 | 3: 9.191733 | 3: 9.191733 | 3: 9.191733 |

### Primitive · 1,552 design rows

| Step | Rank | V₀ | C-1 | C-2 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11/11 | 1.039597 | 5: 17.851022 × | 5: 12.487291 |
| 2 | 8/8 | 1.049200 | 2: 9.499788 | 5: 12.664415 |

At three controls the lowest rejected conventional gain is 29.397130, while the highest accepted final gain is 9.191733. In the primitive case C-2 moves from 12.487291 to 12.664415 when C-1 is reduced; the joint background and overlapping images couple the sites. The highest accepted primitive gain is 2.336 below 15.

## 3. Native-knot tails on the primitive cell

Relative tails v_R in Ha, headings in bohr. The solver uses V₀ + v_R outside the hard radius. [P4 data](../regression/308638e-omt-base.log) and [P5 data](../regression/8335e95-omt-base.log) are archived first-step observations, not new solves. [Original P5fix](tests.log) and [revised](review-tests.log) use the same native build (03e4fc1).

| Source | V₀ (Ha) | Weighted RMS (Ha) | Max residual (Ha) | Largest site difference at a knot (Ha) |
| --- | ---: | ---: | ---: | ---: |
| P4 · 308638e | 0.451380193 | 0.186251 | 0.650624 | 0.499572 |
| P5 · 8335e95 | 0.429637900 | 0.204624 | 1.005605 | 0.220768 |
| P5fix · a8a111e / 050eb7b | 0.422864639 | 0.209545 | 0.998064 | 0.415240 |

| Source / site | 1.400000 | 1.453047 | 1.508104 | 1.565248 | 1.624556 | 1.686112 | 1.750000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P4 · 308638e · C-1 | -1.014573 | -0.481591 | -0.925569 | -0.815799 | -0.217751 | -0.850839 | 0.000000 |
| P4 · 308638e · C-2 | -1.014561 | -0.981163 | -0.862764 | -0.937592 | -0.374561 | -0.670102 | 0.000000 |
| P5 · 8335e95 · C-1 | -0.992831 | -0.837574 | -0.847419 | -0.799704 | -0.277115 | -0.605784 | 0.000000 |
| P5 · 8335e95 · C-2 | -0.992819 | -1.058342 | -0.789469 | -0.922277 | -0.393090 | -0.563056 | 0.000000 |
| P5fix · a8a111e / 050eb7b · C-1 | -0.986057 | -0.849183 | -0.777192 | -0.904552 | -0.800384 | -0.243582 | 0.000000 |
| P5fix · a8a111e / 050eb7b · C-2 | -0.986046 | -1.052848 | -0.781658 | -0.917036 | -0.385144 | -0.566327 | 0.000000 |

P4 C-1 already changes from −0.218 to −0.851 to 0 Ha at its last three knots. P5 C-1 changes from −0.277 to −0.606 to 0. P5fix removes that particular reversal but not those on C-2. The peak site difference rises from 0.221 to **0.415 Ha** at the new fit (r = 1.624556 bohr). Conventional P5fix has V₀ = 0.181687 Ha, RMS 0.105810 Ha and maximum residual 0.347029 Ha. The two cells differ in field layout and native mesh, so the V₀ difference alone is not a measurement of angular aliasing.

### Sampling geometry

Actual half-shifted grids from the test inputs: conventional **11³** (341 modes, 927 interstitial points), primitive **13³** (459 modes, 1,491 interstitial points). Neither is 15³. Each hit is one sample/site/image incidence, not necessarily a unique joint design row. Raw counts use the solver's open-left, closed-right shell test. The remaining columns count positive-weight hits strictly inside the shell, excluding distances within 1e-10 bohr of either endpoint. Radii are grouped within absolute 1e-10 bohr of each group's first distance. Last column counts exact float values of those same interior distances, for comparison only.

| Cell · site | Raw interstitial + MT hits | Raw radii | Interstitial hits / radii | MT hits / radii | All interior hits / radii | Exact float radii |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 C · C-1 | 28 + 40 = 68 | 11 | 28 / 1 | 40 / 10 | 68 / 11 | 37 |
| 8 C · C-2 | 42 + 40 = 82 | 13 | 42 / 3 | 40 / 10 | 82 / 13 | 42 |
| 8 C · C-3 | 42 + 40 = 82 | 13 | 42 / 3 | 40 / 10 | 82 / 13 | 41 |
| 8 C · C-4 | 42 + 40 = 82 | 13 | 42 / 3 | 40 / 10 | 82 / 13 | 41 |
| 8 C · C-5 | 33 + 40 = 73 | 15 | 33 / 5 | 40 / 10 | 73 / 15 | 33 |
| 8 C · C-6 | 33 + 40 = 73 | 15 | 33 / 5 | 40 / 10 | 73 / 15 | 38 |
| 8 C · C-7 | 33 + 40 = 73 | 15 | 33 / 5 | 40 / 10 | 73 / 15 | 40 |
| 8 C · C-8 | 33 + 40 = 73 | 15 | 33 / 5 | 40 / 10 | 73 / 15 | 40 |
| 2 C · C-1 | 264 + 34 = 298 | 12 | 264 / 6 | 20 / 5 | 284 / 11 | 63 |
| 2 C · C-2 | 300 + 30 = 330 | 14 | 300 / 8 | 20 / 5 | 320 / 13 | 64 |

| Site | Interstitial samples by radius (bohr × multiplicity) |
| --- | ---: |
| 8 C · C-1 | 1.592120 × 28 |
| 8 C · C-2…4 | 1.404118 × 16, 1.532018 × 10, 1.650034 × 16 |
| 8 C · C-5…8 | 1.461452 × 6, 1.524339 × 9, 1.584732 × 9, 1.642906 × 6, 1.699090 × 3 |
| 2 C · C-1 | 1.489362 × 48, 1.533830 × 48, 1.577045 × 24, 1.660104 × 84, 1.700112 × 12, 1.739200 × 48 |
| 2 C · C-2 | 1.437692 × 24, 1.483710 × 60, 1.528342 × 36, 1.571708 × 24, 1.613909 × 24, 1.655034 × 12, 1.695162 × 60, 1.734362 × 60 |

The penetrating MT rows contribute only four hits at each of ten conventional or five primitive interior radii, all at r ≥ 1.61246 bohr. Conventional C-1 has only one interstitial radius, while C-5…8 have as few as three points on a radius. Primitive C-1 and C-2 have more points per interstitial radius (12–84), but on different radii and not an angular integration rule. C-1 has no interior observation until 1.48936 bohr, beyond the first native knot; C-2 starts at 1.43769. Counts alone cannot separate angular aliasing from radial gaps, the residual of the spherical model or the shared-background fit. In particular, one cannot infer convergence from the larger primitive counts.

## 4. Selection change and validation

Removed the exact `np.unique` cap rather than introduce a dimensional tolerance into the solver. A count cannot detect weak support, repeated-image dependencies or coupling to V₀. The SVD already tests the weighted columns themselves. All native candidates now enter the first solve; very sparse cases may pay for a larger first SVD. The threshold, halving rule, endpoint constraints and annotation are unchanged. In both cells the old exact count exceeded the number of candidates even where the physical count did not. The scratch [observer](gain_observer.py) applied [the previous selector](omt_a8a111e.py) and the revised selector to the **same** fit rows in each first step. Both visited exactly the tabled levels and gains, so one table per cell covers both versions.

The 17-knot dense test passed in the original run and was not repeated. The follow-up run passed 12 tests in 189.51 s, including the clarified 7-knot test, sparse and collocated cases, both OMT diamond first steps and the primitive rank checks for OMT. The unrelated spherical route was excluded. N_rep remains 32.1875371450 and 7.4780196399 e/cell, respectively. No S1v2 run or threshold adjustment. No push.
