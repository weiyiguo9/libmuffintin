# D1b observations on the frozen P3 density

These are the two requested diagnostics, not acceptance runs. Worktree
`mt-bdmk` at `09fcac6807fb503d5749dff72c8d34e04bc7d61d`; cubic eight-carbon
fixture produced on pymuffintin `506cc2a1802821911e961fb96c604e934b63582f`,
libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`. Both observations
use the unscaled matrices in `tests/data/bdmk/diamond.npz` and the same
192 active operations. No production, fixture, gate or gate-log edits.

## 1. One-sided density jets

**Question.** Do apparent sphere-surface features vanish with stencil
spacing, or are the extrapolated radial jets different on the two sides?

The density values agree to the precision resolved here (largest absolute
difference 4.58e-15 e/bohr³). The radial derivatives do not. At both
spacings all three slopes step downward, by 0.00218–0.00326 e/bohr⁴ at
the hard surface and 0.000230–0.000577 e/bohr⁴ at the potential surface.
Curvature steps upward at the hard surface and downward at the outer
surface. The jumps persist on halving the step. Thus these rays through
the P3 density exhibit a slope discontinuity, not the smooth join
anticipated in the plan. This does not isolate the contributions of the
well, radial interpolants and other evaluator terms or predict P5.

Site 0 is at the origin. Rays are unit vectors along (1,1,1) (bond),
(−1,−1,−1) (antibond), and (1,2,3) (generic). The radius and both
derivatives are with respect to *increasing* distance from this site, not
the nearest site. This matters on the bond beyond its midpoint. Evaluate
`PeriodicNmtoBasisEvaluator.density` directly. For each side independently,
fit a quartic at R ± jh, j = 1,…,5, excluding R; evaluate its value, slope
and curvature at R. The largest stencil reaches 0.001 bohr from the join.
Jumps are outer minus inner, computed before table rounding. Retained
digits show the comparison of the stencils, not accuracy claims.

### Density n (e/bohr³)

| Direction | R (bohr) | h (bohr) | Inner limit | Outer limit | Jump |
|:--|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.210693765352630 | 0.210693765352620 | -3.553e-15 |
| bond | 1.4 | 0.0001 | 0.210693765352630 | 0.210693765352620 | -4.580e-15 |
| bond | 1.75 | 0.0002 | 0.246947016946760 | 0.246947016946760 | 1.776e-15 |
| bond | 1.75 | 0.0001 | 0.246947016946760 | 0.246947016946760 | 2.248e-15 |
| antibond | 1.4 | 0.0002 | 0.0927670773862460 | 0.0927670773862440 | -2.040e-15 |
| antibond | 1.4 | 0.0001 | 0.0927670773862460 | 0.0927670773862440 | -1.846e-15 |
| antibond | 1.75 | 0.0002 | 0.0392449715819580 | 0.0392449715819600 | 1.506e-15 |
| antibond | 1.75 | 0.0001 | 0.0392449715819600 | 0.0392449715819600 | 1.735e-16 |
| generic | 1.4 | 0.0002 | 0.163381352594510 | 0.163381352594500 | -9.437e-16 |
| generic | 1.4 | 0.0001 | 0.163381352594510 | 0.163381352594510 | 3.469e-15 |
| generic | 1.75 | 0.0002 | 0.138604912588640 | 0.138604912588640 | 2.220e-16 |
| generic | 1.75 | 0.0001 | 0.138604912588640 | 0.138604912588640 | 1.638e-15 |

### Radial derivative dn/dr (e/bohr⁴)

| Direction | R (bohr) | h (bohr) | Inner limit | Outer limit | Jump |
|:--|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | -0.072560337812 | -0.075822985037 | -3.26264722e-3 |
| bond | 1.4 | 0.0001 | -0.072560337790 | -0.075822985009 | -3.26264722e-3 |
| bond | 1.75 | 0.0002 | 0.23718170595 | 0.23660432036 | -5.77385590e-4 |
| bond | 1.75 | 0.0001 | 0.23718170598 | 0.23660432030 | -5.77385675e-4 |
| antibond | 1.4 | 0.0002 | -0.24260453810 | -0.24478596700 | -2.18142890e-3 |
| antibond | 1.4 | 0.0001 | -0.24260453809 | -0.24478596697 | -2.18142888e-3 |
| antibond | 1.75 | 0.0002 | -0.091696731709 | -0.091926868801 | -2.30137093e-4 |
| antibond | 1.75 | 0.0001 | -0.091696731694 | -0.091926868809 | -2.30137116e-4 |
| generic | 1.4 | 0.0002 | -0.17874992497 | -0.18160663079 | -2.85670582e-3 |
| generic | 1.4 | 0.0001 | -0.17874992498 | -0.18160663084 | -2.85670586e-3 |
| generic | 1.75 | 0.0002 | 0.010949765942 | 0.010534856224 | -4.14909717e-4 |
| generic | 1.75 | 0.0001 | 0.010949765900 | 0.010534856236 | -4.14909664e-4 |

### Radial curvature d²n/dr² (e/bohr⁵)

| Direction | R (bohr) | h (bohr) | Inner limit | Outer limit | Jump |
|:--|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.73098083512 | 1.3069482181 | 5.75967383e-1 |
| bond | 1.4 | 0.0001 | 0.73098120821 | 1.3069477479 | 5.75966540e-1 |
| bond | 1.75 | 0.0002 | 0.71717998247 | 0.63465460537 | -8.25253771e-2 |
| bond | 1.75 | 0.0001 | 0.71718016109 | 0.63465527255 | -8.25248885e-2 |
| antibond | 1.4 | 0.0002 | 0.50716275126 | 0.89707667544 | 3.89913924e-1 |
| antibond | 1.4 | 0.0001 | 0.50716296857 | 0.89707629461 | 3.89913326e-1 |
| antibond | 1.75 | 0.0002 | 0.27826377841 | 0.24614000440 | -3.21237740e-2 |
| antibond | 1.75 | 0.0001 | 0.27826384536 | 0.24614009476 | -3.21237506e-2 |
| generic | 1.4 | 0.0002 | 0.49295590642 | 0.99960851777 | 5.06652611e-1 |
| generic | 1.4 | 0.0001 | 0.49295566448 | 0.99960891878 | 5.06653254e-1 |
| generic | 1.75 | 0.0002 | 0.43987859275 | 0.38108545868 | -5.87931341e-2 |
| generic | 1.75 | 0.0001 | 0.43987810547 | 0.38108536674 | -5.87927387e-2 |

[Script](surfaces.py) · [Full precision output](surfaces.log)

```sh
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
export PYTHONDONTWRITEBYTECODE=1
/opt/homebrew/bin/python3 -S -u /tmp/nmto-lead/D1b/surfaces.py
```

## 2. Refinement at 3,200 leaves

**Question.** Is refinement concentrated on the two nominally smooth
sphere surfaces, or would bulk leaves and nuclear cusps by themselves
account for much of the growth?

Of the **2,304 splits**, **2,176** are marked by the local tail estimate
(all at level 4) and **128** are level-3 neighbors required for 2:1 balance.
Of the 2,176 direct marks, **2,112** intersect at least one surface. The
remaining **64** touch nuclei. No leaf wholly inside the hard sphere
away from the nucleus and both surfaces, and no leaf beyond all potential
spheres, is directly marked. The 32 exterior splits are all for balance.
The counts account for the entire previously observed growth without
any additional symmetry-only splits.

The table reports maxima over the specified set of leaves, in units of
the projection tolerance (tail RMS divided by 1e-7). A dash means that the
set is empty. Classes b and c are **inclusive**: a leaf may intersect both
surfaces, including surfaces of different atoms.

| Class | Direct marks | Max ratio, direct | Balance only | Max ratio, balance | All splits | Max ratio, all |
|:--|--:|--:|--:|--:|--:|--:|
| a. Touch a nucleus | 64 | 6615.786161 | 0 | – | 64 | 6615.786161 |
| b. Intersect a hard surface, r=1.4 | 1600 | 78.60476923 | 0 | – | 1600 | 78.60476923 |
| c. Intersect a potential surface, r=1.75 | 1792 | 78.60476923 | 96 | 0.7616349177 | 1888 | 78.60476923 |
| d. Strict hard interior, no nucleus or surface | 0 | – | 0 | – | 0 | – |
| e. Beyond all potential spheres | 0 | – | 32 | 0.005551397534 | 32 | 0.005551397534 |
| b and c | 1280 | 78.60476923 | 0 | – | 1280 | 78.60476923 |
| b or c | 2112 | 78.60476923 | 96 | 0.7616349177 | 2208 | 78.60476923 |
| None of a–e | 0 | – | 0 | – | 0 | – |

The requested arithmetic on the 2,304 splits gives
**3,200 + 7 × (64 + 0 + 32) = 3,872** leaves. This retains 32 splits
induced solely by the current balance closure. For a strictly **pre-balance**
estimate, only the direct marks in a, d and e count:
**3,200 + 7 × (64 + 0 + 0) = 3,648**. Neither number predicts a P5
partition: smoothing may also change earlier levels, tail estimates on
surface leaves, the balance closure and subsequent cusp refinement.

Method: replay the unmodified sampling with p=12, tolerance 1e-7,
max_level=6. Intercept the result of sampling 3,200 leaves (128 at
level 3, 3,072 at level 4); stop before any further refinement. The
classification computes the production tail RMS and reproduces the
boolean coarse-neighbor closure on the existing tree only. No larger
partition was constructed or sampled. For each closed cube, compare
each radius with the minimum and maximum Cartesian distances to the
nearest periodic image of each site. Use fractional dyadic coordinates
for exact corner contact. Projection elapsed time: 2,414.70 s.

[Script](flagged.py) · [Counts, peak leaf IDs and coordinates](flagged.log)

```sh
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
export PYTHONDONTWRITEBYTECODE=1
/opt/homebrew/bin/python3 -S -u /tmp/nmto-lead/D1b/flagged.py
```

The two observations link the present surface regularity and the
locations of refinement. They do not establish that a particular spline
change alone removes those marks.
