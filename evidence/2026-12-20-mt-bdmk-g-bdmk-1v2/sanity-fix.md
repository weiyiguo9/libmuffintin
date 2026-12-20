# D1b fixed-input admission — separate from G-BDMK-1v2

**Admitted for one run.** These observations assess the input only. Neither
the unscaled regional electron count nor the occupation count is the
gate's independent whole-cell charge quadrature.

- Production source: pymuffintin `a11aac7329a89db1c64d5629efba01f66454cf1b`
  including the rank-limited quintic fit in `c71c4fc`.
- Rebased branch: `a79e626`, `2ea3b82`, `6f2f65b1f84c1456e3f469a1dcab8b83b4e6c238`.
- libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`, unchanged
  release wheel, SHA-256 `6daa5ef629a961b00568d0ae0a738dd1b50819d9bb13f7733f003a360356753f`.
- Fixture SHA-256: `6bfe092f2d53fdf446da7a91fe0ad577f59fa5f896ccfb0cecf010d0148e9126`.
- Before deleting `_problem()`, compared its source from the lattice
  assignment through the return with the same body in
  `tests/nmto_cubic.py::cubic_diamond_input()`. The text matched byte
  for byte (SHA-256 `8936a33d5b79ca3e83df7333dd122f9c2f6f19c008501b28df7c7137c5e7e14e`,
  one trailing newline). Same imports; only their placement and the
  function declaration/docstring differed. The generator now calls the
  shared constructor. The core and band solve, serialization, quadrature
  and gate script were not changed.

## First corrected step

| Observation | Measured | Admission condition |
|---|---|---|
| N_occ | 32.0 e/cell | Compared with regional N_rep |
| Regional N_rep, before normalization | 32.18753714498008 e/cell | Absolute difference 0.18753714498008 < 1 e/cell |
| Occupied range, first 16 spin-degenerate bands | [−0.359108005686767, 0.21651543688365762] Ha | Within [−0.85, 1.35] Ha |
| Free shell controls, site order | (1, 1, 1, 1, 3, 3, 3, 3) | Recorded from the fit used for the correction |
| Maximum absolute slope jump at 1.4 bohr | 6.86256e-11 e/bohr⁴ | More than 100-fold below P3 (3.26265e-3) |
| Maximum absolute slope jump at 1.75 bohr | 1.56079e-10 e/bohr⁴ | More than 100-fold below P3 (5.77386e-4) |

[Generator, checksum and focused tests with commands](tests-fix.log):
two tests passed, including loading and replaying the three raw probes.
The extended 1s core profiles use 818 radii through 6.7694752157198 bohr.

## Surface observation

Same [surfaces.py](surfaces.py) as [P3](surfaces.log), using the new
fixture. Evaluate the direct symmetric density from site 0 along the
unit directions parallel to (1,1,1), (−1,−1,−1) and (1,2,3).
Fit a quartic separately on either side at R ± jh, j=1,…,5, not sampling
R. Both derivatives are with respect to increasing distance from site 0.
Jumps are outer minus inner before table rounding. [Full output](surfaces-fix.log).

### Density n (e/bohr³)

| Direction | R (bohr) | h (bohr) | Fixed inner | Fixed outer | Fixed jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.2285590580179 | 0.2285590580179 | -1.77635684e-15 | -3.55271368e-15 |
| bond | 1.4 | 0.0001 | 0.2285590580179 | 0.2285590580179 | -4.16333634e-16 | -4.57966998e-15 |
| bond | 1.75 | 0.0002 | 0.2529408747705 | 0.2529408747705 | 2.77555756e-15 | 1.77635684e-15 |
| bond | 1.75 | 0.0001 | 0.2529408747705 | 0.2529408747705 | 9.99200722e-16 | 2.24820162e-15 |
| antibond | 1.4 | 0.0002 | 0.09700353692939 | 0.09700353692939 | -2.13717932e-15 | -2.04003481e-15 |
| antibond | 1.4 | 0.0001 | 0.09700353692939 | 0.09700353692939 | -7.35522754e-16 | -1.84574578e-15 |
| antibond | 1.75 | 0.0002 | 0.04043202679286 | 0.04043202679286 | 1.19348975e-15 | 1.50573998e-15 |
| antibond | 1.75 | 0.0001 | 0.04043202679286 | 0.04043202679286 | 5.27355937e-16 | 1.73472348e-16 |
| generic | 1.4 | 0.0002 | 0.1755242399865 | 0.1755242399865 | -3.60822483e-16 | -9.43689571e-16 |
| generic | 1.4 | 0.0001 | 0.1755242399865 | 0.1755242399865 | 6.38378239e-16 | 3.46944695e-15 |
| generic | 1.75 | 0.0002 | 0.1498609676602 | 0.1498609676602 | 3.35842465e-15 | 2.22044605e-16 |
| generic | 1.75 | 0.0001 | 0.1498609676602 | 0.1498609676602 | 1.19348975e-15 | 1.63757896e-15 |

### Radial slope dn/dr (e/bohr⁴)

| Direction | R (bohr) | h (bohr) | Fixed inner | Fixed outer | Fixed jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | -0.03454404714012 | -0.03454404720373 | -6.36064812e-11 | -3.26264722e-3 |
| bond | 1.4 | 0.0001 | -0.03454404714091 | -0.03454404720953 | -6.86256121e-11 | -3.26264722e-3 |
| bond | 1.75 | 0.0002 | 0.1806931476560 | 0.1806931477171 | 6.11085071e-11 | -5.77385590e-4 |
| bond | 1.75 | 0.0001 | 0.1806931476126 | 0.1806931477687 | 1.56078872e-10 | -5.77385675e-4 |
| antibond | 1.4 | 0.0002 | -0.2272806132613 | -0.2272806132535 | 7.80028819e-12 | -2.18142890e-3 |
| antibond | 1.4 | 0.0001 | -0.2272806132531 | -0.2272806132610 | -7.94492250e-12 | -2.18142888e-3 |
| antibond | 1.75 | 0.0002 | -0.1024065848865 | -0.1024065848732 | 1.33371231e-11 | -2.30137093e-4 |
| antibond | 1.75 | 0.0001 | -0.1024065848612 | -0.1024065848990 | -3.77879256e-11 | -2.30137116e-4 |
| generic | 1.4 | 0.0002 | -0.1420482855593 | -0.1420482855438 | 1.54968538e-11 | -2.85670582e-3 |
| generic | 1.4 | 0.0001 | -0.1420482855295 | -0.1420482855784 | -4.89426000e-11 | -2.85670586e-3 |
| generic | 1.75 | 0.0002 | -0.01030205435181 | -0.01030205434912 | 2.68303262e-12 | -4.14909717e-4 |
| generic | 1.75 | 0.0001 | -0.01030205434097 | -0.01030205435420 | -1.32301756e-11 | -4.14909664e-4 |

### Radial curvature d²n/dr² (e/bohr⁵)

| Direction | R (bohr) | h (bohr) | Fixed inner | Fixed outer | Fixed jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.5925509152799 | 0.5925508033315 | -1.11948477e-7 | 5.75967383e-1 |
| bond | 1.4 | 0.0001 | 0.5925511849720 | 0.5925510279202 | -1.57051825e-7 | 5.75966540e-1 |
| bond | 1.75 | 0.0002 | 0.6441799304631 | 0.6441801106424 | 1.80179279e-7 | -8.25253771e-2 |
| bond | 1.75 | 0.0001 | 0.6441791711090 | 0.6441794172143 | 2.46105334e-7 | -8.25248885e-2 |
| antibond | 1.4 | 0.0002 | 0.4483010036129 | 0.4483008932537 | -1.10359170e-7 | 3.89913924e-1 |
| antibond | 1.4 | 0.0001 | 0.4483011699168 | 0.4483008721171 | -2.97799694e-7 | 3.89913326e-1 |
| antibond | 1.75 | 0.0002 | 0.2936078301067 | 0.2936079194288 | 8.93221627e-8 | -3.21237740e-2 |
| antibond | 1.75 | 0.0001 | 0.2936080368445 | 0.2936082136100 | 1.76765493e-7 | -3.21237506e-2 |
| generic | 1.4 | 0.0002 | 0.5040875628401 | 0.5040875456029 | -1.72372572e-8 | 5.06652611e-1 |
| generic | 1.4 | 0.0001 | 0.5040879299629 | 0.5040878790726 | -5.08902387e-8 | 5.06653254e-1 |
| generic | 1.75 | 0.0002 | 0.3512600853126 | 0.3512602919757 | 2.06663154e-7 | -5.87931341e-2 |
| generic | 1.75 | 0.0001 | 0.3512600902275 | 0.3512604575261 | 3.67298651e-7 | -5.87927387e-2 |

## Surface command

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
