# D1b post-P5 surface observation

**Proceed to G-BDMK-1v2.** The maximum absolute slope jumps over the
three rays and both steps were 2.87147e-9 e/bohr⁴ at a=1.4 and
1.23686e-10 e/bohr⁴ at s=1.75. The corresponding P3 maxima were
3.26265e-3 and 5.77386e-4. Neither surface triggers the factor-of-100
stop. This pre-run observation is not a gate result or a demonstration
of C4 continuity. The largest apparent curvature jump, on the bond
at a, falls from 4.31e-4 to 5.38e-5 on halving the step.

Same [surfaces.py](surfaces.py) as for [P3](surfaces.log). The module
docstring still says P3; its input now comes from the post-P5 archive.
Use direct symmetry-averaged density on rays from site 0 along the unit
vectors parallel to (1,1,1), (−1,−1,−1) and (1,2,3), respectively.
For each side of each surface, fit the quartic through R ± jh, j=1,…,5,
without the boundary point. Both derivatives use increasing distance
from site 0. Jumps are outer minus inner before table rounding.
[Full P5 output](surfaces-p5.log).

- Production source: pymuffintin `8335e95839f99f4b1f099ce1ca5bc6069ac344c3`
  plus rebased D1b and the new fixture serializer.
- libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e` (unchanged).
- Fixture SHA-256: `512ddfb0c8959e0f20b10bd839b80e0fc9ad8d307a46024dba4aeb1c02606454`.
- The first corrected solve logged N_occ=31.999999999999993 and
  pre-normalization regional N_rep=17.072712138270333. These are
  [generator observations](tests-p5.log), not reference quadrature.

## Density n (e/bohr³)

| Direction | R (bohr) | h (bohr) | P5 inner | P5 outer | P5 jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.02169706789232 | 0.02169706789691 | 4.59171937e-12 | -3.55271368e-15 |
| bond | 1.4 | 0.0001 | 0.02169706789467 | 0.02169706789482 | 1.43472040e-13 | -4.57966998e-15 |
| bond | 1.75 | 0.0002 | 0.02002574492732 | 0.02002574492732 | 1.45716772e-15 | 1.77635684e-15 |
| bond | 1.75 | 0.0001 | 0.02002574492732 | 0.02002574492731 | -3.69843045e-15 | 2.24820162e-15 |
| antibond | 1.4 | 0.0002 | 0.03240182027392 | 0.03240182027392 | -1.90819582e-15 | -2.04003481e-15 |
| antibond | 1.4 | 0.0001 | 0.03240182027391 | 0.03240182027391 | 3.19189120e-16 | -1.84574578e-15 |
| antibond | 1.75 | 0.0002 | 0.05694612482437 | 0.05694612482438 | 7.84788901e-15 | 1.50573998e-15 |
| antibond | 1.75 | 0.0001 | 0.05694612482438 | 0.05694612482438 | -3.46250806e-15 | 1.73472348e-16 |
| generic | 1.4 | 0.0002 | 0.01756143530856 | 0.01756143530856 | -3.44863027e-15 | -9.43689571e-16 |
| generic | 1.4 | 0.0001 | 0.01756143530856 | 0.01756143530856 | -6.00214323e-16 | 3.46944695e-15 |
| generic | 1.75 | 0.0002 | 0.01747931330763 | 0.01747931330765 | 1.22957200e-14 | 2.22044605e-16 |
| generic | 1.75 | 0.0001 | 0.01747931330764 | 0.01747931330764 | 7.39339145e-15 | 1.63757896e-15 |

## Radial slope dn/dr (e/bohr⁴)

| Direction | R (bohr) | h (bohr) | P5 inner | P5 outer | P5 jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 0.04192340008244 | 0.04192340295391 | 2.87147187e-9 | -3.26264722e-3 |
| bond | 1.4 | 0.0001 | 0.04192342605663 | 0.04192342613837 | 8.17487189e-11 | -3.26264722e-3 |
| bond | 1.75 | 0.0002 | 0.004591446843180 | 0.004591446825253 | -1.79269351e-11 | -5.77385590e-4 |
| bond | 1.75 | 0.0001 | 0.004591446855007 | 0.004591446901416 | 4.64096409e-11 | -5.77385675e-4 |
| antibond | 1.4 | 0.0002 | 0.03737437564054 | 0.03737437543944 | -2.01097687e-10 | -2.18142890e-3 |
| antibond | 1.4 | 0.0001 | 0.03737437553812 | 0.03737437556414 | 2.60208730e-11 | -2.18142888e-3 |
| antibond | 1.75 | 0.0002 | 0.1620436542546 | 0.1620436543783 | 1.23686145e-10 | -2.30137093e-4 |
| antibond | 1.75 | 0.0001 | 0.1620436543398 | 0.1620436544520 | 1.12213294e-10 | -2.30137116e-4 |
| generic | 1.4 | 0.0002 | 0.004822630912198 | 0.004822630811031 | -1.01167622e-10 | -2.85670582e-3 |
| generic | 1.4 | 0.0001 | 0.004822630818374 | 0.004822630901678 | 8.33043036e-11 | -2.85670586e-3 |
| generic | 1.75 | 0.0002 | 0.0002170307644422 | 0.0002170307589431 | -5.49907299e-12 | -4.14909717e-4 |
| generic | 1.75 | 0.0001 | 0.0002170307969364 | 0.0002170307052823 | -9.16541149e-11 | -4.14909664e-4 |

## Radial curvature d²n/dr² (e/bohr⁵)

| Direction | R (bohr) | h (bohr) | P5 inner | P5 outer | P5 jump | P3 jump |
|:--|--:|--:|--:|--:|--:|--:|
| bond | 1.4 | 0.0002 | 2.332803952115 | 2.333234702653 | 4.30750538e-4 | 5.75967383e-1 |
| bond | 1.4 | 0.0001 | 2.333002828656 | 2.333056669704 | 5.38410487e-5 | 5.75966540e-1 |
| bond | 1.75 | 0.0002 | 0.2118259160163 | 0.2118260303853 | 1.14368948e-7 | -8.25253771e-2 |
| bond | 1.75 | 0.0001 | 0.2118260064749 | 0.2118250936636 | -9.12811315e-7 | -8.25248885e-2 |
| antibond | 1.4 | 0.0002 | 0.1350705681848 | 0.1350710045407 | 4.36355930e-7 | 3.89913924e-1 |
| antibond | 1.4 | 0.0001 | 0.1350698260988 | 0.1350695475038 | -2.78594973e-7 | 3.89913326e-1 |
| antibond | 1.75 | 0.0002 | 0.2262769283425 | 0.2262776059578 | 6.77615292e-7 | -3.21237740e-2 |
| antibond | 1.75 | 0.0001 | 0.2262775220038 | 0.2262765843329 | -9.37670890e-7 | -3.21237506e-2 |
| generic | 1.4 | 0.0002 | 0.1038411334856 | 0.1038411887438 | 5.52582541e-8 | 5.06652611e-1 |
| generic | 1.4 | 0.0001 | 0.1038402921808 | 0.1038400482499 | -2.43930838e-7 | 5.06653254e-1 |
| generic | 1.75 | 0.0002 | 0.1071849309540 | 0.1071856903292 | 7.59375201e-7 | -5.87931341e-2 |
| generic | 1.75 | 0.0001 | 0.1071849790926 | 0.1071867559409 | 1.77684835e-6 | -5.87927387e-2 |

## Command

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
