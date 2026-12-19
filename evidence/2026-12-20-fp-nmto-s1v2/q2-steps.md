# G-FPNMTO-S1v2 Q2: stencil step-size observation

Not a gate run. P5 pymuffintin 57363f65f6e316633dbfdc850ed5d7fb74fb28f9, libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e.
The scratch copy of continuity_probe takes h as an argument instead of assigning it internally. Same Schrödinger well, three energy nodes, geometry, k point, direction, evaluator and one-sided five-point quartics.

Jumps are signed outer minus inner. R = jump(h) / jump(h/2); leading truncation predicts 32, 16 and 8, respectively. h is in bohr. Density, slope and curvature jumps are in bohr⁻³, bohr⁻⁴ and bohr⁻⁵, respectively.

S and D are apparent fifth-derivative sums and differences (outer minus inner for D), in bohr⁻⁸. S₀ = Δn/h⁵, S₂ = (4/15) Δn″/h³, D = −(120/274) Δn′/h⁴. These invert the leading error terms, not independent derivative evaluations.

## a = 1.0 bohr

| h | Δn | R₀ | Δn′ | R₁ | Δn″ | R₂ | S₀ | S₂ | D |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.0e-03 | -5.25268370466e-12 | 31.1321 | +1.39660204582e-09 | 15.3815 | -1.23589260440e-06 | 7.81936 | -5.1295739 | -5.1495525 | -2.3892599 |
| 2.0e-03 | -1.68722674720e-13 | 30.6434 | +9.07973488062e-11 | 17.4383 | -1.58055417324e-07 | 7.68463 | -5.2725836 | -5.2685139 | -2.4853289 |
| 1.0e-03 | -5.50601231275e-15 | 9.7963 | +5.20677598259e-12 | 3.99324 | -2.05677311710e-08 | 2.49945 | -5.5060123 | -5.4847283 | -2.2803398 |
| 5.0e-04 | -5.62050406216e-16 | — | +1.30389796182e-12 | — | -8.22891467467e-09 | — | -17.985613 | -17.555018 | -9.1368032 |

## s = 1.5 bohr

| h | Δn | R₀ | Δn′ | R₁ | Δn″ | R₂ | S₀ | S₂ | D |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.0e-03 | -1.26421442759e-13 | 38.847 | +3.41587815325e-10 | 15.4105 | -2.95141491698e-08 | 8.82462 | -0.12345844 | -0.12297562 | -0.58437697 |
| 2.0e-03 | -3.25434124093e-15 | 19.7474 | +2.21658576910e-11 | 26.3559 | -3.34452425824e-09 | 6.80829 | -0.10169816 | -0.11148414 | -0.60672968 |
| 1.0e-03 | -1.64798730218e-16 | 0.579268 | +8.41020829367e-13 | -0.211614 | -4.91243039302e-10 | 0.197129 | -0.16479873 | -0.13099814 | -0.36833029 |
| 5.0e-04 | -2.84494650060e-16 | — | -3.97432434185e-12 | — | -2.49198468111e-09 | — | -9.1038288 | -5.316234 | +27.84928 |

## Interpretation

- At a, the first two halvings give curvature ratios 7.82 and 7.68, with
  density ratios 31.13 and 30.64 and slope ratios 15.38 and 17.44.
  S₀ and S₂ agree closely through h = 1e-3. At that step they are −5.506
  and −5.485, respectively. The apparent curvature jump follows the
  cubic stencil error over these steps rather than a constant jump.
- At s, the first halving gives 38.85, 15.41 and 8.82. The signal is
  smaller; roundoff is already visible around h = 1e-3, especially in
  the density and slope. The last halving increases all three absolute
  jumps and reverses the slope jump's sign.
- At h = 5e-4, both boundaries are roundoff-sensitive: the inferred
  S and D drift sharply and the expected ratios break down. The two
  derivatives amplify sampling and cancellation noise by inverse powers
  of h. The four observations alone cannot isolate an exact floating-point
  crossover or exclude a smaller physical jump.

## Command

```sh
cd /Users/zerozaki07/tmp/pymuffintin-fp-nmto
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P5
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
/opt/homebrew/bin/python3 -S "$packet/q2_steps.py" | tee "$packet/q2-steps.md"
```
