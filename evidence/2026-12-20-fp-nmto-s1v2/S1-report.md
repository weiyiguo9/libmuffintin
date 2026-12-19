# P5 not pushed — G-FPNMTO-S1, revised class A — DIGIT / FAIL

Exactly one inequality failed: |Delta n''(a)| = 2.05677312e-08 bohr^-5 exceeds 1e-08 bohr^-5. No rerun or diagnostic. The 2026-12-20 user decision made Q3 a record against native-knot P4 only. The runner change was folded into db71d71; runner-edit.patch contains the runner and README edit. The original and revised preregistrations and the single formal run are in /tmp/nmto-lead/P5/gate.log.

Local fp-nmto commits on landed P4 308638ee89c0d9b6a15794f8aee48a2f6f1cb755:

- cc34813072c0d1440741ef6c4679ec1d7d0fa02b feat(mto)!: match quintic omt tails and radial waves at the boundary
- db71d7169de93b484cd8f07f8ee45d2ae96b9f1f test(mto): check quintic shell fits and density continuity
- ba713dd607e05734d9d39392c7dea48e90a17814 feat(regional): sample clamped quintic radial channels
- 57363f65f6e316633dbfdc850ed5d7fb74fb28f9 test(mto): retire the masked nmto replay and trajectories

libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e, /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1. Wheel SHA-256 f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222. Installed extension SHA-256 b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2.

Focused tests: 53 serial, 11 per MPI rank on two ranks, /tmp/nmto-lead/P5/revised-tests.log. Native P4 reference 4.24 s; P5 comparison 3.96 s.

Q1 PASS. Interior maximum 3.87908393471e-09 Ha (limit 1e-08 Ha). Signed endpoint residuals for j=0,1,2 at a: -1.66533454e-16, 1.66533454e-16, 6.37156994e-13. All three at s: 0. Bounds 1e-13, 1e-12, 1e-10.

Q2 FAIL. Unmodified three-node Schrödinger probe, h=1e-3 bohr, five-point one-sided stencils. Signed outer-minus-inner jumps relative to zero:

| Radius (bohr) | n (bohr^-3) | n' (bohr^-4) | n'' (bohr^-5) |
|---|---:|---:|---:|
| a = 1.0 | -5.50601231e-15 | 5.20677598e-12 | -2.05677312e-08 |
| s = 1.5 | -1.64798730e-16 | 8.41020829e-13 | -4.91243039e-10 |
| Absolute bound | 1e-13 | 1e-10 | 1e-08 |

Q3, record only: first OMT step, P4 -40.85341773386988 Ha/atom, P5 -40.86594368477884 Ha/atom, absolute difference 0.012525950909 Ha/atom. The unmodified P4 source came from git archive of the landing commit. No fourfold reference was run.

Command from /Users/zerozaki07/tmp/pymuffintin-fp-nmto:

```sh
set -eo pipefail
{
set -x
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
pwd
git rev-parse HEAD
git -C ../libmuffintin-03e4fc1 rev-parse HEAD
shasum -a 256 "$VIRTUAL_ENV"/wheels/*.whl "$VIRTUAL_ENV"/lib/python3.14/site-packages/libmuffintin/_native.abi3.so
mkdir "$packet/p4-source"
git archive 308638ee89c0d9b6a15794f8aee48a2f6f1cb755 src | tar -xf - -C "$packet/p4-source"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
PYTHONPATH="$packet/p4-source/src:$VIRTUAL_ENV/lib/python3.14/site-packages" /usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_s1.py --write-p4-reference "$packet/p4-energy.txt"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_s1.py --compare "$packet/p4-energy.txt"
} 2>&1 | tee -a /tmp/nmto-lead/P5/gate.log
```
