# P3 landed — G-FPNMTO-R1, class R — DIGIT / PASS

Fast-forward 443a8b4..5087a28 on pymuffintin main:

- 5c91fa647c06581682422e801d3fce86b8baa090 perf(mto): batch periodic reference layers and energy transforms
- 5087a28ddb3b482e2dd8c7ae5ad2eb75db3f4b68 perf(mto)!: share periodic basis work across the scf run

After rebase: 21 serial tests passed (1.87 s); 10 passed on each of two ranks (5.67 s), /tmp/nmto-lead/P3/landing-tests.log.

**Formal log:** /tmp/nmto-lead/P3/gate.log. One run per rank count on 5087a28ddb3b482e2dd8c7ae5ad2eb75db3f4b68 with libmuffintin f79d2ceeb3f24bbd2961af637466254523938d76. Wheel SHA-256 51a2016a8fb374ca83af60bf53e14ad3b82eeff60edf957d2385badb86e77173. Installed extension SHA-256 8e086aa9193b650abdc00cfc0c92edc0f1c275ac9a2b2fb17ba07031d9c7c9d6. Like-rank P0 references in tests/data/nmto/*.npz at pymuffintin c65361493bb14d0d54525005c623ee9d9a3dfb86 with the same libmuffintin and environment.

Bounds: scaled Frobenius 1e-10 (floor 1e-12) for V_0, BoundaryJets, H_ref, S_ref, Hermitian Delta H_k and corrected eigenvalues, absolute E_tot 1e-9 Ha and unnormalized N_rep 1e-10 e/cell; stop on step 4 in every run. Last column is the peak Frobenius norm of the correction minus its adjoint before projection, recorded only.

| Fixture | Ranks | Peak scaled (field) | Max abs delta E_tot (Ha) | Max abs delta N_rep (e/cell) | Stop | Peak anti-Hermitian |
|---|---:|---:|---:|---:|---:|---:|
| spherical-mt | 1 | 3.2086298306e-13 (H_ref) | 4.26325641456e-14 | 6.03961325396e-14 | 4 | 2.393673888914893e-15 |
| omt | 1 | 2.59460938919e-14 (S_ref) | 2.84217094304e-14 | 7.1054273576e-15 | 4 | 0.03987413578081636 |
| spherical-mt | 2 | 3.78334504227e-13 (H_ref) | 2.84217094304e-14 | 1.59872115546e-14 | 4 | 2.3928667254321147e-15 |
| omt | 2 | 3.50691551302e-14 (S_ref) | 1.42108547152e-14 | 2.6645352591e-14 | 4 | 0.03987413578081636 |

Command in /Users/zerozaki07/tmp/pymuffintin-fp-nmto:

```sh
set -eo pipefail
{
printf 'G-FPNMTO-R1, class R. pymuffintin: '; git rev-parse HEAD
printf 'libmuffintin: '; git -C ../libmuffintin-f79d2cee rev-parse HEAD
printf 'venv: %s\n' "$PWD/../pymuffintin-fp-nmto-venv"
printf 'wheel sha256: '; shasum -a 256 ../libmuffintin-f79d2cee/target/wheels/libmuffintin-0.2.0-cp310-abi3-macosx_11_0_arm64.whl
printf 'installed extension sha256: '; shasum -a 256 ../pymuffintin-fp-nmto-venv/lib/python3.14/site-packages/libmuffintin/_native.abi3.so
printf 'Reference: c6536149 / f79d2cee, like-rank P0 archives (tests/data/nmto). Scaled <= 1e-10, |delta E_tot| <= 1e-9 Ha, |delta N_rep| <= 1e-10 e/cell. Stop on iteration 4.\n'
set -x
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P3
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
pwd
for ranks in 1 2; do
    unalias python 2>/dev/null || :
    unalias python3 2>/dev/null || :
    mpiexec -n "$ranks" /opt/homebrew/bin/python3 -S -u -m mpi4py tests/check_nmto_r1.py
done
} 2>&1 | tee /tmp/nmto-lead/P3/gate.log
```
