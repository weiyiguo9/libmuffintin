# P4 landed — G-FPNMTO-I1, revised class A — DIGIT / PASS

Original FAIL preserved in /tmp/nmto-lead/P4/gate.log. The revised run under the 2026-12-20 user decision (harness evd-0028) is appended to the same file. The raw-versus-masked difference at 40 inverse bohr was withdrawn from scoring, not suppressed. See runner-edit.patch for the runner and documentation edit. No production edit in the revision.

Fast-forwarded pymuffintin main 506cc2a..308638e after the revised gate passed:

- 26bdfe34ea66b774171cdb3b8936cdc0c1414eee feat(mto)!: use the raw interstitial field and its physical mean
- 51233b245d0d8f75221b0c553eb4bbd63d2a5bc0 test(mto): freeze the diamond interstitial band comparison
- 937185fb20c4d53259eb508adfa1e6c5e5bce3e1 docs(mto): limit the masked replay to the last pre-upgrade solver
- 308638ee89c0d9b6a15794f8aee48a2f6f1cb755 test(mto): record masked band disagreement without scoring it

libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e, /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1. Wheel SHA-256 f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222. Installed extension SHA-256 b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2.

Focused tests: 24 serial, 10 per MPI rank on two ranks, /tmp/nmto-lead/P4/revised-tests.log. Revised gate wall time 189.35 s.

Q1: constructed masked coefficient, C = -0.375 Ha, V_0 = -0.37500000000000006 Ha, absolute difference 5.55111512313e-17 Ha (limit 1e-14). The separate native tests at 03a62cf cover the uniform-continuation identity at 1e-14 Ha and measured zero complete-versus-blocked raw discrepancy (limit 1e-11 Ha).

Q2: fixed diamond 4+4 window, like-projection reference at 40 inverse bohr. All maxima at fractional k=(0,0.5,0.5), index 2, band 1. 459 / 17933 / 82723 modes at 7 / 24 / 40 inverse bohr.

- Raw 7 error: 1.93215413005 meV, <= half the masked 7 error of 537.960216973 meV.
- Raw 24 error: 0.00109419175268 meV, <= 0.5 meV.
- Record only: masked 24 error 72.4333102632 meV; raw versus masked at 40, 118.150023582 meV.

Command from /Users/zerozaki07/tmp/pymuffintin-fp-nmto:

```sh
set -eo pipefail
{
printf '\n=== G-FPNMTO-I1 revised, class A | pymuffintin %s | user decision 2026-12-20, harness evd-0028 ===\n' "$(git rev-parse HEAD)"
printf '%s\n' 'Original FAIL retained above. Q2 criterion 3 withdrawn; raw vs masked at G_ref is record only. Q1 and Q2 criteria 1 and 2 unchanged. G=7,24,40 bohr^-1. No energy alignment.'
set -x
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P4
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
pwd
git rev-parse HEAD
git -C ../libmuffintin-03e4fc1 rev-parse HEAD
shasum -a 256 "$VIRTUAL_ENV"/wheels/*.whl "$VIRTUAL_ENV"/lib/python3.14/site-packages/libmuffintin/_native.abi3.so
/usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_i1.py
} 2>&1 | tee -a /tmp/nmto-lead/P4/gate.log
```
