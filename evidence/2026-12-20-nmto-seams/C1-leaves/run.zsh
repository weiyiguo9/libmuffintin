#!/bin/zsh
set -e
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
unalias python python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
export MPI4PY_RC_THREADS=0
packet=/tmp/nmto-lead/C1-leaves
print -r -- "zsh $packet/run.zsh $* > $packet/${1:r}.log 2>&1"
git rev-parse HEAD
shasum -a 256 tests/data/bdmk/diamond.npz
date -u
set -x
if [[ "$1" = validate.py || "$1" = norm.py || "$1" = amplitudes.py ]]; then
    mpiexec -n 4 /opt/homebrew/bin/python3 -S -u "$packet/$1"
else
    /opt/homebrew/bin/python3 -S -u "$packet/$1"
fi
date -u
