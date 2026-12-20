#!/bin/zsh
set -e
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
packet=/tmp/nmto-lead/C1c
print -r -- "zsh $packet/study.zsh $1 > $packet/${1:r}.log 2>&1"
set -x
unalias python python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages:/tmp/nmto-lead/C1-leaves"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
git rev-parse HEAD
date -u
/opt/homebrew/bin/python3 -S -u "$packet/$1"
date -u
