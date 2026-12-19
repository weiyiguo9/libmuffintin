# P0 to R1 native environment

Worktrees (created from /Users/zerozaki07/tmp/pymuffintin):

```sh
git worktree add -b fp-nmto ../pymuffintin-fp-nmto origin/main
git -C ../libmuffintin worktree add --detach ../libmuffintin-f79d2cee f79d2ceeb3f24bbd2961af637466254523938d76
```

Use /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv read-only until R1.
The editable pymuffintin install points to fp-nmto. Set PYTHONPATH with
your own worktree's src first to override it. The system Python launcher
does not select this venv through __PYVENV_LAUNCHER__ on this machine;
use the explicit path as in the successful import and baseline commands:

```sh
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
/opt/homebrew/bin/python3 -S -c 'import libmuffintin, pymuffintin; print(libmuffintin.__file__, pymuffintin.__file__)'
```

- build.log: exact build and install commands and output, tool versions,
  installed module hash and import paths. Locked release build with
  CARGO_BUILD_JOBS=4, rustc 1.97.1, maturin 1.16.0. The local wheel
  links Homebrew libraries; it is not a portable redistributable.
- fft-fftw is the Python binding's only exposed feature and is selected
  by python/pyproject.toml. It forwards the dense FFT implementation to
  the runtime. NMTO distributes native array blocks via mpi4py; the
  runtime's optional native MPI feature is for HF exchange, not NMTO.
- shared-freeze.txt, deps.txt, freeze.txt: uv pip freeze of the shared
  environment, its non-editable pins, and the dedicated environment.
  The two project installs are deliberately replaced, not reused.
- Installed _native.abi3.so SHA-256:
  8e086aa9193b650abdc00cfc0c92edc0f1c275ac9a2b2fb17ba07031d9c7c9d6.
  The September module at the start of preflight.log was rejected before
  capture and was not rebuilt or reinstalled.
