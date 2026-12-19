# Native environment for P4

- Dedicated venv: /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
- Existing clean detached source: /Users/zerozaki07/tmp/libmuffintin-03e4fc1 at 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e. The source and its already prepared .local-deps/tblis-rs (daa44915913eb125cd4a0f5dae3e1515aa0229cf) were reused read-only. No cargo, rustc or maturin job was running at build start.
- Separate CARGO_TARGET_DIR and wheels directory under the new venv; neither the other workstream's target nor its wheel was used. No install into the shared venv or the R1 venv.
- CPython 3.14.7, uv 0.9.15, rustc 1.97.1 (8bab26f4f), maturin 1.16.0. Release with --locked, CARGO_BUILD_JOBS=4. fft-fftw is selected by the binding's python/pyproject.toml for dense regional FFTs. MPI is via mpi4py at the Python block level, not a second native parallel layer. TBLIS and FFTW use Homebrew. This local wheel requires the external libraries reported in build.log.
- deps.txt copies exactly the P0 noneditable dependency pins; freeze.txt is the new uv pip freeze. NumPy 2.5.2, SciPy 1.18.1, mpi4py 4.1.2 and FINUFFT 2.5.1 match P0. The import paths and exact commands with output are in build.log.
- Wheel libmuffintin-0.2.0-cp310-abi3-macosx_11_0_arm64.whl SHA-256: f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222.
- Installed libmuffintin/_native.abi3.so SHA-256: b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2.

Exact initial build from /Users/zerozaki07/tmp/pymuffintin-fp-nmto (zsh):

```zsh
set -eo pipefail
packet=/tmp/nmto-lead/P4
mkdir -p "$packet"
{
set -x
repo="$PWD"
src="$PWD:h/libmuffintin-03e4fc1"
venv="$PWD:h/pymuffintin-fp-nmto-venv-03e4fc1"
export CARGO_TARGET_DIR="$venv/cargo-target"
git -C "$src" rev-parse HEAD
test "$(git -C "$src" rev-parse HEAD)" = 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e
git -C "$src" status --porcelain
git -C "$src/.local-deps/tblis-rs" rev-parse HEAD
pgrep -xl 'cargo|rustc|maturin' || :
uv --version
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uv venv --python /opt/homebrew/bin/python3 "$venv"
cp /tmp/nmto-lead/P0/deps.txt "$packet/deps.txt"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uv pip install --python "$venv/bin/python3" --no-deps -r "$packet/deps.txt"
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uv pip install --python "$venv/bin/python3" --no-deps -e "$repo"
cd "$src/python"
export TBLIS_DIR="$(brew --prefix tblis)"
export RUSTFLAGS="-L native=$(brew --prefix fftw)/lib"
export CARGO_BUILD_JOBS=4
rustc -Vv
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uvx --from 'maturin==1.16.0' maturin --version
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uvx --from 'maturin==1.16.0' maturin build --locked --release --features fft-fftw --interpreter "$venv/bin/python3" --out "$venv/wheels"
shasum -a 256 "$venv"/wheels/*.whl
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uv pip install --python "$venv/bin/python3" --no-deps "$venv"/wheels/*.whl
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
uv pip freeze --python "$venv/bin/python3" | tee "$packet/freeze.txt"
shasum -a 256 "$venv/lib/python3.14/site-packages/libmuffintin/_native.abi3.so"
cd "$repo"
git rev-parse HEAD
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
/opt/homebrew/bin/python3 -S -c 'import sys,libmuffintin,libmuffintin._native as native,pymuffintin,numpy,scipy,mpi4py,finufft; print(sys.version); print(libmuffintin.__file__); print(native.__file__); print(pymuffintin.__file__); print([(p.__name__, p.__version__) for p in (numpy,scipy,mpi4py,finufft)])'
} 2>&1 | tee "$packet/build.log"
```
