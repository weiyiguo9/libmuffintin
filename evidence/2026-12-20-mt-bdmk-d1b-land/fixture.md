# Eight-carbon frozen first step on P6

The generator completed once. This is the first corrected regional-FFT
solve on the shared `tests/nmto_cubic.py::cubic_diamond_input()`, before
valence charge scaling, not an SCF convergence claim. The recipe and
archive layout are unchanged. G-BDMK-1v2 failed the leaf budget on the
previous fixture. The projection lands unaccepted at the user's request;
no gate was run on this archive.

- Production base: pymuffintin `da5b8bf222dbb6275baf5b2058c43a12f17a1121`.
- Generator and archive: `fc553e628e68c97907c14a8c121b937b04e2506c`.
- libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`, existing
  isolated release wheel with `fft-fftw`, SHA256
  `6daa5ef629a961b00568d0ae0a738dd1b50819d9bb13f7733f003a360356753f`.
- `tests/data/bdmk/diamond.npz`: 571,733 bytes; SHA256
  `f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631`.
- Replaces the pre-P6 archive from `6f2f65b` on `a11aac7`, SHA256
  `6bfe092f2d53fdf446da7a91fe0ad577f59fa5f896ccfb0cecf010d0148e9126`.

## Command (zsh)

```sh
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TBLIS_DIR="$(brew --prefix tblis)"
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/bdmk_fixture.py
```

## Generation observations

| Quantity | Previous | P6 |
| --- | ---: | ---: |
| Occupied charge (e/cell) | 32 | 31.999999999999996 |
| Regional represented charge before scaling (e/cell) | 32.18753714498008 | 32.18803439274972 |
| Lowest occupied band (Ha) | -0.359108005686767 | -0.3592153202359263 |
| Highest occupied band (Ha) | 0.21651543688365762 | 0.21636447934497557 |

P6 uses two free modes per active shell instead of sampled control counts.
The OMT constant was 0.1761994917093716 Ha; weighted RMS was
0.10914353830381349 Ha. One k point (weight 1), 192 symmetry operations.
The eight extended core profiles have 818 samples each through
6.7694752157198 bohr. The stored raw density replay at three points is
covered by the focused unit tests.

Time: 67.01 s real, 63.10 s user, 2.86 s system. See [tests.log](tests.log)
for the generator output and focused tests.
