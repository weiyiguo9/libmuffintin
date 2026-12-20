# D1b landing review — unaccepted projection

Local only: `mt-bdmk` at `fc553e628e68c97907c14a8c121b937b04e2506c`, directly on
`da5b8bf222dbb6275baf5b2058c43a12f17a1121`. Awaiting review before push.

**G-BDMK-1v2 remains FAIL (evd-0034).** On the previous fixture the next
partition after 3,200 leaves required 8,352, above the 4,096-leaf budget.
The user instructed that the octree projection land unaccepted. No gate
was run on the regenerated P6 fixture. There is no replacement result.

## Delta from the reviewed D1b

- Rebased `a79e626`, `2ea3b82`, `6f2f65b` onto P6 and folded them into
  one feature commit. Only the current archive and serializer land, not
  superseded binaries or intermediate versions tied to older radial APIs.
- No change to the projection algorithm, evaluator contract, density
  matrices, input, or serialization format. P6 constructs fit moments
  upstream. The generator no longer intercepts the correction call to
  read the removed sampled-control diagnostic. It reports the fixed
  `SHELL_FREE_MODES` and the reference constant and RMS from the step.
- Replaced the frozen first corrected regional-FFT state using the same
  eight-carbon recipe. See [fixture.md](fixture.md) for provenance, output
  and the exact command.
- Documented the failure and the landing decision in the README, fixture
  notes and module docstrings. The standalone checker differs from the
  reviewed one only in its docstring. No bounds or scoring logic changed.
  Pytest checks replay, symmetry and quadrature geometry, not acceptance.

## Focused checks

37 serial tests passed across MT-BDMK, diamond, full potential, SCF
input, OMT and the hydrogen checkpoint. All 5 MPI tests passed on each
of two ranks. No full suite or acceptance run.

The hydrogen and MPI test files use a fixed sibling checkout path. The
log shows unchanged copies run in a temporary layout with fixture files
from the detached native revision, not the shared checkout. The first
serial invocation passed 36 tests but lacked `hydrogen_nmto_input.toml`
for one case. After copying that input, only that case was repeated and
passed. MPI ran once. The temporary layout was removed.

[tests.log](tests.log) contains commands and output, including the staging
error. [rangediff.txt](rangediff.txt) compares `a11aac7..6f2f65b` with
`da5b8bf..fc553e6`. [stage.patch](stage.patch) is the full binary-inclusive
patch against P6; [stat.txt](stat.txt) is its file summary.
