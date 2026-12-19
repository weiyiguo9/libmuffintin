# mt-bdmk D0 closing packet

Copied from the review packet `/tmp/nmto-lead/D0c/` (not durable) for
pymuffintin `b026b777e9db798f402c7114938d1ad651dc843b`
(`feat(coulomb)!: solve on source leaves with separable tails`), run in the
`mt-bdmk` worktree with the shared pymuffintin `.venv` packages.

- `tests.log`: `pytest -q -s tests/test_*dmk*.py` (34 passed) with the
  per-tolerance error lines, the `benchmarks/benchmark_dmk_tree.py` 512-node
  timings at 1e-8 and 1e-10, and the diamond periodic smoke command.
- `scale.log`: periodic same-tree solves at `p = 12`, tolerance 1e-7, levels
  3 and 4 (512 and 4096 leaves), single-threaded, with phase timers and
  peak RSS.
- `benchmark_dmk_tree_scale.py`: the timer-instrumented variant of
  `benchmarks/benchmark_dmk_tree.py` that produced `scale.log`; it has no
  home on `main`.

Not copied: `stage.patch`, `stat.txt`, the decompressed `diamond.toml`
(from `tests/data/nmto/diamond.toml.gz` on `main`), and the smoke output
`diamond-smoke.npz`.
