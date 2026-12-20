# mt-bdmk D1b landing, unaccepted (evt-0124)

Copied from `/tmp/nmto-lead/D1b-land/` (not durable). The packet was
written for the reviewed local commit `fc553e6` on `da5b8bf`, before the
wording-only amend that produced the landed `1e02beb`
(`fc553e6..1e02beb`: README, data README, and docstrings; 6 files,
25 insertions, 18 deletions; `diamond.npz` byte-identical).

- `report.md`: the packet's own `README.md`: delta from the reviewed D1b,
  focused checks, and the landing status.
- `fixture.md`: provenance, command, and output of the eight-carbon
  fixture regenerated on `da5b8bf` (sha256 `f6db3d75…0631`, 67.01 s).
- `tests.log`: commands and output of the focused checks on `fc553e6`,
  including the one hydrogen case that first failed on an unstaged input
  file and passed when rerun after staging it, and the two-rank MPI run.
- `rangediff.txt`: `a11aac7..6f2f65b` against `da5b8bf..fc553e6`.
- `stat.txt`: diffstat of `fc553e6` against `da5b8bf`.

Not copied: the packet's `stage.patch`, the binary-inclusive patch of
`fc553e6`; the landed commit is on pymuffintin `main`. No log exists here
for the post-amend rerun of `tests/test_mt_bdmk_projection.py` on
`1e02beb`.
