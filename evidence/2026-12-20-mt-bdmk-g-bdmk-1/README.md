# mt-bdmk G-BDMK-1 formal run

`gate.log` is the single formal run (preregistered header, command, full
output); `tests.log` records the fixture generation and the focused
projection tests. Both are copied from `/tmp/nmto-lead/D1b/` (not durable).

`check_bdmk_1.py` (the gate runner) and `bdmk_fixture.py` (fixture
generator) are copied verbatim from the unpushed pymuffintin `mt-bdmk`
commit `09fcac6807fb503d5749dff72c8d34e04bc7d61d`, which has no home on
`main` while `D1b` is held. The fixture `tests/data/bdmk/diamond.npz` is
not copied; its SHA-256 is in `gate.log`.

## Diagnostics after the failure (evd-0030; not a gate run, no verdict)

`diagnostics.md` reports two diagnostics on the same frozen density and
revisions: one-sided radial density jets at $a_R$ and $s_R$
(`surfaces.py`, `surfaces.log`) and the classification of the 2304
splits after the 3200-leaf stage (`flagged.py`, `flagged.log`). Both
scripts ran from `/tmp/nmto-lead/D1b/` in the `mt-bdmk` worktree.
