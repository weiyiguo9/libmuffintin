# mt-bdmk V3-D1a: acceptance proposal and development logs (evt-0130)

**Proposals and development logs only. Nothing here is gate evidence.**
No criterion in this directory is registered in `gates.md`, no formal
numerical run has been made, and the user has not approved the criteria
(evt-0129, scope item 5). The eight-carbon first-moment candidate has
not been generated or evaluated, and no closed gate was rerun.

Copied unchanged on 2026-12-22 from
`/Users/zerozaki07/tmp/nmto-lead-archive/V3-D1a/` (local to the Mac,
outside any repository), keeping its layout:

| File | What it is |
|---|---|
| `acceptance.md` | proposed acceptance for V3-D1a: four hard checks with bounds, an image-adequacy diagnostic and other measurements without pass criteria, budget, and stopping rule; SHA-256 `a599143631ea77c93fe1a6b175f02f1e45548e9f6d90f3e2b16e3cc02c624c28` |
| `dev-serial.log` | development run, command included: 30 serial tests passed |
| `dev-mpi.log` | development run, command included: one two-rank MPI test passed |
| `boxes/protocol.md` | protocol for the 7+4 local box measurement; prepared only, neither side evaluated |
| `boxes/plan.csv` | the 22 planned rows: 7 archived "before", 4 planned "before", 11 planned "after"; SHA-256 `7606e143306f9811e73196add7d5494e837b2582c3d6a7cebfedff8083db01de` |
| `boxes/probes.npz` | the frozen probe coordinates (231,700 bytes); SHA-256 `a1444dad3290296b2aeb88add0db01b7a758547e3797aa15aa24beecb6cd00cd` |
| `boxes/freeze.py`, `boxes/freeze.log` | how the two files above were made: coordinates and archived scores only, no density evaluated |
| `boxes/measure.py` | driver for the future measurement; not run |

The code these files describe is local only: pymuffintin branch
`nmto-v3-d1a` in the fp-nmto worktree, commits `990d198` (doc 02
derivation) and `028d02e` (opt-in implementation) on `471ee96`, neither
pushed nor merged. `acceptance.md` does not pin that commit; it asks
for the reviewed commit's SHA to be recorded at the run. The two
development logs carry no revision either; they were written at
00:29:10 and 00:29:17 JST, about half a minute before commit `028d02e`
(00:29:42).

`acceptance.md` opens with "Approval and registration by the lead".
Under evt-0129 the approval that must precede a formal run is the
user's.

## Links that leave this directory

`boxes/protocol.md` was written for the archive, where the earlier
packets are siblings of `V3-D1a/`. From here:

| Link in `boxes/protocol.md` | Where the file is |
|---|---|
| `../../C1-leaves/validate.log`, `validate.py`, `transfer.py` | `../2026-12-20-nmto-seams/C1-leaves/` |
| `../../C1d/probes.csv`, `../../C1d/drivers.csv` | `../2026-12-20-nmto-seams/C1d/` |
| `../../C1c/scores.csv` | `../2026-12-20-nmto-seams/C1c/` |
| `../../C1-leaves/` for the seven `L*.npz` leaf arrays | not filed in the harness; `C1-leaves/` in the archive (see `../2026-12-20-nmto-seams/README.md`, "Left out") |

The probe coordinates of all eleven boxes are in `boxes/probes.npz`, so
the protocol itself does not need the unfiled leaf arrays; only
`boxes/freeze.py` reads them.
