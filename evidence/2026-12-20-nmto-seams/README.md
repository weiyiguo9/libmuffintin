# Route 丙 step 1: seam diagnostics (evt-0126, addendum evt-0127)

Design diagnostics only: no `src/` change, no gate, no acceptance claim.
All numbers are for the frozen eight-carbon first step of pymuffintin
`main` `1e02beb` (fixture on the continuous shell fit), by additive
attribution at frozen coefficients. None predicts a recomputed basis,
bands, charge, or tree. The derivation they support is on pymuffintin
`main` as `doc/02_periodic_nmto_seams.md` (`471ee96`).

Copied unchanged from `/tmp/nmto-lead/` (not durable), one subdirectory
per packet; start with each packet's own `README.md`.

| Subdirectory | Source | Content |
|---|---|---|
| `C1/` | `/tmp/nmto-lead/C1/` | jumps of orders 3 to 5 at $a_R$ and $s_R$ split into three sources; conditioning of the two interpolation options |
| `C1b/` | `/tmp/nmto-lead/C1b/` | origin of the radial term at $s_R$ in the native integrator; fifth jumps at the interior shell knots; four-derivative clamp experiment |
| `C1-leaves/` | `/tmp/nmto-lead/C1-leaves/` | degree-11 transfer factors for real spherical cuts, seven-leaf comparison, modeled leaf counts S0 to S4 |
| `C1c/` | `/tmp/nmto-lead/C1c/` | all 16 source removals (`response.md`), smoother-tail fits (`fit.md`), sixth-order estimate |
| `C1d/` | `/tmp/nmto-lead/C1d/` | post hoc addendum (evt-0127), written after the 16-case table of `C1c` was read: first-moment replacement at $a_R$ in the leaf model against ideal Fourier removal and a control with no hard-sphere jump; local order diagnostics at $s_R$; forecast on the seven validation leaves |

Read `C1b/README.md` with `C1/README.md`: it identifies the origin that
`C1/README.md` leaves open and supersedes that file's auxiliary
last-panel numbers (the seam measurements themselves stand).

## Left out

Copied: all Markdown, scripts, logs, and CSV tables, plus three arrays
of a few kilobytes that the filed scripts read (`C1/potential.npz`,
`C1/outer_third.npy`, `C1b/attribution.npz`). `C1d/` is complete (it
has no arrays). Not copied into this directory:

| File | Bytes | What it is |
|---|---:|---|
| `C1/traces.npz` | 117,810 | one-sided traces and jumps on the 172 directions |
| `C1b/control.npz` | 42,760 | the four normalized shell paths and clamps |
| `C1b/jets.npz` | 44,348 | one-sided derivatives at every knot and case |
| `C1-leaves/incidences.npz` | 577,348 | box–site–radius incidences at levels 4 to 6 |
| `C1-leaves/norm.npz` | 68,544 | samples behind the masked density norm |
| `C1-leaves/L4_0_1_4.npz`, `L4_1_1_13.npz`, `L4_2_1_1.npz`, `L4_3_0_0.npz`, `L5_7_3_30.npz`, `L6_13_0_0.npz`, `L6_16_0_0.npz` | 582,399 together | probes and residuals of the seven validation leaves |
| `C1/doc.diff`, `C1b/doc.diff` | 16,128 and 7,074 | drafts of `doc/02`; applied in order they give the file on pymuffintin `main` `471ee96` (blob `66d2d0a`) |

A verified full copy of `/tmp/nmto-lead/` (every packet, including the
files above and `P6/records/`) is at
`/Users/zerozaki07/tmp/nmto-lead-archive/`: local to the Mac, outside
any repository, made 2026-12-21, and checked against the source file by
file with SHA-256 (601 files once `C1d/` was added). The originals
under `/tmp/nmto-lead/` are not durable.

Every number quoted in evt-0126 and evt-0127 is printed in a filed
README, log, or CSV table; the arrays are needed only to rerun the
dependent scripts without regenerating them. `C1d/moment.py` is one of
those: it reads `C1-leaves/norm.npz` and the seven leaf arrays.

## Links that leave this directory

The packet files are unchanged, so these relative links do not resolve
here:

| Link in a packet | Where the file is |
|---|---|
| `../D1b/analysis-fix.md`, `../D1b/gate-fix.log`, `../D1b/join_and_radial.py` | `../2026-12-20-mt-bdmk-g-bdmk-1v2/` |
| `../D1b/gate.log` | `../2026-12-20-mt-bdmk-g-bdmk-1/gate.log` |
| `../P6/trial-space.md` | `../2026-12-20-fp-nmto-p6-design/trial-space.md` |
| `../P6/records/` | not filed here (the two captured fields); `P6/records/` in the archive copy named under "Left out" |
| `/Users/zerozaki07/tmp/pymuffintin-mt-bdmk/doc/01_continuous_omt_fit.md` | pymuffintin `doc/01_continuous_omt_fit.md` |
| `doc.diff`, and the arrays listed above | not filed, see "Left out" |

The links in `C1d/README.md` all resolve inside this directory.
