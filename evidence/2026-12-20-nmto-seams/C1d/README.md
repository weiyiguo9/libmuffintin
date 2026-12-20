# C1d · First-energy-moment addendum

**Added after reading the [C1c 16-case table](../C1c/response.md).**
This is a separate, post hoc design diagnostic, not a preregistered test
or a gate. No C1c row was changed. The first-moment replacement at the
hard sphere gives **8,128 leaves with peak marking and 6,784 with the
global L2 budget**. Those are 6,944 and 6,048 fewer than current,
respectively. Ideal removal of the Fourier split gives the same counts
and the same orbits.

## New rows alongside the two original references

Eight-carbon totals; parentheses give leaves per atom. Both error columns
for each policy refer to **that policy's final tree**, in units of 1e-7
(peak in e/bohr³, relative L2 dimensionless). The peak scale is 1.85894
in these units; the integral target is 1. The policies are independent:
**the 6,784-leaf tree would still exceed the peak scale.**

| Frozen change at a; s unchanged | Peak leaves (/atom) | Peak | Rel. L2 | L2 leaves (/atom) | Peak | Rel. L2 |
|---|---:|---:|---:|---:|---:|---:|
| C1c 0000 · current | 15,072 (1,884) | 1.4461 | 0.67769 | 12,832 (1,604) | 3.1950 | 0.91181 |
| **M · first moment** | **8,128 (1,016)** | **1.4781** | **0.88220** | **6,784 (848)** | **2.2959** | **0.92141** |
| I · ideal Fourier removal, radial residual kept | 8,128 (1,016) | 1.4780 | 0.88177 | 6,784 (848) | 2.2955 | 0.92096 |
| C1c 1000 · remove Fourier and radial residual | 9,472 (1,184)† | 1.8574 | 1.05961 | 10,144 (1,268)† | 2.6669 | 0.92719 |
| S · attribution control: remove every hard jump, leaving s alone | 8,128 (1,016) | 1.4780 | 0.77172 | 6,784 (848) | 2.0924 | 0.80478 |

† C1c's 5% indicator: the kept peak orbit was at 0.99915 of its scale
and the L2 state before the last split at 1.04395 of target. None of
the new rows is within 5% at the marking boundary. That is not an error
bar for the model. S is the only extra control; unlike 1000 it also
removes the hard potential and basis terms, to isolate what s requires.

### Why the narrower correction gives fewer leaves

Use [#7's direction-resolved density map](../C1/README.md#using-the-map),
including the mixed products in the original Fourier contribution.
The archived representation column by itself cannot supply the required
split. The map returned the first-moment replacement for each of the
224 hard incidences on representative boxes. No constant amplitude or
three-ray interpolation was used. At a the Fourier contribution at
orders 3 and 4 is zero in both new rows. At order five:

| Quantity at a | Sampled signed range, e/bohr⁸ |
|---|---:|
| I = radial residual + basis + potential | +585.086 to +894.130 |
| First-moment Fourier replacement alone | +1.211 to +1.871 |
| M = I + first-moment replacement | +586.297 to +896.002 |
| C1c 1000 = basis + potential | approximately +1,654 to +2,523 |

The replacement **substitutes for** the entire old Fourier contribution;
it is not added to the old total. The negative radial residual cancels
much of the positive potential term. Removing it as well loses that
cancellation. This is why 1000 is a poor proxy for M. The radial/potential
partition at a depends on the inner-well convention, but **their sum**
is retained in both M and I. The small M–I difference does not show that
their recalculated basis matrices would be interchangeable.

## What still splits after the first moment?

The S control selects exactly the same orbits as M, in the same order.
On the 4,096-leaf base plus nuclear chains, the hard fifth term alone has
peak 1.189e-7 and relative L2 4.671e-8. The outer seam alone gives
5.696e-7 and 1.498e-7. Thus **no surface split is incremental to a's
remaining fifth term** under either policy, even though a contributes
error in the mixed boxes. This is a counterfactual comparison, not a
classification by box intersection.

| M policy | L3 → L4 split boxes | L4 → L5 split boxes | L5 → L6 surface splits | Net surface leaves | Balance-only leaves |
|---|---:|---:|---:|---:|---:|
| Peak | 96 | 480 | 0 | +4,032 | 0 |
| Global L2 | 96 | 288 | 0 | +2,688 | 0 |

Each split adds seven net leaves. Both start from 3,200 historical
base leaves plus 896 nuclear increments. The L3 orbit is directly marked,
not counted a second time for 2:1 balance. Final L3/L4/L5/L6 populations:
32/3,296/4,288/512 and 32/3,488/2,752/512 respectively.

**Order five at s is the largest isolated term, but not the only
driver.** The table gives orbit peaks in units of 1e-7. In the last
three columns remove just one order of s from M on that box, recombining
the signed residuals **before** maximizing. These are local diagnostics,
not three further tree policies.

| Level, representative | Boxes | Policy marking it | M | s alone | s5 alone | M−s3 | M−s4 | M−s5 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| L3 (0,0,5) | 96 | Both | 5.696 | 5.696 | 8.167 | 6.904 | 7.122 | 2.592 |
| L4 (0,1,2) | 192 | Peak | 2.296 | 2.092 | 3.146 | 3.257 | 1.654 | 2.369 |
| L4 (0,1,3) | 192 | Both | 3.608 | 3.608 | 4.010 | 4.496 | 1.806 | 3.491 |
| L4 (0,2,2) | 96 | Both | 2.488 | 2.361 | 2.745 | 3.447 | 1.583 | 2.380 |

Removing s4 locally drops **all three marked L4 orbits** below the peak
scale. Removing s5 alone drops none below it; removing s3 increases all
four peaks. This does not imply that removing s4 globally would produce
no new marks elsewhere. For the L2 policy, the greedy order is (0,0,5),
(0,2,2), (0,1,3); relative L2 goes from 1.5695 to 1.3991 to 1.2172 to
0.9214 in units of 1e-7. Assigning each cross term equally to its two
components, the net squared-error reduction is **+1.1% a5, −12.0% s3,
+10.3% s4, +100.6% s5**. Negative shares and shares above 100% are
possible because the orders interfere. For each component i the share
uses the parent-minus-children change of the volume inner product of
its residual with the total residual, weighted by orbit multiplicity.

## What the seven probes can tell the lead

These are forecasts on the **same saved interior probes**, not new
direct measurements. The first column of errors is the archived direct
result on the unchanged fixture. The next two are model-to-model
comparisons: keep the original validation's local s amplitudes and use
the per-direction M jump at a. Peaks below are in 1e-7 e/bohr³.

| Level, box | Current direct | Current model | M model | Interpretation |
|---|---:|---:|---:|---|
| L4 (2,1,1), old 35 | 5.063 | 5.312 | 0.753 | Two hard cuts plus one outer cut |
| L4 (3,0,0), old 36 | 7.902 | 5.642 | 1.075 | Spans the full shell; residual mainly a5 |
| L4 (1,1,13) | 3.926 | 3.517 | 0.390 | Isolated hard cut |
| L4 (0,1,4) | 1.812 | 1.424 | 1.424 | Outer cuts only |
| L5 (7,3,30) | 0.1264 | 0.1082 | 0.1082 | Outer cut only |
| L6 (13,0,0) | 0.0810 | 0.0820 | 0.000672 | Isolated hard cut |
| L6 (16,0,0) | 0.0243 | 0.0216 | 0.0216 | Outer cut only |

Expect a pronounced reduction on hard-cut leaves and little change on
the three s-only controls **if** the frozen approximation holds. None of
the seven boxes represents a surviving split orbit. They can test the
local benefit, not validate the residual count. In particular the
model already underpredicted both norms on old 36 by a factor of 1.40.
The 15 interior quintic knots, smooth remainders and angular variation
are not in this estimate. The C1c comparison did not validate the L3
outer cap or the post-fix density. The actual first-moment change also
moves the boundary matrix, its energy derivative, slopes and NMTO
coefficients; only a consistent calculation can settle the real change.

## Reproduction

Same pymuffintin worktree at `1e02beb`; the later documentation-only
`471ee96` supplies doc 02 §§1.2–1.4, read without switching revisions.
The #7 map, potential array and fixture SHA-256 digests match the
[original log](../C1-leaves/amplitudes.log). Use the original
[signed transfer and policy code](../C1-leaves/counts.py), fixed site,
direction and orbit rows, masked norm 2.4678603764, and unchanged
periodic closure. Reuse C1c's unchanged s-only scores. The two old
reference rows are copied from [response.csv](../C1c/response.csv).
No new density sampling, gate, repository change, commit or push.

[Script](moment.py) · [exact command and log](moment.log) ·
[rows](rows.csv) · [hard jumps](hard.csv) · [split order](marks.csv) ·
[local order diagnostics](drivers.csv) · [seven probe peaks and L2](probes.csv).

```sh
cd /Users/zerozaki07/tmp/pymuffintin-mt-bdmk
unalias python python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-mt-bdmk-venv
export PYTHONPATH="$PWD/tests:$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages:/tmp/nmto-lead/C1-leaves"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPI4PY_RC_THREADS=0
export TBLIS_DIR="$(brew --prefix tblis)"
/opt/homebrew/bin/python3 -S -u /tmp/nmto-lead/C1d/moment.py
```
