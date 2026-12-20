# C1c · Removing four sources separately

**The biggest single modeled saving comes from removing the representation
term at a.** From the current density this takes 15,072 → 9,472 leaves under
the peak policy, or 12,832 → 10,144 under the integral policy. Both counts
are sensitive to one orbit, and the 9,472-leaf design still has relative
L2 of 1.060e-7. This is a ranking of frozen source deletions, not evidence
that one code change realizes the deletion.

### All 16 combinations

**1 removes, 0 retains.** The four positions are representation at a,
representation at s, potential at a, potential at s. Representation means
Fourier plus radial, **including order five**. Keep the three-node basis
in every row. Each policy has its own final tree. Peak and relative L2
columns are **in units of 1e-7** (peak in e/bohr³, relative L2 dimensionless).
Counts are for eight atoms, including the 3,200 base, 896 nuclear increment
and periodic 2:1 closure. A dagger marks a count-sensitive decision within
5% of the applicable threshold; see below. Policies are not joint constraints.

| Remove Ra Rs Pa Ps | Peak: leaves | Peak | Rel. L2 | Global L2: leaves | Peak | Rel. L2 |
|---|---:|---:|---:|---:|---:|---:|
| 0000 | 15,072 | 1.446 | 0.678 | 12,832 | 3.195 | 0.912 |
| 0001 | 15,072 | 1.629 | 0.726 | 12,832 | 3.191 | 0.926 |
| 0010 | 14,848† | 1.819 | 0.662 | 12,832 | 2.500 | 0.871 |
| 0011 | 15,072 | 1.629 | 0.705 | 12,832 | 2.496 | 0.886 |
| 0100 | 16,416† | 1.746 | 0.697 | 15,072† | 3.198 | 0.814 |
| 0101 | 15,072 | 1.317 | 0.357 | 11,488 | 3.194 | 0.588 |
| 0110 | 16,192 | 1.746 | 0.687 | 13,728† | 2.914 | 0.976 |
| 0111 | 14,848 | 1.745 | 0.312 | 10,144 | 2.914 | 0.783 |
| 1000 | 9,472† | 1.857 | 1.060 | 10,144† | 2.667 | 0.927 |
| 1001 | 9,472† | 1.839 | 1.079 | 10,144† | 1.629 | 0.958 |
| 1010 | 8,128 | 1.478 | 0.772 | 6,784 | 2.092 | 0.805 |
| 1011 | 8,128 | 1.629 | 0.798 | 6,784 | 2.453 | 0.858 |
| 1100 | 12,832† | 1.746 | 0.834 | 12,384† | 1.878 | 0.851 |
| 1101 | 6,112 | 1.746 | 0.900 | 6,112 | 1.746 | 0.900 |
| 1110 | 10,816† | 1.746 | 0.643 | 7,680† | 3.324 | 0.997 |
| 1111 | 4,096 | 0.000216 | 0.000085 | 4,096 | 0.000216 | 0.000085 |

The effect of s depends on what remains. Removing its potential term alone
does not change either count. Removing its representation alone **increases**
the counts by 1,344 / 2,240: the lower-order residuals had partly cancelled
the fifth. Once both representation terms are removed, deleting the s
potential instead saves 6,720 / 6,272 leaves (1100 → 1101). Removing both
a terms while keeping s intact (1010) is a different low-count option;
its L2 design still has a peak above the historical scale.

The additive partition holds the basis coefficients and common density
traces fixed. At a only the **total** fifth jump is measured; changing the
inner-well convention moves equal and opposite pieces between Pa and Ra.
Deleting both avoids that particular ambiguity. Removing Ra is not the
same as adding one resolvent moment. The two-seam map omits the interior
shell knots and higher terms; no new well, orbitals or charges were
computed. The [original comparison](../C1-leaves/README.md#fixed-single-leaf-comparison)
found up to a factor 1.40 discrepancy on seven current leaf norms and a
much larger pointwise miss. Five percent is a decision annotation, not
a model uncertainty bound.

### Near decisions

For peak, compare each retained or directly marked orbit peak with
1.85894416e-7, omitting marks forced anyway by closure. For L2, only the
**global** relative norm has a threshold: 1e-7. Identify the last orbit
when the norm immediately before it is within 5% above target, or the
next greedy orbit when the final norm is within 5% below. The delta is
the marginal leaf cost of reversing that local decision, inclusive of
balance at that point, not a rerun with a changed target. All are L4.

| Code | Peak orbit, ratio to scale, Δ leaves | L2 orbit, ratio to target, Δ leaves |
|---|---|---|
| 0010 | (1,1,1) kept, 0.9786, +224 | |
| 0100 | (1,1,1) split, 1.0195, −224 | (0,1,4) last, 1.0263, −1,344 |
| 0110 | | (0,1,13) next, 0.9759, +1,344 |
| 1000 | (1,1,2) kept, 0.9991, +672 | (0,1,12) last, 1.0439, −1,344 |
| 1001 | (1,1,2) kept, 0.9892, +672 | (0,2,5) next, 0.9579, +896 |
| 1100 | (0,1,12) split, 1.0101, −1,344 | (0,1,2) last, 1.0183, −1,344 |
| 1110 | (0,1,12) split, 1.0100, −1,344 | (0,1,4) next, 0.9972, +1,344 |

### Spherical transfer distribution: order six

Extension of the [orders 3–5 table](../C1-leaves/README.md#distributions).
For the unit term $(r-R)_+^6/720$, the centred plane **centre** residual
is zero by parity. Use its peak and its physical volume L2 as the two
denominators: 2.14781e-12 and 3.60583e-13 at L4, 3.35595e-14 and
1.99196e-15 at L5. Each triple is median / p90 / maximum over actual
box–site incidences. Norms below are per unit jump, atomic units.

| Level | R | Incidences | Peak / plane | L2 / plane | Max peak | Max L2 | Worst offsets, peak ; L2 |
|---|---|---:|---|---|---:|---:|---|
| 4 | a | 1,792 | .468 / 1.079 / 1.079 | .130 / .496 / .496 | 2.3164e-12 | 1.7898e-13 | (0,0,3) ; (0,0,3) |
| 4 | s | 2,752 | .302 / .858 / .858 | .085 / .293 / .395 | 1.8422e-12 | 1.4238e-13 | (0,2,3) ; (1,1,3) |
| 5 | a | 6,592 | .299 / 1.660 / 1.926 | .094 / .636 / 1.207 | 6.4647e-14 | 2.4043e-15 | (0,0,6) ; (0,0,6) |
| 5 | s | 10,624 | .492 / 1.183 / 1.183 | .088 / .530 / .713 | 3.9703e-14 | 1.4200e-15 | (1,2,7) ; (0,0,8) |

### Files and reproduction

[Protocol](protocol.md) · [response.csv](response.csv) (both policies,
components, per-atom counts and level populations) · [edges.csv](edges.csv)
· [marks.csv](marks.csv) · [scores.csv](scores.csv) ·
[factors6.csv](factors6.csv) (same IDs as [incidences.npz](../C1-leaves/incidences.npz)).

[response.py](response.py) imports the previous signed-sum residual and
policy routines, retaining identical orbit scores and the previous
0000/1100/1101 designs. Peak splits occur in waves; the integral policy
greedily maximizes squared-error reduction per additional balanced leaf,
not a proof of minimum cost. The seam-only norm budget uses the original
masked density denominator 2.46786. [sixth.py](sixth.py) uses the previous
37³ peak grid with bounded local optimization and GL48³ physical L2.
Commands in [response.log](response.log) and [sixth.log](sixth.log),
from the worktree at 1e02beb:

```sh
zsh /tmp/nmto-lead/C1c/study.zsh sixth.py > /tmp/nmto-lead/C1c/sixth.log 2>&1
zsh /tmp/nmto-lead/C1c/study.zsh response.py > /tmp/nmto-lead/C1c/response.log 2>&1
```
