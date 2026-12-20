# C1: how a spherical density seam transfers to a Chebyshev leaf

Design diagnostic only. Worktree `pymuffintin-mt-bdmk`, branch
`bdmk-seam-leaves`, `origin/main` at `1e02beb`. The frozen input is the
unscaled first corrected step, not a converged density. Nothing in the
repository or harness was changed. No gate or adaptive projection ran;
G-BDMK-1v2 remains FAIL on the earlier input, with no replacement gate.

**The largest modeled saving after removing representation defects is
from the outer potential term, not the three-node basis kink.** Removing
the representation contribution alone saves 2,240 leaves under a local
peak policy, but just 448 under a global L2 policy. Those are conditional
counts, not measured changes to an NMTO solve. On seven fixed current
leaves, predicted/direct ratios were 0.714–1.049 for sampled peaks and
0.714–1.013 for physical L2. The counts are more sensitive than those
ratios might suggest.

## Estimates for the eight-carbon cell

**Read these as two-seam estimates, not forecasts of a refit.** The
source split is additive at frozen coefficients. At a, only the total
fifth jump is measured; its allocation between potential and radial
residual depends on the inner-well convention. The map omits the
quintic spline's internal shell knots. S4 therefore means no modeled
seam error, not a smooth real shell.

Every row starts with **3,200 base leaves (400/atom)** and adds
**896 nuclear leaves (112/atom)**. All increments are net leaves, seven
per split. Each count pair is **cell / atom**. Surface includes the
balance-only increment shown separately; do not add it again. The final
column is the cell saving relative to the 23,136-leaf geometric design.

| Policy | Scenario | Surface incl. balance | Of which balance only | Total | Saved vs geometry |
|---|---|---:|---:|---:|---:|
| Geometric | All cuts through L5 | 19,040 / 2,380 | 224 / 28 | 23,136 / 2,892 | 0 |
| Peak | S0 current | 10,976 / 1,372 | 0 / 0 | **15,072 / 1,884** | 8,064 |
| Peak | S1 no representation defects | 8,736 / 1,092 | 0 / 0 | **12,832 / 1,604** | 10,304 |
| Peak | S2 S1 without basis kink | 8,736 / 1,092 | 0 / 0 | **12,832 / 1,604** | 10,304 |
| Peak | S3 S1 without potential term at s | 2,016 / 252 | 672 / 84 | **6,112 / 764** | 17,024 |
| Peak | S4 no modeled jumps | 0 / 0 | 0 / 0 | **4,096 / 512** | 19,040 |
| Global L2 | S0 | 8,736 / 1,092 | 672 / 84 | **12,832 / 1,604** | 10,304 |
| Global L2 | S1 | 8,288 / 1,036 | 224 / 28 | **12,384 / 1,548** | 10,752 |
| Global L2 | S2 | 8,288 / 1,036 | 224 / 28 | **12,384 / 1,548** | 10,752 |
| Global L2 | S3 | 2,016 / 252 | 672 / 84 | **6,112 / 764** | 17,024 |
| Global L2 | S4 | 0 / 0 | 0 / 0 | **4,096 / 512** | 19,040 |

The trade-off is visible in the model errors on the resulting leaves.
The S0 global-L2 design leaves a peak of 3.20e-7. Conversely the peak
design spends only about 68% of the S0 L2 amplitude budget. Here the
peak designs also fit the modeled L2 budget, not because a local peak and
a global norm are equivalent.

| Scenario | Relative L2 before surface splits | Peak design: peak / relative L2 | L2 design: peak / relative L2 |
|---|---:|---:|---:|
| S0 | 3.61e-7 | 1.45e-7 / 6.78e-8 | 3.20e-7 / 9.12e-8 |
| S1 | 2.46e-7 | 1.75e-7 / 8.34e-8 | 1.88e-7 / 8.51e-8 |
| S2 | 2.46e-7 | 1.75e-7 / 8.34e-8 | 1.88e-7 / 8.51e-8 |
| S3 | 1.32e-7 | 1.75e-7 / 9.00e-8 | 1.75e-7 / 9.00e-8 |
| S4 | 0 | 0 / 0 | 0 / 0 |

### What was varied

The [#7 map](../C1/README.md#using-the-map) supplies the source terms.
[amplitudes.py](amplitudes.py) sampled `density_jumps(site, directions)`
at the same sphere-patch anchors as the validation, one set per diamond
orbit representative. [amplitudes.log](amplitudes.log) pins
[seams.py](../C1/seams.py) and `potential.npz` by SHA-256;
[jumps.csv](jumps.csv) freezes
all 563 oriented inputs, including the one remaining cut L3 orbit.
Both hashes match #7's delivered map. The original run imported from
the prepended C1 path; the driver now loads that same file explicitly
by path. No numerical rerun. The local checks below did not use this
split. The separate `moment_residual` is a replacement term, not part
of the sum or an additional source in S0.

At each radius and order the signed density jump is the sum of scaled
representation, basis and potential contributions. The latter two enter
only at order five. In [scenarios.csv](scenarios.csv) the six representation
columns multiply the separate orders at a and s; the last three multiply
the basis and the two potential terms. S1 removes **all** representation
terms, including their fifth-order part, not merely the lower two orders.
S2 also removes the basis term. S3 retains the basis and the potential
term at **a**: the question removes only the term at **s**. S4 removes all.
These are coefficient subtractions at frozen orbital traces, not a
recomputed basis, radial interpolant, potential or density matrix.

| Radius | Current J3 | Current J4 | Current J5 | Representation J5 | Basis J5 | Potential J5 |
|---|---|---|---|---|---|---|
| a | −.985 to −.637 | +3.33 to +4.95 | +559 to +865 | −1,658 to −1,095 | −.161 to −.107 | +1,654 to +2,523 |
| s | −.304 to −.122 | −24.9 to −9.21 | −3,309 to −1,251 | +130 to +151 | 0 | −3,443 to −1,381 |

Ranges are over sampled cut directions, in electrons per bohr to power
3+m. The potential term at a uses the third derivative mismatch between
the shell and the reconstructed inner well, following
[#7's convention](../C1/prepare.py). Its separation from the spline
residual is model-dependent. Removing representation defects **uncovers**
a larger fifth jump at a: two large contributions had opposite signs.
At s the order-three and order-five residuals can also cancel. For example
the modeled peak on L4 (0,1,4) increases from 1.45e-7 to 2.02e-7 in S1.
The benefit is not uniform.

For a *single isolated* L4 fifth jump the most sensitive sampled
geometries reach the historical peak scale at magnitudes about 1,025
at a and 1,532 at s, whereas the median incidences need about 2,520
and 4,880. In S3 only the two near-axis hard-cut orbits (0,0,3)
and (0,0,12) split: 192 L4 boxes plus 96 L3 balance splits.
The nominal S1-to-S2 change is tiny on this fixture, not a general
statement about the value of another energy node.

### Counting policy and uncertainties

* **Base and balance.** Keep the [recovered base](../D1b/analysis-fix.md):
  128 L3 boxes in orbits represented by (0,0,4) and (0,0,5), plus 3,072
  L4 boxes. Split all 64 nucleus-corner L4 boxes and their 64 incident
  L5 children to isolate the cusp from the 0.28 bohr mask. For every
  further split, [orbits.py](orbits.py) recursively includes the parent
  and all touching coarser neighbors (periodic faces, edges and vertices),
  counting shared splits once. Classify simultaneous direct marks as
  direct even if another would force them. The geometry row splits the
  96 L3 s cuts and all 2,592 L4 cuts; the remaining 32 L3 splits are
  balance only. No scenario here requests an L5 surface split.
* **Peak policy.** Split all current orbits whose signed-sum peak magnitude
  exceeds 1.85894e-7 e/bohr³, then consider the children, up to L6.
  This is 5e-7 times the former masked reference maximum, inferred as
  0.000919148 / 0.00247223133 from [gate-fix.log](../D1b/gate-fix.log).
  It is **not** the historical high-mode RMS marking rule, nor a measured
  maximum on the regenerated fixture. It uses an approximate whole-box
  maximum, not just the old quadrature witnesses.
* **Global L2 policy.** Sum squared physical model norms over disjoint
  current leaves, counting each orbit's multiplicity. Spend 1e-7 times
  the estimated masked density norm 2.46786, i.e. 2.468e-7 in absolute
  norm, entirely on seams. [norm.py](norm.py) estimates the denominator
  alone from 2,048 scrambled uniform cell points, seed 824, zeroing the
  five points inside 0.28 bohr, with all 192 operations. No gate quadrature.
  At each step choose the orbit with largest decrease of integrated
  squared error per added leaf including the 2:1 closure. Recompute costs
  after each choice. This is a greedy symmetric design, not the minimum.
* **Sensitivity.** Model errors are large relative to several margins.
  In S1 the 192-box orbit (0,1,12) has modeled peak 1.878e-7, about 1%
  above the scale, and costs 1,344 net leaves if marked directly.
  The S1 L2 design is at 1.018e-7 before the last 1,344-leaf step.
  Neither the modest 448-leaf L2 saving nor exact orbit membership is
  robustly resolved by the seven-leaf comparison. Even the S0 local
  maximum may be in the wrong place. No empirical correction was applied.
* **What is missing.** Only the current total jump model was compared
  with real boxes, not individual source removals, L3, or the entire
  cell. The L3 cut is a grazing outer cap and its transfer is extrapolated;
  the same L3 orbit is also forced by the near-axis hard L4 marks.
  Signed sums include interference of the modeled terms, not angular
  variation of each jump, cross-products beyond the truncated jets,
  smooth remainders, other radial knots or new defects created by a
  modified basis. Nuclear refinement is held fixed, not co-optimized
  with the hard seam. Nuclear leakage and all nonseam errors consume
  **none** of the model budget. S4 is a floor on this fixed design,
  not evidence that 4,096 leaves reproduce the real density or charge.

## Geometry, irrespective of the jump values

For each periodic box, site image and radius, test whether the radius is
between the minimum and maximum distances over the box. Each such incidence
has its **own** factor. A box can contribute several rows; the box is not
several leaves. These are candidate boxes at each resolution, not three
layers to sum. In particular, the full L4 lattice includes boxes still
inside L3 parents on the historical base.

| Level | Distinct cut boxes | Cut a | Cut s | Both radii | Multiple sites | Incidences | With 1 / 2 / 3 / 4 cuts |
|---|---:|---:|---:|---:|---:|---:|---|
| 4 | 2,592 | 1,600 | 2,272 | 1,280 | 800 | 4,544 | 1,120 / 1,088 / 288 / 96 |
| 5 | 14,016 | 6,400 | 9,760 | 2,144 | 3,200 | 17,216 | 10,816 / 3,200 / 0 / 0 |
| 6 | 62,432 | 26,560 | 39,904 | 4,032 | 5,856 | 68,288 | 56,576 / 5,856 / 0 / 0 |

The signed unit residual is interpolant minus exact for
`max(|x−site|−R,0)^m/m!` with R = 1.4 (a) or 1.75 (s) bohr.
The 12 first-kind roots along each axis give degree 11. No plane replaces
the sphere. The estimated peak uses a closed 37³ cosine grid followed by
box-constrained optimization from up to six grid-local maxima with
analytic gradients. The physical L2 norm is the square root of the
volume integral of the squared residual (tensor GL48); it is not the
box RMS. These are estimates, not enclosures; in particular tiny grazing
caps can be poorly resolved in volume.

### Distributions

Entries are **median / 90th percentile / maximum**, weighted by the
actual number of incidences, relative to the *same norm* for a centred,
axis-normal plane. For orders 3 and 5 the planar maximum equals the
absolute centre value; order 4 has zero centre value by parity, so a
centre ratio would be undefined. For the plane, L2 uses a split
quadrature at the join. The last column gives the largest absolute
single-cut peak per unit jump in atomic units.

| Level | Radius | Order | Peak / planar peak | L2 / planar L2 | Max peak |
|---|---|---:|---|---|---:|
| 4 | a | 3 | .449 / .626 / .626 | .208 / .451 / .451 | 7.49e-7 |
| 4 | a | 4 | .793 / 1.488 / 1.488 | .205 / .562 / .562 | 1.12e-8 |
| 4 | a | 5 | .268 / .659 / .659 | .109 / .310 / .310 | 1.81e-10 |
| 4 | s | 3 | .323 / .627 / .627 | .149 / .351 / .459 | 7.51e-7 |
| 4 | s | 4 | .613 / 1.190 / 1.190 | .118 / .383 / .507 | 8.94e-9 |
| 4 | s | 5 | .138 / .441 / .441 | .056 / .220 / .299 | 1.21e-10 |
| 5 | a | 3 | .348 / .915 / .937 | .172 / .548 / .816 | 1.40e-7 |
| 5 | a | 4 | .675 / 1.839 / 2.018 | .170 / .670 / 1.075 | 9.47e-10 |
| 5 | a | 5 | .186 / .879 / .895 | .087 / .421 / .712 | 7.70e-12 |
| 5 | s | 3 | .449 / .737 / .749 | .182 / .523 / .591 | 1.12e-7 |
| 5 | s | 4 | .848 / 1.457 / 1.528 | .174 / .609 / .730 | 7.18e-10 |
| 5 | s | 5 | .268 / .600 / .602 | .083 / .379 / .438 | 5.18e-12 |
| 6 | a | 3 | .407 / .765 / .844 | .145 / .486 / .696 | 1.58e-8 |
| 6 | a | 4 | .672 / 1.293 / 1.687 | .135 / .543 / .851 | 4.95e-11 |
| 6 | a | 5 | .208 / .633 / .737 | .075 / .327 / .566 | 1.98e-13 |
| 6 | s | 3 | .416 / .785 / .979 | .178 / .490 / .872 | 1.83e-8 |
| 6 | s | 4 | .698 / 1.561 / 2.079 | .161 / .572 / 1.165 | 6.10e-11 |
| 6 | s | 5 | .242 / .687 / .966 | .084 / .339 / .825 | 2.59e-13 |

At L4 the planar peaks for orders 3/4/5 are 1.1971e-6, 7.5132e-9,
2.7503e-10; planar L2 norms are 1.0089e-7, 1.2310e-9, 3.0433e-11.
They scale as h to power m and m+3/2 respectively. The fifth-order
centre number is not a bound. For these discrete single cuts all
observed fifth-order maxima are smaller. The fourth-order peak can be
over twice the planar peak.

The worst L4 hard cut for all orders is (0,0,3), in reflected and
sorted box widths from the site. Its centre is **outside** by 0.248 h;
the largest component of the centre ray is 0.980. For s the peak is
worst on the more oblique (0,2,3) at +0.176 h and 0.808, but the L2
maximum occurs on (1,1,3) at −0.061 h and 0.855. At L5 the worst
third- and fifth-order peaks move to (0,1,6) and (1,3,7) for a and s;
at L6 the largest fifth-order s response is close to axial (1,1,16),
only +0.021 h from the centre. Neither incidence alone nor the centre
distance alone predicts transfer.

## The leaf-35 discrepancy was a coordinate mismatch

The cubic script [join_and_radial.py](../D1b/join_and_radial.py) used
the witness from [gate.log](../D1b/gate.log), **not** the one from
[gate-fix.log](../D1b/gate-fix.log) whose error it compared against.
Both are in L4 (2,1,1). Holding even the old script's jump −0.95048517
fixed and changing only the point gives:

| Point source | Cartesian position (bohr, rounded) | Origin a cubic factor | Prediction |
|---|---|---:|---:|
| Earlier log | (0.992194, 0.792328, 0.621467) | −1.37834e-8 | +1.31009e-8 |
| Fixed-input log | (1.109309, 0.720224, 0.454913) | −4.94460e-7 | +4.69977e-7 |

The latter compares with **+4.20194e-7** on the older fixed input:
about 12% high, not 32 times too small. This isolates the main cause
without reconstructing the old fixture or attributing the remaining
difference to a particular seam. Neither historical value is the direct
reference for the current fixture.

## Fixed single-leaf comparison

[Protocol and selection](protocol.md) were written before the runs.
For each cut take the closest point on the sphere patch to the box
centre. Its ray sets one constant angular amplitude per order. In box
units, project the centre vector onto the sphere by scaling it and
clipping each component to the box, solving for the scale at the given
radius. The residual at each probe is the **signed sum** over every
cut and order of the local jump times its unit residual. Neither sums of
absolute peaks nor root-sum-of-squares of orders model cancellation.

[validate.py](validate.py) uses the jumps of this fixture, not the old
three-ray numbers. For the free radial rows it differentiates
`y'' = [l(l+1)/r² − 2E] y` for `y = r f`. At a the reference layer
has slope jump `−2 B⁻¹/a²` and the node-energy part has the balance
of `2 K/a²`; add the fifth derivative difference across the spline knot.
At s subtract the interior quintic derivatives from the free continuation.
Contract with the NMTO Lagrange matrices, harmonics and density matrix.
The order-m density jump includes the binomial products of all orbital
jumps of orders 3 through m with the continuous opposite factor of
orders 0 through m−3, twice the real part. Use the orbital value and
centred first and second differences at ±0.001 bohr after undoing the
wrapping phase; subtract the known step times orbital third jump divided
by six from the second difference. This uses only the C² assumption,
not a fit to the measured interpolation residuals.

On every box the real reference uses `load_diamond()` and
`PeriodicNmtoBasisEvaluator.density`, with the 192 operations split over
four MPI ranks and recombined by their weights, both at 1,728 nodal
points and at independent interior points. Per box, 1,024 scrambled
Sobol points estimate the physical L2 norm; 27 near-face/centre probes
and the logged witness coordinates supplement the sampled peaks.
This compares two sampled maxima on the same set, not the dense-grid
model peak against a sparse reference maximum. The maxima need not
occur at the same point.

| Level, box | Cuts (site:radius) | Peak model / direct | Ratio | Physical L2 model / direct | Ratio |
|---|---|---:|---:|---:|---:|
| 4 (2,1,1) | 0:a, 4:a,s | 5.312e-7 / 5.063e-7 | 1.049 | 3.308e-8 / 3.539e-8 | .935 |
| 4 (3,0,0) | 0:a,s | 5.642e-7 / 7.902e-7 | .714 | 3.848e-8 / 5.392e-8 | .714 |
| 4 (1,1,13) | 0:a | 3.517e-7 / 3.926e-7 | .896 | 2.205e-8 / 2.381e-8 | .926 |
| 4 (0,1,4) | 0:s, 4:s | 1.424e-7 / 1.812e-7 | .786 | 7.272e-9 / 9.104e-9 | .799 |
| 5 (7,3,30) | 0:s | 1.082e-8 / 1.264e-8 | .856 | 2.231e-10 / 2.259e-10 | .988 |
| 6 (13,0,0) | 0:a | 8.204e-9 / 8.101e-9 | 1.013 | 8.049e-11 / 7.943e-11 | 1.013 |
| 6 (16,0,0) | 0:s | 2.165e-9 / 2.432e-9 | .890 | 2.230e-11 / 2.739e-11 | .814 |

**Where to look for missing shell terms.** The largest systematic
underprediction of both norms is on L4 (3,0,0), old leaf 36. Direct
peak and L2 are **1.40 times** their predictions (7.90e-7 vs 5.64e-7,
5.39e-8 vs 3.85e-8). Its radial span from site 0 is 1.264–1.787 bohr,
so this single 0.421-bohr box spans the entire 0.35-bohr shell.
The 17 shell mesh radii including a and s define 16 intervals of width
up to 0.02424 bohr. Each of the 15 strictly interior simple knots can
carry a fifth-derivative jump, none included in the two-seam model.
No tested **leaf norm** shows a factor-two excess. The discrepancy
is compatible with missing knots but does not distinguish them from
angular variation or higher-order and smooth terms.

Pointwise agreement can be much poorer. At the sampled direct maximum
on L4 (0,1,4) the prediction is only 1.09e-8 versus 1.81e-7 (about
17-fold low), even though the two sampled maxima differ by just a
factor of 1.27. At the earlier leaf-35
coordinate the signed prediction is +1.61e-8 versus −1.09e-8 on today's
fixture, while at the fixed-input coordinate it is +5.31e-7 versus
+5.01e-7. This range supports comparing design scales, not locating
individual extrema or predicting a pointwise guarantee.

## Reproduction and data

Run the following from the worktree. Each log starts with the command,
revision and fixture hash. [run.zsh](run.zsh) sets the pinned venv paths,
single-thread library settings and interpreter; no native build or
potential, band or radial solve is needed.

```sh
zsh /tmp/nmto-lead/C1-leaves/run.zsh transfer.py > /tmp/nmto-lead/C1-leaves/transfer.log 2>&1
zsh /tmp/nmto-lead/C1-leaves/run.zsh validate.py > /tmp/nmto-lead/C1-leaves/validate.log 2>&1
zsh /tmp/nmto-lead/C1-leaves/run.zsh norm.py > /tmp/nmto-lead/C1-leaves/norm.log 2>&1
zsh /tmp/nmto-lead/C1-leaves/run.zsh amplitudes.py > /tmp/nmto-lead/C1-leaves/amplitudes.log 2>&1
zsh /tmp/nmto-lead/C1-leaves/run.zsh counts.py > /tmp/nmto-lead/C1-leaves/counts.log 2>&1
```

To change source magnitudes, edit the multiplier rows in a copy of
[scenarios.csv](scenarios.csv) in the packet and run only [counts.py](counts.py)
with that file as `scenarios.csv`. To replace individual directions, update
the signed `rep3,rep4,rep5,basis5,potential5` columns in [jumps.csv](jumps.csv)
(J3–J5 are recorded totals for reference). To take a new #7 snapshot,
rerun `amplitudes.py` first; it reads the sibling `C1` packet. The count
step does not need #7's code or additional density samples. It recomputes
the signed residual and both norms per orbit, rather than adding the
scalar maxima in the geometry table. Outputs:
[counts.csv](counts.csv), [per-orbit scores](scores.csv), [split sequence](marks.csv),
[count log](counts.log), [normalization log](norm.log).

* [transfer.py](transfer.py), [log](transfer.log), [factors.csv](factors.csv):
  one row per symmetry-compressed geometry and order, including physical
  peak, physical L2, peak position in reflected unit-box coordinates,
  centre offset in widths, largest absolute centre-ray component,
  curvature scale h/R and planar references. The printed quantiles are
  min, p10, p50, p90, max. Printed zeros at small quantiles are rounded.
* [incidences.npz](incidences.npz): arrays L4, L5, L6, one row per cut.
  Columns are box i,j,k; zero-based site in fixture order; radius index
  (0 = a, 1 = s); three signed components of twice the box-centre
  displacement from the periodic site in widths; factor ID. Join to
  `factors.csv` on ID, then select order. Repeated box indices are
  distinct cuts. The file retains the signs and permutations needed
  for pointwise sums; use `unit_samples` and `residual` in `transfer.py`.
* [Validation log](validate.log) and `L<level>_<i>_<j>_<k>.npz`: unit-box
  probes; density at nodes followed by probes; signed actual and predicted
  residual arrays; cut rows (single-box index 0, site, radius index, three
  signed displacement components as above); jumps and unit residuals in
  cut order and then derivative order 3,4,5.
