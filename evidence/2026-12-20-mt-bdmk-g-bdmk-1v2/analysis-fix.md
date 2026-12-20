# D1b: what the failed fixed-input run can establish

**4096 leaves are not sufficient for this refinement hierarchy.** There are two
different problems. Two nucleus-corner polynomials dominate the error norm,
but most marks are on sphere surfaces. A larger cap alone need not fix this:
one *unmarked* box already violates the pointwise requirement. I would retain
the failed result and choose between a larger, surface-aware full-density
test and a different representation with an explicit local valence part.
Nothing here demonstrates that a proposed replacement passes.

Scope: [G-BDMK-1v2 run](gate-fix.log) on `6f2f65b`, [input](sanity-fix.md)
from `a11aac7`, native `03e4fc1`. No new tree projection, gate quadrature,
electrostatic calculation, band solve or gate score. No orbital samples from
the proposed level-5/6 partitions. The observations below distinguish the
split locations from the locations of error, and the real finite-cutoff
joins from the ideal continuum joins.

## 1. Reconstructing the marks

The gate retained **no per-leaf coefficients, indicators, raw samples or
pointwise error array**. The log has populations, four radial summaries and
five leading leaf contributions. In particular, the old `flagged.log` belongs
to P3 and is not evidence for this input.

The 3200 leaves comprise 128 level-3 boxes and 3072 level-4 boxes. The
next proposed population (32, 3200, 5120 at levels 3, 4, 5) requires
5120/8 = **640 level-4 splits** and **96 level-3 splits**.
The latter 96 were unchanged survivors of the previous threshold test;
they split for 2:1 balance, not because their tail grew. The next tree
was never sampled.

**Recovery method.** The diamond group acts exactly on integer boxes. It
has eight level-3 orbits. Restricting the unsplit mask to 128 boxes and
using the logged Morton rows leaves one possibility: orbits 4 and 5,
represented by (0,0,4) and (0,0,5). Each unsplit parent before a logged
level-4 row removes seven entries from the uniform Morton ordering.
See [geometry](split_geometry.py) and [enumeration](split_geometry.log).

I recomputed **only the high-mode norm** on symmetry representatives of
already sampled level-4 boxes. Gather each star from its distinct original
raw nodal cubes, average the signed permutations, discard the low 10³ block
and contract the remainder with the normalized unweighted Gram matrix.
No adaptive call, leaf field, gate probes, integrated density or accuracy
score. I stopped once the above-threshold multiplicities exhausted the
logged 640. The balance mask independently accounts for the remaining 96.
These are recovered decisions, not saved floating-point values. The
[tail script](orbit_tails.py) and [output](orbit_tails.log) show every
tested orbit. The divide warning is from the unselected odd-index branch
of the moment expression at index 1; the moment there is zero. The
reported norms are finite.

Here h = 6.740879853675/16 = 0.421305 bohr. Distances are the minimum
over the closed box and the distance at the center, respectively, to
the nearest periodic nucleus. A surface cut means that a site's radius
lies between that box's minimum and maximum distances to that site,
not simply that the box center lies in a radial bin.

| L4 representative(s) | Count | Min r | Center r | Tail / 1e-7 | Intersections |
|---|---:|---:|---:|---:|---|
| (0,0,0), (0,0,15) | 32+32 | 0 | 0.36486 | 6253.33, 6253.34 | nucleus at corner |
| (1,1,2) | 96 | 1.03198 | 1.38134 | 1.38234 | a and s |
| (0,2,2) | 96 | 1.19163 | 1.50436 | 1.60888 | a and s |
| (0,0,3), (0,0,12) | 96+96 | 1.26391 | 1.50436 | 2.15390, 2.11110 | a and s |
| (0,1,3) | 192 | 1.33228 | 1.61805 | 1.33857 | a and s |

- **64** corner marks. The first neighbor ring is all same-level boxes
  sharing a face, edge or vertex with a corner box, excluding the corner
  boxes themselves. Of 192 face, 192 edge and 64 vertex neighbors,
  **0 of 448** are marked. There are no other direct marks with
  minimum r below 1 bohr.
- **576** more distant marks cut a; **576** cut s; the intersection is
  **576**, not two disjoint groups. The two surfaces may belong to
  different sites. Incidence does not identify which join caused a mark.
  Of all 3072 L4 leaves, 1600 cut a, 1984 cut s and 1280 cut both.
  The 96 balance splits at L3 cut s only. The other 32 L3 boxes stay.
  [Integer balance counts](balance_counts.log) · [script](balance_counts.py).

### Where the 3200-leaf errors were

These are the old log's values, not estimates on the proposed children.
The radial weights are those of the 192-fold fundamental wedge. Leaf
numbers refer to that wedge's actual signed coordinates before wrapping.

| Nearest r (bohr) | Nodes | Relative L2 contribution | Peak absolute error | Peak r | Leaf |
|---|---:|---:|---:|---:|---:|
| [0,0.28), charge only | 2400 | 2.86033e-4 (excluded) | 0.12006 | 0.002582 | 0 |
| [0.28,1.4) | 11520 | 2.92880e-5 | 9.19148e-4 | 0.388709 | 0 |
| [1.4,1.75) | 9190 | 1.98207e-7 | 4.22499e-7 | 1.400760 | 34 |
| [1.75,∞) | 6170 | 5.40641e-8 | 2.42456e-7 | 1.750163 | 38 |

Leaves 0 and 529, the two corner orbits, each contributed 2.07093e-5
against the total 2.92887472e-5: about **99.991% of the squared error**.
The next three contributors were 35, 36 and 565 at r = 1.398655,
1.362954 and 1.362922. The combined contribution outside a alone was
2.05448e-7, so making the cusp exact while leaving the exterior unchanged
cannot meet the norm. A finer histogram of actual probe errors was not
saved and is not recoverable from these aggregates.

## 2. Resolution and attainability

### 2a. Geometry first, then a bound from the logged witnesses

There are 12 nodes, **degree 11** in each coordinate. A corner leaf is
not literally wrong everywhere: interpolation is exact at its nodes.
But one tensor polynomial couples points near the cusp to the opposite
faces. To guarantee that no scored point uses such a polynomial, require
sqrt(3) L / 2^level < 0.28. The far corners at L4, L5 and L6 are
0.72972, 0.36486 and 0.18243 bohr. **Level 6** is the first sufficient
level for geometric exclusion. This is a sufficient isolation condition,
not a theorem that every L5 polynomial violates a finite probe test.

All eight nuclei are dyadic vertices. Each has eight incident L4 leaves;
split each once and then only its nucleus-containing L5 child. The 64
incident boxes at each step already provide one another's neighbor halo
across the periodic faces. The outward siblings buffer each successive
level. No extra balance split is required. The count is indeed
**8 × (8 + 8) × 7 = 896 extra, exactly 4096** on the existing base:
128 L3, 3008 L4, 448 L5, 512 L6. This leaves no room for surface error.

A stronger lower bound does not assume every corner must go to L6.
The logged peak and relative maximum imply max |reference| ≈ 0.371789,
so the permitted absolute maximum on the fixed probes is about **1.859e-7**.
An unsplit leaf retains its polynomial regardless of refinement elsewhere.
The following distinct symmetry orbits have a logged witness above that
limit. Symmetry requires splitting the whole orbit, not multiplying the
wedge error by its multiplicity.

| Logged leaf IDs | L4 orbit IDs | Required L4 splits | Absolute witness |
|---|---|---:|---:|
| 0, 529 | 0, 15 | 64 | 9.19148e-4 each |
| 35 | 33 | 96 | 4.20194e-7 |
| 36, 565 | 3, 12 | 192 | 4.33218e-7, 4.34094e-7 |
| 34 | 17 | 192 | 4.22499e-7 |
| 38 | 18 | 192 | 2.42456e-7 |

That is **736 necessary L4 splits**. Even the subset 0, 529, 35 and
36 forces all 96 neighboring L3 splits by balance. Thus on any symmetric
refinement of this 3200-leaf base with unchanged local interpolation,
the floor is **3200 + 7 × (736 + 96) = 9024**. Add 448 for L6 cusp
isolation: **9472**. This argument does not assume error decreases
monotonically with refinement. It does not exclude an unrelated basis,
a redesigned fit or a tree that replaces these boxes by coarser ancestors.

**Why simply raising the stop is unsafe:** leaf 34, (2,1,0), is in orbit
17. Its tail is only 0.964747 times the threshold. It was not marked,
and its point error is 2.27 times the permitted absolute peak. Refining
the nucleus cannot balance-force it. It might be forced by a later
neighbor, but cannot be left as is. The actual next proposal plus the
corner chain would be 8800; preserving those marks and adding just this
proven missing orbit gives **10,144**. This is a floor for that policy,
not a sufficient cap. The extra orbit cannot touch the remaining L3
orbit 4: its maximum distance to its nearest center is at most 1.5764,
whereas orbit 4 starts at 2.064 bohr.

### 2b. Cusp leakage versus an actual 2s zero

[Radial diagnostic](join_and_radial.log): all 24 site/energy s waves
have their first inner zero in 0.358997–0.371013 bohr (median 0.364812).
For scale, contract the active on-site radial rows u_l(r)/u0_l(a) with
the stored Lagrange matrices and density matrix, trace over m, divide by
4π and average over sites. This omits the smooth envelope remainder
and its cross terms; it is not a new valence projection.

| r (bohr) | s trace | p trace (e/bohr³) |
|---:|---:|---:|
| 0.05 | 2.94150 | 0.03015 |
| 0.20 | 0.32828 | 0.21068 |
| 0.28 | 0.05737 | 0.27386 |
| 0.35 | 0.00176 | 0.30309 |
| 0.40 | 0.00365 | 0.31175 |
| 0.60 | 0.07172 | 0.28526 |
| 1.00 | 0.08358 | 0.16404 |

A wave zero is **not** a density singularity. The peak at
(0.38864, 0.00507, ±0.00500) lies in a cusp box now; one split moves
it into an off-corner child. Other directions in the L5 corner still
reach the scored region. The raw radial samples are actually clipped at
the first mesh radius (7.62e-5 bohr); even the nearest L6 Chebyshev
sample is about 7.8e-4 bohr away. The Coulomb cusp describes the resolved
scale, not the exact derivative of the clipped spline at zero.

For an independent resolution argument, [cusp_model.py](cusp_model.py)
uses no fixture or library code from the project. The manufactured
function is 5.44(1−r/0.365)² exp[−(12−2/0.365)r] + 0.312(r/0.4)²
exp(2−5r): a carbon density cusp, a squared s zero and a smooth p peak
with rounded radial scales. No parameters fit the logged errors. At
fixed p=12, the following are [model results](cusp_model.log), not
accuracy measurements on the frozen orbitals. The stress grid is 41³
equally spaced points per box, restricted to 0.28 ≤ r ≤ 1 for the last
column. Offsets are integer box widths from the nucleus in an octant.

| Level and offset | High-mode RMS | Largest model discrepancy |
|---|---:|---:|
| L4 (0,0,0) | 6.24e-4 | 1.26e-3 |
| L5 (0,0,0) | 3.12e-4 | 8.62e-6 |
| L6 (0,0,0) | 1.56e-4 | outside scored region |
| L4 (1,0,0) | 6.19e-9 | 4.89e-9 |
| L4 (1,1,0) | 2.66e-10 | 1.17e-10 |
| L4 (2,0,0) | 1.09e-10 | 5.87e-12 |
| L5 (1,0,0) | 1.40e-8 | 2.88e-9 |
| L6 (1,0,0) | 1.14e-8 | outside scored region |

Thus the design estimate is **L4 away from the incident octants, L5
for the off-corner siblings inside those octants and L6 at the corner**,
not L6 throughout a one-bohr ball. It agrees with zero observed
first-ring marks. This does not bound angular or neighboring-shell
errors. The leading nonanalytic term A r has a tail proportional to h
but a signed corner integral defect proportional to h⁴. The unit-box
interpolation defect for r is −4.25812e-9 (exact integral
sqrt(3)/4 + log(2+sqrt(3))/2 − π/24). With A = −12 × 5.44 the 64-corner
scales at L4/L5/L6 are +5.60e-7, +3.50e-8, +2.19e-9 e/cell. Compare
the old signed total +5.33912e-7. This is a scale argument, not a charge
guarantee: all other boxes and the independent reference still matter.

### 2c. The represented hard-sphere join is generically C², not C⁴

[Derivation diagnostic](join_and_radial.py) · [numeric output](join_and_radial.log).
Use outside minus inside. Suppress the real harmonic and image phase,
write epsilon_i = E_i−V0, epsilon_ref = −1, B_i for the periodic boundary
matrix and L_i for the NMTO Lagrange matrices. At a the common quintic
u cancels from the jump. There are two radial pieces:

- the reference layer, whose slope jump J_i = −2 B_i⁻¹/a² follows from
  the regular/decaying Wronskian; its radial equation uses epsilon_ref;
- the difference of the regular free and continued free radial rows,
  with slope jump A_i at epsilon_i. The finite Fourier correction is
  analytic and contributes **no** derivative jump.

Thus A_i + J_i = 2 K_i/a². For three energy nodes both sums of K_i L_i
with weights 1 and epsilon_i vanish by divided differences (largest
matrix entries 2.22e-15 and 7.34e-16). This removes the first derivative
jump and, by the radial equation, the second. For a continuous piece
with slope jump D, the free radial equation gives third jump
[(6+l(l+1))/a²−2 epsilon] D. The two pieces use **different** energies;
the surviving orbital jump is
**2 sum_i (epsilon_i−epsilon_ref) J_i L_i**. The missing nonsmooth
part of an infinite reciprocal correction cannot come from a finite
trigonometric polynomial. See `mto/periodic.py` reference_values and
evaluate_energy_nodes, `periodic_density.py` _evaluate_basis, and
`kink.py` build_kink_mesh. This is distinct from a discontinuous slope
in the old separate P3 splines.

At s, u and analytic u0 agree through curvature. The actual quintic
has no constraint on the third derivative there. Its exterior-minus-
interior correction is (u0'''−u_spline''')/u0(a). An ideal ODE solution
with a C²-matched well is not the same object. Contract each third jump
as 2 Re([psi'''] P psi*) and symmetry-average at the surface. The
density jumps in e/bohr⁶ are:

| Radius | Bond | Antibond | Generic |
|---|---:|---:|---:|
| 1.4 | −0.98746 | −0.63776 | −0.85488 |
| 1.75 | −0.18911 | −0.07490 | −0.13964 |

This establishes a **third-derivative** defect on the represented
density, notwithstanding the small measured slope jumps. To test the
scale, transfer just the local model [n'''](r−a)₊³/6 through the
degree-11 interpolant at the old peak locations. It predicts −4.56e-7
and −4.57e-7 on leaves 36 and 565 versus −4.33e-7 and −4.34e-7 logged.
But on leaf 35 it gives only +1.31e-8 versus +4.20e-7. That box cuts
multiple spheres. A single constant angular amplitude and one centered
joint are not a complete error decomposition. In particular the log
does not establish the cause of every near-a error.

At a centered planar crossing the interpolation defect for x₊³ at
zero on [−1,1] is −0.000768367 at p=12. Multiply by (h/2)³/6 and the
third jump: per unit jump, the absolute scale is 1.20e-6 on L4,
1.50e-7 on L5 and 1.87e-8 on L6. This motivates a surface layer at
L5; it is not a worst-case bound over cut positions or all directions.

## 3. What D2 and D3 need inside the hard spheres

There is no physical 0.28-bohr exclusion. It is a **probe mask only**.
With plan.v1's p_R=0, D2 uses every represented valence electron in
the tree charge, potential, tree energy and core/nuclear cross terms.
It evaluates the regular tree potential even at the nuclei. D3x's
nonlinear XC overlay still calls valence.evaluate on the radial mesh;
it does not restore a missing valence cusp. The extended core solve,
OMT reference, full-potential matrix elements, total energy and mixed
state all need the same reconstructed physical density/potential. None
requires that the rapidly varying part itself be a Cartesian polynomial.
D2 alpha-invariance alone cannot detect a common valence bias.

For a spherical local valence part p_R use v_smooth = n_v − sum p_R and
local electron density n_c + p_R. Update each compensation monopole,
second moment and ZeroCellMean shift, all local overlaps and the
electron-potential contraction on that same input. Reconstruct before
applying XC, use the physical core separately for its eigenproblem, and
mix the tree and local coefficients consistently. Count the local charge
once; if the provisional occupation normalization is adopted, scale
**both** parts of valence once, not the core. For nonspherical corrections
D2a's spherical tables are insufficient: angular moments, their translated
interactions and corresponding compensation terms are needed.

Removing just the cusp with an interior radial reference would save
the 64 L4 corner splits and their 64 L5 descendants. Holding the observed
surface marks and base fixed still gives **7904** leaves, before fixing
the missed surface orbit. A radial monopole alone cannot cancel the
direction-dependent third jumps. A 4096-leaf residual design must also
address the joints or change how the residual is represented.

## 4. Choices for the user, not changes to the registered gate

**Conclusion:** the current full-valence representation on this hierarchy
requires **a larger budget and a surface-aware criterion**. The logged
witnesses rule out a criterion-only fix on the 3200 base. There is no
evidence for an absolute approximation barrier at p=12, max_level=6,
but also no measured terminal accuracy or proof that any proposed cap
suffices. Changing only the budget leaves a known false negative.

**A. Keep the physical target.** A conservative geometry-derived proposal
is 23,136 leaves. Start from the same base, mark every box cutting a or
s through L5, and isolate each nuclear corner through L6. On the uniform
L4 index lattice, 2592 distinct boxes cut at least one surface. With 64
corners the 2656 forced L4 splits and balance require every L3 parent
refined. Add the 64 corner L5 splits: 4096 + 7 × (2656 + 64) = **23,136**.
Hard cuts alone plus corners give **16,192**. The smaller **10,144**
design only covers the observed marks and known misses, not all cuts.
These are integer counts, not tests. The 23,136 design gives no extra
room for unforeseen L5 tail marks; exceeding it would be a new failure,
not permission to expand the budget.

Proposed new row to fix before running: same unscaled frozen valence,
p=12, tail target 1e-7, max_level=6, with the above geometric marks in
addition to the original indicator; same direct evaluator and fixed
29,280-node wedge quadrature, same r ≥ 0.28 shape mask, full-cell charge.
Relative L2 ≤ 1e-7, relative max ≤ 5e-7, absolute charge discrepancy
≤ 1e-7 e/cell, leaves ≤ 23,136. D2/D3 keep p_R=0, but the larger shared
grid has a real memory cost. At q=20 the 21,696 level-5 rows alone
imply about 6.47 GiB for a compact two-node-block sweep, excluding
sources, larger mixed grids, fields and scratch. Plan the solve memory
before selecting this route.

**B. Put only a smooth remainder on the tree.** This changes D1–D3, not
just the gate label. One concrete definition to fix is a smooth orbital
reference chi: retain the finite Fourier part, replace each exterior
reference layer inside a by a regular radial cap r^l times a polynomial
in r² matching the exterior through derivative six, and leave physical
augmentation and shell differences in local orbitals d_R supported
through s. The reference is chi P chi*; the local density contains
2 Re(chi P d_R*), d_R P d_R* and each overlapping-site pair exactly
once. Split cross terms equally between the two sites. Work per k
before symmetry averaging. This makes a nontrivial smooth target
independent of the tree, not a fit to its error. The angular/overlap
implementation is substantially more work than a spherical taper.
Alternatively repair the finite-cutoff and endpoint joins at the source
before testing a spherical-only split.

Proposed new row: p=12, target 1e-7, max_level=6, ≤4096 leaves. Score
the smooth density against direct evaluation of that **fixed** reference
on the entire original quadrature including r<0.28: relative weighted
L2 ≤ 1e-7, relative max ≤ 5e-7 and absolute integral error ≤ 1e-7 e/cell.
Separately require the **implemented local reconstruction plus tree**
against the unchanged physical evaluator on the original masked probes
and full charge with the same three bounds. Do not define the local
answer as direct density minus the tested tree. Keep the independent
Ewald and physical D2/D3 comparisons. With neither cusp nor joint marks,
the observed 3200 base leaves 896 places to spare; this is a design
scenario, not a prediction of the residual's required grid.

**Time.** The original cost was 1252 s for direct quadrature and 1395 s
for 3648 sampled boxes (44.1 min total). With a 64-box start and no
resampling, N terminal leaves require (8N−64)/7 box evaluations. At that
observed rate the 10,144 / 16,192 / 23,136 scenarios cost approximately
**95 / 139 / 189 minutes** for D1 alone. The 7904 cusp-only scenario
would cost about 78 minutes. For B, 3200–4096 leaves correspond to
**44–51 minutes** at the same combined evaluator cost, plus any separate
reference and local assembly work. A second independent full-cost
reference traversal would add about 21 minutes; sharing the orbital
evaluation can avoid it. These are work estimates, not benchmarks or
bounds. No post-change gate is authorized by this note.

Diagnostic commands and outputs: [geometry](split_geometry.log),
[high modes](orbit_tails.log), [integer counts](balance_counts.log),
[radial/joint](join_and_radial.log), [manufactured cusp](cusp_model.log).
Each log begins with the exact command. The original gate log and
repository are unchanged.
