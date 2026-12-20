# Pre-data design diagnostic

Worktree `/Users/zerozaki07/tmp/pymuffintin-mt-bdmk`; read AGENTS.md,
`git fetch origin && git switch -c bdmk-seam-leaves origin/main`:
`1e02bebca7b5a8cfb2d91446685bf8510458d8eb`. Packet only, serial or single-level MPI.
This is a study, not an acceptance run. No adaptive projection or gate.

1. Enumerate periodic box–site–radius incidences on the full L4–L6
   lattices, regardless of which ancestors would split. For a single
   incidence, use the tensor interpolant at 12 first-kind roots on each
   axis of the true positive radial excess to power m divided by m!,
   m = 3, 4, 5. Compress by reflections/permutations about the site.
   Estimate absolute peak by a closed 37³ cosine grid and local bounded
   maximization from the largest separated grid peaks; physical L2 by
   tensor GL48. Compare with the centred planar centre value and the
   corresponding planar peak and L2 (the order-four centre value is zero).
2. Fix the following boxes **before** inspecting any current-fixture
   jumps, transfers or interpolation errors. IDs are zero-based, periodic.

   | Level | ijk | Rationale |
   |---|---|---|
   | 4 | 2,1,1 | old leaf 35; oblique, multiple sites |
   | 4 | 3,0,0 | old leaf 36; nearly axial, both radii |
   | 4 | 1,1,13 | oblique isolated hard cut, previously unmarked orbit 38 |
   | 4 | 0,1,4 | outer surfaces, two sites |
   | 5 | 7,3,30 | oblique outer cut across periodic z |
   | 6 | 13,0,0 | near-axis hard cut |
   | 6 | 16,0,0 | near-axis outer cut |

   Compute actual single-leaf nodal and direct interior values of the
   unscaled, fully symmetry-averaged `load_diamond()` density. Use the same
   1024 scrambled Sobol points (seed 817) in each unit cube for physical
   L2 = RMS × h^(3/2). Include 27 additional tensor points from
   {0.002,0.5,0.998} and the old logged witnesses on 35 and 36 for the
   sampled maximum only (both historical 35 coordinates). No quadrature
   of the full tree. Compare like-for-like maxima and norms against the
   signed superposition on these same points, interpolated minus exact.
   Use one measured outward density jump per order per cut at the point
   on the cut nearest the box centre, holding its amplitude constant.
   Use free radial recurrence and spline jets, including the interior
   fifth jump at a; the continuous orbital value and first two derivatives
   enter the density product rule. No fit to interpolation errors.
   For the historical discrepancy, separately change only the evaluation
   coordinate of the archived cubic model, keeping its old jump fixed.
3. Report ratios predicted/direct, not an acceptance verdict. As requested,
   stop before estimating counts if real single-leaf peak or L2 errors
   disagree by more than about a factor of two on this set. No retuning
   or alternate validation sets. Otherwise count scenarios on the recovered
   3200 base plus nuclear corner chains to L6 and periodic 2:1 balance,
   distinguishing the historical peak scale from a seam-only global L2 budget.

## Count prescription, fixed after leaf validation and before scenario evaluation

The seven leaf ratios are 0.714–1.049 (sample peak), 0.714–1.013 (L2).
Use geometry and signed sums as above, without empirical multipliers.
Keep the 3200 historical base with both L3 orbits (include the remaining
L3 s cuts in the model), then isolate nuclear corners to L6. Work in whole
symmetry orbits including periodic face, edge and vertex balance. Count net
leaves, seven per split. Use the old absolute peak scale
5e-7 × (0.000919148 / 0.00247223133). For the separate integral budget
use 1e-7 times a masked reference norm estimated once from 2048 scrambled
uniform Sobol cell points (seed 824, r >= 0.28, all 192 symmetries), not
the gate quadrature. Give the entire budget to the seam model. Split
peak offenders in waves. For L2, greedily take the symmetry orbit with
largest model squared-error reduction per net leaf including balance,
re-evaluating costs after each split. This is a design policy, not an
optimality proof. Cap at L6 and disclose remaining over-budget cases.
Use #7's source components on the frozen field; removing representation
means removing its fifth-order contribution too. S3 keeps the potential
contribution at a and suppresses only that at s. No parameter fitting.
