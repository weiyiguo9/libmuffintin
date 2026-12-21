# V3-D1a — proposed acceptance, not registered or run

Approval and registration by the lead must precede any formal evaluation.
This is a new contract, not a rerun of a closed gate. No numerical results
for the candidate are known. A pass means a consistent finite-cutoff
implementation, not a converged lattice sum, a tree budget or an SCF result.

## Fixed inputs and limits

Use the reviewed D1a commit (record SHA, clean status, interpreter,
dependencies, exact commands, logs and peak RSS) against pymuffintin
471ee96 and the pinned libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e
wheel (module SHA-256 b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2).
Control: tests/data/bdmk/diamond.npz SHA-256
f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631,
reference split. Do not regenerate it. Candidate: one new first corrected
regional-fft step from tests/nmto_cubic.py, changing only usw_split to
first-moment; write to a separate tagged archive. Recompute the atomic
start, potential, P6 OMT fit, cores, radials, periodic data, NMTO matrices,
full corrections, bands, occupations and raw density. Eight Schrödinger C,
L=6.740879853675 bohr, a=1.4, s=1.75, s,p channels, three energies
(−0.35,0.25,0.85) Ha, reference −1 Ha, shifted 2³ k grid (one irreducible
point), 192 operations, wave cutoff 9/bohr, image cutoff 12 bohr,
LDA-PW92. Use actual free energies E−V0, not E. No midpoint or spline changes.

One host, at most four MPI ranks with shared windows, one thread per rank,
16 GiB aggregate resident budget (shared pages counted once), 95 min
wall total: 45 min serial first step/control/replay, 20 min algebra,
image and two-rank shared-path probes, 30 min and 4 GiB for box
measurements per [the separate box protocol](boxes/protocol.md). No
second SCF step or second band solve, adaptive tree, full-cell quadrature
or Poisson run. One attempt. Stop on a hard failure, nonfinite required
data, execution or resource failure; preserve first failing quantity,
indices and raw output. At most one read-only diagnosis of saved data
(10 min, no new solver or sampling), then hand off. A completed pass
closes numerical verification. No sweeps, retuning, retries or follow-on
stages. Report incomplete measurements as such, never as zero.

## Hard checks

All checks use the inputs above. Maxima cover every entry and all three
nodes, including positive energies. For a tensor X and reference Y use
D=max|X−Y|/max(1,max|Y|), separately per tensor, energy and derivative
order, in atomic units. No averaging away a bad row.

1. **Control and provenance** (first-step budget). Exact control digest;
   the untagged control loads as reference. Compare raw density at its
   three archived replay points to replay_raw_density with elementwise
   atol 1e−12 + rtol 1e−11 times |reference| (existing replay contract).
   Require the candidate archive tag, executed geometry and recipe to
   agree exactly on first-moment; compare reload at its own replay points
   to the live pre-normalization values with the same bound. No external
   split override. Reject unidentified untagged archives. This checks
   reproducibility, not agreement between different physics results.

   The split tag binds frozen NMTO data to its evaluator. SCF restart
   checkpoints supply a density warm start, not reusable periodic boundary
   or basis matrices. The new task selects the split and rebuilds those
   matrices; a differing or absent source-checkpoint tag is not currently
   rejected. Pin the reader revision as well as the archive digest;
   pre-D1a readers cannot enforce this contract.

2. **Finite trace and derivative** (algebra budget). Independently project
   the unnormalized real layer and its derivative with GL64 in cos(theta)
   × 129 uniform azimuths and the same Bloch phases. Project the unwrapped
   home spheres $x=R+a\hat n$, including points outside the home cell,
   using exactly the boundary construction's translation list. Do not
   wrap these points before reference-layer evaluation. Compare translated
   and wrapped traces separately under image adequacy.

   Use explicit s,p hyperbolic/exponential waves and
   analytic differentiation (or complex-step on real radial factors,
   step 1e−20 Ha before applying phases), not production radial or Gaunt
   derivatives. Use j0=sinh(κr)/(κr), j1=(cosh(κr)−j0)/(κ²r),
   h0=−exp(−κr)/r, h1=h0(κ+1/r), κ=sqrt(−2ε*). Require D≤2e−9 for
   B* and its derivative. Smooth separated centers (a/d<0.49) and
   an analytic self term permit this margin over binary64 and angular
   quadrature. Add independent direct plane-wave sums with the unfactored
   weights Ri−R*−δR*² and Ri²−R*² to obtain B and B′. Require D≤2e−9
   for B reconstructed by inversion of C and B′ recovered from S′ via
   B′=B diag(a/2)(S′−diag[(a j′/j)dot]) B. Use independent elementary
   node waves for the diagonal. Require D≤2e−8 for C, −CB′C, S and S′
   versus independent inversion and product rules (tenfold allowance
   for inversion). Additionally compare S′ and −CB′C to centered four-point
   stencils on S and C at offsets ±h,±2h, h=1e−5 Ha, D≤2e−7.
   No reference shift with the node.

   Record the minimum free-resolvent denominator and the 2-norm condition
   numbers of all three boundary matrices. The control minimum denominator
   is 0.0076507579 Ha and its maximum boundary condition number is
   approximately 163. The fourth-order stencil at $h=10^{-5}$ Ha has
   scalar-resolvent relative truncation error approximately
   $1.17\times10^{-11}$ at the closest pole. The $2\times10^{-7}$ bound
   allows for matrix inversion and differencing noise; it is not inferred
   from scalar truncation alone.

3. **Values, shared arrays and jumps** (algebra budget). On each site use
   its center, the normalized (1,1,1), (−1,−1,−1), (1,2,3) rays at
   a/2, a, (a+s)/2 and 2 bohr, wrapped into the cell. Include the
   unwrapped site-zero points shifted by one positive lattice vector
   along each axis. Compare node values to direct finite plane waves
   plus the independent real pair from check 2, times C, D≤2e−9
   (type-2 NUFFT requested accuracy 1e−12 plus summation margin).
   Compare two-rank shared versus serial C, S, S′, node values, augmented
   basis, shell pieces and raw density on these points with D≤2e−11
   and identical shell indices, using the one solve's radials, L and P.
   No shared re-solve. This allows reduction-order noise, not missing
   derivative buffers.

   For all site/channel rows differentiate the two real branches
   separately at a using the elementary radial functions and the
   energy derivative, include the two free subtractions and actual
   one-sided spline derivatives. The finite plane waves are smooth.
   Check the unnormalized real third and fourth jump against an exact
   node-energy layer with the same slope jump, then check the complete
   normalized orbital rows after L against zero. Carry the same jumps
   through the density Leibniz rule on the three rays and all symmetry
   images, using canonical site phases and the full common low traces.
   Require max absolute residual ≤1e−8 for each order 3 and 4 and each
   of the three comparisons, in the corresponding atomic units, before
   averaging. No finite differences of fourth density derivatives.
   No zero fifth-jump test.

   Use the shared quintic B-spline derivative representation, taking the
   left trace immediately below $a$ and the right trace at $a$; do not
   independently fit or convert panel monomials. The adjacent spacings
   are 0.01938954 and 0.01966185 bohr. Archived post-normalization,
   post-Lagrange radial trace discrepancies were $2.22\times10^{-15}$
   and $1.47\times10^{-13}$ at orders three and four. Retain the
   $10^{-8}$ absolute bound before symmetry averaging. Report the
   radial-only discrepancy separately from the complete jump.

4. **Physical invariants** (first-step budget). Require finite arrays,
   positive overlap spectrum and finite positive represented valence;
   all occupations in [0,2]. Reconstruct occupations independently with
   spin degeneracy two, T=0.02 Ha and the solved chemical potential:
   max absolute error ≤1e−12. Independently sum occupations with the k
   weights and trace P S_overlap, each within 1e−10 electron of 48−16=32;
   require the integral of the normalized regional valence before core
   addition within 1e−10 electron of 32. No requirement that unscaled represented charge equal
   occupation charge. Keep charge separate from shape errors.

   The existing first-step test fixes the occupation-count scale.
   Independently, the archived overlap has eigenvalues 2.08993–5.78210,
   condition number 2.76665, and an occupied overlap-trace discrepancy
   of approximately $1.4\times10^{-14}$ electron. Retain $10^{-10}$
   electron for the occupation sum, occupied overlap trace and normalized
   regional valence integral. Record candidate overlap extremal eigenvalues
   and condition number. Do not relax the bound in response to the candidate.

## Image adequacy and measurements, not hard pass criteria

The fixed-cutoff identities above must hold even for an inadequate image
cutoff. Separately compare the 12 bohr real sums with a single 36 bohr
explicit image reference at the same points and on home sphere traces
(no changed solve). Report max absolute and D differences in W*, W*′,
B*, B*′ and the node real pair, plus Bloch wrap defect at site-zero
translated probes. Use analytic translated blocks for extended traces;
check 2 has independently tested that construction. At −1 Ha the
derivative has an extra distance factor but terms decay as exp(−√2 r);
36 bohr leaves over 15 bohr even allowing a cell diagonal, a lattice
shift and a probe offset for the translated site-zero probes. This is
a comparison, not a rigorous tail bound. At wrapped probes also report
the relative RMS density change using only the real-layer difference
at fixed C, L, P, augmented background and all symmetries. Flag a ratio
above 1e−8 (one tenth of the initial 1e−7 projection scale) as a
truncation concern, not a reason to alter the cutoff or declare a
projection failure. A small probe change does not certify the global
error or the effect of recomputing matrices. Report inadequate or
unresolved images to the user separately.

In addition to the existing probes, evaluate explicit unwrapped
opposite-face, edge and corner representations. For each site center,
replace any nonempty subset of its zero Cartesian coordinates by $L$,
retaining the other coordinates, and compare against the original center
with its exact lattice phase. Include the eight cell corners and, on each
pair of opposite faces, the Cartesian product of transverse fractional
coordinates $\{1/8,3/8,5/8,7/8\}$. Compare paired one-sided traces, not
merely the wrapped density function at equivalent points.

Report the maximum absolute and normalized Bloch defect of the raw layers
and node orbitals, the corresponding raw-density face mismatch, and the
maximum and relative RMS density change against the 36-bohr image
reference. Report the symmetry-averaged one-sided density mismatch
separately, holding each operation's chart fixed when taking its limit.
Use both control and candidate, without changing either solve. Retain the
$10^{-8}$ relative RMS concern flag; additionally flag a maximum paired
density discrepancy exceeding $10^{-8}$ times the maximum absolute
density on this fixed probe set. These are diagnostic flags, not
acceptance conditions.

Report both recipes' band windows (first 16 and full), paired differences,
occupied count, unscaled represented charge and normalization, fifth
jumps on the three rays, first-step and sampling times, calls, peak RSS
and shared bytes. Reuse control records; mark missing historical costs
unavailable. No requirement of unchanged bands, improved local scores,
4096 leaves, 1 meV bands or 1 meV/atom total energy.

## Fixed 7 + 4 local measurement

Use the frozen [coordinates](boxes/probes.npz) and [manifest](boxes/plan.csv)
in the separate box protocol. Its four fresh controls use the original
1e02beb evaluator; the candidate uses load_first_moment(path) with the
approved new archive digest. Do not run either side before authorization.
Use C1-leaves/L{level}_{i}_{j}_{k}.npz for L4 (2,1,1), (3,0,0),
(1,1,13), (0,1,4), L5 (7,3,30), L6 (13,0,0), (16,0,0). Reuse the
saved probes and direct scores from C1d/probes.csv, including all peak-only
witnesses. Do not resample the old seven. Add the four post hoc C1d
driver representatives L3 (0,0,5), L4 (0,1,2), (0,1,3), (0,2,2).
For each extra box use exactly the first 1051 unit probes of
C1-leaves/L4_0_1_4.npz: the same 1024 seed-817 scrambled Sobol rows then
the 27 tensor points {0.002,0.5,0.998}³. No extra witnesses or search.
Sample the control only on these four and the recomputed candidate on
all eleven. Use all 192 operations and unnormalized raw band matrices.

For side h=L/2^level and indices I, coordinates are h(I+u), nodal
u from the 12³ tensor roots (1−cos((j+1/2)π/12))/2, ij indexing.
Use the C1-leaves/transfer.py cardinal convention, degree 11 per axis.
Save signed interpolated minus direct densities. Per box and recipe:
peak=max absolute over all its probes and physical weighted L2 =
sqrt(h³ sum(error² over first 1024)/1024). List changes and ratios
where defined. No orbit-weighted extrapolation, gate quadrature,
global norm or leaf forecast. Initial projection and Poisson targets
remain 1e−7 for later stages, not a criterion on these boxes.

The comparison measures interpolation of each finite-cutoff field on
box interiors. It does not bound the periodic image error, discontinuities
between charts at box boundaries, or the difference from the infinite
lattice sum.
