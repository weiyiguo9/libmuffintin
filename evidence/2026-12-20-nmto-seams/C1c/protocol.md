# C1c response and transfer protocol

Design study only, on pymuffintin 1e02beb, supplementing C1-leaves.
No new density evaluations, acceptance checks, or changes to tree code.

* In order Ra, Rs, Pa, Ps a 1 removes the entire indicated contribution.
  Keep the basis term in all 16 cases. Use the original 563 oriented
  C1-leaves jump rows, base, nuclear chains, signed superposition,
  periodic symmetry/2:1 closure, peak scale, and masked L2 budget. Reuse
  existing orbit scores for identical active source combinations.
* Retain the two separate policies. A peak decision is near if the
  orbit's peak lies within 5% on either side of the peak scale and its
  split changes the count after closure. For the integral policy the
  corresponding quantity is the whole-cell relative L2 just before or
  after its last greedy split, not an individual orbit norm. Identify
  the last or next orbit as appropriate. No sweep of thresholds.
* Use C1-leaves' same incidence multiplicities and spherical transfer
  procedure for order six at L4 and L5. Use the centred planar peak
  and physical planar L2 for denominators; the plane's centre residual
  is zero by parity. No rerun of orders three to five.
* For the subsequent sixth-order scale estimate take the conventional
  cell's own/full cross amplitude from #7's frozen potential J5 divided
  by four times the mean current signed third potential jump, separately
  for each ray and radius. Multiply by four times each refitted mean
  fourth potential jump at third-matched ends only. Use the original
  geometric factors, compare to the original peak scale, and keep this
  distinct from an actual density calculation or refit leaf count.
