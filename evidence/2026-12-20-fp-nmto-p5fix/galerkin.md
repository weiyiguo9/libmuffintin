# Galerkin shell fit — design estimate only

Replace **only the OMT fit’s** FFT-grid and native MT sample rows, not the regional field or correction quadratures. Write the fixed left-jet lift at zero background as L, the sum of each shell’s three left basis functions as P, and the cell’s interstitial indicator as I. The unknowns multiply I − ΣP and the free B-splines; the RHS field is V outside and V − V_sph inside a hard sphere, minus ΣL everywhere. Integrate each shell test function once about its home centre against that field and every overlapping image’s functions. Each cross term belongs to a matrix entry, not an assigned share of the volume. Use the transpose for the other block. Expand the background equation: only ∫I and ∫IV are global, from the interstitial volume and Ω times the masked zero mode. Check consistency with the finite-cutoff raw reconstruction.

Use seven Gauss points per native panel (exact for the degree-12 same-centre products including r²) times Lebedev directions. Reuse the geometry in `full_potential._shell_quadrature` **before** multiplying by the fitted tail, `scipy.integrate.lebedev_rule`, `nearest_sites`, `sphere_images`, the clamped MT harmonic evaluation in `RegionalScalarSampler` and the single-thread type-2 FINUFFT layout in `periodic.evaluate_energy_nodes`. Pass `raw_components[0]` explicitly; the sampler’s default export uses masked coefficients. Cache geometry and Gram blocks; sample the target once per point per step, not per control, energy or k point.

| Estimated setup | Shell points/step | Exterior Fourier targets (upper bound) | Direct mode terms (upper bound) |
| --- | ---: | ---: | ---: |
| Primitive, 2 × 6 panels × 7 × 110 directions | 9,240 | ≈8,880 (9,240) | 4,241,160 |
| Conventional, 8 × 16 × 7 × 110 | 98,560 | ≈94,700 (98,560) | 33,608,960 |
| Example production supercell, 32 × 32 × 7 × 302 | 2,164,736 | ≈2.08 million (2,164,736) | ≈7.74 × 10¹⁰ |

Estimates, not converged orders: Lebedev degree 17 or 29. About 96% exterior follows from the four nearest-neighbour spherical caps averaged over log radius for these diamond shells. The remainder needs MT evaluation. The fixture mode counts are 459 and 341; the larger example assumes the same atomic volume and cutoff 12 bohr⁻¹ (ΩG³/(6π²) ≈ 35,750 modes). Batch exterior targets in a single transform or memory-bounded blocks; avoid a dense phase table.

This removes sparse radial coverage as a reason to thin. It does not guarantee angular convergence across neighbour boundaries or a well-conditioned joint fit. Check symmetry and cross-block reciprocity, resolve oscillatory fields and cut panels, and scale the Gram solve (normal equations square the condition number). Keep a rank/stability guard and the Hermite floor for near dependencies. Do not transplant the discrete gain cap of 15 as a continuum constant without evaluating the corresponding weighted dual norms.
