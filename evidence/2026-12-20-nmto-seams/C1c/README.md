# C1c · Which seam change buys resolution?

**Start by distinguishing the hard-radius representation from the
potential fit.** At fixed coefficients the largest single reduction is
removing the representation term at a: 15,072 → 9,472 leaves with peak
marking and 12,832 → 10,144 with the integral budget. Both results hinge
on near-threshold orbits. This deletion includes the radial residual
through fifth order, not just the finite Fourier defect. The decomposition
of the hard fifth jump is convention-dependent, and correcting one
coefficient in a real basis need not reproduce this deletion.

**Pinning the potential's third derivative at both ends is not enough
to eliminate surface refinement in the model.** With two free modes,
the continuous fit becomes about 2% worse. The resulting sixth-order
term alone can still matter on L4. Increasing the number of free modes
recovers fit quality but worsens this problem. The Hermite-only fit
reduces both interpolation and sixth-order scales, at a much larger
fit cost.

* [1 · All 16 responses, both policies, near decisions and sixth-order transfer](response.md)
  · [counts](response.csv) · [threshold-sensitive orbits](edges.csv)
* [2 · Six trial spaces on both captured fields, extrema, jumps and radial interpolation](fit.md)
  · [summary](fit-summary.csv) · [signed site data](fit-sites.csv)
* [Protocol](protocol.md) · [original seven-leaf diagnostic](../C1-leaves/README.md)
  · [#7 map and scope](../C1/README.md)

## What remains at order six?

This is an estimate of the **potential-induced term only** for the
eight-carbon Schrödinger fixture. At an endpoint where the third
derivative now matches, the differentiated radial equation gives
$[u^{(6)}]=2[V^{(4)}]u$ for that contribution. Brackets mean increasing
radius, outside minus inside. In the density, changing either of the
two orbital factors gives

```math
J_6^{\mathrm{pot}}(\hat n)\simeq 4[V^{(4)}] C(\hat n),\qquad
C=\mathrm{Re}\sum_k w_k\,\psi_{\mathrm{own},k} P_k\psi_k^\dagger .
```

The own factor is the site's normalized active partial wave with its
angular and NMTO coefficients. The other factor is the **full** orbital,
not just the on-site density. Estimate the symmetry-averaged cross
amplitude on each saved ray as the current [potential J5](../C1-leaves/jumps.csv)
divided by four times the corresponding site-mean signed third jump in
[#7's well](../C1/potential.npz), +3710.66 at a or −6268.47 at s.
This gives **0.1114–0.1700 at a** and **0.0551–0.1373 at s** in e/bohr³.
Using site means approximates the small variation between symmetry
images. Use the signed mean fourth jump of each new fit with that same
frozen ray amplitude. The ranges below use all saved rays. The geometry
calculation keeps amplitudes paired with their own cut, not the product
of unrelated worst cases.

| Conventional fit | Mean fourth jump a / s (Ha/bohr⁴) | Estimated J6 at a (10³ e/bohr⁹) | Estimated J6 at s (10³ e/bohr⁹) |
|---|---:|---:|---:|
| Outer only, 2 modes | −524,492 / +177,928 | not leading | +39.2 to +97.7 |
| Both, 2 modes | +215,370 / +336,902 | +96.0 to +146.4 | +74.2 to +185.1 |
| Both, 0 modes | +24,110 / +26,293 | +10.7 to +16.4 | +5.79 to +14.4 |
| Both, 3 modes | −233,069 / +772,203 | −158.5 to −103.9 | +170.1 to +424.2 |
| Both, 4 modes | +996,582 / +1,942,697 | +444.2 to +677.6 | +427.9 to +1,067.1 |

The current space has no third-matched endpoint. In the outer-only
case the hard-radius third jump actually grows from about 3,711 to
6,983 Ha/bohr³. Its fifth-order effect is **not** included in that
row's sixth-order results. The two-carbon field has fit and interpolation
results, not this eight-carbon amplitude map or cubic geometry; these
density estimates are not predictions for the primitive scalar-relativistic
calculation.

### Geometry matters even after the extra pin

At the historical peak scale of 1.859e-7 e/bohr³ the most sensitive
single L4 cuts need about 80,300 and 100,900 e/bohr⁹ at a and s,
respectively. The median incidences instead need about 185,000 and
286,000. There is no nonzero planar centre reference for this even
order. See the [spherical order-six factors](factors6.csv).

Each entry below is a peak **in units of 1e-7 e/bohr³**, except the
percentage. Sum the signed residuals of the sixth terms within each box
before maximizing, including different sites. Weight the candidate boxes
by their true multiplicities, not by the number of intersecting surfaces.
The percentage refers to the cut boxes at fixed L4 (both radii: 2,592;
outer alone: 2,272). It is **not** a count of leaves on a new tree.

| Fit | L4 median | L4 p90 | L4 max | L4 above old scale | L5 max |
|---|---:|---:|---:|---:|---:|
| Outer only, 2 modes (s term only) | 0.576 | 1.302 | 1.538 | 0% | 0.0293 |
| Both, 2 modes | 1.213 | 2.913 | 2.981 | **25.9%** | 0.0679 |
| Both, 0 modes | 0.117 | 0.265 | 0.278 | 0% | 0.00761 |
| Both, 3 modes | 2.500 | 6.070 | 6.676 | 55.6% | 0.127 |
| Both, 4 modes | 6.290 | 16.22 | 16.79 | 82.7% | 0.320 |

For the two-mode, both-ends fit, even the isolated L4 terms can matter:
10.7% of a incidences and 24.4% of s incidences exceed that scale.
Their respective largest peaks are 2.48e-7 and 2.44e-7. Thus some of
the difficulty moves to order six, **not all cuts equally**. At L5
the largest combined estimate is 6.79e-9 for that fit. There is no
direct validation of this sixth-order estimate on a changed density.

## Fit cost versus variation across one leaf

With two free modes at both matched ends the fit RMS increases
**2.43% / 2.21%** (primitive / conventional). The degree-11 radial
interpolation peak on the interval crossing both ends increases from
1.249 / 0.715 mHa to 1.735 / 1.044 mHa. With three modes conventional
fit RMS is nearly unchanged (−0.039%), but this peak is 3.369 mHa.
With zero modes the peaks fall to 0.067 / 0.051 mHa for a fit RMS
increase of 21.45% / 16.32%.

Every fitted shell is itself a polynomial of degree at most 11, so
there is **no** unresolved smooth polynomial on a purely radial interval
strictly within the shell in exact arithmetic. The nonzero errors are for
one polynomial across the inner continuation, the full shell and the
exterior zero. They reflect the entire joined profile, including higher
terms and cancellations. They do not isolate a generic smooth-density
error, and a function polynomial in radius is not generally polynomial
along an oblique Cartesian slice. Potential errors in mHa cannot be
compared directly to a density tolerance.

## Scope and reproduction

The two P6 captures still apply; [fit.py](fit.py) projects each once in
the common degree-11 work basis, then restricts it to the six spaces.
[fit.log](fit.log) records paths, hashes, environment and command.
[residual6.py](residual6.py) joins the fit to the saved geometry and
amplitudes: [per incidence](sixth-cuts.csv), [signed sum per orbit](sixth-sum.csv),
[run log](residual6.log). The first item has its [own commands](response.md#files-and-reproduction).

```sh
zsh /tmp/nmto-lead/C1c/study.zsh residual6.py > /tmp/nmto-lead/C1c/residual6.log 2>&1
```

Only a consistent new radial and basis calculation can determine how
the spline knots, other residuals, common traces and cancellations change.
Bands and charge require the new electronic solution. Actual leaf counts
need direct density interpolation on that field, including the nucleus,
balance and smooth errors omitted here. In particular the 1111 row in
item 1 is **not** a prediction for any of these fits.

Design diagnostic on pymuffintin `1e02beb`. No source changes, new field
capture, radial/band/SCF solve, gate, or push. G-BDMK-1v2 stays FAIL.
