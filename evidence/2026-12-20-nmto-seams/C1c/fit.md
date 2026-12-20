# Smoother OMT potential tails — fit only

Pinning the third derivative at both ends with two free modes raises
continuous fit RMS by **2.43% in primitive diamond and 2.21% in conventional
diamond**. It removes both third-derivative jumps. It does not improve the
centered leaf-sized interpolation: the peak error rises by 39% and 46%,
respectively.

## Procedure

One serial study on the two first-step carbon fields stored in
[`P6/records`](../P6/records/). The field, geometry, and endpoint data match
the corresponding members of `P6/fixed` in the archive CRCs. No OMT or
regional field code changed between P6 and `1e02beb`. No captures were
regenerated. The current-space RMS and background reproduce the stored
fixed-space results at the precision shown below.

- Reuse the [P6 trial-space projection](../P6/trial-space.md). Use the
  continuous cell-volume objective, all periodic overlaps and lens
  corrections, and one joint solve for the background and tail coefficients.
  Use the same degree-11 Bernstein work basis for all six spaces.
- At the hard radius $a$, retain the captured value, slope, and curvature
  pins. Where applicable, pin the third derivative to the interior
  monopole's [doc 01](/Users/zerozaki07/tmp/pymuffintin-mt-bdmk/doc/01_continuous_omt_fit.md)
  clamped quintic. At the potential radius $s$, pin the listed derivatives
  to zero. The rows use the same number of free modes at every site.
- Define a jump as the right trace minus the left trace as radius increases.
  The shell peaks and jump magnitudes below are maxima over sites. The
  shell peaks include the endpoints and real stationary points.
- For each site, interpolate its own well on a radial interval of length
  $6.740879853675/16=0.421305$ bohr, centered at $(a+s)/2=1.575$ bohr. Use
  12 first-kind Chebyshev nodes for degree 11. The interval crosses both
  ends of the 0.35-bohr shell. The well is the clamped MT monopole minus
  the refitted $V_0$ below $a$, the fitted polynomial from $a$ to $s$,
  and zero above $s$. Measure the peak and RMS against this piecewise
  well. Split at both seams and any interior spline knots; integrate the
  squared polynomial error in $dr$ with GL12. Report the worst site for
  each norm.

## Cell fit and shell peaks

Here `outer-c3` pins the third derivative only at $s$. The suffix on
`both-c3` is the number of free modes; it pins the third derivative at
both ends. RMS and $V_0$ are in Ha. Derivative order $k$ is reported in
Ha/bohr$^k$.

| Cell | Space | Degree | Free modes | RMS | Change (mHa) | Change (%) | $V_0$ | Peak abs $v'$ | Peak abs $v''$ | Peak abs $v'''$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primitive | current | 7 | 2 | 0.21458286 | 0 | 0 | 0.41475329 | 7.695 | 145.393 | 10,710 |
| Primitive | outer-c3 | 8 | 2 | 0.22441364 | +9.831 | +4.581 | 0.40100049 | 8.174 | 135.015 | 7,409 |
| Primitive | both-c3-2 | 9 | 2 | 0.21980517 | +5.222 | +2.434 | 0.40814451 | 8.599 | 153.431 | 5,037 |
| Primitive | both-c3-0 | 7 | 0 | 0.26061294 | +46.030 | +21.451 | 0.36199638 | 4.616 | 41.927 | 697 |
| Primitive | both-c3-3 | 10 | 3 | 0.21064830 | −3.935 | −1.834 | 0.41712865 | 10.064 | 245.546 | 10,858 |
| Primitive | both-c3-4 | 11 | 4 | 0.20771210 | −6.871 | −3.202 | 0.42290388 | 11.302 | 330.593 | 17,131 |
| Conventional | current | 7 | 2 | 0.10914354 | 0 | 0 | 0.17619949 | 4.120 | 81.254 | 6,269 |
| Conventional | outer-c3 | 8 | 2 | 0.11413621 | +4.993 | +4.574 | 0.16931455 | 4.421 | 69.214 | 6,985 |
| Conventional | both-c3-2 | 9 | 2 | 0.11155231 | +2.409 | +2.207 | 0.17278753 | 4.613 | 85.500 | 2,892 |
| Conventional | both-c3-0 | 7 | 0 | 0.12695041 | +17.807 | +16.315 | 0.15147099 | 3.373 | 31.059 | 531 |
| Conventional | both-c3-3 | 10 | 3 | 0.10910102 | −0.043 | −0.039 | 0.17611560 | 5.081 | 118.402 | 4,927 |
| Conventional | both-c3-4 | 11 | 4 | 0.10657702 | −2.567 | −2.352 | 0.17996018 | 5.853 | 174.963 | 9,289 |

## Jumps and centered radial interpolation

Jump magnitudes are in Ha/bohr³ or Ha/bohr⁴ as applicable. The last two
columns are in mHa. Signed data for every site are in
[`fit-sites.csv`](fit-sites.csv). Signs agree across sites and cells.
In column order (third at a, third at s, fourth at a, fourth at s)
they are **+ − − −** for current, **+ 0 − +** for outer-c3,
**0 0 − +** for both-c3-3, and **0 0 + +** for the other both-c3 rows.

| Cell | Space | Abs third jump at $a$ | Abs third jump at $s$ | Abs fourth jump at $a$ | Abs fourth jump at $s$ | Interpolation peak | Interpolation RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primitive | current | 3,447 | 10,710 | 2.467e5 | 4.912e5 | 1.2495 | 0.4104 |
| Primitive | outer-c3 | 7,402 | 0 | 6.573e5 | 3.039e5 | 1.6788 | 0.7092 |
| Primitive | both-c3-2 | 0 | 0 | 2.147e5 | 5.593e5 | 1.7350 | 0.5023 |
| Primitive | both-c3-0 | 0 | 0 | 3.032e4 | 3.487e4 | 0.0672 | 0.0230 |
| Primitive | both-c3-3 | 0 | 0 | 9.959e5 | 1.734e6 | 8.0120 | 3.0242 |
| Primitive | both-c3-4 | 0 | 0 | 8.514e5 | 3.493e6 | 18.9541 | 5.2489 |
| Conventional | current | 3,711 | 6,269 | 2.158e5 | 3.013e5 | 0.7154 | 0.2448 |
| Conventional | outer-c3 | 6,983 | 0 | 5.245e5 | 1.779e5 | 1.3609 | 0.5408 |
| Conventional | both-c3-2 | 0 | 0 | 2.154e5 | 3.369e5 | 1.0441 | 0.3265 |
| Conventional | both-c3-0 | 0 | 0 | 2.412e4 | 2.629e4 | 0.0506 | 0.0176 |
| Conventional | both-c3-3 | 0 | 0 | 2.331e5 | 7.722e5 | 3.3693 | 1.1472 |
| Conventional | both-c3-4 | 0 | 0 | 9.968e5 | 1.943e6 | 10.7065 | 3.1202 |

Pinning only the outer seam roughly doubles the inner third-derivative jump
and raises the RMS more than pinning both ends with two modes. The spaces
are not nested. With both seams pinned, three or four modes recover or
improve cell RMS, but raise the outer fourth-derivative jump. Their
interpolation errors are larger, not smaller. The degree-seven Hermite-only
space is the only tested alternative that reduces the interpolation error
in both cells, at a 16–21% fit RMS cost.

The shell polynomial on its own is reproduced exactly by degree 11 in
exact arithmetic. The measured interpolation error comes from joining
different polynomial pieces on the same interval. It includes higher
seam terms and possible cancellation across the two seams, not a
seam-free error from smooth shell variation. It is not a prediction of
density interpolation or leaf count.

[Fit script](fit.py) · [Command and run log](fit.log) ·
[Cell maxima](fit-summary.csv) · [Signed per-site jumps](fit-sites.csv).
One fit-only run. No radial, band, SCF, tree, or acceptance-gate execution.
