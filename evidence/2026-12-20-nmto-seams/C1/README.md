# C1 — periodic NMTO seam diagnostic

**The fourth energy node is not the first lever on this field.** The hard
sphere's third and fourth density jumps come from the finite resolvent
split, but its fifth jump is mostly radial. At the potential sphere the
fifth jump is dominated by the fitted well. The third jump there is not
well estimated by interpolating exact ODE samples. This is an additive
attribution at frozen matrix coefficients and common traces, not a
prediction of a new solve or a leaf count.

[Draft diff](doc.diff) · [importable map](seams.py) ·
[one-sided data](traces.npz) · [surface log](surface.log)

## What was measured

Base `pymuffintin` `1e02bebca7b5a8cfb2d91446685bf8510458d8eb`.
`tests/bdmk_fixture.py::load_diamond`, unscaled first corrected eight-C
density before regional projection, not converged or charge-normalized.
The archive is the continuous-fit fixture generated with `da5b8bf`,
not the earlier failed tree input. The native `03e4fc1` wheel in the
specified isolated environment was used only to recover the omitted
well and radial inputs. [model.log](model.log) records both SHA-256
digests, zero maximum differences in the free energies and large
radial samples, and $V_0=0.1761994917093716$ Ha. There was no band
or tree solve, acceptance threshold or gate.

Site 0, Cartesian directions $(12,j,k)$ normalized for $0\le j\le12$,
$-j\le k\le j$ (169 points in a diamond symmetry wedge), plus bond
$(1,1,1)$, antibond $(-1,-1,-1)$ and generic $(1,2,3)$, normalized.
Each has 192 inverse symmetry operations, one irreducible Bloch point,
27 translations and 3,785 retained modes. These are **sampled ranges**,
not certified extrema. Entries give **sign followed by minimum to maximum
absolute magnitude** of the outward jump in electrons/bohr$^{3+m}$.
The two representation columns add; no source is counted twice. Total
is the independently differentiated outside trace minus the inside trace.
Endpoints of different columns need not occur on the same ray.

### Hard sphere, 1.4 bohr

| Order | Representation: Fourier | Representation: radial residual | Basis | Potential | Total | Largest source |
|---:|---:|---:|---:|---:|---:|---|
| 3 | −(0.637–0.985) | 0 | 0 | 0 | −(0.637–0.985) | Fourier |
| 4 | +(3.335–4.946) | 0 | 0 | 0 | +(3.335–4.946) | Fourier |
| 5 | −(25.58–29.12) | −(1069–1629) | −(0.107–0.161) | +(1654–2523) | +(559–865) | Potential, partly canceled by radial residual |

The measured third jumps on the three legacy rays are −0.984674,
−0.636997, −0.853533. The Fourier column at order five **includes**
the products of the third and fourth orbital jumps with lower traces.
The radial knot contributes nothing through order four but matters
greatly at five. The fifth jump is not just the kink plus a reference
error.

- Carrying the first energy moment in real space and subtracting it
  consistently in the boundary and reciprocal sums removes orders 3
  and 4. At fixed coefficients this replaces the Fourier fifth column
  by **+1.211 to +1.871**, not by zero. With the basis term the free
  part is +1.104 to +1.710; including the current radial knot leaves
  **+586 to +896**. An exact node layer would remove that remaining
  Fourier part. Increasing a finite cutoff alone does not supply the
  missing discontinuity.
- For references $-1$ and $\beta<0$ distinct, the frozen replacement
  fifth column equals `moment_residual[:,2] + 2*(beta+1)*fourier[:,0]`.
  The two positive free energies prevent nodewise zero residuals, not
  directional cancellation. These numbers do not assume a choice of
  second decay length.
- A fourth node removes the intrinsic quadratic kink moment, worth
  just 0.107–0.161 here with other factors fixed. An interpolant that
  faithfully reproduced the ODE fifth jump would instead **lose** the
  large negative radial cancellation. Matching the model through third
  order at the inner end could remove the positive model column, but
  would also change the residual. Do not subtract that column to forecast
  an actual refit.

### Potential sphere, 1.75 bohr

| Order | Representation: Fourier | Representation: radial residual | Basis | Potential | Total | Largest source |
|---:|---:|---:|---:|---:|---:|---|
| 3 | 0 | −(0.122–0.304) | 0 | 0 | −(0.122–0.304) | Radial |
| 4 | 0 | −(9.207–24.89) | 0 | 0 | −(9.207–24.89) | Radial |
| 5 | 0 | +(130.0–151.0) | 0 | −(1381–3443) | −(1251–3309) | Potential |

The three third jumps are **−0.303774, −0.121875, −0.224377**, not
the old −0.19, −0.07, −0.14. Exact matching to the free third and
fourth jets would remove these orders. It would not prescribe the
interpolated fifth derivative. The model column is the fifth term
for a true ODE continuation at the stored endpoint, not the total
fifth jump. Pinning the tail's third derivative to zero would remove
that model term. A new fit, radial solution, corrections, bands and
charge cannot be inferred by holding the other columns fixed.

The [reconstructed fit](prepare.py) gives $v'''(s^-)=6268.39$ to
$6268.88$ Ha/bohr³ by direct differentiation of the degree-seven
polynomial. At $a$, $v'''(a^+)=3713.08$ to $3713.75$ and
$S'''(a^-)=2.58$ to $2.68$ using doc 01's clamped MT convention.
The model contribution uses twice the potential derivative jump times
the **own** normalized radial value, then the full occupied cross
contraction. The native solve consumes samples, not an analytic inner
third derivative. Changing that reconstruction moves equal and opposite
amounts between the model and radial columns at $a$, not the total.

### Why the radial residual is not purely a spline-degree error

[prepare.py](prepare.py) integrated the continuous shell ODE backwards
from the stored value and slope on the 17 shell sites (DOP853, local
numerical settings in the script). A clamped quintic through those data
used ODE slope and curvature at each end. A second control used a free
wave with the same outer data. Neither replaces the production solution.
Contracting these alternate third jumps with **unchanged** occupations,
normalizations and full surface values on the legacy rays gives:

- Exact-shell control: **+0.01647, +0.00656, +0.01218**.
- Free control: **+0.00000329, +0.00000127, +0.00000240**.

The varying tail clearly drives a spline error in that control, but its
sign and size do not explain the actual third jumps. The control also
uses a local left clamp at $a$, unlike the production global spline.
It does not isolate $v'''$ from the higher derivatives of the tail.

[last_panel.py](last_panel.py) tests the data entering the global spline
without changing its end conditions. A degree-16 Taylor expansion of
$y=ru$ from the stored outer Cauchy data with the fitted polynomial
predicts the penultimate sample. The largest absolute difference divided
by $|u_0(a)|$ is $1.4022\times10^{-6}$. The last retained normalized
Taylor term for site 0 is below $2\times10^{-19}$ in magnitude, an
indicator, not a remainder bound. The actual clamped cardinal weight
in the third jump is $+2.09049\times10^6$ bohr$^{-3}$. The last sample
alone transfers **−0.6720, −0.2687, −0.4969** to the three density
jumps, partially offset by the other data. See [last_panel.log](last_panel.log)
and [outer_third.npy](outer_third.npy) (site then $s,p$ pair, case
production / shell / free, energy). The origin of the mismatch within
the native discretization, including treatment of the sampled well or
endpoint data, was **not** identified. It is part of the measured radial
representation residual, not a fourth independently inferred physics term.

### Interpolation decision

[condition.py](condition.py) and [condition.log](condition.log) use
the actual 721-point mesh. The septic with two left and four right
conditions is unisolvent but the interior infinity-norm condition
number is about $6.14\times10^{180}$. The quintic with two simple
knots at the final two panel midpoints gives 9.77, versus 7.51 today.
Including scaled endpoint rows gives $2.70\times10^{183}$, 8190,
and 265 respectively. The draft gives the count, placement, scaling,
checkerboard solve and uniqueness proof. This favors the enriched
quintic over the unbalanced septic **for conditioning**, not necessarily
for leaf error. Neither new orbital representation was implemented.

## Using the map

Run from the worktree with the environment lines in [surface.log](surface.log)
(including `src` and `tests` on `PYTHONPATH`). No native calculation
or refit is needed to use the delivered `potential.npz`. Import by path:

```python
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np

spec = spec_from_file_location("c1", "/tmp/nmto-lead/C1/seams.py")
c1 = module_from_spec(spec)
spec.loader.exec_module(c1)
directions = np.array([[1., 1., 1.], [1., 2., 3.]])
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
out = c1.density_jumps(0, directions)
a3 = out["a"]["total"][:, 0]
s5_model = out["s"]["potential"][:, 2]
```

Zero-based site in the archive; nonempty Cartesian unit rows, no
wedge restriction. Output `a` and `s` each contain signed arrays
`(ndirection, 3)` for orders **3, 4, 5**. `total = representation +
basis + potential`; `representation = fourier + radial`. The separate
`moment_residual` is the first-moment Fourier replacement, **not**
another contribution. The function is specialized to the eight-C
fixture, caches geometry and local rows, and evaluates all symmetry
images in serial blocks. It returns the named sphere's trace, not
the jump of a ray across two surfaces at once. Hold a fixed image chart
on a periodic face. A truncated translation list is not exactly Bloch
covariant; separate wrap errors were not measured.

[traces.npz](traces.npz) gives `directions` and arrays prefixed by
`a_` or `s_`. In addition to the map keys, `inside` and `outside`
hold orders 0–5, `observed` the direct 3–5 differences, `closure`
observed minus formula, `fd3` the three finite-difference estimates.
The first three rows are always the legacy rays. For a local crossing
use the signed coefficient times $(r-b)_+^m/m!$, with the appropriate
site radius $b$; do not use a universal planar transfer factor. Other
radial knots, smooth variation, intersections, curvature and the cusp
are not contained in these two surface maps.

## Reliability and reproduction

[diagnose.py](diagnose.py) differentiates both sides using elementary
$s,p$ waves, spline derivative objects, every other image including
angular derivatives, and direct retained plane waves. It evaluates the
full Leibniz sum before subtraction. The attribution path uses the
Wronskian, divided differences, the free ODE and direct B-spline basis
derivative evaluation instead. It shares the archive, geometry and
common low traces. The separate checks of layer, free and radial rows
are in [surface.log](surface.log). Model and radial residual are an
algebraic partition; closure cannot validate the model separately.

- Maximum absolute observed minus attributed differences at orders
  3, 4, 5: $a$ (1.0e−15, 5.2e−14, 1.94e−8); $s$ (2.25e−10,
  5.89e−9, 7.53e−7). The largest direct order 0–2 discrepancy is
  4.71e−14. The last radial mesh coordinate exceeds the geometric
  $s$ by about 1.3e−15 bohr. These are observed discrepancies, not
  precision guarantees.
- On 576 transformed points per seam, orbital values differed from
  production `basis_values` by at most 4.84e−14. An independent
  `raw_density` stencil used offsets ±1 through ±5 times 0.003 bohr,
  canceling powers 2, 4, 5 and 6 of the paired differences. The
  maximum third discrepancy was 7.66e−4 at $a$ and 1.30e−5 at $s$.
  This checks the scale and sign, not the final digits. No fourth
  or fifth finite-difference accuracy is claimed. Site 4 with inverted
  rays is also recorded.
- The repository's two-C primitive input is scalar Koelling–Harmon.
  By inspection only, the small and tangential shell components lack
  continuation subtraction and may jump in value at $s$. The large
  component matches flux. No primitive Schrödinger archive was provided;
  no new primitive solve was made.

Commands and environment are at the head of each log. In order:
[input](input.log), [model](model.log), [conditioning](condition.log),
[surface](surface.log), [last panel](last_panel.log). Two superseded
development attempts are retained for provenance: `prepare.log` stopped
on a wrong tuple unpack; `diagnose.log` was interrupted because the
diagnostic reused the last node's free wave for the outside reference
layer, visibly violating value continuity. The corrected code keeps
the reference waves distinct on both sides. Neither attempt supplies
any reported result. No production file or harness record was edited.
