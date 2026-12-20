# C1b — why the radial samples miss the continuous shell ODE

**The native midpoint reconstruction, not an inconsistent boundary jet,
dominates.** The pinned solver intentionally interpolates $rV$ linearly
inside each radial panel. Its RK4 update is consistent with the stored
samples. On the final panel this reconstruction changes the well midpoint
by −0.003863 Ha. Accurate integration of that same reconstructed well
does not resolve the discrepancy with the degree-seven potential.

**Do not infer an improvement from enforcing four derivatives on the
stored samples.** On the bond ray the largest interior fifth jump
rises from 3,972 to **89,609**. With accurate shell samples it rises
from 1,921 to 2,458. A box spanning several alternating jumps sees their
combined effect, not their maximum or the sum of their magnitudes.

[Incremental doc diff](doc.diff) · [sample attribution](origin.log) ·
[all signed knot jumps](knots.csv) · [one-sided derivatives](jets.npz) ·
[full what-if log](knots.log)

## Correction to C1's auxiliary last-panel estimate

The old `C1/last_panel.py` lines 54–62 wrapped fractional centers very
close to zero to nearly one on some operations. It then computed the
image phase relative to this displaced center rather than the canonical
archive site. The evaluated points and orbitals were essentially the
same, but the missing lattice translation changed the Bloch phase by
as much as 2 in complex modulus. [transfer.py](transfer.py) isolates
this using identical normalized radial coefficients in both contractions;
[transfer.log](transfer.log) shows both, including the original jump as
a control. The main `C1/seams.py` map, reported seam measurements,
radial data and cardinal weight already use the right convention or do
not depend on this phase. Only the auxiliary projected numbers below
supersede the C1 README.

| Contribution to $[n^{(3)}]_s$ with **original** common traces | Bond | Antibond | Generic |
|---|---:|---:|---:|
| Last interior sample alone, corrected | −0.828662 | −0.332470 | −0.612077 |
| All shell sample discrepancies together | −0.324067 | −0.129983 | −0.239368 |
| Accurate polynomial shell, two right derivatives | +0.020298 | +0.008110 | +0.014995 |
| Free shell, two right derivatives | +0.00000406 | +0.00000157 | +0.00000296 |
| Actual C1 jump | −0.303774 | −0.121875 | −0.224377 |

The last-sample contribution is **part of** the all-samples row.
Other samples offset much of it. The $1.40223\times10^{-6}$ is an
absolute discrepancy in $u/u_0(a)$, not a fraction of $u(s-h)$.
The original $+2.090487\times10^6$ bohr$^{-3}$ cardinal weight is for
the jump sign outside minus inside.

## 1. Origin: what each numerical choice costs

### Native path and discrete reconstruction

Only object reads of libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`
were used. The Python binding exports the sampled solution and its
boundary value and slope. The radial sampler takes them from the same
normalized solution. The homogeneous solve and its energy sensitivity use
the same arithmetic-radius midpoint rule. The references below are
reproducible without checking anything out:

```sh
L=/Users/zerozaki07/tmp/libmuffintin
git -C "$L" show 03e4fc1:crates/mt-python/src/radial_blocks.rs | nl -ba | sed -n '96,174p'
git -C "$L" show 03e4fc1:crates/mt-dft/src/radial_sampling.rs | nl -ba | sed -n '112,164p'
git -C "$L" show 03e4fc1:crates/mt-sphere/src/valence.rs | nl -ba | sed -n '925,1008p;1031,1048p;1176,1198p;1280,1292p;1344,1348p'
```

[origin.py](origin.py) uses all 48 waves (eight sites, two angular
momenta, three energies). The potential polynomial comes from C1's
eight Taylor coefficients per site, not a fit to the mesh. Terminal
value and slope are the archived data. With $P=ru$, $Q=ru'/2$ in
the Schrödinger case, the two RK middle stages use

```math
V_m=\frac{r_j V_j+r_{j+1}V_{j+1}}{r_j+r_{j+1}},\qquad
P'=P/r+2Q,\qquad Q'=-Q/r+\left[\ell(\ell+1)/(2r^2)+V-E\right]P.
```

For site zero the final midpoint tail is −0.00546620 instead of
−0.00160361 Ha. The largest absolute midpoint discrepancy on any panel
is 0.005380 Ha. Construct each **forward** RK4 transition on the two
columns of the identity and solve backwards with its matrix, not with
a negative RK4 step. The common normalization divides out. Compare
against DOP853 on each panel for both piecewise linear $rV$ and
continuous polynomial $V$, with maximum step one quarter of that
panel, relative and absolute integrator settings $10^{-12},10^{-14}$.
These are solver settings, not acceptance criteria.

| Maximum absolute difference, normalized wave | Penultimate sample | All 17 shell sites |
|---|---:|---:|
| Stored minus inverse native RK4 | 8.91e−15 | 8.30e−14 |
| Native RK4 minus accurate, both linear $rV$ | 2.32e−10 | 1.06e−8 |
| Linear $rV$ minus polynomial, both accurate | 1.40246e−6 | 7.51e−5 |
| Stored minus accurate polynomial | 1.40223e−6 | 7.51e−5 |
| Native minus polynomial midpoint, both RK4 | 1.48827e−6 | 7.57e−5 |
| Polynomial RK4 minus accurate polynomial | 8.60e−8 | 6.58e−7 |

The last two rows are an **alternative path**, not extra errors. For
the site-zero $p$ wave at the first energy, changing the midpoint alone
at fixed RK4 gives −1.48827e−6, offset by +8.60418e−8 of RK4 error on
the polynomial. With the native varying well held fixed, its integration
error is only +2.32e−10. Distinguish reducing step size from improving
the representation of the potential.

The final pair of stored values and native transition imply a slope
within 3.63e−13 of the supplied slope. The analytic continuation matches
normalized value and slope within 2.69e−15 and 4.00e−15; the ODE
curvature differs from the clamp by at most 1.34e−15. These observations
explain the mismatch without a separate endpoint error or native solver
defect. They do not measure absolute radial-solution accuracy starting
at the nucleus.

### Does the sample mismatch explain the whole radial column?

No. Restrict the global quintic to $[a,s]$ and use its actual left slope
and curvature. Since clamped interpolation is linear, hold both clamps
fixed for the sample-only difference. Separately transfer the change
from the accurate shell's left slope and curvature and the tiny right
curvature difference. Contract each orbital difference with the **same
original** common traces through order two, including all Leibniz terms.
The accurate-sample interpolation residual is relative to the continuous
ODE jump, so it excludes the model contribution. Entries are bond /
antibond / generic, in electrons per bohr to the power $3+m$.

| Order | All sample discrepancies | Accurate interpolation residual | Left clamp change | Net radial column |
|---:|---|---|---|---|
| 3 | −0.3241 / −0.1300 / −0.2394 | +0.02030 / +0.00811 / +0.01499 | −5.08e−6 / −2.01e−6 / −3.75e−6 | −0.3038 / −0.1219 / −0.2244 |
| 4 | −34.14 / −12.85 / −24.69 | +9.252 / +3.645 / +6.802 | −0.00134 / −0.00052 / −0.00098 | −24.89 / −9.207 / −17.89 |
| 5 | −1669.52 / −561.44 / −1163.29 | +1804.19 / +691.43 / +1314.02 | −0.104 / −0.037 / −0.074 | +134.56 / +129.95 / +150.65 |

The right curvature term is below 3e−9 across these entries. Maximum
absolute differences of the sums from the C1 radial column are
2.43e−10, 5.17e−9 and 6.00e−7 by order. On the bond ray the
linear-$rV$ approximation with accurate integration contributes
(−0.32403, −34.1335, −1669.03); native RK4 truncation on that potential
contributes (−0.000034, −0.00792, −0.490). The small positive fifth
radial column is a cancellation, **not** a small sample contribution.
See [attribution.npz](attribution.npz) for the signed $3\times3$
arrays keyed as in the log.

## 2. Interior knots of the represented density

The last four hard-region knots, both seams and all 15 interior shell
knots are in [knots.csv](knots.csv). Zero-based archive mesh indices;
$m_1,m_2$ denote newly inserted knots. Columns are the signed fifth
jumps by case. Here are the original data, rounded for comparison:

| Knot | Radius (bohr) | Bond | Antibond | Generic |
|---|---:|---:|---:|---:|
| 700 | 1.324038 | 0.88 | 0.55 | 0.77 |
| 701 | 1.342633 | −6.57 | −4.59 | −5.85 |
| 702 | 1.361489 | 7.48 | 5.00 | 6.58 |
| 703 | 1.380610 | 192 | 129 | 169 |
| $a$ | 1.400000 | 865 | 559 | 752 |
| 705 | 1.419662 | −1520 | −976 | −1315 |
| 706 | 1.439600 | −448 | −280 | −385 |
| 707 | 1.459818 | 74 | 46 | 63 |
| 708 | 1.480320 | 461 | 276 | 389 |
| 709 | 1.501110 | 511 | 298 | 428 |
| 710 | 1.522191 | 413 | 233 | 343 |
| 711 | 1.543569 | 191 | 104 | 157 |
| 712 | 1.565248 | −86 | −47 | −70 |
| 713 | 1.587230 | −324 | −169 | −261 |
| 714 | 1.609522 | −546 | −274 | −435 |
| 715 | 1.632126 | −484 | −234 | −380 |
| 716 | 1.655048 | −536 | −248 | −416 |
| 717 | 1.678292 | 409 | 186 | 314 |
| 718 | 1.701862 | 62 | 29 | 47 |
| 719 | 1.725763 | 3972 | 1656 | 2974 |
| $s$ | 1.750000 | −3309 | −1251 | −2393 |

Orders 3 and 4 single out the seams. At order 5 the whole shell matters:
median interior magnitudes 448 / 234 / 380 are on the scale of half
the hard-seam jump. Knot 705 exceeds $a$ and knot 719 exceeds $s$ in
magnitude on every ray. Neither seam is an isolated peak. Many large
adjacent terms oppose each other. These are not independent leaf errors.

## 3. Frozen-field enriched-quintic experiment

[knots.py](knots.py) keeps the C1 matrices, occupations, normalization,
real and reciprocal layers, continuation and potential fixed. It changes
all sites' large-wave interpolants, including overlapping contributions.
The stored pair uses all 721 values and the original left clamp.
The accurate control uses only the 17 inward-integrated shell samples
and the resulting analytic left slope and curvature at $a$, as in C1.
A neighboring hard interior stays frozen for this control. No control
jump is defined at $a$: the backward solution is **not** spliced into a
new globally matched hard-sphere solution. In particular these are not
new bands, charge, a self-consistent solve or a forecast of tree cost.

The original quintic matches two right derivatives. The enriched version
matches four from the analytic free jet, with no new sampled values,
placing simple knots halfway along each of the final two original panels.
The three columns below give the density jump triples on each ray in
order bond / antibond / generic.

| Samples and right clamp | Third at $s$ | Fourth at $s$ | Fifth at $s$ |
|---|---|---|---|
| Stored, 2 | −0.30377 / −0.12187 / −0.22438 | −24.89 / −9.207 / −17.89 | −3309 / −1251 / −2393 |
| Stored, 4 | −1.30e−9 / −5.21e−10 / −9.64e−10 | +3.67e−8 / +1.85e−8 / +2.99e−8 | −9717 / −3899 / −7177 |
| Accurate, 2 | +0.02030 / +0.00811 / +0.01500 | +9.252 / +3.645 / +6.802 | −1639 / −689 / −1229 |
| Accurate, 4 | −1.30e−9 / −5.21e−10 / −9.64e−10 | +3.66e−8 / +1.85e−8 / +2.99e−8 | −2944 / −1181 / −2174 |

The enriched third and fourth jumps are zero by construction in exact
arithmetic at the mesh endpoint. The small numbers are measured, not
imposed in the diagnostic. The geometric $s$ is 1.3e−15 bohr below
the last mesh point. Unlike the linear attribution, these cases
recompute common traces, accounting for the small generic-ray difference.

| Knot | Stored, 2 | Stored, 4 | Accurate, 2 | Accurate, 4 |
|---|---|---|---|---|
| 716 | −536 / −248 / −416 | −5810 / −2704 / −4516 | −404 / −187 / −314 | −515 / −238 / −400 |
| 717 | 409 / 186 / 314 | 13083 / 5880 / 10046 | 18 / 10 / 14 | 287 / 131 / 221 |
| 718 | 62 / 29 / 47 | −48921 / −21184 / −37097 | 827 / 360 / 627 | −268 / −112 / −203 |
| $m_1$ (1.713812) | no knot | 89609 / 38083 / 67514 | no knot | 2186 / 927 / 1647 |
| 719 | 3972 / 1656 / 2974 | −76274 / −31807 / −57095 | 1921 / 801 / 1438 | −535 / −220 / −400 |
| $m_2$ (1.737882) | no knot | 37068 / 15160 / 27564 | no knot | 2458 / 1002 / 1828 |

The data force large alternating fifth derivatives over short intervals
when the current samples are combined with the free fourth-order jet.
This occurs despite C1's moderate interior collocation condition number.
Accurate shell data avoid that disproportionate growth, but the extra
knots and the model fifth jump remain. The representation change worth
considering first is supplying the polynomial well consistently to the
radial stages, including energy derivatives, before deciding on the
interpolation. This does not select a production implementation.

## Reproduction and limits

From `pymuffintin-fp-nmto` on `nmto-seams` at `65be743` before the
documentation update, use the exact serial environment and commands at
the top of [origin.log](origin.log), [control_delta.log](control_delta.log),
[transfer.log](transfer.log) and [knots.log](knots.log), in that order.
The middle two isolate the C1 auxiliary discrepancy. The scripts use
`../C1` in the packet tree, including `seams.py`, `traces.npz`,
`outer_third.npy` and `potential.npz`, and the same archive as C1.
[control.npz](control.npz) holds all four normalized shell paths and
clamps. No native library was built or modified, no gate or SCF ran,
and no source or harness records changed.

Measurement uses independent direct derivatives of the complete
one-sided expressions, including the angular variation at displaced
centers, all retained plane waves and full product rules before taking
the difference. The two original seam traces are reused from C1.
At simple knots the alternative formula contracts the jump of the
directly evaluated fifth spline derivative with the common orbital.
The maximum absolute discrepancy over all measured simple knots was
1.07e−5 in the enriched stored case; for the original it was 9.18e−7.
Interior jumps through order four were at most 1.09e−11. These are
diagnostic comparisons, not bounds. Three rays do not bound a sphere.

`jets.npz` stores `sides[case,knot,side,ray,order]` (inside, outside;
orders 0–5), `jumps` (outside minus inside), `identity_residual`,
`cases`, `labels`, `radii` and `directions`. New midpoint knots are
absent from the original spaces, so those traces are unmeasured (NaN
in the archive, zero jump in the CSV). The shell-only cases have no
inner data (NaN in the archive, blank in the CSV).
