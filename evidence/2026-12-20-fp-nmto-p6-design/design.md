# P6 · Continuous constrained overlapping-muffin-tin fit

**Design for review, not an implementation or a gate record.** Baseline: pymuffintin `a11aac7329a89db1c64d5629efba01f66454cf1b`, regional export v1 from libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`. All values below are definitions, estimates, or explicitly identified prior observations. No P6 measurements.

**Proposal.** Minimize the volume integral of the squared error of the *superposed* reference. Use all native quintic panels; assemble the mass matrix from geometry, not from hits on a grid. Project the represented field against the basis separately. In particular **the background test function is neither 1 nor the interstitial indicator alone**. A neighbour's tail is present even in the pinned interior. The fit is not the full-potential matrix quadrature.

## 1. Variational problem

### 1.1 Field, wells and admissible variations

Use Cartesian bohr, Hartree, a cell of volume $\Omega$ and $\langle f,g\rangle=\int_{\rm cell}fg\,d^3x$ for real scalar fields. Each site $R$ has nonoverlapping periodic hard balls $H_{RT}$ of radius $a_R$ and potential radius $s_R\ge a_R$; $T$ runs over all translations. Let $I=1-\sum_{RT}1_{H_{RT}}$. A shell function is zero off $a_R<r\le s_R$. Denote its periodic sum at one site by $[f_R](x)=\sum_T f_R(|x-R-T|)$. Values on the separating surfaces have measure zero.

- Outside the balls, the target is the finite **raw** Fourier reconstruction $U(x)=\sum_G U_G e^{iG\cdot x}$, $U_{-G}=U_G^*$, with cell-normalized scalar `raw_components[0]`. Inside $H_{JT}$ it is the exported MT field $M_J(t,\hat n)$. Define $S_J(t)=M_{J,00}(t)/\sqrt{4\pi}$ in the solver convention and $D_J=M_J-S_J$. Remove the monopole by channel, not by subtracting two singular values. Use the same clamped quintic channel interpolation and first-node clipping as `RegionalScalarSampler`. The radial mesh, harmonic convention and cutoff are part of the **target**, not quadrature parameters.
- In the standard notation $V_{\rm ref}=V_0+\sum_{RT}f_R(r_{RT})$, the own well is $S_R-V_0$ in the hard sphere, $v_R$ in the shell, and zero beyond. Consequently $V_{\rm ref}=S_J+\sum_R[v_R]$ **inside** $H_{JT}$, not just $S_J$. Outside it is $V_0+\sum_R[v_R]$. The fixed quantity is the site's own spherical interior, not the spherical average of the entire superposition.
- The unknowns are **one** $V_0$ and independent free controls per site (no symmetry tying). On an active shell use an open degree-five B-spline with all $m_R$ simple interior knots and sixfold ends. There are $m_R+6$ controls. At $a_R$ impose $(S_R(a_R)-V_0,S'_R(a_R),S''_R(a_R))$; at $s_R$ impose $(0,0,0)$. The derivatives are the same fixed five-point inner stencil consumed by the radial construction. No tail for $s_R=a_R$; with one panel the shell is Hermite, not absent.

Write the basis functions as $B_{Ri}$ with zero-based indices. With $h_1$ and $h_2$ the offsets from $a_R$ of the next two distinct breakpoints (repeat the outer one on a single panel), the first three controls at **zero** background are

```math
p_0=S(a),\quad p_1=p_0+h_1 S'/5,\quad
p_2=p_1+h_2(S'+h_1 S''/4)/5 .
```

Each shifts by $-V_0$, not just $p_0$. Set $L_R=\sum_{i=0}^2 p_i B_{Ri}$, $P_R=\sum_{i=0}^2 B_{Ri}$, and $b_{Rj}=B_{R,j+3}$ for $0\le j<m_R$. Then

```math
v_R=L_R-V_0P_R+\sum_j c_{Rj}b_{Rj},\quad
L=\sum_R[L_R],\quad P=\sum_R[P_R],\quad
Y=I U+\sum_{JT}1_{H_{JT}} D_J .
```

The objective, with $v=\sum_R[v_R]$, is

```math
\mathcal J=\frac{1}{\Omega}\left\{
\int_{I=1}(U-V_0-v)^2\,d^3x+
\sum_{JT}\int_{H_{JT}\cap{\rm cell}}(D_J-v)^2\,d^3x\right\}.
```

Thus a hard ball's nonspherical residual is compared with **all** penetrating tails. A row outside every shell can affect $V_0$ or the residual norm even though it cannot adjust a free control. There is no ownership partition of the shell overlaps.

### 1.2 Normal equations and relation to OMTA

Put $b_0=I-P$, $b_\alpha=[b_{Rj}]$ for free controls, $z=(V_0,c)$, $F=Y-L$. The residual is $e=F-\sum_\alpha z_\alpha b_\alpha$ including index 0. Stationarity gives $Gz=d$, $G_{\alpha\beta}=\langle b_\alpha,b_\beta\rangle$, $d_\alpha=\langle b_\alpha,F\rangle$. Explicitly, for free indices $u,w$,

```math
\begin{aligned}
G_{00}&=|I|-2\langle I,P\rangle+\langle P,P\rangle, &
G_{0u}&=\langle I,b_u\rangle-\langle P,b_u\rangle, &
G_{uw}&=\langle b_u,b_w\rangle,\\
d_0&=\int_I U-\langle P,Y\rangle-\langle I,L\rangle+\langle P,L\rangle, &
d_u&=\langle b_u,Y\rangle-\langle b_u,L\rangle .
\end{aligned}
```

Here $|I|=\Omega-\sum_R4\pi a_R^3/3$. The squared residual norm is $\langle Y,Y\rangle-2\langle L,Y\rangle+\langle L,L\rangle-2z^Td+z^TGz$. Divide by $\Omega$ before taking the RMS square root. This list exhausts the integrals; even a triple overlap needs only pair products. A simultaneous constant shift of $U$ and every $S_J$ shifts $V_0$ by the same amount and leaves the relative tails unchanged.

In [Zwierzycki and Andersen, *The Overlapping Muffin-Tin Approximation*, §2, Eqs. (1)–(5)](https://arxiv.org/pdf/0808.0105#page=3), arbitrary radial variations through the entire well and an independently variable constant imply $\bar e_R(r)=0$ at almost every well radius and $\int_{\rm cell}e=0$. Here the **objective** is the same but the **trial space** is not. Free variations only require $4\pi\int_{a_R}^{s_R} r^2 b_{Rj}(r)\bar e_R(r)\,dr=0$. The background variation cancels in each own hard sphere and shifts every inner lift, giving $\int_I e-\sum_R4\pi\int r^2 P_R\bar e_R\,dr=0$. There is no arbitrary interior variation, pointwise spherical residual condition, or separate zero-cell-mean constraint. Adding the latter would change the minimizer. In the no-shell limit OMT fits the represented raw-field interstitial mean.

**Documentation delta.** At `a11aac7`, `README.md` → “MTO interpolation laboratory” (254–256) and “Production recipe” (316–341, 342–386) correctly identify the own well and C² pins but do not derive the constrained first variation, distinguish the summed potential inside a ball, or specify a convergent volume projection. The discrete weighted map, gain limit, thinning and anchor describe P5fix correctly; they are *not* the continuum OMTA equations. Replace that section, distinguish matrix samples from fit moments and update the hydrogen RMS wording (457–459). There is **no tracked `doc/` directory** here; the sibling libmuffintin documentation has no OMTA-fit derivation to correct either. Propose `doc/01_continuous_omt_fit.md` as the canonical local derivation, linked from the README. The harness plan v1 §2.3 specifies pins, not the missing Galerkin equations. No harness edits by this workstream.

## 2. Integrals and numerical construction

### 2.1 Geometry-only blocks — exact for the spline space

Unfold the left periodic sum to one home shell and enumerate **all** intersecting right images with a finite reciprocal-lattice bounding box and a Cartesian distance test. Include nonzero translations of the same site. Zero-separation self terms use the concentric rule; duplicate distinct centres are invalid. A tangency contributes zero. For a site-pair block accumulate each relative translation once in the ordered home integral; obtain the opposite block by transpose. For a diagonal block both $T$ and $-T$ contribute; do not halve them. Do not use the nearest-image distance as an overlap enumerator.

1. **Concentric**: $4\pi\int r^2 f(r)g(r)\,dr$. Split at every breakpoint. Degree at most 12, so seven Gauss–Legendre (GL) nodes per panel are exact. The one-factor integral has degree at most seven.
2. **Two centres** at distance $d>0$: the azimuth-integrated Jacobian is $2\pi rt/d$. On a home panel and a second panel $[u,v]$ integrate

```math
   \frac{2\pi}{d}\int r f(r)
   \int_{\max(u,|d-r|)}^{\min(v,d+r)} t g(t)\,dt\,dr
```

   with empty intervals omitted. Split the outer panel at $d$ and all in-range $|d-u|,d+u,|d-v|,d+v$. Each active bound is affine; the inner integrand has degree at most six, the integrated outer one at most 13. **4 inner × 7 outer GL** is exact. This also covers containment, not just thin lenses. Accumulate local B-spline blocks, not a dense design of point rows.
3. **Indicator**: $\langle I,[f_R]\rangle$ equals the whole-shell integral minus all hard-ball intersections, using the same formula with $[u,v]=[0,a_J]$ and $g=1$. Self hard interiors have zero intersection with the home shell. Together with $|I|$ these rules cover all $I,L,P,b$ products. Precompute the geometric mass and indicator moments before applying the field-dependent pinned coefficients.

**Identifiability.** In a null combination the total variation is zero on both sides of a generic open patch of a shell's outer sphere; avoid all other knot surfaces, which intersect it only on lower-dimensional sets for distinct centres. Other terms there are analytic across the patch. The varying home polynomial, zero outside, must therefore vanish on its last panel. Repeat inward across each simple knot. The entire shell variation vanishes, and its inner value $-\delta V_0$ fixes the background. Independence of the free splines finishes the argument. If all shells are absent, $|I|>0$ suffices. This is exact-arithmetic uniqueness, not a condition-number promise for tiny panels.

Solve the diagonally scaled symmetric system $H=D^{-1}GD^{-1}$, $D_{ii}=\sqrt{G_{ii}}$, $H(Dz)=D^{-1}d$. Use `tensor.eigh` for the scaled spectrum and `tensor.solve` for the square solve. Reject nonfinite entries, nonpositive diagonal or $\lambda_{\min}\le n\epsilon_{\rm mach}\lambda_{\max}$ with the size and spectrum; never shift, pseudoinvert, thin or anchor. Record the spectrum/condition, not a sample-map gain. A useful error scale is $\|\delta z\|_D\le\|D^{-1}\delta d\|_2/\lambda_{\min}(H)$ for fixed geometry. A close spectrum or loss of precision is a finding, not licence to change spaces.

### 2.2 Field moments — smooth pieces, never a sampled step

For each contributing shell basis function $f$ (first three plus free), form just one moment

```math
m_R(f)=\int_{\rm home\ shell} f U\,d^3x
+\sum_{JT}\int_{\rm shell\cap H_{JT}} f(D_J-U)\,d^3x .
```

This formula integrates the smooth continuation on the complete shell and **subtracts that same continuation** in every lens. All projections of $L,P$ use the same moments. The two lens terms have different natural panel boundaries; evaluate them separately. No nearest-site classification of angular quadrature points, FFT-grid mask, or discontinuous integrand.

**Whole-shell raw term (spectral).** Use radial GL split at every native panel times Lebedev on the complete sphere, weights normalized to $4\pi$. Use single-thread type-2 FINUFFT (`isign=+1`, requested precision $10^{-13}$, centred zero-padded mode layout as in `periodic.evaluate_energy_nodes`) at Cartesian points converted to lattice phases. Contract the scalar results with all active test functions at once. Do not interpolate an inverse FFT. The integrand on a panel is a polynomial times a finite sum of entire waves. For one wave the exact angular mean is $e^{iG\cdot R}j_0(|G|r)$; useful for the order estimate, not a second production path.

**Raw subtraction on a lens (spectral).** With axis from $R$ toward $J+T$, let $z$ be axial distance from $R$. Because $d\ge a_R+a_J$, in a home panel cut to $d-a_J<r<d+a_J$ the cap is exactly

```math
z_*(r)=(r^2+d^2-a_J^2)/(2d)\le z\le r,\qquad
\rho^2=(r-z)(r+z),\qquad d^3x=r\,dr\,dz\,d\phi .
```

Use GL in $r$ and in the affine map of $z$; use an **even**, uniform periodic trapezoid in $\phi$, including antipodal pairs. Sample $U$ with the same transform as above. At the pole an individual azimuth has a square-root coordinate. Pairing removes every odd transverse power before radial/polar integration: the pair is proportional to $e^{iG_\parallel z}\cos(\rho G_\perp\cos(\phi-\phi_G))$, entire in $\rho^2$. Equivalently the exact ring mean has $J_0(G_\perp\rho)$. Thus the finite paired sum, not just its limit, is analytic on each mapped panel. There is no algebraic pole or cut error.

**MT addition on a lens (analytic angular, exact inner GL, spectral outer GL).** Work about $J+T$ at MT radius $t$ with polar axis $\hat e$ pointing **back to $R$**. If $r$ is distance to $R$, the ring mean is

```math
\overline{D_J}(t,\mu)=\sum_{\ell>0} P_\ell(\mu)
  \sum_m M_{J,\ell m}(t)Y_{\ell m}(\hat e),
\qquad \mu=\frac{d^2+t^2-r^2}{2dt}.
```

This follows by azimuthal projection onto $m=0$ in the **rotated** frame. Use the stored real-tesseral or complex Condon–Shortley convention consistently and all stored $m$; check the real scalar reconstruction. No new angular interpolation. For each home panel $[u,v]$ integrate

```math
\frac{2\pi}{d}\int_0^{a_J}t\,dt
\int_{\max(u,d-t)}^{\min(v,d+t)}
r f(r)\overline{D_J}(t,\mu)\,dr .
```

Split $t$ at **all** MT spline knots, including the first clipped point, and at the in-range $|d-u|,|d-v|$ where overlap starts or bounds switch. Here $t<d$. With $w=(r-d)/t$, $\mu=-w+t(1-w^2)/(2d)$, the measure becomes $2\pi r t^2\,dw\,dt/d$. The inner degree is $\le6+2\ell_{\max}$, so $\ell_{\max}+4$ GL nodes suffice. This form stays regular if a shell reaches the neighbouring centre. On a panel meeting zero the transformed bounds there are constant ($-1,0,1$); other moving bounds can contain $1/t$. Split a positive panel with moving bounds geometrically if necessary so $t_{\max}/t_{\min}\le2$. The outer rule is **spectral, not necessarily exact**: a generic radial spline need not contain a factor $t^\ell$. Use $\max(12,\ell_{\max}+8)$ GL points per outer panel. This directly integrates the finite harmonic target rather than reconstructing it from `matrix-angular-order` samples.

### 2.3 Global moments and diagnostics

Use the exact integral of the **same finite raw Fourier field**, not an assumed equality to the native masked $G=0$. For a finite Fourier series $A$ define

```math
\mathcal I(A)=\Omega A_0-\sum_{J,G} A_G e^{iG\cdot J}
\frac{4\pi a_J^3}{3}\,\frac{3j_1(|G|a_J)}{|G|a_J} .
```

The zero-argument ratio is 1. Then $\int_I U=\mathcal I(U)$ exactly. A grid multiplication by a step before Fourier truncation, especially for XC, need not commute with truncation followed by analytic restriction. This supersedes that assumption in the P5fix cost sketch. **Do not change** the masked-mean `spherical-mt` recipe or LAPW. For shell-less `omt` solve $V_0=\mathcal I(U)/|I|$; this limit is not the deleted emergency anchor.

For the continuous RMS use $\langle Y,Y\rangle=\mathcal I(U^2)+\sum_J\int_0^{a_J}t^2\sum_{\ell>0,m}|M_{J,\ell m}(t)|^2\,dt$. Form the linear Fourier convolution of $U$ with itself on a zero-padded grid of at least $4\max |g_i|+1$ per reciprocal-index axis (including the doubled support); this FFT is polynomial multiplication, **not** grid quadrature. Use orthonormal MT harmonics and seven-point GL on each clamped radial panel, including the constant first segment. Both terms are exact for the represented inputs up to arithmetic. Subtract a common scalar gauge before accumulating if needed to avoid large offsets; the RMS is invariant. When evaluating the moment difference, account for cancellation at zero: report a roundoff-limited squared norm as such, not a measured tiny residual. A significant negative norm or nonfinite result is an error. No scored criterion uses a near-zero RMS. Drop `maximum_absolute_residual`: a maximum over the old sample rows is not a continuous supremum.

### 2.4 Order choice before any run

For the two frozen layouts and the larger example use the following proposed **production** orders. These are integration orders, not tunable SCF or matrix parameters. Preserve the represented fields and knots when raising them.

| Geometry; envelope in bohr⁻¹ | Whole-shell GL × Lebedev degree (points) | Raw lens GL r × GL z × azimuths | MT lens GL t × GL w |
| --- | ---: | ---: | ---: |
| Primitive 2 C, 7 | 10 × 41 (590) | 28 × 12 × 24 | 12 × 6 |
| Conventional 8 C, 4 | 10 × 29 (302) | 24 × 10 × 20 | 12 × 6 |
| Illustrative 32 C, 12, MT through 6 | 10 × 53 (974) | 34 × 15 × 30 | 14 × 10 |

These choices follow from geometry and bandwidth, not site count:

- A radial panel of width $h$ multiplies a plane wave by a polynomial of degree at most seven. GL10 integrates its product with a degree-12 wave approximation exactly. Here $|G|h/2<0.23$. For larger widths subdivide smooth panels to this scale. For angular degree $L$, the omitted plane-wave tail per mode is bounded by $\sum_{\ell>L}Z^\ell/(2\ell-1)!!$, $Z=G_{\max}s$, using $|P_\ell|\le1$ and the spherical Bessel bound. Multiply by $1+\sum |w|/(4\pi)$ for the integral error. The listed orders give tails below $2\times10^{-15}$ at $Z=12.25,7,21$, respectively, to rounding. Choose the first supported Lebedev degree meeting this series budget using the declared layout envelope (round up to the next integer in bohr⁻¹ if only the mode list is given; allow machine roundoff at the stated envelope). If the available rules cannot resolve the requested bandwidth, report it rather than silently using the largest rule. This limit matters for much higher cutoffs than these examples.
- The raw cap lies within a ball about the tangency point $(d-a_J)\hat d$ of radius $R_c=\sqrt{(a_J/d)(r_{\max}^2-(d-a_J)^2)}$ for $r_{\max}=\min(s_R,d+a_J)$. Here $R_c\simeq0.602$ bohr. For $x=G_{\max}R_c$, the degree-$K$ Chebyshev remainder per plane wave is bounded by $2(x/2)^{K+1}/((K+1)![1-x/(2(K+2))])$ when the denominator is positive (Bessel series). Take the first odd $K$ giving less than $8\epsilon_{\rm mach}$: 23, 19, 29 for the three envelopes, using the same bounding radius for all contributing panels of a given lens. A Cartesian polynomial of degree $K$ is integrated exactly with $K+1$ azimuths, $(K+1)/2$ polar GL and $K+5$ radial GL: the surviving transverse powers are even, the $z$ degree is at most $K$, and after mapping $z$ the radial degree including Jacobian and test spline is at most $2K+8$. The same remainder estimate applies to whole-shell radial GL using $x=|G|h/2$ and $K=12$.
- These are analytic **per-mode** estimates, not a priori errors in Ha on fitted controls. Fourier coefficient norms, NUFFT accuracy, cancellation, MT radial interpolation and the inverse scaled Gram matter. The two real fixtures have $t\ge d-s\simeq1.169$ in MT lenses, native ratios about 1.038 and 1.014, and only $\ell\le2$: the nearest possible rational pole is far outside each mapped interval. Doubling checks the remaining integration error, not the quality of the field itself.

## 3. What changes, what stays

**One fit, one equation.** `mto/omt.py` owns the assembled continuous problem and `fit_omt_shells`. Replace the point/value/weight arguments by the interstitial first moment, per-site shell moments in open-basis order and the field second moment, with the existing geometry, knots and jets. These are the data the solver needs, not a second fit. No compatibility wrapper. Use one set of panel/basis definitions for moments and geometry. `mto/omt_projection.py` can own the regional Fourier/MT integration only; it has no selector or solve. A future continuous tree field would need to supply the same functionals with its own treatment of leaf edges, not feed in grid rows. No DMK implementation in this stage.

- Delete `_control_map`, `_thin_knots`, the sampled design, weight clipping, per-site reductions, gain-15 rule, anchor and its diagnostic. Retain every free control, including zero for a one-panel shell. Keep `free_controls_per_site`, overlap fractions, continuous residual norm and RMS. Replace the sample-system singular extrema by explicitly named scaled-Gram eigenvalue extrema. Keep `OmtShellReference`, periodic tail evaluation, `shell_left_controls`, the fixed jet, native radial meshes, ODE clamp and analytic free continuation.
- In `mto/full_potential.py` separate reading the validated raw coefficients, uncontracted MT channels and monopoles from sampling them for the matrix. Keep exactly one raw-export version check. The old FFT and native sphere **matrix** samples remain; none enters the fit. In `mto/potential.py` pass the coefficient arrays through `sample_nmto_radials` / `fit_omt_radial_wells`, integrate after the extended knots are known, and continue to feed $V_0+v_R$ on the original extended mesh to the radial solver. Keep the current `radial.reference` timing and reference subtraction per orbital piece.
- `mto/scf.py`: for `omt` record `nmto.recipe.reference_constant = "continuous-l2"` (including shell-less OMT), `shell_fit = "c2-quintic"` and `shell_control_policy = "full-mesh-galerkin-v1"` for active shells, both `"none"` otherwise. The policy identifies the moment and order convention above, not an empirical tolerance. Keep `interstitial_projection = "raw"`, `radial_interpolation = "ode-clamped-quintic"`, `reference_potential` and `spherical-mt` annotations. `nmto.scf.reference_fit_rms_hartree` now means continuous cell RMS. No reinterpretation of old checkpoints. Update exports/type documentation in `mto/__init__.py` as necessary; no change to native ABI, `regional.py`, `tensor.py` or the other workstream's files.

## 4. Proposed gate definitions and failure modes

**Do not register “angular projection” or “same crystal” without specifying the target below.** For all comparisons the tail is $v_R$, not $V_0+v_R$. Use the maximum absolute error on the *whole closed interval* per site, not just at knots: convert each difference to local quintic pieces on the common panel partition, evaluate endpoints and all real interior stationary points (quartic roots on unit panels). No fitted shifts, rescaling, site averaging or forced equivalences. Report $V_0$ separately. Nonfinite values, failed solve or a changed problem do not pass.

### Q1 · independent radial projection — retain $10^{-10}$ Ha

Use a single site in a cubic box of side 6 bohr with $a=1,s=1.5$, 17 geometric breakpoints and $x=(r-a)/(s-a)$. A concrete target in Ha on the shell is

```math
U=g(r)+h(r)K_4(\hat n),\quad
g=C-0.4(1-x)^3(1+2x+x^3),\quad C=0.2,\quad
h=16x^3(1-x)^3,\quad K_4=\sum_i n_i^4-3/5 .
```

Set $U=C$ outside the potential sphere. Use a purely spherical interior with the exact $g(a),g'(a),g''(a)$ as pins, e.g. its quadratic Taylor extension. Feed the analytic field on the same whole-shell points as production and its exact exterior integrals; this is a manufactured test of the angular/moment and solve path, **not** an FFT truncation of a compact radial function. For the second moment $\overline{K_4^2}=16/525$; $\bar K_4=0$. No images intersect. The $r=s$ join is a panel boundary.

Independent reference: one polynomial in a local Legendre basis through degree five per interval; enforce continuity through derivative four at simple knots and the six endpoint conditions including the variable background. Scale derivative constraints by local mesh lengths. Solve by constraint null-space QR and weighted least squares, not the production B-spline lift/Gram. Minimize

```math
4\pi\int_a^s r^2(g-V_0-v)^2\,dr+
(\Omega-4\pi s^3/3)(C-V_0)^2
```

with 16-point GL per panel; the omitted harmonic norm is constant. Score $\|v-v_{\rm 1D}\|_\infty\le10^{-10}$ Ha. Both polynomial projections are exact by degree before roundoff; a small, scaled system makes this plausible. **Do not** compare to $g$ itself, hold $V_0=C$, drop the exterior volume or use a cubic invariant with a monopole. The isolated case cannot test clipped anisotropy: an implementation that ignores every penetrating nonspherical moment might pass all three gates. I recommend one targeted unit test, not an extra gate, for a nonzero off-axis lens moment of a regular solid harmonic $t^4K_4$ along [111]. Integrate that Cartesian polynomial independently in the raw-cap coordinates above, versus the rotated MT formula.

### Q2 · symmetry and cell representation — retain $10^{-10}$ and $10^{-9}$ Ha

Use **one manufactured physical field**, not the two tracked SCF starts. Take conventional side $A=6.740879853675$ bohr, fcc primitive rows $(A/2)(0,1,1)$ and cyclic permutations, two sites $0,\tau=(A/4)(1,1,1)$ and the four fcc translations of this pair in the conventional cell. Use the *same* $a=1.4$, $s=1.75$, 16 geometric shell panels and identical 705-node interior mesh ending at $a$ with log increment $\log(1.25)/16$ in both. No site tying.

One exact diamond-symmetric finite series is $U_0=0.2$ Ha and, for **all** signed/permuted conventional triples $n$ of squared length $3,8,11,16$,

```math
G=2\pi n/A,\qquad U_G=0.02\,e^{-|n|^2/10}
\frac{1}{8}\sum_{j=1}^8 e^{-iG\cdot R_j}\ {\rm Ha}.
```

Use that same physical list (all-even or all-odd indices) in the primitive reciprocal basis, $g_i=G\cdot a_i/(2\pi)$. No extra factor four, independent zeroing of $G=0$, grid XC, or remeshing. The normalized structure factor with complete stars enforces the non-symmorphic phases. Retain $G,-G$.

**Clarification needed in the registration:** a finite Fourier field generally has infinitely many MT angular channels. Define the interior target as its **same equivariant finite projection** in both cells, not a claim that a truncated spline/harmonic expansion equals the original wave. Generate local coefficients independently at each centre from

```math
M_{J,\ell m}(t)=4\pi i^\ell\sum_G U_G e^{iG\cdot J}
j_\ell(|G|t)Y_{\ell m}^*(\widehat G)
```

through $\ell=4$ with complete multiplets (only the monopole for $G=0$), then use the common interpolation and jet stencil. This includes the odd local tetrahedral channel and genuine MT lens contributions. If the intended target instead equals the Fourier field pointwise inside too, that requires a different analytic interior oracle; do not mix the two problems.

Reference is **exact symmetry of the minimizer**, not an independent solver. The objective and admissible space are invariant under the diamond group, including the extra translations in the conventional cell. By uniqueness the unconstrained conventional solution repeats the primitive one; restriction multiplies the unnormalized objective by four. Score the largest pairwise site-tail difference within **each** cell against $10^{-10}$ Ha, and the largest mapped primitive/conventional tail difference and $|\Delta V_0|$ against $10^{-9}$ Ha. The stated amplitudes, complete multiplets, analytic Gram and spectrally resolved smooth field leave arithmetic and solve conditioning as the relevant errors. Use identical physical origin, angular conventions, raw bandwidth envelope 4 and order rule; do not let an incomplete star, radial staggering or different basis size masquerade as a failure. This is an invariance test, not absolute accuracy; a common biased projection could pass.

### Q3 · quadrature stability — retain $10^{-7}$ Ha

Use `tests/test_nmto_baseline.py:diamond_input("omt", ...)` (two C, KH, six panels, 459 modes) and `tests/nmto_cubic.py:cubic_diamond_input()` (eight C, Schrödinger, sixteen panels, 341 modes). Build the **first-step field once per fixture**. Reuse identical raw coefficients, knots, pins, uncontracted MT data, cut geometry, solver and NUFFT precision. On each, compare production with **one jointly raised** integration: whole-shell radial 10→20, Lebedev degree 41→83 primitive and 29→59 conventional, double all three raw-lens counts, MT 12×6→24×12 and, for literal all-order coverage, exact GL7→14 and 7×4→14×8 for mass/indicator rules. No change to the FFT layout, radial representation, XC or matrix angular order. Score $\max(|\Delta V_0|,\max_R\|\Delta v_R\|_\infty)\le10^{-7}$ Ha **for each input**.

The raised result is a **dependent convergence comparator**, neither exact nor independent. The estimates in §2.4 and resolved analytic MT panels make the bound credible, not guaranteed. Log the scaled condition and moment changes with the outcome. An unchanged alias, sign/normalization bug, common missing lens or NUFFT/roundoff floor can affect both orders equally. Do not call this convergence of the potential, basis, bands or SCF. Do not solve a new SCF at the raised orders.

### Unscored records

- On the same first-step inputs, report pairwise $v_R$ differences within each crystallographic orbit, with site and radius of the maximum. Quantify **input** asymmetry before calling any difference a solver defect: for a mapping $x\mapsto Qx+\tau$, report the norm of $U_{QG}e^{i(QG)\cdot\tau}-U_G$ over the union of modes (coefficient 2-norm is cell RMS for the raw extension). Also compute the interstitial RMS using $\mathcal I(|\Delta U|^2)/|I|$ under the square root. Map the MT channels too: fcc translations preserve them, inversion plus the basis displacement gives $(-1)^\ell$; report the residual MT norm and differences of the three pins. This separates the supplied grid field from the fit quadrature. If useful, the mapped moment and jet differences propagate linearly through the same Gram matrix.
- Prior [P5fix observations](../P5fix/review.md) already imply unequal hard-radius values: $|v_1(a)-v_2(a)|\simeq1.16\times10^{-5}$ Ha in the primitive case and the two conventional sublattices differ by about $9.0\times10^{-6}$ Ha ([native knots](../P5fix/measurements.md)). The common constant cancels there. Exact equality on these real grids is **not** a legitimate gate. The XC discretization need not interchange the sublattices. Neither those endpoint differences nor counting grid directions alone predicts the new tail mismatch.
- For both cells compare P6 production against unmodified `a11aac7` in the same native environment: first corrected step, unnormalized regional $N_{\rm rep}$ and $N_{\rm occ}$, sorted band levels by matched k and band with max change, native total energy per atom (also report cell total), $V_0$, continuous RMS labelled separately from the old sampled RMS. Reuse archived baseline quantities where present; capture missing quantities, notably the cubic energy, **only after authorization**. No new thresholds, no fit tuning, and no reopening I1 or S1.

## 5. Estimated work and integration surface

### 5.1 Per field / per SCF step

These are **counts, not timings**. For diamond the four nearest neighbours are at $d=\sqrt3 A/4\simeq2.919$ bohr; the next shell is beyond $2s$. The raw cap starts at $d-a\simeq1.519$ bohr, touching 4, 11 or 21 home panels on 6, 16 or 32 logarithmic panels. The larger case assumes an ideal 32-C supercell at the same density, 32 panels, the same hard and potential radii, interior mesh increment $\log(1.25)/32$, cutoff 12 and MT through 6. There are $4N$ **directed** lenses. No symmetry reduction of the field; sharing one angular sample between multiple controls does not multiply the transform count.

| Case | Unknowns | Whole-shell targets | Raw lens targets | Total Fourier values/step | MT ring nodes, upper estimate | Dense Gram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 C | 11 | 70,800 | 258,048 | 328,848 | 20,736 | 0.97 kB |
| 8 C | 121 | 386,560 | 1,689,600 | 2,076,160 | 608,256 | 117 kB |
| 32 C | 993 | 9,973,760 | 41,126,400 | 51,100,160 | 17,687,040 | 7.89 MB |

Counts are $Np\,n_r n_\Omega$ and $4Np_{\rm cap}\,n_r^{\rm cap}n_z n_\phi$. MT upper estimates use the common $t$ partition, at most $p_{\rm cap}+p_{\rm MT}$ intervals, times all $p_{\rm cap}$ potentially active home panels and $n_t n_w$; $p_{\rm MT}=5,13,26$ touched MT panels. Prune empty pairs. The elevated Q3 passes would need about 2.63 and 16.59 million Fourier values. No evaluation per energy or k. Direct point-by-mode evaluation would cost about $1.51\times10^8$, $7.08\times10^8$, $1.83\times10^{12}$ terms (last assumes $\Omega G_{\max}^3/(6\pi^2)\simeq35,750$ modes). Use batched type-2 transforms, never a dense phase table. The main cost is evaluating smooth **raw caps**, not forming the fit. The P5fix sketch counted 7 GL nodes and 110 directions with no explicit lens treatment. Masking those angular samples would be cheaper but would introduce an algebraic cut error.

Budget also one linear convolution on the doubled-support FFT box plus analytic ball factors for RMS, MT norm work linear in its channel/panel count, sparse-support geometric pair assembly and one dense scaled eigensolve/solve of order $1+\sum m_R$. Store only the geometric blocks/spectrum reusable across SCF steps, not a permanent cloud of targets. Reuse geometry within a solve; the jets, raw spectrum, MT data and RHS change every step. The 32-site case is a real cost concern: four doubles per point alone would require about 1.6 GB. Stream fixed **panel** blocks (e.g. up to about 65k points per transform), reuse the spectral layout/plan, and contract locally before publication. No wall-clock or scalability claim. If this cost dominates, analytic Fourier angular reduction is a future optimization, not an alternative fit selectable at runtime.

### 5.2 MPI and ownership

Keep one MPI level and existing `NmtoParallel`. Root owns the export, matrix samples, final Gram solve and diagnostics. Prepare small geometry descriptors and deterministic blocks (site/panel, then ordered neighbour image/panel) independent of rank count. Share read-only packed Fourier and MT arrays through `broadcast_array`; distribute fixed blocks by `parallel.indices`, store disjoint moment vectors in shared slots, and `publish` or `publish_blocks`. Sum by global block index on root, not arrival order. Geometry valid for the run precedes `iteration_windows`; changing coefficients, partial moments and wells live only in that scope. Keep errors inside `local_stage` before the next collective; do not enter collectives from the existing root-only block in `sample_nmto_radials`. Broadcast the final reference and native meshes/wells as now. Rank-private scratch is bounded by a panel batch. Serial uses the same order, not another solver. One thread per rank for transforms and BLAS, no thread pools, rayon, multiprocessing or nested communicators for work.

### 5.3 Test and documentation migration

| Existing path | Effect of P6 |
| --- | --- |
| `tests/test_omt.py:15–107` | Retire sparse-selection/anchor cases and discrete collocation as fit contracts. Use the independent Q1 and continuous manufactured projections. Keep 17/7 full counts, endpoint jets and off-knot comparisons; the historical dense gains are not new gates. |
| `tests/test_omt.py:110–255` | Change radial-extension and exact Hermite/overlap inputs to continuous moments or analytic fields. Keep C² and representable solutions. Replace the arbitrary sampled no-shell mean by the analytic raw integral. No claim of 1e-11 RMS from subtracting nearly equal squared norms; check the physical solution directly. Geometry tests at 258 onward stand. |
| `tests/test_mto_hydrogen_checkpoint.py:29–76` | Use zero exterior and zero nonspherical moments. Keep the spherical interior, −0.2/0/0.2 overlaps, nonzero self-image contributions and nested-space RMS trend. No change to the separately pinned Gamma NMTO/LAPW numbers (not an OMT fit). |
| `tests/test_nmto_scf_input.py:357–407`, `tests/test_nmto_diamond.py` | Update exact annotation strings and replace the anchor/sample singular-value assertions with full-space/Gram checks. Preserve the 32-electron count, pre-normalization charge and occupied-band window, and the independent overlap-rank checks. No tracked numerical band/energy goldens to rewrite here. |
| `tests/test_nmto_mpi.py:160–223`, `tests/test_nmto_potential_mpi.py` | Retain serial/MPI parity for zero and active shells and blocked potential parity. These are not old trajectory pins. Verify uneven ownership and collective lifetimes on the new moment path. |
| `tests/check_nmto_s1.py`, `tests/data/nmto/README.md` | S1v2's 16-row Q1 belongs to the old fit API. Preserve its historical invocation at the recorded revision, not a compatibility mode or a silently redefined gate. Retire the obsolete runner with an explicit history pointer if approved. Retain the input files and independent continuity probe; I1v2's spherical comparison is unaffected. |
| Proposed `tests/check_nmto_p6.py`, `README.md` and `doc/01_continuous_omt_fit.md` | Keep long Q2/Q3 and record capture outside default pytest; document quantities, orders, reference and the distinction between symmetry, quadrature and physics. Coordinate frozen BDMK input provenance with #6; do not regenerate or overwrite their fixtures. |

**Review decisions before implementation:** approve the constrained equation and same-raw interstitial integral, the representation-level Q2 reference, the split quadrature and costs, and the breaking sampled-fit API/diagnostic migration. The three proposed numerical bounds remain unchanged. This note does not register or execute a gate.
