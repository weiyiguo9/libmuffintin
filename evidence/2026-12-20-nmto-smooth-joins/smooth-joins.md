# Smooth joins in the periodic NMTO representation

**Yes for the three-node Schrödinger OMT basis; not necessarily enough for the tree.** At the hard radius $a$, put the first energy moment of the surface source back in real space and subtract it consistently in reciprocal space, including the boundary matrix. At the outer radius $s$, interpolate the radial solution with the actual third and fourth derivatives of the continuation as end conditions. These are different defects. Together the changes give a generically $C^4$ orbital and density at both joins, without a separate density decomposition or four independently prescribed value-and-derivative functions. They do not make the fifth derivative small. In particular, the fitted potential can give a fifth-order term at $s$ large enough to matter on a level-4 box.

**Evidence boundary.** I traced the implementation on `fp-nmto-p6` at `da5b8bf`, checked the jump and resolvent identities below algebraically, and read `D1b/analysis-fix.md` section 2c, `join_and_radial.py`, its log and `sanity-fix.md`. The numerical join data are #6's, on the conventional-cell frozen first corrected step based on `a11aac7`, **not** a P6 run. I use the already captured `P6/records.md` separately to estimate a potential derivative. No solver, finite-difference probe, tree, test or gate was run for this note. File references below are relative to `src/pymuffintin/mto/` unless indicated.

## 1. What actually jumps at the hard sphere

Use Hartree atomic units, $[f]=f_{\rm out}-f_{\rm in}$ along the increasing radius, and a fixed site and $k$. Suppress the common Bloch phase and angular harmonics. Keep the radial channel factors on the **left** and the Lagrange matrices on the **right**. Assume the touching source image is included and first look away from cell seams and other surfaces.

* `periodic.py:108–263,288–328`: $q=k+G$, $t=q^2/2$, $\epsilon_i=E_i-V_0$, $\epsilon_*=-1$ in this fixture, $\delta_i=\epsilon_i-\epsilon_*$, $R_i=(t-\epsilon_i)^{-1}$. Write $F$ for the surface form factors, $B$ for the projected trace of the unnormalised layer $W$, and $C_i=B_i^{-1}$. The sampled boundary and the evaluated envelope use the same split:

  ```math
  B_i=B_*+\Omega^{-1}F^\dagger\,\mathrm{diag}(\delta_iR_iR_*)F,\qquad
  \Phi_i=\left(W_*+\mathcal F^{-1}_{k,G}[\delta_iR_iR_*F]\right)C_i .
  ```

  The synthesis here includes $1/\Omega$. The code stores the full $R_i F C_i/\Omega$ coefficients and multiplies by $\delta_iR_*$ for this evaluation. `reference_values` has the real-space radial factor $-2j_*(r_<)h_*(r_>)$, with $r_<,r_>$ the lesser and greater of $r,a$. The normalisation in `usw.py:205–234,259–345` gives $j h'-j'h=1/r^2$. Its value is continuous and its slope jump after normalisation is $J_i=-2a^{-2}C_i$. The finite Fourier sum has **no** derivative jump at any order.
* `periodic_density.py:213–332` and `shell.py:136–241`: the own-site augmentation is $u_i/u_{0i}(a)-j_i/j_i(a)$ inside and $(u_i-u_{0i})/u_{0i}(a)$ in the shell. The same interpolated $u_i$ crosses $a$. Thus the other jump comes from $j_i/j_i(a)-u_{0i}/u_{0i}(a)$, zero in value and with slope $A_i=j_i'(a)/j_i(a)-u_{0i}'(a)/u_{0i}(a)$. Both terms solve the **node-energy** free equation. Other smooth contributions need not vanish; they cancel in the difference.
* With `kink.py:89–149` and the Schrödinger flux convention, $T_i=A_i+J_i=2a^{-2}K_i$. Here $a^{-2}$ is rowwise. From `nmto.py:77–105` and `electrons.py:170–199`, $w_i=1/\prod_{j\ne i}(E_i-E_j)$, $D=\sum_i w_i K_i^{-1}$, $L_i=K_i^{-1}w_iD^{-1}$. For three distinct nodes at fixed $V_0$,

  ```math
  \sum_i K_i L_i=\sum_i\epsilon_i K_i L_i=0,\qquad
  \sum_i\epsilon_i^2 K_i L_i=D^{-1}.
  ```

  These are divided-difference identities, not an assumption that matrices commute.

For a continuous join of two free solutions of the **same** energy with slope jump $d$, set $y=rf$, $Q=\ell(\ell+1)/r^2-2\epsilon$. From $y''=Qy$, $[f^{(m)}]=p_m(\epsilon)d$ with all coefficients evaluated at $a$:

```math
\begin{aligned}
 p_1&=1,&p_2&=-2/a,\\
 p_3&=Q+6/a^2,&p_4&=2Q'-4Q/a-24/a^3,\\
 p_5&=Q^2+3Q''-10Q'/a+20Q/a^2+120/a^4 .
\end{aligned}
```

Thus $p_3,p_4$ are affine in energy, $p_5=4\epsilon^2+\text{affine terms}$. If both pieces ran at $\epsilon_i$, all jumps through four would vanish in the NMTO sum. Instead the code gives $\sum_i(p_m(\epsilon_i)T_i+[p_m(\epsilon_*)-p_m(\epsilon_i)]J_i)L_i$ through order four. In particular,

```math
 [\psi']=[\psi'']=0,\qquad
 [\psi''']=2\sum_i\delta_i J_i L_i,\qquad
 [\psi^{(4)}]=-(4/a)[\psi'''] .
```

**#6's sign and factor are right.** The mechanism persists at every finite reciprocal cutoff. The **number** is not invariant: $C_i,K_i,L_i$ depend on the retained modes, and the density also depends on the orbital values and the band density matrix. A convergent sequence of values need not converge uniformly in the third derivative at the surface. One cannot interchange the infinite-mode limit and taking the one-sided derivatives. Increasing the field cutoff (4 here) is also not increasing the periodic USW cutoff (9 here, in inverse bohr). At the logged $V_0\simeq0.18169$, two of the three free energies are positive.

In #6's log the maxima of the two vanishing kink moments were $2.22\times10^{-15}$ and $7.34\times10^{-16}$. The reported symmetry-averaged density jumps, in electrons per bohr to the sixth power, were:

| Outward ray | Bond | Antibond | Generic |
|---|---:|---:|---:|
| $[n''']$ at $a=1.4$ | −0.98746 | −0.63776 | −0.85488 |
| $[n''']$ at $s=1.75$ | −0.18911 | −0.07490 | −0.13964 |

Those are consistent with a third-order defect, not evidence for a finite slope jump. Nor did every cutting box refine: #6 counted 1,280 level-4 boxes cutting both radii, 576 marked among them. The local jump model explained some errors very well and missed others. The nuclear corners are a distinct problem.

## 2. Restoring the missing energy moment at $a$

All choices below refer to the **unnormalised** surface source. They change the representation of the same infinite resolvent, not the number of NMTO energy nodes. In each case project the new real-space layer to form its boundary contribution, add the matching reciprocal residual, differentiate that sum for $\dot B_i$, then form $C_i$, the slope and its derivative, $K_i,\dot K_i$ and the NMTO matrices anew. Differentiating the already normalised reference orbital instead would include a derivative of its source strength and would not implement the identities below.

### Preferred: one decaying reference and its energy derivative

Use $W_*+\delta_i\dot W_*$ in real space. It has slope jump unchanged; the derivative layer has zero jumps through two and supplies exactly $-2\delta_i J_i$ at order three and $8\delta_i J_i/a$ at order four. No small-$\delta$ approximation is made in those jumps. The reciprocal residual and boundary data are

```math
\begin{aligned}
 r_i &= R_i-R_*-\delta_iR_*^2=\delta_i^2R_iR_*^2,\\
 B_i &=B_*+\delta_i\dot B_*+\Omega^{-1}F^\dagger\,\mathrm{diag}(r_i)F,\\
 \dot B_i&=\dot B_*+\Omega^{-1}F^\dagger\,\mathrm{diag}(R_i^2-R_*^2)F .
\end{aligned}
```

$\dot B_*$ here means the derivative of the **real-space** projected source, including the self term and all retained translation terms, not the old finite reciprocal derivative. Replacing it by the latter would discard the missing high modes in the boundary matrix. Use the factored residual and a differenced-resolvent identity for its derivative. The existing Fourier coefficients would take multiplier $\delta_i^2R_*^2$. At fixed angular cutoff $F=O(|q|^{-1})$; the Fourier coefficients of the remainder change from $O(|q|^{-5})$ to $O(|q|^{-7})$. The latter series carries the remaining fifth-order defect of a single layer, not a third-order one. The corresponding large-cutoff absolute boundary-tail estimates change from $O(G_{\max}^{-3})$ to $O(G_{\max}^{-5})$ away from poles.

The first generic jump is now fifth. Excluding any own radial interpolant jump at $a$, it is

```math
 [\psi^{(5)}]=4\sum_i\left(\epsilon_i^2 T_i-\delta_i^2 J_i\right)L_i .
```

The second term is still a finite-split error, so this restores the **order**, not the exact fifth derivative. An interior simple knot of the current quintic can contribute its own fifth jump as well.

Cost: share the geometry, harmonics and image walk; evaluate both radial products in one pass using the energy derivatives of the regular Bessel and decaying Hankel functions already available in `usw.py`. Two real reference arrays/contractions instead of one per point block and $k$ (or combine before the node contraction); still **one** batched type-2 NUFFT over the nodes. Budget the extra array in blocking. Boundary setup must differentiate the translated products and their energy-dependent factors. The extra polynomial in distance multiplying the exponential makes the image-cutoff error worth checking independently.

### Other ways to supply it

| Real-space construction | What is left for Fourier space | First generic orbital jump at $a$ | Cost and qualification |
|---|---|---|---|
| Two distinct negative references $\alpha,\beta$, $W_\alpha+(\epsilon_i-\alpha)(W_\beta-W_\alpha)/(\beta-\alpha)$ | $(\epsilon_i-\alpha)(\epsilon_i-\beta)R_iR_\alpha R_\beta$; derivative $R_i^2-R_\alpha R_\beta$ | Fifth; replace $\delta_i^2$ above by $(\epsilon_i-\alpha)(\epsilon_i-\beta)$ | Two decaying sums and two projected traces, shared geometry and one batched NUFFT. No analytic translation derivative. Avoid nearly equal references and slow decay near zero. Good lower-implementation-risk prototype. |
| Exact real-space source at each $\epsilon_i$ | None for an exact periodic Green function; with a smooth local subtraction the reciprocal part must reconstruct the regular periodic remainder, including the window terms | Fifth, $8a^{-2}D^{-1}$ from the free pieces; radial interpolation errors separate | Three source evaluations and boundary constructions here, plus derivatives for the matrices. Simple direct sums only for sufficiently negative energies. At positive energy the naive image sum is not a decaying lattice sum; a periodic resolvent prescription, e.g. Ewald splitting away from poles, is needed. Simply changing `reference_energy` per node is not a solution for this fixture. |

The two-reference construction is exact for the missing jumps because the relevant polynomials are affine, even if neither reference lies near a node. A second term merely proportional to $\delta_i W_*$ is **not** that construction: it changes the slope source. A derivative synthesized only by a finite Fourier sum supplies no jump. Adding a real-space patch only in the tree sampler would make its orbitals differ from the ones used for the matrix elements.

**Matrix consequences.** At finite cutoffs these changes move the projected trace and its energy derivative. The slope contains $-2\,\mathrm{diag}(1/a)C_i$; its derivative contains $+2\,\mathrm{diag}(1/a)C_i\dot B_i C_i$. `nmto.py:149–225` builds the reference overlap and Hamiltonian from this information. The numerical full-potential correction must sample the same new basis, including on overlapping shells, not just use a new density sampler. Update the periodic geometry/node caches and packed shared-window data in `scf.py:1045–1215` consistently. No new parallel level is needed. The old finite-mode two-energy identity in `tests/test_periodic_nmto.py` must include the added projected first moment: the divided difference of $B$ now includes $\dot B_*+F^\dagger\,\mathrm{diag}(R_iR_j-R_*^2)F/\Omega$ in the derivative construction.

The real-image truncation is separate from the reciprocal truncation. Include every touching source image, and check translated evaluations at cell seams: a fixed finite translation list is not exactly Bloch covariant. A seam, an omitted own source, or different image choices for values and traces could dominate the proposed improvement even though the local algebra is correct.

## 3. Restoring the outer radial jet at $s$

The augmentation ends as $(u-u_0)/u_0(a)$ inside and zero outside, with analytic $u_0=A j+B n$. `density.py:31–77`, `_radial_spline.py:26–58`, `potential.py:438–475` and `shell.py:136–241` give one interpolated large radial component and match value, slope and curvature at $s$ in this Schrödinger case. The current third jump is $(u_0'''-\widetilde u''')/u_0(a)$, with the tilde denoting the actual interpolant. Raising the Fourier cutoff cannot repair it.

Write $V=V_0+v$, $Q=\ell(\ell+1)/r^2+2(V-E)$ for the **unreduced** radial function $u$. Differentiation gives

```math
\begin{aligned}
 u'' &= Qu-2u'/r,\\
 u''' &=Q'u+Qu'-2u''/r+2u'/r^2,\\
 u'''' &=Q''u+2Q'u'+Qu''-2u'''/r+4u''/r^2-4u'/r^3 .
\end{aligned}
```

At $s$, $v=v'=v''=0$ by the P6 pins. These formulas, including the centrifugal derivatives, therefore give exactly the free third and fourth derivatives from the same endpoint value and slope. Use the analytic continuation jet there rather than estimating two more derivatives from mesh values. Matching only the third gives $C^3$, generally not $C^4$.

**Interpolation is a separate choice from the degree-seven potential.** The present interpolating quintic with simple interior knots has $n+4$ coefficients for $n$ values and two derivatives at each end. It cannot take two more independent end conditions without changing the space. A concrete option is a single balanced degree-nine interpolant with four derivatives per end, using well-scaled regular-origin data on the inner end; assess conditioning and high derivatives on the logarithmic mesh. A degree-seven space with two left/four right conditions counts correctly but the unbalanced end treatment needs a stability argument on a long mesh. A local alternative is to correct the last interval with a degree-nine Hermite polynomial zero through order four at its left end and zero through two at $s$, supplying only the missing third and fourth jets at $s$. It preserves $C^4$ but can concentrate high derivatives in one short interval; it is not a guarantee of a smaller box error. Any choice must use the same radial representation in the evaluator and the correction integrals.

For the underlying ODE, the first remaining jump is generically fifth: $[u^{(5)}]=-2v'''(s^-)u(s)$ when extended by the free continuation. This follows by differentiating once more: the only discontinuous coefficient is $Q'''$. A polynomial tail has a finite one-sided third derivative, but the pins do not force it to vanish. The interpolated fifth derivative can differ from the ODE value. At $a$ a change of the potential's third derivative can likewise affect the physical fifth derivative; a single smooth interpolant across $a$ need not reproduce it exactly. The proposed endpoint interpolation change alone need not change the radial solve, the boundary jets or $H_{\rm ref},S_{\rm ref}$ at a fixed potential. It can change the sampled correction and density.

## 4. What reaches the tree

For an orbital row continuous through order $m-1$, with $P_k$ the unweighted band density matrix, the first possible density jump is

```math
 [\partial_r^m n]=2\,\mathrm{Re}\sum_k w_k [\partial_r^m\psi_k]P_k\psi_k^\dagger .
```

All mixed products of lower derivatives cancel. The full-potential correction changes the band coefficients, not the spatial matching conditions (`full_potential.py:419ff`, `scf.py:977–1039`). The raw contraction in `periodic_density.py:116–163`, constant rescaling and symmetry averaging do not lower smoothness. The angular factors are smooth on these nonzero-radius surfaces; sums of overlapping $C^4$ terms remain $C^4$, including at intersections. No lower-order jump is forced back into **this** tree input: #6's `mt_bdmk_projection.py` evaluates the basis density directly. A separately projected piecewise MT/Fourier density (`density.py:190–264`) need not have matching traces. Neither is this a proof for a shell-less hard sphere, a scalar-relativistic flux match with a small component, a nuclear cusp, or a cell-wrap error.

Consequently both joins are generically $C^4$, not $C^5$, for the active three-node Schrödinger case. At $s$ the ODE contribution to $[n^{(5)}]$ is $-4v'''(s^-)n_{\rm own}$, where $n_{\rm own}=\mathrm{Re}\sum_k w_k\psi_{{\rm own},k}P_k\psi_k^\dagger$ and $\psi_{\rm own}$ is the continued own partial-wave contribution $u_i(s)/u_{0i}(a)$ summed with the angular, phase and NMTO weights. It is **not** the vanishing augmentation difference and is not in general the total density. The other layers interfere with it.

### Degree 11, level 4: the gain per unit jump versus the actual gain

For a centred, axis-normal planar cut in a box of width $h=0.421305$ bohr, put $J_m=[\partial_r^m n]$ and keep the one-sided Taylor term $J_m z_+^m/m!$. With 12 first-kind Chebyshev roots, $\theta_j=(j+1/2)\pi/12$, evaluating the cardinal weights at the centre gives the following interpolant-minus-exact term:

```math
 e_m(0)=\frac{J_m(h/2)^m}{m!}
 \frac{1}{12}\sum_{j=0}^{5}(-1)^{j+1}\sin\theta_j\cos^{m-1}\theta_j .
```

| Term | Centre error in electrons per cubic bohr, jumps in atomic units |
|---|---:|
| Third | $-1.197\times10^{-6}J_3$ |
| Fifth | $+2.750\times10^{-10}J_5$ |

This recovers #6's third-order transfer and gives a factor $2.30\times10^{-4}|J_5/J_3|$, **not** a universal factor $2.30\times10^{-4}$. At $a$ the old bond term alone was about $1.18\times10^{-6}$. If the new fifth jump were 1–10 in atomic units, its term would be about $3\times10^{-10}$ to $3\times10^{-9}$. The old third jump does not determine that new coefficient. The earlier absolute peak allowance of about $1.86\times10^{-7}$ corresponds to $|J_5|\simeq676$ for this single model term; it is not the tree's high-mode RMS marking criterion.

**There is a concrete risk at $s$.** On the conventional-cell P6 C-1 record, $w=s-a=0.35$, $f=v(a)\simeq-0.68732$, $v'(a)\simeq1.48794$, $v''(a)\simeq-3.52584$. With $x=(r-a)/w$ write the fitted tail as

```math
 v=(1-x)^3 b(x),\quad
 b=f(1+3x+6x^2)+wv'(a)x(1+3x)+\tfrac12 w^2v''(a)x^2
       +x^3[c_0+c_1(2x-1)] .
```

The recorded values $-0.062819,-0.011009$ Ha at $1.701862,1.725763$ bohr determine the remaining linear factor after division and subtraction. They give $b(1)\simeq-45$ Ha, hence $v'''(s^-)=-6b(1)/w^3\simeq+6.3\times10^3$ Ha per cubic bohr. This is a scale estimate from the fitted polynomial, **not** a measured orbital jump. The old `a11aac7` C-1 tail also has a large scale: extrapolating the quadratic $v(s-y)/y^3$ on its last quintic panel from the last three nonzero samples gives about $+2.1\times10^3$ for $v'''(s^-)$.

For the P6 scale the fifth-order centre term is about $6.9\times10^{-6}|n_{\rm own}|$ in atomic units. A cross density as small as 0.027 would reach the old peak allowance. For illustration only, using 0.04–0.25 (the scale of #6's **total** densities at $s$, not a measurement of the P6 cross density) gives $2.8\times10^{-7}$ to $1.7\times10^{-6}$, versus roughly $2.3\times10^{-7}$ from the old bond third jump at $s$. The fifth term may thus erase the apparent gain. Conversely the cross density can be small or cancel. With $h/2\simeq0.21$ versus a 0.35-bohr shell, higher terms cannot safely be dropped for a prediction. Curvature, off-centre cuts, multiple surfaces and radial interpolation also matter. This is neither a maximum-error bound nor a leaf-count forecast.

## 5. Recommendation and verification boundary

I would make this a **separate fp-nmto stage**, not a P6 amendment and not a promise that G-BDMK-1v2 will pass. The source correction is justified independently of the tree: the present finite-cutoff representation throws away a cancellation already paid for by the three energy nodes. It is not necessary to introduce a new four-energy V&D basis to recover that cancellation. Nor would a third-derivative condition alone establish fourth-order matching at the outer radius.

* **Hard sphere: medium-to-large effort, highest integration risk.** Prefer the differentiated reference for a single decay scale; the two-negative-reference version is the simpler alternative if differentiating the translated trace proves costly. The work is in the projected trace, energy derivative, point synthesis and cache/MPI layout together. A sampler-only patch is insufficient. The node-energy Ewald approach is a substantially larger project for no further gain in the first generic jump order here.
* **Outer sphere: medium effort, numerical risk in the interpolant.** Deriving the additional jets is inexpensive. Maintaining stable interpolation from the near-origin mesh to the last shell panel and avoiding a large artificial fifth derivative is the real work. Forcing a third zero derivative on the **potential** or changing the roll-off width would change the OMT trial space and the physics of the fit. That is a separate model decision, not an interpolation fix.
* **Decision before a tree claim.** On frozen fields, measure the actual fifth jets and the errors on representative marked and unmarked cuts, including the own/full contraction at $s$. If the physical fifth term dominates, more formal continuity alone is not the cure; the tree may still need resolution or a local treatment. Cusp and balance costs remain even with perfect joins.

**Do not reopen R1 or I1v2.** At fixed input the split does not redefine $V_0$, the raw interstitial field or the fitted wells. It can change $H_{\rm ref},S_{\rm ref},\Delta H$, bands, represented charge and subsequent SCF history. The outer interpolation alone also affects $\Delta H$ and charge. R1 was a same-numerics refactor comparison; the I1v2 constant-field identity remains a different question, and its finite-basis band ladder is not a reference for these new orbitals.

A new preregistered check should separate (i) analytic one-sided derivatives zero through four of the **represented** orbital and contracted density at both surfaces, including a translated image and overlaps, from (ii) accuracy of values and matrices against an independent converged periodic Green function at negative and positive node energies away from poles. Include $B,\dot B$, slope/kink derivatives, reference matrices, the corrected first step and unnormalised charge on both cells. Check image and reciprocal truncation separately, serial versus packed MPI, and a direct interpolation comparison on fixed boxes against the same new evaluator. A claim about tree cost needs a fresh end-to-end tree check on a consistently regenerated fixture, not the old field's leaf count. These are proposed subjects, not new bounds or results.
