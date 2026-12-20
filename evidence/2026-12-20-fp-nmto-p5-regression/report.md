# First corrected FP-NMTO iteration: cubic diamond charge regression

**The collapse starts in P5's OMT tail fit.** The eight-carbon cell gives 32.1854262 represented valence electrons at P3, 32.2080459 at P4 and 17.0727121 at P5 for 32 occupied electrons. The discrepancy is already present before charge normalization, not introduced by saving or reloading an archive. Substituting only the P4 linear shell fit in the P5 process restores **32.2080324**. The original P5 radial splines, analytic free continuation, raw interstitial field, orbital evaluator, matrix correction, occupations and projection are left in place in that experiment.

This is a first-step investigation, not SCF convergence or a gate run. All work was under `/tmp/nmto-lead/regression/`; no fixture was written. No change to the repository or a proposed production fix was applied.

## Eight-carbon conventional cell

One symmetry-reduced k point, fractional (0.25, 0.25, 0.25), weight 1, from the shifted 2 × 2 × 2 mesh. LDA-PW92, Schrödinger, hard/outer radii 1.4/1.75 bohr, field cutoff 4 inverse bohr, USW cutoff 9 inverse bohr, l ≤ 1, energy nodes −0.35, 0.25, 0.85 Ha. Quantities below are per cell. N_rep is the regional electron count **before** normalization or core addition. The anti-Hermitian diagnostic is the norm of the difference from the adjoint, without a factor 1/2. Eigenvalues are those of the reference overlap before Löwdin orthogonalization. Time includes setup.

| Code | N_occ | N_rep | N_rep − N_occ | V₀ (Ha) | μ (Ha) | min λ(S) | max λ(S) | ‖ΔH − ΔH†‖F (Ha) | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P3 | 32.000000000 | 32.1854261971 | 0.1854261971 | 0.1634106462 | 0.4040424198 | 2.28558616 | 6.27431141 | 0.0137061623133 | 68.41 |
| P4 | 32.000000000 | 32.2080459443 | 0.2080459443 | 0.1909037194 | 0.3800735201 | 2.24257595 | 6.06843773 | 0.0168756474649 | 74.53 |
| P5 | 32.000000000 | 17.0727121383 | -14.9272878617 | 0.1915216702 | 1.2743461257 | 0.585368593 | 775.719854 | 33.0085367052 | 73.58 |
| P5 + P4 linear fit | 32.000000000 | 32.2080323616 | 0.2080323616 | 0.1909037194 | 0.3800742480 | 2.24257595 | 6.06843773 | 0.0168755347777 | 70.32 |

### Weighted OMT fit

There are 181,407 input rows, 17 knots per site and 1 + 8 × 15 = 121 unknowns including the shared constant. The rank and singular values below come from the solver's actual weighted least-squares call (NumPy, rcond=None), not the normal equations. A relative 1e-12 count gives the same ranks. The displayed condition ratios are on the **retained** subspace only; none of these cubic designs is full rank. The maximum residual is the unweighted maximum absolute residual on the fit rows.

| Code | Columns | Rank | Weighted RMS (Ha) | Max abs residual (Ha) | σ₁ | Last retained σ | σ₁ / last retained σ | Max abs free control (Ha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P3 | 121 | 68 | 0.12026678927 | 0.34680503373 | 14.2574457 | 9.932733e-2 | 143.540009 | 1.0193935060 |
| P4 | 121 | 68 | 0.099001277632 | 0.47451118743 | 14.2574457 | 9.932733e-2 | 143.540009 | 0.88853381285 |
| P5 | 121 | 84 | 0.098636718505 | 0.30026452420 | 14.2331394 | 1.131582e-8 | 1.25780881e+9 | 170643.19076 |
| P5 + P4 linear fit | 121 | 68 | 0.099001277632 | 0.47451118743 | 14.2574457 | 9.932733e-2 | 143.540009 | 0.88853381285 |

The P4 fit already has missing directions, so rank deficiency alone is not the discriminator. Its last retained singular value is 0.09933. P5's last eight retained singular values span 2.55e-6 down to 1.13e-8, after a jump down from 9.87e-4. Even the smallest of these is above the default numerical rank cutoff (about 5.73e-10 in absolute units). The solve can use weakly constrained combinations of quintics to reduce the residual at the sampled points while producing enormous values in between. The weighted RMS improves slightly from 0.09900 to 0.09864 Ha, even as the largest free coefficient reaches 170,643 Ha.

### Boundary data and evaluated tails

The left boundary data are modest and nearly identical across equivalent sites. The fitted tails are not. Values below are extrema **on the 17 solver knots**, not control coefficients or extrema on a finer grid. Units are Ha and bohr.

| Site | P5 V_sph(a) | P5 V′_sph(a) | P5 V″_sph(a) | P4 max abs tail | P5 minimum tail | P5 maximum tail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C-1 | -0.5111249 | 1.4879380 | -3.5258418 | 0.702028599 | -59.000448082 | 0.000030875827101 |
| C-2 | -0.5111249 | 1.4879380 | -3.5258418 | 0.887896213 | -610.82936021 | 8184.5807475 |
| C-3 | -0.5111249 | 1.4879380 | -3.5258418 | 0.888533813 | -610.71161049 | 8183.0043892 |
| C-4 | -0.5111249 | 1.4879380 | -3.5258418 | 0.887727779 | -610.85528922 | 8184.9301019 |
| C-5 | -0.5111159 | 1.4880444 | -3.5286762 | 0.702019570 | -26488.137277 | 75589.523667 |
| C-6 | -0.5111159 | 1.4880444 | -3.5286762 | 0.702019570 | -26495.199801 | 75609.677960 |
| C-7 | -0.5111159 | 1.4880444 | -3.5286762 | 0.702019570 | -26494.538644 | 75607.787259 |
| C-8 | -0.5111159 | 1.4880444 | -3.5286762 | 0.702019570 | -26517.945364 | 75674.595223 |

At C-8 the knot values reach −26,518 and +75,675 Ha, despite an interior boundary value near −0.511 Ha. The individual C-1 knots requested below are less extreme but show the same problem. These are the relative tails v_R, not V₀ + v_R. The end at s is pinned to zero.

| Node | r (bohr) | P3 | P4 | P5 | P5 + P4 linear fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.4000000000 | -0.67453552598 | -0.70202859912 | -0.70264654998 | -0.70202859912 |
| 1 | 1.4196618488 | 8.8817841970e-16 | 4.4408920985e-16 | -0.32618465321 | 4.4408920985e-16 |
| 2 | 1.4395998320 | 0.0000000000 | -4.4408920985e-16 | -0.013324021501 | -4.4408920985e-16 |
| 3 | 1.4598178279 | -1.6653345369e-16 | 0.0000000000 | -0.000019119676474 | 0.0000000000 |
| 4 | 1.4803197688 | 3.8857805862e-16 | 6.6613381478e-16 | -0.000010097458705 | 6.6613381478e-16 |
| 5 | 1.5011096427 | 3.3306690739e-16 | -6.6613381478e-16 | -0.83006361036 | -6.6613381478e-16 |
| 6 | 1.5221914932 | 1.1102230246e-16 | -2.2204460493e-16 | -22.358891849 | -2.2204460493e-16 |
| 7 | 1.5435694210 | 1.1102230246e-16 | -9.4368957093e-16 | -59.000448082 | -9.4368957093e-16 |
| 8 | 1.5652475842 | 4.4408920985e-16 | 4.5970172113e-16 | -24.618652116 | 4.5970172113e-16 |
| 9 | 1.5872301994 | -0.35341582832 | -0.54389340811 | -1.2033448708 | -0.54389340811 |
| 10 | 1.6095215424 | 0.0000061940588565 | 0.0000061940589379 | -0.0033297611906 | 0.0000061940589379 |
| 11 | 1.6321259489 | 0.0000090001292341 | 0.0000090001292444 | -0.000093453358344 | 0.0000090001292444 |
| 12 | 1.6550478158 | 0.000011018225464 | 0.000011018225487 | 0.000030875827101 | 0.000011018225487 |
| 13 | 1.6782916014 | 0.000013379379122 | 0.000013379379074 | 0.000012323160815 | 0.000013379379074 |
| 14 | 1.7018618268 | 0.000014883103919 | 0.000014883103970 | 0.000012993108261 | 0.000014883103970 |
| 15 | 1.7257630767 | 0.000017422377112 | 0.000017422377100 | 0.000017750121450 | 0.000017422377100 |
| 16 | 1.7500000000 | 0.0000000000 | 0.0000000000 | 0.0000000000 | 0.0000000000 |

### Corrected bands and occupations

Energies in Ha, occupations per band including the spin degeneracy. All 32 P5 eigenvalues lie above the highest interpolation node (0.85 Ha), including the nominally occupied subspace. The lowest overlap eigenvalue remains positive. There is no failure of the occupation sum or of the positivity test.

| Band | P3 ε | P3 occ | P4 ε | P4 occ | P5 ε | P5 occ | P5 + P4 linear fit ε | P5 + P4 linear fit occ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -0.3231746951 | 2.0000000000 | -0.3570871912 | 2.0000000000 | 0.8669541281 | 1.9999999972 | -0.3570858874 | 2.0000000000 |
| 2 | -0.1888235124 | 2.0000000000 | -0.2278799788 | 2.0000000000 | 0.8681354738 | 1.9999999970 | -0.2278783224 | 2.0000000000 |
| 3 | -0.1888109300 | 2.0000000000 | -0.2278501368 | 2.0000000000 | 0.9050322752 | 1.9999999809 | -0.2278484809 | 2.0000000000 |
| 4 | -0.1817282216 | 2.0000000000 | -0.2069603461 | 2.0000000000 | 1.0836058377 | 1.9998557466 | -0.2069597918 | 2.0000000000 |
| 5 | -0.0321053159 | 1.9999999993 | -0.0703060990 | 1.9999999997 | 1.0838637262 | 1.9998538747 | -0.0703045140 | 1.9999999997 |
| 6 | -0.0315850268 | 1.9999999993 | -0.0696785698 | 1.9999999997 | 1.0935465283 | 1.9997628817 | -0.0696769897 | 1.9999999997 |
| 7 | -0.0225290259 | 1.9999999989 | -0.0420928275 | 1.9999999986 | 1.0974998633 | 1.9997110655 | -0.0420924590 | 1.9999999986 |
| 8 | 0.1020142882 | 1.9999994472 | 0.0650992269 | 1.9999997106 | 1.0982540599 | 1.9996999634 | 0.0651009249 | 1.9999997106 |
| 9 | 0.1022019672 | 1.9999994420 | 0.0653749324 | 1.9999997066 | 1.1146477014 | 1.9993191132 | 0.0653766209 | 1.9999997066 |
| 10 | 0.1052281964 | 1.9999993508 | 0.0726274669 | 1.9999995784 | 1.1192075262 | 1.9991448302 | 0.0726287731 | 1.9999995784 |
| 11 | 0.1112300503 | 1.9999991236 | 0.0937188453 | 1.9999987896 | 1.1219125755 | 1.9990210402 | 0.0937189680 | 1.9999987897 |
| 12 | 0.1459538291 | 1.9999950260 | 0.1013549488 | 1.9999982269 | 1.1233752461 | 1.9989468015 | 0.1013571777 | 1.9999982268 |
| 13 | 0.1558615154 | 1.9999918370 | 0.1347451196 | 1.9999905857 | 1.1605135128 | 1.9932745193 | 0.1347454297 | 1.9999905859 |
| 14 | 0.1567720215 | 1.9999914568 | 0.1355816999 | 1.9999901835 | 1.1914623237 | 1.9687824484 | 0.1355820114 | 1.9999901837 |
| 15 | 0.2452111561 | 1.9992889527 | 0.2170039616 | 1.9994246997 | 1.1985059380 | 1.9558941101 | 0.2170048840 | 1.9994246941 |
| 16 | 0.2472307544 | 1.9992134305 | 0.2192129377 | 1.9993575382 | 1.1989350179 | 1.9549591794 | 0.2192138540 | 1.9993575322 |
| 17 | 0.5750643499 | 0.00038659124468 | 0.5542485927 | 0.00033021335866 | 1.3341964775 | 0.095530100567 | 0.5542492368 | 0.00033021474267 |
| 18 | 0.5769701745 | 0.00035145941942 | 0.5562139625 | 0.00029931183388 | 1.3720872170 | 0.014974258032 | 0.5562146113 | 0.00029931301750 |
| 19 | 0.5864372901 | 0.00021894153809 | 0.5674509818 | 0.00017066444498 | 1.3772674872 | 0.011577100039 | 0.5674514855 | 0.00017066635750 |
| 20 | 0.5870249440 | 0.00021260271117 | 0.5681145346 | 0.00016509556083 | 1.3808391618 | 0.0096928880467 | 0.5681150892 | 0.00016509699085 |
| 21 | 0.5877142038 | 0.00020540134152 | 0.5684548866 | 0.00016231002733 | 1.6118092180 | 9.3996575610e-8 | 0.5684552291 | 0.00016231315446 |
| 22 | 0.5950802822 | 0.00014212309586 | 0.5762913720 | 0.00010969571379 | 1.6701730241 | 5.0787648520e-9 | 0.5762916769 | 0.00010969803359 |
| 23 | 0.6920065682 | 0.0000011167802409 | 0.6714202355 | 9.4300989772e-7 | 1.6716639262 | 4.7139348751e-9 | 0.6714209815 | 9.4300904210e-7 |
| 24 | 0.6920831647 | 0.0000011125113462 | 0.6714317754 | 9.4246593890e-7 | 1.7415948521 | 1.4284097846e-10 | 0.6714325133 | 9.4246546685e-7 |
| 25 | 0.6943579096 | 9.9290801658e-7 | 0.6795767302 | 6.2719167799e-7 | 1.7450445510 | 1.2021081966e-10 | 0.6795769384 | 6.2720797269e-7 |
| 26 | 0.7072350317 | 5.2153801098e-7 | 0.6848824707 | 4.8104713051e-7 | 1.7464038822 | 1.1231197262e-10 | 0.6848833497 | 4.8104349556e-7 |
| 27 | 0.7098527883 | 4.5755374930e-7 | 0.6942029771 | 3.0185296197e-7 | 1.7518421609 | 8.5572719354e-11 | 0.6942032792 | 3.0185938738e-7 |
| 28 | 0.7109638852 | 4.3282761527e-7 | 0.6954686234 | 2.8334286824e-7 | 2.0816944997 | 5.8841374050e-18 | 0.6954689177 | 2.8334901008e-7 |
| 29 | 0.7537952706 | 5.0844423537e-8 | 0.7370788046 | 3.5380073916e-8 | 2.0868865287 | 4.5387820419e-18 | 0.7370792714 | 3.5380535639e-8 |
| 30 | 0.7555933956 | 4.6472660949e-8 | 0.7405378544 | 2.9760924851e-8 | 2.2359623267 | 2.6290539916e-21 | 0.7405382472 | 2.9761423474e-8 |
| 31 | 0.7559283983 | 4.5700720695e-8 | 0.7409458005 | 2.9160031463e-8 | 2.2363052374 | 2.5843616793e-21 | 0.7409461907 | 2.9160523719e-8 |
| 32 | 0.7589276787 | 3.9336390175e-8 | 0.7499553472 | 1.8584383902e-8 | 2.3041635226 | 8.6861905784e-23 | 0.7499554063 | 1.8585005346e-8 |

## Isolation and mechanism

The scratch swap imports only `308638e/src/pymuffintin/mto/omt.py` under a separate module name. It replaces `potential.fit_omt_shells` for this process, passing the first column of the P5 hard-sphere jets as the P4 value boundary condition. Both the radial solve and the correction see this **same** linear reference. No P4 density, free-wave, projection or eigensolver code is substituted. It is an ablation, not a proposed reversion.

- The swapped charge differs from P4 by −1.35827e-5 e/cell; the maximum absolute difference over the 32 corrected energies is 2.22895e-6 Ha. The anti-Hermitian norm drops from 33.00854 to 0.016876 Ha. This isolates the P5 reference fit rather than the radial interpolation or the P4 unmasking.
- The P5 constant itself changes by only about 0.000618 Ha from P4. The instability is in the **radial shape**. The largest overlap eigenvalue rises from about 6.07 to 775.72. The rise in the pre-projection correction defect, out-of-window spectrum and loss of represented charge follow from using the pathological wells. Neither a rescaling nor merely suppressing the anti-Hermitian part repairs the reference.
- The swap isolates the fitted reference as a whole. It does not measure separate shares of the error attributable to propagation through the radial solve and through shell subtraction.

### Source locations at 8335e95

1. [potential.py:338–374](8335e95/src/pymuffintin/mto/potential.py#L338) uses **every** native radial extension node as a fit knot, but the fit rows come from the field-compatible exterior grid and the existing hard-sphere quadrature. At field cutoff 4 the exterior points come from an 11³ midpoint grid. Most hard-sphere rows constrain no shell at all. Many radii repeat, and the number of radial unknowns is not tied to the information in those rows.
2. [omt.py:305–310, 324–351](8335e95/src/pymuffintin/mto/omt.py#L305) opens the quintic knots, fits the free columns `basis[:, 3:-3]`, and at line 342 sends that weighted design to an unconstrained least-squares solve. The only rank cutoff is the default in [tensor.py:153–158](8335e95/src/pymuffintin/tensor.py#L153). The six endpoint constraints are not a bound on excursions in weak directions. Lines 349–351 install the fitted coefficients directly. The residual at lines 352–359 only sees the fit rows.
3. [potential.py:375–382, 424–426](8335e95/src/pymuffintin/mto/potential.py#L375) samples V₀ + v_R at the native shell radii for the radial solver. Independently [full_potential.py:381–393, 511–525](8335e95/src/pymuffintin/mto/full_potential.py#L381) evaluates the tail between knots on the shell subtraction panels. Both consumers see excursions poorly constrained by the original fit.
4. [scf.py:973–979, 1004–1026](8335e95/src/pymuffintin/mto/scf.py#L973) measures the anti-Hermitian norm, Hermitian-projects the correction, fills the bands, then counts the projected valence density. A normalization factor of about 1.8743 would hide the lost count in the subsequent output density. N_occ = 32 only asserts that the corrected bands were filled to 32 in the reference metric.

## Two-atom P0 fixtures

Neither route has the eight-atom charge collapse. Both already underrepresent the occupied charge by roughly 0.46–0.52 e/cell at P3; these are not exact charge or material-accuracy references. P4 changes bands, most visibly the spherical-MT Γ minimum. P5 changes the two-atom OMT bands by up to 5.715 mHa and N_rep by −0.001172 e/cell relative to P4. Its 11-column fit remains full rank. The P5 spherical-MT band differences are at floating-point scale. The “prior stage” column is the largest absolute difference at matching k and sorted band index over 24 energies, without alignment.

| Route | Code | N_occ | N_rep | N_rep − N_occ | Max abs band change vs prior stage (Ha) | Fit rank/cols |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spherical-mt | P3 | 8.00000000 | 7.53281853363 | -0.467181466 | — | — |
| spherical-mt | P4 | 8.00000000 | 7.53605311815 | -0.463946882 | 0.267811268 | — |
| spherical-mt | P5 | 8.00000000 | 7.53605333858 | -0.463946661 | 1.33226763e-15 | — |
| omt | P3 | 8.00000000 | 7.48338944035 | -0.516610560 | — | 11/11 |
| omt | P4 | 8.00000000 | 7.48398907794 | -0.516010922 | 0.0105561694 | 11/11 |
| omt | P5 | 8.00000000 | 7.48281729248 | -0.517182708 | 0.00571454412 | 11/11 |

### spherical-mt — corrected bands (Ha)

| k | Band | P3 | P4 | P5 |
| --- | ---: | ---: | ---: | ---: |
| (0, 0, 0) | 1 | -0.32911069715 | -0.59692196526 | -0.59692196526 |
| (0, 0, 0) | 2 | -0.22180946009 | -0.22703771796 | -0.22703771796 |
| (0, 0, 0) | 3 | -0.21715052864 | -0.22060293093 | -0.22060293093 |
| (0, 0, 0) | 4 | -0.21678151570 | -0.22019556416 | -0.22019556416 |
| (0, 0, 0) | 5 | -0.01867294253 | -0.02160712290 | -0.02160712290 |
| (0, 0, 0) | 6 | -0.01736240645 | -0.02027587771 | -0.02027587771 |
| (0, 0, 0) | 7 | -0.01361562004 | -0.01500132771 | -0.01500132771 |
| (0, 0, 0) | 8 | 0.12141431758 | 0.11442023678 | 0.11442023678 |
| (0, 0, 0.5) | 1 | -0.55798240744 | -0.56283221327 | -0.56283221327 |
| (0, 0, 0.5) | 2 | -0.44359915088 | -0.44584742345 | -0.44584742345 |
| (0, 0, 0.5) | 3 | -0.27469542316 | -0.27921126163 | -0.27921126163 |
| (0, 0, 0.5) | 4 | -0.26767534501 | -0.27041514512 | -0.27041514512 |
| (0, 0, 0.5) | 5 | 0.04436452784 | 0.04025070327 | 0.04025070327 |
| (0, 0, 0.5) | 6 | 0.05014107356 | 0.04849920721 | 0.04849920721 |
| (0, 0, 0.5) | 7 | 0.07671641746 | 0.06550924362 | 0.06550924362 |
| (0, 0, 0.5) | 8 | 0.14779731862 | 0.14339803640 | 0.14339803640 |
| (0, 0.5, 0.5) | 1 | -0.48318134966 | -0.49059237870 | -0.49059237870 |
| (0, 0.5, 0.5) | 2 | -0.46974388398 | -0.47108955053 | -0.47108955053 |
| (0, 0.5, 0.5) | 3 | -0.32899229490 | -0.33252548331 | -0.33252548331 |
| (0, 0.5, 0.5) | 4 | -0.32568788765 | -0.32887062438 | -0.32887062438 |
| (0, 0.5, 0.5) | 5 | 0.07324791388 | 0.06513728999 | 0.06513728999 |
| (0, 0.5, 0.5) | 6 | 0.08139606302 | 0.07269494788 | 0.07269494788 |
| (0, 0.5, 0.5) | 7 | 0.11889411859 | 0.11543614564 | 0.11543614564 |
| (0, 0.5, 0.5) | 8 | 0.12203389158 | 0.11931263604 | 0.11931263604 |

### omt — corrected bands (Ha)

| k | Band | P3 | P4 | P5 |
| --- | ---: | ---: | ---: | ---: |
| (0, 0, 0) | 1 | -0.62604240506 | -0.63366363520 | -0.63937817931 |
| (0, 0, 0) | 2 | -0.21007363115 | -0.21834398721 | -0.21981822575 |
| (0, 0, 0) | 3 | -0.19800953966 | -0.20483353681 | -0.20678825736 |
| (0, 0, 0) | 4 | -0.19696867397 | -0.20370697207 | -0.20568126913 |
| (0, 0, 0) | 5 | -0.00558963017 | -0.01064027089 | -0.01180404651 |
| (0, 0, 0) | 6 | -0.00408948840 | -0.00912513818 | -0.01030762473 |
| (0, 0, 0) | 7 | 0.00576805133 | 0.00201836495 | 0.00047303786 |
| (0, 0, 0) | 8 | 0.11676732837 | 0.10915725834 | 0.10945671379 |
| (0, 0, 0.5) | 1 | -0.52699368047 | -0.53658423255 | -0.54023888264 |
| (0, 0, 0.5) | 2 | -0.40261455557 | -0.40795670324 | -0.41192998524 |
| (0, 0, 0.5) | 3 | -0.25602323413 | -0.26355433433 | -0.26582341014 |
| (0, 0, 0.5) | 4 | -0.24178984170 | -0.24792227255 | -0.25058575408 |
| (0, 0, 0.5) | 5 | 0.04960304752 | 0.04415458432 | 0.04357654162 |
| (0, 0, 0.5) | 6 | 0.06451919776 | 0.06071932538 | 0.05960717424 |
| (0, 0, 0.5) | 7 | 0.07223497877 | 0.06540439675 | 0.06506284017 |
| (0, 0, 0.5) | 8 | 0.14624464080 | 0.14164817415 | 0.14167871294 |
| (0, 0.5, 0.5) | 1 | -0.46147106361 | -0.47202723301 | -0.47487160076 |
| (0, 0.5, 0.5) | 2 | -0.43133929805 | -0.43775342169 | -0.44136491077 |
| (0, 0.5, 0.5) | 3 | -0.30108544617 | -0.30745087166 | -0.31076974462 |
| (0, 0.5, 0.5) | 4 | -0.29771486465 | -0.30409397882 | -0.30727568659 |
| (0, 0.5, 0.5) | 5 | 0.06966485897 | 0.06304906145 | 0.06278451526 |
| (0, 0.5, 0.5) | 6 | 0.08466890157 | 0.08012462895 | 0.07923866606 |
| (0, 0.5, 0.5) | 7 | 0.12145634990 | 0.11690269005 | 0.11664357187 |
| (0, 0.5, 0.5) | 8 | 0.12738102084 | 0.12357111047 | 0.12314622344 |

## Proposed fix and regression (not implemented)

**Fix the information content of the fit, not the final density.** Separate native radial mesh resolution from the number of free shell controls. Preserve the C² endpoint constraints. Assemble the volume-weighted fit on a shell-resolving quadrature independent of the coarse charge FFT grid, sampling the same frozen raw Fourier field outside and MT harmonics inside. Integrate each volume element once, including all overlapping tails in its row; do not simply append duplicate shell volumes to the least-squares measure. Resolve the radial intervals even where the current fit only sees repeated radii. Use the singular spectrum of the weighted free design to detect unresolved directions and restrict the fit space to resolvable knots when necessary, evaluating the resulting spline on the full native mesh for the radial solve. Keep the actual hard-sphere index independent of the chosen fit knot count. Do not change the global tensor solver or choose an arbitrary cutoff from this one spectrum. The concrete conditioning policy needs independent validation. A full-rank check alone would reject P3/P4 without explaining why P5 is much worse.

**Regression:** keep this eight-site, field-cutoff-4 input, not just the two-atom example. Run exactly the first corrected iteration with native potential/core and assert the pre-normalization quantity `abs(step.represented_electrons - step.occupations.electron_count) < 1.0` e/cell for this fixture, plus the expected occupied count 32. This proposed coarse regression bound admits the observed P3 and P4 discrepancies (0.1854 and 0.2080) and rejects P5 (14.9273). It is not a new gate or a universal physical tolerance. A focused fit-level regression should also sample the fitted wells on native knots and between them for a smooth manufactured target on this sparse geometry, so a low sampled RMS cannot conceal an off-grid blow-up. Do not test the normalized output count, which is forced by construction.

## Reproduction

- P3 `506cc2a1802821911e961fb96c604e934b63582f`, P4 `308638ee89c0d9b6a15794f8aee48a2f6f1cb755`, P5 `8335e95839f99f4b1f099ce1ca5bc6069ac344c3`. Source and P0 inputs for each came from `git archive <rev> src tests/test_nmto_baseline.py tests/data/nmto/{diamond.toml.gz,spherical-mt.toml,omt.toml}`.
- Shared fixed native build for all observations: libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e`, extension SHA-256 `b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2`. P3 deliberately uses that same build, not the historical R1 build.
- [bdmk_fixture.py](bdmk_fixture.py) is the scratch copy of thread #6's fixture (SHA-256 `b2fb00907e4377db9d329e40a26cce0965b8679a8d938be29fe430b63e617562`). [observe.py](observe.py) calls its `_problem()` and `_solve_carbon_cores`, and follows the same setup and first iteration as `freeze()` without serialization. For primitive cells it uses each revision's `diamond_input` and native core solve. Wrappers observe the actual NumPy least-squares return, the sampled reference, and the evaluator entering the projector. The only input substitution is the tagged [swaps.py](swaps.py) experiment. Full precision data are on the RESULT line of each log.

```sh
cd /tmp/nmto-lead/regression
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
export TMPDIR=$PWD
for route in cubic spherical-mt omt; do
    for rev in 506cc2a 308638e 8335e95; do
        export PYTHONPATH="$PWD/$rev/src:$PWD/$rev/tests:$VIRTUAL_ENV/lib/python3.14/site-packages"
        unalias python 2>/dev/null || :
        unalias python3 2>/dev/null || :
        /opt/homebrew/bin/python3 -S -u observe.py "$route" base 2>&1 | tee "$rev-$route-base.log"
    done
done
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
/opt/homebrew/bin/python3 -S -u observe.py cubic linear 2>&1 | tee 8335e95-cubic-linear.log
```
