# Subtask: Presets, basis optimization, and validation

Scope and approval follow the [v0.3 plan](plan.v1.md). This subtask uses
the [contracts and anonymous basis API](contracts-api.md).

## 5. Reference presets, transforms, and workflows

### 5.1 Andersen/Ke screened-wave FP-TB-LMTO

This is the first vertical slice because it validates ordinary Helmholtz SSW,
screening, full-potential matrix elements, and double augmentation without the
additional smooth-Hankel source.

Pipeline:

```text
radial solutions
  -> ordinary free-wave structure constants
  -> Andersen/hard-sphere screening
  -> linearized augmented MTO
  -> double-grid/double augmentation
  -> H,S
  -> v0.2 full-potential SCF
```

The published Co/Ni/Fe/Si tests are reproduced before broadening the materials
set. This path is shipped as `recipes::fp_tb_lmto()`, not represented by an
`FpLmtoBasis` core type. Alternative FP-LMTO constructions remain ordinary
`BasisSpec` combinations and may later receive their own validated presets.
The compiled preset must also generate raw product channels and feed both the
v0.2 MBP and THC backends. Agreement is tested on retained product spans,
Coulomb spectra, and random pair actions, not only on one-particle bands.

### 5.2 Smooth-Hankel JPO and PMT

Pipeline:

```text
SmoothHankel(Eν, rsmh)
  -> bare structure matrix S0(Eν)
  -> hard-core screening at HCR
  -> centered head + screened J tails
  -> sphere augmentation + interstitial H,S
  -> optional union with AugmentedPW
  -> rank-revealing generalized eigensolver
```

The first target is exact reproduction of QuESTAAL's screened/unscreened
representation invariance on small systems. QuESTAAL PMT is represented by the
validated `recipes::questaal_pmt()` combination of an augmented plane-wave
block and a smooth-Hankel site-centered block; PMT is not a new basis-family
type. The second target is a parameter-surface study for PuB6 and UGa2.
Its product evaluator must include APW-APW, APW-MTO, and MTO-MTO pairs and feed
the same MPB/THC contracts. Product completeness is diagnosed separately from
the one-particle overlap condition number.

### 5.3 NMTO, EMTO, and full-potential unification — moved to v0.4

`transforms::nmto()`, `workflows::emto_sca_fcd()`, and the `ssw_fp_exact_e`
experiment are specified in `libmuffintin_v0.4_emto_nmto_plan.md` §2, together
with the adaptive-grid/DMK Coulomb route (§3 there) and auxiliary-center
geometry (§4 there).

## 6. Published `libmuffintin-basisopt` library crate

Optimization is an independent consumer of the public `BasisSpec`, transform,
and workflow APIs, not logic embedded in `libmuffintin-basis` and not a default
executable. The crate is published with v0.3, while invocation remains opt-in.
Stable reference presets run directly when their diagnostics remain inside the
validated basin. A caller may explicitly use the Rust library for guarded
optimization or offline searches that construct new robust presets.

### 6.1 Black-box contract

```rust
trait BasisEvaluator {
    type Parameters;
    type Fidelity;

    fn evaluate(
        &self,
        parameters: &Self::Parameters,
        fidelity: &Self::Fidelity,
    ) -> Result<EvaluationRecord>;
}

struct EvaluationRecord {
    feasibility: FeasibilityReport,
    objectives: ObjectiveVector,
    diagnostics: DiagnosticMap,
    artifacts: ArtifactRefs,
    provenance: Provenance,
}
```

The core evaluator contract has no serde bound. The optional cache, provenance,
and manifest layers use dedicated versioned DTO adapters when persistence is
actually required; they do not turn evaluator parameter types into a file-level
input contract.

The same protocol can later optimize LAPW local orbitals, product bases, THC
selectors, or mixed APW/MTO rank allocation. `basisopt` knows
nothing about what `E1`, `HCR`, or `rsmh` mean; the adapter supplies domains,
constraints, and diagnostic names.

### 6.2 Search variables for the MTO adapter

```text
continuous: Eν, HCR, screening constants α, smooth radius rsmh,
            potential-sphere radii, contour/mesh placement
discrete:   active channels, lmax, number of heads, NMTO order,
            downfolded channels, APW/MTO rank split
```

Physical ordering, radius bounds, channel continuity, and core exclusion are
encoded as domains rather than penalty terms.

### 6.3 Multi-fidelity evaluation

1. **Feasibility:** boundary residuals, screening-matrix conditioning,
   structure-matrix decay, positive sphere radii, and channel completeness.
2. **Frozen potential:** minimum eigenvalue and condition number of `S`, ghost
   detection, band-window error against the converged v0.2 LAPW reference,
   representation invariance, and basis size/range.
3. **Short SCF:** total/free-energy drift, charge residual, moment stability,
   and iteration count.
4. **Production confirmation:** converged observable differences and transfer
   to neighboring volume, magnetic state, and k mesh.

Hard constraints are applied before scalar ranking:

```text
S positive definite
no ghost crossing in target window
boundary and Hermiticity residuals below tolerance
screened/unscreened observables invariant within tolerance
```

The default objective is Pareto-valued rather than one magic score:

```text
(band error, log condition number, orbital range, basis size, SCF cost)
```

Algorithms in v0.3 are derivative-free:

- deterministic Sobol or Latin-hypercube exploration;
- coordinate/pattern search for local basin mapping;
- derivative-free trust-region search;
- optional Bayesian optimization or CMA-ES adapters.

A deterministic Sobol scan plus local refinement remains the normative
reproducibility path. Gradient descent, differentiable eigensolvers, implicit
SCF differentiation, adjoints, and automatic differentiation are explicitly
deferred beyond v0.3.

### 6.4 Trigger policy

Optimization is not repeated every SCF iteration. A specification is optimized
on the initial or frozen converged potential and reused while diagnostics stay
inside an admissible basin. Re-optimization is triggered only by:

- loss of positive definiteness or a condition-number threshold crossing;
- a ghost or band-window residual crossing;
- a large change in radial logarithmic derivatives;
- a volume, chemical, or magnetic-state change outside the specification's
  validated transfer envelope.

Every accepted optimum includes a local sensitivity report, so a broad robust
basin is preferred over a marginally better sharp optimum.

### 6.5 Invocation policy

Three modes are public library policies selected by the caller:

1. `direct` (default): use a validated preset and only emit diagnostics;
2. `guarded`: invoke `basisopt` when a risk monitor trips;
3. `offline`: deliberately map a family of structures and publish a new preset.

No library workflow silently launches an optimization. Guarded mode has explicit
trial, wall-time, and fidelity budgets and falls back to the last validated
preset or user specification if no feasible improvement is found.

## 7. Milestones

Every milestone below uses the M-Fb tensor substrate for dense contractions.
RSTSR is the default acceptance path; the tenferro-rs parity suite is rerun when
a milestone adds a new semantic contraction. Backend parity is numerical and
shape/layout based, not bitwise. Distributed execution is deferred, but new
operations must preserve global tensor rank, index expressions, symmetry and
automatic placement intent so a CTF planner can select its own processor mapping instead
of inheriting a decomposition hard-coded by a method crate.

### M-M — conventions and free scattering

- write doc/18 (adopted axes, capability matrices, Coulomb kernel BC) before
  implementation starts; it is the normative reference for every reserved
  variant introduced here;
- introduce non-exhaustive, builder-constructed `SphereRadii` with its density
  role, method-neutral arbitrary-order `RadialJet`, `ChannelMap`, and
  `StructureConvention`;
- retain `BoundaryData` as the unchanged first-order APW matching adapter;
- implement ordinary free-wave boundary pairs at real and complex energy;
- two independent structure-constant evaluators;
- Green-identity acceptance $`\langle\psi(\epsilon_1)|\psi(\epsilon_2)\rangle_I = a\,S_{12}`$
  as a free cross-check of structure constants plus screening,
  with only the minimal divided-difference helper it needs (the full NMTO
  divided-difference machinery stays in v0.4);
- free-electron and empty-lattice kink tests;
- convention round trips and dimensional-analysis tests.

### M-N — screening equivalence

- Andersen representation transformation;
- hard-sphere boundary screening;
- forward/inverse reconstruction of the physical wave;
- screening invariance of kink zeros and logarithmic derivatives;
- diagnostics group recorded in versioned artifacts (degradation explicit, as
  in the v0.2 mixing-degradation precedent): interstitial homogeneous
  eigenvalue estimate $\varepsilon_{\mathrm{hom}}$, screening/structure matrix
  condition numbers, real-space localization/decay report;
- optional and non-blocking: a fixed-parameter Nohara value-and-derivative
  oracle (constant density in the bcc/diamond interstitial at the published
  $N_R$, $l_{\max}$, and energy meshes) as an independent cross-check of
  multi-energy screened structure constants, hard-sphere screening, and
  `RadialJet` boundary data. It lives in the test layer, is not public API,
  and doubles as one of the few runnable public implementations of that
  algorithm.

### M-O — FP-TB-LMTO preset

- linearized energy representation;
- Ke-style double augmentation using v0.2 grids and sphere algebra;
- both one-center expansions of the smooth envelope inside spheres: numerical
  radial projection (v0.2 grids and sphere algebra) and Questaal-style
  $P_{kL}$ analytics, cross-checked against each other;
- smooth-part kinetic energy by spectral differentiation on the uniform grid
  (M-P validates the alternative source-identity route, so the two lines
  cross-check); sphere kinetic stays radial/augmented;
- smooth Poisson through the §2.8 kernel contract at PPP × Spectral with
  Gaussian compensation charges;
- compile the named preset and its equivalent anonymous `BasisSpec` to the same
  canonical form and provenance;
- full H,S and SCF through public basis/operator APIs;
- raw MTO product channels through `libmuffintin-product`, followed by MPB and
  THC construction with matched Coulomb/action diagnostics;
- Co, Ni, Fe, and Si regression against the published workflow and v0.2 LAPW.

### M-P — smooth-Hankel JPO and QuESTAAL PMT presets

- verified smooth-Hankel kernel and source identity;
- one- and two-energy independent heads;
- hard-core-screened structure matrices;
- interstitial and augmentation blocks, including F–F, F–J, and J–J terms;
- mixed APW+MTO assembly with rank-revealing overlap handling;
- APW-APW, APW-MTO, and MTO-MTO pair channels through the public product IR;
- MPB and THC auxiliary representations with separately reported one-particle
  and product-space conditioning;
- record ISDF/THC rank against the LAPW baseline: localized MTO pair densities
  are expected to compress at least as well as plane-wave products (a testable
  expectation, not an assertion);
- `recipes::questaal_jpo()` and `recipes::questaal_pmt()` compile to anonymous
  blocks with no privileged assembly path;
- QuESTAAL small-system representation-invariance regressions.

### M-Q — optimizer and difficult-material map

- published `libmuffintin-basisopt` protocol, cache, and provenance;
- public-basis adapter with component parameter schemas and feasibility filters;
- Sobol/local baseline plus optional Bayesian/trust-region adapters;
- sensitivity maps for ordinary metals and semiconductors;
- PuB6 and UGa2 robustness maps in `(E1,E2,HCR,rsmh)`;
- freeze default recipes only after basin-width, not single-point, validation.

### M-R, M-S, M-T — moved to v0.4

The NMTO transform, canonical EMTO workflow, and full-potential unification
milestones are specified in `libmuffintin_v0.4_emto_nmto_plan.md` §5, which
also adds M-U (adaptive-grid Coulomb route). v0.3 ends at M-Q; the v0.3 API is
frozen at the end of M-Q without waiting for the v0.4 unification verdict.

## 8. Validation matrix

| Invariant | Unit/synthetic test | Cross-code test |
|---|---|---|
| tensor semantics/backend parity | analytic/oracle fixtures vs RSTSR and tenferro global-tensor contractions | optional CTF world/contract probe |
| free-wave normalization and Wronskian | analytic Bessel identities | none |
| structure constants | real vs reciprocal lattice sums | QuESTAAL/EMTO tabulation where available |
| screening representation invariance | reconstructed boundary wave and kink zeros | QuESTAAL screened vs unscreened |
| smooth-Hankel source | direct Helmholtz residual on radial grids | QuESTAAL radial samples |
| augmentation | boundary continuity and independent composite-grid integration | FP-TB-LMTO paper/code; v0.2 LAPW |
| product generation | raw counts, Gaunt selection rules, radial overlap spectra | v0.2 SPEX-compatible LAPW MPB |
| auxiliary product span | MPB/THC principal angles, Coulomb spectra and random actions | LAPW baseline, then FP-TB-LMTO and PMT |
| overlap health | positive spectrum, rank, condition number | LAPW band-window comparison |

The NMTO-order, EMTO-Green-function, and FCD rows moved to the v0.4 plan §6.

All cross-family comparisons must use matched radial potentials, sphere radii,
angular cutoffs, relativity, XC, k mesh, and occupations. A band comparison
with unmatched potentials is a workflow smoke test, not a basis validation.
