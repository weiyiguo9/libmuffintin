# libmuffintin v0.3 plan — LMTO route: screened FP-TB-LMTO, smooth-Hankel presets, and basis optimization

- Workstream ID: `v0.3-mto-family`
- Plan version: 1
- Approval: draft (not authorized)
- Supersedes: none
- Imported: 2026-09-08 from `scratch/libmuffintin_v0.3_mto_family_plan.md` (last modified 2026-08-27)
- [Current state](../../ledgers/v0.3-mto-family/ledger.md) · [Subtasks](#subtasks)
- Path map: `libmuffintin_v0.4_emto_nmto_plan.md` is `plans/v0.4-emto-nmto/plan.v1.md`; `design_decision_02_mto_poisson.md` is `decisions/ADR-0003-mto-density-poisson-kinetic.md`

Status: revised draft, 2026-08-27. **Split 2026-08-27**: NMTO, EMTO,
full-potential unification, and the adaptive-grid/DMK Coulomb route moved to
`libmuffintin_v0.4_emto_nmto_plan.md`; v0.4 inherits this plan's §0, §1, §2,
and §9 without restating them. `design_decision_02_mto_poisson.md` is merged
into both plans and retired to an archived rationale record with a mapping
table; the plans are normative.

Implementation baseline: repository `main` has completed the M-A through M-Kc
implementation contracts; their independent cross-code/material acceptance
remains a separate open gate.  Assumption for starting the full v0.3 roadmap:
v0.2 M-L is also complete, including the backend-neutral tensor substrate,
public-package rename, anonymous `BasisSpec/BasisBlock/CompiledBasis` core,
`libmuffintin-lapw` facade/reference preset, adaptive-grid THC, Coulomb metric,
the method-neutral product-space IR, the SPEX-compatible LAPW mixed product
basis, minimal DFT, and MPB/THC integration tests.

The v0.3 objective is not “implement another MTO code.” It extends the anonymous
basis IR with site-centered envelopes, scattering, screening, and linearized
energy representations, while shipping historical constructions only as
reference presets built from exactly those public components. The energy-mesh
transform (NMTO) and Green-function workflow (EMTO) consumers of these layers
are v0.4 deliverables.

v0.3 is library-first: it distributes no default executable and does not widen
the v0.2 `muffintin` TOML interface. `libmuffintin-basisopt` carries an opt-in
`[[bin]]` target that is not part of the default release artifacts (users
`cargo install` or build it themselves); it is the only executable anywhere in
v0.3, and its input/cache/provenance protocol is therefore the only file-level
contract v0.3 ships: independently versioned, marked experimental, and
explicitly non-normative for the future TOML interface — the later binary
interface designs its tokens fresh rather than inheriting the `basisopt` wire
format. Users compose the published Rust specs, recipes, algorithms, and
`libmuffintin-basisopt` crate in their own Rust application or an explicitly
experimental thin Rust/Python binding (no API-stability promise). File-level
input and stable token spelling are deferred until a later binary interface is
designed from demonstrated library use.

## 0. Frozen scope decisions

1. **The unit of abstraction is an anonymous basis specification, not a
   historical method name.**

   ```text
   BasisSpec = BasisBlock[]
   BasisBlock = support/envelope
              + site/channel selection
              + screening representation
              + energy representation
              + augmentation
   CompiledBasis + OperatorSet -> spectral consumer
   spectral result + closure   -> workflow
   ```

   There is no public `BasisFamily::{Lapw, Jpo, Nmto, Emto}` and no universal
   `MtoRecipe` type. These names do not describe the same architectural layer:

   - LAPW and particular FP-LMTO/JPO constructions are basis presets;
   - PMT is a heterogeneous union of basis blocks;
   - NMTO is an energy-mesh interpolation/downfolding transform;
   - EMTO is a kink-matrix and Green-function spectral workflow;
   - SCA, FCD, and FP are density/potential closures.

   Historical names appear only in `recipes`, `transforms`, `workflows`,
   regression tests, documentation, and provenance. They never define the
   generic type or crate boundary. Any FP-LMTO variant is therefore a preset
   assembled from public components; libmuffintin ships selected, validated
   combinations without restricting user-defined combinations.

2. **Andersen screening and smooth Hankels are orthogonal choices.**
   Andersen/Ke-style screened spherical waves belong to the screening and
   hard-sphere boundary layer. QuESTAAL's smooth Hankel belongs to the
   envelope-kernel layer. Neither is allowed to own augmentation, radial
   solutions, or the eigensolver.

3. **Energy treatment is a separate axis.**
   A two-energy JPO basis is not silently called NMTO. NMTO means an explicit
   energy mesh, divided-difference/interpolation construction, and optional
   downfolding. EMTO uses an energy-dependent kink/slope matrix and a contour
   Green-function solution; it is not a high-order LMTO enum value.

4. **Potential spheres and screening spheres are distinct objects.**
   Non-overlapping augmentation spheres, hard screening spheres, and EMTO's
   overlapping potential spheres may have different radii. No generic
   `sphere_radius` field is permitted.

5. **FCD/SCA/FP are density-potential closures, not basis names.**
   The canonical EMTO vertical slice is `exact-energy scattering + overlapping
   potential spheres + SCA + FCD`. A full-potential screened-wave workflow is
   also supported, but must not be labelled “FP-EMTO” until its variational
   relation to the canonical EMTO kink equation is derived and tested.

6. **Terminology:** this plan uses **SCA** (spherical-cell approximation), the
   name used by the EMTO literature and code. If “SCS” refers to a different
   intended construction, it must become a separately specified closure.

7. **`libmuffintin-lapw` remains a supported facade/reference preset.** Its
   industry-standard name and stable public entry points are retained, while
   plane-wave envelopes, augmentation, basis layout, operator assembly, and
   eigensolvers live in method-neutral crates. Its M-F results remain regression
   anchors throughout v0.3.

8. **Library-only public workflow path.** v0.3 ships no default executable or
   Python interface. Any downstream executable or experimental Rust/Python
   binding calls the same public components available to library users; no
   private workflow path is permitted.

9. **Relativity reuses v0.2.** Scalar-relativistic and 4c radial solutions are
   supplied through the existing `RadialSolution`/`RadialComponents` contract.
   The new scattering algebra must be scalar-generic and channel-generic so a
   later spin-angular `κ,m_j` structure matrix does not require a rewrite.

10. **CPA, transport, forces, and phonons are out of scope for v0.3.** The EMTO
   interfaces must not block CPA, but v0.3 ends at ordered-crystal SCF and
   Green functions.

11. **Automatic differentiation is out of scope.** v0.3 does not make radial
    solvers, structure constants, eigensolvers, or SCF differentiable. All
    basis search is derivative-free; local sensitivities use controlled
    parameter perturbations.

12. **Gaussian orbitals are out of scope.** The envelope interface must not
    prevent a future `GaussianEnvelope`, but v0.3 does not add GTO recipes,
    `libcint` integration, or X2C/DKH interstitial machinery.

13. **No conic-solver dependency.** Overlap health is handled by diagnostics,
    explicit rank reduction, feasible parameter domains, and derivative-free
    search. v0.3 does not introduce SCS, Clarabel, or an SDP/conic
    reformulation.

14. **The v0.2 product-space and MBP crates are foundational, not LAPW
    attachments.** `libmuffintin-product` owns the raw pair-space and common
    auxiliary-basis/vertex contracts; `libmuffintin-mbp` and
    `libmuffintin-thc` are sibling compression backends; and
    `libmuffintin-coulomb` consumes either. Every v0.3 one-particle preset must
    expose the same product-evaluation capabilities. The SPEX LAPW MPB remains
    the normative baseline, while MTO/PMT product spaces are tested through
    public adapters rather than private GW-oriented code.

    `libmuffintin-thc` does not own a Poisson or Coulomb-backend seam. Its
    Coulomb-aware selection and diagnostics consume backend-neutral injected
    pair-pair Grams, including their q/layout and Hermitian/PSD validation;
    production $V^q$ assembly remains in `libmuffintin-coulomb`. Any future
    FFT, DMK, or other Poisson choice therefore belongs behind the Coulomb
    assembly/recipe layer and must not add a backend enum or configuration to
    the THC public interface.

15. **All dense algebra reuses the M-Fb tensor substrate.** Structure matrices,
    screening transforms, cross-block assembly, kink matrices, contour Green
    functions, pair vertices, and Coulomb actions express their contractions
    through `libmuffintin-tensor`; they do not reopen backend selection inside
    method crates. RSTSR remains the default and tenferro-rs remains an optional
    parity backend. Backend-specific tensor types never enter `BasisSpec`,
    scattering conventions, workflow manifests, or serialized artifacts.

    v0.3 preserves CTF-like distributed extensibility through a global tensor
    model: execution world/context, global rank and shape, index expressions,
    symmetry, and automatic placement intent. Physics code does not
    prescribe local shards or manually combine partial reductions; a CTF
    implementation retains ownership of processor mapping, redistribution, and
    contraction planning. MPI and a production CTF backend remain outside v0.3
    unless a separate measured milestone is approved; “CTF-compatible” is not
    reported as “distributed.”

16. **Orbital-config V2 deferrals land here.** The doc/17 V2 channels/token
    input design (scratch/orbit_config.md, closed 2026-08-24) defers four
    items to v0.3: fill-mode channel generators (SPEX `fbas`/`l:+`, Elk
    `lorbcnd`) as recipe-generator features rather than token grammar; the
    `l`-first energy-generation mode (Elk/SPEX/Questaal convention — V2
    ships κ-first with degeneracy averaging only, FLEUR's j-resolved LO
    average being the κ-first precedent); and the explicit
    `fallback = "seed"` opt-in for energy-generator failures (V2 is
    hard-error only).  The fourth item is Rust-library execution support for
    `derivative-order >= 3`: the V2 IR already accepts every nonnegative order
    but returns a typed `NotImplemented` result above HDLO order 2. Higher
    orders remain an explicit v0.3 library feature, using shifted-energy radial
    solutions plus orthogonalization rather than widening the V2 runtime input;
    file-level token spelling is deferred with the future binary interface.

## 1. Central factorization

### 1.1 The eight independent layers

| Layer | Public choices in v0.3 | Must not know about |
|---|---|---|
| Geometry | non-overlap MT; hard-sphere screening; overlapping potential spheres | energy interpolation, SCF |
| Envelope kernel | Helmholtz Hankel/Neumann; smooth Hankel; plane wave from v0.2 | screening representation |
| Structure matrix | real-space/Ewald; reciprocal/Bloch; cached tabulation | augmentation and density |
| Screening | unscreened; Andersen representation transform; hard-sphere boundary screening | smoothness of envelope |
| Energy representation | exact `E`; linearized `(Eν, ∂E)`; independent multi-head; interpolation mesh | density closure |
| Augmentation | value/slope; value-and-derivative; Ke-style double augmentation; v0.2 full-potential sphere algebra | band solver |
| Spectral consumer | generalized eigenproblem; kink cancellation; contour Green function | SCF mixing |
| Density closure | v0.2 full potential; SCA+FCD; diagnostic ASA | screening convention |

The dependency direction is one-way. For example, an NMTO builder consumes
energy-dependent kink matrices; the kink-matrix implementation never imports
NMTO interpolation.

### 1.2 Validated presets, transforms, and workflows

| Public convenience | Kind | Envelope | Screening | Energy/spectral path | Reference closure |
|---|---|---|---|---|---|
| `recipes::fp_tb_lmto()` | basis preset | ordinary Helmholtz/Hankel SSW | Andersen/hard-sphere | linearized generalized eigenproblem | full potential + double augmentation |
| `recipes::questaal_jpo()` | basis preset | smooth Hankel | hard-core matrix screening | independent 1–2 energies + generalized eigenproblem | full potential |
| `recipes::questaal_pmt()` | composition preset | plane waves + smooth Hankels | screened site-centered block | independent 1–2 energies + mixed generalized eigenproblem | full potential |
| `transforms::nmto()` | basis transform | consumes screened spherical-wave data | preserves declared representation | mesh `{epsilon_0...epsilon_N}` + downfolding | inherited/frozen-potential first |
| `workflows::emto_sca_fcd()` | spectral/SCF workflow | screened spherical waves | hard spheres | exact `E`, kink equation + contour Green function | SCA + FCD |
| `workflows::ssw_fp_exact_e()` | experimental workflow | ordinary SSW | hard spheres | exact-energy kink/Green-function path | full potential |

For a basis preset, the last two columns describe its validated reference
workflow, not state owned by `BasisSpec`. The last row is intentionally not
named `emto_fp` in the public API during v0.3. The `transforms::nmto()`,
`workflows::emto_sca_fcd()`, and `ssw_fp_exact_e` rows are v0.4 deliverables,
kept here as the family map.

### 1.3 Orthogonal pair-space factorization

The eight layers above describe the one-particle construction. Product space is
an orthogonal pipeline with its own geometry, windows, cutoffs, and provenance:

```text
CompiledBasis + ProductWindow + ProductPartition
  -> RawProductSpace
  -> {MbpCompression | ThcCompression}
  -> CompiledAuxiliaryBasis + PairVertex
  -> CoulombOperator
  -> response/GW consumer
```

The explicit MBP is not merely a validator for THC. It is a supported auxiliary
basis with a different compression model: channel-resolved radial overlap
diagonalization plus interstitial plane waves, versus real-space interpolation
and per-q ζ factors. Both must retain the uncompressed product-space manifest
needed to diagnose missing radial, angular, finite-q, spinor, or core-valence
channels. No one-particle recipe is permitted to define a private product basis.

### 1.4 Orthogonal tensor-execution factorization

Tensor execution is orthogonal to both the one-particle and pair-space
factorizations. Physical code operates on global tensors and declares index
expressions directly; a backend chooses storage layout, einsum or GEMM lowering,
device placement, processor mapping, and redistribution. Rank-2 factorization,
SVD, and Hermitian/generalized eigensolution are a separate matrix-linear-
algebra capability: local providers may use faer, while distributed providers
may use CTF's ScaLAPACK-backed `Matrix` operations directly or bridge CTF-owned
matrices to SLATE when SLATE's solver coverage or accelerator path is selected.
The execution world/context owns backend and resource state explicitly, so no
global device or implicit host transfer is allowed.

The distributed extension point is the global tensor plus its world, symmetry,
and placement intent. A CTF-like backend may distribute any legal combination
of $q$, point, auxiliary, band, energy, or matrix indices according to its own
contraction planner. Domain objects continue to see the same global canonical
axes, gauge, units, and results; they do not receive local shards. v0.3 does
not choose a process-grid decomposition or promise distributed performance.

## Subtasks

| Sections | Subtask | Scope |
|---|---|---|
| §2–4 | [Contracts and API](contracts-api.md) | Mathematical contracts, crate layout, anonymous basis API and capability checks |
| §5–8 | [Presets and optimization](presets-optimization.md) | Reference workflows, `libmuffintin-basisopt`, milestones and validation matrix |

## 9. Numerical failure policy

Every workflow returns structured diagnostics rather than printing warnings:

```rust
struct BasisDiagnostics {
    boundary_residual: f64,
    hermiticity_residual: f64,
    overlap_min_eigenvalue: f64,
    overlap_condition: f64,
    screening_condition: f64,
    representation_delta: ObservableDelta,
    ghost_candidates: Vec<GhostCandidate>,
    real_space_decay: DecayProfile,
    sensitivity: Option<SensitivityReport>,
}
```

Default actions:

- loss of positive definiteness: fail, never silently discard vectors;
- near-linear dependence: report pivoted rank and offer an explicit reduction;
- screening solve near singular: fail with the offending channel/eigenvector;
- ghost candidate: bracket and identify its dominant channels;
- convention mismatch: type or validation error, never conversion by guess;
- optimizer failure: retain the last validated preset or user specification,
  not the last trial.

## 10. Main risks

1. **Convention disease.** MTO traditions differ in signs, radial scaling,
   spherical harmonics, and what is called a structure/slope/kink matrix.
   Tagged conventions and physical reconstruction tests are mandatory.
2. **False unification of geometries.** EMTO overlap, JPO hard cores, and LAPW
   augmentation spheres cannot share one spatial partition.
3. **Confusing energy heads with NMTO order.** Independent JPO heads increase
   basis rank; NMTO order does not. The API and docs must keep this visible.
4. **Full-potential naming inflation.** FCD accuracy and a full nonspherical
   variational Hamiltonian are not the same claim.
5. **Optimization overfitting.** A sharp optimum at one volume/k mesh is less
   useful than a slightly worse robust basin.
6. **Optimizer coupling.** If physical code starts depending on a particular
   search algorithm or optimizer state, the component boundary has failed.
7. **Relativistic channel growth.** Scalar `(l,m)` assumptions must stay out of
   the core scattering matrix layout.
8. **Product-basis mismatch.** MTO optimization for one-particle bands may be
   poor for GW products. v0.2 MPB and THC diagnostics must therefore be
   optionally included in the final objective through the common product-space
   interface, but not before the one-particle basis is stable. A THC residual
   alone is not allowed to replace the explicit MPB baseline.

## 11. Documentation and examples

Proposed derivation notes:

```text
doc/18_mto_density_poisson_kinetic_axes.md
doc/19_scattering_conventions_and_structure_matrices.md
doc/20_screening_representations.md
doc/21_smooth_hankel_jpo_and_pmt_presets.md
doc/22_basisopt_protocol_and_basis_adapters.md
```

doc/18 records the adopted representation/poisson/kinetic axes, the capability
matrices, and the Coulomb kernel BC contract; it is written before M-M starts.
v0.4 continues the numbered sequence with doc/23–26 (see the v0.4 plan §7).

Examples are expressed twice: a compact preset and an equivalent explicit,
anonymous specification. CI checks that both compile to the same canonical
specification and provenance manifest.

```rust
let a = recipes::questaal_jpo(system, JpoDefaults::robust())?;

let b = BasisSpec::builder(system)
    // all components shown explicitly in the example
    .build()?;

assert_eq!(a.canonical_spec(), b.canonical_spec());
```

This is the decisive architectural test: presets and workflows are conveniences
assembled from components, not privileged implementations. The same test covers
`recipes::fp_tb_lmto()` and `recipes::questaal_pmt()`.

## 12. Definition of done for v0.3

v0.3 is complete when:

1. ordinary, plane-wave, and smooth-Hankel blocks compile through one anonymous
   basis/augmentation API;
2. Andersen and hard-sphere screening reconstruct the same physical solution
   in their common domain;
3. `recipes::fp_tb_lmto()`, `recipes::questaal_jpo()`, and
   `recipes::questaal_pmt()` have explicit `BasisSpec` equivalents and agree
   with LAPW/reference results at frozen tolerances;
4. NMTO and EMTO acceptance criteria moved to the v0.4 plan §8;
6. the published `libmuffintin-basisopt` crate finds a robust admissible basin
   and reproduces it from a stored manifest for PuB6 and UGa2, while validated
   presets still execute directly without invoking an optimizer;
7. FP-TB-LMTO and PMT compiled bases feed `libmuffintin-product`,
   `libmuffintin-mbp`, `libmuffintin-thc`, and `libmuffintin-coulomb` through
   the same public contracts as LAPW; MPB/THC span and Coulomb/action
   comparisons pass at independently converged tolerances;
8. `libmuffintin-lapw` remains a supported facade and all M-F LAPW regressions
   pass after generic implementation is moved into method-neutral crates;
9. no workflow owns a private radial solver, screening routine, augmentation,
   product-generation, auxiliary-basis, or matrix-assembly path;
10. historical method names are absent from generic basis enums and crate
   boundaries, except for the explicitly retained LAPW facade;
11. every basis and auxiliary-basis result carries conventions, parameters,
   pair windows, diagnostics, and
   provenance sufficient for exact reconstruction;
12. every new dense contraction passes analytic/oracle fixtures and the
    RSTSR/tenferro semantic parity suite, while public schemas and workflow
    manifests remain independent of backend tensor types;
13. global tensor rank, index expressions, symmetry and automatic placement intent survive
    every basis/product/scattering path, allowing a future CTF adapter to retain
    CTF-owned processor mapping and redistribution; v0.3 makes no unverified
    distributed-performance claim.

## 13. Primary references

- A. Zhang et al., “Full-potential screened spherical wave based muffin-tin
  orbital method for density functional theory,” Phys. Rev. B 110, 155126
  (2024), https://doi.org/10.1103/PhysRevB.110.155126
- A. Zhang et al., “Implementation of full-potential screened spherical wave
  based muffin-tin orbital for all-electron density functional theory,”
  arXiv:2503.07524, https://arxiv.org/abs/2503.07524
- O. K. Andersen, T. Saha-Dasgupta, and S. Ezhov, “Third-generation
  muffin-tin orbitals,” arXiv:cond-mat/0203083,
  https://arxiv.org/abs/cond-mat/0203083
- D. Pashov et al., “Questaal: A package of electronic structure methods based
  on the linear muffin-tin orbital technique,” Comput. Phys. Commun. 249,
  107065 (2020), https://doi.org/10.1016/j.cpc.2019.107065
