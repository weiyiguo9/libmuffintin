# Subtask: Contracts and anonymous basis API

Scope and approval follow the [v0.3 plan](plan.v1.md). Next:
[presets, optimization, and validation](presets-optimization.md).

## 2. Mathematical contracts

### 2.1 Channels and boundary data

```rust
struct SiteChannel {
    site: SiteId,
    angular: AngularChannel, // (l,m) now; spin-angular later
    head: HeadId,
}

#[non_exhaustive]
pub struct SphereRadii {
    augmentation: Option<f64>,
    screening: Option<f64>,
    potential: Option<f64>,
    density: Option<f64>,
}

pub struct RadialJet<T> {
    /// radial[k] = d^k f / dr^k at the sphere radius; radial[0] is the value.
    radial: Vec<T>, // nonempty
    energy_derivative: Option<Box<RadialJet<T>>>,
}
```

The first public `SphereRadii` API is constructed through
`SphereRadii::builder()` and exposes getters rather than requiring downstream
struct literals. Its four roles are independent; in particular, the
non-overlapping density hard sphere is not inferred from the augmentation,
screening, or potential radius. The `density` role currently has no production
consumer (the v&d scheme that motivated it was demoted to a test-only oracle
on 2026-08-24), but the role is well defined and near-zero-cost, so it ships
in the first public version; the test oracle and any future density-side
geometry consume the same field.

`RadialJet` is a method-neutral value type in `libmuffintin-core`; radial,
density, and field producers construct it without importing a matching backend.
The existing `libmuffintin-radial::BoundaryData` remains unchanged and is only a
radius-aware first-order adapter from a `RadialJet<f64>` containing at least its
zeroth- and first-order entries for APW value/slope matching. It does not wrap or
own a jet, so the existing matching path is unchanged.
All logarithmic derivatives, Wronskians, slopes, and matching coefficients are
derived from `RadialJet`; no backend re-evaluates radial derivatives by
finite differences.

The runtime representation and artifact schema are separate contracts.
`RadialJet<T>::radial` is fixed before M-M; `libmuffintin-io` does not directly
serialize the runtime type or extend Snapshot V1/V2. The first real persisted
consumer receives an independently versioned DTO with a nonempty finite
`radial_derivatives` array and the same order-by-index convention. The containing
field/channel schema declares the quantity and length units, so entry $k$ has
quantity unit times length unit to the power $-k$.

### 2.2 Envelope kernels

```rust
trait EnvelopeKernel {
    fn value(&self, l: u32, energy: f64, r: f64) -> Complex64;
    fn radial_derivative(&self, l: u32, energy: f64, r: f64) -> Complex64;
    fn energy_derivative(&self, l: u32, energy: f64, r: f64) -> Complex64;
    fn source_term(&self, l: u32, energy: f64, r: f64) -> Complex64;
}
```

Implementors:

- `HelmholtzKernel`: regular/irregular Bessel, Hankel, and Neumann pairs;
- `SmoothHankelKernel`: Gaussian-smoothed Helmholtz solution with its source
  normalization and analytic energy derivative, cross-checked by complex-step
  or high-order finite differences;
- `PlaneWaveEnvelope`: the existing v0.2 implementation.

The smooth-Hankel Gaussian source factor is unit-tested directly against the
Helmholtz identity. This prevents normalization or `exp(E r_s²/4)` errors from
being absorbed into screening coefficients.

### 2.3 Structure matrices

`StructureMatrix<E>` maps outgoing heads to regular tails in a declared
normalization and harmonic convention:

```rust
struct StructureMatrix {
    energy: f64,
    kpoint: KPoint,
    channels: ChannelMap,
    values: HermitianMatrix<Complex64>,
    convention: StructureConvention,
}
```

Required operations:

- real-space lattice sum and reciprocal/Ewald reference implementations;
- Bloch phase and reciprocal-folding contract shared with v0.2 THC;
- analytic or complex-step `∂E S(E)`;
- channel restriction/prolongation for downfolding;
- serialization keyed by geometry, radii, energy, `k`, harmonic convention,
  and kernel parameters.

No raw matrix may cross the public boundary without `StructureConvention`.

### 2.4 Screening

```rust
trait ScreeningTransform {
    fn apply(&self, bare: &StructureMatrix, boundary: &FreeBoundaryData)
        -> Result<ScreenedStructureMatrix>;
    fn inverse_map(&self) -> RepresentationMap;
}
```

Two implementations are required:

1. `AndersenScreening`: exact representation transformation parameterized by
   channel-resolved screening constants. It follows the SSW/third-generation
   MTO convention and exposes both forward and inverse maps.
2. `HardSphereScreening`: constructs the boundary matrix from regular and
   irregular free solutions at the hard-sphere radii and solves the equivalent
   screened system, conventionally of the form
   `(α⁻¹ - S⁰)⁻¹` up to the declared signs and normalizations.

These two must agree after conversion on a common Helmholtz test problem. The
test compares physical boundary residuals and reconstructed waves, not raw
matrix entries.

### 2.5 Kink and slope matrices

```rust
struct KinkMatrix {
    energy: f64,
    values: Matrix<Complex64>,
    derivative: Option<Matrix<Complex64>>,
    channel_map: ChannelMap,
}
```

The builder combines screened-wave slopes with potential-function boundary
data. Its invariants are:

- Hermiticity on the real energy axis;
- exact channel ordering and dimensional units;
- zeros/eigenvalue crossings invariant under valid screening transformations;
- stable derivative `∂E K(E)` for normalization, LMTO linearization, NMTO, and
  contour integration.

### 2.6 Energy representations

```rust
enum EnergyRepresentation {
    Exact,
    Linearized { centers: ChannelValues<f64>, order: u8 },
    IndependentHeads { energies: Vec<ChannelValues<f64>> },
    EnergyMesh { energies: Vec<f64>, order: usize },
}
```

- `IndependentHeads` reproduces the two-energy JPO construction: each head is
  screened at its own energy and the heads coexist in one basis.
- `transforms::nmto()` consumes `EnergyMesh` plus the full set of kink matrices
  and constructs energy-independent orbitals using divided differences/Lagrange
  matrices. Increasing the order changes interpolation accuracy and orbital
  range, not the active-orbital count.
- Downfolding is an operation on active/passive channel blocks of `K(E)`, with
  an explicit Schur-complement residual and reconstruction map.

### 2.7 Product and auxiliary-basis contracts

```rust
struct ProductWindow {
    left: OrbitalWindow,
    right: OrbitalWindow,
    transfer: KTransfer,
    include_core_valence: bool,
}

struct ProductPartition {
    spheres: NonOverlappingSphereSet,
    interstitial: InterstitialGeometry,
}

trait ProductEvaluator {
    fn raw_products(
        &self,
        window: &ProductWindow,
        partition: &ProductPartition,
    ) -> Result<RawProductSpace>;
}

struct CompiledAuxiliaryBasis { /* functions, duals, conventions, provenance */ }
struct PairVertex { /* pair-to-auxiliary map for each canonical q */ }
```

`ProductPartition` is explicitly not an alias for augmentation, screening, or
potential spheres. `MbpCompression` and `ThcCompression` consume the same raw
pair manifest and emit the same auxiliary capability. Consumers request
`CompiledAuxiliaryBasis + PairVertex`; they do not switch on an MPB/THC enum.

### 2.8 Coulomb kernel

```rust
pub struct CoulombRecipe {
    pub sphere: SpherePoisson,     // Weinert (existing MT two-region route)
    pub kernel: CoulombKernel,
}

/// V(r) = ∫ v(r,r'; BC) ρ(r') dr'. Mathematically the Green function of
/// -Δ/4π; named "kernel" because "Green function" in this library is the
/// electron propagator (contour GF, g(z) = K(z)⁻¹).
pub struct CoulombKernel {
    pub bc: CoulombBoundaryCondition,
    pub backend: CoulombBackend,   // #[non_exhaustive] Spectral | Dmk | SpectralEwald | Fmm
}

/// Per-axis periodicity plus open-direction environment; a boundary
/// condition is not a single dim integer.
pub struct CoulombBoundaryCondition {
    pub periodicity: [Axis; 3],           // P | O -> PPP / PPO / POO / OOO
    pub environment: OpenEnvironment,     // #[non_exhaustive] Vacuum | Dirichlet | MetallicGate
                                          //   | DielectricHalfSpace | TwoDielectricHalfSpaces
    pub zero_mode: ZeroModePolicy,        // G∥=0: Neutral | Dipolar | Charged | GateCompensated
}
```

Backend support per boundary condition is a capability matrix validated at
compile time, not a type hierarchy. One calculation holds exactly one Coulomb
BC object; Hartree, exact exchange, and any later RPA/GW/BSE kernels derive
from it — a workflow must never fall back to the 3D-periodic $4\pi/G^2$ kernel
at $W = v + vPW$ after the Hartree term already dropped the images.

v0.3 implements PPP × Spectral only (the FFT + Gaussian-compensation route
used by M-O/M-P); all other variants are constructible-not-executable. The
`Dmk` backend and open boundary conditions land with the v0.4 adaptive-grid
route. The pair-space consumer is unchanged: `libmuffintin-thc` sees only the
injected Coulomb gram $`V_{\mu\nu} = \iint \zeta_\mu\, v\, \zeta_\nu`$, so
backend and BC stay invisible behind the existing seam.

## 3. Crate and module layout

```text
crates/
  libmuffintin-core       v0.2 conventions, lattice and harmonic algebra;
                          method-neutral RadialJet value type
  libmuffintin-radial     v0.2 SR/Dirac radial solvers, RadialJet producers,
                          and unchanged BoundaryData APW adapter
  libmuffintin-sphere     v0.2 augmentation and full-potential sphere algebra
  libmuffintin-grid       v0.2 composite/double grids
  libmuffintin-io         v0.2 shared input/output and provenance
  libmuffintin-tensor     v0.2 M-Fb tensor values/views, semantic contractions,
                          execution contexts and backend adapters
  libmuffintin-dft        v0.2 density and potential closures
  libmuffintin-product    v0.2 raw product-space IR, ProductPartition,
                          CompiledAuxiliaryBasis and PairVertex contracts
  libmuffintin-mbp        v0.2 radial-product + interstitial-PW reference path
  libmuffintin-thc        v0.2 adaptive-grid ISDF/THC product factorization
  libmuffintin-coulomb    v0.2 Coulomb operators over auxiliary bases

  libmuffintin-envelope   EXTEND
    plane_wave/  existing v0.2 plane-wave implementation
    helmholtz/   Bessel/Hankel/Neumann envelope kernels
    smooth/      smooth-Hankel kernels and source normalization

  libmuffintin-scattering NEW
    geometry/    augmentation, screening, and potential sphere sets
    free/        Bessel/Hankel/Neumann and boundary pairs
    structure/   bare structure constants, lattice sums, cache
    screening/   Andersen and hard-sphere transforms
    boundary/    convention-tagged free and potential boundary data

  libmuffintin-basis      EXTEND
    spec/        BasisSpec, BasisBlock and capability validation
    augment/     linearized, multi-head and double augmentation
    compile/     CompiledBasis and heterogeneous block layout
    assembly/    cross-block overlap and Hamiltonian projections

  libmuffintin-operators  EXTEND
    generalized eigenproblems, rank-revealing overlap handling,
    slope/kink matrices, and contour Green functions over libmuffintin-tensor

  libmuffintin-product    EXTEND
    site-centered and heterogeneous APW/MTO pair evaluators, exact-energy
    residue/wave evaluators, and product partitions independent of potential
    and screening spheres

  libmuffintin-mbp        EXTEND
    MTO-MTO and APW-MTO radial/interstitial product channels through the same
    CompiledAuxiliaryBasis and PairVertex contracts as the LAPW reference

  libmuffintin-thc        EXTEND
    collocation of site-centered and heterogeneous compiled bases with no
    MTO-specific selector path

  libmuffintin-transforms NEW
    mesh interpolation, divided differences, active/passive downfolding,
    Wannier-like export

  libmuffintin-recipes    NEW
    validated basis presets and public workflow assembly;
    historical defaults, regression fixtures and provenance labels

  libmuffintin-basisopt   NEW, PUBLISHED LIBRARY CRATE (opt-in [[bin]],
                          not default-distributed)
    black-box evaluator protocol, parameter domains, feasibility filters,
    multi-fidelity objectives, derivative-free optimizers, cache, provenance

  libmuffintin-lapw       RETAINED FACADE
    stable LAPW API and preset backed by the public components above
```

Crate boundaries follow mathematical responsibilities, not historical method
names. `libmuffintin-scattering` is the new one-particle foundational layer;
`libmuffintin-product` is the corresponding pair-space boundary.
`libmuffintin-mbp`, `libmuffintin-thc`, and `libmuffintin-coulomb` never depend
on historical basis names. `libmuffintin-transforms` and
`libmuffintin-recipes` consume the scattering and product capabilities through
public interfaces. NMTO and EMTO are deliberately not crates: they are
respectively a transform and a workflow. `libmuffintin-lapw` is the exception
only as a stable facade and reference preset, not as the owner of generic
implementation.

`libmuffintin-basisopt` is a published companion crate outside the physical
libraries' dependency tree: no basis, radial, DFT, or workflow crate depends on
it. v0.3 publishes the crate with an opt-in `[[bin]]` target that is not part
of the default release artifacts; a caller either builds/installs that binary
explicitly or uses the public library protocol from its own Rust application
or experimental Rust/Python binding. The crate does not import
private basis types, radial solvers, or SCF state; public `BasisSpec` schemas,
transforms, and workflows expose evaluators through a small serialization-safe
protocol. The physical library therefore remains architecturally independent of
optimizer internals.

## 4. Anonymous basis API and capability checking

```rust
let spec = BasisSpec::builder(cell)
    .add(
        BasisBlock::plane_waves(cutoff)
            .augment(FullPotentialAugmentation::from_radial(apw_radial)),
    )
    .add(
        BasisBlock::site_centered(channels)
            .envelope(SmoothHankel::new(rsmh))
            .screening(HardSphereScreening::new(hcr))
            .energy(IndependentHeads::new([e1, e2]))
            .augment(FullPotentialAugmentation::from_radial(mto_radial)),
    )
    .build()?;

let basis: CompiledBasis = spec.compile(kmesh)?;
let operators = OperatorSet::assemble(&basis, &potential)?;
let bands = GeneralizedEigenproblem.solve(&operators)?;
let report: BasisDiagnostics = basis.diagnose()?;
```

The builder performs capability validation before expensive work. Examples of
rejected combinations:

- overlapping potential spheres with the v0.2 interstitial step function;
- `EnergyMesh` passed to the NMTO transform without `K(E)` and `∂E K(E)` support;
- contour Green functions with a kernel that cannot evaluate complex energy;
- heterogeneous block assembly without all required cross-block overlaps;
- double augmentation without the full-space and radial-grid quadratures;
- FCD requested without multipole reconstruction.

Concrete Rust enums are preferred for public component choices. Traits remain
at the numerical-kernel boundary. A reserved enum variant may be constructed in
v0.3 without being executable: capability validation returns a typed
unsupported/unavailable error before expensive work. This is a Rust spec
contract, not a parser or token-spelling contract; serde/TOML vocabulary is
deferred with the future binary interface. Capability validation operates on
what a block provides and consumes, never on whether it carries a LAPW, JPO,
PMT, NMTO, or EMTO label.

Every compiled object records a provenance manifest containing an optional
`preset_origin`, conventions, radii, energy mesh, channel map, screening
parameters, kernel parameters, radial-potential hash, and tolerances.
