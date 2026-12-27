# libmuffintin

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/weiyiguo9/libmuffintin@main/assets/libmuffintin-logo.svg" alt="libmuffintin logo" width="300">
</p>

`libmuffintin` is a memory-safe experimental Rust library for algebra shared by
muffin-tin electronic-structure methods. The long-term target includes FP-KKR,
(L)APW(+lo), and the LMTO/EMTO/NMTO family; the first executable route is LAPW.
The API remains subject to breaking changes, and the DFT workflow is an
implementation candidate rather than a production-validated materials code. The
name follows libraries such as libxc, libpaw, and libcint.

## Branch roles

- `main` is the code branch: crates, tests, fixtures, the numbered
  derivations under [`doc/`](doc/), example READMEs, and the result logs
  next to the examples that produce them.
- `harness` is an orphan branch with no shared history. It holds the
  workstream tracker (`STATUS.md`), the append-only ledger, the acceptance
  gate registry, versioned plans, decisions, and scratch evidence that has
  no home on `main`.

Do not merge `harness` into `main`. Use an adjacent worktree when both are
needed:

```sh
git worktree add ../libmuffintin-harness harness
```

## Workspace

New functionality belongs in the closest existing crate. A second real
consumer can justify reconsidering a crate boundary only when extraction
reduces coupling and leaves a clear dependency direction. The numbered notes
under [`doc/`](doc/) carry the exact contracts and derivations.

- `libmuffintin-core`: Hartree/Bohr units, real and complex spherical
  harmonics and Gaunt coefficients in SPEX conventions, spherical Bessel
  functions, exponential radial meshes and quadrature, reciprocal vectors,
  step-function Fourier coefficients, the Dirac `Kappa`, `TwiceMu`, and
  spinor-harmonic contracts, and typed atom-centred, uniform, interstitial,
  and composite quadrature grids (optional `rstsr` conversion feature).
- `libmuffintin-symmetry`: the method-neutral crystal symmetry dataset
  (integer fractional-basis operations with a time-reversal flag, orbit
  representatives, space-group classification) with a moyo detection
  backend under `moyo_backend::` and the SPEX import contract under
  `spex::`, so external codes populate the same IR instead of re-detecting.
  The Python-side mirror lives in `pymuffintin.symmetry` over spglib and
  spgrep. The contracts live in
  [`doc/22`](doc/22_crystal_symmetry_and_spex_irrep_import.md).
- `libmuffintin-tensor`: backend-neutral `einsum` over dense complex tensors:
  RSTSR linked with TBLIS by default, `tenferro` as an optional second engine,
  faer as the Hermitian eigensolver, and column-major `[basis, band]`
  eigenvector storage. Its `fft` module supplies the shared dense Fourier
  transforms used by DFT and product-space consumers.
- `libmuffintin-sphere`: everything inside the muffin-tin sphere:
  nonrelativistic, scalar-relativistic, and four-component Dirac radial
  solutions with energy derivatives and local orbitals, the bound-core
  solver, physical $`(P,Q)`$ traces, SRA and FRA confinement, and sphere
  fields resolved in $`(L,M)`$ with Gaunt-weighted radial matrix elements
  plus a parallel typed spinor path.
- `libmuffintin-envelope`: plane-wave envelopes with explicit Rayleigh and
  site phases, and the method-name-free anonymous basis: `BasisBlock`
  variants and `compile(&BasisSpec)` to a host `CompiledBasis`.
- `libmuffintin-operators`: generic $P^\dagger B P$ operator assembly with
  the overlap-filtered eigensolver; basis recipes under `recipes::` with
  the `recipes::lapw()` APW+lo preset; and the LAPW facade under `lapw::`:
  SPEX APW matching, the SPEX symmetric-Laplacian interstitial kinetic
  convention, collinear spin without SOC, and first-variation SRA and FRA
  assembly for Dirac valence states.
- `libmuffintin-prodbasis`: the method-neutral product-space IR
  (`AuxiliaryPartition`, `AuxiliarySource`, `CompiledAuxiliaryBasis`,
  `PairVertex` in SPEX ordering) with two producers as modules: the SPEX
  mixed-product auxiliary basis under `mpb::` with finite $q$ kinematics
  and Umklapp, and k-point ISDF/THC selection and fitting under `thc::`
  with QRCP and pivoted-Cholesky engines behind one result type.
- `libmuffintin-coulomb`: the representation-neutral finite $q$ Weinert/SPEX
  Coulomb operator over `CompiledAuxiliaryBasis`, for mixed-product and
  sampled interpolation-point auxiliaries. It consumes only root
  product-basis IR types by documented convention.
- `libmuffintin-dft`: the checkpoint-backed `MaterialKernel` for DFT/SCF
  physics: density initialization and synthesis with noncollinear
  magnetization, four-component core densities, Weinert electrostatics with
  periodic nuclei and the per-iteration `build_scf_potential`, LDA/PW92 and
  PBE, radial and basis materialization, scalar and spinor eigensolutions,
  occupations and mixing, total energy and SCF state machines,
  frozen-potential bands, tetrahedron DOS, channel-energy generators,
  free-atom LDA, and the periodic neutral-atom superposition.
- `libmuffintin-hf`: a finite-basis closed-shell restricted Hartree–Fock
  state machine over caller-supplied overlap, one-electron, and real
  chemist-order four-index integrals. It performs genuine Fock feedback,
  density mixing, generalized eigensolves, and energy/density convergence.
  It remains the external AO oracle rather than the LAPW production driver.
- `libmuffintin-io`: versioned, human-diffable TOML checkpoint and grid
  formats; the MLDUMP v1 HDF5 interchange schema (`libmuffintin.mldump`,
  neither CoQui-native nor SPEX-native); the SPEX `spex.snapshot_hdf` v1
  reader; the `libmuffintin.spexsym` v1 symmetry+irrep dump reader and
  reference writer; and the CoQui-native scalar Cholesky writer. The FLEUR
  converter remains frozen.
- `libmuffintin-runtime`: the single `muffintin` binary and its library
  boundary: ordered TOML workflows with Input V3 and the `CheckpointPhysics`
  checkpoint/IO/orchestration shell, which delegates DFT/SCF physics to
  `MaterialKernel`; the explicit-layout neutral atomic-start generator
  `materialize_atomic_start`; the runtime-owned frozen scalar and
  spinor product-input, mixed-product, THC, sampled-Coulomb, natural-grid,
  frozen-orbital ISDF exchange bridges, exact full-VV MPB exchange, and the
  full-regular-BZ spinor-first valence-only HF SCF engine with a strict Gamma
  wrapper; retained Dirac core-orbital sidecars, rectangular VV/CV/VC/CC MPB
  vertices, frozen one-shot sector exchange, and its independent radial
  Slater-trace comparison; and the runtime-owned MLDUMP and CoQui writers. The
  bridge contracts live in
  [`doc/17`](doc/17_minimal_dft_scf.md)–[`doc/20`](doc/20_sm_dy_full_spinor_material_demo.md).

All in-memory energies are Hartree and all lengths are Bohr; producer-specific
units and potential normalizations are converted at I/O boundaries. The
normative convention summary is in [CONVENTIONS.md](CONVENTIONS.md).

## Relativistic DFT

Select the approximation in the existing first-variation task:

```toml
[task.scf.relativity]
kind = "spinor-first-variation"
approximation = "fra"
```

Use `"sra"` (also the choice when omitted) for Pauli plane waves or `"fra"`
for positive-energy Dirac plane waves. Both use Dirac radial functions
inside the spheres and two independent coefficients per spatial plane
wave. Use a Dirac checkpoint or a molecule start and leave symmetry
reduction disabled. The choice carries through SCF and frozen bands.
Spinor HF and product-basis workflows require SRA.
See [the matching equations](doc/16_relativistic_spinor_substrate.md)
and [DFT input](doc/17_minimal_dft_scf.md).

## Build and test

Before running Cargo or maturin, fetch the pinned Rust TBLIS wrapper and apply
the repository's small patch (requires Git and Python 3):

```sh
python scripts/prepare_tblis.py
```

`dependencies/tblis.json` pins the full upstream commit; the checkout lives in
`.local-deps/tblis-rs`, excluded through Git's local `info/exclude`. No upstream
wrapper sources are tracked here. Repeating preparation checks the pin and
applied patch without fetching a moving branch. Cargo alone does not perform
this preparation. The patch keeps `tblis-ffi` on the registry and `tblis-src`
on our existing override, and uses ordinary `Vec` allocation for einsum
temporaries so allocation and deallocation layouts match on Windows. It removes
the extra 64-byte alignment; its performance impact has not been measured.

Check upstream monthly and validate candidate commits in a separate checkout;
do not advance the pin automatically. An approved upgrade changes the pin and,
if necessary, the patch in one reviewed commit. Move the previous local checkout
aside before preparing a changed pin or patch. Validate with the focused tensor
tests and the native Windows build, including a large einsum intermediate.

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p libmuffintin-core --features rstsr
cargo test -p libmuffintin-tensor
cargo test -p libmuffintin-operators
cargo test -p libmuffintin-hf
```

The workspace MSRV is Rust 1.89, set by `libmuffintin-symmetry`'s moyo
dependency (which pins `nalgebra` 0.35).
`libmuffintin-tensor` links TBLIS through `tblis-src`.
Tensor storage shares one lazily initialized RSTSR device and its Rayon pool;
allocating an array does not create another worker pool. Configure the Rayon
thread budget before the first tensor allocation, for example with
`RAYON_NUM_THREADS`. RSTSR sets TBLIS's thread count for each contraction from
that device, so `TBLIS_NUM_THREADS` alone does not override this budget.

By default, `tblis-src` builds TBLIS from source; first builds need a TBLIS git
tree, supplied with `TBLIS_SRC` as a clone with submodules or as
`https://github.com/MatthewsResearchGroup/tblis.git`. To use an existing
system installation instead, set `TBLIS_DIR` to its installation prefix. This
selection is environment-local and does not change the default source build.

The optional `backend-tenferro` feature uses `tenferro-einsum` 0.3.0, which
requires rustc 1.96. Leave the workspace at 1.89 unless you enable that
feature; if you do, raise `rust-version` to 1.96 in the root `Cargo.toml` or
the tenferro backend will not compile.

Dense transforms live in `mt-tensor/src/fft/`, shared by DFT, MPB, and sampled
Coulomb consumers without adding a crate. The direct implementation remains available;
`fft-fftw` selects the [`fftw` Rust interface](https://docs.rs/fftw/0.8.0/fftw/)
to a system FFTW3 installation at compile time, with no runtime fallback.
`libmuffintin-runtime` and `libmuffintin-python` forward the same feature.
Install FFTW3 development libraries (including double and single precision);
on macOS, use `brew install fftw` and expose its library directory to rustc:

```sh
RUSTFLAGS="-L native=$(brew --prefix fftw)/lib" \
  cargo build -p libmuffintin-runtime --features fft-fftw
```

Build the Python extension from `python/` so maturin reads the module name
and supplies the platform-specific Python extension linker flags:

```sh
cd python
RUSTFLAGS="-L native=$(brew --prefix fftw)/lib" \
  maturin build --features fft-fftw
```

This is a binding to FFTW, not a pure Rust port. Hartree masking keeps the
analytic step-function Fourier coefficients and pads the convolution to avoid
wraparound in the retained modes. XC keeps its midpoint grid, truncated
step-function weights, and derivative conventions. The dense transform contract
uses last-axis-fastest storage, an unnormalized negative-exponent forward
transform, and a positive-exponent inverse divided by the grid size.

With `fft-fftw`, valence-density synthesis, the interstitial physical metric,
and the interstitial part of exact MPB orbital-pair construction use padded
reciprocal correlations. Natural-grid THC orbital sampling and sampled $\zeta$
projection use the recorded uniform midpoint grid, gathering or scattering its
interstitial subset. Arbitrary parent grids retain direct sums; they are not
guessed to be uniform. Muffin-tin radial/angular evaluation, auxiliary-space
exchange contraction, and the dense eigensolver are unchanged.

The runtime's optional `mpi` feature distributes the Gamma valence HF exchange
build over occupied left bands. Each rank builds and contracts its round-robin
subset, followed by one sum reduction of the band-space feedback per $k$ point;
pair vertices are never gathered. The driver, Coulomb assembly, basis compile,
spinor solve, occupations, and density remain redundant on every rank. The
feature is off by default, so an ordinary build does not link MPI.

On Snellius, load the 2023 toolchain with its matching `gompi` (Open MPI) and
FFTW modules, keep rustup under the user work directory, and put the directory
containing `libtblis.so` on `LD_LIBRARY_PATH`. Then build and launch the H2 HF
driver with, for example:

```sh
cargo build --release -p libmuffintin-runtime \
  --features fft-fftw,mpi --example h2_hf
mpirun -n <ranks> target/release/examples/h2_hf <arguments>
# Or under a Slurm allocation:
srun --ntasks=<ranks> target/release/examples/h2_hf <arguments>
```

Set `RAYON_NUM_THREADS` to `cores per node / ranks per node`. The binary alone
initializes MPI with `Threading::Funneled`; all collectives stay on its main
thread while Rayon works within a rank. It passes the raw `MPI_COMM_WORLD`
handle to the library, which verifies that system handle and obtains safe
world views through `SimpleCommunicator::world()`. It deliberately does not use
rsmpi's owning `FromRaw` constructor, because that constructor must not borrow
or free `MPI_COMM_WORLD`.

`libmuffintin-python` pins `pyo3` 0.27.2 and `numpy` 0.27.1; both have MSRV
1.74, comfortably under the workspace floor. The extension uses `abi3-py310`
and is built locally with `maturin develop`; no wheel is published.

```sh
cargo test -p libmuffintin-tensor --features backend-tenferro
```

The implementation conventions are cross-referenced against SPEX, Elk,
FLEUR, and FlapwMBPT 2106 in the numbered derivation notes.

## Scope boundary

The DFT contract, the orbital-configuration V2 extension, and the neutral
atomic-start generator close the v0.2 implementation sequence across the
library, ordered TOML workflow, single executable, and versioned
checkpoint/restart boundary. The real SPEX Sm fcc artifact
completes the bounded $`0.5\,a_0^{-1}`$ spinor lane from target Dirac $P,Q$
through MPB, both THC engines, sampled Coulomb, and MLDUMP roundtrip, as
recorded in [`doc/20`](doc/20_sm_dy_full_spinor_material_demo.md).

None of this is a release tag, cross-code acceptance, or production
validation. Still open: full source-cutoff and rank/grid convergence, honest
Dy bcc producer data, an external spinor MLDUMP consumer, and the planned
Si/SrVO3 scalar, Pt/Au second-variation SOC, magnetic, and cross-code
tetrahedron-DOS fixtures. Checkpoint V1 remains readable through exact
normalization to Checkpoint V2.

The local-only PyO3/maturin binding now exposes the frozen scalar and spinor
product/THC/Coulomb boundaries as versioned NumPy structures and exposes the
production DFT-SCF loop through one global entry plus linear staged handles.
The separate backend-neutral `pymuffintin` research package consumes those
exports; it is not part of this workspace. Neither package is published, and
this work adds no importer, wheel, or material-accuracy claim.

[`examples/relativistic_hf`](examples/relativistic_hf/) contains an external
PySCF NR/sf-X2C1e/X2C1e/4c-DC HF comparison and its Kr/Dyall-v2z report. It is
a Gaussian-basis quantum-chemistry diagnostic, not a Koelling–Harmon versus
FRA-LAPW acceptance test. The exact MPB route now performs valence-only
self-consistent Fock feedback on a caller-specified finite full-BZ mesh. The
Gamma API is the `1x1x1`, zero-shift wrapper over that engine. This is not a
box-size, basis, product-cutoff, or k-mesh convergence result and is not a
converged periodic HF claim. The scalar KH plus SOC driver accepts either
`ValenceOnly` or `Frozen` core treatment. Frozen core orbitals are solved once
in the immutable checkpoint potential; their density stays in the total-density
Hartree/mixing loop. Static core exchange is evaluated exactly from every
core–valence radial product: its spherical average enters scalar KH Fock
iterations and its SOC-resolved operator enters final second variation. The VV
MPB/THC space is not enlarged with CV, VC, or CC products. Relaxed core remains
available only in the full first-variation spinor HF driver; the KH plus SOC
route deliberately has no `RelaxedCore` variant until a scalar/SOC valence
density can generate the four-component VC radial action without a signed
$\kappa$ surrogate. ISDF/THC remains a frozen-orbital optional backend.

Crystal symmetry is currently detection and classification only: the
`libmuffintin-symmetry` dataset is not yet consumed by the SCF loop, and no
k-point reduction, irrep projection, or symmetrization claim is made.
