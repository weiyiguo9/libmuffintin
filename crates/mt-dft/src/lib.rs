//! Basis-neutral density-functional and self-consistency primitives.

#![forbid(unsafe_code)]

mod atomic_configuration;
mod atomic_superposition;
mod core_density;
mod core_potential;
mod core_station;
mod density;
mod energy;
mod free_atom;
mod hartree;
mod linearization;
mod material_kernel;
mod mixing;
mod occupations;
mod radial_sampling;
mod regional;
mod scalar;
mod scalar_core_orthogonal;
mod scf;
mod soc;
mod spinor;
mod spinor_builder;
mod spinor_core_orthogonal;
mod static_core_exchange;
mod tetrahedron;
mod xc;
mod xc_field;

pub use atomic_configuration::{
    AtomicChannelTreatment, AtomicElectronicConfiguration, AtomicNumber, AtomicOccupation,
    RelativisticOrbital, fleur_default_atomic_configuration,
};
pub use atomic_superposition::{
    AtomicSuperpositionChargeClosure, AtomicSuperpositionDensity, AtomicSuperpositionError,
    AtomicSuperpositionSite, AtomicSuperpositionSpec, build_atomic_superposition_density,
};
pub use core_density::{
    BuiltRegionalCoreContribution, CoreDensityDiagnostics, CoreDensityError,
    CoreShellDensityDiagnostic, CoreSpinPartition, PseudochargeBoundaryDiagnostic,
    PseudochargeZeroModeAdjustment, RegionalCoreShellInput, build_regional_core_contribution,
};
pub use core_potential::{
    BuiltExtendedCorePotential, CorePotentialBuildError, CorePotentialBuildSpec, CorePotentialJoin,
    build_extended_checkpoint_core_potentials, build_extended_core_potentials,
    build_extended_electrostatic_core_potentials,
};
pub use core_station::{
    CoreFixedPotentialIteration, CoreFixedPotentialResult, CoreFixedPotentialShellResidual,
    CoreFixedPotentialSpec, CoreLocalOneBodyError, CoreLocalOneBodyShellTrace,
    CoreLocalOneBodyTrace, CoreRelaxationError, CoreShellOccupations, CoreShellOrbital,
    CoreShellOrbitals, CoreShellOrbitalsProvenance, CoreSiteRequest, CoreSourcedSearchProvenance,
    CoreStateRequest, CoreStationError, FixedSiteValenceDensity, PreparedRegionalCorePotentials,
    RegionalCoreResult, SolvedCoreState, SolvedRegionalCoreSite, assemble_regional_core_site,
    build_regional_core_contribution_from_sidecar, core_local_one_body_trace,
    core_state_search_provenance, prepare_regional_core_potentials, relax_core_at_fixed_potential,
    solve_core_state_block, solve_regional_core,
};
pub use density::{
    CollinearKPoint, DensityError, FullSpinorDensitySiteBasis, FullSpinorKPoint, ScalarSiteBasis,
    SecondVariationKPoint, add_core_density, core_shell_density, correct_electron_count,
    electron_count, physical_site_band_projections, synthesize_collinear_valence_density,
    synthesize_full_spinor_valence_density, synthesize_second_variation_valence_density,
};
pub use energy::{
    EnergyError, OccupationEnergy, ScfEnergy, TotalEnergyError, TotalEnergyEvaluation,
    TotalEnergyInput, assemble_scf_energy, evaluate_total_energy,
};
pub use free_atom::{
    FreeAtomOrbital, FreeAtomScfError, FreeAtomScfSpec, FreeAtomState, run_free_atom_lda,
};
pub use hartree::{
    ElectrostaticSpec, RegionalElectrostaticError, RegionalElectrostaticResult, ScfPotentialBuild,
    ScfPotentialBuildError, assemble_scf_potential_from_parts, build_scf_potential,
    evaluate_regional_electrostatics,
};
pub use linearization::{
    AtomicEnergyRequest, GeneratedLinearizationEnergy, LinearizationEnergyDiagnostic,
    LinearizationEnergyError, LinearizationEnergyGenerator, PdosEnergySample,
    generate_atomic_energy, generate_band_center_energy, generate_band_cog_energy,
    generate_explicit_energy, generate_fermi_offset_energy, generate_frozen_checkpoint_energy,
    generate_log_derivative_energy, kappa_degeneracy_average,
};
pub use material_kernel::{
    CheckpointBandSolution, CheckpointKPoint, CheckpointKPointSolution, CheckpointOneParticle,
    CheckpointSecondVariationFrame, CheckpointSecondVariationResult, CheckpointSite,
    CheckpointSpin, InitialDensityComponents, MaterialKernel, MaterialKernelError, RadialRoute,
    SpexBoundSpinorChannel, SpexSpinorMaterialBinding, g_vector, production_density_layout,
    regular_k_points,
};
pub use mixing::{DensityMixer, MixAlgebraQuantity, MixRecord, MixStatus, MixStep, MixingError};
pub use muffintin_sphere::RadialEquation;
pub use occupations::{
    BandState, FermiDiracResult, GaussianResult, OccupationError, fermi_dirac, gaussian_occupation,
    gaussian_width_matching_fermi_dirac_temperature, solve_fermi_dirac, solve_gaussian,
};
pub use radial_sampling::{
    PreparedScalarRadialPotential, ScalarRadialSamples, ScalarRadialSamplingError,
    prepare_scalar_radial_potential, sample_scalar_radials, sample_scalar_radials_on_potential,
};
pub use regional::{
    InterstitialField, MuffinTinField, RegionalDensity, RegionalDensityResidualRms, RegionalError,
    RegionalPotential, RegionalScalarField,
};
pub use scalar::{
    BuiltScalarLocalOrbital, ScalarBuilderError, ScalarIterationBasis, ScalarLocalOrbitalOrigin,
    ScalarLocalOrbitalRequest, ScalarRadialSite, ScalarSiteInput, SolvedScalarKPoint,
    build_collinear_scalar_iteration_bases, build_scalar_iteration_basis,
    solve_collinear_scalar_k_point, solve_scalar_k_point, solve_scalar_second_variation,
};
pub use scalar_core_orthogonal::{
    ScalarCoreOrthogonalization, ScalarCoreOrthogonalizationError,
    build_core_orthogonal_scalar_iteration_basis,
};
pub use scf::{
    BandPathPoint, BandPathPointResult, BandPathRequest, BandPathResult, ChannelKappaError,
    ContinueStep, ConvergenceDecision, CoreContribution, CoreStep, DosRequest, DosResult,
    EnergyRecord, LapwDensityAssembly, LapwSolution, OccupationStep, RegionalDensityStep,
    RegionalPotentialStep, ScfBasis, ScfChannelIdentity, ScfChannelProvenance, ScfChannelRecipe,
    ScfChannelTreatment, ScfConfig, ScfConfigError, ScfConvergence, ScfCoreSite, ScfCoreState,
    ScfEnergyContext, ScfEnergyTerms, ScfError, ScfExchangeCorrelation, ScfIterationDiagnostic,
    ScfKMesh, ScfKReduction, ScfKSamplingProvenance, ScfLoop, ScfMixing, ScfOccupations,
    ScfPhysics, ScfRelativity, ScfResolvedChannelEnergy, ScfState, channel_kappas, channel_l,
    channel_n, run_band_path, run_dos, run_scf, scalar_component_energy, spin_resolved_energy,
    spinor_kappas_for_l,
};
pub use soc::{
    FirstVariationRoute, FirstVariationSubspace, FirstVariationWindow,
    SecondVariationBandDiagnostic, SecondVariationError, SecondVariationResult, SourceBandWeight,
    solve_soc_second_variation,
};
pub use spinor::{
    FullSpinorSiteInput, LocalPauliPotential, RelativisticSpinorRoute,
    SolvedFullSpinorFirstVariation, SpinorFirstVariationError, build_full_spinor_site_blocks,
    solve_full_spinor_first_variation,
};
pub use spinor_builder::{
    BuiltSpinorLocalOrbital, SpinorBuilderError, SpinorIterationBasis, SpinorLinearizationEnergy,
    SpinorLocalOrbitalOrigin, SpinorLocalOrbitalRequest, SpinorRadialSite, SpinorSiteInput,
    build_spinor_iteration_basis, solve_spinor_k_point,
};
pub use spinor_core_orthogonal::{
    SpinorCoreOrthogonalization, SpinorCoreOrthogonalizationError,
    build_frozen_core_orthogonal_spinor_iteration_basis,
};
pub use static_core_exchange::{
    StaticCoreExchangeSiteBlock, StaticCoreSiteExchangeError,
    build_static_core_exchange_site_blocks,
};
pub use tetrahedron::{
    RegularSpectrum, TetrahedronDosBins, TetrahedronError, tetrahedron_dos_bins,
};
pub use xc::{DensityJet2, XcError, XcFunctional, XcPoint, evaluate_xc_point};
pub use xc_field::{
    NoncollinearXcRoute, PreparedScalarRegionalXc, RegionalXcError, RegionalXcResult, XcFieldSpec,
    assemble_scalar_regional_xc, evaluate_regional_xc, evaluate_scalar_interstitial_xc_point_block,
    evaluate_scalar_muffin_tin_xc_shell_block, evaluate_scalar_xc_points,
    prepare_scalar_regional_xc, xc_spec_for_density,
};
