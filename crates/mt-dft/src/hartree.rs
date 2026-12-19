//! Charge-only regional adapter for full-potential electrostatics.

use crate::{InterstitialField, MuffinTinField, RegionalError, RegionalScalarField};
use muffintin_core::{
    FourierFieldError, FourierLayout, Hartree, HermitianFourierField, InterstitialGeometry, Lm,
    MeshError, StepFunctionError, lm_count, lm_index,
};
use muffintin_coulomb::{
    HartreeError, MuffinTinChargeDensity, MuffinTinHartreePotential, PeriodicChargeTreatment,
    RawElectrostaticPotential, RawHartreePotential, RawNuclearPotential, WeinertChargeDensity,
    WeinertHartreeSpec, solve_periodic_nuclear_potential, solve_weinert_hartree,
};
use muffintin_sphere::{HarmonicConvention, SphereField, SphereFieldError};
use num_complex::Complex64;
#[cfg(not(feature = "fft-fftw"))]
use rustc_hash::FxHashMap;
#[cfg(not(feature = "fft-fftw"))]
use std::collections::hash_map::Entry;
use std::f64::consts::PI;
use thiserror::Error;

#[cfg(feature = "fft-fftw")]
use muffintin_tensor::fft::{FftGrid, FftPlan};

const REALITY_TOLERANCE: f64 = 4096.0 * f64::EPSILON;
const TOTAL_CHARGE_TOLERANCE: f64 = 1.0e-8;

/// Full-potential electronic-Hartree and periodic-nuclear specification.
#[derive(Clone, Debug, PartialEq)]
pub struct ElectrostaticSpec {
    weinert: WeinertHartreeSpec,
    nuclear_charges: Vec<f64>,
}

impl ElectrostaticSpec {
    /// Construct an electronic-Hartree specification with explicit nuclei.
    pub fn new(
        weinert: WeinertHartreeSpec,
        nuclear_charges: Vec<f64>,
    ) -> Result<Self, RegionalElectrostaticError> {
        require_electronic_treatment(weinert)?;
        Ok(Self {
            weinert,
            nuclear_charges,
        })
    }

    /// Weinert order and electronic constant-mode treatment.
    pub fn weinert(&self) -> WeinertHartreeSpec {
        self.weinert
    }

    /// Positive nuclear charges in geometry site order.
    pub fn nuclear_charges(&self) -> &[f64] {
        &self.nuclear_charges
    }
}

/// Electrostatic potential and the energy terms consumed by an SCF step.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionalElectrostaticResult {
    /// Scalar `V_H + V_nuclear`. Its interstitial coefficients are
    /// step-function masked and ready for the LAPW operator boundary.
    pub potential: RegionalScalarField,
    /// SPEX Coulomb integral `C = integral n (V_H + V_nuc)`.
    pub coulomb: Hartree,
    /// SPEX Madelung term `M = E_en + 2 E_II`.
    pub madelung: Hartree,
    /// Conventional electronic Hartree energy `E_H = 1/2 integral n V_H`.
    pub electron_hartree: Hartree,
    /// Electron-nuclear energy `E_en = integral n V_nuc`.
    pub electron_nuclear: Hartree,
    /// Periodic ion-ion energy in the common zero-mean gauge.
    pub nuclear_nuclear: Hartree,
    /// Dense complex-harmonic charge density passed to Weinert.
    pub weinert_density: WeinertChargeDensity,
    /// Raw unmasked electronic Hartree potential.
    pub raw_hartree: RawHartreePotential,
    /// Raw unmasked periodic nuclear external potential.
    pub raw_nuclear: RawNuclearPotential,
    /// Raw unmasked sum of electronic and nuclear potentials.
    pub raw_electrostatic: RawElectrostaticPotential,
}

/// Convert the regional electronic charge component and solve its electrostatics.
///
/// The API accepts only [`RegionalScalarField`], so no magnetization component
/// can enter Poisson's equation. The electronic and nuclear
/// subsystems each omit their constant Fourier source through compensating
/// backgrounds; this adapter additionally requires their physical source
/// charges to cancel. The resulting raw interstitial potential is convolved
/// with the interstitial step function before it is exposed as a
/// [`RegionalScalarField`].
pub fn evaluate_regional_electrostatics(
    charge: &RegionalScalarField,
    spec: &ElectrostaticSpec,
) -> Result<RegionalElectrostaticResult, RegionalElectrostaticError> {
    let weinert_density = weinert_density(charge)?;
    let raw_hartree = solve_weinert_hartree(&weinert_density, spec.weinert())?;
    let raw_nuclear =
        solve_periodic_nuclear_potential(&weinert_density, spec.nuclear_charges(), spec.weinert())?;
    let raw_electrostatic = raw_hartree.add_nuclear_external(&raw_nuclear)?;

    let charge_scale = raw_hartree
        .source_charge()
        .abs()
        .max(raw_nuclear.source_charge().abs())
        .max(1.0);
    let net_charge = raw_electrostatic.source_charge();
    let tolerance = TOTAL_CHARGE_TOLERANCE * charge_scale;
    if net_charge.abs() > tolerance {
        return Err(RegionalElectrostaticError::NonNeutralElectronNuclear {
            charge: net_charge,
            tolerance,
        });
    }

    let layout = weinert_density.interstitial().layout();
    let raw_interstitial = [
        raw_hartree.interstitial(),
        raw_nuclear.interstitial(),
        raw_electrostatic.interstitial(),
    ];
    if raw_interstitial.iter().any(|raw| raw.layout() != layout) {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }
    let coefficients = raw_interstitial.map(|raw| {
        raw.coefficients()
            .map(|value| value.as_complex())
            .collect::<Vec<_>>()
    });
    let mut integrals = [
        muffin_tin_density_potential_integral(&weinert_density, raw_hartree.muffin_tins())?,
        muffin_tin_density_potential_integral(&weinert_density, raw_nuclear.muffin_tins())?,
        muffin_tin_density_potential_integral(&weinert_density, raw_electrostatic.muffin_tins())?,
    ];
    let volume = weinert_density.geometry().cell_volume().get();
    let density_coefficients = weinert_density.interstitial().coefficients();
    let (mut masked_total, interstitial_integrals) = mask_and_integrate_interstitial(
        charge.geometry(),
        layout,
        &coefficients,
        density_coefficients,
        volume,
    )?;
    for (integral, interstitial) in integrals.iter_mut().zip(interstitial_integrals) {
        integral.0 += interstitial.0;
        integral.1 += interstitial.1;
    }
    let [
        (hartree_value, hartree_scale),
        (nuclear_value, nuclear_scale),
        (coulomb_value, coulomb_scale),
    ] = integrals;
    let hartree_integral =
        checked_real_hartree(hartree_value, hartree_scale, "electronic Hartree energy")?;
    let electron_nuclear =
        checked_real_hartree(nuclear_value, nuclear_scale, "electron-nuclear energy")?;
    let coulomb = checked_real_hartree(coulomb_value, coulomb_scale, "Coulomb integral")?;
    let electron_hartree = Hartree(0.5 * hartree_integral.get());
    let nuclear_nuclear = nuclear_nuclear_energy(&raw_nuclear)?;
    let madelung = Hartree(electron_nuclear.get() + 2.0 * nuclear_nuclear.get());
    canonicalize_fourier(layout, &mut masked_total)?;
    let interstitial = InterstitialField::from_fourier_field(HermitianFourierField::new(
        layout.clone(),
        masked_total,
    )?);
    let potential = regional_potential(charge, &raw_electrostatic, interstitial)?;

    Ok(RegionalElectrostaticResult {
        potential,
        coulomb,
        madelung,
        electron_hartree,
        electron_nuclear,
        nuclear_nuclear,
        weinert_density,
        raw_hartree,
        raw_nuclear,
        raw_electrostatic,
    })
}

fn require_electronic_treatment(
    spec: WeinertHartreeSpec,
) -> Result<(), RegionalElectrostaticError> {
    if spec.charge_treatment() != PeriodicChargeTreatment::ElectronicWithUniformBackground {
        Err(RegionalElectrostaticError::NonElectronicChargeTreatment)
    } else {
        Ok(())
    }
}

fn weinert_density(
    charge: &RegionalScalarField,
) -> Result<WeinertChargeDensity, RegionalElectrostaticError> {
    let muffin_tins = charge
        .muffin_tins()
        .iter()
        .map(muffin_tin_charge)
        .collect::<Result<Vec<_>, _>>()?;

    let interstitial = charge.interstitial().field().clone();
    Ok(WeinertChargeDensity::new(
        charge.geometry().clone(),
        muffin_tins,
        interstitial,
    )?)
}

fn muffin_tin_charge(
    charge: &MuffinTinField,
) -> Result<MuffinTinChargeDensity, RegionalElectrostaticError> {
    let field = charge.field();
    let l_max = field
        .channels()
        .map(|(channel, _)| channel.l)
        .max()
        .unwrap_or(0);
    let n_radial = charge.mesh().len();
    let mut coefficients = vec![Complex64::default(); lm_count(l_max) * n_radial];
    for (channel, values) in field.channels() {
        match field.convention() {
            HarmonicConvention::Complex => {
                let start = channel.index() * n_radial;
                coefficients[start..start + n_radial].copy_from_slice(values);
            }
            HarmonicConvention::Real => {
                accumulate_real_channel(
                    &mut coefficients,
                    n_radial,
                    channel,
                    values.iter().copied(),
                );
            }
        }
    }
    Ok(MuffinTinChargeDensity::new(
        charge.mesh().clone(),
        l_max,
        coefficients,
    )?)
}

fn accumulate_real_channel(
    coefficients: &mut [Complex64],
    n_radial: usize,
    channel: Lm,
    values: impl Iterator<Item = Complex64>,
) {
    if channel.m == 0 {
        let start = channel.index() * n_radial;
        for (target, value) in coefficients[start..start + n_radial].iter_mut().zip(values) {
            *target += value;
        }
        return;
    }
    let q = channel.m.unsigned_abs() as i32;
    let positive = lm_index(channel.l, q).expect("validated real harmonic") * n_radial;
    let negative = lm_index(channel.l, -q).expect("validated real harmonic") * n_radial;
    let inverse_sqrt_two = 1.0 / 2.0_f64.sqrt();
    let phase = if q % 2 == 0 { 1.0 } else { -1.0 };
    for (radial, value) in values.enumerate() {
        if channel.m > 0 {
            coefficients[positive + radial] += phase * inverse_sqrt_two * value;
            coefficients[negative + radial] += inverse_sqrt_two * value;
        } else {
            coefficients[positive + radial] += Complex64::new(0.0, inverse_sqrt_two) * value;
            coefficients[negative + radial] +=
                Complex64::new(0.0, -phase * inverse_sqrt_two) * value;
        }
    }
}

fn regional_potential(
    charge: &RegionalScalarField,
    raw: &RawElectrostaticPotential,
    interstitial: InterstitialField,
) -> Result<RegionalScalarField, RegionalElectrostaticError> {
    let muffin_tins = raw
        .muffin_tins()
        .iter()
        .map(raw_muffin_tin_field)
        .collect::<Result<Vec<_>, _>>()?;
    RegionalScalarField::new(charge.geometry().clone(), muffin_tins, interstitial)
        .map_err(Into::into)
}

fn raw_muffin_tin_field(
    raw: &MuffinTinHartreePotential,
) -> Result<MuffinTinField, RegionalElectrostaticError> {
    let mut channels = Vec::with_capacity(lm_count(raw.l_max()));
    for l in 0..=raw.l_max() {
        for m in -(l as i32)..=l as i32 {
            let values = raw
                .channel(l, m)
                .expect("raw potential stores every channel through l_max")
                .iter()
                .map(|value| value.as_complex())
                .collect();
            channels.push(((l, m), values));
        }
    }
    Ok(MuffinTinField::new(
        raw.mesh().clone(),
        SphereField::new(HarmonicConvention::Complex, channels)?,
    )?)
}

#[cfg(not(feature = "fft-fftw"))]
fn mask_and_integrate_interstitial(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    coefficients: &[Vec<Complex64>; 3],
    density_coefficients: &[Complex64],
    volume: f64,
) -> Result<(Vec<Complex64>, [(Complex64, f64); 3]), RegionalElectrostaticError> {
    if coefficients.iter().any(|field| field.len() != layout.len())
        || density_coefficients.len() != layout.len()
    {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }

    let reciprocal = layout.reciprocal();
    let mut masked = Vec::with_capacity(layout.len());
    let mut step_coefficients = FxHashMap::default();
    let mut integrals = [(Complex64::default(), 0.0); 3];
    for (target_position, target) in layout.vectors().iter().enumerate() {
        let mut value = Complex64::default();
        for (source_position, source) in layout.vectors().iter().enumerate() {
            let difference = reciprocal_difference(target.index, source.index)?;
            let theta = match step_coefficients.entry(difference) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    *entry.insert(geometry.coefficient(reciprocal.cartesian(difference))?)
                }
            };
            value += theta * coefficients[2][source_position];
            let rho = density_coefficients[target_position];
            if rho != Complex64::default() {
                for field in 0..3 {
                    let term = volume * rho.conj() * theta * coefficients[field][source_position];
                    integrals[field].0 += term;
                    integrals[field].1 += term.norm();
                }
            }
        }
        masked.push(value);
    }
    Ok((masked, integrals))
}

#[cfg(feature = "fft-fftw")]
fn mask_and_integrate_interstitial(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    coefficients: &[Vec<Complex64>; 3],
    density_coefficients: &[Complex64],
    volume: f64,
) -> Result<(Vec<Complex64>, [(Complex64, f64); 3]), RegionalElectrostaticError> {
    if density_coefficients.len() != layout.len() {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }
    let fields = coefficients.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let masked = mask_fourier_fields_fft(geometry, layout, &fields)?;
    let mut integrals = [(Complex64::default(), 0.0); 3];
    for (field, values) in masked.iter().enumerate() {
        for (&rho, &potential) in density_coefficients.iter().zip(values) {
            if rho != Complex64::default() {
                let term = volume * rho.conj() * potential;
                integrals[field].0 += term;
                integrals[field].1 += term.norm();
            }
        }
    }
    let masked_total = masked
        .into_iter()
        .nth(2)
        .expect("three electrostatic fields were transformed");
    Ok((masked_total, integrals))
}

#[cfg(all(test, not(feature = "fft-fftw")))]
fn mask_fourier_coefficients(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    raw_coefficients: &[Complex64],
) -> Result<Vec<Complex64>, RegionalElectrostaticError> {
    if raw_coefficients.len() != layout.len() {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }
    let reciprocal = layout.reciprocal();
    let mut masked = Vec::with_capacity(layout.len());
    let mut step_coefficients = FxHashMap::default();
    for target in layout.vectors() {
        let mut value = Complex64::default();
        for (source_position, source) in layout.vectors().iter().enumerate() {
            let difference = reciprocal_difference(target.index, source.index)?;
            let theta = match step_coefficients.entry(difference) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    *entry.insert(geometry.coefficient(reciprocal.cartesian(difference))?)
                }
            };
            value += theta * raw_coefficients[source_position];
        }
        masked.push(value);
    }
    Ok(masked)
}

#[cfg(all(test, feature = "fft-fftw"))]
fn mask_fourier_coefficients(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    raw_coefficients: &[Complex64],
) -> Result<Vec<Complex64>, RegionalElectrostaticError> {
    Ok(
        mask_fourier_fields_fft(geometry, layout, &[raw_coefficients])?
            .pop()
            .expect("one Fourier field was transformed"),
    )
}

#[cfg(feature = "fft-fftw")]
fn mask_fourier_fields_fft(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    raw_fields: &[&[Complex64]],
) -> Result<Vec<Vec<Complex64>>, RegionalElectrostaticError> {
    if raw_fields
        .iter()
        .any(|coefficients| coefficients.len() != layout.len())
    {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }
    if layout.vectors().is_empty() {
        return Ok(vec![Vec::new(); raw_fields.len()]);
    }

    let mut minimum = layout.vectors()[0].index;
    let mut maximum = minimum;
    for vector in &layout.vectors()[1..] {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(vector.index[axis]);
            maximum[axis] = maximum[axis].max(vector.index[axis]);
        }
    }
    let span = reciprocal_difference(maximum, minimum)?;
    let dimensions = span.map(|component| 2 * component as usize + 1);
    let grid = FftGrid::new(dimensions)?;
    let mut plan = FftPlan::new(grid)?;

    let reciprocal = layout.reciprocal();
    let mut step = vec![Complex64::default(); grid.len()];
    for first in -span[0]..=span[0] {
        for second in -span[1]..=span[1] {
            for third in -span[2]..=span[2] {
                let difference = [first, second, third];
                step[grid.index(difference)] =
                    geometry.coefficient(reciprocal.cartesian(difference))?;
            }
        }
    }
    let step_spectrum = plan.forward(&step)?;

    let mut masked_fields = Vec::with_capacity(raw_fields.len());
    for raw_coefficients in raw_fields {
        let mut source = vec![Complex64::default(); grid.len()];
        for (vector, &coefficient) in layout.vectors().iter().zip(*raw_coefficients) {
            source[grid.index(vector.index)] = coefficient;
        }
        let mut spectrum = plan.forward(&source)?;
        for (value, &theta) in spectrum.iter_mut().zip(&step_spectrum) {
            *value *= theta;
        }
        let convolution = plan.inverse(&spectrum)?;
        masked_fields.push(
            layout
                .vectors()
                .iter()
                .map(|vector| convolution[grid.index(vector.index)])
                .collect(),
        );
    }
    Ok(masked_fields)
}

fn muffin_tin_density_potential_integral(
    density: &WeinertChargeDensity,
    muffin_tins: &[MuffinTinHartreePotential],
) -> Result<(Complex64, f64), RegionalElectrostaticError> {
    if density.muffin_tins().len() != muffin_tins.len() {
        return Err(RegionalElectrostaticError::RawLayoutMismatch);
    }
    let mut total = Complex64::default();
    let mut scale = 0.0;
    for (charge, potential) in density.muffin_tins().iter().zip(muffin_tins) {
        if charge.mesh() != potential.mesh() || charge.l_max() != potential.l_max() {
            return Err(RegionalElectrostaticError::RawLayoutMismatch);
        }
        let radii = charge.mesh().radii();
        for l in 0..=charge.l_max() {
            for m in -(l as i32)..=l as i32 {
                let products = charge
                    .channel(l, m)
                    .expect("dense charge channel")
                    .iter()
                    .zip(potential.channel(l, m).expect("dense potential channel"))
                    .zip(radii)
                    .map(|((&rho, &value), radius)| {
                        rho.conj() * value.as_complex() * radius.get().powi(2)
                    })
                    .collect::<Vec<_>>();
                let real = products.iter().map(|value| value.re).collect::<Vec<_>>();
                let imaginary = products.iter().map(|value| value.im).collect::<Vec<_>>();
                let contribution = Complex64::new(
                    charge.mesh().integrate(&real)?,
                    charge.mesh().integrate(&imaginary)?,
                );
                total += contribution;
                scale += contribution.norm();
            }
        }
    }

    Ok((total, scale))
}

fn nuclear_nuclear_energy(
    nuclear: &RawNuclearPotential,
) -> Result<Hartree, RegionalElectrostaticError> {
    let mut energy = 0.0;
    for (site, (&charge, potential)) in nuclear
        .nuclear_charges()
        .iter()
        .zip(nuclear.muffin_tins())
        .enumerate()
    {
        let monopole = potential
            .channel(0, 0)
            .ok_or(RegionalElectrostaticError::MissingNuclearMonopole { site })?;
        let surface = monopole
            .last()
            .ok_or(RegionalElectrostaticError::MissingNuclearMonopole { site })?
            .as_complex();
        let radius = potential.mesh().last().get();
        // The nuclear background contributes a quadratic monopole that
        // vanishes at the boundary but not at the nucleus.
        let regular = surface / (4.0 * PI).sqrt()
            + charge / radius
            + 2.0 * PI / 3.0 * nuclear.neutralizing_background_density() * radius.powi(2);
        if regular.im.abs() > REALITY_TOLERANCE * regular.norm().max(1.0) {
            return Err(RegionalElectrostaticError::NonRealEnergy {
                quantity: "regular nuclear potential",
                imaginary: regular.im,
                tolerance: REALITY_TOLERANCE * regular.norm().max(1.0),
            });
        }
        energy -= 0.5 * charge * regular.re;
    }
    Hartree::checked(energy).ok_or(RegionalElectrostaticError::NonFiniteEnergy {
        quantity: "nuclear-nuclear energy",
    })
}

fn checked_real_hartree(
    value: Complex64,
    scale: f64,
    quantity: &'static str,
) -> Result<Hartree, RegionalElectrostaticError> {
    let tolerance = REALITY_TOLERANCE * scale.max(value.norm()).max(1.0);
    if value.im.abs() > tolerance {
        return Err(RegionalElectrostaticError::NonRealEnergy {
            quantity,
            imaginary: value.im,
            tolerance,
        });
    }
    Hartree::checked(value.re).ok_or(RegionalElectrostaticError::NonFiniteEnergy { quantity })
}

fn canonicalize_fourier(
    layout: &FourierLayout,
    coefficients: &mut [Complex64],
) -> Result<(), RegionalElectrostaticError> {
    for vector in layout.vectors() {
        let position = layout
            .index(vector.index)
            .expect("layout contains its own vector");
        let opposite_index = vector
            .index
            .map(|component| component.checked_neg())
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .and_then(|values| values.try_into().ok())
            .ok_or(RegionalElectrostaticError::ReciprocalIndexOverflow {
                left: [0; 3],
                right: vector.index,
            })?;
        let opposite = layout
            .index(opposite_index)
            .ok_or(FourierFieldError::MissingConjugate {
                index: vector.index,
            })?;
        if vector.index == [0; 3] {
            let residual = coefficients[position].im.abs();
            let tolerance = REALITY_TOLERANCE * coefficients[position].norm().max(1.0);
            if residual > tolerance {
                return Err(RegionalElectrostaticError::NonHermitianMaskedPotential {
                    g: vector.index,
                    residual,
                    tolerance,
                });
            }
            coefficients[position].im = 0.0;
        } else if vector.index < opposite_index {
            let residual = (coefficients[opposite] - coefficients[position].conj()).norm();
            let tolerance = REALITY_TOLERANCE
                * coefficients[position]
                    .norm()
                    .max(coefficients[opposite].norm())
                    .max(1.0);
            if residual > tolerance {
                return Err(RegionalElectrostaticError::NonHermitianMaskedPotential {
                    g: vector.index,
                    residual,
                    tolerance,
                });
            }
            let average = (coefficients[position] + coefficients[opposite].conj()) * 0.5;
            coefficients[position] = average;
            coefficients[opposite] = average.conj();
        }
    }
    Ok(())
}

fn reciprocal_difference(
    left: [i32; 3],
    right: [i32; 3],
) -> Result<[i32; 3], RegionalElectrostaticError> {
    Ok([
        left[0]
            .checked_sub(right[0])
            .ok_or(RegionalElectrostaticError::ReciprocalIndexOverflow { left, right })?,
        left[1]
            .checked_sub(right[1])
            .ok_or(RegionalElectrostaticError::ReciprocalIndexOverflow { left, right })?,
        left[2]
            .checked_sub(right[2])
            .ok_or(RegionalElectrostaticError::ReciprocalIndexOverflow { left, right })?,
    ])
}

/// Invalid regional electrostatic input or failed full-potential solve.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum RegionalElectrostaticError {
    #[error(transparent)]
    Hartree(#[from] HartreeError),
    #[error(transparent)]
    Regional(#[from] RegionalError),
    #[error(transparent)]
    Sphere(#[from] SphereFieldError),
    #[error(transparent)]
    Fourier(#[from] FourierFieldError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    StepFunction(#[from] StepFunctionError),
    #[cfg(feature = "fft-fftw")]
    #[error(transparent)]
    Fft(#[from] muffintin_tensor::fft::FftError),
    #[error("regional electrostatics requires ElectronicWithUniformBackground")]
    NonElectronicChargeTreatment,
    #[error("raw charge and potential layouts differ")]
    RawLayoutMismatch,
    #[error("electron-plus-nuclear source is not neutral: charge {charge}, tolerance {tolerance}")]
    NonNeutralElectronNuclear { charge: f64, tolerance: f64 },
    #[error("reciprocal index overflows in {left:?} - {right:?}")]
    ReciprocalIndexOverflow { left: [i32; 3], right: [i32; 3] },
    #[error(
        "masked interstitial potential is not Hermitian at G={g:?}: residual {residual}, tolerance {tolerance}"
    )]
    NonHermitianMaskedPotential {
        g: [i32; 3],
        residual: f64,
        tolerance: f64,
    },
    #[error("site {site} has no nuclear monopole sample")]
    MissingNuclearMonopole { site: usize },
    #[error("{quantity} has imaginary residual {imaginary}, tolerance {tolerance}")]
    NonRealEnergy {
        quantity: &'static str,
        imaginary: f64,
        tolerance: f64,
    },
    #[error("{quantity} is not finite")]
    NonFiniteEnergy { quantity: &'static str },
}

/// One SCF iteration's assembled potential and derived controls.
#[derive(Clone, Debug)]
pub struct ScfPotentialBuild {
    source_density: crate::RegionalDensity,
    pub potential: crate::RegionalPotential,
    pub electrostatic: RegionalElectrostaticResult,
    pub exchange_correlation: crate::RegionalXcResult,
    pub core_spec: crate::CorePotentialBuildSpec,
    pub energy_terms: crate::ScfEnergyTerms,
}

impl ScfPotentialBuild {
    /// Density from which this complete potential build was evaluated.
    pub const fn source_density(&self) -> &crate::RegionalDensity {
        &self.source_density
    }

    /// Unmasked interstitial Fourier coefficients of the periodic potential in
    /// `[scalar, bx, by, bz]` order, on the layout of [`Self::potential`].
    ///
    /// The scalar component sums the raw electrostatic potential
    /// (`V_H + V_nuclear` before the step convolution) and the XC kernel
    /// potential transformed before its step multiplication; the magnetic
    /// components are the unmasked XC fields. Both are smooth continuations
    /// through the spheres, so only their interstitial values are physical.
    /// LAPW operators must keep using the masked coefficients of
    /// [`Self::potential`].
    pub fn raw_interstitial(&self) -> Result<[InterstitialField; 4], RegionalError> {
        let electrostatic = self.electrostatic.raw_electrostatic.interstitial();
        let electrostatic = InterstitialField::from_fourier_field(HermitianFourierField::new(
            electrostatic.layout().clone(),
            electrostatic
                .coefficients()
                .map(|value| value.as_complex())
                .collect(),
        )?);
        let mut fields = self.exchange_correlation.raw_interstitial.clone();
        fields[0].add_scaled(1.0, &electrostatic)?;
        if fields[0].layout() != self.potential.scalar().interstitial().layout() {
            return Err(RegionalError::Fourier(FourierFieldError::LayoutMismatch));
        }
        Ok(fields)
    }
}

/// Failure assembling the iteration potential from a density.
#[derive(Debug, Error)]
pub enum ScfPotentialBuildError {
    #[error(transparent)]
    Hartree(#[from] muffintin_coulomb::HartreeError),
    #[error(transparent)]
    Electrostatic(#[from] RegionalElectrostaticError),
    #[error(transparent)]
    Xc(#[from] crate::RegionalXcError),
    #[error(transparent)]
    Regional(#[from] RegionalError),
}

/// Electronic Hartree plus periodic nuclei plus XC on a regional density.
pub fn build_scf_potential(
    density: &crate::RegionalDensity,
    nuclear_charges: &[f64],
    exchange_correlation: crate::ScfExchangeCorrelation,
) -> Result<ScfPotentialBuild, ScfPotentialBuildError> {
    let electrostatic = evaluate_regional_electrostatics(
        density.charge(),
        &ElectrostaticSpec::new(
            muffintin_coulomb::WeinertHartreeSpec::electronic(4)?,
            nuclear_charges.to_vec(),
        )?,
    )?;
    let output_l_max = std::iter::once(density.charge())
        .chain(density.magnetization())
        .flat_map(RegionalScalarField::muffin_tins)
        .flat_map(|field| field.field().channels().map(|(channel, _)| channel.l))
        .max()
        .unwrap_or(0);
    let mut xc_field_spec = crate::xc_spec_for_density(
        density,
        output_l_max,
        exchange_correlation.noncollinear_route,
    );
    if let Some(interstitial_grid) = exchange_correlation.interstitial_grid {
        xc_field_spec.interstitial_divisions = interstitial_grid;
    }
    if let Some(angular_order) = exchange_correlation.angular_order {
        xc_field_spec.angular_order = angular_order;
    }
    let exchange_correlation_result =
        crate::evaluate_regional_xc(exchange_correlation.functional, density, xc_field_spec)?;
    assemble_scf_potential_from_parts(
        density,
        electrostatic,
        exchange_correlation_result,
        exchange_correlation.functional,
        xc_field_spec,
    )
}

/// Assemble one complete SCF potential from an already evaluated
/// electrostatic field and exchange-correlation field.
///
/// This is the root-side join used by blocked XC evaluation.  Keeping the
/// electrostatic result intact preserves the raw, unmasked periodic fields
/// required by [`crate::CoreStation`] and the exact density from which every
/// energy contraction was evaluated.
pub fn assemble_scf_potential_from_parts(
    density: &crate::RegionalDensity,
    electrostatic: RegionalElectrostaticResult,
    exchange_correlation_result: crate::RegionalXcResult,
    functional: crate::XcFunctional,
    xc_field_spec: crate::XcFieldSpec,
) -> Result<ScfPotentialBuild, ScfPotentialBuildError> {
    let mut scalar = electrostatic.potential.clone();
    scalar.add_scaled(1.0, exchange_correlation_result.potential.scalar())?;
    let potential = crate::RegionalPotential::new(
        scalar,
        exchange_correlation_result.potential.magnetic().clone(),
    )?;
    Ok(ScfPotentialBuild {
        source_density: density.clone(),
        potential,
        core_spec: crate::CorePotentialBuildSpec {
            continuation: muffintin_sphere::CorePotentialContinuationSpec::default(),
            xc_functional: functional,
            xc_noncollinear_route: xc_field_spec.noncollinear_route,
            xc_angular_order: xc_field_spec.angular_order,
        },
        energy_terms: crate::ScfEnergyTerms {
            madelung: electrostatic.madelung,
            coulomb: electrostatic.coulomb,
            exchange_correlation: exchange_correlation_result.exchange_correlation_energy,
            exchange_correlation_potential: exchange_correlation_result.density_potential_integral,
        },
        electrostatic,
        exchange_correlation: exchange_correlation_result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RegionalDensity;
    use muffintin_core::{
        Bohr, ExponentialMesh, GVector, InverseBohr, ReciprocalLattice, Sphere, VolumeBohr3,
        spherical_bessel_j,
    };
    use std::f64::consts::TAU;

    const LATTICE: f64 = 8.0;
    const RADIUS: f64 = 1.0;
    const CENTER: [Bohr; 3] = [Bohr(4.0), Bohr(4.0), Bohr(4.0)];

    fn reciprocal() -> ReciprocalLattice {
        ReciprocalLattice::from_direct([
            [Bohr(LATTICE), Bohr(0.0), Bohr(0.0)],
            [Bohr(0.0), Bohr(LATTICE), Bohr(0.0)],
            [Bohr(0.0), Bohr(0.0), Bohr(LATTICE)],
        ])
        .unwrap()
    }

    fn shell_layout(shells: f64) -> FourierLayout {
        let reciprocal = reciprocal();
        let cutoff = InverseBohr(shells * TAU / LATTICE);
        FourierLayout::new(reciprocal, reciprocal.enumerate(cutoff).unwrap()).unwrap()
    }

    fn line_layout() -> FourierLayout {
        let reciprocal = reciprocal();
        let vectors = [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]
            .into_iter()
            .map(|index| {
                let cartesian = reciprocal.cartesian(index);
                let norm = cartesian
                    .iter()
                    .map(|component| component.get().powi(2))
                    .sum::<f64>()
                    .sqrt();
                GVector {
                    index,
                    cartesian,
                    norm: InverseBohr(norm),
                }
            })
            .collect();
        FourierLayout::new(reciprocal, vectors).unwrap()
    }

    fn mesh() -> ExponentialMesh {
        let first: f64 = 1.0e-5;
        let number = 101;
        let increment = (RADIUS / first).ln() / (number - 1) as f64;
        ExponentialMesh::new(Bohr(first), increment, number).unwrap()
    }

    fn sphere_field(mesh: &ExponentialMesh, value: f64) -> MuffinTinField {
        MuffinTinField::new(
            mesh.clone(),
            SphereField::new(
                HarmonicConvention::Real,
                [(
                    (0, 0),
                    vec![Complex64::new((4.0 * PI).sqrt() * value, 0.0); mesh.len()],
                )],
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn regional_charge() -> RegionalScalarField {
        let layout = shell_layout(3.0);
        let interstitial = |mean: f64, mode: Complex64| {
            let coefficients = layout
                .vectors()
                .iter()
                .map(|vector| match vector.index {
                    [0, 0, 0] => Complex64::new(mean, 0.0),
                    [1, 0, 0] => mode,
                    [-1, 0, 0] => mode.conj(),
                    _ => Complex64::default(),
                })
                .collect();
            InterstitialField::from_fourier_field(
                HermitianFourierField::new(layout.clone(), coefficients).unwrap(),
            )
        };
        let radial_mesh = mesh();
        RegionalScalarField::new(
            InterstitialGeometry::new(
                VolumeBohr3(LATTICE.powi(3)),
                vec![Sphere {
                    center: CENTER,
                    radius: Bohr(RADIUS),
                }],
            )
            .unwrap(),
            vec![sphere_field(&radial_mesh, 0.03)],
            interstitial(0.03, Complex64::new(0.003, 0.0005)),
        )
        .unwrap()
    }

    #[test]
    fn sparse_real_charge_becomes_dense_complex_harmonics() {
        let radial_mesh = ExponentialMesh::new(Bohr(0.01), 0.2, 7).unwrap();
        let make = |positive: f64, negative: f64| {
            MuffinTinField::new(
                radial_mesh.clone(),
                SphereField::new(
                    HarmonicConvention::Real,
                    [
                        (
                            (1, -1),
                            vec![Complex64::new(negative, 0.0); radial_mesh.len()],
                        ),
                        (
                            (1, 1),
                            vec![Complex64::new(positive, 0.0); radial_mesh.len()],
                        ),
                    ],
                )
                .unwrap(),
            )
            .unwrap()
        };
        let dense = muffin_tin_charge(&make(2.0, 3.0)).unwrap();
        assert_eq!(dense.l_max(), 1);
        assert_eq!(dense.channel(0, 0).unwrap(), vec![Complex64::default(); 7]);
        let inverse_sqrt_two = 1.0 / 2.0_f64.sqrt();
        let positive = Complex64::new(-2.0 * inverse_sqrt_two, 3.0 * inverse_sqrt_two);
        let negative = Complex64::new(2.0 * inverse_sqrt_two, 3.0 * inverse_sqrt_two);
        assert!(
            dense
                .channel(1, 1)
                .unwrap()
                .iter()
                .all(|&value| value == positive)
        );
        assert!(
            dense
                .channel(1, -1)
                .unwrap()
                .iter()
                .all(|&value| value == negative)
        );
        assert_eq!(negative, -positive.conj());
        assert_eq!(dense.channel(1, 0).unwrap(), vec![Complex64::default(); 7]);
    }

    #[test]
    fn mask_convolution_handles_uniform_and_finite_fourier_fields() {
        let layout = line_layout();
        let geometry = InterstitialGeometry::new(
            VolumeBohr3(LATTICE.powi(3)),
            vec![Sphere {
                center: [Bohr(0.0); 3],
                radius: Bohr(0.5),
            }],
        )
        .unwrap();
        let uniform = [
            Complex64::default(),
            Complex64::new(2.0, 0.0),
            Complex64::default(),
        ];
        let mut masked_uniform = mask_fourier_coefficients(&geometry, &layout, &uniform).unwrap();
        canonicalize_fourier(&layout, &mut masked_uniform).unwrap();
        for (position, target) in layout.vectors().iter().enumerate() {
            let expected = 2.0 * geometry.coefficient(target.cartesian).unwrap();
            assert!((masked_uniform[position] - expected).norm() < 1.0e-14);
        }

        let mode = Complex64::new(0.7, 0.2);
        let finite = [mode.conj(), Complex64::default(), mode];
        let mut masked_finite = mask_fourier_coefficients(&geometry, &layout, &finite).unwrap();
        canonicalize_fourier(&layout, &mut masked_finite).unwrap();
        for (position, target) in layout.vectors().iter().enumerate() {
            let minus = reciprocal_difference(target.index, [-1, 0, 0]).unwrap();
            let plus = reciprocal_difference(target.index, [1, 0, 0]).unwrap();
            let expected = geometry
                .coefficient(layout.reciprocal().cartesian(minus))
                .unwrap()
                * mode.conj()
                + geometry
                    .coefficient(layout.reciprocal().cartesian(plus))
                    .unwrap()
                    * mode;
            assert!((masked_finite[position] - expected).norm() < 1.0e-14);
        }
        HermitianFourierField::new(layout, masked_finite).unwrap();
    }

    #[test]
    fn mask_and_interstitial_integrals_match_sparse_three_dimensional_finite_sum() {
        let reciprocal = reciprocal();
        let vectors = [[1, -1, 0], [1, 0, -1], [0, 0, 0], [-1, 1, 0], [-1, 0, 1]]
            .into_iter()
            .map(|index| {
                let cartesian = reciprocal.cartesian(index);
                let norm = cartesian
                    .iter()
                    .map(|component| component.get().powi(2))
                    .sum::<f64>()
                    .sqrt();
                GVector {
                    index,
                    cartesian,
                    norm: InverseBohr(norm),
                }
            })
            .collect();
        let layout = FourierLayout::new(reciprocal, vectors).unwrap();
        let geometry = InterstitialGeometry::new(
            VolumeBohr3(LATTICE.powi(3)),
            vec![Sphere {
                center: [Bohr(1.25), Bohr(2.375), Bohr(3.5)],
                radius: Bohr(0.5),
            }],
        )
        .unwrap();
        let first = Complex64::new(0.7, 0.2);
        let second = Complex64::new(-0.3, 0.4);
        let finite = [
            first,
            second.conj(),
            Complex64::new(0.1, 0.0),
            first.conj(),
            second,
        ];
        HermitianFourierField::new(layout.clone(), finite.to_vec()).unwrap();

        let finite_sum = |coefficients: &[Complex64]| {
            layout
                .vectors()
                .iter()
                .map(|target| {
                    layout
                        .vectors()
                        .iter()
                        .zip(coefficients)
                        .map(|(source, &coefficient)| {
                            let difference =
                                reciprocal_difference(target.index, source.index).unwrap();
                            geometry
                                .coefficient(layout.reciprocal().cartesian(difference))
                                .unwrap()
                                * coefficient
                        })
                        .sum::<Complex64>()
                })
                .collect::<Vec<_>>()
        };
        let fields = [
            finite.iter().map(|&value| value * 0.75).collect(),
            finite.iter().map(|&value| value * -1.25).collect(),
            finite.to_vec(),
        ];
        let density = [
            Complex64::new(0.2, -0.1),
            Complex64::new(-0.4, -0.05),
            Complex64::new(0.3, 0.0),
            Complex64::new(0.2, 0.1),
            Complex64::new(-0.4, 0.05),
        ];
        HermitianFourierField::new(layout.clone(), density.to_vec()).unwrap();
        let expected_fields = fields
            .iter()
            .map(|coefficients| finite_sum(coefficients))
            .collect::<Vec<_>>();
        let volume = geometry.cell_volume().get();
        let (mut masked, integrals) =
            mask_and_integrate_interstitial(&geometry, &layout, &fields, &density, volume).unwrap();

        for (&actual, &expected) in masked.iter().zip(&expected_fields[2]) {
            assert!((actual - expected).norm() < 1.0e-14);
        }
        for ((actual, _), expected_values) in integrals.into_iter().zip(expected_fields) {
            let expected = volume
                * density
                    .iter()
                    .zip(expected_values)
                    .map(|(&rho, potential)| rho.conj() * potential)
                    .sum::<Complex64>();
            assert!((actual - expected).norm() < 2.0e-10);
        }
        canonicalize_fourier(&layout, &mut masked).unwrap();
        HermitianFourierField::new(layout, masked).unwrap();
    }

    #[test]
    fn regional_electrostatics_closes_boundary_energy_spin_and_layout() {
        let charge = regional_charge();
        let converted = weinert_density(&charge).unwrap();
        let electronic =
            solve_weinert_hartree(&converted, WeinertHartreeSpec::electronic(4).unwrap()).unwrap();
        let spec = ElectrostaticSpec::new(
            WeinertHartreeSpec::electronic(4).unwrap(),
            vec![electronic.source_charge()],
        )
        .unwrap();
        let result = evaluate_regional_electrostatics(&charge, &spec).unwrap();

        assert!(result.raw_electrostatic.source_charge().abs() < 1.0e-12);
        assert!(
            result
                .raw_electrostatic
                .neutralizing_background_density()
                .abs()
                < 1.0e-14
        );
        assert_eq!(
            result.potential.interstitial().layout(),
            charge.interstitial().layout()
        );
        assert_eq!(
            result.potential.muffin_tins()[0].mesh(),
            charge.muffin_tins()[0].mesh()
        );
        assert_eq!(
            result.potential.muffin_tins()[0].field().convention(),
            HarmonicConvention::Complex
        );

        let raw_coefficients = result
            .raw_electrostatic
            .interstitial()
            .coefficients()
            .map(|value| value.as_complex())
            .collect::<Vec<_>>();
        let mut expected_masked = mask_fourier_coefficients(
            charge.geometry(),
            charge.interstitial().layout(),
            &raw_coefficients,
        )
        .unwrap();
        canonicalize_fourier(charge.interstitial().layout(), &mut expected_masked).unwrap();
        assert_eq!(
            result.potential.interstitial().field().coefficients(),
            expected_masked
        );

        let raw_boundary = result.raw_electrostatic.muffin_tins()[0]
            .channel(0, 0)
            .unwrap()
            .last()
            .unwrap()
            .as_complex();
        let y00 = 1.0 / (4.0 * PI).sqrt();
        let mut fourier_boundary = Complex64::default();
        for vector in result.raw_electrostatic.interstitial().layout().vectors() {
            let phase = vector
                .cartesian
                .iter()
                .zip(CENTER)
                .map(|(component, coordinate)| component.get() * coordinate.get())
                .sum::<f64>();
            fourier_boundary += 4.0
                * PI
                * spherical_bessel_j(0, vector.norm.get() * RADIUS)
                * Complex64::from_polar(1.0, phase)
                * y00
                * result
                    .raw_electrostatic
                    .interstitial()
                    .coefficient(vector.index)
                    .unwrap()
                    .as_complex();
        }
        assert!(
            (raw_boundary - fourier_boundary).norm() < 3.0e-10,
            "raw boundary {raw_boundary}, Fourier boundary {fourier_boundary}, residual {}",
            (raw_boundary - fourier_boundary).norm()
        );

        assert!(
            (result.coulomb.get()
                - (2.0 * result.electron_hartree.get() + result.electron_nuclear.get()))
            .abs()
                < 2.0e-10
        );
        assert!(
            ((result.madelung.get() - result.coulomb.get()) / 2.0
                - (result.nuclear_nuclear.get() - result.electron_hartree.get()))
            .abs()
                < 2.0e-10
        );
    }

    #[test]
    fn regional_electrostatics_rejects_non_neutral_electron_nuclear_cell() {
        let charge = regional_charge();
        let converted = weinert_density(&charge).unwrap();
        let electronic =
            solve_weinert_hartree(&converted, WeinertHartreeSpec::electronic(4).unwrap()).unwrap();
        let spec = ElectrostaticSpec::new(
            WeinertHartreeSpec::electronic(4).unwrap(),
            vec![electronic.source_charge() + 0.01],
        )
        .unwrap();
        assert!(matches!(
            evaluate_regional_electrostatics(&charge, &spec),
            Err(RegionalElectrostaticError::NonNeutralElectronNuclear { .. })
        ));
    }

    #[test]
    fn hartree_is_independent_of_magnetization_orientation() {
        let charge = regional_charge();
        let zero = charge.zero_like();
        let mut finite = charge.zero_like();
        finite.add_scaled(0.2, &charge).unwrap();
        let along_x =
            RegionalDensity::new(charge.clone(), [finite.clone(), zero.clone(), zero.clone()])
                .unwrap();
        let along_z = RegionalDensity::new(charge, [zero.clone(), zero, finite]).unwrap();
        let converted = weinert_density(along_x.charge()).unwrap();
        let spec = ElectrostaticSpec::new(
            WeinertHartreeSpec::electronic(4).unwrap(),
            vec![
                solve_weinert_hartree(&converted, WeinertHartreeSpec::electronic(4).unwrap())
                    .unwrap()
                    .source_charge(),
            ],
        )
        .unwrap();
        let x = evaluate_regional_electrostatics(along_x.charge(), &spec).unwrap();
        let z = evaluate_regional_electrostatics(along_z.charge(), &spec).unwrap();
        assert_eq!(x.potential, z.potential);
        assert_eq!(x.coulomb, z.coulomb);
    }

    /// Root-side blocked build with the same function sequence as the Python
    /// `prepare_scf_potential_blocks` / `assemble_scf_potential_blocks` pair,
    /// split into uneven radial and interstitial blocks.
    fn blocked_scf_potential(
        density: &RegionalDensity,
        nuclear_charges: &[f64],
        functional: crate::XcFunctional,
    ) -> ScfPotentialBuild {
        let electrostatic = evaluate_regional_electrostatics(
            density.charge(),
            &ElectrostaticSpec::new(
                WeinertHartreeSpec::electronic(4).unwrap(),
                nuclear_charges.to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
        let output_l_max = density
            .charge()
            .muffin_tins()
            .iter()
            .flat_map(|field| field.field().channels().map(|(channel, _)| channel.l))
            .max()
            .unwrap_or(0);
        let spec = crate::xc_spec_for_density(
            density,
            output_l_max,
            crate::NoncollinearXcRoute::LocalSpinFrame,
        );
        let mut prepared = crate::prepare_scalar_regional_xc(functional, density, spec).unwrap();
        let output_lm = lm_count(spec.output_l_max);
        let radial_total = (0..prepared.muffin_tin_site_count())
            .map(|site| prepared.muffin_tin_radii(site).len())
            .sum::<usize>();
        let mut mt_potential = vec![Complex64::default(); radial_total * 4 * output_lm];
        let mut mt_integrands = vec![0.0; radial_total * 2];
        let mut site_offset = 0;
        for site in 0..prepared.muffin_tin_site_count() {
            let radial_count = prepared.muffin_tin_radii(site).len();
            for start in (0..radial_count).step_by(17) {
                let stop = (start + 17).min(radial_count);
                let global = site_offset + start..site_offset + stop;
                crate::evaluate_scalar_muffin_tin_xc_shell_block(
                    functional,
                    prepared.muffin_tin_convention(site),
                    prepared.muffin_tin_radii(site),
                    prepared.muffin_tin_charge_channels(site),
                    prepared.muffin_tin_input_l_max(site),
                    spec.output_l_max,
                    spec.angular_order,
                    start,
                    &mut mt_potential[global.start * 4 * output_lm..global.end * 4 * output_lm],
                    &mut mt_integrands[global.start * 2..global.end * 2],
                )
                .unwrap();
            }
            site_offset += radial_count;
        }
        let point_count = prepared.interstitial_point_count();
        let mut is_potential = vec![0.0; point_count * 4];
        let mut is_integrands = vec![0.0; point_count * 2];
        for start in (0..point_count).step_by(97) {
            let stop = (start + 97).min(point_count);
            crate::evaluate_scalar_interstitial_xc_point_block(
                functional,
                prepared.interstitial_density_derivatives(),
                point_count,
                prepared.interstitial_step(),
                prepared.interstitial_point_weight(),
                start,
                &mut is_potential[start * 4..stop * 4],
                &mut is_integrands[start * 2..stop * 2],
            )
            .unwrap();
        }
        let exchange_correlation = crate::assemble_scalar_regional_xc(
            &mut prepared,
            &mt_potential,
            &mt_integrands,
            &is_potential,
            &is_integrands,
        )
        .unwrap();
        assemble_scf_potential_from_parts(
            density,
            electrostatic,
            exchange_correlation,
            functional,
            spec,
        )
        .unwrap()
    }

    #[test]
    fn raw_interstitial_matches_between_complete_and_blocked_builds() {
        // The complete build adds XC to the complex-harmonic electrostatic
        // potential, so the muffin-tin density must use that convention.
        let real = regional_charge();
        let muffin_tins = real
            .muffin_tins()
            .iter()
            .map(|field| {
                MuffinTinField::new(
                    field.mesh().clone(),
                    SphereField::new(
                        HarmonicConvention::Complex,
                        field
                            .field()
                            .channels()
                            .map(|(lm, samples)| ((lm.l, lm.m), samples.to_vec())),
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        let charge = RegionalScalarField::new(
            real.geometry().clone(),
            muffin_tins,
            real.interstitial().clone(),
        )
        .unwrap();
        let density =
            RegionalDensity::new(charge.clone(), std::array::from_fn(|_| charge.zero_like()))
                .unwrap();
        let source = solve_weinert_hartree(
            &weinert_density(&charge).unwrap(),
            WeinertHartreeSpec::electronic(4).unwrap(),
        )
        .unwrap()
        .source_charge();
        let nuclear_charges = [source];
        for functional in [crate::XcFunctional::LdaPw92, crate::XcFunctional::Pbe] {
            let complete = build_scf_potential(
                &density,
                &nuclear_charges,
                crate::ScfExchangeCorrelation {
                    functional,
                    noncollinear_route: crate::NoncollinearXcRoute::LocalSpinFrame,
                    interstitial_grid: None,
                    angular_order: None,
                },
            )
            .unwrap();
            let blocked = blocked_scf_potential(&density, &nuclear_charges, functional);
            let complete_raw = complete.raw_interstitial().unwrap();
            let blocked_raw = blocked.raw_interstitial().unwrap();
            let layout = complete.potential.scalar().interstitial().layout();
            let mut raw_parity = 0.0_f64;
            for (left, right) in complete_raw.iter().zip(&blocked_raw) {
                assert_eq!(left.layout(), layout);
                assert_eq!(right.layout(), layout);
                for ((_, a), (_, b)) in left.coefficients().zip(right.coefficients()) {
                    raw_parity = raw_parity.max((a - b).norm());
                }
            }
            let mut masked_parity = 0.0_f64;
            for ((_, a), (_, b)) in complete
                .potential
                .scalar()
                .interstitial()
                .coefficients()
                .zip(blocked.potential.scalar().interstitial().coefficients())
            {
                masked_parity = masked_parity.max((a - b).norm());
            }
            // Masking happens only in the exported LAPW field: the raw and
            // masked constant modes differ by the interstitial fraction.
            let raw_zero = complete_raw[0].coefficient([0; 3]).unwrap().re;
            let masked_zero = complete
                .potential
                .scalar()
                .interstitial()
                .coefficient([0; 3])
                .unwrap()
                .re;
            assert!((raw_zero - masked_zero).abs() > 1.0e-6);
            eprintln!(
                "DIGIT G-FPNMTO-I1 Q1 {functional:?}: max|raw_complete - raw_blocked| = {raw_parity:e} Ha, masked parity = {masked_parity:e} Ha"
            );
            assert!(raw_parity <= 1.0e-11, "{functional:?}: {raw_parity:e}");
            assert!(
                masked_parity <= 1.0e-11,
                "{functional:?}: {masked_parity:e}"
            );
        }
    }
}
