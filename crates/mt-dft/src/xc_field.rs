//! Deterministic regional transforms around the pointwise LDA/PBE kernel.

use crate::{
    DensityJet2, InterstitialField, MuffinTinField, RegionalDensity, RegionalError,
    RegionalPotential, RegionalScalarField, XcError, XcFunctional, evaluate_xc_point,
};
#[cfg(test)]
use muffintin_core::Cell;
use muffintin_core::{AngularGrid, GridError};
use muffintin_core::{
    Bohr, ExponentialMesh, FourierFieldError, FourierLayout, Hartree, InterstitialGeometry, Lm,
    MeshError, StepFunctionError, complex_spherical_harmonics, lm_count, real_spherical_harmonics,
};
use muffintin_sphere::{HarmonicConvention, SphereField, SphereFieldError};
use muffintin_tensor::fft::{FftGrid, FftPlan};
use num_complex::Complex64;
use std::collections::BTreeMap;
#[cfg(test)]
use std::f64::consts::TAU;
use std::time::Instant;
use thiserror::Error;

const REAL_TOLERANCE: f64 = 4096.0 * f64::EPSILON;
const DERIVATIVE_RADIUS_FRACTION: f64 = 0.2;
const DERIVATIVE_SPACING_FRACTION: f64 = 0.25;
const LOCAL_FRAME_MAGNETIZATION_THRESHOLD: f64 = 1.0e-12;

/// How noncollinear PBE derivatives are reduced to two local spin channels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NoncollinearXcRoute {
    /// Away from magnetization nodes, follow SPEX 06.00pre38 `potential.f`:
    /// project the density, gradient, and Hessian independently on the
    /// magnetization direction at the point.
    #[default]
    LocalSpinFrame,
    /// Treat the local eigenvalue fields `(n +/- |m|)/2` as scalar fields,
    /// including the complete Hessian of `|m|` in PBE.
    MagnetizationField,
}

/// Deterministic transform controls for regional exchange-correlation fields.
///
/// The interstitial midpoint grid is a convergence parameter for the nonlinear
/// direct/inverse Fourier transform. The kernel is evaluated at every grid
/// point, including the smooth plane-wave continuation inside the spheres, and
/// the interstitial region enters through the analytic step function truncated
/// to the density layout, so the region itself does not depend on the grid.
/// A positive-weight Lebedev rule controls the angular projection. Its
/// algebraic exactness order is independent of the output harmonic cutoff;
/// exact harmonic inner products do not guarantee nonlinear XC accuracy.
/// Muffin-tin Cartesian derivatives use fourth-order
/// symmetric differences with a step equal to one quarter of the local radial
/// spacing, capped at one fifth of the shell radius; five neighboring
/// exponential-mesh samples provide the local quartic radial interpolant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct XcFieldSpec {
    pub interstitial_divisions: [usize; 3],
    /// Exact algebraic order of a supported positive-weight Lebedev rule.
    pub angular_order: u32,
    pub output_l_max: u32,
    pub noncollinear_route: NoncollinearXcRoute,
}

impl XcFieldSpec {
    fn validate(&self, layout: &FourierLayout) -> Result<(), RegionalXcError> {
        if self.interstitial_divisions.contains(&0) {
            return Err(RegionalXcError::ZeroInterstitialDivision(
                self.interstitial_divisions,
            ));
        }
        if self.output_l_max > i32::MAX as u32 {
            return Err(RegionalXcError::OutputLMaxTooLarge(self.output_l_max));
        }
        let channel_count = u64::from(self.output_l_max + 1).pow(2);
        if channel_count > usize::MAX as u64 {
            return Err(RegionalXcError::OutputLMaxTooLarge(self.output_l_max));
        }
        validate_angular_order(self.angular_order, self.output_l_max)?;
        for axis in 0..3 {
            let maximum = layout
                .vectors()
                .iter()
                .map(|vector| i64::from(vector.index[axis]).abs())
                .max()
                .unwrap_or(0);
            let required = 2_i64
                .checked_mul(maximum)
                .and_then(|value| value.checked_add(1))
                .ok_or(RegionalXcError::FourierIndexRange)?;
            if self.interstitial_divisions[axis] < required as usize {
                return Err(RegionalXcError::UndersampledFourierAxis {
                    axis,
                    divisions: self.interstitial_divisions[axis],
                    required: required as usize,
                });
            }
        }
        Ok(())
    }
}

fn validate_angular_order(order: u32, l_max: u32) -> Result<(), RegionalXcError> {
    if !AngularGrid::LEBEDEV_ORDERS.contains(&order) {
        return Err(GridError::UnsupportedLebedevOrder { order }.into());
    }
    let required = 2 * u64::from(l_max);
    if u64::from(order) < required {
        return Err(RegionalXcError::InsufficientAngularOrder { order, required });
    }
    Ok(())
}

/// Regional XC potential and the two energy-functional contractions needed by SCF.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionalXcResult {
    /// Muffin-tin harmonics and step-masked interstitial coefficients, ready
    /// for the LAPW operator boundary.
    pub potential: RegionalPotential,
    /// Unmasked interstitial Fourier coefficients in `[scalar, bx, by, bz]`
    /// order on the density layout.
    ///
    /// The kernel is sampled at every midpoint grid point, including the
    /// plane-wave continuation of the density inside the spheres, and
    /// transformed before the interstitial step multiplication that produces
    /// the masked coefficients of [`Self::potential`]. Only the values in the
    /// interstitial region are physical.
    pub raw_interstitial: [InterstitialField; 4],
    /// Exchange-correlation energy integrated over both physical regions.
    pub exchange_correlation_energy: Hartree,
    /// Integral of `n Vxc + m . Bxc` in the Pauli convention below.
    pub density_potential_integral: Hartree,
}

#[derive(Debug)]
struct PreparedScalarMuffinTinSite {
    mesh: ExponentialMesh,
    radii: Vec<f64>,
    convention: HarmonicConvention,
    input_l_max: u32,
    charge_channels: Vec<Complex64>,
}

/// Root-owned scalar XC data prepared for borrowed-array block evaluation.
///
/// Muffin-tin charge samples are dense and channel-major, with channel index
/// `l*l + l + m`. Interstitial derivatives are field-major in the order
/// `[n, dx, dy, dz, dxx, dyy, dzz, dxy, dxz, dyz]` for PBE and contain only
/// `n` for LDA. The same FFT plan used to synthesize these samples is retained
/// for final potential assembly.
#[derive(Debug)]
pub struct PreparedScalarRegionalXc {
    functional: XcFunctional,
    spec: XcFieldSpec,
    geometry: InterstitialGeometry,
    layout: FourierLayout,
    fft_grid: FftGrid,
    fft: FftPlan,
    fft_plan_seconds: f64,
    fft_transform_seconds: f64,
    step: Vec<f64>,
    interstitial_density_derivatives: Vec<f64>,
    muffin_tin_sites: Vec<PreparedScalarMuffinTinSite>,
}

impl PreparedScalarRegionalXc {
    pub const fn functional(&self) -> XcFunctional {
        self.functional
    }

    pub const fn spec(&self) -> XcFieldSpec {
        self.spec
    }

    pub fn muffin_tin_site_count(&self) -> usize {
        self.muffin_tin_sites.len()
    }

    pub fn muffin_tin_radii(&self, site: usize) -> &[f64] {
        &self.muffin_tin_sites[site].radii
    }

    pub fn muffin_tin_convention(&self, site: usize) -> HarmonicConvention {
        self.muffin_tin_sites[site].convention
    }

    pub fn muffin_tin_input_l_max(&self, site: usize) -> u32 {
        self.muffin_tin_sites[site].input_l_max
    }

    pub fn muffin_tin_charge_channels(&self, site: usize) -> &[Complex64] {
        &self.muffin_tin_sites[site].charge_channels
    }

    pub fn interstitial_point_count(&self) -> usize {
        self.fft_grid.len()
    }

    pub fn interstitial_density_derivatives(&self) -> &[f64] {
        &self.interstitial_density_derivatives
    }

    pub fn interstitial_step(&self) -> &[f64] {
        &self.step
    }

    pub fn interstitial_point_weight(&self) -> f64 {
        self.geometry.cell_volume().get() / self.fft_grid.len() as f64
    }

    pub const fn fft_plan_seconds(&self) -> f64 {
        self.fft_plan_seconds
    }

    /// Cumulative root-side FFT preparation and final-transform time.
    pub const fn fft_transform_seconds(&self) -> f64 {
        self.fft_transform_seconds
    }
}

/// Prepare one nonmagnetic regional density for scalar LDA/PBE block work.
///
/// This is a root-side operation: it validates the scalar route, synthesizes
/// the interstitial density jets and analytic step samples, and retains the
/// FFT plan for [`assemble_scalar_regional_xc`]. Worker processes consume only
/// the borrowed numeric slices exposed by [`PreparedScalarRegionalXc`].
pub fn prepare_scalar_regional_xc(
    functional: XcFunctional,
    density: &RegionalDensity,
    spec: XcFieldSpec,
) -> Result<PreparedScalarRegionalXc, RegionalXcError> {
    spec.validate(density.charge().interstitial().layout())?;
    if density
        .magnetization()
        .iter()
        .any(|component| !regional_scalar_field_is_zero(component))
    {
        return Err(RegionalXcError::ScalarRouteHasMagnetization);
    }

    let layout = density.charge().interstitial().layout().clone();
    let fft_grid = FftGrid::new(spec.interstitial_divisions)?;
    let fft_plan_start = Instant::now();
    let mut fft = FftPlan::new(fft_grid)?;
    let fft_plan_seconds = fft_plan_start.elapsed().as_secs_f64();
    let mut fft_transform_seconds = 0.0;
    let step = truncated_step_samples_timed(
        density.geometry(),
        &layout,
        fft_grid,
        spec.interstitial_divisions,
        &mut fft,
        &mut fft_transform_seconds,
    )?;
    let point_indices = (0..fft_grid.len()).collect::<Vec<_>>();
    let samples = interstitial_field_fft_samples_timed(
        density.charge().interstitial(),
        functional == XcFunctional::Pbe,
        fft_grid,
        spec.interstitial_divisions,
        &mut fft,
        &point_indices,
        &mut fft_transform_seconds,
    )?;
    let mut interstitial_density_derivatives = samples.value;
    if let Some(gradient) = samples.gradient {
        for component in gradient {
            interstitial_density_derivatives.extend(component);
        }
    }
    if let Some(hessian) = samples.hessian {
        for component in hessian {
            interstitial_density_derivatives.extend(component);
        }
    }
    let muffin_tin_sites = density
        .charge()
        .muffin_tins()
        .iter()
        .map(|field| {
            let input_l_max = field
                .field()
                .channels()
                .map(|(channel, _)| channel.l)
                .max()
                .unwrap_or(0);
            let mut charge_channels =
                vec![Complex64::default(); lm_count(input_l_max) * field.mesh().len()];
            for (channel, samples) in field.field().channels() {
                let start = channel.index() * field.mesh().len();
                charge_channels[start..start + field.mesh().len()].copy_from_slice(samples);
            }
            PreparedScalarMuffinTinSite {
                mesh: field.mesh().clone(),
                radii: field
                    .mesh()
                    .radii()
                    .iter()
                    .map(|radius| radius.get())
                    .collect(),
                convention: field.field().convention(),
                input_l_max,
                charge_channels,
            }
        })
        .collect();

    Ok(PreparedScalarRegionalXc {
        functional,
        spec,
        geometry: density.geometry().clone(),
        layout,
        fft_grid,
        fft,
        fft_plan_seconds,
        fft_transform_seconds,
        step,
        interstitial_density_derivatives,
        muffin_tin_sites,
    })
}

fn regional_scalar_field_is_zero(field: &RegionalScalarField) -> bool {
    field
        .interstitial()
        .field()
        .coefficients()
        .iter()
        .all(|&value| value == Complex64::default())
        && field.muffin_tins().iter().all(|muffin_tin| {
            muffin_tin
                .field()
                .channels()
                .all(|(_, values)| values.iter().all(|&value| value == Complex64::default()))
        })
}

/// Evaluate a contiguous block of scalar muffin-tin radial shells.
///
/// `charge_channels` is channel-major with shape `(input_lm, radial_count)`.
/// `potential_out` has C-order shape `(block_count, 4, output_lm)` and
/// `integrand_out` has shape `(block_count, 2)`. The latter columns are the
/// radial integrands for XC energy and `n Vxc`, including the `r^2` Jacobian.
pub fn evaluate_scalar_muffin_tin_xc_shell_block(
    functional: XcFunctional,
    convention: HarmonicConvention,
    radii: &[f64],
    charge_channels: &[Complex64],
    input_l_max: u32,
    output_l_max: u32,
    angular_order: u32,
    radial_start: usize,
    potential_out: &mut [Complex64],
    integrand_out: &mut [f64],
) -> Result<(), RegionalXcError> {
    let input_channel_count = lm_count(input_l_max);
    let output_channel_count = lm_count(output_l_max);
    if radii.len() < 5
        || output_l_max < input_l_max
        || charge_channels.len() != input_channel_count * radii.len()
        || potential_out.len() % (4 * output_channel_count) != 0
    {
        return Err(RegionalXcError::InvalidScalarMuffinTinBlock);
    }
    let block_count = potential_out.len() / (4 * output_channel_count);
    if integrand_out.len() != 2 * block_count
        || radial_start
            .checked_add(block_count)
            .is_none_or(|end| end > radii.len())
    {
        return Err(RegionalXcError::InvalidScalarMuffinTinBlock);
    }
    validate_angular_order(angular_order, output_l_max)?;

    potential_out.fill(Complex64::default());
    let angular = AngularGrid::lebedev(angular_order)?;
    let angular_harmonics = angular
        .points()
        .iter()
        .map(|point| match convention {
            HarmonicConvention::Complex => {
                complex_spherical_harmonics(output_l_max, point.direction)
            }
            HarmonicConvention::Real => real_spherical_harmonics(output_l_max, point.direction)
                .into_iter()
                .map(|value| Complex64::new(value, 0.0))
                .collect(),
        })
        .collect::<Vec<_>>();

    for local_radial in 0..block_count {
        let radial_index = radial_start + local_radial;
        let radius = radii[radial_index];
        let derivative_step = derivative_step_raw(radii, radial_index);
        let mut radial_energy = 0.0;
        let mut radial_density_potential = 0.0;
        for (point, harmonics) in angular.points().iter().zip(&angular_harmonics) {
            let position = point.direction.map(|component| component * radius);
            let charge = if functional == XcFunctional::LdaPw92 {
                FieldJet::value(evaluate_scalar_muffin_tin_shell(
                    convention,
                    charge_channels,
                    radii.len(),
                    radial_index,
                    harmonics,
                    input_channel_count,
                )?)
            } else {
                scalar_muffin_tin_field_jet(
                    convention,
                    radii,
                    charge_channels,
                    input_l_max,
                    radial_index,
                    position,
                    derivative_step,
                )?
            };
            let xc = evaluate_noncollinear_xc_point(
                functional,
                NoncollinearXcRoute::LocalSpinFrame,
                charge,
                [FieldJet::value(0.0); 3],
            )?;
            radial_energy += point.weight * xc.energy_density;
            radial_density_potential += point.weight * xc.density_potential;
            let scalar_offset = local_radial * 4 * output_channel_count;
            project_angular_value_flat(
                convention,
                harmonics,
                point.weight,
                xc.potential[0],
                &mut potential_out[scalar_offset..scalar_offset + output_channel_count],
            );
        }
        integrand_out[2 * local_radial] = radius * radius * radial_energy;
        integrand_out[2 * local_radial + 1] = radius * radius * radial_density_potential;
    }
    Ok(())
}

/// Evaluate a contiguous block of scalar interstitial grid points.
///
/// `density_derivatives` is field-major over `total_points`, with one field
/// for LDA and ten fields for PBE in the order documented on
/// [`PreparedScalarRegionalXc`]. Outputs have C-order shapes
/// `(block_count, 4)` and `(block_count, 2)`.
///
/// `potential_out` receives the unmasked kernel potential;
/// [`assemble_scalar_regional_xc`] applies the interstitial step to form the
/// masked LAPW coefficients and transforms the unmasked samples as well. The
/// energy integrands already carry the step weight `theta`.
pub fn evaluate_scalar_interstitial_xc_point_block(
    functional: XcFunctional,
    density_derivatives: &[f64],
    total_points: usize,
    theta: &[f64],
    point_weight: f64,
    point_start: usize,
    potential_out: &mut [f64],
    integrand_out: &mut [f64],
) -> Result<(), RegionalXcError> {
    if theta.len() != total_points
        || density_derivatives.len() != scalar_field_count(functional) * total_points
        || potential_out.len() % 4 != 0
    {
        return Err(RegionalXcError::InvalidScalarInterstitialBlock);
    }
    let block_count = potential_out.len() / 4;
    if integrand_out.len() != 2 * block_count
        || point_start
            .checked_add(block_count)
            .is_none_or(|end| end > total_points)
    {
        return Err(RegionalXcError::InvalidScalarInterstitialBlock);
    }

    potential_out.fill(0.0);
    for local_point in 0..block_count {
        let point = point_start + local_point;
        let xc = scalar_xc_point(functional, density_derivatives, total_points, point)?;
        let step = theta[point];
        potential_out[4 * local_point] = xc.potential[0];
        integrand_out[2 * local_point] = point_weight * step * xc.energy_density;
        integrand_out[2 * local_point + 1] = point_weight * step * xc.density_potential;
    }
    Ok(())
}

/// Evaluate the nonmagnetic XC kernel on a batch of charge-density samples.
///
/// `density_derivatives` is field-major over the points, in the layout of
/// [`PreparedScalarRegionalXc`]: one field `n` for LDA, ten fields
/// `[n, dx, dy, dz, dxx, dyy, dzz, dxy, dxz, dyz]` for PBE, in bohr^-3,
/// bohr^-4, and bohr^-5. Each point goes through the same scalar route as
/// the regional transforms: `n` splits into equal spin densities, negative
/// spin densities are clamped to vacuum, and the result is
/// `energy_density_out = n eps_xc(n)` in Hartree bohr^-3 and
/// `potential_out = (v_up + v_down) / 2` in Hartree. Non-finite input is an
/// error.
pub fn evaluate_scalar_xc_points(
    functional: XcFunctional,
    density_derivatives: &[f64],
    energy_density_out: &mut [f64],
    potential_out: &mut [f64],
) -> Result<(), RegionalXcError> {
    let point_count = potential_out.len();
    if energy_density_out.len() != point_count
        || density_derivatives.len() != scalar_field_count(functional) * point_count
    {
        return Err(RegionalXcError::InvalidScalarXcPoints);
    }
    // The vacuum clamp maps NaN to zero density, so reject it at this
    // caller-facing boundary instead of returning a silent vacuum value.
    if density_derivatives.iter().any(|value| !value.is_finite()) {
        return Err(XcError::NonFiniteInput { field: "rho" }.into());
    }
    for point in 0..point_count {
        let xc = scalar_xc_point(functional, density_derivatives, point_count, point)?;
        energy_density_out[point] = xc.energy_density;
        potential_out[point] = xc.potential[0];
    }
    Ok(())
}

const fn scalar_field_count(functional: XcFunctional) -> usize {
    match functional {
        XcFunctional::LdaPw92 => 1,
        XcFunctional::Pbe => 10,
    }
}

/// One point of the nonmagnetic route from field-major density derivatives.
fn scalar_xc_point(
    functional: XcFunctional,
    density_derivatives: &[f64],
    total_points: usize,
    point: usize,
) -> Result<NoncollinearXcPoint, RegionalXcError> {
    let component = |field: usize| density_derivatives[field * total_points + point];
    let charge = if functional == XcFunctional::Pbe {
        FieldJet {
            value: component(0),
            gradient: [component(1), component(2), component(3)],
            hessian: [
                component(4),
                component(5),
                component(6),
                component(7),
                component(8),
                component(9),
            ],
        }
    } else {
        FieldJet::value(component(0))
    };
    evaluate_noncollinear_xc_point(
        functional,
        NoncollinearXcRoute::LocalSpinFrame,
        charge,
        [FieldJet::value(0.0); 3],
    )
}

/// Assemble root-owned scalar block outputs into the ordinary regional XC result.
///
/// Muffin-tin arrays concatenate sites in geometry order and have shapes
/// `(sum_nr, 4, output_lm)` and `(sum_nr, 2)`. Interstitial arrays have shapes
/// `(point_count, 4)` and `(point_count, 2)`. Energy contractions are reduced
/// in those fixed global orders, independent of worker count.
pub fn assemble_scalar_regional_xc(
    prepared: &mut PreparedScalarRegionalXc,
    muffin_tin_potential: &[Complex64],
    muffin_tin_integrands: &[f64],
    interstitial_potential: &[f64],
    interstitial_integrands: &[f64],
) -> Result<RegionalXcResult, RegionalXcError> {
    let output_channel_count = lm_count(prepared.spec.output_l_max);
    let total_radial_count = prepared
        .muffin_tin_sites
        .iter()
        .map(|site| site.mesh.len())
        .sum::<usize>();
    let point_count = prepared.fft_grid.len();
    if muffin_tin_potential.len() != total_radial_count * 4 * output_channel_count
        || muffin_tin_integrands.len() != total_radial_count * 2
        || interstitial_potential.len() != point_count * 4
        || interstitial_integrands.len() != point_count * 2
    {
        return Err(RegionalXcError::InvalidScalarRegionalAssembly);
    }

    let mut muffin_tin_fields: [Vec<MuffinTinField>; 4] =
        std::array::from_fn(|_| Vec::with_capacity(prepared.muffin_tin_sites.len()));
    let mut muffin_tin_exchange_correlation_energy = 0.0;
    let mut muffin_tin_density_potential_integral = 0.0;
    let mut radial_offset = 0;
    for site in &prepared.muffin_tin_sites {
        let radial_count = site.mesh.len();
        let mut projected: [Vec<Vec<Complex64>>; 4] = std::array::from_fn(|_| {
            vec![vec![Complex64::default(); radial_count]; output_channel_count]
        });
        for radial in 0..radial_count {
            for (component, component_channels) in projected.iter_mut().enumerate() {
                for (channel, samples) in component_channels.iter_mut().enumerate() {
                    let source =
                        ((radial_offset + radial) * 4 + component) * output_channel_count + channel;
                    samples[radial] = muffin_tin_potential[source];
                }
            }
        }
        for (target, component) in muffin_tin_fields.iter_mut().zip(projected) {
            target.push(MuffinTinField::new(
                site.mesh.clone(),
                finish_sphere_projection(site.convention, prepared.spec.output_l_max, component)?,
            )?);
        }
        let radial_energy = (0..radial_count)
            .map(|radial| muffin_tin_integrands[(radial_offset + radial) * 2])
            .collect::<Vec<_>>();
        let radial_density_potential = (0..radial_count)
            .map(|radial| muffin_tin_integrands[(radial_offset + radial) * 2 + 1])
            .collect::<Vec<_>>();
        muffin_tin_exchange_correlation_energy += site.mesh.integrate(&radial_energy)?;
        muffin_tin_density_potential_integral += site.mesh.integrate(&radial_density_potential)?;
        radial_offset += radial_count;
    }

    let mut masked_coefficients = Vec::with_capacity(4);
    let mut raw_coefficients = Vec::with_capacity(4);
    for component in 0..4 {
        let raw_samples = (0..point_count)
            .map(|point| Complex64::new(interstitial_potential[point * 4 + component], 0.0))
            .collect::<Vec<_>>();
        let masked_samples = raw_samples
            .iter()
            .zip(&prepared.step)
            .map(|(sample, &theta)| Complex64::new(theta * sample.re, 0.0))
            .collect::<Vec<_>>();
        for (samples, target) in [
            (masked_samples, &mut masked_coefficients),
            (raw_samples, &mut raw_coefficients),
        ] {
            target.push(midpoint_samples_to_layout(
                &mut prepared.fft,
                prepared.fft_grid,
                prepared.spec.interstitial_divisions,
                &prepared.layout,
                &samples,
                &mut prepared.fft_transform_seconds,
            )?);
        }
    }
    let [
        scalar_interstitial,
        bx_interstitial,
        by_interstitial,
        bz_interstitial,
    ] = interstitial_fields(&prepared.layout, masked_coefficients)?;
    let raw_interstitial = interstitial_fields(&prepared.layout, raw_coefficients)?;

    let [
        scalar_muffin_tins,
        bx_muffin_tins,
        by_muffin_tins,
        bz_muffin_tins,
    ] = muffin_tin_fields;
    let scalar = RegionalScalarField::new(
        prepared.geometry.clone(),
        scalar_muffin_tins,
        scalar_interstitial,
    )?;
    let magnetic = [
        RegionalScalarField::new(prepared.geometry.clone(), bx_muffin_tins, bx_interstitial)?,
        RegionalScalarField::new(prepared.geometry.clone(), by_muffin_tins, by_interstitial)?,
        RegionalScalarField::new(prepared.geometry.clone(), bz_muffin_tins, bz_interstitial)?,
    ];
    let potential = RegionalPotential::new(scalar, magnetic)?;

    let mut interstitial_exchange_correlation_energy = 0.0;
    let mut interstitial_density_potential_integral = 0.0;
    for point in 0..point_count {
        interstitial_exchange_correlation_energy += interstitial_integrands[point * 2];
        interstitial_density_potential_integral += interstitial_integrands[point * 2 + 1];
    }
    Ok(RegionalXcResult {
        potential,
        raw_interstitial,
        exchange_correlation_energy: Hartree(
            muffin_tin_exchange_correlation_energy + interstitial_exchange_correlation_energy,
        ),
        density_potential_integral: Hartree(
            muffin_tin_density_potential_integral + interstitial_density_potential_integral,
        ),
    })
}

/// Evaluate LDA/PW92 or PBE with the selected noncollinear derivative route.
///
/// Away from magnetization nodes, [`NoncollinearXcRoute::LocalSpinFrame`]
/// follows SPEX 06.00pre38 `potential.f`: it projects charge/magnetization
/// values and their first and second derivatives onto the instantaneous
/// magnetization direction before invoking the collinear point kernel.
/// [`NoncollinearXcRoute::MagnetizationField`] instead differentiates the
/// eigenvalue fields containing `|m|`, including its transverse Hessian term.
/// With this crate's Pauli Hamiltonian `Vxc I + Bxc . sigma`, both routes use
/// `Vxc=(v_up+v_down)/2` and `Bxc=(v_up-v_down) m/(2|m|)`. Below the
/// `|m| < 1e-12` stability threshold, the direction is undefined: the local
/// polarization jet and magnetic field are set to zero rather than selecting
/// an arbitrary global axis. The shared point kernel applies its declared
/// gradient threshold in both regions; it does not reproduce the muffin-tin
/// `drhon >= drhon` typo in that SPEX snapshot.
pub fn evaluate_regional_xc(
    functional: XcFunctional,
    density: &RegionalDensity,
    spec: XcFieldSpec,
) -> Result<RegionalXcResult, RegionalXcError> {
    let layout = density.charge().interstitial().layout();
    spec.validate(layout)?;
    let angular = AngularGrid::lebedev(spec.angular_order)?;

    let interstitial = transform_interstitial(
        functional,
        density,
        spec.interstitial_divisions,
        spec.noncollinear_route,
    )?;
    let muffin_tin = transform_muffin_tins(
        functional,
        density,
        &angular,
        spec.output_l_max,
        spec.noncollinear_route,
    )?;
    let [
        scalar_muffin_tins,
        bx_muffin_tins,
        by_muffin_tins,
        bz_muffin_tins,
    ] = muffin_tin.fields;
    let [
        scalar_interstitial,
        bx_interstitial,
        by_interstitial,
        bz_interstitial,
    ] = interstitial.fields;
    let scalar = RegionalScalarField::new(
        density.geometry().clone(),
        scalar_muffin_tins,
        scalar_interstitial,
    )?;
    let magnetic = [
        RegionalScalarField::new(density.geometry().clone(), bx_muffin_tins, bx_interstitial)?,
        RegionalScalarField::new(density.geometry().clone(), by_muffin_tins, by_interstitial)?,
        RegionalScalarField::new(density.geometry().clone(), bz_muffin_tins, bz_interstitial)?,
    ];
    let potential = RegionalPotential::new(scalar, magnetic)?;
    Ok(RegionalXcResult {
        potential,
        raw_interstitial: interstitial.raw_fields,
        exchange_correlation_energy: Hartree(
            muffin_tin.exchange_correlation_energy + interstitial.exchange_correlation_energy,
        ),
        density_potential_integral: Hartree(
            muffin_tin.density_potential_integral + interstitial.density_potential_integral,
        ),
    })
}

struct RegionTransform {
    fields: [Vec<MuffinTinField>; 4],
    exchange_correlation_energy: f64,
    density_potential_integral: f64,
}

struct InterstitialTransform {
    fields: [InterstitialField; 4],
    raw_fields: [InterstitialField; 4],
    exchange_correlation_energy: f64,
    density_potential_integral: f64,
}

fn transform_interstitial(
    functional: XcFunctional,
    density: &RegionalDensity,
    divisions: [usize; 3],
    route: NoncollinearXcRoute,
) -> Result<InterstitialTransform, RegionalXcError> {
    let layout = density.charge().interstitial().layout();
    let fft_grid = FftGrid::new(divisions)?;
    let mut fft = FftPlan::new(fft_grid)?;
    let step = truncated_step_samples(density.geometry(), layout, fft_grid, divisions, &mut fft)?;
    let point_indices = (0..fft_grid.len()).collect::<Vec<_>>();
    let density_fields = [
        density.charge().interstitial(),
        density.magnetization()[0].interstitial(),
        density.magnetization()[1].interstitial(),
        density.magnetization()[2].interstitial(),
    ];
    let zero_fields = density_fields.map(|field| {
        field
            .field()
            .coefficients()
            .iter()
            .all(|&coefficient| coefficient == Complex64::default())
    });
    let density_samples: [Option<InterstitialFftSamples>; 4] = density_fields
        .into_iter()
        .zip(zero_fields)
        .map(|(field, zero)| {
            if zero {
                Ok(None)
            } else {
                interstitial_field_fft_samples(
                    field,
                    functional == XcFunctional::Pbe,
                    fft_grid,
                    divisions,
                    &mut fft,
                    &point_indices,
                )
                .map(Some)
            }
        })
        .collect::<Result<Vec<_>, RegionalXcError>>()?
        .try_into()
        .expect("four density fields produce four FFT sample sets");

    // Every grid point carries the truncated step weight, so the energy
    // contractions and the potential product below derive from one discrete
    // functional: the potential coefficients are its exact derivative.
    let point_weight = density.geometry().cell_volume().get() / fft_grid.len() as f64;
    let mut potential_samples: [Vec<Complex64>; 4] =
        std::array::from_fn(|_| vec![Complex64::default(); fft_grid.len()]);
    let mut raw_samples: [Vec<Complex64>; 4] =
        std::array::from_fn(|_| vec![Complex64::default(); fft_grid.len()]);
    let mut exchange_correlation_energy = 0.0;
    let mut density_potential_integral = 0.0;
    for (sample_index, &theta) in step.iter().enumerate() {
        let [charge, mx, my, mz] = std::array::from_fn(|component| {
            density_samples[component]
                .as_ref()
                .map_or(FieldJet::value(0.0), |samples| {
                    samples.field_jet(sample_index)
                })
        });
        let xc = evaluate_noncollinear_xc_point(functional, route, charge, [mx, my, mz])?;
        let weight = point_weight * theta;
        exchange_correlation_energy += weight * xc.energy_density;
        density_potential_integral += weight * xc.density_potential;
        for ((masked, raw), value) in potential_samples
            .iter_mut()
            .zip(raw_samples.iter_mut())
            .zip(xc.potential)
        {
            masked[sample_index] = Complex64::new(theta * value, 0.0);
            raw[sample_index] = Complex64::new(value, 0.0);
        }
    }
    drop(density_samples);

    let mut ignored_seconds = 0.0;
    let mut transform = |sets: [Vec<Complex64>; 4]| {
        let coefficients = sets
            .into_iter()
            .map(|samples| {
                midpoint_samples_to_layout(
                    &mut fft,
                    fft_grid,
                    divisions,
                    layout,
                    &samples,
                    &mut ignored_seconds,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        interstitial_fields(layout, coefficients)
    };
    let fields = transform(potential_samples)?;
    let raw_fields = transform(raw_samples)?;
    Ok(InterstitialTransform {
        fields,
        raw_fields,
        exchange_correlation_energy,
        density_potential_integral,
    })
}

/// Interstitial step function truncated to the density layout, synthesized on
/// the midpoint grid from the analytic sphere form factors.
///
/// The truncation keeps the represented region independent of the grid: a
/// finer grid only sharpens the sampling of the nonlinear kernel, and the
/// surviving `G = 0` coefficient makes the grid sum reproduce the exact
/// interstitial volume.
fn truncated_step_samples(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    grid: FftGrid,
    divisions: [usize; 3],
    fft: &mut FftPlan,
) -> Result<Vec<f64>, RegionalXcError> {
    let mut ignored_seconds = 0.0;
    truncated_step_samples_timed(geometry, layout, grid, divisions, fft, &mut ignored_seconds)
}

fn truncated_step_samples_timed(
    geometry: &InterstitialGeometry,
    layout: &FourierLayout,
    grid: FftGrid,
    divisions: [usize; 3],
    fft: &mut FftPlan,
    fft_transform_seconds: &mut f64,
) -> Result<Vec<f64>, RegionalXcError> {
    let transform_scale = grid.len() as f64;
    let mut spectrum = vec![Complex64::default(); grid.len()];
    let mut scale = 0.0;
    for vector in layout.vectors() {
        let coefficient = geometry.coefficient(vector.cartesian)?;
        scale += coefficient.norm();
        spectrum[grid.index(vector.index)] +=
            coefficient * midpoint_phase(vector.index, divisions, 1.0) * transform_scale;
    }
    let transform_start = Instant::now();
    let transformed = fft.inverse(&spectrum)?;
    *fft_transform_seconds += transform_start.elapsed().as_secs_f64();
    transformed
        .into_iter()
        .map(|value| checked_real(value, scale, "interstitial step function"))
        .collect()
}

#[derive(Debug)]
struct InterstitialFftSamples {
    value: Vec<f64>,
    gradient: Option<[Vec<f64>; 3]>,
    hessian: Option<[Vec<f64>; 6]>,
}

impl InterstitialFftSamples {
    fn field_jet(&self, index: usize) -> FieldJet {
        FieldJet {
            value: self.value[index],
            gradient: self.gradient.as_ref().map_or([0.0; 3], |gradient| {
                std::array::from_fn(|axis| gradient[axis][index])
            }),
            hessian: self.hessian.as_ref().map_or([0.0; 6], |hessian| {
                std::array::from_fn(|axis| hessian[axis][index])
            }),
        }
    }
}

fn interstitial_field_fft_samples(
    field: &InterstitialField,
    derivatives: bool,
    grid: FftGrid,
    divisions: [usize; 3],
    fft: &mut FftPlan,
    point_indices: &[usize],
) -> Result<InterstitialFftSamples, RegionalXcError> {
    let mut ignored_seconds = 0.0;
    interstitial_field_fft_samples_timed(
        field,
        derivatives,
        grid,
        divisions,
        fft,
        point_indices,
        &mut ignored_seconds,
    )
}

fn interstitial_field_fft_samples_timed(
    field: &InterstitialField,
    derivatives: bool,
    grid: FftGrid,
    divisions: [usize; 3],
    fft: &mut FftPlan,
    point_indices: &[usize],
    fft_transform_seconds: &mut f64,
) -> Result<InterstitialFftSamples, RegionalXcError> {
    let transform_scale = grid.len() as f64;
    let mut modes = Vec::with_capacity(field.field().coefficients().len());
    let mut reality_scale = 0.0;
    for (vector, &coefficient) in field.field().iter() {
        if coefficient == Complex64::default() {
            continue;
        }
        let g = vector.cartesian.map(|component| component.get());
        let products = [
            g[0] * g[0],
            g[1] * g[1],
            g[2] * g[2],
            g[0] * g[1],
            g[0] * g[2],
            g[1] * g[2],
        ];
        let position = grid.index(vector.index);
        let term = coefficient * midpoint_phase(vector.index, divisions, 1.0) * transform_scale;
        modes.push((position, term, g, products));
        reality_scale += coefficient.norm()
            * if derivatives {
                1.0 + g.iter().map(|component| component.abs()).sum::<f64>()
                    + products.iter().map(|product| product.abs()).sum::<f64>()
            } else {
                1.0
            };
    }
    // Keep one complex spectrum at a time; retain only checked real values
    // at interstitial points, never full complex derivative-grid copies.
    let mut spectrum = vec![Complex64::default(); grid.len()];
    let mut samples = Vec::with_capacity(if derivatives { 10 } else { 1 });
    for component in 0..if derivatives { 10 } else { 1 } {
        spectrum.fill(Complex64::default());
        for &(position, term, g, products) in &modes {
            spectrum[position] += match component {
                0 => term,
                1..=3 => Complex64::new(0.0, g[component - 1]) * term,
                _ => -products[component - 4] * term,
            };
        }
        let transform_start = Instant::now();
        let transformed = fft.inverse(&spectrum)?;
        *fft_transform_seconds += transform_start.elapsed().as_secs_f64();
        let quantity = match component {
            0 => "interstitial field",
            1..=3 => "interstitial gradient",
            _ => "interstitial Hessian",
        };
        samples.push(
            point_indices
                .iter()
                .map(|&index| checked_real(transformed[index], reality_scale, quantity))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let mut samples = samples.into_iter();
    let value = samples.next().expect("value transform is always present");
    let gradient = derivatives
        .then(|| std::array::from_fn(|_| samples.next().expect("three gradient transforms")));
    let hessian = derivatives
        .then(|| std::array::from_fn(|_| samples.next().expect("six Hessian transforms")));
    Ok(InterstitialFftSamples {
        value,
        gradient,
        hessian,
    })
}

fn midpoint_phase(index: [i32; 3], divisions: [usize; 3], sign: f64) -> Complex64 {
    let angle = index
        .into_iter()
        .zip(divisions)
        .map(|(frequency, count)| f64::from(frequency) / count as f64)
        .sum::<f64>()
        * std::f64::consts::PI
        * sign;
    Complex64::from_polar(1.0, angle)
}

fn transform_muffin_tins(
    functional: XcFunctional,
    density: &RegionalDensity,
    angular: &AngularGrid,
    output_l_max: u32,
    route: NoncollinearXcRoute,
) -> Result<RegionTransform, RegionalXcError> {
    let mut fields: [Vec<MuffinTinField>; 4] = std::array::from_fn(|_| Vec::new());
    let mut exchange_correlation_energy = 0.0;
    let mut density_potential_integral = 0.0;
    for site in 0..density.charge().muffin_tins().len() {
        let transformed = transform_muffin_tin(
            functional,
            route,
            [
                &density.charge().muffin_tins()[site],
                &density.magnetization()[0].muffin_tins()[site],
                &density.magnetization()[1].muffin_tins()[site],
                &density.magnetization()[2].muffin_tins()[site],
            ],
            angular,
            output_l_max,
        )?;
        for (target, component) in fields.iter_mut().zip(transformed.fields) {
            target.push(component);
        }
        exchange_correlation_energy += transformed.exchange_correlation_energy;
        density_potential_integral += transformed.density_potential_integral;
    }
    Ok(RegionTransform {
        fields,
        exchange_correlation_energy,
        density_potential_integral,
    })
}

struct MuffinTinTransform {
    fields: [MuffinTinField; 4],
    exchange_correlation_energy: f64,
    density_potential_integral: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FieldJet {
    value: f64,
    gradient: [f64; 3],
    hessian: [f64; 6],
}

impl FieldJet {
    const fn value(value: f64) -> Self {
        Self {
            value,
            gradient: [0.0; 3],
            hessian: [0.0; 6],
        }
    }
}

struct NoncollinearXcPoint {
    /// `[Vxc, Bxc_x, Bxc_y, Bxc_z]` in Hartree.
    potential: [f64; 4],
    energy_density: f64,
    density_potential: f64,
}

fn evaluate_noncollinear_xc_point(
    functional: XcFunctional,
    route: NoncollinearXcRoute,
    charge: FieldJet,
    magnetization: [FieldJet; 3],
) -> Result<NoncollinearXcPoint, RegionalXcError> {
    let magnitude = magnetization
        .iter()
        .fold(0.0_f64, |norm, component| norm.hypot(component.value));
    let magnetization_node = magnitude < LOCAL_FRAME_MAGNETIZATION_THRESHOLD;
    let direction = if magnetization_node {
        [0.0; 3]
    } else {
        magnetization.map(|component| component.value / magnitude)
    };
    let projected = if magnetization_node {
        FieldJet {
            value: 0.0,
            gradient: [0.0; 3],
            hessian: [0.0; 6],
        }
    } else if route == NoncollinearXcRoute::MagnetizationField {
        magnetization_modulus_jet(magnetization, magnitude)
    } else {
        project_magnetization_jet(magnetization, direction)
    };
    // Finite Fourier and harmonic truncations produce slightly negative local
    // spin densities in vacuum and near sphere surfaces; the kernel sees
    // vacuum there, as in every production LAPW code.
    let mut jet = split_local_spin_jet(charge, projected);
    for spin_density in &mut jet.rho {
        *spin_density = spin_density.max(0.0);
    }
    let xc = evaluate_xc_point(functional, jet)?;
    let scalar = 0.5 * (xc.potential[0].get() + xc.potential[1].get());
    let splitting = 0.5 * (xc.potential[0].get() - xc.potential[1].get());
    let magnetic = direction.map(|component| splitting * component);
    Ok(NoncollinearXcPoint {
        potential: [scalar, magnetic[0], magnetic[1], magnetic[2]],
        energy_density: xc.energy_density,
        density_potential: jet.rho[0] * xc.potential[0].get() + jet.rho[1] * xc.potential[1].get(),
    })
}

fn project_magnetization_jet(magnetization: [FieldJet; 3], direction: [f64; 3]) -> FieldJet {
    FieldJet {
        value: magnetization
            .iter()
            .zip(direction)
            .map(|(component, axis)| component.value * axis)
            .sum(),
        gradient: std::array::from_fn(|coordinate| {
            magnetization
                .iter()
                .zip(direction)
                .map(|(component, axis)| component.gradient[coordinate] * axis)
                .sum()
        }),
        hessian: std::array::from_fn(|coordinate| {
            magnetization
                .iter()
                .zip(direction)
                .map(|(component, axis)| component.hessian[coordinate] * axis)
                .sum()
        }),
    }
}

fn magnetization_modulus_jet(magnetization: [FieldJet; 3], magnitude: f64) -> FieldJet {
    let gradient = std::array::from_fn(|coordinate| {
        magnetization
            .iter()
            .map(|component| component.value * component.gradient[coordinate])
            .sum::<f64>()
            / magnitude
    });
    let axes = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let hessian = std::array::from_fn(|coordinate| {
        let (left, right) = axes[coordinate];
        let numerator = magnetization
            .iter()
            .map(|component| {
                component.gradient[left] * component.gradient[right]
                    + component.value * component.hessian[coordinate]
            })
            .sum::<f64>()
            - gradient[left] * gradient[right];
        numerator / magnitude
    });
    FieldJet {
        value: magnitude,
        gradient,
        hessian,
    }
}

fn split_local_spin_jet(charge: FieldJet, polarization: FieldJet) -> DensityJet2 {
    DensityJet2 {
        rho: [
            0.5 * (charge.value + polarization.value),
            0.5 * (charge.value - polarization.value),
        ],
        gradient: [
            std::array::from_fn(|axis| 0.5 * (charge.gradient[axis] + polarization.gradient[axis])),
            std::array::from_fn(|axis| 0.5 * (charge.gradient[axis] - polarization.gradient[axis])),
        ],
        hessian: [
            std::array::from_fn(|axis| 0.5 * (charge.hessian[axis] + polarization.hessian[axis])),
            std::array::from_fn(|axis| 0.5 * (charge.hessian[axis] - polarization.hessian[axis])),
        ],
    }
}

fn transform_muffin_tin(
    functional: XcFunctional,
    route: NoncollinearXcRoute,
    fields: [&MuffinTinField; 4],
    angular: &AngularGrid,
    output_l_max: u32,
) -> Result<MuffinTinTransform, RegionalXcError> {
    let charge = fields[0];
    let mesh = charge.mesh();
    let channel_count = lm_count(output_l_max);
    let mut projected: [Vec<Vec<Complex64>>; 4] =
        std::array::from_fn(|_| vec![vec![Complex64::new(0.0, 0.0); mesh.len()]; channel_count]);
    let mut radial_energy = vec![0.0; mesh.len()];
    let mut radial_density_potential = vec![0.0; mesh.len()];
    let convention = charge.field().convention();
    let zero_fields = fields.map(|field| {
        field
            .field()
            .channels()
            .all(|(_, values)| values.iter().all(|&value| value == Complex64::default()))
    });
    let angular_harmonics = angular
        .points()
        .iter()
        .map(|point| match convention {
            HarmonicConvention::Complex => {
                complex_spherical_harmonics(output_l_max, point.direction)
            }
            HarmonicConvention::Real => real_spherical_harmonics(output_l_max, point.direction)
                .into_iter()
                .map(|value| Complex64::new(value, 0.0))
                .collect(),
        })
        .collect::<Vec<_>>();

    for radial_index in 0..mesh.len() {
        let radius = mesh.radius(radial_index).unwrap().get();
        let derivative_step = derivative_step(mesh.radii(), radial_index);
        for (point, harmonics) in angular.points().iter().zip(&angular_harmonics) {
            let position = point.direction.map(|component| component * radius);
            let [charge, mx, my, mz] = [0, 1, 2, 3].map(|component| {
                if zero_fields[component] {
                    Ok(FieldJet::value(0.0))
                } else if functional == XcFunctional::LdaPw92 {
                    evaluate_muffin_tin_shell(fields[component], radial_index, harmonics)
                        .map(FieldJet::value)
                } else {
                    muffin_tin_field_jet(fields[component], radial_index, position, derivative_step)
                }
            });
            let xc = evaluate_noncollinear_xc_point(functional, route, charge?, [mx?, my?, mz?])?;
            radial_energy[radial_index] += point.weight * xc.energy_density;
            radial_density_potential[radial_index] += point.weight * xc.density_potential;
            for (target, value) in projected.iter_mut().zip(xc.potential) {
                if value == 0.0 {
                    continue;
                }
                project_angular_value(
                    convention,
                    harmonics,
                    point.weight,
                    value,
                    radial_index,
                    target,
                );
            }
        }
        let radius_squared = radius * radius;
        radial_energy[radial_index] *= radius_squared;
        radial_density_potential[radial_index] *= radius_squared;
    }

    let [scalar, bx, by, bz] = projected;
    Ok(MuffinTinTransform {
        fields: [
            MuffinTinField::new(
                mesh.clone(),
                finish_sphere_projection(convention, output_l_max, scalar)?,
            )?,
            MuffinTinField::new(
                mesh.clone(),
                finish_sphere_projection(convention, output_l_max, bx)?,
            )?,
            MuffinTinField::new(
                mesh.clone(),
                finish_sphere_projection(convention, output_l_max, by)?,
            )?,
            MuffinTinField::new(
                mesh.clone(),
                finish_sphere_projection(convention, output_l_max, bz)?,
            )?,
        ],
        exchange_correlation_energy: mesh.integrate(&radial_energy)?,
        density_potential_integral: mesh.integrate(&radial_density_potential)?,
    })
}

fn interstitial_pauli_jets(
    density: &RegionalDensity,
    position: [Bohr; 3],
) -> Result<(FieldJet, [FieldJet; 3]), RegionalXcError> {
    Ok((
        interstitial_field_jet(density.charge().interstitial(), position)?,
        [
            interstitial_field_jet(density.magnetization()[0].interstitial(), position)?,
            interstitial_field_jet(density.magnetization()[1].interstitial(), position)?,
            interstitial_field_jet(density.magnetization()[2].interstitial(), position)?,
        ],
    ))
}

pub(crate) fn evaluate_interstitial_noncollinear_xc_potential(
    functional: XcFunctional,
    route: NoncollinearXcRoute,
    density: &RegionalDensity,
    position: [Bohr; 3],
) -> Result<(Hartree, [Hartree; 3]), RegionalXcError> {
    let (charge, magnetization) = interstitial_pauli_jets(density, position)?;
    let point = evaluate_noncollinear_xc_point(functional, route, charge, magnetization)?;
    Ok((
        Hartree(point.potential[0]),
        point.potential[1..]
            .iter()
            .copied()
            .map(Hartree)
            .collect::<Vec<_>>()
            .try_into()
            .expect("three magnetic components remain three components"),
    ))
}

fn interstitial_field_jet(
    field: &InterstitialField,
    position: [Bohr; 3],
) -> Result<FieldJet, RegionalXcError> {
    let mut value = Complex64::new(0.0, 0.0);
    let mut gradient = [Complex64::new(0.0, 0.0); 3];
    let mut hessian = [Complex64::new(0.0, 0.0); 6];
    let mut scale = 0.0;
    for (vector, &coefficient) in field.field().iter() {
        if coefficient == Complex64::default() {
            continue;
        }
        let g = vector.cartesian.map(|component| component.get());
        let phase = Complex64::from_polar(1.0, dot_raw(g, position.map(Bohr::get)));
        let term = coefficient * phase;
        value += term;
        for axis in 0..3 {
            gradient[axis] += Complex64::new(0.0, g[axis]) * term;
        }
        let products = [
            g[0] * g[0],
            g[1] * g[1],
            g[2] * g[2],
            g[0] * g[1],
            g[0] * g[2],
            g[1] * g[2],
        ];
        for (entry, product) in hessian.iter_mut().zip(products) {
            *entry -= product * term;
        }
        scale += term.norm()
            * (1.0
                + g.iter().map(|component| component.abs()).sum::<f64>()
                + products.iter().map(|product| product.abs()).sum::<f64>());
    }
    Ok(FieldJet {
        value: checked_real(value, scale, "interstitial field")?,
        gradient: checked_real_array(gradient, scale, "interstitial gradient")?,
        hessian: checked_real_array(hessian, scale, "interstitial Hessian")?,
    })
}

fn muffin_tin_field_jet(
    field: &MuffinTinField,
    radial_index: usize,
    position: [f64; 3],
    step: f64,
) -> Result<FieldJet, RegionalXcError> {
    const OFFSETS: [i32; 4] = [-2, -1, 1, 2];
    const FIRST_WEIGHTS: [f64; 4] = [1.0, -8.0, 8.0, -1.0];
    let center = evaluate_muffin_tin_field(field, radial_index, position)?;
    let mut axial = [[0.0; 4]; 3];
    for axis in 0..3 {
        for (slot, offset) in OFFSETS.into_iter().enumerate() {
            let mut displaced = position;
            displaced[axis] += f64::from(offset) * step;
            axial[axis][slot] = evaluate_muffin_tin_field(field, radial_index, displaced)?;
        }
    }
    let mut gradient = [0.0; 3];
    let mut hessian = [0.0; 6];
    for axis in 0..3 {
        gradient[axis] = axial[axis]
            .iter()
            .zip(FIRST_WEIGHTS)
            .map(|(&value, weight)| value * weight)
            .sum::<f64>()
            / (12.0 * step);
        hessian[axis] = (-axial[axis][3] + 16.0 * axial[axis][2] - 30.0 * center
            + 16.0 * axial[axis][1]
            - axial[axis][0])
            / (12.0 * step * step);
    }
    for (entry, (first_axis, second_axis)) in [(3, (0, 1)), (4, (0, 2)), (5, (1, 2))] {
        let mut derivative = 0.0;
        for (first_slot, first_offset) in OFFSETS.into_iter().enumerate() {
            for (second_slot, second_offset) in OFFSETS.into_iter().enumerate() {
                let mut displaced = position;
                displaced[first_axis] += f64::from(first_offset) * step;
                displaced[second_axis] += f64::from(second_offset) * step;
                derivative += FIRST_WEIGHTS[first_slot]
                    * FIRST_WEIGHTS[second_slot]
                    * evaluate_muffin_tin_field(field, radial_index, displaced)?;
            }
        }
        hessian[entry] = derivative / (144.0 * step * step);
    }
    Ok(FieldJet {
        value: center,
        gradient,
        hessian,
    })
}

fn evaluate_muffin_tin_field(
    field: &MuffinTinField,
    radial_index: usize,
    position: [f64; 3],
) -> Result<f64, RegionalXcError> {
    let radius = dot_raw(position, position).sqrt();
    let l_max = field
        .field()
        .channels()
        .map(|(channel, _)| channel.l)
        .max()
        .unwrap_or(0);
    let mut value = Complex64::new(0.0, 0.0);
    match field.field().convention() {
        HarmonicConvention::Complex => {
            let harmonics = complex_spherical_harmonics(l_max, position);
            for (channel, samples) in field.field().channels() {
                value += interpolate_radial(field.mesh().radii(), samples, radial_index, radius)
                    * harmonics[channel.index()];
            }
        }
        HarmonicConvention::Real => {
            let harmonics = real_spherical_harmonics(l_max, position);
            for (channel, samples) in field.field().channels() {
                value += interpolate_radial(field.mesh().radii(), samples, radial_index, radius)
                    * harmonics[channel.index()];
            }
        }
    }
    checked_real(value, value.norm(), "muffin-tin density")
}

fn evaluate_muffin_tin_shell(
    field: &MuffinTinField,
    radial_index: usize,
    harmonics: &[Complex64],
) -> Result<f64, RegionalXcError> {
    let mut value = Complex64::new(0.0, 0.0);
    for (channel, samples) in field.field().channels() {
        value += samples[radial_index] * harmonics[channel.index()];
    }
    checked_real(value, value.norm(), "muffin-tin density")
}

fn interpolate_radial(
    radii: &[Bohr],
    samples: &[Complex64],
    center: usize,
    radius: f64,
) -> Complex64 {
    let start = center.saturating_sub(2).min(radii.len() - 5);
    let mut value = Complex64::new(0.0, 0.0);
    for local in 0..5 {
        let point = start + local;
        let mut basis = 1.0;
        for other_local in 0..5 {
            if local != other_local {
                let other = start + other_local;
                basis *= (radius - radii[other].get()) / (radii[point].get() - radii[other].get());
            }
        }
        value += basis * samples[point];
    }
    value
}

fn derivative_step(radii: &[Bohr], index: usize) -> f64 {
    let radial_spacing = if index == 0 {
        radii[1].get() - radii[0].get()
    } else if index + 1 == radii.len() {
        radii[index].get() - radii[index - 1].get()
    } else {
        (radii[index + 1].get() - radii[index - 1].get()) / 2.0
    };
    (DERIVATIVE_SPACING_FRACTION * radial_spacing.abs())
        .min(DERIVATIVE_RADIUS_FRACTION * radii[index].get())
}

fn derivative_step_raw(radii: &[f64], index: usize) -> f64 {
    let radial_spacing = if index == 0 {
        radii[1] - radii[0]
    } else if index + 1 == radii.len() {
        radii[index] - radii[index - 1]
    } else {
        (radii[index + 1] - radii[index - 1]) / 2.0
    };
    (DERIVATIVE_SPACING_FRACTION * radial_spacing.abs())
        .min(DERIVATIVE_RADIUS_FRACTION * radii[index])
}

fn evaluate_scalar_muffin_tin_shell(
    convention: HarmonicConvention,
    charge_channels: &[Complex64],
    radial_count: usize,
    radial_index: usize,
    harmonics: &[Complex64],
    channel_count: usize,
) -> Result<f64, RegionalXcError> {
    let mut value = Complex64::default();
    for channel in 0..channel_count {
        let sample = charge_channels[channel * radial_count + radial_index];
        value += match convention {
            HarmonicConvention::Complex => sample * harmonics[channel],
            HarmonicConvention::Real => sample * harmonics[channel].re,
        };
    }
    checked_real(value, value.norm(), "muffin-tin density")
}

fn scalar_muffin_tin_field_jet(
    convention: HarmonicConvention,
    radii: &[f64],
    charge_channels: &[Complex64],
    input_l_max: u32,
    radial_index: usize,
    position: [f64; 3],
    step: f64,
) -> Result<FieldJet, RegionalXcError> {
    const OFFSETS: [i32; 4] = [-2, -1, 1, 2];
    const FIRST_WEIGHTS: [f64; 4] = [1.0, -8.0, 8.0, -1.0];
    let center = evaluate_scalar_muffin_tin_field(
        convention,
        radii,
        charge_channels,
        input_l_max,
        radial_index,
        position,
    )?;
    let mut axial = [[0.0; 4]; 3];
    for axis in 0..3 {
        for (slot, offset) in OFFSETS.into_iter().enumerate() {
            let mut displaced = position;
            displaced[axis] += f64::from(offset) * step;
            axial[axis][slot] = evaluate_scalar_muffin_tin_field(
                convention,
                radii,
                charge_channels,
                input_l_max,
                radial_index,
                displaced,
            )?;
        }
    }
    let mut gradient = [0.0; 3];
    let mut hessian = [0.0; 6];
    for axis in 0..3 {
        gradient[axis] = axial[axis]
            .iter()
            .zip(FIRST_WEIGHTS)
            .map(|(&value, weight)| value * weight)
            .sum::<f64>()
            / (12.0 * step);
        hessian[axis] = (-axial[axis][3] + 16.0 * axial[axis][2] - 30.0 * center
            + 16.0 * axial[axis][1]
            - axial[axis][0])
            / (12.0 * step * step);
    }
    for (entry, (first_axis, second_axis)) in [(3, (0, 1)), (4, (0, 2)), (5, (1, 2))] {
        let mut derivative = 0.0;
        for (first_slot, first_offset) in OFFSETS.into_iter().enumerate() {
            for (second_slot, second_offset) in OFFSETS.into_iter().enumerate() {
                let mut displaced = position;
                displaced[first_axis] += f64::from(first_offset) * step;
                displaced[second_axis] += f64::from(second_offset) * step;
                derivative += FIRST_WEIGHTS[first_slot]
                    * FIRST_WEIGHTS[second_slot]
                    * evaluate_scalar_muffin_tin_field(
                        convention,
                        radii,
                        charge_channels,
                        input_l_max,
                        radial_index,
                        displaced,
                    )?;
            }
        }
        hessian[entry] = derivative / (144.0 * step * step);
    }
    Ok(FieldJet {
        value: center,
        gradient,
        hessian,
    })
}

fn evaluate_scalar_muffin_tin_field(
    convention: HarmonicConvention,
    radii: &[f64],
    charge_channels: &[Complex64],
    input_l_max: u32,
    radial_index: usize,
    position: [f64; 3],
) -> Result<f64, RegionalXcError> {
    let radius = dot_raw(position, position).sqrt();
    let harmonics = match convention {
        HarmonicConvention::Complex => complex_spherical_harmonics(input_l_max, position),
        HarmonicConvention::Real => real_spherical_harmonics(input_l_max, position)
            .into_iter()
            .map(|value| Complex64::new(value, 0.0))
            .collect(),
    };
    let radial_count = radii.len();
    let mut value = Complex64::default();
    for (channel, harmonic) in harmonics.into_iter().enumerate() {
        let start = channel * radial_count;
        let sample = interpolate_radial_raw(
            radii,
            &charge_channels[start..start + radial_count],
            radial_index,
            radius,
        );
        value += match convention {
            HarmonicConvention::Complex => sample * harmonic,
            HarmonicConvention::Real => sample * harmonic.re,
        };
    }
    checked_real(value, value.norm(), "muffin-tin density")
}

fn interpolate_radial_raw(
    radii: &[f64],
    samples: &[Complex64],
    center: usize,
    radius: f64,
) -> Complex64 {
    let start = center.saturating_sub(2).min(radii.len() - 5);
    let mut value = Complex64::default();
    for local in 0..5 {
        let point = start + local;
        let mut basis = 1.0;
        for other_local in 0..5 {
            if local != other_local {
                let other = start + other_local;
                basis *= (radius - radii[other]) / (radii[point] - radii[other]);
            }
        }
        value += basis * samples[point];
    }
    value
}

fn project_angular_value_flat(
    convention: HarmonicConvention,
    harmonics: &[Complex64],
    weight: f64,
    value: f64,
    projected: &mut [Complex64],
) {
    match convention {
        HarmonicConvention::Complex => {
            for (target, &harmonic) in projected.iter_mut().zip(harmonics) {
                *target += weight * value * harmonic.conj();
            }
        }
        HarmonicConvention::Real => {
            for (target, harmonic) in projected.iter_mut().zip(harmonics) {
                *target += weight * value * harmonic.re;
            }
        }
    }
}

fn project_angular_value(
    convention: HarmonicConvention,
    harmonics: &[Complex64],
    weight: f64,
    value: f64,
    radial_index: usize,
    projected: &mut [Vec<Complex64>],
) {
    match convention {
        HarmonicConvention::Complex => {
            for (target, &harmonic) in projected.iter_mut().zip(harmonics) {
                target[radial_index] += weight * value * harmonic.conj();
            }
        }
        HarmonicConvention::Real => {
            for (target, harmonic) in projected.iter_mut().zip(harmonics) {
                target[radial_index] += weight * value * harmonic.re;
            }
        }
    }
}

fn finish_sphere_projection(
    convention: HarmonicConvention,
    l_max: u32,
    projected: Vec<Vec<Complex64>>,
) -> Result<SphereField, RegionalXcError> {
    let mut channels = BTreeMap::new();
    for l in 0..=l_max {
        for m in -(l as i32)..=l as i32 {
            let channel = Lm::new(l, m).expect("loop bounds validate channel");
            channels.insert(channel, projected[channel.index()].clone());
        }
    }
    enforce_sphere_reality(convention, &mut channels);
    Ok(SphereField::new(
        convention,
        channels
            .into_iter()
            .map(|(channel, values)| ((channel.l, channel.m), values)),
    )?)
}

fn enforce_sphere_reality(
    convention: HarmonicConvention,
    channels: &mut BTreeMap<Lm, Vec<Complex64>>,
) {
    if convention == HarmonicConvention::Real {
        for values in channels.values_mut() {
            for value in values {
                value.im = 0.0;
            }
        }
        return;
    }
    let l_max = channels.keys().map(|channel| channel.l).max().unwrap_or(0);
    for l in 0..=l_max {
        let zero = Lm::new(l, 0).unwrap();
        if let Some(values) = channels.get_mut(&zero) {
            for value in values {
                value.im = 0.0;
            }
        }
        for m in 1..=l as i32 {
            let positive = Lm::new(l, m).unwrap();
            let negative = Lm::new(l, -m).unwrap();
            let phase = if m % 2 == 0 { 1.0 } else { -1.0 };
            let negative_values = channels[&negative].clone();
            let positive_values = channels.get_mut(&positive).unwrap();
            for (positive_value, negative_value) in positive_values.iter_mut().zip(&negative_values)
            {
                *positive_value = (*positive_value + phase * negative_value.conj()) / 2.0;
            }
            let positive_values = channels[&positive].clone();
            let negative_values = channels.get_mut(&negative).unwrap();
            for (negative_value, positive_value) in negative_values.iter_mut().zip(&positive_values)
            {
                *negative_value = phase * positive_value.conj();
            }
        }
    }
}

fn interstitial_from_ordered(
    layout: FourierLayout,
    coefficients: Vec<Complex64>,
) -> Result<InterstitialField, RegionalXcError> {
    let map = layout
        .vectors()
        .iter()
        .zip(coefficients)
        .map(|(vector, coefficient)| (vector.index, coefficient))
        .collect();
    Ok(InterstitialField::new(layout, map)?)
}

fn interstitial_fields(
    layout: &FourierLayout,
    coefficients: Vec<Vec<Complex64>>,
) -> Result<[InterstitialField; 4], RegionalXcError> {
    let fields = coefficients
        .into_iter()
        .map(|values| interstitial_from_ordered(layout.clone(), values))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(fields
        .try_into()
        .expect("four regional components produce four interstitial fields"))
}

/// Forward-transform real samples on the half-shifted midpoint grid to
/// Hermitian coefficients on `layout`.
fn midpoint_samples_to_layout(
    fft: &mut FftPlan,
    grid: FftGrid,
    divisions: [usize; 3],
    layout: &FourierLayout,
    samples: &[Complex64],
    fft_transform_seconds: &mut f64,
) -> Result<Vec<Complex64>, RegionalXcError> {
    let transform_start = Instant::now();
    let transformed = fft.forward(samples)?;
    *fft_transform_seconds += transform_start.elapsed().as_secs_f64();
    let normalization = 1.0 / grid.len() as f64;
    let mut coefficients = layout
        .vectors()
        .iter()
        .map(|vector| {
            transformed[grid.index(vector.index)]
                * midpoint_phase(vector.index, divisions, -1.0)
                * normalization
        })
        .collect::<Vec<_>>();
    enforce_fourier_reality(layout, &mut coefficients)?;
    Ok(coefficients)
}

fn enforce_fourier_reality(
    layout: &FourierLayout,
    coefficients: &mut [Complex64],
) -> Result<(), RegionalXcError> {
    for vector in layout.vectors() {
        let position = layout.index(vector.index).unwrap();
        let opposite_index = [
            vector.index[0]
                .checked_neg()
                .ok_or(RegionalXcError::FourierIndexRange)?,
            vector.index[1]
                .checked_neg()
                .ok_or(RegionalXcError::FourierIndexRange)?,
            vector.index[2]
                .checked_neg()
                .ok_or(RegionalXcError::FourierIndexRange)?,
        ];
        let opposite = layout
            .index(opposite_index)
            .ok_or(RegionalXcError::Fourier(
                FourierFieldError::MissingConjugate {
                    index: vector.index,
                },
            ))?;
        if position == opposite {
            coefficients[position].im = 0.0;
        } else if position < opposite {
            let average = (coefficients[position] + coefficients[opposite].conj()) / 2.0;
            coefficients[position] = average;
            coefficients[opposite] = average.conj();
        }
    }
    Ok(())
}

#[cfg(test)]
fn direct_cell(layout: &FourierLayout) -> Result<Cell, RegionalXcError> {
    let reciprocal = layout.reciprocal().basis();
    let b = reciprocal.map(|vector| vector.map(|component| component.get()));
    let determinant = dot_raw(b[0], cross(b[1], b[2]));
    let direct = [
        scale(cross(b[1], b[2]), TAU / determinant),
        scale(cross(b[2], b[0]), TAU / determinant),
        scale(cross(b[0], b[1]), TAU / determinant),
    ]
    .map(|vector| vector.map(Bohr));
    Ok(Cell::new(direct)?)
}

fn checked_real(
    value: Complex64,
    scale: f64,
    quantity: &'static str,
) -> Result<f64, RegionalXcError> {
    let tolerance = REAL_TOLERANCE * scale.max(value.re.abs()).max(1.0);
    if value.im.abs() > tolerance {
        Err(RegionalXcError::NonRealTransform {
            quantity,
            imaginary: value.im,
            tolerance,
        })
    } else {
        Ok(value.re)
    }
}

fn checked_real_array<const N: usize>(
    values: [Complex64; N],
    scale: f64,
    quantity: &'static str,
) -> Result<[f64; N], RegionalXcError> {
    let mut result = [0.0; N];
    for (target, value) in result.iter_mut().zip(values) {
        *target = checked_real(value, scale, quantity)?;
    }
    Ok(result)
}

fn dot_raw(left: [f64; 3], right: [f64; 3]) -> f64 {
    left.into_iter().zip(right).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

#[cfg(test)]
fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    vector.map(|component| factor * component)
}

/// Invalid transform controls, representation, or regional XC evaluation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum RegionalXcError {
    #[error("scalar XC block preparation requires identically zero magnetization")]
    ScalarRouteHasMagnetization,
    #[error("invalid scalar muffin-tin XC block shapes or radial range")]
    InvalidScalarMuffinTinBlock,
    #[error("invalid scalar interstitial XC block shapes or point range")]
    InvalidScalarInterstitialBlock,
    #[error("invalid scalar XC point batch shapes")]
    InvalidScalarXcPoints,
    #[error("invalid scalar regional XC assembly array shapes")]
    InvalidScalarRegionalAssembly,
    #[error("interstitial grid divisions must be nonzero, got {0:?}")]
    ZeroInterstitialDivision([usize; 3]),
    #[error("output l_max is too large: {0}")]
    OutputLMaxTooLarge(u32),
    #[error("reciprocal integer coordinate cannot be negated or bounded safely")]
    FourierIndexRange,
    #[error(
        "interstitial grid axis {axis} has {divisions} points, needs at least {required} to represent the input Fourier layout"
    )]
    UndersampledFourierAxis {
        axis: usize,
        divisions: usize,
        required: usize,
    },
    #[error("Lebedev order {order} is below the harmonic-product degree {required}")]
    InsufficientAngularOrder { order: u32, required: u64 },
    #[error("{quantity} has imaginary part {imaginary}, tolerance {tolerance}")]
    NonRealTransform {
        quantity: &'static str,
        imaginary: f64,
        tolerance: f64,
    },
    #[error(transparent)]
    Xc(#[from] XcError),
    #[error(transparent)]
    Regional(#[from] RegionalError),
    #[error(transparent)]
    Fourier(#[from] FourierFieldError),
    #[error(transparent)]
    Sphere(#[from] SphereFieldError),
    #[error(transparent)]
    StepFunction(#[from] StepFunctionError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Grid(#[from] GridError),
    #[error(transparent)]
    Fft(#[from] muffintin_tensor::fft::FftError),
}

/// XC field controls derived from a density: interstitial divisions covering
/// the stored reciprocal support, an angular rule for the requested output
/// `l_max`, and the caller's noncollinear route. The default is the first
/// supported positive-weight Lebedev order at least `max(29, 2*l_max)`.
/// Order 29 has 302 points. This is a starting accuracy choice, not a
/// convergence guarantee for arbitrary nonlinear densities.
pub fn xc_spec_for_density(
    density: &crate::RegionalDensity,
    output_l_max: u32,
    noncollinear_route: NoncollinearXcRoute,
) -> XcFieldSpec {
    let layout = density.charge().interstitial().layout();
    let divisions = std::array::from_fn(|axis| {
        let maximum = layout
            .vectors()
            .iter()
            .map(|vector| vector.index[axis].unsigned_abs() as usize)
            .max()
            .unwrap_or(0);
        (2 * maximum + 1).max(4)
    });
    let required = output_l_max.saturating_mul(2).max(29);
    let angular_order = AngularGrid::LEBEDEV_ORDERS
        .iter()
        .copied()
        .find(|&order| order >= required)
        // Preserve an unsupported requirement so validation reports it, rather
        // than silently using a rule below the harmonic-product floor.
        .unwrap_or(required);
    XcFieldSpec {
        interstitial_divisions: divisions,
        angular_order,
        output_l_max,
        noncollinear_route,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use muffintin_core::{
        GVector, Grid, InverseBohr, ReciprocalLattice, Sphere, UniformGrid, VolumeBohr3,
    };
    use std::f64::consts::PI;

    fn reciprocal() -> ReciprocalLattice {
        ReciprocalLattice::new([
            [InverseBohr(1.0), InverseBohr(0.0), InverseBohr(0.0)],
            [InverseBohr(0.0), InverseBohr(1.0), InverseBohr(0.0)],
            [InverseBohr(0.0), InverseBohr(0.0), InverseBohr(1.0)],
        ])
        .unwrap()
    }

    fn layout(indices: &[[i32; 3]]) -> FourierLayout {
        let reciprocal = reciprocal();
        FourierLayout::new(
            reciprocal,
            indices
                .iter()
                .map(|&index| {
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
                .collect(),
        )
        .unwrap()
    }

    fn interstitial_field(
        layout: FourierLayout,
        coefficients: impl IntoIterator<Item = ([i32; 3], Complex64)>,
    ) -> InterstitialField {
        InterstitialField::new(layout, coefficients.into_iter().collect()).unwrap()
    }

    fn interstitial_density(
        indices: &[[i32; 3]],
        up: impl IntoIterator<Item = ([i32; 3], Complex64)>,
        down: impl IntoIterator<Item = ([i32; 3], Complex64)>,
    ) -> RegionalDensity {
        let layout = layout(indices);
        let geometry = InterstitialGeometry::new(VolumeBohr3(TAU.powi(3)), Vec::new()).unwrap();
        let up: BTreeMap<_, _> = up.into_iter().collect();
        let down: BTreeMap<_, _> = down.into_iter().collect();
        let combine = |sign: f64| -> Vec<_> {
            indices
                .iter()
                .map(|&index| (index, up[&index] + sign * down[&index]))
                .collect()
        };
        let charge = RegionalScalarField::new(
            geometry.clone(),
            Vec::new(),
            interstitial_field(layout.clone(), combine(1.0)),
        )
        .unwrap();
        let mz = RegionalScalarField::new(
            geometry,
            Vec::new(),
            interstitial_field(layout, combine(-1.0)),
        )
        .unwrap();
        let zero = charge.zero_like();
        RegionalDensity::new(charge, [zero.clone(), zero, mz]).unwrap()
    }

    fn uniform_density(up: f64, down: f64) -> RegionalDensity {
        interstitial_density(
            &[[0; 3]],
            [([0; 3], Complex64::new(up, 0.0))],
            [([0; 3], Complex64::new(down, 0.0))],
        )
    }

    fn uniform_pauli_density(charge: f64, magnetization: [f64; 3]) -> RegionalDensity {
        let layout = layout(&[[0; 3]]);
        let geometry = InterstitialGeometry::new(VolumeBohr3(TAU.powi(3)), Vec::new()).unwrap();
        let scalar = |value: f64| {
            RegionalScalarField::new(
                geometry.clone(),
                Vec::new(),
                interstitial_field(layout.clone(), [([0; 3], Complex64::new(value, 0.0))]),
            )
            .unwrap()
        };
        RegionalDensity::new(scalar(charge), magnetization.map(scalar)).unwrap()
    }

    fn line_pauli_density(coefficients: [[Complex64; 3]; 4]) -> RegionalDensity {
        let indices = [[-1, 0, 0], [0; 3], [1, 0, 0]];
        let layout = layout(&indices);
        let geometry = InterstitialGeometry::new(VolumeBohr3(TAU.powi(3)), Vec::new()).unwrap();
        let fields = coefficients.map(|values| {
            RegionalScalarField::new(
                geometry.clone(),
                Vec::new(),
                interstitial_field(layout.clone(), indices.into_iter().zip(values)),
            )
            .unwrap()
        });
        let [charge, mx, my, mz] = fields;
        RegionalDensity::new(charge, [mx, my, mz]).unwrap()
    }

    fn spec(divisions_x: usize) -> XcFieldSpec {
        XcFieldSpec {
            interstitial_divisions: [divisions_x, 3, 3],
            angular_order: 29,
            output_l_max: 0,
            noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
        }
    }

    fn route_spec(divisions_x: usize, route: NoncollinearXcRoute) -> XcFieldSpec {
        XcFieldSpec {
            noncollinear_route: route,
            ..spec(divisions_x)
        }
    }

    fn spin_potential_coefficient(
        result: &RegionalXcResult,
        spin: usize,
        index: [i32; 3],
    ) -> Complex64 {
        let scalar = result
            .potential
            .scalar()
            .interstitial()
            .coefficient(index)
            .unwrap();
        let bz = result.potential.magnetic()[2]
            .interstitial()
            .coefficient(index)
            .unwrap();
        if spin == 0 { scalar + bz } else { scalar - bz }
    }

    fn pauli_potential_coefficient(result: &RegionalXcResult, index: [i32; 3]) -> [Complex64; 4] {
        [
            result.potential.scalar(),
            &result.potential.magnetic()[0],
            &result.potential.magnetic()[1],
            &result.potential.magnetic()[2],
        ]
        .map(|field| field.interstitial().coefficient(index).unwrap())
    }

    #[test]
    fn negative_spin_densities_are_clamped_to_vacuum() {
        let zero = FieldJet::value(0.0);
        let vacuum = evaluate_noncollinear_xc_point(
            XcFunctional::LdaPw92,
            NoncollinearXcRoute::LocalSpinFrame,
            FieldJet::value(-2.0e-3),
            [zero; 3],
        )
        .unwrap();
        assert_eq!(vacuum.potential, [0.0; 4]);
        assert_eq!(vacuum.energy_density, 0.0);
        assert_eq!(vacuum.density_potential, 0.0);

        // n = 0.1, m_z = 0.3 splits into spin densities (0.2, -0.1).
        let polarized = evaluate_noncollinear_xc_point(
            XcFunctional::LdaPw92,
            NoncollinearXcRoute::LocalSpinFrame,
            FieldJet::value(0.1),
            [zero, zero, FieldJet::value(0.3)],
        )
        .unwrap();
        let reference = evaluate_xc_point(
            XcFunctional::LdaPw92,
            DensityJet2 {
                rho: [0.2, 0.0],
                gradient: [[0.0; 3]; 2],
                hessian: [[0.0; 6]; 2],
            },
        )
        .unwrap();
        let up = reference.potential[0].get();
        let down = reference.potential[1].get();
        assert_eq!(
            polarized.potential,
            [0.5 * (up + down), 0.0, 0.0, 0.5 * (up - down)]
        );
        assert_eq!(polarized.energy_density, reference.energy_density);
        assert_eq!(polarized.density_potential, 0.2 * up);
    }

    #[test]
    fn sphere_geometry_integrates_with_the_truncated_analytic_step_function() {
        let indices = [
            [0; 3],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 2, 0],
            [0, -2, 0],
            [1, 0, -1],
            [-1, 0, 1],
        ];
        let layout = layout(&indices);
        let geometry = InterstitialGeometry::new(
            VolumeBohr3(TAU.powi(3)),
            vec![Sphere {
                center: [Bohr(1.3), Bohr(2.1), Bohr(0.7)],
                radius: Bohr(0.9),
            }],
        )
        .unwrap();
        let mesh = muffintin_core::ExponentialMesh::new(Bohr(0.05), 0.3, 11).unwrap();
        let zero_muffin_tin = MuffinTinField::new(
            mesh.clone(),
            SphereField::new(
                HarmonicConvention::Real,
                [((0, 0), vec![Complex64::default(); mesh.len()])],
            )
            .unwrap(),
        )
        .unwrap();
        let (up, down) = (0.3, 0.1);
        let field = |value: f64| {
            RegionalScalarField::new(
                geometry.clone(),
                vec![zero_muffin_tin.clone()],
                interstitial_field(
                    layout.clone(),
                    indices.into_iter().map(|index| {
                        let coefficient = if index == [0; 3] { value } else { 0.0 };
                        (index, Complex64::new(coefficient, 0.0))
                    }),
                ),
            )
            .unwrap()
        };
        let charge = field(up + down);
        let zero = charge.zero_like();
        let density = RegionalDensity::new(charge, [zero.clone(), zero, field(up - down)]).unwrap();
        let spec = XcFieldSpec {
            interstitial_divisions: [8; 3],
            angular_order: 29,
            output_l_max: 0,
            noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
        };
        let result = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec).unwrap();
        let point = evaluate_xc_point(
            XcFunctional::LdaPw92,
            DensityJet2 {
                rho: [up, down],
                gradient: [[0.0; 3]; 2],
                hessian: [[0.0; 6]; 2],
            },
        )
        .unwrap();

        // The surviving G = 0 step coefficient is the exact interstitial fraction.
        let interstitial_volume =
            TAU.powi(3) * geometry.coefficient([InverseBohr(0.0); 3]).unwrap().re;
        assert!(interstitial_volume < TAU.powi(3));
        let expected_energy = interstitial_volume * point.energy_density;
        let expected_density_potential =
            interstitial_volume * (up * point.potential[0].get() + down * point.potential[1].get());
        assert!(
            (result.exchange_correlation_energy.get() - expected_energy).abs()
                < 1.0e-13 * expected_energy.abs()
        );
        assert!(
            (result.density_potential_integral.get() - expected_density_potential).abs()
                < 1.0e-13 * expected_density_potential.abs()
        );

        // A uniform potential times the truncated step reproduces the analytic
        // step coefficients exactly on every layout vector.
        let scalar = 0.5 * (point.potential[0].get() + point.potential[1].get());
        let bz = 0.5 * (point.potential[0].get() - point.potential[1].get());
        for vector in layout.vectors() {
            let theta = geometry.coefficient(vector.cartesian).unwrap();
            let actual_scalar = result
                .potential
                .scalar()
                .interstitial()
                .coefficient(vector.index)
                .unwrap();
            let actual_bz = result.potential.magnetic()[2]
                .interstitial()
                .coefficient(vector.index)
                .unwrap();
            assert!((actual_scalar - scalar * theta).norm() < 1.0e-13);
            assert!((actual_bz - bz * theta).norm() < 1.0e-13);
        }

        // The unmasked transform of the same uniform continuation is the
        // pointwise kernel at G = 0 and vanishes elsewhere, and the masked
        // G = 0 coefficient divided by the interstitial fraction recovers it.
        let theta_zero = geometry.coefficient([InverseBohr(0.0); 3]).unwrap().re;
        for (component, expected) in [(0, scalar), (1, 0.0), (2, 0.0), (3, bz)] {
            for vector in layout.vectors() {
                let raw = result.raw_interstitial[component]
                    .coefficient(vector.index)
                    .unwrap();
                let exact = if vector.index == [0; 3] {
                    expected
                } else {
                    0.0
                };
                assert!(
                    (raw - exact).norm() < 1.0e-14,
                    "component {component} G={:?}: {raw}",
                    vector.index
                );
            }
        }
        let masked_mean = result
            .potential
            .scalar()
            .interstitial()
            .coefficient([0; 3])
            .unwrap()
            .re
            / theta_zero;
        assert!((masked_mean - scalar).abs() < 1.0e-14 * scalar.abs().max(1.0));
    }

    #[test]
    fn uniform_lda_and_pbe_match_constant_point_kernel_and_direct_integrals() {
        let density = uniform_density(0.2, 0.1);
        let lda = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec(4)).unwrap();
        let pbe = evaluate_regional_xc(XcFunctional::Pbe, &density, spec(4)).unwrap();
        let point = evaluate_xc_point(
            XcFunctional::LdaPw92,
            DensityJet2 {
                rho: [0.2, 0.1],
                gradient: [[0.0; 3]; 2],
                hessian: [[0.0; 6]; 2],
            },
        )
        .unwrap();
        for spin in 0..2 {
            assert!(
                (spin_potential_coefficient(&lda, spin, [0; 3]).re - point.potential[spin].get())
                    .abs()
                    < 2.0e-14
            );
            assert!(
                (spin_potential_coefficient(&pbe, spin, [0; 3]).re - point.potential[spin].get())
                    .abs()
                    < 2.0e-14
            );
        }
        let expected_energy = TAU.powi(3) * point.energy_density;
        let expected_density_potential =
            TAU.powi(3) * (0.2 * point.potential[0].get() + 0.1 * point.potential[1].get());
        assert!((lda.exchange_correlation_energy.get() - expected_energy).abs() < 2.0e-12);
        assert!(
            (lda.density_potential_integral.get() - expected_density_potential).abs() < 2.0e-12
        );
        assert!(
            (pbe.exchange_correlation_energy.get() - lda.exchange_correlation_energy.get()).abs()
                < 2.0e-12
        );
        assert!(
            (pbe.density_potential_integral.get() - lda.density_potential_integral.get()).abs()
                < 2.0e-12
        );
    }

    #[test]
    fn uniform_global_spin_rotation_covariance_and_collinear_reduction() {
        for route in [
            NoncollinearXcRoute::LocalSpinFrame,
            NoncollinearXcRoute::MagnetizationField,
        ] {
            let tilted = uniform_pauli_density(0.3, [0.03, 0.04, 0.0]);
            let collinear = uniform_pauli_density(0.3, [0.0, 0.0, 0.05]);
            let tilted =
                evaluate_regional_xc(XcFunctional::Pbe, &tilted, route_spec(4, route)).unwrap();
            let collinear =
                evaluate_regional_xc(XcFunctional::Pbe, &collinear, route_spec(4, route)).unwrap();
            let tilted_v = pauli_potential_coefficient(&tilted, [0; 3]).map(|value| value.re);
            let collinear_v = pauli_potential_coefficient(&collinear, [0; 3]).map(|value| value.re);
            assert!((tilted_v[0] - collinear_v[0]).abs() < 2.0e-14);
            assert!((tilted_v[1] - 0.6 * collinear_v[3]).abs() < 2.0e-14);
            assert!((tilted_v[2] - 0.8 * collinear_v[3]).abs() < 2.0e-14);
            assert!(tilted_v[3].abs() < 2.0e-14);
            assert!(
                (tilted.exchange_correlation_energy.get()
                    - collinear.exchange_correlation_energy.get())
                .abs()
                    < 2.0e-12
            );
        }
    }

    #[test]
    fn nonuniform_global_spin_rotation_is_covariant_for_both_routes() {
        let zero = [Complex64::new(0.0, 0.0); 3];
        let charge = [
            Complex64::new(0.02, 0.0),
            Complex64::new(0.4, 0.0),
            Complex64::new(0.02, 0.0),
        ];
        let magnetization = [
            Complex64::new(0.01, 0.0),
            Complex64::new(0.08, 0.0),
            Complex64::new(0.01, 0.0),
        ];
        for route in [
            NoncollinearXcRoute::LocalSpinFrame,
            NoncollinearXcRoute::MagnetizationField,
        ] {
            let along_x = line_pauli_density([charge, magnetization, zero, zero]);
            let along_z = line_pauli_density([charge, zero, zero, magnetization]);
            let along_x =
                evaluate_regional_xc(XcFunctional::Pbe, &along_x, route_spec(24, route)).unwrap();
            let along_z =
                evaluate_regional_xc(XcFunctional::Pbe, &along_z, route_spec(24, route)).unwrap();
            for index in [[-1, 0, 0], [0; 3], [1, 0, 0]] {
                let x = pauli_potential_coefficient(&along_x, index);
                let z = pauli_potential_coefficient(&along_z, index);
                assert!((x[0] - z[0]).norm() < 2.0e-13);
                assert!((x[1] - z[3]).norm() < 2.0e-13);
                assert!(x[2].norm() < 2.0e-13 && x[3].norm() < 2.0e-13);
                assert!(z[1].norm() < 2.0e-13 && z[2].norm() < 2.0e-13);
            }
        }
    }

    #[test]
    fn textured_pbe_distinguishes_the_two_derivative_routes() {
        let charge = FieldJet {
            value: 0.3,
            gradient: [0.0; 3],
            hessian: [0.0; 6],
        };
        let amplitude = 0.08;
        // At x=0 for m=a(cos x, sin x, 0): the projected Hessian is -a,
        // while the complete Hessian of |m| is exactly zero.
        let magnetization = [
            FieldJet {
                value: amplitude,
                gradient: [0.0; 3],
                hessian: [-amplitude, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            FieldJet {
                value: 0.0,
                gradient: [amplitude, 0.0, 0.0],
                hessian: [0.0; 6],
            },
            FieldJet {
                value: 0.0,
                gradient: [0.0; 3],
                hessian: [0.0; 6],
            },
        ];
        let local = evaluate_noncollinear_xc_point(
            XcFunctional::Pbe,
            NoncollinearXcRoute::LocalSpinFrame,
            charge,
            magnetization,
        )
        .unwrap();
        let field = evaluate_noncollinear_xc_point(
            XcFunctional::Pbe,
            NoncollinearXcRoute::MagnetizationField,
            charge,
            magnetization,
        )
        .unwrap();
        let expected_local = evaluate_xc_point(
            XcFunctional::Pbe,
            split_local_spin_jet(
                charge,
                FieldJet {
                    value: amplitude,
                    gradient: [0.0; 3],
                    hessian: [-amplitude, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
            ),
        )
        .unwrap();
        let expected_field = evaluate_xc_point(
            XcFunctional::Pbe,
            split_local_spin_jet(
                charge,
                FieldJet {
                    value: amplitude,
                    gradient: [0.0; 3],
                    hessian: [0.0; 6],
                },
            ),
        )
        .unwrap();
        assert!(
            (local.potential[0]
                - 0.5 * (expected_local.potential[0].get() + expected_local.potential[1].get()))
            .abs()
                < 2.0e-14
        );
        assert!(
            (field.potential[0]
                - 0.5 * (expected_field.potential[0].get() + expected_field.potential[1].get()))
            .abs()
                < 2.0e-14
        );
        assert!((local.potential[0] - field.potential[0]).abs() > 1.0e-8);

        let zero = [Complex64::new(0.0, 0.0); 3];
        let charge_coefficients = [
            Complex64::new(0.0, 0.0),
            Complex64::new(0.3, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let mx = [
            Complex64::new(amplitude / 2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(amplitude / 2.0, 0.0),
        ];
        let my = [
            Complex64::new(0.0, amplitude / 2.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, -amplitude / 2.0),
        ];
        let texture = line_pauli_density([charge_coefficients, mx, my, zero]);
        let local = evaluate_regional_xc(
            XcFunctional::Pbe,
            &texture,
            route_spec(32, NoncollinearXcRoute::LocalSpinFrame),
        )
        .unwrap();
        let field = evaluate_regional_xc(
            XcFunctional::Pbe,
            &texture,
            route_spec(32, NoncollinearXcRoute::MagnetizationField),
        )
        .unwrap();
        assert!(
            (pauli_potential_coefficient(&local, [0; 3])[0]
                - pauli_potential_coefficient(&field, [0; 3])[0])
                .norm()
                > 1.0e-8
        );

        let local_lda = evaluate_regional_xc(
            XcFunctional::LdaPw92,
            &texture,
            route_spec(32, NoncollinearXcRoute::LocalSpinFrame),
        )
        .unwrap();
        let field_lda = evaluate_regional_xc(
            XcFunctional::LdaPw92,
            &texture,
            route_spec(32, NoncollinearXcRoute::MagnetizationField),
        )
        .unwrap();
        for index in [[-1, 0, 0], [0; 3], [1, 0, 0]] {
            let left = pauli_potential_coefficient(&local_lda, index);
            let right = pauli_potential_coefficient(&field_lda, index);
            for (left, right) in left.into_iter().zip(right) {
                assert!((left - right).norm() < 2.0e-13);
            }
        }
    }

    #[test]
    fn magnetization_node_with_derivatives_is_spin_rotation_covariant() {
        let charge = FieldJet {
            value: 0.2,
            gradient: [0.01, 0.0, 0.0],
            hessian: [0.002, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let mx = FieldJet {
            value: 0.0,
            gradient: [0.03, -0.02, 0.01],
            hessian: [0.006, -0.004, 0.002, 0.003, -0.001, 0.005],
        };
        let my = FieldJet {
            value: 0.0,
            gradient: [-0.01, 0.04, 0.02],
            hessian: [-0.003, 0.007, -0.002, 0.001, 0.004, -0.005],
        };
        let mz = FieldJet {
            value: 0.0,
            gradient: [0.02, 0.01, -0.03],
            hessian: [0.005, 0.001, -0.006, -0.002, 0.003, 0.004],
        };
        // A 90-degree spin rotation around z: (mx,my,mz) -> (-my,mx,mz).
        let rotated_mx = FieldJet {
            value: -my.value,
            gradient: my.gradient.map(|value| -value),
            hessian: my.hessian.map(|value| -value),
        };
        let rotated_magnetization = [rotated_mx, mx, mz];
        for route in [
            NoncollinearXcRoute::LocalSpinFrame,
            NoncollinearXcRoute::MagnetizationField,
        ] {
            let point =
                evaluate_noncollinear_xc_point(XcFunctional::Pbe, route, charge, [mx, my, mz])
                    .unwrap();
            let rotated_point = evaluate_noncollinear_xc_point(
                XcFunctional::Pbe,
                route,
                charge,
                rotated_magnetization,
            )
            .unwrap();
            assert!(point.potential.into_iter().all(f64::is_finite));
            assert_eq!(point.energy_density, rotated_point.energy_density);
            assert_eq!(point.potential[0], rotated_point.potential[0]);
            assert_eq!(point.potential[1..], [0.0; 3]);
            assert_eq!(rotated_point.potential[1..], [0.0; 3]);
        }
    }

    #[test]
    fn one_cosine_has_analytic_jet_and_nonlinear_transform_converges() {
        let indices = [[-1, 0, 0], [0; 3], [1, 0, 0]];
        let density = interstitial_density(
            &indices,
            [
                ([-1, 0, 0], Complex64::new(0.05, 0.0)),
                ([0; 3], Complex64::new(0.5, 0.0)),
                ([1, 0, 0], Complex64::new(0.05, 0.0)),
            ],
            [
                ([-1, 0, 0], Complex64::new(0.02, 0.0)),
                ([0; 3], Complex64::new(0.3, 0.0)),
                ([1, 0, 0], Complex64::new(0.02, 0.0)),
            ],
        );
        let x = 0.73;
        let (charge, magnetization) =
            interstitial_pauli_jets(&density, [Bohr(x), Bohr(0.2), Bohr(-0.4)]).unwrap();
        let jet = split_local_spin_jet(
            charge,
            project_magnetization_jet(magnetization, [0.0, 0.0, 1.0]),
        );
        assert!((jet.rho[0] - (0.5 + 0.1 * x.cos())).abs() < 2.0e-15);
        assert!((jet.gradient[0][0] + 0.1 * x.sin()).abs() < 2.0e-15);
        assert!((jet.hessian[0][0] + 0.1 * x.cos()).abs() < 2.0e-15);
        assert_eq!(jet.gradient[0][1], 0.0);
        assert_eq!(jet.hessian[0][3], 0.0);

        let coarse = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec(4)).unwrap();
        let fine = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec(8)).unwrap();
        let reference = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec(64)).unwrap();
        let coefficient =
            |result: &RegionalXcResult| spin_potential_coefficient(result, 0, [1, 0, 0]).re;
        let coarse_error = (coefficient(&coarse) - coefficient(&reference)).abs();
        let fine_error = (coefficient(&fine) - coefficient(&reference)).abs();
        assert!(fine_error < coarse_error);

        let pbe = evaluate_regional_xc(XcFunctional::Pbe, &density, spec(16)).unwrap();
        let lda = evaluate_regional_xc(XcFunctional::LdaPw92, &density, spec(16)).unwrap();
        assert!(
            (pbe.exchange_correlation_energy.get() - lda.exchange_correlation_energy.get()).abs()
                > 1.0e-8
        );
        let plus = spin_potential_coefficient(&pbe, 0, [1, 0, 0]);
        let minus = spin_potential_coefficient(&pbe, 0, [-1, 0, 0]);
        assert_eq!(minus, plus.conj());
    }

    #[test]
    fn skew_three_dimensional_pbe_fft_matches_direct_interstitial_transform() {
        let direct = [
            [Bohr(5.0), Bohr(0.0), Bohr(0.0)],
            [Bohr(1.0), Bohr(4.5), Bohr(0.0)],
            [Bohr(0.4), Bohr(0.7), Bohr(4.0)],
        ];
        let reciprocal = ReciprocalLattice::from_direct(direct).unwrap();
        let indices = [
            [0, 0, 0],
            [-1, -1, 0],
            [1, 1, 0],
            [0, -1, -1],
            [0, 1, 1],
            [-1, 0, 1],
            [1, 0, -1],
        ];
        let layout = FourierLayout::new(
            reciprocal,
            indices
                .into_iter()
                .map(|index| {
                    let cartesian = reciprocal.cartesian(index);
                    GVector {
                        index,
                        norm: InverseBohr(
                            cartesian
                                .iter()
                                .map(|component| component.get().powi(2))
                                .sum::<f64>()
                                .sqrt(),
                        ),
                        cartesian,
                    }
                })
                .collect(),
        )
        .unwrap();
        let cell = direct_cell(&layout).unwrap();
        let divisions = [5, 5, 5];
        let excluded_midpoint = cell.cartesian([0.3, 0.5, 0.7]);
        let geometry = InterstitialGeometry::new(
            cell.volume(),
            vec![Sphere {
                center: excluded_midpoint,
                radius: Bohr(0.2),
            }],
        )
        .unwrap();
        let mesh = muffintin_core::ExponentialMesh::new(Bohr(0.05), 0.2, 7).unwrap();
        let zero_muffin_tin = MuffinTinField::new(
            mesh.clone(),
            SphereField::new(
                HarmonicConvention::Real,
                [((0, 0), vec![Complex64::default(); mesh.len()])],
            )
            .unwrap(),
        )
        .unwrap();
        let coefficients = |constant: f64, positive: [Complex64; 3]| {
            [
                Complex64::new(constant, 0.0),
                positive[0].conj(),
                positive[0],
                positive[1].conj(),
                positive[1],
                positive[2].conj(),
                positive[2],
            ]
        };
        let field = |values| {
            RegionalScalarField::new(
                geometry.clone(),
                vec![zero_muffin_tin.clone()],
                interstitial_field(layout.clone(), indices.into_iter().zip(values)),
            )
            .unwrap()
        };
        let density = RegionalDensity::new(
            field(coefficients(
                0.8,
                [
                    Complex64::new(0.025, 0.010),
                    Complex64::new(-0.018, 0.007),
                    Complex64::new(0.012, -0.009),
                ],
            )),
            [
                field(coefficients(
                    0.04,
                    [
                        Complex64::new(0.004, -0.002),
                        Complex64::new(0.003, 0.001),
                        Complex64::new(-0.002, 0.003),
                    ],
                )),
                field(coefficients(
                    -0.03,
                    [
                        Complex64::new(-0.003, 0.001),
                        Complex64::new(0.002, -0.003),
                        Complex64::new(0.004, 0.002),
                    ],
                )),
                field(coefficients(
                    0.05,
                    [
                        Complex64::new(0.002, 0.003),
                        Complex64::new(-0.004, -0.001),
                        Complex64::new(0.003, -0.002),
                    ],
                )),
            ],
        )
        .unwrap();

        let uniform = UniformGrid::new(cell, divisions).unwrap();
        let mut direct_coefficients: [Vec<Complex64>; 4] =
            std::array::from_fn(|_| vec![Complex64::default(); layout.len()]);
        let mut direct_energy = 0.0;
        let mut direct_density_potential = 0.0;
        for point in uniform.points() {
            // Truncated step function by direct summation over the layout.
            let theta = layout
                .vectors()
                .iter()
                .map(|vector| {
                    let phase = dot_raw(
                        vector.cartesian.map(InverseBohr::get),
                        point.position.map(Bohr::get),
                    );
                    geometry.coefficient(vector.cartesian).unwrap()
                        * Complex64::from_polar(1.0, phase)
                })
                .sum::<Complex64>();
            assert!(theta.im.abs() < 1.0e-12);
            let weight = point.weight.get() * theta.re;
            let (charge, magnetization) =
                interstitial_pauli_jets(&density, point.position).unwrap();
            let xc = evaluate_noncollinear_xc_point(
                XcFunctional::Pbe,
                NoncollinearXcRoute::LocalSpinFrame,
                charge,
                magnetization,
            )
            .unwrap();
            direct_energy += weight * xc.energy_density;
            direct_density_potential += weight * xc.density_potential;
            let normalized_weight = weight / geometry.cell_volume().get();
            for (position, vector) in layout.vectors().iter().enumerate() {
                let phase = -dot_raw(
                    vector.cartesian.map(InverseBohr::get),
                    point.position.map(Bohr::get),
                );
                let transform = Complex64::from_polar(normalized_weight, phase);
                for (target, value) in direct_coefficients.iter_mut().zip(xc.potential) {
                    target[position] += value * transform;
                }
            }
        }
        for coefficients in &mut direct_coefficients {
            enforce_fourier_reality(&layout, coefficients).unwrap();
        }

        let transformed = transform_interstitial(
            XcFunctional::Pbe,
            &density,
            divisions,
            NoncollinearXcRoute::LocalSpinFrame,
        )
        .unwrap();
        for (actual, expected) in transformed.fields.iter().zip(direct_coefficients) {
            for (vector, expected) in layout.vectors().iter().zip(expected) {
                assert!((actual.coefficient(vector.index).unwrap() - expected).norm() < 2.0e-13);
            }
        }
        assert!((transformed.exchange_correlation_energy - direct_energy).abs() < 2.0e-12);
        assert!(
            (transformed.density_potential_integral - direct_density_potential).abs() < 2.0e-12
        );
    }

    #[test]
    fn radial_monopole_cartesian_derivatives_match_quadratic_density() {
        let mesh = muffintin_core::ExponentialMesh::new(Bohr(0.08), 0.15, 13).unwrap();
        let base = 0.4;
        let quadratic = 0.3;
        let monopole: Vec<_> = mesh
            .radii()
            .iter()
            .map(|radius| {
                Complex64::new(
                    (4.0 * PI).sqrt() * (base + quadratic * radius.get().powi(2)),
                    0.0,
                )
            })
            .collect();
        let field = MuffinTinField::new(
            mesh.clone(),
            SphereField::new(HarmonicConvention::Real, [((0, 0), monopole)]).unwrap(),
        )
        .unwrap();
        let radial_index = 6;
        let radius = mesh.radius(radial_index).unwrap().get();
        let inverse_norm = 1.0 / 14.0_f64.sqrt();
        let position = [inverse_norm, 2.0 * inverse_norm, 3.0 * inverse_norm]
            .map(|direction| direction * radius);
        let step = derivative_step(mesh.radii(), radial_index);
        let jet = muffin_tin_field_jet(&field, radial_index, position, step).unwrap();
        assert!((jet.value - (base + quadratic * radius.powi(2))).abs() < 2.0e-13);
        for ((&gradient, &coordinate), &hessian) in
            jet.gradient.iter().zip(&position).zip(&jet.hessian[..3])
        {
            assert!((gradient - 2.0 * quadratic * coordinate).abs() < 2.0e-10);
            assert!((hessian - 2.0 * quadratic).abs() < 2.0e-8);
        }
        for &mixed in &jet.hessian[3..] {
            assert!(mixed.abs() < 2.0e-8);
        }
    }

    #[test]
    fn spin_swap_swaps_potentials_and_preserves_both_integrals() {
        let first =
            evaluate_regional_xc(XcFunctional::Pbe, &uniform_density(0.23, 0.11), spec(4)).unwrap();
        let swapped =
            evaluate_regional_xc(XcFunctional::Pbe, &uniform_density(0.11, 0.23), spec(4)).unwrap();
        assert!(
            (first.exchange_correlation_energy.get() - swapped.exchange_correlation_energy.get())
                .abs()
                < 1.0e-13
        );
        assert!(
            (first.density_potential_integral.get() - swapped.density_potential_integral.get())
                .abs()
                < 1.0e-13
        );
        assert_eq!(
            spin_potential_coefficient(&first, 0, [0; 3]),
            spin_potential_coefficient(&swapped, 1, [0; 3])
        );
        assert_eq!(
            spin_potential_coefficient(&first, 1, [0; 3]),
            spin_potential_coefficient(&swapped, 0, [0; 3])
        );
    }

    #[test]
    fn radial_monopole_closes_to_a_real_muffin_tin_potential() {
        let mesh = muffintin_core::ExponentialMesh::new(Bohr(0.02), 0.2, 13).unwrap();
        let make_field = |density: f64| {
            MuffinTinField::new(
                mesh.clone(),
                SphereField::new(
                    HarmonicConvention::Real,
                    [(
                        (0, 0),
                        vec![Complex64::new((4.0 * PI).sqrt() * density, 0.0); mesh.len()],
                    )],
                )
                .unwrap(),
            )
            .unwrap()
        };
        let fourier_layout = layout(&[[0; 3]]);
        let zero = interstitial_field(fourier_layout.clone(), [([0; 3], Complex64::new(0.0, 0.0))]);
        let geometry = InterstitialGeometry::new(
            VolumeBohr3(TAU.powi(3)),
            vec![Sphere {
                center: [Bohr(0.0); 3],
                radius: Bohr(0.5),
            }],
        )
        .unwrap();
        let charge =
            RegionalScalarField::new(geometry.clone(), vec![make_field(0.3)], zero.clone())
                .unwrap();
        let mz = RegionalScalarField::new(geometry, vec![make_field(0.1)], zero).unwrap();
        let zero = charge.zero_like();
        let density = RegionalDensity::new(charge, [zero.clone(), zero, mz]).unwrap();
        let result = evaluate_regional_xc(
            XcFunctional::LdaPw92,
            &density,
            XcFieldSpec {
                interstitial_divisions: [8, 8, 8],
                angular_order: 29,
                output_l_max: 0,
                noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
            },
        )
        .unwrap();
        for field in [
            &result.potential.scalar().muffin_tins()[0],
            &result.potential.magnetic()[2].muffin_tins()[0],
        ] {
            assert_eq!(field.field().channel_count(), 1);
            assert!(
                field
                    .field()
                    .channel(0, 0)
                    .unwrap()
                    .iter()
                    .all(|value| value.re.is_finite() && value.im == 0.0)
            );
        }
        assert!(result.exchange_correlation_energy.get().is_finite());
        assert!(result.density_potential_integral.get().is_finite());
    }

    #[test]
    fn lebedev_cubic_xc_preserves_symmetry_and_matches_reference() {
        // Fixed, positive cubic density. The l=4 radial polynomial keeps the
        // existing Cartesian finite-difference treatment out of this regression.
        // Order 59 is a fixed reference, not an adaptive convergence sweep.
        let mesh = ExponentialMesh::new(Bohr(0.5), (1.42_f64 / 0.5).ln() / 8.0, 9).unwrap();
        let cubic_ratio = (5.0_f64 / 14.0).sqrt();
        let channels = [(0, 0), (4, 0), (4, -4), (4, 4)].map(|(l, m)| {
            let samples = mesh
                .radii()
                .iter()
                .map(|r| {
                    let value = if l == 0 {
                        (4.0 * PI).sqrt() * (0.3 + 0.02 * r.get().powi(2))
                    } else {
                        0.01 * r.get().powi(4) * if m == 0 { 1.0 } else { cubic_ratio }
                    };
                    Complex64::new(value, 0.0)
                })
                .collect::<Vec<_>>();
            ((l, m), samples)
        });
        let geometry = InterstitialGeometry::new(
            VolumeBohr3(TAU.powi(3)),
            vec![Sphere {
                center: [Bohr(0.0); 3],
                radius: Bohr(1.42),
            }],
        )
        .unwrap();
        let charge = RegionalScalarField::new(
            geometry,
            vec![
                MuffinTinField::new(
                    mesh.clone(),
                    SphereField::new(HarmonicConvention::Complex, channels).unwrap(),
                )
                .unwrap(),
            ],
            interstitial_field(layout(&[[0; 3]]), [([0; 3], Complex64::new(0.3, 0.0))]),
        )
        .unwrap();
        let density =
            RegionalDensity::new(charge.clone(), std::array::from_fn(|_| charge.zero_like()))
                .unwrap();
        let spec = xc_spec_for_density(&density, 4, NoncollinearXcRoute::LocalSpinFrame);
        assert_eq!(spec.angular_order, 29);

        for functional in [XcFunctional::LdaPw92, XcFunctional::Pbe] {
            let full = evaluate_regional_xc(functional, &density, spec).unwrap();
            let reference = evaluate_regional_xc(
                functional,
                &density,
                XcFieldSpec {
                    angular_order: 59,
                    ..spec
                },
            )
            .unwrap();
            let mut prepared = prepare_scalar_regional_xc(functional, &density, spec).unwrap();
            let mut mt_potential = vec![Complex64::default(); mesh.len() * 4 * lm_count(4)];
            let mut mt_integrands = vec![0.0; mesh.len() * 2];
            evaluate_scalar_muffin_tin_xc_shell_block(
                functional,
                prepared.muffin_tin_convention(0),
                prepared.muffin_tin_radii(0),
                prepared.muffin_tin_charge_channels(0),
                prepared.muffin_tin_input_l_max(0),
                spec.output_l_max,
                spec.angular_order,
                0,
                &mut mt_potential,
                &mut mt_integrands,
            )
            .unwrap();
            let point_count = prepared.interstitial_point_count();
            let mut ir_potential = vec![0.0; point_count * 4];
            let mut ir_integrands = vec![0.0; point_count * 2];
            evaluate_scalar_interstitial_xc_point_block(
                functional,
                prepared.interstitial_density_derivatives(),
                point_count,
                prepared.interstitial_step(),
                prepared.interstitial_point_weight(),
                0,
                &mut ir_potential,
                &mut ir_integrands,
            )
            .unwrap();
            let blocked = assemble_scalar_regional_xc(
                &mut prepared,
                &mt_potential,
                &mt_integrands,
                &ir_potential,
                &ir_integrands,
            )
            .unwrap();
            let full_mt = full.potential.scalar().muffin_tins()[0].field();
            let reference_mt = reference.potential.scalar().muffin_tins()[0].field();
            let blocked_mt = blocked.potential.scalar().muffin_tins()[0].field();
            let mut symmetry_error = 0.0_f64;
            let mut reference_error = 0.0_f64;
            let mut block_error = 0.0_f64;
            for (lm, values) in full_mt.channels() {
                let reference_values = reference_mt.channel(lm.l, lm.m).unwrap();
                let blocked_values = blocked_mt.channel(lm.l, lm.m).unwrap();
                for (i, &value) in values.iter().enumerate() {
                    assert!(value.re.is_finite() && value.im.is_finite());
                    assert!((value - reference_values[i]).norm() <= 1e-8);
                    assert!((value - blocked_values[i]).norm() <= 1e-10);
                    reference_error = reference_error.max((value - reference_values[i]).norm());
                    block_error = block_error.max((value - blocked_values[i]).norm());
                    let residual = match (lm.l, lm.m) {
                        (0, 0) | (4, 0) => value.im.abs(),
                        (4, -4) | (4, 4) => {
                            (value - cubic_ratio * full_mt.channel(4, 0).unwrap()[i]).norm()
                        }
                        _ => value.norm(),
                    };
                    assert!(residual <= 5e-10, "{functional:?} {lm:?}: {residual:e}");
                    symmetry_error = symmetry_error.max(residual);
                }
            }
            for (actual, expected, block) in [
                (
                    full.exchange_correlation_energy,
                    reference.exchange_correlation_energy,
                    blocked.exchange_correlation_energy,
                ),
                (
                    full.density_potential_integral,
                    reference.density_potential_integral,
                    blocked.density_potential_integral,
                ),
            ] {
                assert!(actual.get().is_finite());
                assert!((actual.get() - expected.get()).abs() <= 1e-8);
                assert!((actual.get() - block.get()).abs() <= 1e-10);
                reference_error = reference_error.max((actual.get() - expected.get()).abs());
                block_error = block_error.max((actual.get() - block.get()).abs());
            }
            eprintln!(
                "DIGIT {functional:?}: symmetry={symmetry_error:e} reference={reference_error:e} full_block={block_error:e} Ha"
            );
        }
    }

    #[test]
    fn transform_spec_rejects_aliasing_and_empty_quadratures() {
        let density = uniform_density(0.2, 0.1);
        assert!(matches!(
            evaluate_regional_xc(
                XcFunctional::LdaPw92,
                &density,
                XcFieldSpec {
                    angular_order: 7,
                    output_l_max: 4,
                    ..spec(4)
                }
            ),
            Err(RegionalXcError::InsufficientAngularOrder {
                order: 7,
                required: 8
            })
        ));
        assert!(matches!(
            evaluate_regional_xc(
                XcFunctional::LdaPw92,
                &density,
                XcFieldSpec {
                    interstitial_divisions: [0, 1, 1],
                    angular_order: 3,
                    output_l_max: 0,
                    noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
                }
            ),
            Err(RegionalXcError::ZeroInterstitialDivision(_))
        ));
        assert!(matches!(
            evaluate_regional_xc(
                XcFunctional::LdaPw92,
                &density,
                XcFieldSpec {
                    interstitial_divisions: [1; 3],
                    angular_order: 0,
                    output_l_max: 0,
                    noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
                }
            ),
            Err(RegionalXcError::Grid(GridError::UnsupportedLebedevOrder {
                order: 0
            }))
        ));

        let cosine = interstitial_density(
            &[[-1, 0, 0], [0; 3], [1, 0, 0]],
            [
                ([-1, 0, 0], Complex64::new(0.05, 0.0)),
                ([0; 3], Complex64::new(0.2, 0.0)),
                ([1, 0, 0], Complex64::new(0.05, 0.0)),
            ],
            [
                ([-1, 0, 0], Complex64::new(0.0, 0.0)),
                ([0; 3], Complex64::new(0.1, 0.0)),
                ([1, 0, 0], Complex64::new(0.0, 0.0)),
            ],
        );
        assert!(matches!(
            evaluate_regional_xc(XcFunctional::LdaPw92, &cosine, spec(2)),
            Err(RegionalXcError::UndersampledFourierAxis {
                axis: 0,
                divisions: 2,
                required: 3,
            })
        ));
    }

    #[test]
    fn scalar_xc_points_match_the_regional_point_kernel() {
        // Values cover vacuum, the clamped negative continuation, and the
        // valence-to-core range; PBE adds nonzero gradients and Hessians.
        let values: [f64; 8] = [0.0, -1.0e-3, 1.0e-8, 3.0e-3, 0.07, 0.4, 2.5, 150.0];
        let point_count = values.len();
        for functional in [XcFunctional::LdaPw92, XcFunctional::Pbe] {
            let field_count = scalar_field_count(functional);
            let mut derivatives = vec![0.0; field_count * point_count];
            for (point, &value) in values.iter().enumerate() {
                derivatives[point] = value;
                for field in 1..field_count {
                    derivatives[field * point_count + point] =
                        0.01 * value.abs().sqrt() * ((field * 7 + point * 3) as f64).sin();
                }
            }
            let mut energy = vec![f64::NAN; point_count];
            let mut potential = vec![f64::NAN; point_count];
            evaluate_scalar_xc_points(functional, &derivatives, &mut energy, &mut potential)
                .unwrap();
            let mut block_potential = vec![0.0; 4 * point_count];
            let mut block_integrands = vec![0.0; 2 * point_count];
            evaluate_scalar_interstitial_xc_point_block(
                functional,
                &derivatives,
                point_count,
                &vec![1.0; point_count],
                1.0,
                0,
                &mut block_potential,
                &mut block_integrands,
            )
            .unwrap();
            for point in 0..point_count {
                assert_eq!(energy[point], block_integrands[2 * point]);
                assert_eq!(potential[point], block_potential[4 * point]);
            }
            assert_eq!((energy[1], potential[1]), (0.0, 0.0));
            if functional == XcFunctional::LdaPw92 {
                for (point, &value) in values.iter().enumerate() {
                    let half = value.max(0.0) / 2.0;
                    let direct = evaluate_xc_point(
                        functional,
                        DensityJet2 {
                            rho: [half, half],
                            gradient: [[0.0; 3]; 2],
                            hessian: [[0.0; 6]; 2],
                        },
                    )
                    .unwrap();
                    assert_eq!(energy[point], direct.energy_density);
                    assert_eq!(potential[point], direct.potential[0].get());
                }
            }
        }
        assert!(matches!(
            evaluate_scalar_xc_points(
                XcFunctional::LdaPw92,
                &[0.1, f64::NAN],
                &mut [0.0; 2],
                &mut [0.0; 2]
            ),
            Err(RegionalXcError::Xc(XcError::NonFiniteInput { .. }))
        ));
        let mut short = vec![0.0; 2];
        assert!(matches!(
            evaluate_scalar_xc_points(XcFunctional::Pbe, &[0.1; 2], &mut [0.0; 2], &mut short),
            Err(RegionalXcError::InvalidScalarXcPoints)
        ));
    }
}
