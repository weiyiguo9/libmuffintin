//! Typed spinor basis specification and compilation.

use crate::augmentation::assemble_spinor_augmentation;
use crate::envelope::dirac_plane_wave_scales;
use crate::{
    ApwBoundaryBasis, ApwSiteGeometry, BasisError, PlaneWaveEnvelope, Provenance, SpinorBasisLayout,
    SpinorCompiledBasis, SpinorSiteLayout, match_apw_boundary,
};
use muffintin_core::{Bohr, VolumeBohr3, spherical_bessel_j};
use muffintin_sphere::{RelativisticRole, ValenceDiracSolution};
use std::collections::BTreeSet;

/// Interstitial spinor envelope and muffin-tin boundary matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpinorRelativity {
    /// Two-component plane waves with large-component value and slope matching.
    Sra,
    /// Positive-energy Dirac plane waves with large and small component matching.
    Fra { speed_of_light: f64 },
}

/// One muffin-tin site in a first-variation spinor basis.
///
/// `radial_solutions` contains one four-component linearization solution for
/// every APW `kappa`. Its base and analytic energy derivative supply the
/// `(u, udot)` boundary pair. Local-orbital counts remain explicitly typed by
/// signed `kappa`; no scalar `lm` layout is reinterpreted.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorBasisSite {
    pub position: [Bohr; 3],
    pub radius: Bohr,
    pub radial_solutions: Vec<ValenceDiracSolution>,
    pub local_orbitals: SpinorSiteLayout,
}

/// Owned input for compiling a spinor basis with four-component site functions.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorBasisSpec {
    pub relativity: SpinorRelativity,
    pub envelope: PlaneWaveEnvelope,
    pub sites: Vec<SpinorBasisSite>,
    pub cell_volume: VolumeBohr3,
    pub provenance: Provenance,
}

/// Compile canonical `(kappa, twice_mu)` augmentation channels and typed LOs.
pub fn compile_spinor(spec: &SpinorBasisSpec) -> Result<SpinorCompiledBasis, BasisError> {
    if let SpinorRelativity::Fra { speed_of_light } = spec.relativity
        && (!speed_of_light.is_finite() || speed_of_light <= 0.0)
    {
        return Err(BasisError::InvalidSpeedOfLight(speed_of_light));
    }

    let plane_waves = spec.envelope.waves().to_vec();
    let mut site_layouts = Vec::with_capacity(spec.sites.len());
    let mut site_augmentations = Vec::with_capacity(spec.sites.len());
    let mut site_geometry = Vec::with_capacity(spec.sites.len());

    for (site_index, site) in spec.sites.iter().enumerate() {
        if !site.radius.get().is_finite() || site.radius.get() <= 0.0 {
            return Err(BasisError::InvalidRadius(site.radius.get()));
        }
        if site.radial_solutions.is_empty() {
            return Err(BasisError::EmptySpinorRadialSet { site: site_index });
        }
        let mut solutions = site.radial_solutions.iter().collect::<Vec<_>>();
        solutions.sort_unstable_by_key(|solution| solution.kappa.get());
        let mut kappas = BTreeSet::new();
        for solution in &solutions {
            if !kappas.insert(solution.kappa) {
                return Err(BasisError::DuplicateSpinorSolution {
                    site: site_index,
                    kappa: solution.kappa.get(),
                });
            }
            if solution.role != RelativisticRole::Valence {
                return Err(BasisError::NonValenceSpinorSolution {
                    site: site_index,
                    kappa: solution.kappa.get(),
                });
            }
            if let SpinorRelativity::Fra { speed_of_light } = spec.relativity
                && solution.speed_of_light != speed_of_light
            {
                return Err(BasisError::SpinorSpeedOfLight {
                    site: site_index,
                    kappa: solution.kappa.get(),
                    expected: speed_of_light,
                    actual: solution.speed_of_light,
                });
            }
            for (boundary, actual) in [
                ("u", solution.boundary.radius),
                ("udot", solution.energy_derivative.boundary.radius),
            ] {
                if actual != site.radius {
                    return Err(BasisError::SpinorBoundaryRadius {
                        site: site_index,
                        kappa: solution.kappa.get(),
                        boundary,
                        expected: site.radius.get(),
                        actual: actual.get(),
                    });
                }
            }
        }
        for &(kappa, count) in site.local_orbitals.counts_by_kappa() {
            if count != 0 && !kappas.contains(&kappa) {
                return Err(BasisError::SpinorLocalOrbitalWithoutRadialSolution {
                    site: site_index,
                    kappa: kappa.get(),
                });
            }
        }

        let channel_count = solutions
            .iter()
            .map(|solution| solution.kappa.degeneracy() as usize)
            .sum();
        let mut augmentations = Vec::with_capacity(plane_waves.len());
        for plane_wave in &plane_waves {
            let q = plane_wave.q_norm.get();
            let radius = site.radius.get();
            let fra_scales = if let SpinorRelativity::Fra { speed_of_light } = spec.relativity {
                if !q.is_finite() || q < 0.0 {
                    return Err(BasisError::InvalidWaveVector(q));
                }
                let q_over_c = q / speed_of_light;
                let (denominator, normalization) = dirac_plane_wave_scales(q_over_c);
                let large = radius * normalization;
                Some([large, large * (q_over_c / denominator)])
            } else {
                None
            };
            let radial_matches = solutions.iter().map(|solution| {
                let kappa = solution.kappa;
                let coefficients = if let Some([large, small]) = fra_scales {
                    let x = q * radius;
                    // (d/dr + kappa/r)(r j_l(qr)) = sign(kappa) q r j_small_l(qr).
                    let target = [
                        large * spherical_bessel_j(kappa.large_l(), x),
                        small
                            * f64::from(kappa.get().signum())
                            * spherical_bessel_j(kappa.small_l(), x),
                    ];
                    match_dirac_boundary(site_index, solution, target)?
                } else {
                    match_apw_boundary(
                        kappa.large_l(),
                        plane_wave.q_norm,
                        site.radius,
                        ApwBoundaryBasis {
                            u: solution.sra_boundary(),
                            udot: solution.energy_derivative.boundary.sra_large_component(),
                        },
                    )?
                    .coefficients
                };
                Ok((kappa, coefficients))
            });
            augmentations.push(assemble_spinor_augmentation(
                plane_wave,
                site.position,
                spec.cell_volume,
                channel_count,
                radial_matches,
            )?);
        }
        site_layouts.push(site.local_orbitals.clone());
        site_augmentations.push(augmentations);
        site_geometry.push(ApwSiteGeometry {
            position: site.position,
            radius: site.radius,
        });
    }

    Ok(SpinorCompiledBasis {
        relativity: spec.relativity,
        layout: SpinorBasisLayout::new(plane_waves.len(), site_layouts),
        plane_waves,
        site_augmentations,
        site_geometry,
        provenance: spec.provenance.clone(),
    })
}

/// Match the two physical reduced traces, not derivatives and not scaled c Q.
fn match_dirac_boundary(
    site: usize,
    solution: &ValenceDiracSolution,
    [p, q]: [f64; 2],
) -> Result<[f64; 2], BasisError> {
    let u = solution.boundary;
    let udot = solution.energy_derivative.boundary;
    let determinant = u.p * udot.q - udot.p * u.q;
    let matrix_scale = (u.p.abs() + udot.p.abs()) * (u.q.abs() + udot.q.abs());
    if !determinant.is_finite()
        || determinant.abs() <= 64.0 * f64::EPSILON * matrix_scale.max(f64::MIN_POSITIVE)
    {
        return Err(BasisError::SingularDiracBoundaryMatrix {
            site,
            kappa: solution.kappa.get(),
            determinant,
        });
    }
    Ok([
        (udot.q * p - udot.p * q) / determinant,
        (u.p * q - u.q * p) / determinant,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DiracPlaneWave, PlaneWave};
    use muffintin_core::Kappa;
    use muffintin_core::{DiracAngularContract, Hartree, InverseBohr, ReciprocalLattice, TwiceMu};
    use muffintin_sphere::{
        DiracBoundaryTrace, DiracEnergyDerivative, DiracSecondEnergyDerivative,
    };
    use num_complex::Complex64;
    use std::f64::consts::PI;

    fn solution(kappa: Kappa, radius: Bohr) -> ValenceDiracSolution {
        let boundary = DiracBoundaryTrace {
            radius,
            p: radius.get(),
            q: 0.1,
            p_derivative: 0.0,
            q_derivative: 0.0,
        };
        let derivative_boundary = DiracBoundaryTrace {
            radius,
            p: 0.2 * radius.get(),
            q: 0.02,
            p_derivative: 1.0,
            q_derivative: 0.0,
        };
        ValenceDiracSolution {
            role: RelativisticRole::Valence,
            kappa,
            angular: DiracAngularContract::from(kappa),
            energy: Hartree(-0.3),
            speed_of_light: 137.0,
            p: vec![0.0; 7],
            q: vec![0.0; 7],
            boundary,
            energy_derivative: DiracEnergyDerivative {
                p: vec![0.0; 7],
                q: vec![0.0; 7],
                boundary: derivative_boundary,
                norm_squared: 0.0,
            },
            second_energy_derivative: DiracSecondEnergyDerivative {
                p: vec![0.0; 7],
                q: vec![0.0; 7],
                boundary: derivative_boundary,
                norm_squared: 0.0,
            },
            norm_total: 1.0,
        }
    }

    fn envelope() -> PlaneWaveEnvelope {
        let reciprocal = ReciprocalLattice::new([
            [InverseBohr(1.0), InverseBohr(0.0), InverseBohr(0.0)],
            [InverseBohr(0.0), InverseBohr(1.0), InverseBohr(0.0)],
            [InverseBohr(0.0), InverseBohr(0.0), InverseBohr(1.0)],
        ])
        .unwrap();
        PlaneWaveEnvelope::new(
            reciprocal
                .enumerate(InverseBohr(0.0))
                .unwrap()
                .into_iter()
                .map(|g| PlaneWave::new([InverseBohr(0.0); 3], g))
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn compiler_canonicalizes_channels_and_keeps_positive_kappa_lo() {
        let radius = Bohr(2.0);
        let minus_one = Kappa::new(-1).unwrap();
        let plus_one = Kappa::new(1).unwrap();
        let spec = SpinorBasisSpec {
            relativity: SpinorRelativity::Sra,
            envelope: envelope(),
            sites: vec![SpinorBasisSite {
                position: [Bohr(0.0); 3],
                radius,
                radial_solutions: vec![solution(plus_one, radius), solution(minus_one, radius)],
                local_orbitals: SpinorSiteLayout::new(vec![(plus_one, 1)]).unwrap(),
            }],
            cell_volume: VolumeBohr3(100.0),
            provenance: Provenance::default(),
        };
        let compiled = compile_spinor(&spec).unwrap();
        let channels = &compiled.site_augmentations[0][0].channels;
        assert_eq!(channels.len(), 4);
        assert_eq!(channels[0].kappa(), minus_one);
        assert_eq!(channels[0].twice_mu(), TwiceMu::new(-1).unwrap());
        assert_eq!(channels[2].kappa(), plus_one);
        assert_eq!(
            compiled.layout.site_layout(0).unwrap().counts_by_kappa(),
            &[(plus_one, 1)]
        );
        assert_eq!(
            compiled
                .layout
                .site_spinor_index(0, plus_one, TwiceMu::new(-1).unwrap(), 0),
            Some(2)
        );
    }

    #[test]
    fn fra_matches_both_reduced_components_of_the_free_spinors() {
        let c = 4.0;
        let radius = Bohr(1.5);
        let zero_wave = envelope().waves()[0];
        let moving_wave = PlaneWave::new([1.44, 1.92, 1.8].map(InverseBohr), zero_wave.g);
        let radial_solutions = [-1, 1]
            .into_iter()
            .map(|kappa| {
                let mut radial = solution(Kappa::new(kappa).unwrap(), radius);
                radial.speed_of_light = c;
                radial.energy_derivative.boundary.q = -0.2;
                radial
            })
            .collect();
        let spec = SpinorBasisSpec {
            relativity: SpinorRelativity::Fra { speed_of_light: c },
            envelope: PlaneWaveEnvelope::new(vec![zero_wave, moving_wave]),
            sites: vec![SpinorBasisSite {
                position: [0.2, -0.3, 0.4].map(Bohr),
                radius,
                radial_solutions,
                local_orbitals: SpinorSiteLayout::new(vec![]).unwrap(),
            }],
            cell_volume: VolumeBohr3(64.0),
            provenance: Provenance::default(),
        };
        let compiled = compile_spinor(&spec).unwrap();
        let zero = Complex64::default();
        let one = Complex64::from(1.0);
        let i = Complex64::new(0.0, 1.0);
        // Columns of sigma dot qhat for qhat = (0.48, 0.64, 0.6).
        let sigma = [
            [0.6.into(), Complex64::new(0.48, 0.64)],
            [Complex64::new(0.48, -0.64), (-0.6).into()],
        ];
        let chi = [[one, zero], [zero, one]];
        // Omega_-1 = Y00 chi_mu and Omega_+1 = -sigma dot qhat Omega_-1.
        // Y00 is in the projection prefactor. The magnetic order is down, up.
        let harmonics = [
            [chi[1], chi[0]],
            [sigma[1].map(|z| -z), sigma[0].map(|z| -z)],
        ];
        let dot = |harmonic: [Complex64; 2], spinor: &[Complex64]| {
            harmonic[0].conj() * spinor[0] + harmonic[1].conj() * spinor[1]
        };
        // For |q|/c = 3/4, the free spinor weights are 3/sqrt(10) and 1/sqrt(10).
        let weight = 10.0_f64.sqrt().recip();
        let cases = [
            (0.0, 1.0, 0.0, 0.0_f64, 0.0),
            (4.0, 3.0 * weight, weight, 4.5, 0.432),
        ];
        let bound = 1.0e-11;
        for (g, (energy, upper, lower, x, phase)) in cases.into_iter().enumerate() {
            let wave = DiracPlaneWave::new(&compiled.plane_waves[g], c);
            assert!((wave.kinetic_energy - energy).abs() <= bound);
            let [j0, j1] = if x == 0.0 {
                [1.0, 0.0]
            } else {
                [x.sin() / x, x.sin() / (x * x) - x.cos() / x]
            };
            let rayleigh = [j0.into(), i * j1];
            let prefactor = Complex64::from_polar(
                radius.get() * (4.0 * PI / spec.cell_volume.get()).sqrt(),
                phase,
            );
            for spin in 0..2 {
                let expected = [
                    upper * chi[spin][0],
                    upper * chi[spin][1],
                    lower * sigma[spin][0],
                    lower * sigma[spin][1],
                ];
                for (actual, expected) in wave.spinors[spin].into_iter().zip(expected) {
                    assert!((actual - expected).norm() <= bound);
                }
                for (k, radial) in spec.sites[0].radial_solutions.iter().enumerate() {
                    let u = radial.boundary;
                    let udot = radial.energy_derivative.boundary;
                    for m in 0..2 {
                        let [a, b] = *compiled.site_augmentations[0][g].coefficient(spin, 2 * k + m);
                        let p = prefactor * rayleigh[k] * dot(harmonics[k][m], &expected[..2]);
                        let q = -i
                            * prefactor
                            * rayleigh[1 - k]
                            * dot(harmonics[1 - k][m], &expected[2..]);
                        for (component, actual, expected) in
                            [("P", a * u.p + b * udot.p, p), ("Q", a * u.q + b * udot.q, q)]
                        {
                            assert!(
                                (actual - expected).norm() <= bound,
                                "{component} mismatch for g={g}, spin={spin}, kappa={}, m={m}: {actual} vs {expected}",
                                radial.kappa.get()
                            );
                        }
                    }
                }
            }
        }
    }
}
