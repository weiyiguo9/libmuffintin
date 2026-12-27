mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use muffintin::{
    ChannelEnergyGenerator, ChannelIdentity, ChannelProvenance, ChannelRecipeArtifact,
    ChannelRecipeRecord, ChannelScope, ChannelTreatment, ExchangeCorrelation, InputError,
    InputValidationError, NoncollinearXcRoute, SingleDftScfConfigError, Task, input_to_toml,
    parse_input_toml, prepare_input, prepare_input_with_recipes, single_dft_scf_config,
};
use muffintin_core::Hartree;
use muffintin_dft::{NoncollinearXcRoute as DftNoncollinearXcRoute, XcFunctional};
use muffintin_io::CheckpointFile;

use common::{FixtureDirectory, supported_checkpoint, supported_input};

#[test]
fn fra_first_variation_runs_shifted_scf_and_frozen_bands() {
    use muffintin::{
        CheckpointPhysics, CheckpointPhysicsError, Relativity, SpinorApproximation, prepare_dft_scf,
    };
    use muffintin_dft::{BandPathPoint, BandPathRequest, ScfRelativity, electron_count};
    use muffintin_io::{RadialEquationTag, checkpoint_to_toml};

    let mut input = supported_input();
    let Task::DftScf {
        k_mesh, relativity, ..
    } = input.task.get_mut("scf").unwrap()
    else {
        unreachable!()
    };
    k_mesh.shift = [0.25, 0.0, 0.0];
    *relativity = Relativity::SpinorFirstVariation {
        approximation: SpinorApproximation::Fra,
    };
    let mut checkpoint = supported_checkpoint();
    checkpoint.geometry.sites[0].spins[0].radial_equation =
        RadialEquationTag::FullyRelativisticDirac;
    let folder = FixtureDirectory::new();
    let path = folder.root().join("input.toml");
    let toml = input_to_toml(&input).unwrap();
    assert!(toml.contains("approximation = \"fra\""));
    std::fs::write(&path, toml).unwrap();
    std::fs::write(
        folder.root().join("data/checkpoint.toml"),
        checkpoint_to_toml(&checkpoint).unwrap(),
    )
    .unwrap();

    let plan = prepare_dft_scf(path).unwrap();
    let result = plan.session().unwrap().run().unwrap();
    assert_eq!(result.state.relativity, ScfRelativity::FraFirstVariation);
    assert_eq!(result.state.iterations(), 2);
    assert!((electron_count(&result.state.density).unwrap() - 1.0).abs() < 1.0e-9);
    let bands = result
        .band_path(&BandPathRequest {
            bands: 2,
            points: vec![
                BandPathPoint {
                    label: "G".into(),
                    k: [0.0; 3],
                },
                BandPathPoint {
                    label: "X".into(),
                    k: [0.5, 0.0, 0.0],
                },
            ],
        })
        .unwrap();
    assert_eq!(bands.points.len(), 2);
    let physics = CheckpointPhysics::new(plan.checkpoint()).unwrap();
    assert!(matches!(
        physics.spinor_product_input(plan.config(), [0.0; 3]),
        Err(CheckpointPhysicsError::SpinorProductRejectsFra)
    ));
}

#[test]
fn single_dft_scf_config_rejects_zero_scf_tasks() {
    let mut prepared = prepare_input(
        &supported_input(),
        CheckpointFile::V1(supported_checkpoint()),
    )
    .unwrap();
    prepared.tasks.clear();

    assert!(matches!(
        single_dft_scf_config(&prepared),
        Err(SingleDftScfConfigError::TaskCount { count: 0 })
    ));
}

#[test]
fn single_dft_scf_config_maps_one_scf_task() {
    let prepared = prepare_input(
        &supported_input(),
        CheckpointFile::V1(supported_checkpoint()),
    )
    .unwrap();

    let config = single_dft_scf_config(&prepared).unwrap();
    assert_eq!(config.electron_count, 1.0);
    assert_eq!(config.k_mesh.divisions, [1, 1, 1]);
}

#[test]
fn single_dft_scf_config_maps_explicit_xc_interstitial_grid() {
    let mut input = supported_input();
    let Task::DftScf { xc, .. } = input.task.get_mut("scf").unwrap() else {
        panic!("scf task changed kind");
    };
    *xc = ExchangeCorrelation::Pbe {
        noncollinear_route: NoncollinearXcRoute::MagnetizationField,
        interstitial_grid: Some([7, 9, 11]),
        angular_order: Some(29),
    };
    let encoded = input_to_toml(&input).unwrap();
    assert!(encoded.contains("interstitial-grid ="));
    assert!(encoded.contains("angular-order = 29"));
    let decoded = parse_input_toml(&encoded).unwrap();
    let prepared = prepare_input(&decoded, CheckpointFile::V1(supported_checkpoint())).unwrap();

    let config = single_dft_scf_config(&prepared).unwrap();
    assert_eq!(
        config.exchange_correlation,
        muffintin_dft::ScfExchangeCorrelation {
            functional: XcFunctional::Pbe,
            noncollinear_route: DftNoncollinearXcRoute::MagnetizationField,
            interstitial_grid: Some([7, 9, 11]),
            angular_order: Some(29),
        }
    );
}

#[test]
fn input_rejects_unsupported_explicit_xc_angular_order() {
    let mut input = supported_input();
    let Task::DftScf { xc, .. } = input.task.get_mut("scf").unwrap() else {
        panic!("scf task changed kind");
    };
    *xc = ExchangeCorrelation::LdaPw92 {
        noncollinear_route: NoncollinearXcRoute::LocalSpinFrame,
        interstitial_grid: None,
        angular_order: Some(13),
    };

    assert!(matches!(
        input.validate(),
        Err(InputError::Validation(
            InputValidationError::UnsupportedAngularOrder { order: 13, .. }
        ))
    ));
}

#[test]
fn single_dft_scf_config_rejects_multiple_scf_tasks() {
    let mut prepared = prepare_input(
        &supported_input(),
        CheckpointFile::V1(supported_checkpoint()),
    )
    .unwrap();
    let mut second = prepared.tasks[0].clone();
    second.id = "second-scf".to_owned();
    prepared.tasks.push(second);

    assert!(matches!(
        single_dft_scf_config(&prepared),
        Err(SingleDftScfConfigError::TaskCount { count: 2 })
    ));
}

#[test]
fn single_dft_scf_config_propagates_mapper_error() {
    let mut input = supported_input();
    let Task::DftScf { basis, .. } = input.task.get_mut("scf").unwrap() else {
        panic!("scf task changed kind");
    };
    let recipe_path = PathBuf::from("recipes/h.toml");
    basis.recipe = Some(recipe_path.clone());
    let identity = ChannelIdentity::ScalarL { n: 2, l: 1 };
    let recipes = BTreeMap::from([(
        recipe_path,
        ChannelRecipeArtifact {
            channels: vec![ChannelRecipeRecord {
                scope: ChannelScope::Site {
                    name: "H-1".to_owned(),
                },
                identity,
                treatment: ChannelTreatment::Hdlo,
                derivative_order: 3,
                generator: ChannelEnergyGenerator::Explicit,
                seed: Some(Hartree(-0.1)),
                provenance: ChannelProvenance::BuiltIn,
            }],
        },
    )]);
    let prepared =
        prepare_input_with_recipes(&input, CheckpointFile::V1(supported_checkpoint()), &recipes)
            .unwrap();

    assert!(matches!(
        single_dft_scf_config(&prepared),
        Err(SingleDftScfConfigError::Input(
            InputError::DerivativeOrderNotImplemented {
                task_id,
                site,
                identity: found_identity,
                derivative_order: 3,
            }
        )) if task_id == "scf" && site == "H-1" && found_identity == identity
    ));
}
