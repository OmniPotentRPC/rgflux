//! Length of a hyperplane sample at the default step.
//!
//! The coupled harmonic of the hyperplane module docs, masses `(1, 4)`,
//! `kT = 0.2`, plane `x = 0.4`. Its constraint force follows the free
//! coordinate. A separable well has a constant force, which needs no length.

use ndarray::{Array1, ArrayView1, array};
use rgflux::FluxError;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{DynamicsEngine, HyperplaneConstraint, ThermostatConfig};
use rgflux::hyperplane::{HyperplaneConfig, sample_hyperplane};
use rgsaddle::{PointSurface, SaddleError};

struct Coupled;

impl PointSurface for Coupled {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let gradient = array![2.0 * x[0] + 0.6 * x[1], 0.6 * x[0] + x[1]];
        Ok((0.5 * x.dot(&gradient), gradient))
    }
}

/// The error of every refused seed.
fn refused(config: &HyperplaneConfig, seeds: u64) -> Vec<(u64, FluxError)> {
    let mut engine = NativeEngine::new(
        Coupled,
        NativeConfig::default()
            .with_masses(array![1.0, 4.0])
            .with_thermostat(ThermostatConfig::default().with_temperature(0.2)),
    )
    .expect("engine");
    engine
        .set_positions(array![0.4, 0.0].view())
        .expect("position");
    let plane = HyperplaneConstraint::from_direction(array![1.0, 0.0].view(), 0.4).expect("plane");
    (0..seeds)
        .filter_map(|seed| {
            sample_hyperplane(&mut engine, &plane, &config.clone().with_seed(seed))
                .err()
                .map(|error| (seed, error))
        })
        .collect()
}

#[test]
fn the_default_length_resolves_the_correlation() {
    let refused = refused(&HyperplaneConfig::default(), 4);
    assert!(refused.is_empty(), "{refused:?}");
}

/// Refusals at 4_000, 20_000 and 40_000 production steps, 30 seeds.
#[test]
#[ignore = "cargo test --locked --test hyperplane_defaults -- --ignored --nocapture coupled_length"]
fn coupled_length() {
    let counts = [4_000_usize, 20_000, 40_000].map(|steps| {
        let refused = refused(&HyperplaneConfig::default().with_sample_steps(steps), 30);
        println!("{steps} steps: {} of 30 seeds refused", refused.len());
        if let Some((seed, error)) = refused.last() {
            println!("  seed {seed}: {error}");
        }
        refused.len()
    });
    assert_eq!(counts, [30, 1, 0]);
}
