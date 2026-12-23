//! PAFI on systems whose centre of mass is free, and on some where it is not.
//!
//! Two atoms see only their separation. Along x it is in a double well,
//! across it on springs. On a plane of constant x separation the multiplier
//! is the slope of the double well at every step, so the mean forces and the
//! barrier have closed forms and no statistical error. They must not depend
//! on how the path moves the centre of mass, which the potential does not see.

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, ArrayView1};
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{ForceSurface, ThermostatConfig};
use rgflux::error::FluxError;
use rgflux::pafi::{
    AdaptivePafiConfig, FreeEnergyProfile, PafiConfig, pafi_profile, pafi_profile_adaptive,
};
use rgflux::stats::StatsConfig;
use rgsaddle::{PointSurface, SaddleError};

const MASSES: [f64; 2] = [2.0, 1.0];
const TOTAL: f64 = 3.0;
const REDUCED: f64 = 2.0 / 3.0;
const BARRIER: f64 = 0.25;
const IMAGES: usize = 7;

/// `B ((x - 3)² - 1)²`: minima at 2 and 4, the top at 3.
fn well(x: f64) -> (f64, f64) {
    let u = x - 3.0;
    let v = u * u - 1.0;
    (BARRIER * v * v, 4.0 * BARRIER * u * v)
}

/// The double well acts on the separation of the atoms.
struct Pair;

impl PointSurface for Pair {
    fn eval(&self, r: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, slope) = well(r[3] - r[0]);
        let (y, z) = (r[4] - r[1], r[5] - r[2]);
        let gradient = vec![-slope, -4.0 * y, -4.0 * z, slope, 4.0 * y, 4.0 * z];
        Ok((energy + 2.0 * (y * y + z * z), Array1::from_vec(gradient)))
    }
}

/// A field that acts on the x coordinate of the centre of mass. The y and z
/// coordinates of the centre are free. Springs hold the separation at
/// (1, 0, 0).
struct PairInField<F>(F);

impl<F: Fn(f64) -> (f64, f64) + Sync> PointSurface for PairInField<F> {
    fn eval(&self, r: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let centre = (MASSES[0] * r[0] + MASSES[1] * r[3]) / TOTAL;
        let (mut energy, slope) = (self.0)(centre);
        let mut gradient = Array1::zeros(6);
        for axis in 0..3 {
            let rest = if axis == 0 { 1.0 } else { 0.0 };
            let stretch = r[3 + axis] - r[axis] - rest;
            energy += 2.0 * stretch * stretch;
            gradient[axis] = -4.0 * stretch;
            gradient[3 + axis] = 4.0 * stretch;
        }
        gradient[0] += slope * MASSES[0] / TOTAL;
        gradient[3] += slope * MASSES[1] / TOTAL;
        Ok((energy, gradient))
    }
}

fn engine<S: ForceSurface>(surface: S) -> NativeEngine<S> {
    let masses = MASSES.iter().flat_map(|mass| [*mass; 3]).collect();
    NativeEngine::new(
        surface,
        NativeConfig::default().with_masses(masses).with_thermostat(
            ThermostatConfig::default()
                .with_gamma(1.0)
                .with_temperature(0.05),
        ),
    )
    .expect("engine")
}

/// The multiplier is constant up to rounding, so its series has no
/// correlation time to resolve.
fn config(invariance: Option<[bool; 3]>) -> PafiConfig {
    let config = PafiConfig::default()
        .with_planes(IMAGES)
        .with_time_step(0.05)
        .with_burn_in_steps(200)
        .with_sample_steps(2_000)
        .with_stats(StatsConfig::default().with_require_resolved_correlation(false));
    match invariance {
        Some(axes) => config.with_translation_invariance(axes),
        None => config,
    }
}

/// Images at the x values from 2 to 3.5, past the top of the well.
fn path(place: impl Fn(f64) -> [f64; 6]) -> Array2<f64> {
    let rows = (0..IMAGES).flat_map(|image| place(2.0 + 1.5 * image as f64 / 6.0));
    Array2::from_shape_vec((IMAGES, 6), rows.collect()).expect("path")
}

/// The separation grows from 2 to 3.5 while the centre of mass is at rest,
/// moves with the second atom, or runs along a bent line.
fn paths_of_the_separation() -> [(&'static str, Array2<f64>); 3] {
    [
        (
            "centre of mass at rest",
            path(|r| {
                let u = r - 2.0;
                [-u / TOTAL, 0.0, 0.0, 2.0 + 2.0 * u / TOTAL, 0.0, 0.0]
            }),
        ),
        ("first atom at rest", path(|r| [0.0, 0.0, 0.0, r, 0.0, 0.0])),
        (
            "bent drift",
            path(|r| {
                let u = r - 2.0;
                let (x, y, z) = (0.4 * u, 0.6 * u * u, -0.3 * u);
                [x, y, z, r + x, y, z]
            }),
        ),
    ]
}

/// Planes at the mass-weighted lengths `√mass (x - 2)` with the slope and the
/// barrier of the well.
fn assert_profile_of_the_well(name: &str, profile: &FreeEnergyProfile, mass: f64) {
    let end = 1.5 * mass.sqrt();
    let last = profile.arc_lengths[profile.arc_lengths.len() - 1];
    assert_abs_diff_eq!(last, end, epsilon = 1.0e-12);
    for (arc, gradient) in profile.arc_lengths.iter().zip(profile.gradients()) {
        let exact = well(2.0 + arc / mass.sqrt()).1 / mass.sqrt();
        assert!(
            (gradient - exact).abs() < 1.0e-9,
            "{name}: mean force {gradient} at {arc}, exact {exact}"
        );
    }
    // The slope is a cubic, which the quadrature integrates exactly.
    assert!(
        (profile.barrier - BARRIER).abs() < 1.0e-9,
        "{name}: barrier {}, exact {BARRIER}",
        profile.barrier
    );
}

#[test]
fn the_profile_does_not_depend_on_the_drift_of_the_path() {
    for (name, path) in paths_of_the_separation() {
        for invariance in [None, Some([true; 3])] {
            let profile = pafi_profile(&mut engine(Pair), path.view(), &config(invariance))
                .unwrap_or_else(|error| panic!("{name}, {invariance:?}: {error}"));
            assert_profile_of_the_well(name, &profile, REDUCED);
        }
    }
}

#[test]
fn the_adaptive_profile_does_not_depend_on_the_drift_of_the_path() {
    for (name, path) in paths_of_the_separation() {
        for invariance in [None, Some([true; 3])] {
            let adaptive = AdaptivePafiConfig::default().with_base(config(invariance));
            let found = pafi_profile_adaptive(&mut engine(Pair), path.view(), &adaptive)
                .unwrap_or_else(|error| panic!("{name}, {invariance:?}: {error}"));
            assert_profile_of_the_well(name, &found.profile, REDUCED);
        }
    }
}

#[test]
fn a_translation_that_the_potential_sees_stays_in_the_path() {
    // The pair crosses the field as a whole and drifts along the free axes.
    let path = path(|x| {
        let start = x - MASSES[1] / TOTAL;
        let (y, z) = (0.5 * (x - 2.0), -0.2 * (x - 2.0).powi(2));
        [start, y, z, start + 1.0, y, z]
    });
    for invariance in [None, Some([false, true, true])] {
        let mut engine = engine(PairInField(well));
        let profile = pafi_profile(&mut engine, path.view(), &config(invariance))
            .unwrap_or_else(|error| panic!("{invariance:?}: {error}"));
        assert_profile_of_the_well("field", &profile, TOTAL);
    }
}

#[test]
fn a_field_that_is_flat_at_the_reactant_stays_in_the_path() {
    // A probe at the first image finds the translation along x free. The pair
    // leaves the flat part at the fourth image.
    let ramp = |x: f64| {
        let reach = (x - 2.75).max(0.0);
        (reach.powi(4), 4.0 * reach.powi(3))
    };
    let path = path(|x| {
        let stretch = 0.02 * (x - 2.0);
        let start = x - MASSES[1] / TOTAL * (1.0 + stretch);
        [start, 0.0, 0.0, start + 1.0 + stretch, 0.0, 0.0]
    });
    let mut engine = engine(PairInField(ramp));
    let profile = pafi_profile(&mut engine, path.view(), &config(None)).expect("profile");
    assert_abs_diff_eq!(
        profile.arc_lengths[IMAGES - 1],
        1.5 * (TOTAL + REDUCED * 0.02 * 0.02).sqrt(),
        epsilon = 1.0e-12
    );
}

#[test]
fn a_path_that_only_translates_is_refused() {
    let path = path(|x| [x, 0.0, 0.0, x + 2.0, 0.0, 0.0]);
    for invariance in [None, Some([true; 3])] {
        let refused = pafi_profile(&mut engine(Pair), path.view(), &config(invariance));
        assert!(
            matches!(refused, Err(FluxError::InvalidConfig(reason)) if reason.contains("translation")),
            "{invariance:?}: {refused:?}"
        );
    }
}
