//! Bennett–Chandler shooting against a transmission coefficient that is known.
//!
//! Chandler, J. Chem. Phys. 68, 2959 (1978), doi:10.1063/1.436049.
//! The high-friction comparison is Kramers, Physica 7, 284 (1940):
//! `κ = sqrt(1+α²) - α` with `α = γ / (2 ω_b)`.

use ndarray::{Array1, ArrayView1};
use rgflux::kappa::Counting;
use rgflux::kappa::surface::{ShootingConfig, bennett_chandler};
use rgflux::ohtst::TransmissionConfig;
use rgflux::pafi::cartesian::{PafiConfig, pafi_frame_transmission, pafi_frames};
use rgsaddle::{ArcPath, PointSurface, SaddleError};

struct Quartic;

impl PointSurface for Quartic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let coordinate = x[0];
        let energy = (coordinate * coordinate - 1.0).powi(2);
        let gradient = 4.0 * coordinate * (coordinate * coordinate - 1.0);
        Ok((energy, Array1::from_vec(vec![gradient])))
    }
}

fn shoot(
    friction: f64,
    steps: usize,
    shots: usize,
    plateau: usize,
) -> rgflux::kappa::surface::Transmission {
    let config = ShootingConfig::default()
        .with_thermal(0.05)
        .with_mass(1.0)
        .with_friction(friction)
        .with_time_step(0.002)
        .with_steps(steps)
        .with_record_every(25)
        .with_shots(shots)
        .with_blocks(4)
        .with_seed(7)
        .with_plateau_record(plateau);
    let starts = vec![Array1::zeros(1); 4];
    bennett_chandler(
        &Quartic,
        &starts,
        Array1::zeros(1).view(),
        Array1::from_vec(vec![1.0]).view(),
        &config,
    )
    .expect("shooting")
}

#[test]
fn newtonian_crossing_does_not_recross_immediately() {
    let transmission = shoot(0.0, 200, 80, 2);
    assert!(
        (transmission.kappa - 1.0).abs() < 1.0e-9,
        "kappa {} at t {}",
        transmission.kappa,
        transmission.time[2]
    );
    assert!(
        transmission.forward > 20,
        "forward {}",
        transmission.forward
    );
}

#[test]
fn high_friction_matches_kramers() {
    // ω_b = 2, γ = 2, α = γ / (2 ω_b) = 0.5, κ = sqrt(5)/2 - 1/2.
    let alpha: f64 = 2.0 / 4.0;
    let kramers = (1.0 + alpha * alpha).sqrt() - alpha;
    let transmission = shoot(2.0, 4000, 280, 120);
    let window = &transmission.kappa_of_t[100..140];
    let mean = window.iter().sum::<f64>() / window.len() as f64;
    assert!(
        (mean - kramers).abs() < 0.06,
        "plateau {mean} kramers {kramers} curve {window:?}"
    );
    assert!(transmission.error < 0.15, "error {}", transmission.error);
}

/// Free flight for `y < 50` and a push of 100 along `x` beyond. From
/// `(0, 0)` the coordinate `x` keeps the sign of its velocity, so `κ = 1`.
/// From `(0, 100)` every shot ends in the product whatever its velocity, and
/// `κ = 0`. The shots are far too short to cross `y = 50`.
struct Push;

impl PointSurface for Push {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let push = if x[1] > 50.0 { 100.0 } else { 0.0 };
        Ok((-push * x[0], Array1::from_vec(vec![-push, 0.0])))
    }
}

fn push_config() -> ShootingConfig {
    ShootingConfig::default()
        .with_thermal(1.0)
        .with_time_step(0.05)
}

#[test]
fn the_last_record_is_the_end_of_the_trajectory() {
    let config = push_config()
        .with_steps(25)
        .with_record_every(10)
        .with_plateau_record(2);
    let transmission = bennett_chandler(
        &Push,
        &[Array1::zeros(2)],
        Array1::zeros(2).view(),
        Array1::from_vec(vec![1.0, 0.0]).view(),
        &config,
    )
    .expect("shooting");
    assert_eq!(transmission.kappa_of_t, vec![1.0; 3]);
    assert_eq!(transmission.kappa, 1.0);
    for (time, steps) in transmission.time.iter().zip([10.0, 20.0, 25.0]) {
        assert!((time - steps * 0.05).abs() < 1.0e-12, "{time}");
    }
}

/// The starts carry the variance: each has `κ = 1` or `κ = 0` with equal
/// probability, so 16 of them give `κ` a variance of 1/64. With a fraction
/// `p` of free starts the velocities of `M` shots add
/// `2π [(1-p)² + p(1-p)/2] / M`, on average `2π · 0.3828 / 1024`. Over 200
/// replicas the mean square of an error estimate with 7 degrees of freedom
/// is known to `sqrt(2 / 1400)` and that of the deviation to
/// `sqrt(2 / 200)`, 11% together. An error from blocks that all hold the
/// same starts sees the velocities alone, 0.13 of the variance.
#[test]
fn the_error_holds_the_spread_of_the_starts() {
    let replicas = 200;
    let (mut reported, mut actual, mut total) = (0.0, 0.0, 0.0);
    for replica in 0..replicas {
        let mut coins = rgsaddle::stats::Rng::new(1000 + replica);
        let starts: Vec<Array1<f64>> = (0..16)
            .map(|_| {
                let push = if coins.uniform() < 0.5 { 0.0 } else { 100.0 };
                Array1::from_vec(vec![0.0, push])
            })
            .collect();
        let config = push_config()
            .with_steps(10)
            .with_record_every(10)
            .with_shots(1024)
            .with_blocks(8)
            .with_seed(replica);
        let transmission = bennett_chandler(
            &Push,
            &starts,
            Array1::zeros(2).view(),
            Array1::from_vec(vec![1.0, 0.0]).view(),
            &config,
        )
        .expect("shooting");
        reported += transmission.error.powi(2);
        actual += (transmission.kappa - 0.5).powi(2);
        total += transmission.kappa;
    }
    let count = replicas as f64;
    let (reported, actual, mean) = (reported / count, actual / count, total / count);
    let expected = 1.0 / 64.0 + std::f64::consts::TAU * 0.3828125 / 1024.0;
    println!(
        "mean {mean:.4}, variance {actual:.5} (expected {expected:.5}), reported {reported:.5}"
    );
    assert!(
        (mean - 0.5).abs() < 4.0 * (expected / count).sqrt(),
        "{mean}"
    );
    assert!(
        (reported / actual - 1.0).abs() < 4.0 * 0.11,
        "{reported} {actual}"
    );
}

#[test]
fn pafi_maximum_plane_has_the_known_newtonian_transmission() {
    let path = ArcPath::from_positions(&[
        Array1::from_vec(vec![-1.0]),
        Array1::from_vec(vec![0.0]),
        Array1::from_vec(vec![1.0]),
    ])
    .unwrap();
    let pafi = PafiConfig::default()
        .with_thermal(0.05)
        .with_thermalize(2)
        .with_stride(1)
        .with_samples(4)
        .with_blocks(2)
        .with_retain(2)
        .with_fix_com(false);
    let (profile, planes) = pafi_frames(&Quartic, &path, &pafi).unwrap();
    assert_eq!(profile.dividing, 1);
    let shooting = TransmissionConfig::default()
        .with_thermal(0.05)
        .with_friction(0.0)
        .with_time_step(0.002)
        .with_steps(100)
        .with_check_every(25)
        .with_shots(64)
        .with_blocks(4)
        .with_counting(Counting::Final);
    let transmission = pafi_frame_transmission(&Quartic, &profile, &planes, &shooting).unwrap();
    assert_eq!(transmission.shots, 64);
    assert_eq!(transmission.unassigned, 0);
    assert!((transmission.kappa - 1.0).abs() < 1.0e-12);
}
