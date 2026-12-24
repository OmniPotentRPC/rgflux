//! Acceptance tests for the equilibration of `sample_plane`.
//!
//! The small tests use fixed seeds and run in the ordinary suite. The full
//! counts are `#[ignore]` and the command that runs each one is in its doc
//! comment. Every reference value is a quadrature or a closed form computed
//! in this file.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, ArrayView1, array};
use rgflux::ohtst::{
    AnalyticSurfaceSampler, Hyperplane, LangevinConfig, PlaneIntegrator, PlaneOptimizer,
    PlaneOptimizerConfig, PlaneSample, sample_plane,
};
use rgsaddle::{PointSurface, SaddleError};

const KT: f64 = 1.0;
const SOFT: f64 = 1.053;
const STIFF: f64 = 1_053.0;
const CHAIN_KX: f64 = 100.0;
const CHAIN_X0: f64 = -1.0;

/// `V = (x - 0.5 z)^2 + y^2 + a (z^2 - 1)^2`.
struct DoubleWell {
    barrier: f64,
    /// A sample with `z < 0`, and one with `z > 0`.
    negative: AtomicUsize,
    positive: AtomicUsize,
}

impl DoubleWell {
    fn new(barrier: f64) -> Self {
        Self {
            barrier,
            negative: AtomicUsize::new(0),
            positive: AtomicUsize::new(0),
        }
    }

    fn saw_both_wells(&self) -> bool {
        self.negative.load(Ordering::Relaxed) > 0 && self.positive.load(Ordering::Relaxed) > 0
    }
}

impl PointSurface for DoubleWell {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y, z) = (q[0], q[1], q[2]);
        let shift = x - 0.5 * z;
        let bowl = z * z - 1.0;
        let energy = shift * shift + y * y + self.barrier * bowl * bowl;
        let dz_bowl = self.barrier * 4.0 * z * bowl;
        let gradient = array![2.0 * shift, 2.0 * y, -shift + dz_bowl];
        if z < 0.0 {
            self.negative.store(1, Ordering::Relaxed);
        }
        if z > 0.0 {
            self.positive.store(1, Ordering::Relaxed);
        }
        Ok((energy, gradient))
    }
}

/// `V = 1/2 kx (x - x0)^2 + 1/2 ky y^2 + 1/2 kz z^2 + c x z`.
///
/// On the plane `x = 0` the conditional law of `z` is normal with mean 0
/// and variance `kT / kz`. The mean normal force is `kx x0` and the
/// centroid torque along `z` is `-c kT / kz`.
struct Chain {
    coupling: f64,
}

impl Chain {
    fn coupling() -> f64 {
        24.0 * SOFT / KT
    }

    fn new() -> Self {
        Self {
            coupling: Self::coupling(),
        }
    }
}

impl PointSurface for Chain {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y, z) = (q[0], q[1], q[2]);
        let dx = x - CHAIN_X0;
        let energy = 0.5 * CHAIN_KX * dx * dx
            + 0.5 * STIFF * y * y
            + 0.5 * SOFT * z * z
            + self.coupling * x * z;
        let gradient = array![
            CHAIN_KX * dx + self.coupling * z,
            STIFF * y,
            SOFT * z + self.coupling * x,
        ];
        Ok((energy, gradient))
    }
}

fn plane_x() -> Hyperplane {
    Hyperplane::new(array![0.0, 0.0, 0.0], array![1.0, 0.0, 0.0]).expect("plane")
}

/// Simpson quadrature of `∫ w(z) f(z) dz / ∫ w(z) dz` on `[-span, span]`.
fn quadrature<F, G>(span: f64, panels: usize, weight: F, observable: G) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    let panels = panels + panels % 2;
    let h = 2.0 * span / panels as f64;
    let mut mass = 0.0;
    let mut moment = 0.0;
    for i in 0..=panels {
        let z = -span + i as f64 * h;
        let coeff = if i == 0 || i == panels {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        let w = weight(z);
        mass += coeff * w;
        moment += coeff * w * observable(z);
    }
    moment / mass
}

fn double_well_z2(barrier: f64) -> f64 {
    // On `x = 0` the `y` Gaussian factors out. The weight in `z` is the
    // Boltzmann factor of `(0.5 z)^2 + barrier (z^2 - 1)^2`.
    quadrature(
        8.0,
        40_000,
        |z| {
            let bowl = z * z - 1.0;
            (-((0.5 * z) * (0.5 * z) + barrier * bowl * bowl) / KT).exp()
        },
        |z| z * z,
    )
}

fn chain_force() -> f64 {
    // ⟨-∂V/∂x⟩ at x = 0, ⟨z⟩ = 0: -(kx (0 - x0)) = kx x0.
    CHAIN_KX * CHAIN_X0
}

fn chain_torque() -> f64 {
    // -Cov(∂V/∂x, z) = -c Var(z) = -c kT / kz.
    -Chain::coupling() * KT / SOFT
}

fn chain_sigma() -> f64 {
    (KT / SOFT).sqrt()
}

/// Integrated autocorrelation time of the position, in records.
///
/// For the Langevin harmonic oscillator the integral of the normalized
/// position autocorrelation is `γ / k`, divided here by the time between
/// records. The same integral is what a long stationary sample reports.
fn chain_tau_records(friction: f64, time_step: f64, stride: usize) -> f64 {
    friction / SOFT / (time_step * stride as f64)
}

fn refused(error: &SaddleError) -> bool {
    matches!(
        error,
        SaddleError::NotEquilibrated { .. } | SaddleError::InsufficientEffectiveSamples { .. }
    )
}

fn slow_torque(sample: &PlaneSample) -> (f64, f64) {
    (sample.centroid_torque[2], sample.centroid_torque_error[2])
}

/// Two-sided tail `P(|T| > x)` for an integer number of degrees of freedom,
/// Abramowitz and Stegun 26.7.3 and 26.7.4.
fn student_tail(x: f64, freedom: usize) -> f64 {
    let odd = freedom % 2;
    let angle = (x / (freedom as f64).sqrt()).atan();
    let (sine, cosine) = angle.sin_cos();
    let mut term = if odd == 1 { cosine } else { 1.0 };
    let mut sum = 0.0;
    for j in 1..=freedom / 2 {
        sum += term;
        let k = (2 * j + odd) as f64;
        term *= (k - 1.0) / k * cosine * cosine;
    }
    let inside = if odd == 1 {
        std::f64::consts::FRAC_2_PI * (angle + sine * sum)
    } else {
        sine * sum
    };
    1.0 - inside
}

fn student_coverage(multiple: f64, freedom: usize) -> f64 {
    1.0 - student_tail(multiple, freedom)
}

struct TorqueDraw {
    value: f64,
    error: f64,
    blocks: usize,
}

fn summarize(draws: &[TorqueDraw], exact: f64) -> (f64, f64, f64, f64) {
    let n = draws.len() as f64;
    let mut square = 0.0;
    let mut mean_error = 0.0;
    let mut covered = 0.0;
    let mut expect = 0.0;
    const MULTIPLE: f64 = 1.959_963_984_54;
    for draw in draws {
        let miss = draw.value - exact;
        square += miss * miss;
        mean_error += draw.error;
        if miss.abs() <= MULTIPLE * draw.error {
            covered += 1.0;
        }
        let freedom = draw.blocks.saturating_sub(1).max(1);
        expect += student_coverage(MULTIPLE, freedom);
    }
    ((square / n).sqrt(), mean_error / n, covered / n, expect / n)
}

fn well_config(seed: u64) -> LangevinConfig {
    LangevinConfig::default().with_thermal(KT).with_seed(seed)
}

/// One chain of generalized hybrid Monte Carlo, 16 000 records and a
/// burn-in of 2 000.
///
/// The default BAOAB length is short of the quadrature: 200 seeds gave
/// 0.732967521151427 ± 0.0014259097721651885. At this length, 5 000 seeds
/// before the covariance factor gave 0.7395813177603101 ± 0.00009368638840690265
/// against 0.7403705425029766. Both came from
/// `cargo test --release --test equilibration_repair`.
fn exact_well_config(seed: u64) -> LangevinConfig {
    well_config(seed)
        .with_integrator(PlaneIntegrator::Ghmc)
        .with_records(16_000)
        .with_burn_in(2_000)
        .with_starts(Some(vec![array![0.0, 0.0, 1.0]]))
}

/// Finding 1, small. At least 99% of the seeds are refused or have visited
/// both wells.
#[test]
fn one_well_is_not_an_equilibrium_small() {
    one_well(8);
}

/// Finding 1 over 400 seeds.
///
/// ```text
/// cargo test --release --test equilibration_repair -- --ignored one_well_is_not_an_equilibrium_full --nocapture
/// ```
#[test]
#[ignore]
fn one_well_is_not_an_equilibrium_full() {
    one_well(400);
}

fn one_well(seeds: u64) {
    let exact_z2 = double_well_z2(20.0);
    // The barrier height is the quadrature's potential difference, checked
    // against the closed minimum so a wrong well is obvious.
    let z2_min: f64 = 79.5 / 80.0;
    let v_min = 0.25 * z2_min + 20.0 * (z2_min - 1.0).powi(2);
    let barrier = 20.0 - v_min;
    assert!(
        (barrier - 19.75).abs() < 0.01,
        "barrier {barrier} from the closed minimum"
    );
    let _ = exact_z2;
    let plane = plane_x();
    let start = array![0.0, 0.0, 1.0];
    let mut passed = 0usize;
    for seed in 1..=seeds {
        let surface = DoubleWell::new(20.0);
        let outcome = sample_plane(&surface, &plane, Some(start.view()), &well_config(seed));
        let ok = match &outcome {
            Err(error) if refused(error) => true,
            Ok(_) => surface.saw_both_wells(),
            Err(error) => panic!("seed {seed}: {error}"),
        };
        if ok {
            passed += 1;
        }
    }
    let fraction = passed as f64 / seeds as f64;
    assert!(
        fraction >= 0.99,
        "{passed} of {seeds} seeds were refused or visited both wells"
    );
}

fn chain_config(seed: u64, records: usize, burn_in: usize) -> LangevinConfig {
    LangevinConfig::default()
        .with_thermal(KT)
        .with_time_step(0.05)
        .with_friction(1.0)
        .with_stride(1)
        .with_burn_in(burn_in)
        .with_records(records)
        .with_blocks(2)
        .with_seed(seed)
}

/// Finding 2, small.
#[test]
fn a_transient_is_not_an_equilibrium_small() {
    transient(4);
}

/// Finding 2 over 400 seeds at each length.
///
/// ```text
/// cargo test --release --test equilibration_repair -- --ignored a_transient_is_not_an_equilibrium_full --nocapture
/// ```
#[test]
#[ignore]
fn a_transient_is_not_an_equilibrium_full() {
    transient(400);
}

fn transient(seeds: u64) {
    let force = chain_force();
    let torque = chain_torque();
    assert!((force + 100.0).abs() < 1.0e-9, "force {force}");
    assert!((torque + 24.0).abs() < 1.0e-9, "torque {torque}");
    assert!((STIFF / SOFT - 1_000.0).abs() < 1.0e-9);
    let tau = chain_tau_records(1.0, 0.05, 1);
    let sigma = chain_sigma();
    let plane = plane_x();
    let start = array![0.0, 0.0, 5.0 * sigma];
    for spans in [1.0, 3.0, 10.0] {
        let records = (spans * tau).ceil().max(4.0) as usize;
        // `records / 2 >= blocks` with two blocks.
        let records = records.max(4);
        let mut accepted = 0usize;
        let mut far = 0usize;
        for seed in 1..=seeds {
            let config = chain_config(seed, records, 0);
            match sample_plane(&Chain::new(), &plane, Some(start.view()), &config) {
                Ok(sample) => {
                    accepted += 1;
                    let (value, error) = slow_torque(&sample);
                    if error == 0.0 || (value - torque).abs() > 4.0 * error {
                        far += 1;
                    }
                }
                Err(error) if refused(&error) => {}
                Err(error) => panic!("{spans} tau, seed {seed}: {error}"),
            }
        }
        assert!(
            far * 100 <= accepted,
            "{spans} correlation times ({records} records, tau {tau}): {far} of {accepted} accepted runs are more than 4 reported errors from {torque}"
        );
    }
}

/// The optimizer's retry on this chain does not return the transient.
#[test]
fn the_optimizer_retry_does_not_return_a_transient() {
    let torque = chain_torque();
    let tau = chain_tau_records(1.0, 0.05, 1);
    let records = (tau.ceil() as usize).max(4);
    let sigma = chain_sigma();
    let plane = plane_x();
    let config = PlaneOptimizerConfig::default()
        .with_sampler(chain_config(1, records, 0).with_retain(2))
        .with_retries(6)
        .with_max_records(8_000)
        .with_max_iterations(1)
        .with_patience(1)
        .with_rotate(false)
        .with_max_translation(1.0e-4)
        .with_max_evaluations(2_000_000);
    let optimizer = PlaneOptimizer::new(&plane, config).expect("optimizer");
    let surface = Chain::new();
    let sampler_config = optimizer.config().sampler.clone();
    let mut sampler = AnalyticSurfaceSampler::new(&surface, sampler_config).with_start(array![
        0.0,
        0.0,
        5.0 * sigma
    ]);
    let optimum = rgflux::ohtst::optimize_plane(&mut sampler, &plane, optimizer.config())
        .expect("a lengthened sample of the chain");
    let (value, error) = slow_torque(&optimum.sample);
    let force_miss = (optimum.sample.normal_force - chain_force()).abs();
    assert!(
        error > 0.0
            && (value - torque).abs() <= 4.0 * error
            && force_miss <= 4.0 * optimum.sample.normal_force_error,
        "optimizer torque {value} ± {error} against {torque}, force {} ± {} records {} tau {} evals {} neff {} blocks {}",
        optimum.sample.normal_force,
        optimum.sample.normal_force_error,
        optimum.sample.records,
        optimum.sample.tau,
        optimum.sample.evaluations,
        optimum.sample.effective_samples,
        optimum.sample.block_gradients.nrows()
    );
}

fn production_chain(seed: u64) -> LangevinConfig {
    LangevinConfig::default().with_thermal(KT).with_seed(seed)
}

/// Finding 3, small. The slow torque's root-mean-square miss stays within
/// 5% of the mean reported error at the default block width.
#[test]
fn the_slow_block_error_is_honest_small() {
    block_error(48);
}

/// Finding 3 over 5000 seeds, with the 95% coverage.
///
/// ```text
/// cargo test --release --offline --test equilibration_repair -- --ignored --nocapture the_slow_block_error_is_honest_full
/// ```
#[test]
#[ignore]
fn the_slow_block_error_is_honest_full() {
    block_error(5_000);
}

fn block_error(seeds: u64) {
    let torque = chain_torque();
    let plane = plane_x();
    let mut draws = Vec::with_capacity(seeds as usize);
    let mut refusals = 0usize;
    for seed in 1..=seeds {
        match sample_plane(&Chain::new(), &plane, None, &production_chain(seed)) {
            Ok(sample) => {
                let (value, error) = slow_torque(&sample);
                draws.push(TorqueDraw {
                    value,
                    error,
                    blocks: sample.block_gradients.nrows(),
                });
            }
            // A default-length run at equilibrium is refused at most once
            // in a thousand. The small run has no room for one.
            Err(error) if seeds >= 1_000 && refused(&error) => refusals += 1,
            Err(error) => panic!("seed {seed}: {error}"),
        }
    }
    if seeds >= 1_000 {
        assert!(
            refusals * 1_000 <= seeds as usize,
            "{refusals} of {seeds} default-length runs were refused"
        );
    }
    let (rms, mean_error, covered, expect) = summarize(&draws, torque);
    let ratio = rms / mean_error;
    assert!(
        (ratio - 1.0).abs() <= 0.05,
        "rms {rms} over mean reported error {mean_error} is {ratio}"
    );
    if seeds >= 1_000 {
        assert!(
            (covered - expect).abs() <= 0.01,
            "coverage {covered} against the Student value {expect}"
        );
    }
}

/// Finding 4, small.
#[test]
fn the_discard_does_not_bias_the_torque_small() {
    discard_bias(40);
}

/// Finding 4 over 5000 seeds.
///
/// ```text
/// cargo test --release --test equilibration_repair -- --ignored the_discard_does_not_bias_the_torque_full --nocapture
/// ```
#[test]
#[ignore]
fn the_discard_does_not_bias_the_torque_full() {
    discard_bias(5_000);
}

fn discard_bias(seeds: u64) {
    let exact = double_well_z2(1.0);
    // The closed form is not elementary. A second, finer quadrature has to
    // agree, so the reference is not a grid artifact.
    let finer = quadrature(
        8.0,
        80_000,
        |z| {
            let bowl = z * z - 1.0;
            (-((0.5 * z) * (0.5 * z) + bowl * bowl) / KT).exp()
        },
        |z| z * z,
    );
    assert!(
        (exact - finer).abs() < 1.0e-8,
        "quadratures {exact} and {finer}"
    );
    let plane = plane_x();
    let start = array![0.0, 0.0, 1.0];
    let mut values = Vec::with_capacity(seeds as usize);
    let mut refusals = 0usize;
    for seed in 1..=seeds {
        match sample_plane(
            &DoubleWell::new(1.0),
            &plane,
            Some(start.view()),
            &exact_well_config(seed),
        ) {
            Ok(sample) => values.push(slow_torque(&sample).0),
            Err(error) if seeds >= 1_000 && refused(&error) => refusals += 1,
            Err(error) => panic!("seed {seed}: {error}"),
        }
    }
    if seeds >= 1_000 {
        assert!(
            refusals * 1_000 <= seeds as usize,
            "{refusals} of {seeds} runs were refused"
        );
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let error = (variance / n).sqrt();
    assert!(
        (mean - exact).abs() <= 3.0 * error,
        "mean {mean} ± {error} against quadrature {exact}"
    );
}
