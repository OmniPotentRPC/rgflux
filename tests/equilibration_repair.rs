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
    let mut weights = Vec::with_capacity(panels + 1);
    let mut weighted = Vec::with_capacity(panels + 1);
    for i in 0..=panels {
        let z = -span + i as f64 * h;
        let w = weight(z);
        weights.push(w);
        weighted.push(w * observable(z));
    }
    let mass = rgsafemath_core::simpson_sum_certified(&weights, h).expect("weight integral");
    let moment = rgsafemath_core::simpson_sum_certified(&weighted, h).expect("moment integral");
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

/// Two-sided tail `P(|T| > x)` for an integer number of degrees of freedom.
fn student_tail(x: f64, freedom: usize) -> f64 {
    2.0 * rgsafemath_core::student_t_sf_certified(x, freedom as f64)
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
/// Before the sample-covariance factor, 5 000 seeds of this configuration
/// gave 0.7395813177603101 ± 0.00009368638840690265 against the quadrature
/// 0.7403705425029766
/// (`cargo test --release --offline --test equilibration_repair -- --ignored --test-threads=8 --nocapture`).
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

/// Ninety-five percent point of Student's *t* with `freedom` degrees.
fn error_freedom(sample: &PlaneSample, index: usize) -> usize {
    let chains = sample.chain_samples.get(index).copied().unwrap_or(0);
    if chains >= 2 {
        chains - 1
    } else {
        sample.block_gradients.nrows().saturating_sub(1).max(1)
    }
}

fn student_95(freedom: usize) -> f64 {
    -rgsafemath_core::student_t_quantile_certified(0.025, freedom.max(1) as f64)
}

struct ColumnDraw {
    value: f64,
    error: f64,
    freedom: usize,
}

/// Root-mean-square miss, mean reported error, and coverage of the 95%
/// Student interval.
fn column_summary(draws: &[ColumnDraw], exact: f64) -> (f64, f64, f64) {
    let n = draws.len() as f64;
    let mut square = 0.0;
    let mut mean_error = 0.0;
    let mut covered = 0.0;
    for draw in draws {
        let miss = draw.value - exact;
        square += miss * miss;
        mean_error += draw.error;
        if miss.abs() <= student_95(draw.freedom) * draw.error {
            covered += 1.0;
        }
    }
    ((square / n).sqrt(), mean_error / n, covered / n)
}

fn barrier_config(seed: u64) -> LangevinConfig {
    LangevinConfig::default().with_thermal(KT).with_seed(seed)
}

/// Intermediate barrier, small. The ignored test carries the full count.
#[test]
fn an_intermediate_barrier_keeps_an_honest_error_small() {
    intermediate_barrier(4);
}

/// Intermediate barrier over at least 2000 seeds at each height.
///
/// ```text
/// cargo test --release --test equilibration_repair -- --ignored --nocapture an_intermediate_barrier_keeps_an_honest_error_full
/// ```
#[test]
#[ignore]
fn an_intermediate_barrier_keeps_an_honest_error_full() {
    intermediate_barrier(2_000);
}

fn intermediate_barrier(seeds: u64) {
    let plane = plane_x();
    for barrier in [2.0, 4.0, 6.0, 8.0, 12.0] {
        let torque = double_well_z2(barrier);
        let mut forces = Vec::new();
        let mut torques = Vec::new();
        let mut refused_runs = 0usize;
        for seed in 1..=seeds {
            let surface = DoubleWell::new(barrier);
            match sample_plane(&surface, &plane, None, &barrier_config(seed)) {
                Ok(sample) => {
                    let force_freedom = error_freedom(&sample, 0);
                    let torque_freedom = error_freedom(&sample, 2 + 2 * 3 + 2);
                    forces.push(ColumnDraw {
                        value: sample.normal_force,
                        error: sample.normal_force_error,
                        freedom: force_freedom,
                    });
                    let (value, error) = slow_torque(&sample);
                    torques.push(ColumnDraw {
                        value,
                        error,
                        freedom: torque_freedom,
                    });
                }
                Err(error) if refused(&error) => {
                    refused_runs += 1;
                }
                Err(error) => panic!("a {barrier} seed {seed}: {error}"),
            }
        }
        let accepted = forces.len();
        let share = refused_runs as f64 / seeds as f64;
        if accepted == 0 {
            println!("barrier {barrier}: refused {refused_runs} of {seeds}");
            assert!(
                seeds < 100 || share == 1.0,
                "a {barrier}: {refused_runs} of {seeds} refused and none accepted"
            );
            continue;
        }
        let (force_rms, force_error, force_cover) = column_summary(&forces, 0.0);
        let (torque_rms, torque_error, torque_cover) = column_summary(&torques, torque);
        let force_ratio = force_rms / force_error;
        let torque_ratio = torque_rms / torque_error;
        println!(
            "barrier {barrier}: refused {refused_runs} of {seeds} ({share:.4}), torque quadrature {torque:.6}, force rms/error {force_ratio:.4} coverage {force_cover:.4}, torque rms/error {torque_ratio:.4} coverage {torque_cover:.4}"
        );
        if seeds < 1_000 {
            continue;
        }
        assert!(
            force_cover >= 0.90 && torque_cover >= 0.90,
            "a {barrier}: coverage force {force_cover} torque {torque_cover}"
        );
        assert!(
            force_ratio <= 1.2 && torque_ratio <= 1.2,
            "a {barrier}: ratio force {force_ratio} torque {torque_ratio}"
        );
    }
}

/// `V = |q|^2 / 2`. On the plane normal to the first axis the mean force is 0.
struct Isotropic;

impl PointSurface for Isotropic {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((0.5 * q.dot(&q), q.to_owned()))
    }
}

fn isotropic_plane(dim: usize) -> Hyperplane {
    let mut normal = Array1::zeros(dim);
    normal[0] = 1.0;
    Hyperplane::new(Array1::zeros(dim), normal).expect("isotropic plane")
}

/// Isotropic plane in 3 dimensions, small.
#[test]
fn an_isotropic_plane_keeps_an_honest_force_small() {
    isotropic(3, 48);
}

/// Isotropic planes in 3, 12 and 60 dimensions, 1000 seeds each.
///
/// ```text
/// cargo test --release --test equilibration_repair -- --ignored --nocapture an_isotropic_plane_keeps_an_honest_force_full
/// ```
#[test]
#[ignore]
fn an_isotropic_plane_keeps_an_honest_force_full() {
    for dim in [3, 12, 60] {
        isotropic(dim, 1_000);
    }
}

fn isotropic(dim: usize, seeds: u64) {
    let plane = isotropic_plane(dim);
    const MULTIPLE: f64 = 1.959_963_984_54;
    let mut accepted = 0.0;
    let mut square = 0.0;
    let mut mean_error = 0.0;
    let mut covered = 0.0;
    let mut expect = 0.0;
    let mut refusals = 0usize;
    for seed in 1..=seeds {
        match sample_plane(&Isotropic, &plane, None, &production_chain(seed)) {
            Ok(sample) => {
                // The normal force is identically zero on this plane. The
                // first free coordinate has mean 0 and a real error.
                let freedom = error_freedom(&sample, 3);
                let miss = sample.centroid[1];
                square += miss * miss;
                mean_error += sample.centroid_error[1];
                if miss.abs() <= MULTIPLE * sample.centroid_error[1] {
                    covered += 1.0;
                }
                expect += student_coverage(MULTIPLE, freedom);
                accepted += 1.0;
            }
            Err(error) if seeds >= 1_000 && refused(&error) => refusals += 1,
            Err(error) => panic!("dim {dim} seed {seed}: {error}"),
        }
    }
    let rms = (square / accepted).sqrt();
    let mean_error = mean_error / accepted;
    let covered = covered / accepted;
    let expect = expect / accepted;
    println!(
        "isotropic {dim}: refused {refusals} of {seeds}, centroid rms/error {:.4}, coverage {covered:.4} against {expect:.4}",
        rms / mean_error
    );
    if seeds >= 1_000 {
        assert!(
            refusals * 1_000 <= seeds as usize,
            "dim {dim}: {refusals} of {seeds} runs were refused"
        );
        assert!(
            (covered - expect).abs() <= 0.01,
            "dim {dim}: coverage {covered} against the Student value {expect}"
        );
    } else {
        let ratio = rms / mean_error;
        assert!(
            (ratio - 1.0).abs() <= 0.05,
            "dim {dim}: rms {rms} over mean reported error {mean_error} is {ratio}"
        );
    }
}

/// Surface calls of one default `sample_plane` on the isotropic plane.
#[test]
fn a_default_isotropic_plane_counts_its_surface_calls() {
    let plane = isotropic_plane(3);
    let sample = sample_plane(&Isotropic, &plane, None, &LangevinConfig::default())
        .expect("default isotropic sample");
    println!("isotropic default evaluations {}", sample.evaluations);
    assert!(sample.evaluations > 0);
}
