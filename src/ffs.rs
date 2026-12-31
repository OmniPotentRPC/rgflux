//! Forward Flux Sampling (FFS) across ordered reaction-coordinate interfaces.
//!
//! Computes rare-event transition rates `k_AB = Phi_A0 * prod_i P(lambda_{i+1} | lambda_i)`
//! in equilibrium or non-equilibrium stochastic dynamics without requiring
//! detailed balance or knowledge of the stationary phase-space density.
//!
//! ## Theory
//!
//! Direct Forward Flux Sampling (Allen, Warren, and ten Wolde 2005; Allen,
//! Frenkel, and ten Wolde 2006a, 2006b) partitions the transition from reactant
//! basin `A` (`lambda(x) <= lambda_0`) to product state `B`
//! (`lambda(x) >= lambda_n`) across strictly increasing interfaces
//! `lambda_0 < lambda_1 < ... < lambda_n`:
//!
//! 1. **Initial escape flux (`Phi_{A,0}`)**: Starting from an initial state inside
//!    basin `A` (`lambda(x_0) <= lambda_0`), [`forward_flux_rate`] reseeds the
//!    engine, discards `burn_in_steps` integration steps, and counts positive-going
//!    crossings of `lambda_0` until `points_per_interface` (`M_0 >= 2`) crossing
//!    phase points `(x, v)` and inter-crossing waiting intervals `Delta tau_m > 0`
//!    are collected within `max_flux_steps`. A crossing is armed whenever
//!    `lambda(x) <= lambda_0` and fires on the first step with `lambda(x) > lambda_0`.
//!    If an excursion reaches the product boundary `lambda(x) >= lambda_n`, the
//!    engine is reset to the initial basin-`A` phase point and re-armed. From the
//!    batch-means average interval `tau_bar` and standard error `sigma_tau`
//!    ([`crate::stats::batch_means`]), the escape flux and its delta-method
//!    standard error are `Phi_{A,0} = 1 / tau_bar` and
//!    `sigma_{Phi} = sigma_tau / tau_bar^2`.
//! 2. **Conditional interface advancement (`P(lambda_{i+1} | lambda_i)`)**: At each
//!    stage `i = 0 .. n - 1` with `M_i >= 2` starting points on `lambda_i`,
//!    `trials_per_interface` (`K >= 1`) trajectories are launched by uniformly
//!    drawing a starting point `c in 0..M_i`, restoring its `(x, v)`, reseeding
//!    the engine's stochastic stream via [`crate::engine::DynamicsEngine::reseed`],
//!    and integrating up to `max_trial_steps` until `lambda(x) >= lambda_{i+1}`
//!    (success, saving `(x, v)` when `i + 1 < n - 1`) or `lambda(x) <= lambda_0`
//!    (return to basin `A`, failure). With `k_c` trials and `s_c` successes from
//!    cluster `c` (`p_i = (sum_c s_c) / K`), the cluster-variance standard error is
//!    `sigma_{p_i} = sqrt((M_i / (M_i - 1)) * sum_c (s_c - p_i k_c)^2) / K`.
//! 3. **Composite rate and uncertainty**: The forward rate is
//!    `k_AB = Phi_{A,0} * prod_i p_i` with relative standard error propagated in
//!    quadrature:
//!    `sigma_k = k_AB * sqrt((sigma_{Phi} / Phi_{A,0})^2 + sum_i (sigma_{p_i} / p_i)^2)`.
//!
//! ## Rate from counts
//!
//! [`forward_flux_rate_from_counts`] takes a flux `Phi_{A,0}` with its standard
//! error `sigma_{Phi}` and, for each stage, the `N_i` trials launched and the
//! `S_i` that reached the next interface. Nothing is integrated: the counts may
//! come from another program. The rate and its relative variance are the same
//! product and the same quadrature sum as in step 3, evaluated by the same
//! function, with `p_i = S_i / N_i`.
//!
//! Counts carry no record of which starting point each trial used, so the
//! stage error is the binomial one, `sigma_{p_i}^2 = p_i (1 - p_i) / N_i`, which
//! gives `(sigma_{p_i} / p_i)^2 = (1 - p_i) / (p_i N_i)` (Allen, Valeriani, and
//! ten Wolde 2009). The cluster error of step 2 reduces to
//! `p_i (1 - p_i) / (N_i - 1)` when every trial has its own starting point, so
//! the two differ by the factor `N_i / (N_i - 1)` there and by the spread
//! between starting points otherwise. [`FfsEstimate::interface_counts`] holds
//! the counts of a dynamics run, so both errors are available for one run.
//!
//! The bounds are those of a log-normal rate,
//! `k_AB exp(-z s)` and `k_AB exp(+z s)` with
//! `s^2 = (sigma_{Phi} / Phi_{A,0})^2 + sum_i (1 - p_i) / (p_i N_i)` and
//! `z =` [`LOG_NORMAL_95`]. A stage with no success gives a rate of zero, an
//! infinite `s^2`, and the bounds `0` and infinity.
//!
//! ```rust
//! use rgflux::ffs::{InterfaceCounts, forward_flux_rate_from_counts};
//!
//! // 1e9 crossings per second, then 50, 40 and 25 successes of 100 trials.
//! let counts = [
//!     InterfaceCounts::new(50, 100),
//!     InterfaceCounts::new(40, 100),
//!     InterfaceCounts::new(25, 100),
//! ];
//! let est = forward_flux_rate_from_counts(1.0e9, 0.0, &counts)?;
//! assert!((est.rate - 5.0e7).abs() < 1.0);
//! let variance = 0.5 / 50.0 + 0.6 / 40.0 + 0.75 / 25.0;
//! assert!((est.log_rate_variance - variance).abs() < 1e-15);
//! assert!(est.lower < est.rate && est.rate < est.upper);
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## Assumptions
//!
//! - Stochastic dynamics (`gamma > 0` under Langevin thermostatting) so that
//!   repeated trials from a stored phase point `(x, v)` diverge after
//!   [`crate::engine::DynamicsEngine::reseed`].
//! - Strictly increasing interface levels `lambda_0 < lambda_1 < ... < lambda_n`
//!   (`interfaces.len() >= 2`) and initial positions inside basin `A`
//!   (`order_param(positions) <= lambda_0`).
//! - At least two collected configurations at every interface (`M_i >= 2`) and
//!   at least one successful trial per stage.
//!
//! ## Units
//!
//! - `order_param(x)` and `FfsConfig::interfaces` share the caller's scalar
//!   order-parameter unit.
//! - `FfsConfig::time_step` has engine time unit `[T]`.
//! - `FfsEstimate::initial_flux`, `FfsEstimate::rate`, and
//!   `FfsEstimate::standard_error` have inverse time units `[T]^-1`.
//! - `FfsEstimate::interface_probabilities` are dimensionless in `(0, 1]`.
//!
//! ## Engine wiring
//!
//! [`forward_flux_rate`] accepts `&mut E` for any `E: DynamicsEngine + ?Sized`
//! (`NativeEngine` over `PointSurface`, `EindirSurface`, or `RgpotSurface`,
//! `LammpcEngine` under the `lammpc` feature when a constraint is active, or
//! `MdSessionEngine` under the `rgpot-session` feature). On entry it
//! captures an `EngineSnapshot` and restores `positions`, `velocities`,
//! `cell`, `thermostat`, and `constraint` before returning; the stochastic
//! stream is left where the flux and trial [`DynamicsEngine::reseed`] calls
//! placed it.
//!
//! ## Example
//!
//! ```rust
//! use ndarray::{Array1, ArrayView1};
//! use rgflux::engine::native::{NativeConfig, NativeEngine};
//! use rgflux::engine::{DynamicsEngine, ThermostatConfig};
//! use rgflux::ffs::{FfsConfig, forward_flux_rate};
//!
//! struct DoubleWell1D;
//! impl rgsaddle::PointSurface for DoubleWell1D {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
//!         let dx = x[0] * x[0] - 1.0;
//!         Ok((dx * dx, Array1::from_vec(vec![4.0 * x[0] * dx])))
//!     }
//! }
//!
//! let cfg = NativeConfig::default()
//!     .with_masses(Array1::from_vec(vec![1.0]))
//!     .with_thermostat(ThermostatConfig::default().with_gamma(2.0).with_temperature(0.9))
//!     .with_seed(11);
//! let mut engine = NativeEngine::new(DoubleWell1D, cfg)?;
//! engine.set_positions(Array1::from_vec(vec![-1.0]).view())?;
//! engine.shoot_velocities(11)?;
//!
//! let ffs_cfg = FfsConfig::default()
//!     .with_interfaces(vec![-0.8, -0.3, 0.2])
//!     .with_points_per_interface(8)
//!     .with_trials_per_interface(24)
//!     .with_max_trial_steps(2_000)
//!     .with_max_flux_steps(100_000)
//!     .with_time_step(0.01)
//!     .with_seed(11);
//! let est = forward_flux_rate(&mut engine, |x| x[0], &ffs_cfg)?;
//! assert!(est.initial_flux > 0.0);
//! assert_eq!(est.interface_probabilities.len(), 2);
//! assert!(est.rate > 0.0 && est.standard_error.is_finite());
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - Goswami, R. (2025). *Efficient Exploration of Chemical Kinetics*.
//!   arXiv:2510.21368. <https://doi.org/10.48550/arXiv.2510.21368>
//! - Allen, R. J., Warren, P. B., and ten Wolde, P. R. (2005). *Sampling Rare
//!   Switching Events in Biochemical Networks*. Physical Review Letters, 94,
//!   018104. <https://doi.org/10.1103/PhysRevLett.94.018104>
//! - Allen, R. J., Frenkel, D., and ten Wolde, P. R. (2006). *Simulating rare
//!   events in equilibrium or nonequilibrium stochastic systems*. The Journal
//!   of Chemical Physics, 124, 024102. <https://doi.org/10.1063/1.2140273>
//! - Allen, R. J., Frenkel, D., and ten Wolde, P. R. (2006). *Forward flux
//!   sampling-type schemes for simulating rare events: Efficiency analysis*.
//!   The Journal of Chemical Physics, 124, 194111.
//!   <https://doi.org/10.1063/1.2198827>
//! - Allen, R. J., Valeriani, C., and ten Wolde, P. R. (2009). *Forward flux
//!   sampling for rare event simulations*. Journal of Physics: Condensed
//!   Matter, 21, 463102. <https://doi.org/10.1088/0953-8984/21/46/463102>

use ndarray::ArrayView1;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::engine::{DynamicsEngine, EngineSnapshot};
use crate::error::FluxError;
use crate::stats::{StatsConfig, batch_means};

/// Configuration for direct Forward Flux Sampling across ordered interfaces.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FfsConfig {
    /// Strictly monotone interface levels `lambda_0 < lambda_1 < ... < lambda_n` (`len >= 2`).
    ///
    /// Default: `vec![-0.5, 0.0, 0.5]`.
    pub interfaces: Vec<f64>,
    /// Target crossing configurations collected at the first interface (`>= 2`).
    ///
    /// Default: `128`.
    pub points_per_interface: usize,
    /// Trial trajectories launched per interface to estimate `P(lambda_{i+1} | lambda_i)` (`>= 1`).
    ///
    /// Default: `256`.
    pub trials_per_interface: usize,
    /// Maximum integration steps per trial trajectory before aborting (`>= 1`).
    ///
    /// Default: `10_000`.
    pub max_trial_steps: usize,
    /// Maximum integration steps spent collecting the initial flux crossings (`>= 1`).
    ///
    /// Default: `200_000`.
    pub max_flux_steps: usize,
    /// Burn-in integration steps discarded before flux counting starts.
    ///
    /// Default: `0`.
    pub burn_in_steps: usize,
    /// Integration timestep `dt > 0`.
    ///
    /// Default: `0.005`.
    pub time_step: f64,
    /// Deterministic PRNG seed.
    ///
    /// Default: `1`.
    pub seed: u64,
    /// Batch-means controls for the initial escape flux `Phi_{A,0}`.
    ///
    /// Default: [`StatsConfig::default()`].
    pub stats: StatsConfig,
}

impl Default for FfsConfig {
    fn default() -> Self {
        Self {
            interfaces: vec![-0.5, 0.0, 0.5],
            points_per_interface: 128,
            trials_per_interface: 256,
            max_trial_steps: 10_000,
            max_flux_steps: 200_000,
            burn_in_steps: 0,
            time_step: 0.005,
            seed: 1,
            stats: StatsConfig::default(),
        }
    }
}

with_setters!(FfsConfig {
    with_interfaces => interfaces: val Vec<f64>,
    with_points_per_interface => points_per_interface: val usize,
    with_trials_per_interface => trials_per_interface: val usize,
    with_max_trial_steps => max_trial_steps: val usize,
    with_max_flux_steps => max_flux_steps: val usize,
    with_burn_in_steps => burn_in_steps: val usize,
    with_time_step => time_step: val f64,
    with_seed => seed: val u64,
    with_stats => stats: val StatsConfig,
});

/// Forward Flux Sampling rate and per-interface conditional advancement probabilities.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FfsEstimate {
    /// Initial positive crossing flux `Phi_{A,0}` out of basin `A` across `lambda_0`.
    pub initial_flux: f64,
    /// Conditional probabilities `P(lambda_{i+1} | lambda_i)` across consecutive interfaces.
    pub interface_probabilities: Vec<f64>,
    /// Composite forward transition rate `k_{AB}`.
    pub rate: f64,
    /// Propagated standard error on [`Self::rate`].
    pub standard_error: f64,
    /// Trials launched and trials that advanced at each stage, in the order
    /// of [`Self::interface_probabilities`].
    pub interface_counts: Vec<InterfaceCounts>,
}

/// Trials launched from one interface and those that reached the next one
/// before returning to basin `A`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct InterfaceCounts {
    /// Trials that reached the next interface, `S_i <= N_i`.
    pub successes: u64,
    /// Trials launched from this interface, `N_i >= 1`.
    pub trials: u64,
}

impl InterfaceCounts {
    /// Counts of one stage: `successes` of `trials` advanced.
    #[must_use]
    pub fn new(successes: u64, trials: u64) -> Self {
        Self { successes, trials }
    }
}

/// Normal quantile of the two-sided 95% bounds of
/// [`forward_flux_rate_from_counts`].
pub const LOG_NORMAL_95: f64 = 1.96;

/// Forward flux rate from a flux and per-stage counts, with log-normal bounds.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FfsCountsEstimate {
    /// Flux `Phi_{A,0}` across the first interface, as given.
    pub initial_flux: f64,
    /// `p_i = S_i / N_i` for each stage.
    pub interface_probabilities: Vec<f64>,
    /// `k_{AB} = Phi_{A,0} prod_i p_i`.
    pub rate: f64,
    /// Variance of `ln k_{AB}`:
    /// `(sigma_{Phi} / Phi_{A,0})^2 + sum_i (1 - p_i) / (p_i N_i)`. Infinite
    /// when a stage has no success.
    pub log_rate_variance: f64,
    /// `k_{AB} sqrt(log_rate_variance)`, or infinity when the variance is.
    pub standard_error: f64,
    /// Lower bound `k_{AB} exp(-z s)` with `z =` [`LOG_NORMAL_95`], or `0`
    /// when the rate is zero or the variance infinite.
    pub lower: f64,
    /// Upper bound `k_{AB} exp(+z s)`, or infinity when the rate is zero or
    /// the variance infinite.
    pub upper: f64,
}

#[derive(Clone, Debug)]
struct PhasePoint {
    positions: Vec<f64>,
    velocities: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct TrialCluster {
    trials: u64,
    successes: u64,
}

fn validate(config: &FfsConfig) -> Result<(), FluxError> {
    if config.interfaces.len() < 2 {
        return Err(FluxError::InvalidConfig(
            "FfsConfig::interfaces must contain at least two levels",
        ));
    }
    if config.interfaces.iter().any(|v| !v.is_finite()) {
        return Err(FluxError::NonFinite("FfsConfig::interfaces"));
    }
    if config.interfaces.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(FluxError::InvalidConfig(
            "FfsConfig::interfaces must be strictly increasing",
        ));
    }
    if config.points_per_interface < 2 {
        return Err(FluxError::InvalidConfig(
            "FfsConfig::points_per_interface must be at least 2",
        ));
    }
    if config.trials_per_interface < 1 {
        return Err(FluxError::InvalidConfig(
            "FfsConfig::trials_per_interface must be positive",
        ));
    }
    if config.max_trial_steps < 1 || config.max_flux_steps < 1 {
        return Err(FluxError::InvalidConfig(
            "FfsConfig step budgets must be positive",
        ));
    }
    if !config.time_step.is_finite() || config.time_step <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "FfsConfig::time_step must be finite and positive",
        ));
    }
    Ok(())
}

fn set_point<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    point: &PhasePoint,
) -> Result<(), FluxError> {
    engine.set_positions(ArrayView1::from(&point.positions))?;
    engine.set_velocities(ArrayView1::from(&point.velocities))?;
    Ok(())
}

fn capture_point<E: DynamicsEngine + ?Sized>(engine: &E) -> PhasePoint {
    PhasePoint {
        positions: engine.positions().to_vec(),
        velocities: engine.velocities().to_vec(),
    }
}

fn flux_from_intervals(intervals: &[f64], stats: &StatsConfig) -> Result<(f64, f64), FluxError> {
    let n = intervals.len();
    if n < 2 {
        return Err(FluxError::InvalidConfig(
            "FFS flux intervals require at least two crossings",
        ));
    }
    if intervals.iter().any(|d| !d.is_finite() || *d <= 0.0) {
        return Err(FluxError::InvalidConfig(
            "FFS flux intervals must be finite and positive",
        ));
    }
    let interval_est = batch_means(intervals, stats)?;
    if interval_est.mean <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "FFS flux intervals must have positive mean interval",
        ));
    }
    let flux = 1.0 / interval_est.mean;
    let se = interval_est.standard_error / (interval_est.mean * interval_est.mean);
    if !flux.is_finite() || !se.is_finite() {
        return Err(FluxError::NonFinite("FFS initial flux estimate"));
    }
    Ok((flux, se))
}

fn stage_probability(clusters: &[TrialCluster]) -> Result<(f64, f64), FluxError> {
    if clusters.len() < 2 {
        return Err(FluxError::InvalidConfig(
            "FFS stage estimate requires at least two starting points",
        ));
    }
    let trials: u64 = clusters.iter().map(|c| c.trials).sum();
    let successes: u64 = clusters.iter().map(|c| c.successes).sum();
    if trials == 0 || successes == 0 {
        return Err(FluxError::InvalidConfig(
            "FFS stage estimate requires at least one successful trial",
        ));
    }
    let k = trials as f64;
    let p = success_fraction(successes, trials);
    let m = clusters.len() as f64;
    let spread = clusters
        .iter()
        .map(|c| {
            let residual = c.successes as f64 - p * c.trials as f64;
            residual * residual
        })
        .sum::<f64>();
    let se = (m / (m - 1.0) * spread).sqrt() / k;
    Ok((p, se))
}

/// `p = S / N`, the stage probability of both entry points.
fn success_fraction(successes: u64, trials: u64) -> f64 {
    successes as f64 / trials as f64
}

/// The rate and the variance of its logarithm from a flux and its stages.
///
/// Each stage is `(p_i, (sigma_{p_i} / p_i)^2)`. The rate is
/// `Phi prod_i p_i` and the relative variance is the flux term plus the sum
/// of the stage terms. Both entry points of this module end here; they
/// differ only in the stage variance they pass.
fn compose_rate(
    initial_flux: f64,
    flux_relative_variance: f64,
    stages: impl IntoIterator<Item = (f64, f64)>,
) -> (f64, f64) {
    let mut rate = initial_flux;
    let mut relative_variance = flux_relative_variance;
    for (probability, stage_relative_variance) in stages {
        rate *= probability;
        relative_variance += stage_relative_variance;
    }
    (rate, relative_variance)
}

/// Forward flux rate from a measured flux and per-stage trial counts.
///
/// `initial_flux` is `Phi_{A,0}` in inverse time and
/// `initial_flux_standard_error` its standard error, `0.0` for a flux taken
/// as exact. `counts[i]` holds the trials launched from interface `i` and
/// those that reached interface `i + 1`. The rate is
/// `Phi_{A,0} prod_i S_i / N_i`, the product [`forward_flux_rate`] forms, and
/// the stage error is binomial. See the module documentation for the
/// equations and for how this error relates to the cluster error of the
/// dynamics run.
///
/// # Errors
///
/// - [`FluxError::NonFinite`] when the flux or its standard error is NaN or
///   infinite.
/// - [`FluxError::InvalidConfig`] when the flux or its standard error is
///   negative, `counts` is empty, a stage has no trials, or a stage has more
///   successes than trials.
pub fn forward_flux_rate_from_counts(
    initial_flux: f64,
    initial_flux_standard_error: f64,
    counts: &[InterfaceCounts],
) -> Result<FfsCountsEstimate, FluxError> {
    if !initial_flux.is_finite() {
        return Err(FluxError::NonFinite("FFS initial flux"));
    }
    if !initial_flux_standard_error.is_finite() {
        return Err(FluxError::NonFinite("FFS initial flux standard error"));
    }
    if initial_flux < 0.0 || initial_flux_standard_error < 0.0 {
        return Err(FluxError::InvalidConfig(
            "FFS initial flux and its standard error must be non-negative",
        ));
    }
    if counts.is_empty() {
        return Err(FluxError::InvalidConfig(
            "FFS counts must contain at least one stage",
        ));
    }
    if counts.iter().any(|stage| stage.trials == 0) {
        return Err(FluxError::InvalidConfig(
            "FFS counts need at least one trial per stage",
        ));
    }
    if counts.iter().any(|stage| stage.successes > stage.trials) {
        return Err(FluxError::InvalidConfig(
            "FFS counts cannot have more successes than trials",
        ));
    }
    // An exact flux adds nothing, also when the flux itself is zero.
    let flux_relative_variance = if initial_flux_standard_error == 0.0 {
        0.0
    } else {
        (initial_flux_standard_error / initial_flux).powi(2)
    };
    let interface_probabilities: Vec<f64> = counts
        .iter()
        .map(|stage| success_fraction(stage.successes, stage.trials))
        .collect();
    let (rate, log_rate_variance) = compose_rate(
        initial_flux,
        flux_relative_variance,
        interface_probabilities
            .iter()
            .zip(counts)
            .map(|(&probability, stage)| {
                let variance = if probability > 0.0 {
                    (1.0 - probability) / (probability * stage.trials as f64)
                } else {
                    f64::INFINITY
                };
                (probability, variance)
            }),
    );
    let (standard_error, lower, upper) = if log_rate_variance.is_finite() {
        let spread = log_rate_variance.sqrt();
        if rate > 0.0 {
            let ln_rate = rgsafemath_core::ln_certified(rate);
            (
                rate * spread,
                rgsafemath_core::exp_certified(ln_rate - LOG_NORMAL_95 * spread),
                rgsafemath_core::exp_certified(ln_rate + LOG_NORMAL_95 * spread),
            )
        } else {
            (rate * spread, 0.0, f64::INFINITY)
        }
    } else {
        (f64::INFINITY, 0.0, f64::INFINITY)
    };
    Ok(FfsCountsEstimate {
        initial_flux,
        interface_probabilities,
        rate,
        log_rate_variance,
        standard_error,
        lower,
        upper,
    })
}

fn finalize_and_restore<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    initial: EngineSnapshot,
    result: Result<FfsEstimate, FluxError>,
) -> Result<FfsEstimate, FluxError> {
    initial.restore_result(engine, result)
}

/// Run Forward Flux Sampling on `engine` using order parameter `order_param`.
///
/// On both success and failure the positions, velocities, periodic cell,
/// thermostat, and holonomic constraint captured at entry are written back.
/// The stochastic stream is left where the run put it: flux collection and
/// each trial call [`DynamicsEngine::reseed`], and the exit restore has no
/// stream to put back.
///
/// # Errors
///
/// - [`FluxError::InvalidConfig`] when `config.interfaces` has fewer than two
///   strictly increasing levels, `points_per_interface < 2`,
///   `trials_per_interface == 0`, step budgets are zero, `time_step <= 0`, the
///   initial engine state satisfies `order_param(positions) > interfaces[0]`,
///   a flux or trial step budget is exceeded, or a stage records zero
///   successful trials.
/// - [`FluxError::NonFinite`] when an interface level, order-parameter value,
///   or flux estimate is NaN or infinite.
/// - Any [`FluxError`] returned by `engine` during stepping, reseeding, or
///   snapshot restoration.
pub fn forward_flux_rate<E, F>(
    engine: &mut E,
    order_param: F,
    config: &FfsConfig,
) -> Result<FfsEstimate, FluxError>
where
    E: DynamicsEngine + ?Sized,
    F: Fn(ArrayView1<'_, f64>) -> f64,
{
    validate(config)?;
    let interfaces = &config.interfaces;
    let lambda_a = interfaces[0];
    let product_level = interfaces[interfaces.len() - 1];
    let dt = config.time_step;
    let mut rng = StdRng::seed_from_u64(config.seed);

    let initial = EngineSnapshot::capture(engine);
    let initial_point = PhasePoint {
        positions: initial.positions().to_vec(),
        velocities: initial.velocities().to_vec(),
    };
    let run = (|| -> Result<FfsEstimate, FluxError> {
        let start_lambda = order_param(engine.positions());
        if !start_lambda.is_finite() {
            return Err(FluxError::NonFinite("FFS order parameter at initial state"));
        }
        if start_lambda > lambda_a {
            return Err(FluxError::InvalidConfig(
                "FFS initial state must begin in basin A (lambda <= lambda_0)",
            ));
        }

        // Replace the engine stream for flux collection. The exit snapshot
        // does not rewind this reseed.
        engine.reseed(rng.random())?;

        let mut points: Vec<PhasePoint> = Vec::with_capacity(config.points_per_interface);
        let mut intervals: Vec<f64> = Vec::with_capacity(config.points_per_interface);
        let mut armed = true;
        let mut burn_in = config.burn_in_steps;
        let mut since_crossing = 0.0_f64;
        let mut flux_steps = 0_usize;

        while points.len() < config.points_per_interface {
            if flux_steps >= config.max_flux_steps {
                return Err(FluxError::InvalidConfig(
                    "FFS flux budget exceeded before collecting interface points",
                ));
            }
            let _ = engine.step(dt)?;
            flux_steps += 1;
            let counting = burn_in == 0;
            if counting {
                since_crossing += dt;
            } else {
                burn_in -= 1;
            }
            let lambda = order_param(engine.positions());
            if !lambda.is_finite() {
                return Err(FluxError::NonFinite("FFS order parameter during flux run"));
            }
            if lambda <= lambda_a {
                armed = true;
            } else if armed {
                armed = false;
                if counting {
                    intervals.push(since_crossing);
                    since_crossing = 0.0;
                    points.push(capture_point(engine));
                }
            }
            if lambda >= product_level {
                set_point(engine, &initial_point)?;
                armed = true;
            }
        }
        let (initial_flux, initial_flux_se) = flux_from_intervals(&intervals, &config.stats)?;

        let mut stage_probabilities = Vec::with_capacity(interfaces.len() - 1);
        let mut stage_ses = Vec::with_capacity(interfaces.len() - 1);
        let mut stage_counts = Vec::with_capacity(interfaces.len() - 1);
        let mut stage_points = points;

        for stage in 0..(interfaces.len() - 1) {
            if stage_points.len() < 2 {
                return Err(FluxError::InvalidConfig(
                    "FFS stage has fewer than two starting points",
                ));
            }
            let target = interfaces[stage + 1];
            let is_last = stage + 1 == interfaces.len() - 1;
            let mut clusters = vec![TrialCluster::default(); stage_points.len()];
            let mut reached = Vec::new();

            for _ in 0..config.trials_per_interface {
                let index = rng.random_range(0..stage_points.len());
                set_point(engine, &stage_points[index])?;
                // Each trial starts from a fresh seed. The exit snapshot does
                // not rewind this reseed either.
                engine.reseed(rng.random())?;

                let mut trial_steps = 0_usize;
                let mut success = false;
                loop {
                    if trial_steps >= config.max_trial_steps {
                        return Err(FluxError::InvalidConfig(
                            "FFS trial budget exceeded before commitment",
                        ));
                    }
                    let _ = engine.step(dt)?;
                    trial_steps += 1;
                    let lambda = order_param(engine.positions());
                    if !lambda.is_finite() {
                        return Err(FluxError::NonFinite("FFS order parameter during trial"));
                    }
                    if lambda >= target {
                        success = true;
                        if !is_last {
                            reached.push(capture_point(engine));
                        }
                        break;
                    }
                    if lambda <= lambda_a {
                        break;
                    }
                }
                clusters[index].trials += 1;
                if success {
                    clusters[index].successes += 1;
                }
            }

            let (probability, se) = stage_probability(&clusters)?;
            stage_probabilities.push(probability);
            stage_ses.push(se);
            stage_counts.push(InterfaceCounts::new(
                clusters.iter().map(|c| c.successes).sum(),
                clusters.iter().map(|c| c.trials).sum(),
            ));
            stage_points = reached;
        }

        let (rate, relative_variance) = compose_rate(
            initial_flux,
            (initial_flux_se / initial_flux).powi(2),
            stage_probabilities
                .iter()
                .zip(&stage_ses)
                .map(|(&p, &se)| (p, (se / p).powi(2))),
        );
        let standard_error = rate * relative_variance.sqrt();

        Ok(FfsEstimate {
            initial_flux,
            interface_probabilities: stage_probabilities,
            rate,
            standard_error,
            interface_counts: stage_counts,
        })
    })();

    finalize_and_restore(engine, initial, run)
}

#[cfg(test)]
mod tests {
    use super::{
        InterfaceCounts, LOG_NORMAL_95, TrialCluster, compose_rate, flux_from_intervals,
        forward_flux_rate_from_counts, stage_probability,
    };
    use crate::error::FluxError;
    use crate::stats::StatsConfig;

    #[test]
    fn flux_from_intervals_matches_hand_calculation() {
        let intervals = [2.0, 3.0, 5.0];
        let stats = StatsConfig::default().with_batch_size(1);
        let (flux, se) = flux_from_intervals(&intervals, &stats).expect("valid intervals");
        let expected_flux = 3.0 / 10.0;
        let mean = 10.0 / 3.0;
        let variance =
            ((2.0_f64 - mean).powi(2) + (3.0_f64 - mean).powi(2) + (5.0_f64 - mean).powi(2))
                / 2.0_f64;
        let expected_se = expected_flux * variance.sqrt() / (mean * (3.0_f64).sqrt());
        assert!((flux - expected_flux).abs() <= f64::EPSILON);
        assert!((se - expected_se).abs() <= f64::EPSILON);
    }

    #[test]
    fn flux_from_intervals_rejects_less_than_two_crossings() {
        let stats = StatsConfig::default().with_batch_size(1);
        let err = flux_from_intervals(&[1.0], &stats).expect_err("n < 2");
        assert!(
            matches!(err, FluxError::InvalidConfig(msg) if msg.contains("at least two crossings"))
        );
    }

    #[test]
    fn flux_from_intervals_uses_stats_batch_size_for_se() {
        let intervals = [1.0, 2.0, 4.0, 8.0];
        let one = flux_from_intervals(&intervals, &StatsConfig::default().with_batch_size(1))
            .expect("batch 1");
        let two = flux_from_intervals(&intervals, &StatsConfig::default().with_batch_size(2))
            .expect("batch 2");
        assert!((one.0 - two.0).abs() <= f64::EPSILON);
        assert_ne!(one.1.to_bits(), two.1.to_bits());
    }

    #[test]
    fn stage_probability_matches_hand_calculation() {
        let clusters = [
            TrialCluster {
                trials: 2,
                successes: 2,
            },
            TrialCluster {
                trials: 2,
                successes: 0,
            },
        ];
        let (p, se) = stage_probability(&clusters).expect("valid clusters");
        assert!((p - 0.5).abs() <= f64::EPSILON);
        assert!((se - 0.5).abs() <= f64::EPSILON);
    }

    #[test]
    fn flux_from_intervals_rejects_non_finite_and_non_positive_intervals() {
        let stats = StatsConfig::default().with_batch_size(1);
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let err = flux_from_intervals(&[1.0, bad, 2.0], &stats).expect_err("bad interval");
            assert!(
                matches!(err, FluxError::InvalidConfig(msg) if msg.contains("finite and positive")),
                "{bad}"
            );
        }
    }

    #[test]
    fn flux_from_intervals_rejects_non_finite_standard_error_with_finite_flux() {
        // Flat series: se = 0 and mean^2 underflows, so se / mean^2 is NaN
        // while the flux 1 / mean = 1e200 stays finite.
        let stats = StatsConfig::default().with_batch_size(1);
        let err = flux_from_intervals(&[1.0e-200; 4], &stats).expect_err("NaN standard error");
        assert_eq!(err, FluxError::NonFinite("FFS initial flux estimate"));
    }

    #[test]
    fn stage_probability_rejects_zero_successes_among_real_trials() {
        let clusters = [TrialCluster {
            trials: 3,
            successes: 0,
        }; 2];
        let err = stage_probability(&clusters).expect_err("no successes");
        assert!(
            matches!(err, FluxError::InvalidConfig(msg) if msg.contains("at least one successful trial"))
        );
    }
    fn counts(successes: u64, trials: u64) -> InterfaceCounts {
        InterfaceCounts::new(successes, trials)
    }

    #[test]
    fn counts_rate_is_the_flux_times_the_stage_probabilities() {
        // 1e9 per second, then 0.5, 0.4 and 0.25: 1e9 * 0.05 = 5e7.
        let est = forward_flux_rate_from_counts(
            1.0e9,
            0.0,
            &[counts(50, 100), counts(40, 100), counts(25, 100)],
        )
        .expect("valid counts");
        assert!((est.rate - 5.0e7).abs() < 1.0);
        assert_eq!(est.interface_probabilities, vec![0.5, 0.4, 0.25]);
        assert_eq!(est.initial_flux, 1.0e9);
        // (1 - p) / (p N) summed over the three stages.
        let variance = 0.5 / 50.0 + 0.6 / 40.0 + 0.75 / 25.0;
        assert!((est.log_rate_variance - variance).abs() <= 2.0 * f64::EPSILON);
        assert!((est.standard_error - est.rate * variance.sqrt()).abs() < 1e-6);
        let spread = est.log_rate_variance.sqrt();
        assert_eq!(est.lower, (est.rate.ln() - LOG_NORMAL_95 * spread).exp());
        assert_eq!(est.upper, (est.rate.ln() + LOG_NORMAL_95 * spread).exp());
    }

    #[test]
    fn counts_with_every_trial_advancing_return_the_flux() {
        let est = forward_flux_rate_from_counts(7.0e11, 0.0, &[counts(100, 100), counts(100, 100)])
            .expect("valid counts");
        assert_eq!(est.rate, 7.0e11);
        assert_eq!(est.log_rate_variance, 0.0);
        assert_eq!(est.standard_error, 0.0);
        assert!((est.lower - 7.0e11).abs() < 1.0e3);
        assert!((est.upper - 7.0e11).abs() < 1.0e3);
    }

    #[test]
    fn counts_bounds_bracket_the_rate_and_widen_with_fewer_trials() {
        let good = forward_flux_rate_from_counts(1.0e9, 0.0, &[counts(500, 1000)]).expect("good");
        let poor = forward_flux_rate_from_counts(1.0e9, 0.0, &[counts(5, 10)]).expect("poor");
        assert_eq!(good.rate, poor.rate);
        assert!(good.lower < good.rate && good.rate < good.upper);
        assert!(poor.upper / poor.lower > good.upper / good.lower);
    }

    #[test]
    fn counts_with_no_success_give_a_zero_rate_and_open_bounds() {
        let est = forward_flux_rate_from_counts(1.0e9, 0.0, &[counts(0, 100), counts(3, 10)])
            .expect("valid counts");
        assert_eq!(est.rate, 0.0);
        assert!(est.log_rate_variance.is_infinite());
        assert!(est.standard_error.is_infinite());
        assert_eq!(est.lower, 0.0);
        assert!(est.upper.is_infinite());
    }

    #[test]
    fn counts_reject_bad_input() {
        let one = [counts(1, 2)];
        for (flux, error) in [(-1.0, 0.0), (1.0, -1.0)] {
            assert!(matches!(
                forward_flux_rate_from_counts(flux, error, &one),
                Err(FluxError::InvalidConfig(_))
            ));
        }
        for (flux, error) in [(f64::NAN, 0.0), (f64::INFINITY, 0.0), (1.0, f64::NAN)] {
            assert!(matches!(
                forward_flux_rate_from_counts(flux, error, &one),
                Err(FluxError::NonFinite(_))
            ));
        }
        for bad in [&[][..], &[counts(1, 0)][..], &[counts(3, 2)][..]] {
            assert!(matches!(
                forward_flux_rate_from_counts(1.0e9, 0.0, bad),
                Err(FluxError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn a_flux_error_adds_its_relative_variance() {
        let exact = forward_flux_rate_from_counts(2.0, 0.0, &[counts(5, 10)]).expect("exact");
        let noisy = forward_flux_rate_from_counts(2.0, 0.2, &[counts(5, 10)]).expect("noisy");
        assert_eq!(exact.rate, noisy.rate);
        assert!((noisy.log_rate_variance - exact.log_rate_variance - 0.01).abs() < 1e-15);
        // A zero flux taken as exact is a zero rate, not a 0 / 0.
        let none = forward_flux_rate_from_counts(0.0, 0.0, &[counts(5, 10)]).expect("zero flux");
        assert_eq!(none.rate, 0.0);
        assert_eq!(none.standard_error, 0.0);
        assert_eq!((none.lower, none.upper), (0.0, f64::INFINITY));
    }

    /// Ten trials from ten starting points, five of which advance. The
    /// cluster error is `sqrt(p (1 - p) / (N - 1)) = 1 / 6` and the binomial
    /// error of the counts is `sqrt(p (1 - p) / N) = 0.158...`: the same
    /// counts, two error models, a variance ratio of `N / (N - 1) = 10 / 9`.
    #[test]
    fn singleton_clusters_and_counts_differ_by_the_documented_factor() {
        let mut clusters = [TrialCluster {
            trials: 1,
            successes: 0,
        }; 10];
        for cluster in clusters.iter_mut().take(5) {
            cluster.successes = 1;
        }
        let (p, cluster_se) = stage_probability(&clusters).expect("clusters");
        assert_eq!(p, 0.5);
        assert!((cluster_se - 1.0 / 6.0).abs() < 1e-15);
        let est = forward_flux_rate_from_counts(1.0, 0.0, &[counts(5, 10)]).expect("counts");
        assert_eq!(est.interface_probabilities[0], p);
        let binomial_se = p * est.log_rate_variance.sqrt();
        assert!((binomial_se - 0.025_f64.sqrt()).abs() < 1e-15);
        let ratio = (cluster_se / binomial_se).powi(2);
        assert!((ratio - 10.0 / 9.0).abs() < 1e-14, "{ratio}");
    }

    #[test]
    fn compose_rate_multiplies_in_stage_order_and_sums_the_variances() {
        let (rate, variance) = compose_rate(3.0, 0.25, [(0.5, 0.01), (0.2, 0.04)]);
        assert_eq!(rate, 3.0 * 0.5 * 0.2);
        assert_eq!(variance, 0.25 + 0.01 + 0.04);
    }
}
