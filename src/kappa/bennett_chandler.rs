//! Bennett-Chandler reactive-flux transmission coefficient estimator and trajectory shooter.
//!
//! Given `N` reactive-flux trajectories initialized on a dividing surface with
//! normal velocities `v_{n,i}(0)` and side histories `theta_i(t) in {0, 1}`
//! (`1` on the product side, `0` on the reactant side), the Bennett-Chandler
//! correlation ratio is
//!
//! `kappa(t) = < v_n(0) * theta(s(t)) > / < v_n(0) * theta(v_n(0)) >`
//!
//! (Bennett 1977; Chandler 1978). [`estimate_bennett_chandler`] evaluates
//! `kappa(t)` at every recorded step, verifies stationarity of the configured
//! plateau window, and reports the plateau average alongside a block-averaged
//! standard error from [`crate::stats::batch_means`]. No clamping into `[0, 1]`
//! is performed.
//!
//! [`shoot_bennett_chandler`] generates reactive-flux trajectories generically
//! over any [`crate::engine::DynamicsEngine`] from configurations on a
//! [`crate::engine::HyperplaneConstraint`] and passes them to
//! [`estimate_bennett_chandler`]. Each half-trajectory stops once
//! [`KappaConfig::commit_checkpoints`] consecutive checkpoints lie at least
//! [`KappaConfig::commitment_distance`] into the same side, copying that side
//! into every remaining checkpoint of `kappa(t)`. This optimization is disabled
//! by default because a dividing-surface distance alone cannot prove that a
//! trajectory will not return.
//!
//! ## Example
//!
//! ```rust
//! use rgflux::kappa::bennett_chandler::{
//!     BennettChandlerConfig, ReactiveTrajectory, Side, estimate_bennett_chandler,
//! };
//!
//! let trajectories = vec![
//!     ReactiveTrajectory::new(1.4, vec![Side::Product; 16])?,
//!     ReactiveTrajectory::new(-0.9, vec![Side::Reactant; 16])?,
//!     ReactiveTrajectory::new(0.6, vec![Side::Product; 16])?,
//! ];
//! let est = estimate_bennett_chandler(&trajectories, &BennettChandlerConfig::default())?;
//! assert_eq!(est.plateau, 1.0);
//! assert_eq!(est.standard_error, 0.0);
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - Goswami, R. (2025). *Efficient Exploration of Chemical Kinetics*.
//!   arXiv:2510.21368. <https://doi.org/10.48550/arXiv.2510.21368>
//! - Goswami, R., and Jónsson, H. (2026). *Adaptive Pruning for Increased
//!   Robustness and Reduced Computational Overhead in Gaussian Process
//!   Accelerated Saddle Point Searches*. ChemPhysChem, 27, e202500730.
//!   <https://doi.org/10.1002/cphc.202500730>
//! - Bennett, C. H. (1977). *Molecular Dynamics and Transition State Theory:
//!   The Simulation of Infrequent Events*. In *Algorithms for Chemical
//!   Computations*, ACS Symposium Series, 46, 63-97.
//!   <https://doi.org/10.1021/bk-1977-0046.ch004>
//! - Chandler, D. (1978). *Statistical mechanics of isomerization dynamics in
//!   liquids and the transition state approximation*. The Journal of Chemical
//!   Physics, 68, 2959-2970. <https://doi.org/10.1063/1.436049>
//! - Kramers, H. A. (1940). *Brownian motion in a field of force and the
//!   diffusion model of chemical reactions*. Physica, 7, 284-304.
//!   <https://doi.org/10.1016/S0031-8914(40)90098-2>

use ndarray::ArrayView2;

use crate::engine::{DynamicsEngine, HyperplaneConstraint};
use crate::error::FluxError;
use crate::kappa::quench::Endpoint;
use crate::kappa::shooting;
pub use crate::kappa::{DEFAULT_COMMIT_CHECKPOINTS, KappaConfig};
use crate::stats::{
    BatchEstimate, MIN_STATIONARITY_SAMPLES, SERIES_FLAT_TOL, StationarityReport, StatsConfig,
    batch_means, check_stationarity,
};

/// Default start fraction of the trajectory length defining the plateau window.
pub const DEFAULT_PLATEAU_START_FRACTION: f64 = 0.5;

/// Default end fraction of the trajectory length defining the plateau window.
pub const DEFAULT_PLATEAU_END_FRACTION: f64 = 1.0;

/// Default integration steps per shot in [`ShootingConfig`].
pub const DEFAULT_SHOOTING_STEPS: usize = 200;

/// Default integration timestep in [`ShootingConfig`].
pub const DEFAULT_SHOOTING_TIME_STEP: f64 = 0.01;

/// Side of the dividing surface occupied by a trajectory at a given step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Reactant side (`s(t) <= 0`, indicator `theta = 0`).
    Reactant,
    /// Product side (`s(t) > 0`, indicator `theta = 1`).
    Product,
}

impl Side {
    /// Classify a signed reaction coordinate `s = n · x - c` (`s > 0` is [`Self::Product`]).
    #[must_use]
    pub fn from_signed_distance(signed_distance: f64) -> Self {
        if signed_distance > 0.0 {
            Self::Product
        } else {
            Self::Reactant
        }
    }

    /// Classify a signed reaction coordinate `s = n · x - c` into a committed side
    /// (`s < 0` is `Some(Self::Reactant)`, `s > 0` is `Some(Self::Product)`, and
    /// `s == 0` on the dividing surface is `None`).
    #[must_use]
    pub fn committed_from_signed_distance(signed_distance: f64) -> Option<Self> {
        if signed_distance < 0.0 {
            Some(Self::Reactant)
        } else if signed_distance > 0.0 {
            Some(Self::Product)
        } else {
            None
        }
    }

    /// Heaviside indicator `theta(s)` (`1.0` on [`Self::Product`], `0.0` on [`Self::Reactant`]).
    #[must_use]
    pub const fn indicator(self) -> f64 {
        match self {
            Self::Reactant => 0.0,
            Self::Product => 1.0,
        }
    }
}

/// Recorded reactive-flux trajectory launched from the dividing surface.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ReactiveTrajectory {
    /// Initial velocity component normal to the dividing surface, `v_n(0) = n · v(0)`.
    pub initial_normal_velocity: f64,
    /// Dividing-surface side occupied at each recorded post-launch time index `t = 0..T`.
    pub sides: Vec<Side>,
    /// State whose basin holds the last configuration. `None` when it was not
    /// quenched, when the quench did not converge, and when it ended in
    /// neither state.
    pub end_state: Option<Endpoint>,
}

impl ReactiveTrajectory {
    /// Construct a validated [`ReactiveTrajectory`].
    pub fn new(initial_normal_velocity: f64, sides: Vec<Side>) -> Result<Self, FluxError> {
        if !initial_normal_velocity.is_finite() {
            return Err(FluxError::NonFinite(
                "ReactiveTrajectory::initial_normal_velocity",
            ));
        }
        if sides.is_empty() {
            return Err(FluxError::EmptyInput(
                "ReactiveTrajectory::sides must not be empty",
            ));
        }
        Ok(Self {
            initial_normal_velocity,
            sides,
            end_state: None,
        })
    }

    /// Set [`Self::end_state`].
    #[must_use]
    pub fn with_end_state(mut self, end_state: Endpoint) -> Self {
        self.end_state = Some(end_state);
        self
    }
}

/// Configuration for the engine-free Bennett-Chandler plateau estimator.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BennettChandlerConfig {
    /// Inclusive start fraction `[0, 1)` of the trajectory length for the plateau window.
    ///
    /// Default: [`DEFAULT_PLATEAU_START_FRACTION`] (`0.5`).
    pub plateau_start_fraction: f64,
    /// Exclusive end fraction `(0, 1]` of the trajectory length for the plateau window.
    ///
    /// Default: [`DEFAULT_PLATEAU_END_FRACTION`] (`1.0`).
    pub plateau_end_fraction: f64,
    /// Batch-means and stationarity configuration applied to the plateau window.
    ///
    /// Default: [`StatsConfig::default()`].
    pub stats: StatsConfig,
}

impl Default for BennettChandlerConfig {
    fn default() -> Self {
        Self {
            plateau_start_fraction: DEFAULT_PLATEAU_START_FRACTION,
            plateau_end_fraction: DEFAULT_PLATEAU_END_FRACTION,
            stats: StatsConfig::default(),
        }
    }
}

with_setters!(BennettChandlerConfig {
    with_plateau_start_fraction => plateau_start_fraction: val f64,
    with_plateau_end_fraction => plateau_end_fraction: val f64,
    with_stats => stats: val StatsConfig,
});

/// Configuration for shooting reactive-flux trajectories through a [`DynamicsEngine`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ShootingConfig {
    /// Number of integration steps per trajectory (`>= 4`).
    ///
    /// Default: [`DEFAULT_SHOOTING_STEPS`] (`200`).
    pub steps: usize,
    /// Integration timestep `dt > 0`.
    ///
    /// Default: [`DEFAULT_SHOOTING_TIME_STEP`] (`0.01`).
    pub time_step: f64,
    /// Shoot antithetic velocity pairs `(+v, -v)` from each dividing-surface configuration.
    ///
    /// Default: `true`.
    pub antithetic: bool,
    /// Deterministic base PRNG seed.
    ///
    /// Default: `1`.
    pub seed: u64,
    /// Plateau and uncertainty configuration passed to [`estimate_bennett_chandler`].
    ///
    /// Default: [`BennettChandlerConfig::default()`].
    pub estimator: BennettChandlerConfig,
    /// Basin-commitment configuration (`commit_checkpoints <= steps`; `0`
    /// disables early commitment).
    ///
    /// Default: [`KappaConfig::default()`].
    pub kappa: KappaConfig,
}

impl Default for ShootingConfig {
    fn default() -> Self {
        Self {
            steps: DEFAULT_SHOOTING_STEPS,
            time_step: DEFAULT_SHOOTING_TIME_STEP,
            antithetic: true,
            seed: 1,
            estimator: BennettChandlerConfig::default(),
            kappa: KappaConfig::default(),
        }
    }
}

with_setters!(ShootingConfig {
    with_steps => steps: val usize,
    with_time_step => time_step: val f64,
    with_antithetic => antithetic: val bool,
    with_seed => seed: val u64,
    with_estimator => estimator: val BennettChandlerConfig,
    with_kappa => kappa: val KappaConfig,
});

impl ShootingConfig {
    /// Opt into early commitment with an explicit checkpoint count and
    /// minimum absolute signed distance.
    #[must_use]
    pub fn with_early_commitment(
        mut self,
        commit_checkpoints: usize,
        commitment_distance: f64,
    ) -> Self {
        self.kappa.commit_checkpoints = commit_checkpoints;
        self.kappa.commitment_distance = commitment_distance;
        self
    }
}

/// Output of [`estimate_bennett_chandler`] and [`shoot_bennett_chandler`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BennettChandlerEstimate {
    /// Time-dependent reactive-flux correlation `kappa(t)` at each recorded step.
    pub kappa_t: Vec<f64>,
    /// Unclamped mean of `kappa(t)` across [`Self::plateau_window`].
    pub plateau: f64,
    /// Block-averaged standard error of [`Self::plateau`] from [`crate::stats::batch_means`].
    pub standard_error: f64,
    /// Effective trajectory sample size `n_eff` from [`crate::stats::batch_means`].
    pub n_eff: f64,
    /// Half-open index range `(start, end)` of the plateau window in [`Self::kappa_t`].
    pub plateau_window: (usize, usize),
    /// Stationarity report over [`Self::plateau_window`].
    pub stationarity: StationarityReport,
    /// Number of trajectories with `initial_normal_velocity > 0`.
    pub positive_flux_count: usize,
}

fn resolve_plateau_window(
    n_steps: usize,
    config: &BennettChandlerConfig,
) -> Result<(usize, usize), FluxError> {
    if !config.plateau_start_fraction.is_finite() || !config.plateau_end_fraction.is_finite() {
        return Err(FluxError::NonFinite(
            "BennettChandlerConfig plateau fractions",
        ));
    }
    if config.plateau_start_fraction < 0.0
        || config.plateau_end_fraction > 1.0
        || config.plateau_start_fraction >= config.plateau_end_fraction
    {
        return Err(FluxError::InvalidConfig(
            "BennettChandlerConfig requires 0 <= plateau_start_fraction < plateau_end_fraction <= 1",
        ));
    }
    let start = ((n_steps as f64) * config.plateau_start_fraction).floor() as usize;
    let raw_end = ((n_steps as f64) * config.plateau_end_fraction).ceil() as usize;
    let end = if raw_end > n_steps { n_steps } else { raw_end };
    if end <= start || end - start < MIN_STATIONARITY_SAMPLES {
        return Err(FluxError::InvalidConfig(
            "BennettChandlerConfig plateau window must span at least 4 steps",
        ));
    }
    Ok((start, end))
}

/// Estimate `kappa(t)` and its stationary plateau with block-averaged uncertainty from
/// recorded dividing-surface trajectories.
///
/// # Errors
///
/// - [`FluxError::EmptyInput`] when `trajectories` or any trajectory's side history is empty.
/// - [`FluxError::NoPositiveFlux`] when no trajectory has `initial_normal_velocity > 0`.
/// - [`FluxError::NonStationaryPlateau`] when `kappa(t)` exhibits statistically significant
///   drift across the plateau window.
pub fn estimate_bennett_chandler(
    trajectories: &[ReactiveTrajectory],
    config: &BennettChandlerConfig,
) -> Result<BennettChandlerEstimate, FluxError> {
    // Two consecutive trajectories can be the halves of an antithetic pair.
    estimate_flux_ratio(trajectories, config, 2)
}

/// [`estimate_bennett_chandler`] for trajectories in groups of `group`, which
/// no error block divides.
pub(super) fn estimate_flux_ratio(
    trajectories: &[ReactiveTrajectory],
    config: &BennettChandlerConfig,
    group: usize,
) -> Result<BennettChandlerEstimate, FluxError> {
    if trajectories.is_empty() {
        return Err(FluxError::EmptyInput(
            "no reactive-flux trajectories supplied",
        ));
    }

    let n_steps = trajectories[0].sides.len();
    if n_steps == 0 {
        return Err(FluxError::EmptyInput(
            "ReactiveTrajectory::sides must not be empty",
        ));
    }

    let mut pos_flux_sum = 0.0_f64;
    let mut positive_flux_count = 0_usize;
    for traj in trajectories {
        if !traj.initial_normal_velocity.is_finite() {
            return Err(FluxError::NonFinite(
                "ReactiveTrajectory::initial_normal_velocity",
            ));
        }
        if traj.sides.len() != n_steps {
            return Err(FluxError::Shape {
                expected: n_steps,
                got: traj.sides.len(),
                context: "ReactiveTrajectory::sides length",
            });
        }
        if traj.initial_normal_velocity > 0.0 {
            pos_flux_sum += traj.initial_normal_velocity;
            positive_flux_count += 1;
        }
    }

    if positive_flux_count == 0 || pos_flux_sum <= f64::MIN_POSITIVE {
        return Err(FluxError::NoPositiveFlux);
    }

    let (win_start, win_end) = resolve_plateau_window(n_steps, config)?;
    let win_len = win_end - win_start;

    let mut kappa_t = Vec::with_capacity(n_steps);
    for t in 0..n_steps {
        let mut numer = 0.0_f64;
        for traj in trajectories {
            numer += traj.initial_normal_velocity * traj.sides[t].indicator();
        }
        kappa_t.push(numer / pos_flux_sum);
    }

    let plateau_slice = &kappa_t[win_start..win_end];
    let raw_time_stat = check_stationarity(plateau_slice, &config.stats)?;

    // Combine temporal sub-window SE with the paired trajectory-ensemble SE of the
    // early-minus-late shift by the law of total variance.
    let n_traj = trajectories.len();
    let raw_first = ((win_len as f64) * config.stats.stationarity_first_fraction).floor() as usize;
    let n_first = if raw_first < 2 { 2 } else { raw_first };
    let raw_second = ((win_len as f64) * config.stats.stationarity_last_fraction).floor() as usize;
    let max_second = win_len - n_first;
    let n_second = if raw_second < 2 {
        2
    } else if raw_second > max_second {
        max_second
    } else {
        raw_second
    };

    let mut paired_shifts = Vec::with_capacity(n_traj);
    for traj in trajectories {
        let early_avg = traj.sides[win_start..(win_start + n_first)]
            .iter()
            .map(|s| s.indicator())
            .sum::<f64>()
            / (n_first as f64);
        let late_avg = traj.sides[(win_end - n_second)..win_end]
            .iter()
            .map(|s| s.indicator())
            .sum::<f64>()
            / (n_second as f64);
        let delta_i =
            (n_traj as f64) * traj.initial_normal_velocity * (early_avg - late_avg) / pos_flux_sum;
        paired_shifts.push(delta_i);
    }
    let sub_cfg = StatsConfig::default()
        .with_min_batches(config.stats.min_batches)
        .with_require_resolved_correlation(false);
    let shift_est = batch_means(&paired_shifts, &sub_cfg)?;

    let plateau = plateau_slice.iter().copied().sum::<f64>() / (win_len as f64);
    let scale = 1.0 + plateau.abs();
    let diff = (raw_time_stat.first_mean - raw_time_stat.second_mean).abs();

    let first_time_se = batch_means(&plateau_slice[..n_first], &sub_cfg)?.standard_error;
    let second_time_se =
        batch_means(&plateau_slice[(win_len - n_second)..], &sub_cfg)?.standard_error;
    let total_se = rgsafemath_core::hypot_certified(
        rgsafemath_core::hypot_certified(first_time_se, second_time_se),
        shift_est.standard_error,
    );

    let z_score = if diff <= SERIES_FLAT_TOL * scale {
        0.0
    } else if total_se <= SERIES_FLAT_TOL * scale {
        f64::INFINITY
    } else {
        diff / total_se
    };
    let is_stationary = z_score <= config.stats.max_z_score;
    let stationarity = StationarityReport {
        is_stationary,
        z_score,
        max_z_score: config.stats.max_z_score,
        drift_slope: raw_time_stat.drift_slope,
        first_mean: raw_time_stat.first_mean,
        second_mean: raw_time_stat.second_mean,
    };

    if !stationarity.is_stationary {
        return Err(FluxError::NonStationaryPlateau {
            z_score: stationarity.z_score,
            max_z_score: stationarity.max_z_score,
            drift_slope: stationarity.drift_slope,
        });
    }

    let terms = trajectories.iter().map(|traj| {
        let theta_bar = traj.sides[win_start..win_end]
            .iter()
            .map(|s| s.indicator())
            .sum::<f64>()
            / (win_len as f64);
        let pos_ind = if traj.initial_normal_velocity > 0.0 {
            1.0
        } else {
            0.0
        };
        (traj.initial_normal_velocity, theta_bar, pos_ind)
    });
    let batch_est = ratio_error(plateau, pos_flux_sum, terms, group, &config.stats)?;

    Ok(BennettChandlerEstimate {
        kappa_t,
        plateau,
        standard_error: batch_est.standard_error,
        n_eff: batch_est.n_eff,
        plateau_window: (win_start, win_end),
        stationarity,
        positive_flux_count,
    })
}

/// Block-averaged error of `ratio = sum_i(w_i s_i) / sum_i(w_i p_i)` from the
/// terms `(w_i, s_i, p_i)` in the order they were sampled, with `total` the
/// denominator.
///
/// The blocks average the linearized ratio. Its mean is `ratio`, and its
/// fluctuations hold the covariance of numerator and denominator. Unless
/// [`StatsConfig::batch_size`] is set, the width of a block is a multiple of
/// `group`, so terms that belong together stay together.
pub(super) fn ratio_error(
    ratio: f64,
    total: f64,
    terms: impl ExactSizeIterator<Item = (f64, f64, f64)>,
    group: usize,
    stats: &StatsConfig,
) -> Result<BatchEstimate, FluxError> {
    let n = terms.len();
    let linearized: Vec<f64> = terms
        .map(|(weight, score, counted)| {
            ratio + (n as f64) * weight * (score - ratio * counted) / total
        })
        .collect();
    if group > 1 && stats.batch_size.is_none() && n >= 2 * group {
        let width = batch_means(&linearized, stats)?
            .batch_size
            .next_multiple_of(group);
        if n / width >= 2 {
            return batch_means(&linearized, &stats.clone().with_batch_size(width));
        }
    }
    batch_means(&linearized, stats)
}

/// Shoot reactive-flux trajectories from `initial_positions` on `dividing_surface`
/// using any [`DynamicsEngine`].
///
/// Early commitment is disabled by default. When explicitly enabled, each
/// half-trajectory ends once [`KappaConfig::commit_checkpoints`] consecutive
/// checkpoints are at least [`KappaConfig::commitment_distance`] into the same
/// side, copying that side into every remaining checkpoint up to
/// [`ShootingConfig::steps`].
///
/// This optimization is safe only when the distance identifies a thermalized
/// basin and the checkpoint window exceeds its relevant recrossing time. It can
/// otherwise hide a later return and bias the transmission coefficient.
///
/// Clears any active hyperplane constraint on `engine` for the free-flight shots
/// and restores it before returning.
///
/// # Errors
///
/// - [`FluxError::EmptyInput`] when `initial_positions` has zero rows.
/// - [`FluxError::Shape`] when `initial_positions.ncols()` or `dividing_surface.normal.len()`
///   differs from `engine.dof()`.
/// - [`FluxError::InvalidConfig`] when `dividing_surface` is not a unit plane,
///   `config.steps < 4`, `config.time_step <= 0` or non-finite,
///   `config.kappa.commit_checkpoints > config.steps`, early commitment is
///   enabled with a non-positive `config.kappa.commitment_distance`, or early
///   commitment is disabled with a negative `config.kappa.commitment_distance`.
/// - [`FluxError::NonFinite`] when `initial_positions` contains non-finite
///   values or `config.kappa.commitment_distance` is non-finite.
/// - Any [`FluxError`] propagated by `engine`.
pub fn shoot_reactive_trajectories<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
) -> Result<Vec<ReactiveTrajectory>, FluxError> {
    shooting::trajectories(engine, dividing_surface, initial_positions, config, |_| {
        Ok(None)
    })
}

/// Shoot reactive-flux trajectories through `engine` and compute the
/// Bennett-Chandler transmission coefficient estimate.
pub fn shoot_bennett_chandler<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
) -> Result<BennettChandlerEstimate, FluxError> {
    let trajectories =
        shoot_reactive_trajectories(engine, dividing_surface, initial_positions, config)?;
    estimate_bennett_chandler(&trajectories, &config.estimator)
}
