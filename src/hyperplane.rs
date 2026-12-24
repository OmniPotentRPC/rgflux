//! Constrained hyperplane sampling, mean force, torque, and control variates.
//!
//! Samples configurations restricted to a hyperplane `sigma(x) = n · x - c = 0`
//! through [`crate::engine::DynamicsEngine`] to estimate the hyperplane
//! free-energy derivative `dA/dc = <lambda>_c` and collect dividing-surface
//! configurations for reactive-flux shooting or free-energy integration.
//! [`plane_gradient`] takes the retained configurations and their gradients
//! to the full derivative of the free energy, with the offset and with the
//! orientation of the plane, and to the in-plane virial that checks the
//! sampling. Zero-variance control variates cut the noise of both derivatives.
//!
//! ## Theory
//!
//! For a unit normal `n` (`||n||_2 = 1`) and scalar offset `c`, the hyperplane
//! `sigma(x) = n · x - c = 0` carries the canonical constrained free energy
//! `A(c) = -k_B T ln int delta(n · x - c) exp(-V(x) / k_B T) dx`. Under mass
//! matrix `M = diag(m_i)` with inverse-mass metric norm
//! `z = n^T M^-1 n = sum_i n_i^2 / m_i`, the holonomic Lagrange multiplier
//! enforcing `sigma(x) = 0` and `n · v = 0` is (Sprik and Ciccotti 1998)
//!
//! `lambda(x) = -(n^T M^-1 F(x)) / (n^T M^-1 n) = (n^T M^-1 grad V(x)) / (n^T M^-1 n)`,
//!
//! whose constrained canonical average equals `dA/dc = <lambda>_c` because
//! `||grad sigma||_{M^-1} = sqrt(z)` is constant across the flat hyperplane.
//! [`sample_hyperplane`] discards `burn_in_steps`, records `lambda` over
//! `sample_steps` steps, and computes its mean and block-averaged standard
//! error via [`crate::stats::batch_means`], while retaining configurations
//! every `retention_stride` steps.
//!
//! The free energy depends on the orientation of the plane as well. Turning
//! `n` toward an in-plane unit vector `t` about a point `p` of the plane
//! changes it at the rate (Jóhannesson and Jónsson 2001)
//!
//! `t · dA/dn = -<(n · grad V) t · (x - p)>_c`,
//!
//! next to `dA/dc = <n · grad V>_c` for the offset. `lambda` differs from
//! `n · grad V` by an in-plane component of the gradient, which averages to
//! zero, so the two give one `dA/dc`. Their torques differ by
//! `k_B T (t · M^-1 n) / z`: with `lambda` the average is the tilt derivative
//! of `A - (k_B T / 2) ln z`, the free energy behind the transition-state
//! rate, which holds the mean speed `sqrt(z)` across the plane as well.
//!
//! In the plane the density decays at infinity, so a smooth in-plane field
//! `phi` satisfies `<phi · P grad V>_c = k_B T <div phi>_c`, with `P` the
//! projector onto the `d` free directions of the plane. [`plane_gradient`]
//! uses that identity twice.
//!
//! - `phi = x - p` gives the virial `<(P grad V) · (x - p)>_c = d k_B T`. A
//!   departure flags a run that has not equilibrated, or a time step whose
//!   bias shows.
//! - A linear model of the plane, `n · grad V ~ u + h · r` and
//!   `r ~ B P grad V` for the arm `r` from a reference point, gives fields
//!   whose average is known and whose fluctuation follows that of the two
//!   derivatives. Subtracting them leaves the mean alone and takes the
//!   variance away as far as the model holds, all of it on a harmonic plane
//!   (Assaraf and Caffarel 1999; Mira, Solgi and Imparato 2013).
//!   [`crate::ohtst::GradientRegression`] fits the model to the gradients by
//!   cross-fitted ridge regression, so it needs no Hessian, and a run too
//!   short to support a fit keeps the plain averages (South, Oates, Mira and
//!   Drovandi 2023).
//!
//! ## Assumptions
//!
//! - The hyperplane normal `n` has unit Euclidean norm (`||n||_2 = 1` within
//!   [`crate::engine::UNIT_NORMAL_TOL`]) and length matching `engine.dof()`.
//! - The constrained Markov chain reaches stationarity within `burn_in_steps`
//!   at positive thermal energy `k_B * T` under a supported canonical
//!   thermostat. White noise requires `gamma > 0`; a supported colored-noise
//!   thermostat may sample canonically with `gamma == 0`. NVE dynamics
//!   samples an energy shell and returns [`crate::FluxError::InvalidConfig`].
//! - Every constrained [`crate::engine::DynamicsEngine::step`] call, including
//!   burn-in, populates [`crate::engine::StepReport::constraint_force`] with a
//!   finite `Some(lambda)`.
//! - [`plane_gradient`] needs unwrapped configurations, a potential that
//!   confines every direction of the plane it is not told to leave out, no
//!   hard wall in the plane, and no rigid constraints.
//!
//! ## Units
//!
//! - `plane.normal` is dimensionless; `plane.offset` has engine length unit `[L]`.
//! - `time_step` has engine time unit `[T]`.
//! - `mean_force` and `standard_error` have force units `[E] / [L]` (energy per
//!   unit offset along `n`, e.g. `eV / Angstrom` or reduced units).
//! - `configurations` has shape `(n_retained, dof)` in `[L]`; `gradients` has
//!   the same shape in `[E] / [L]`.
//! - The tilt derivative and the virial of [`plane_gradient`] are energies, the
//!   first per radian.
//!
//! ## Engine wiring
//!
//! [`sample_hyperplane`] accepts `&mut E` for any `E: DynamicsEngine + ?Sized`.
//! Before mutating engine state, it captures an internal `EngineSnapshot`
//! (`positions`, `velocities`, `cell`, `thermostat`, and `constraint`), runs
//! `engine.reseed(config.seed)`, installs `Some(plane.clone())` via
//! `engine.set_constraint`, draws tangent-projected Maxwell-Boltzmann velocities
//! via `engine.shoot_velocities(config.seed)`, integrates `burn_in_steps` +
//! `sample_steps` steps of duration `config.time_step`, and restores the five
//! captured state fields before returning (whether sampling succeeded or failed).
//!
//! - [`crate::engine::native::NativeEngine`]: enforces `sigma(x) = 0` with
//!   two-pass linear SHAKE position projection and RATTLE tangent velocity
//!   projection in the mass metric over any [`crate::engine::ForceSurface`]
//!   ([`rgsaddle::PointSurface`], [`crate::engine::EindirSurface`], or
//!   `engine::rgpot::RgpotSurface`).
//! - `engine::lammpc::LammpcEngine` (feature `lammpc`): drives constrained
//!   Langevin or zero-friction projected velocity-Verlet steps through
//!   `lammpc_session_md_*` in LAMMPS `metal` units and evaluates the
//!   mass-weighted multiplier `lambda` from `lammpc_session_calculate_result`.
//! - `engine::md_session::MdSessionEngine` (feature `rgpot-session`): hands the
//!   plane to a session of `rgpot_core::md_session`, which solves it together
//!   with its own rigid constraints and reports the multiplier and the metric
//!   of each step.
//!
//! ## Example
//!
//! ```rust
//! use ndarray::{Array1, ArrayView1};
//! use rgflux::engine::native::{NativeConfig, NativeEngine};
//! use rgflux::engine::{DynamicsEngine, HyperplaneConstraint, ThermostatConfig};
//! use rgflux::hyperplane::{HyperplaneConfig, sample_hyperplane};
//!
//! struct Harmonic2D;
//! impl rgsaddle::PointSurface for Harmonic2D {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
//!         Ok((
//!             0.5 * (x[0] * x[0] + 2.0 * x[1] * x[1]),
//!             Array1::from_vec(vec![x[0], 2.0 * x[1]]),
//!         ))
//!     }
//! }
//!
//! let cfg = NativeConfig::default()
//!     .with_masses(Array1::from_vec(vec![1.0, 1.0]))
//!     .with_thermostat(ThermostatConfig::default().with_gamma(1.5).with_temperature(0.2))
//!     .with_seed(11);
//! let mut engine = NativeEngine::new(Harmonic2D, cfg)?;
//! engine.set_positions(Array1::from_vec(vec![0.4, 0.0]).view())?;
//!
//! let plane = HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0, 0.0]).view(), 0.4)?;
//! let hp_cfg = HyperplaneConfig::default()
//!     .with_burn_in_steps(50)
//!     .with_sample_steps(200)
//!     .with_retention_stride(20)
//!     .with_time_step(0.01)
//!     .with_seed(11);
//! let sample = sample_hyperplane(&mut engine, &plane, &hp_cfg)?;
//! assert!((sample.mean_force - 0.4).abs() < 1e-12);
//! assert_eq!(sample.configurations.dim(), (10, 2));
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! With the gradients retained as well, [`plane_gradient`] adds the tilt. The
//! plane `x = c` of `V = x^2 + 0.6 x y + y^2 / 2` has `dA/dc = 1.64 c`, and
//! turning it toward `y` about its foot on the origin changes `A` at the rate
//! `0.984 c^2 - 0.6 k_B T`. The surface is harmonic, so the control variates
//! leave nothing but roundoff and the smallest ridge.
//!
//! ```rust
//! use ndarray::{Array1, ArrayView1, array};
//! use rgflux::engine::native::{NativeConfig, NativeEngine};
//! use rgflux::engine::{HyperplaneConstraint, ThermostatConfig};
//! use rgflux::hyperplane::{
//!     HyperplaneConfig, PlaneGradientConfig, plane_gradient, sample_hyperplane,
//! };
//!
//! struct Coupled;
//! impl rgsaddle::PointSurface for Coupled {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
//!         let gradient = array![2.0 * x[0] + 0.6 * x[1], 0.6 * x[0] + x[1]];
//!         Ok((0.5 * x.dot(&gradient), gradient))
//!     }
//! }
//!
//! let (c, kbt) = (0.4, 0.2);
//! let engine = NativeConfig::default()
//!     .with_masses(array![1.0, 4.0])
//!     .with_thermostat(ThermostatConfig::default().with_temperature(kbt));
//! let mut engine = NativeEngine::new(Coupled, engine)?;
//! let plane = HyperplaneConstraint::from_direction(array![1.0, 0.0].view(), c)?;
//! let config = HyperplaneConfig::default()
//!     .with_time_step(0.1)
//!     .with_retain_gradients(true);
//! let sample = sample_hyperplane(&mut engine, &plane, &config)?;
//!
//! let gradients = sample.gradients.as_ref().expect("retained above");
//! let derivative = plane_gradient(
//!     &plane,
//!     sample.configurations.view(),
//!     gradients.view(),
//!     kbt,
//!     &PlaneGradientConfig::default(),
//! )?;
//! assert!((-derivative.normal_force - 1.64 * c).abs() < 1e-6);
//! assert!((derivative.grad_normal[1] - (0.984 * c * c - 0.6 * kbt)).abs() < 1e-6);
//! assert!((derivative.virial - kbt).abs() < 4.0 * derivative.virial_error);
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
//! - Jóhannesson, G. H., and Jónsson, H. (2001). *Optimization of hyperplanar
//!   transition states*. The Journal of Chemical Physics, 115, 9644-9656.
//!   <https://doi.org/10.1063/1.1415499>
//! - Bligaard, T., and Jónsson, H. (2005). *Optimization of hyperplanar
//!   transition states: Application to 2D test problems*. Computer Physics
//!   Communications, 169, 284-288. <https://doi.org/10.1016/j.cpc.2005.03.064>
//! - Sprik, M., and Ciccotti, G. (1998). *Free energy from constrained
//!   molecular dynamics*. The Journal of Chemical Physics, 109, 7737-7744.
//!   <https://doi.org/10.1063/1.477419>
//! - Leimkuhler, B., and Matthews, C. (2012). *Rational Construction of
//!   Stochastic Numerical Methods for Molecular Sampling*. Applied Mathematics
//!   Research eXpress. <https://doi.org/10.1093/amrx/abs010>
//! - Leimkuhler, B., and Matthews, C. (2016). *Efficient molecular dynamics
//!   using geodesic integration and solvent-solute splitting*. Proceedings of
//!   the Royal Society A, 472, 20160138. <https://doi.org/10.1098/rspa.2016.0138>
//! - Assaraf, R., and Caffarel, M. (1999). *Zero-Variance Principle for Monte
//!   Carlo Algorithms*. Physical Review Letters, 83, 4682-4685.
//!   <https://doi.org/10.1103/PhysRevLett.83.4682>
//! - Mira, A., Solgi, R., and Imparato, D. (2013). *Zero variance Markov chain
//!   Monte Carlo for Bayesian estimators*. Statistics and Computing, 23,
//!   653-662. <https://doi.org/10.1007/s11222-012-9344-6>
//! - South, L. F., Oates, C. J., Mira, A., and Drovandi, C. (2023).
//!   *Regularized Zero-Variance Control Variates*. Bayesian Analysis, 18,
//!   865-888. <https://doi.org/10.1214/22-BA1328>

pub use crate::engine::HyperplaneConstraint;

use ndarray::{Array1, Array2, ArrayView2};
use rgsaddle::SaddleError;
use rgsaddle::projector::{
    Hyperplane, HyperplaneEnsemble, HyperplaneObservation, orthonormal_rows,
};

use crate::engine::{DynamicsEngine, EngineSnapshot, StepReport, validate_finite_slice};
use crate::error::FluxError;
use crate::ohtst::{
    GradientRegression, LangevinConfig, PlaneSample, estimate_engine_plane, normal_is_free,
};
use crate::stats::{StatsConfig, batch_means};

/// Largest `|n · x - c| / (1 + |c| + ||x||_2)` of a configuration that
/// [`plane_gradient`] reads as lying on the plane. It leaves room for an
/// engine that keeps its positions in single precision, and none for a
/// coordinate wrapped across a periodic cell.
const ON_PLANE_TOL: f64 = 1.0e-6;

/// Configuration for sampling free-energy gradients and configurations on a hyperplane.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HyperplaneConfig {
    /// Equilibration steps discarded before recording observables.
    ///
    /// Default: `500`.
    pub burn_in_steps: usize,
    /// Production steps integrated on the hyperplane (`>= 2`).
    ///
    /// Default: `40_000`. At the default step, the coupled harmonic of the
    /// module example is refused with [`FluxError::UnresolvedCorrelation`] for
    /// each of 30 seeds after `4_000` steps, and for one of them after
    /// `20_000`. `40_000` steps are enough for all 30.
    pub sample_steps: usize,
    /// Steps between retained dividing-surface configurations (`>= 1`).
    ///
    /// Default: `10`.
    pub retention_stride: usize,
    /// Integration timestep `dt > 0`.
    ///
    /// Default: `0.005`.
    pub time_step: f64,
    /// Deterministic PRNG seed.
    ///
    /// Default: `1`.
    pub seed: u64,
    /// Batch-means and stationarity controls for the sampled mean force.
    ///
    /// Default: [`StatsConfig::default()`].
    pub stats: StatsConfig,
    /// Keep the potential gradient at every retained configuration as well,
    /// for [`plane_gradient`]. An engine that does not hold the forces of its
    /// last step evaluates them again for each one.
    ///
    /// Default: `false`.
    pub retain_gradients: bool,
}

impl Default for HyperplaneConfig {
    fn default() -> Self {
        Self {
            burn_in_steps: 500,
            sample_steps: 40_000,
            retention_stride: 10,
            time_step: 0.005,
            seed: 1,
            stats: StatsConfig::default(),
            retain_gradients: false,
        }
    }
}

with_setters!(HyperplaneConfig {
    with_burn_in_steps => burn_in_steps: val usize,
    with_sample_steps => sample_steps: val usize,
    with_retention_stride => retention_stride: val usize,
    with_time_step => time_step: val f64,
    with_seed => seed: val u64,
    with_stats => stats: val StatsConfig,
    with_retain_gradients => retain_gradients: val bool,
});

/// Summary of a constrained hyperplane sampling trajectory.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HyperplaneSample {
    /// Sampled hyperplane definition.
    pub plane: HyperplaneConstraint,
    /// Mean holonomic constraint force `<Z^(-1/2) lambda> / <Z^(-1/2)>` when
    /// `StepReport::constraint_metric` is reported, or `<lambda>` otherwise.
    pub mean_force: f64,
    /// Block-averaged standard error of [`Self::mean_force`].
    pub standard_error: f64,
    /// Mean rigid-constraint metric weight `<Z^(-1/2)>` when the engine
    /// reports [`crate::engine::StepReport::constraint_metric`], or `None`.
    pub metric_weight_mean: Option<f64>,
    /// Retained configurations on the hyperplane (`(n_retained, dof)`).
    pub configurations: Array2<f64>,
    /// `grad V` at each row of [`Self::configurations`], when
    /// [`HyperplaneConfig::retain_gradients`] asks for it.
    pub gradients: Option<Array2<f64>>,
}

/// Settings of [`plane_gradient`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PlaneGradientConfig {
    /// The point `p` the plane turns about. Only its part in the plane
    /// counts. `None` takes the foot `c n` of the perpendicular from the
    /// origin, which makes the tilt `dA/dn` at a fixed offset.
    ///
    /// Default: `None`.
    pub pivot: Option<Array1<f64>>,
    /// Directions without a restoring force, one per row, such as the rigid
    /// translations of a periodic system. They have to be orthogonal to the
    /// normal, and every average leaves them out.
    ///
    /// Default: `None`.
    pub excluded: Option<Array2<f64>>,
    /// Most blocks for the standard errors (`>= 2`). A block is at least
    /// twice the integrated autocorrelation time.
    ///
    /// Default: `20`.
    pub blocks: usize,
    /// Control variates for both derivatives. `None` gives the plain
    /// averages.
    ///
    /// Default: [`GradientRegression::default()`].
    pub regression: Option<GradientRegression>,
}

impl Default for PlaneGradientConfig {
    fn default() -> Self {
        Self {
            pivot: None,
            excluded: None,
            blocks: 20,
            regression: Some(GradientRegression::default()),
        }
    }
}

with_setters!(PlaneGradientConfig {
    with_pivot => pivot: opt Array1<f64>,
    with_excluded => excluded: opt Array2<f64>,
    with_blocks => blocks: val usize,
    with_regression => regression: opt GradientRegression,
});

fn constraint_multiplier(report: &StepReport) -> Result<f64, FluxError> {
    let lambda = report.constraint_force.ok_or(FluxError::InvalidConfig(
        "DynamicsEngine::step must report constraint_force when constrained",
    ))?;
    if !lambda.is_finite() {
        return Err(FluxError::NonFinite("hyperplane constraint force"));
    }
    Ok(lambda)
}

fn constraint_metric_weight(report: &StepReport) -> Result<Option<f64>, FluxError> {
    let Some(metric) = report.constraint_metric else {
        return Ok(None);
    };
    if !metric.is_finite() || metric <= 0.0 {
        return Err(FluxError::NonFinite("hyperplane constraint metric"));
    }
    let weight = metric.recip().sqrt();
    if !weight.is_finite() || weight <= 0.0 {
        return Err(FluxError::NonFinite("hyperplane constraint metric"));
    }
    Ok(Some(weight))
}

/// Sample a hyperplane through `engine`.
///
/// # Errors
///
/// - [`FluxError::InvalidConfig`] when `retention_stride == 0`, `sample_steps < 2`,
///   `time_step <= 0` or non-finite, the engine thermostat does not provide
///   canonical sampling (including white noise with `gamma == 0`) or has
///   invalid parameters,
///   [`crate::engine::StepReport::constraint_force`] is `None` on a burn-in
///   or production step, or [`HyperplaneConfig::retain_gradients`] meets an
///   engine that reports [`crate::engine::StepReport::constraint_metric`]:
///   its rigid constraints break the identities behind [`plane_gradient`].
/// - [`FluxError::Shape`] when `plane.normal.len() != engine.dof()`.
/// - [`FluxError::NonFinite`] when a sampled constraint force or a retained
///   gradient is NaN or infinite.
/// - Any [`FluxError`] propagated by `engine` during setup, stepping, or snapshot
///   restoration.
pub fn sample_hyperplane<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    plane: &HyperplaneConstraint,
    config: &HyperplaneConfig,
) -> Result<HyperplaneSample, FluxError> {
    if config.retention_stride == 0 {
        return Err(FluxError::InvalidConfig(
            "HyperplaneConfig::retention_stride must be at least 1",
        ));
    }
    if config.sample_steps < 2 {
        return Err(FluxError::InvalidConfig(
            "HyperplaneConfig::sample_steps must be at least 2",
        ));
    }
    if !config.time_step.is_finite() || config.time_step <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "HyperplaneConfig::time_step must be finite and positive",
        ));
    }
    if plane.normal.len() != engine.dof() {
        return Err(FluxError::Shape {
            expected: engine.dof(),
            got: plane.normal.len(),
            context: "hyperplane dimension",
        });
    }

    engine.thermostat().require_canonical_sampling()?;

    let snapshot = EngineSnapshot::capture(engine);

    let result = (|| -> Result<HyperplaneSample, FluxError> {
        engine.reseed(config.seed)?;
        engine.set_constraint(Some(plane.clone()))?;
        engine.shoot_velocities(config.seed)?;

        for _ in 0..config.burn_in_steps {
            let report = engine.step(config.time_step)?;
            constraint_multiplier(&report)?;
            constraint_metric_weight(&report)?;
        }

        let mut force_series = Vec::with_capacity(config.sample_steps);
        let mut metric_weights: Option<Vec<f64>> = None;
        let mut retained_flat = Vec::new();
        let mut gradient_flat = Vec::new();
        let mut retained_count = 0_usize;
        for step_idx in 0..config.sample_steps {
            let report = engine.step(config.time_step)?;
            force_series.push(constraint_multiplier(&report)?);
            let step_weight = constraint_metric_weight(&report)?;
            if config.retain_gradients && step_weight.is_some() {
                return Err(FluxError::InvalidConfig(
                    "HyperplaneConfig::retain_gradients needs an engine without rigid constraints",
                ));
            }
            if step_idx == 0 {
                if let Some(weight) = step_weight {
                    let mut weights = Vec::with_capacity(config.sample_steps);
                    weights.push(weight);
                    metric_weights = Some(weights);
                }
            } else {
                match (&mut metric_weights, step_weight) {
                    (Some(weights), Some(weight)) => weights.push(weight),
                    (None, None) => {}
                    _ => {
                        return Err(FluxError::InvalidConfig(
                            "hyperplane constraint metric reporting must be consistent across steps",
                        ));
                    }
                }
            }

            if step_idx % config.retention_stride == 0 {
                retained_flat.extend(engine.positions().iter().copied());
                retained_count += 1;
                if config.retain_gradients {
                    let (_, forces) = engine.energy_and_forces()?;
                    validate_finite_slice(forces.view(), "hyperplane gradients")?;
                    gradient_flat.extend(forces.iter().map(|force| -force));
                }
            }
        }

        let (estimate, metric_weight_mean) = if let Some(weights) = metric_weights {
            let weight_sum: f64 = weights.iter().sum();
            let weight_mean = weight_sum / (weights.len() as f64);
            let weighted_sum: f64 = force_series
                .iter()
                .zip(weights.iter())
                .map(|(&force, &weight)| force * weight)
                .sum();
            let ratio_mean = weighted_sum / weight_sum;
            if !weight_mean.is_finite() || weight_mean <= 0.0 || !ratio_mean.is_finite() {
                return Err(FluxError::NonFinite("hyperplane metric-weighted force"));
            }
            let linearized: Vec<f64> = force_series
                .iter()
                .zip(weights.iter())
                .map(|(&force, &weight)| ratio_mean + (weight / weight_mean) * (force - ratio_mean))
                .collect();
            (batch_means(&linearized, &config.stats)?, Some(weight_mean))
        } else {
            (batch_means(&force_series, &config.stats)?, None)
        };
        let rows = |flat| {
            Array2::from_shape_vec((retained_count, engine.dof()), flat)
                .map_err(|_| FluxError::InvalidConfig("failed to reshape retained configurations"))
        };
        Ok(HyperplaneSample {
            plane: plane.clone(),
            mean_force: estimate.mean,
            standard_error: estimate.standard_error,
            metric_weight_mean,
            configurations: rows(retained_flat)?,
            gradients: config
                .retain_gradients
                .then(|| rows(gradient_flat))
                .transpose()?,
        })
    })();

    snapshot.restore_result(engine, result)
}

/// Derivative of the free energy `A(n, c)` of `plane` from `configurations`
/// on it and the potential `gradients` there, one row each in the order of
/// the trajectory.
///
/// The configurations come from [`sample_hyperplane`] with
/// [`HyperplaneConfig::retain_gradients`], or from any other sampler of the
/// plane at `thermal_energy = k_B T`. The leading records that are not
/// equilibrated yet are dropped. In the result, whose plane goes through
/// [`PlaneGradientConfig::pivot`]:
///
/// - [`PlaneSample::normal_force`] is the mean force `-dA/dc`;
/// - [`PlaneSample::grad_normal`] is `dA/dn`, so that `t · grad_normal` is the
///   change of `A` per radian as the normal turns toward the unit vector `t`;
/// - [`PlaneSample::centroid_torque`] is the same for a plane that turns about
///   the mean configuration, which leaves the noise of the lever arm out;
/// - [`PlaneSample::virial`] should equal
///   [`free_dimensions`](PlaneSample::free_dimensions) times `k_B T`;
/// - [`PlaneSample::uncontrolled`] holds the plain averages;
/// - [`PlaneSample::directional`] gives the derivative, with its error, for a
///   plane that moves and turns at once.
///
/// Only the mean force is tested here. [`PlaneSample::check_torque`] refuses a
/// trajectory whose mean configuration or torque has not equilibrated, and
/// `directional` calls it for a plane that turns. Comparing the virial is left
/// to the caller.
///
/// # Errors
///
/// - [`FluxError::InvalidConfig`] when `thermal_energy` is not positive, there
///   are fewer than two blocks or than two configurations per block, an
///   excluded direction is not orthogonal to the normal, or the regression
///   settings are out of range.
/// - [`FluxError::Shape`] when the arrays, the pivot or the excluded
///   directions do not fit the plane.
/// - [`FluxError::NonFinite`] when an input is NaN or infinite.
/// - [`FluxError::ConstraintViolation`] when a configuration is off the plane,
///   which wrapped periodic coordinates are.
/// - [`FluxError::UnresolvedCorrelation`] when the records are too few or too
///   correlated for the blocks.
/// - [`FluxError::NonStationaryPlateau`] when the two halves of the series
///   have different mean forces.
pub fn plane_gradient(
    plane: &HyperplaneConstraint,
    configurations: ArrayView2<'_, f64>,
    gradients: ArrayView2<'_, f64>,
    thermal_energy: f64,
    config: &PlaneGradientConfig,
) -> Result<PlaneSample, FluxError> {
    plane.validate()?;
    let normal = &plane.normal;
    let dof = normal.len();
    let records = configurations.nrows();
    let check_len = |expected: usize, got: usize, context: &'static str| {
        if got == expected {
            Ok(())
        } else {
            Err(FluxError::Shape {
                expected,
                got,
                context,
            })
        }
    };
    check_len(dof, configurations.ncols(), "plane_gradient configurations")?;
    check_len(dof, gradients.ncols(), "plane_gradient gradients")?;
    check_len(records, gradients.nrows(), "plane_gradient records")?;
    if !(thermal_energy.is_finite() && thermal_energy > 0.0) {
        return Err(FluxError::InvalidConfig(
            "plane_gradient needs a finite, positive thermal energy",
        ));
    }
    if config.blocks < 2 || records < 2 * config.blocks {
        return Err(FluxError::InvalidConfig(
            "plane_gradient needs at least two blocks and two configurations per block",
        ));
    }
    if let Some(regression) = &config.regression {
        regression.check().map_err(FluxError::InvalidConfig)?;
    }

    let pivot = match &config.pivot {
        Some(pivot) => {
            check_len(dof, pivot.len(), "PlaneGradientConfig::pivot")?;
            validate_finite_slice(pivot.view(), "PlaneGradientConfig::pivot")?;
            pivot - &(normal * plane.signed_distance(pivot.view())?)
        }
        None => normal * plane.offset,
    };
    let excluded = match &config.excluded {
        Some(rows) => {
            check_len(dof, rows.ncols(), "PlaneGradientConfig::excluded")?;
            for row in rows.rows() {
                validate_finite_slice(row, "PlaneGradientConfig::excluded")?;
            }
            orthonormal_rows(rows.view(), dof)
        }
        None => Vec::new(),
    };
    if !normal_is_free(normal.view(), &excluded) {
        return Err(FluxError::InvalidConfig(
            "PlaneGradientConfig::excluded must be orthogonal to the plane normal",
        ));
    }

    let mut observations = Vec::with_capacity(records);
    for (x, gradient) in configurations.rows().into_iter().zip(gradients.rows()) {
        validate_finite_slice(x, "plane_gradient configurations")?;
        validate_finite_slice(gradient, "plane_gradient gradients")?;
        let residual =
            plane.signed_distance(x)?.abs() / (1.0 + plane.offset.abs() + rgmin::vecops::nrm2(x));
        if residual > ON_PLANE_TOL {
            return Err(FluxError::ConstraintViolation {
                residual,
                tolerance: ON_PLANE_TOL,
            });
        }
        let along = normal.dot(&gradient);
        observations.push(
            HyperplaneObservation::default()
                .with_constraint_force(-along)
                .with_position(x.to_owned())
                .with_projected_force(normal * along - gradient),
        );
    }

    let sampler = LangevinConfig::default()
        .with_thermal(thermal_energy)
        .with_burn_in(0)
        .with_stride(1)
        .with_records(records)
        .with_blocks(config.blocks)
        .with_retain(0)
        .with_regression(config.regression.clone());
    estimate_engine_plane(
        &Hyperplane::new(pivot, normal.clone())?,
        &sampler,
        &excluded,
        HyperplaneEnsemble::new(observations, records, 1.0),
        None,
    )
    .map_err(|error| match error {
        SaddleError::InsufficientEffectiveSamples {
            n_eff, required, ..
        } => FluxError::UnresolvedCorrelation {
            tau_int: records as f64 / (2.0 * n_eff),
            n_eff,
            n_samples: records,
            min_effective_samples: required,
            reason: "the plane records do not fill their blocks",
        },
        SaddleError::NotEquilibrated {
            drift,
            standard_error,
            sigma_multiple,
            ..
        } => FluxError::NonStationaryPlateau {
            z_score: drift / standard_error,
            max_z_score: sigma_multiple,
            drift_slope: 2.0 * drift / records as f64,
        },
        other => other.into(),
    })
}

#[cfg(test)]
mod restore_tests {
    use ndarray::{Array1, ArrayView1};

    use super::{HyperplaneConfig, sample_hyperplane};
    use crate::engine::{
        DynamicsEngine, HyperplaneConstraint, StepReport, SurfaceVelocityPolicy, ThermostatConfig,
    };
    use crate::error::FluxError;

    struct ScriptedEngine {
        positions: Array1<f64>,
        velocities: Array1<f64>,
        masses: Array1<f64>,
        thermostat: ThermostatConfig,
        constraint: Option<HyperplaneConstraint>,
        fail_step: bool,
        reject_position_writes: bool,
        silent_constraint_steps: usize,
    }

    impl ScriptedEngine {
        fn new(fail_step: bool, reject_position_writes: bool) -> Self {
            Self {
                positions: Array1::from_vec(vec![0.2]),
                velocities: Array1::zeros(1),
                masses: Array1::from_vec(vec![1.0]),
                thermostat: ThermostatConfig::default(),
                constraint: None,
                fail_step,
                reject_position_writes,
                silent_constraint_steps: 0,
            }
        }
    }

    impl DynamicsEngine for ScriptedEngine {
        fn dof(&self) -> usize {
            self.positions.len()
        }

        fn masses(&self) -> ArrayView1<'_, f64> {
            self.masses.view()
        }

        fn positions(&self) -> ArrayView1<'_, f64> {
            self.positions.view()
        }

        fn set_positions(&mut self, positions: ArrayView1<'_, f64>) -> Result<(), FluxError> {
            if self.reject_position_writes {
                return Err(FluxError::InvalidConfig("position restore rejected"));
            }
            if positions.len() != self.positions.len() {
                return Err(FluxError::Shape {
                    expected: self.positions.len(),
                    got: positions.len(),
                    context: "ScriptedEngine positions",
                });
            }
            self.positions.assign(&positions);
            Ok(())
        }

        fn velocities(&self) -> ArrayView1<'_, f64> {
            self.velocities.view()
        }

        fn set_velocities(&mut self, velocities: ArrayView1<'_, f64>) -> Result<(), FluxError> {
            if velocities.len() != self.velocities.len() {
                return Err(FluxError::Shape {
                    expected: self.velocities.len(),
                    got: velocities.len(),
                    context: "ScriptedEngine velocities",
                });
            }
            self.velocities.assign(&velocities);
            Ok(())
        }

        fn cell(&self) -> Option<&[f64; 9]> {
            None
        }

        fn set_cell(&mut self, _cell: Option<[f64; 9]>) -> Result<(), FluxError> {
            Ok(())
        }

        fn thermostat(&self) -> &ThermostatConfig {
            &self.thermostat
        }

        fn set_thermostat(&mut self, thermostat: ThermostatConfig) -> Result<(), FluxError> {
            self.thermostat = thermostat;
            Ok(())
        }

        fn constraint(&self) -> Option<&HyperplaneConstraint> {
            self.constraint.as_ref()
        }

        fn set_constraint(
            &mut self,
            constraint: Option<HyperplaneConstraint>,
        ) -> Result<(), FluxError> {
            self.constraint = constraint;
            Ok(())
        }

        fn energy_and_forces(&mut self) -> Result<(f64, Array1<f64>), FluxError> {
            Ok((0.0, Array1::zeros(self.dof())))
        }

        fn step(&mut self, _dt: f64) -> Result<StepReport, FluxError> {
            self.positions[0] += 1.0;
            if self.fail_step {
                return Err(FluxError::InvalidConfig("scripted step failed"));
            }
            let constraint_force = if self.silent_constraint_steps > 0 {
                self.silent_constraint_steps -= 1;
                None
            } else {
                Some(0.0)
            };
            Ok(StepReport {
                potential_energy: 0.0,
                kinetic_energy: 0.0,
                constraint_force,
                constraint_metric: None,
            })
        }

        fn reseed(&mut self, _seed: u64) -> Result<(), FluxError> {
            Ok(())
        }

        fn shoot_velocities(&mut self, _seed: u64) -> Result<(), FluxError> {
            self.velocities[0] = 1.0;
            Ok(())
        }

        fn reflect_velocity(&mut self, _normal: ArrayView1<'_, f64>) -> Result<f64, FluxError> {
            Ok(0.0)
        }

        fn apply_dividing_surface(
            &mut self,
            _normal: ArrayView1<'_, f64>,
            _policy: SurfaceVelocityPolicy,
        ) -> Result<f64, FluxError> {
            Ok(0.0)
        }
    }

    fn state(
        engine: &ScriptedEngine,
    ) -> (
        Array1<f64>,
        Array1<f64>,
        Option<HyperplaneConstraint>,
        ThermostatConfig,
    ) {
        (
            engine.positions.clone(),
            engine.velocities.clone(),
            engine.constraint.clone(),
            engine.thermostat,
        )
    }

    #[test]
    fn sample_restores_on_success_and_on_step_failure() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.2).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(0)
            .with_sample_steps(2)
            .with_retention_stride(1)
            .with_time_step(0.01)
            .with_seed(9);

        let mut ok_engine = ScriptedEngine::new(false, false);
        let before_ok = state(&ok_engine);
        let sampled = sample_hyperplane(&mut ok_engine, &plane, &config).unwrap();
        assert!(sampled.mean_force.is_finite());
        assert_eq!(state(&ok_engine), before_ok);

        let mut err_engine = ScriptedEngine::new(true, false);
        let before_err = state(&err_engine);
        let err = sample_hyperplane(&mut err_engine, &plane, &config).unwrap_err();
        assert_eq!(err, FluxError::InvalidConfig("scripted step failed"));
        assert_eq!(state(&err_engine), before_err);
    }

    #[test]
    fn sample_returns_restore_error_when_sampling_succeeds() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.2).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(0)
            .with_sample_steps(2)
            .with_retention_stride(1)
            .with_time_step(0.01)
            .with_seed(9);
        let mut engine = ScriptedEngine::new(false, true);
        let err = sample_hyperplane(&mut engine, &plane, &config).unwrap_err();
        assert_eq!(err, FluxError::InvalidConfig("position restore rejected"));
    }

    #[test]
    fn sample_preserves_sampling_error_when_restore_also_fails() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.2).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(0)
            .with_sample_steps(2)
            .with_retention_stride(1)
            .with_time_step(0.01)
            .with_seed(9);
        let mut engine = ScriptedEngine::new(true, true);
        let err = sample_hyperplane(&mut engine, &plane, &config).unwrap_err();
        assert_eq!(err, FluxError::InvalidConfig("scripted step failed"));
    }

    #[test]
    fn burn_in_rejects_a_missing_constraint_multiplier() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.2).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(1)
            .with_sample_steps(2)
            .with_retention_stride(1)
            .with_time_step(0.01)
            .with_seed(9);
        let mut engine = ScriptedEngine::new(false, false);
        engine.silent_constraint_steps = 1;
        let err = sample_hyperplane(&mut engine, &plane, &config).unwrap_err();
        assert_eq!(
            err,
            FluxError::InvalidConfig(
                "DynamicsEngine::step must report constraint_force when constrained"
            )
        );
    }

    struct MetricScriptedEngine {
        positions: Array1<f64>,
        velocities: Array1<f64>,
        masses: Array1<f64>,
        thermostat: ThermostatConfig,
        constraint: Option<HyperplaneConstraint>,
        steps: Vec<(f64, Option<f64>)>,
        cursor: usize,
    }

    impl MetricScriptedEngine {
        fn new(steps: Vec<(f64, Option<f64>)>) -> Self {
            Self {
                positions: Array1::from_vec(vec![0.0]),
                velocities: Array1::from_vec(vec![0.0]),
                masses: Array1::from_vec(vec![1.0]),
                thermostat: ThermostatConfig::default(),
                constraint: None,
                steps,
                cursor: 0,
            }
        }
    }

    impl DynamicsEngine for MetricScriptedEngine {
        fn dof(&self) -> usize {
            1
        }
        fn positions(&self) -> ArrayView1<'_, f64> {
            self.positions.view()
        }
        fn set_positions(&mut self, positions: ArrayView1<'_, f64>) -> Result<(), FluxError> {
            self.positions.assign(&positions);
            Ok(())
        }
        fn velocities(&self) -> ArrayView1<'_, f64> {
            self.velocities.view()
        }
        fn set_velocities(&mut self, velocities: ArrayView1<'_, f64>) -> Result<(), FluxError> {
            self.velocities.assign(&velocities);
            Ok(())
        }
        fn masses(&self) -> ArrayView1<'_, f64> {
            self.masses.view()
        }
        fn cell(&self) -> Option<&[f64; 9]> {
            None
        }
        fn set_cell(&mut self, _cell: Option<[f64; 9]>) -> Result<(), FluxError> {
            Ok(())
        }
        fn thermostat(&self) -> &ThermostatConfig {
            &self.thermostat
        }
        fn set_thermostat(&mut self, thermostat: ThermostatConfig) -> Result<(), FluxError> {
            self.thermostat = thermostat;
            Ok(())
        }
        fn constraint(&self) -> Option<&HyperplaneConstraint> {
            self.constraint.as_ref()
        }
        fn set_constraint(
            &mut self,
            constraint: Option<HyperplaneConstraint>,
        ) -> Result<(), FluxError> {
            self.constraint = constraint;
            Ok(())
        }
        fn energy_and_forces(&mut self) -> Result<(f64, Array1<f64>), FluxError> {
            Ok((0.0, Array1::from_vec(vec![0.0])))
        }
        fn step(&mut self, _dt: f64) -> Result<StepReport, FluxError> {
            let (force, metric) = self.steps[self.cursor % self.steps.len()];
            self.cursor += 1;
            Ok(StepReport::new(0.0, 0.0, Some(force)).with_constraint_metric(metric))
        }
        fn reseed(&mut self, _seed: u64) -> Result<(), FluxError> {
            Ok(())
        }
        fn shoot_velocities(&mut self, _seed: u64) -> Result<(), FluxError> {
            Ok(())
        }
        fn reflect_velocity(&mut self, _normal: ArrayView1<'_, f64>) -> Result<f64, FluxError> {
            Ok(0.0)
        }
        fn apply_dividing_surface(
            &mut self,
            _normal: ArrayView1<'_, f64>,
            _policy: SurfaceVelocityPolicy,
        ) -> Result<f64, FluxError> {
            Ok(0.0)
        }
    }

    #[test]
    fn sample_weights_forces_by_inverse_sqrt_metric() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.0).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(0)
            .with_sample_steps(64)
            .with_retention_stride(8)
            .with_time_step(0.01)
            .with_seed(1);
        // Alternating Z = 1.0 (weight 1.0, force 2.0) and Z = 0.25 (weight 2.0, force 5.0):
        // Weighted mean = (1*2 + 2*5) / (1 + 2) = 12/3 = 4.0, vs unweighted 3.5.
        let mut engine = MetricScriptedEngine::new(vec![(2.0, Some(1.0)), (5.0, Some(0.25))]);
        let sampled = sample_hyperplane(&mut engine, &plane, &config).unwrap();
        assert!(
            (sampled.mean_force - 4.0).abs() < 1e-12,
            "got {}",
            sampled.mean_force
        );
        assert!((sampled.metric_weight_mean.unwrap() - 1.5).abs() < 1e-12);

        // Constant metric matches unreported metric identically.
        let mut const_engine =
            MetricScriptedEngine::new(vec![(2.0, Some(0.25)), (5.0, Some(0.25))]);
        let mut none_engine = MetricScriptedEngine::new(vec![(2.0, None), (5.0, None)]);
        let s_const = sample_hyperplane(&mut const_engine, &plane, &config).unwrap();
        let s_none = sample_hyperplane(&mut none_engine, &plane, &config).unwrap();
        assert!((s_const.mean_force - s_none.mean_force).abs() < 1e-12);
        assert!((s_const.standard_error - s_none.standard_error).abs() < 1e-12);
        assert_eq!(s_none.metric_weight_mean, None);
        assert!((s_const.metric_weight_mean.unwrap() - 2.0).abs() < 1e-12);

        // Non-positive / non-finite and mixed reporting are rejected.
        for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            let mut bad_engine = MetricScriptedEngine::new(vec![(1.0, Some(bad))]);
            assert!(matches!(
                sample_hyperplane(&mut bad_engine, &plane, &config),
                Err(FluxError::NonFinite("hyperplane constraint metric"))
            ));
        }
        let mut mixed_engine = MetricScriptedEngine::new(vec![(1.0, Some(1.0)), (1.0, None)]);
        assert!(matches!(
            sample_hyperplane(&mut mixed_engine, &plane, &config),
            Err(FluxError::InvalidConfig(_))
        ));
    }

    #[test]
    fn retained_gradients_need_an_engine_without_rigid_constraints() {
        let plane =
            HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0]).view(), 0.0).unwrap();
        let config = HyperplaneConfig::default()
            .with_burn_in_steps(0)
            .with_sample_steps(64)
            .with_retention_stride(8);
        let retain = config.clone().with_retain_gradients(true);
        let mut rigid = MetricScriptedEngine::new(vec![(2.0, Some(1.0)), (5.0, Some(0.25))]);
        assert!(matches!(
            sample_hyperplane(&mut rigid, &plane, &retain),
            Err(FluxError::InvalidConfig(reason)) if reason.contains("retain_gradients")
        ));
        let mut free = MetricScriptedEngine::new(vec![(2.0, None), (5.0, None)]);
        let sampled = sample_hyperplane(&mut free, &plane, &retain).unwrap();
        assert_eq!(sampled.gradients.unwrap().dim(), (8, 1));
        let sampled = sample_hyperplane(&mut free, &plane, &config).unwrap();
        assert_eq!(sampled.gradients, None);
    }
}
