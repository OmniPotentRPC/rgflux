//! Transmission coefficient from the states that trajectories reach.
//!
//! The side of the dividing surface says little about a configuration that
//! is still near the surface, and it is wrong for a basin that the surface
//! cuts. Here each half of a shot ends with a quench, and the minimum it
//! reaches gives the half its state ([`Basins`]). With `h_P` one in the
//! product and `|v_n|` the weight of a crossing,
//!
//! - [`Counting::Final`] is `< |v_n| (h_P(future) - h_P(past)) > / < |v_n| >`,
//!   the flux of Bennett (1977) and Chandler (1978) with both signs of the
//!   velocity folded onto the positive one;
//! - [`Counting::FirstCrossing`] is the effective positive flux
//!   ([`crate::kappa::first_crossing`]), one for a crossing that comes from
//!   the reactant without an earlier crossing and ends in the product.
//!
//! The two agree once the halves are long enough to commit every trajectory
//! to a state, up to the time-step error of first crossings. Their difference
//! therefore checks the length: [`shoot_quenched_trajectories`] keeps both
//! halves for [`estimate_end_states`] to count either way.
//! [`shoot_end_states`] does both steps and skips the quenches that a counting
//! does not need.
//!
//! A quench finds the inherent structure of a configuration (Stillinger and
//! Weber 1984), which a trajectory at finite temperature can still leave.
//! It replaces a commitment distance, not the length of the trajectories.
//!
//! ## References
//!
//! - Bennett, C. H. (1977). *Molecular Dynamics and Transition State Theory:
//!   The Simulation of Infrequent Events*. In *Algorithms for Chemical
//!   Computations*, ACS Symposium Series, 46, 63-97.
//!   <https://doi.org/10.1021/bk-1977-0046.ch004>
//! - Chandler, D. (1978). *Statistical mechanics of isomerization dynamics in
//!   liquids and the transition state approximation*. The Journal of Chemical
//!   Physics, 68, 2959-2970. <https://doi.org/10.1063/1.436049>
//! - Stillinger, F. H., and Weber, T. A. (1984). *Packing Structures and
//!   Transitions in Liquids and Solids*. Science, 225, 983-989.
//!   <https://doi.org/10.1126/science.225.4666.983>

use ndarray::ArrayView2;

use crate::engine::{DynamicsEngine, HyperplaneConstraint};
use crate::error::FluxError;
use crate::kappa::KappaConfig;
use crate::kappa::bennett_chandler::{ReactiveTrajectory, ShootingConfig, ratio_error};
use crate::kappa::first_crossing::{Counting, Crossing, crossings};
use crate::kappa::quench::{Basins, Endpoint};
use crate::kappa::shooting;
use crate::stats::StatsConfig;

/// Output of [`estimate_end_states`] and [`shoot_end_states`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EndStateEstimate {
    /// Unclamped transmission coefficient over [`Self::crossings`].
    pub kappa: f64,
    /// Block-averaged standard error of [`Self::kappa`] from
    /// [`crate::stats::batch_means`].
    pub standard_error: f64,
    /// Effective number of crossings from [`crate::stats::batch_means`].
    pub n_eff: f64,
    /// Crossings that [`Self::kappa`] averages.
    pub crossings: usize,
    /// Crossings left out because a half has no state: its quench did not
    /// converge or found neither state.
    pub unassigned: usize,
    /// The share `f` of the flux that the unassigned crossings carry.
    ///
    /// Whatever their states are, `kappa` over all crossings lies between
    /// `kappa (1 - f)` and `kappa (1 - f) + f` under
    /// [`Counting::FirstCrossing`], and within `f` of `kappa (1 - f)` under
    /// [`Counting::Final`].
    pub unassigned_flux: f64,
    /// Crossings whose past half was on the product side before.
    pub recrossed: usize,
}

/// Estimate the transmission coefficient from the end states of antithetic
/// pairs of `trajectories`, with block-averaged uncertainty.
///
/// Two consecutive trajectories start from one configuration with normal
/// velocities `v` and `-v`, as [`shoot_quenched_trajectories`] returns them.
/// A crossing with a half that has no [`ReactiveTrajectory::end_state`] is
/// left out, except that [`Counting::FirstCrossing`] gives zero to every
/// crossing whose past half was on the product side before.
///
/// # Errors
///
/// - [`FluxError::EmptyInput`] when `trajectories` is empty, or when crossings
///   need their states and none has both.
/// - [`FluxError::InvalidConfig`] when the trajectories do not form
///   antithetic pairs of equal length.
/// - [`FluxError::NonFinite`] when a normal velocity is not finite.
/// - [`FluxError::NoPositiveFlux`] when every normal velocity is zero.
/// - [`FluxError::UnresolvedCorrelation`] when the crossings are too
///   correlated for an error estimate.
pub fn estimate_end_states(
    trajectories: &[ReactiveTrajectory],
    counting: Counting,
    stats: &StatsConfig,
) -> Result<EndStateEstimate, FluxError> {
    count(&crossings(trajectories)?, counting, stats)
}

/// The contribution of `crossing`, or `None` when it has no state.
fn score(crossing: &Crossing, counting: Counting) -> Option<f64> {
    if counting == Counting::FirstCrossing && crossing.recrossed() {
        return Some(0.0);
    }
    let product = |state| f64::from(u8::from(state == Endpoint::Product));
    let past = product(crossing.past_end?);
    let future = product(crossing.future_end?);
    Some(match counting {
        Counting::Final => future - past,
        Counting::FirstCrossing => future * (1.0 - past),
    })
}

fn count(
    crossings: &[Crossing],
    counting: Counting,
    stats: &StatsConfig,
) -> Result<EndStateEstimate, FluxError> {
    if crossings.is_empty() {
        return Err(FluxError::EmptyInput(
            "no reactive-flux trajectories supplied",
        ));
    }
    let mut terms = Vec::with_capacity(crossings.len());
    let (mut total, mut unassigned_total) = (0.0, 0.0);
    for crossing in crossings {
        let speed = crossing.speed;
        if !speed.is_finite() {
            return Err(FluxError::NonFinite(
                "ReactiveTrajectory::initial_normal_velocity",
            ));
        }
        match score(crossing, counting) {
            Some(value) => {
                total += speed;
                terms.push((speed, value, 1.0));
            }
            None => unassigned_total += speed,
        }
    }
    let unassigned = crossings.len() - terms.len();
    let stated = |c: &Crossing| c.past_end.is_some() && c.future_end.is_some();
    // Recrossed shots score without a state, and zero from them alone would
    // pass for a result.
    if unassigned > 0 && !crossings.iter().any(stated) {
        return Err(FluxError::EmptyInput(
            "no crossing has a state on both sides",
        ));
    }
    if total <= f64::MIN_POSITIVE {
        return Err(FluxError::NoPositiveFlux);
    }
    let kappa = terms.iter().map(|(w, s, _)| w * s).sum::<f64>() / total;
    let error = ratio_error(kappa, total, terms.iter().copied(), 1, stats)?;
    Ok(EndStateEstimate {
        kappa,
        standard_error: error.standard_error,
        n_eff: error.n_eff,
        crossings: terms.len(),
        unassigned,
        unassigned_flux: unassigned_total / (total + unassigned_total),
        recrossed: crossings.iter().filter(|c| c.recrossed()).count(),
    })
}

/// Shoot reactive-flux trajectories from `initial_positions` on
/// `dividing_surface` and quench the end of each into `basins`.
///
/// The trajectories are those of [`shoot_reactive_trajectories`], with
/// [`ReactiveTrajectory::end_state`] set where the quench converged in one of
/// the states. [`KappaConfig::basins`] makes `basins` from the quench settings
/// in [`ShootingConfig::kappa`]. The half that an early commitment ends is
/// quenched from where it stopped.
///
/// Clears any active hyperplane constraint on `engine` and restores it before
/// returning. The engine is left at the last configuration of a quench.
///
/// [`shoot_reactive_trajectories`]: crate::kappa::shoot_reactive_trajectories
///
/// # Example
///
/// ```rust
/// use ndarray::{Array1, ArrayView1, array};
/// use rgflux::engine::native::{NativeConfig, NativeEngine};
/// use rgflux::engine::{HyperplaneConstraint, ThermostatConfig};
/// use rgflux::kappa::{
///     Counting, ShootingConfig, estimate_end_states, shoot_quenched_trajectories,
/// };
///
/// /// `V = 8 (x^2 - 1)^2 + 2 y^2`: saddle at the origin, minima at `x = -1` and `1`.
/// struct DoubleWell;
/// impl rgsaddle::PointSurface for DoubleWell {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
///         let well = x[0] * x[0] - 1.0;
///         let energy = 8.0 * well * well + 2.0 * x[1] * x[1];
///         Ok((energy, array![32.0 * x[0] * well, 4.0 * x[1]]))
///     }
/// }
///
/// let thermostat = ThermostatConfig::default().with_gamma(4.0);
/// let native = NativeConfig::default()
///     .with_masses(array![1.0, 1.0])
///     .with_thermostat(thermostat);
/// let mut engine = NativeEngine::new(DoubleWell, native)?;
/// let surface = HyperplaneConstraint::new(array![1.0, 0.0], 0.0)?;
/// let starts = ndarray::Array2::from_shape_fn((64, 2), |(i, j)| {
///     if j == 0 { 0.0 } else { 0.5 * (i as f64 / 63.0 - 0.5) }
/// });
///
/// let config = ShootingConfig::default().with_steps(300);
/// let basins = config.kappa.basins(vec![array![-1.0, 0.0]], vec![array![1.0, 0.0]]);
/// let trajectories =
///     shoot_quenched_trajectories(&mut engine, &surface, starts.view(), &basins, &config)?;
/// let stats = &config.estimator.stats;
/// let first = estimate_end_states(&trajectories, Counting::FirstCrossing, stats)?;
/// let signed = estimate_end_states(&trajectories, Counting::Final, stats)?;
/// assert_eq!((first.crossings, first.unassigned), (64, 0));
/// assert!((first.kappa - signed.kappa).abs() <= 3.0 * first.standard_error.hypot(signed.standard_error));
/// # Ok::<(), rgflux::FluxError>(())
/// ```
///
/// # Errors
///
/// - Those of [`shoot_reactive_trajectories`].
/// - [`FluxError::InvalidConfig`] when the quench of `basins` has another
///   tolerance or step limit than [`ShootingConfig::kappa`].
/// - [`FluxError::Surface`] when `basins` lacks a state, has a minimum of
///   another length than the engine, or a setting out of range.
pub fn shoot_quenched_trajectories<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    basins: &Basins,
    config: &ShootingConfig,
) -> Result<Vec<ReactiveTrajectory>, FluxError> {
    let classify = classifier(basins, engine.dof(), &config.kappa)?;
    shooting::trajectories(
        engine,
        dividing_surface,
        initial_positions,
        config,
        classify,
    )
}

/// Shoot antithetic pairs, quench their ends into `basins` and estimate the
/// transmission coefficient.
///
/// The result is that of [`estimate_end_states`] on
/// [`shoot_quenched_trajectories`] when [`DynamicsEngine::shoot_velocities`]
/// restarts the noise of `engine`. With [`Counting::FirstCrossing`] it takes
/// fewer steps and quenches: a past half ends at its first return to the
/// product side, and such a crossing needs no end state.
///
/// # Errors
///
/// Those of [`shoot_quenched_trajectories`] and [`estimate_end_states`], and
/// [`FluxError::InvalidConfig`] when [`ShootingConfig::antithetic`] is off.
pub fn shoot_end_states<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    basins: &Basins,
    counting: Counting,
    config: &ShootingConfig,
) -> Result<EndStateEstimate, FluxError> {
    let classify = classifier(basins, engine.dof(), &config.kappa)?;
    let crossings = shooting::crossings(
        engine,
        dividing_surface,
        initial_positions,
        config,
        counting,
        classify,
    )?;
    count(&crossings, counting, &config.estimator.stats)
}

/// The quench of `basins` from the configuration that an engine is in.
fn classifier<'a, E: DynamicsEngine + ?Sized>(
    basins: &'a Basins,
    dof: usize,
    config: &KappaConfig,
) -> Result<impl FnMut(&mut E) -> Result<Option<Endpoint>, FluxError> + use<'a, E>, FluxError> {
    let acceptance = basins.check(dof)?;
    if basins.quench.force_tol != config.quench_force_tol
        || basins.quench.max_steps != config.quench_max_steps
    {
        return Err(FluxError::InvalidConfig(
            "the quench of the basins and KappaConfig differ: build the basins with KappaConfig::basins",
        ));
    }
    Ok(move |engine: &mut E| {
        let end = engine.positions().to_owned();
        let (state, _) = basins.assign_engine_within(engine, end.view(), acceptance)?;
        Ok(state)
    })
}
