//! Effective positive flux: the transmission coefficient from first crossings.
//!
//! The estimator of Bennett and Chandler counts every crossing of the
//! dividing surface with its sign, so the crossings of a trajectory that
//! recrosses cancel only on average. The effective positive flux counts that
//! trajectory once, at its first crossing since it left the reactant
//! (Anderson 1973; van Erp, Moroni and Bolhuis 2003):
//!
//! `kappa(t) = < |v_n(0)| chi_R(-t) theta(s(t)) > / < |v_n(0)| >`
//!
//! `chi_R(-t)` is one while the past of the crossing has stayed on the
//! reactant side, and `theta(s(t))` is one while its future is on the product
//! side. Both estimators have the same plateau.
//!
//! The dynamics is reversible, so the past of a crossing is the trajectory
//! that starts with the reverse velocity. An antithetic pair of
//! [`ReactiveTrajectory`] halves is therefore one crossing: the half that
//! starts toward the product is its future and the other one its past.
//! [`estimate_first_crossing`] reads such pairs. [`shoot_first_crossing`]
//! shoots them and saves the steps that cannot count: a past half ends at its
//! first return, and the future half then stops at the same step.
//!
//! No term is negative, which makes the error smaller where trajectories
//! recross (van Erp and Bolhuis 2005; van Erp 2006). From the same pairs on a
//! parabolic barrier of frequency `omega` with Langevin friction, in halves of
//! length `10 / (kappa omega)`:
//!
//! | `kappa` | variance over that of the signed flux | share of the steps |
//! |---------|---------------------------------------|--------------------|
//! | 0.62    | 0.80                                  | 0.61               |
//! | 0.41    | 0.65                                  | 0.46               |
//! | 0.24    | 0.44                                  | 0.30               |
//! | 0.10    | 0.21                                  | 0.14               |
//!
//! A return that begins and ends within one step is not seen. The crossing
//! then counts once too often, so `kappa` approaches its value for a short
//! time step from above. The excess is less than the flux share of the
//! crossings that return within a step `dt`, which is `0.19 gamma dt` for
//! white noise of friction `gamma` (from McKean 1962). At `kappa = 0.62` it
//! was 0.0114 for `gamma dt = 0.32` and 0.0047 for 0.16.
//! [`estimate_bennett_chandler`] reads only the side at the end and has no
//! such error.
//!
//! [`estimate_bennett_chandler`]: crate::kappa::estimate_bennett_chandler
//!
//! ## Example
//!
//! ```rust
//! use rgflux::kappa::{
//!     BennettChandlerConfig, ReactiveTrajectory, Side, estimate_bennett_chandler,
//!     estimate_first_crossing,
//! };
//!
//! let (r, p) = (Side::Reactant, Side::Product);
//! // The second pair was launched from the third crossing of its trajectory:
//! // the past half has been in the product before.
//! let trajectories = vec![
//!     ReactiveTrajectory::new(1.0, vec![p; 16])?,
//!     ReactiveTrajectory::new(-1.0, vec![r; 16])?,
//!     ReactiveTrajectory::new(-1.0, [vec![r; 3], vec![p; 2], vec![r; 11]].concat())?,
//!     ReactiveTrajectory::new(1.0, vec![p; 16])?,
//! ];
//! let config = BennettChandlerConfig::default();
//! let first = estimate_first_crossing(&trajectories, &config)?;
//! assert_eq!((first.kappa_t[0], first.plateau), (1.0, 0.5));
//! // The signed flux counts the third crossing too. A launch from the second
//! // one would have to cancel it.
//! let signed = estimate_bennett_chandler(&trajectories, &config)?;
//! assert_eq!(signed.plateau, 1.0);
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - McKean, H. P. (1962). *A winding problem for a resonator driven by a
//!   white noise*. Journal of Mathematics of Kyoto University, 2, 227-235.
//!   <https://doi.org/10.1215/kjm/1250524936>
//! - Anderson, J. B. (1973). *Statistical theories of chemical reactions.
//!   Distributions in the transition region*. The Journal of Chemical Physics,
//!   58, 4684-4692. <https://doi.org/10.1063/1.1679032>
//! - van Erp, T. S., Moroni, D., and Bolhuis, P. G. (2003). *A novel path
//!   sampling method for the calculation of rate constants*. The Journal of
//!   Chemical Physics, 118, 7762-7774. <https://doi.org/10.1063/1.1562614>
//! - van Erp, T. S., and Bolhuis, P. G. (2005). *Elaborating transition
//!   interface sampling methods*. Journal of Computational Physics, 205,
//!   157-181. <https://doi.org/10.1016/j.jcp.2004.11.003>
//! - van Erp, T. S. (2006). *Efficiency analysis of reaction rate calculation
//!   methods using analytical models I: The two-dimensional sharp barrier*.
//!   The Journal of Chemical Physics, 125, 174106.
//!   <https://doi.org/10.1063/1.2363996>

use ndarray::ArrayView2;

use crate::engine::{DynamicsEngine, HyperplaneConstraint};
use crate::error::FluxError;
use crate::kappa::bennett_chandler::{
    BennettChandlerConfig, BennettChandlerEstimate, ReactiveTrajectory, ShootingConfig, Side,
    estimate_flux_ratio,
};
use crate::kappa::quench::Endpoint;
use crate::kappa::shooting;

/// Which crossings count.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Counting {
    /// Bennett–Chandler: the product indicator at the end of the forward
    /// half minus that at the end of the backward half.
    Final,
    /// The effective positive flux: one when the backward half reaches the
    /// reactant without crossing the plane again and the forward half ends
    /// in the product.
    #[default]
    FirstCrossing,
}

/// One crossing of the dividing surface toward the product, where a past and
/// a future half meet.
pub(super) struct Crossing {
    /// `|v_n|`, the flux it stands for.
    pub(super) speed: f64,
    /// Steps of a half.
    pub(super) steps: usize,
    /// Steps before the past half was on the product side, `steps` when it
    /// never was.
    pub(super) first: usize,
    /// Sides of the future half, at least for the steps before `first`.
    pub(super) future: Vec<Side>,
    /// State that the past half reached.
    pub(super) past_end: Option<Endpoint>,
    /// State that the future half reached.
    pub(super) future_end: Option<Endpoint>,
}

impl Crossing {
    /// Whether the past half returned to the product side.
    pub(super) fn recrossed(&self) -> bool {
        self.first < self.steps
    }
}

/// The crossings behind antithetic pairs of halves.
pub(super) fn crossings(trajectories: &[ReactiveTrajectory]) -> Result<Vec<Crossing>, FluxError> {
    let (pairs, rest) = trajectories.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(UNPAIRED);
    }
    pairs
        .iter()
        .map(|[a, b]| {
            // A dot product changes its sign exactly with the velocity.
            if a.initial_normal_velocity != -b.initial_normal_velocity
                || a.sides.len() != b.sides.len()
            {
                return Err(UNPAIRED);
            }
            let (past, future) = if a.initial_normal_velocity > 0.0 {
                (b, a)
            } else {
                (a, b)
            };
            let steps = past.sides.len();
            Ok(Crossing {
                speed: a.initial_normal_velocity.abs(),
                steps,
                first: returned_at(&past.sides).unwrap_or(steps),
                future: future.sides.clone(),
                past_end: past.end_state,
                future_end: future.end_state,
            })
        })
        .collect()
}

const UNPAIRED: FluxError = FluxError::InvalidConfig(
    "a crossing is an antithetic pair: consecutive trajectories of one length with normal velocities v and -v",
);

/// The first step at which a past half is on the product side.
pub(super) fn returned_at(past: &[Side]) -> Option<usize> {
    past.iter().position(|side| *side == Side::Product)
}

/// Estimate `kappa(t)` and its plateau from the first crossings in
/// `trajectories`, with block-averaged uncertainty.
///
/// The trajectories come in antithetic pairs, as
/// [`shoot_reactive_trajectories`] returns them by default: two consecutive
/// ones start from one configuration with normal velocities `v` and `-v`. A
/// pair is one term of the average, and
/// [`BennettChandlerEstimate::positive_flux_count`] is the number of pairs
/// whose normal velocity is not zero.
///
/// [`shoot_reactive_trajectories`]: crate::kappa::shoot_reactive_trajectories
///
/// # Errors
///
/// - [`FluxError::EmptyInput`] when `trajectories` is empty.
/// - [`FluxError::InvalidConfig`] when the trajectories do not form
///   antithetic pairs of equal length.
/// - [`FluxError::NoPositiveFlux`] when every normal velocity is zero.
/// - [`FluxError::NonStationaryPlateau`] when `kappa(t)` drifts across the
///   plateau window.
/// - [`FluxError::UnresolvedCorrelation`] when the pairs are too correlated
///   for an error estimate.
pub fn estimate_first_crossing(
    trajectories: &[ReactiveTrajectory],
    config: &BennettChandlerConfig,
) -> Result<BennettChandlerEstimate, FluxError> {
    flux_of(crossings(trajectories)?, config)
}

fn flux_of(
    crossings: Vec<Crossing>,
    config: &BennettChandlerConfig,
) -> Result<BennettChandlerEstimate, FluxError> {
    let counted = crossings
        .into_iter()
        .map(|crossing| {
            let mut sides = crossing.future;
            sides.truncate(crossing.first);
            sides.resize(crossing.steps, Side::Reactant);
            ReactiveTrajectory::new(crossing.speed, sides)
        })
        .collect::<Result<Vec<_>, _>>()?;
    estimate_flux_ratio(&counted, config, 1)
}

/// Shoot antithetic pairs from `initial_positions` on `dividing_surface` and
/// estimate the transmission coefficient from their first crossings.
///
/// The shots are those of [`shoot_reactive_trajectories`]. On an engine whose
/// [`DynamicsEngine::shoot_velocities`] restarts its noise, the result is the
/// one of [`estimate_first_crossing`] on them, bit for bit, with fewer steps.
///
/// Clears any active hyperplane constraint on `engine` for the free-flight
/// shots and restores it before returning.
///
/// [`shoot_reactive_trajectories`]: crate::kappa::shoot_reactive_trajectories
///
/// # Errors
///
/// Those of [`shoot_reactive_trajectories`] and [`estimate_first_crossing`],
/// and [`FluxError::InvalidConfig`] when [`ShootingConfig::antithetic`] is
/// off.
pub fn shoot_first_crossing<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
) -> Result<BennettChandlerEstimate, FluxError> {
    let crossings = shooting::crossings(
        engine,
        dividing_surface,
        initial_positions,
        config,
        Counting::FirstCrossing,
        |_| Ok(None),
    )?;
    flux_of(crossings, &config.estimator)
}
