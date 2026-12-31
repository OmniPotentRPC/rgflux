//! Reactive-flux transmission coefficients (`kappa`) across dividing surfaces.
//!
//! Transition state theory overcounts the reactive rate whenever trajectories
//! recross the dividing surface before thermalizing in a basin. The estimators
//! shoot trajectories from the surface on any [`crate::engine::DynamicsEngine`],
//! or read recorded ones, and differ in the crossings they count:
//!
//! - [`shoot_bennett_chandler`] counts every crossing with its sign and
//!   follows the reactive flux of single trajectories or of antithetic pairs.
//! - [`shoot_first_crossing`] counts a reactive trajectory once, at its first
//!   crossing. It needs antithetic pairs and a time step that resolves the
//!   returns to the surface. Its error is smaller where trajectories recross,
//!   and it takes fewer steps.
//! - [`shoot_end_states`] counts either way and asks a quench from the end of
//!   each half for its state, where the others ask for the side of the
//!   surface.
//!
//! [`surface::bennett_chandler`] is the signed flux on a plain
//! [`rgsaddle::PointSurface`], and [`kramers_transmission_coefficient`] the
//! closed form for a parabolic barrier.
//!
//! ## Example
//!
//! ```rust
//! use rgflux::kappa::kramers_transmission_coefficient;
//!
//! // At gamma = 2 * omega_b (alpha = 1), kappa_K = sqrt(2) - 1.
//! let kappa = kramers_transmission_coefficient(4.0, 2.0)?;
//! assert!((kappa - (2.0_f64.sqrt() - 1.0)).abs() <= 1e-15);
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
//! - Anderson, J. B. (1973). *Statistical theories of chemical reactions.
//!   Distributions in the transition region*. The Journal of Chemical Physics,
//!   58, 4684-4692. <https://doi.org/10.1063/1.1679032>
//! - van Erp, T. S., Moroni, D., and Bolhuis, P. G. (2003). *A novel path
//!   sampling method for the calculation of rate constants*. The Journal of
//!   Chemical Physics, 118, 7762-7774. <https://doi.org/10.1063/1.1562614>

pub mod bennett_chandler;
pub mod end_state;
pub mod first_crossing;
pub mod quench;
mod shooting;
pub mod surface;

pub use bennett_chandler::{
    BennettChandlerConfig, BennettChandlerEstimate, ReactiveTrajectory, ShootingConfig, Side,
    estimate_bennett_chandler, shoot_bennett_chandler, shoot_reactive_trajectories,
};
pub use end_state::{
    EndStateEstimate, estimate_end_states, shoot_end_states, shoot_quenched_trajectories,
};
pub use first_crossing::{Counting, estimate_first_crossing, shoot_first_crossing};
pub use quench::{
    Basins, Endpoint, PermutationDistance, QuenchConfig, QuenchedTransitionRegion, StateDistance,
};

use ndarray::Array1;

use crate::error::FluxError;

/// Default consecutive basin-commitment checkpoints in [`KappaConfig`].
///
/// A value of zero disables early commitment so default shooting always runs
/// every half-trajectory for the configured number of steps.
pub const DEFAULT_COMMIT_CHECKPOINTS: usize = 0;

/// When a half-trajectory ends early and how its end is quenched.
///
/// Every shooter on an engine reads [`Self::commit_checkpoints`] and
/// [`Self::commitment_distance`] through [`ShootingConfig::kappa`] (or
/// [`ShootingConfig::with_early_commitment`]). [`Self::basins`] makes the
/// quench of [`shoot_quenched_trajectories`] and [`shoot_end_states`] from
/// [`Self::quench_force_tol`] and [`Self::quench_max_steps`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct KappaConfig {
    /// Consecutive basin-commitment checkpoints required to stop a
    /// half-trajectory and copy that side into every later checkpoint of
    /// `kappa(t)` (`<= steps`; `0` disables early commitment).
    ///
    /// When enabled, the window must outlast the longest relevant basin
    /// recrossing time. A shorter window can commit a trajectory that returns
    /// later and bias `kappa`.
    ///
    /// Default: [`DEFAULT_COMMIT_CHECKPOINTS`] (`0`).
    pub commit_checkpoints: usize,
    /// Minimum absolute signed distance from the dividing surface at which a
    /// checkpoint counts as committed.
    ///
    /// With early commitment enabled, product commitment requires
    /// `s >= commitment_distance` and reactant commitment requires
    /// `s <= -commitment_distance`. Checkpoints inside that interval reset the
    /// consecutive run. Every configuration requires a finite value. The value
    /// must be strictly positive when [`Self::commit_checkpoints`] is nonzero,
    /// and non-negative when early commitment is disabled.
    ///
    /// No universal distance is physically safe, so the disabled default is
    /// `0.0`; callers must select a basin-specific value to opt in.
    pub commitment_distance: f64,
    /// Largest force on any atom at which a quench has reached a minimum.
    ///
    /// Default: `0.001`.
    pub quench_force_tol: f64,
    /// Most steps of the quench of one half. A quench that needs more leaves
    /// the half without a state.
    ///
    /// Default: `2_000`.
    pub quench_max_steps: usize,
}

impl Default for KappaConfig {
    fn default() -> Self {
        Self {
            commit_checkpoints: DEFAULT_COMMIT_CHECKPOINTS,
            commitment_distance: 0.0,
            quench_force_tol: 0.001,
            quench_max_steps: 2_000,
        }
    }
}

with_setters!(KappaConfig {
    with_commit_checkpoints => commit_checkpoints: val usize,
    with_commitment_distance => commitment_distance: val f64,
    with_quench_force_tol => quench_force_tol: val f64,
    with_quench_max_steps => quench_max_steps: val usize,
});

impl KappaConfig {
    /// The states with minima `reactants` and `products`, reached by the
    /// steepest-descent quench of this configuration.
    ///
    /// Name every minimum of each state. A trajectory that ends in another one
    /// has no state, and [`EndStateEstimate::unassigned_flux`] bounds what it
    /// could change.
    #[must_use]
    pub fn basins(&self, reactants: Vec<Array1<f64>>, products: Vec<Array1<f64>>) -> Basins {
        let quench = QuenchConfig::default()
            .with_force_tol(self.quench_force_tol)
            .with_max_steps(self.quench_max_steps);
        Basins::new(reactants, products).with_quench(quench)
    }
}

/// Kramers spatial-diffusion transmission coefficient across a parabolic barrier
/// of unstable angular frequency `barrier_frequency` (`omega_b > 0`) under
/// Langevin friction `gamma >= 0` (Kramers 1940):
///
/// `kappa_K = sqrt(1 + alpha^2) - alpha = 1 / (sqrt(1 + alpha^2) + alpha)`
/// where `alpha = gamma / (2 * omega_b)`.
pub fn kramers_transmission_coefficient(
    gamma: f64,
    barrier_frequency: f64,
) -> Result<f64, FluxError> {
    if !gamma.is_finite() || !barrier_frequency.is_finite() {
        return Err(FluxError::NonFinite("kramers_transmission_coefficient"));
    }
    if gamma < 0.0 {
        return Err(FluxError::InvalidConfig(
            "Langevin friction gamma must be non-negative",
        ));
    }
    if barrier_frequency <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "barrier_frequency omega_b must be strictly positive",
        ));
    }
    let alpha = gamma / (2.0 * barrier_frequency);
    Ok(1.0 / (rgsafemath_core::hypot_certified(1.0, alpha) + alpha))
}
