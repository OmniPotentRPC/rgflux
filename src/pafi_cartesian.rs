//! Projected average force integration along a path.
//!
//! Swinburne and Marinica, Phys. Rev. Lett. 120, 135503 (2018),
//! doi:10.1103/PhysRevLett.120.135503, give a path-based free-energy
//! gradient that does not need a collective variable. The path `X(s)` is
//! the spline through the images of [`ArcPath`], and the hyperplane at `s`
//! is `(x - X) · t = 0`, with `t = X'` less its center-of-mass part when
//! the center of mass is held. With `ψ = (x - X) · X'' / |t|²`,
//!
//! `dF/ds = ⟨ (∇E · t) (1 - ψ) ⟩`.
//!
//! The paper's `ψ`, its Eq. (5), is `1 - ψ` here. [`PafiMeanForce`] selects
//! either the complete Eq. (8), including its analytic Jacobian derivative,
//! or the force term alone, which is what LAMMPS `fix pafi` and Swinburne's
//! public driver record. The force-only integral is the free energy of the
//! flat hyperplanes,
//! `-kT ln ∫ δ((x - X) · t / |t|) exp(-E/kT) dx`, which does not depend on
//! how the path is parametrized. Production samples arrive through
//! [`HyperplaneSampler`]. The built-in overdamped Langevin implementation,
//! the paper's Eq. (9), is retained only as the deterministic
//! analytic-surface reference. [`PafiIntegrator`] selects the direct
//! Euler-Maruyama discretization or the step of Leimkuhler and Matthews,
//! Appl. Math. Res. Express 2013, 34 (2013), doi:10.1093/amrx/abs010,
//! Eq. (3). The latter sums two consecutive noise draws, which makes
//! stationary averages second order in the step. The walk projects drift
//! and noise, then restores the plane after every step. Holding the center
//! of mass is optional and is the `com yes` choice of `fix pafi`. The
//! integral of `dF/ds` from the reactant is the
//! potential of mean force. One trajectory uses block averages of the
//! equilibrated records for its standard error. An ensemble of
//! trajectories uses the spread of independent trajectory means, as
//! Swinburne's reference code does.
//!
//! # What goes in
//!
//! * A [`PointSurface`] that returns the energy and the Cartesian gradient
//!   `∇E` (not the force) at a flat coordinate vector. Only
//!   [`PointSurface::eval`] is used. Energy and length are in whatever
//!   units the surface uses, and [`PafiConfig::thermal`] and the arc length
//!   follow them. With [`PafiConfig::fix_com`] the vector is read as
//!   `x₀, y₀, z₀, x₁, …`, three entries per atom.
//! * An [`ArcPath`]: ordered frames of the same length, such as the images
//!   of a converged nudged elastic band, from [`ArcPath::from_positions`],
//!   or frames with arc lengths of the caller's choosing, from
//!   [`ArcPath::new`]. The first frame is the reactant and the zero of the
//!   free energy, so it should be a relaxed minimum. Frames of a periodic
//!   cell must be unwrapped against the first, because the path is
//!   interpolated coordinate by coordinate.
//! * The arc lengths of the hyperplanes to sample, at least two, strictly
//!   increasing, inside [`ArcPath::bounds`]. [`ArcPath::arcs`] gives one
//!   plane per frame.
//! * A [`PafiConfig`].
//!
//! # What comes out
//!
//! [`pafi_profile`] returns a [`FreeEnergyProfile`], the potential of mean
//! force `F(s)` from the first plane with its barrier and dividing plane,
//! and one [`HyperplaneAverage`] per plane with the sampled gradient, its
//! standard error, `ψ`, the autocorrelation time and the retained
//! configurations. [`zero_temperature_barrier`] gives the `kT → 0` profile
//! from the same path without sampling, which is the check that the path
//! and the surface agree.
//!
//! # Example
//!
//! A path along the floor of `V = (1 - x²)² + ½ k(x) y²` with
//! `k = 1.5 + x/2`, from the minimum at `x = -1` to the saddle at `x = 0`.
//! The transverse stiffness grows along the path, so the free energy
//! barrier is the potential barrier of 1 plus the transverse entropy
//! `½ kT ln(k(0) / k(-1))`, here `½ kT ln 1.5`.
//!
//! ```
//! use ndarray::{Array1, ArrayView1};
//! use rgsaddle::{ArcPath, PointSurface, SaddleError};
//! use rgflux::pafi::cartesian::{PafiConfig};
//! use rgflux::pafi::cartesian::{pafi_profile, zero_temperature_barrier};
//!
//! struct Widening;
//!
//! impl PointSurface for Widening {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let (x, y) = (x[0], x[1]);
//!         let stiffness = 1.5 + 0.5 * x;
//!         let energy = (1.0 - x * x).powi(2) + 0.5 * stiffness * y * y;
//!         let gradient = Array1::from_vec(vec![
//!             -4.0 * x * (1.0 - x * x) + 0.25 * y * y,
//!             stiffness * y,
//!         ]);
//!         Ok((energy, gradient))
//!     }
//! }
//!
//! # fn main() -> Result<(), SaddleError> {
//! let images: Vec<Array1<f64>> = (0..11)
//!     .map(|i| Array1::from_vec(vec![-1.0 + i as f64 / 10.0, 0.0]))
//!     .collect();
//! let path = ArcPath::from_positions(&images)?;
//!
//! let thermal = 0.05;
//! let config = PafiConfig::default()
//!     .with_thermal(thermal)
//!     .with_time_step(0.004)
//!     .with_thermalize(400)
//!     .with_stride(8)
//!     .with_samples(600)
//!     .with_blocks(6)
//!     .with_seed(11)
//!     .with_fix_com(false)
//!     .with_retain(2);
//! let (profile, planes) = pafi_profile(&Widening, &path, &path.arcs(), &config)?;
//!
//! let truth = 1.0 + 0.5 * thermal * 1.5_f64.ln();
//! let tolerance = 0.02;
//! assert!((profile.barrier - truth).abs() < tolerance);
//! assert_eq!(profile.dividing, profile.arc.len() - 1);
//! assert_eq!(planes.len(), profile.arc.len());
//!
//! let cold = zero_temperature_barrier(&Widening, &path, &path.arcs())?;
//! assert!((cold.barrier - 1.0).abs() < tolerance);
//! # Ok(())
//! # }
//! ```
//!
//! `tests/pafi_analytic.rs` checks the same estimator against
//! quadrature on a bent valley, on a harmonic plane, and on a plane of two
//! wells, and `tests/pafi_reference.rs` against the reference code.

use std::num::NonZeroUsize;
use std::sync::Arc;

use ndarray::Array1;
use rgmin::{Method, StopNorm};

use crate::kappa::quench::{QuenchConfig, Quenched, descend};
use crate::parallel::try_map;
use crate::ring::{CartesianLayout, surface_layout};
use rgsaddle::Region;
use rgsaddle::arc_path::{ArcPath, PathGeometry};
use rgsaddle::error::SaddleError;
use rgsaddle::minmode::PointSurface;
use rgsaddle::projector::{
    Hyperplane, HyperplaneEnsemble, HyperplaneObservation, HyperplaneSampleBudget,
    HyperplaneSampler, ProjectedConstraint, TangentProjector,
};
use rgsaddle::relax::RelaxConfig;

#[path = "pafi_frames.rs"]
mod frames;
#[cfg(feature = "capi")]
pub(crate) use frames::check_dividing_plane;
pub use frames::*;
use rgsaddle::stats::{EquilibrationReport, Rng, block_mean, equilibrate};

/// Seed distance between the trajectories of one plane. Plane `k` of round
/// `r` in a profile takes the seed `seed + 10000 r + k + 1`, so up to 10 000
/// planes and 100 rounds stay below one distance and no two walks of the
/// profile share a seed.
const TRAJECTORY_SEED_STRIDE: u64 = 1_000_003;

/// Time discretization of the projected overdamped Langevin equation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PafiIntegrator {
    /// Euler-Maruyama applied directly to Eq. (9) of Swinburne and
    /// Marinica (2018).
    EulerMaruyama,
    /// The correlated-noise step of Leimkuhler and Matthews (2013),
    /// second order for stationary averages.
    #[default]
    LeimkuhlerMatthews,
}

/// Instantaneous mean-force estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PafiMeanForce {
    /// The modified force recorded by LAMMPS `fix pafi` and the public
    /// PAFI driver: the first term of the paper's Eq. (8).
    #[default]
    ReferenceCode,
    /// Both terms of Swinburne and Marinica (2018), Eq. (8), including
    /// `kT d/ds ln(|ψ| / |X'|)`.
    PublishedEquation8,
}

/// Overdamped hyperplane sampling.
///
/// Non-exhaustive: start from [`PafiConfig::default`] and chain the
/// `with_*` setters, one per field. [`PafiConfig::thermal`],
/// [`PafiConfig::mobility`] and [`PafiConfig::time_step`] follow the units
/// of the surface: `μ dt ∇E` is a length, so `μ dt` is length² per energy.
/// The setters of the optional fields, [`PafiConfig::target_error`] and
/// [`PafiConfig::max_jump`], take a bare value or `None`. A run checks its
/// configuration on entry: `kT`, the mobility and the step must be finite
/// and positive, the stride and [`PafiConfig::trajectories`] positive,
/// [`PafiConfig::blocks`] at least 2, [`PafiConfig::samples`] at least
/// twice the blocks, [`PafiConfig::retain`] at most
/// [`PafiConfig::samples`], and a given `target_error` or `max_jump`
/// finite and positive.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PafiConfig {
    /// `kT` in the energy unit of the surface. With energies in eV, it is
    /// `BOLTZMANN_EV_PER_K * T`.
    pub thermal: f64,
    /// Mobility `μ` in `dx = -μ ∇E dt + sqrt(2 μ kT dt) ξ`.
    pub mobility: f64,
    /// Overdamped time step `dt`.
    pub time_step: f64,
    /// Minimum engine warm-up floor before automated equilibration detection.
    pub thermalize: usize,
    /// Steps between recorded samples. The force is evaluated at every
    /// step, and the sample is taken from the first of each `stride`.
    pub stride: usize,
    /// Recorded samples. At least twice [`Self::blocks`].
    pub samples: usize,
    /// Contiguous blocks used for the standard error. At least 2.
    pub blocks: usize,
    /// Independent trajectories of equal length on each plane, sampled by
    /// [`average_hyperplane`]. With more than one, the reported error is
    /// the reference PAFI ensemble error
    /// `sqrt(sum((mean_i - mean)^2)) / trajectories`.
    pub trajectories: usize,
    /// Time discretization of the projected overdamped Langevin equation.
    pub integrator: PafiIntegrator,
    /// Instantaneous estimator to average.
    pub mean_force: PafiMeanForce,
    /// Seed of the noise.
    pub seed: u64,
    /// Hold the center of geometry: remove the mean Cartesian drift from the normal, the force and the noise.
    ///
    /// [`Self::com_atoms`] supplies the real atom count.
    /// For backward compatibility, an uncertified layout with at least two complete three-coordinate atoms infers that count; shorter layouts are left unchanged.
    /// A ring polymer of more than one bead is refused.
    pub fix_com: bool,
    /// Real Cartesian atom count of the surface.
    ///
    /// Default: `None`, which infers the count from a vector of at least two complete three-coordinate atoms.
    /// When it is set and [`Self::fix_com`] holds, it must be at least two and the vector must hold three coordinates for each atom.
    pub com_atoms: Option<NonZeroUsize>,
    /// How many recorded configurations to keep.
    ///
    /// The retained indices are deterministic and evenly distributed from
    /// zero through [`Self::samples`] minus one. Both endpoints are kept
    /// when this is greater than one. It must not exceed [`Self::samples`].
    /// Zero keeps nothing.
    pub retain: usize,
    /// Stop early when [`FreeEnergyProfile::barrier_error`] is at or below
    /// this. `None` runs one pass.
    pub target_error: Option<f64>,
    /// Most sampling passes, the first included, used to reach
    /// [`Self::target_error`]. Without a target there is one pass whatever
    /// this is, and `1` is also one pass.
    pub max_rounds: usize,
    /// Hard symmetry-unique region and optional additional predicates.
    pub region: Option<Arc<dyn Region>>,
    /// Largest displacement of one atom, in the length unit of the
    /// surface, between the plane minimum quenched from a sampled
    /// configuration and the one quenched from the path. Past it the
    /// configuration has left the basin of the path. `None` skips the test.
    pub max_jump: Option<f64>,
    /// The in-plane quench of [`Self::max_jump`]: its method, force
    /// tolerance, step cap and per-atom step, on the force with its part
    /// along the normal (and its center-of-mass part when held) removed.
    /// Reaching the step cap, or a stall of the method, ends the quench
    /// where it is.
    pub quench: RelaxConfig,
    /// Largest atom force left in the plane when [`pafi_frames`] relaxes a frame in its plane before sampling.
    /// Default 1e-4.
    /// It must be finite and positive.
    pub relax_tol: f64,
    /// Largest atom force left by the in-plane relaxation of the windowed jump test.
    /// The test runs when [`Self::window`] is at least 1 and [`Self::max_jump`] is set; a window of 0 leaves the quench basin test of [`Self::max_jump`] in charge of [`average_hyperplane`].
    /// Default 1e-2.
    /// It must be finite and positive.
    pub jump_tol: f64,
    /// Recorded samples between two tests of the windowed jump test.
    /// `0` leaves that test off and leaves the quench basin test in charge.
    /// A plane that keeps no window in its first pass halves this, up to four times, and thermalizes in windows of that length too.
    /// Default 0.
    pub window: usize,
}

with_setters!(PafiConfig {
    with_thermal => thermal: val f64,
    with_mobility => mobility: val f64,
    with_time_step => time_step: val f64,
    with_thermalize => thermalize: val usize,
    with_stride => stride: val usize,
    with_samples => samples: val usize,
    with_blocks => blocks: val usize,
    with_trajectories => trajectories: val usize,
    with_integrator => integrator: val PafiIntegrator,
    with_mean_force => mean_force: val PafiMeanForce,
    with_seed => seed: val u64,
    with_fix_com => fix_com: val bool,
    with_com_atoms => com_atoms: opt NonZeroUsize,
    with_retain => retain: val usize,
    with_target_error => target_error: opt f64,
    with_max_rounds => max_rounds: val usize,
    with_max_jump => max_jump: opt f64,
    with_quench => quench: val RelaxConfig,
    with_relax_tol => relax_tol: val f64,
    with_jump_tol => jump_tol: val f64,
    with_window => window: val usize,
});

impl PafiConfig {
    /// Restrict every fixed PAFI plane to a hard region.
    #[must_use]
    pub fn with_region(mut self, region: Arc<dyn Region>) -> Self {
        self.region = Some(region);
        self
    }
}

impl Default for PafiConfig {
    /// `kT` of 300 K in eV, unit mobility, time step 0.001, 200
    /// thermalization steps, one trajectory of 200 samples 5 steps apart
    /// in 5 blocks, the Leimkuhler-Matthews integrator, the reference-code
    /// mean-force estimator, seed 1, the center of mass held, 16 kept
    /// configurations, one pass, and a largest jump of 0.4 (Å), the
    /// `MaxJumpThresh` of Swinburne's reference code, quenched along the
    /// steepest-descent flow ([`Method::Ode12r`]) under the other
    /// [`RelaxConfig`] defaults.
    /// Frames are relaxed in their plane to a force of 1e-4 ([`PafiConfig::relax_tol`]), the quench of the jump test to 1e-2 ([`PafiConfig::jump_tol`]), and the windowed jump test is off ([`PafiConfig::window`] of 0).
    fn default() -> Self {
        Self {
            thermal: 0.02585,
            mobility: 1.0,
            time_step: 1.0e-3,
            thermalize: 200,
            stride: 5,
            samples: 200,
            blocks: 5,
            trajectories: 1,
            integrator: PafiIntegrator::LeimkuhlerMatthews,
            mean_force: PafiMeanForce::ReferenceCode,
            seed: 1,
            fix_com: true,
            com_atoms: None,
            retain: 16,
            target_error: None,
            max_rounds: 4,
            region: None,
            max_jump: Some(0.4),
            quench: RelaxConfig::default().with_method(Method::Ode12r),
            relax_tol: 1.0e-4,
            jump_tol: 1.0e-2,
            window: 0,
        }
    }
}

impl PafiConfig {
    pub(crate) fn check(&self) -> Result<(), SaddleError> {
        if !(self.thermal.is_finite() && self.thermal > 0.0) {
            return Err(SaddleError::Invalid(
                "PAFI kT must be finite and positive".into(),
            ));
        }
        if !(self.mobility.is_finite() && self.mobility > 0.0) {
            return Err(SaddleError::Invalid(
                "PAFI mobility must be finite and positive".into(),
            ));
        }
        self.checked_time_step()?;
        let drift = self.mobility * self.time_step;
        let variance = 2.0 * drift * self.thermal;
        if !(drift.is_finite() && variance.is_finite() && variance > 0.0) {
            return Err(SaddleError::Invalid(
                "PAFI mobility times time step, and twice that times kT, must stay inside the range of a double"
                    .into(),
            ));
        }
        if self.stride == 0
            || self.blocks < 2
            || self.samples / 2 < self.blocks
            || self.trajectories == 0
        {
            return Err(SaddleError::Invalid(
                "PAFI needs a positive stride and trajectory count, at least two blocks, and two samples per block".into(),
            ));
        }
        if self.retain > self.samples {
            return Err(SaddleError::Invalid(
                "PAFI cannot retain more configurations than its first-pass samples".into(),
            ));
        }
        if let Some(target) = self.target_error
            && !(target.is_finite() && target > 0.0)
        {
            return Err(SaddleError::Invalid(
                "PAFI target error must be finite and positive".into(),
            ));
        }
        if let Some(jump) = self.max_jump {
            if !(jump.is_finite() && jump > 0.0) {
                return Err(SaddleError::Invalid(
                    "PAFI largest jump must be finite and positive".into(),
                ));
            }
            self.quench.check()?;
        }
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(self.relax_tol) || !positive(self.jump_tol) {
            return Err(SaddleError::Invalid(
                "PAFI relaxation and jump tolerances must be finite and positive".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn checked_time_step(&self) -> Result<f64, SaddleError> {
        if self.time_step.is_finite() && self.time_step > 0.0 {
            Ok(self.time_step)
        } else {
            Err(SaddleError::Invalid(
                "PAFI time step must be finite and positive".into(),
            ))
        }
    }
}

/// Mean free-energy gradient on one hyperplane.
///
/// `gradient` is the average of `(∇E · t)(1 - ψ)` over the recorded
/// samples, in energy per unit of the path parameter, and `error` is its
/// standard error from block means. With more than one pass
/// ([`PafiConfig::target_error`]) the passes are combined by inverse
/// variance, `samples` and `n_eff` are summed, and `tau` is the largest.
/// With more than one trajectory ([`PafiConfig::trajectories`]) the
/// gradient is the mean of the trajectories and `error` the spread of
/// their means; `equilibration` is that of the first trajectory.
#[derive(Clone, Debug)]
pub struct HyperplaneAverage {
    /// `dF/ds` in energy per arc length.
    pub gradient: f64,
    /// Standard error from the block means.
    pub error: f64,
    /// Mean of `ψ = (x - X) · X'' / |t|²`. The paper's locality condition,
    /// its Eq. (6), is `1 - ψ > 0`.
    pub psi: f64,
    /// Recorded samples in the production run.
    pub samples: usize,
    /// Integrated autocorrelation time of the recorded series, in samples.
    pub tau: f64,
    /// `(samples - equilibration.discard) / max(1, 2 τ)`.
    pub n_eff: f64,
    /// Force evaluations spent on this plane, the quenches of
    /// [`PafiConfig::max_jump`] included, summed over rounds.
    pub evaluations: usize,
    /// Configurations kept from the recorded series, on the plane.
    ///
    /// There are [`PafiConfig::retain`] of them when each selected record
    /// has a position. The indices run from the first sample through the
    /// last, and both ends are kept when more than one is kept.
    pub retained: Vec<Array1<f64>>,
    /// Automated equilibration, correlation and split-half drift report.
    pub equilibration: EquilibrationReport,
    /// Thermalizations and stretches of the production run sampled again
    /// because they left the basin of the path ([`PafiConfig::max_jump`]),
    /// summed over rounds.
    pub rejected: usize,
    /// Quenches of the basin test ([`PafiConfig::max_jump`]) that ended
    /// without the force falling to [`RelaxConfig::force_tol`], summed
    /// over rounds: the solver stalled, or spent the step cap. Such a
    /// quench ends where it is and the basin test compares that point, so
    /// a nonzero count means some of the tests ran on points that were
    /// not converged.
    pub unconverged_quenches: usize,
}

/// Potential of mean force from the first plane.
///
/// The vectors have one entry per plane, in the order of the arcs given to
/// [`pafi_profile`]. The integral is the trapezoid rule over the planes, so
/// planes spaced wider than the scale on which `dF/ds` changes bias it. The
/// errors add the errors of the planes in quadrature, weighted by the
/// trapezoid weights, as if the planes were independent. They do not
/// include the error of the quadrature over the planes.
#[derive(Clone, Debug)]
pub struct FreeEnergyProfile {
    /// Arc length of each plane.
    pub arc: Vec<f64>,
    /// `dF/ds` on each plane.
    pub gradient: Vec<f64>,
    /// Standard error of `gradient`.
    pub gradient_error: Vec<f64>,
    /// `F(s)`, trapezoid-integrated from the first plane.
    pub free_energy: Vec<f64>,
    /// Propagated standard error of `free_energy`.
    pub free_energy_error: Vec<f64>,
    /// Maximum of the potential of mean force. The reactant is zero.
    pub barrier: f64,
    /// Standard error of `barrier`.
    pub barrier_error: f64,
    /// Index of that maximum.
    pub dividing: usize,
    /// Recorded samples, summed over planes and rounds.
    pub samples: usize,
}

impl FreeEnergyProfile {
    /// Barrier from the last plane back over the dividing plane,
    /// `F(dividing) - F(last)`, with the standard error of the trapezoid
    /// sum over the planes between them. A path whose last plane is the
    /// product minimum gives the reverse hop from the same samples.
    pub fn reverse_barrier(&self) -> (f64, f64) {
        let last = self.free_energy.len().saturating_sub(1);
        let mut weights = vec![0.0; self.arc.len()];
        for k in self.dividing + 1..=last {
            let span = self.arc[k] - self.arc[k - 1];
            weights[k - 1] += 0.5 * span;
            weights[k] += 0.5 * span;
        }
        let variance: f64 = weights
            .iter()
            .zip(&self.gradient_error)
            .map(|(w, e)| w * w * e * e)
            .sum();
        (
            self.free_energy[self.dividing] - self.free_energy[last],
            variance.sqrt(),
        )
    }

    /// [`balanced_barriers`] of [`Self::barrier`] and
    /// [`Self::reverse_barrier`] against `end_gap`, the free energy of the
    /// last end less that of the first, known apart from this profile.
    pub fn balanced(&self, end_gap: f64) -> Result<BalancedBarriers, SaddleError> {
        balanced_barriers(
            (self.barrier, self.barrier_error),
            self.reverse_barrier(),
            end_gap,
        )
    }

    /// [`anchored_barriers`] of [`Self::barrier`] and
    /// [`Self::reverse_barrier`] against `end_gap`, the free energy of the
    /// last end less that of the first, known apart from this profile.
    pub fn anchored(&self, end_gap: f64) -> Result<BalancedBarriers, SaddleError> {
        anchored_barriers(
            (self.barrier, self.barrier_error),
            self.reverse_barrier(),
            end_gap,
        )
    }
}

/// Both barriers of one path, made to differ by the free-energy
/// difference of its ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedBarriers {
    /// Barrier above the first end.
    pub forward: f64,
    /// Barrier above the last end, `end_gap` below [`Self::forward`].
    pub reverse: f64,
    /// Standard error of both: with half of [`Self::drift`] in quadrature
    /// from [`balanced_barriers`], that of the forward barrier from
    /// [`anchored_barriers`].
    pub error: f64,
    /// `forward - reverse - end_gap` of the inputs: what the integral adds
    /// to the free-energy difference of the ends.
    pub drift: f64,
}

/// Combine the forward and reverse barriers of one path given the
/// free-energy difference of its ends.
///
/// The barrier above the first plane and [`FreeEnergyProfile::reverse_barrier`]
/// above the last measure one dividing surface from the two ends, so their
/// difference is `end_gap`, the free energy of the last end less that of
/// the first, plus whatever the integral drifts along the path. With
/// `end_gap` known apart from the profile, `forward` and
/// `reverse + end_gap` are two estimates of one barrier. The result is
/// their inverse-variance mean, the reverse barrier `end_gap` below it, and
/// the drift. Half the drift is added to the error in quadrature: it is
/// what the mean moves when the whole drift lies on one side of the
/// dividing surface and the two estimates weigh alike; when it is known to
/// lie past it, [`anchored_barriers`] keeps the forward barrier instead.
/// `end_gap = 0` is a path between two equivalent states. Errors must be
/// positive.
pub fn balanced_barriers(
    forward: (f64, f64),
    reverse: (f64, f64),
    end_gap: f64,
) -> Result<BalancedBarriers, SaddleError> {
    check_barriers(forward, reverse, end_gap)?;
    let min_error = forward.1.min(reverse.1);
    let ratio_f = min_error / forward.1;
    let ratio_r = min_error / reverse.1;
    let weight_f = ratio_f * ratio_f;
    let weight_r = ratio_r * ratio_r;
    let total_weight = weight_f + weight_r;
    let mean =
        (weight_f / total_weight) * forward.0 + (weight_r / total_weight) * (reverse.0 + end_gap);
    let reverse_out = mean - end_gap;
    let drift = forward.0 - reverse.0 - end_gap;
    let error = rgsafemath_core::hypot_certified(min_error / total_weight.sqrt(), 0.5 * drift);
    if ![mean, reverse_out, error, drift]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(SaddleError::NonFinite("PAFI barrier"));
    }
    Ok(BalancedBarriers {
        forward: mean,
        reverse: reverse_out,
        error,
        drift,
    })
}

/// Both barriers of one path from its forward barrier and the free-energy
/// difference of its ends.
///
/// The forward barrier integrates the profile from the first plane to the
/// dividing surface and [`FreeEnergyProfile::reverse_barrier`] from there
/// to the last plane, so each carries the drift of its own stretch. With
/// `end_gap`, the free energy of the last end less that of the first,
/// known apart from the profile, the reverse barrier by detailed balance
/// is `forward - end_gap`, and only the forward stretch enters either. The
/// error is that of `forward`, and [`BalancedBarriers::drift`] still
/// reports `forward - reverse - end_gap`. It is the estimate to take over
/// [`balanced_barriers`] when the drift lies past the dividing surface, as
/// a path integrated again from its other end shows: the barriers from the
/// start of each integration then agree, and those from its end do not.
/// `end_gap = 0` is a path between two equivalent states. Errors must be
/// positive.
pub fn anchored_barriers(
    forward: (f64, f64),
    reverse: (f64, f64),
    end_gap: f64,
) -> Result<BalancedBarriers, SaddleError> {
    check_barriers(forward, reverse, end_gap)?;
    let reverse_out = forward.0 - end_gap;
    let drift = forward.0 - reverse.0 - end_gap;
    if ![forward.0, reverse_out, forward.1, drift]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(SaddleError::NonFinite("PAFI barrier"));
    }
    Ok(BalancedBarriers {
        forward: forward.0,
        reverse: reverse_out,
        error: forward.1,
        drift,
    })
}

fn check_barriers(
    forward: (f64, f64),
    reverse: (f64, f64),
    end_gap: f64,
) -> Result<(), SaddleError> {
    if ![forward.0, forward.1, reverse.0, reverse.1, end_gap]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(SaddleError::NonFinite("PAFI barrier"));
    }
    if !(forward.1 > 0.0 && reverse.1 > 0.0) {
        return Err(SaddleError::Invalid(
            "PAFI barrier errors must be positive".into(),
        ));
    }
    Ok(())
}

/// Sample one hyperplane and return the PAFI gradient.
///
/// With [`PafiConfig::max_jump`] set, the production run is cut into
/// [`PafiConfig::blocks`] stretches. The thermalized configuration and the
/// end of every stretch are quenched in the plane and compared with the
/// plane minimum quenched from the path; one atom farther than `max_jump`
/// means the configuration has left the basin of the path. A stretch that
/// left it is dropped and sampled again from the end of the last kept one,
/// and a thermalization from the path. Swinburne's reference code drops
/// such a trajectory the same way. More dropped stretches than there are
/// blocks is an error: the plane does not hold the system in the basin.
///
/// With [`PafiConfig::trajectories`] above one, the plane is sampled by
/// that many independent trajectories and the error is the spread of their
/// means. Trajectory `i` takes the seed `seed + 1000003 i`, which is no seed
/// of another plane or round of [`pafi_profile`].
pub fn average_hyperplane<S: PointSurface>(
    surface: &S,
    geometry: &PathGeometry,
    config: &PafiConfig,
) -> Result<HyperplaneAverage, SaddleError> {
    config.check()?;
    if config.window > 0 {
        return frames::average_windowed(surface, geometry, config);
    }
    if config.trajectories == 1 {
        return average_trajectory(surface, geometry, config);
    }
    let mut trajectories = Vec::with_capacity(config.trajectories);
    for index in 0..config.trajectories {
        let local = config.clone().with_trajectories(1).with_seed(
            config
                .seed
                .wrapping_add((index as u64).wrapping_mul(TRAJECTORY_SEED_STRIDE)),
        );
        trajectories.push(average_trajectory(surface, geometry, &local)?);
    }
    let count = trajectories.len() as f64;
    let gradient = trajectories
        .iter()
        .map(|trajectory| trajectory.gradient)
        .sum::<f64>()
        / count;
    let error = trajectories
        .iter()
        .map(|trajectory| {
            let residual = trajectory.gradient - gradient;
            residual * residual
        })
        .sum::<f64>()
        .sqrt()
        / count;
    let samples = trajectories
        .iter()
        .map(|trajectory| trajectory.samples)
        .sum();
    let psi = trajectories
        .iter()
        .map(|trajectory| trajectory.psi * trajectory.samples as f64)
        .sum::<f64>()
        / samples as f64;
    let mut retained = Vec::with_capacity(config.retain);
    for trajectory in &trajectories {
        let remaining = config.retain.saturating_sub(retained.len());
        retained.extend(trajectory.retained.iter().take(remaining).cloned());
    }
    Ok(HyperplaneAverage {
        gradient,
        error,
        psi,
        samples,
        tau: trajectories
            .iter()
            .map(|trajectory| trajectory.tau)
            .fold(0.0, f64::max),
        n_eff: trajectories.iter().map(|trajectory| trajectory.n_eff).sum(),
        evaluations: trajectories
            .iter()
            .map(|trajectory| trajectory.evaluations)
            .sum(),
        retained,
        equilibration: trajectories[0].equilibration.clone(),
        rejected: trajectories
            .iter()
            .map(|trajectory| trajectory.rejected)
            .sum(),
        unconverged_quenches: trajectories
            .iter()
            .map(|trajectory| trajectory.unconverged_quenches)
            .sum(),
    })
}

fn average_trajectory<S: PointSurface>(
    surface: &S,
    geometry: &PathGeometry,
    config: &PafiConfig,
) -> Result<HyperplaneAverage, SaddleError> {
    let mut sampler = PafiAnalyticSampler {
        surface,
        geometry,
        config,
        rejected: 0,
        unconverged: 0,
    };
    let layout = surface_layout(surface, geometry.positions.view());
    let mut average = average_hyperplane_with_layout(&mut sampler, geometry, config, layout)?;
    average.rejected = sampler.rejected;
    average.unconverged_quenches = sampler.unconverged;
    Ok(average)
}

/// Estimate the PAFI mean force from any constrained-ensemble engine.
pub fn average_hyperplane_with_sampler<E: HyperplaneSampler>(
    sampler: &mut E,
    geometry: &PathGeometry,
    config: &PafiConfig,
) -> Result<HyperplaneAverage, SaddleError> {
    average_hyperplane_with_layout(sampler, geometry, config, CartesianLayout::Unknown)
}

fn average_hyperplane_with_layout<E: HyperplaneSampler>(
    sampler: &mut E,
    geometry: &PathGeometry,
    config: &PafiConfig,
    layout: CartesianLayout,
) -> Result<HyperplaneAverage, SaddleError> {
    config.check()?;
    let n = geometry.positions.len();
    if geometry.tangent.len() != n || geometry.curvature.len() != n || geometry.jerk.len() != n {
        return Err(SaddleError::Shape(
            "PAFI path derivatives must match the position".into(),
        ));
    }
    if !geometry
        .tangent
        .iter()
        .chain(geometry.curvature.iter())
        .chain(geometry.jerk.iter())
        .all(|v| v.is_finite())
    {
        return Err(SaddleError::NonFinite("PAFI path geometry"));
    }
    let com_atoms = checked_com_atoms(config, n, layout)?;
    let path_plane = PathPlane::new(geometry, com_atoms.is_some())?;
    let plane = Hyperplane::from_path(geometry.positions.view(), path_plane.normal.view())?;
    let mut budget = HyperplaneSampleBudget::default()
        .with_thermal(config.thermal)
        .with_seed(config.seed)
        .with_thermalize(config.thermalize)
        .with_stride(config.stride)
        .with_samples(config.samples)
        .with_positions(true);
    if let Some(region) = &config.region {
        budget = budget.with_region(Arc::clone(region));
    }
    let ensemble = sampler.sample_hyperplane(&plane, &budget)?;
    estimate_pafi(ensemble, &path_plane, config)
}

/// The hyperplane `(x - X) · t = 0` through a point of the path.
struct PathPlane<'a> {
    geometry: &'a PathGeometry,
    /// `t`, less its center-of-mass part when that is held.
    normal: Array1<f64>,
    /// `dt/ds`, in the same center-of-mass quotient as `normal`.
    curvature: Array1<f64>,
    /// `d²t/ds²`, in the same center-of-mass quotient as `normal`.
    jerk: Array1<f64>,
    /// `|t|²`.
    nn: f64,
    hold_com: bool,
}

impl<'a> PathPlane<'a> {
    fn new(geometry: &'a PathGeometry, hold_com: bool) -> Result<Self, SaddleError> {
        let mut normal = geometry.tangent.clone();
        let mut curvature = geometry.curvature.clone();
        let mut jerk = geometry.jerk.clone();
        if hold_com {
            remove_com(&mut normal);
            remove_com(&mut curvature);
            remove_com(&mut jerk);
        }
        let nn = normal.dot(&normal);
        if !(nn.is_finite() && nn > 0.0) {
            return Err(SaddleError::Invalid("PAFI tangent vanishes".into()));
        }
        Ok(Self {
            geometry,
            normal,
            curvature,
            jerk,
            nn,
            hold_com,
        })
    }
}

fn checked_com_atoms(
    config: &PafiConfig,
    coordinates: usize,
    layout: CartesianLayout,
) -> Result<Option<NonZeroUsize>, SaddleError> {
    if !config.fix_com {
        return Ok(None);
    }
    let atoms = match layout {
        CartesianLayout::Unknown => match config.com_atoms {
            Some(atoms) => atoms,
            None if coordinates >= 6 && coordinates.is_multiple_of(3) => {
                match NonZeroUsize::new(coordinates / 3) {
                    Some(atoms) => atoms,
                    None => return Ok(None),
                }
            }
            None => return Ok(None),
        },
        CartesianLayout::Cartesian { atoms } => {
            if let Some(configured) = config.com_atoms
                && configured != atoms
            {
                return Err(SaddleError::Invalid(format!(
                    "PAFI centre-of-geometry atom count {} disagrees with surface count {}",
                    configured.get(),
                    atoms.get()
                )));
            }
            atoms
        }
        layout @ (CartesianLayout::Wrapped | CartesianLayout::NonCartesian) => {
            return Err(SaddleError::Invalid(format!(
                "PAFI centre-of-geometry removal is unsupported for {layout}; set fix_com=false"
            )));
        }
    };
    if atoms.get() < 2 {
        return Err(SaddleError::Invalid(
            "PAFI centre-of-geometry removal needs at least two atoms".into(),
        ));
    }
    let mismatch = || {
        SaddleError::Shape(format!(
            "PAFI centre-of-geometry removal has {coordinates} coordinates for {} configured atoms",
            atoms.get()
        ))
    };
    let expected = atoms.get().checked_mul(3).ok_or_else(mismatch)?;
    if coordinates != expected {
        return Err(mismatch());
    }
    Ok(Some(atoms))
}

/// The hyperplane [`average_hyperplane`] samples at `geometry`.
///
/// Its normal is the tangent of the path, less its centre-of-geometry part when [`PafiConfig::fix_com`] holds it, and points toward increasing path arc.
/// Hand it to [`pafi_transmission`] as the dividing plane of a profile from [`pafi_profile`].
pub fn pafi_plane(geometry: &PathGeometry, config: &PafiConfig) -> Result<Hyperplane, SaddleError> {
    config.check()?;
    let n = geometry.positions.len();
    if geometry.tangent.len() != n || geometry.curvature.len() != n || geometry.jerk.len() != n {
        return Err(SaddleError::Shape(
            "PAFI path derivatives must match the position".into(),
        ));
    }
    let com_atoms = checked_com_atoms(config, n, CartesianLayout::Unknown)?;
    let path_plane = PathPlane::new(geometry, com_atoms.is_some())?;
    Hyperplane::from_path(geometry.positions.view(), path_plane.normal.view())
}

/// Index of retained sample `ordinal` in a series of `samples`.
///
/// Zero when `retain` is at most one. Otherwise
/// `ordinal * (samples - 1) / (retain - 1)`, so the indices run from the
/// first record through the last and both ends are kept.
fn retention_index(ordinal: usize, samples: usize, retain: usize) -> usize {
    if retain <= 1 {
        0
    } else {
        (ordinal as u128 * (samples - 1) as u128 / (retain - 1) as u128) as usize
    }
}

fn estimate_pafi(
    ensemble: HyperplaneEnsemble,
    plane: &PathPlane<'_>,
    config: &PafiConfig,
) -> Result<HyperplaneAverage, SaddleError> {
    if ensemble.observations.len() != config.samples {
        return Err(SaddleError::Invalid(
            "PAFI engine did not return the requested samples".into(),
        ));
    }
    let psi_of = |sample: &HyperplaneObservation| {
        sample
            .position
            .as_ref()
            .map_or(sample.jacobian, |position| {
                (position - &plane.geometry.positions).dot(&plane.curvature) / plane.nn
            })
    };
    let observations = ensemble
        .observations
        .iter()
        .map(|sample| match (sample.pafi_gradient, &sample.position) {
            (Some(value), _) => Ok(value),
            (None, Some(position)) => {
                let slope = -sample.constraint_force * plane.nn.sqrt();
                mean_force(slope, position, plane, config).map(|(value, _)| value)
            }
            (None, None) if config.mean_force == PafiMeanForce::ReferenceCode => {
                Ok(-sample.constraint_force * plane.nn.sqrt() * (1.0 - sample.jacobian))
            }
            (None, None) => Err(SaddleError::Invalid(
                "the published PAFI estimator needs the sampled positions".into(),
            )),
        })
        .collect::<Result<Vec<f64>, SaddleError>>()?;
    if observations.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("PAFI projected gradient"));
    }
    let equilibration = equilibrate(
        &observations,
        config.thermalize,
        config.stride,
        config.blocks,
    )?;
    let kept_observations = &ensemble.observations[equilibration.discard..];
    let kept_values = &observations[equilibration.discard..];
    let psi = kept_observations.iter().map(psi_of).sum::<f64>() / kept_observations.len() as f64;
    // A gap of `div_ceil(samples, retain)` steps past records whenever
    // `retain` does not divide the series, so 64 out of 200 kept 50.
    // These indices hit both ends and stay within one step of even.
    let retain = config.retain.min(config.samples);
    let mut retained = Vec::with_capacity(retain);
    for (recorded, sample) in ensemble.observations.iter().enumerate() {
        if retained.len() < retain
            && recorded == retention_index(retained.len(), config.samples, retain)
            && let Some(position) = sample.position.as_ref()
        {
            retained.push(position.clone());
        }
    }
    let (gradient, error, _, _) = block_mean(kept_values, config.blocks);
    Ok(HyperplaneAverage {
        gradient,
        error,
        psi,
        samples: config.samples,
        tau: equilibration.tau,
        n_eff: equilibration.n_eff,
        evaluations: ensemble.evaluations,
        retained,
        equilibration,
        rejected: 0,
        unconverged_quenches: 0,
    })
}

struct PafiAnalyticSampler<'a, S> {
    surface: &'a S,
    geometry: &'a PathGeometry,
    config: &'a PafiConfig,
    /// Thermalizations and stretches the last request sampled again.
    rejected: usize,
    /// Quenches of the last request that ended short of the tolerance.
    unconverged: usize,
}

impl<S: PointSurface> HyperplaneSampler for PafiAnalyticSampler<'_, S> {
    fn sample_hyperplane(
        &mut self,
        plane: &Hyperplane,
        budget: &HyperplaneSampleBudget,
    ) -> Result<HyperplaneEnsemble, SaddleError> {
        let geometry = self.geometry;
        let config = self.config;
        let layout = surface_layout(self.surface, geometry.positions.view());
        let com_atoms = checked_com_atoms(config, geometry.positions.len(), layout)?;
        let path_plane = PathPlane::new(geometry, com_atoms.is_some())?;
        let mut rng = Rng::new(budget.seed);
        let walk = Walk {
            surface: self.surface,
            plane,
            region: budget.region.as_ref(),
            hold_com: path_plane.hold_com,
            drift_scale: config.mobility * config.time_step,
            thermal_scale: config.mobility * budget.thermal * config.time_step,
            integrator: config.integrator,
        };
        let mut evaluations = 0;
        let mut unconverged = 0;
        let basin = match config.max_jump {
            Some(_) => {
                let quench = walk.minimum(&geometry.positions, &config.quench)?;
                evaluations += quench.evaluations;
                unconverged += usize::from(!quench.converged);
                Some(quench.position)
            }
            None => None,
        };
        let mut rejected = 0;
        let mut left = |x: &Array1<f64>, evaluations: &mut usize| -> Result<bool, SaddleError> {
            let (Some(basin), Some(limit)) = (&basin, config.max_jump) else {
                return Ok(false);
            };
            let quench = walk.minimum(x, &config.quench)?;
            *evaluations += quench.evaluations;
            unconverged += usize::from(!quench.converged);
            if StopNorm::MaxAtom.of((&quench.position - basin).view()) <= limit {
                return Ok(false);
            }
            rejected += 1;
            if rejected > config.blocks {
                return Err(SaddleError::Solver(format!(
                    "PAFI plane at s = {} left the basin of the path {rejected} times",
                    geometry.arc
                )));
            }
            Ok(true)
        };
        let (mut x, mut noise) = loop {
            let mut x = geometry.positions.clone();
            let mut noise = walk.draw(x.len(), &mut rng);
            for _ in 0..budget.thermalize {
                let gradient = walk.gradient(&x)?;
                walk.step(&mut x, gradient, &mut noise, &mut rng)?;
            }
            evaluations += budget.thermalize;
            if !left(&x, &mut evaluations)? {
                break (x, noise);
            }
        };
        let stretch = budget.samples.div_ceil(config.blocks);
        let mut observations = Vec::with_capacity(budget.samples);
        let mut kept = (x.clone(), noise.clone());
        while observations.len() < budget.samples {
            let count = stretch.min(budget.samples - observations.len());
            let mut records = Vec::with_capacity(count);
            for _ in 0..count {
                for offset in 0..budget.stride {
                    let gradient = walk.gradient(&x)?;
                    if offset == 0 {
                        let (pafi_gradient, jacobian) =
                            projected_gradient(&gradient, &x, &path_plane, config)?;
                        if !pafi_gradient.is_finite() || !jacobian.is_finite() {
                            return Err(SaddleError::NonFinite("PAFI projected gradient"));
                        }
                        let mut record = HyperplaneObservation::default()
                            .with_constraint_force(-gradient.dot(&plane.normal()))
                            .with_pafi_gradient(pafi_gradient)
                            .with_jacobian(jacobian);
                        record.position = budget.positions.then(|| x.clone());
                        records.push(record);
                    }
                    walk.step(&mut x, gradient, &mut noise, &mut rng)?;
                }
            }
            evaluations += count * budget.stride;
            if left(&x, &mut evaluations)? {
                (x, noise) = kept.clone();
                continue;
            }
            observations.extend(records);
            kept = (x.clone(), noise.clone());
        }
        self.rejected = rejected;
        self.unconverged = unconverged;
        Ok(HyperplaneEnsemble::new(observations, evaluations, 1.0))
    }
}

/// Overdamped Langevin dynamics confined to a [`Hyperplane`].
struct Walk<'a, S> {
    surface: &'a S,
    plane: &'a Hyperplane,
    region: Option<&'a Arc<dyn Region>>,
    hold_com: bool,
    /// `μ dt`.
    drift_scale: f64,
    /// `μ kT dt`.
    thermal_scale: f64,
    integrator: PafiIntegrator,
}

impl<S: PointSurface> Walk<'_, S> {
    fn gradient(&self, x: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        let (_energy, gradient) = self.surface.eval(x.view())?;
        if gradient.len() != x.len() {
            return Err(SaddleError::Shape(
                "PAFI gradient must match the path".into(),
            ));
        }
        if !gradient.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("PAFI gradient"));
        }
        Ok(gradient)
    }

    /// Remove the part of `vector` along the normal, and its center-of-mass
    /// part when held.
    fn project(&self, vector: &mut Array1<f64>) {
        self.plane.project_in_place(vector);
        if self.hold_com {
            remove_com(vector);
            self.plane.project_in_place(vector);
        }
    }

    /// A standard normal vector in the plane.
    fn draw(&self, len: usize, rng: &mut Rng) -> Array1<f64> {
        let mut noise = Array1::from_shape_simple_fn(len, || rng.normal());
        self.project(&mut noise);
        noise
    }

    /// One step from `x`, where the gradient is `gradient`. With the
    /// Leimkuhler-Matthews integrator, Appl. Math. Res. Express 2013, 34
    /// (2013), doi:10.1093/amrx/abs010, Eq. (3), the noise is the sum of
    /// the draw of the last step, `noise`, and a new one, which replaces
    /// it; stationary averages are then second order in `dt`.
    /// Euler-Maruyama uses the new draw alone.
    fn step(
        &self,
        x: &mut Array1<f64>,
        gradient: Array1<f64>,
        noise: &mut Array1<f64>,
        rng: &mut Rng,
    ) -> Result<(), SaddleError> {
        let plane = self.plane;
        let mut drift = gradient;
        self.project(&mut drift);
        let fresh = self.draw(x.len(), rng);
        let random_step = match self.integrator {
            PafiIntegrator::EulerMaruyama => &fresh * (2.0 * self.thermal_scale).sqrt(),
            PafiIntegrator::LeimkuhlerMatthews => {
                (&*noise + &fresh) * (0.5 * self.thermal_scale).sqrt()
            }
        };
        let mut proposal = &*x - &(&drift * self.drift_scale) + &random_step;
        *noise = fresh;
        plane.restore_in_place(&mut proposal);
        if let Some(region) = self.region
            && let Some(violation) = region.violation(proposal.view())?
        {
            if let Some(penetration) = violation.penetration {
                let mut normal = TangentProjector::project(plane, violation.normal.view());
                let scale = normal.dot(&normal).sqrt();
                if !(scale.is_finite() && scale > 0.0) {
                    return Err(SaddleError::Invalid(
                        "region boundary has no PAFI in-plane normal".into(),
                    ));
                }
                normal /= scale;
                proposal.scaled_add(-2.0 * penetration / scale, &normal);
                plane.restore_in_place(&mut proposal);
                if !region.contains(proposal.view())? {
                    proposal = x.clone();
                }
            } else {
                proposal = x.clone();
            }
        }
        *x = proposal;
        Ok(())
    }

    /// The minimum in the plane that `quench` reaches from `start`, a
    /// [`descend`] on the gradient projected onto the plane.
    fn minimum(&self, start: &Array1<f64>, quench: &RelaxConfig) -> Result<Quenched, SaddleError> {
        let config = QuenchConfig::default()
            .with_method(quench.method.clone())
            .with_force_tol(quench.force_tol)
            .with_max_steps(quench.max_steps)
            .with_max_move(quench.max_atom_move)
            .with_initial_step(quench.initial_step);
        let n = start.len();
        let mut reached = descend(
            |x| {
                let (energy, mut gradient) = self.surface.eval(x)?;
                // `descend` refuses a gradient of another length.
                if gradient.len() == n {
                    self.project(&mut gradient);
                }
                Ok((energy, gradient))
            },
            start.view(),
            &config,
        )?;
        self.plane.restore_in_place(&mut reached.position);
        Ok(reached)
    }
}

/// Integrate plane gradients with the trapezoid rule.
///
/// `gradients` and `errors` have one entry for each of `arcs`, which must
/// strictly increase. `F` is zero at the first arc, the dividing plane is
/// the first maximum of `F` (the first arc if it never rises), and
/// [`FreeEnergyProfile::barrier`] is its value there. The errors are the
/// standard errors of the gradients, finite and not negative. A mismatch in
/// length is [`SaddleError::Shape`] and the rest [`SaddleError::Invalid`] or
/// [`SaddleError::NonFinite`]. [`FreeEnergyProfile::samples`] is 0.
///
/// [`pafi_profile`] calls this with its plane averages. Call it directly
/// to integrate gradients that came from somewhere else, such as the
/// reference code.
pub fn integrate_profile(
    arcs: &[f64],
    gradients: &[f64],
    errors: &[f64],
) -> Result<FreeEnergyProfile, SaddleError> {
    if arcs.len() < 2 || arcs.len() != gradients.len() || arcs.len() != errors.len() {
        return Err(SaddleError::Shape(
            "PAFI integration needs matching arcs, gradients and errors".into(),
        ));
    }
    let mut free = vec![0.0; arcs.len()];
    for i in 1..arcs.len() {
        let ds = arcs[i] - arcs[i - 1];
        if !(ds.is_finite() && ds > 0.0) {
            return Err(SaddleError::Invalid(
                "PAFI arcs must strictly increase".into(),
            ));
        }
        if !gradients[i].is_finite() || !gradients[i - 1].is_finite() {
            return Err(SaddleError::NonFinite("PAFI gradient"));
        }
        free[i] = free[i - 1] + 0.5 * (gradients[i - 1] + gradients[i]) * ds;
    }
    let free_error = prefix_errors(arcs, errors)?;
    let dividing = dividing_index(&free);
    Ok(FreeEnergyProfile {
        barrier: free[dividing],
        barrier_error: free_error[dividing],
        dividing,
        arc: arcs.to_vec(),
        gradient: gradients.to_vec(),
        gradient_error: errors.to_vec(),
        free_energy: free,
        free_energy_error: free_error,
        samples: 0,
    })
}

/// Sample every requested arc and integrate.
///
/// `arcs` are values of the path parameter, at least two and strictly
/// increasing, inside [`ArcPath::bounds`] (a value outside is
/// [`SaddleError::Invalid`]). The planes are sampled in parallel. Plane
/// `k` takes the seed [`PafiConfig::seed`] `+ k + 1`, so a profile is
/// reproducible and the planes do not share noise. The returned vector
/// holds one [`HyperplaneAverage`] per arc, in order.
///
/// An error from any plane ends the call: a failed [`PointSurface`]
/// evaluation, a vanishing tangent, a gradient of the wrong length or not
/// finite, or [`PafiConfig::max_jump`] rejecting more stretches than there
/// are blocks. Of several errors it returns the one of the first arc.
///
/// When [`PafiConfig::target_error`] is set, planes are resampled until the
/// barrier error is at or below that target or [`PafiConfig::max_rounds`]
/// is spent. Each later round takes between 2 and 8 times
/// [`PafiConfig::samples`], by the square of the ratio of the barrier error
/// to the target, with half the thermalization and fresh noise, and is
/// inverse-variance combined with the sum so far.
pub fn pafi_profile<S: PointSurface + Sync>(
    surface: &S,
    path: &ArcPath,
    arcs: &[f64],
    config: &PafiConfig,
) -> Result<(FreeEnergyProfile, Vec<HyperplaneAverage>), SaddleError> {
    if arcs.len() < 2 {
        return Err(SaddleError::Invalid(
            "PAFI needs at least two hyperplanes".into(),
        ));
    }
    let mut planes = sample_planes(surface, path, arcs, config, 0)?;
    let mut profile = profile_of(arcs, &planes)?;
    let rounds = config.max_rounds.max(1);
    let mut round = 1usize;
    while let Some(target) = config.target_error {
        if profile.barrier_error <= target || round >= rounds {
            break;
        }
        if profile.barrier_error <= 0.0 {
            break;
        }
        let requested = (profile.barrier_error / target).powi(2);
        let at_least_double = requested.max(2.0);
        let factor = at_least_double.min(8.0);
        let samples = checked_adaptive_samples(config.samples, factor)?;
        let minimum = config
            .blocks
            .checked_mul(2)
            .ok_or_else(|| SaddleError::Invalid("PAFI sample count overflows".into()))?;
        let extra = config
            .clone()
            .with_samples(samples.max(minimum))
            .with_thermalize(config.thermalize / 2)
            .with_target_error(None);
        let more = sample_planes(surface, path, arcs, &extra, round as u64 * 10_000)?;
        for (plane, added) in planes.iter_mut().zip(more) {
            let (gradient, error) =
                combine(plane.gradient, plane.error, added.gradient, added.error);
            plane.gradient = gradient;
            plane.error = error;
            plane.samples += added.samples;
            plane.evaluations += added.evaluations;
            plane.tau = plane.tau.max(added.tau);
            plane.n_eff += added.n_eff;
            plane.rejected += added.rejected;
            plane.unconverged_quenches += added.unconverged_quenches;
            if plane.retained.len() < config.retain {
                plane.retained.extend(added.retained);
            }
        }
        profile = profile_of(arcs, &planes)?;
        round += 1;
    }
    profile.samples = planes.iter().map(|plane| plane.samples).sum();
    Ok((profile, planes))
}

fn checked_adaptive_samples(samples: usize, factor: f64) -> Result<usize, SaddleError> {
    let scaled = (samples as f64) * factor;
    if !scaled.is_finite() || scaled >= usize::MAX as f64 {
        return Err(SaddleError::Invalid("PAFI sample count overflows".into()));
    }
    Ok(scaled.ceil() as usize)
}

fn sample_planes<S: PointSurface + Sync>(
    surface: &S,
    path: &ArcPath,
    arcs: &[f64],
    config: &PafiConfig,
    salt: u64,
) -> Result<Vec<HyperplaneAverage>, SaddleError> {
    try_map(arcs.len(), |index| {
        let geometry = path.geometry(arcs[index])?;
        let local = config.clone().with_seed(
            config
                .seed
                .wrapping_add(salt)
                .wrapping_add(index as u64)
                .wrapping_add(1),
        );
        average_hyperplane(surface, &geometry, &local)
    })
}

fn profile_of(
    arcs: &[f64],
    planes: &[HyperplaneAverage],
) -> Result<FreeEnergyProfile, SaddleError> {
    let gradients: Vec<f64> = planes.iter().map(|plane| plane.gradient).collect();
    let errors: Vec<f64> = planes.iter().map(|plane| plane.error).collect();
    integrate_profile(arcs, &gradients, &errors)
}

fn combine(mean_a: f64, error_a: f64, mean_b: f64, error_b: f64) -> (f64, f64) {
    let va = error_a * error_a;
    let vb = error_b * error_b;
    if va == 0.0 && vb == 0.0 {
        return (0.5 * (mean_a + mean_b), 0.0);
    }
    if va == 0.0 {
        return (mean_a, 0.0);
    }
    if vb == 0.0 {
        return (mean_b, 0.0);
    }
    let weight_a = 1.0 / va;
    let weight_b = 1.0 / vb;
    let mean = (weight_a * mean_a + weight_b * mean_b) / (weight_a + weight_b);
    let error = (1.0 / (weight_a + weight_b)).sqrt();
    (mean, error)
}

/// Integral of `∇E · dX/ds` with the system held on the path.
///
/// Every span between neighboring `arcs` is cut into 64 parts and the
/// trapezoid rule applied, so the arcs need not be the frames. The returned
/// profile has 64 planes per span and the last arc, its errors are zero,
/// and [`FreeEnergyProfile::samples`] is 0. `arcs` must be at least two and
/// strictly increasing, and the surface needs only [`PointSurface::eval`].
///
/// The integral is the energy along the spline, `E(X(s)) - E(X(s0))` up to
/// the quadrature, and passes through the image energies at the frames.
/// On a converged minimum-energy path the force in each hyperplane
/// vanishes, so this is also the zero-temperature limit of the PAFI
/// integral and reproduces the potential barrier. Compare
/// [`FreeEnergyProfile::barrier`] of this profile with the highest image
/// energy less the first before sampling: a path that is not a
/// minimum-energy path, or a surface that is not the one the images were
/// relaxed on, shows there.
pub fn zero_temperature_barrier<S: PointSurface>(
    surface: &S,
    path: &ArcPath,
    arcs: &[f64],
) -> Result<FreeEnergyProfile, SaddleError> {
    if arcs.len() < 2 {
        return Err(SaddleError::Invalid(
            "the zero-temperature integral needs at least two points".into(),
        ));
    }
    let arcs = dense_arcs(arcs, 64);
    let mut gradients = Vec::with_capacity(arcs.len());
    let errors = vec![0.0; arcs.len()];
    for arc in &arcs {
        let geometry = path.geometry(*arc)?;
        let (_energy, gradient) = surface.eval(geometry.positions.view())?;
        if gradient.len() != geometry.tangent.len() {
            return Err(SaddleError::Shape(
                "zero-temperature gradient must match the path".into(),
            ));
        }
        gradients.push(gradient.dot(&geometry.tangent));
    }
    integrate_profile(&arcs, &gradients, &errors)
}

/// `parts` samples on every span. One trapezoid per image is not enough
/// when the directional derivative curves, and the integral then sits
/// below the barrier.
fn dense_arcs(arcs: &[f64], parts: usize) -> Vec<f64> {
    let parts = parts.max(1);
    let mut dense = Vec::with_capacity(arcs.len().saturating_mul(parts));
    for window in arcs.windows(2) {
        for k in 0..parts {
            dense.push(window[0] + (window[1] - window[0]) * (k as f64) / parts as f64);
        }
    }
    if let Some(last) = arcs.last() {
        dense.push(*last);
    }
    dense
}

fn prefix_errors(arcs: &[f64], errors: &[f64]) -> Result<Vec<f64>, SaddleError> {
    let mut out = vec![0.0; arcs.len()];
    for (i, slot) in out.iter_mut().enumerate().skip(1) {
        let mut used = vec![0.0; arcs.len()];
        for k in 1..=i {
            let span = arcs[k] - arcs[k - 1];
            used[k - 1] += 0.5 * span;
            used[k] += 0.5 * span;
        }
        let mut variance = 0.0;
        for j in 0..=i {
            let sigma = errors[j];
            if !(sigma.is_finite() && sigma >= 0.0) {
                return Err(SaddleError::Invalid(
                    "PAFI gradient error must be finite and non-negative".into(),
                ));
            }
            variance += used[j] * used[j] * sigma * sigma;
        }
        *slot = variance.sqrt();
    }
    Ok(out)
}

fn dividing_index(free: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..free.len() {
        if free[i] > free[best] {
            best = i;
        }
    }
    best
}

/// The selected Eq. (8) estimator and
/// `ψ = (x - X) · X'' / |t|²` for the plane normal `t`.
fn projected_gradient(
    gradient: &Array1<f64>,
    x: &Array1<f64>,
    plane: &PathPlane<'_>,
    config: &PafiConfig,
) -> Result<(f64, f64), SaddleError> {
    mean_force(gradient.dot(&plane.normal), x, plane, config)
}

/// [`projected_gradient`] from the slope `∇E · t`.
fn mean_force(
    slope: f64,
    x: &Array1<f64>,
    plane: &PathPlane<'_>,
    config: &PafiConfig,
) -> Result<(f64, f64), SaddleError> {
    let deviation = x - &plane.geometry.positions;
    let curvature_deviation = deviation.dot(&plane.curvature);
    let psi = curvature_deviation / plane.nn;
    let paper_psi = 1.0 - psi;
    let force = slope * paper_psi;
    match config.mean_force {
        PafiMeanForce::ReferenceCode => Ok((force, psi)),
        PafiMeanForce::PublishedEquation8 => {
            if !(paper_psi.is_finite() && paper_psi > 0.0) {
                return Err(SaddleError::Solver(format!(
                    "PAFI locality condition failed at s = {}: psi = {paper_psi}",
                    plane.geometry.arc
                )));
            }
            // At fixed x, q = (x-X)·X'', n = X'·X':
            // q' = (x-X)·X''' - X'·X'', n' = 2 X'·X''.
            let tangent_curvature = plane.normal.dot(&plane.curvature);
            let q_derivative = deviation.dot(&plane.jerk) - tangent_curvature;
            let norm_derivative = 2.0 * tangent_curvature;
            let paper_psi_derivative =
                -q_derivative / plane.nn + curvature_deviation * norm_derivative / plane.nn.powi(2);
            let jacobian =
                config.thermal * (paper_psi_derivative / paper_psi - tangent_curvature / plane.nn);
            Ok((force + jacobian, psi))
        }
    }
}

pub(crate) fn remove_com(vector: &mut Array1<f64>) {
    let n = vector.len() / 3;
    if n == 0 {
        return;
    }
    let mut mean = [0.0; 3];
    for atom in 0..n {
        for c in 0..3 {
            mean[c] += vector[3 * atom + c];
        }
    }
    for value in &mut mean {
        *value /= n as f64;
    }
    for atom in 0..n {
        for c in 0..3 {
            vector[3 * atom + c] -= mean[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn default_com_removal_preserves_uncertified_surface_behavior() {
        let default = PafiConfig::default();
        assert_eq!(
            checked_com_atoms(&default, 3, CartesianLayout::Unknown).unwrap(),
            None
        );
        assert_eq!(
            checked_com_atoms(&default, 6, CartesianLayout::Unknown)
                .unwrap()
                .map(NonZeroUsize::get),
            Some(2)
        );
        let explicit_one = default.with_com_atoms(NonZeroUsize::new(1).unwrap());
        let error = checked_com_atoms(&explicit_one, 3, CartesianLayout::Unknown)
            .expect_err("one atom cannot have its only translation removed");
        assert!(error.to_string().contains("at least two atoms"));
        let wrapped = checked_com_atoms(&PafiConfig::default(), 6, CartesianLayout::Wrapped)
            .expect_err("a wrapped ring has no single center of mass");
        assert!(wrapped.to_string().contains("fix_com=false"));
    }

    #[derive(Default)]
    struct RecordingSampler {
        planes: Vec<Hyperplane>,
    }

    impl HyperplaneSampler for RecordingSampler {
        fn sample_hyperplane(
            &mut self,
            plane: &Hyperplane,
            budget: &HyperplaneSampleBudget,
        ) -> Result<HyperplaneEnsemble, SaddleError> {
            self.planes.push(plane.clone());
            let observations = (0..budget.samples)
                .map(|_| {
                    HyperplaneObservation::default()
                        .with_constraint_force(-1.0)
                        .with_pafi_gradient(1.0)
                        .with_position(plane.point().to_owned())
                })
                .collect();
            Ok(HyperplaneEnsemble::new(observations, budget.samples, 1.0))
        }
    }

    /// `μ dt` scales the drift of a step and `2 μ kT dt` is the variance of
    /// its noise. When the variance underflows the walk has no noise, and
    /// the mean force it reports has an error of zero.
    #[test]
    fn a_step_outside_the_range_of_a_double_is_refused() {
        for (mobility, time_step, ok) in [
            (1.0, 1.0e-3, true),
            (1.0e200, 1.0e200, false),
            (1.0e-200, 1.0e-200, false),
        ] {
            let checked = PafiConfig::default()
                .with_mobility(mobility)
                .with_time_step(time_step)
                .check();
            assert_eq!(
                checked.is_ok(),
                ok,
                "mobility {mobility}, time step {time_step}: {checked:?}"
            );
        }
    }

    /// Two samples per block of this count pass the largest integer.
    #[test]
    fn a_block_count_past_half_the_largest_integer_is_refused() {
        let config = PafiConfig::default().with_blocks(usize::MAX / 2 + 1);
        assert!(config.check().is_err());
    }

    #[test]
    fn pafi_hands_the_sampler_one_unchanged_path_plane() {
        let geometry = PathGeometry {
            positions: array![0.3, -0.4],
            tangent: array![2.0, 0.0],
            curvature: Array1::zeros(2),
            jerk: Array1::zeros(2),
            arc: 0.7,
        };
        let config = PafiConfig::default()
            .with_thermalize(0)
            .with_samples(40)
            .with_blocks(4);
        let mut sampler = RecordingSampler::default();
        average_hyperplane_with_sampler(&mut sampler, &geometry, &config).unwrap();
        assert_eq!(sampler.planes.len(), 1);
        assert_eq!(sampler.planes[0].point(), geometry.positions);
        assert_eq!(sampler.planes[0].normal(), array![1.0, 0.0]);
    }
}

#[cfg(test)]
mod estimator_tests {
    use ndarray::Array1;

    use super::{PafiConfig, PafiMeanForce, PathGeometry, PathPlane, projected_gradient};

    #[test]
    fn published_estimator_includes_the_analytic_jacobian() {
        let geometry = PathGeometry {
            positions: Array1::zeros(2),
            tangent: Array1::from_vec(vec![1.0, 1.0]),
            curvature: Array1::from_vec(vec![0.0, 1.0]),
            jerk: Array1::zeros(2),
            arc: 1.0,
        };
        let plane = PathPlane::new(&geometry, false).expect("plane");
        let x = Array1::from_vec(vec![-0.2, 0.2]);
        let gradient = Array1::zeros(2);
        let reference = PafiConfig::default()
            .with_thermal(0.3)
            .with_mean_force(PafiMeanForce::ReferenceCode);
        let published = reference
            .clone()
            .with_mean_force(PafiMeanForce::PublishedEquation8);
        let (reference_force, reference_deviation) =
            projected_gradient(&gradient, &x, &plane, &reference).expect("reference estimator");
        let (published_force, published_deviation) =
            projected_gradient(&gradient, &x, &plane, &published).expect("published estimator");
        let roundoff = 128.0 * f64::EPSILON;
        assert!(reference_force.abs() <= roundoff);
        assert!((reference_deviation - 0.1).abs() <= roundoff);
        assert!((published_deviation - reference_deviation).abs() <= roundoff);
        assert!((published_force - 0.05).abs() <= roundoff);
    }

    #[test]
    fn published_estimator_enforces_the_paper_locality_condition() {
        let geometry = PathGeometry {
            positions: Array1::zeros(2),
            tangent: Array1::from_vec(vec![1.0, 1.0]),
            curvature: Array1::from_vec(vec![0.0, 1.0]),
            jerk: Array1::zeros(2),
            arc: 1.0,
        };
        let plane = PathPlane::new(&geometry, false).expect("plane");
        let config = PafiConfig::default().with_mean_force(PafiMeanForce::PublishedEquation8);
        let error = projected_gradient(
            &Array1::zeros(2),
            &Array1::from_vec(vec![-2.0, 2.0]),
            &plane,
            &config,
        )
        .expect_err("zero paper psi violates locality");
        assert!(error.to_string().contains("locality condition"));
    }
}

#[cfg(test)]
mod retention_tests {
    use super::{PafiConfig, SaddleError, retention_index};

    fn indices(samples: usize, retain: usize) -> Vec<usize> {
        (0..retain)
            .map(|ordinal| retention_index(ordinal, samples, retain))
            .collect()
    }

    #[test]
    fn retained_indices_cover_a_nondivisible_request() {
        let got = indices(200, 64);
        assert_eq!(got.len(), 64);
        assert_eq!(got.first().copied(), Some(0));
        assert_eq!(got.last().copied(), Some(199));
        let mut gaps = [0usize; 5];
        for pair in got.windows(2) {
            gaps[pair[1] - pair[0]] += 1;
        }
        assert_eq!(gaps[3], 53);
        assert_eq!(gaps[4], 10);
        assert_eq!(indices(8, 8), (0..8).collect::<Vec<_>>());
        assert_eq!(indices(8, 1), vec![0]);
        assert!(matches!(
            PafiConfig::default().with_retain(201).check(),
            Err(SaddleError::Invalid(message))
                if message
                    == "PAFI cannot retain more configurations than its first-pass samples"
        ));
    }
}
