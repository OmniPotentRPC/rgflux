//! The transmission coefficient of a dividing plane from short
//! trajectories.
//!
//! Each shot starts from a configuration of the plane's own ensemble with
//! a velocity from the flux-weighted Maxwell–Boltzmann distribution,
//! `(ν · v)₊ exp(-vᵀ M v / 2kT)`, and is run forward with that velocity
//! and backward with its reverse; the backward half stands for the past
//! of the crossing. With `h_P` one in the product state:
//!
//! - [`Counting::Final`] is the reactive flux of Bennett (1977) and
//!   Chandler, J. Chem. Phys. 68, 2959 (1978),
//!   `κ(t) = ⟨(ν · v) h_P(t)⟩ / ⟨(ν · v)₊⟩` over the Maxwell–Boltzmann
//!   distribution at the plane. By time reversal, a start with `ν · v < 0`
//!   is a start with `ν · v > 0` run backward, which folds both halves onto
//!   the flux-weighted one: `κ(t) = ⟨h_P(t) - h_P(-t)⟩`. A shot scores minus
//!   one, zero or one.
//! - [`Counting::FirstCrossing`] is the effective positive flux of van
//!   Erp, Moroni and Bolhuis, J. Chem. Phys. 118, 7762 (2003),
//!   doi:10.1063/1.1562614, after Anderson, J. Chem. Phys. 58, 4684
//!   (1973), doi:10.1063/1.1679032: `κ(t) = ⟨χ_R(-t) h_P(t)⟩`, where
//!   `χ_R(-t)` is one when the past reaches the reactant without crossing
//!   the plane again. A reactive trajectory then counts once, at its first
//!   crossing, and a shot scores zero or one, which keeps the variance
//!   down when trajectories recross many times.
//!
//! The two agree once the halves are long enough to commit every
//! trajectory to a state, up to the returns that begin and end within one
//! time step. First crossings miss them and come out higher by a bound that
//! [`crate::kappa::first_crossing`] gives.
//!
//! The end state is the side of the plane ([`EndState::Side`]) or the
//! basin that a quench from the configuration reaches
//! ([`EndState::Quench`]): steepest-descent flow to a minimum, then the
//! state of the nearest reference minimum. The distance to the references
//! can be the intensive permutation-invariant one of Goswami and Jónsson,
//! ChemPhysChem 27, e202500730 (2026), doi:10.1002/cphc.202500730
//! ([`crate::kappa::PermutationDistance`]), so that configurations that
//! differ only in which like atoms sit on which sites are one state. A
//! trajectory still near the plane at the end is counted by its basin rather
//! than by the side it happens to be on.
//!
//! The dynamics is Langevin BAOAB with a mass for every coordinate, and
//! Newtonian when the friction is zero. It must be the dynamics that `κ`
//! corrects: for a Langevin thermostat the same friction, since `κ`
//! depends on it (Kramers, Physica 7, 284 (1940)). On a Cartesian surface
//! with masses, the velocities are drawn and the noise added in the
//! mass-weighted frame, so the trajectories are those of the
//! mass-weighted surface with unit masses, step for step.

use ndarray::{Array1, Array2, ArrayView1, Zip};

use crate::kappa::first_crossing::Counting;
use crate::kappa::quench::{Basins, Endpoint};
use crate::kappa::surface::Transmission;
use crate::parallel::try_map;
use rgsaddle::error::SaddleError;
use rgsaddle::mass_metric::MassMetric;
use rgsaddle::minmode::PointSurface;
use rgsaddle::projector::{Hyperplane, orthonormal_rows};
use rgsaddle::stats::{Rng, block_mean};

/// A transmission coefficient and its standard error, the factor
/// [`OhTstRate::transmitted`](crate::ohtst::OhTstRate::transmitted) applies.
pub trait TransmissionEstimate {
    /// `κ` and its standard error.
    fn kappa(&self) -> (f64, f64);
}

impl TransmissionEstimate for Transmission {
    fn kappa(&self) -> (f64, f64) {
        (self.kappa, self.error)
    }
}

/// How the end of a half trajectory is assigned to a state.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum EndState {
    /// The side of the plane: the reactant behind it, the product ahead.
    #[default]
    Side,
    /// The basin that a quench from the configuration reaches.
    Quench(Box<Basins>),
}

impl From<Basins> for EndState {
    fn from(basins: Basins) -> Self {
        Self::Quench(Box::new(basins))
    }
}

/// Shooting from one plane.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TransmissionConfig {
    /// `kT` in the energy unit of the surface.
    pub thermal: f64,
    /// Langevin friction `γ` in inverse time. Zero is Newtonian.
    pub friction: f64,
    /// BAOAB time step.
    pub time_step: f64,
    /// Steps of each half, forward and backward.
    pub steps: usize,
    /// Steps between checkpoints, where the end state is assigned and
    /// `κ(t)` recorded. The last step is always a checkpoint.
    pub check_every: usize,
    /// A half ends once this many checkpoints in a row agree on a state,
    /// which keeps slow returns from a shallow well out of `κ`. The window
    /// must outlast the time a trajectory lingers at the barrier: a shorter
    /// one commits trajectories that cross back later and raises `κ`. Zero
    /// runs every half to the last step.
    pub commit: usize,
    /// Shots, spread evenly over the starts in their order, so that the
    /// shots from one start are consecutive.
    pub shots: usize,
    /// Most blocks of consecutive shots for the standard error. Blocks
    /// are widened to twice the autocorrelation time of the shots, which
    /// correlated starts or repeated ones lengthen.
    pub blocks: usize,
    /// Seed of the velocities and the noise; shot `i` uses the seed plus
    /// `i`, so the result does not depend on the number of threads.
    pub seed: u64,
    /// The mass of every coordinate of a Cartesian surface. `None` for
    /// mass-weighted coordinates, where every mass is one.
    pub masses: Option<Vec<f64>>,
    /// Which crossings count.
    pub counting: Counting,
    /// How the end of a half is assigned.
    pub end_state: EndState,
    /// Draw no velocity and add no noise along the surface's excluded
    /// modes at the start, such as rigid translations.
    pub hold_excluded: bool,
}

impl Default for TransmissionConfig {
    fn default() -> Self {
        Self {
            thermal: 0.02585,
            friction: 0.0,
            time_step: 0.05,
            steps: 400,
            check_every: 40,
            commit: 0,
            shots: 256,
            blocks: 16,
            seed: 1,
            masses: None,
            counting: Counting::FirstCrossing,
            end_state: EndState::Side,
            hold_excluded: true,
        }
    }
}

impl TransmissionConfig {
    /// Set [`Self::thermal`].
    #[must_use]
    pub fn with_thermal(mut self, thermal: f64) -> Self {
        self.thermal = thermal;
        self
    }

    /// Set [`Self::friction`].
    #[must_use]
    pub fn with_friction(mut self, friction: f64) -> Self {
        self.friction = friction;
        self
    }

    /// Set [`Self::time_step`].
    #[must_use]
    pub fn with_time_step(mut self, time_step: f64) -> Self {
        self.time_step = time_step;
        self
    }

    /// Set [`Self::steps`].
    #[must_use]
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Set [`Self::check_every`].
    #[must_use]
    pub fn with_check_every(mut self, check_every: usize) -> Self {
        self.check_every = check_every;
        self
    }

    /// Set [`Self::commit`].
    #[must_use]
    pub fn with_commit(mut self, commit: usize) -> Self {
        self.commit = commit;
        self
    }

    /// Set [`Self::shots`].
    #[must_use]
    pub fn with_shots(mut self, shots: usize) -> Self {
        self.shots = shots;
        self
    }

    /// Set [`Self::blocks`].
    #[must_use]
    pub fn with_blocks(mut self, blocks: usize) -> Self {
        self.blocks = blocks;
        self
    }

    /// Set [`Self::seed`].
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set [`Self::masses`].
    #[must_use]
    pub fn with_masses(mut self, masses: Vec<f64>) -> Self {
        self.masses = Some(masses);
        self
    }

    /// Set [`Self::counting`].
    #[must_use]
    pub fn with_counting(mut self, counting: Counting) -> Self {
        self.counting = counting;
        self
    }

    /// Set [`Self::end_state`].
    #[must_use]
    pub fn with_end_state(mut self, end_state: EndState) -> Self {
        self.end_state = end_state;
        self
    }

    /// Set [`Self::hold_excluded`].
    #[must_use]
    pub fn with_hold_excluded(mut self, hold_excluded: bool) -> Self {
        self.hold_excluded = hold_excluded;
        self
    }

    pub(crate) fn check(&self, n: usize) -> Result<(), SaddleError> {
        if !(self.thermal.is_finite() && self.thermal > 0.0) {
            return Err(SaddleError::Invalid(
                "shooting kT must be finite and positive".into(),
            ));
        }
        if !(self.friction.is_finite() && self.friction >= 0.0) {
            return Err(SaddleError::Invalid(
                "shooting friction must be finite and non-negative".into(),
            ));
        }
        if !(self.time_step.is_finite() && self.time_step > 0.0) || self.steps == 0 {
            return Err(SaddleError::Invalid(
                "shooting needs a positive time step and at least one step".into(),
            ));
        }
        if self.check_every == 0 || self.blocks < 2 || self.shots < self.blocks {
            return Err(SaddleError::Invalid(
                "shooting needs a checkpoint interval, two blocks and a shot per block".into(),
            ));
        }
        if let Some(masses) = &self.masses
            && (masses.len() != n || !masses.iter().all(|m| m.is_finite() && *m > 0.0))
        {
            return Err(SaddleError::Invalid(
                "shooting needs one positive mass per coordinate".into(),
            ));
        }
        if let EndState::Quench(basins) = &self.end_state {
            basins.check(n)?;
        }
        Ok(())
    }
}

/// `κ` from shooting, with `κ(t)` and the counts behind it.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TransmissionCoefficient {
    /// `κ` at the end of the halves.
    pub kappa: f64,
    /// Block standard error of [`Self::kappa`].
    pub error: f64,
    /// Times of the checkpoints.
    pub time: Vec<f64>,
    /// `κ(t)` at those times.
    pub kappa_of_t: Vec<f64>,
    /// Assigned final-time score of each shot, in shot order.
    ///
    /// These are the observations averaged into [`Self::kappa`].
    /// They allow callers to inspect the block-size plateau without repeating the trajectories.
    pub scores: Vec<f64>,
    /// Shots whose halves both reached a state at the end, the ones in
    /// [`Self::kappa`] and [`Self::scores`].
    pub shots: usize,
    /// Shots left out because a half ended in no state: the quench did
    /// not converge or found neither state.
    pub unassigned: usize,
    /// Shots from the reactant into the product.
    pub reactive: usize,
    /// Backward halves that crossed the plane again.
    pub recrossed: usize,
    /// Surface evaluations, quenches included.
    pub evaluations: usize,
}

impl TransmissionEstimate for TransmissionCoefficient {
    fn kappa(&self) -> (f64, f64) {
        (self.kappa, self.error)
    }
}

/// Engine boundary for unconstrained shooting from hyperplane samples.
///
/// Implementations own velocity generation, unconstrained propagation,
/// deterministic seed mapping and basin classification. The operation is
/// separate from [`rgsaddle::HyperplaneSampler`] because constrained sampling
/// cannot supply a recrossing correction.
pub trait HyperplaneDynamics {
    /// Shoot trajectories from `starts` and estimate the transmission
    /// coefficient of `plane`.
    fn shoot_hyperplane(
        &mut self,
        plane: &Hyperplane,
        starts: &[Array1<f64>],
        config: &TransmissionConfig,
    ) -> Result<TransmissionCoefficient, SaddleError>;
}

/// Analytic [`PointSurface`] reference implementation of
/// [`HyperplaneDynamics`].
pub struct AnalyticSurfaceDynamics<'a, S> {
    surface: &'a S,
}

impl<'a, S: PointSurface> AnalyticSurfaceDynamics<'a, S> {
    /// Bind unconstrained shooting to `surface`.
    pub fn new(surface: &'a S) -> Self {
        Self { surface }
    }
}

impl<S: PointSurface> HyperplaneDynamics for AnalyticSurfaceDynamics<'_, S> {
    fn shoot_hyperplane(
        &mut self,
        plane: &Hyperplane,
        starts: &[Array1<f64>],
        config: &TransmissionConfig,
    ) -> Result<TransmissionCoefficient, SaddleError> {
        analytic_transmission_coefficient(self.surface, plane, starts, config)
    }
}

/// Shoot from `starts`, configurations of `plane`'s ensemble, and return
/// the transmission coefficient of the plane. The starts are projected
/// onto the plane; its normal points to the product.
pub fn transmission_coefficient<D: HyperplaneDynamics>(
    dynamics: &mut D,
    plane: &Hyperplane,
    starts: &[Array1<f64>],
    config: &TransmissionConfig,
) -> Result<TransmissionCoefficient, SaddleError> {
    dynamics.shoot_hyperplane(plane, starts, config)
}

/// Analytic-surface compatibility wrapper for [`transmission_coefficient`].
#[deprecated(
    since = "0.5.0",
    note = "construct AnalyticSurfaceDynamics and call transmission_coefficient"
)]
pub fn transmission_coefficient_on_surface<S: PointSurface>(
    surface: &S,
    plane: &Hyperplane,
    starts: &[Array1<f64>],
    config: &TransmissionConfig,
) -> Result<TransmissionCoefficient, SaddleError> {
    let mut dynamics = AnalyticSurfaceDynamics::new(surface);
    transmission_coefficient(&mut dynamics, plane, starts, config)
}

fn analytic_transmission_coefficient<S: PointSurface>(
    surface: &S,
    plane: &Hyperplane,
    starts: &[Array1<f64>],
    config: &TransmissionConfig,
) -> Result<TransmissionCoefficient, SaddleError> {
    let n = plane.dim();
    config.check(n)?;
    if starts.is_empty() {
        return Err(SaddleError::Invalid(
            "shooting needs at least one start on the plane".into(),
        ));
    }
    if starts.iter().any(|s| s.len() != n) {
        return Err(SaddleError::Shape(
            "a start differs in length from the plane".into(),
        ));
    }
    let checkpoints = checkpoint_steps(config);
    let shooter = Shooter::new(surface, plane, config, &checkpoints)?;
    let shots: Vec<Shot> = try_map(config.shots, |shot| {
        let start = plane.project(starts[shot * starts.len() / config.shots].view());
        shooter.shot(&start, config.seed.wrapping_add(shot as u64))
    })?;

    let last = checkpoints.len() - 1;
    let mut kappa_of_t = Vec::with_capacity(checkpoints.len());
    for k in 0..checkpoints.len() {
        let values: Vec<f64> = shots.iter().filter_map(|s| s.values[k]).collect();
        kappa_of_t.push(if values.is_empty() {
            f64::NAN
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        });
    }
    let finals: Vec<f64> = shots.iter().filter_map(|s| s.values[last]).collect();
    if finals.len() < config.blocks {
        return Err(SaddleError::Invalid(
            "fewer shots reached a state than there are blocks".into(),
        ));
    }
    let assigned = finals.len();
    let reactive = finals.iter().filter(|value| **value > 0.5).count();
    let (_, error, _, _) = block_mean(&finals, config.blocks);
    Ok(TransmissionCoefficient {
        kappa: kappa_of_t[last],
        error,
        time: checkpoints
            .iter()
            .map(|&s| s as f64 * config.time_step)
            .collect(),
        kappa_of_t,
        scores: finals,
        shots: assigned,
        unassigned: shots.len() - assigned,
        reactive,
        recrossed: shots.iter().filter(|s| s.recrossed).count(),
        evaluations: shots.iter().map(|s| s.evaluations).sum(),
    })
}

/// The steps at which a half is examined: every
/// [`TransmissionConfig::check_every`] steps, and the last step.
pub(crate) fn checkpoint_steps(config: &TransmissionConfig) -> Vec<usize> {
    let mut checkpoints: Vec<usize> = (1..=config.steps / config.check_every)
        .map(|k| k * config.check_every)
        .collect();
    if checkpoints.last() != Some(&config.steps) {
        checkpoints.push(config.steps);
    }
    checkpoints
}

/// One shot: its score at every checkpoint, `None` where a half had no
/// state.
struct Shot {
    values: Vec<Option<f64>>,
    recrossed: bool,
    evaluations: usize,
}

/// One half: its state at every checkpoint, and the first checkpoint at
/// or after a crossing of the plane back toward the product.
struct Half {
    states: Vec<Option<Endpoint>>,
    recrossed: Option<usize>,
    evaluations: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Watch {
    Forward,
    Backward,
}

pub(crate) struct Shooter<'a, S> {
    pub(crate) surface: &'a S,
    pub(crate) config: &'a TransmissionConfig,
    point: Array1<f64>,
    normal: Array1<f64>,
    /// `√m` of every coordinate.
    root: Array1<f64>,
    /// `m` of every coordinate. The kick divides by this mass.
    mass: Array1<f64>,
    /// `exp(-γ Δt)`. One when the friction is zero.
    decay: f64,
    /// `sqrt(kT (1 - exp(-2 γ Δt)) / m_i)`. Empty when the friction is zero,
    /// so a step does not rebuild the noise scale.
    noise_width: Array1<f64>,
    /// `M^{-1/2} ν`, normalized: the flux direction in the mass-weighted
    /// frame.
    flux_normal: Array1<f64>,
    acceptance: f64,
    pub(crate) checkpoints: &'a [usize],
}

impl<'a, S: PointSurface> Shooter<'a, S> {
    /// Bind shooting from `plane` on `surface`. The configuration must
    /// have passed [`TransmissionConfig::check`].
    pub(crate) fn new(
        surface: &'a S,
        plane: &Hyperplane,
        config: &'a TransmissionConfig,
        checkpoints: &'a [usize],
    ) -> Result<Self, SaddleError> {
        let n = plane.dim();
        let root = match &config.masses {
            Some(masses) => {
                MassMetric::coordinates(ArrayView1::from(masses.as_slice()), n)?.sqrt_vector()
            }
            None => MassMetric::unit(n)?.sqrt_vector(),
        };
        let normal = plane.normal().to_owned();
        let mut flux_normal = &normal / &root;
        flux_normal /= flux_normal.dot(&flux_normal).sqrt();
        let acceptance = match &config.end_state {
            EndState::Side => 0.0,
            EndState::Quench(basins) => basins.acceptance()?,
        };
        let mass = root.mapv(|r| r * r);
        let (decay, noise_width) = if config.friction > 0.0 {
            let coefficients = eindir_sample::langevin::ou_coefficients(
                config.friction,
                config.time_step,
                config.thermal,
            )
            .map_err(crate::error::core_saddle)?;
            let noise_width = mass.mapv(|m| (coefficients.thermal_scale / m).sqrt());
            (coefficients.decay, noise_width)
        } else {
            (1.0, Array1::zeros(0))
        };
        Ok(Self {
            surface,
            config,
            point: plane.point().to_owned(),
            normal,
            mass,
            decay,
            noise_width,
            root,
            flux_normal,
            acceptance,
            checkpoints,
        })
    }

    /// The held modes at `start` and a launch velocity from the
    /// flux-weighted Maxwell–Boltzmann distribution, pointing to the
    /// product.
    pub(crate) fn launch(
        &self,
        start: &Array1<f64>,
        rng: &mut Rng,
    ) -> Result<(Array1<f64>, Vec<Array1<f64>>), SaddleError> {
        let config = self.config;
        let held = if config.hold_excluded {
            let modes = self.surface.excluded_modes(start.view())?;
            if modes.nrows() > 0 && modes.ncols() != start.len() {
                return Err(SaddleError::Shape(
                    "excluded modes differ in length from the plane".into(),
                ));
            }
            let mut weighted = Array2::zeros((modes.nrows(), start.len()));
            for (mut row, mode) in weighted.rows_mut().into_iter().zip(modes.rows()) {
                row.assign(&(&mode * &self.root));
            }
            orthonormal_rows(weighted.view(), start.len())
        } else {
            Vec::new()
        };
        let mut drawn: Array1<f64> = (0..start.len()).map(|_| rng.normal()).collect();
        project(&mut drawn, &held);
        let along = drawn.dot(&self.flux_normal);
        drawn.scaled_add(-along, &self.flux_normal);
        let mut free = self.flux_normal.clone();
        project(&mut free, &held);
        let free_norm = free.dot(&free).sqrt();
        if free_norm < 1.0e-12 {
            return Err(SaddleError::Invalid(
                "the plane normal lies in the held modes".into(),
            ));
        }
        free /= free_norm;
        let thermal = config.thermal.sqrt();
        let rayleigh = (-2.0 * rgsafemath_core::ln_certified(1.0 - rng.uniform())).sqrt();
        let mut velocity = &drawn * thermal;
        velocity.scaled_add(rayleigh * thermal, &free);
        velocity /= &self.root;
        Ok((velocity, held))
    }

    /// One BAOAB step of `x` and `velocity`, with `gradient` the gradient
    /// at `x` before and after.
    pub(crate) fn advance(
        &self,
        x: &mut Array1<f64>,
        velocity: &mut Array1<f64>,
        gradient: &mut Array1<f64>,
        scratch: &mut Array1<f64>,
        held: &[Array1<f64>],
        rng: &mut Rng,
    ) -> Result<(), SaddleError> {
        let config = self.config;
        let h = config.time_step;
        let half = 0.5 * h;
        let masses = self.mass.as_slice().unwrap();
        for component in gradient.iter_mut() {
            *component = -*component;
        }
        eindir_sample::langevin::kick_diagonal(
            velocity.as_slice_mut().unwrap(),
            gradient.as_slice().unwrap(),
            masses,
            half,
        )
        .map_err(crate::error::core_saddle)?;
        eindir_sample::langevin::drift(
            x.as_slice_mut().unwrap(),
            velocity.as_slice().unwrap(),
            half,
        )
        .map_err(crate::error::core_saddle)?;
        if config.friction > 0.0 {
            scratch.iter_mut().for_each(|n| *n = rng.normal());
            project(scratch, held);
            let velocity = velocity.as_slice_mut().unwrap();
            let noise = scratch.as_slice().unwrap();
            let width = self.noise_width.as_slice().unwrap();
            for ((slot, scale), draw) in velocity.iter_mut().zip(width).zip(noise) {
                *slot = self.decay * *slot + scale * draw;
            }
        }
        eindir_sample::langevin::drift(
            x.as_slice_mut().unwrap(),
            velocity.as_slice().unwrap(),
            half,
        )
        .map_err(crate::error::core_saddle)?;
        let (energy, g) = self.surface.eval(x.view())?;
        if !energy.is_finite() || !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("shooting gradient"));
        }
        *gradient = g;
        for component in gradient.iter_mut() {
            *component = -*component;
        }
        eindir_sample::langevin::kick_diagonal(
            velocity.as_slice_mut().unwrap(),
            gradient.as_slice().unwrap(),
            masses,
            half,
        )
        .map_err(crate::error::core_saddle)?;
        for component in gradient.iter_mut() {
            *component = -*component;
        }
        Ok(())
    }

    fn shot(&self, start: &Array1<f64>, seed: u64) -> Result<Shot, SaddleError> {
        let config = self.config;
        let mut rng = Rng::new(seed);
        let (velocity, held) = self.launch(start, &mut rng)?;
        let backward = self.half(start, -&velocity, &held, &mut rng, Watch::Backward)?;
        let forward = self.half(start, velocity, &held, &mut rng, Watch::Forward)?;
        let product =
            |state: Option<Endpoint>| state.map(|s| f64::from(u8::from(s == Endpoint::Product)));
        let values = (0..self.checkpoints.len())
            .map(|k| match config.counting {
                Counting::Final => Some(product(forward.states[k])? - product(backward.states[k])?),
                Counting::FirstCrossing => {
                    if backward.recrossed.is_some_and(|r| r <= k) {
                        return Some(0.0);
                    }
                    let past = backward.states[k]?;
                    let future = forward.states[k]?;
                    Some(f64::from(u8::from(
                        past == Endpoint::Reactant && future == Endpoint::Product,
                    )))
                }
            })
            .collect();
        Ok(Shot {
            values,
            recrossed: backward.recrossed.is_some(),
            evaluations: backward.evaluations + forward.evaluations,
        })
    }

    fn side(&self, x: &Array1<f64>, scratch: &mut Array1<f64>) -> f64 {
        Zip::from(&mut *scratch)
            .and(x)
            .and(&self.point)
            .for_each(|d, &x, &p| *d = x - p);
        scratch.dot(&self.normal)
    }

    fn classify(
        &self,
        x: &Array1<f64>,
        scratch: &mut Array1<f64>,
    ) -> Result<(Option<Endpoint>, usize), SaddleError> {
        match &self.config.end_state {
            EndState::Side => {
                let xi = self.side(x, scratch);
                Ok((
                    if xi < 0.0 {
                        Some(Endpoint::Reactant)
                    } else if xi > 0.0 {
                        Some(Endpoint::Product)
                    } else {
                        None
                    },
                    0,
                ))
            }
            EndState::Quench(basins) => {
                basins.assign_within(self.surface, x.view(), self.acceptance)
            }
        }
    }

    /// Integrate one half from `start` with `velocity`. A backward half
    /// records its first return to the product side of the plane, which
    /// ends it when only first crossings count.
    fn half(
        &self,
        start: &Array1<f64>,
        mut velocity: Array1<f64>,
        held: &[Array1<f64>],
        rng: &mut Rng,
        watch: Watch,
    ) -> Result<Half, SaddleError> {
        let config = self.config;
        let mut x = start.clone();
        let mut scratch = Array1::zeros(x.len());
        let (_, mut gradient) = self.surface.eval(x.view())?;
        let mut evaluations = 1;
        let mut states = vec![None; self.checkpoints.len()];
        let mut recrossed = None;
        let mut next = 0;
        let mut run: (Option<Endpoint>, usize) = (None, 0);
        for step in 1..=config.steps {
            self.advance(
                &mut x,
                &mut velocity,
                &mut gradient,
                &mut scratch,
                held,
                rng,
            )?;
            evaluations += 1;
            if watch == Watch::Backward && recrossed.is_none() && self.side(&x, &mut scratch) > 0.0
            {
                recrossed = Some(next);
                if config.counting == Counting::FirstCrossing {
                    break;
                }
            }
            if step == self.checkpoints[next] {
                let (state, cost) = self.classify(&x, &mut scratch)?;
                evaluations += cost;
                states[next] = state;
                run = match (state, run.0) {
                    (Some(s), Some(r)) if s == r => (state, run.1 + 1),
                    (Some(_), _) => (state, 1),
                    (None, _) => (None, 0),
                };
                next += 1;
                if config.commit > 0 && run.1 >= config.commit {
                    for slot in &mut states[next..] {
                        *slot = state;
                    }
                    break;
                }
                if next == self.checkpoints.len() {
                    break;
                }
            }
        }
        Ok(Half {
            states,
            recrossed,
            evaluations,
        })
    }
}

fn project(v: &mut Array1<f64>, held: &[Array1<f64>]) {
    for direction in held {
        let c = direction.dot(v);
        v.scaled_add(-c, direction);
    }
}
