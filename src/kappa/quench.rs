//! Quench classifiers: the state a configuration belongs to.
//!
//! The steepest-descent flow divides a potential energy surface into the
//! basins of its minima (Stillinger and Weber, Science 225, 983 (1984),
//! doi:10.1126/science.225.4666.983). [`Basins`] follows that flow from a
//! configuration to a minimum and gives it the state of the nearest
//! reference minimum, so a configuration still near the dividing surface
//! is counted by its basin rather than by the side it happens to be on.
//!
//! The distance to the references can be the intensive
//! permutation-invariant one of Goswami and Jónsson, ChemPhysChem 27,
//! e202500730 (2026), doi:10.1002/cphc.202500730
//! ([`PermutationDistance`]), so that configurations that differ only in
//! which like atoms sit on which sites are one state.
//!
//! The minimizer matters: from one configuration, conjugate gradients and
//! limited-memory quasi-Newton steps need not end in the same minimum
//! (Chakravarty, Debenedetti and Stillinger, J. Chem. Phys. 123, 206101
//! (2005), doi:10.1063/1.2129327). The default, [`Method::Ode12r`],
//! integrates the flow itself with an error-controlled step.
//!
//! [`Basins::assign`] quenches on a [`PointSurface`] and
//! [`Basins::assign_engine`] on the forces of a [`DynamicsEngine`]. Both run
//! the same minimizer.

use std::collections::BTreeMap;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;

use ndarray::{Array1, ArrayView1};
use rgmin::{Control, Error, Method, Oracle, Solver, Status, StopNorm};
use rgsaddle::error::SaddleError;
use rgsaddle::mass_metric::MassMetric;
use rgsaddle::mic::Cell;
use rgsaddle::minmode::PointSurface;
use rgsaddle::region::{BoundaryViolation, Region};

use crate::engine::{DynamicsEngine, EngineSnapshot};
use crate::error::FluxError;

/// The two states a configuration can be assigned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// The reactant.
    Reactant,
    /// The product.
    Product,
}

/// The intensive permutation-invariant distance between two sets of atom
/// positions (Goswami and Jónsson, ChemPhysChem 27, e202500730 (2026),
/// doi:10.1002/cphc.202500730):
///
/// `D = max_t (1/N_t) min_π Σ_k |r¹_k - r²_π(k)|`,
///
/// with `π` over the permutations of the `N_t` atoms of species `t`, found
/// by the Hungarian method on minimum-image distances. Rigid-body motion
/// is not removed.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PermutationDistance {
    /// The species of each atom. Atoms of one species may be exchanged.
    pub species: Vec<usize>,
    /// The periodic cell for minimum-image distances. `None` is open.
    pub cell: Option<Cell>,
    /// Atom masses when the coordinates are mass-weighted, `q = √m x`, so
    /// that the distance is between Cartesian positions.
    pub masses: Option<Vec<f64>>,
    /// The atoms that enter the distance, such as those near a defect.
    /// The average of each species runs over these alone, so a hop is not
    /// diluted by the rest of the cell. `None` takes every atom.
    pub atoms: Option<Vec<usize>>,
}

impl PermutationDistance {
    /// All atoms, open boundaries and Cartesian coordinates.
    pub fn new(species: Vec<usize>) -> Self {
        Self {
            species,
            cell: None,
            masses: None,
            atoms: None,
        }
    }

    /// Set [`Self::species`].
    #[must_use]
    pub fn with_species(mut self, species: Vec<usize>) -> Self {
        self.species = species;
        self
    }

    /// Set [`Self::cell`].
    #[must_use]
    pub fn with_cell(mut self, cell: Cell) -> Self {
        self.cell = Some(cell);
        self
    }

    /// Set [`Self::masses`].
    #[must_use]
    pub fn with_masses(mut self, masses: Vec<f64>) -> Self {
        self.masses = Some(masses);
        self
    }

    /// Set [`Self::atoms`].
    #[must_use]
    pub fn with_atoms(mut self, atoms: Vec<usize>) -> Self {
        self.atoms = Some(atoms);
        self
    }

    /// The distance between the flat `(x, y, z)` coordinates `a` and `b`.
    pub fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> Result<f64, SaddleError> {
        let atoms = self.species.len();
        if a.len() != 3 * atoms || b.len() != 3 * atoms {
            return Err(SaddleError::Shape(
                "the configurations need three coordinates for every species entry".into(),
            ));
        }
        if let Some(masses) = &self.masses
            && (masses.len() != atoms || !masses.iter().all(|m| m.is_finite() && *m > 0.0))
        {
            return Err(SaddleError::Invalid(
                "the distance needs one positive mass per atom".into(),
            ));
        }
        let metric = match &self.masses {
            Some(masses) if !masses.is_empty() => Some(MassMetric::atoms(
                ArrayView1::from(masses.as_slice()),
                3 * atoms,
            )?),
            _ => None,
        };
        let position = |x: ArrayView1<f64>, k: usize| {
            let scale = metric.as_ref().map_or(1.0, |metric| metric.sqrt_at(3 * k));
            [x[3 * k] / scale, x[3 * k + 1] / scale, x[3 * k + 2] / scale]
        };
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        match &self.atoms {
            Some(chosen) => {
                for &k in chosen {
                    if k >= atoms {
                        return Err(SaddleError::Shape(
                            "a chosen atom is past the end of the configuration".into(),
                        ));
                    }
                    groups.entry(self.species[k]).or_default().push(k);
                }
            }
            None => {
                for (k, &t) in self.species.iter().enumerate() {
                    groups.entry(t).or_default().push(k);
                }
            }
        }
        let mut largest: f64 = 0.0;
        for members in groups.values() {
            let m = members.len();
            let mut cost = vec![0.0; m * m];
            for (i, &k) in members.iter().enumerate() {
                let p = position(a, k);
                for (j, &l) in members.iter().enumerate() {
                    let q = position(b, l);
                    let squared = match &self.cell {
                        Some(cell) => cell.dist2_euclidean(p, q),
                        None => (0..3).map(|c| (q[c] - p[c]).powi(2)).sum(),
                    };
                    cost[i * m + j] = squared.sqrt();
                }
            }
            if !cost.iter().all(|c| c.is_finite()) {
                return Err(SaddleError::NonFinite("permutation distance"));
            }
            let (total, _) = assignment(&cost, m);
            largest = largest.max(total / m as f64);
        }
        Ok(largest)
    }
}

/// How a quenched configuration is compared with the reference minima.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum StateDistance {
    /// The Euclidean distance in the surface's coordinates.
    #[default]
    Euclidean,
    /// The permutation-invariant distance between atom positions.
    Permutation(Box<PermutationDistance>),
}

impl From<PermutationDistance> for StateDistance {
    fn from(distance: PermutationDistance) -> Self {
        Self::Permutation(Box::new(distance))
    }
}

impl StateDistance {
    /// The distance between `a` and `b`.
    pub fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> Result<f64, SaddleError> {
        match self {
            Self::Euclidean => {
                if a.len() != b.len() {
                    return Err(SaddleError::Shape(
                        "the configurations differ in length".into(),
                    ));
                }
                Ok((&a - &b).dot(&(&a - &b)).sqrt())
            }
            Self::Permutation(distance) => distance.distance(a, b),
        }
    }
}

/// The quench that takes a configuration to the minimum of its basin.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct QuenchConfig {
    /// The minimizer. [`Method::Ode12r`] follows the steepest-descent flow,
    /// whose end is the basin of attraction; momentum methods can cross
    /// into the next basin from near a ridge.
    pub method: Method,
    /// Largest force on any atom, a triple of coordinates, accepted as a
    /// minimum.
    pub force_tol: f64,
    /// Most steps; a quench that does not converge leaves the
    /// configuration unassigned.
    pub max_steps: usize,
    /// Largest move of one atom in one step.
    pub max_move: f64,
    /// The opening step.
    pub initial_step: f64,
}

impl Default for QuenchConfig {
    fn default() -> Self {
        Self {
            method: Method::Ode12r,
            force_tol: 1.0e-4,
            max_steps: 5000,
            max_move: 0.1,
            initial_step: 0.1,
        }
    }
}

impl QuenchConfig {
    /// Set [`Self::method`].
    #[must_use]
    pub fn with_method(mut self, method: Method) -> Self {
        self.method = method;
        self
    }

    /// Set [`Self::force_tol`].
    #[must_use]
    pub fn with_force_tol(mut self, force_tol: f64) -> Self {
        self.force_tol = force_tol;
        self
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Set [`Self::max_move`].
    #[must_use]
    pub fn with_max_move(mut self, max_move: f64) -> Self {
        self.max_move = max_move;
        self
    }

    /// Set [`Self::initial_step`].
    #[must_use]
    pub fn with_initial_step(mut self, initial_step: f64) -> Self {
        self.initial_step = initial_step;
        self
    }

    pub(crate) fn check(&self) -> Result<(), SaddleError> {
        if !(self.force_tol.is_finite() && self.force_tol > 0.0)
            || self.max_steps == 0
            || !(self.max_move.is_finite() && self.max_move > 0.0)
            || !(self.initial_step.is_finite() && self.initial_step > 0.0)
        {
            return Err(SaddleError::Invalid(
                "the quench needs a positive tolerance, step count, move cap and opening step"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// The end of a quench.
pub(crate) struct Quenched {
    /// Where the minimizer ended.
    pub(crate) position: Array1<f64>,
    /// Whether the largest force on an atom there is below the tolerance.
    /// It is not when the minimizer stalled or spent its steps.
    pub(crate) converged: bool,
    /// The evaluations it took.
    pub(crate) evaluations: usize,
}

/// Quench `start` on `eval`, an energy and its gradient.
///
/// The first failure of `eval`, a gradient of the wrong length and a value
/// that is not finite each end the quench with that error, as does a
/// minimizer that cannot run as configured. A minimizer that stalls or
/// spends its steps ends where it is, not converged.
pub(crate) fn descend<F>(
    eval: F,
    start: ArrayView1<f64>,
    config: &QuenchConfig,
) -> Result<Quenched, SaddleError>
where
    F: Fn(ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> + Send + Sync,
{
    let n = start.len();
    let mut solver = Solver::new(
        config.method.clone(),
        Control::default()
            .with_maxiter(config.max_steps)
            .with_gtol(config.force_tol)
            .with_stop_norm(StopNorm::MaxAtom)
            .with_istep(config.initial_step),
        n,
    );
    solver.set_atom_maxmove(config.max_move);
    let calls = AtomicUsize::new(0);
    let failure: Mutex<Option<SaddleError>> = Mutex::new(None);
    let oracle = Oracle::unbounded(n, |x: ArrayView1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        let outcome = eval(x).and_then(|(energy, gradient)| {
            if gradient.len() != n {
                return Err(SaddleError::Shape(
                    "the quench gradient must match the configuration".into(),
                ));
            }
            if !energy.is_finite() || !gradient.iter().all(|value| value.is_finite()) {
                return Err(SaddleError::NonFinite("quench energy or gradient"));
            }
            Ok((energy, gradient))
        });
        outcome.unwrap_or_else(|error| {
            failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(error);
            (f64::NAN, Array1::from_elem(n, f64::NAN))
        })
    });
    let mut position = start.to_owned();
    let outcome = solver.run(&oracle, &mut position);
    if let Some(error) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(error);
    }
    let converged = match outcome {
        Ok(report) => report.status == Status::Tolerance,
        Err(
            Error::FireStalled { .. }
            | Error::AcceptStalled { .. }
            | Error::ScgStalled { .. }
            | Error::TrustCollapsed { .. }
            | Error::NoDescent { .. }
            | Error::RestrictedStep,
        ) => false,
        Err(error) => return Err(SaddleError::Solver(format!("quench: {error}"))),
    };
    Ok(Quenched {
        position,
        converged,
        evaluations: calls.into_inner(),
    })
}

/// [`descend`] on the forces of `engine`, which must carry no constraint.
/// The engine is left at the last configuration evaluated.
///
/// The minimizer shares its objective between threads, and an engine that
/// owns a session need not be [`Send`]. The minimizer therefore runs on a
/// second thread, and the thread of the engine answers its evaluations.
pub(crate) fn descend_engine<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    start: ArrayView1<f64>,
    config: &QuenchConfig,
) -> Result<Quenched, FluxError> {
    let (ask, asked) = mpsc::channel::<Array1<f64>>();
    let (answer, answered) = mpsc::channel::<(f64, Array1<f64>)>();
    let answered = Mutex::new(answered);
    thread::scope(|scope| {
        let minimizer = scope.spawn(move || {
            let stopped = || SaddleError::Solver("the engine stopped answering".into());
            let eval = |x: ArrayView1<f64>| {
                ask.send(x.to_owned()).map_err(|_| stopped())?;
                answered
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .recv()
                    .map_err(|_| stopped())
            };
            descend(eval, start, config)
        });
        // The questions end when the minimizer returns. Dropping `answer`,
        // here or in a panic of the engine, ends a minimizer that waits.
        let served = asked.iter().try_for_each(|x| {
            engine.set_positions(x.view())?;
            let (energy, forces) = engine.energy_and_forces()?;
            answer
                .send((energy, -forces))
                .map_err(|_| FluxError::Surface("the quench stopped listening".into()))
        });
        drop(answer);
        let outcome = minimizer
            .join()
            .unwrap_or_else(|panic| resume_unwind(panic));
        served?;
        Ok(outcome?)
    })
}

/// Reference minima of the two states and the rule that assigns a
/// quenched configuration to one of them.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Basins {
    /// Minima of the reactant state.
    pub reactants: Vec<Array1<f64>>,
    /// Minima of the product state, for instance the symmetry-equivalent
    /// ends of the hops through one plane.
    pub products: Vec<Array1<f64>>,
    /// How configurations are compared with the minima.
    pub distance: StateDistance,
    /// A quenched configuration takes the state of its nearest minimum
    /// when it lies within this fraction of the smallest distance between
    /// a reactant and a product minimum, and is unassigned otherwise.
    pub tolerance: f64,
    /// An absolute acceptance distance in place of [`Self::tolerance`],
    /// such as a fraction of the nearest-neighbour distance.
    pub threshold: Option<f64>,
    /// The quench.
    pub quench: QuenchConfig,
}

impl Basins {
    /// Reference minima, the Euclidean distance and a tolerance of a
    /// quarter of the reactant–product distance.
    pub fn new(reactants: Vec<Array1<f64>>, products: Vec<Array1<f64>>) -> Self {
        Self {
            reactants,
            products,
            distance: StateDistance::Euclidean,
            tolerance: 0.25,
            threshold: None,
            quench: QuenchConfig::default(),
        }
    }

    /// Set [`Self::reactants`].
    #[must_use]
    pub fn with_reactants(mut self, reactants: Vec<Array1<f64>>) -> Self {
        self.reactants = reactants;
        self
    }

    /// Set [`Self::products`].
    #[must_use]
    pub fn with_products(mut self, products: Vec<Array1<f64>>) -> Self {
        self.products = products;
        self
    }

    /// Set [`Self::distance`].
    #[must_use]
    pub fn with_distance(mut self, distance: StateDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Set [`Self::tolerance`].
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Set [`Self::threshold`].
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Set [`Self::quench`].
    #[must_use]
    pub fn with_quench(mut self, quench: QuenchConfig) -> Self {
        self.quench = quench;
        self
    }

    /// The distance within which a minimum is assigned.
    pub fn acceptance(&self) -> Result<f64, SaddleError> {
        if self.reactants.is_empty() || self.products.is_empty() {
            return Err(SaddleError::Invalid(
                "the basins need at least one reactant and one product minimum".into(),
            ));
        }
        if let Some(threshold) = self.threshold {
            if !(threshold.is_finite() && threshold > 0.0) {
                return Err(SaddleError::Invalid(
                    "the acceptance threshold must be finite and positive".into(),
                ));
            }
            return Ok(threshold);
        }
        if !(self.tolerance > 0.0 && self.tolerance <= 0.5) {
            return Err(SaddleError::Invalid(
                "the acceptance tolerance must lie in (0, 0.5]".into(),
            ));
        }
        let mut separation = f64::INFINITY;
        for r in &self.reactants {
            for p in &self.products {
                separation = separation.min(self.distance.distance(r.view(), p.view())?);
            }
        }
        if !(separation.is_finite() && separation > 0.0) {
            return Err(SaddleError::Invalid(
                "a reactant and a product minimum coincide".into(),
            ));
        }
        Ok(self.tolerance * separation)
    }

    /// Refuse a quench out of range and a minimum that has not `n`
    /// coordinates. Returns [`Self::acceptance`].
    pub(crate) fn check(&self, n: usize) -> Result<f64, SaddleError> {
        self.quench.check()?;
        let mut minima = self.reactants.iter().chain(&self.products);
        if minima.any(|minimum| minimum.len() != n) {
            return Err(SaddleError::Shape(
                "the reference minima differ in length from the dividing surface".into(),
            ));
        }
        self.acceptance()
    }

    /// The state of the minimum nearest to `q`, without a quench, or
    /// `None` when it is farther than [`Self::acceptance`].
    pub fn classify(&self, q: ArrayView1<f64>) -> Result<Option<Endpoint>, SaddleError> {
        let acceptance = self.acceptance()?;
        self.classify_within(q, acceptance)
    }

    fn classify_within(
        &self,
        q: ArrayView1<f64>,
        acceptance: f64,
    ) -> Result<Option<Endpoint>, SaddleError> {
        let nearest = |minima: &[Array1<f64>]| -> Result<f64, SaddleError> {
            let mut best = f64::INFINITY;
            for m in minima {
                best = best.min(self.distance.distance(q, m.view())?);
            }
            Ok(best)
        };
        let (reactant, product) = (nearest(&self.reactants)?, nearest(&self.products)?);
        Ok(if reactant <= product && reactant <= acceptance {
            Some(Endpoint::Reactant)
        } else if product < reactant && product <= acceptance {
            Some(Endpoint::Product)
        } else {
            None
        })
    }

    /// Quench `q` and classify the minimum it reaches; `None` when the
    /// quench does not converge or reaches neither state. Also returns
    /// the evaluations the quench took.
    ///
    /// # Errors
    ///
    /// The first error of `surface`, [`SaddleError::Shape`] or
    /// [`SaddleError::NonFinite`] for a gradient it cannot use, and
    /// [`SaddleError::Invalid`] for settings out of range.
    pub fn assign<S: PointSurface>(
        &self,
        surface: &S,
        q: ArrayView1<f64>,
    ) -> Result<(Option<Endpoint>, usize), SaddleError> {
        self.quench.check()?;
        let acceptance = self.acceptance()?;
        self.assign_within(surface, q, acceptance)
    }

    pub(crate) fn assign_within<S: PointSurface>(
        &self,
        surface: &S,
        q: ArrayView1<f64>,
        acceptance: f64,
    ) -> Result<(Option<Endpoint>, usize), SaddleError> {
        let reached = descend(|x| surface.eval(x), q, &self.quench)?;
        Ok((self.state_of(&reached, acceptance)?, reached.evaluations))
    }

    /// [`Self::assign`] on the forces of `engine`, in its Cartesian
    /// coordinates.
    ///
    /// A hyperplane constraint is lifted for the quench. The constraint, the
    /// positions and the velocities are put back afterwards.
    ///
    /// # Errors
    ///
    /// The first error of `engine`, unchanged, and [`FluxError::Surface`]
    /// where [`Self::assign`] has an error of its own.
    pub fn assign_engine<E: DynamicsEngine + ?Sized>(
        &self,
        engine: &mut E,
        q: ArrayView1<f64>,
    ) -> Result<(Option<Endpoint>, usize), FluxError> {
        self.quench.check()?;
        let acceptance = self.acceptance()?;
        let snapshot = EngineSnapshot::capture(engine);
        let outcome = engine
            .set_constraint(None)
            .and_then(|()| self.assign_engine_within(engine, q, acceptance));
        snapshot.restore_result(engine, outcome)
    }

    pub(crate) fn assign_engine_within<E: DynamicsEngine + ?Sized>(
        &self,
        engine: &mut E,
        q: ArrayView1<f64>,
        acceptance: f64,
    ) -> Result<(Option<Endpoint>, usize), FluxError> {
        let reached = descend_engine(engine, q, &self.quench)?;
        Ok((self.state_of(&reached, acceptance)?, reached.evaluations))
    }

    fn state_of(
        &self,
        reached: &Quenched,
        acceptance: f64,
    ) -> Result<Option<Endpoint>, SaddleError> {
        if reached.converged {
            self.classify_within(reached.position.view(), acceptance)
        } else {
            Ok(None)
        }
    }
}

/// Hard transition region whose exterior is any basin reached by an rgmin
/// steepest-descent quench.
///
/// The reflection normal joins the reference minimum of the reached state
/// nearest the quenched configuration to the reference minimum of the
/// opposite state nearest that configuration. Membership itself comes from
/// [`Basins::assign`], not from that linear normal model.
pub struct QuenchedTransitionRegion<S> {
    surface: Arc<S>,
    basins: Basins,
}

impl<S> std::fmt::Debug for QuenchedTransitionRegion<S> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QuenchedTransitionRegion")
            .field("basins", &self.basins)
            .finish_non_exhaustive()
    }
}

impl<S> QuenchedTransitionRegion<S> {
    /// Build a basin-excluding predicate.
    pub fn new(surface: Arc<S>, basins: Basins) -> Self {
        Self { surface, basins }
    }

    /// Basin assignment used by the predicate.
    pub fn basins(&self) -> &Basins {
        &self.basins
    }
}

impl<S: PointSurface + Send + Sync> Region for QuenchedTransitionRegion<S> {
    fn violation(
        &self,
        point: ArrayView1<'_, f64>,
    ) -> Result<Option<BoundaryViolation>, SaddleError> {
        self.basins.quench.check()?;
        let acceptance = self.basins.acceptance()?;
        let quenched = descend(|x| self.surface.eval(x), point, &self.basins.quench)?;
        let Some(state) = self.basins.state_of(&quenched, acceptance)? else {
            return Ok(None);
        };
        let reached = quenched.position;
        let (outside, opposite) = match state {
            Endpoint::Reactant => (&self.basins.reactants, &self.basins.products),
            Endpoint::Product => (&self.basins.products, &self.basins.reactants),
        };
        let nearest = |minima: &[Array1<f64>]| -> Result<Array1<f64>, SaddleError> {
            let mut best: Option<(f64, Array1<f64>)> = None;
            for minimum in minima {
                let distance = self
                    .basins
                    .distance
                    .distance(reached.view(), minimum.view())?;
                if best.as_ref().is_none_or(|known| distance < known.0) {
                    best = Some((distance, minimum.clone()));
                }
            }
            best.map(|(_, minimum)| minimum)
                .ok_or_else(|| SaddleError::Invalid("basin reference set is empty".into()))
        };
        let normal = &nearest(outside)? - &nearest(opposite)?;
        Ok(Some(BoundaryViolation::predicate(normal)?))
    }
}

/// The minimum-cost perfect matching of the square, row-major `cost` of
/// order `n` by the Hungarian method with potentials, `O(n³)`: the total
/// cost and the column of every row.
pub(crate) fn assignment(cost: &[f64], n: usize) -> (f64, Vec<usize>) {
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; n + 1];
    let mut owner = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for row in 1..=n {
        owner[0] = row;
        let mut column = 0;
        let mut slack = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[column] = true;
            let i = owner[column];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..=n {
                if !used[j] {
                    let reduced = cost[(i - 1) * n + (j - 1)] - u[i] - v[j];
                    if reduced < slack[j] {
                        slack[j] = reduced;
                        way[j] = column;
                    }
                    if slack[j] < delta {
                        delta = slack[j];
                        next = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            column = next;
            if owner[column] == 0 {
                break;
            }
        }
        loop {
            let previous = way[column];
            owner[column] = owner[previous];
            column = previous;
            if column == 0 {
                break;
            }
        }
    }
    let mut columns = vec![0; n];
    for j in 1..=n {
        if owner[j] > 0 {
            columns[owner[j] - 1] = j - 1;
        }
    }
    let total = (0..n).map(|i| cost[i * n + columns[i]]).sum();
    (total, columns)
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::engine::native::{NativeConfig, NativeEngine};
    use crate::engine::{ForceSurface, HyperplaneConstraint};
    use ndarray::array;
    use rgsaddle::projector::Hyperplane;
    use rgsaddle::stats::Rng;

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for p in permutations(n - 1) {
            for slot in 0..n {
                let mut q = p.clone();
                q.insert(slot, n - 1);
                out.push(q);
            }
        }
        out
    }

    #[test]
    fn mass_weighted_permutation_distance_matches_direct_square_roots() {
        let mass = 3.0;
        let distance = PermutationDistance::new(vec![0]).with_masses(vec![mass]);
        let left = array![1.0, -0.5, 0.25];
        let right = array![-0.25, 0.125, 0.5];
        let scale = mass.sqrt();
        let mut squared = 0.0;
        for coordinate in 0..3 {
            let delta = left[coordinate] / scale - right[coordinate] / scale;
            squared += delta * delta;
        }
        assert_eq!(
            distance
                .distance(left.view(), right.view())
                .unwrap()
                .to_bits(),
            squared.sqrt().to_bits()
        );
    }

    #[test]
    fn hungarian_matches_every_permutation() {
        let mut rng = Rng::new(4);
        for n in 1..=6 {
            for _ in 0..20 {
                let cost: Vec<f64> = (0..n * n).map(|_| rng.uniform() * 10.0).collect();
                let (total, columns) = assignment(&cost, n);
                let best = permutations(n)
                    .iter()
                    .map(|p| (0..n).map(|i| cost[i * n + p[i]]).sum::<f64>())
                    .fold(f64::INFINITY, f64::min);
                assert!((total - best).abs() < 1e-12, "{total} against {best}");
                let mut seen = columns.clone();
                seen.sort_unstable();
                assert_eq!(seen, (0..n).collect::<Vec<_>>());
            }
        }
    }

    /// Exchanging like atoms costs nothing; moving one atom of a species
    /// with `N_t` atoms by `d` costs `d / N_t`; unlike atoms are never
    /// exchanged; and a move across the periodic boundary is its minimum
    /// image.
    #[test]
    fn permutation_distance_of_simple_moves() {
        let a = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0, 3.0, 3.0];
        let swapped = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0, 3.0, 3.0];
        let same = PermutationDistance::new(vec![0, 0, 0, 1]);
        assert!(same.distance(a.view(), swapped.view()).unwrap() < 1e-15);
        let unlike = PermutationDistance::new(vec![0, 1, 0, 1]);
        let d = unlike.distance(a.view(), swapped.view()).unwrap();
        assert!((d - 0.5).abs() < 1e-14, "{d}");
        let mut moved = a.clone();
        moved[7] += 0.6;
        let d = same.distance(a.view(), moved.view()).unwrap();
        assert!((d - 0.6 / 3.0).abs() < 1e-14, "{d}");
        let chosen = same.clone().with_atoms(vec![2, 3]);
        assert!((chosen.distance(a.view(), moved.view()).unwrap() - 0.6).abs() < 1e-14);
        let cell = Cell::ortho(4.0, 4.0, 4.0).unwrap();
        let mut wrapped = a.clone();
        wrapped[9] = -0.9;
        let periodic = PermutationDistance::new(vec![0, 0, 0, 1]).with_cell(cell);
        let d = periodic.distance(a.view(), wrapped.view()).unwrap();
        assert!((d - 0.1).abs() < 1e-12, "{d}");
        let masses: Vec<f64> = vec![4.0, 4.0, 4.0, 9.0];
        let weighted: Array1<f64> = a
            .iter()
            .enumerate()
            .map(|(i, x)| x * masses[i / 3].sqrt())
            .collect();
        let moved_weighted: Array1<f64> = moved
            .iter()
            .enumerate()
            .map(|(i, x)| x * masses[i / 3].sqrt())
            .collect();
        let massive = same.with_masses(masses);
        let d = massive
            .distance(weighted.view(), moved_weighted.view())
            .unwrap();
        assert!((d - 0.2).abs() < 1e-14, "{d}");
    }

    /// Separations past one and a half box lengths wrap to the nearest
    /// image. Orthorhombic inputs 25 and 35 in a box of length 10, and
    /// the same multiples of a triclinic first vector, are distance 5.
    #[test]
    fn permutation_distance_wraps_past_one_and_a_half_boxes() {
        let ortho = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let perm = PermutationDistance::new(vec![0]).with_cell(ortho);
        for raw in [25.0, 35.0] {
            let dist = perm
                .distance(array![0.0, 0.0, 0.0].view(), array![raw, 0.0, 0.0].view())
                .unwrap();
            assert!((dist - 5.0).abs() < 1e-12, "{raw} -> {dist}");
        }
        let rows = [
            [10.0, 0.0, 0.0],
            [5.0, 8.660_254_037_844_386, 0.0],
            [1.0, 2.0, 9.0],
        ];
        let tri = Cell::from_ase(rows).unwrap();
        let perm = PermutationDistance::new(vec![0]).with_cell(tri);
        for multiple in [2.5, 3.5] {
            let raw = array![multiple * rows[0][0], 0.0, 0.0];
            let dist = perm
                .distance(array![0.0, 0.0, 0.0].view(), raw.view())
                .unwrap();
            assert!((dist - 5.0).abs() < 1e-12, "{multiple} -> {dist}");
        }
    }

    /// A product minimum with two like atoms relabelled is still the
    /// product under the permutation-invariant distance and is in neither
    /// state under the Euclidean one.
    #[test]
    fn relabelled_minimum_keeps_its_state() {
        let reactant = array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0];
        let product = array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let relabelled = array![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let permuted = Basins::new(vec![reactant.clone()], vec![product.clone()])
            .with_distance(PermutationDistance::new(vec![0, 0, 1]).into());
        assert_eq!(
            permuted.classify(relabelled.view()).unwrap(),
            Some(Endpoint::Product)
        );
        let euclidean = Basins::new(vec![reactant], vec![product]);
        assert_eq!(euclidean.classify(relabelled.view()).unwrap(), None);
    }

    /// `(a² - 1)² + b² + ab/2`: minima at `a = ±(1 + 1/32)^{1/2}`,
    /// `b = -a/4`, and a saddle at the origin.
    struct TiltedWell;

    impl PointSurface for TiltedWell {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (a, b) = (x[0], x[1]);
            Ok((
                (a * a - 1.0).powi(2) + b * b + 0.5 * a * b,
                array![4.0 * a * (a * a - 1.0) + 0.5 * b, 2.0 * b + 0.5 * a],
            ))
        }
    }

    /// Quenches end in the basin of their start. Near the saddle the
    /// separatrix runs along the stable mode, `a ≈ 0.083 b`, so a point on
    /// the reactant side of the plane `a = 0` at `b = -1` but past
    /// `a = -0.083` goes to the product. The saddle itself is a stationary
    /// point in neither state.
    #[test]
    fn quench_finds_the_basin() {
        let a = (1.0_f64 + 1.0 / 32.0).sqrt();
        let basins = Basins::new(vec![array![-a, a / 4.0]], vec![array![a, -a / 4.0]])
            .with_quench(QuenchConfig::default().with_force_tol(1.0e-8));
        for (start, expected) in [
            ([-0.4, 0.9], Some(Endpoint::Reactant)),
            ([0.5, 2.0], Some(Endpoint::Product)),
            ([-0.02, -1.0], Some(Endpoint::Product)),
            ([0.0, 0.0], None),
        ] {
            let (state, evaluations) = basins
                .assign(&TiltedWell, array![start[0], start[1]].view())
                .unwrap();
            assert_eq!(state, expected, "{start:?}");
            assert!(evaluations > 0);
        }
    }

    enum Fault {
        /// Every evaluation is an error.
        Fails,
        /// The second evaluation and all later ones are errors.
        FailsLater,
        /// Every gradient is one entry short.
        ShortGradient,
        /// Every energy is infinite.
        Infinite,
        /// The gradient reverses on every call, so FIRE never gains speed.
        Reversing,
        /// The second evaluation panics.
        Panics,
    }

    /// [`TiltedWell`] with a fault.
    struct Faulty {
        fault: Fault,
        calls: AtomicUsize,
    }

    impl Faulty {
        fn new(fault: Fault) -> Self {
            Self {
                fault,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl PointSurface for Faulty {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let call = self.calls.fetch_add(1, Ordering::Relaxed);
            let (energy, gradient) = TiltedWell.eval(x)?;
            match self.fault {
                Fault::FailsLater | Fault::Panics if call == 0 => Ok((energy, gradient)),
                Fault::Panics => panic!("the engine stopped on call {call}"),
                Fault::Fails | Fault::FailsLater => {
                    Err(SaddleError::Surface(format!("no energy on call {call}")))
                }
                Fault::ShortGradient => Ok((energy, array![gradient[0]])),
                Fault::Infinite => Ok((f64::INFINITY, gradient)),
                Fault::Reversing if call % 2 == 1 => Ok((energy, -(gradient + 1.0))),
                Fault::Reversing => Ok((energy, gradient + 1.0)),
            }
        }
    }

    fn assign_with(
        fault: Fault,
        quench: QuenchConfig,
    ) -> Result<(Option<Endpoint>, usize), SaddleError> {
        Basins::new(vec![array![-1.0, 0.25]], vec![array![1.0, -0.25]])
            .with_quench(quench)
            .assign(&Faulty::new(fault), array![0.5, 2.0].view())
    }

    /// A surface that fails is not a configuration in neither state.
    #[test]
    fn a_failing_surface_ends_a_quench_with_its_own_error() {
        for (fault, call) in [(Fault::Fails, 0), (Fault::FailsLater, 1)] {
            match assign_with(fault, QuenchConfig::default()) {
                Err(SaddleError::Surface(message)) => {
                    assert_eq!(message, format!("no energy on call {call}"));
                }
                other => panic!("the surface error was hidden: {other:?}"),
            }
        }
        let short = assign_with(Fault::ShortGradient, QuenchConfig::default());
        assert!(matches!(short, Err(SaddleError::Shape(_))), "{short:?}");
        let infinite = assign_with(Fault::Infinite, QuenchConfig::default());
        assert!(
            matches!(infinite, Err(SaddleError::NonFinite(_))),
            "{infinite:?}"
        );
    }

    #[test]
    fn a_stalled_or_capped_quench_leaves_the_configuration_unassigned() {
        let fire = QuenchConfig::default().with_method(Method::fire(rgmin::FireKind::V2));
        let (state, evaluations) = assign_with(Fault::Reversing, fire).unwrap();
        assert_eq!(state, None);
        assert!(evaluations > 2, "{evaluations}");
        let capped = QuenchConfig::default().with_max_steps(2);
        let (state, evaluations) = Basins::new(vec![array![-1.0, 0.25]], vec![array![1.0, -0.25]])
            .with_quench(capped)
            .assign(&TiltedWell, array![0.5, 2.0].view())
            .unwrap();
        assert_eq!(state, None);
        assert!(evaluations >= 2, "{evaluations}");
    }

    /// An engine of unequal masses held on the plane `a = 0`, in motion.
    fn engine_on_a_plane<S: ForceSurface>(surface: S) -> NativeEngine<S> {
        let plane = HyperplaneConstraint::new(array![1.0, 0.0], 0.0).unwrap();
        let config = NativeConfig::default()
            .with_masses(array![1.0, 2.0])
            .with_constraint(plane);
        let mut engine = NativeEngine::new(surface, config).unwrap();
        engine.set_positions(array![0.0, 0.3].view()).unwrap();
        engine.set_velocities(array![0.0, -0.7].view()).unwrap();
        engine
    }

    /// The minimizer sees the same energies and gradients on both, so it
    /// takes the same steps. The engine is passed as a trait object, which
    /// is not [`Send`], as an engine that owns a session is not.
    #[test]
    fn an_engine_is_quenched_like_its_surface() {
        let a = (1.0_f64 + 1.0 / 32.0).sqrt();
        let converging = QuenchConfig::default();
        for quench in [
            converging.clone(),
            converging.clone().with_method(Method::lbfgs()),
            converging
                .clone()
                .with_method(Method::fire(rgmin::FireKind::V2)),
            converging.with_max_steps(2),
        ] {
            let basins = Basins::new(vec![array![-a, a / 4.0]], vec![array![a, -a / 4.0]])
                .with_quench(quench);
            for start in [[-0.4, 0.9], [0.5, 2.0], [-0.02, -1.0], [0.0, 0.0]] {
                let start = Array1::from_vec(start.to_vec());
                let on_surface = descend(|x| TiltedWell.eval(x), start.view(), &basins.quench);
                let on_surface = on_surface.unwrap();
                let mut free = NativeEngine::new(
                    TiltedWell,
                    NativeConfig::default().with_masses(array![1.0, 2.0]),
                )
                .unwrap();
                let on_engine = descend_engine(&mut free, start.view(), &basins.quench).unwrap();
                assert_eq!(on_engine.position, on_surface.position, "{start}");
                assert_eq!(on_engine.converged, on_surface.converged, "{start}");
                assert_eq!(on_engine.evaluations, on_surface.evaluations, "{start}");

                let mut held = engine_on_a_plane(TiltedWell);
                let engine: &mut dyn DynamicsEngine = &mut held;
                let state = |engine: &dyn DynamicsEngine| {
                    (
                        engine.constraint().cloned(),
                        engine.positions().to_owned(),
                        engine.velocities().to_owned(),
                    )
                };
                let before = state(engine);
                assert_eq!(
                    basins.assign_engine(engine, start.view()).unwrap(),
                    basins.assign(&TiltedWell, start.view()).unwrap(),
                    "{start}"
                );
                assert_eq!(state(engine), before);
            }
        }
    }

    #[test]
    fn a_failing_engine_ends_a_quench_with_its_own_error() {
        let basins = Basins::new(vec![array![-1.0, 0.25]], vec![array![1.0, -0.25]]);
        for (fault, call) in [(Fault::Fails, 0), (Fault::FailsLater, 1)] {
            let mut engine = engine_on_a_plane(Faulty::new(fault));
            let error = basins
                .assign_engine(&mut engine, array![0.5, 2.0].view())
                .unwrap_err();
            let own = SaddleError::Surface(format!("no energy on call {call}"));
            assert_eq!(error, FluxError::from(own));
            assert!(engine.constraint().is_some());
            assert_eq!(engine.positions(), array![0.0, 0.3]);
        }
    }

    /// The minimizer waits for the engine's answer on its own thread, so a
    /// panic there has to end it rather than leave it waiting.
    #[test]
    fn a_panic_of_the_engine_ends_the_quench() {
        let basins = Basins::new(vec![array![-1.0, 0.25]], vec![array![1.0, -0.25]]);
        let mut engine = engine_on_a_plane(Faulty::new(Fault::Panics));
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            basins.assign_engine(&mut engine, array![0.5, 2.0].view())
        }));
        let panic = outcome.expect_err("the panic is passed on");
        assert_eq!(
            panic.downcast_ref::<String>().map(String::as_str),
            Some("the engine stopped on call 1")
        );
    }

    #[test]
    fn a_basin_escape_supplies_a_hard_reflection_normal() {
        let a = (1.0_f64 + 1.0 / 32.0).sqrt();
        let basins = Basins::new(vec![array![-a, a / 4.0]], vec![array![a, -a / 4.0]])
            .with_quench(QuenchConfig::default().with_force_tol(1.0e-8));
        let region = QuenchedTransitionRegion::new(Arc::new(TiltedWell), basins);
        let escaped = array![-0.02, -1.0];
        let violation = region
            .violation(escaped.view())
            .unwrap()
            .expect("the quench reaches a basin");
        let plane = Hyperplane::new(escaped, array![0.0, 1.0]).unwrap();
        let mut velocity = array![0.7, 0.0];
        let speed = velocity.dot(&velocity);
        rgsaddle::reflect_velocity(&mut velocity, violation.normal.view(), &plane).unwrap();
        assert!(velocity[0] < 0.0);
        assert!(velocity[1].abs() <= 16.0 * f64::EPSILON);
        assert!((velocity.dot(&velocity) - speed).abs() <= 64.0 * f64::EPSILON * speed);
    }

    /// Every start quenches to the product at `(1, 0)`. The query sits next
    /// to a second reactant, so the nearest reactant of the query and of
    /// the quenched configuration disagree.
    struct ProductBowl;

    impl PointSurface for ProductBowl {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (a, b) = (x[0] - 1.0, x[1]);
            Ok((0.5 * (a * a + b * b), array![a, b]))
        }
    }

    #[test]
    fn the_reflection_normal_uses_the_quenched_configuration() {
        let basins = Basins::new(
            vec![array![-1.0, 0.0], array![1.0, 3.0]],
            vec![array![1.0, 0.0]],
        )
        .with_quench(QuenchConfig::default().with_force_tol(1.0e-8));
        let region = QuenchedTransitionRegion::new(Arc::new(ProductBowl), basins);
        let violation = region
            .violation(array![0.2, 2.9].view())
            .unwrap()
            .expect("the quench reaches the product");
        assert!(violation.normal[0] > 0.5, "{:?}", violation.normal);
    }
}
