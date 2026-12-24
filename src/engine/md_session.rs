//! Dynamics of an external MD code over a session of `rgpot_core::md_session`.
//!
//! The session holds the state, evaluates the forces and integrates with its
//! own rigid constraints; [`MdSessionEngine`] gives it the interface of
//! [`DynamicsEngine`], so every sampler of this crate runs on it. A session is
//! a Rust type that implements [`MdSession`], or an engine library that exports
//! `rgpot_md_session_engine_create`, opened with
//! [`CAbiMdSession::open_engine`](rgpot_core::md_session::CAbiMdSession::open_engine).
//! `rgpot` builds two such libraries:
//!
//! | Library | `spec` | `options` |
//! |---|---|---|
//! | `libnblib_engine.so`, GROMACS `nblib` | `tpr PATH` with a run input file, or a topology text that begins with `nblib 1` | `threads=N` with a run input file |
//! | `libopenmm_engine.so`, OpenMM | the XML of a serialized `System` | the platform, `Reference` when absent |
//!
//! [`MdSessionEngine::new`] reads the forces at the current state. A run input
//! file brings the box and the positions along. A topology text and a `System`
//! bring no positions, so set them on the session first, and with a topology
//! text the box too.
//!
//! ## Units
//!
//! Units are Angstrom, ps and eV. The session counts mass in amu, and
//! `1 eV = 9648.5 amu A^2 / ps^2`, so [`MdSessionEngine::masses`] are in
//! `eV ps^2 / A^2`. With them `m v^2` and `k_B T` are both in eV.
//!
//! ## Hyperplane
//!
//! A new plane, new positions and new velocities are projected onto the active
//! hyperplane at once. Rigid groups follow when the next run starts: the
//! session then solves the plane and its own constraints together (Ryckaert,
//! Ciccotti, and Berendsen 1977; Andersen 1983; Leimkuhler and Matthews 2016).
//!
//! [`StepReport::constraint_force`] and [`MdSessionEngine::run`] report the
//! multiplier `lambda = -(n^T M^-1 F) / (n^T M^-1 n)` as the mean of the two
//! force kicks of a step, `(lambda(x_k) + lambda(x_{k+1})) / 2`, where
//! [`NativeEngine`](crate::engine::native::NativeEngine) reports
//! `lambda(x_{k+1})`. Both have the same mean over a run, which is `dF/dc`
//! (Sprik and Ciccotti 1998).
//!
//! A normal that does not move the rigid groups as a whole couples to their
//! constraints. The mean of the multiplier is then not the free-energy
//! derivative, because the metric determinant varies over the plane.
//! [`MdSessionEngine::check_rigid_translation`] refuses such a normal, and
//! [`MdSessionEngine::metrics`] gives the plane metric for the correction.
//!
//! ## Noise
//!
//! The noise of a run follows from the seed given to
//! [`DynamicsEngine::reseed`] or [`DynamicsEngine::shoot_velocities`] and from
//! the number of states set since. A run that goes on from the last one
//! continues its stream; a new state starts a stream of its own.
//!
//! ## Example
//!
//! ```rust,no_run
//! use std::path::Path;
//!
//! use rgflux::cu_reference::BOLTZMANN_EV_PER_K;
//! use rgflux::engine::md_session::MdSessionEngine;
//! use rgflux::engine::{DynamicsEngine, ThermostatConfig};
//! use rgpot_core::md_session::CAbiMdSession;
//!
//! // SAFETY: the library is an MD engine of the rgpot release this crate uses.
//! let session = unsafe {
//!     CAbiMdSession::open_engine(
//!         Path::new("libnblib_engine.so"),
//!         b"tpr topol.tpr",
//!         Some("threads=4"),
//!     )
//! }?;
//! let thermostat = ThermostatConfig::default()
//!     .with_gamma(1.0)
//!     .with_temperature(300.0)
//!     .with_boltzmann(BOLTZMANN_EV_PER_K);
//! let mut engine = MdSessionEngine::new(session, thermostat)?;
//! engine.shoot_velocities(7)?;
//! for _ in 0..1000 {
//!     let report = engine.step(0.001)?;
//!     println!("{} eV", report.potential_energy + report.kinetic_energy);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## References
//!
//! - Andersen, H. C. (1983). *Rattle: A "velocity" version of the shake
//!   algorithm for molecular dynamics calculations*. Journal of Computational
//!   Physics, 52, 24-34. <https://doi.org/10.1016/0021-9991(83)90014-1>
//! - Leimkuhler, B., and Matthews, C. (2016). *Efficient molecular dynamics
//!   using geodesic integration and solvent-solute splitting*. Proceedings of
//!   the Royal Society A, 472, 20160138. <https://doi.org/10.1098/rspa.2016.0138>
//! - Ryckaert, J.-P., Ciccotti, G., and Berendsen, H. J. C. (1977). *Numerical
//!   integration of the cartesian equations of motion of a system with
//!   constraints: molecular dynamics of n-alkanes*. Journal of Computational
//!   Physics, 23, 327-341. <https://doi.org/10.1016/0021-9991(77)90098-5>
//! - Sprik, M., and Ciccotti, G. (1998). *Free energy from constrained
//!   molecular dynamics*. The Journal of Chemical Physics, 109, 7737-7744.
//!   <https://doi.org/10.1063/1.477419>
//! - Steele, G. L., Lea, D., and Flood, C. H. (2014). *Fast splittable
//!   pseudorandom number generators*. Proceedings of the 2014 ACM
//!   International Conference on Object Oriented Programming Systems Languages
//!   & Applications, 453-472. <https://doi.org/10.1145/2660193.2660195>

use ndarray::{Array1, ArrayView1};
use rgpot_core::md_session::{
    AMU_A2_PS2_PER_EV, MdLangevinConfig, MdSession, MdSessionError, SplitMix64,
};

use crate::engine::gle::ColoredNoise;
use crate::engine::{
    DynamicsEngine, HyperplaneConstraint, StepReport, SurfaceVelocityPolicy, ThermostatConfig,
    draw_maxwell_boltzmann_velocities, rattle_velocities_in_place, reflect_velocity_in_place,
    shake_positions_in_place, validate_finite_slice, validate_masses, validate_unit_normal,
};
use crate::error::FluxError;

fn surface(error: MdSessionError) -> FluxError {
    FluxError::Surface(error.to_string())
}

/// Seeds of the noise streams of a session, one stream for each state.
///
/// A session starts its SplitMix64 sequence (Steele, Lea, and Flood 2014) at
/// the seed it gets, so two seeds a few increments apart give the same numbers,
/// shifted. The seed of the caller and the number of the state are therefore
/// both hashed with the output function of the generator.
struct NoiseSeeds {
    seeds: SplitMix64,
    current: u64,
}

impl NoiseSeeds {
    /// Start with the first stream of `seed`.
    fn new(seed: u64) -> Self {
        let mut seeds = SplitMix64::new(SplitMix64::new(seed).next_u64());
        let current = seeds.next_u64();
        Self { seeds, current }
    }

    /// Go on to the stream of the next state.
    fn advance(&mut self) {
        self.current = self.seeds.next_u64();
    }
}

/// An engine that integrates through an `rgpot` MD session.
pub struct MdSessionEngine<S: MdSession> {
    session: S,
    masses: Array1<f64>,
    positions: Array1<f64>,
    velocities: Array1<f64>,
    forces: Array1<f64>,
    potential: f64,
    thermostat: ThermostatConfig,
    constraint: Option<HyperplaneConstraint>,
    /// Point and normal of the constraint, as the session takes them.
    plane: Option<(Vec<f64>, Vec<f64>)>,
    cell: Option<[f64; 9]>,
    noise: NoiseSeeds,
    metrics: Vec<f64>,
}

impl<S: MdSession> MdSessionEngine<S> {
    /// Take over `session` at its current state, with the noise of seed 1.
    ///
    /// # Errors
    ///
    /// A colored-noise or athermal thermostat, a site without mass, a state
    /// that is not finite or has another length than the masses, or a failing
    /// session call.
    pub fn new(mut session: S, thermostat: ThermostatConfig) -> Result<Self, FluxError> {
        check_thermostat(&thermostat)?;
        session.initialize().map_err(surface)?;
        let masses: Array1<f64> = session
            .masses()
            .map_err(surface)?
            .iter()
            .flat_map(|mass| [mass / AMU_A2_PS2_PER_EV; 3])
            .collect();
        if masses.len() != session.dof() {
            return Err(FluxError::Shape {
                expected: session.dof(),
                got: masses.len(),
                context: "MD session masses",
            });
        }
        validate_masses(masses.view())?;
        let cell = session.periodic_box().ok();
        let mut engine = Self {
            session,
            masses,
            positions: Array1::default(0),
            velocities: Array1::default(0),
            forces: Array1::default(0),
            potential: 0.0,
            thermostat,
            constraint: None,
            plane: None,
            cell,
            noise: NoiseSeeds::new(1),
            metrics: Vec::new(),
        };
        engine.refresh()?;
        Ok(engine)
    }

    /// Borrow the session.
    pub const fn session(&self) -> &S {
        &self.session
    }

    /// Refuse a normal that deforms or rotates a rigid group.
    ///
    /// `groups` are atom index lists, one per group of atoms joined by rigid
    /// constraints. The normal must be proportional to the atom masses within
    /// each group and axis. A translation of whole groups is orthogonal, in
    /// the inverse-mass metric, to every internal constraint, so the metric
    /// determinant of the plane is constant.
    ///
    /// # Errors
    ///
    /// A normal that deforms or rotates a group, is not of unit length or has
    /// another length than the masses, or a group with an atom that the session
    /// does not have.
    pub fn check_rigid_translation(
        &self,
        normal: ArrayView1<'_, f64>,
        groups: &[Vec<usize>],
    ) -> Result<(), FluxError> {
        validate_unit_normal(normal, self.masses.len())?;
        for group in groups {
            if group.iter().any(|&atom| atom >= self.masses.len() / 3) {
                return Err(FluxError::InvalidConfig(
                    "a rigid group names an atom that the session does not have",
                ));
            }
            for axis in 0..3 {
                let ratio = |atom: &usize| normal[3 * atom + axis] / self.masses[3 * atom + axis];
                let Some(first) = group.first().map(ratio) else {
                    continue;
                };
                for atom in group {
                    let scale = first.abs().max(ratio(atom).abs());
                    if (ratio(atom) - first).abs() > 1e-9 * scale {
                        return Err(FluxError::InvalidConfig(
                            "the hyperplane normal does not translate a rigid group as a whole",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn config(&self, dt: f64) -> Result<MdLangevinConfig, FluxError> {
        Ok(MdLangevinConfig::default()
            .with_k_t(self.thermostat.thermal_energy()?)
            .with_friction(self.thermostat.gamma)
            .with_time_step(dt)
            .with_seed(self.noise.current)
            .with_record_constraint_force(self.plane.is_some()))
    }

    /// `values` when they are finite and one for each coordinate.
    fn checked(&self, values: Vec<f64>, context: &'static str) -> Result<Array1<f64>, FluxError> {
        if values.len() != self.masses.len() {
            return Err(FluxError::Shape {
                expected: self.masses.len(),
                got: values.len(),
                context,
            });
        }
        let values = Array1::from(values);
        validate_finite_slice(values.view(), context)?;
        Ok(values)
    }

    /// Read the state of the session.
    fn refresh(&mut self) -> Result<(), FluxError> {
        let state = self.session.state().map_err(surface)?;
        let positions = self.checked(state.positions, "MD session positions")?;
        let velocities = self.checked(state.velocities, "MD session velocities")?;
        let forces = self.checked(state.forces, "MD session forces")?;
        if !state.potential_energy.is_finite() {
            return Err(FluxError::NonFinite("MD session potential energy"));
        }
        self.positions = positions;
        self.velocities = velocities;
        self.forces = forces;
        self.potential = state.potential_energy;
        Ok(())
    }

    /// Hand `velocities` to the session as they are. This ends its stream.
    fn send_velocities(&mut self, velocities: Array1<f64>) -> Result<(), FluxError> {
        self.session
            .set_velocities(&velocities.to_vec())
            .map_err(surface)?;
        self.velocities = velocities;
        self.noise.advance();
        Ok(())
    }

    /// Advance `steps` steps in one session call and return the multiplier of
    /// each step, empty without a hyperplane.
    ///
    /// # Errors
    ///
    /// A time step that is not finite and positive, a failing session call, a
    /// state or a multiplier that is not finite, or a session that reports no
    /// multiplier on a hyperplane.
    pub fn run(&mut self, dt: f64, steps: usize) -> Result<Vec<f64>, FluxError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluxError::InvalidConfig(
                "MdSessionEngine needs a finite positive timestep",
            ));
        }
        let config = self.config(dt)?;
        let plane = self
            .plane
            .as_ref()
            .map(|(point, normal)| (point.as_slice(), normal.as_slice()));
        let outcome = self
            .session
            .run_langevin(&config, plane, &[], &[], steps)
            .map_err(surface)?;
        self.refresh()?;
        if self.plane.is_some() && outcome.constraint_force.len() != steps {
            return Err(FluxError::InvalidConfig(
                "the MD session reported no constraint force",
            ));
        }
        if outcome.constraint_force.iter().any(|l| !l.is_finite()) {
            return Err(FluxError::NonFinite("MD session constraint force"));
        }
        self.metrics = outcome.constraint_metric;
        Ok(outcome.constraint_force)
    }

    /// Plane metric of each step of the last [`Self::run`] in 1/amu, empty when
    /// the engine does not report one.
    ///
    /// The free energy along the plane offset is the integral of the mean
    /// multiplier minus `k_B T ln <Z^(-1/2)>`.
    pub fn metrics(&self) -> &[f64] {
        &self.metrics
    }
}

fn check_thermostat(thermostat: &ThermostatConfig) -> Result<(), FluxError> {
    if thermostat.thermal_energy()? <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "MdSessionEngine needs a positive thermal energy",
        ));
    }
    if thermostat.noise != ColoredNoise::White {
        return Err(FluxError::InvalidConfig(
            "MdSessionEngine does not support colored-noise thermostats",
        ));
    }
    Ok(())
}

impl<S: MdSession> DynamicsEngine for MdSessionEngine<S> {
    fn dof(&self) -> usize {
        self.masses.len()
    }

    fn masses(&self) -> ArrayView1<'_, f64> {
        self.masses.view()
    }

    fn positions(&self) -> ArrayView1<'_, f64> {
        self.positions.view()
    }

    fn set_positions(&mut self, positions: ArrayView1<'_, f64>) -> Result<(), FluxError> {
        let mut positions = self.checked(positions.to_vec(), "MdSessionEngine positions")?;
        if let Some(plane) = &self.constraint {
            shake_positions_in_place(&mut positions, self.masses.view(), plane)?;
        }
        self.session
            .set_positions(&positions.to_vec())
            .map_err(surface)?;
        self.noise.advance();
        self.refresh()
    }

    fn velocities(&self) -> ArrayView1<'_, f64> {
        self.velocities.view()
    }

    fn set_velocities(&mut self, velocities: ArrayView1<'_, f64>) -> Result<(), FluxError> {
        let mut velocities = self.checked(velocities.to_vec(), "MdSessionEngine velocities")?;
        if let Some(plane) = &self.constraint {
            rattle_velocities_in_place(&mut velocities, self.masses.view(), plane);
        }
        self.send_velocities(velocities)
    }

    fn cell(&self) -> Option<&[f64; 9]> {
        self.cell.as_ref()
    }

    fn set_cell(&mut self, cell: Option<[f64; 9]>) -> Result<(), FluxError> {
        match cell {
            Some(cell) if self.cell != Some(cell) => {
                if cell.iter().any(|entry| !entry.is_finite()) {
                    return Err(FluxError::NonFinite("MdSessionEngine cell"));
                }
                self.session.set_periodic_box(&cell).map_err(surface)?;
                self.cell = Some(cell);
                self.refresh()?;
            }
            None if self.cell.is_some() => {
                return Err(FluxError::InvalidConfig(
                    "a periodic MD session cannot drop its cell",
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn thermostat(&self) -> &ThermostatConfig {
        &self.thermostat
    }

    fn set_thermostat(&mut self, thermostat: ThermostatConfig) -> Result<(), FluxError> {
        check_thermostat(&thermostat)?;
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
        let Some(plane) = constraint else {
            self.constraint = None;
            self.plane = None;
            return Ok(());
        };
        plane.validate()?;
        validate_unit_normal(plane.normal.view(), self.dof())?;
        let normal = plane.normal.to_vec();
        let point = normal.iter().map(|n| n * plane.offset).collect();
        self.plane = Some((point, normal));
        self.constraint = Some(plane);
        let (positions, velocities) = (self.positions.clone(), self.velocities.clone());
        self.set_positions(positions.view())?;
        self.set_velocities(velocities.view())
    }

    fn energy_and_forces(&mut self) -> Result<(f64, Array1<f64>), FluxError> {
        Ok((self.potential, self.forces.clone()))
    }

    fn step(&mut self, dt: f64) -> Result<StepReport, FluxError> {
        let lambda = self.run(dt, 1)?.first().copied();
        Ok(
            StepReport::new(self.potential, self.kinetic_energy(), lambda)
                .with_constraint_metric(self.metrics.first().copied()),
        )
    }

    /// Starts the stream of `seed` from its beginning, also when the last run
    /// drew from it: a session goes on with a stream until it gets a new state.
    fn reseed(&mut self, seed: u64) -> Result<(), FluxError> {
        self.send_velocities(self.velocities.clone())?;
        self.noise = NoiseSeeds::new(seed);
        Ok(())
    }

    /// The draw takes no account of rigid groups; the session projects it onto
    /// them when the next run starts.
    fn shoot_velocities(&mut self, seed: u64) -> Result<(), FluxError> {
        let kbt = self.thermostat.thermal_energy()?;
        let drawn = draw_maxwell_boltzmann_velocities(self.masses(), kbt, seed)?;
        self.set_velocities(drawn.view())?;
        self.noise = NoiseSeeds::new(seed);
        Ok(())
    }

    fn reflect_velocity(&mut self, normal: ArrayView1<'_, f64>) -> Result<f64, FluxError> {
        let mut velocities = self.velocities.clone();
        let along = reflect_velocity_in_place(&mut velocities, self.masses.view(), normal)?;
        self.send_velocities(velocities)?;
        Ok(along)
    }

    fn apply_dividing_surface(
        &mut self,
        normal: ArrayView1<'_, f64>,
        policy: SurfaceVelocityPolicy,
    ) -> Result<f64, FluxError> {
        validate_unit_normal(normal, self.dof())?;
        let along = rgmin::vecops::dot(normal, self.velocities.view());
        if along > 0.0 {
            return Ok(along);
        }
        match policy {
            SurfaceVelocityPolicy::Reflect if along < 0.0 => self.reflect_velocity(normal),
            SurfaceVelocityPolicy::Reflect => Err(FluxError::InvalidConfig(
                "zero normal velocity cannot be oriented positive by reflection",
            )),
            SurfaceVelocityPolicy::RejectRedraw { seed, max_attempts } => {
                for attempt in 0..max_attempts {
                    self.shoot_velocities(seed.wrapping_add(attempt as u64))?;
                    let along = rgmin::vecops::dot(normal, self.velocities.view());
                    if along > 0.0 {
                        return Ok(along);
                    }
                }
                Err(FluxError::SurfaceRejection { max_attempts })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rgpot_core::md_session::{MdLangevinOutcome, MdSessionState};

    /// Masses of the two atoms in amu.
    const HEAVY: f64 = 16.0;
    const LIGHT: f64 = 1.0;

    /// Records what the engine asks for; the multiplier is a constant.
    ///
    /// The noise stream follows the session contract: a run with the seed of
    /// the live stream continues it, and a new state ends it.
    #[derive(Default)]
    struct Recorder {
        x: Vec<f64>,
        v: Vec<f64>,
        live: Option<u64>,
        /// Seed of every stream that a run started.
        streams: Vec<u64>,
        offsets: Vec<f64>,
    }

    impl Recorder {
        fn at_rest() -> Self {
            Self {
                x: vec![0.0; 6],
                v: vec![0.0; 6],
                ..Self::default()
            }
        }
    }

    impl MdSession for Recorder {
        fn dof(&self) -> usize {
            6
        }
        fn masses(&self) -> Result<Vec<f64>, MdSessionError> {
            Ok(vec![HEAVY, LIGHT])
        }
        fn set_positions(&mut self, positions: &[f64]) -> Result<(), MdSessionError> {
            self.x = positions.to_vec();
            self.live = None;
            Ok(())
        }
        fn set_velocities(&mut self, velocities: &[f64]) -> Result<(), MdSessionError> {
            self.v = velocities.to_vec();
            self.live = None;
            Ok(())
        }
        fn step_langevin(
            &mut self,
            _: &MdLangevinConfig,
            _: &[f64],
            _: &[f64],
            _: &[f64],
            _: &[f64],
            _: usize,
        ) -> Result<usize, MdSessionError> {
            Err(MdSessionError::new("unused"))
        }
        fn step_nve(&mut self, _: f64, _: usize) -> Result<(), MdSessionError> {
            Err(MdSessionError::new("unused"))
        }
        fn state(&mut self) -> Result<MdSessionState, MdSessionError> {
            Ok(MdSessionState::default()
                .with_positions(self.x.clone())
                .with_velocities(self.v.clone())
                .with_forces(vec![0.0; 6]))
        }
        fn run_langevin(
            &mut self,
            config: &MdLangevinConfig,
            plane: Option<(&[f64], &[f64])>,
            _: &[f64],
            _: &[f64],
            steps: usize,
        ) -> Result<MdLangevinOutcome, MdSessionError> {
            if self.live != Some(config.seed) {
                self.live = Some(config.seed);
                self.streams.push(config.seed);
            }
            let mut outcome = MdLangevinOutcome::default();
            if let Some((point, normal)) = plane {
                self.offsets
                    .push(point.iter().zip(normal).map(|(p, n)| p * n).sum());
                outcome.constraint_force = vec![0.25; steps];
                outcome.constraint_metric = vec![0.0625; steps];
            }
            Ok(outcome)
        }
    }

    fn thermostat() -> ThermostatConfig {
        ThermostatConfig::default().with_temperature(0.025)
    }

    fn engine() -> MdSessionEngine<Recorder> {
        MdSessionEngine::new(Recorder::at_rest(), thermostat()).expect("engine")
    }

    /// The plane of the `x` distance between the two atoms.
    fn distance_plane(distance: f64) -> HyperplaneConstraint {
        let direction = Array1::from(vec![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        HyperplaneConstraint::from_direction(direction.view(), distance / 2.0_f64.sqrt())
            .expect("plane")
    }

    /// `after` is `before` moved along `M^-1 n`: the distance takes `value`,
    /// the centre of mass and every other coordinate stay.
    fn assert_projected(before: &[f64], after: &[f64], value: f64) {
        assert_relative_eq!(after[3] - after[0], value, epsilon = 1e-14);
        assert_relative_eq!(
            HEAVY * after[0] + LIGHT * after[3],
            HEAVY * before[0] + LIGHT * before[3],
            epsilon = 1e-13
        );
        for k in [1, 2, 4, 5] {
            assert_eq!(after[k], before[k]);
        }
    }

    /// No number of one stream turns up in another within 4096 draws.
    fn assert_disjoint(streams: &[u64]) {
        let mut seen = std::collections::HashSet::new();
        for &seed in streams {
            let mut noise = SplitMix64::new(seed);
            for _ in 0..4096 {
                assert!(seen.insert(noise.next_u64()), "stream {seed} repeats noise");
            }
        }
    }

    #[test]
    fn kinetic_and_thermal_energy_are_both_in_ev() {
        let mut engine = engine();
        engine
            .set_velocities(Array1::from(vec![1.0, 0.0, -2.0, 0.0, 0.0, 0.0]).view())
            .expect("velocities");
        // m v^2 / 2 with 1 amu A^2 / ps^2 = 1.0364269656262175e-4 eV.
        let expected = 0.5 * HEAVY * 5.0 * 1.036_426_965_626_217_5e-4;
        assert_relative_eq!(engine.kinetic_energy(), expected, max_relative = 1e-14);

        // A Maxwell-Boltzmann draw carries kT / 2 per coordinate: 3 kT for
        // the six, with a standard deviation of sqrt(3) kT for one draw.
        let kbt = engine.thermostat().thermal_energy().expect("kT");
        let draws = 2000;
        let mut sum = 0.0;
        for seed in 0..draws {
            engine.shoot_velocities(seed).expect("shoot");
            sum += engine.kinetic_energy() / kbt;
        }
        let error = (3.0 / draws as f64).sqrt();
        assert!((sum / draws as f64 - 3.0).abs() < 4.0 * error);
    }

    #[test]
    fn a_new_state_starts_a_new_stream_and_a_chunk_continues_one() {
        let mut engine = engine();
        engine.reseed(7).expect("reseed");
        engine.run(0.001, 2).expect("run");
        engine.run(0.001, 2).expect("run");
        assert_eq!(engine.session().streams.len(), 1);
        engine
            .set_positions(Array1::zeros(6).view())
            .expect("positions");
        engine.run(0.001, 2).expect("run");
        engine
            .set_velocities(Array1::zeros(6).view())
            .expect("velocities");
        engine.run(0.001, 2).expect("run");
        assert_eq!(engine.session().streams.len(), 3);
        assert_disjoint(&engine.session().streams);
    }

    #[test]
    fn the_same_seed_again_starts_its_stream_again() {
        let mut engine = engine();
        for _ in 0..2 {
            engine.reseed(7).expect("reseed");
            engine.run(0.001, 2).expect("run");
        }
        for _ in 0..2 {
            engine.shoot_velocities(9).expect("shoot");
            engine.run(0.001, 2).expect("run");
        }
        let [first, second, third, fourth] = engine.session().streams[..] else {
            panic!("four streams expected: {:?}", engine.session().streams);
        };
        assert_eq!(first, second);
        assert_eq!(third, fourth);
        assert_disjoint(&[first, third]);
    }

    #[test]
    fn shots_numbered_by_the_increment_of_the_generator_share_no_noise() {
        // `kappa` gives shot `i` the seed `seed + i * INCREMENT`.
        const INCREMENT: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut engine = engine();
        for shot in 0..4_u64 {
            let seed = 7_u64.wrapping_add(shot.wrapping_mul(INCREMENT));
            engine.shoot_velocities(seed).expect("shoot");
            engine.run(0.001, 2).expect("run");
            let reversed = engine.velocities().mapv(|v| -v);
            engine.set_velocities(reversed.view()).expect("reverse");
            engine.run(0.001, 2).expect("run");
        }
        assert_eq!(engine.session().streams.len(), 8);
        assert_disjoint(&engine.session().streams);
    }

    #[test]
    fn the_plane_reaches_the_session_and_its_multiplier_returns() {
        let mut engine = engine();
        let mut normal = Array1::zeros(6);
        normal[0] = 1.0;
        let plane = HyperplaneConstraint::new(normal, 1.5).expect("plane");
        engine.set_constraint(Some(plane)).expect("constraint");
        let report = engine.step(0.001).expect("step");
        assert_eq!(report.constraint_force, Some(0.25));
        assert_eq!(report.constraint_metric, Some(0.0625));
        assert_relative_eq!(engine.session().offsets[0], 1.5);
    }

    #[test]
    fn every_new_state_and_plane_is_projected() {
        let x = vec![0.5, 1.0, -2.0, 4.0, 0.25, 3.0];
        let v = vec![3.0, -1.0, 0.5, -2.0, 0.75, 1.5];
        let mut engine = engine();
        engine
            .set_positions(Array1::from(x.clone()).view())
            .expect("positions");
        engine
            .set_velocities(Array1::from(v.clone()).view())
            .expect("velocities");
        assert_eq!(engine.session().x, x);
        assert_eq!(engine.session().v, v);

        engine
            .set_constraint(Some(distance_plane(2.0)))
            .expect("plane");
        assert_projected(&x, &engine.session().x, 2.0);
        assert_projected(&v, &engine.session().v, 0.0);

        engine
            .set_positions(Array1::from(x.clone()).view())
            .expect("positions");
        engine
            .set_velocities(Array1::from(v.clone()).view())
            .expect("velocities");
        assert_projected(&x, &engine.session().x, 2.0);
        assert_projected(&v, &engine.session().v, 0.0);
        assert_eq!(engine.positions().to_vec(), engine.session().x);
        assert_eq!(engine.velocities().to_vec(), engine.session().v);

        engine.shoot_velocities(7).expect("shoot");
        let free = draw_maxwell_boltzmann_velocities(engine.masses(), 0.025, 7).expect("draw");
        assert_projected(&free.to_vec(), &engine.session().v, 0.0);

        engine.set_constraint(None).expect("no plane");
        engine
            .set_positions(Array1::from(x.clone()).view())
            .expect("positions");
        assert_eq!(engine.session().x, x);
    }

    #[test]
    fn a_dividing_surface_turns_the_velocities_of_the_session() {
        let mut engine = engine();
        engine
            .set_velocities(Array1::from(vec![3.0, -1.0, 0.5, -2.0, 0.75, 1.5]).view())
            .expect("velocities");
        let kinetic = engine.kinetic_energy();
        let normal = distance_plane(0.0).normal;
        let along = engine
            .apply_dividing_surface(normal.view(), SurfaceVelocityPolicy::Reflect)
            .expect("reflect");
        assert_relative_eq!(along, 5.0 / 2.0_f64.sqrt(), max_relative = 1e-14);
        assert_relative_eq!(engine.kinetic_energy(), kinetic, max_relative = 1e-14);
        assert_eq!(engine.velocities().to_vec(), engine.session().v);
    }

    #[test]
    fn a_wrong_length_is_a_shape_error() {
        let mut engine = engine();
        let short = Array1::zeros(5);
        let of_five = |result| {
            matches!(
                result,
                Err(FluxError::Shape {
                    expected: 6,
                    got: 5,
                    ..
                })
            )
        };
        assert!(of_five(engine.set_positions(short.view())));
        assert!(of_five(engine.set_velocities(short.view())));
        let mut normal = short.clone();
        normal[0] = 1.0;
        let plane = HyperplaneConstraint::new(normal, 0.0).expect("plane");
        assert!(of_five(engine.set_constraint(Some(plane))));
        assert!(engine.constraint().is_none());
    }

    #[test]
    fn a_state_that_does_not_fit_is_refused() {
        let build = |x: Vec<f64>, v: Vec<f64>| {
            let session = Recorder {
                x,
                v,
                ..Recorder::default()
            };
            MdSessionEngine::new(session, thermostat()).map(|_| ())
        };
        assert_eq!(build(vec![0.0; 6], vec![0.0; 6]), Ok(()));
        for (x, v) in [(3, 6), (6, 3)] {
            assert!(matches!(
                build(vec![0.0; x], vec![0.0; v]),
                Err(FluxError::Shape {
                    expected: 6,
                    got: 3,
                    ..
                })
            ));
        }
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                build(vec![bad; 6], vec![0.0; 6]),
                Err(FluxError::NonFinite(_))
            ));
            assert!(matches!(
                build(vec![0.0; 6], vec![bad; 6]),
                Err(FluxError::NonFinite(_))
            ));
        }
    }

    #[test]
    fn colored_noise_is_refused_at_construction_and_later() {
        let colored = thermostat().with_noise(ColoredNoise::SmartSampling);
        let refused = |result| {
            matches!(
                result,
                Err(FluxError::InvalidConfig(
                    "MdSessionEngine does not support colored-noise thermostats"
                ))
            )
        };
        assert!(refused(
            MdSessionEngine::new(Recorder::at_rest(), colored).map(|_| ())
        ));
        let mut engine = engine();
        assert!(refused(engine.set_thermostat(colored)));
        assert_eq!(*engine.thermostat(), thermostat());
    }

    #[test]
    fn a_normal_that_bends_a_rigid_group_is_refused() {
        let engine = engine();
        let norm = 16.0_f64.hypot(1.0);
        let whole = Array1::from(vec![16.0 / norm, 0.0, 0.0, 1.0 / norm, 0.0, 0.0]);
        let single = Array1::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let groups = [vec![0, 1]];
        assert!(
            engine
                .check_rigid_translation(whole.view(), &groups)
                .is_ok()
        );
        assert!(
            engine
                .check_rigid_translation(single.view(), &groups)
                .is_err()
        );
        assert!(matches!(
            engine.check_rigid_translation(whole.view(), &[vec![0, 2]]),
            Err(FluxError::InvalidConfig(message)) if message.contains("names an atom")
        ));
    }
}
