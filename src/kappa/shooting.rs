//! Free flight from a dividing surface on a [`DynamicsEngine`], shared by the
//! transmission estimators.

use ndarray::{ArrayView1, ArrayView2};
use rgmin::vecops::dot;

use crate::engine::{DynamicsEngine, HyperplaneConstraint, validate_finite_slice};
use crate::error::FluxError;
use crate::kappa::bennett_chandler::{ReactiveTrajectory, ShootingConfig, Side};
use crate::kappa::first_crossing::{Counting, Crossing, returned_at};
use crate::kappa::quench::Endpoint;
use crate::stats::MIN_STATIONARITY_SAMPLES;

/// SplitMix64 golden-ratio increment separating per-configuration PRNG seeds.
const SHOT_SEED_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 mixing constant separating antithetic `(-v)` Langevin noise streams.
const ANTITHETIC_SEED_MIX: u64 = 0xBF58_476D_1CE4_E5B9;

/// Refuse shooting input before the engine is touched.
fn check<E: DynamicsEngine + ?Sized>(
    engine: &E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
) -> Result<(), FluxError> {
    if initial_positions.nrows() == 0 {
        return Err(FluxError::EmptyInput(
            "shooting requires at least one initial configuration",
        ));
    }
    let dof = engine.dof();
    if initial_positions.ncols() != dof {
        return Err(FluxError::Shape {
            expected: dof,
            got: initial_positions.ncols(),
            context: "shooting initial_positions columns",
        });
    }
    dividing_surface.validate()?;
    if dividing_surface.normal.len() != dof {
        return Err(FluxError::Shape {
            expected: dof,
            got: dividing_surface.normal.len(),
            context: "shooting dividing_surface normal",
        });
    }
    if config.steps < MIN_STATIONARITY_SAMPLES {
        return Err(FluxError::InvalidConfig(
            "ShootingConfig::steps must be at least 4",
        ));
    }
    if !config.time_step.is_finite() || config.time_step <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "ShootingConfig::time_step must be finite and positive",
        ));
    }
    let commit_checkpoints = config.kappa.commit_checkpoints;
    if commit_checkpoints > config.steps {
        return Err(FluxError::InvalidConfig(
            "KappaConfig::commit_checkpoints must not exceed ShootingConfig::steps",
        ));
    }
    let commitment_distance = config.kappa.commitment_distance;
    if !commitment_distance.is_finite() {
        return Err(FluxError::NonFinite("KappaConfig::commitment_distance"));
    }
    if commit_checkpoints > 0 && commitment_distance <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "KappaConfig::commitment_distance must be strictly positive when early commitment is enabled",
        ));
    }
    if commit_checkpoints == 0 && commitment_distance < 0.0 {
        return Err(FluxError::InvalidConfig(
            "KappaConfig::commitment_distance must be non-negative",
        ));
    }
    for row in initial_positions.rows() {
        validate_finite_slice(row, "shooting initial_positions")?;
    }
    Ok(())
}

/// Run `work` with the hyperplane constraint of `engine` lifted. The
/// constraint is put back also when `work` fails.
fn unconstrained<E: DynamicsEngine + ?Sized, T>(
    engine: &mut E,
    work: impl FnOnce(&mut E) -> Result<T, FluxError>,
) -> Result<T, FluxError> {
    let constraint = engine.constraint().cloned();
    engine.set_constraint(None)?;
    let outcome = work(engine);
    let restored = engine.set_constraint(constraint);
    let value = outcome?;
    restored?;
    Ok(value)
}

/// The seed of the shot from initial configuration `index`.
fn shot_seed(config: &ShootingConfig, index: usize) -> u64 {
    config
        .seed
        .wrapping_add((index as u64).wrapping_mul(SHOT_SEED_INCREMENT))
}

/// Put `engine` at `start` with the thermal velocity and the noise of `seed`.
fn launch<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    start: ArrayView1<'_, f64>,
    seed: u64,
) -> Result<(), FluxError> {
    engine.set_positions(start)?;
    engine.shoot_velocities(seed)
}

/// Put `engine` at `start` with the reverse of `velocity`, which [`launch`]
/// drew for `seed`, and with noise independent of that half.
fn launch_reversed<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    start: ArrayView1<'_, f64>,
    seed: u64,
    velocity: ArrayView1<'_, f64>,
) -> Result<(), FluxError> {
    launch(engine, start, seed ^ ANTITHETIC_SEED_MIX)?;
    engine.set_velocities(velocity.mapv(|c| -c).view())
}

/// Follow `engine` for `steps` and record its side after each. A half that
/// commits gives its side to every step left; one that reaches `until` ends
/// there.
fn half<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    steps: usize,
    config: &ShootingConfig,
    until: Option<Side>,
) -> Result<Vec<Side>, FluxError> {
    let commit_checkpoints = config.kappa.commit_checkpoints;
    let commitment_distance = config.kappa.commitment_distance;
    let mut sides = Vec::with_capacity(steps);
    let mut run: (Option<Side>, usize) = (None, 0);
    for _ in 0..steps {
        engine.step(config.time_step)?;
        let s = dividing_surface.signed_distance(engine.positions())?;
        let side = Side::from_signed_distance(s);
        sides.push(side);
        if until == Some(side) {
            break;
        }
        let state = if s <= -commitment_distance {
            Some(Side::Reactant)
        } else if s >= commitment_distance {
            Some(Side::Product)
        } else {
            None
        };
        run = match (state, run.0) {
            (Some(curr), Some(prev)) if curr == prev => (state, run.1 + 1),
            (Some(_), _) => (state, 1),
            (None, _) => (None, 0),
        };
        if commit_checkpoints > 0 && run.1 >= commit_checkpoints {
            sides.resize(steps, side);
            break;
        }
    }
    Ok(sides)
}

/// Follow one half, or both of an antithetic pair, from every initial
/// configuration. `classify` gives the state of `engine` at the end of a half.
pub(super) fn trajectories<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
    mut classify: impl FnMut(&mut E) -> Result<Option<Endpoint>, FluxError>,
) -> Result<Vec<ReactiveTrajectory>, FluxError> {
    check(engine, dividing_surface, initial_positions, config)?;
    let mut follow = |engine: &mut E, normal_velocity: f64| {
        let sides = half(engine, dividing_surface, config.steps, config, None)?;
        let mut trajectory = ReactiveTrajectory::new(normal_velocity, sides)?;
        trajectory.end_state = classify(engine)?;
        Ok::<_, FluxError>(trajectory)
    };
    unconstrained(engine, |engine| {
        let halves = if config.antithetic { 2 } else { 1 };
        let mut trajectories = Vec::with_capacity(halves * initial_positions.nrows());
        for (index, start) in initial_positions.rows().into_iter().enumerate() {
            let seed = shot_seed(config, index);
            launch(engine, start, seed)?;
            let velocity = engine.velocities().to_owned();
            let normal_velocity = dot(dividing_surface.normal.view(), velocity.view());
            trajectories.push(follow(engine, normal_velocity)?);
            if config.antithetic {
                launch_reversed(engine, start, seed, velocity.view())?;
                trajectories.push(follow(engine, -normal_velocity)?);
            }
        }
        Ok(trajectories)
    })
}

/// The shots of [`trajectories`], one crossing per start with its past half
/// first. Under [`Counting::FirstCrossing`], a past half ends where it returns
/// to the product side. The future half then stops at the same step, and
/// `classify` sees neither.
pub(super) fn crossings<E: DynamicsEngine + ?Sized>(
    engine: &mut E,
    dividing_surface: &HyperplaneConstraint,
    initial_positions: ArrayView2<'_, f64>,
    config: &ShootingConfig,
    counting: Counting,
    mut classify: impl FnMut(&mut E) -> Result<Option<Endpoint>, FluxError>,
) -> Result<Vec<Crossing>, FluxError> {
    check(engine, dividing_surface, initial_positions, config)?;
    if !config.antithetic {
        return Err(FluxError::InvalidConfig(
            "a crossing needs both halves of a shot: turn ShootingConfig::antithetic on",
        ));
    }
    let until = match counting {
        Counting::Final => None,
        Counting::FirstCrossing => Some(Side::Product),
    };
    let steps = config.steps;
    unconstrained(engine, |engine| {
        let mut crossings = Vec::with_capacity(initial_positions.nrows());
        for (index, start) in initial_positions.rows().into_iter().enumerate() {
            let seed = shot_seed(config, index);
            launch(engine, start, seed)?;
            let velocity = engine.velocities().to_owned();
            let normal_velocity = dot(dividing_surface.normal.view(), velocity.view());
            // The noise goes with the drawn velocity or with its reverse,
            // whichever of them points to the product.
            let begin = |engine: &mut E, drawn: bool| {
                if drawn {
                    launch(engine, start, seed)?;
                    engine.set_velocities(velocity.view())
                } else {
                    launch_reversed(engine, start, seed, velocity.view())
                }
            };
            let future_is_drawn = normal_velocity > 0.0;

            begin(engine, !future_is_drawn)?;
            let past = half(engine, dividing_surface, steps, config, until)?;
            let first = returned_at(&past).unwrap_or(steps);
            let followed = if until.is_some() { first } else { steps };
            let mut end = |engine: &mut E| {
                if followed == steps {
                    classify(engine)
                } else {
                    Ok(None)
                }
            };
            let past_end = end(engine)?;
            begin(engine, future_is_drawn)?;
            let future = half(engine, dividing_surface, followed, config, None)?;
            let future_end = end(engine)?;
            crossings.push(Crossing {
                speed: normal_velocity.abs(),
                steps,
                first,
                future,
                past_end,
                future_end,
            });
        }
        Ok(crossings)
    })
}
