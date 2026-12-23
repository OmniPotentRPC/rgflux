#![cfg(feature = "rgpot-session")]

//! [`MdSessionEngine`] over a session behind the C table of `rgpot`.
//!
//! The MD code of these tests is the [`NativeEngine`] on independent springs,
//! behind the callbacks of `rgpot_md_session_ops` and in the units of that
//! table: Angstrom, ps, eV and amu. The expected values are closed forms, or
//! the trajectory of a second `NativeEngine` that gets the same seeds.

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use approx::{assert_abs_diff_eq, assert_relative_eq};
use ndarray::{Array1, ArrayView1, array};
use rgflux::FluxError;
use rgflux::engine::md_session::MdSessionEngine;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{DynamicsEngine, HyperplaneConstraint, ThermostatConfig};
use rgflux::hyperplane::{HyperplaneConfig, sample_hyperplane};
use rgpot_core::md_session::{
    AMU_A2_PS2_PER_EV, CAbiMdSession, MdLangevinRequest, MdLangevinResult, MdSessionOps,
};

/// `1 eV / (1 amu A^2)` in 1/ps^2: the Faraday constant `e N_A`, exact in the
/// SI, over the molar mass constant of 1 g/mol.
const PER_PS2: f64 = 1.602_176_634e-19 * 6.022_140_76e23 / 10.0;

/// Masses of the two atoms in amu.
const AMU: [f64; 2] = [16.0, 1.0];
/// Stiffness of the spring of each coordinate in eV/A^2.
const STIFFNESS: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 1.5, 2.5];
/// Time step in ps. The fastest spring turns by 0.2 rad in it.
const DT: f64 = 0.001;

/// Springs from the origin, `V = sum_i k_i x_i^2 / 2`, up to a distance.
struct Springs {
    reach: f64,
}

impl rgsaddle::PointSurface for Springs {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
        if x.iter().any(|x| x.abs() > self.reach) {
            return Err(rgsaddle::SaddleError::Surface("a spring broke".to_owned()));
        }
        let gradient = &x * &ArrayView1::from(&STIFFNESS);
        Ok((0.5 * x.dot(&gradient), gradient))
    }
}

/// Mass of each coordinate in amu.
fn amu() -> impl Iterator<Item = f64> {
    AMU.into_iter().flat_map(|mass| [mass; 3])
}

/// `n^T M^-1 n` in 1/amu.
fn plane_metric(normal: ArrayView1<'_, f64>) -> f64 {
    normal.iter().zip(amu()).map(|(n, m)| n * n / m).sum()
}

/// `lambda = (n^T M^-1 grad V) / (n^T M^-1 n)` on the springs.
fn multiplier(x: ArrayView1<'_, f64>, normal: ArrayView1<'_, f64>) -> f64 {
    let along: f64 = (0..6)
        .zip(amu())
        .map(|(i, m)| normal[i] * STIFFNESS[i] * x[i] / m)
        .sum();
    along / plane_metric(normal)
}

fn native(reach: f64) -> NativeEngine<Springs> {
    let masses = amu().map(|mass| mass / AMU_A2_PS2_PER_EV).collect();
    let config = NativeConfig::default().with_masses(masses);
    NativeEngine::new(Springs { reach }, config).expect("native engine")
}

/// What the context pointer of the table points to.
struct Backend {
    engine: NativeEngine<Springs>,
    /// Seed of the noise stream that the next run may continue.
    live: Option<u64>,
    /// Seed of every stream so far, shared with the test.
    streams: Arc<Mutex<Vec<u64>>>,
}

/// Run `call` on the backend and return its status and its message as C does.
unsafe fn status(
    ctx: *mut c_void,
    err: *mut c_char,
    err_len: usize,
    call: impl FnOnce(&mut Backend) -> Result<(), FluxError>,
) -> i32 {
    let Err(error) = call(unsafe { &mut *ctx.cast::<Backend>() }) else {
        return 0;
    };
    let text = error.to_string();
    let len = text.len().min(err_len - 1);
    unsafe {
        err.copy_from_nonoverlapping(text.as_ptr().cast(), len);
        err.add(len).write(0);
    }
    1
}

unsafe fn read<'a>(values: *const f64, n: usize) -> ArrayView1<'a, f64> {
    unsafe { ArrayView1::from_shape_ptr(n, values) }
}

unsafe fn write(target: *mut f64, values: ArrayView1<'_, f64>) {
    for (i, value) in values.iter().enumerate() {
        unsafe { target.add(i).write(*value) };
    }
}

unsafe extern "C" fn set_positions(
    ctx: *mut c_void,
    positions: *const f64,
    n3: usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        status(ctx, err, err_len, |backend| {
            backend.live = None;
            backend.engine.set_positions(read(positions, n3))
        })
    }
}

unsafe extern "C" fn set_velocities(
    ctx: *mut c_void,
    velocities: *const f64,
    n3: usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        status(ctx, err, err_len, |backend| {
            backend.live = None;
            backend.engine.set_velocities(read(velocities, n3))
        })
    }
}

unsafe extern "C" fn step_langevin(
    ctx: *mut c_void,
    _: f64,
    _: f64,
    _: f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: *const f64,
    _: usize,
    _: usize,
    _: usize,
    _: u64,
    _: *mut u64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        status(ctx, err, err_len, |_| {
            Err(FluxError::BackendUnavailable("step_langevin"))
        })
    }
}

unsafe extern "C" fn step_nve(
    ctx: *mut c_void,
    _: f64,
    _: usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        status(ctx, err, err_len, |_| {
            Err(FluxError::BackendUnavailable("step_nve"))
        })
    }
}

unsafe extern "C" fn get_state(
    ctx: *mut c_void,
    positions: *mut f64,
    velocities: *mut f64,
    forces: *mut f64,
    _: usize,
    potential_energy: *mut f64,
    kinetic_energy: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        status(ctx, err, err_len, |backend| {
            let (energy, force) = backend.engine.energy_and_forces()?;
            write(positions, backend.engine.positions());
            write(velocities, backend.engine.velocities());
            write(forces, force.view());
            potential_energy.write(energy);
            kinetic_energy.write(backend.engine.kinetic_energy());
            Ok(())
        })
    }
}

unsafe extern "C" fn get_masses(
    _: *mut c_void,
    masses: *mut f64,
    _: usize,
    _: *mut c_char,
    _: usize,
) -> i32 {
    unsafe { write(masses, ArrayView1::from(&AMU)) };
    0
}

unsafe extern "C" fn destroy(ctx: *mut c_void) {
    drop(unsafe { Box::from_raw(ctx.cast::<Backend>()) });
}

/// The multiplier of a step is the mean over its two force kicks, and the seed
/// of the live stream continues it.
unsafe extern "C" fn run_langevin(
    ctx: *mut c_void,
    request: *const MdLangevinRequest,
    result: *mut MdLangevinResult,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        let (request, result) = (&*request, &mut *result);
        status(ctx, err, err_len, |backend| {
            let engine = &mut backend.engine;
            engine.set_thermostat(
                ThermostatConfig::default()
                    .with_gamma(request.friction)
                    .with_temperature(request.k_t),
            )?;
            let plane = if request.plane_normal.is_null() {
                None
            } else {
                let normal = read(request.plane_normal, request.n3);
                let offset = normal.dot(&read(request.plane_point, request.n3));
                Some(HyperplaneConstraint::new(normal.to_owned(), offset)?)
            };
            engine.set_constraint(plane.clone())?;
            if backend.live != Some(request.seed) {
                engine.reseed(request.seed)?;
                backend.live = Some(request.seed);
                backend.streams.lock().expect("streams").push(request.seed);
            }
            for step in 0..request.steps {
                let before = engine.positions().to_owned();
                engine.step(request.time_step)?;
                let Some(plane) = &plane else { continue };
                let normal = plane.normal.view();
                let mean = 0.5
                    * (multiplier(before.view(), normal) + multiplier(engine.positions(), normal));
                result.constraint_force.add(step).write(mean);
                let metric = plane_metric(normal);
                result.constraint_metric.add(step).write(metric);
            }
            Ok(())
        })
    }
}

const OPS: MdSessionOps = MdSessionOps {
    struct_size: size_of::<MdSessionOps>(),
    set_positions,
    set_velocities,
    step_langevin,
    step_nve,
    get_state,
    get_masses,
    destroy,
    set_periodic_box: None,
    get_periodic_box: None,
    initialize: None,
    run_langevin: Some(run_langevin),
    get_neighbors: None,
    set_neighbors: None,
    get_source_indices: None,
};

/// `k_B T = 0.025 eV` with friction `gamma` in 1/ps.
fn thermostat(gamma: f64) -> ThermostatConfig {
    ThermostatConfig::default()
        .with_gamma(gamma)
        .with_temperature(0.025)
}

/// The engine over the table, and the seeds of the streams it starts.
fn open(
    ops: MdSessionOps,
    reach: f64,
    gamma: f64,
) -> (MdSessionEngine<CAbiMdSession>, Arc<Mutex<Vec<u64>>>) {
    let streams = Arc::default();
    let backend = Box::new(Backend {
        engine: native(reach),
        live: None,
        streams: Arc::clone(&streams),
    });
    let ctx = NonNull::from(Box::leak(backend)).cast();
    // SAFETY: the callbacks take `ctx` for the backend it is, and `destroy`
    // frees it.
    let session = unsafe { CAbiMdSession::from_ops(ctx, ops, 2) }.expect("session");
    let engine = MdSessionEngine::new(session, thermostat(gamma)).expect("engine");
    (engine, streams)
}

/// Largest difference between two entries of the same index.
fn distance(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn plane(offset: f64) -> HyperplaneConstraint {
    let direction = array![-2.0, 0.5, 0.0, 1.0, 0.0, -1.0];
    HyperplaneConstraint::from_direction(direction.view(), offset).expect("plane")
}

#[test]
fn a_spring_swings_at_the_frequency_of_its_mass_in_amu() {
    let (mut engine, _) = open(OPS, 1.0, 0.0);
    let start = array![0.1, -0.2, 0.3, 0.1, 0.2, -0.3];
    engine.set_positions(start.view()).expect("positions");
    // Without friction a step is velocity Verlet, whose positions obey
    // x_{n+1} - 2 x_n + x_{n-1} = -(k / m) dt^2 x_n. From rest that is
    // x_n = x_0 cos(n theta) with cos(theta) = 1 - (k / m) dt^2 / 2.
    let steps = 100;
    assert!(engine.run(DT, steps).expect("run").is_empty());
    for (i, mass) in amu().enumerate() {
        let theta = (1.0 - 0.5 * STIFFNESS[i] / mass * PER_PS2 * DT * DT).acos();
        let expected = start[i] * (steps as f64 * theta).cos();
        assert_abs_diff_eq!(engine.positions()[i], expected, epsilon = 1e-12);
    }
}

#[test]
fn a_run_over_the_table_is_the_run_of_the_engine_behind_it() {
    let (mut engine, streams) = open(OPS, 1.0, 5.0);
    let mut twin = native(1.0);
    twin.set_thermostat(thermostat(5.0)).expect("thermostat");
    assert_eq!(engine.masses(), twin.masses());

    let start = array![0.1, -0.2, 0.3, 0.1, 0.2, -0.3];
    let plane = plane(0.25);
    for engine in [&mut engine as &mut dyn DynamicsEngine, &mut twin] {
        engine.set_positions(start.view()).expect("positions");
        engine.set_constraint(Some(plane.clone())).expect("plane");
        engine.shoot_velocities(11).expect("velocities");
    }
    // One stream for the first two runs, a second one after the reversal. The
    // table brings the plane as a point, so both engines project onto it with
    // different rounding; springs do not let such a difference grow.
    let runs = [(30, false), (1, false), (30, true)];
    for (steps, reverse) in runs {
        if reverse {
            for engine in [&mut engine as &mut dyn DynamicsEngine, &mut twin] {
                let reversed = engine.velocities().mapv(|v| -v);
                engine.set_velocities(reversed.view()).expect("reverse");
            }
        }
        let known = streams.lock().expect("streams").len();
        let lambda = engine.run(DT, steps).expect("run");
        if let Some(&seed) = streams.lock().expect("streams").get(known) {
            twin.reseed(seed).expect("reseed");
        }
        assert_eq!(lambda.len(), steps);
        for lambda in lambda {
            let before = multiplier(twin.positions(), plane.normal.view());
            let after = twin.step(DT).expect("step").constraint_force;
            let mean = 0.5 * (before + after.expect("multiplier"));
            assert_abs_diff_eq!(lambda, mean, epsilon = 1e-12);
        }
        let metric = plane_metric(plane.normal.view());
        assert!(engine.metrics().iter().all(|z| *z == metric));
        assert!(distance(engine.positions(), twin.positions()) < 1e-13);
        assert!(distance(engine.velocities(), twin.velocities()) < 1e-11);
        let (energy, forces) = engine.energy_and_forces().expect("forces");
        let expected = twin.energy_and_forces().expect("forces");
        assert_abs_diff_eq!(energy, expected.0, epsilon = 1e-13);
        assert!(distance(forces.view(), expected.1.view()) < 1e-12);
    }
    assert_eq!(streams.lock().expect("streams").len(), 2);

    drop(engine);
    assert_eq!(
        Arc::strong_count(&streams),
        1,
        "the table frees its context"
    );
}

#[test]
fn a_plane_of_springs_has_its_closed_form_mean_force() {
    let (mut engine, _) = open(OPS, 10.0, 10.0);
    let plane = plane(0.4);
    let config = HyperplaneConfig::default()
        .with_burn_in_steps(2_000)
        .with_sample_steps(40_000)
        .with_time_step(DT)
        .with_seed(3);
    let sample = sample_hyperplane(&mut engine, &plane, &config).expect("sample");

    // The lowest energy on the plane n . x = c is c^2 / (2 sum_i n_i^2 / k_i),
    // and the spread within the plane does not depend on c.
    let normal = plane.normal.view();
    let compliance: f64 = normal.iter().zip(STIFFNESS).map(|(n, k)| n * n / k).sum();
    let expected = plane.offset / compliance;
    assert!(
        (sample.mean_force - expected).abs() < 4.0 * sample.standard_error,
        "{} +- {} against {expected}",
        sample.mean_force,
        sample.standard_error
    );
    assert!(sample.standard_error < 0.01 * expected);
    assert_relative_eq!(
        sample.metric_weight_mean.expect("metric"),
        plane_metric(normal).powf(-0.5),
        max_relative = 1e-12
    );
}

#[test]
fn a_failing_callback_returns_the_message_of_the_md_code() {
    let (mut engine, _) = open(OPS, 1.0, 0.0);
    engine
        .set_velocities(Array1::from_elem(6, 100.0).view())
        .expect("velocities");
    let error = engine.run(DT, 100).expect_err("the atoms fly out of reach");
    assert!(
        matches!(&error, FluxError::Surface(text) if text.contains("a spring broke")),
        "{error}"
    );
}

#[test]
fn an_older_table_without_the_run_is_refused_by_name() {
    // The table of a header that ends before the optional callbacks: the slot
    // behind it holds a pointer that must not be called.
    let older = MdSessionOps {
        struct_size: std::mem::offset_of!(MdSessionOps, set_periodic_box),
        ..OPS
    };
    let (mut engine, streams) = open(older, 1.0, 0.0);
    let error = engine.step(DT).expect_err("no run_langevin");
    assert!(
        matches!(&error, FluxError::Surface(text) if text.contains("run_langevin")),
        "{error}"
    );
    assert!(streams.lock().expect("streams").is_empty());
}
