//! Which runs `sample_plane` and `sample_plane_with_sampler` accept as
//! equilibrated, which averages of an engine's run may be used, and accepted
//! runs against a closed form.
//!
//! The closed form is that of `V = (1/2) x·K·x` with
//! `K = [[2, 0.7], [0.7, 3.5]]`, read in mass-weighted coordinates for the
//! masses `(1, 4)`. The plane is `ν·q = d` at angle `0.7` with foot
//! `d = 0.45` and `kT = 0.35`. With `s = ν·K⁻¹·ν` the derivative of the free
//! energy at a fixed foot is `(ds/dθ) (-d²/(2 s²) + kT/(2 s))`.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array, s};
use rgflux::ohtst::{
    AnalyticSurfaceSampler, HarmonicReference, Hyperplane, LangevinConfig, MassWeighted,
    PlaneOptimizerConfig, PlanePath, PlaneSample, ReversibleWorkConfig, optimize_plane,
    reversible_work, reversible_work_along, sample_plane, sample_plane_with_sampler,
};
use rgsaddle::stats::Rng;
use rgsaddle::{
    HyperplaneEnsemble, HyperplaneObservation, HyperplaneSampleBudget, HyperplaneSampler,
    PointSurface, SaddleError,
};

const THETA: f64 = 0.7;
const FOOT: f64 = 0.45;
const THERMAL: f64 = 0.35;
const MASSES: [f64; 2] = [1.0, 4.0];

/// `V = x² + 0.4 x y + y²/2 + 12.5 (z - c)²`, whose well along `z` moves from
/// `c = -1` to `c = 1` at one evaluation. On a plane of constant `x` the
/// force `2 x + 0.4 y` does not see it.
struct MovingWell {
    moves_at: usize,
    evaluations: AtomicUsize,
}

impl PointSurface for MovingWell {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let evaluation = self.evaluations.fetch_add(1, Ordering::Relaxed);
        let centre = if evaluation < self.moves_at {
            -1.0
        } else {
            1.0
        };
        let (x, y, z) = (q[0], q[1], q[2] - centre);
        let energy = x * x + 0.4 * x * y + 0.5 * y * y + 12.5 * z * z;
        Ok((energy, array![2.0 * x + 0.4 * y, 0.4 * x + y, 25.0 * z]))
    }
}

/// The first half of the run is in one well and the second in the other. The
/// mean force is at equilibrium throughout, so only the centroid can tell.
#[test]
fn a_run_that_changes_wells_beside_its_force_is_refused() {
    let plane = Hyperplane::new(array![0.3, 0.0, 0.0], array![1.0, 0.0, 0.0]).expect("plane");
    let (burn_in, stride, records) = (200, 5, 400);
    let config = LangevinConfig::default()
        .with_thermal(THERMAL)
        .with_time_step(0.1)
        .with_burn_in(burn_in)
        .with_stride(stride)
        .with_records(records)
        .with_blocks(8)
        .with_seed(2);
    let start = array![0.3, 0.0, -1.0];
    let run = |moves_at| {
        let surface = MovingWell {
            moves_at,
            evaluations: AtomicUsize::new(0),
        };
        sample_plane(&surface, &plane, Some(start.view()), &config)
    };
    run(usize::MAX).expect("a run in one well");
    let error = run(1 + burn_in + stride * records / 2)
        .expect_err("the halves of the run are in different wells");
    assert!(
        matches!(error, SaddleError::NotEquilibrated { .. }),
        "{error}"
    );
}

/// `V = x² + 0.4 x y + y²/2` in three dimensions, without a force along `z`.
struct Trough {
    /// Whether `z` is an excluded mode.
    named: bool,
}

impl PointSurface for Trough {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y) = (q[0], q[1]);
        let energy = x * x + 0.4 * x * y + 0.5 * y * y;
        Ok((energy, array![2.0 * x + 0.4 * y, 0.4 * x + y, 0.0]))
    }

    fn excluded_modes(&self, _: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        Ok(if self.named {
            array![[0.0, 0.0, 1.0]]
        } else {
            Array2::zeros((0, 3))
        })
    }
}

/// A direction without a force never comes to equilibrium. The position along
/// it wanders for the whole run, which leaves the comparison of the halves
/// too few blocks to notice. The virial misses the `kT` of that direction.
#[test]
fn a_plane_with_an_unnamed_free_direction_is_refused() {
    let plane = Hyperplane::new(array![0.3, 0.0, 0.0], array![1.0, 0.0, 0.0]).expect("plane");
    let config = LangevinConfig::default()
        .with_thermal(THERMAL)
        .with_time_step(0.2)
        .with_records(4000);
    let held = sample_plane(&Trough { named: true }, &plane, None, &config)
        .expect("a plane that holds the direction");
    assert_eq!(held.free_dimensions, 1);
    let error = sample_plane(&Trough { named: false }, &plane, None, &config)
        .expect_err("a plane that is free along a direction");
    let SaddleError::NotEquilibrated { drift, .. } = error else {
        panic!("{error}");
    };
    assert!((drift - THERMAL).abs() < 0.2 * THERMAL, "missing {drift}");
}

/// The mean force of a trough does not depend on `z`, so it is right however
/// far a run has wandered. The position along `z` is not, and the two halves
/// of some runs show it.
#[test]
fn a_plane_along_which_something_diffuses_keeps_its_mean_force() {
    const SEEDS: u64 = 40;
    // `2 x + 0.4 y` with the mean `y = -0.4 x`, at `x = 0.3`.
    const EXACT: f64 = -(2.0 - 0.4 * 0.4) * 0.3;
    let plane = Hyperplane::new(array![0.3, 0.0, 0.0], array![1.0, 0.0, 0.0]).expect("plane");
    let config = |seed| {
        LangevinConfig::default()
            .with_thermal(THERMAL)
            .with_time_step(0.2)
            .with_hold_excluded(false)
            .with_seed(seed)
    };
    let engine = |seed| {
        let surface = Trough { named: false };
        let mut sampler = AnalyticSurfaceSampler::new(&surface, config(seed));
        sample_plane_with_sampler(&mut sampler, &plane, &config(seed))
    };
    let named = |seed| sample_plane(&Trough { named: true }, &plane, None, &config(seed));
    let mean_force = |name: &str, run: &dyn Fn(u64) -> Result<PlaneSample, SaddleError>| {
        let samples: Vec<PlaneSample> = (0..SEEDS)
            .map(|seed| run(seed).unwrap_or_else(|error| panic!("{name}, seed {seed}: {error}")))
            .collect();
        let forces: Array1<f64> = samples.iter().map(|sample| sample.normal_force).collect();
        let (mean, error) = (
            forces.mean().expect("seeds"),
            forces.std(1.0) / (SEEDS as f64).sqrt(),
        );
        assert!(
            (mean - EXACT).abs() < 4.0 * error,
            "{name}: {mean} ± {error} against {EXACT}"
        );
        samples
            .iter()
            .filter(|sample| sample.check_torque().is_err())
            .count()
    };
    let refused = mean_force("an engine that cannot name the direction", &engine);
    assert!(refused > 0, "no run wandered");
    // `sample_plane` knows the direction and leaves it out of the test.
    assert_eq!(mean_force("a named direction that is free", &named), 0);
}

/// An MD code whose constraint force is white noise about zero. Its
/// configuration stays near `y = -1`, with `y` measured along the plane from
/// the foot of the origin, or hops to `y = 1` after half of the records.
struct HoppingEngine {
    hops: bool,
}

impl HyperplaneSampler for HoppingEngine {
    fn sample_hyperplane(
        &mut self,
        plane: &Hyperplane,
        budget: &HyperplaneSampleBudget,
    ) -> Result<HyperplaneEnsemble, SaddleError> {
        let normal = plane.normal();
        let foot = &normal * normal.dot(&plane.point());
        let along = array![-normal[1], normal[0]];
        let mut rng = Rng::new(budget.seed);
        let observations = (0..budget.samples)
            .map(|record| {
                let well = if self.hops && record >= budget.samples / 2 {
                    1.0
                } else {
                    -1.0
                };
                let shift = 0.1 * rng.normal();
                HyperplaneObservation::default()
                    .with_constraint_force(rng.normal())
                    .with_position(&foot + &(&along * (well + shift)))
                    .with_projected_force(&along * -shift)
            })
            .collect();
        Ok(HyperplaneEnsemble::new(observations, budget.samples, 1.0))
    }
}

fn engine_config() -> LangevinConfig {
    LangevinConfig::default()
        .with_burn_in(0)
        .with_stride(1)
        .with_records(400)
        .with_blocks(8)
}

fn assert_not_equilibrated<T>(result: Result<T, SaddleError>) {
    match result {
        Ok(_) => panic!("the halves of the run are in different wells"),
        Err(error) => assert!(
            matches!(error, SaddleError::NotEquilibrated { .. }),
            "{error}"
        ),
    }
}

/// The hop does not reach the mean force, which `sample_plane_with_sampler`
/// returns. Whatever comes from the position is refused.
#[test]
fn an_engine_that_changes_wells_keeps_its_force_and_loses_its_torque() {
    let plane = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).expect("plane");
    let run = |hops| {
        sample_plane_with_sampler(&mut HoppingEngine { hops }, &plane, &engine_config())
            .expect("a mean force at equilibrium")
    };
    let (shift, turn) = (array![1.0, 0.0, 0.0, 0.0], array![0.0, 0.0, 0.0, 1.0]);

    let still = run(false);
    assert!((still.centroid[1] + 1.0).abs() < 0.1);
    still.check_torque().expect("a run in one well");
    still.directional(turn.view()).expect("a run in one well");

    let moved = run(true);
    assert_not_equilibrated(moved.check_torque());
    assert_not_equilibrated(moved.directional(turn.view()));
    assert_not_equilibrated(moved.directional((&shift + &turn).view()));
    let (slope, error) = moved.directional(shift.view()).expect("the force alone");
    assert_eq!(slope, -moved.normal_force);
    assert_eq!(error, moved.normal_force_error);
}

/// The work between parallel planes comes from the mean force alone. Where
/// the path turns, the torque joins it.
#[test]
fn work_needs_the_torque_where_the_path_turns() {
    let config = ReversibleWorkConfig::default()
        .with_sampler(engine_config())
        .with_warm_burn_in(0)
        .with_nodes(3)
        .with_bar_samples(0);
    let legs = |hops, angle: f64| {
        let planes = [
            Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).expect("plane"),
            Hyperplane::new(array![0.2, 0.0], array![angle.cos(), angle.sin()]).expect("plane"),
        ];
        reversible_work(&mut HoppingEngine { hops }, &planes, &config)
    };
    legs(true, 0.0).expect("parallel planes");
    legs(false, 0.3).expect("a run in one well");
    assert_not_equilibrated(legs(true, 0.3));

    // The normals along a straight curve differ by the rounding of the spline.
    let points = [0.0, 0.1, 0.25, 0.4].map(|length| array![0.6, 0.8] * length);
    let path = PlanePath::curve(&points, None, None).expect("path");
    reversible_work_along(&mut HoppingEngine { hops: true }, &path, &config)
        .expect("planes along a straight curve");
}

/// A plane that only moves climbs on the mean force. One that turns needs the
/// torque.
#[test]
fn the_optimizer_needs_the_torque_of_a_plane_that_turns() {
    let plane = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).expect("plane");
    let climb = |hops, rotate| {
        let config = PlaneOptimizerConfig::default()
            .with_sampler(engine_config())
            .with_norm_test(0.0)
            .with_max_iterations(5)
            .with_rotate(rotate);
        optimize_plane(&mut HoppingEngine { hops }, &plane, &config)
    };
    climb(true, false).expect("a plane that only moves");
    climb(false, true).expect("a run in one well");
    assert_not_equilibrated(climb(true, true));
}

struct CartesianQuadratic;

impl PointSurface for CartesianQuadratic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let gradient = array![2.0 * x[0] + 0.7 * x[1], 0.7 * x[0] + 3.5 * x[1]];
        Ok((0.5 * x.dot(&gradient), gradient))
    }
}

fn normal() -> Array1<f64> {
    array![THETA.cos(), THETA.sin()]
}

fn turn() -> Array1<f64> {
    array![-THETA.sin(), THETA.cos()]
}

fn plane() -> Hyperplane {
    Hyperplane::new(&normal() * FOOT, normal()).expect("plane")
}

struct ClosedForm {
    /// `dA/dθ` with the foot fixed.
    torque: f64,
    centroid: Array1<f64>,
    normal_force: f64,
}

fn closed_form() -> ClosedForm {
    let nu = normal();
    // The inverse of `M^{-1/2} K M^{-1/2} = [[2, 0.35], [0.35, 0.875]]`.
    let determinant = 2.0 * 0.875 - 0.35 * 0.35;
    let inverse = array![[0.875, -0.35], [-0.35, 2.0]] / determinant;
    let spread = nu.dot(&inverse.dot(&nu));
    let turned = 2.0 * turn().dot(&inverse.dot(&nu));
    ClosedForm {
        torque: turned * (-FOOT * FOOT / (2.0 * spread * spread) + THERMAL / (2.0 * spread)),
        centroid: inverse.dot(&nu) * (FOOT / spread),
        normal_force: -FOOT / spread,
    }
}

/// The plane with the noise of its force and of its torque about the
/// centroid taken away.
fn controlled_sample(seed: u64) -> Result<PlaneSample, SaddleError> {
    let config = LangevinConfig::default()
        .with_thermal(THERMAL)
        .with_time_step(0.08)
        .with_burn_in(400)
        .with_stride(2)
        .with_records(4000)
        .with_seed(seed)
        .with_control(HarmonicReference::new(Array1::zeros(2)));
    let surface = MassWeighted::new(&CartesianQuadratic, &MASSES).expect("masses");
    sample_plane(&surface, &plane(), None, &config)
}

/// `dA/dθ` with the foot fixed, and its error.
fn torque_of(sample: &PlaneSample) -> (f64, f64) {
    let mut direction = Array1::zeros(4);
    direction.slice_mut(s![2..]).assign(&turn());
    sample.directional(direction.view()).expect("direction")
}

#[test]
fn an_equilibrated_controlled_plane_matches_the_closed_form() {
    let exact = closed_form();
    let sample = controlled_sample(19).expect("equilibrated plane");
    let (torque, error) = torque_of(&sample);
    assert!(
        (torque - exact.torque).abs() <= 4.0 * error,
        "torque {torque} ± {error} against {}",
        exact.torque
    );
    assert!(
        (sample.normal_force - exact.normal_force).abs() < 1.0e-8,
        "force {} against {}",
        sample.normal_force,
        exact.normal_force
    );
    let target = sample.free_dimensions as f64 * sample.thermal;
    assert!(
        (sample.virial - target).abs() <= 4.0 * sample.virial_error,
        "virial {} ± {} against {target}",
        sample.virial,
        sample.virial_error
    );
    for i in 0..2 {
        assert!(
            (sample.centroid[i] - exact.centroid[i]).abs() <= 4.0 * sample.centroid_error[i],
            "centroid {i}: {} ± {} against {}",
            sample.centroid[i],
            sample.centroid_error[i],
            exact.centroid[i]
        );
    }
}

/// Neither the controlled force `f` nor the controlled torque about the
/// centroid has any noise on a harmonic plane. What is left in
/// `τ = τ_c + f (c - p)` is the noise of the centroid `c`.
#[test]
fn the_error_of_a_controlled_torque_is_that_of_its_lever_arm() {
    let sample = controlled_sample(19).expect("equilibrated plane");
    let force = sample.normal_force.abs();
    for i in 0..2 {
        let lever = force * sample.centroid_error[i];
        assert!(lever > 0.0);
        assert!(
            (sample.grad_normal_error[i] - lever).abs() < 1.0e-6 * lever,
            "component {i}: {} against {lever}",
            sample.grad_normal_error[i]
        );
        // The solve behind the control stops at a residual of 1e-8.
        assert!(sample.centroid_torque_error[i] < 1.0e-6 * lever);
    }
}

/// The square of the miss over its error is that of a Student's *t* with the
/// `ν = B - 1` degrees of freedom of `B` blocks. It has the mean `ν/(ν - 2)`
/// and the second moment `3 ν²/((ν - 2)(ν - 4))`. The mean over the seeds
/// lies within four of its standard deviations, which finds an error that is
/// an eighth too small or a fifth too large.
#[test]
fn the_errors_of_a_plane_have_the_spread_of_students_t() {
    const SEEDS: u64 = 400;
    let exact = closed_form();
    let (mut runs, mut refused) = (0.0, 0);
    let (mut torques, mut centroids) = (0.0, 0.0);
    let (mut expected, mut variance) = (0.0, 0.0);
    for seed in 0..SEEDS {
        let sample = match controlled_sample(seed) {
            Ok(sample) => sample,
            Err(SaddleError::NotEquilibrated { .. }) => {
                refused += 1;
                continue;
            }
            Err(error) => panic!("seed {seed}: {error}"),
        };
        let (torque, torque_error) = torque_of(&sample);
        torques += ((torque - exact.torque) / torque_error).powi(2);
        centroids += ((sample.centroid[0] - exact.centroid[0]) / sample.centroid_error[0]).powi(2);
        let freedom = (sample.block_gradients.nrows() - 1) as f64;
        let mean = freedom / (freedom - 2.0);
        expected += mean;
        variance += 3.0 * freedom * freedom / ((freedom - 2.0) * (freedom - 4.0)) - mean * mean;
        runs += 1.0;
    }
    println!("{refused} of {SEEDS} runs refused");
    let (mean, allowance) = (expected / runs, 4.0 * variance.sqrt() / runs);
    for (name, squares) in [("torque", torques), ("centroid", centroids)] {
        let got = squares / runs;
        println!("{name}: mean square {got:.4} against {mean:.4} ± {allowance:.4}");
        assert!(
            (got - mean).abs() <= allowance,
            "{name}: mean square {got} against {mean} ± {allowance}"
        );
    }
    assert!(refused <= 3, "{refused} of {SEEDS} runs refused");
}
