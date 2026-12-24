//! The error of a parallel loop is the one of the first plane or shot that
//! fails, not of the one that fails first.

use std::fmt::Debug;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ndarray::{Array1, ArrayView1, array};
use rgflux::ohtst::{
    AnalyticSurfaceDynamics, DisplacementConfig, Hyperplane, SiteMap, TransmissionConfig,
    displacement_transmission, transmission_coefficient,
};
use rgflux::pafi::cartesian::{PafiConfig, pafi_profile};
use rgsaddle::{ArcPath, PointSurface, SaddleError};

/// A flat surface that fails at both ends of `x`. The low end answers after
/// the high one.
#[derive(Default)]
struct Ends {
    high_failed: AtomicBool,
}

impl PointSurface for Ends {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x[0] > 0.75 {
            self.high_failed.store(true, Ordering::Release);
            return Err(SaddleError::Surface("high end".into()));
        }
        if x[0] < -0.75 {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !self.high_failed.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            // The other thread hands over its error in this time.
            std::thread::sleep(Duration::from_millis(100));
            return Err(SaddleError::Surface("low end".into()));
        }
        Ok((0.0, Array1::zeros(x.len())))
    }
}

struct Position;

impl SiteMap for Position {
    fn site(&self, x: ArrayView1<f64>) -> Result<[f64; 3], SaddleError> {
        Ok([x[0], x[1], 0.0])
    }
}

/// The error of `run` on two threads, where the two ends run side by side.
fn error_of<T: Debug + Send>(
    run: impl FnOnce(&Ends) -> Result<T, SaddleError> + Send,
) -> SaddleError {
    let surface = Ends::default();
    let error = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("two threads")
        .install(|| run(&surface))
        .expect_err("both ends fail");
    assert!(
        surface.high_failed.load(Ordering::Acquire),
        "the high end did not run beside the low one"
    );
    error
}

fn assert_low_end(error: &SaddleError) {
    assert!(
        matches!(error, SaddleError::Surface(text) if text == "low end"),
        "{error}"
    );
}

/// A plane through both ends, with one start at each.
fn plane_and_starts() -> (Hyperplane, [Array1<f64>; 2]) {
    let plane = Hyperplane::new(array![0.0, 0.0], array![0.0, 1.0]).expect("a unit normal");
    (plane, [array![-1.0, 0.0], array![1.0, 0.0]])
}

fn one_shot_per_start() -> TransmissionConfig {
    TransmissionConfig::default()
        .with_steps(4)
        .with_check_every(1)
        .with_shots(2)
        .with_blocks(2)
}

#[test]
fn a_profile_names_its_first_failed_plane() {
    let frames = [array![-1.0, 0.0], array![0.0, 0.0], array![1.0, 0.0]];
    let path = ArcPath::from_positions(&frames).expect("a straight path");
    let (start, end) = path.bounds();
    assert_low_end(&error_of(|surface| {
        pafi_profile(surface, &path, &[start, end], &PafiConfig::default())
    }));
}

#[test]
fn a_transmission_coefficient_names_its_first_failed_shot() {
    let (plane, starts) = plane_and_starts();
    assert_low_end(&error_of(|surface| {
        let mut dynamics = AnalyticSurfaceDynamics::new(surface);
        transmission_coefficient(&mut dynamics, &plane, &starts, &one_shot_per_start())
    }));
}

#[test]
fn a_displacement_transmission_names_its_first_failed_shot() {
    let (plane, starts) = plane_and_starts();
    let config = DisplacementConfig::new([0.0, 1.0, 0.0]).with_dynamics(one_shot_per_start());
    assert_low_end(&error_of(|surface| {
        displacement_transmission(surface, &plane, &starts, &Position, &config)
    }));
}
