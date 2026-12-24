//! Generalized hybrid Monte Carlo on `V = y^2/2 + y^4/4`.
//!
//! A Metropolis step has no time-step bias. Forty trajectories at
//! `kT = 1` and `dt = 0.10` resolve a 1% shift of `<y^2>` from the
//! trapezoid integral on `[-12, 12]`.

use ndarray::{Array1, ArrayView1, array};
use rgflux::ohtst::{Hyperplane, LangevinConfig, PlaneIntegrator, sample_plane};
use rgsaddle::{PointSurface, SaddleError};

struct Quartic;

impl PointSurface for Quartic {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let y = q[1];
        let energy = 0.5 * q[0] * q[0] + 0.5 * y * y + 0.25 * y * y * y * y;
        Ok((energy, array![q[0], y + y * y * y]))
    }
}

fn quartic_y2(kt: f64) -> f64 {
    let n = 200_000_usize;
    let step = 24.0 / n as f64;
    let mut weight = 0.0;
    let mut moment = 0.0;
    for k in 0..=n {
        let y = -12.0 + step * k as f64;
        let energy = 0.5 * y * y + 0.25 * y * y * y * y;
        let w = (-energy / kt).exp();
        let end = if k == 0 || k == n { 0.5 } else { 1.0 };
        weight += end * w;
        moment += end * w * y * y;
    }
    moment / weight
}

#[test]
fn ghmc_quartic_has_no_percent_bias() {
    let kt = 1.0;
    let exact = quartic_y2(kt);
    let plane = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).expect("plane");
    let seeds = 40_u64;
    let mut means = Vec::with_capacity(seeds as usize);
    let mut acceptance = 0.0;
    for seed in 0..seeds {
        let config = LangevinConfig::default()
            .with_thermal(kt)
            .with_time_step(0.10)
            .with_friction(1.0)
            .with_integrator(PlaneIntegrator::Ghmc)
            .with_burn_in(500)
            .with_stride(1)
            .with_records(20_000)
            .with_retain(20_000)
            .with_blocks(20)
            .with_seed(seed);
        let sample = sample_plane(&Quartic, &plane, None, &config).expect("ghmc");
        let mut sum = 0.0;
        let mut n = 0.0;
        for q in &sample.retained {
            sum += q[1] * q[1];
            n += 1.0;
        }
        means.push(sum / n);
        acceptance += sample.acceptance;
    }
    let mean = means.iter().sum::<f64>() / seeds as f64;
    let variance = means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (seeds as f64 - 1.0);
    let se = (variance / seeds as f64).sqrt();
    let bias = (mean - exact) / exact;
    println!(
        "ghmc seeds {seeds} <y^2> {mean:.6} se {se:.6} exact {exact:.6} bias {bias:.6} accept {:.6}",
        acceptance / seeds as f64
    );
    assert!(
        se < 0.007 * exact,
        "the standard error {se} does not resolve a 1% shift of {exact}"
    );
    assert!(
        bias.abs() < 0.01,
        "<y^2> {mean} ± {se} against {exact}, relative bias {bias}"
    );
}
