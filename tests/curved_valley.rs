//! PAFI on `V = (1 - x^2)^2 + 4 (y - 0.35 x^2)^2` at `kT = 0.1`.
//!
//! The barrier of a spline through the valley floor depends on how many
//! images the spline uses. The sampler is compared with the trapezoid
//! free-energy slope of the same planes, not with a finer path.

use ndarray::{Array1, ArrayView1, array};
use rgflux::pafi::cartesian::{PafiConfig, integrate_profile, pafi_profile};
use rgsaddle::{ArcPath, PointSurface, SaddleError};

struct CurvedValley;

impl PointSurface for CurvedValley {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y) = (q[0], q[1]);
        let rise = y - 0.35 * x * x;
        let well = 1.0 - x * x;
        let energy = well * well + 4.0 * rise * rise;
        let gx = -4.0 * x * well - 5.6 * rise * x;
        let gy = 8.0 * rise;
        Ok((energy, array![gx, gy]))
    }
}

fn slope(path: &ArcPath, arc: f64, thermal: f64) -> f64 {
    let geometry = path.geometry(arc).expect("geometry");
    let (tx, ty) = (geometry.tangent[0], geometry.tangent[1]);
    let (cx, cy) = (geometry.curvature[0], geometry.curvature[1]);
    let norm = tx.hypot(ty);
    let (mx, my) = (-ty / norm, tx / norm);
    let along = (tx * cx + ty * cy) / (norm * norm);
    let (dmx, dmy) = (-cy / norm - mx * along, cx / norm - my * along);
    let (x0, y0) = (geometry.positions[0], geometry.positions[1]);
    let points = 30_001_usize;
    let step = 3.0 / (points - 1) as f64;
    let mut samples = Vec::with_capacity(points);
    for k in 0..points {
        let l = -1.5 + step * k as f64;
        let x = x0 + l * mx;
        let y = y0 + l * my;
        let (energy, gradient) =
            PointSurface::eval(&CurvedValley, array![x, y].view()).expect("eval");
        let projected = gradient[0] * (tx + l * dmx) + gradient[1] * (ty + l * dmy);
        samples.push((energy, projected));
    }
    let low = samples
        .iter()
        .map(|sample| sample.0)
        .fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = samples
        .iter()
        .map(|sample| (-(sample.0 - low) / thermal).exp())
        .collect();
    let trap = |values: &dyn Fn(usize) -> f64| {
        (0..points).map(values).sum::<f64>() - 0.5 * (values(0) + values(points - 1))
    };
    trap(&|k| weights[k] * samples[k].1) / trap(&|k| weights[k])
}

fn quadrature(images: usize, thermal: f64) -> (f64, Vec<f64>, ArcPath) {
    let frames: Vec<Array1<f64>> = (0..images)
        .map(|i| {
            let x = -1.0 + 2.0 * i as f64 / (images - 1) as f64;
            array![x, 0.35 * x * x]
        })
        .collect();
    let path = ArcPath::from_positions(&frames).expect("path");
    let knots = path.arcs();
    let mut arcs = Vec::new();
    for pair in knots.windows(2) {
        arcs.push(pair[0]);
        arcs.push(0.5 * (pair[0] + pair[1]));
    }
    arcs.push(knots[knots.len() - 1]);
    let slopes: Vec<f64> = arcs.iter().map(|arc| slope(&path, *arc, thermal)).collect();
    let zeros = vec![0.0; arcs.len()];
    let profile = integrate_profile(&arcs, &slopes, &zeros).expect("quadrature");
    (profile.barrier, arcs, path)
}

fn sampled(path: &ArcPath, arcs: &[f64], thermal: f64, seeds: u64) -> (f64, f64, u64) {
    let mut barriers = Vec::new();
    for seed in 0..seeds {
        let config = PafiConfig::default()
            .with_thermal(thermal)
            .with_time_step(0.004)
            .with_thermalize(400)
            .with_stride(8)
            .with_samples(1500)
            .with_blocks(10)
            .with_seed(seed)
            .with_fix_com(false)
            .with_max_jump(None)
            .with_retain(1);
        match pafi_profile(&CurvedValley, path, arcs, &config) {
            Ok((profile, _)) => barriers.push(profile.barrier),
            Err(
                SaddleError::NotEquilibrated { .. }
                | SaddleError::InsufficientEffectiveSamples { .. },
            ) => {}
            Err(error) => panic!("seed {seed}: {error}"),
        }
    }
    let n = barriers.len() as f64;
    let mean = barriers.iter().sum::<f64>() / n;
    let variance = barriers
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    (mean, (variance / n).sqrt(), barriers.len() as u64)
}

#[test]
fn the_curved_valley_barrier_follows_its_planes() {
    let thermal = 0.1;
    let (coarse, _, _) = quadrature(5, thermal);
    let (mid, _, _) = quadrature(65, thermal);
    println!("quadrature images 5 {coarse:.6} images 65 {mid:.6}");
    assert!(
        mid - coarse > 0.04,
        "path resolution moves the barrier from {coarse} to {mid}"
    );
    for images in [5_usize, 17] {
        let (truth, arcs, path) = quadrature(images, thermal);
        let (mean, se, accepted) = sampled(&path, &arcs, thermal, 20);
        let gap = mean - truth;
        println!(
            "images {images} accepted {accepted} barrier {mean:.6} ± {se:.6} quadrature {truth:.6} gap {gap:.6}"
        );
        assert!(accepted >= 15, "accepted {accepted}");
        assert!(
            gap.abs() < 4.0 * se,
            "images {images}: {mean} ± {se} against {truth}"
        );
    }
}
