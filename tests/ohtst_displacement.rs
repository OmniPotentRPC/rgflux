//! The displacement transmission coefficient against the diffusion of a
//! particle in a periodic potential.
//!
//! On `V = -A cos x + ½ c y²` with unit masses the sites are the minima
//! `x = 2πn`, the hop is `a = 2π` and the plane of a hop is `x = π`. The
//! transition state theory rate through that plane, per particle in the
//! site, is
//!
//! `k = √(kT/2π) e^{-A/kT} / (2π I₀(A/kT))`,
//!
//! with `I₀` the modified Bessel function, and the two hops out of a site
//! give `D = k a² κ_D`. The diffusion of `x` from long Langevin
//! trajectories is the reference.

use ndarray::{Array1, ArrayView1, array};
use rgflux::ohtst::{
    AnalyticSurfaceDynamics, Counting, DisplacementConfig, Hyperplane, SiteMap, TransmissionConfig,
    displacement_transmission, transmission_coefficient,
};
use rgsaddle::{PointSurface, SaddleError};

const A: f64 = std::f64::consts::TAU;
const STIFFNESS: f64 = 2.0;

struct Cosine {
    depth: f64,
}

impl PointSurface for Cosine {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((
            -self.depth * x[0].cos() + 0.5 * STIFFNESS * x[1] * x[1],
            array![self.depth * x[0].sin(), STIFFNESS * x[1]],
        ))
    }
}

/// The minimum of the well the configuration is in.
struct Wells;

impl SiteMap for Wells {
    fn site(&self, x: ArrayView1<f64>) -> Result<[f64; 3], SaddleError> {
        Ok([(x[0] / A).round() * A, 0.0, 0.0])
    }
}

/// Standard normal deviates from SplitMix64 and Box–Muller.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn draw(&mut self) -> f64 {
        let u = 1.0 - self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// `I₀(z)` from its power series.
fn bessel_i0(z: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..200 {
        term *= (0.5 * z / k as f64).powi(2);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

fn tst_rate(depth: f64, kt: f64) -> f64 {
    (kt / std::f64::consts::TAU).sqrt() * (-depth / kt).exp() / (A * bessel_i0(depth / kt))
}

fn plane() -> Hyperplane {
    Hyperplane::new(array![0.5 * A, 0.0], array![1.0, 0.0]).unwrap()
}

fn starts(kt: f64, count: usize) -> Vec<Array1<f64>> {
    let mut normal = Normal(23);
    let sigma = (kt / STIFFNESS).sqrt();
    (0..count)
        .map(|_| array![0.5 * A, sigma * normal.draw()])
        .collect()
}

fn dynamics(kt: f64, friction: f64, steps: usize, shots: usize) -> TransmissionConfig {
    TransmissionConfig::default()
        .with_thermal(kt)
        .with_friction(friction)
        .with_time_step(0.05)
        .with_steps(steps)
        .with_check_every(50)
        .with_shots(shots)
        .with_blocks(32)
}

/// The diffusion constant of `x` and its standard error from `walkers`
/// BAOAB trajectories of `steps` steps, by the squared displacement over
/// windows of `window` steps.
fn direct_diffusion(
    depth: f64,
    kt: f64,
    friction: f64,
    walkers: usize,
    steps: usize,
    window: usize,
) -> (f64, f64) {
    let h = 0.05;
    let decay = (-friction * h).exp();
    let kick = (kt * (1.0 - decay * decay)).sqrt();
    let mut normal = Normal(101);
    let mut squares = Vec::new();
    for _ in 0..walkers {
        let mut x: f64 = 0.0;
        let mut v = kt.sqrt() * normal.draw();
        // Leave the bottom of the well before the first window.
        let mut mark = 0.0;
        for step in 0..steps + window {
            v -= 0.5 * h * depth * x.sin();
            x += 0.5 * h * v;
            v = v * decay + kick * normal.draw();
            x += 0.5 * h * v;
            v -= 0.5 * h * depth * x.sin();
            if step + 1 == window {
                mark = x;
            } else if step + 1 > window && (step + 1 - window).is_multiple_of(window) {
                squares.push((x - mark) * (x - mark));
                mark = x;
            }
        }
    }
    let time = window as f64 * h;
    let n = squares.len() as f64;
    let mean = squares.iter().sum::<f64>() / n;
    let variance = squares.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>() / (n - 1.0);
    (mean / (2.0 * time), (variance / n).sqrt() / (2.0 * time))
}

/// A barrier of `2 kT` at friction 0.3, where a particle often flies over
/// several wells or turns back before it has settled: the hops are not
/// separated in time, and `k a² κ_D` is still the diffusion constant.
#[test]
fn low_barrier_diffusion_matches_langevin_trajectories() {
    let (depth, kt, friction) = (1.0, 1.0, 0.3);
    let surface = Cosine { depth };
    let config =
        DisplacementConfig::new([A, 0.0, 0.0]).with_dynamics(dynamics(kt, friction, 800, 16384));
    let result =
        displacement_transmission(&surface, &plane(), &starts(kt, 512), &Wells, &config).unwrap();
    let k = tst_rate(depth, kt);
    let predicted = k * A * A * result.kappa;
    let predicted_error = k * A * A * result.error;
    let (direct, direct_error) = direct_diffusion(depth, kt, friction, 512, 40_000, 4_000);
    let tolerance = 4.0 * predicted_error.hypot(direct_error);
    println!(
        "kappa_D {:.5} +- {:.5} at checkpoint {:?}; k a^2 kappa_D {predicted:.5} +- {predicted_error:.5}, trajectories {direct:.5} +- {direct_error:.5}, k a^2 {:.5}",
        result.kappa,
        result.error,
        result.plateau,
        k * A * A
    );
    assert!(
        (predicted - direct).abs() < tolerance,
        "k a^2 kappa_D = {predicted} +- {predicted_error}, trajectories {direct} +- {direct_error}"
    );
    assert!(
        predicted_error < 0.08 * predicted,
        "{predicted_error} {predicted}"
    );
    assert!(result.plateau.is_some(), "{:?}", result.kappa_of_t);
    assert_eq!(result.time.len(), result.kappa_of_t.len());
    assert_eq!(result.shots, 16384);
}

/// A barrier of `8 kT` at friction 1: hops are rare, a trajectory that
/// crosses either settles in the next well or returns, and `κ_D` is the
/// Bennett–Chandler coefficient.
#[test]
fn high_barrier_agrees_with_bennett_chandler() {
    let (depth, kt, friction) = (4.0, 1.0, 1.0);
    let surface = Cosine { depth };
    let shooting = dynamics(kt, friction, 400, 4096);
    let points = starts(kt, 512);
    let config = DisplacementConfig::new([A, 0.0, 0.0]).with_dynamics(shooting.clone());
    let moved = displacement_transmission(&surface, &plane(), &points, &Wells, &config).unwrap();
    let mut analytic = AnalyticSurfaceDynamics::new(&surface);
    let flux = transmission_coefficient(
        &mut analytic,
        &plane(),
        &points,
        &shooting.with_counting(Counting::Final),
    )
    .unwrap();
    let tolerance = 4.0 * moved.error.hypot(flux.error);
    println!(
        "kappa_D {:.5} +- {:.5}, Bennett-Chandler {:.5} +- {:.5}",
        moved.kappa, moved.error, flux.kappa, flux.error
    );
    assert!(
        (moved.kappa - flux.kappa).abs() < tolerance,
        "kappa_D {} +- {}, kappa {} +- {}",
        moved.kappa,
        moved.error,
        flux.kappa,
        flux.error
    );
    assert!(moved.kappa > 0.3 && moved.kappa < 1.0, "{}", moved.kappa);
}

/// Shot `i` uses the seed plus `i`, so a run is repeated bit for bit.
#[test]
fn a_run_is_reproducible_and_bad_input_is_refused() {
    let surface = Cosine { depth: 1.0 };
    let config = DisplacementConfig::new([A, 0.0, 0.0]).with_dynamics(dynamics(1.0, 0.5, 200, 256));
    let points = starts(1.0, 64);
    let first = displacement_transmission(&surface, &plane(), &points, &Wells, &config).unwrap();
    let second = displacement_transmission(&surface, &plane(), &points, &Wells, &config).unwrap();
    assert_eq!(first.kappa.to_bits(), second.kappa.to_bits());
    assert_eq!(first.kappa_of_t, second.kappa_of_t);
    assert_eq!(first.evaluations, 256 * 2 * 201);

    let zero = config.clone().with_hop([0.0; 3]);
    assert!(displacement_transmission(&surface, &plane(), &points, &Wells, &zero).is_err());
    let flat = config.clone().with_plateau_z(0.0);
    assert!(displacement_transmission(&surface, &plane(), &points, &Wells, &flat).is_err());
    let tail = config.clone().with_plateau_tail(0);
    assert!(displacement_transmission(&surface, &plane(), &points, &Wells, &tail).is_err());
    assert!(displacement_transmission(&surface, &plane(), &[], &Wells, &config).is_err());
}
