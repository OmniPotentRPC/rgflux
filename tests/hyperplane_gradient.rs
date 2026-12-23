//! `plane_gradient` against closed forms on harmonic planes, quadrature on
//! anharmonic ones, and a constrained engine.

use std::f64::consts::{FRAC_PI_4, FRAC_PI_6, PI};

use ndarray::{Array1, Array2, ArrayView1, array, s};
use rayon::prelude::*;
use rgflux::FluxError;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{HyperplaneConstraint, ThermostatConfig};
use rgflux::hyperplane::{
    HyperplaneConfig, PlaneGradientConfig, plane_gradient, sample_hyperplane,
};
use rgflux::ohtst::{GradientRegression, PlaneSample};
use rgflux::stats::{StatsConfig, batch_means};
use rgsaddle::stats::Rng;
use rgsaddle::{PointSurface, SaddleError};

/// `V = Σᵢ ½ kᵢ xᵢ² + ¼ qᵢ xᵢ⁴`. On a plane with a general normal every
/// coordinate is coupled to every other.
struct Separable {
    k: Array1<f64>,
    q: Array1<f64>,
}

impl PointSurface for Separable {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let harmonic = 0.5 * x.dot(&(&self.k * &x));
        Ok((harmonic + self.quartic(x), self.gradient(x)))
    }
}

impl Separable {
    fn quartic(&self, x: ArrayView1<f64>) -> f64 {
        0.25 * self.q.dot(&x.mapv(|v| v.powi(4)))
    }

    fn gradient(&self, x: ArrayView1<f64>) -> Array1<f64> {
        &self.k * &x + &self.q * &x.mapv(|v| v.powi(3))
    }

    fn gradients(&self, rows: &Array2<f64>) -> Array2<f64> {
        let mut gradients = Array2::zeros(rows.dim());
        for (mut gradient, x) in gradients.rows_mut().into_iter().zip(rows.rows()) {
            gradient.assign(&self.gradient(x));
        }
        gradients
    }

    /// The harmonic part on the plane: a Gaussian vector moved along
    /// `K⁻¹n` until it meets the condition `n · x = c`.
    fn harmonic_draw(&self, rng: &mut Rng, plane: &HyperplaneConstraint, kt: f64) -> Array1<f64> {
        let step = &plane.normal / &self.k;
        let mut x = self.k.mapv(|k| (kt / k).sqrt() * rng.normal());
        let miss = plane.normal.dot(&x) - plane.offset;
        x.scaled_add(-miss / plane.normal.dot(&step), &step);
        x
    }

    /// Independent draws from the plane: harmonic ones kept with the
    /// probability `exp(-V₄ / kT)` of the quartic part.
    fn draws(
        &self,
        rng: &mut Rng,
        plane: &HyperplaneConstraint,
        kt: f64,
        records: usize,
    ) -> Array2<f64> {
        let mut rows = Array2::zeros((records, self.k.len()));
        for mut row in rows.rows_mut() {
            loop {
                let x = self.harmonic_draw(rng, plane, kt);
                if rng.uniform() < (-self.quartic(x.view()) / kt).exp() {
                    row.assign(&x);
                    break;
                }
            }
        }
        rows
    }

    /// Correlated draws. The proposal `μ + ρ (x - μ) + √(1 - ρ²) (ξ - μ)`,
    /// with `ξ` from the harmonic part and `μ` its mean, leaves the harmonic
    /// part alone, so the quartic one decides the acceptance.
    fn chain(
        &self,
        rng: &mut Rng,
        plane: &HyperplaneConstraint,
        kt: f64,
        records: usize,
        rho: f64,
    ) -> Array2<f64> {
        let step = &plane.normal / &self.k;
        let mean = &step * (plane.offset / plane.normal.dot(&step));
        let mut x = self.draws(rng, plane, kt, 1).row(0).to_owned();
        let mut rows = Array2::zeros((records, x.len()));
        for mut row in rows.rows_mut() {
            let fresh = self.harmonic_draw(rng, plane, kt) - &mean;
            let trial = &mean + &((&x - &mean) * rho) + &(fresh * (1.0 - rho * rho).sqrt());
            let rise = self.quartic(trial.view()) - self.quartic(x.view());
            if rng.uniform() < (-rise / kt).exp() {
                x = trial;
            }
            row.assign(&x);
        }
        rows
    }

    /// `A(n, c) = -kT ln ∫ δ(n · x - c) exp(-V / kT) dx`. As a Fourier
    /// integral the delta function splits the configuration integral into
    /// one-dimensional ones,
    ///
    /// `Z = (1/π) ∫₀^∞ cos(κ c) Πᵢ φᵢ(κ nᵢ) dκ`,
    /// `φᵢ(t) = ∫ cos(t x) exp(-Vᵢ(x) / kT) dx`.
    ///
    /// The integrands are even and fall off at least like Gaussians, so the
    /// trapezoid rule converges faster than any power of its step.
    fn free_energy(&self, n: &Array1<f64>, c: f64, kt: f64) -> f64 {
        let (dx, dk) = (0.05, 0.1);
        let ends = |i: usize| if i == 0 { 0.5 } else { 1.0 };
        let weights: Vec<Vec<f64>> = self
            .k
            .iter()
            .zip(&self.q)
            .map(|(k, q)| {
                (0..=200)
                    .map(|i| {
                        let x = i as f64 * dx;
                        ends(i) * (-(0.5 * k * x * x + 0.25 * q * x.powi(4)) / kt).exp()
                    })
                    .collect()
            })
            .collect();
        let phi = |weights: &[f64], t: f64| {
            2.0 * dx
                * weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * (t * i as f64 * dx).cos())
                    .sum::<f64>()
        };
        let mut integral = 0.0;
        for i in 0.. {
            let kappa = i as f64 * dk;
            let product: f64 = weights
                .iter()
                .zip(n)
                .map(|(weights, n)| phi(weights, kappa * n))
                .product();
            let term = ends(i) * product;
            integral += term * (kappa * c).cos();
            if term.abs() < 1.0e-18 * integral.abs() {
                break;
            }
        }
        -kt * (integral * dk / PI).ln()
    }

    /// Derivatives of the free energy with the offset, and with the angle as
    /// the plane turns toward the unit vector `t` about its point `p`.
    fn derivatives(
        &self,
        plane: &HyperplaneConstraint,
        p: &Array1<f64>,
        t: &Array1<f64>,
        kt: f64,
    ) -> [f64; 2] {
        let n = &plane.normal;
        [
            difference(|h| self.free_energy(n, plane.offset + h, kt)),
            difference(|h| {
                let turned = n * h.cos() + t * h.sin();
                self.free_energy(&turned, turned.dot(p), kt)
            }),
        ]
    }

    /// The same with every direction of the tilt at once, for a harmonic
    /// surface: `A = c² / 2S + ½ kT ln S` with `S = n · K⁻¹n` and `c = n · p`.
    fn harmonic_derivatives(
        &self,
        plane: &HyperplaneConstraint,
        p: &Array1<f64>,
        kt: f64,
    ) -> (f64, Array1<f64>) {
        assert!(self.q.iter().all(|q| *q == 0.0));
        let step = &plane.normal / &self.k;
        let spread = plane.normal.dot(&step);
        let force = plane.offset / spread;
        let mut tilt = p * force + &step * (kt / spread - force * force);
        let along = plane.normal.dot(&tilt);
        tilt.scaled_add(-along, &plane.normal);
        (force, tilt)
    }
}

/// Fourth-order central difference at zero.
fn difference(f: impl Fn(f64) -> f64) -> f64 {
    let h = 2.0e-3;
    (f(-2.0 * h) - 8.0 * f(-h) + 8.0 * f(h) - f(2.0 * h)) / (12.0 * h)
}

fn normals(rng: &mut Rng, d: usize) -> Array1<f64> {
    (0..d).map(|_| rng.normal()).collect()
}

/// `v` without its part along `n`.
fn in_plane(v: &Array1<f64>, n: &Array1<f64>) -> Array1<f64> {
    v - &(n * n.dot(v))
}

/// A surface in `d` coordinates with stiffnesses a decade apart and quartic
/// coefficients around `quartic`, a random plane 0.6 from the origin, and a
/// random unit vector in it.
fn case(d: usize, quartic: f64) -> (Separable, HyperplaneConstraint, Array1<f64>) {
    let mut rng = Rng::new(5);
    let plane = HyperplaneConstraint::from_direction(normals(&mut rng, d).view(), 0.6).unwrap();
    let model = Separable {
        k: (0..d)
            .map(|i| 0.5 * 10.0_f64.powf(i as f64 / (d - 1) as f64))
            .collect(),
        q: (0..d).map(|_| quartic * (0.5 + rng.uniform())).collect(),
    };
    let t = in_plane(&normals(&mut rng, d), &plane.normal);
    let t = &t / t.dot(&t).sqrt();
    (model, plane, t)
}

/// Derivative of `sample` along the tilt toward `t`, and its error.
fn tilt(sample: &PlaneSample, t: &Array1<f64>) -> (f64, f64) {
    let mut direction = Array1::zeros(2 * t.len());
    direction.slice_mut(s![t.len()..]).assign(t);
    sample.directional(direction.view()).unwrap()
}

/// The plain settings and those with the control variates.
fn plain_and_controlled(config: &PlaneGradientConfig) -> [PlaneGradientConfig; 2] {
    [
        config.clone().with_regression(None),
        config
            .clone()
            .with_regression(GradientRegression::default()),
    ]
}

/// Errors of replicate estimates against the exact value.
struct Errors {
    count: f64,
    mean: f64,
    mean_square: f64,
    /// Mean of `(error / reported error)²`.
    score: f64,
    largest: f64,
}

impl Errors {
    fn new(exact: f64, estimates: impl Iterator<Item = (f64, f64)>) -> Self {
        let mut out = Self {
            count: 0.0,
            mean: 0.0,
            mean_square: 0.0,
            score: 0.0,
            largest: 0.0,
        };
        for (value, reported) in estimates {
            let error = value - exact;
            out.count += 1.0;
            out.mean += error;
            out.mean_square += error * error;
            out.score += (error / reported).powi(2);
            out.largest = out.largest.max(error.abs());
        }
        out.mean /= out.count;
        out.mean_square /= out.count;
        out.score /= out.count;
        out
    }

    /// Mean error over its own standard error.
    fn bias(&self) -> f64 {
        self.mean / ((self.mean_square - self.mean * self.mean) / (self.count - 1.0)).sqrt()
    }
}

/// The scores of `replicates` estimates from `blocks` independent blocks are
/// squared Student variables with `ν = blocks - 1` degrees of freedom: their
/// mean, and the standard error of an average over them.
fn student_score(blocks: usize, replicates: f64) -> (f64, f64) {
    let nu = blocks as f64 - 1.0;
    let mean = nu / (nu - 2.0);
    let variance = 2.0 * mean * mean * (nu - 1.0) / (nu - 4.0);
    (mean, (variance / replicates).sqrt())
}

/// Force and tilt, each with its error.
type Derivatives = [(f64, f64); 2];

/// Force and tilt errors of `replicates` runs, each plain and controlled,
/// and the number of runs that were refused.
fn replicate(
    replicates: u64,
    (model, plane, t): &(Separable, HyperplaneConstraint, Array1<f64>),
    kt: f64,
    config: &PlaneGradientConfig,
    records: impl Fn(&mut Rng) -> Array2<f64> + Sync,
) -> ([[Errors; 2]; 2], usize) {
    let foot = &plane.normal * plane.offset;
    let exact = model.derivatives(plane, &foot, t, kt);
    let configs = plain_and_controlled(config);
    let runs: Vec<Option<[Derivatives; 2]>> = (0..replicates)
        .into_par_iter()
        .map(|seed| {
            let x = records(&mut Rng::new(1000 + seed));
            let g = model.gradients(&x);
            let samples = configs
                .each_ref()
                .map(|config| plane_gradient(plane, x.view(), g.view(), kt, config));
            match samples {
                [Ok(plain), Ok(controlled)] => Some([plain, controlled].map(|sample| {
                    [
                        (-sample.normal_force, sample.normal_force_error),
                        tilt(&sample, t),
                    ]
                })),
                [Err(_), Err(_)] => None,
                _ => panic!("the control variates do not decide whether a run is refused"),
            }
        })
        .collect();
    let errors = |derivative: usize, controlled: usize| {
        Errors::new(
            exact[derivative],
            runs.iter().flatten().map(|run| run[controlled][derivative]),
        )
    };
    let refused = runs.iter().filter(|run| run.is_none()).count();
    (
        [0, 1].map(|derivative| [0, 1].map(|controlled| errors(derivative, controlled))),
        refused,
    )
}

fn report(name: &str, [plain, controlled]: &[Errors; 2]) {
    println!(
        "  {name}: rms {:.3e} -> {:.3e} (variance / {:.2}), bias {:+.2} {:+.2}, score {:.3} {:.3}, \
         largest {:.3e} {:.3e}",
        plain.mean_square.sqrt(),
        controlled.mean_square.sqrt(),
        plain.mean_square / controlled.mean_square,
        plain.bias(),
        controlled.bias(),
        plain.score,
        controlled.score,
        plain.largest,
        controlled.largest,
    );
}

/// The reference values come from adaptive quadrature in 50-digit
/// arithmetic; at zero angle they are `½ c² + ¼ c⁴ - ln ∫ exp(-½ y² - ¼ y⁴) dy`.
#[test]
fn the_quadrature_reproduces_reference_values() {
    let quartic = Separable {
        k: array![1.0, 1.0],
        q: array![1.0, 1.0],
    };
    for (angle, offset, value) in [
        (0.0, 0.5, -0.519_610_389_855_817_2),
        (0.0, 1.0, 0.089_764_610_144_182_76),
        (FRAC_PI_6, 0.5, -0.516_292_427_680_048_2),
        (FRAC_PI_4, 0.5, -0.509_625_480_400_164),
    ] {
        let normal = array![f64::cos(angle), f64::sin(angle)];
        let found = quartic.free_energy(&normal, offset, 1.0);
        assert!((found - value).abs() < 1.0e-13, "{found} against {value}");
    }
    for (angle, slope) in [(FRAC_PI_6, 0.033_488_834_994_672_5), (FRAC_PI_4, 0.0)] {
        let normal = array![f64::cos(angle), f64::sin(angle)];
        let toward = array![-f64::sin(angle), f64::cos(angle)];
        let plane = HyperplaneConstraint::new(normal.clone(), 0.5).unwrap();
        let [_, found] = quartic.derivatives(&plane, &(normal * 0.5), &toward, 1.0);
        assert!((found - slope).abs() < 1.0e-9, "{found} against {slope}");
    }

    let kt = 0.7;
    let (model, plane, t) = case(6, 0.0);
    let pivot = &plane.normal * plane.offset + &in_plane(&Array1::ones(6), &plane.normal);
    let [force, slope] = model.derivatives(&plane, &pivot, &t, kt);
    let (exact_force, exact_tilt) = model.harmonic_derivatives(&plane, &pivot, kt);
    assert!((force - exact_force).abs() < 1.0e-9);
    assert!((slope - exact_tilt.dot(&t)).abs() < 1.0e-9);
}

/// On a harmonic plane the linear model holds exactly, whatever the pivot.
/// Without a ridge the controlled derivatives are exact to the solver
/// tolerance; the smallest default ridge, a millionth of the mean variance
/// of the gradient, leaves noise in that proportion.
#[test]
fn a_harmonic_plane_leaves_no_error() {
    let kt = 0.7;
    let (model, _, _) = case(6, 0.0);
    let mut rng = Rng::new(17);
    for _ in 0..4 {
        let offset = 1.5 * rng.normal();
        let plane =
            HyperplaneConstraint::from_direction(normals(&mut rng, 6).view(), offset).unwrap();
        let wander = in_plane(&(normals(&mut rng, 6) * 2.0), &plane.normal);
        let pivot = &plane.normal * offset + &wander;
        let (force, torque) = model.harmonic_derivatives(&plane, &pivot, kt);
        let x = model.draws(&mut rng, &plane, kt, 60);
        let g = model.gradients(&x);
        let config = PlaneGradientConfig::default().with_pivot(pivot);
        let estimate = |regression: GradientRegression| {
            let config = config.clone().with_regression(regression);
            plane_gradient(&plane, x.view(), g.view(), kt, &config).unwrap()
        };
        let exact = estimate(
            GradientRegression::default()
                .with_ridges(vec![0.0])
                .with_tolerance(1.0e-13),
        );
        let default = estimate(GradientRegression::default());
        let raw = exact.uncontrolled.as_ref().unwrap();
        println!(
            "force {force:+.6}: plain {:+.6} ± {:.1e}, off by {:.1e} without a ridge, {:.1e} by default",
            -raw.normal_force,
            raw.normal_force_error,
            (exact.normal_force + force).abs(),
            (default.normal_force + force).abs()
        );
        assert!((raw.normal_force + force).abs() < 5.0 * raw.normal_force_error);
        assert!((exact.normal_force + force).abs() < 1.0e-9 * (1.0 + force.abs()));
        assert!((default.normal_force + force).abs() < 1.0e-4 * raw.normal_force_error);
        for i in 0..6 {
            let error = raw.grad_normal_error[i];
            assert!((raw.grad_normal[i] - torque[i]).abs() < 5.0 * error);
            assert!(
                (exact.grad_normal[i] - torque[i]).abs() < 1.0e-9 * (1.0 + torque[i].abs()),
                "{} against {}",
                exact.grad_normal[i],
                torque[i]
            );
            assert!((default.grad_normal[i] - torque[i]).abs() < 1.0e-3 * error);
        }
        assert_eq!(exact.free_dimensions, 5);
        assert!((exact.virial - 5.0 * kt).abs() < 5.0 * exact.virial_error);
    }
}

/// On an anharmonic plane the control variates take part of the noise away.
/// Over replicates both kinds of estimate average to the derivatives from
/// quadrature and miss them by their reported errors, for independent
/// records and for correlated ones.
#[test]
fn an_anharmonic_plane_matches_quadrature() {
    let kt = 1.0;
    let case = case(12, 0.5);
    let (model, plane, _) = &case;
    let config = PlaneGradientConfig::default();
    for (records, rho, replicates) in [(400, 0.0, 200), (1200, 0.7, 100)] {
        let (derivatives, refused) = replicate(replicates, &case, kt, &config, |rng| {
            if rho == 0.0 {
                model.draws(rng, plane, kt, records)
            } else {
                model.chain(rng, plane, kt, records, rho)
            }
        });
        println!("{records} records, memory {rho}, {refused} of {replicates} refused");
        assert!(refused as f64 <= 0.03 * replicates as f64);
        for (name, errors, reduction) in [
            ("force", &derivatives[0], 3.0),
            ("tilt", &derivatives[1], 5.0),
        ] {
            report(name, errors);
            for errors in errors {
                let (score, spread) = student_score(config.blocks, errors.count);
                assert!(errors.bias().abs() < 4.0, "{name} bias {}", errors.bias());
                assert!(
                    (errors.score - score).abs() < 4.0 * spread,
                    "{name} score {} against {score} ± {spread}",
                    errors.score
                );
            }
            let [plain, controlled] = errors;
            assert!(plain.mean_square > reduction * controlled.mean_square);
        }
    }
}

/// Few records do not support a regression in many directions. The ridge
/// keeps the control variates from adding noise, in the mean and in the
/// worst of a thousand runs.
#[test]
fn few_records_do_no_harm() {
    let kt = 1.0;
    let config = PlaneGradientConfig::default().with_blocks(12);
    for (d, quartic) in [(12, 0.5), (30, 0.1)] {
        let case = case(d, quartic);
        let (model, plane, _) = &case;
        let (derivatives, refused) = replicate(1000, &case, kt, &config, |rng| {
            model.draws(rng, plane, kt, 24)
        });
        println!("24 records in {d} coordinates, {refused} of 1000 refused");
        assert!(refused < 100);
        for (name, errors) in ["force", "tilt"].into_iter().zip(&derivatives) {
            report(name, errors);
            let [plain, controlled] = errors;
            assert!(controlled.mean_square < plain.mean_square);
            assert!(controlled.largest < 1.5 * plain.largest);
            assert!(controlled.bias().abs() < 4.0);
        }
    }
}

/// The mean force of these records is white noise, while their lever arm is
/// a first-order autoregression with coefficient `ρ`, whose fluctuations add
/// up over `C = (1 + ρ) / (1 - ρ)` records. With blocks of `w` records the
/// block means have the variance
///
/// `V(w) = [C - 2 ρ (1 - ρʷ) / (w (1 - ρ)²)] / w`,
///
/// against `C / w` for independent blocks, so the squared error of the tilt
/// is `C / (w V(w))` times the reported one, next to the Student factor.
/// Blocks sized by the force alone would hold 20 records and report errors
/// 2.4 times too small.
#[test]
fn blocks_cover_the_correlation_of_the_torque() {
    let (records, blocks, rho) = (4000_usize, 200_usize, 0.98_f64);
    let plane = HyperplaneConstraint::new(array![1.0, 0.0], 0.0).unwrap();
    let config = PlaneGradientConfig::default()
        .with_blocks(blocks)
        .with_regression(None);
    let estimates: Vec<(f64, f64)> = (0..200_u64)
        .into_par_iter()
        .map(|seed| {
            let mut rng = Rng::new(seed);
            let mut arm = rng.normal();
            let mut x = Array2::zeros((records, 2));
            let mut g = Array2::zeros((records, 2));
            for i in 0..records {
                arm = rho * arm + (1.0 - rho * rho).sqrt() * rng.normal();
                x[(i, 1)] = arm;
                g[(i, 0)] = 1.0 + 0.1 * rng.normal();
                g[(i, 1)] = arm;
            }
            let sample = plane_gradient(&plane, x.view(), g.view(), 1.0, &config).unwrap();
            tilt(&sample, &array![0.0, 1.0])
        })
        .collect();
    let long = (1.0 + rho) / (1.0 - rho);
    let score = |width: f64| {
        let shared = 2.0 * rho * (1.0 - rho.powf(width)) / (width * (1.0 - rho).powi(2));
        long / (long - shared) * student_score((records as f64 / width) as usize, 1.0).0
    };
    let found = Errors::new(0.0, estimates.into_iter()).score;
    let (by_force, by_torque) = (score((records / blocks) as f64), score(long));
    println!(
        "score {found:.2}; blocks sized by the torque {by_torque:.2}, by the force {by_force:.2}"
    );
    assert!(found < (by_force * by_torque).sqrt());
}

/// Records of a constrained engine with unequal masses. The multiplier `λ`
/// has the mean of `n · ∇V`, and its torque is the tilt derivative of
/// `A - ½ kT ln(n · M⁻¹n)`. BAOAB samples the positions of a harmonic plane
/// without a time-step error.
#[test]
fn engine_records_give_the_same_derivatives() {
    let kt = 0.3;
    let model = || Separable {
        k: array![2.0, 1.0, 0.8],
        q: Array1::zeros(3),
    };
    let masses = array![1.0, 2.0, 4.0];
    let plane = HyperplaneConstraint::from_direction(array![1.0, 0.6, -0.4].view(), 0.5).unwrap();
    let n = &plane.normal;
    let mut engine = NativeEngine::new(
        model(),
        NativeConfig::default()
            .with_masses(masses.clone())
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.0)
                    .with_temperature(kt),
            ),
    )
    .unwrap();
    let config = HyperplaneConfig::default()
        .with_burn_in_steps(500)
        .with_sample_steps(80_000)
        .with_retention_stride(20)
        .with_time_step(0.2)
        .with_seed(4)
        .with_retain_gradients(true);
    let sample = sample_hyperplane(&mut engine, &plane, &config).unwrap();
    let x = &sample.configurations;
    let g = sample.gradients.as_ref().unwrap();
    assert_eq!(g.dim(), (4000, 3));
    assert!(
        (g - &model().gradients(x))
            .iter()
            .all(|d| d.abs() < 1.0e-12)
    );

    let pivot = n * plane.offset + &in_plane(&array![0.5, -0.5, 1.0], n);
    let (force, torque) = model().harmonic_derivatives(&plane, &pivot, kt);
    let config = PlaneGradientConfig::default().with_pivot(pivot.clone());
    let [plain, controlled] = plain_and_controlled(&config)
        .map(|config| plane_gradient(&plane, x.view(), g.view(), kt, &config).unwrap());
    println!(
        "dA/dc {force:.6}: plain {:.6} ± {:.1e}, controlled {:.6}, multiplier {:.6} ± {:.1e}",
        -plain.normal_force,
        plain.normal_force_error,
        -controlled.normal_force,
        sample.mean_force,
        sample.standard_error
    );
    assert!((sample.mean_force - force).abs() < 4.0 * sample.standard_error);
    assert!((plain.normal_force + force).abs() < 4.0 * plain.normal_force_error);
    assert!((controlled.normal_force + force).abs() < 1.0e-4 * plain.normal_force_error);
    assert!((plain.virial - 2.0 * kt).abs() < 4.0 * plain.virial_error);

    let speed = n / &masses;
    let metric = n.dot(&speed);
    for t in [array![0.0, 1.0, 0.0], array![0.0, 0.0, 1.0]] {
        let t = in_plane(&t, n);
        let t = &t / t.dot(&t).sqrt();
        let exact = torque.dot(&t);
        let (value, error) = tilt(&plain, &t);
        assert!(
            (value - exact).abs() < 4.0 * error,
            "{value} against {exact}"
        );
        let (value, _) = tilt(&controlled, &t);
        assert!(
            (value - exact).abs() < 1.0e-3 * error,
            "{value} against {exact}"
        );

        let series: Vec<f64> = x
            .rows()
            .into_iter()
            .zip(g.rows())
            .map(|(x, g)| -(t.dot(&x) - t.dot(&pivot)) * speed.dot(&g) / metric)
            .collect();
        let multiplier = batch_means(&series, &StatsConfig::default()).unwrap();
        let exact = exact - kt * t.dot(&speed) / metric;
        println!(
            "torque of the multiplier {:.5} ± {:.1e}, exact {exact:.5}",
            multiplier.mean, multiplier.standard_error
        );
        assert!((multiplier.mean - exact).abs() < 4.0 * multiplier.standard_error);
    }
}

/// The reflection that takes the last axis to the uniform translation
/// `(1, …, 1) / √d`, applied to `(row, last)`.
fn embed(row: ArrayView1<f64>, last: f64) -> Array1<f64> {
    let d = row.len() + 1;
    let mut mirror = Array1::from_elem(d, -1.0 / (d as f64).sqrt());
    mirror[d - 1] += 1.0;
    let norm = mirror.dot(&mirror).sqrt();
    mirror /= norm;
    let mut out: Array1<f64> = row.iter().copied().chain([last]).collect();
    let along = mirror.dot(&out);
    out.scaled_add(-2.0 * along, &mirror);
    out
}

fn embed_rows(rows: &Array2<f64>, last: &[f64]) -> Array2<f64> {
    let mut out = Array2::zeros((rows.nrows(), rows.ncols() + 1));
    for ((mut out, row), last) in out.rows_mut().into_iter().zip(rows.rows()).zip(last) {
        out.assign(&embed(row, *last));
    }
    out
}

/// A rigid translation costs nothing, so an engine lets it drift. Once it is
/// excluded the drift changes nothing, and the averages are those of the
/// system without it.
#[test]
fn an_excluded_translation_may_drift() {
    let kt = 0.8;
    let (model, plane, _) = case(5, 0.5);
    let mut rng = Rng::new(9);
    let x = model.draws(&mut rng, &plane, kt, 200);
    let g = model.gradients(&x);
    let still = vec![0.0; 200];
    let mut position = 0.0;
    let drift: Vec<f64> = (0..200)
        .map(|_| {
            position += rng.normal();
            position
        })
        .collect();
    let embedded =
        HyperplaneConstraint::from_direction(embed(plane.normal.view(), 0.0).view(), plane.offset)
            .unwrap();
    let config = PlaneGradientConfig::default().with_excluded(Array2::ones((1, 6)));
    let gradients = embed_rows(&g, &still);
    let [resting, drifting] = [&still, &drift].map(|last| {
        let rows = embed_rows(&x, last);
        plane_gradient(&embedded, rows.view(), gradients.view(), kt, &config).unwrap()
    });
    let close = |a: f64, b: f64| (a - b).abs() < 1.0e-10;
    assert_eq!(drifting.free_dimensions, 4);
    assert!(close(resting.normal_force, drifting.normal_force));
    assert!(close(resting.virial, drifting.virial));
    for i in 0..6 {
        assert!(close(resting.grad_normal[i], drifting.grad_normal[i]));
        assert!(close(
            resting.grad_normal_error[i],
            drifting.grad_normal_error[i]
        ));
    }

    let config = PlaneGradientConfig::default().with_regression(None);
    let alone = plane_gradient(&plane, x.view(), g.view(), kt, &config).unwrap();
    let raw = drifting.uncontrolled.as_ref().unwrap();
    let torque = embed(alone.grad_normal.view(), 0.0);
    assert_eq!(alone.free_dimensions, 4);
    assert!(close(raw.normal_force, alone.normal_force));
    assert!(close(drifting.virial, alone.virial));
    assert!((0..6).all(|i| close(raw.grad_normal[i], torque[i])));
}

#[test]
fn inputs_that_do_not_fit_are_refused() {
    let kt = 1.0;
    let (model, plane, _) = case(4, 0.2);
    let mut rng = Rng::new(2);
    let x = model.draws(&mut rng, &plane, kt, 100);
    let g = model.gradients(&x);
    let default = PlaneGradientConfig::default();
    let run = |x: &Array2<f64>, g: &Array2<f64>, kt: f64, config: &PlaneGradientConfig| {
        plane_gradient(&plane, x.view(), g.view(), kt, config).map(|_| ())
    };
    assert_eq!(run(&x, &g, kt, &default), Ok(()));

    let shape = |result: Result<(), FluxError>, expected: usize, got: usize| {
        assert!(
            matches!(&result, Err(FluxError::Shape { expected: e, got: g, .. })
                if (*e, *g) == (expected, got)),
            "{result:?}"
        );
    };
    shape(run(&Array2::zeros((100, 3)), &g, kt, &default), 4, 3);
    shape(run(&x, &Array2::zeros((100, 5)), kt, &default), 4, 5);
    shape(run(&x, &Array2::zeros((99, 4)), kt, &default), 100, 99);
    let pivot = default.clone().with_pivot(Array1::zeros(3));
    shape(run(&x, &g, kt, &pivot), 4, 3);
    let excluded = default.clone().with_excluded(Array2::ones((1, 3)));
    shape(run(&x, &g, kt, &excluded), 4, 3);

    let mut broken = g.clone();
    broken[(3, 1)] = f64::NAN;
    assert!(matches!(
        run(&x, &broken, kt, &default),
        Err(FluxError::NonFinite(_))
    ));
    let mut broken = x.clone();
    broken[(3, 1)] = f64::INFINITY;
    assert!(matches!(
        run(&broken, &g, kt, &default),
        Err(FluxError::NonFinite(_))
    ));

    // A coordinate wrapped across a cell of length 10 leaves the plane.
    let mut wrapped = x.clone();
    wrapped[(7, 0)] += 10.0;
    assert!(matches!(
        run(&wrapped, &g, kt, &default),
        Err(FluxError::ConstraintViolation { residual, tolerance }) if residual > 1.0e3 * tolerance
    ));

    let regression = |regression: GradientRegression| default.clone().with_regression(regression);
    for (kt, config) in [
        (0.0, default.clone()),
        (-1.0, default.clone()),
        (f64::NAN, default.clone()),
        (kt, default.clone().with_blocks(1)),
        (kt, default.clone().with_blocks(51)),
        // The normal itself is not a free direction.
        (
            kt,
            default
                .clone()
                .with_excluded(plane.normal.clone().insert_axis(ndarray::Axis(0))),
        ),
        (kt, regression(GradientRegression::default().with_folds(2))),
        (
            kt,
            regression(GradientRegression::default().with_ridges(vec![])),
        ),
        (
            kt,
            regression(GradientRegression::default().with_ridges(vec![1.0, -1.0])),
        ),
        (
            kt,
            regression(GradientRegression::default().with_tolerance(1.0)),
        ),
    ] {
        let result = run(&x, &g, kt, &config);
        assert!(
            matches!(result, Err(FluxError::InvalidConfig(_))),
            "{result:?} from kT = {kt} and {config:?}"
        );
    }
}

/// A series that is too correlated for its blocks and one whose mean force
/// drifts give typed errors instead of an error bar.
#[test]
fn unequilibrated_records_are_refused() {
    let plane = HyperplaneConstraint::new(array![1.0, 0.0], 0.0).unwrap();
    let config = PlaneGradientConfig::default();
    let run = |records: usize, force: &mut dyn FnMut(usize, &mut Rng) -> f64| {
        let mut rng = Rng::new(31);
        let mut x = Array2::zeros((records, 2));
        let mut g = Array2::zeros((records, 2));
        for i in 0..records {
            x[(i, 1)] = rng.normal();
            g[(i, 0)] = force(i, &mut rng);
            g[(i, 1)] = x[(i, 1)];
        }
        plane_gradient(&plane, x.view(), g.view(), 1.0, &config)
    };
    let mut slow = 0.0;
    let correlated = run(400, &mut |_, rng| {
        slow = 0.99 * slow + rng.normal();
        slow
    });
    assert!(
        matches!(
            correlated,
            Err(FluxError::UnresolvedCorrelation {
                n_samples: 400,
                n_eff,
                min_effective_samples,
                ..
            }) if n_eff < min_effective_samples
        ),
        "{correlated:?}"
    );
    // The halves differ by a quarter of the noise, 5.6 standard errors.
    let drifting = run(2000, &mut |i, rng| rng.normal() + i as f64 / 4000.0);
    assert!(
        matches!(
            drifting,
            Err(FluxError::NonStationaryPlateau { z_score, max_z_score, .. })
                if z_score > max_z_score
        ),
        "{drifting:?}"
    );
}
