//! The transmission estimators on systems whose answer is known.
//!
//! *A saddle with a bath.* Two wells are joined by an inverted parabola, and a
//! harmonic mode is coupled to the crossing coordinate. Around the saddle the
//! motion is linear. The escape rate over a quadratic saddle (Langer, Ann.
//! Phys. 54, 258 (1969), doi:10.1016/0003-4916(69)90153-5) divided by the
//! harmonic rate of the plane `n . q = 0` is
//!
//! `kappa = lambda sqrt(|n' H^-1 n| / (n' M^-1 n))`,
//! `lambda^2 + gamma lambda = omega^2`,
//!
//! with the Hessian `H`, the masses `M`, the friction `gamma` and the negative
//! eigenvalue `-omega^2` of `M^-1/2 H M^-1/2`. The parabola ends 6 to 8 kT
//! below the saddle and the wells are 16 kT deep, so a shot that has reached
//! one stays there.
//!
//! *A switched push.* From one half of the starts the flight is free and
//! `kappa = 1`, from the other half every shot ends in the product and
//! `kappa = 0`. The estimate then has the spread of the starts, which is known
//! also when consecutive starts are correlated.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array, s};
use rayon::prelude::*;
use rgflux::FluxError;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{DynamicsEngine, HyperplaneConstraint, ThermostatConfig};
use rgflux::kappa::{
    BennettChandlerConfig, BennettChandlerEstimate, ReactiveTrajectory, ShootingConfig, Side,
    estimate_bennett_chandler, estimate_first_crossing, shoot_first_crossing,
    shoot_reactive_trajectories,
};
use rgflux::stats::StatsConfig;
use rgsaddle::stats::Rng;
use rgsaddle::{PointSurface, SaddleError};

/// Flux share of the crossings that return within a step `dt`, in units of
/// `gamma dt`. It bounds the excess of the first-crossing estimate, because a
/// crossing counts by mistake only when its last visit to the product fell
/// between two steps. On this scale the motion is integrated Brownian motion.
/// McKean's law of its first return (J. Math. Kyoto Univ. 2, 227 (1962),
/// doi:10.1215/kjm/1250524936) gives, with `S = sin(p)`,
/// `(3 / 4 pi) int_0^pi S^(3/2) [(2-S)^-2 (2+2S)^(-1/2) + (2+2S)^(-3/2) / (4-2S)] dp`.
const QUICK_RETURNS: f64 = 0.193;

/// `V = V1(x) + (y - C x)^2 / 2`. `V1` is `-x^2 / 2` up to `|x| = edge`, and a
/// well of the same curvature around `|x| = 2 edge` beyond.
struct Barrier {
    edge: f64,
    evaluations: AtomicUsize,
}

const C: f64 = 0.5;

/// Second derivatives of [`Barrier`] at the saddle.
const HESSIAN: [[f64; 2]; 2] = [[C * C - 1.0, -C], [-C, 1.0]];

impl PointSurface for Barrier {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        let (x, stretch) = (q[0], q[1] - C * q[0]);
        let (energy, slope) = if x.abs() <= self.edge {
            (-0.5 * x * x, -x)
        } else {
            let r = x.abs() - 2.0 * self.edge;
            (0.5 * r * r - self.edge * self.edge, r * x.signum())
        };
        Ok((
            energy + 0.5 * stretch * stretch,
            array![slope - C * stretch, stretch],
        ))
    }
}

/// Dynamics on a [`Barrier`] at `kT = 1`, with a dividing plane through the
/// saddle whose normal is turned by `angle` from the `x` axis.
struct System {
    edge: f64,
    masses: [f64; 2],
    angle: f64,
    friction: f64,
}

impl System {
    fn normal(&self) -> [f64; 2] {
        [self.angle.cos(), self.angle.sin()]
    }

    fn plane(&self) -> HyperplaneConstraint {
        HyperplaneConstraint::new(self.normal().to_vec().into(), 0.0).unwrap()
    }

    fn engine(&self) -> NativeEngine<Barrier> {
        let surface = Barrier {
            edge: self.edge,
            evaluations: AtomicUsize::new(0),
        };
        let config = NativeConfig::default()
            .with_masses(self.masses.to_vec().into())
            .with_thermostat(ThermostatConfig::default().with_gamma(self.friction));
        NativeEngine::new(surface, config).unwrap()
    }

    /// `t' H t` along the plane, which is `|n' H^-1 n|` because `det H = -1`.
    fn stiffness(&self) -> f64 {
        let [x, y] = self.normal();
        HESSIAN[0][0] * y * y - 2.0 * HESSIAN[0][1] * x * y + HESSIAN[1][1] * x * x
    }

    /// Three quarters of the distance from the plane to a minimum. The
    /// surface is there 14 kT below the saddle.
    fn commitment_distance(&self) -> f64 {
        let [x, y] = self.normal();
        1.5 * self.edge * (x + C * y)
    }

    fn transmission(&self) -> f64 {
        let [m, n] = self.masses;
        let [x, y] = self.normal();
        let (a, b) = (HESSIAN[0][0] / m, HESSIAN[1][1] / n);
        let coupling = HESSIAN[0][1] / (m * n).sqrt();
        let omega_squared = (0.5 * (a - b)).hypot(coupling) - 0.5 * (a + b);
        let half = 0.5 * self.friction;
        let growth = omega_squared / (half + (half * half + omega_squared).sqrt());
        growth * (self.stiffness() / (x * x / m + y * y / n)).sqrt()
    }

    /// Independent draws from `exp(-V)` on the plane.
    fn starts(&self, count: usize, seed: u64) -> Array2<f64> {
        let [x, y] = self.normal();
        let width = self.stiffness().sqrt().recip();
        let mut draws = Rng::new(seed);
        let mut starts = Array2::zeros((count, 2));
        for mut row in starts.rows_mut() {
            let along = width * draws.normal();
            row.assign(&array![-y * along, x * along]);
        }
        starts
    }

    /// Shots from `starts` in batches of 500, each with its own engine and
    /// seed.
    fn shoot(
        &self,
        starts: ArrayView2<'_, f64>,
        config: &ShootingConfig,
    ) -> Vec<ReactiveTrajectory> {
        (0..starts.nrows().div_ceil(500))
            .into_par_iter()
            .map(|batch| {
                let end = starts.nrows().min(500 * (batch + 1));
                shoot_reactive_trajectories(
                    &mut self.engine(),
                    &self.plane(),
                    starts.slice(s![500 * batch..end, ..]),
                    &config
                        .clone()
                        .with_seed(config.seed + ((batch as u64) << 40)),
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
            .concat()
    }

    /// `kappa(t)` of the signed flux after each step of the integrator
    /// (velocity kick, drift, friction, drift, kick) on the parabola. All
    /// variables stay Gaussian, so it is the correlation of the first normal
    /// velocity with the distance from the plane.
    fn exact_curve(&self, dt: f64, steps: usize) -> Vec<f64> {
        let [x, y] = self.normal();
        let mut kick = Array2::<f64>::eye(4);
        let mut drift = Array2::<f64>::eye(4);
        for i in 0..2 {
            drift[(i, 2 + i)] = 0.5 * dt;
            for j in 0..2 {
                kick[(2 + i, j)] = -0.5 * dt * HESSIAN[i][j] / self.masses[i];
            }
        }
        let damping = (-self.friction * dt).exp();
        let friction = Array2::from_diag(&array![1.0, 1.0, damping, damping]);
        let thermal = array![0.0, 0.0, 1.0 / self.masses[0], 1.0 / self.masses[1]];
        let noise = Array2::from_diag(&(&thermal * (1.0 - damping * damping)));

        let second = kick.dot(&drift);
        let step = second.dot(&friction).dot(&drift).dot(&kick);
        let noise = second.dot(&noise).dot(&second.t());
        let spread = 1.0 / self.stiffness();
        let mut covariance = Array2::from_diag(&thermal);
        covariance[(0, 0)] = spread * y * y;
        covariance[(0, 1)] = -spread * x * y;
        covariance[(1, 0)] = -spread * x * y;
        covariance[(1, 1)] = spread * x * x;
        let (velocity, distance) = (array![0.0, 0.0, x, y], array![x, y, 0.0, 0.0]);
        let mut cross = covariance.dot(&velocity);
        let speed = velocity.dot(&cross).sqrt();
        (0..steps)
            .map(|_| {
                cross = step.dot(&cross);
                covariance = step.dot(&covariance).dot(&step.t()) + &noise;
                let width = distance.dot(&covariance.dot(&distance)).sqrt();
                distance.dot(&cross) / (speed * width)
            })
            .collect()
    }
}

/// A plateau test that a correct estimate practically never fails.
fn estimator() -> BennettChandlerConfig {
    BennettChandlerConfig::default().with_stats(StatsConfig::default().with_max_z_score(5.0))
}

/// [`estimator`] with blocks of `width` terms, whatever their correlation.
fn blocks_of(width: usize) -> BennettChandlerConfig {
    let stats = estimator()
        .stats
        .with_batch_size(width)
        .with_require_resolved_correlation(false);
    BennettChandlerConfig::default().with_stats(stats)
}

#[test]
fn the_signed_flux_follows_the_exact_curve() {
    let system = System {
        edge: f64::INFINITY,
        masses: [1.0, 2.0],
        angle: 0.2,
        friction: 1.0,
    };
    let (dt, steps, pairs) = (0.05, 240, 20_000);
    let config = ShootingConfig::default()
        .with_time_step(dt)
        .with_steps(steps);
    let shots = system.shoot(system.starts(pairs, 1).view(), &config);
    let estimate = estimate_bennett_chandler(&shots, &estimator()).unwrap();

    let exact = system.exact_curve(dt, steps);
    let count = pairs as f64;
    let speed = |pair: &[ReactiveTrajectory]| pair[0].initial_normal_velocity;
    let mean_speed = shots.chunks(2).map(|p| speed(p).abs()).sum::<f64>() / count;
    let mut worst = 0.0_f64;
    for (t, exact) in exact.iter().enumerate() {
        let squares: f64 = shots
            .chunks(2)
            .map(|p| {
                let score = p[0].sides[t].indicator() - p[1].sides[t].indicator();
                (speed(p) * score - exact * speed(p).abs()).powi(2)
            })
            .sum();
        let error = squares.sqrt() / (count * mean_speed);
        worst = worst.max((estimate.kappa_t[t] - exact).abs() / error);
    }
    println!("largest deviation over {steps} steps: {worst:.2} standard errors");
    assert!(worst < 4.5, "{worst}");

    // The integrator is of second order.
    let gap = |dt: f64| {
        let curve = system.exact_curve(dt, (60.0 / dt) as usize);
        curve[curve.len() - 1] - system.transmission()
    };
    let (coarse, fine) = (gap(0.05), gap(0.025));
    println!("limit of the curve minus the closed form: {coarse:.3e} and {fine:.3e}");
    assert!((coarse / fine - 4.0).abs() < 0.05, "{coarse} {fine}");
}

#[test]
fn every_estimator_finds_the_exact_transmission() {
    for (masses, angle, friction, dt, steps) in [
        ([1.0, 1.0], 0.0, 1.0, 0.02, 900),
        ([1.0, 4.0], 0.5, 0.5, 0.02, 900),
        ([1.0, 1.0], -0.15, 2.5, 0.02, 1800),
    ] {
        let system = System {
            edge: 4.0,
            masses,
            angle,
            friction,
        };
        let exact = system.transmission();
        let config = ShootingConfig::default()
            .with_time_step(dt)
            .with_steps(steps)
            .with_seed(3);
        let starts = system.starts(20_000, 2);
        let shots = system.shoot(starts.view(), &config);
        let signed = estimate_bennett_chandler(&shots, &estimator()).unwrap();
        let first = estimate_first_crossing(&shots, &estimator()).unwrap();
        println!(
            "exact {exact:.5}, signed {:.5} +- {:.5}, first {:.5} +- {:.5}",
            signed.plateau, signed.standard_error, first.plateau, first.standard_error
        );
        assert!((signed.plateau - exact).abs() < 4.0 * signed.standard_error);
        assert!(
            (first.plateau - exact).abs()
                < 4.0 * first.standard_error + QUICK_RETURNS * friction * dt
        );
        assert_eq!(first.positive_flux_count, 20_000);

        // The starts are independent, so blocks of one pair are allowed. They
        // give each error to about 1%, the 200 default blocks only to 5%.
        let signed_error = estimate_bennett_chandler(&shots, &blocks_of(2))
            .unwrap()
            .standard_error;
        let first_error = estimate_first_crossing(&shots, &blocks_of(1))
            .unwrap()
            .standard_error;
        let gain = (first_error / signed_error).powi(2);
        println!("variance of first crossings over that of the signed flux: {gain:.3}");
        assert!(gain < 1.0, "{gain}");

        // The noise is the same, so a committed shot differs from the full
        // one only by a return from inside a well.
        let config = config.with_early_commitment(5, system.commitment_distance());
        let committed = system.shoot(starts.view(), &config);
        let late = committed.iter().zip(&shots).filter(|(a, b)| a != b).count();
        let signed_early = estimate_bennett_chandler(&committed, &estimator()).unwrap();
        let first_early = estimate_first_crossing(&committed, &estimator()).unwrap();
        println!(
            "{late} of {} shots return after their commitment: signed {:.5}, first {:.5}",
            shots.len(),
            signed_early.plateau,
            first_early.plateau
        );
        for (early, full) in [(signed_early, &signed), (first_early, &first)] {
            assert!((early.plateau - full.plateau).abs() < 0.1 * full.standard_error);
        }
    }
}

#[test]
fn a_coarse_time_step_overestimates_first_crossings_only() {
    let system = System {
        edge: f64::INFINITY,
        masses: [1.0, 1.0],
        angle: 0.0,
        friction: 1.0,
    };
    let (dt, steps) = (0.32, 80);
    let config = ShootingConfig::default()
        .with_time_step(dt)
        .with_steps(steps);
    let shots = system.shoot(system.starts(400_000, 5).view(), &config);
    let curve = system.exact_curve(dt, steps);
    let exact = curve[steps - 1];
    let signed = estimate_bennett_chandler(&shots, &estimator()).unwrap();
    let first = estimate_first_crossing(&shots, &estimator()).unwrap();
    let excess = first.plateau - exact;
    println!(
        "exact {exact:.5}, signed {:.5} +- {:.5}, first {:.5} +- {:.5}",
        signed.plateau, signed.standard_error, first.plateau, first.standard_error
    );
    assert!((signed.plateau - exact).abs() < 4.0 * signed.standard_error);
    assert!(excess > 4.0 * first.standard_error, "{excess}");
    assert!(
        excess < QUICK_RETURNS * system.friction * dt,
        "{excess} against {}",
        QUICK_RETURNS * system.friction * dt
    );
}

#[test]
fn shooting_first_crossings_saves_steps_and_changes_nothing() {
    let system = System {
        edge: 4.0,
        masses: [1.0, 2.0],
        angle: 0.3,
        friction: 2.0,
    };
    let starts = system.starts(600, 8);
    let full = ShootingConfig::default()
        .with_time_step(0.05)
        .with_steps(600)
        .with_estimator(estimator());
    let distance = system.commitment_distance();
    for config in [full.clone(), full.with_early_commitment(5, distance)] {
        let mut engine = system.engine();
        let evaluations = |engine: &NativeEngine<Barrier>| {
            engine.surface().evaluations.swap(0, Ordering::Relaxed)
        };
        let shots =
            shoot_reactive_trajectories(&mut engine, &system.plane(), starts.view(), &config)
                .unwrap();
        let all = evaluations(&engine);
        let read = estimate_first_crossing(&shots, &config.estimator).unwrap();
        let shot =
            shoot_first_crossing(&mut engine, &system.plane(), starts.view(), &config).unwrap();
        let few = evaluations(&engine);
        println!(
            "{few} evaluations instead of {all}, kappa {:.4}",
            shot.plateau
        );
        assert_eq!(shot, read);
        assert!((few as f64) < 0.75 * all as f64, "{few} {all}");
        // The first pair of the two launches of a shot decides both signs.
        assert!(
            shots
                .iter()
                .step_by(2)
                .any(|t| t.initial_normal_velocity > 0.0)
        );
        assert!(
            shots
                .iter()
                .step_by(2)
                .any(|t| t.initial_normal_velocity < 0.0)
        );
    }
}

/// No force for `y < 50` and a push of 100 along `x` beyond. Without friction
/// a shot flies straight from the first and always to the product from the
/// second.
struct Push;

impl PointSurface for Push {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let push = if q[1] > 50.0 { 100.0 } else { 0.0 };
        Ok((-push * q[0], array![-push, 0.0]))
    }
}

/// `count` starts at `y = 0` or `y = 100` that keep their place with
/// probability `(1 + correlation) / 2`.
fn switched_starts(count: usize, correlation: f64, seed: u64) -> Array2<f64> {
    let mut coins = Rng::new(seed);
    let mut pushed = coins.uniform() < 0.5;
    let mut starts = Array2::zeros((count, 2));
    for mut row in starts.rows_mut() {
        row[1] = if pushed { 100.0 } else { 0.0 };
        pushed ^= coins.uniform() < 0.5 * (1.0 - correlation);
    }
    starts
}

/// Every pair scores `c = 0` or `1` with the weight `|v|`. Around `1/2` the
/// ratio has the terms `|v| (c - 1/2) / <|v|>`, so with `n` pairs and the
/// correlation `r` of consecutive starts its variance is
/// `(pi/2 + 2r / (1-r)) / 4n`. Blocks of `b` pairs lose the part
/// `2r (1 - r^b) / (b (1-r)^2) / 4n` of it. A mean over 200 replicas of a
/// squared error with 31 degrees of freedom is known to 1.8%, and of the
/// squared deviation to 10%.
#[test]
fn the_errors_hold_the_correlation_of_the_starts() {
    let (replicas, pairs, correlation) = (200_u64, 1024, 0.8_f64);
    let config = ShootingConfig::default()
        .with_time_step(0.05)
        .with_steps(10);
    let lost = |width: f64| {
        2.0 * correlation * (1.0 - correlation.powf(width)) / (width * (1.0 - correlation).powi(2))
    };
    let variance = std::f64::consts::FRAC_PI_2 + 2.0 * correlation / (1.0 - correlation);
    let unit = 1.0 / (4 * pairs) as f64;
    type Estimator = fn(
        &[ReactiveTrajectory],
        &BennettChandlerConfig,
    ) -> Result<BennettChandlerEstimate, FluxError>;
    let estimators: [(&str, Estimator, f64, usize); 2] = [
        ("signed", estimate_bennett_chandler, 23.0, 2),
        ("first", estimate_first_crossing, 32.0, 1),
    ];
    for (name, estimate, width, pair) in estimators {
        let sums = (0..replicas)
            .into_par_iter()
            .map(|replica| {
                let mut engine = NativeEngine::new(
                    Push,
                    NativeConfig::default()
                        .with_masses(array![1.0, 1.0])
                        .with_thermostat(ThermostatConfig::default().with_gamma(0.0)),
                )
                .unwrap();
                let shots = shoot_reactive_trajectories(
                    &mut engine,
                    &HyperplaneConstraint::new(array![1.0, 0.0], 0.0).unwrap(),
                    switched_starts(pairs, correlation, 900 + replica).view(),
                    &config.clone().with_seed(replica << 40),
                )
                .unwrap();
                let blocked = estimate(&shots, &BennettChandlerConfig::default()).unwrap();
                let single = estimate(&shots, &blocks_of(pair)).unwrap();
                assert_eq!(single.plateau, blocked.plateau);
                [
                    blocked.plateau,
                    (blocked.plateau - 0.5).powi(2),
                    blocked.standard_error.powi(2),
                    single.standard_error.powi(2),
                ]
            })
            .reduce(|| [0.0; 4], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        let [mean, actual, reported, single] = sums.map(|sum| sum / replicas as f64);
        println!(
            "{name}: mean {mean:.4}, squared error {:.3} of the exact variance, reported {:.3} (blocks of {width}: {:.3}), blocks of one {:.3}",
            actual / (unit * variance),
            reported / (unit * variance),
            1.0 - lost(width) / variance,
            single / (unit * variance),
        );
        assert!((mean - 0.5).abs() < 4.0 * (unit * variance / replicas as f64).sqrt());
        assert!((actual / (unit * variance) - 1.0).abs() < 4.0 * 0.1);
        assert!((reported / (unit * (variance - lost(width))) - 1.0).abs() < 4.0 * 0.018);
        assert!(single < 0.2 * unit * variance);
    }
}

/// One pair among many returns late in the plateau window. It shifts `kappa`
/// by its own error, or by 1.2 errors from the wider last block, and so is no
/// drift wherever it stands.
#[test]
fn one_late_return_is_not_a_drift() {
    let config = BennettChandlerConfig::default();
    for late in [0, 1000, 1979, 1980, 1999] {
        let shots: Vec<_> = (0..2000)
            .flat_map(|pair| {
                let mut past = vec![Side::Reactant; 16];
                if pair == late {
                    past[11..].fill(Side::Product);
                }
                [
                    ReactiveTrajectory::new(1.0, vec![Side::Product; 16]).unwrap(),
                    ReactiveTrajectory::new(-1.0, past).unwrap(),
                ]
            })
            .collect();
        for estimate in [estimate_bennett_chandler, estimate_first_crossing] {
            let z = estimate(&shots, &config).unwrap().stationarity.z_score;
            assert!((0.99..1.23).contains(&z), "pair {late}: {z}");
        }
    }
}

#[test]
fn first_crossings_refuse_what_is_not_a_pair() {
    let half = |v: f64, side: Side, steps: usize| ReactiveTrajectory::new(v, vec![side; steps]);
    let config = BennettChandlerConfig::default();
    let forward = half(1.0, Side::Product, 16).unwrap();
    for other in [
        half(-1.5, Side::Reactant, 16),
        half(1.0, Side::Reactant, 16),
        half(-1.0, Side::Reactant, 17),
    ] {
        let pair = [forward.clone(), other.unwrap()];
        assert!(matches!(
            estimate_first_crossing(&pair, &config),
            Err(FluxError::InvalidConfig(_))
        ));
    }
    assert!(matches!(
        estimate_first_crossing(&[forward], &config),
        Err(FluxError::InvalidConfig(_))
    ));
    assert!(matches!(
        estimate_first_crossing(&[], &config),
        Err(FluxError::EmptyInput(_))
    ));
    let still = [
        half(0.0, Side::Product, 16).unwrap(),
        half(-0.0, Side::Reactant, 16).unwrap(),
    ];
    assert_eq!(
        estimate_first_crossing(&still, &config),
        Err(FluxError::NoPositiveFlux)
    );

    let system = System {
        edge: 4.0,
        masses: [1.0, 1.0],
        angle: 0.0,
        friction: 1.0,
    };
    let single = ShootingConfig::default().with_antithetic(false);
    assert!(matches!(
        shoot_first_crossing(
            &mut system.engine(),
            &system.plane(),
            system.starts(4, 1).view(),
            &single
        ),
        Err(FluxError::InvalidConfig(_))
    ));
}

/// A surface that ends at `x = 0.5`.
struct Cliff;

impl PointSurface for Cliff {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if q[0] > 0.5 {
            return Err(SaddleError::Surface("beyond the cliff".into()));
        }
        Ok((-q[0], array![-1.0]))
    }
}

#[test]
fn a_failed_shot_puts_the_constraint_back() {
    let plane = HyperplaneConstraint::new(array![1.0], 0.0).unwrap();
    let config = NativeConfig::default().with_constraint(plane.clone());
    let mut engine = NativeEngine::new(Cliff, config).unwrap();
    let starts = Array2::zeros((2, 1));
    let shooting = ShootingConfig::default().with_time_step(0.1);
    assert!(matches!(
        shoot_first_crossing(&mut engine, &plane, starts.view(), &shooting),
        Err(FluxError::Surface(_))
    ));
    assert_eq!(engine.constraint(), Some(&plane));
}
