//! Locality-guard tests for PAFI (`PafiLocalityGuard`).
//!
//! Verifies that non-local reaction paths (excessive per-atom path length
//! relative to reactant thermal excursion, identical-species atom-label
//! permutations, and in-plane drift away from hyperplane anchors) are refused
//! before or prior to production sampling while local reaction paths and
//! translation-invariant rigid drift pass.

use ndarray::{Array1, Array2, ArrayView1};
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{
    DynamicsEngine, HyperplaneConstraint, StepReport, SurfaceVelocityPolicy, ThermostatConfig,
};
use rgflux::error::FluxError;
use rgflux::pafi::{
    AdaptivePafiConfig, PafiConfig, PafiLocalityGuard, pafi_profile, pafi_profile_adaptive,
};
use rgflux::stats::StatsConfig;

/// Double well along x with harmonic transverse confinement along y.
struct DoubleWell2D {
    half_span: f64,
    ky: f64,
    y_center: f64,
}

impl rgsaddle::PointSurface for DoubleWell2D {
    fn eval(&self, r: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
        let a = self.half_span;
        let u = r[0] / a;
        let dy = r[1] - self.y_center;
        let well = 1.0 - u * u;
        let energy = well * well + 0.5 * self.ky * dy * dy;
        let gx = -4.0 * u * well / a;
        let gy = self.ky * dy;
        Ok((energy, Array1::from_vec(vec![gx, gy])))
    }
}

/// Two Cartesian atoms (6 DOF): atom 0 moves along a double well in x while
/// atom 1 sits in a harmonic well at `(sep, 0, 0)`.
struct TwoAtomTethered {
    sep: f64,
}

impl rgsaddle::PointSurface for TwoAtomTethered {
    fn eval(&self, r: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
        let well = 1.0 - r[0] * r[0];
        let dx1 = r[3] - self.sep;
        let energy = well * well
            + 0.5 * (2.0 * r[1] * r[1] + 2.0 * r[2] * r[2])
            + 0.5 * (4.0 * dx1 * dx1 + 4.0 * r[4] * r[4] + 4.0 * r[5] * r[5]);
        let grad = Array1::from_vec(vec![
            -4.0 * r[0] * well,
            2.0 * r[1],
            2.0 * r[2],
            4.0 * dx1,
            4.0 * r[4],
            4.0 * r[5],
        ]);
        Ok((energy, grad))
    }
}

/// Two translation-invariant Cartesian atoms coupled by a double well in their
/// relative x separation and harmonic springs in relative y, z.
struct TwoAtomTranslationInvariant;

impl rgsaddle::PointSurface for TwoAtomTranslationInvariant {
    fn eval(&self, r: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
        let dx = r[3] - r[0] - 2.0;
        let dy = r[4] - r[1];
        let dz = r[5] - r[2];
        let well = 1.0 - dx * dx;
        let energy = well * well + 0.5 * 4.0 * (dy * dy + dz * dz);
        let d_dx = -4.0 * dx * well;
        let d_dy = 4.0 * dy;
        let d_dz = 4.0 * dz;
        Ok((
            energy,
            Array1::from_vec(vec![-d_dx, -d_dy, -d_dz, d_dx, d_dy, d_dz]),
        ))
    }
}

/// Engine wrapper counting `step` and `energy_and_forces` calls so tests can
/// prove refusal happened before any MD sampling (or before any force call).
struct CountingEngine<E> {
    inner: E,
    steps: usize,
    force_evals: usize,
}

impl<E> CountingEngine<E> {
    fn new(inner: E) -> Self {
        Self {
            inner,
            steps: 0,
            force_evals: 0,
        }
    }
}

impl<E: DynamicsEngine> DynamicsEngine for CountingEngine<E> {
    fn dof(&self) -> usize {
        self.inner.dof()
    }

    fn masses(&self) -> ArrayView1<'_, f64> {
        self.inner.masses()
    }

    fn positions(&self) -> ArrayView1<'_, f64> {
        self.inner.positions()
    }

    fn set_positions(&mut self, positions: ArrayView1<'_, f64>) -> Result<(), FluxError> {
        self.inner.set_positions(positions)
    }

    fn velocities(&self) -> ArrayView1<'_, f64> {
        self.inner.velocities()
    }

    fn set_velocities(&mut self, velocities: ArrayView1<'_, f64>) -> Result<(), FluxError> {
        self.inner.set_velocities(velocities)
    }

    fn cell(&self) -> Option<&[f64; 9]> {
        self.inner.cell()
    }

    fn set_cell(&mut self, cell: Option<[f64; 9]>) -> Result<(), FluxError> {
        self.inner.set_cell(cell)
    }

    fn thermostat(&self) -> &ThermostatConfig {
        self.inner.thermostat()
    }

    fn set_thermostat(&mut self, thermostat: ThermostatConfig) -> Result<(), FluxError> {
        self.inner.set_thermostat(thermostat)
    }

    fn constraint(&self) -> Option<&HyperplaneConstraint> {
        self.inner.constraint()
    }

    fn set_constraint(
        &mut self,
        constraint: Option<HyperplaneConstraint>,
    ) -> Result<(), FluxError> {
        self.inner.set_constraint(constraint)
    }

    fn energy_and_forces(&mut self) -> Result<(f64, Array1<f64>), FluxError> {
        self.force_evals += 1;
        self.inner.energy_and_forces()
    }

    fn step(&mut self, dt: f64) -> Result<StepReport, FluxError> {
        self.steps += 1;
        self.inner.step(dt)
    }

    fn shoot_velocities(&mut self, seed: u64) -> Result<(), FluxError> {
        self.inner.shoot_velocities(seed)
    }

    fn reseed(&mut self, seed: u64) -> Result<(), FluxError> {
        self.inner.reseed(seed)
    }

    fn reflect_velocity(&mut self, normal: ArrayView1<'_, f64>) -> Result<f64, FluxError> {
        self.inner.reflect_velocity(normal)
    }

    fn apply_dividing_surface(
        &mut self,
        normal: ArrayView1<'_, f64>,
        policy: SurfaceVelocityPolicy,
    ) -> Result<f64, FluxError> {
        self.inner.apply_dividing_surface(normal, policy)
    }
}

fn fast_pafi_config() -> PafiConfig {
    PafiConfig::default()
        .with_planes(5)
        .with_burn_in_steps(40)
        .with_sample_steps(80)
        .with_time_step(0.02)
        .with_stats(StatsConfig::default().with_min_batches(2))
        .with_seed(7)
}

#[test]
fn local_path_passes_default_locality_guard() {
    let mut engine = NativeEngine::new(
        TwoAtomTethered { sep: 4.0 },
        NativeConfig::default()
            .with_masses(Array1::from_elem(6, 1.0))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(0.1),
            ),
    )
    .expect("engine");
    let mut path = Array2::zeros((5, 6));
    for i in 0..5 {
        let t = i as f64 / 4.0;
        path[[i, 0]] = -1.0 + t;
        path[[i, 3]] = 4.0;
    }
    let profile = pafi_profile(&mut engine, path.view(), &fast_pafi_config())
        .expect("local two-atom path should pass default locality guard");
    assert!(profile.barrier.is_finite());
}

#[test]
fn long_nonlocal_path_refused_before_sampling_and_restores_engine() {
    // half_span = 1.0 -> kappa_0 = 8.0; k_B T = 1e-4 -> sigma_s = sqrt(1e-4 / 8) ~ 3.53e-3,
    // path length = 1.0 -> ratio ~ 282.8 >> default limit 64.
    let mut inner = NativeEngine::new(
        DoubleWell2D {
            half_span: 1.0,
            ky: 4.0,
            y_center: 0.0,
        },
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(1.0e-4),
            ),
    )
    .expect("engine");
    let saved_pos = Array1::from_vec(vec![0.42, -0.17]);
    inner.set_positions(saved_pos.view()).expect("set pos");
    let mut engine = CountingEngine::new(inner);

    let mut path = Array2::zeros((5, 2));
    for i in 0..5 {
        path[[i, 0]] = -1.0 + i as f64 / 4.0;
    }

    let err = pafi_profile(&mut engine, path.view(), &fast_pafi_config())
        .expect_err("path spanning ~283 thermal excursions must be refused");
    match err {
        FluxError::NonLocalPath { kind, detail } => {
            assert_eq!(kind, "path_length");
            assert!(detail.contains("thermal excursion"), "detail: {detail}");
        }
        other => panic!("expected NonLocalPath(path_length), got {other:?}"),
    }
    assert_eq!(engine.steps, 0, "refusal must occur before any MD steps");
    assert_eq!(
        engine.positions().to_owned(),
        saved_pos,
        "engine positions must be restored on refusal"
    );

    // Explicitly opting out disables the locality guard.
    let opt_out = fast_pafi_config().with_locality_guard(None);
    let profile = pafi_profile(&mut engine, path.view(), &opt_out)
        .expect("explicit opt-out should allow sampling");
    assert!(profile.barrier.is_finite());
    assert!(engine.steps > 0);
}

#[test]
fn label_permutation_refused_before_sampling_open_and_periodic() {
    let make_engine = |cell: Option<[f64; 9]>| {
        let mut inner = NativeEngine::new(
            TwoAtomTethered { sep: 4.0 },
            NativeConfig::default()
                .with_masses(Array1::from_elem(6, 1.0))
                .with_thermostat(
                    ThermostatConfig::default()
                        .with_gamma(1.5)
                        .with_temperature(0.2),
                ),
        )
        .expect("engine");
        inner.set_cell(cell).expect("set cell");
        CountingEngine::new(inner)
    };

    // Identical-mass atoms 0 and 1 swap positions between endpoints.
    let mut swapped = Array2::zeros((5, 6));
    for i in 0..5 {
        let t = i as f64 / 4.0;
        swapped[[i, 0]] = -1.0 + 5.0 * t; // -1 -> +4
        swapped[[i, 3]] = 4.0 - 5.0 * t; // +4 -> -1
    }

    // Open boundaries: refused with zero force evaluations and zero MD steps.
    let mut open_engine = make_engine(None);
    let err = pafi_profile(&mut open_engine, swapped.view(), &fast_pafi_config())
        .expect_err("permuted endpoints must be refused");
    match err {
        FluxError::NonLocalPath { kind, detail } => {
            assert_eq!(kind, "label_permutation");
            assert!(detail.contains("permuted"), "detail: {detail}");
        }
        other => panic!("expected NonLocalPath(label_permutation), got {other:?}"),
    }
    assert_eq!(open_engine.steps, 0);
    assert_eq!(open_engine.force_evals, 0);

    // Periodic cell (10x10x10): still detects permutation under minimum-image metric.
    let cell = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];
    let mut pbc_engine = make_engine(Some(cell));
    let err_pbc = pafi_profile(&mut pbc_engine, swapped.view(), &fast_pafi_config())
        .expect_err("periodic permuted endpoints must be refused");
    assert!(matches!(
        err_pbc,
        FluxError::NonLocalPath {
            kind: "label_permutation",
            ..
        }
    ));
    assert_eq!(pbc_engine.steps, 0);
    assert_eq!(pbc_engine.force_evals, 0);

    // Mid-path permutation (0 -> 1 swaps atoms, 1 -> 2 swaps back): consecutive-step guard catches it.
    let mut mid_swap = Array2::zeros((3, 6));
    mid_swap[[0, 0]] = -1.0;
    mid_swap[[0, 3]] = 4.0;
    mid_swap[[1, 0]] = 4.0;
    mid_swap[[1, 3]] = -1.0;
    mid_swap[[2, 0]] = -0.5;
    mid_swap[[2, 3]] = 4.0;
    let mut mid_engine = make_engine(None);
    let err_mid = pafi_profile(&mut mid_engine, mid_swap.view(), &fast_pafi_config())
        .expect_err("mid-path atom permutation must be refused");
    assert!(matches!(
        err_mid,
        FluxError::NonLocalPath {
            kind: "label_permutation",
            ..
        }
    ));
    assert_eq!(mid_engine.steps, 0);

    // Distinct species labels treat the two atoms as non-exchangeable, so the
    // permutation check passes on a valid local path.
    let mut distinct_engine = make_engine(None);
    let mut local = Array2::zeros((5, 6));
    for i in 0..5 {
        local[[i, 0]] = -1.0 + i as f64 / 4.0;
        local[[i, 3]] = 4.0;
    }
    let cfg = fast_pafi_config()
        .with_locality_guard(PafiLocalityGuard::default().with_species(vec![0, 1]));
    let prof = pafi_profile(&mut distinct_engine, local.view(), &cfg)
        .expect("distinct species local path should pass");
    assert!(prof.barrier.is_finite());
}

#[test]
fn in_plane_drift_refused_pre_sampling_and_post_burn_in() {
    // 1. Pre-sampling transverse-force check: anchors sit at y = 0 while the
    // transverse valley sits at y = 2.0 (stiffness ky = 8.0, kappa_0 = 8.0,
    // k_B T = 0.05 -> sigma_s = 0.079; implied drift 2.0 / 0.079 ~ 25.3 > 12).
    let inner = NativeEngine::new(
        DoubleWell2D {
            half_span: 1.0,
            ky: 8.0,
            y_center: 2.0,
        },
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(0.05),
            ),
    )
    .expect("engine");
    let mut engine = CountingEngine::new(inner);
    let mut path = Array2::zeros((5, 2));
    for i in 0..5 {
        path[[i, 0]] = -1.0 + i as f64 / 4.0;
    }

    let err_pre = pafi_profile(&mut engine, path.view(), &fast_pafi_config())
        .expect_err("large off-valley anchor force must be refused before sampling");
    match err_pre {
        FluxError::NonLocalPath { kind, detail } => {
            assert_eq!(kind, "in_plane_drift");
            assert!(detail.contains("pre-sampling"), "detail: {detail}");
        }
        other => panic!("expected NonLocalPath(in_plane_drift), got {other:?}"),
    }
    assert_eq!(
        engine.steps, 0,
        "pre-sampling drift refusal runs 0 MD steps"
    );

    // 2. Post-burn-in drift check before production sampling: soft transverse
    // well (ky = 1.0, y_center = 1.5, kappa_0 = 8.0 -> linear-response estimate
    // using kappa_0 is 1.5/8 = 0.1875 < 0.5 limit, so pre-sampling passes, but
    // dynamics relaxes toward y = 1.5 during burn-in and breaches max_in_plane_drift = 0.5
    // BEFORE production sampling runs).
    let burn_steps = 120usize;
    let sample_steps = 400usize;
    let mut soft_engine = CountingEngine::new(
        NativeEngine::new(
            DoubleWell2D {
                half_span: 1.0,
                ky: 1.0,
                y_center: 1.5,
            },
            NativeConfig::default()
                .with_masses(Array1::from_vec(vec![1.0, 1.0]))
                .with_thermostat(
                    ThermostatConfig::default()
                        .with_gamma(2.0)
                        .with_temperature(0.02),
                ),
        )
        .expect("engine"),
    );
    let cfg = fast_pafi_config()
        .with_burn_in_steps(burn_steps)
        .with_sample_steps(sample_steps)
        .with_time_step(0.05)
        .with_locality_guard(
            PafiLocalityGuard::default()
                .with_max_in_plane_drift_over_thermal(None)
                .with_max_in_plane_drift(0.5),
        );
    let err_burn = pafi_profile(&mut soft_engine, path.view(), &cfg)
        .expect_err("in-plane drift during burn-in must refuse before production");
    match err_burn {
        FluxError::NonLocalPath { kind, detail } => {
            assert_eq!(kind, "in_plane_drift");
            assert!(detail.contains("post-burn-in"), "detail: {detail}");
        }
        other => panic!("expected post-burn-in NonLocalPath(in_plane_drift), got {other:?}"),
    }
    assert_eq!(
        soft_engine.steps, burn_steps,
        "plane 0 must refuse immediately after burn-in before spending production steps"
    );
}

#[test]
fn rigid_translation_does_not_trigger_false_in_plane_drift() {
    // Translation-invariant two-atom system: center of mass diffuses freely in
    // the hyperplane, but translation_modes removes it before checking drift.
    let mut engine = NativeEngine::new(
        TwoAtomTranslationInvariant,
        NativeConfig::default()
            .with_masses(Array1::from_elem(6, 1.0))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.0)
                    .with_temperature(0.1),
            ),
    )
    .expect("engine");
    let mut path = Array2::zeros((5, 6));
    for i in 0..5 {
        let dx = -1.0 + i as f64 / 4.0;
        // Relative x separation is 2.0 + dx, centered at origin.
        path[[i, 0]] = -0.5 * (2.0 + dx);
        path[[i, 3]] = 0.5 * (2.0 + dx);
    }
    let cfg = fast_pafi_config()
        .with_burn_in_steps(100)
        .with_sample_steps(100)
        .with_time_step(0.04)
        .with_translation_invariance([true, true, true]);
    let profile = pafi_profile(&mut engine, path.view(), &cfg)
        .expect("rigid COM diffusion must not trigger in-plane drift refusal");
    assert!(profile.barrier.is_finite());
}

#[test]
fn adaptive_pafi_enforces_locality_guard_before_sampling() {
    let inner = NativeEngine::new(
        DoubleWell2D {
            half_span: 1.0,
            ky: 4.0,
            y_center: 0.0,
        },
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(1.0e-4),
            ),
    )
    .expect("engine");
    let mut engine = CountingEngine::new(inner);
    let mut path = Array2::zeros((5, 2));
    for i in 0..5 {
        path[[i, 0]] = -1.0 + i as f64 / 4.0;
    }
    let cfg = AdaptivePafiConfig::default()
        .with_base(fast_pafi_config())
        .with_max_planes(9)
        .with_max_refinements(2);
    let err = pafi_profile_adaptive(&mut engine, path.view(), &cfg)
        .expect_err("adaptive PAFI must refuse non-local path before sampling");
    assert!(matches!(
        err,
        FluxError::NonLocalPath {
            kind: "path_length",
            ..
        }
    ));
    assert_eq!(engine.steps, 0);
}

#[test]
fn invalid_locality_guard_parameters_are_rejected() {
    let mut engine = NativeEngine::new(
        DoubleWell2D {
            half_span: 1.0,
            ky: 4.0,
            y_center: 0.0,
        },
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(0.1),
            ),
    )
    .expect("engine");
    let mut path = Array2::zeros((3, 2));
    path[[0, 0]] = -1.0;
    path[[1, 0]] = -0.5;
    path[[2, 0]] = 0.0;

    let bad_len = fast_pafi_config()
        .with_locality_guard(PafiLocalityGuard::default().with_max_path_length_over_thermal(0.0));
    assert!(matches!(
        pafi_profile(&mut engine, path.view(), &bad_len),
        Err(FluxError::InvalidConfig(_))
    ));

    let bad_species_non3d =
        fast_pafi_config().with_locality_guard(PafiLocalityGuard::default().with_species(vec![0]));
    assert!(matches!(
        pafi_profile(&mut engine, path.view(), &bad_species_non3d),
        Err(FluxError::InvalidConfig(_))
    ));
}
