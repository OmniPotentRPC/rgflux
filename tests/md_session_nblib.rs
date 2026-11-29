#![cfg(feature = "rgpot-md-session")]

//! Live [`MdSessionEngine`] checks against `libnblib_engine.so`.
//!
//! Each test is `#[ignore = "needs RGFLUX_NBLIB_ENGINE"]` and reads that
//! variable for the plugin path. An `--ignored` run with the variable unset
//! fails instead of passing silently.
//!
//! Topology text follows `engines/nblib/NblibTopology.hpp` (nm, kJ/mol, amu).
//! The Euclidean unit normal along the pair separation is
//! `n = (-1, 0, 0, 1, 0, 0) / √2`, so the plane offset is
//! `c = n · x = (x₁ − x₀) / √2` in Angstrom. For equal masses `m` the
//! constraint force is `λ = √2 (dU/dr)(r_x / r)` in eV/Angstrom: the mass
//! factors cancel in `λ = −(nᵀ M⁻¹ F) / (nᵀ M⁻¹ n)`, while the plane metric
//! of point particles is the constant `Z = nᵀ M⁻¹ n = 1/m` (1/amu). At
//! vanishing temperature on the collinear axis (`r_y = r_z = 0`),
//! `⟨λ⟩ = √2 dU/dr` for the potential-shifted 12-6 form nblib evaluates
//! inside the cutoff. A plane with `r_x` inside the repulsive wall is
//! transversely unstable, so the low-temperature check starts at rest and
//! samples briefly before that mode grows.

use std::path::{Path, PathBuf};

use ndarray::Array1;
use rgflux::engine::md_session::MdSessionEngine;
use rgflux::engine::{DynamicsEngine, HyperplaneConstraint, ThermostatConfig};
use rgpot_core::md_session::{CAbiMdSession, KJ_PER_EV, MdSession};

const KB: f64 = rgflux::cu_reference::BOLTZMANN_EV_PER_K;
const MASS: f64 = 39.948;
const EPSILON_EV: f64 = 0.010_32;
const SIGMA_A: f64 = 3.4;
const CUTOFF_NM: f64 = 0.8;
const BOX_A: f64 = 200.0;
const RMIN_A: f64 = 3.816_370_964_251_868;
const BOND_K: f64 = 1000.0;
const DT: f64 = 0.001;
const DT_COLD: f64 = 0.000_1;

fn engine_path() -> PathBuf {
    match std::env::var_os("RGFLUX_NBLIB_ENGINE") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => panic!("RGFLUX_NBLIB_ENGINE is unset; point it at libnblib_engine.so"),
    }
}

fn argon_c6() -> f64 {
    4.0 * EPSILON_EV * KJ_PER_EV * (SIGMA_A * 0.1).powi(6)
}

fn argon_c12() -> f64 {
    4.0 * EPSILON_EV * KJ_PER_EV * (SIGMA_A * 0.1).powi(12)
}

fn topology(bond: bool) -> String {
    let mut text = format!(
        "nblib 1\ncutoff {CUTOFF_NM}\ncoulomb none\natomtype Ar {MASS} {} {}\nmolecule dimer 1\natom A Ar 0\natom B Ar 0\n",
        argon_c6(),
        argon_c12()
    );
    if bond {
        text.push_str(&format!("bond harmonic A B {BOND_K} {}\n", RMIN_A * 0.1));
    }
    text.push_str("end\n");
    text
}

fn shifted_lj(r_a: f64) -> (f64, f64) {
    let r = r_a * 0.1;
    let inv6 = r.powi(-6);
    let shift = argon_c6() / CUTOFF_NM.powi(6) - argon_c12() / CUTOFF_NM.powi(12);
    let u_kj = argon_c12() * inv6 * inv6 - argon_c6() * inv6 + shift;
    let dudr_kj_nm = (-12.0 * argon_c12() * inv6 * inv6 + 6.0 * argon_c6() * inv6) / r;
    (u_kj / KJ_PER_EV, dudr_kj_nm / KJ_PER_EV * 0.1)
}

fn harmonic(r_a: f64) -> (f64, f64) {
    let r_nm = r_a * 0.1;
    let r0 = RMIN_A * 0.1;
    let u_kj = 0.5 * BOND_K * (r_nm - r0).powi(2);
    let dudr_kj_nm = BOND_K * (r_nm - r0);
    (u_kj / KJ_PER_EV, dudr_kj_nm / KJ_PER_EV * 0.1)
}

fn total_pair(r_a: f64) -> (f64, f64) {
    let (u0, d0) = shifted_lj(r_a);
    let (u1, d1) = harmonic(r_a);
    (u0 + u1, d0 + d1)
}

fn separation_plane(rx_a: f64) -> HyperplaneConstraint {
    let direction = Array1::from_vec(vec![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    HyperplaneConstraint::from_direction(direction.view(), rx_a / 2.0_f64.sqrt()).expect("plane")
}

fn positions(rx_a: f64) -> Array1<f64> {
    Array1::from_vec(vec![0.0, 0.0, 0.0, rx_a, 0.0, 0.0])
}

fn open_engine(
    topology: &str,
    rx_a: f64,
    temperature: f64,
    gamma: f64,
) -> MdSessionEngine<CAbiMdSession> {
    let path = engine_path();
    let mut session =
        unsafe { CAbiMdSession::open_engine(Path::new(&path), topology.as_bytes(), None) }
            .unwrap_or_else(|err| panic!("open nblib engine: {err}"));
    let cell = [BOX_A, 0.0, 0.0, 0.0, BOX_A, 0.0, 0.0, 0.0, BOX_A];
    session
        .set_periodic_box(&cell)
        .unwrap_or_else(|err| panic!("set box: {err}"));
    session
        .set_positions(positions(rx_a).as_slice().unwrap())
        .unwrap_or_else(|err| panic!("set positions: {err}"));
    let thermostat = ThermostatConfig::default()
        .with_gamma(gamma)
        .with_temperature(temperature)
        .with_boltzmann(KB);
    MdSessionEngine::new(session, thermostat).expect("MdSessionEngine")
}

fn mean_lambda(
    topology: &str,
    rx_a: f64,
    temperature: f64,
    seed: u64,
    burn: usize,
    sample: usize,
) -> (f64, f64, Vec<f64>, f64) {
    let mut engine = open_engine(topology, rx_a, temperature, 1.0);
    let plane = separation_plane(rx_a);
    engine
        .set_constraint(Some(plane.clone()))
        .expect("constraint");
    engine.shoot_velocities(seed).expect("shoot");
    let _ = engine.run(DT, burn).expect("burn");
    let mut lambdas = Vec::with_capacity(sample);
    let mut ke_sum = 0.0;
    let mut ke_chunks = 0.0;
    let mut left = sample;
    while left > 0 {
        let n = left.min(1000);
        lambdas.extend(engine.run(DT, n).expect("sample"));
        ke_sum += engine.kinetic_energy();
        ke_chunks += 1.0;
        left -= n;
    }
    let mean = lambdas.iter().sum::<f64>() / lambdas.len() as f64;
    let residual = plane
        .signed_distance(engine.positions())
        .expect("residual")
        .abs();
    (
        mean,
        residual,
        engine.metrics().to_vec(),
        ke_sum / ke_chunks,
    )
}

/// Quadrature of `λ = √2 (dU/dr)(r_x/r)` over the in-plane `(r_y, r_z)`.
fn quadrature_lambda(rx_a: f64, temperature: f64) -> f64 {
    let beta = 1.0 / (KB * temperature);
    let r_max = 4.0;
    let n = 800;
    let dr = r_max / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let rho = (i as f64 + 0.5) * dr;
        let r = (rx_a * rx_a + rho * rho).sqrt();
        let (u, du) = total_pair(r);
        let weight = 2.0 * std::f64::consts::PI * rho * dr * (-beta * u).exp();
        let lambda = 2.0_f64.sqrt() * du * (rx_a / r);
        num += lambda * weight;
        den += weight;
    }
    num / den
}

fn seed_stats(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn assert_constant_metric(metrics: &[f64]) {
    let z0 = metrics[0];
    assert!(
        metrics
            .iter()
            .all(|z| (z - z0).abs() <= 1e-12 * z0.abs().max(1.0)),
        "metric not constant: {metrics:?}"
    );
    assert!((z0 - 1.0 / MASS).abs() <= 1e-12, "metric {z0} != 1/m");
}

#[test]
#[ignore = "needs RGFLUX_NBLIB_ENGINE"]
fn low_temperature_multiplier_matches_shifted_lj_derivative() {
    let topo = topology(false);
    let cases = [
        ("repulsive", 3.0_f64),
        ("near_minimum", RMIN_A),
        ("attractive", 4.5),
    ];
    for (label, rx) in cases {
        let (_, du) = shifted_lj(rx);
        let expected = 2.0_f64.sqrt() * du;
        let mut engine = open_engine(&topo, rx, 1e-6, 10.0);
        let plane = separation_plane(rx);
        engine
            .set_constraint(Some(plane.clone()))
            .expect("constraint");
        engine
            .set_velocities(Array1::zeros(6).view())
            .expect("rest");
        let lambdas = engine.run(DT_COLD, 1000).expect("sample");
        let mean = lambdas.iter().sum::<f64>() / lambdas.len() as f64;
        let residual = plane
            .signed_distance(engine.positions())
            .expect("residual")
            .abs();
        let tol = 1e-8_f64.max(1e-6 * expected.abs());
        assert!(
            (mean - expected).abs() <= tol,
            "{label}: mean {mean} expected {expected} tol {tol}"
        );
        assert!(residual < 1e-9, "{label}: residual {residual}");
        assert_constant_metric(engine.metrics());
        println!("{label}: mean={mean:.8e} expected={expected:.8e} residual={residual:.3e}");
    }
}

#[test]
#[ignore = "needs RGFLUX_NBLIB_ENGINE"]
fn harmonic_confined_pair_matches_in_plane_quadrature() {
    let topo = topology(true);
    let rx = 4.2;
    let temperature = 120.0;
    let expected = quadrature_lambda(rx, temperature);
    let seeds: [u64; 8] = [11, 13, 17, 19, 23, 29, 31, 37];
    let mut means = Vec::with_capacity(seeds.len());
    let mut residuals = Vec::with_capacity(seeds.len());
    let mut temperatures = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let (mean, residual, metrics, ke) =
            mean_lambda(&topo, rx, temperature, seed, 50_000, 400_000);
        means.push(mean);
        residuals.push(residual);
        temperatures.push(2.0 * ke / (5.0 * KB));
        assert_constant_metric(&metrics);
    }
    let (mean, se) = seed_stats(&means);
    assert!(
        se < 0.05 * expected.abs(),
        "standard error {se} is above 5% of {expected}"
    );
    assert!(
        (mean - expected).abs() <= 4.0 * se,
        "mean {mean} expected {expected} se {se}"
    );
    for residual in &residuals {
        assert!(*residual < 1e-9, "residual {residual}");
    }
    let (t_mean, t_se) = seed_stats(&temperatures);
    assert!(
        (t_mean - temperature).abs() <= 4.0 * t_se,
        "kinetic temperature {t_mean} ± {t_se} vs {temperature}"
    );
    println!(
        "harmonic: mean={mean:.8e} expected={expected:.8e} se={se:.8e} T={t_mean:.4}±{t_se:.4}"
    );
}

#[test]
#[ignore = "needs RGFLUX_NBLIB_ENGINE"]
fn plane_residual_temperature_and_metric_hold() {
    let topo = topology(true);
    let rx = 4.2;
    let temperature = 120.0;
    let seeds: [u64; 6] = [41, 43, 47, 53, 59, 61];
    let mut residuals = Vec::new();
    let mut temperatures = Vec::new();
    for seed in seeds {
        let (_mean, residual, metrics, ke) =
            mean_lambda(&topo, rx, temperature, seed, 20_000, 100_000);
        residuals.push(residual);
        temperatures.push(2.0 * ke / (5.0 * KB));
        assert_constant_metric(&metrics);
    }
    for residual in &residuals {
        assert!(*residual < 1e-9, "residual {residual}");
    }
    let (t_mean, t_se) = seed_stats(&temperatures);
    assert!(
        (t_mean - temperature).abs() <= 4.0 * t_se,
        "kinetic temperature {t_mean} ± {t_se} vs {temperature}"
    );
    println!(
        "diagnostics: residual_max={:.3e} T={t_mean:.4}±{t_se:.4}",
        residuals.iter().cloned().fold(0.0_f64, f64::max)
    );
}
