//! Compile and execute the worked examples from `docs/orgmode/getting-started.org`
//! and `docs/orgmode/howto.org`, and verify that the `.org` source blocks stay in sync.

use ndarray::{Array1, Array2, ArrayView1};
use rgflux::FluxError;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{DynamicsEngine, EindirSurface, HyperplaneConstraint, ThermostatConfig};
use rgflux::ffs::{FfsConfig, forward_flux_rate};
use rgflux::hyperplane::{HyperplaneConfig, sample_hyperplane};
use rgflux::kappa::bennett_chandler::{
    BennettChandlerConfig, ReactiveTrajectory, ShootingConfig, Side, estimate_bennett_chandler,
    shoot_bennett_chandler,
};
use rgflux::kappa::{KappaConfig, kramers_transmission_coefficient};
use rgflux::opes::{OpesMultithermal, OpesMultithermalConfig};
use rgflux::pafi::{PafiConfig, pafi_profile};
use rgflux::stats::StatsConfig;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn extract_rust_blocks(org_source: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current: Option<Vec<&str>> = None;
    for line in org_source.lines() {
        if line.trim() == "#+begin_src rust" {
            current = Some(Vec::new());
        } else if line.trim() == "#+end_src" {
            if let Some(lines) = current.take() {
                blocks.push(lines.join("\n"));
            }
        } else if let Some(lines) = &mut current {
            lines.push(line);
        }
    }
    blocks
}

#[test]
fn org_guide_rust_blocks_compile_and_run() {
    let getting_started = include_str!("../docs/orgmode/getting-started.org");
    let gs_blocks = extract_rust_blocks(getting_started);
    assert_eq!(gs_blocks.len(), 2, "getting-started.org has 2 Rust blocks");
    run_extracted_blocks("getting_started", &gs_blocks);

    let howto = include_str!("../docs/orgmode/howto.org");
    let howto_blocks = extract_rust_blocks(howto);
    assert_eq!(howto_blocks.len(), 17, "howto.org has 17 Rust blocks");
    run_extracted_blocks("howto", &howto_blocks);
}

fn run_extracted_blocks(label: &str, blocks: &[String]) {
    for block in blocks {
        assert!(
            block.contains("fn main() -> Result<(), rgflux::FluxError>"),
            "missing `main` in extracted {label} block:\n{block}"
        );
    }
    let sandbox = make_sandbox_dir(label);
    write_sandbox_manifest(&sandbox);
    copy_local_cargo_config(&sandbox);
    let bins_dir = sandbox.join("src").join("bin");
    fs::create_dir_all(&bins_dir).expect("create bin directory");
    for (index, block) in blocks.iter().enumerate() {
        let file = bins_dir.join(format!("block_{index}.rs"));
        fs::write(file, block).expect("write extracted Rust block");
    }
    for (index, _) in blocks.iter().enumerate() {
        let output = Command::new("cargo")
            .arg("run")
            .arg("--quiet")
            .arg("--bin")
            .arg(format!("block_{index}"))
            .current_dir(&sandbox)
            .env(
                "CARGO_TARGET_DIR",
                Path::new(env!("CARGO_MANIFEST_DIR")).join("target/doc_examples"),
            )
            .output()
            .expect("run extracted Rust block");
        assert!(
            output.status.success(),
            "{label} block {index} failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    fs::remove_dir_all(&sandbox).expect("remove sandbox");
}

fn make_sandbox_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("rgflux_doc_examples_{label}_{nanos}"))
}

/// The `name = ...` line of this crate's own manifest. The sandbox takes
/// `rgsaddle` and `rgmin` from the same source as `rgflux`, so Cargo builds
/// one copy of each and the examples exchange one `PointSurface` trait. In a
/// published package `Cargo.toml` holds a table per dependency, and
/// `Cargo.toml.orig` the manifest as it was written.
fn own_dependency_line(name: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(root.join("Cargo.toml.orig"))
        .or_else(|_| fs::read_to_string(root.join("Cargo.toml")))
        .expect("read the manifest");
    let prefix = format!("{name} = ");
    manifest
        .lines()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("Cargo.toml has no `{name}` dependency line"))
        .to_owned()
}

/// Closest Cargo config at `start` or in a parent directory.
///
/// Cargo reads `.cargo/config.toml` from the manifest directory and from
/// every parent. The extracted examples build under the system temp
/// directory, so a config that sits outside this worktree is invisible to
/// them unless it is copied.
fn cargo_config_above(start: &Path) -> Option<PathBuf> {
    let mut dir = start.to_path_buf();
    loop {
        let candidate = dir.join(".cargo").join("config.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// The config that resolved `eindir-sample` for this build.
///
/// A file in the worktree wins. Otherwise the nearest parent config is
/// used, and then `$CARGO_HOME/config.toml`.
fn local_cargo_config() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(found) = cargo_config_above(manifest) {
        return Some(found);
    }
    let home = std::env::var_os("CARGO_HOME")?;
    let candidate = PathBuf::from(home).join("config.toml");
    candidate.is_file().then_some(candidate)
}

/// The extracted examples build outside this worktree, so they need the
/// same `[patch.crates-io]` the library build used.
fn copy_local_cargo_config(sandbox: &Path) {
    let Some(config) = local_cargo_config() else {
        return;
    };
    let dest = sandbox.join(".cargo");
    fs::create_dir_all(&dest).expect("sandbox cargo config");
    fs::copy(&config, dest.join("config.toml")).expect("copy cargo config");
}

#[test]
fn the_nearest_ancestor_cargo_config_is_found() {
    let root = std::env::temp_dir().join(format!(
        "rgflux_cargo_config_{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    let project = root.join("proj");
    let nested = project.join("crate");
    fs::create_dir_all(nested.join("src")).expect("nested dir");
    fs::create_dir_all(project.join(".cargo")).expect("parent config dir");
    let parent = project.join(".cargo").join("config.toml");
    fs::write(&parent, "[patch.crates-io]\n").expect("parent config");
    assert_eq!(cargo_config_above(&nested), Some(parent.clone()));
    fs::create_dir_all(nested.join(".cargo")).expect("near config dir");
    let near = nested.join(".cargo").join("config.toml");
    fs::write(&near, "closer\n").expect("near config");
    assert_eq!(cargo_config_above(&nested), Some(near));
    fs::remove_dir_all(&root).expect("remove temp config tree");
}

fn write_sandbox_manifest(sandbox: &Path) {
    fs::create_dir_all(sandbox).expect("create sandbox");
    let manifest = format!(
        r#"[package]
name = "rgflux-doc-examples"
version = "0.0.0"
edition = "2024"

[dependencies]
ndarray = "0.17"
{rgsaddle}
{rgmin}
rgflux = {{ path = "{root}" }}
"#,
        rgsaddle = own_dependency_line("rgsaddle"),
        rgmin = own_dependency_line("rgmin"),
        root = env!("CARGO_MANIFEST_DIR")
    );
    fs::write(sandbox.join("Cargo.toml"), manifest).expect("write sandbox manifest");
}

#[test]
fn reference_pafi_defaults_match_the_code() {
    let reference = include_str!("../docs/orgmode/reference.org");
    let defaults = PafiConfig::default();
    let pafi_rows = extract_pafi_reference_rows(reference);
    assert_eq!(pafi_rows.len(), 11, "expected all PAFI rows to be present");
    assert_row_contains(
        &pafi_rows,
        "=planes=",
        format!("=usize= | ={}=", defaults.planes).as_str(),
    );
    assert_row_contains(
        &pafi_rows,
        "=burn_in_steps=",
        format!("=usize= | ={}=", defaults.burn_in_steps).as_str(),
    );
    assert_row_contains(&pafi_rows, "=sample_steps=", "=usize= | =4_000=");
    assert_row_contains(
        &pafi_rows,
        "=time_step=",
        format!("=f64= | ={}=", defaults.time_step).as_str(),
    );
    assert_row_contains(&pafi_rows, "=target_error=", "=Option<f64>= | =None=");
    assert_row_contains(
        &pafi_rows,
        "=max_rounds=",
        format!("=usize= | ={}=", defaults.max_rounds).as_str(),
    );
    assert_row_contains(
        &pafi_rows,
        "=zero_temperature_tol=",
        "=Option<f64>= | =None=",
    );
    assert_row_contains(&pafi_rows, "=zero_temperature_tol=", "\\approx");
    assert_row_contains(
        &pafi_rows,
        "=seed=",
        format!("=u64= | ={}=", defaults.seed).as_str(),
    );
    assert_row_contains(
        &pafi_rows,
        "=stats=",
        "=StatsConfig= | =StatsConfig::default()=",
    );
    assert_row_contains(
        &pafi_rows,
        "=translation_invariance=",
        "=Option<[bool; 3]>= | =None=",
    );
    assert!(defaults.translation_invariance.is_none());
    let guard = defaults.locality_guard.expect("the guard is on");
    assert_eq!(guard.max_in_plane_drift, None);
    assert_eq!(guard.species, None);
    for fragment in [
        "=Option<PafiLocalityGuard>= | =Some(PafiLocalityGuard::default())=".to_string(),
        format!(
            "=max_path_length_over_thermal= ({})",
            guard.max_path_length_over_thermal.expect("a length limit")
        ),
        format!(
            "=max_in_plane_drift_over_thermal= ({})",
            guard
                .max_in_plane_drift_over_thermal
                .expect("a drift limit")
        ),
        "=max_in_plane_drift= (=None=)".to_string(),
        format!(
            "=check_label_permutation= (={}=)",
            guard.check_label_permutation
        ),
        "=species= (=None= groups by mass)".to_string(),
    ] {
        assert_row_contains(&pafi_rows, "| =locality_guard= |", &fragment);
    }
    assert_eq!(defaults.sample_steps, 4_000);
    assert!(defaults.target_error.is_none());
    assert!(defaults.zero_temperature_tol.is_none());
    let (documented, unit) = documented_approximate_value(&pafi_rows, "=zero_temperature_tol=");
    let intervals = (defaults.planes - 1) as f64;
    let nine_plane_effective =
        2.0 * (std::f64::consts::PI * std::f64::consts::PI / 12.0) / (intervals * intervals);
    let difference = (nine_plane_effective - documented).abs();
    assert!(
        difference <= 0.5 * unit,
        "documented zero_temperature_tol {documented} differs from {nine_plane_effective} by {difference}"
    );
}

fn documented_approximate_value(rows: &[String], field: &str) -> (f64, f64) {
    let row = rows
        .iter()
        .find(|row| row.contains(field))
        .unwrap_or_else(|| panic!("missing row for {field}"));
    let marker = "\\approx ";
    let rest = row
        .split_once(marker)
        .unwrap_or_else(|| panic!("row for {field} has no `{marker}`:\n{row}"))
        .1;
    let numeric: String = rest
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || *ch == '.')
        .collect();
    let value: f64 = numeric
        .parse()
        .unwrap_or_else(|_| panic!("row for {field} has unparseable `{numeric}`:\n{row}"));
    let decimals = numeric.split('.').nth(1).map(str::len).unwrap_or(0);
    let unit = 10_f64.powi(-(decimals as i32));
    (value, unit)
}

#[test]
fn reference_pafi_row_drop_is_detected() {
    let reference = include_str!("../docs/orgmode/reference.org");
    let dropped = reference
        .lines()
        .filter(|line| !line.contains("| =target_error= |"))
        .collect::<Vec<_>>()
        .join("\n");
    let rows = extract_pafi_reference_rows(&dropped);
    assert_eq!(rows.len(), 10);
}

#[test]
fn reference_kappa_and_shooting_defaults_match_the_code() {
    let reference = include_str!("../docs/orgmode/reference.org");
    let kappa_defaults = KappaConfig::default();
    let shooting_defaults = ShootingConfig::default();
    let kappa_rows = extract_section_rows(reference, "** =kappa::KappaConfig=");
    assert_eq!(kappa_rows.len(), 4, "expected all KappaConfig rows");
    assert_row_contains(
        &kappa_rows,
        "=commit_checkpoints=",
        format!("=usize= | ={}=", kappa_defaults.commit_checkpoints).as_str(),
    );
    assert_row_contains(&kappa_rows, "=commitment_distance=", "=f64= | =0.0=");
    assert_eq!(kappa_defaults.commitment_distance, 0.0);
    assert_row_contains(
        &kappa_rows,
        "=quench_force_tol=",
        format!("=f64= | ={}=", kappa_defaults.quench_force_tol).as_str(),
    );
    assert_row_contains(&kappa_rows, "=quench_max_steps=", "=usize= | =2_000=");

    let bc_rows = extract_section_rows(
        reference,
        "** Bennett-Chandler and shooting configuration (=BennettChandlerConfig=, =ShootingConfig=)",
    );
    assert_eq!(
        bc_rows.len(),
        9,
        "expected all BennettChandlerConfig and ShootingConfig rows"
    );
    assert_row_contains(
        &bc_rows,
        "| =ShootingConfig= | =steps= |",
        format!("=usize= | ={}=", shooting_defaults.steps).as_str(),
    );
    assert_row_contains(
        &bc_rows,
        "| =ShootingConfig= | =kappa= |",
        "=KappaConfig= | =KappaConfig::default()=",
    );
    assert_eq!(shooting_defaults.kappa, kappa_defaults);
}

fn extract_pafi_reference_rows(reference: &str) -> Vec<String> {
    extract_section_rows(reference, "** =pafi::PafiConfig=")
}

fn extract_section_rows(reference: &str, heading: &str) -> Vec<String> {
    let mut rows = Vec::new();
    let mut in_section = false;
    for line in reference.lines() {
        if line.trim() == heading {
            in_section = true;
            continue;
        }
        if in_section && line.starts_with("** ") {
            break;
        }
        if in_section && line.starts_with("| =") {
            rows.push(line.to_string());
        }
    }
    rows
}

fn assert_row_contains(rows: &[String], field: &str, fragment: &str) {
    let row = rows
        .iter()
        .find(|row| row.contains(field))
        .unwrap_or_else(|| panic!("missing row for {field}"));
    assert!(
        row.contains(fragment),
        "row for {field} lacks expected fragment `{fragment}`:\n{row}"
    );
}

fn org_line_starting_with<'a>(source: &'a str, prefix: &str) -> &'a str {
    let mut matches = source.lines().filter(|line| line.starts_with(prefix));
    let line = matches
        .next()
        .unwrap_or_else(|| panic!("no line starts with `{prefix}`"));
    assert!(
        matches.next().is_none(),
        "several lines start with `{prefix}`"
    );
    line
}

#[test]
fn howto_opes_restart_gives_delta_f_and_rct_in_energy_units() -> Result<(), FluxError> {
    let howto = include_str!("../docs/orgmode/howto.org");
    let line = org_line_starting_with(howto, "- \\(\\Delta F\\) and =rct= are free energies");
    assert!(
        !line.contains("in units of \\(k_{\\mathrm{B}}\\)"),
        "Delta F and rct are energies, not multiples of k_B:\n{line}"
    );
    assert!(line.contains("energy units"), "{line}");

    // Scaling U and k_B together scales Delta F and rct by the same factor.
    let observe = |scale: f64| -> Result<(Vec<f64>, f64), FluxError> {
        let thermostat = ThermostatConfig::default()
            .with_boltzmann(scale)
            .with_temperature(0.8);
        let config = OpesMultithermalConfig::range(0.5, 2.0)
            .with_temp_steps(4)
            .with_pace(1)
            .with_observation_steps(2);
        let mut bias = OpesMultithermal::new(config, &thermostat)?;
        for (step, u) in [0.4, 0.1, 0.7, 0.3, 0.9].into_iter().enumerate() {
            bias.update(step as u64, scale * u)?;
        }
        Ok((bias.delta_f().to_vec(), bias.rct()))
    };
    let (delta_f, rct) = observe(1.0)?;
    let (scaled_delta_f, scaled_rct) = observe(4.0)?;
    assert!(rct != 0.0);
    assert!((scaled_rct - 4.0 * rct).abs() <= 1e-12);
    for (scaled, base) in scaled_delta_f.iter().zip(&delta_f) {
        assert!(
            (scaled - 4.0 * base).abs() <= 1e-12,
            "{scaled} vs 4 * {base}"
        );
    }
    Ok(())
}

#[test]
fn explanation_opes_automatic_ladder_documents_equal_range_ends() -> Result<(), FluxError> {
    let explanation = include_str!("../docs/orgmode/explanation.org");
    let row = org_line_starting_with(explanation, "| =temp_steps = None= |");
    assert!(
        row.contains("\\(T_{\\min} = T_{\\max}\\)") && row.contains("single temperature"),
        "the automatic ladder row must state that equal ends give one temperature:\n{row}"
    );

    let thermostat = ThermostatConfig::default().with_temperature(0.8);
    let config = OpesMultithermalConfig::range(1.2, 1.2)
        .with_pace(1)
        .with_observation_steps(2);
    let mut bias = OpesMultithermal::new(config, &thermostat)?;
    for (step, u) in [0.4, 0.1, 0.7].into_iter().enumerate() {
        bias.update(step as u64, u)?;
    }
    assert!(bias.is_initialized());
    assert_eq!(bias.temperatures().len(), 1);
    Ok(())
}

#[test]
fn getting_started_bennett_chandler_example_runs() -> Result<(), FluxError> {
    let trajectories = vec![
        ReactiveTrajectory::new(1.2, vec![Side::Product; 16])?,
        ReactiveTrajectory::new(-0.9, vec![Side::Reactant; 16])?,
        ReactiveTrajectory::new(0.8, vec![Side::Product; 16])?,
    ];
    let estimate = estimate_bennett_chandler(&trajectories, &BennettChandlerConfig::default())?;
    assert_eq!(estimate.plateau, 1.0);
    assert_eq!(estimate.standard_error, 0.0);
    assert!(estimate.stationarity.is_stationary);
    Ok(())
}

#[test]
fn howto_hyperplane_sampling_example_runs() -> Result<(), FluxError> {
    struct DoubleWell2D;

    impl rgsaddle::PointSurface for DoubleWell2D {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
            let (x, y) = (r[0], r[1]);
            let well = x * x - 1.0;
            Ok((
                0.25 * well * well + 0.5 * y * y,
                Array1::from_vec(vec![x * well, y]),
            ))
        }
    }

    let mut engine = NativeEngine::new(
        DoubleWell2D,
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.0)
                    .with_temperature(0.2),
            )
            .with_seed(11),
    )?;
    engine.set_positions(Array1::from_vec(vec![-0.3, 0.0]).view())?;

    let plane =
        HyperplaneConstraint::from_direction(Array1::from_vec(vec![1.0, 0.0]).view(), -0.3)?;
    let cfg = HyperplaneConfig::default()
        .with_burn_in_steps(100)
        .with_sample_steps(400)
        .with_retention_stride(20)
        .with_time_step(0.01)
        .with_seed(11);

    let sample = sample_hyperplane(&mut engine, &plane, &cfg)?;
    assert!(sample.mean_force.is_finite());
    assert!(sample.standard_error >= 0.0);
    assert_eq!(sample.configurations.dim(), (20, 2));
    assert!(engine.constraint().is_none());
    Ok(())
}

#[test]
fn howto_ffs_example_runs() -> Result<(), FluxError> {
    struct QuarticDoubleWell1D;

    impl rgsaddle::PointSurface for QuarticDoubleWell1D {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
            let dx = x[0] * x[0] - 1.0;
            Ok((dx * dx, Array1::from_vec(vec![4.0 * x[0] * dx])))
        }
    }

    let cfg = NativeConfig::default()
        .with_masses(Array1::from_vec(vec![1.0]))
        .with_thermostat(
            ThermostatConfig::default()
                .with_gamma(2.0)
                .with_temperature(0.9),
        )
        .with_seed(11);
    let mut engine = NativeEngine::new(QuarticDoubleWell1D, cfg)?;
    engine.set_positions(Array1::from_vec(vec![-1.0]).view())?;
    engine.shoot_velocities(11)?;

    let ffs_cfg = FfsConfig::default()
        .with_interfaces(vec![-0.8, -0.4, -0.1, 0.2])
        .with_points_per_interface(16)
        .with_trials_per_interface(64)
        .with_max_trial_steps(3_000)
        .with_max_flux_steps(400_000)
        .with_burn_in_steps(50)
        .with_time_step(0.01)
        .with_seed(11);

    let est = forward_flux_rate(&mut engine, |x| x[0], &ffs_cfg)?;
    assert!(est.initial_flux > 0.0);
    assert_eq!(est.interface_probabilities.len(), 3);
    assert!(est.rate > 0.0 && est.standard_error > 0.0);
    assert_eq!(engine.positions()[0], -1.0);
    Ok(())
}

#[test]
fn howto_pafi_widening_well_example_runs() -> Result<(), FluxError> {
    struct WideningWell2D;

    impl rgsaddle::PointSurface for WideningWell2D {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
            let (x, y) = (r[0], r[1]);
            let well = 1.0 - x * x;
            let k = 1.5 + 0.5 * x;
            Ok((
                well * well + 0.5 * k * y * y,
                Array1::from_vec(vec![-4.0 * x * well + 0.25 * y * y, k * y]),
            ))
        }
    }

    let temperature = 0.2;
    let mut engine = NativeEngine::new(
        WideningWell2D,
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(1.5)
                    .with_temperature(temperature),
            )
            .with_seed(19),
    )?;

    let config = PafiConfig::default()
        .with_planes(33)
        .with_burn_in_steps(500)
        .with_sample_steps(8_000)
        .with_stats(StatsConfig::default().with_min_batches(4))
        .with_seed(19);
    let images = 5;
    let mut path = Array2::<f64>::zeros((images, 2));
    for k in 0..images {
        path[[k, 0]] = -1.0 + (k as f64) / ((images - 1) as f64);
    }

    let profile = pafi_profile(&mut engine, path.view(), &config)?;
    assert_eq!(profile.arc_lengths.len(), config.planes);
    assert_eq!(profile.free_energy[0], 0.0);
    assert_eq!(profile.dividing_index, config.planes - 1);

    let analytic = 1.0 + 0.5 * temperature * 1.5_f64.ln();
    assert!(profile.barrier_error > 0.0);
    assert!((profile.barrier - analytic).abs() < 5.0 * profile.barrier_error);
    assert!(
        profile.normalized_rate.is_some_and(|rate| rate > 0.0)
            && profile
                .normalized_rate_error
                .is_some_and(|error| error > 0.0)
    );
    Ok(())
}

#[test]
fn howto_bennett_chandler_shooting_example_runs() -> Result<(), FluxError> {
    struct SeparableDoubleWell2D;

    impl rgsaddle::PointSurface for SeparableDoubleWell2D {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), rgsaddle::SaddleError> {
            let (x, y) = (r[0], r[1]);
            let dx = x * x - 1.0;
            Ok((
                dx * dx + y * y,
                Array1::from_vec(vec![4.0 * x * dx, 2.0 * y]),
            ))
        }
    }

    let gamma = 6.0;
    let omega_b = 2.0;
    let kramers = kramers_transmission_coefficient(gamma, omega_b)?;

    let dividing_surface = HyperplaneConstraint::new(Array1::from_vec(vec![1.0, 0.0]), 0.0)?;
    let mut engine = NativeEngine::new(
        SeparableDoubleWell2D,
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 1.0]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_gamma(gamma)
                    .with_temperature(0.08),
            )
            .with_seed(42),
    )?;

    let surface_sample = sample_hyperplane(
        &mut engine,
        &dividing_surface,
        &HyperplaneConfig::default()
            .with_burn_in_steps(100)
            .with_sample_steps(400)
            .with_retention_stride(10)
            .with_time_step(0.02)
            .with_seed(42),
    )?;

    let shoot_cfg = ShootingConfig::default()
        .with_steps(120)
        .with_time_step(0.05)
        .with_antithetic(true)
        .with_kappa(
            KappaConfig::default()
                .with_commit_checkpoints(64)
                .with_commitment_distance(0.25),
        )
        .with_seed(99);
    let bc = shoot_bennett_chandler(
        &mut engine,
        &dividing_surface,
        surface_sample.configurations.view(),
        &shoot_cfg,
    )?;

    assert!(bc.plateau > 0.0 && bc.standard_error > 0.0);
    assert!(kramers > 0.3 && kramers < 0.31);
    Ok(())
}

#[test]
fn howto_eindir_surface_example_runs() -> Result<(), FluxError> {
    let oracle = rgmin::Oracle::unbounded(2, |x| {
        let energy = 0.5 * (x[0] * x[0] + 4.0 * x[1] * x[1]);
        let grad = Array1::from_vec(vec![x[0], 4.0 * x[1]]);
        (energy, grad)
    });
    let surface = EindirSurface::new(oracle);
    let mut engine = NativeEngine::new(
        surface,
        NativeConfig::default()
            .with_masses(Array1::from_vec(vec![1.0, 2.0]))
            .with_seed(7),
    )?;
    engine.shoot_velocities(7)?;
    let report = engine.step(0.01)?;
    assert!(report.potential_energy.is_finite() && report.kinetic_energy.is_finite());
    Ok(())
}
