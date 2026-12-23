//! The lattice of copper at constant pressure, and the comparison of a
//! vacancy rate with Table II of Daw and Chandross, Phys. Rev. Materials 5,
//! 043603 (2021), doi:10.1103/PhysRevMaterials.5.043603.
//!
//! The crystal has the EAM1 functions of Mishin et al., Phys. Rev. B 63,
//! 224106 (2001), doi:10.1103/PhysRevB.63.224106. Their evaluation here also
//! returns the stress of the virial. The driver never sees it, because a
//! `ForceSurface` has energies and forces alone, so the virial is an
//! independent value for the pressure the driver takes from energies.
//!
//! The constants named `LAMMPS` come from runs of LAMMPS (22 July 2025) with
//! the published tables `Cu_mishin1.eam.alloy` and `Cu_u3.eam`: velocity
//! Verlet at 1 fs, `fix nph iso` and `fix langevin` with time constants of
//! 1 ps, mass 63.546, 20 ps of equilibration and 300 ps of production.
//! Value and standard error are those of twelve seeds. The mean pressures
//! are zero within 1 bar.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, ArrayView1};
use rayon::prelude::*;
use rgflux::FluxError;
use rgflux::cu_reference::{
    BOLTZMANN_EV_PER_K, NptLatticeRecord, cu_vacancy_comparison, run_npt_lattice,
};
use rgflux::engine::ForceSurface;
use rgflux::npt::{NptBarostat, NptConfig, npt_lattice};
use rgsaddle::Cell;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/mishin_copper.rs"
));
use mishin_copper::{eam_eval_fast, fcc, measured_lattice};

/// Temperature in K, lattice constant and standard error in Å of 256 atoms
/// with `Cu_mishin1.eam.alloy`.
const LAMMPS_MISHIN_256: (f64, f64, f64) = (600.0, 3.650451, 0.000041);

/// The same of 864 atoms.
const LAMMPS_MISHIN_864: [(f64, f64, f64); 5] = [
    (300.0, 3.631847, 0.000010),
    (400.0, 3.637848, 0.000012),
    (500.0, 3.644080, 0.000014),
    (600.0, 3.650546, 0.000019),
    (700.0, 3.657306, 0.000023),
];

/// Its lattice constant where the energy of the crystal is stationary.
const LAMMPS_MISHIN_AT_REST: f64 = 3.614925066;

fn matrix(cell: Option<&[f64; 9]>) -> [[f64; 3]; 3] {
    let h = cell.expect("the driver passes a periodic cell");
    [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]]
}

struct Mishin;

impl ForceSurface for Mishin {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        let (energy, gradient, _) = eam_eval_fast(positions, matrix(cell));
        Ok((energy, -gradient))
    }
}

/// 32 atoms on springs to the sites `L s` of an fcc crystal, in a box with
/// an elastic volume: `E = k Σ |x − L s|² / 2 + B (V − V₀)² / (2 V₀)`.
struct Springs {
    spring: f64,
    bulk_modulus: f64,
}

impl Springs {
    const REPEATS: usize = 2;
    const LATTICE: f64 = 3.65;

    fn volume() -> f64 {
        (Self::REPEATS as f64 * Self::LATTICE).powi(3)
    }

    /// Mean lattice constant at the pressure `pressure`. The sites scale
    /// with the cell, so the integral over the atoms does not depend on the
    /// volume. The volume is then Gaussian with mean `V₀ (1 − P / B)` and
    /// variance `kT V₀ / B`, and its cube root has the mean below up to a
    /// relative error of order `(kT / (B V₀))²`, 3e-9 here.
    fn mean_lattice(&self, thermal: f64, pressure: f64) -> f64 {
        let mean = Self::volume() * (1.0 - pressure / self.bulk_modulus);
        let variance = thermal * Self::volume() / self.bulk_modulus;
        mean.cbrt() * (1.0 - variance / (9.0 * mean * mean)) / Self::REPEATS as f64
    }
}

impl ForceSurface for Springs {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        let edge = matrix(cell)[0][0];
        let (sites, _) = fcc(Self::REPEATS, edge / Self::REPEATS as f64);
        if positions.len() != sites.len() {
            return Err(FluxError::Shape {
                expected: sites.len(),
                got: positions.len(),
                context: "springs",
            });
        }
        let offsets = &positions - &sites;
        let strain = edge.powi(3) / Self::volume() - 1.0;
        let energy = 0.5 * self.spring * offsets.dot(&offsets)
            + 0.5 * self.bulk_modulus * Self::volume() * strain * strain;
        Ok((energy, offsets * -self.spring))
    }
}

/// Stiff springs, with the compressibility the barostat assumes by default.
const SPRINGS: Springs = Springs {
    spring: 3.0,
    bulk_modulus: 0.87,
};

/// Counts the evaluations of a surface and fails at one of them.
struct Counted<S> {
    surface: S,
    calls: AtomicUsize,
    fail_at: usize,
}

impl<S: ForceSurface> Counted<S> {
    fn new(surface: S, fail_at: usize) -> Self {
        Self {
            surface,
            calls: AtomicUsize::new(0),
            fail_at,
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl<S: ForceSurface> ForceSurface for Counted<S> {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        if self.calls.fetch_add(1, Ordering::Relaxed) == self.fail_at {
            return Err(FluxError::NonFinite("the counted surface"));
        }
        self.surface.energy_and_forces(positions, cell)
    }
}

fn run_of(repeats: usize, equilibration: usize, steps: usize) -> NptConfig {
    NptConfig::default()
        .with_repeats(repeats)
        .with_equilibration_steps(equilibration)
        .with_steps(steps)
        .with_maximum_steps(steps)
        .with_block_steps((steps - equilibration) / 2)
}

/// One record per seed, `1..=seeds`.
fn records<S: ForceSurface>(
    surface: impl Fn() -> S + Sync,
    temperature_k: f64,
    config: NptConfig,
    seeds: u64,
) -> Vec<NptLatticeRecord> {
    (1..=seeds)
        .into_par_iter()
        .map(|seed| {
            run_npt_lattice(&surface(), temperature_k, config.with_seed(seed)).expect("record")
        })
        .collect()
}

/// Mean of independent values and its standard error from their scatter.
fn mean_and_error(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let spread = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    (mean, (spread / (n * (n - 1.0))).sqrt())
}

fn lattices(records: &[NptLatticeRecord]) -> Vec<f64> {
    records
        .iter()
        .map(NptLatticeRecord::lattice_angstrom)
        .collect()
}

#[test]
fn the_run_starts_at_the_root_of_the_virial() {
    let repeats = 4;
    let record = run_npt_lattice(&Mishin, 300.0, run_of(repeats, 0, 2)).expect("record");
    let at_rest = record.static_lattice_angstrom();

    let tension = |lattice: f64| -> Result<f64, FluxError> {
        let (positions, cell) = fcc(repeats, lattice);
        let (_, _, stress) = eam_eval_fast(positions.view(), cell);
        Ok((stress[0][0] + stress[1][1] + stress[2][2]) / 3.0)
    };
    let root = rgmin::root::bisect(tension, 3.4, 3.9).expect("root of the virial");

    // The energy difference with a relative step h sees the tension
    // T(V) + h² (3 V T' + 3 V² T'' / 2), which moves the root by
    // -h² (3 V + 3 V² T'' / (2 T')) in the volume and by a third of the relative
    // change in the lattice constant. T' and T'' are those of the virial.
    let h = 1.0e-5;
    let volume = |lattice: f64| (repeats as f64 * lattice).powi(3);
    let (low, high) = (root * (1.0 - 1.0e-3), root * (1.0 + 1.0e-3));
    let (t_low, t_high) = (tension(low).unwrap(), tension(high).unwrap());
    let (below, above) = (volume(root) - volume(low), volume(high) - volume(root));
    let first = (t_high * below / above - t_low * above / below) / (above + below);
    let second = 2.0 * (t_high / above + t_low / below) / (above + below);
    let shift = -root * h * h * (1.0 + 0.5 * volume(root) * second / first);
    println!(
        "at rest {at_rest:.12}, root of the virial {root:.12}, difference {:.3e}, truncation {shift:.3e}",
        at_rest - root
    );
    // An energy of 906 eV is a sum of about 1e4 terms, each rounded with an
    // error of 3e-14 eV, so 3e-12 eV in all. The difference of two of them
    // over 6 h V = 0.18 Å³ is off by 3e-11 eV/Å³, and the root by a / (3 B)
    // times that, 4e-11 Å.
    assert!((at_rest - root - shift).abs() < 2.0e-10);
    assert!((at_rest - LAMMPS_MISHIN_AT_REST).abs() < 1.0e-8);
}

#[test]
fn the_energies_drive_the_barostat_like_the_virial() {
    let (repeats, temperature) = (4, 600.0);
    let config = run_of(repeats, 100, 400);
    let record = run_npt_lattice(&Mishin, temperature, config).expect("record");

    let (mut positions, cell) = fcc(repeats, record.static_lattice_angstrom());
    let mut cell = Cell(cell);
    let report = npt_lattice(
        &mut positions,
        &mut cell,
        temperature,
        63.546,
        config,
        |x, h| Ok(eam_eval_fast(x, h.0)),
    )
    .expect("run on the virial");

    let lattice = record.lattice_angstrom() - report.mean_lattice_a;
    let pressure = record.report().mean_pressure - report.mean_pressure;
    println!(
        "lattice {:.9} Å and pressure {:.3e} eV/Å³ from energies; virial minus energies {lattice:.2e}, {pressure:.2e}",
        report.mean_lattice_a, report.mean_pressure
    );
    assert!(lattice.abs() < 1.0e-8);
    assert!(pressure.abs() < 1.0e-8);
}

#[test]
fn a_crystal_on_springs_has_the_volume_of_the_exact_distribution() {
    let (temperature, seeds) = (600.0, 32);
    let thermal = BOLTZMANN_EV_PER_K * temperature;
    for pressure in [0.0, 0.01] {
        let config = run_of(Springs::REPEATS, 2_000, 20_000).with_target_pressure_ev_a3(pressure);
        let records = records(|| SPRINGS, temperature, config, seeds);
        let exact = SPRINGS.mean_lattice(thermal, pressure);
        let (mean, error) = mean_and_error(&lattices(&records));

        // The error bar of a single run, where it has one, against the
        // distance from the exact mean.
        let scores: Vec<f64> = records
            .iter()
            .filter_map(|r| Some((r.lattice_angstrom() - exact) / r.standard_error_angstrom()?))
            .collect();
        let score = scores.iter().map(|z| z * z).sum::<f64>() / scores.len() as f64;
        println!(
            "springs at {pressure} eV/Å³: a {mean:.6} ± {error:.6} Å, exact {exact:.6}, {} of {seeds} runs resolved, mean squared score {score:.3}",
            scores.len()
        );
        assert!((mean - exact).abs() < 3.5 * error);
        // Without pressure the crystal is 0.014 Å larger.
        assert!(error < 1.0e-3);
        assert!(scores.len() >= 3 * seeds as usize / 4);
        assert!((0.4..2.0).contains(&score));
        for record in &records {
            assert!((record.static_lattice_angstrom() - Springs::LATTICE).abs() < 1.0e-8);
        }
    }
}

/// A thermostat and a barostat that forget the start within 1000 steps.
///
/// The crystal starts without potential energy, half of what it has at the
/// temperature, and the thermostat supplies it at the rate `γ`. The volume
/// follows with the time constant `τ`. Neither changes the ensemble.
fn fast(config: NptConfig) -> NptConfig {
    config
        .with_langevin_gamma_per_s(5.0e12)
        .with_berendsen_tau_s(0.25e-12)
}

/// Lattice constant of independent runs at the target pressure `target`, with
/// its standard error.
///
/// The noise of the barostat moves the mean lattice constant and the mean
/// pressure of a run together, along the compressibility of the crystal. The
/// mean pressure of the stationary dynamics is the target itself: the log
/// volume has no drift on average, and its noise has no mean. So it is a
/// control variate. The straight line through the runs, read at the target,
/// has the same expectation as the mean lattice constant without that noise.
fn at_target_pressure(records: &[NptLatticeRecord], target: f64) -> (f64, f64) {
    let n = records.len() as f64;
    let a = lattices(records);
    let p: Vec<f64> = records
        .iter()
        .map(|record| record.report().mean_pressure - target)
        .collect();
    let (mean_a, _) = mean_and_error(&a);
    let (mean_p, _) = mean_and_error(&p);
    let square = p.iter().map(|p| (p - mean_p).powi(2)).sum::<f64>();
    let product = a.iter().zip(&p).map(|(a, p)| (a - mean_a) * (p - mean_p));
    let slope = product.sum::<f64>() / square;
    let rest = a
        .iter()
        .zip(&p)
        .map(|(a, p)| (a - mean_a - slope * (p - mean_p)).powi(2))
        .sum::<f64>();
    let error = (rest / (n - 2.0) * (1.0 / n + mean_p * mean_p / square)).sqrt();
    (mean_a - slope * mean_p, error)
}

/// Compares runs with a temperature in K and the lattice constant and its
/// standard error in Å from LAMMPS. Returns the value at zero pressure.
fn compare_with_lammps(
    name: &str,
    records: &[NptLatticeRecord],
    (temperature, lammps, lammps_error): (f64, f64, f64),
) -> (f64, f64) {
    let (raw, raw_error) = mean_and_error(&lattices(records));
    let (mean, error) = at_target_pressure(records, 0.0);
    println!(
        "{name} copper at {temperature} K: a {mean:.6} ± {error:.6} Å at zero pressure, LAMMPS {lammps:.6} ± {lammps_error:.6}; mean of the runs {raw:.6} ± {raw_error:.6}"
    );
    // Student's t passes these limits by chance once in a thousand times. A
    // line through n points leaves n - 2 degrees of freedom to its error.
    let limit = match records.len() {
        8 => 5.96,
        12 => 4.59,
        n => panic!("no limit for {n} runs"),
    };
    assert!((mean - lammps).abs() < limit * error.hypot(lammps_error));
    (mean, error)
}

#[test]
fn mishin_copper_expands_like_in_lammps() {
    let (temperature, lammps, _) = LAMMPS_MISHIN_256;
    let records = records(|| Mishin, temperature, fast(run_of(4, 750, 3_000)), 8);
    let (mean, error) = compare_with_lammps("Mishin", &records, LAMMPS_MISHIN_256);
    assert!(error < 0.01 * (lammps - LAMMPS_MISHIN_AT_REST));
    // The table of the copper tests holds single runs, which scatter by
    // 0.0006 Å at this temperature.
    let table = measured_lattice(temperature);
    assert!((mean - table).abs() < 3.5 * error.hypot(6.0e-4));
}

#[test]
#[ignore = "twelve runs of 864 atoms at each of five temperatures, two hours of processor time"]
fn mishin_copper_expands_like_in_lammps_from_300_to_700_kelvin() {
    for lammps in LAMMPS_MISHIN_864 {
        let temperature = lammps.0;
        let records = records(|| Mishin, temperature, fast(run_of(6, 1_000, 6_000)), 12);
        let (mean, error) = compare_with_lammps("Mishin", &records, lammps);
        assert!(error < 1.0e-4);
        let table = measured_lattice(temperature);
        println!("table of the copper tests {table:.6}");
        assert!((mean - table).abs() < 3.5 * error.hypot(6.0e-4));
    }
}

/// Tables read by `rgpot-core`.
#[cfg(feature = "rgpot")]
mod table {
    use std::fmt::Write as _;
    use std::path::Path;

    use rgflux::engine::rgpot::{RgpotConfig, RgpotSurface};
    use rgpot_core::eam_table::{EamTable, EamTableFormat, EamTablePotential};

    use super::mishin_copper::{RC, density, embed, pair};
    use super::*;

    /// Temperature in K, lattice constant and standard error in Å of 864
    /// atoms with `Cu_u3.eam`.
    const LAMMPS_U3: [(f64, f64, f64); 3] = [
        (300.0, 3.632710, 0.000008),
        (600.0, 3.651885, 0.000017),
        (1000.0, 3.681237, 0.000031),
    ];

    /// Its lattice constant where the energy of the crystal is stationary.
    const LAMMPS_U3_AT_REST: f64 = 3.614999976;

    fn surface(potential: &EamTablePotential, repeats: usize) -> RgpotSurface {
        RgpotSurface::new(
            potential.clone().into_potential(),
            RgpotConfig::default().with_atomic_numbers(vec![29; 4 * repeats.pow(3)]),
        )
        .expect("surface")
    }

    /// The Mishin functions as the text of a setfl file: `F(ρ)`, `ρ(r)` and
    /// `r φ(r)` at 10,001 points each.
    fn mishin_table() -> EamTablePotential {
        let points = 10_001;
        let (dr, drho) = (RC / 1.0e4, 3.0e-4);
        let grid = |step: f64| (0..points).map(move |i| f64::from(i) * step);
        let mut text = format!(
            "Mishin copper\n\n\n1 Cu\n{points} {drho:e} {points} {dr:e} {RC}\n29 63.546 3.615 fcc\n"
        );
        let values = grid(drho)
            .map(|rho| embed(rho).0)
            .chain(grid(dr).map(|r| density(r).0))
            .chain(grid(dr).map(|r| r * pair(r).0));
        for value in values {
            writeln!(text, "{value:e}").expect("text");
        }
        let table = EamTable::from_text(&text, EamTableFormat::Setfl).expect("table");
        EamTablePotential::new(table, true).expect("potential")
    }

    #[test]
    fn a_table_of_the_same_functions_gives_the_same_run() {
        let (repeats, temperature) = (4, 600.0);
        let table = surface(&mishin_table(), repeats);

        let (mut positions, cell) = fcc(repeats, 3.65);
        for (index, value) in positions.iter_mut().enumerate() {
            *value += 0.1 * (1.7 * index as f64).sin();
        }
        let edge = cell[0][0];
        let cell = [edge, 0.0, 0.0, 0.0, edge, 0.0, 0.0, 0.0, edge];
        let on = |surface: &dyn ForceSurface| {
            surface
                .energy_and_forces(positions.view(), Some(&cell))
                .expect("evaluation")
        };
        let (energy, forces) = on(&table);
        let (exact_energy, exact_forces) = on(&Mishin);
        let force_error = (&forces - &exact_forces)
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        println!(
            "table minus functions: energy {:.2e} eV, largest force component {force_error:.2e} eV/Å",
            energy - exact_energy
        );
        // The third derivative of `F` jumps by 4.1 eV at the density 1, which
        // is that of the crystal at rest. Cubics with the spacing `h` whose
        // slopes come from five points miss the slope of `F` there by up to
        // 4.1 h² / 30, 1.2e-8 eV. A first neighbour changes the density by
        // 0.12 / Å, so a bond is off by up to 1.5e-9 eV/Å, and the lattice at
        // rest by 2e-9 Å. The smooth functions `ρ(r)` and `r φ(r)` add a
        // tenth of that.
        assert!((energy - exact_energy).abs() < 1.0e-8);
        assert!(force_error < 1.0e-8);

        let config = run_of(repeats, 100, 400);
        let from_table = run_npt_lattice(&table, temperature, config).expect("record");
        let from_functions = run_npt_lattice(&Mishin, temperature, config).expect("record");
        let at_rest =
            from_table.static_lattice_angstrom() - from_functions.static_lattice_angstrom();
        let lattice = from_table.lattice_angstrom() - from_functions.lattice_angstrom();
        println!("at rest {at_rest:.2e} Å, mean of the run {lattice:.2e} Å");
        assert!(at_rest.abs() < 1.0e-8);
        assert!(lattice.abs() < 1.0e-8);
    }

    #[test]
    #[ignore = "needs RGFLUX_CU_U3_EAM; twelve runs of 864 atoms at each of three temperatures"]
    fn the_published_table_expands_like_in_lammps() {
        let path = std::env::var("RGFLUX_CU_U3_EAM")
            .expect("RGFLUX_CU_U3_EAM names the file Cu_u3.eam of LAMMPS");
        let potential = EamTablePotential::open(Path::new(&path), EamTableFormat::Funcfl, true)
            .expect("Cu_u3.eam");
        for lammps in LAMMPS_U3 {
            let config = fast(run_of(6, 1_000, 6_000));
            let records = records(|| surface(&potential, 6), lammps.0, config, 12);
            for record in &records {
                assert!((record.static_lattice_angstrom() - LAMMPS_U3_AT_REST).abs() < 1.0e-8);
            }
            let (_, error) = compare_with_lammps("Foiles-Baskes-Daw", &records, lammps);
            assert!(error < 1.5e-4);
        }
    }
}

#[test]
fn a_run_without_an_error_bar_says_so() {
    let run = |config: NptConfig| run_npt_lattice(&SPRINGS, 600.0, config).expect("record");
    let berendsen =
        run(run_of(Springs::REPEATS, 2_000, 20_000).with_barostat(NptBarostat::Berendsen));
    assert_eq!(berendsen.report().lattice_standard_error, 0.0);
    assert_eq!(berendsen.standard_error_angstrom(), None);

    // 0.2 ps against a coupling time of 0.5 ps.
    let short = run(run_of(Springs::REPEATS, 0, 100));
    assert!(short.report().lattice_standard_error > 0.0);
    assert_eq!(short.standard_error_angstrom(), None);
}

#[test]
fn a_step_costs_four_evaluations_and_a_failed_one_ends_the_run() {
    let calls = |steps: usize| {
        let surface = Counted::new(SPRINGS, usize::MAX);
        run_npt_lattice(&surface, 300.0, run_of(Springs::REPEATS, 0, steps)).expect("record");
        surface.calls()
    };
    let steps = 10;
    let search = calls(steps) - 4 * steps;
    assert_eq!(calls(2 * steps), search + 8 * steps);

    // The first two evaluations of the search, and the four of a step:
    // forces, forces, and the two energies of the pressure.
    for fail_at in [0, 1, search, search + 1, search + 2, search + 3] {
        let surface = Counted::new(SPRINGS, fail_at);
        assert_eq!(
            run_npt_lattice(&surface, 300.0, run_of(Springs::REPEATS, 0, steps)),
            Err(FluxError::NonFinite("the counted surface")),
            "failure at call {fail_at}"
        );
        assert_eq!(surface.calls(), fail_at + 1);
    }
}

#[test]
fn a_run_that_cannot_start_is_refused_before_the_surface_is_evaluated() {
    let good = run_of(Springs::REPEATS, 0, 10);
    let refused = |temperature: f64, config: NptConfig| {
        let surface = Counted::new(SPRINGS, usize::MAX);
        let error = run_npt_lattice(&surface, temperature, config).expect_err("refusal");
        assert_eq!(surface.calls(), 0, "{temperature} K, {config:?}");
        error
    };
    for temperature in [0.0, -300.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            refused(temperature, good),
            FluxError::InvalidConfig("Cu NPT temperature must be finite and positive")
        );
    }
    for config in [
        good.with_repeats(0),
        good.with_steps(20),
        good.with_equilibration_steps(9),
        good.with_timestep_s(0.0),
        good.with_target_pressure_ev_a3(f64::NAN),
    ] {
        assert!(matches!(refused(300.0, config), FluxError::Surface(_)));
    }
}

#[test]
fn a_surface_for_another_number_of_atoms_keeps_its_error() {
    assert_eq!(
        run_npt_lattice(&SPRINGS, 300.0, run_of(3, 0, 10)),
        Err(FluxError::Shape {
            expected: 96,
            got: 324,
            context: "springs"
        })
    );
}

/// Atoms that only push the walls outward.
struct Repulsive;

impl ForceSurface for Repulsive {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        let edge = matrix(cell)[0][0];
        Ok((1.0e3 / edge.powi(3), Array1::zeros(positions.len())))
    }
}

#[test]
fn a_surface_without_a_crystal_is_refused() {
    let refusal = run_npt_lattice(&Repulsive, 300.0, run_of(2, 0, 10)).expect_err("refusal");
    let FluxError::Surface(message) = &refusal else {
        panic!("{refusal:?}");
    };
    assert!(
        message.contains("no fcc copper crystal at rest"),
        "{message}"
    );
    assert!(
        message.contains("3.4") && message.contains("3.9"),
        "{message}"
    );
}

#[test]
fn atoms_that_leave_their_sites_are_not_reported_as_a_lattice() {
    let gas = Springs {
        spring: 0.0,
        bulk_modulus: 0.87,
    };
    assert_eq!(
        run_npt_lattice(&gas, 1000.0, run_of(Springs::REPEATS, 0, 500)),
        Err(FluxError::InvalidConfig(
            "Cu NPT run left the fcc lattice: an atom is nearer to a neighbouring site than to its own"
        ))
    );
}

#[test]
fn a_rate_is_compared_at_the_lattice_of_its_run() {
    let record =
        run_npt_lattice(&SPRINGS, 1000.0, run_of(Springs::REPEATS, 100, 200)).expect("record");
    let a = record.lattice_angstrom();
    assert_ne!(a, record.static_lattice_angstrom());

    let rate = 7.0e10;
    let compared = cu_vacancy_comparison(rate, &record).expect("comparison");
    // Table II: 190 Å²/ps and 0.67 eV, twelve hops.
    let table = 190.0 * (-0.67 / (BOLTZMANN_EV_PER_K * 1000.0)).exp();
    let ours = rate * 1.0e-12 * a * a / 12.0;
    assert_eq!(compared.temperature_k, 1000.0);
    assert_eq!(compared.lattice_angstrom, a);
    assert!((compared.ours_a2_per_ps / ours - 1.0).abs() < 1.0e-15);
    assert!((compared.reference_a2_per_ps / table - 1.0).abs() < 1.0e-15);
    assert!((compared.ratio * table / ours - 1.0).abs() < 1.0e-15);

    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            cu_vacancy_comparison(bad, &record),
            Err(FluxError::InvalidConfig(
                "Cu mobility comparison needs a finite non-negative rate and the NPT lattice"
            ))
        );
    }
}
