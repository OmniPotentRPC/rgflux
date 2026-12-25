//! The vacancy mobility of copper from a table of the embedded-atom method,
//! beside Table II of Daw and Chandross, Phys. Rev. Materials 5, 043603
//! (2021), <https://doi.org/10.1103/PhysRevMaterials.5.043603>.
//!
//! The lattice constant comes from a run at zero pressure. At that lattice
//! constant a nudged elastic band gives the path of one hop, and PAFI with
//! planes placed by the sampled mean force gives its rate. The rate is that
//! of transition-state theory along the path, without recrossing.
//!
//! Table II belongs to the copper functions of Foiles, Baskes, and Daw, the
//! file `Cu_u3.eam` of LAMMPS. The file has its own licence and is not part
//! of this crate.
//!
//! Nine planes are sampled for 44 ps each, 0.4 ns in all, and the other
//! neighbours of the vacancy have to keep their sites meanwhile. By Table II
//! the vacancy hops once in 2.5 ns at 600 K, but once in 0.4 ns at 700 K and
//! in 14 ps at 1000 K. At these two temperatures another atom leaves its
//! site, and the run ends with the error
//! [`FluxError::NonLocalPath`](rgflux::FluxError::NonLocalPath).
//!
//! `RgpotSurface::from_eam_table_file` and `from_eam_table_memory` construct
//! rgpot's `EAMTablePot` when `RGPOT_DIR` points at the rgpot repository root
//! or its `CppCore` directory, or after `ci/fetch_rgpot_cpp.sh` fetches the pin.
//! When `RGPOT_DIR` is unset, the build uses that fetched tree when it is
//! already at the pin, and otherwise reuses an existing cargo git checkout of
//! the pin. The published `rgpot-core` crate still does not export
//! `eam_table_from_file` or `eam_table_from_data`, so
//! `cu_reference::run_npt_lattice` refuses. This example remains the
//! diagnostic for that refusal and does not substitute a stored lattice.
//!
//! `cargo run --release --features rgpot --example cu_vacancy_adaptive -- Cu_u3.eam 600`

use std::error::Error;
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgflux::cu_reference::{BOLTZMANN_EV_PER_K, cu_vacancy_comparison, run_npt_lattice};
use rgflux::engine::ThermostatConfig;
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::npt::NptConfig;
use rgflux::pafi::{AdaptivePafiConfig, PafiConfig, PafiLocalityGuard, pafi_profile_adaptive};
use rgpot_core::eam_table::{EamTableFormat, EamTablePotential};
use rgsaddle::{
    BandConfig, BandSession, BandStatus, BandSurface, Cell, PointSurface, RelaxConfig, SaddleError,
    angular_scale_rad_s, linear_path, relax_to_tolerance,
};

/// Conventional cells along each edge. The edge has to exceed twice the
/// cutoff of the table, 9.9 Å. Four cells change the barrier at rest by less
/// than 1 meV.
const REPEATS: usize = 3;

/// Mass of an atom, in unified atomic mass units.
const MASS: f64 = 63.546;

/// Copper atoms on a table, in a periodic cell.
struct Copper {
    table: EamTablePotential,
    cell: [f64; 9],
}

impl PointSurface for Copper {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.eval_in_cell(x, &self.cell)
    }

    fn eval_in_cell(
        &self,
        x: ArrayView1<'_, f64>,
        cell: &[f64; 9],
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        let atoms = vec![29; x.len() / 3];
        let found = self
            .table
            .force(&x.to_vec(), &atoms, cell)
            .map_err(|error| SaddleError::Surface(error.to_string()))?;
        Ok((found.energy, -Array1::from_vec(found.forces)))
    }
}

impl BandSurface for Copper {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (image, x) in positions.outer_iter().enumerate() {
            let (energy, gradient) = PointSurface::eval(self, x)?;
            energies[image] = energy;
            gradients.row_mut(image).assign(&gradient);
        }
        Ok(())
    }
}

/// The fcc crystal with lattice constant `a` and no atom at the origin.
/// Atom 2 is a nearest neighbour of the vacancy.
fn crystal_with_a_vacancy(a: f64) -> Array1<f64> {
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut sites = Vec::new();
    for i in 0..REPEATS {
        for j in 0..REPEATS {
            for k in 0..REPEATS {
                for offset in basis {
                    let corner = [i, j, k];
                    sites.extend((0..3).map(|c| (corner[c] as f64 + offset[c]) * a));
                }
            }
        }
    }
    Array1::from_vec(sites.split_off(3))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let file = arguments
        .next()
        .ok_or("usage: cu_vacancy_adaptive Cu_u3.eam [temperature in K]")?;
    let temperature: f64 = arguments.next().map_or(Ok(600.0), |text| text.parse())?;
    let table = EamTablePotential::open(Path::new(&file), EamTableFormat::Auto, true)?;

    // The run passes its own cell to every evaluation.
    let mut copper = Copper {
        table,
        cell: [0.0; 9],
    };
    let run = NptConfig::default()
        .with_repeats(REPEATS)
        .with_langevin_gamma_per_s(5.0e12)
        .with_berendsen_tau_s(0.25e-12)
        .with_equilibration_steps(5_000)
        .with_steps(25_000)
        .with_maximum_steps(25_000);
    let lattice = run_npt_lattice(&copper, temperature, run)?;
    let a = lattice.lattice_angstrom();
    let error = lattice
        .standard_error_angstrom()
        .map_or("no error bar".to_string(), |error| format!("± {error:.4}"));
    println!(
        "lattice constant at {temperature} K: {a:.4} Å ({error}), at rest {:.4} Å",
        lattice.static_lattice_angstrom()
    );

    let edge = REPEATS as f64 * a;
    let cell = Cell([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]]);
    copper.cell = [edge, 0.0, 0.0, 0.0, edge, 0.0, 0.0, 0.0, edge];
    let start = crystal_with_a_vacancy(a);
    let mut end = start.clone();
    end.slice_mut(s![6..9]).fill(0.0);
    let relax = RelaxConfig::default();
    let start = relax_to_tolerance(&copper, start, cell.0, &relax)?;
    let end = relax_to_tolerance(&copper, end, cell.0, &relax)?;

    // The refinement of the climbing image diagonalizes a dense Hessian model
    // at every step, which takes minutes here. The band converges without it.
    let line = linear_path(start.positions.view(), end.positions.view(), 9, None)?;
    let settings = BandConfig::default()
        .with_cell(Some(cell))
        .with_min_mode(None);
    let mut band = BandSession::new(settings, line)?;
    let report = band.run(&copper, 2_000)?;
    let saddle = report.ci_index.ok_or("the band has no climbing image")?;
    if report.status != BandStatus::Converged {
        return Err(format!("the band stopped at a force of {} eV/Å", report.max_force).into());
    }
    let (top, _) = PointSurface::eval(&copper, band.positions().row(saddle))?;
    println!(
        "hop at rest in that lattice: {:.4} eV, {} band steps",
        top - start.energy,
        report.iteration
    );

    // The engine counts time in units of √(u Å² / eV), 10.18 fs.
    let per_second = angular_scale_rad_s();
    let mut engine = NativeEngine::new(
        copper,
        NativeConfig::default()
            .with_masses(Array1::from_elem(start.positions.len(), MASS))
            .with_cell(Some([edge, 0.0, 0.0, 0.0, edge, 0.0, 0.0, 0.0, edge]))
            .with_thermostat(
                ThermostatConfig::default()
                    .with_temperature(temperature)
                    .with_boltzmann(BOLTZMANN_EV_PER_K)
                    .with_gamma(5.0e12 / per_second),
            ),
    )?;
    // An atom farther than half the neighbour distance from its place on the
    // path has begun a hop of its own.
    let guard = PafiLocalityGuard::default().with_max_in_plane_drift(a / 8.0_f64.sqrt());
    let sampling = PafiConfig::default()
        .with_planes(5)
        .with_time_step(2.0e-15 * per_second)
        .with_burn_in_steps(2_000)
        .with_sample_steps(20_000)
        .with_translation_invariance([true; 3])
        .with_locality_guard(guard);
    // One image beyond the saddle keeps the maximum of the profile inside.
    let path = band.positions().slice(s![..saddle + 2, ..]).to_owned();
    let found = pafi_profile_adaptive(
        &mut engine,
        path.view(),
        &AdaptivePafiConfig::default().with_base(sampling),
    )?;
    let profile = &found.profile;
    let rate = profile.normalized_rate.ok_or("the rate has no double")?;
    let relative_error = profile.normalized_rate_error.unwrap_or(f64::NAN) / rate;
    println!(
        "hop at {temperature} K: free energy {:.4} ± {:.4} eV on {} planes, rate {:.3e} ± {:.1e} Hz",
        profile.barrier,
        profile.barrier_error,
        profile.arc_lengths.len(),
        rate * per_second,
        rate * per_second * relative_error
    );

    // A vacancy has twelve such hops.
    let compared = cu_vacancy_comparison(12.0 * rate * per_second, &lattice)?;
    println!(
        "mobility {:.2e} ± {:.1e} Å²/ps, Table II {:.2e} Å²/ps, ratio {:.2}",
        compared.ours_a2_per_ps,
        compared.ours_a2_per_ps * relative_error,
        compared.reference_a2_per_ps,
        compared.ratio
    );
    Ok(())
}
