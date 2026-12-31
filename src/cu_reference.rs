//! Copper vacancy mobility compared with Daw and Chandross.
//!
//! The published column is Table II of Daw and Chandross, Physical Review
//! Materials 5, 043603 (2021),
//! <https://doi.org/10.1103/PhysRevMaterials.5.043603>, read from
//! `data/daw_chandross_prm_5_043603.csv`. Equation (5) of that paper defines the mobility from
//! the mean-square displacement. A nearest-neighbour fcc hop then relates a
//! total rate `Γ` to a mobility by `M = Γ a² / z`. The lattice `a` in that
//! conversion is the lattice of the run that produced `Γ`.
//!
//! [`run_npt_lattice`] measures `a(T)`: it samples an fcc copper crystal at
//! constant temperature and pressure on a surface the caller supplies, and
//! [`cu_vacancy_comparison`] puts a rate and that lattice beside Table II.
//! No lattice constant is stored here.
//!
//! Table II belongs to the copper functions of Foiles, Baskes, and Daw,
//! Physical Review B 33, 7983 (1986),
//! <https://doi.org/10.1103/PhysRevB.33.7983>. Their table is the file
//! `Cu_u3.eam` of LAMMPS. `rgpot-core` reads it, and
//! `engine::rgpot::RgpotSurface` (feature `rgpot`) makes it a surface. The
//! file carries its own licence, so this crate does not ship it. A rate and
//! a lattice from other copper functions still convert to a mobility, but
//! the ratio then compares two models of copper.

use ndarray::{Array1, ArrayView1};
use rgmin::root::{RootError, bisect};
use rgsaddle::Cell;

use crate::engine::ForceSurface;
use crate::error::FluxError;
use crate::npt::{self, NptConfig, NptReport};

/// Cited Table II record packaged with the crate.
const PUBLISHED_RECORD: &str = include_str!("data/daw_chandross_prm_5_043603.csv");

/// Boltzmann constant in eV/K: `k / e` from the exact SI values
/// `k = 1.380649e-23 J/K` and `e = 1.602176634e-19 C`, rounded to the
/// nearest double. It is the only definition in the crate; the tests and
/// examples read this one.
pub const BOLTZMANN_EV_PER_K: f64 = 8.617333262145177e-5;

/// Standard atomic weight of copper, in unified atomic mass units. It sets
/// the time scale of the dynamics and drops out of a classical average.
const MASS_AMU: f64 = 63.546;

/// Lattice constants, in Ångström, between which the crystal at rest is
/// sought. The interval has to hold the lattice of any model of copper and
/// is not a value for it.
const LATTICE_BRACKET: (f64, f64) = (3.4, 3.9);

/// Relative change `h` of the edge in the energy difference behind the
/// pressure. With the bulk modulus `B` and its pressure derivative `B'` the
/// truncation error is `h² B (3 − 3 (B' + 1) / 2)`, about 6e-10 eV/Å³ for
/// copper. A relative error `ε` of the energy adds `ε E / (6 h V)`, 5e-13
/// eV/Å³ per unit of 1e-16. The pressure of a cell of 864 atoms fluctuates
/// by `√(kT B / V)`, 1.5e-3 eV/Å³ at 300 K.
const LENGTH_STEP: f64 = 1.0e-5;

/// One row of the Daw and Chandross table, used only as the comparison column.
#[derive(Clone, Debug, PartialEq)]
pub struct PublishedMobility {
    /// DOI of the paper, without a resolver prefix.
    pub doi: &'static str,
    /// Table identifier in that paper.
    pub table: &'static str,
    /// Equation that defines the mobility.
    pub equation: &'static str,
    /// Prefactor `M0`.
    pub m0_a2_per_ps: f64,
    /// Unit of [`Self::m0_a2_per_ps`].
    pub m0_unit: &'static str,
    /// Migration energy `Qm`.
    pub qm_ev: f64,
    /// Unit of [`Self::qm_ev`].
    pub qm_unit: &'static str,
    /// Quoted uncertainty of `Qm`, in eV.
    pub qm_sigma_ev: f64,
    /// Quoted sampling uncertainty of `ln M0`.
    pub ln_m0_sigma: f64,
    /// Number of hop directions summed into `M`.
    pub coordination: f64,
}

/// Lattice measured by [`run_npt_lattice`].
///
/// Only that driver constructs a record. There is no stored `a(T)` to pass
/// in its place.
#[derive(Clone, Debug, PartialEq)]
pub struct NptLatticeRecord {
    temperature_k: f64,
    static_lattice_angstrom: f64,
    report: NptReport,
}

impl NptLatticeRecord {
    /// Temperature of the NPT run, in kelvin.
    #[must_use]
    pub fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    /// Mean cubic lattice constant of that run, in Ångström.
    #[must_use]
    pub fn lattice_angstrom(&self) -> f64 {
        self.report.mean_lattice_a
    }

    /// Standard error of [`Self::lattice_angstrom`], in Ångström.
    ///
    /// `None` when the run gives no error bar: the blocked error was still
    /// rising at the longest block, so the run is short against its
    /// correlation time, or the barostat was
    /// [`NptBarostat::Berendsen`](crate::npt::NptBarostat::Berendsen), whose
    /// fluctuations are not those of the ensemble. [`Self::report`] keeps
    /// the lower bound of the first case.
    #[must_use]
    pub fn standard_error_angstrom(&self) -> Option<f64> {
        (self.report.ensemble_fluctuations && self.report.lattice_error_resolved)
            .then_some(self.report.lattice_standard_error)
    }

    /// Lattice constant at which the energy of the perfect crystal is
    /// stationary, in Ångström. The run starts there. It is the lattice at
    /// rest, without thermal expansion.
    #[must_use]
    pub fn static_lattice_angstrom(&self) -> f64 {
        self.static_lattice_angstrom
    }

    /// Length, pressure, and blocking results of the NPT run.
    #[must_use]
    pub fn report(&self) -> &NptReport {
        &self.report
    }
}

/// Our mobility beside the published column, at one temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct MobilityComparison {
    /// Temperature of the NPT record, in kelvin.
    pub temperature_k: f64,
    /// Lattice from that record, in Ångström.
    pub lattice_angstrom: f64,
    /// `M = Γ a² / z` from the supplied total rate and the NPT lattice, in Å²/ps.
    pub ours_a2_per_ps: f64,
    /// Table II mobility at the same temperature, in Å²/ps.
    pub reference_a2_per_ps: f64,
    /// [`Self::ours_a2_per_ps`] divided by [`Self::reference_a2_per_ps`].
    pub ratio: f64,
}

/// Table II copper row.
///
/// # Errors
///
/// Returns [`FluxError::InvalidConfig`] when the packaged record is missing
/// the DOI, Table II, equation (5), or the Å²/ps and eV units.
pub fn published_copper_mobility() -> Result<PublishedMobility, FluxError> {
    parse_published_record(PUBLISHED_RECORD)
}

/// Table II mobility `M0 exp(−Qm / kT)` in Å²/ps.
///
/// This is the comparison column. It is not a rate, and it is not converted
/// to one.
///
/// # Errors
///
/// Returns [`FluxError::InvalidConfig`] when `temperature_k` is not finite
/// and positive, or when the packaged record cannot be read.
pub fn published_mobility_a2_per_ps(temperature_k: f64) -> Result<f64, FluxError> {
    let published = published_copper_mobility()?;
    mobility_at(&published, temperature_k)
}

/// Measure the lattice constant of fcc copper at `temperature_k` on `surface`.
///
/// `surface` has to hold the `4 repeats³` copper atoms of
/// [`NptConfig::repeats`] and accept a periodic cell. The run is that of
/// [`npt_lattice`](crate::npt::npt_lattice): Langevin dynamics of a cubic
/// cell under the barostat of `config`, by default stochastic cell rescaling
/// at zero pressure. It starts from the perfect crystal at the lattice
/// constant where the energy is stationary, which is found by bisection
/// between 3.4 and 3.9 Å.
///
/// A [`ForceSurface`] returns no stress. The barostat needs its trace alone,
/// which is the derivative of the energy with respect to the volume at fixed
/// scaled coordinates, so the run takes it from the energies of the cell
/// scaled by `1 ± 1e-5`. A step costs four evaluations.
///
/// # Errors
///
/// - [`FluxError::InvalidConfig`] when `temperature_k` is not finite and
///   positive, and when an atom ends nearer to a neighbouring site than to
///   its own: the crystal has melted or holds a defect, and the volume of the
///   cell is then not that of a lattice.
/// - [`FluxError::Surface`] with the reason when
///   [`npt_lattice`](crate::npt::npt_lattice) refuses `config`, and when the
///   energy has no stationary point in the bracket. The surface is not
///   evaluated for a configuration that is refused.
/// - Every error of `surface`, unchanged.
pub fn run_npt_lattice<S: ForceSurface + ?Sized>(
    surface: &S,
    temperature_k: f64,
    config: NptConfig,
) -> Result<NptLatticeRecord, FluxError> {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err(FluxError::InvalidConfig(
            "Cu NPT temperature must be finite and positive",
        ));
    }
    let sites = fcc_sites(config.repeats);
    let (positions, cell) = crystal(&sites, config.repeats, LATTICE_BRACKET.0);
    npt::validate(&positions, cell, temperature_k, MASS_AMU, config)?;

    let static_lattice_angstrom = static_lattice(surface, &sites, config.repeats)?;
    let (mut positions, mut cell) = crystal(&sites, config.repeats, static_lattice_angstrom);
    let report = npt::integrate(
        &mut positions,
        &mut cell,
        temperature_k,
        MASS_AMU,
        config,
        |x, cell, reads_stress| -> Result<npt::Evaluation, FluxError> {
            let edge = cell.0[0][0];
            let (energy, forces) = surface.energy_and_forces(x, Some(&cube(edge)))?;
            let tension = if reads_stress {
                hydrostatic_tension(surface, x, edge)?
            } else {
                0.0
            };
            let stress = [
                [tension, 0.0, 0.0],
                [0.0, tension, 0.0],
                [0.0, 0.0, tension],
            ];
            Ok((energy, -forces, stress))
        },
    )?;
    if has_left_the_lattice(&positions, &sites, cell.0[0][0], config.repeats) {
        return Err(FluxError::InvalidConfig(
            "Cu NPT run left the fcc lattice: an atom is nearer to a neighbouring site than to its own",
        ));
    }
    Ok(NptLatticeRecord {
        temperature_k,
        static_lattice_angstrom,
        report,
    })
}

/// Sites of `repeats³` conventional fcc cells, in units of the edge of the
/// whole cube.
fn fcc_sites(repeats: usize) -> Array1<f64> {
    const BASIS: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut sites = Vec::new();
    for i in 0..repeats {
        for j in 0..repeats {
            for k in 0..repeats {
                for offset in BASIS {
                    let corner = [i, j, k];
                    sites.extend((0..3).map(|c| (corner[c] as f64 + offset[c]) / repeats as f64));
                }
            }
        }
    }
    Array1::from_vec(sites)
}

/// Row-major cell of a cube.
fn cube(edge: f64) -> [f64; 9] {
    [edge, 0.0, 0.0, 0.0, edge, 0.0, 0.0, 0.0, edge]
}

/// Perfect crystal of lattice constant `lattice`, with its cell.
fn crystal(sites: &Array1<f64>, repeats: usize, lattice: f64) -> (Array1<f64>, Cell) {
    let edge = lattice * repeats as f64;
    let cell = [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]];
    (sites * edge, Cell(cell))
}

/// `dE/dV` at fixed scaled coordinates in eV/Å³, a third of the trace of the
/// tension-positive stress, by a central difference of the energy.
fn hydrostatic_tension<S: ForceSurface + ?Sized>(
    surface: &S,
    positions: ArrayView1<'_, f64>,
    edge: f64,
) -> Result<f64, FluxError> {
    let energy_and_volume = |scale: f64| -> Result<(f64, f64), FluxError> {
        let scaled = &positions * scale;
        let edge = edge * scale;
        let (energy, _) = surface.energy_and_forces(scaled.view(), Some(&cube(edge)))?;
        Ok((energy, edge.powi(3)))
    };
    let (energy_large, volume_large) = energy_and_volume(1.0 + LENGTH_STEP)?;
    let (energy_small, volume_small) = energy_and_volume(1.0 - LENGTH_STEP)?;
    Ok((energy_large - energy_small) / (volume_large - volume_small))
}

/// Lattice constant where the energy of the perfect crystal is stationary.
fn static_lattice<S: ForceSurface + ?Sized>(
    surface: &S,
    sites: &Array1<f64>,
    repeats: usize,
) -> Result<f64, FluxError> {
    let tension = |lattice: f64| {
        let (positions, cell) = crystal(sites, repeats, lattice);
        hydrostatic_tension(surface, positions.view(), cell.0[0][0])
    };
    let (lower, upper) = LATTICE_BRACKET;
    bisect(tension, lower, upper).map_err(|error| match error {
        RootError::Evaluator(error) => error,
        other => FluxError::Surface(format!(
            "no fcc copper crystal at rest, with f the tension in eV/A^3 at a lattice constant in A: {other}"
        )),
    })
}

/// Whether an atom is nearer to a neighbouring site than to its own.
///
/// Half the distance `a / √2` of two neighbours is 7.7 times the root mean
/// square displacement along an axis at 1000 K, 0.17 Å, so a crystal does not
/// get there by vibrating. The thermostat holds the centre of mass at rest,
/// so the sites do not drift.
fn has_left_the_lattice(
    positions: &Array1<f64>,
    sites: &Array1<f64>,
    edge: f64,
    repeats: usize,
) -> bool {
    let limit = 0.5 * std::f64::consts::FRAC_1_SQRT_2 / repeats as f64;
    positions
        .exact_chunks(3)
        .into_iter()
        .zip(sites.exact_chunks(3))
        .any(|(position, site)| {
            let offset = &position / edge - site;
            offset.dot(&offset) > limit * limit
        })
}

/// Compare `total_rate_hz` with Table II at the lattice of an NPT run.
///
/// `total_rate_hz` is the total rate of the twelve hops of a vacancy, in Hz,
/// at the temperature and the lattice of `lattice`. Table II enters only as
/// the denominator.
///
/// # Errors
///
/// [`FluxError::InvalidConfig`] when the rate is negative or not finite, and
/// [`FluxError::NonFinite`] when the ratio overflows.
pub fn cu_vacancy_comparison(
    total_rate_hz: f64,
    lattice: &NptLatticeRecord,
) -> Result<MobilityComparison, FluxError> {
    let published = published_copper_mobility()?;
    let reference = mobility_at(&published, lattice.temperature_k)?;
    let ours = mobility_a2_per_ps(
        total_rate_hz,
        lattice.lattice_angstrom(),
        published.coordination,
    )
    .ok_or(FluxError::InvalidConfig(
        "Cu mobility comparison needs a finite non-negative rate and the NPT lattice",
    ))?;
    let ratio = ours / reference;
    if !ratio.is_finite() {
        return Err(FluxError::NonFinite("Cu mobility ratio"));
    }
    Ok(MobilityComparison {
        temperature_k: lattice.temperature_k,
        lattice_angstrom: lattice.lattice_angstrom(),
        ours_a2_per_ps: ours,
        reference_a2_per_ps: reference,
        ratio,
    })
}

/// `M = Γ a² / z / 10^12` in Å²/ps. `Γ` is in Hz and `a` is in Ångström.
///
/// `None` when the rate is negative or any argument is non-finite, or when
/// the lattice or the coordination is not positive.
#[must_use]
pub fn mobility_a2_per_ps(
    total_rate_hz: f64,
    lattice_angstrom: f64,
    coordination: f64,
) -> Option<f64> {
    if !(total_rate_hz.is_finite()
        && total_rate_hz >= 0.0
        && lattice_angstrom.is_finite()
        && lattice_angstrom > 0.0
        && coordination.is_finite()
        && coordination > 0.0)
    {
        return None;
    }
    let mobility = total_rate_hz * lattice_angstrom * lattice_angstrom / coordination / 1.0e12;
    mobility.is_finite().then_some(mobility)
}

fn mobility_at(published: &PublishedMobility, temperature_k: f64) -> Result<f64, FluxError> {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err(FluxError::InvalidConfig(
            "Cu comparison temperature must be finite and positive",
        ));
    }
    let mobility = published.m0_a2_per_ps
        * rgsafemath_core::exp_certified(-published.qm_ev / (BOLTZMANN_EV_PER_K * temperature_k));
    if mobility.is_finite() {
        Ok(mobility)
    } else {
        Err(FluxError::NonFinite("Cu published mobility"))
    }
}

fn parse_published_record(text: &str) -> Result<PublishedMobility, FluxError> {
    let mut header: Option<Vec<&str>> = None;
    let mut row: Option<Vec<&str>> = None;
    let mut saw_doi = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if line.contains("10.1103/PhysRevMaterials.5.043603") {
                saw_doi = true;
            }
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if header.is_none() {
            header = Some(fields);
        } else if row.is_none() {
            row = Some(fields);
        }
    }
    let header = header.ok_or(FluxError::InvalidConfig(
        "Cu published mobility record has no header",
    ))?;
    let row = row.ok_or(FluxError::InvalidConfig(
        "Cu published mobility record has no row",
    ))?;
    if !saw_doi {
        return Err(FluxError::InvalidConfig(
            "Cu published mobility record does not cite 10.1103/PhysRevMaterials.5.043603",
        ));
    }
    let value = |name: &str| -> Result<&str, FluxError> {
        header
            .iter()
            .position(|field| *field == name)
            .and_then(|index| row.get(index).copied())
            .ok_or(FluxError::InvalidConfig(
                "Cu published mobility record is missing a cited field",
            ))
    };
    let doi = value("doi")?;
    let table = value("table")?;
    let equation = value("equation")?;
    let m0_unit = value("M0_unit")?;
    let qm_unit = value("Qm_unit")?;
    if doi != "10.1103/PhysRevMaterials.5.043603"
        || table != "II"
        || equation != "(5)"
        || m0_unit != "Angstrom^2/ps"
        || qm_unit != "eV"
    {
        return Err(FluxError::InvalidConfig(
            "Cu published mobility record is not Table II equation (5) in Angstrom^2/ps and eV",
        ));
    }
    let number = |name: &str| -> Result<f64, FluxError> {
        value(name)?.parse().map_err(|_| {
            FluxError::InvalidConfig("Cu published mobility record has a non-numeric field")
        })
    };
    Ok(PublishedMobility {
        doi: "10.1103/PhysRevMaterials.5.043603",
        table: "II",
        equation: "(5)",
        m0_a2_per_ps: number("M0_A2_per_ps")?,
        m0_unit: "Angstrom^2/ps",
        qm_ev: number("Qm_eV")?,
        qm_unit: "eV",
        qm_sigma_ev: number("Qm_sigma_eV")?,
        ln_m0_sigma: number("ln_M0_sigma")?,
        coordination: number("coordination")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packaged_row_is_table_ii_with_its_units() {
        let row = published_copper_mobility().expect("row");
        assert_eq!(row.doi, "10.1103/PhysRevMaterials.5.043603");
        assert_eq!(row.table, "II");
        assert_eq!(row.equation, "(5)");
        assert_eq!(row.m0_unit, "Angstrom^2/ps");
        assert_eq!(row.qm_unit, "eV");
        assert_eq!(row.coordination, 12.0);
        let thermal = BOLTZMANN_EV_PER_K * 1000.0;
        let expected = row.m0_a2_per_ps * (-row.qm_ev / thermal).exp();
        let got = published_mobility_a2_per_ps(1000.0).expect("column");
        assert!((got - expected).abs() <= 1.0e-12 * expected);
        assert!(published_mobility_a2_per_ps(0.0).is_err());
    }

    #[test]
    fn the_definition_inverts_a_supplied_lattice_and_is_not_a_run() {
        let row = published_copper_mobility().expect("row");
        let lattice = 4.0;
        let mobility = published_mobility_a2_per_ps(1000.0).expect("column");
        let rate = row.coordination * mobility / (lattice * lattice) * 1.0e12;
        let back = mobility_a2_per_ps(rate, lattice, row.coordination).expect("mobility");
        assert!((back - mobility).abs() <= 1.0e-9 * mobility);
        assert!(mobility_a2_per_ps(-1.0, lattice, row.coordination).is_none());
        assert!(mobility_a2_per_ps(rate, 0.0, row.coordination).is_none());
    }

    #[test]
    fn an_atom_past_half_the_way_to_a_neighbour_has_left_the_lattice() {
        let (repeats, lattice) = (2, 3.6);
        let sites = fcc_sites(repeats);
        assert_eq!(sites.len(), 3 * 32);
        let (perfect, cell) = crystal(&sites, repeats, lattice);
        let edge = cell.0[0][0];
        assert_eq!(edge, 7.2);
        assert!(!has_left_the_lattice(&perfect, &sites, edge, repeats));
        // Atom 7 moves towards the neighbour at (a/2) (1, 1, 0).
        for (part, left) in [(0.49, false), (0.51, true)] {
            let mut moved = perfect.clone();
            for c in 0..2 {
                moved[3 * 7 + c] += part * 0.5 * lattice;
            }
            assert_eq!(has_left_the_lattice(&moved, &sites, edge, repeats), left);
        }
    }

    #[test]
    fn the_copper_path_stores_no_lattice_constant() {
        let source = include_str!("cu_reference.rs");
        let zero_kelvin_lattice = ["3.", "615"].concat();
        assert!(
            !source.contains(&zero_kelvin_lattice),
            "the copper path has no zero-kelvin lattice"
        );
        let stored_table = ["cu_vacancy", "_lattice"].concat();
        assert!(!source.contains(&stored_table));
    }
}
