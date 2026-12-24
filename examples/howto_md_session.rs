//! Free energy of a distance, sampled by an external MD code.
//!
//! The first six atoms of the run input file are two rigid water molecules.
//! The second moves away from the first along `x`, and the example prints the
//! free energy at every distance.
//!
//! usage: howto_md_session ENGINE TPR
//!
//! ENGINE is the path of `libnblib_engine.so`, TPR that of the run input file.
use std::path::Path;

use ndarray::array;
use rgflux::cu_reference::BOLTZMANN_EV_PER_K;
use rgflux::engine::ThermostatConfig;
use rgflux::engine::md_session::MdSessionEngine;
use rgflux::hyperplane::HyperplaneConfig;
use rgflux::pafi::group_displacement_scan;
use rgpot_core::md_session::CAbiMdSession;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [library, tpr] = arguments.as_slice() else {
        return Err("usage: howto_md_session ENGINE TPR".into());
    };
    let system = format!("tpr {tpr}");
    // SAFETY: the library is an MD engine of the rgpot release this crate uses.
    let session = unsafe {
        CAbiMdSession::open_engine(Path::new(library), system.as_bytes(), Some("threads=4"))
    }?;
    let thermostat = ThermostatConfig::default()
        .with_gamma(1.0)
        .with_temperature(300.0)
        .with_boltzmann(BOLTZMANN_EV_PER_K);
    let mut engine = MdSessionEngine::new(session, thermostat)?;

    let config = HyperplaneConfig::default()
        .with_burn_in_steps(20_000)
        .with_sample_steps(100_000)
        .with_time_step(0.001)
        .with_seed(7);
    let profile = group_displacement_scan(
        &mut engine,
        &[0, 1, 2],
        &[3, 4, 5],
        array![1.0, 0.0, 0.0].view(),
        &[2.8, 3.2, 3.6, 4.0, 4.4],
        &[&[0, 1, 2], &[3, 4, 5]],
        &config,
    )?;
    for (distance, energy) in profile.displacements.iter().zip(&profile.free_energy) {
        println!("{distance} A: {energy} eV");
    }
    Ok(())
}
