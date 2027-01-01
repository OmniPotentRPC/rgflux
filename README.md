# Rare-event kinetics with `rgflux`

`rgflux` computes rare-event kinetics on top of [`rgsaddle`](https://github.com/OmniPotentRPC/rgsaddle) (bands, minimum-mode and index-1 saddle searches) and [`rgmin`](https://github.com/OmniPotentRPC/rgmin) (first-order and Riemannian steppers), with [`rgpot`](https://github.com/OmniPotentRPC/rgpot) static potentials, MD sessions, and direct `lammpc` sessions as optional features.

Kinetics code is engine-agnostic: trajectory samplers drive the `engine::DynamicsEngine` trait and static potential surfaces enter through `engine::ForceSurface` (implemented for every `rgsaddle::PointSurface`, `eindir_core::DifferentiableObjective<f64>` via `engine::EindirSurface`, and `rgpot` callback potential via `engine::rgpot::RgpotSurface`), while post-hoc estimators operate on plain trajectory slices.

## Install

`cargo add rgflux` installs the crates.io release. A git install pins a commit with `--rev <commit>` so Cargo fetches that exact revision instead of following the default branch.

```sh
cargo add rgflux
cargo add rgflux --git https://github.com/OmniPotentRPC/rgflux --rev <commit>
```

Optional Cargo features (for example `cargo add rgflux --features rgpot`, or `cargo add rgflux --git https://github.com/OmniPotentRPC/rgflux --rev <commit> --features rgpot`):

- `capi`: exports the C ABI of `include/rgflux.h` from the shared library `librgflux`: Cartesian Projected Average Force Integration (PAFI), OH-TST transmission, fixed-plane lambda integration and Bennett-Chandler shooting. A host links the library or loads it at run time.
- `rgpot`: enables `engine::rgpot::RgpotSurface` and `RgpotConfig` wrapping `rgpot-core` DLPack potential callbacks.
- `rgpot-session`: enables `engine::md_session::MdSessionEngine`, the dynamics of an external MD code over a session of `rgpot_core::md_session`, and needs the `capnp` command-line tool at build time. `rgpot-md-session` is its former name.
- `lammpc`: enables `engine::lammpc::LammpcEngine`, `LammpcConfig`, and `MASS_VELOCITY_TO_EV` over `liblammpc` (`lammpc_session_*`), and needs the `capnp` command-line tool at build time.
- `readcon`: enables `ohtst::OccupancySites::from_con_frame` and `from_con`, which read the lattice sites and cell from a `.con` frame or file with `readcon-core`.
- `readcon-db`: enables `ohtst::OccupancySites::from_corpus`, which reads them from a frame of a `readcon-db` corpus. It implies `readcon`.
- `pafi-python`: builds the `pafi-dimer-coverage` binary and the `pafi-vacancy-coverage` `pyo3` benchmark example and runs the NumPy/SciPy PAFI result-regeneration check in `tests/pafi_coverage_gates.rs` (`bench/pafi/requirements.txt`).

## Documentation

Documentation at <https://rgflux.rgoswami.me/> publishes the guides, the equations behind each estimator, the reference tables, and the rustdoc pages. The sources are the Org files under `docs/orgmode/`.

## Modules

- `engine`: object-safe `DynamicsEngine` trait, `ForceSurface`, `EindirSurface`, `HyperplaneConstraint`, `ThermostatConfig`, `SurfaceVelocityPolicy`, `StepReport`, the in-process `engine::native` Langevin (`BAOAB`) + holonomic (`RATTLE`/`SHAKE`) reference backend, the optional `rgpot` static potential energy surface (PES) wrapper, the optional direct `engine::lammpc` backend over `lammpc_session_*`, and the optional `engine::md_session` backend over the MD sessions of `rgpot`, such as GROMACS `nblib` and OpenMM.
- `stats`: non-overlapping batch means, Geyer initial-monotone-sequence effective sample size (`n_eff`), and Geweke two-window stationarity diagnostics.
- `kappa` and `kappa::bennett_chandler`: transmission coefficients from trajectories shot from a dividing surface on any `DynamicsEngine`, or recorded elsewhere. `shoot_bennett_chandler` counts every crossing with its sign, the Bennett-Chandler reactive flux. `shoot_first_crossing` counts a reactive trajectory once, at its first crossing, which takes fewer steps and has a smaller error where trajectories recross. `shoot_end_states` counts either way and quenches the ends of the shots to find their states. `kramers_transmission_coefficient` is Kramers' spatial-diffusion barrier-recrossing factor.
- `hyperplane`: holonomic hyperplane mean constraint force (`<lambda> = dA/dc`) and dividing-surface configuration sampling (`sample_hyperplane`). `plane_gradient` turns sampled configurations and gradients into the derivatives of the free energy of the plane with its offset and its tilt, and the in-plane virial, with zero-variance control variates fitted to the same samples.
- `pafi`: PAFI along reaction paths (`PafiConfig`, `FreeEnergyProfile`, `pafi_profile`, `pafi_profile_dyn`). Samples hyperplanes orthogonal to a mass-metric spline through the path images, integrates the mean force with a cubic Hermite rule into a free-energy profile, and returns the barrier, the dividing plane and the normalized rate from the projected reactant frequency, with standard errors, after a zero-temperature check of the path force. `group_displacement_scan` fixes the signed displacement between the mass-weighted centres of mass of two atom groups on a fixed cell and integrates that mean force with the same rule.
- `ohtst`: optimal hyperplanar transition state theory. `PlaneOptimizer` moves and turns the dividing hyperplane until its free energy is a maximum, and `ohtst_rate` combines the basin density, the reversible work to the optimum and the flux through it. `adaptive_ohtst` places the sampling along a string of planes. `displacement_transmission` gives the displacement transmission coefficient of a plane, the dynamical correction of a hop rate for diffusion that needs no commitment window, and `displacement_diffusion` the diffusion tensor from it.
- `ffs`: direct Forward Flux Sampling (`forward_flux_rate`) across ordered reaction-coordinate interfaces with batch-means initial escape flux uncertainty, cluster-variance stage probabilities, and full `EngineSnapshot` state restoration.
- `opes`: multithermal on-the-fly probability enhanced sampling (`OpesMultithermal`, `OpesMultithermalConfig`, `run_opes_multithermal`) following PLUMED `OPES_EXPANDED` with `ECV_MULTITHERMAL`. It applies potential-energy force rescaling on any `ForceSurface`, reads and writes PLUMED-compatible state files, and computes per-frame reweighting weights (`MultithermalReweighting::weights`) for any temperature in the ladder.
- `network`: rejection-free kinetic Monte Carlo on a rate network. The `build_rate_table` function checks the edges, sums parallel channels, enforces detailed balance from state free energies, and returns a `RateTable`. That table supplies escape rates, single-draw event selection, seeded `Walk` trajectories, mean first-passage times, committors, stationary weights via subtraction-free elimination, and the generator in compressed sparse row (CSR) or triplet form. `fit_reversible_rates` and `fit_reversible_counts` estimate reversible rates from error-bearing rates or transition counts and test detailed balance.
- `npt`: `npt_lattice` computes the lattice constant of a cubic crystal at constant temperature and pressure using Langevin dynamics with stochastic cell rescaling and correlation-aware standard errors.
- `cu_reference`: the vacancy mobility of copper beside Table II of Daw and Chandross, <https://doi.org/10.1103/PhysRevMaterials.5.043603>. `run_npt_lattice` measures the lattice constant at a temperature on any `ForceSurface`, for example a table of the embedded-atom method read by `rgpot-core`, and `cu_vacancy_comparison` converts the total rate of a vacancy to a mobility with it.
- `defect_pair`: saddles and finite-temperature rates of a defect pair.
- `pair_network`: symmetry-resolved kinetic network of a mobile defect next to a fixed one.
- `solid_prefactor`: Vineyard analysis on the atom-strain coordinate. The module is `rgsaddle::solid_prefactor`.

## Quick example

```rust
use rgflux::kappa::bennett_chandler::{
    BennettChandlerConfig, ReactiveTrajectory, Side, estimate_bennett_chandler,
};

fn main() -> Result<(), rgflux::FluxError> {
    let trajectories = vec![
        ReactiveTrajectory::new(1.2, vec![Side::Product; 16])?,
        ReactiveTrajectory::new(-0.9, vec![Side::Reactant; 16])?,
        ReactiveTrajectory::new(0.8, vec![Side::Product; 16])?,
    ];
    let estimate = estimate_bennett_chandler(&trajectories, &BennettChandlerConfig::default())?;
    assert_eq!(estimate.plateau, 1.0);
    Ok(())
}
```

## Development checks

The default, `capi`, `rgpot`, and `rgpot-session` feature sets build without an
external MD library. `rgpot-session` needs the `capnp` command-line tool:

The `rgpot` feature compiles rgpot's `EAMTablePot` for `RgpotSurface::from_eam_table_file` and `from_eam_table_memory`. Set `RGPOT_DIR` to the rgpot repository root or its `CppCore` directory, or run `ci/fetch_rgpot_cpp.sh`, which fetches the pin. When `RGPOT_DIR` is unset, the build uses that fetched tree when it is already at the pin, and otherwise reuses an existing cargo git checkout of the pin.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo clippy --locked --all-targets --features capi,rgpot,rgpot-session -- -D warnings
cargo test --locked --features capi,rgpot,rgpot-session
ci/check_rustdoc.sh
python3 docs/check_paths.py
python3 ci/check_dependency_pins.py
pixi run --locked -e docs docbld
```

The `lammpc` feature links `liblammpc`, so install it first and expose its
library directory through pkg-config, `LAMMPC_DIR`, or `LAMMPC_LIB_DIR`.
Include the LAMMPS library directory in the runtime loader path. Once those
libraries are available, `--features lammpc` and `--all-features` work:

```sh
export LAMMPC_LIB_DIR=/path/to/lammpc/lib
export LD_LIBRARY_PATH="/path/to/lammpc/lib:/path/to/lammps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features
bash ci/fetch_rgpot_cpp.sh
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
```

## License

Licensed under the Massachusetts Institute of Technology (MIT) license. Copyright 2026 Rohit Goswami.
