//! Rare-event kinetics over [`rgsaddle`] and [`rgmin`].
//!
//! `rgflux` separates rate theory and trajectory sampling from potential
//! energy surfaces and molecular dynamics codes. Surfaces enter through
//! [`rgsaddle::PointSurface`], [`eindir_core::DifferentiableObjective`], or
//! the optional `rgpot` feature, while samplers drive [`engine::DynamicsEngine`].
//!
//! ## Features
//!
//! - `rgpot`: static potential surfaces over `rgpot-core` callbacks.
//! - `rgpot-session`: dynamics of an external MD code,
//!   `engine::md_session::MdSessionEngine`, over a session of `rgpot-core`. It
//!   needs the `capnp` CLI at build time.
//! - `lammpc`: direct LAMMPS engine, `engine::lammpc::LammpcEngine`, over
//!   `liblammpc`. It needs the `capnp` CLI at build time.
//! - `capi`: C ABI of Cartesian PAFI, OH-TST transmission, fixed-plane
//!   lambda integration and Bennett-Chandler shooting (`include/rgflux.h`).
//! - `conf`: `rgconf` Cap'n Proto overlays for PAFI, OH-TST, FFS, and the
//!   LAMMPS MD initialize knobs. An empty message keeps this crate's defaults.
//!
//! ## Modules
//!
//! - [`engine`]: [`DynamicsEngine`] trait, [`ForceSurface`], the pure-Rust
//!   [`engine::native`] BAOAB + RATTLE/SHAKE backend, the optional
//!   `engine::lammpc` backend over `lammpc_session_*` (the `lammpc` feature),
//!   the optional `engine::md_session` backend over an external MD code (the
//!   `rgpot-session` feature), and the optional `rgpot` surface.
//! - [`stats`]: non-overlapping batch means, Geyer effective sample size
//!   (`n_eff`), and Geweke two-window stationarity checks.
//! - [`kappa`] and [`kappa::bennett_chandler`]: transmission coefficients from
//!   the Bennett-Chandler reactive flux, from first crossings
//!   ([`kappa::shoot_first_crossing`]) and from quenched end states
//!   ([`kappa::shoot_end_states`]) on any [`DynamicsEngine`], and Kramers
//!   spatial-diffusion factor.
//! - [`hyperplane`]: holonomic hyperplane free-energy gradient (`dA/dc`) and
//!   dividing-surface configuration sampling via [`hyperplane::sample_hyperplane`],
//!   and the offset and tilt derivatives with zero-variance control variates
//!   via [`hyperplane::plane_gradient`].
//! - [`pafi`]: Projected Average Force Integration along reaction paths
//!   ([`pafi::PafiConfig`], [`pafi::FreeEnergyProfile`], [`pafi::pafi_profile`],
//!   [`pafi::group_displacement_scan`], [`pafi::MeanForceIntegral`]).
//! - [`ring`]: ring-polymer centroid sampling for PAFI.
//!   [`ring::RingPolymer`] wraps `P` beads of one surface into a single potential.
//! - [`ohtst`]: optimal hyperplanar transition state theory. The plane is
//!   moved and turned until its free energy is a maximum
//!   ([`ohtst::PlaneOptimizer`]), and [`ohtst::ohtst_rate`] combines the basin
//!   density, the reversible work to the optimum and the flux through it.
//!   [`adaptive_ohtst`] places the sampling along a string of planes.
//! - [`ffs`]: direct Forward Flux Sampling across ordered interfaces via
//!   [`ffs::forward_flux_rate`].
//! - [`posterior`]: sample a [`ForceSurface`], including every
//!   [`rgsaddle::PointSurface`], as a posterior through the shared sampler.
//! - [`opes`]: multithermal OPES expanded-ensemble bias on the potential
//!   energy ([`opes::OpesMultithermal`]), its biased [`ForceSurface`]
//!   ([`opes::OpesMultithermalSurface`]), the [`DynamicsEngine`] driver
//!   [`opes::run_opes_multithermal`], and per-frame temperature reweighting
//!   ([`opes::MultithermalReweighting`]).
//! - [`network`]: rejection-free kinetic Monte Carlo tables
//!   ([`network::build_rate_table`]), exact passage times and committors of
//!   the same network, and reversible rate estimates
//!   ([`network::fit_reversible_rates`], [`network::fit_reversible_counts`]).
//! - [`npt`]: the lattice constant of a cubic crystal at constant
//!   temperature and pressure ([`npt::npt_lattice`]), from Langevin dynamics
//!   with stochastic cell rescaling.
//! - [`cu_reference`]: the vacancy mobility of copper beside Table II of Daw
//!   and Chandross. [`cu_reference::run_npt_lattice`] measures the lattice
//!   constant on a surface of the caller, and
//!   [`cu_reference::cu_vacancy_comparison`] converts a hop rate with it.
//! - [`defect_pair`]: saddles and finite-temperature rates of a defect pair.
//! - [`pair_network`]: symmetry-resolved kinetic network of a mobile defect
//!   next to a fixed one.
//! - [`solid_prefactor`]: Vineyard analysis on the atom-strain coordinate.
//!   The module is [`rgsaddle::solid_prefactor`].
//!
//! ## Quick example
//!
//! ```rust
//! use rgflux::kappa::bennett_chandler::{
//!     BennettChandlerConfig, ReactiveTrajectory, Side, estimate_bennett_chandler,
//! };
//!
//! let trajectories = vec![
//!     ReactiveTrajectory::new(1.2, vec![Side::Product; 16])?,
//!     ReactiveTrajectory::new(-0.9, vec![Side::Reactant; 16])?,
//!     ReactiveTrajectory::new(0.8, vec![Side::Product; 16])?,
//! ];
//! let estimate = estimate_bennett_chandler(&trajectories, &BennettChandlerConfig::default())?;
//! assert_eq!(estimate.plateau, 1.0);
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - Goswami, R. (2025). *Efficient Exploration of Chemical Kinetics*.
//!   arXiv:2510.21368. <https://doi.org/10.48550/arXiv.2510.21368>
//! - Goswami, R., Gunde, M., and Jónsson, H. (2026). *Enhanced climbing image
//!   nudged elastic band method with Hessian eigenmode alignment*. Frontiers
//!   in Chemistry, 14, 1807063. <https://doi.org/10.3389/fchem.2026.1807063>
//! - Goswami, R., and Jónsson, H. (2026). *Adaptive Pruning for Increased
//!   Robustness and Reduced Computational Overhead in Gaussian Process
//!   Accelerated Saddle Point Searches*. ChemPhysChem, 27, e202500730.
//!   <https://doi.org/10.1002/cphc.202500730>
//! - Goswami, R., Masterov, M., Kamath, S., Peña-Torres, A., and Jónsson, H.
//!   (2025). *Efficient Implementation of Gaussian Process Regression
//!   Accelerated Saddle Point Searches with Application to Molecular
//!   Reactions*. Journal of Chemical Theory and Computation, 21(16),
//!   7935-7943. <https://doi.org/10.1021/acs.jctc.5c00866>
//! - Goswami, R. (2026). *Reproducible orchestration of best practices for
//!   reaction path optimization with the nudged elastic band*. MethodsX, 16,
//!   103899. <https://doi.org/10.1016/j.mex.2026.103899>
//! - Invernizzi, M., Piaggi, P. M., and Parrinello, M. (2020). *Unified
//!   Approach to Enhanced Sampling*. Physical Review X, 10, 041034.
//!   <https://doi.org/10.1103/PhysRevX.10.041034>
//! - Daw, M. S., and Chandross, M. (2021). *Sluggish diffusion in random
//!   equimolar FCC alloys*. Physical Review Materials, 5(4), 043603.
//!   <https://doi.org/10.1103/PhysRevMaterials.5.043603>

#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[macro_use]
mod config;
mod parallel;

pub mod adaptive_ohtst;
pub mod cu_reference;
pub mod defect_pair;
pub mod engine;
pub mod error;
pub mod ffs;
pub mod hyperplane;
pub mod kappa;
pub mod network;
pub mod npt;
pub mod ohtst;
pub mod opes;
pub mod pafi;
pub mod pair_network;
pub mod posterior;
pub mod ring;
pub use rgsaddle::solid_prefactor;
pub mod stats;

#[cfg(feature = "conf")]
pub mod conf;

#[cfg(feature = "capi")]
#[allow(missing_docs)]
pub mod capi;

pub use eindir_sample::{
    Chain, Constraint, Drawing, EnergyCap, Error as SampleError, EstimatorKind, Evaluation,
    GhmcConfig, HmcConfig, Kernel, Metric, NutsConfig, Sample, SamplePlan, Tangent, Target,
    WindowShape,
};
pub use engine::{
    DynamicsEngine, EindirSurface, ForceSurface, HyperplaneConstraint, StepReport,
    SurfaceVelocityPolicy, ThermostatConfig,
};
pub use error::FluxError;
pub use posterior::{SurfaceTarget, chain_seed, sample_surface, sample_surface_from};
