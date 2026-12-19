//! Cap'n Proto overlays from `rgconf` onto this crate's configs.
//!
//! `rate_capnp` scalars for PAFI and OH-TST already match the Rust
//! defaults, so a resolved struct can be copied onto
//! [`crate::pafi::PafiConfig::default`] or
//! [`crate::ohtst::LangevinConfig::default`]. A field whose schema literal
//! is not that default is an `Opt*` or a patch union: the `unset` arm
//! leaves the value already stored. [`crate::ffs::FfsConfig`] and the
//! LAMMPS MD initialize call therefore start from their Rust defaults and
//! take only the arms a patch sets.
//!
//! An empty message keeps 9 PAFI planes, 4000 samples, `time_step` 0.002,
//! 2000 OH-TST records, `time_step` 0.05, 256 FFS trials, `time_step`
//! 0.005, and the interfaces `[-0.5, 0.0, 0.5]`. An empty
//! `potential_capnp::lammpc_md_patch` keeps seed 1 and Cartesian
//! coordinates.
//!
//! Cap'n Proto scalar fields have no presence bit. A reader returns the
//! schema literal for every scalar the message left zero. Optional and
//! patch fields are unions, and this module writes those only when the
//! `value` (or `set`) arm is present.
//!
//! The C ABI in `include/rgflux.h` stays the flat `RgfluxPafiConfig` and
//! `RgfluxOhtstConfig` records. Those structs omit integrator, quench,
//! trajectory, and shooting fields the schemas carry, so this module does
//! not add C entry points and does not change the struct layouts the C
//! smoke tests measure.

use capnp::message::ReaderOptions;
use rgmin::{FireKind, Method};
use thiserror::Error;

use crate::ffs::FfsConfig;
use crate::ohtst::{LangevinConfig, PlaneIntegrator};
use crate::pafi::PafiConfig;
use crate::pafi::cartesian::{
    PafiConfig as CartesianPafiConfig, PafiIntegrator as CartesianIntegrator,
    PafiMeanForce as CartesianMeanForce,
};

/// Shared optional scalars and lists.
pub use rgconf::common_capnp;
/// Dynamics schema, including `FfsPatch`.
pub use rgconf::dynamics_capnp;
/// Potential schema, including `LammpcMdPatch`.
pub use rgconf::potential_capnp;
/// Rate schema: PAFI, OH-TST, and Bennett-Chandler.
pub use rgconf::rate_capnp;

/// `DynamicsConfig.boltzmannConstantEvPerK` in `dynamics.capnp`.
///
/// `ThermalSpec.temperatureK` is converted with this constant. The Rust
/// default `kT` of 0.02585 is the inherit arm, not `300 *` this value.
const BOLTZMANN_EV_PER_K: f64 = 8.617_333_262_145_177e-5;

const TRAVERSAL_LIMIT_IN_WORDS: usize = 8 * 1024 * 1024;
const NESTING_LIMIT: i32 = 64;

/// Failure while reading an `rgconf` message into an `rgflux` config.
#[derive(Debug, Error)]
pub enum ConfError {
    /// The buffer was empty or was not a single framed Cap'n Proto message.
    #[error("capnp decode error: {0}")]
    Capnp(#[from] capnp::Error),
    /// A union discriminant or enum value is not in the schema compiled into `rgconf`.
    #[error("unknown capnp enum discriminant: {0}")]
    NotInSchema(#[from] capnp::NotInSchema),
    /// A present field does not fit the `rgflux` config it would overlay.
    #[error("invalid rgconf field: {0}")]
    Invalid(String),
}

/// Coordinate frame of `lammpc_session_md_initialize`.
///
/// The initialize call uses Cartesian coordinates unless a patch says otherwise.
/// The schema literal of `LammpcMdConfig.coordinates` is mass-weighted, and
/// that literal is not applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LammpcMdCoordinates {
    /// Mass-weighted plane coordinates (`LammpcPlaneCoordinates.massWeighted`).
    MassWeighted,
    /// Cartesian coordinates, the initialize-call default.
    Cartesian,
}

/// Knobs of `lammpc_session_md_initialize` that a `LammpcMdPatch` may overlay.
///
/// [`Default`] is the initialize call, not the schema literal: seed 1,
/// Cartesian coordinates, friction 1, and thermal energy 1 (the product of
/// [`crate::engine::ThermostatConfig::default`] temperature and Boltzmann
/// constant). `time_step_ps` is 0 because the engine passes the caller's
/// step at initialize; the schema literal 0.001 is not applied.
///
/// Non-exhaustive: start from [`Self::default`] and chain the setters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LammpcMdOverrides {
    /// Integration step in picoseconds. Zero means the engine supplies `dt`.
    pub time_step_ps: f64,
    /// Thermal energy `kT` in eV.
    pub thermal_energy_ev: f64,
    /// Langevin friction in inverse picoseconds.
    pub friction_per_ps: f64,
    /// Seed passed to `lammpc_session_md_initialize`.
    pub seed: u64,
    /// Plane coordinate frame.
    pub coordinates: LammpcMdCoordinates,
}

impl Default for LammpcMdOverrides {
    fn default() -> Self {
        Self {
            time_step_ps: 0.0,
            thermal_energy_ev: 1.0,
            friction_per_ps: 1.0,
            seed: 1,
            coordinates: LammpcMdCoordinates::Cartesian,
        }
    }
}

with_setters!(LammpcMdOverrides {
    with_time_step_ps => time_step_ps: val f64,
    with_thermal_energy_ev => thermal_energy_ev: val f64,
    with_friction_per_ps => friction_per_ps: val f64,
    with_seed => seed: val u64,
    with_coordinates => coordinates: val LammpcMdCoordinates,
});

fn reader_options() -> ReaderOptions {
    let mut options = ReaderOptions::new();
    options.traversal_limit_in_words(Some(TRAVERSAL_LIMIT_IN_WORDS));
    options.nesting_limit(NESTING_LIMIT);
    options
}

fn message_from_bytes(
    bytes: &[u8],
) -> Result<capnp::message::Reader<capnp::serialize::OwnedSegments>, ConfError> {
    if bytes.is_empty() {
        return Err(ConfError::Invalid("empty Cap'n Proto buffer".to_string()));
    }
    capnp::serialize::read_message(bytes, reader_options()).map_err(ConfError::from)
}

fn positive_finite(value: f64, field: &'static str) -> Result<f64, ConfError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ConfError::Invalid(format!(
            "{field} must be finite and positive"
        )))
    }
}

fn nonnegative_finite(value: f64, field: &'static str) -> Result<f64, ConfError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ConfError::Invalid(format!(
            "{field} must be finite and non-negative"
        )))
    }
}

fn u32_as_usize(value: u32, field: &'static str) -> Result<usize, ConfError> {
    usize::try_from(value).map_err(|_| ConfError::Invalid(format!("{field} does not fit usize")))
}

fn u64_as_usize(value: u64, field: &'static str) -> Result<usize, ConfError> {
    usize::try_from(value).map_err(|_| ConfError::Invalid(format!("{field} does not fit usize")))
}

fn u32_at_least(value: u32, min: u32, field: &'static str) -> Result<usize, ConfError> {
    if value < min {
        return Err(ConfError::Invalid(format!(
            "{field} must be at least {min}"
        )));
    }
    u32_as_usize(value, field)
}

fn u64_at_least(value: u64, min: u64, field: &'static str) -> Result<usize, ConfError> {
    if value < min {
        return Err(ConfError::Invalid(format!(
            "{field} must be at least {min}"
        )));
    }
    u64_as_usize(value, field)
}

fn open_unit_interval(value: f64, field: &'static str) -> Result<f64, ConfError> {
    if value.is_finite() && value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err(ConfError::Invalid(format!(
            "{field} must be finite and in (0, 1)"
        )))
    }
}

/// Reject Geweke windows whose fractions sum to more than 1.
///
/// A sum of exactly 1 is kept. [`crate::stats::SERIES_FLAT_TOL`] is the
/// same slack the stats validator uses. Each fraction is checked on its own
/// before this runs.
fn stationarity_windows_fit(first: f64, last: f64) -> Result<(), ConfError> {
    let sum = first + last;
    if sum >= 1.0 && (sum - 1.0) > crate::stats::SERIES_FLAT_TOL {
        return Err(ConfError::Invalid(
            "stationarity fractions must sum to at most 1".to_string(),
        ));
    }
    Ok(())
}

fn set_opt_u32_at_least(
    slot: &mut usize,
    value: Option<u32>,
    min: u32,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = u32_at_least(value, min, field)?;
    }
    Ok(())
}

fn set_opt_u64_at_least(
    slot: &mut usize,
    value: Option<u64>,
    min: u64,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = u64_at_least(value, min, field)?;
    }
    Ok(())
}

fn opt_f64(reader: common_capnp::opt_float64::Reader<'_>) -> Result<Option<f64>, ConfError> {
    match reader.which()? {
        common_capnp::opt_float64::Unset(()) => Ok(None),
        common_capnp::opt_float64::Value(value) => Ok(Some(value)),
    }
}

fn opt_u32(reader: common_capnp::opt_u_int32::Reader<'_>) -> Result<Option<u32>, ConfError> {
    match reader.which()? {
        common_capnp::opt_u_int32::Unset(()) => Ok(None),
        common_capnp::opt_u_int32::Value(value) => Ok(Some(value)),
    }
}

fn opt_u64(reader: common_capnp::opt_u_int64::Reader<'_>) -> Result<Option<u64>, ConfError> {
    match reader.which()? {
        common_capnp::opt_u_int64::Unset(()) => Ok(None),
        common_capnp::opt_u_int64::Value(value) => Ok(Some(value)),
    }
}

fn set_opt_usize_u32(
    slot: &mut usize,
    value: Option<u32>,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = u32_as_usize(value, field)?;
    }
    Ok(())
}

fn set_opt_usize_u64(
    slot: &mut usize,
    value: Option<u64>,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = u64_as_usize(value, field)?;
    }
    Ok(())
}

fn set_opt_positive(
    slot: &mut f64,
    value: Option<f64>,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = positive_finite(value, field)?;
    }
    Ok(())
}

fn set_opt_nonnegative(
    slot: &mut f64,
    value: Option<f64>,
    field: &'static str,
) -> Result<(), ConfError> {
    if let Some(value) = value {
        *slot = nonnegative_finite(value, field)?;
    }
    Ok(())
}

fn set_opt_u64(slot: &mut u64, value: Option<u64>) {
    if let Some(value) = value {
        *slot = value;
    }
}

fn thermal_override(
    reader: rate_capnp::thermal_spec::Reader<'_>,
) -> Result<Option<f64>, ConfError> {
    match reader.which()? {
        rate_capnp::thermal_spec::Inherit(()) => Ok(None),
        rate_capnp::thermal_spec::ThermalEnergy(energy) => {
            Ok(Some(positive_finite(energy, "thermal energy")?))
        }
        rate_capnp::thermal_spec::TemperatureK(kelvin) => {
            let energy = positive_finite(kelvin, "temperatureK")? * BOLTZMANN_EV_PER_K;
            Ok(Some(positive_finite(energy, "kT from temperatureK")?))
        }
    }
}

fn overlay_opt_f64(
    slot: &mut Option<f64>,
    present: bool,
    reader: common_capnp::opt_float64::Reader<'_>,
    field: &'static str,
    nonnegative: bool,
) -> Result<(), ConfError> {
    if !present {
        return Ok(());
    }
    match opt_f64(reader)? {
        None => *slot = None,
        Some(value) if nonnegative => *slot = Some(nonnegative_finite(value, field)?),
        Some(value) => *slot = Some(positive_finite(value, field)?),
    }
    Ok(())
}

fn apply_pafi_header(
    reader: rate_capnp::pafi_config::Reader<'_>,
    max_rounds: &mut usize,
    seed: &mut u64,
    target_error: &mut Option<f64>,
) -> Result<(), ConfError> {
    let rounds = reader.get_max_rounds();
    if rounds < 1 {
        return Err(ConfError::Invalid(
            "maxRounds must be at least 1".to_string(),
        ));
    }
    *max_rounds = usize::from(rounds);
    *seed = reader.get_seed();
    overlay_opt_f64(
        target_error,
        reader.has_target_error(),
        reader.get_target_error()?,
        "targetError",
        true,
    )
}

fn apply_stats(
    stats: &mut crate::stats::StatsConfig,
    reader: rate_capnp::stats_config::Reader<'_>,
) -> Result<(), ConfError> {
    stats.min_batches = u32_at_least(reader.get_min_batches(), 2, "minBatches")?;
    stats.stationarity_first_fraction = open_unit_interval(
        reader.get_stationarity_first_fraction(),
        "stationarityFirstFraction",
    )?;
    stats.stationarity_last_fraction = open_unit_interval(
        reader.get_stationarity_last_fraction(),
        "stationarityLastFraction",
    )?;
    stationarity_windows_fit(
        stats.stationarity_first_fraction,
        stats.stationarity_last_fraction,
    )?;
    stats.max_z_score = positive_finite(reader.get_max_z_score(), "maxZScore")?;
    if reader.has_batch_size() {
        match opt_u32(reader.get_batch_size()?)? {
            None => stats.batch_size = None,
            Some(width) => stats.batch_size = Some(u32_at_least(width, 1, "batchSize")?),
        }
    }
    Ok(())
}

fn apply_mass_weighted(
    cfg: &mut PafiConfig,
    reader: rate_capnp::pafi_mass_weighted_config::Reader<'_>,
) -> Result<(), ConfError> {
    let mut next = cfg.clone();
    write_mass_weighted(&mut next, reader)?;
    *cfg = next;
    Ok(())
}

fn write_mass_weighted(
    cfg: &mut PafiConfig,
    reader: rate_capnp::pafi_mass_weighted_config::Reader<'_>,
) -> Result<(), ConfError> {
    cfg.burn_in_steps = u32_at_least(reader.get_burn_in_steps(), 1, "burnInSteps")?;
    cfg.sample_steps = u32_at_least(reader.get_sample_steps(), 2, "sampleSteps")?;
    if reader.has_time_step_fs() {
        // The schema names this field femtoseconds. `PafiConfig::time_step`
        // is the engine step in engine time units, so the number is stored
        // unchanged. Do not rescale it.
        set_opt_positive(
            &mut cfg.time_step,
            opt_f64(reader.get_time_step_fs()?)?,
            "timeStepFs",
        )?;
    }
    overlay_opt_f64(
        &mut cfg.zero_temperature_tol,
        reader.has_zero_temperature_rel_tol(),
        reader.get_zero_temperature_rel_tol()?,
        "zeroTemperatureRelTol",
        true,
    )?;
    if reader.has_stats() {
        apply_stats(&mut cfg.stats, reader.get_stats()?)?;
    }
    match reader.get_translation_invariance()?.which()? {
        rate_capnp::opt_axes::Unset(()) => {}
        rate_capnp::opt_axes::Value(mask) => {
            let mask = mask?;
            cfg.translation_invariance = Some([mask.get_x(), mask.get_y(), mask.get_z()]);
        }
    }
    if reader.has_thermostat_override() {
        return Err(ConfError::Invalid(
            "PafiMassWeightedConfig.thermostatOverride is not a field of PafiConfig".to_string(),
        ));
    }
    match reader.get_placement().which()? {
        rate_capnp::pafi_mass_weighted_config::placement::Fixed(fixed) => {
            let planes = fixed?.get_planes();
            if planes < 2 {
                return Err(ConfError::Invalid("planes must be at least 2".to_string()));
            }
            cfg.planes = usize::from(planes);
        }
        rate_capnp::pafi_mass_weighted_config::placement::Adaptive(adaptive) => {
            let _adaptive = adaptive?;
            return Err(ConfError::Invalid(
                "PafiMassWeightedConfig.placement.adaptive belongs to AdaptivePafiConfig, not PafiConfig"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn cartesian_integrator(kind: rate_capnp::PafiIntegrator) -> CartesianIntegrator {
    match kind {
        rate_capnp::PafiIntegrator::LeimkuhlerMatthews => CartesianIntegrator::LeimkuhlerMatthews,
        rate_capnp::PafiIntegrator::EulerMaruyama => CartesianIntegrator::EulerMaruyama,
    }
}

fn cartesian_mean_force(kind: rate_capnp::PafiMeanForce) -> CartesianMeanForce {
    match kind {
        rate_capnp::PafiMeanForce::ReferenceCode => CartesianMeanForce::ReferenceCode,
        rate_capnp::PafiMeanForce::PublishedEquation8 => CartesianMeanForce::PublishedEquation8,
    }
}

fn quench_method(kind: rgconf::optimizer_capnp::OptimizerMethod) -> Result<Method, ConfError> {
    Ok(match kind {
        rgconf::optimizer_capnp::OptimizerMethod::Lbfgs => Method::lbfgs(),
        rgconf::optimizer_capnp::OptimizerMethod::Fire => Method::fire(FireKind::V1),
        rgconf::optimizer_capnp::OptimizerMethod::Fire2 => Method::fire(FireKind::V2),
        rgconf::optimizer_capnp::OptimizerMethod::Cg => Method::polak_ribiere(),
        rgconf::optimizer_capnp::OptimizerMethod::QuickMin => Method::QuickMin,
        rgconf::optimizer_capnp::OptimizerMethod::SteepestDescent => Method::Steepest,
        rgconf::optimizer_capnp::OptimizerMethod::Ode12r => Method::Ode12r,
        rgconf::optimizer_capnp::OptimizerMethod::Rtr
        | rgconf::optimizer_capnp::OptimizerMethod::Samm
        | rgconf::optimizer_capnp::OptimizerMethod::LbfgsLineSearch
        | rgconf::optimizer_capnp::OptimizerMethod::SpectralCg
        | rgconf::optimizer_capnp::OptimizerMethod::BoxLbfgsB
        | rgconf::optimizer_capnp::OptimizerMethod::ProjectedGradient
        | rgconf::optimizer_capnp::OptimizerMethod::HighsLpQp
        | rgconf::optimizer_capnp::OptimizerMethod::Prfo => {
            return Err(ConfError::Invalid(
                "QuenchConfig.method has no rgmin::Method used by Cartesian PAFI".to_string(),
            ));
        }
    })
}

fn apply_quench(
    quench: &mut rgsaddle::relax::RelaxConfig,
    reader: rate_capnp::quench_config::Reader<'_>,
) -> Result<(), ConfError> {
    quench.method = quench_method(reader.get_method()?)?;
    if reader.has_force_tolerance() {
        set_opt_positive(
            &mut quench.force_tol,
            opt_f64(reader.get_force_tolerance()?)?,
            "forceTolerance",
        )?;
    }
    if reader.has_max_steps() {
        set_opt_usize_u32(
            &mut quench.max_steps,
            opt_u32(reader.get_max_steps()?)?,
            "maxSteps",
        )?;
    }
    quench.max_atom_move = positive_finite(reader.get_max_move(), "maxMove")?;
    quench.initial_step = positive_finite(reader.get_initial_step(), "initialStep")?;
    Ok(())
}

fn apply_cartesian(
    cfg: &mut CartesianPafiConfig,
    reader: rate_capnp::pafi_cartesian_config::Reader<'_>,
) -> Result<(), ConfError> {
    if reader.has_thermal()
        && let Some(thermal) = thermal_override(reader.get_thermal()?)?
    {
        cfg.thermal = thermal;
    }
    cfg.mobility = positive_finite(reader.get_mobility(), "mobility")?;
    cfg.time_step = positive_finite(reader.get_time_step(), "timeStep")?;
    cfg.thermalize = u32_as_usize(reader.get_burn_in_steps(), "burnInSteps")?;
    cfg.stride = u32_as_usize(reader.get_stride(), "stride")?;
    cfg.samples = u32_as_usize(reader.get_samples(), "samples")?;
    cfg.blocks = u32_as_usize(reader.get_blocks(), "blocks")?;
    cfg.trajectories = u32_as_usize(reader.get_trajectories(), "trajectories")?;
    cfg.integrator = cartesian_integrator(reader.get_integrator()?);
    cfg.mean_force = cartesian_mean_force(reader.get_mean_force()?);
    cfg.fix_com = reader.get_fix_com();
    cfg.retain = u32_as_usize(reader.get_retain(), "retain")?;
    overlay_opt_f64(
        &mut cfg.max_jump,
        reader.has_max_jump(),
        reader.get_max_jump()?,
        "maxJump",
        false,
    )?;
    if reader.has_quench() {
        apply_quench(&mut cfg.quench, reader.get_quench()?)?;
    }
    Ok(())
}

fn plane_integrator(kind: rate_capnp::PlaneIntegrator) -> PlaneIntegrator {
    match kind {
        rate_capnp::PlaneIntegrator::Baoab => PlaneIntegrator::Baoab,
        rate_capnp::PlaneIntegrator::Ghmc => PlaneIntegrator::Ghmc,
    }
}

fn apply_plane_sampling(
    cfg: &mut LangevinConfig,
    reader: rate_capnp::plane_sampling_config::Reader<'_>,
) -> Result<(), ConfError> {
    if reader.has_thermal()
        && let Some(thermal) = thermal_override(reader.get_thermal()?)?
    {
        cfg.thermal = thermal;
    }
    cfg.burn_in = u32_as_usize(reader.get_burn_in_steps(), "burnInSteps")?;
    cfg.stride = u32_as_usize(reader.get_stride(), "stride")?;
    cfg.records = u32_as_usize(reader.get_samples(), "samples")?;
    cfg.blocks = u32_as_usize(reader.get_blocks(), "blocks")?;
    cfg.seed = reader.get_seed();
    cfg.retain = u32_as_usize(reader.get_retain(), "retain")?;
    Ok(())
}

fn apply_plane_langevin(
    cfg: &mut LangevinConfig,
    reader: rate_capnp::plane_langevin_config::Reader<'_>,
) -> Result<(), ConfError> {
    cfg.time_step = positive_finite(reader.get_time_step(), "timeStep")?;
    cfg.friction = nonnegative_finite(reader.get_friction(), "friction")?;
    cfg.integrator = plane_integrator(reader.get_integrator()?);
    cfg.hold_excluded = reader.get_hold_excluded();
    match reader.get_control()?.which()? {
        rate_capnp::opt_harmonic_reference_config::Unset(()) => {}
        rate_capnp::opt_harmonic_reference_config::Value(reference) => {
            let _reference = reference?;
            return Err(ConfError::Invalid(
                "PlaneLangevinConfig.control needs a reference point, which is a run input and is not on the wire"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn reject_present(present: bool, field: &'static str) -> Result<(), ConfError> {
    if present {
        Err(ConfError::Invalid(format!(
            "{field} is not part of LangevinConfig"
        )))
    } else {
        Ok(())
    }
}

fn read_f64_list(reader: capnp::primitive_list::Reader<'_, f64>) -> Result<Vec<f64>, ConfError> {
    let mut values = Vec::with_capacity(u32_as_usize(reader.len(), "interfaces")?);
    for value in reader.iter() {
        if !value.is_finite() {
            return Err(ConfError::Invalid(
                "interface level is not finite".to_string(),
            ));
        }
        values.push(value);
    }
    if values.len() < 2 || values.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(ConfError::Invalid(
            "FFS interfaces must be strictly increasing and at least two".to_string(),
        ));
    }
    Ok(values)
}

/// Decode a framed `rate.capnp` `PafiConfig` onto [`PafiConfig::default`].
///
/// The `massWeightedMultiplier` arm overlays [`PafiConfig`]. The
/// `cartesianProjectedGradient` arm is rejected; use
/// [`pafi_cartesian_from_capnp_bytes`] for that estimator. An `unset`
/// estimator leaves the plane count, sample count, and time step of `cfg`'s
/// starting value, which [`pafi_from_capnp_bytes`] sets from
/// [`PafiConfig::default`] (9 planes, 4000 samples, `time_step` 0.002).
/// `timeStepFs` and `zeroTemperatureRelTol` are written only when their
/// optional arm is `value`. `timeStepFs` is copied into `time_step` with
/// no unit conversion: the engine reads that number in engine time units.
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] for an empty or truncated buffer,
/// [`ConfError::NotInSchema`] for an unknown discriminant, and
/// [`ConfError::Invalid`] when the message selects the Cartesian estimator,
/// adaptive plane placement, or a non-finite optional float.
pub fn pafi_from_capnp_bytes(bytes: &[u8]) -> Result<PafiConfig, ConfError> {
    let message = message_from_bytes(bytes)?;
    let mut cfg = PafiConfig::default();
    apply_pafi_config(&mut cfg, message.get_root()?)?;
    Ok(cfg)
}

/// Overlay a `rate.capnp` `PafiConfig` reader onto `cfg`.
///
/// See [`pafi_from_capnp_bytes`] for which fields move. Non-optional scalars
/// on the message (`maxRounds`, `seed`, and the scalars of a present
/// mass-weighted arm) replace `cfg`. Absent optional fields do not.
/// On error, `cfg` is left unchanged.
///
/// # Errors
///
/// Same as [`pafi_from_capnp_bytes`].
pub fn apply_pafi_config(
    cfg: &mut PafiConfig,
    reader: rate_capnp::pafi_config::Reader<'_>,
) -> Result<(), ConfError> {
    let mut next = cfg.clone();
    write_pafi_config(&mut next, reader)?;
    *cfg = next;
    Ok(())
}

fn write_pafi_config(
    cfg: &mut PafiConfig,
    reader: rate_capnp::pafi_config::Reader<'_>,
) -> Result<(), ConfError> {
    apply_pafi_header(
        reader,
        &mut cfg.max_rounds,
        &mut cfg.seed,
        &mut cfg.target_error,
    )?;
    match reader.get_estimator().which()? {
        rate_capnp::pafi_config::estimator::Unset(()) => {}
        rate_capnp::pafi_config::estimator::CartesianProjectedGradient(cartesian) => {
            let _cartesian = cartesian?;
            return Err(ConfError::Invalid(
                "PafiConfig.estimator.cartesianProjectedGradient is pafi::cartesian::PafiConfig; call pafi_cartesian_from_capnp_bytes"
                    .to_string(),
            ));
        }
        rate_capnp::pafi_config::estimator::MassWeightedMultiplier(mass) => {
            apply_mass_weighted(cfg, mass?)?;
        }
    }
    Ok(())
}

/// Decode a framed `rate.capnp` `PafiConfig` onto
/// [`crate::pafi::cartesian::PafiConfig::default`].
///
/// The Rust struct is [`crate::pafi::cartesian::PafiConfig`], not a separate
/// `PafiCartesianConfig` type. `burnInSteps` is stored in `thermalize`.
/// An `unset` estimator leaves that default, including `time_step` 0.001,
/// 200 samples, and `max_jump` of 0.4. `maxJump` is cleared only when the
/// message sets the optional arm to `unset`.
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] for an empty or truncated buffer,
/// [`ConfError::NotInSchema`] for an unknown discriminant, and
/// [`ConfError::Invalid`] when the message selects the mass-weighted
/// estimator or a quench method Cartesian PAFI does not run.
pub fn pafi_cartesian_from_capnp_bytes(bytes: &[u8]) -> Result<CartesianPafiConfig, ConfError> {
    let message = message_from_bytes(bytes)?;
    let reader = message.get_root::<rate_capnp::pafi_config::Reader<'_>>()?;
    let mut cfg = CartesianPafiConfig::default();
    apply_pafi_header(
        reader,
        &mut cfg.max_rounds,
        &mut cfg.seed,
        &mut cfg.target_error,
    )?;
    match reader.get_estimator().which()? {
        rate_capnp::pafi_config::estimator::Unset(()) => {}
        rate_capnp::pafi_config::estimator::CartesianProjectedGradient(cartesian) => {
            apply_cartesian(&mut cfg, cartesian?)?;
        }
        rate_capnp::pafi_config::estimator::MassWeightedMultiplier(mass) => {
            let _mass = mass?;
            return Err(ConfError::Invalid(
                "PafiConfig.estimator.massWeightedMultiplier is pafi::PafiConfig; call pafi_from_capnp_bytes"
                    .to_string(),
            ));
        }
    }
    Ok(cfg)
}

/// Decode a framed `rate.capnp` `OhTstConfig` onto [`LangevinConfig::default`].
///
/// `PlaneSamplingConfig.samples` is the record count. `PlaneLangevinConfig`
/// supplies the time step, friction, integrator, and held directions when
/// the sampler arm is `analyticLangevin`. `adaptiveMaxIterations` and
/// `adaptiveMaxPlanes` are scalars on the message and are not fields of
/// [`LangevinConfig`], so they are left unread. A set optimizer, work,
/// basin, transmission, anharmonic, or LAMMPS sampler arm is rejected
/// rather than dropped.
///
/// An empty message leaves 2000 records and `time_step` 0.05.
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] for an empty or truncated buffer,
/// [`ConfError::NotInSchema`] for an unknown discriminant, and
/// [`ConfError::Invalid`] for a sampler or stage this config cannot store,
/// including a harmonic control whose reference point is not on the wire.
pub fn langevin_from_ohtst_capnp_bytes(bytes: &[u8]) -> Result<LangevinConfig, ConfError> {
    let message = message_from_bytes(bytes)?;
    let reader = message.get_root::<rate_capnp::oh_tst_config::Reader<'_>>()?;
    let mut cfg = LangevinConfig::default();
    if reader.has_sampling() {
        apply_plane_sampling(&mut cfg, reader.get_sampling()?)?;
    }
    match reader.get_sampler().which()? {
        rate_capnp::oh_tst_config::sampler::Unset(()) => {}
        rate_capnp::oh_tst_config::sampler::AnalyticLangevin(langevin) => {
            apply_plane_langevin(&mut cfg, langevin?)?;
        }
        rate_capnp::oh_tst_config::sampler::Lammps(lammps) => {
            let _lammps = lammps?;
            return Err(ConfError::Invalid(
                "OhTstConfig.sampler.lammps is not LangevinConfig".to_string(),
            ));
        }
    }
    reject_present(reader.has_optimizer(), "OhTstConfig.optimizer")?;
    reject_present(reader.has_work(), "OhTstConfig.work")?;
    reject_present(reader.has_basin(), "OhTstConfig.basin")?;
    reject_present(reader.has_transmission(), "OhTstConfig.transmission")?;
    reject_present(reader.has_anharmonic(), "OhTstConfig.anharmonic")?;
    Ok(cfg)
}

/// Overlay a `dynamics.capnp` `FfsPatch` onto `cfg`.
///
/// Only arms set to `value` are written. An empty patch leaves
/// [`FfsConfig::default`]: 256 trials, `time_step` 0.005, and interfaces
/// `[-0.5, 0.0, 0.5]`. `temperatureK`, `basinEscapeSteps`, and
/// `thermostatOverride` are not fields of [`FfsConfig`]; a set arm is an
/// error. `timeStepFs` is copied into `time_step` with no unit conversion.
/// On error, `cfg` is left unchanged.
///
/// # Errors
///
/// Returns [`ConfError::NotInSchema`] for an unknown discriminant and
/// [`ConfError::Invalid`] for a non-finite interface, a list that is not
/// strictly increasing, a count outside the engine bounds, or a patch
/// field [`FfsConfig`] cannot store.
pub fn apply_ffs_patch(
    cfg: &mut FfsConfig,
    patch: dynamics_capnp::ffs_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let mut next = cfg.clone();
    write_ffs_patch(&mut next, patch)?;
    *cfg = next;
    Ok(())
}

fn write_ffs_patch(
    cfg: &mut FfsConfig,
    patch: dynamics_capnp::ffs_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if patch.has_temperature_k() && opt_f64(patch.get_temperature_k()?)?.is_some() {
        return Err(ConfError::Invalid(
            "FfsPatch.temperatureK is not a field of FfsConfig".to_string(),
        ));
    }
    if patch.has_lambda_interfaces() {
        match patch.get_lambda_interfaces()?.which()? {
            common_capnp::opt_float64_list::Unset(()) => {}
            common_capnp::opt_float64_list::Value(levels) => {
                cfg.interfaces = read_f64_list(levels?)?;
            }
        }
    }
    if patch.has_trials_per_interface() {
        set_opt_u32_at_least(
            &mut cfg.trials_per_interface,
            opt_u32(patch.get_trials_per_interface()?)?,
            1,
            "trialsPerInterface",
        )?;
    }
    if patch.has_basin_escape_steps() && opt_u32(patch.get_basin_escape_steps()?)?.is_some() {
        return Err(ConfError::Invalid(
            "FfsPatch.basinEscapeSteps is not a field of FfsConfig".to_string(),
        ));
    }
    if patch.has_time_step_fs() {
        // Same rule as mass-weighted PAFI: the schema says femtoseconds,
        // and the engine consumes `time_step` in engine time units.
        set_opt_positive(
            &mut cfg.time_step,
            opt_f64(patch.get_time_step_fs()?)?,
            "timeStepFs",
        )?;
    }
    if patch.has_thermostat_override() {
        return Err(ConfError::Invalid(
            "FfsPatch.thermostatOverride is not a field of FfsConfig".to_string(),
        ));
    }
    if patch.has_points_per_interface() {
        set_opt_u32_at_least(
            &mut cfg.points_per_interface,
            opt_u32(patch.get_points_per_interface()?)?,
            2,
            "pointsPerInterface",
        )?;
    }
    if patch.has_max_trial_steps() {
        set_opt_u64_at_least(
            &mut cfg.max_trial_steps,
            opt_u64(patch.get_max_trial_steps()?)?,
            1,
            "maxTrialSteps",
        )?;
    }
    if patch.has_flux_steps() {
        set_opt_u64_at_least(
            &mut cfg.max_flux_steps,
            opt_u64(patch.get_flux_steps()?)?,
            1,
            "fluxSteps",
        )?;
    }
    if patch.has_burn_in_steps() {
        set_opt_usize_u64(
            &mut cfg.burn_in_steps,
            opt_u64(patch.get_burn_in_steps()?)?,
            "burnInSteps",
        )?;
    }
    if patch.has_seed() {
        set_opt_u64(&mut cfg.seed, opt_u64(patch.get_seed()?)?);
    }
    Ok(())
}

/// Read a framed `FfsPatch` and pass it to [`apply_ffs_patch`].
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] for an empty or truncated buffer, and the
/// errors of [`apply_ffs_patch`].
pub fn apply_ffs_patch_bytes(cfg: &mut FfsConfig, bytes: &[u8]) -> Result<(), ConfError> {
    let message = message_from_bytes(bytes)?;
    apply_ffs_patch(cfg, message.get_root()?)
}

fn apply_coordinate(
    slot: &mut LammpcMdCoordinates,
    reader: potential_capnp::opt_lammpc_plane_coordinates::Reader<'_>,
) -> Result<(), ConfError> {
    match reader.which()? {
        potential_capnp::opt_lammpc_plane_coordinates::Unset(()) => Ok(()),
        potential_capnp::opt_lammpc_plane_coordinates::Value(kind) => {
            *slot = match kind? {
                potential_capnp::LammpcPlaneCoordinates::MassWeighted => {
                    LammpcMdCoordinates::MassWeighted
                }
                potential_capnp::LammpcPlaneCoordinates::Cartesian => {
                    LammpcMdCoordinates::Cartesian
                }
            };
            Ok(())
        }
    }
}

/// Overlay a `potential.capnp` `LammpcMdPatch` reader onto `cfg`.
///
/// Each arm is written only when it is `value`. An empty patch leaves
/// seed 1 and [`LammpcMdCoordinates::Cartesian`]. On error, `cfg` is left
/// unchanged.
///
/// # Errors
///
/// Returns [`ConfError::NotInSchema`] for an unknown discriminant and
/// [`ConfError::Invalid`] for a non-finite step, energy, or friction.
pub fn apply_lammpc_md_patch(
    cfg: &mut LammpcMdOverrides,
    patch: potential_capnp::lammpc_md_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let mut next = *cfg;
    write_lammpc_md_patch(&mut next, patch)?;
    *cfg = next;
    Ok(())
}

fn write_lammpc_md_patch(
    cfg: &mut LammpcMdOverrides,
    patch: potential_capnp::lammpc_md_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if patch.has_time_step_ps() {
        set_opt_positive(
            &mut cfg.time_step_ps,
            opt_f64(patch.get_time_step_ps()?)?,
            "timeStepPs",
        )?;
    }
    if patch.has_thermal_energy_ev() {
        set_opt_positive(
            &mut cfg.thermal_energy_ev,
            opt_f64(patch.get_thermal_energy_ev()?)?,
            "thermalEnergyEv",
        )?;
    }
    if patch.has_friction_per_ps() {
        set_opt_nonnegative(
            &mut cfg.friction_per_ps,
            opt_f64(patch.get_friction_per_ps()?)?,
            "frictionPerPs",
        )?;
    }
    if patch.has_seed() {
        set_opt_u64(&mut cfg.seed, opt_u64(patch.get_seed()?)?);
    }
    if patch.has_coordinates() {
        apply_coordinate(&mut cfg.coordinates, patch.get_coordinates()?)?;
    }
    Ok(())
}

/// Read a framed `LammpcMdPatch` and pass it to [`apply_lammpc_md_patch`].
///
/// The engine module that owns the private C `LammpcMdConfig` is behind the
/// `lammpc` feature. This overlay is the same record either way: seed 1 and
/// Cartesian coordinates unless the patch sets them.
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] for an empty or truncated buffer, and the
/// errors of [`apply_lammpc_md_patch`].
pub fn apply_lammpc_md_patch_bytes(
    cfg: &mut LammpcMdOverrides,
    bytes: &[u8],
) -> Result<(), ConfError> {
    let message = message_from_bytes(bytes)?;
    apply_lammpc_md_patch(cfg, message.get_root()?)
}

#[cfg(test)]
mod tests {
    use super::{
        FfsConfig, LammpcMdCoordinates, LammpcMdOverrides, apply_ffs_patch_bytes,
        apply_lammpc_md_patch_bytes, dynamics_capnp, langevin_from_ohtst_capnp_bytes,
        pafi_cartesian_from_capnp_bytes, pafi_from_capnp_bytes, potential_capnp, rate_capnp,
    };

    fn framed(message: &capnp::message::Builder<capnp::message::HeapAllocator>) -> Vec<u8> {
        let mut bytes = Vec::new();
        capnp::serialize::write_message(&mut bytes, message).unwrap();
        bytes
    }

    #[test]
    fn empty_pafi_keeps_nine_planes_four_thousand_samples_and_time_step() {
        let mut message = capnp::message::Builder::new_default();
        message.init_root::<rate_capnp::pafi_config::Builder>();
        let cfg = pafi_from_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.planes, 9);
        assert_eq!(cfg.sample_steps, 4000);
        assert_eq!(cfg.time_step, 0.002);
        assert_eq!(cfg.target_error, None);
        assert_eq!(cfg.zero_temperature_tol, None);
    }

    #[test]
    fn mass_weighted_pafi_patch_overrides_steps_planes_and_time_step() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<rate_capnp::pafi_config::Builder>();
            let mut mass = root
                .reborrow()
                .get_estimator()
                .init_mass_weighted_multiplier();
            mass.set_sample_steps(80);
            mass.reborrow().init_time_step_fs().set_value(0.01);
            mass.reborrow().get_placement().init_fixed().set_planes(3);
        }
        let cfg = pafi_from_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.planes, 3);
        assert_eq!(cfg.sample_steps, 80);
        assert_eq!(cfg.time_step, 0.01);
        assert_eq!(cfg.burn_in_steps, 500);
    }

    #[test]
    fn empty_pafi_cartesian_keeps_surface_defaults() {
        let mut message = capnp::message::Builder::new_default();
        message.init_root::<rate_capnp::pafi_config::Builder>();
        let cfg = pafi_cartesian_from_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.time_step, 1.0e-3);
        assert_eq!(cfg.samples, 200);
        assert_eq!(cfg.thermalize, 200);
        assert_eq!(cfg.mobility, 1.0);
        assert_eq!(cfg.max_jump, Some(0.4));
        assert_eq!(cfg.thermal, 0.02585);
    }

    #[test]
    fn pafi_estimators_do_not_cross_decode() {
        let mut mass_message = capnp::message::Builder::new_default();
        {
            let root = mass_message.init_root::<rate_capnp::pafi_config::Builder>();
            root.get_estimator().init_mass_weighted_multiplier();
        }
        let mass_bytes = framed(&mass_message);
        assert!(pafi_cartesian_from_capnp_bytes(&mass_bytes).is_err());
        assert!(pafi_from_capnp_bytes(&mass_bytes).is_ok());

        let mut cartesian_message = capnp::message::Builder::new_default();
        {
            let root = cartesian_message.init_root::<rate_capnp::pafi_config::Builder>();
            root.get_estimator().init_cartesian_projected_gradient();
        }
        let cartesian_bytes = framed(&cartesian_message);
        assert!(pafi_from_capnp_bytes(&cartesian_bytes).is_err());
        let cfg = pafi_cartesian_from_capnp_bytes(&cartesian_bytes).unwrap();
        assert_eq!(cfg.thermalize, 200);
        assert_eq!(cfg.time_step, 1.0e-3);
    }

    #[test]
    fn empty_ohtst_keeps_two_thousand_records_and_time_step() {
        let mut message = capnp::message::Builder::new_default();
        message.init_root::<rate_capnp::oh_tst_config::Builder>();
        let cfg = langevin_from_ohtst_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.records, 2000);
        assert_eq!(cfg.time_step, 0.05);
        assert_eq!(cfg.burn_in, 500);
        assert_eq!(cfg.friction, 1.0);
    }

    #[test]
    fn analytic_langevin_ohtst_overrides_records_and_time_step() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<rate_capnp::oh_tst_config::Builder>();
            root.reborrow().init_sampling().set_samples(32);
            let mut walk = root.get_sampler().init_analytic_langevin();
            walk.set_time_step(0.02);
            walk.set_friction(2.5);
        }
        let cfg = langevin_from_ohtst_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.records, 32);
        assert_eq!(cfg.time_step, 0.02);
        assert_eq!(cfg.friction, 2.5);
        assert_eq!(cfg.thermal, 0.02585);
    }

    #[test]
    fn empty_ffs_patch_keeps_256_trials_and_time_step() {
        let mut message = capnp::message::Builder::new_default();
        message.init_root::<dynamics_capnp::ffs_patch::Builder>();
        let mut cfg = FfsConfig::default();
        apply_ffs_patch_bytes(&mut cfg, &framed(&message)).unwrap();
        assert_eq!(cfg.trials_per_interface, 256);
        assert_eq!(cfg.time_step, 0.005);
        assert_eq!(cfg.interfaces, vec![-0.5, 0.0, 0.5]);
        assert_eq!(cfg.points_per_interface, 128);
    }

    #[test]
    fn ffs_patch_overrides_trials_time_step_and_interfaces() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<dynamics_capnp::ffs_patch::Builder>();
            root.reborrow().init_trials_per_interface().set_value(7);
            root.reborrow().init_time_step_fs().set_value(0.02);
            let mut levels = root.init_lambda_interfaces().init_value(2);
            levels.set(0, -0.2);
            levels.set(1, 0.2);
        }
        let mut cfg = FfsConfig::default();
        apply_ffs_patch_bytes(&mut cfg, &framed(&message)).unwrap();
        assert_eq!(cfg.trials_per_interface, 7);
        assert_eq!(cfg.time_step, 0.02);
        assert_eq!(cfg.interfaces, vec![-0.2, 0.2]);
        assert_eq!(cfg.points_per_interface, 128);
        assert_eq!(cfg.max_flux_steps, 200_000);
    }

    #[test]
    fn empty_lammpc_md_patch_keeps_seed_and_cartesian_coordinates() {
        let mut message = capnp::message::Builder::new_default();
        message.init_root::<potential_capnp::lammpc_md_patch::Builder>();
        let mut cfg = LammpcMdOverrides::default();
        apply_lammpc_md_patch_bytes(&mut cfg, &framed(&message)).unwrap();
        assert_eq!(cfg.seed, 1);
        assert_eq!(cfg.coordinates, LammpcMdCoordinates::Cartesian);
        assert_eq!(cfg.thermal_energy_ev, 1.0);
        assert_eq!(cfg.friction_per_ps, 1.0);
        assert_eq!(cfg.time_step_ps, 0.0);
    }

    #[test]
    fn lammpc_md_patch_overrides_seed_coordinates_and_step() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<potential_capnp::lammpc_md_patch::Builder>();
            root.reborrow().init_seed().set_value(9);
            root.reborrow()
                .init_coordinates()
                .set_value(potential_capnp::LammpcPlaneCoordinates::MassWeighted);
            root.reborrow().init_time_step_ps().set_value(0.004);
            root.reborrow().init_thermal_energy_ev().set_value(0.1);
            root.init_friction_per_ps().set_value(3.0);
        }
        let mut cfg = LammpcMdOverrides::default();
        apply_lammpc_md_patch_bytes(&mut cfg, &framed(&message)).unwrap();
        assert_eq!(cfg.seed, 9);
        assert_eq!(cfg.coordinates, LammpcMdCoordinates::MassWeighted);
        assert_eq!(cfg.time_step_ps, 0.004);
        assert_eq!(cfg.thermal_energy_ev, 0.1);
        assert_eq!(cfg.friction_per_ps, 3.0);
    }

    fn caller_pafi() -> crate::pafi::PafiConfig {
        crate::pafi::PafiConfig::default()
            .with_max_rounds(8)
            .with_seed(3)
            .with_planes(11)
            .with_sample_steps(90)
            .with_burn_in_steps(7)
            .with_time_step(0.03)
    }

    fn assert_pafi_rejected(fill: impl FnOnce(rate_capnp::pafi_config::Builder<'_>)) {
        let mut message = capnp::message::Builder::new_default();
        fill(message.init_root());
        let mut cfg = caller_pafi();
        let snapshot = cfg.clone();
        let bytes = framed(&message);
        let decoded = super::message_from_bytes(&bytes).unwrap();
        let err = super::apply_pafi_config(&mut cfg, decoded.get_root().unwrap()).unwrap_err();
        assert!(matches!(err, super::ConfError::Invalid(_)), "{err}");
        assert_eq!(cfg, snapshot);
    }

    #[test]
    fn time_step_fs_is_stored_in_engine_units() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<rate_capnp::pafi_config::Builder>();
            let mut mass = root
                .reborrow()
                .get_estimator()
                .init_mass_weighted_multiplier();
            mass.set_sample_steps(80);
            mass.reborrow().init_time_step_fs().set_value(1.25);
            let mut stats = mass.reborrow().init_stats();
            stats.set_min_batches(4);
            stats.set_stationarity_first_fraction(0.2);
            stats.set_stationarity_last_fraction(0.3);
            stats.set_max_z_score(2.5);
            stats.init_batch_size().set_value(8);
        }
        let cfg = pafi_from_capnp_bytes(&framed(&message)).unwrap();
        assert_eq!(cfg.time_step, 1.25);
        assert_eq!(cfg.sample_steps, 80);
        assert_eq!(cfg.stats.min_batches, 4);
        assert_eq!(cfg.stats.stationarity_first_fraction, 0.2);
        assert_eq!(cfg.stats.stationarity_last_fraction, 0.3);
        assert_eq!(cfg.stats.max_z_score, 2.5);
        assert_eq!(cfg.stats.batch_size, Some(8));

        let mut ffs_message = capnp::message::Builder::new_default();
        ffs_message
            .init_root::<dynamics_capnp::ffs_patch::Builder>()
            .init_time_step_fs()
            .set_value(1.25);
        let mut ffs = FfsConfig::default();
        apply_ffs_patch_bytes(&mut ffs, &framed(&ffs_message)).unwrap();
        assert_eq!(ffs.time_step, 1.25);
    }

    #[test]
    fn rejected_mass_weighted_overlay_keeps_the_caller_config() {
        assert_pafi_rejected(|mut root| {
            root.set_max_rounds(2);
            root.set_seed(99);
            let mut mass = root
                .reborrow()
                .get_estimator()
                .init_mass_weighted_multiplier();
            mass.set_sample_steps(1);
            mass.reborrow().init_time_step_fs().set_value(1.25);
            mass.reborrow().get_placement().init_fixed().set_planes(3);
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .set_burn_in_steps(0);
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .get_placement()
                .init_fixed()
                .set_planes(1);
        });
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            assert_pafi_rejected(|root| {
                root.get_estimator()
                    .init_mass_weighted_multiplier()
                    .init_time_step_fs()
                    .set_value(bad);
            });
        }
        for bad in [f64::NAN, f64::INFINITY, -0.1] {
            assert_pafi_rejected(|root| {
                root.get_estimator()
                    .init_mass_weighted_multiplier()
                    .init_zero_temperature_rel_tol()
                    .set_value(bad);
            });
        }
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .init_stats()
                .set_min_batches(1);
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .init_stats()
                .set_stationarity_first_fraction(1.0);
        });
        assert_pafi_rejected(|root| {
            let mut stats = root
                .get_estimator()
                .init_mass_weighted_multiplier()
                .init_stats();
            stats.set_stationarity_first_fraction(0.6);
            stats.set_stationarity_last_fraction(0.6);
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .init_stats()
                .init_batch_size()
                .set_value(0);
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .init_thermostat_override();
        });
        assert_pafi_rejected(|root| {
            root.get_estimator()
                .init_mass_weighted_multiplier()
                .get_placement()
                .init_adaptive();
        });
        assert_pafi_rejected(|mut root| {
            root.set_max_rounds(0);
            root.set_seed(99);
        });
        assert_pafi_rejected(|mut root| {
            root.set_max_rounds(2);
            root.get_estimator().init_cartesian_projected_gradient();
        });
    }

    fn caller_ffs() -> FfsConfig {
        FfsConfig::default()
            .with_trials_per_interface(9)
            .with_time_step(0.008)
            .with_points_per_interface(12)
            .with_max_trial_steps(40)
            .with_max_flux_steps(50)
            .with_interfaces(vec![-1.0, 1.0])
    }

    fn assert_ffs_rejected(fill: impl FnOnce(dynamics_capnp::ffs_patch::Builder<'_>)) {
        let mut message = capnp::message::Builder::new_default();
        fill(message.init_root());
        let mut cfg = caller_ffs();
        let snapshot = cfg.clone();
        let err = apply_ffs_patch_bytes(&mut cfg, &framed(&message)).unwrap_err();
        assert!(matches!(err, super::ConfError::Invalid(_)), "{err}");
        assert_eq!(cfg, snapshot);
    }

    #[test]
    fn rejected_ffs_patch_keeps_the_caller_config() {
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(0);
            root.init_time_step_fs().set_value(1.25);
        });
        assert_ffs_rejected(|root| {
            root.init_points_per_interface().set_value(1);
        });
        assert_ffs_rejected(|root| {
            root.init_max_trial_steps().set_value(0);
        });
        assert_ffs_rejected(|root| {
            root.init_flux_steps().set_value(0);
        });
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.004] {
            assert_ffs_rejected(|root| {
                root.init_time_step_fs().set_value(bad);
            });
        }
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(4);
            let mut levels = root.init_lambda_interfaces().init_value(2);
            levels.set(0, f64::NAN);
            levels.set(1, 1.0);
        });
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(4);
            let mut levels = root.init_lambda_interfaces().init_value(2);
            levels.set(0, 0.5);
            levels.set(1, 0.5);
        });
        assert_ffs_rejected(|root| {
            root.init_lambda_interfaces().init_value(1).set(0, 0.0);
        });
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(4);
            root.init_basin_escape_steps().set_value(3);
        });
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(4);
            root.init_thermostat_override();
        });
        assert_ffs_rejected(|mut root| {
            root.reborrow().init_trials_per_interface().set_value(4);
            root.init_temperature_k().set_value(300.0);
        });
    }

    #[test]
    fn ffs_burn_in_zero_is_a_real_step_count() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<dynamics_capnp::ffs_patch::Builder>();
            root.reborrow().init_burn_in_steps().set_value(0);
            root.init_time_step_fs().set_value(1.25);
        }
        let mut cfg = FfsConfig::default().with_burn_in_steps(12);
        apply_ffs_patch_bytes(&mut cfg, &framed(&message)).unwrap();
        assert_eq!(cfg.burn_in_steps, 0);
        assert_eq!(cfg.time_step, 1.25);
    }

    #[test]
    fn rejected_lammpc_patch_keeps_the_caller_config() {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut root = message.init_root::<potential_capnp::lammpc_md_patch::Builder>();
            root.reborrow().init_seed().set_value(9);
            root.reborrow().init_time_step_ps().set_value(0.004);
            root.init_friction_per_ps().set_value(f64::NAN);
        }
        let mut cfg = LammpcMdOverrides::default()
            .with_seed(4)
            .with_time_step_ps(0.002);
        let snapshot = cfg;
        let err = apply_lammpc_md_patch_bytes(&mut cfg, &framed(&message)).unwrap_err();
        assert!(matches!(err, super::ConfError::Invalid(_)), "{err}");
        assert_eq!(cfg, snapshot);
    }
}
