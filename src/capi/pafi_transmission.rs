//! PAFI transmission shooting over the C ABI (ABI minor 3).

use std::ffi::c_void;
use std::mem::size_of;
use std::slice;

use ndarray::Array1;
use rgsaddle::projector::Hyperplane;

use super::abi::{Failure, guard};
use super::{
    CPointSurface, RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR, RGFLUX_ABI_MISMATCH,
    RGFLUX_INVALID_PARAMETER, RGFLUX_SHAPE, RgfluxPointSurfaceFn, RgfluxVersion, as_i64_saturated,
};
use crate::kappa::first_crossing::Counting;
use crate::ohtst::{AnalyticSurfaceDynamics, TransmissionConfig, transmission_coefficient};
use crate::pafi::cartesian::check_dividing_plane;

/// First ABI minor that carries the PAFI transmission structs.
const PAFI_TRANSMISSION_MINOR: u32 = 3;

/// Settings for forward/backward shooting from a PAFI dividing plane.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxPafiTransmissionConfig {
    /// ABI version this value was built against.
    pub version: RgfluxVersion,
    /// `kT` in the surface energy unit.
    pub thermal: f64,
    /// Langevin friction; zero is Newtonian.
    pub friction: f64,
    /// BAOAB time step.
    pub time_step: f64,
    /// Steps in each half trajectory.
    pub steps: i64,
    /// Steps between state checks.
    pub check_every: i64,
    /// Equal-state checks needed for commitment; zero runs every step.
    pub commit: i64,
    /// Number of shots.
    pub shots: i64,
    /// Most blocks used for the standard error.
    pub blocks: i64,
    /// Random seed.
    pub seed: u64,
    /// Zero for Bennett-Chandler final-state counting, one for first crossing.
    pub counting: i32,
    /// Whether to hold modes returned by the surface.
    /// C callbacks return none.
    pub hold_excluded: i32,
}

/// PAFI transmission estimate and trajectory counts.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxPafiTransmissionReport {
    /// ABI version this value was built against.
    pub version: RgfluxVersion,
    /// Transmission coefficient.
    pub kappa: f64,
    /// Block standard error.
    pub error: f64,
    /// Maximum-free-energy plane selected from the band.
    pub dividing: i64,
    /// Assigned shots entering the estimate.
    pub shots: i64,
    /// Shots whose half trajectory was not assigned.
    pub unassigned: i64,
    /// Reactive shots.
    pub reactive: i64,
    /// Backward halves that recrossed.
    pub recrossed: i64,
    /// Surface evaluations.
    pub evaluations: i64,
}

fn version() -> RgfluxVersion {
    RgfluxVersion {
        major: RGFLUX_ABI_MAJOR,
        minor: RGFLUX_ABI_MINOR,
    }
}

/// Fill Bennett-Chandler defaults for PAFI transmission shooting.
///
/// # Safety
/// `config` is null or one writable configuration.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_transmission_config_default(
    config: *mut RgfluxPafiTransmissionConfig,
) -> i32 {
    guard(|| {
        if config.is_null() {
            return Err(Failure::parameter("PAFI transmission config"));
        }
        let default = TransmissionConfig::default().with_counting(Counting::Final);
        let value = RgfluxPafiTransmissionConfig {
            version: version(),
            thermal: default.thermal,
            friction: default.friction,
            time_step: default.time_step,
            steps: as_i64_saturated(default.steps),
            check_every: as_i64_saturated(default.check_every),
            commit: as_i64_saturated(default.commit),
            shots: as_i64_saturated(default.shots),
            blocks: as_i64_saturated(default.blocks),
            seed: default.seed,
            counting: 0,
            hold_excluded: i32::from(default.hold_excluded),
        };
        unsafe { config.write(value) };
        Ok(())
    })
}

/// Select the maximum-free-energy PAFI plane and shoot its retained samples.
///
/// The config must be stamped with this major and a minor from 3 up to the library's, or the call returns `RGFLUX_ABI_MISMATCH`.
/// A maximum at either end of the band is refused with `RGFLUX_INVALID_PARAMETER`: the shots assign their ends by side of the plane, and an endpoint has no state behind or ahead of it.
///
/// # Safety
/// `free_energy` has `n_planes` values; `points` and `normals` have `n_planes * n_dof`; `start_offsets` has `n_planes + 1` monotonically increasing entries beginning at zero; `starts` has `start_offsets[n_planes] * n_dof` values.
/// `masses` is null for unit masses or has `n_dof` values.
/// The callback writes one energy and `n_dof` gradient values and must not unwind.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgflux_pafi_transmission(
    config: *const RgfluxPafiTransmissionConfig,
    n_dof: i64,
    n_planes: i64,
    free_energy: *const f64,
    points: *const f64,
    normals: *const f64,
    start_offsets: *const i64,
    starts: *const f64,
    masses: *const f64,
    surface: Option<RgfluxPointSurfaceFn>,
    user: *mut c_void,
    report: *mut RgfluxPafiTransmissionReport,
) -> i32 {
    guard(|| {
        let invalid = |what: &str| Failure::new(RGFLUX_INVALID_PARAMETER, what);
        let shape = |what: &str| Failure::new(RGFLUX_SHAPE, what);
        if config.is_null()
            || free_energy.is_null()
            || points.is_null()
            || normals.is_null()
            || start_offsets.is_null()
            || starts.is_null()
        {
            return Err(Failure::parameter("PAFI transmission argument"));
        }
        if report.is_null() {
            return Err(Failure::report("PAFI transmission report"));
        }
        if n_dof <= 0 || n_planes <= 0 {
            return Err(invalid(
                "PAFI transmission needs positive n_dof and n_planes",
            ));
        }
        let Some(surface) = surface else {
            return Err(Failure::surface("PAFI transmission surface"));
        };
        let cfg = unsafe { &*config };
        if cfg.version.major != RGFLUX_ABI_MAJOR
            || cfg.version.minor < PAFI_TRANSMISSION_MINOR
            || cfg.version.minor > RGFLUX_ABI_MINOR
        {
            return Err(Failure::new(
                RGFLUX_ABI_MISMATCH,
                "PAFI transmission config needs ABI minor 3 or later of this major",
            ));
        }
        if cfg.steps <= 0
            || cfg.check_every <= 0
            || cfg.commit < 0
            || cfg.shots <= 0
            || cfg.blocks < 2
            || !matches!(cfg.counting, 0 | 1)
            || !matches!(cfg.hold_excluded, 0 | 1)
        {
            return Err(invalid("PAFI transmission config is out of range"));
        }
        let (n, planes) = (n_dof as usize, n_planes as usize);
        let Some(packed) = planes.checked_mul(n) else {
            return Err(shape("PAFI transmission planes overflow"));
        };
        if packed > isize::MAX as usize / size_of::<f64>()
            || planes >= isize::MAX as usize / size_of::<i64>()
        {
            return Err(shape("PAFI transmission planes exceed address space"));
        }
        let free = unsafe { slice::from_raw_parts(free_energy, planes) };
        if !free.iter().all(|v| v.is_finite()) {
            return Err(rgsaddle::error::SaddleError::NonFinite("PAFI free energy").into());
        }
        let mut dividing = 0;
        for i in 1..planes {
            if free[i] > free[dividing] {
                dividing = i;
            }
        }
        let mut shooting = TransmissionConfig::default()
            .with_thermal(cfg.thermal)
            .with_friction(cfg.friction)
            .with_time_step(cfg.time_step)
            .with_steps(cfg.steps as usize)
            .with_check_every(cfg.check_every as usize)
            .with_commit(cfg.commit as usize)
            .with_shots(cfg.shots as usize)
            .with_blocks(cfg.blocks as usize)
            .with_seed(cfg.seed)
            .with_counting(if cfg.counting == 0 {
                Counting::Final
            } else {
                Counting::FirstCrossing
            })
            .with_hold_excluded(cfg.hold_excluded != 0);
        check_dividing_plane(dividing, planes, &shooting)?;
        let offsets = unsafe { slice::from_raw_parts(start_offsets, planes + 1) };
        if offsets[0] != 0
            || offsets.iter().any(|&v| v < 0)
            || offsets.windows(2).any(|pair| pair[1] < pair[0])
        {
            return Err(shape("PAFI transmission start offsets"));
        }
        let (first, last) = (offsets[dividing] as usize, offsets[dividing + 1] as usize);
        if first == last {
            return Err(invalid("PAFI transmission dividing plane has no starts"));
        }
        let Some(total) = (offsets[planes] as usize).checked_mul(n) else {
            return Err(shape("PAFI transmission starts overflow"));
        };
        if total > isize::MAX as usize / size_of::<f64>() {
            return Err(shape("PAFI transmission starts exceed address space"));
        }
        let point_data = unsafe { slice::from_raw_parts(points, packed) };
        let normal_data = unsafe { slice::from_raw_parts(normals, packed) };
        let start_data = unsafe { slice::from_raw_parts(starts, total) };
        let plane = Hyperplane::new(
            Array1::from_vec(point_data[dividing * n..(dividing + 1) * n].to_vec()),
            Array1::from_vec(normal_data[dividing * n..(dividing + 1) * n].to_vec()),
        )?;
        let retained: Vec<Array1<f64>> = (first..last)
            .map(|i| Array1::from_vec(start_data[i * n..(i + 1) * n].to_vec()))
            .collect();
        if !masses.is_null() {
            shooting = shooting.with_masses(unsafe { slice::from_raw_parts(masses, n) }.to_vec());
        }
        let callback = CPointSurface {
            callback: surface,
            user,
            n_dof: n,
        };
        let mut dynamics = AnalyticSurfaceDynamics::new(&callback);
        let out = transmission_coefficient(&mut dynamics, &plane, &retained, &shooting)?;
        unsafe {
            report.write(RgfluxPafiTransmissionReport {
                version: version(),
                kappa: out.kappa,
                error: out.error,
                dividing: as_i64_saturated(dividing),
                shots: as_i64_saturated(out.shots),
                unassigned: as_i64_saturated(out.unassigned),
                reactive: as_i64_saturated(out.reactive),
                recrossed: as_i64_saturated(out.recrossed),
                evaluations: as_i64_saturated(out.evaluations),
            });
        }
        Ok(())
    })
}
