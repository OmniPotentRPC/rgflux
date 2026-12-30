//! C ABI of the rate and free-energy methods. See `include/rgflux.h`.
//!
//! Cartesian PAFI is here. [`ohtst`], [`hyperplane`] and
//! [`bennett_chandler`] hold the other methods, and [`abi`] the entry
//! points a host resolves when it loads the library at run time. Status
//! codes, wire layouts and callbacks match `rgsaddle`.
use self::abi::{Failure, guard, guard_handle};
use crate::pafi::cartesian::{FreeEnergyProfile, HyperplaneAverage, PafiConfig, pafi_profile};
use ndarray::{Array1, ArrayView1};
use rgsaddle::arc_path::ArcPath;
use rgsaddle::error::SaddleError;
use rgsaddle::minmode::PointSurface;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::slice;

pub mod abi;
pub mod bennett_chandler;
pub mod hyperplane;
pub mod ohtst;
pub mod pafi_transmission;

pub const RGFLUX_ABI_MAJOR: u32 = 1;
pub const RGFLUX_ABI_MINOR: u32 = 3;
pub const RGFLUX_OK: i32 = 0;
pub const RGFLUX_NULL_SESSION: i32 = -1;
pub const RGFLUX_NULL_SURFACE: i32 = -3;
pub const RGFLUX_NULL_REPORT: i32 = -4;
pub const RGFLUX_SHAPE: i32 = -5;
pub const RGFLUX_SURFACE_FAILED: i32 = -6;
pub const RGFLUX_NON_FINITE: i32 = -7;
pub const RGFLUX_SOLVER: i32 = -8;
pub const RGFLUX_ABI_MISMATCH: i32 = -9;
pub const RGFLUX_INVALID_PARAMETER: i32 = -11;
pub const RGFLUX_NO_EVALUATION: i32 = -12;
pub const RGFLUX_STALLED: i32 = -13;
pub const RGFLUX_NOT_EQUILIBRATED: i32 = -14;
pub const RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES: i32 = -15;
pub const RGFLUX_LANDSCAPE_BOUND: i32 = -17;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxVersion {
    pub major: u32,
    pub minor: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxAbiStamp {
    pub major: u32,
    pub minor: u32,
    pub sizeof_version: u64,
    pub sizeof_pafi_config: u64,
    pub sizeof_pafi_result: u64,
}
pub type RgfluxPointSurfaceFn =
    extern "C" fn(*mut c_void, i64, *const f64, *mut f64, *mut f64) -> i32;
#[repr(C)]
pub struct RgfluxPafiConfig {
    pub version: RgfluxVersion,
    pub flags: u64,
    pub thermal: f64,
    pub mobility: f64,
    pub time_step: f64,
    pub thermalize: i64,
    pub stride: i64,
    pub samples: i64,
    pub blocks: i64,
    pub seed: u64,
    pub fix_com: i32,
    pub retain: i64,
    pub target_error: f64,
    pub max_rounds: i64,
}
#[repr(C)]
pub struct RgfluxPafiResult {
    pub version: RgfluxVersion,
    pub flags: u64,
    pub barrier: f64,
    pub barrier_error: f64,
    pub dividing: i64,
    pub samples: i64,
    pub evaluations: i64,
}
macro_rules! off {($t:ty,$($f:ident=$o:expr),+ $(,)?) => {const _:()={$(assert!(offset_of!($t,$f)==$o);)+};};}
const _: () = {
    assert!(size_of::<RgfluxVersion>() == 8);
    assert!(size_of::<RgfluxPafiConfig>() == 112);
    assert!(size_of::<RgfluxPafiResult>() == 56);
};
off!(
    RgfluxPafiConfig,
    version = 0,
    flags = 8,
    thermal = 16,
    mobility = 24,
    time_step = 32,
    thermalize = 40,
    stride = 48,
    samples = 56,
    blocks = 64,
    seed = 72,
    fix_com = 80,
    retain = 88,
    target_error = 96,
    max_rounds = 104
);
off!(
    RgfluxPafiResult,
    version = 0,
    flags = 8,
    barrier = 16,
    barrier_error = 24,
    dividing = 32,
    samples = 40,
    evaluations = 48
);
struct CPointSurface {
    callback: RgfluxPointSurfaceFn,
    user: *mut c_void,
    n_dof: usize,
}
unsafe impl Send for CPointSurface {}
unsafe impl Sync for CPointSurface {}
impl PointSurface for CPointSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x.len() != self.n_dof {
            return Err(SaddleError::Shape("point callback shape mismatch".into()));
        }
        if !x.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("point callback position"));
        }
        let mut energy = 0.0;
        let mut gradient = vec![0.0; self.n_dof];
        let layout = x.as_standard_layout();
        let rc = (self.callback)(
            self.user,
            self.n_dof as i64,
            layout.as_ptr(),
            &mut energy,
            gradient.as_mut_ptr(),
        );
        if rc != RGFLUX_OK {
            return Err(SaddleError::Surface(format!("host callback rc={rc}")));
        }
        if !energy.is_finite() || !gradient.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("point callback energy or gradient"));
        }
        Ok((energy, Array1::from_vec(gradient)))
    }
}
pub struct RgfluxPafi {
    config: PafiConfig,
    path: ArcPath,
    arcs: Vec<f64>,
    profile: Option<FreeEnergyProfile>,
    planes: Vec<HyperplaneAverage>,
}
/// The failure of a getter called before a successful run.
fn no_run() -> Failure {
    Failure::new(RGFLUX_NO_EVALUATION, "no successful run to report")
}
/// Copy columns of one length into the host's arrays, skipping null ones.
/// `written`, when not null, receives the length before the capacity is
/// checked, so a call with capacity zero is a length query.
///
/// # Safety
/// A non-null array holds `capacity` doubles; `written` is null or writable.
unsafe fn copy_columns<const N: usize>(
    columns: [(*mut f64, &[f64]); N],
    capacity: i64,
    written: *mut i64,
) -> Result<(), Failure> {
    let length = columns[0].1.len();
    let room = usize::try_from(capacity)
        .map_err(|_| Failure::new(RGFLUX_SHAPE, format!("capacity {capacity} is negative")))?;
    if let Some(written) = unsafe { written.as_mut() } {
        *written = as_i64_saturated(length);
    }
    if room < length {
        return Err(Failure::new(
            RGFLUX_INVALID_PARAMETER,
            format!("capacity {capacity} is below the {length} entries"),
        ));
    }
    for (out, column) in columns {
        if !out.is_null() {
            unsafe { slice::from_raw_parts_mut(out, length) }.copy_from_slice(column);
        }
    }
    Ok(())
}
fn stamp_version(out: &mut RgfluxVersion) {
    out.major = RGFLUX_ABI_MAJOR;
    out.minor = RGFLUX_ABI_MINOR;
}
#[allow(clippy::manual_unwrap_or)]
fn as_i64_saturated(value: usize) -> i64 {
    match i64::try_from(value) {
        Ok(v) => v,
        Err(_) => i64::MAX,
    }
}
fn status_of(err: &SaddleError) -> i32 {
    match err {
        SaddleError::Shape(_) => RGFLUX_SHAPE,
        SaddleError::Surface(_) => RGFLUX_SURFACE_FAILED,
        SaddleError::NonFinite(_) => RGFLUX_NON_FINITE,
        SaddleError::Solver(_) | SaddleError::Singular(_) => RGFLUX_SOLVER,
        SaddleError::Invalid(_) => RGFLUX_INVALID_PARAMETER,
        SaddleError::ArtIndexOneLost { .. } => RGFLUX_SOLVER,
        SaddleError::Stalled(_) => RGFLUX_STALLED,
        SaddleError::NotEquilibrated { .. } => RGFLUX_NOT_EQUILIBRATED,
        SaddleError::InsufficientEffectiveSamples { .. } => RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES,
        SaddleError::LandscapeBound { .. } => RGFLUX_LANDSCAPE_BOUND,
        _ => RGFLUX_SOLVER,
    }
}
fn parse_pafi_config(config: &RgfluxPafiConfig) -> Result<PafiConfig, SaddleError> {
    if config.version.major != RGFLUX_ABI_MAJOR {
        return Err(SaddleError::Invalid("PAFI ABI major mismatch".into()));
    }
    let u = |v: i64, n: &str| usize::try_from(v).map_err(|_| SaddleError::Invalid(n.into()));
    let thermalize = u(config.thermalize, "PAFI thermalize")?;
    let stride = u(config.stride, "PAFI stride")?;
    let samples = u(config.samples, "PAFI samples")?;
    let blocks = u(config.blocks, "PAFI blocks")?;
    let retain = u(config.retain, "PAFI retain")?;
    let max_rounds = u(config.max_rounds, "PAFI max rounds")?;
    if config.target_error.is_nan() {
        return Err(SaddleError::Invalid("PAFI target error is NaN".into()));
    }
    let target_error = if config.target_error.is_finite() && config.target_error > 0.0 {
        Some(config.target_error)
    } else {
        None
    };
    let parsed = PafiConfig::default()
        .with_thermal(config.thermal)
        .with_mobility(config.mobility)
        .with_time_step(config.time_step)
        .with_thermalize(thermalize)
        .with_stride(stride)
        .with_samples(samples)
        .with_blocks(blocks)
        .with_seed(config.seed)
        .with_fix_com(config.fix_com != 0)
        .with_retain(retain)
        .with_target_error(target_error)
        .with_max_rounds(max_rounds);
    parsed.check()?;
    Ok(parsed)
}
fn parse_frames(
    n_frames: i64,
    n_dof: i64,
    frames: *const f64,
    arcs: *const f64,
    n_arcs: i64,
) -> Result<(ArcPath, Vec<f64>), SaddleError> {
    if n_frames < 2 || n_dof < 1 || frames.is_null() {
        return Err(SaddleError::Shape("PAFI path shape".into()));
    }
    let rows =
        usize::try_from(n_frames).map_err(|_| SaddleError::Shape("PAFI frame rows".into()))?;
    let dof = usize::try_from(n_dof).map_err(|_| SaddleError::Shape("PAFI dof".into()))?;
    let total = rows
        .checked_mul(dof)
        .ok_or_else(|| SaddleError::Shape("PAFI path size overflow".into()))?;
    if total > isize::MAX as usize / size_of::<f64>() {
        return Err(SaddleError::Shape("PAFI path exceeds address space".into()));
    }
    let raw = unsafe { slice::from_raw_parts(frames, total) };
    let mut points = Vec::with_capacity(rows);
    for i in 0..rows {
        points.push(Array1::from_vec(raw[i * dof..(i + 1) * dof].to_vec()));
    }
    let path = ArcPath::from_positions(&points)?;
    if arcs.is_null() {
        if n_arcs != 0 {
            return Err(SaddleError::Shape(
                "PAFI null arcs with nonzero count".into(),
            ));
        }
        let arc = path.arcs();
        return Ok((path, arc));
    }
    if n_arcs == 0 {
        let arc = path.arcs();
        return Ok((path, arc));
    }
    if n_arcs < 2 {
        return Err(SaddleError::Invalid(
            "PAFI needs at least two arc points".into(),
        ));
    }
    let count = usize::try_from(n_arcs).map_err(|_| SaddleError::Shape("PAFI arcs".into()))?;
    if count > isize::MAX as usize / size_of::<f64>() {
        return Err(SaddleError::Shape("PAFI arcs exceed address space".into()));
    }
    let arc = unsafe { slice::from_raw_parts(arcs, count) }.to_vec();
    for (i, value) in arc.iter().enumerate() {
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("PAFI arc"));
        }
        if i > 0 && *value <= arc[i - 1] {
            return Err(SaddleError::Invalid(
                "PAFI arcs must strictly increase".into(),
            ));
        }
    }
    Ok((path, arc))
}
fn abi_stamp() -> RgfluxAbiStamp {
    RgfluxAbiStamp {
        major: RGFLUX_ABI_MAJOR,
        minor: RGFLUX_ABI_MINOR,
        sizeof_version: size_of::<RgfluxVersion>() as u64,
        sizeof_pafi_config: size_of::<RgfluxPafiConfig>() as u64,
        sizeof_pafi_result: size_of::<RgfluxPafiResult>() as u64,
    }
}
/// # Safety
/// `out` is a valid stamp or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_abi_stamp(out: *mut RgfluxAbiStamp) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(Failure::parameter("ABI stamp"));
        }
        unsafe { out.write(abi_stamp()) };
        Ok(())
    })
}
/// # Safety
/// `config` and `frames` required; frames are row-major `n_frames` by `n_dof`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_create(
    config: *const RgfluxPafiConfig,
    n_frames: i64,
    n_dof: i64,
    frames: *const f64,
    arcs: *const f64,
    n_arcs: i64,
) -> *mut RgfluxPafi {
    guard_handle(|| {
        if config.is_null() {
            return Err(Failure::parameter("PAFI config"));
        }
        let config = parse_pafi_config(unsafe { &*config })?;
        let (path, arcs) = parse_frames(n_frames, n_dof, frames, arcs, n_arcs)?;
        Ok(RgfluxPafi {
            config,
            path,
            arcs,
            profile: None,
            planes: Vec::new(),
        })
    })
}
/// # Safety
/// `session` and `config` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_set_config(
    session: *mut RgfluxPafi,
    config: *const RgfluxPafiConfig,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_mut() }.ok_or_else(|| Failure::session("PAFI session"))?;
        if config.is_null() {
            return Err(Failure::parameter("PAFI config"));
        }
        session.config = parse_pafi_config(unsafe { &*config })?;
        session.profile = None;
        session.planes.clear();
        Ok(())
    })
}
/// # Safety
/// `session` valid; `surface` called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_run(
    session: *mut RgfluxPafi,
    surface: Option<RgfluxPointSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_mut() }.ok_or_else(|| Failure::session("PAFI session"))?;
        session.profile = None;
        session.planes.clear();
        let callback = surface.ok_or_else(|| Failure::surface("PAFI point surface"))?;
        let n_dof = session.path.geometry(session.arcs[0])?.positions.len();
        let surface = CPointSurface {
            callback,
            user,
            n_dof,
        };
        let (profile, planes) =
            pafi_profile(&surface, &session.path, &session.arcs, &session.config)?;
        session.profile = Some(profile);
        session.planes = planes;
        Ok(())
    })
}
/// # Safety
/// `session` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_result(
    session: *const RgfluxPafi,
    out: *mut RgfluxPafiResult,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_ref() }.ok_or_else(|| Failure::session("PAFI session"))?;
        let out = unsafe { out.as_mut() }.ok_or_else(|| Failure::report("PAFI result"))?;
        let profile = session.profile.as_ref().ok_or_else(no_run)?;
        let evaluations = session.planes.iter().fold(0i64, |t, p| {
            t.saturating_add(as_i64_saturated(p.evaluations))
        });
        stamp_version(&mut out.version);
        out.flags = 0;
        out.barrier = profile.barrier;
        out.barrier_error = profile.barrier_error;
        out.dividing = as_i64_saturated(profile.dividing);
        out.samples = as_i64_saturated(profile.samples);
        out.evaluations = evaluations;
        Ok(())
    })
}
/// # Safety
/// Non-null arrays hold at least `capacity` doubles; `written` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_profile(
    session: *const RgfluxPafi,
    arcs: *mut f64,
    gradients: *mut f64,
    gradient_errors: *mut f64,
    free_energy: *mut f64,
    free_energy_errors: *mut f64,
    capacity: i64,
    written: *mut i64,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_ref() }.ok_or_else(|| Failure::session("PAFI session"))?;
        let profile = session.profile.as_ref().ok_or_else(no_run)?;
        unsafe {
            copy_columns(
                [
                    (arcs, &profile.arc),
                    (gradients, &profile.gradient),
                    (gradient_errors, &profile.gradient_error),
                    (free_energy, &profile.free_energy),
                    (free_energy_errors, &profile.free_energy_error),
                ],
                capacity,
                written,
            )
        }
    })
}
/// # Safety
/// `session` from create; free once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_pafi_free(session: *mut RgfluxPafi) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}
