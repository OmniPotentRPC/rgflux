//! OH-TST transmission over the C ABI. See `include/rgflux.h`.
//!
//! One session holds a hyperplane and its two configurations. A run samples
//! the plane as [`sample_plane`](crate::ohtst::sample_plane) does and shoots
//! from the retained points with [`transmission_coefficient`]; the
//! transmission coefficient there is the Bennett-Chandler one, counted at the
//! end of the halves or at the first crossing. The run is tested for the
//! equilibration of its mean force alone. A C surface has no way to name the
//! directions that carry no force, such as the translations of a molecule,
//! and those have no centroid and no virial to test. The config, result,
//! callback and status layouts match the OH-TST types that `rgsaddle.h`
//! carried at its ABI minor 72.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::slice;

use ndarray::Array1;
use rgsaddle::error::SaddleError;

use super::abi::{Failure, guard, guard_handle};
use super::{
    CPointSurface, RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR, RGFLUX_SHAPE, RgfluxPointSurfaceFn,
    RgfluxVersion, as_i64_saturated, copy_columns, no_run, stamp_version,
};
use crate::ohtst::{
    AnalyticSurfaceDynamics, Controlled, Counting, Hyperplane, LangevinConfig, PlaneIntegrator,
    TransmissionCoefficient, TransmissionConfig, sample_plane_controlled, transmission_coefficient,
};

/// Sizes of the OH-TST wire structs of the linked library.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxOhtstAbiStamp {
    /// ABI major of the library.
    pub major: u32,
    /// ABI minor of the library.
    pub minor: u32,
    /// `sizeof(rgflux_ohtst_config_t)` in the library.
    pub sizeof_ohtst_config: u64,
    /// `sizeof(rgflux_ohtst_result_t)` in the library.
    pub sizeof_ohtst_result: u64,
}

/// Write the ABI version and the OH-TST struct sizes of the library.
///
/// # Safety
/// `out` is a valid stamp or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_abi_stamp(out: *mut RgfluxOhtstAbiStamp) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(Failure::parameter("OH-TST ABI stamp"));
        }
        let stamp = RgfluxOhtstAbiStamp {
            major: RGFLUX_ABI_MAJOR,
            minor: RGFLUX_ABI_MINOR,
            sizeof_ohtst_config: size_of::<RgfluxOhtstConfig>() as u64,
            sizeof_ohtst_result: size_of::<RgfluxOhtstResult>() as u64,
        };
        unsafe { out.write(stamp) };
        Ok(())
    })
}

const _: () = {
    assert!(size_of::<RgfluxOhtstConfig>() == 168);
    assert!(size_of::<RgfluxOhtstResult>() == 72);
    assert!(offset_of!(RgfluxOhtstConfig, thermal) == 16);
    assert!(offset_of!(RgfluxOhtstConfig, sample_seed) == 72);
    assert!(offset_of!(RgfluxOhtstConfig, sample_integrator) == 88);
    assert!(offset_of!(RgfluxOhtstConfig, shooting_friction) == 96);
    assert!(offset_of!(RgfluxOhtstConfig, shooting_seed) == 152);
    assert!(offset_of!(RgfluxOhtstConfig, counting) == 160);
    assert!(offset_of!(RgfluxOhtstResult, kappa) == 16);
    assert!(offset_of!(RgfluxOhtstResult, evaluations) == 64);
};

/// OH-TST configuration over the C ABI.
#[repr(C)]
pub struct RgfluxOhtstConfig {
    /// ABI version this value was built against.
    pub version: RgfluxVersion,
    /// Bit flags. Reserved; write zero.
    pub flags: u64,
    /// Thermal energy `kT` in the surface's energy unit.
    pub thermal: f64,
    /// Hyperplane sampler time step.
    pub sample_time_step: f64,
    /// Hyperplane sampler Langevin friction.
    pub sample_friction: f64,
    /// Hyperplane sampler burn-in steps.
    pub sample_burn_in: i64,
    /// Steps between hyperplane sampler records.
    pub sample_stride: i64,
    /// Hyperplane sampler records.
    pub sample_records: i64,
    /// Contiguous blocks for hyperplane sampler error estimation.
    pub sample_blocks: i64,
    /// Random seed for hyperplane sampling.
    pub sample_seed: u64,
    /// Number of plane configurations retained for shooting starts.
    pub sample_retain: i64,
    /// Hyperplane integrator: 0 BAOAB, 1 GHMC.
    pub sample_integrator: i32,
    /// Shooting trajectory Langevin friction (`>= 0`).
    pub shooting_friction: f64,
    /// Shooting trajectory integration time step.
    pub shooting_time_step: f64,
    /// Steps per forward and backward half-trajectory.
    pub shooting_steps: i64,
    /// Steps between transmission checkpoints.
    pub shooting_check_every: i64,
    /// Consecutive checkpoint commitment threshold, or 0 to run to the end.
    pub shooting_commit: i64,
    /// Total shooting trajectories.
    pub shooting_shots: i64,
    /// Contiguous blocks for shooting error estimation.
    pub shooting_blocks: i64,
    /// Random seed for shooting velocities and noise.
    pub shooting_seed: u64,
    /// Crossing counting rule: 0 final state, 1 first crossing.
    pub counting: i32,
}

/// OH-TST transmission summary returned after `rgflux_ohtst_run`.
#[repr(C)]
pub struct RgfluxOhtstResult {
    /// ABI version stamped by the library.
    pub version: RgfluxVersion,
    /// Bit flags. Zeroed by the library.
    pub flags: u64,
    /// Transmission coefficient `kappa` at the end of the halves.
    pub kappa: f64,
    /// Block standard error of `kappa`.
    pub error: f64,
    /// Shots whose halves both reached a state.
    pub shots: i64,
    /// Shots that ended unassigned.
    pub unassigned: i64,
    /// Shots counted as reactive.
    pub reactive: i64,
    /// Backward halves that recrossed the dividing plane.
    pub recrossed: i64,
    /// Surface evaluations spent during shooting.
    pub evaluations: i64,
}

/// Opaque OH-TST session created by [`rgflux_ohtst_create`].
pub struct RgfluxOhtst {
    sampler: LangevinConfig,
    shooting: TransmissionConfig,
    plane: Hyperplane,
    transmission: Option<TransmissionCoefficient>,
}

fn parse_ohtst_config(
    config: &RgfluxOhtstConfig,
    n_dof: usize,
) -> Result<(LangevinConfig, TransmissionConfig), SaddleError> {
    if config.version.major != RGFLUX_ABI_MAJOR {
        return Err(SaddleError::Invalid("OH-TST ABI major mismatch".into()));
    }
    let to_usize = |value: i64, name: &str| -> Result<usize, SaddleError> {
        usize::try_from(value).map_err(|_| SaddleError::Invalid(format!("OH-TST {name}")))
    };
    let sample_integrator = match config.sample_integrator {
        0 => PlaneIntegrator::Baoab,
        1 => PlaneIntegrator::Ghmc,
        _ => {
            return Err(SaddleError::Invalid(
                "OH-TST sample integrator must be 0 (BAOAB) or 1 (GHMC)".into(),
            ));
        }
    };
    let counting = match config.counting {
        0 => Counting::Final,
        1 => Counting::FirstCrossing,
        _ => {
            return Err(SaddleError::Invalid(
                "OH-TST counting must be 0 (final) or 1 (first-crossing)".into(),
            ));
        }
    };
    let sample_retain = to_usize(config.sample_retain, "sample retain")?;
    if sample_retain == 0 {
        return Err(SaddleError::Invalid(
            "OH-TST sample retain must be positive".into(),
        ));
    }
    let sampler = LangevinConfig::default()
        .with_thermal(config.thermal)
        .with_time_step(config.sample_time_step)
        .with_friction(config.sample_friction)
        .with_burn_in(to_usize(config.sample_burn_in, "sample burn-in")?)
        .with_stride(to_usize(config.sample_stride, "sample stride")?)
        .with_records(to_usize(config.sample_records, "sample records")?)
        .with_blocks(to_usize(config.sample_blocks, "sample blocks")?)
        .with_seed(config.sample_seed)
        .with_retain(sample_retain)
        .with_integrator(sample_integrator);
    sampler.check()?;
    let shooting = TransmissionConfig::default()
        .with_thermal(config.thermal)
        .with_friction(config.shooting_friction)
        .with_time_step(config.shooting_time_step)
        .with_steps(to_usize(config.shooting_steps, "shooting steps")?)
        .with_check_every(to_usize(
            config.shooting_check_every,
            "shooting check interval",
        )?)
        .with_commit(to_usize(config.shooting_commit, "shooting commit")?)
        .with_shots(to_usize(config.shooting_shots, "shooting shots")?)
        .with_blocks(to_usize(config.shooting_blocks, "shooting blocks")?)
        .with_seed(config.shooting_seed)
        .with_counting(counting);
    shooting.check(n_dof)?;
    Ok((sampler, shooting))
}

/// Create an OH-TST session on the plane through `point` with `normal`.
///
/// # Safety
/// `config`, `point` and `normal` are required. `point` and `normal`
/// each hold `n_dof` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_create(
    config: *const RgfluxOhtstConfig,
    n_dof: i64,
    point: *const f64,
    normal: *const f64,
) -> *mut RgfluxOhtst {
    guard_handle(|| {
        if config.is_null() || point.is_null() || normal.is_null() {
            return Err(Failure::parameter("OH-TST config, point or normal"));
        }
        let n = usize::try_from(n_dof)
            .ok()
            .filter(|n| (1..=isize::MAX as usize / size_of::<f64>()).contains(n))
            .ok_or_else(|| Failure::new(RGFLUX_SHAPE, format!("OH-TST with n_dof {n_dof}")))?;
        let (sampler, shooting) = parse_ohtst_config(unsafe { &*config }, n)?;
        let point = unsafe { slice::from_raw_parts(point, n) };
        let normal = unsafe { slice::from_raw_parts(normal, n) };
        let plane = Hyperplane::new(
            Array1::from_vec(point.to_vec()),
            Array1::from_vec(normal.to_vec()),
        )?;
        Ok(RgfluxOhtst {
            sampler,
            shooting,
            plane,
            transmission: None,
        })
    })
}

/// # Safety
/// `session` and `config` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_set_config(
    session: *mut RgfluxOhtst,
    config: *const RgfluxOhtstConfig,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_mut() }.ok_or_else(|| Failure::session("OH-TST session"))?;
        if config.is_null() {
            return Err(Failure::parameter("OH-TST config"));
        }
        let (sampler, shooting) = parse_ohtst_config(unsafe { &*config }, session.plane.dim())?;
        session.sampler = sampler;
        session.shooting = shooting;
        session.transmission = None;
        Ok(())
    })
}

/// # Safety
/// `session` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_run(
    session: *mut RgfluxOhtst,
    surface: Option<RgfluxPointSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_mut() }.ok_or_else(|| Failure::session("OH-TST session"))?;
        // A failed run must not leave the previous transmission for the getter.
        session.transmission = None;
        let callback = surface.ok_or_else(|| Failure::surface("OH-TST point surface"))?;
        let n_dof = session.plane.dim();
        let surface = CPointSurface {
            callback,
            user,
            n_dof,
        };
        let sample = sample_plane_controlled(
            &surface,
            &session.plane,
            Some(session.plane.point()),
            &session.sampler,
            Controlled::NormalForce,
        )?;
        let mut dynamics = AnalyticSurfaceDynamics::new(&surface);
        session.transmission = Some(transmission_coefficient(
            &mut dynamics,
            &session.plane,
            &sample.retained,
            &session.shooting,
        )?);
        Ok(())
    })
}

/// # Safety
/// `session` and `out` are valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_result(
    session: *const RgfluxOhtst,
    out: *mut RgfluxOhtstResult,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_ref() }.ok_or_else(|| Failure::session("OH-TST session"))?;
        let out = unsafe { out.as_mut() }.ok_or_else(|| Failure::report("OH-TST result"))?;
        let transmission = session.transmission.as_ref().ok_or_else(no_run)?;
        stamp_version(&mut out.version);
        out.flags = 0;
        out.kappa = transmission.kappa;
        out.error = transmission.error;
        out.shots = as_i64_saturated(transmission.shots);
        out.unassigned = as_i64_saturated(transmission.unassigned);
        out.reactive = as_i64_saturated(transmission.reactive);
        out.recrossed = as_i64_saturated(transmission.recrossed);
        out.evaluations = as_i64_saturated(transmission.evaluations);
        Ok(())
    })
}

/// # Safety
/// `times` and `kappa_of_t`, when non-null, hold at least `capacity`
/// doubles. `written` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_curve(
    session: *const RgfluxOhtst,
    times: *mut f64,
    kappa_of_t: *mut f64,
    capacity: i64,
    written: *mut i64,
) -> i32 {
    guard(|| {
        let session =
            unsafe { session.as_ref() }.ok_or_else(|| Failure::session("OH-TST session"))?;
        let transmission = session.transmission.as_ref().ok_or_else(no_run)?;
        unsafe {
            copy_columns(
                [
                    (times, &transmission.time),
                    (kappa_of_t, &transmission.kappa_of_t),
                ],
                capacity,
                written,
            )
        }
    })
}

/// # Safety
/// `session` must come from `rgflux_ohtst_create` and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ohtst_free(session: *mut RgfluxOhtst) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    use ndarray::Array1;
    use rgsaddle::minmode::PointSurface;
    use rgsaddle::stats::EquilibrationReport;

    use super::super::{
        RGFLUX_INVALID_PARAMETER, RGFLUX_NO_EVALUATION, RGFLUX_NON_FINITE, RGFLUX_OK,
        RGFLUX_SURFACE_FAILED, RgfluxPafiConfig, RgfluxPafiResult, rgflux_pafi_create,
        rgflux_pafi_free, rgflux_pafi_profile, rgflux_pafi_result, rgflux_pafi_run,
        rgflux_pafi_set_config, status_of,
    };
    use crate::pafi::cartesian::{FreeEnergyProfile, HyperplaneAverage};

    extern "C" fn pafi_along_x(
        _user: *mut c_void,
        n_dof: i64,
        x: *const f64,
        energy: *mut f64,
        gradient: *mut f64,
    ) -> i32 {
        if n_dof < 1 || x.is_null() || energy.is_null() || gradient.is_null() {
            return RGFLUX_INVALID_PARAMETER;
        }
        let point = unsafe { slice::from_raw_parts(x, n_dof as usize) };
        let grad = unsafe { slice::from_raw_parts_mut(gradient, n_dof as usize) };
        let coordinate = point[0];
        unsafe {
            *energy = (1.0 - coordinate * coordinate).powi(2);
        }
        grad.fill(0.0);
        grad[0] = -4.0 * coordinate * (1.0 - coordinate * coordinate);
        RGFLUX_OK
    }

    extern "C" fn ohtst_quadratic(
        _user: *mut c_void,
        n_dof: i64,
        x: *const f64,
        energy: *mut f64,
        gradient: *mut f64,
    ) -> i32 {
        if n_dof != 2 || x.is_null() || energy.is_null() || gradient.is_null() {
            return RGFLUX_INVALID_PARAMETER;
        }
        let point = unsafe { slice::from_raw_parts(x, 2) };
        let grad = unsafe { slice::from_raw_parts_mut(gradient, 2) };
        unsafe {
            *energy = 0.5 * (-point[0] * point[0] + 4.0 * point[1] * point[1]);
        }
        grad[0] = -point[0];
        grad[1] = 4.0 * point[1];
        RGFLUX_OK
    }

    /// The saddle of `ohtst_quadratic` beside a coordinate without a force,
    /// as the translation of a molecule is one.
    extern "C" fn ohtst_trough(
        user: *mut c_void,
        n_dof: i64,
        x: *const f64,
        energy: *mut f64,
        gradient: *mut f64,
    ) -> i32 {
        if n_dof != 3 || gradient.is_null() {
            return RGFLUX_INVALID_PARAMETER;
        }
        unsafe { *gradient.add(2) = 0.0 };
        ohtst_quadratic(user, 2, x, energy, gradient)
    }

    fn ohtst_config(sample_seed: u64) -> RgfluxOhtstConfig {
        RgfluxOhtstConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.5,
            sample_time_step: 0.1,
            sample_friction: 1.0,
            sample_burn_in: 300,
            sample_stride: 5,
            sample_records: 1000,
            sample_blocks: 16,
            sample_seed,
            sample_retain: 512,
            sample_integrator: 0,
            shooting_friction: 1.5,
            shooting_time_step: 0.05,
            shooting_steps: 400,
            shooting_check_every: 40,
            shooting_commit: 0,
            shooting_shots: 4096,
            shooting_blocks: 32,
            shooting_seed: 17,
            counting: 0,
        }
    }

    fn ohtst_result() -> RgfluxOhtstResult {
        RgfluxOhtstResult {
            version: RgfluxVersion { major: 0, minor: 0 },
            flags: 0,
            kappa: 0.0,
            error: 0.0,
            shots: 0,
            unassigned: 0,
            reactive: 0,
            recrossed: 0,
            evaluations: 0,
        }
    }

    #[test]
    fn pafi_symbols_run_and_fill_outputs() {
        let mut config = RgfluxPafiConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.02,
            mobility: 1.0,
            time_step: 0.01,
            thermalize: 5,
            stride: 1,
            samples: 8,
            blocks: 2,
            seed: 3,
            fix_com: 0,
            retain: 1,
            target_error: 0.0,
            max_rounds: 1,
        };
        let mut frames = Vec::new();
        let n_frames = 41usize;
        for i in 0..n_frames {
            let x = -1.0 + 2.0 * i as f64 / (n_frames - 1) as f64;
            frames.push(x);
        }
        let mut arcs = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            arcs.push(i as f64 / (n_frames - 1) as f64 * 2.0);
        }
        let session = unsafe {
            rgflux_pafi_create(
                &config,
                n_frames as i64,
                1,
                frames.as_ptr(),
                arcs.as_ptr(),
                arcs.len() as i64,
            )
        };
        assert!(!session.is_null());

        let mut result = RgfluxPafiResult {
            version: RgfluxVersion { major: 0, minor: 0 },
            flags: 0,
            barrier: 0.0,
            barrier_error: 0.0,
            dividing: -1,
            samples: 0,
            evaluations: 0,
        };
        assert_eq!(
            unsafe { rgflux_pafi_result(session, &mut result) },
            RGFLUX_NO_EVALUATION
        );

        config.samples = 200;
        assert_eq!(
            unsafe { rgflux_pafi_set_config(session, &config) },
            RGFLUX_OK
        );
        assert_eq!(
            unsafe { rgflux_pafi_run(session, Some(pafi_along_x), std::ptr::null_mut()) },
            RGFLUX_OK
        );
        assert_eq!(
            unsafe { rgflux_pafi_result(session, &mut result) },
            RGFLUX_OK
        );
        let miss = (result.barrier - 1.0).abs();
        let floor = result.barrier_error.max(5.0e-3);
        assert!(
            miss < 2.0e-2 && miss < 4.0 * floor,
            "barrier {} miss {} err {}",
            result.barrier,
            miss,
            result.barrier_error
        );
        assert_eq!(result.dividing, 20);
        assert_eq!(result.version.major, RGFLUX_ABI_MAJOR);

        let mut queried = 0i64;
        assert_eq!(
            unsafe {
                rgflux_pafi_profile(
                    session,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut queried,
                )
            },
            RGFLUX_INVALID_PARAMETER
        );
        assert_eq!(queried, n_frames as i64);

        let mut out_arcs = vec![0.0; n_frames];
        let mut out_grad = vec![0.0; n_frames];
        let mut out_grad_err = vec![0.0; n_frames];
        let mut out_free = vec![0.0; n_frames];
        let mut out_free_err = vec![0.0; n_frames];
        let mut written = 0i64;
        assert_eq!(
            unsafe {
                rgflux_pafi_profile(
                    session,
                    out_arcs.as_mut_ptr(),
                    out_grad.as_mut_ptr(),
                    out_grad_err.as_mut_ptr(),
                    out_free.as_mut_ptr(),
                    out_free_err.as_mut_ptr(),
                    n_frames as i64,
                    &mut written,
                )
            },
            RGFLUX_OK
        );
        assert_eq!(written, n_frames as i64);
        assert!((out_free[20] - 0.9975).abs() < 1e-12);
        assert!(out_free[n_frames - 1].abs() < 1e-12);
        unsafe { rgflux_pafi_free(session) };
    }

    #[test]
    fn ohtst_symbols_run_and_fill_outputs() {
        let config = ohtst_config(9);
        let point = [0.0, 0.0];
        let normal = [1.0, 0.0];
        let session = unsafe { rgflux_ohtst_create(&config, 2, point.as_ptr(), normal.as_ptr()) };
        assert!(!session.is_null());
        assert_eq!(
            unsafe { rgflux_ohtst_run(session, Some(ohtst_quadratic), std::ptr::null_mut()) },
            RGFLUX_OK
        );
        let mut result = ohtst_result();
        assert_eq!(
            unsafe { rgflux_ohtst_result(session, &mut result) },
            RGFLUX_OK
        );
        let kramers = (1.0 + (1.5_f64 / 2.0).powi(2)).sqrt() - 1.5_f64 / 2.0;
        assert!((result.kappa - kramers).abs() < 4.0 * result.error + f64::EPSILON);
        assert_eq!(result.version.major, RGFLUX_ABI_MAJOR);

        let mut curve_t = vec![0.0; 16];
        let mut curve_kappa = vec![0.0; 16];
        let mut written = 0i64;
        assert_eq!(
            unsafe {
                rgflux_ohtst_curve(
                    session,
                    curve_t.as_mut_ptr(),
                    curve_kappa.as_mut_ptr(),
                    16,
                    &mut written,
                )
            },
            RGFLUX_OK
        );
        assert!(written > 0);
        let final_index = usize::try_from(written - 1).expect("curve length");
        assert!(
            (curve_kappa[final_index] - kramers).abs() < 4.0 * result.error + f64::EPSILON,
            "kappa(t_end)={} expected={kramers} error={}",
            curve_kappa[final_index],
            result.error
        );

        let tilted = [25.0_f64.to_radians().cos(), 25.0_f64.to_radians().sin()];
        let tilt_session =
            unsafe { rgflux_ohtst_create(&config, 2, point.as_ptr(), tilted.as_ptr()) };
        assert!(!tilt_session.is_null());
        assert_eq!(
            unsafe { rgflux_ohtst_run(tilt_session, Some(ohtst_quadratic), std::ptr::null_mut()) },
            RGFLUX_OK
        );
        let mut tilted_result = ohtst_result();
        assert_eq!(
            unsafe { rgflux_ohtst_result(tilt_session, &mut tilted_result) },
            RGFLUX_OK
        );
        let theta = 25.0_f64 * PI / 180.0;
        let geometric = (theta.cos().powi(2) - 0.25 * theta.sin().powi(2)).sqrt();
        let expected_tilted = kramers * geometric;
        assert!(
            (tilted_result.kappa - expected_tilted).abs()
                < 4.0 * tilted_result.error + f64::EPSILON
        );
        unsafe { rgflux_ohtst_free(tilt_session) };
        unsafe { rgflux_ohtst_free(session) };
    }

    /// A C surface has no way to name a direction without a force. The run
    /// samples and shoots through it, and gives Kramers' transmission
    /// coefficient of the saddle beside it.
    #[test]
    fn a_direction_without_a_force_does_not_stop_a_run() {
        let kramers = (1.0 + (1.5_f64 / 2.0).powi(2)).sqrt() - 1.5_f64 / 2.0;
        let point = [0.0, 0.0, 0.0];
        let normal = [1.0, 0.0, 0.0];
        for seed in 1..=4 {
            let config = ohtst_config(seed);
            let session =
                unsafe { rgflux_ohtst_create(&config, 3, point.as_ptr(), normal.as_ptr()) };
            assert!(!session.is_null());
            assert_eq!(
                unsafe { rgflux_ohtst_run(session, Some(ohtst_trough), std::ptr::null_mut()) },
                RGFLUX_OK,
                "seed {seed}"
            );
            let mut result = ohtst_result();
            assert_eq!(
                unsafe { rgflux_ohtst_result(session, &mut result) },
                RGFLUX_OK
            );
            assert!(
                (result.kappa - kramers).abs() < 4.0 * result.error,
                "seed {seed}: {} ± {} against {kramers}",
                result.kappa,
                result.error
            );
            unsafe { rgflux_ohtst_free(session) };
        }
    }

    #[test]
    fn a_strided_point_is_passed_contiguously() {
        extern "C" fn identity(
            _user: *mut c_void,
            n_dof: i64,
            x: *const f64,
            energy: *mut f64,
            gradient: *mut f64,
        ) -> i32 {
            if n_dof != 3 || x.is_null() || energy.is_null() || gradient.is_null() {
                return RGFLUX_INVALID_PARAMETER;
            }
            let point = unsafe { slice::from_raw_parts(x, 3) };
            if point != [1.0, 2.0, 3.0] {
                return RGFLUX_INVALID_PARAMETER;
            }
            let grad = unsafe { slice::from_raw_parts_mut(gradient, 3) };
            grad.copy_from_slice(point);
            unsafe {
                *energy = point[0] + point[1] + point[2];
            }
            RGFLUX_OK
        }

        let surface = CPointSurface {
            callback: identity,
            user: std::ptr::null_mut(),
            n_dof: 3,
        };
        let stored = Array1::from_vec(vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0]);
        let row = stored.slice(ndarray::s![..; 2]);
        assert_eq!(row.len(), 3);
        assert!(!row.is_standard_layout());
        let (energy, gradient) = surface.eval(row).expect("strided eval");
        assert_eq!(energy, 6.0);
        assert_eq!(gradient.as_slice(), Some(&[1.0, 2.0, 3.0][..]));
    }

    /// The host sees finite positions only, and an energy or a gradient
    /// that is not finite is the status `RGFLUX_NON_FINITE`.
    #[test]
    fn a_value_that_is_not_finite_does_not_pass_the_callback() {
        /// `user` holds the energy, the gradient and the number of calls.
        extern "C" fn constant(
            user: *mut c_void,
            _n_dof: i64,
            _x: *const f64,
            energy: *mut f64,
            gradient: *mut f64,
        ) -> i32 {
            let state = unsafe { slice::from_raw_parts_mut(user.cast::<f64>(), 3) };
            state[2] += 1.0;
            unsafe {
                *energy = state[0];
                *gradient = state[1];
            }
            RGFLUX_OK
        }

        for (x, energy, slope, calls, ok) in [
            (0.5, 1.0, 2.0, 1.0, true),
            (f64::NAN, 1.0, 2.0, 0.0, false),
            (f64::INFINITY, 1.0, 2.0, 0.0, false),
            (0.5, f64::NAN, 2.0, 1.0, false),
            (0.5, 1.0, f64::NEG_INFINITY, 1.0, false),
        ] {
            let mut state = [energy, slope, 0.0];
            let surface = CPointSurface {
                callback: constant,
                user: state.as_mut_ptr().cast(),
                n_dof: 1,
            };
            let result = surface.eval(ndarray::array![x].view());
            let status = result.as_ref().map_or_else(status_of, |_| RGFLUX_OK);
            let expected = if ok { RGFLUX_OK } else { RGFLUX_NON_FINITE };
            assert_eq!(status, expected, "x {x}: {result:?}");
            assert_eq!(state[2], calls, "calls at x {x}");
        }
    }

    fn equilibration() -> EquilibrationReport {
        EquilibrationReport::new(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
    }

    fn plane(evaluations: usize) -> HyperplaneAverage {
        HyperplaneAverage {
            gradient: 0.0,
            error: 0.0,
            psi: 0.0,
            samples: 0,
            tau: 0.0,
            n_eff: 0.0,
            evaluations,
            retained: Vec::new(),
            equilibration: equilibration(),
            rejected: 0,
            unconverged_quenches: 0,
        }
    }

    /// One past `i64::MAX`. The reported total must stay at the maximum.
    #[cfg(target_pointer_width = "64")]
    fn count_past_i64_max() -> usize {
        usize::try_from(i64::MAX)
            .expect("i64::MAX fits in usize")
            .checked_add(1)
            .expect("one past i64::MAX fits in usize")
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn pafi_evaluations_saturate_past_i64_max() {
        let past = count_past_i64_max();
        assert!(i64::try_from(past).is_err());
        let config = RgfluxPafiConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.02,
            mobility: 1.0,
            time_step: 0.01,
            thermalize: 5,
            stride: 1,
            samples: 8,
            blocks: 2,
            seed: 3,
            fix_com: 0,
            retain: 1,
            target_error: 0.0,
            max_rounds: 1,
        };
        let frames = [0.0, 1.0];
        let arcs = [0.0, 1.0];
        let session = unsafe {
            rgflux_pafi_create(
                &config,
                2,
                1,
                frames.as_ptr(),
                arcs.as_ptr(),
                arcs.len() as i64,
            )
        };
        assert!(!session.is_null());
        unsafe {
            (*session).profile = Some(FreeEnergyProfile {
                arc: vec![0.0, 1.0],
                gradient: vec![0.0, 0.0],
                gradient_error: vec![0.0, 0.0],
                free_energy: vec![0.0, 0.0],
                free_energy_error: vec![0.0, 0.0],
                barrier: 1.0,
                barrier_error: 0.0,
                dividing: 0,
                samples: 1,
            });
            (*session).planes = vec![plane(past), plane(past)];
        }
        let mut result = RgfluxPafiResult {
            version: RgfluxVersion { major: 0, minor: 0 },
            flags: 0,
            barrier: 0.0,
            barrier_error: 0.0,
            dividing: -1,
            samples: 0,
            evaluations: 0,
        };
        assert_eq!(
            unsafe { rgflux_pafi_result(session, &mut result) },
            RGFLUX_OK
        );
        assert_eq!(result.evaluations, i64::MAX);
        assert_eq!(result.samples, 1);
        assert_eq!(result.barrier, 1.0);
        unsafe { rgflux_pafi_free(session) };
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn ohtst_evaluations_saturate_past_i64_max() {
        let past = count_past_i64_max();
        assert!(i64::try_from(past).is_err());
        let config = ohtst_config(9);
        let point = [0.0, 0.0];
        let normal = [1.0, 0.0];
        let session = unsafe { rgflux_ohtst_create(&config, 2, point.as_ptr(), normal.as_ptr()) };
        assert!(!session.is_null());
        unsafe {
            (*session).transmission = Some(TransmissionCoefficient {
                kappa: 0.25,
                error: 0.0,
                time: vec![0.0],
                kappa_of_t: vec![0.25],
                scores: vec![1.0, 1.0, 0.0],
                shots: 3,
                unassigned: 1,
                reactive: 2,
                recrossed: 0,
                evaluations: past,
            });
        }
        let mut result = ohtst_result();
        assert_eq!(
            unsafe { rgflux_ohtst_result(session, &mut result) },
            RGFLUX_OK
        );
        assert_eq!(result.evaluations, i64::MAX);
        assert_eq!(result.shots, 3);
        assert_eq!(result.kappa, 0.25);
        unsafe { rgflux_ohtst_free(session) };
    }

    extern "C" fn refuse_surface(
        _user: *mut c_void,
        _n_dof: i64,
        _x: *const f64,
        _energy: *mut f64,
        _gradient: *mut f64,
    ) -> i32 {
        1
    }

    #[test]
    fn failed_run_drops_the_previous_result() {
        let pafi_config = RgfluxPafiConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.02,
            mobility: 1.0,
            time_step: 0.01,
            thermalize: 1,
            stride: 1,
            samples: 8,
            blocks: 2,
            seed: 3,
            fix_com: 0,
            retain: 1,
            target_error: 0.0,
            max_rounds: 1,
        };
        let n_frames = 5usize;
        let mut frames = Vec::new();
        let mut arcs = Vec::new();
        for i in 0..n_frames {
            frames.push(-1.0 + 2.0 * i as f64 / (n_frames - 1) as f64);
            arcs.push(i as f64 / (n_frames - 1) as f64 * 2.0);
        }
        let pafi = unsafe {
            rgflux_pafi_create(
                &pafi_config,
                n_frames as i64,
                1,
                frames.as_ptr(),
                arcs.as_ptr(),
                arcs.len() as i64,
            )
        };
        assert!(!pafi.is_null());
        assert_eq!(
            unsafe { rgflux_pafi_run(pafi, Some(pafi_along_x), std::ptr::null_mut()) },
            RGFLUX_OK
        );
        let mut pafi_result = RgfluxPafiResult {
            version: RgfluxVersion { major: 0, minor: 0 },
            flags: 0,
            barrier: 0.0,
            barrier_error: 0.0,
            dividing: -1,
            samples: 0,
            evaluations: 0,
        };
        assert_eq!(
            unsafe { rgflux_pafi_result(pafi, &mut pafi_result) },
            RGFLUX_OK
        );
        assert_eq!(
            unsafe { rgflux_pafi_run(pafi, Some(refuse_surface), std::ptr::null_mut()) },
            RGFLUX_SURFACE_FAILED
        );
        assert_eq!(
            unsafe { rgflux_pafi_result(pafi, &mut pafi_result) },
            RGFLUX_NO_EVALUATION
        );
        unsafe { rgflux_pafi_free(pafi) };

        let ohtst_config = RgfluxOhtstConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.5,
            sample_time_step: 0.1,
            sample_friction: 1.0,
            sample_burn_in: 0,
            sample_stride: 1,
            sample_records: 4,
            sample_blocks: 2,
            sample_seed: 9,
            sample_retain: 1,
            sample_integrator: 0,
            shooting_friction: 1.0,
            shooting_time_step: 0.05,
            shooting_steps: 1,
            shooting_check_every: 1,
            shooting_commit: 0,
            shooting_shots: 2,
            shooting_blocks: 2,
            shooting_seed: 17,
            counting: 0,
        };
        let point = [0.0, 0.0];
        let normal = [1.0, 0.0];
        let ohtst =
            unsafe { rgflux_ohtst_create(&ohtst_config, 2, point.as_ptr(), normal.as_ptr()) };
        assert!(!ohtst.is_null());
        assert_eq!(
            unsafe { rgflux_ohtst_run(ohtst, Some(ohtst_quadratic), std::ptr::null_mut()) },
            RGFLUX_OK
        );
        let mut ohtst_result = ohtst_result();
        assert_eq!(
            unsafe { rgflux_ohtst_result(ohtst, &mut ohtst_result) },
            RGFLUX_OK
        );
        assert_eq!(
            unsafe { rgflux_ohtst_run(ohtst, Some(refuse_surface), std::ptr::null_mut()) },
            RGFLUX_SURFACE_FAILED
        );
        assert_eq!(
            unsafe { rgflux_ohtst_result(ohtst, &mut ohtst_result) },
            RGFLUX_NO_EVALUATION
        );
        unsafe { rgflux_ohtst_free(ohtst) };
    }
}
