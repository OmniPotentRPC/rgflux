//! Bennett-Chandler shooting over the C ABI. See `include/rgflux.h`.
//!
//! One session holds the dividing-surface configurations, a reference point
//! on that surface, the direction of the product and the shooting settings.
//! A run is [`bennett_chandler`]. The surface callback is the one of PAFI
//! and OH-TST.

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
use crate::kappa::surface::{ShootingConfig, Transmission, bennett_chandler};

/// Sizes of the Bennett-Chandler wire structs of the linked library.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxBennettChandlerAbiStamp {
    /// ABI major of the library.
    pub major: u32,
    /// ABI minor of the library.
    pub minor: u32,
    /// `sizeof(rgflux_bennett_chandler_config_t)` in the library.
    pub sizeof_bennett_chandler_config: u64,
    /// `sizeof(rgflux_bennett_chandler_result_t)` in the library.
    pub sizeof_bennett_chandler_result: u64,
}

/// Bennett-Chandler shooting settings over the C ABI. The members are the
/// fields of [`ShootingConfig`].
#[repr(C)]
pub struct RgfluxBennettChandlerConfig {
    /// ABI version this value was built against.
    pub version: RgfluxVersion,
    /// Bit flags. Reserved; write zero.
    pub flags: u64,
    /// Thermal energy `kT` in the surface's energy unit.
    pub thermal: f64,
    /// Mass of every coordinate.
    pub mass: f64,
    /// Langevin friction in inverse time. Zero is Newtonian.
    pub friction: f64,
    /// Velocity-Verlet time step.
    pub time_step: f64,
    /// Integration steps of every shot.
    pub steps: i64,
    /// Steps between stored values of `kappa(t)`.
    pub record_every: i64,
    /// Shots. The starts are cycled when there are fewer of them.
    pub shots: i64,
    /// Blocks of shots for the standard error.
    pub blocks: i64,
    /// Random seed of the velocities and of the noise.
    pub seed: u64,
    /// Index of the stored record that is the plateau.
    pub plateau_record: i64,
}

/// Bennett-Chandler summary returned after `rgflux_bennett_chandler_run`.
#[repr(C)]
pub struct RgfluxBennettChandlerResult {
    /// ABI version stamped by the library.
    pub version: RgfluxVersion,
    /// Bit flags. Zeroed by the library.
    pub flags: u64,
    /// Transmission coefficient at the plateau record.
    pub kappa: f64,
    /// Block standard error of `kappa`.
    pub error: f64,
    /// Shots whose initial velocity pointed to the product.
    pub forward: i64,
    /// Entries of the `kappa(t)` curve.
    pub records: i64,
}

const _: () = {
    assert!(size_of::<RgfluxBennettChandlerConfig>() == 96);
    assert!(offset_of!(RgfluxBennettChandlerConfig, thermal) == 16);
    assert!(offset_of!(RgfluxBennettChandlerConfig, time_step) == 40);
    assert!(offset_of!(RgfluxBennettChandlerConfig, steps) == 48);
    assert!(offset_of!(RgfluxBennettChandlerConfig, seed) == 80);
    assert!(offset_of!(RgfluxBennettChandlerConfig, plateau_record) == 88);
    assert!(size_of::<RgfluxBennettChandlerResult>() == 48);
    assert!(offset_of!(RgfluxBennettChandlerResult, kappa) == 16);
    assert!(offset_of!(RgfluxBennettChandlerResult, records) == 40);
};

/// Opaque Bennett-Chandler session created by
/// [`rgflux_bennett_chandler_create`].
pub struct RgfluxBennettChandler {
    config: ShootingConfig,
    starts: Vec<Array1<f64>>,
    reference: Array1<f64>,
    tangent: Array1<f64>,
    transmission: Option<Transmission>,
}

fn parse_config(config: &RgfluxBennettChandlerConfig) -> Result<ShootingConfig, SaddleError> {
    if config.version.major != RGFLUX_ABI_MAJOR {
        return Err(SaddleError::Invalid(
            "Bennett-Chandler ABI major mismatch".into(),
        ));
    }
    let count = |value: i64, name: &str| {
        usize::try_from(value)
            .map_err(|_| SaddleError::Invalid(format!("Bennett-Chandler {name} is {value}")))
    };
    Ok(ShootingConfig::default()
        .with_thermal(config.thermal)
        .with_mass(config.mass)
        .with_friction(config.friction)
        .with_time_step(config.time_step)
        .with_steps(count(config.steps, "steps")?)
        .with_record_every(count(config.record_every, "record interval")?)
        .with_shots(count(config.shots, "shots")?)
        .with_blocks(count(config.blocks, "blocks")?)
        .with_seed(config.seed)
        .with_plateau_record(count(config.plateau_record, "plateau record")?))
}

/// Write the ABI version and the Bennett-Chandler struct sizes of the
/// library.
///
/// # Safety
/// `out` is a valid stamp or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_abi_stamp(
    out: *mut RgfluxBennettChandlerAbiStamp,
) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(Failure::parameter("Bennett-Chandler ABI stamp"));
        }
        let stamp = RgfluxBennettChandlerAbiStamp {
            major: RGFLUX_ABI_MAJOR,
            minor: RGFLUX_ABI_MINOR,
            sizeof_bennett_chandler_config: size_of::<RgfluxBennettChandlerConfig>() as u64,
            sizeof_bennett_chandler_result: size_of::<RgfluxBennettChandlerResult>() as u64,
        };
        // SAFETY: checked non-null above and writable by contract.
        unsafe { out.write(stamp) };
        Ok(())
    })
}

/// Create a session that shoots from `n_starts` configurations of `n_dof`
/// coordinates on the plane through `reference` normal to `tangent`.
///
/// # Safety
/// Every pointer is required. `starts` holds `n_starts * n_dof` doubles,
/// one configuration after another; `reference` and `tangent` hold `n_dof`
/// each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_create(
    config: *const RgfluxBennettChandlerConfig,
    n_starts: i64,
    n_dof: i64,
    starts: *const f64,
    reference: *const f64,
    tangent: *const f64,
) -> *mut RgfluxBennettChandler {
    guard_handle(|| {
        if config.is_null() || starts.is_null() || reference.is_null() || tangent.is_null() {
            return Err(Failure::parameter(
                "Bennett-Chandler config, starts, reference or tangent",
            ));
        }
        let shape = || {
            let rows = usize::try_from(n_starts).ok().filter(|rows| *rows > 0)?;
            let dof = usize::try_from(n_dof).ok().filter(|dof| *dof > 0)?;
            let total = rows.checked_mul(dof)?;
            (total <= isize::MAX as usize / size_of::<f64>()).then_some((dof, total))
        };
        let (dof, total) = shape().ok_or_else(|| {
            Failure::new(
                RGFLUX_SHAPE,
                format!("Bennett-Chandler with {n_starts} starts of {n_dof} coordinates"),
            )
        })?;
        // SAFETY: checked non-null above.
        let config = parse_config(unsafe { &*config })?;
        // SAFETY: the lengths are the caller's contract and fit in memory.
        let (starts, reference, tangent) = unsafe {
            (
                slice::from_raw_parts(starts, total),
                slice::from_raw_parts(reference, dof),
                slice::from_raw_parts(tangent, dof),
            )
        };
        Ok(RgfluxBennettChandler {
            config,
            starts: starts
                .chunks_exact(dof)
                .map(|start| Array1::from_vec(start.to_vec()))
                .collect(),
            reference: Array1::from_vec(reference.to_vec()),
            tangent: Array1::from_vec(tangent.to_vec()),
            transmission: None,
        })
    })
}

/// Replace the settings and drop the stored result.
///
/// # Safety
/// `session` and `config` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_set_config(
    session: *mut RgfluxBennettChandler,
    config: *const RgfluxBennettChandlerConfig,
) -> i32 {
    guard(|| {
        // SAFETY: a non-null session is live and not shared, by contract.
        let session = unsafe { session.as_mut() }
            .ok_or_else(|| Failure::session("Bennett-Chandler session"))?;
        if config.is_null() {
            return Err(Failure::parameter("Bennett-Chandler config"));
        }
        // SAFETY: checked non-null above.
        session.config = parse_config(unsafe { &*config })?;
        session.transmission = None;
        Ok(())
    })
}

/// Shoot. A failed run drops the previous result.
///
/// # Safety
/// `session` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_run(
    session: *mut RgfluxBennettChandler,
    surface: Option<RgfluxPointSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    guard(|| {
        // SAFETY: a non-null session is live and not shared, by contract.
        let session = unsafe { session.as_mut() }
            .ok_or_else(|| Failure::session("Bennett-Chandler session"))?;
        // A failed run must not leave the previous result for the getters.
        session.transmission = None;
        let callback = surface.ok_or_else(|| Failure::surface("Bennett-Chandler point surface"))?;
        let surface = CPointSurface {
            callback,
            user,
            n_dof: session.reference.len(),
        };
        session.transmission = Some(bennett_chandler(
            &surface,
            &session.starts,
            session.reference.view(),
            session.tangent.view(),
            &session.config,
        )?);
        Ok(())
    })
}

/// Read the summary of the last successful run.
///
/// # Safety
/// `session` and `out` are valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_result(
    session: *const RgfluxBennettChandler,
    out: *mut RgfluxBennettChandlerResult,
) -> i32 {
    guard(|| {
        // SAFETY: a non-null session is live, by contract.
        let session = unsafe { session.as_ref() }
            .ok_or_else(|| Failure::session("Bennett-Chandler session"))?;
        // SAFETY: a non-null result is writable and not shared, by contract.
        let out =
            unsafe { out.as_mut() }.ok_or_else(|| Failure::report("Bennett-Chandler result"))?;
        let transmission = session.transmission.as_ref().ok_or_else(no_run)?;
        stamp_version(&mut out.version);
        out.flags = 0;
        out.kappa = transmission.kappa;
        out.error = transmission.error;
        out.forward = as_i64_saturated(transmission.forward);
        out.records = as_i64_saturated(transmission.time.len());
        Ok(())
    })
}

/// Copy `kappa(t)` at the stored records.
///
/// # Safety
/// `times` and `kappa_of_t`, when non-null, hold at least `capacity`
/// doubles. `written` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_curve(
    session: *const RgfluxBennettChandler,
    times: *mut f64,
    kappa_of_t: *mut f64,
    capacity: i64,
    written: *mut i64,
) -> i32 {
    guard(|| {
        // SAFETY: a non-null session is live, by contract.
        let session = unsafe { session.as_ref() }
            .ok_or_else(|| Failure::session("Bennett-Chandler session"))?;
        let transmission = session.transmission.as_ref().ok_or_else(no_run)?;
        // SAFETY: the array lengths are the caller's contract.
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

/// Free a session. Null is accepted.
///
/// # Safety
/// `session` must come from [`rgflux_bennett_chandler_create`] and be freed
/// once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_bennett_chandler_free(session: *mut RgfluxBennettChandler) {
    if !session.is_null() {
        // SAFETY: ownership came from `rgflux_bennett_chandler_create`.
        drop(unsafe { Box::from_raw(session) });
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use ndarray::{ArrayView1, array};
    use rgsaddle::minmode::PointSurface;

    use super::super::{
        RGFLUX_INVALID_PARAMETER, RGFLUX_NO_EVALUATION, RGFLUX_NULL_REPORT, RGFLUX_NULL_SESSION,
        RGFLUX_NULL_SURFACE, RGFLUX_OK, RGFLUX_SURFACE_FAILED,
    };
    use super::*;

    const REFERENCE: [f64; 2] = [0.0, 0.0];
    const TANGENT: [f64; 2] = [1.0, 0.0];
    const STARTS: [[f64; 2]; 3] = [[0.0, 0.1], [0.0, -0.3], [0.0, 0.2]];

    /// `V = (-x^2 + 4 y^2) / 2`: unit barrier frequency along x.
    struct Saddle;

    impl PointSurface for Saddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((
                0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]),
                array![-x[0], 4.0 * x[1]],
            ))
        }
    }

    extern "C" fn saddle(
        _user: *mut c_void,
        n_dof: i64,
        x: *const f64,
        energy: *mut f64,
        gradient: *mut f64,
    ) -> i32 {
        if n_dof != 2 || x.is_null() || energy.is_null() || gradient.is_null() {
            return RGFLUX_INVALID_PARAMETER;
        }
        // SAFETY: the library supplies `n_dof` doubles.
        unsafe {
            let x = slice::from_raw_parts(x, 2);
            *energy = 0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]);
            slice::from_raw_parts_mut(gradient, 2).copy_from_slice(&[-x[0], 4.0 * x[1]]);
        }
        RGFLUX_OK
    }

    extern "C" fn refuse(
        _user: *mut c_void,
        _n_dof: i64,
        _x: *const f64,
        _energy: *mut f64,
        _gradient: *mut f64,
    ) -> i32 {
        1
    }

    fn config() -> RgfluxBennettChandlerConfig {
        RgfluxBennettChandlerConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.5,
            mass: 1.0,
            friction: 1.5,
            time_step: 0.05,
            steps: 240,
            record_every: 40,
            shots: 512,
            blocks: 8,
            seed: 17,
            plateau_record: 5,
        }
    }

    fn create(config: &RgfluxBennettChandlerConfig) -> *mut RgfluxBennettChandler {
        // SAFETY: the arrays have the lengths given.
        unsafe {
            rgflux_bennett_chandler_create(
                config,
                3,
                2,
                STARTS.as_flattened().as_ptr(),
                REFERENCE.as_ptr(),
                TANGENT.as_ptr(),
            )
        }
    }

    fn empty() -> RgfluxBennettChandlerResult {
        RgfluxBennettChandlerResult {
            version: RgfluxVersion { major: 0, minor: 0 },
            flags: 1,
            kappa: f64::NAN,
            error: f64::NAN,
            forward: -1,
            records: -1,
        }
    }

    #[test]
    fn the_session_returns_what_the_estimator_returns() {
        let starts: Vec<_> = STARTS
            .iter()
            .map(|x| Array1::from_vec(x.to_vec()))
            .collect();
        let settings = ShootingConfig::default()
            .with_thermal(0.5)
            .with_mass(1.0)
            .with_friction(1.5)
            .with_time_step(0.05)
            .with_steps(240)
            .with_record_every(40)
            .with_shots(512)
            .with_blocks(8)
            .with_seed(17)
            .with_plateau_record(5);
        let expected = bennett_chandler(
            &Saddle,
            &starts,
            ArrayView1::from(&REFERENCE),
            ArrayView1::from(&TANGENT),
            &settings,
        )
        .unwrap();

        let session = create(&config());
        assert!(!session.is_null());
        let mut result = empty();
        let (mut times, mut curve, mut written) = ([0.0; 6], [0.0; 6], 0);
        // SAFETY: the session is live and every array has six entries.
        unsafe {
            assert_eq!(
                rgflux_bennett_chandler_run(session, Some(saddle), ptr::null_mut()),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_result(session, &mut result),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_curve(
                    session,
                    times.as_mut_ptr(),
                    curve.as_mut_ptr(),
                    6,
                    &mut written,
                ),
                RGFLUX_OK
            );
            rgflux_bennett_chandler_free(session);
        }
        assert_eq!(result.kappa, expected.kappa);
        assert_eq!(result.error, expected.error);
        assert_eq!(result.forward, expected.forward as i64);
        assert_eq!((result.records, written), (6, 6));
        assert_eq!((result.version.major, result.flags), (RGFLUX_ABI_MAJOR, 0));
        assert_eq!(times.as_slice(), expected.time);
        assert_eq!(curve.as_slice(), expected.kappa_of_t);
        // Every configuration on the plane gives the same answer here, the
        // Kramers factor of a parabolic barrier.
        let kramers = (1.0_f64 + 0.75 * 0.75).sqrt() - 0.75;
        assert!(
            (result.kappa - kramers).abs() < 4.0 * result.error,
            "kappa {} error {} Kramers {kramers}",
            result.kappa,
            result.error
        );
    }

    #[test]
    fn a_failed_run_drops_the_previous_result() {
        let session = create(&config());
        let mut result = empty();
        // SAFETY: the session is live until it is freed.
        unsafe {
            assert_eq!(
                rgflux_bennett_chandler_result(session, &mut result),
                RGFLUX_NO_EVALUATION
            );
            assert_eq!(
                rgflux_bennett_chandler_run(session, Some(saddle), ptr::null_mut()),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_run(session, Some(refuse), ptr::null_mut()),
                RGFLUX_SURFACE_FAILED
            );
            assert_eq!(
                rgflux_bennett_chandler_result(session, &mut result),
                RGFLUX_NO_EVALUATION
            );
            assert_eq!(
                rgflux_bennett_chandler_run(session, Some(saddle), ptr::null_mut()),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_set_config(session, &config()),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_result(session, &mut result),
                RGFLUX_NO_EVALUATION
            );
            rgflux_bennett_chandler_free(session);
            rgflux_bennett_chandler_free(ptr::null_mut());
        }
    }

    #[test]
    fn every_misuse_has_its_own_status() {
        let mut refused = config();
        refused.version.major = RGFLUX_ABI_MAJOR + 1;
        assert!(create(&refused).is_null());
        refused = config();
        refused.shots = -1;
        assert!(create(&refused).is_null());
        for (n_starts, n_dof) in [(0, 2), (3, 0), (-1, 2), (i64::MAX, 2)] {
            // SAFETY: the shape is refused before the arrays are read.
            let session = unsafe {
                rgflux_bennett_chandler_create(
                    &config(),
                    n_starts,
                    n_dof,
                    STARTS.as_flattened().as_ptr(),
                    REFERENCE.as_ptr(),
                    TANGENT.as_ptr(),
                )
            };
            assert!(session.is_null(), "{n_starts} starts of {n_dof}");
        }

        let session = create(&config());
        let mut result = empty();
        // SAFETY: null pointers are refused before they are read.
        unsafe {
            assert_eq!(
                rgflux_bennett_chandler_run(ptr::null_mut(), Some(saddle), ptr::null_mut()),
                RGFLUX_NULL_SESSION
            );
            assert_eq!(
                rgflux_bennett_chandler_run(session, None, ptr::null_mut()),
                RGFLUX_NULL_SURFACE
            );
            assert_eq!(
                rgflux_bennett_chandler_set_config(session, ptr::null()),
                RGFLUX_INVALID_PARAMETER
            );
            assert_eq!(
                rgflux_bennett_chandler_result(ptr::null(), &mut result),
                RGFLUX_NULL_SESSION
            );
            assert_eq!(
                rgflux_bennett_chandler_result(session, ptr::null_mut()),
                RGFLUX_NULL_REPORT
            );
            // A value the method refuses is reported by the run.
            let mut cold = config();
            cold.thermal = 0.0;
            assert_eq!(
                rgflux_bennett_chandler_set_config(session, &cold),
                RGFLUX_OK
            );
            assert_eq!(
                rgflux_bennett_chandler_run(session, Some(saddle), ptr::null_mut()),
                RGFLUX_INVALID_PARAMETER
            );
            rgflux_bennett_chandler_free(session);
        }
    }
}
