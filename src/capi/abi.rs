//! The C ABI a host negotiates at run time. See `include/rgflux.h`.
//!
//! A host that loads the library by path resolves three symbols by name:
//! `rgflux_abi_stamp`, [`rgflux_abi_compatible`] and [`rgflux_ops_get`].
//! Everything else comes from the operations table, where a null member is
//! an operation this library does not have.
//!
//! Layout: the stamps, configs, results and callback structs keep their
//! layout within one major. [`RgfluxCaps`] and [`RgfluxOps`] start with a
//! `uint32_t size` and grow only at their end.
//!
//! Status word: `0` is success, and each failure has its own stable
//! negative `RGFLUX_*` code. A host branches on the code and shows
//! [`rgflux_last_error`] to a person. That string is valid until the next
//! `rgflux_*` call on the same thread, and null when the last call
//! succeeded.

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use rgsaddle::error::SaddleError;

use super::bennett_chandler::{
    RgfluxBennettChandler, RgfluxBennettChandlerAbiStamp, RgfluxBennettChandlerConfig,
    RgfluxBennettChandlerResult, rgflux_bennett_chandler_abi_stamp, rgflux_bennett_chandler_create,
    rgflux_bennett_chandler_curve, rgflux_bennett_chandler_free, rgflux_bennett_chandler_result,
    rgflux_bennett_chandler_run, rgflux_bennett_chandler_set_config,
};
use super::hyperplane::{
    RgfluxHyperplaneAbiStamp, RgfluxHyperplaneSampler, RgfluxHyperplaneTiConfig,
    RgfluxHyperplaneTiResult, RgfluxSampleHyperplaneFn, rgflux_hyperplane_abi_stamp,
    rgflux_hyperplane_sampler_create, rgflux_hyperplane_sampler_free,
    rgflux_hyperplane_thermodynamic_integration, rgflux_thermodynamic_derivative_observable,
};
use super::ohtst::{
    RgfluxOhtst, RgfluxOhtstAbiStamp, RgfluxOhtstConfig, RgfluxOhtstResult, rgflux_ohtst_abi_stamp,
    rgflux_ohtst_create, rgflux_ohtst_curve, rgflux_ohtst_free, rgflux_ohtst_result,
    rgflux_ohtst_run, rgflux_ohtst_set_config,
};
use super::pafi_transmission::{
    RgfluxPafiTransmissionConfig, RgfluxPafiTransmissionReport, rgflux_pafi_transmission,
    rgflux_pafi_transmission_config_default,
};
use super::{
    RGFLUX_ABI_MISMATCH, RGFLUX_INVALID_PARAMETER, RGFLUX_NULL_REPORT, RGFLUX_NULL_SESSION,
    RGFLUX_NULL_SURFACE, RGFLUX_OK, RGFLUX_SHAPE, RGFLUX_SOLVER, RgfluxAbiStamp, RgfluxPafi,
    RgfluxPafiConfig, RgfluxPafiResult, RgfluxPointSurfaceFn, abi_stamp, rgflux_pafi_create,
    rgflux_pafi_free, rgflux_pafi_profile, rgflux_pafi_result, rgflux_pafi_run,
    rgflux_pafi_set_config, status_of,
};

/// What this library can do, for a host to read before it calls.
///
/// The host sets `size` to `sizeof(rgflux_caps_t)` as it compiled it. The
/// library zeroes that many bytes, writes the members that fit, and sets
/// `size` to the bytes it wrote, so a member the host knows and the library
/// does not reads as zero. Each flag is 1 when supported and 0 when not.
/// This struct is outside the frozen layouts: it grows at its end.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgfluxCaps {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// Cartesian PAFI: `rgflux_pafi_*`.
    pub pafi: u32,
    /// OH-TST transmission: `rgflux_ohtst_*`.
    pub ohtst: u32,
    /// Fixed-plane lambda integration over a host sampler:
    /// `rgflux_hyperplane_*` and `rgflux_thermodynamic_derivative_observable`.
    pub hyperplane_ti: u32,
    /// Bennett-Chandler shooting from given configurations:
    /// `rgflux_bennett_chandler_*`.
    pub bennett_chandler: u32,
    /// PAFI transmission shooting: `rgflux_pafi_transmission` and `rgflux_pafi_transmission_config_default` (ABI minor 3).
    pub pafi_transmission: u32,
}

/// The operations of this library, as function pointers.
///
/// A host that loads the library at run time resolves `rgflux_abi_stamp`,
/// [`rgflux_abi_compatible`] and [`rgflux_ops_get`] by name and takes every
/// other entry from this table. The host sets `size` to
/// `sizeof(rgflux_ops_t)` as it compiled it. The library zeroes that many
/// bytes, writes the members that fit, and sets `size` to the bytes it
/// wrote. A null member is an operation this library does not have: one the
/// host's header knows and an older library lacks. Each member is the entry
/// point of the same name with the `rgflux_` prefix. This struct is outside
/// the frozen layouts: it grows at its end.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxOps {
    /// Bytes of this struct: in, the host's; out, those written.
    pub size: u32,
    /// Zero.
    pub reserved: u32,
    /// `rgflux_last_error`.
    pub last_error: Option<extern "C" fn() -> *const c_char>,
    /// `rgflux_version`.
    pub version: Option<extern "C" fn() -> *const c_char>,
    /// `rgflux_capabilities`.
    pub capabilities: Option<unsafe extern "C" fn(*mut RgfluxCaps) -> i32>,
    /// `rgflux_ohtst_abi_stamp`.
    pub ohtst_abi_stamp: Option<unsafe extern "C" fn(*mut RgfluxOhtstAbiStamp) -> i32>,
    /// `rgflux_hyperplane_abi_stamp`.
    pub hyperplane_abi_stamp: Option<unsafe extern "C" fn(*mut RgfluxHyperplaneAbiStamp) -> i32>,
    /// `rgflux_bennett_chandler_abi_stamp`.
    pub bennett_chandler_abi_stamp:
        Option<unsafe extern "C" fn(*mut RgfluxBennettChandlerAbiStamp) -> i32>,
    /// `rgflux_pafi_create`.
    pub pafi_create: Option<
        unsafe extern "C" fn(
            *const RgfluxPafiConfig,
            i64,
            i64,
            *const f64,
            *const f64,
            i64,
        ) -> *mut RgfluxPafi,
    >,
    /// `rgflux_pafi_set_config`.
    pub pafi_set_config:
        Option<unsafe extern "C" fn(*mut RgfluxPafi, *const RgfluxPafiConfig) -> i32>,
    /// `rgflux_pafi_run`.
    pub pafi_run: Option<
        unsafe extern "C" fn(*mut RgfluxPafi, Option<RgfluxPointSurfaceFn>, *mut c_void) -> i32,
    >,
    /// `rgflux_pafi_result`.
    pub pafi_result: Option<unsafe extern "C" fn(*const RgfluxPafi, *mut RgfluxPafiResult) -> i32>,
    /// `rgflux_pafi_profile`.
    pub pafi_profile: Option<
        unsafe extern "C" fn(
            *const RgfluxPafi,
            *mut f64,
            *mut f64,
            *mut f64,
            *mut f64,
            *mut f64,
            i64,
            *mut i64,
        ) -> i32,
    >,
    /// `rgflux_pafi_free`.
    pub pafi_free: Option<unsafe extern "C" fn(*mut RgfluxPafi)>,
    /// `rgflux_ohtst_create`.
    pub ohtst_create: Option<
        unsafe extern "C" fn(
            *const RgfluxOhtstConfig,
            i64,
            *const f64,
            *const f64,
        ) -> *mut RgfluxOhtst,
    >,
    /// `rgflux_ohtst_set_config`.
    pub ohtst_set_config:
        Option<unsafe extern "C" fn(*mut RgfluxOhtst, *const RgfluxOhtstConfig) -> i32>,
    /// `rgflux_ohtst_run`.
    pub ohtst_run: Option<
        unsafe extern "C" fn(*mut RgfluxOhtst, Option<RgfluxPointSurfaceFn>, *mut c_void) -> i32,
    >,
    /// `rgflux_ohtst_result`.
    pub ohtst_result:
        Option<unsafe extern "C" fn(*const RgfluxOhtst, *mut RgfluxOhtstResult) -> i32>,
    /// `rgflux_ohtst_curve`.
    pub ohtst_curve:
        Option<unsafe extern "C" fn(*const RgfluxOhtst, *mut f64, *mut f64, i64, *mut i64) -> i32>,
    /// `rgflux_ohtst_free`.
    pub ohtst_free: Option<unsafe extern "C" fn(*mut RgfluxOhtst)>,
    /// `rgflux_hyperplane_sampler_create`.
    pub hyperplane_sampler_create: Option<
        extern "C" fn(
            *mut c_void,
            Option<RgfluxSampleHyperplaneFn>,
        ) -> *mut RgfluxHyperplaneSampler,
    >,
    /// `rgflux_hyperplane_sampler_free`.
    pub hyperplane_sampler_free: Option<unsafe extern "C" fn(*mut RgfluxHyperplaneSampler)>,
    /// `rgflux_hyperplane_thermodynamic_integration`.
    pub hyperplane_thermodynamic_integration: Option<
        unsafe extern "C" fn(
            *mut RgfluxHyperplaneSampler,
            *const f64,
            *const f64,
            usize,
            *const RgfluxHyperplaneTiConfig,
            *mut RgfluxHyperplaneTiResult,
        ) -> i32,
    >,
    /// `rgflux_thermodynamic_derivative_observable`.
    pub thermodynamic_derivative_observable: Option<extern "C" fn() -> *const c_char>,
    /// `rgflux_bennett_chandler_create`.
    pub bennett_chandler_create: Option<
        unsafe extern "C" fn(
            *const RgfluxBennettChandlerConfig,
            i64,
            i64,
            *const f64,
            *const f64,
            *const f64,
        ) -> *mut RgfluxBennettChandler,
    >,
    /// `rgflux_bennett_chandler_set_config`.
    pub bennett_chandler_set_config: Option<
        unsafe extern "C" fn(*mut RgfluxBennettChandler, *const RgfluxBennettChandlerConfig) -> i32,
    >,
    /// `rgflux_bennett_chandler_run`.
    pub bennett_chandler_run: Option<
        unsafe extern "C" fn(
            *mut RgfluxBennettChandler,
            Option<RgfluxPointSurfaceFn>,
            *mut c_void,
        ) -> i32,
    >,
    /// `rgflux_bennett_chandler_result`.
    pub bennett_chandler_result: Option<
        unsafe extern "C" fn(*const RgfluxBennettChandler, *mut RgfluxBennettChandlerResult) -> i32,
    >,
    /// `rgflux_bennett_chandler_curve`.
    pub bennett_chandler_curve: Option<
        unsafe extern "C" fn(
            *const RgfluxBennettChandler,
            *mut f64,
            *mut f64,
            i64,
            *mut i64,
        ) -> i32,
    >,
    /// `rgflux_bennett_chandler_free`.
    pub bennett_chandler_free: Option<unsafe extern "C" fn(*mut RgfluxBennettChandler)>,
    /// `rgflux_pafi_transmission_config_default` (ABI minor 3).
    pub pafi_transmission_config_default:
        Option<unsafe extern "C" fn(*mut RgfluxPafiTransmissionConfig) -> i32>,
    /// `rgflux_pafi_transmission` (ABI minor 3).
    pub pafi_transmission: Option<
        unsafe extern "C" fn(
            *const RgfluxPafiTransmissionConfig,
            i64,
            i64,
            *const f64,
            *const f64,
            *const f64,
            *const i64,
            *const f64,
            *const f64,
            Option<RgfluxPointSurfaceFn>,
            *mut c_void,
            *mut RgfluxPafiTransmissionReport,
        ) -> i32,
    >,
}

/// Function pointers in [`RgfluxOps`].
const OPERATIONS: usize = 30;

const _: () = {
    assert!(size_of::<RgfluxCaps>() == 24);
    assert!(size_of::<RgfluxOps>() == 8 + OPERATIONS * size_of::<usize>());
};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

// The slot may be gone while a thread exits, so neither call insists on it.
fn set_error(message: &str) {
    let text = CString::new(message).unwrap_or_else(|_| c"error message contained NUL".to_owned());
    let _ = LAST_ERROR.try_with(|slot| *slot.borrow_mut() = Some(text));
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| slot.borrow_mut().take());
}

/// A status other than success, with the text for `rgflux_last_error`.
pub(super) struct Failure {
    status: i32,
    message: String,
}

impl Failure {
    pub(super) fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub(super) fn session(what: &str) -> Self {
        Self::new(RGFLUX_NULL_SESSION, format!("null {what}"))
    }

    pub(super) fn surface(what: &str) -> Self {
        Self::new(RGFLUX_NULL_SURFACE, format!("null {what}"))
    }

    pub(super) fn report(what: &str) -> Self {
        Self::new(RGFLUX_NULL_REPORT, format!("null {what}"))
    }

    pub(super) fn parameter(what: &str) -> Self {
        Self::new(RGFLUX_INVALID_PARAMETER, format!("null {what}"))
    }
}

impl From<SaddleError> for Failure {
    fn from(err: SaddleError) -> Self {
        Self::new(status_of(&err), err.to_string())
    }
}

/// Run `body` at the boundary: a panic becomes `RGFLUX_SOLVER`, a failure
/// stores its message, and a success clears the error slot.
fn caught<T>(body: impl FnOnce() -> Result<T, Failure>) -> Result<T, i32> {
    let failure = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => {
            clear_error();
            return Ok(value);
        }
        Ok(Err(failure)) => failure,
        Err(_) => Failure::new(RGFLUX_SOLVER, "fault inside rgflux"),
    };
    set_error(&failure.message);
    Err(failure.status)
}

/// The status of a call.
pub(super) fn guard(body: impl FnOnce() -> Result<(), Failure>) -> i32 {
    caught(body).err().unwrap_or(RGFLUX_OK)
}

/// The handle a constructor returns, or null.
pub(super) fn guard_handle<T>(body: impl FnOnce() -> Result<T, Failure>) -> *mut T {
    caught(body).map_or(ptr::null_mut(), |session| Box::into_raw(Box::new(session)))
}

/// The bytes of a `total`-byte struct that fit in `host` bytes without
/// splitting a member. Members before `split` are `small` bytes each and
/// those after it `large` bytes each.
fn whole_members(host: usize, total: usize, split: usize, small: usize, large: usize) -> usize {
    let fit = host.min(total);
    if fit <= split {
        fit - fit % small
    } else {
        split + (fit - split) / large * large
    }
}

/// Zero the `size` bytes the host declared at `out`, copy the whole members
/// of `value` that fit, and store the bytes written in `size`.
///
/// # Safety
///
/// `out` is null, or writable for the `u32` it starts with and for as many
/// bytes as that `u32` says. `T` is `repr(C)`, starts with a `u32`, and has
/// no padding.
unsafe fn write_prefix<T>(
    out: *mut T,
    value: &T,
    what: &str,
    split: usize,
    small: usize,
    large: usize,
) -> Result<(), Failure> {
    if out.is_null() {
        return Err(Failure::parameter(what));
    }
    // SAFETY: `out` starts with a readable `u32`.
    let host = unsafe { ptr::read_unaligned(out as *const u32) } as usize;
    if host < size_of::<u32>() {
        return Err(Failure::new(
            RGFLUX_SHAPE,
            format!("{what}: size {host} is smaller than the size member"),
        ));
    }
    let wrote = whole_members(host, size_of::<T>(), split, small, large);
    // SAFETY: `out` is writable for `host` bytes and `wrote <= host`;
    // `value` is `wrote` readable bytes that do not overlap `out`.
    unsafe {
        ptr::write_bytes(out as *mut u8, 0, host);
        ptr::copy_nonoverlapping(value as *const T as *const u8, out as *mut u8, wrote);
        ptr::write_unaligned(out as *mut u32, wrote as u32);
    }
    Ok(())
}

/// Message of the last `rgflux_*` call on this thread that failed, or null
/// when the last call succeeded. NUL-terminated; do not free. The pointer is
/// valid until the next `rgflux_*` call on the same thread. The `*_free`
/// functions, [`rgflux_version`] and
/// `rgflux_thermodynamic_derivative_observable` leave the message alone.
#[unsafe(no_mangle)]
pub extern "C" fn rgflux_last_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| slot.borrow().as_ref().map_or(ptr::null(), |s| s.as_ptr()))
        .unwrap_or(ptr::null())
}

/// Library version string. Process-static, NUL-terminated; do not free.
#[unsafe(no_mangle)]
pub extern "C" fn rgflux_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0")
        .as_ptr()
        .cast::<c_char>()
}

/// Whether this library serves a host compiled against `host`: the same
/// major and the same struct sizes. The minor is not compared.
///
/// Returns `RGFLUX_OK` when it does, `RGFLUX_ABI_MISMATCH` when it does
/// not, and `RGFLUX_INVALID_PARAMETER` when `host` is null.
///
/// # Safety
///
/// `host` is null or one readable `rgflux_abi_stamp_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_abi_compatible(host: *const RgfluxAbiStamp) -> i32 {
    guard(|| {
        if host.is_null() {
            return Err(Failure::parameter("host ABI stamp"));
        }
        // SAFETY: `host` is one readable stamp.
        let host = unsafe { host.read() };
        let own = abi_stamp();
        let sizes = |stamp: &RgfluxAbiStamp| {
            [
                stamp.sizeof_version,
                stamp.sizeof_pafi_config,
                stamp.sizeof_pafi_result,
            ]
        };
        if host.major != own.major || sizes(&host) != sizes(&own) {
            return Err(Failure::new(
                RGFLUX_ABI_MISMATCH,
                format!(
                    "host ABI {}.{} with struct sizes {:?} against library ABI {}.{} with {:?}",
                    host.major,
                    host.minor,
                    sizes(&host),
                    own.major,
                    own.minor,
                    sizes(&own)
                ),
            ));
        }
        Ok(())
    })
}

/// Fill `out` with the capabilities of this library.
///
/// Returns `RGFLUX_OK`, `RGFLUX_INVALID_PARAMETER` when `out` is null, or
/// `RGFLUX_SHAPE` when `out->size` is smaller than the `size` member.
///
/// # Safety
///
/// `out` is null or writable for `out->size` bytes, which the host set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_capabilities(out: *mut RgfluxCaps) -> i32 {
    guard(|| {
        let caps = RgfluxCaps {
            size: 0,
            pafi: 1,
            ohtst: 1,
            hyperplane_ti: 1,
            bennett_chandler: 1,
            pafi_transmission: 1,
        };
        let word = size_of::<u32>();
        // SAFETY: the caller's contract; the struct is six `u32`.
        unsafe {
            write_prefix(
                out,
                &caps,
                "capabilities",
                size_of::<RgfluxCaps>(),
                word,
                word,
            )
        }
    })
}

/// Fill `out` with the operations of this library.
///
/// Returns `RGFLUX_OK`, `RGFLUX_INVALID_PARAMETER` when `out` is null, or
/// `RGFLUX_SHAPE` when `out->size` is smaller than the `size` member.
///
/// # Safety
///
/// `out` is null or writable for `out->size` bytes, which the host set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_ops_get(out: *mut RgfluxOps) -> i32 {
    guard(|| {
        let ops = RgfluxOps {
            size: 0,
            reserved: 0,
            last_error: Some(rgflux_last_error),
            version: Some(rgflux_version),
            capabilities: Some(rgflux_capabilities),
            ohtst_abi_stamp: Some(rgflux_ohtst_abi_stamp),
            hyperplane_abi_stamp: Some(rgflux_hyperplane_abi_stamp),
            bennett_chandler_abi_stamp: Some(rgflux_bennett_chandler_abi_stamp),
            pafi_create: Some(rgflux_pafi_create),
            pafi_set_config: Some(rgflux_pafi_set_config),
            pafi_run: Some(rgflux_pafi_run),
            pafi_result: Some(rgflux_pafi_result),
            pafi_profile: Some(rgflux_pafi_profile),
            pafi_free: Some(rgflux_pafi_free),
            ohtst_create: Some(rgflux_ohtst_create),
            ohtst_set_config: Some(rgflux_ohtst_set_config),
            ohtst_run: Some(rgflux_ohtst_run),
            ohtst_result: Some(rgflux_ohtst_result),
            ohtst_curve: Some(rgflux_ohtst_curve),
            ohtst_free: Some(rgflux_ohtst_free),
            hyperplane_sampler_create: Some(rgflux_hyperplane_sampler_create),
            hyperplane_sampler_free: Some(rgflux_hyperplane_sampler_free),
            hyperplane_thermodynamic_integration: Some(rgflux_hyperplane_thermodynamic_integration),
            thermodynamic_derivative_observable: Some(rgflux_thermodynamic_derivative_observable),
            bennett_chandler_create: Some(rgflux_bennett_chandler_create),
            bennett_chandler_set_config: Some(rgflux_bennett_chandler_set_config),
            bennett_chandler_run: Some(rgflux_bennett_chandler_run),
            bennett_chandler_result: Some(rgflux_bennett_chandler_result),
            bennett_chandler_curve: Some(rgflux_bennett_chandler_curve),
            bennett_chandler_free: Some(rgflux_bennett_chandler_free),
            pafi_transmission_config_default: Some(rgflux_pafi_transmission_config_default),
            pafi_transmission: Some(rgflux_pafi_transmission),
        };
        let word = size_of::<u32>();
        // SAFETY: the caller's contract; the struct is two `u32` and then
        // function pointers.
        unsafe {
            write_prefix(
                out,
                &ops,
                "operations table",
                2 * word,
                word,
                size_of::<usize>(),
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    fn last_error() -> Option<String> {
        let text = rgflux_last_error();
        // SAFETY: null or a NUL-terminated string valid until the next call.
        (!text.is_null()).then(|| unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned())
    }

    #[test]
    fn a_panic_becomes_a_solver_status() {
        let status = guard(|| panic!("the boundary test panics on purpose"));
        assert_eq!(status, RGFLUX_SOLVER);
        assert_eq!(last_error().as_deref(), Some("fault inside rgflux"));
        assert_eq!(guard(|| Ok(())), RGFLUX_OK);
        assert_eq!(last_error(), None);
        let handle: *mut u8 = guard_handle(|| panic!("the boundary test panics on purpose"));
        assert!(handle.is_null());
        assert_eq!(last_error().as_deref(), Some("fault inside rgflux"));
    }

    #[test]
    fn a_failure_keeps_its_code_and_its_message() {
        let status = guard(|| Err(Failure::new(RGFLUX_SHAPE, "not here")));
        assert_eq!(status, RGFLUX_SHAPE);
        assert_eq!(last_error().as_deref(), Some("not here"));
        let status = guard(|| Err(SaddleError::Invalid("one\0two".into()).into()));
        assert_eq!(status, RGFLUX_INVALID_PARAMETER);
        assert_eq!(last_error().as_deref(), Some("error message contained NUL"));
    }

    #[test]
    fn a_prefix_never_splits_a_member() {
        // Five four-byte members.
        assert_eq!(whole_members(20, 20, 20, 4, 4), 20);
        assert_eq!(whole_members(200, 20, 20, 4, 4), 20);
        assert_eq!(whole_members(11, 20, 20, 4, 4), 8);
        assert_eq!(whole_members(4, 20, 20, 4, 4), 4);
        // Two four-byte members, then eight-byte ones.
        assert_eq!(whole_members(7, 232, 8, 4, 8), 4);
        assert_eq!(whole_members(8, 232, 8, 4, 8), 8);
        assert_eq!(whole_members(23, 232, 8, 4, 8), 16);
        assert_eq!(whole_members(1000, 232, 8, 4, 8), 232);
    }

    #[test]
    fn every_operation_of_this_library_is_in_the_table() {
        let mut words = [usize::MAX; 1 + OPERATIONS];
        words[0] = 0;
        // SAFETY: `words` is as large and as aligned as the table.
        let status = unsafe {
            let table = words.as_mut_ptr().cast::<RgfluxOps>();
            (*table).size = size_of::<RgfluxOps>() as u32;
            rgflux_ops_get(table)
        };
        assert_eq!(status, RGFLUX_OK);
        assert_eq!(words[0] as u32 as usize, size_of::<RgfluxOps>());
        assert!(words[1..].iter().all(|&entry| entry != 0));
    }
}
