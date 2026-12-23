//! Fixed-plane lambda integration over a host sampler. See
//! `include/rgflux.h`.
//!
//! The host holds the plane and mixes the two potentials.
//! [`rgflux_hyperplane_thermodynamic_integration`] asks its callback for one
//! complete ensemble per Gauss-Legendre node and integrates the emitted
//! `V_full - V_harmonic` with [`thermodynamic_integration`]. The budget,
//! observation, config, result and callback layouts match the hyperplane
//! types of `rgsaddle.h`.

use std::ffi::{CString, c_char, c_void};
use std::mem::{offset_of, size_of};
use std::ptr;
use std::slice;
use std::sync::OnceLock;

use ndarray::Array1;
use rgsaddle::error::SaddleError;
use rgsaddle::projector::{
    Hyperplane, HyperplaneEnsemble, HyperplaneObservation, HyperplaneSampleBudget,
    HyperplaneSampler,
};

use super::abi::{Failure, guard, guard_handle};
use super::{
    RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR, RGFLUX_ABI_MISMATCH, RGFLUX_INVALID_PARAMETER,
    RGFLUX_NON_FINITE, RGFLUX_NULL_REPORT, RGFLUX_OK, RgfluxVersion, as_i64_saturated,
};
use crate::ohtst::{
    THERMODYNAMIC_DERIVATIVE, ThermodynamicIntegrationConfig, thermodynamic_integration,
};

/// Sizes of the hyperplane wire structs of the linked library.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgfluxHyperplaneAbiStamp {
    /// ABI major of the library.
    pub major: u32,
    /// ABI minor of the library.
    pub minor: u32,
    /// `sizeof(rgflux_hyperplane_budget_t)` in the library.
    pub sizeof_hyperplane_budget: u64,
    /// `sizeof(rgflux_hyperplane_observation_t)` in the library.
    pub sizeof_hyperplane_observation: u64,
    /// `sizeof(rgflux_hyperplane_ti_config_t)` in the library.
    pub sizeof_hyperplane_ti_config: u64,
    /// `sizeof(rgflux_hyperplane_ti_result_t)` in the library.
    pub sizeof_hyperplane_ti_result: u64,
}

/// One callback sampling request.
#[repr(C)]
pub struct RgfluxHyperplaneBudget {
    /// ABI version, stamped by the library.
    pub version: RgfluxVersion,
    /// Bit flags. Zeroed by the library.
    pub flags: u64,
    /// Thermal energy `kT` in the energy unit of the host.
    pub thermal: f64,
    /// Deterministic seed of this ensemble.
    pub seed: u64,
    /// Fewest warm-up steps.
    pub thermalize: i64,
    /// Steps between records.
    pub stride: i64,
    /// Records to emit.
    pub samples: i64,
    /// Coupling parameter in `[0, 1]`, or NaN outside lambda integration.
    pub lambda: f64,
    /// 1 when the records should carry positions, 0 when not.
    pub positions: i32,
}

/// One borrowed callback observation.
#[repr(C)]
pub struct RgfluxHyperplaneObservation {
    /// Constraint force along the positive unit normal.
    pub constraint_force: f64,
    /// Position of `dimension` entries, or null when not requested.
    pub position: *const f64,
    /// Projected force of `dimension` entries, or null when unavailable.
    pub projected_force: *const f64,
    /// `V_full - V_harmonic`, or NaN when not requested.
    pub thermodynamic_derivative: f64,
}

/// Emit one observation. The host calls it with the emit context it was
/// given; the borrowed arrays need only live through the call.
pub type RgfluxHyperplaneEmitFn =
    extern "C" fn(*mut c_void, *const RgfluxHyperplaneObservation) -> i32;

/// Host callback for one complete constrained ensemble: context, point,
/// unit normal, dimension, budget, emit function and emit context.
pub type RgfluxSampleHyperplaneFn = extern "C" fn(
    *mut c_void,
    *const f64,
    *const f64,
    usize,
    *const RgfluxHyperplaneBudget,
    RgfluxHyperplaneEmitFn,
    *mut c_void,
) -> i32;

/// Opaque callback sampler.
pub struct RgfluxHyperplaneSampler {
    context: *mut c_void,
    sample: RgfluxSampleHyperplaneFn,
}

/// Fixed-plane lambda integration settings.
#[repr(C)]
pub struct RgfluxHyperplaneTiConfig {
    /// ABI version this value was built against.
    pub version: RgfluxVersion,
    /// Bit flags. Reserved; write zero.
    pub flags: u64,
    /// Thermal energy `kT` in the energy unit of the host.
    pub thermal: f64,
    /// Gauss-Legendre nodes on `[0, 1]`.
    pub nodes: i64,
    /// Fewest warm-up steps at every node.
    pub thermalize: i64,
    /// Steps between records.
    pub stride: i64,
    /// Records at every node.
    pub samples: i64,
    /// Blocks for the error at every node.
    pub blocks: i64,
    /// Seed of the first node; each later node adds one.
    pub seed: u64,
}

/// Fixed-plane lambda integration result.
#[repr(C)]
pub struct RgfluxHyperplaneTiResult {
    /// `F_full - F_harmonic`.
    pub free_energy: f64,
    /// Propagated block standard error.
    pub error: f64,
    /// Records of the callback summed over the nodes.
    pub evaluations: i64,
}

const _: () = {
    let pointer = size_of::<*const f64>();
    assert!(size_of::<RgfluxHyperplaneBudget>() == 72);
    assert!(offset_of!(RgfluxHyperplaneBudget, thermal) == 16);
    assert!(offset_of!(RgfluxHyperplaneBudget, samples) == 48);
    assert!(offset_of!(RgfluxHyperplaneBudget, lambda) == 56);
    assert!(offset_of!(RgfluxHyperplaneBudget, positions) == 64);
    assert!(size_of::<RgfluxHyperplaneObservation>() == 16 + 2 * pointer);
    assert!(offset_of!(RgfluxHyperplaneObservation, position) == 8);
    assert!(offset_of!(RgfluxHyperplaneObservation, projected_force) == 8 + pointer);
    assert!(size_of::<RgfluxHyperplaneTiConfig>() == 72);
    assert!(offset_of!(RgfluxHyperplaneTiConfig, thermal) == 16);
    assert!(offset_of!(RgfluxHyperplaneTiConfig, nodes) == 24);
    assert!(offset_of!(RgfluxHyperplaneTiConfig, seed) == 64);
    assert!(size_of::<RgfluxHyperplaneTiResult>() == 24);
    assert!(offset_of!(RgfluxHyperplaneTiResult, evaluations) == 16);
};

struct Emitted {
    dimension: usize,
    observations: Vec<HyperplaneObservation>,
    derivative_required: bool,
    error: Option<SaddleError>,
}

extern "C" fn emit_observation(
    context: *mut c_void,
    observation: *const RgfluxHyperplaneObservation,
) -> i32 {
    if context.is_null() || observation.is_null() {
        return RGFLUX_NULL_REPORT;
    }
    // SAFETY: both pointers are valid for the callback invocation by contract.
    let emitted = unsafe { &mut *context.cast::<Emitted>() };
    // SAFETY: checked non-null above and borrowed only for this call.
    let observation = unsafe { &*observation };
    let copy = |pointer: *const f64| {
        (!pointer.is_null()).then(|| {
            // SAFETY: callback arrays have `dimension` entries by contract.
            unsafe { Array1::from_vec(slice::from_raw_parts(pointer, emitted.dimension).to_vec()) }
        })
    };
    let mut record =
        HyperplaneObservation::default().with_constraint_force(observation.constraint_force);
    record.position = copy(observation.position);
    record.projected_force = copy(observation.projected_force);
    if observation.thermodynamic_derivative.is_finite() {
        record.observables.insert(
            THERMODYNAMIC_DERIVATIVE.into(),
            observation.thermodynamic_derivative,
        );
    } else if emitted.derivative_required {
        emitted.error = Some(SaddleError::NonFinite("thermodynamic derivative"));
        emitted.observations.push(record);
        return RGFLUX_NON_FINITE;
    }
    emitted.observations.push(record);
    RGFLUX_OK
}

impl HyperplaneSampler for RgfluxHyperplaneSampler {
    fn sample_hyperplane(
        &mut self,
        plane: &Hyperplane,
        budget: &HyperplaneSampleBudget,
    ) -> Result<HyperplaneEnsemble, SaddleError> {
        let request = RgfluxHyperplaneBudget {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: budget.thermal,
            seed: budget.seed,
            thermalize: as_i64_saturated(budget.thermalize),
            stride: as_i64_saturated(budget.stride),
            samples: as_i64_saturated(budget.samples),
            lambda: budget.lambda.unwrap_or(f64::NAN),
            positions: i32::from(budget.positions),
        };
        let mut emitted = Emitted {
            dimension: plane.dim(),
            observations: Vec::with_capacity(budget.samples),
            derivative_required: budget.lambda.is_some(),
            error: None,
        };
        let status = (self.sample)(
            self.context,
            plane.point().as_ptr(),
            plane.normal().as_ptr(),
            plane.dim(),
            &request,
            emit_observation,
            (&mut emitted as *mut Emitted).cast(),
        );
        if let Some(error) = emitted.error {
            return Err(error);
        }
        if status != RGFLUX_OK {
            return Err(SaddleError::Surface(format!(
                "hyperplane sampler callback status {status}"
            )));
        }
        let evaluations = emitted.observations.len();
        Ok(HyperplaneEnsemble::new(
            emitted.observations,
            evaluations,
            1.0,
        ))
    }
}

/// Write the ABI version and the hyperplane struct sizes of the library.
///
/// # Safety
/// `out` is a valid stamp or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_hyperplane_abi_stamp(out: *mut RgfluxHyperplaneAbiStamp) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(Failure::parameter("hyperplane ABI stamp"));
        }
        let stamp = RgfluxHyperplaneAbiStamp {
            major: RGFLUX_ABI_MAJOR,
            minor: RGFLUX_ABI_MINOR,
            sizeof_hyperplane_budget: size_of::<RgfluxHyperplaneBudget>() as u64,
            sizeof_hyperplane_observation: size_of::<RgfluxHyperplaneObservation>() as u64,
            sizeof_hyperplane_ti_config: size_of::<RgfluxHyperplaneTiConfig>() as u64,
            sizeof_hyperplane_ti_result: size_of::<RgfluxHyperplaneTiResult>() as u64,
        };
        // SAFETY: checked non-null above and writable by contract.
        unsafe { out.write(stamp) };
        Ok(())
    })
}

/// Create a sampler over a host callback. NULL for a null callback.
#[unsafe(no_mangle)]
pub extern "C" fn rgflux_hyperplane_sampler_create(
    context: *mut c_void,
    sample: Option<RgfluxSampleHyperplaneFn>,
) -> *mut RgfluxHyperplaneSampler {
    guard_handle(|| {
        let sample = sample.ok_or_else(|| Failure::surface("hyperplane sample callback"))?;
        Ok(RgfluxHyperplaneSampler { context, sample })
    })
}

/// Stable observable name for `V_full - V_harmonic`. Process-static,
/// NUL-terminated; do not free.
#[unsafe(no_mangle)]
pub extern "C" fn rgflux_thermodynamic_derivative_observable() -> *const c_char {
    static NAME: OnceLock<Option<CString>> = OnceLock::new();
    NAME.get_or_init(|| CString::new(THERMODYNAMIC_DERIVATIVE).ok())
        .as_ref()
        .map_or(ptr::null(), |name| name.as_ptr())
}

/// Free a callback sampler. Null is accepted.
///
/// # Safety
///
/// A non-null pointer must come from [`rgflux_hyperplane_sampler_create`]
/// and must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_hyperplane_sampler_free(sampler: *mut RgfluxHyperplaneSampler) {
    if !sampler.is_null() {
        // SAFETY: ownership came from `rgflux_hyperplane_sampler_create`.
        drop(unsafe { Box::from_raw(sampler) });
    }
}

/// Integrate `F_full - F_harmonic` on the plane through `point` with
/// `normal`, one callback ensemble per Gauss-Legendre node.
///
/// # Safety
///
/// `sampler` must be a live sampler from the matching constructor. `point`
/// and `normal` must each address `dimension` doubles. `config` and
/// `result` must address a readable and a writable value for the duration
/// of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgflux_hyperplane_thermodynamic_integration(
    sampler: *mut RgfluxHyperplaneSampler,
    point: *const f64,
    normal: *const f64,
    dimension: usize,
    config: *const RgfluxHyperplaneTiConfig,
    result: *mut RgfluxHyperplaneTiResult,
) -> i32 {
    guard(|| {
        // SAFETY: a non-null sampler is live and not shared, by contract.
        let sampler =
            unsafe { sampler.as_mut() }.ok_or_else(|| Failure::session("hyperplane sampler"))?;
        if point.is_null() || normal.is_null() {
            return Err(Failure::surface("hyperplane point or normal"));
        }
        if config.is_null() || result.is_null() || dimension == 0 {
            return Err(Failure::new(
                RGFLUX_NULL_REPORT,
                "lambda integration needs a config, a result and a positive dimension",
            ));
        }
        // SAFETY: checked non-null above.
        let config = unsafe { &*config };
        // Compatibility is the major; the minor a caller stamps is
        // informational, so a config from another minor is accepted.
        if config.version.major != RGFLUX_ABI_MAJOR {
            return Err(Failure::new(
                RGFLUX_ABI_MISMATCH,
                format!(
                    "lambda integration config of ABI major {} against {RGFLUX_ABI_MAJOR}",
                    config.version.major
                ),
            ));
        }
        let count = |value: i64, least: usize, name: &str| {
            usize::try_from(value)
                .ok()
                .filter(|count| *count >= least)
                .ok_or_else(|| {
                    Failure::new(
                        RGFLUX_INVALID_PARAMETER,
                        format!("lambda integration {name} is {value}"),
                    )
                })
        };
        let settings = ThermodynamicIntegrationConfig::default()
            .with_thermal(config.thermal)
            .with_nodes(count(config.nodes, 1, "nodes")?)
            .with_thermalize(count(config.thermalize, 0, "thermalize")?)
            .with_stride(count(config.stride, 1, "stride")?)
            .with_samples(count(config.samples, 1, "samples")?)
            .with_blocks(count(config.blocks, 1, "blocks")?)
            .with_seed(config.seed);
        // SAFETY: both pointers are checked above and address `dimension`
        // doubles by contract.
        let plane = unsafe {
            Hyperplane::new(
                Array1::from_vec(slice::from_raw_parts(point, dimension).to_vec()),
                Array1::from_vec(slice::from_raw_parts(normal, dimension).to_vec()),
            )
        }?;
        let estimate = thermodynamic_integration(sampler, &plane, &settings)?;
        // SAFETY: checked non-null above and writable by contract.
        unsafe {
            result.write(RgfluxHyperplaneTiResult {
                free_energy: estimate.free_energy,
                error: estimate.error,
                evaluations: as_i64_saturated(estimate.evaluations),
            });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::super::{RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES, RGFLUX_NOT_EQUILIBRATED};
    use super::*;

    extern "C" fn sample(
        _context: *mut c_void,
        point: *const f64,
        _normal: *const f64,
        _dimension: usize,
        budget: *const RgfluxHyperplaneBudget,
        emit: RgfluxHyperplaneEmitFn,
        emit_context: *mut c_void,
    ) -> i32 {
        // SAFETY: the library supplies these pointers for the callback.
        let budget = unsafe { &*budget };
        for _ in 0..budget.samples {
            let observation = RgfluxHyperplaneObservation {
                constraint_force: 0.0,
                position: point,
                projected_force: ptr::null(),
                thermodynamic_derivative: 0.0,
            };
            let status = emit(emit_context, &observation);
            if status != RGFLUX_OK {
                return status;
            }
        }
        RGFLUX_OK
    }

    #[test]
    fn thermodynamic_derivative_observable_is_stable() {
        // SAFETY: returns a process-static NUL-terminated string.
        let name = unsafe { CStr::from_ptr(rgflux_thermodynamic_derivative_observable()) };
        assert_eq!(name.to_str().unwrap(), THERMODYNAMIC_DERIVATIVE);
    }

    #[test]
    fn callback_ti_returns_the_emitted_constant() {
        let sampler = rgflux_hyperplane_sampler_create(ptr::null_mut(), Some(sample));
        let point = [0.0, 0.0];
        let normal = [1.0, 0.0];
        let config = RgfluxHyperplaneTiConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.2,
            nodes: 4,
            thermalize: 0,
            stride: 1,
            samples: 100,
            blocks: 4,
            seed: 3,
        };
        let mut result = RgfluxHyperplaneTiResult {
            free_energy: f64::NAN,
            error: f64::NAN,
            evaluations: -1,
        };
        // SAFETY: all pointers remain valid through the call.
        let status = unsafe {
            rgflux_hyperplane_thermodynamic_integration(
                sampler,
                point.as_ptr(),
                normal.as_ptr(),
                point.len(),
                &config,
                &mut result,
            )
        };
        assert_eq!(status, RGFLUX_OK);
        assert_eq!(result.free_energy, 0.0);
        assert_eq!(result.error, 0.0);
        assert_eq!(result.evaluations, 400);
        // SAFETY: sampler came from the matching constructor.
        unsafe { rgflux_hyperplane_sampler_free(sampler) };
    }

    fn integration_status(
        sample: RgfluxSampleHyperplaneFn,
        config: &RgfluxHyperplaneTiConfig,
    ) -> i32 {
        let sampler = rgflux_hyperplane_sampler_create(ptr::null_mut(), Some(sample));
        let point = [0.0, 0.0];
        let normal = [1.0, 0.0];
        let mut result = RgfluxHyperplaneTiResult {
            free_energy: f64::NAN,
            error: f64::NAN,
            evaluations: -1,
        };
        // SAFETY: the pointers stay valid through the call, and the sampler
        // came from the matching constructor.
        unsafe {
            let status = rgflux_hyperplane_thermodynamic_integration(
                sampler,
                point.as_ptr(),
                normal.as_ptr(),
                point.len(),
                config,
                &mut result,
            );
            rgflux_hyperplane_sampler_free(sampler);
            status
        }
    }

    fn ti_config(samples: i64, blocks: i64) -> RgfluxHyperplaneTiConfig {
        RgfluxHyperplaneTiConfig {
            version: RgfluxVersion {
                major: RGFLUX_ABI_MAJOR,
                minor: RGFLUX_ABI_MINOR,
            },
            flags: 0,
            thermal: 0.2,
            nodes: 1,
            thermalize: 0,
            stride: 1,
            samples,
            blocks,
            seed: 1,
        }
    }

    extern "C" fn sample_non_finite(
        _context: *mut c_void,
        _point: *const f64,
        _normal: *const f64,
        _dimension: usize,
        budget: *const RgfluxHyperplaneBudget,
        emit: RgfluxHyperplaneEmitFn,
        emit_context: *mut c_void,
    ) -> i32 {
        // SAFETY: the library supplies these pointers for the callback.
        let budget = unsafe { &*budget };
        for _ in 0..budget.samples {
            let observation = RgfluxHyperplaneObservation {
                constraint_force: 0.0,
                position: ptr::null(),
                projected_force: ptr::null(),
                thermodynamic_derivative: f64::NAN,
            };
            let status = emit(emit_context, &observation);
            if status != RGFLUX_OK {
                return status;
            }
        }
        RGFLUX_OK
    }

    extern "C" fn sample_series(
        _context: *mut c_void,
        _point: *const f64,
        _normal: *const f64,
        _dimension: usize,
        budget: *const RgfluxHyperplaneBudget,
        emit: RgfluxHyperplaneEmitFn,
        emit_context: *mut c_void,
    ) -> i32 {
        // SAFETY: the library supplies these pointers for the callback.
        let budget = unsafe { &*budget };
        let kind = budget.seed;
        for index in 0..budget.samples {
            let value = if kind == 14 {
                let shift = if index < budget.samples / 2 {
                    0.0
                } else {
                    0.05
                };
                let alternation = if index % 2 == 0 { 1.0 } else { -1.0 };
                shift + alternation
            } else {
                0.01 * index as f64 + if index % 2 == 0 { 0.001 } else { -0.001 }
            };
            let observation = RgfluxHyperplaneObservation {
                constraint_force: 0.0,
                position: ptr::null(),
                projected_force: ptr::null(),
                thermodynamic_derivative: value,
            };
            let status = emit(emit_context, &observation);
            if status != RGFLUX_OK {
                return status;
            }
        }
        RGFLUX_OK
    }

    #[test]
    fn hyperplane_ti_accepts_another_minor_and_rejects_another_major() {
        let mut config = ti_config(100, 4);
        for minor in [RGFLUX_ABI_MINOR - 1, RGFLUX_ABI_MINOR + 40] {
            config.version.minor = minor;
            assert_eq!(integration_status(sample, &config), RGFLUX_OK);
        }
        config.version.minor = RGFLUX_ABI_MINOR;
        config.version.major = 0;
        assert_eq!(integration_status(sample, &config), RGFLUX_ABI_MISMATCH);
    }

    #[test]
    fn a_count_outside_its_range_is_an_invalid_parameter() {
        let refused: [fn(&mut RgfluxHyperplaneTiConfig); 6] = [
            |config| config.nodes = 0,
            |config| config.thermalize = -1,
            |config| config.stride = 0,
            |config| config.samples = 0,
            |config| config.blocks = 0,
            // One block has no standard error.
            |config| config.blocks = 1,
        ];
        for (index, change) in refused.into_iter().enumerate() {
            let mut config = ti_config(100, 4);
            change(&mut config);
            assert_eq!(
                integration_status(sample, &config),
                RGFLUX_INVALID_PARAMETER,
                "change {index}"
            );
        }
    }

    #[test]
    fn a_non_finite_derivative_is_not_an_invalid_parameter() {
        let config = ti_config(16, 4);
        assert_eq!(
            integration_status(sample_non_finite, &config),
            RGFLUX_NON_FINITE
        );
    }

    #[test]
    fn split_half_drift_reports_not_equilibrated() {
        let mut config = ti_config(64, 4);
        config.seed = 14;
        assert_eq!(
            integration_status(sample_series, &config),
            RGFLUX_NOT_EQUILIBRATED
        );
    }

    #[test]
    fn a_trend_reports_insufficient_effective_samples() {
        let mut config = ti_config(400, 8);
        config.seed = 15;
        assert_eq!(
            integration_status(sample_series, &config),
            RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES
        );
    }
}
