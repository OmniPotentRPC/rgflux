/**
 * @file rgflux.h
 * @brief C ABI for rgflux Cartesian PAFI.
 */
#ifndef RGFLUX_H
#define RGFLUX_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RGFLUX_ABI_MAJOR 1u
#define RGFLUX_ABI_MINOR 0u
typedef struct { uint32_t major; uint32_t minor; } rgflux_version_t;
#define RGFLUX_VERSION_INIT { RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR }
typedef struct {
  uint32_t major; uint32_t minor;
  uint64_t sizeof_version, sizeof_pafi_config, sizeof_pafi_result;
} rgflux_abi_stamp_t;
typedef enum {
  RGFLUX_OK=0,RGFLUX_NULL_SESSION=-1,RGFLUX_NULL_BAND=-2,RGFLUX_NULL_SURFACE=-3,
  RGFLUX_NULL_REPORT=-4,RGFLUX_SHAPE=-5,RGFLUX_SURFACE_FAILED=-6,RGFLUX_NON_FINITE=-7,
  RGFLUX_SOLVER=-8,RGFLUX_ABI_MISMATCH=-9,RGFLUX_ALLOC=-10,RGFLUX_INVALID_PARAMETER=-11,
  RGFLUX_NO_EVALUATION=-12,RGFLUX_STALLED=-13,RGFLUX_NOT_EQUILIBRATED=-14,
  RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES=-15,RGFLUX_NOT_CONVERGED=-16,RGFLUX_LANDSCAPE_BOUND=-17
} rgflux_status_t;
typedef struct RgfluxPafi RgfluxPafi;
typedef rgflux_status_t (*rgflux_point_surface_fn)(void*,int64_t,const double*,double*,double*);
typedef struct {
  rgflux_version_t version; uint64_t flags; double thermal,mobility,time_step;
  int64_t thermalize,stride,samples,blocks; uint64_t seed; int32_t fix_com;
  int64_t retain; double target_error; int64_t max_rounds;
} rgflux_pafi_config_t;
typedef struct {
  rgflux_version_t version; uint64_t flags; double barrier,barrier_error;
  int64_t dividing,samples,evaluations;
} rgflux_pafi_result_t;
rgflux_status_t rgflux_abi_stamp(rgflux_abi_stamp_t *out);
RgfluxPafi *rgflux_pafi_create(const rgflux_pafi_config_t *config,int64_t n_frames,int64_t n_dof,
  const double *frames,const double *arcs,int64_t n_arcs);
rgflux_status_t rgflux_pafi_set_config(RgfluxPafi *session,const rgflux_pafi_config_t *config);
rgflux_status_t rgflux_pafi_run(RgfluxPafi *session,rgflux_point_surface_fn surface,void *user);
rgflux_status_t rgflux_pafi_result(const RgfluxPafi *session,rgflux_pafi_result_t *out);
rgflux_status_t rgflux_pafi_profile(const RgfluxPafi *session,double *arcs,double *gradients,
  double *gradient_errors,double *free_energy,double *free_energy_errors,int64_t capacity,int64_t *written);
void rgflux_pafi_free(RgfluxPafi *session);
#ifdef __cplusplus
}
#endif
#endif
