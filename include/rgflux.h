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
#define RGFLUX_ABI_MINOR 1u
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

/*
 * OH-TST transmission (ABI minor 1).
 *
 * A session holds a hyperplane through `point` with `normal`, both of
 * `n_dof` doubles in mass-weighted coordinates, and its configuration.
 * rgflux_ohtst_run samples the plane with a projected Langevin integrator,
 * shoots a forward and a backward half from the retained points, and stores
 * the Bennett-Chandler transmission coefficient kappa. The surface callback
 * may be entered from more than one thread and must be thread safe. The
 * layouts are those the OH-TST types had in rgsaddle.h at its ABI minor 72.
 */
#define RGFLUX_OHTST_INTEGRATOR_BAOAB 0
#define RGFLUX_OHTST_INTEGRATOR_GHMC 1
#define RGFLUX_OHTST_COUNT_FINAL 0
#define RGFLUX_OHTST_COUNT_FIRST_CROSSING 1

typedef struct RgfluxOhtst RgfluxOhtst;

typedef struct {
  rgflux_version_t version;
  uint64_t flags;               /* reserved, write zero */
  double thermal;               /* kT in the energy unit of the surface */
  double sample_time_step;      /* plane sampler time step */
  double sample_friction;       /* plane sampler Langevin friction */
  int64_t sample_burn_in;       /* steps discarded before records */
  int64_t sample_stride;        /* steps between records */
  int64_t sample_records;       /* records on the plane */
  int64_t sample_blocks;        /* blocks for the sampler error */
  uint64_t sample_seed;
  int64_t sample_retain;        /* configurations kept as shooting starts, >= 1 */
  int32_t sample_integrator;    /* RGFLUX_OHTST_INTEGRATOR_* */
  double shooting_friction;     /* Langevin friction of the shots, >= 0 */
  double shooting_time_step;
  int64_t shooting_steps;       /* steps of each half */
  int64_t shooting_check_every; /* steps between checkpoints */
  int64_t shooting_commit;      /* consecutive checkpoints to commit, 0 runs to the end */
  int64_t shooting_shots;
  int64_t shooting_blocks;      /* blocks for the error of kappa */
  uint64_t shooting_seed;
  int32_t counting;             /* RGFLUX_OHTST_COUNT_* */
} rgflux_ohtst_config_t;

typedef struct {
  rgflux_version_t version;     /* stamped by the library */
  uint64_t flags;               /* zeroed by the library */
  double kappa;                 /* transmission coefficient at the end of the halves */
  double error;                 /* block standard error of kappa */
  int64_t shots;                /* shots whose halves both reached a state */
  int64_t unassigned;           /* shots that ended in neither state */
  int64_t reactive;             /* shots counted as reactive */
  int64_t recrossed;            /* backward halves that recrossed the plane */
  int64_t evaluations;          /* surface evaluations of the shooting */
} rgflux_ohtst_result_t;

typedef struct {
  uint32_t major; uint32_t minor;
  uint64_t sizeof_ohtst_config, sizeof_ohtst_result;
} rgflux_ohtst_abi_stamp_t;

/* ABI version and OH-TST struct sizes of the linked library. */
rgflux_status_t rgflux_ohtst_abi_stamp(rgflux_ohtst_abi_stamp_t *out);
/* NULL on a NULL argument, n_dof < 1, a rejected config, or a normal of no length. */
RgfluxOhtst *rgflux_ohtst_create(const rgflux_ohtst_config_t *config, int64_t n_dof,
                                 const double *point, const double *normal);
/* Replace the configuration and drop the stored result. */
rgflux_status_t rgflux_ohtst_set_config(RgfluxOhtst *session, const rgflux_ohtst_config_t *config);
/* Sample the plane and shoot. A failed run drops the previous result. */
rgflux_status_t rgflux_ohtst_run(RgfluxOhtst *session, rgflux_point_surface_fn surface, void *user);
/* RGFLUX_NO_EVALUATION before the first successful run. */
rgflux_status_t rgflux_ohtst_result(const RgfluxOhtst *session, rgflux_ohtst_result_t *out);
/* kappa(t) at the checkpoints. `written` receives the length; a capacity below
 * it returns RGFLUX_INVALID_PARAMETER and writes no array. */
rgflux_status_t rgflux_ohtst_curve(const RgfluxOhtst *session, double *times, double *kappa_of_t,
                                   int64_t capacity, int64_t *written);
void rgflux_ohtst_free(RgfluxOhtst *session);
#ifdef __cplusplus
}
#endif
#endif
