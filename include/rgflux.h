/**
 * @file rgflux.h
 * @brief C ABI of the rgflux rate and free-energy methods.
 *
 * The PAFI free-energy profile, the OH-TST transmission coefficient,
 * fixed-plane lambda integration over a sampler of the host, and
 * Bennett-Chandler shooting from given configurations.
 *
 * Loading at run time
 *   - A host that links the library calls every function by name.
 *   - A host that loads the library by path resolves rgflux_abi_stamp,
 *     rgflux_abi_compatible, and rgflux_ops_get by name, checks the ABI,
 *     and takes every other entry from the rgflux_ops_t table. A null
 *     member of the table is an operation this library lacks.
 *   - Keep the library loaded once it has been called: its worker threads
 *     outlive the call.
 *   - The stamps, the configs, the results, and the callback types keep
 *     their layout within one RGFLUX_ABI_MAJOR. rgflux_caps_t and
 *     rgflux_ops_t start with a uint32_t size that the host sets before
 *     the call, and grow only at their end. The minor is informational.
 *
 * Errors
 *   - Every function that returns a status returns RGFLUX_OK on success.
 *     Branch on the code, never on the error text.
 *   - Every create function returns NULL when it refuses its arguments.
 *   - rgflux_last_error has the reason of the last call that failed on
 *     the calling thread.
 *   - A fault inside the library is caught at this boundary and returns
 *     RGFLUX_SOLVER.
 *
 * Threads
 *   - Distinct sessions may run concurrently. One session must not be
 *     used by two threads at once.
 *   - A rgflux_point_surface_fn may be entered from more than one thread
 *     at once and must be thread safe. A rgflux_sample_hyperplane_fn is
 *     entered only from the thread that started the integration.
 */
#ifndef RGFLUX_H
#define RGFLUX_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RGFLUX_ABI_MAJOR 1u
#define RGFLUX_ABI_MINOR 3u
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
/* ABI version and PAFI struct sizes of the library. */
rgflux_status_t rgflux_abi_stamp(rgflux_abi_stamp_t *out);
/* RGFLUX_OK when this library serves a host compiled against *host: the
 * same major and the same three struct sizes. RGFLUX_ABI_MISMATCH when it
 * does not, RGFLUX_INVALID_PARAMETER on NULL. ABI minor 2. */
rgflux_status_t rgflux_abi_compatible(const rgflux_abi_stamp_t *host);
/* Message of the last rgflux_* call on this thread that failed, or NULL when
 * the last call succeeded. Do not free. Valid until the next rgflux_* call on
 * the same thread. The free functions, rgflux_version, and
 * rgflux_thermodynamic_derivative_observable leave it alone. ABI minor 2. */
const char *rgflux_last_error(void);
/* Library version, process-static. Do not free. ABI minor 2. */
const char *rgflux_version(void);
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
 * the Bennett-Chandler transmission coefficient kappa. The layouts are those
 * of the OH-TST types in rgsaddle.h.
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

/*
 * Fixed-plane lambda integration (ABI minor 2).
 *
 * The free energy of V_full relative to V_harmonic on one hyperplane, from
 * the mean of V_full - V_harmonic at Gauss-Legendre values of lambda. The
 * host owns the sampler: for each lambda the library asks its callback for
 * one ensemble of V_harmonic + lambda (V_full - V_harmonic) on the plane.
 * The layouts are those of the hyperplane types in rgsaddle.h.
 */
typedef struct RgfluxHyperplaneSampler RgfluxHyperplaneSampler;

/* One request to the callback. The library stamps version and flags. */
typedef struct {
  rgflux_version_t version;
  uint64_t flags;
  double thermal;               /* kT in the energy unit of the host */
  uint64_t seed;                /* seed of this ensemble */
  int64_t thermalize;           /* fewest warm-up steps */
  int64_t stride;               /* steps between records */
  int64_t samples;              /* records to emit */
  double lambda;                /* coupling in [0, 1] */
  int32_t positions;            /* 1 when the records should carry positions */
} rgflux_hyperplane_budget_t;

/* One record. The arrays hold the dimension of the plane and need only live
 * through the emit call. */
typedef struct {
  double constraint_force;      /* force along the positive unit normal */
  const double *position;       /* or NULL */
  const double *projected_force; /* or NULL */
  double thermodynamic_derivative; /* V_full - V_harmonic */
} rgflux_hyperplane_observation_t;

/* Hand one record to the library: the emit context of the callback, then the
 * record. A status other than RGFLUX_OK ends the callback, which returns it. */
typedef int32_t (*rgflux_hyperplane_emit_fn)(
    void *, const rgflux_hyperplane_observation_t *);

/* Sample one ensemble: context, point, unit normal, dimension, request, emit
 * function, emit context. Return RGFLUX_OK, or any other value for a failure. */
typedef int32_t (*rgflux_sample_hyperplane_fn)(
    void *, const double *, const double *, size_t,
    const rgflux_hyperplane_budget_t *, rgflux_hyperplane_emit_fn, void *);

typedef struct {
  rgflux_version_t version;
  uint64_t flags;               /* reserved, write zero */
  double thermal;               /* kT in the energy unit of the host */
  int64_t nodes;                /* Gauss-Legendre values of lambda, >= 1 */
  int64_t thermalize;           /* fewest warm-up steps at every node */
  int64_t stride;               /* steps between records, >= 1 */
  int64_t samples;              /* records at every node, >= 1 */
  int64_t blocks;               /* blocks for the error at every node, >= 2 */
  uint64_t seed;                /* seed of the first node, one more at each later one */
} rgflux_hyperplane_ti_config_t;

typedef struct {
  double free_energy;           /* F_full - F_harmonic */
  double error;                 /* propagated block standard error */
  int64_t evaluations;          /* records summed over the nodes */
} rgflux_hyperplane_ti_result_t;

typedef struct {
  uint32_t major; uint32_t minor;
  uint64_t sizeof_hyperplane_budget, sizeof_hyperplane_observation;
  uint64_t sizeof_hyperplane_ti_config, sizeof_hyperplane_ti_result;
} rgflux_hyperplane_abi_stamp_t;

/* ABI version and hyperplane struct sizes of the library. */
rgflux_status_t rgflux_hyperplane_abi_stamp(rgflux_hyperplane_abi_stamp_t *out);
/* A sampler over a host callback. context is passed through and may be NULL.
 * NULL for a NULL callback. */
RgfluxHyperplaneSampler *rgflux_hyperplane_sampler_create(void *context,
                                                          rgflux_sample_hyperplane_fn sample);
void rgflux_hyperplane_sampler_free(RgfluxHyperplaneSampler *sampler);
/* Integrate over lambda on the plane through `point` with `normal`, both of
 * `dimension` doubles. The error covers the sampling and not the quadrature.
 * A mean that drifts over the records returns RGFLUX_NOT_EQUILIBRATED, and
 * records that are too correlated for the blocks return
 * RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES. */
rgflux_status_t rgflux_hyperplane_thermodynamic_integration(
    RgfluxHyperplaneSampler *sampler, const double *point, const double *normal,
    size_t dimension, const rgflux_hyperplane_ti_config_t *config,
    rgflux_hyperplane_ti_result_t *result);
/* Name of the observable V_full - V_harmonic, process-static. Do not free. */
const char *rgflux_thermodynamic_derivative_observable(void);

/*
 * Bennett-Chandler shooting (ABI minor 2).
 *
 * A session holds `n_starts` configurations of `n_dof` coordinates on the
 * dividing surface, sampled by the host, a point `reference` on that surface,
 * and the direction `tangent` of the product. rgflux_bennett_chandler_run
 * draws thermal velocities, integrates every shot, and stores the
 * transmission coefficient kappa(t) of the plane through `reference` normal
 * to `tangent`. All coordinates have one mass.
 */
typedef struct RgfluxBennettChandler RgfluxBennettChandler;

typedef struct {
  rgflux_version_t version;
  uint64_t flags;               /* reserved, write zero */
  double thermal;               /* kT in the energy unit of the surface */
  double mass;                  /* mass of every coordinate */
  double friction;              /* Langevin friction, zero is Newtonian */
  double time_step;
  int64_t steps;                /* steps of every shot */
  int64_t record_every;         /* steps between stored values of kappa(t) */
  int64_t shots;                /* the starts are cycled when there are fewer */
  int64_t blocks;               /* blocks of shots for the error, >= 2 */
  uint64_t seed;
  int64_t plateau_record;       /* index of the stored value that is the plateau */
} rgflux_bennett_chandler_config_t;

typedef struct {
  rgflux_version_t version;     /* stamped by the library */
  uint64_t flags;               /* zeroed by the library */
  double kappa;                 /* transmission coefficient at the plateau record */
  double error;                 /* block standard error of kappa */
  int64_t forward;              /* shots whose first velocity pointed to the product */
  int64_t records;              /* entries of the kappa(t) curve */
} rgflux_bennett_chandler_result_t;

typedef struct {
  uint32_t major; uint32_t minor;
  uint64_t sizeof_bennett_chandler_config, sizeof_bennett_chandler_result;
} rgflux_bennett_chandler_abi_stamp_t;

/* ABI version and Bennett-Chandler struct sizes of the library. */
rgflux_status_t rgflux_bennett_chandler_abi_stamp(rgflux_bennett_chandler_abi_stamp_t *out);
/* `starts` holds one configuration after another. NULL on a NULL argument, a
 * count below 1, or a config of another major or with a negative count. The
 * run reports a value the method refuses. */
RgfluxBennettChandler *rgflux_bennett_chandler_create(
    const rgflux_bennett_chandler_config_t *config, int64_t n_starts, int64_t n_dof,
    const double *starts, const double *reference, const double *tangent);
/* Replace the configuration and drop the stored result. */
rgflux_status_t rgflux_bennett_chandler_set_config(
    RgfluxBennettChandler *session, const rgflux_bennett_chandler_config_t *config);
/* Shoot. A failed run drops the previous result. */
rgflux_status_t rgflux_bennett_chandler_run(RgfluxBennettChandler *session,
                                            rgflux_point_surface_fn surface, void *user);
/* RGFLUX_NO_EVALUATION before the first successful run. */
rgflux_status_t rgflux_bennett_chandler_result(const RgfluxBennettChandler *session,
                                               rgflux_bennett_chandler_result_t *out);
/* kappa(t) at the stored values. `written` receives the length; a capacity
 * below it returns RGFLUX_INVALID_PARAMETER and writes no array. */
rgflux_status_t rgflux_bennett_chandler_curve(const RgfluxBennettChandler *session,
                                              double *times, double *kappa_of_t,
                                              int64_t capacity, int64_t *written);
void rgflux_bennett_chandler_free(RgfluxBennettChandler *session);

/*
 * PAFI transmission shooting (ABI minor 3).
 *
 * The plane with the largest free energy of a sampled PAFI band is shot
 * forward and backward from the constrained samples kept on it.
 */
typedef struct {
  rgflux_version_t version;
  double thermal;
  double friction;
  double time_step;
  int64_t steps;
  int64_t check_every;
  int64_t commit;
  int64_t shots;
  int64_t blocks;
  uint64_t seed;
  int32_t counting;       /* 0 Bennett-Chandler final, 1 first crossing */
  int32_t hold_excluded;  /* C point callbacks expose no excluded modes */
} rgflux_pafi_transmission_config_t;

typedef struct {
  rgflux_version_t version;
  double kappa;
  double error;
  int64_t dividing;
  int64_t shots;
  int64_t unassigned;
  int64_t reactive;
  int64_t recrossed;
  int64_t evaluations;
} rgflux_pafi_transmission_report_t;

/* Fill Bennett-Chandler defaults for PAFI transmission shooting. */
rgflux_status_t rgflux_pafi_transmission_config_default(
    rgflux_pafi_transmission_config_t *config);

/*
 * Select the maximum of free_energy and shoot the retained samples of that
 * plane. start_offsets has n_planes + 1 entries; masses may be NULL. The
 * config version must have this major and a minor from 3 up to the
 * library's, otherwise the call returns RGFLUX_ABI_MISMATCH. A maximum at
 * the first or last plane returns RGFLUX_INVALID_PARAMETER, since shots
 * there have no state to end in on one side.
 */
rgflux_status_t rgflux_pafi_transmission(
    const rgflux_pafi_transmission_config_t *config,
    int64_t n_dof, int64_t n_planes, const double *free_energy,
    const double *points, const double *normals, const int64_t *start_offsets,
    const double *starts, const double *masses,
    rgflux_point_surface_fn surface, void *user,
    rgflux_pafi_transmission_report_t *report);

/*
 * Capabilities and operations (ABI minor 2).
 *
 * The host sets `size` to the size of the struct as it compiled it. The
 * library zeroes that many bytes, writes the members that fit, and sets
 * `size` to the bytes it wrote: what the host knows and an older library
 * lacks reads as zero. Both calls return RGFLUX_INVALID_PARAMETER on NULL and
 * RGFLUX_SHAPE when `size` is below 4.
 */
typedef struct {
  uint32_t size;
  uint32_t pafi;                /* 1 when rgflux_pafi_* are supported */
  uint32_t ohtst;               /* 1 when rgflux_ohtst_* are supported */
  uint32_t hyperplane_ti;       /* 1 when rgflux_hyperplane_* are supported */
  uint32_t bennett_chandler;    /* 1 when rgflux_bennett_chandler_* are supported */
  uint32_t pafi_transmission;   /* 1 when rgflux_pafi_transmission* are supported (ABI minor 3) */
} rgflux_caps_t;

/* Each member is the entry point of the same name with the rgflux_ prefix. */
typedef struct {
  uint32_t size;
  uint32_t reserved;            /* zero */
  const char *(*last_error)(void);
  const char *(*version)(void);
  rgflux_status_t (*capabilities)(rgflux_caps_t *);
  rgflux_status_t (*ohtst_abi_stamp)(rgflux_ohtst_abi_stamp_t *);
  rgflux_status_t (*hyperplane_abi_stamp)(rgflux_hyperplane_abi_stamp_t *);
  rgflux_status_t (*bennett_chandler_abi_stamp)(rgflux_bennett_chandler_abi_stamp_t *);
  RgfluxPafi *(*pafi_create)(const rgflux_pafi_config_t *, int64_t, int64_t,
                             const double *, const double *, int64_t);
  rgflux_status_t (*pafi_set_config)(RgfluxPafi *, const rgflux_pafi_config_t *);
  rgflux_status_t (*pafi_run)(RgfluxPafi *, rgflux_point_surface_fn, void *);
  rgflux_status_t (*pafi_result)(const RgfluxPafi *, rgflux_pafi_result_t *);
  rgflux_status_t (*pafi_profile)(const RgfluxPafi *, double *, double *, double *,
                                  double *, double *, int64_t, int64_t *);
  void (*pafi_free)(RgfluxPafi *);
  RgfluxOhtst *(*ohtst_create)(const rgflux_ohtst_config_t *, int64_t,
                               const double *, const double *);
  rgflux_status_t (*ohtst_set_config)(RgfluxOhtst *, const rgflux_ohtst_config_t *);
  rgflux_status_t (*ohtst_run)(RgfluxOhtst *, rgflux_point_surface_fn, void *);
  rgflux_status_t (*ohtst_result)(const RgfluxOhtst *, rgflux_ohtst_result_t *);
  rgflux_status_t (*ohtst_curve)(const RgfluxOhtst *, double *, double *, int64_t, int64_t *);
  void (*ohtst_free)(RgfluxOhtst *);
  RgfluxHyperplaneSampler *(*hyperplane_sampler_create)(void *, rgflux_sample_hyperplane_fn);
  void (*hyperplane_sampler_free)(RgfluxHyperplaneSampler *);
  rgflux_status_t (*hyperplane_thermodynamic_integration)(
      RgfluxHyperplaneSampler *, const double *, const double *, size_t,
      const rgflux_hyperplane_ti_config_t *, rgflux_hyperplane_ti_result_t *);
  const char *(*thermodynamic_derivative_observable)(void);
  RgfluxBennettChandler *(*bennett_chandler_create)(
      const rgflux_bennett_chandler_config_t *, int64_t, int64_t,
      const double *, const double *, const double *);
  rgflux_status_t (*bennett_chandler_set_config)(RgfluxBennettChandler *,
                                                 const rgflux_bennett_chandler_config_t *);
  rgflux_status_t (*bennett_chandler_run)(RgfluxBennettChandler *,
                                          rgflux_point_surface_fn, void *);
  rgflux_status_t (*bennett_chandler_result)(const RgfluxBennettChandler *,
                                             rgflux_bennett_chandler_result_t *);
  rgflux_status_t (*bennett_chandler_curve)(const RgfluxBennettChandler *, double *, double *,
                                            int64_t, int64_t *);
  void (*bennett_chandler_free)(RgfluxBennettChandler *);
  /* ABI minor 3. */
  rgflux_status_t (*pafi_transmission_config_default)(rgflux_pafi_transmission_config_t *);
  rgflux_status_t (*pafi_transmission)(
      const rgflux_pafi_transmission_config_t *, int64_t, int64_t, const double *,
      const double *, const double *, const int64_t *, const double *, const double *,
      rgflux_point_surface_fn, void *, rgflux_pafi_transmission_report_t *);
} rgflux_ops_t;

rgflux_status_t rgflux_capabilities(rgflux_caps_t *out);
rgflux_status_t rgflux_ops_get(rgflux_ops_t *out);
#ifdef __cplusplus
}
#endif
#endif
