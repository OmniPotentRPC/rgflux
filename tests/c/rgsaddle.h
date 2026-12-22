/* The PAFI, OH-TST, and hyperplane wire types of rgsaddle.h at ABI 2.77, for
 * layout checks only. */
#ifndef RGSADDLE_H
#define RGSADDLE_H
#include <stddef.h>
#include <stdint.h>
#define RGSADDLE_ABI_MAJOR 2u
#define RGSADDLE_ABI_MINOR 77u
typedef struct {
  uint32_t major;
  uint32_t minor;
} rgsaddle_version_t;
typedef enum {
  RGSADDLE_OK = 0,
  RGSADDLE_NULL_SESSION = -1,
  RGSADDLE_NULL_BAND = -2,
  RGSADDLE_NULL_SURFACE = -3,
  RGSADDLE_NULL_REPORT = -4,
  RGSADDLE_SHAPE = -5,
  RGSADDLE_SURFACE_FAILED = -6,
  RGSADDLE_NON_FINITE = -7,
  RGSADDLE_SOLVER = -8,
  RGSADDLE_ABI_MISMATCH = -9,
  RGSADDLE_ALLOC = -10,
  RGSADDLE_INVALID_PARAMETER = -11,
  RGSADDLE_NO_EVALUATION = -12,
  RGSADDLE_STALLED = -13,
  RGSADDLE_NOT_EQUILIBRATED = -14,
  RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES = -15,
  RGSADDLE_NOT_CONVERGED = -16,
  RGSADDLE_LANDSCAPE_BOUND = -17
} rgsaddle_status_t;
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  uint64_t seed;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  double lambda;
  int32_t positions;
} rgsaddle_hyperplane_budget_t;
typedef struct {
  double constraint_force;
  const double *position;
  const double *projected_force;
  double thermodynamic_derivative;
} rgsaddle_hyperplane_observation_t;
typedef int32_t (*rgsaddle_hyperplane_emit_fn)(
    void *, const rgsaddle_hyperplane_observation_t *);
typedef int32_t (*rgsaddle_sample_hyperplane_fn)(
    void *, const double *, const double *, size_t,
    const rgsaddle_hyperplane_budget_t *, rgsaddle_hyperplane_emit_fn, void *);
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  int64_t nodes;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  int64_t blocks;
  uint64_t seed;
} rgsaddle_hyperplane_ti_config_t;
typedef struct {
  double free_energy;
  double error;
  int64_t evaluations;
} rgsaddle_hyperplane_ti_result_t;
typedef rgsaddle_status_t (*rgsaddle_point_surface_fn)(
    void *user, int64_t n_dof, const double *position, double *energy,
    double *gradient);
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  double mobility;
  double time_step;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  int64_t blocks;
  uint64_t seed;
  int32_t fix_com;
  int64_t retain;
  double target_error;
  int64_t max_rounds;
} rgsaddle_pafi_config_t;
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double barrier;
  double barrier_error;
  int64_t dividing;
  int64_t samples;
  int64_t evaluations;
} rgsaddle_pafi_result_t;
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  double sample_time_step;
  double sample_friction;
  int64_t sample_burn_in;
  int64_t sample_stride;
  int64_t sample_records;
  int64_t sample_blocks;
  uint64_t sample_seed;
  int64_t sample_retain;
  int32_t sample_integrator;
  double shooting_friction;
  double shooting_time_step;
  int64_t shooting_steps;
  int64_t shooting_check_every;
  int64_t shooting_commit;
  int64_t shooting_shots;
  int64_t shooting_blocks;
  uint64_t shooting_seed;
  int32_t counting;
} rgsaddle_ohtst_config_t;
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double kappa;
  double error;
  int64_t shots;
  int64_t unassigned;
  int64_t reactive;
  int64_t recrossed;
  int64_t evaluations;
} rgsaddle_ohtst_result_t;
#endif
