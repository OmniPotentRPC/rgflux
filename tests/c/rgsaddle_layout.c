/* The wire types and status codes of rgflux.h against those of rgsaddle.h. A
 * host of one library hands its configs, results, and callbacks to the other
 * unchanged, apart from the version it stamps. */
#include <stddef.h>
#include <stdio.h>

#include "rgflux.h"
#include "rgsaddle.h"

#define SAME_SIZE(name) _Static_assert(sizeof(rgflux_##name) == sizeof(rgsaddle_##name), #name)
#define SAME_MEMBER(name, member)                                                              \
  _Static_assert(offsetof(rgflux_##name, member) == offsetof(rgsaddle_##name, member) &&       \
                     sizeof(((rgflux_##name *)0)->member) ==                                   \
                         sizeof(((rgsaddle_##name *)0)->member),                               \
                 #name "." #member)
#define SAME_STATUS(name) _Static_assert((int)RGFLUX_##name == (int)RGSADDLE_##name, #name)

SAME_SIZE(status_t);
SAME_SIZE(point_surface_fn);
SAME_SIZE(hyperplane_emit_fn);
SAME_SIZE(sample_hyperplane_fn);
SAME_SIZE(version_t);
SAME_MEMBER(version_t, major);
SAME_MEMBER(version_t, minor);
SAME_SIZE(hyperplane_budget_t);
SAME_MEMBER(hyperplane_budget_t, version);
SAME_MEMBER(hyperplane_budget_t, flags);
SAME_MEMBER(hyperplane_budget_t, thermal);
SAME_MEMBER(hyperplane_budget_t, seed);
SAME_MEMBER(hyperplane_budget_t, thermalize);
SAME_MEMBER(hyperplane_budget_t, stride);
SAME_MEMBER(hyperplane_budget_t, samples);
SAME_MEMBER(hyperplane_budget_t, lambda);
SAME_MEMBER(hyperplane_budget_t, positions);
SAME_SIZE(hyperplane_observation_t);
SAME_MEMBER(hyperplane_observation_t, constraint_force);
SAME_MEMBER(hyperplane_observation_t, position);
SAME_MEMBER(hyperplane_observation_t, projected_force);
SAME_MEMBER(hyperplane_observation_t, thermodynamic_derivative);
SAME_SIZE(hyperplane_ti_config_t);
SAME_MEMBER(hyperplane_ti_config_t, version);
SAME_MEMBER(hyperplane_ti_config_t, flags);
SAME_MEMBER(hyperplane_ti_config_t, thermal);
SAME_MEMBER(hyperplane_ti_config_t, nodes);
SAME_MEMBER(hyperplane_ti_config_t, thermalize);
SAME_MEMBER(hyperplane_ti_config_t, stride);
SAME_MEMBER(hyperplane_ti_config_t, samples);
SAME_MEMBER(hyperplane_ti_config_t, blocks);
SAME_MEMBER(hyperplane_ti_config_t, seed);
SAME_SIZE(hyperplane_ti_result_t);
SAME_MEMBER(hyperplane_ti_result_t, free_energy);
SAME_MEMBER(hyperplane_ti_result_t, error);
SAME_MEMBER(hyperplane_ti_result_t, evaluations);
SAME_SIZE(pafi_config_t);
SAME_MEMBER(pafi_config_t, version);
SAME_MEMBER(pafi_config_t, flags);
SAME_MEMBER(pafi_config_t, thermal);
SAME_MEMBER(pafi_config_t, mobility);
SAME_MEMBER(pafi_config_t, time_step);
SAME_MEMBER(pafi_config_t, thermalize);
SAME_MEMBER(pafi_config_t, stride);
SAME_MEMBER(pafi_config_t, samples);
SAME_MEMBER(pafi_config_t, blocks);
SAME_MEMBER(pafi_config_t, seed);
SAME_MEMBER(pafi_config_t, fix_com);
SAME_MEMBER(pafi_config_t, retain);
SAME_MEMBER(pafi_config_t, target_error);
SAME_MEMBER(pafi_config_t, max_rounds);
SAME_SIZE(pafi_result_t);
SAME_MEMBER(pafi_result_t, version);
SAME_MEMBER(pafi_result_t, flags);
SAME_MEMBER(pafi_result_t, barrier);
SAME_MEMBER(pafi_result_t, barrier_error);
SAME_MEMBER(pafi_result_t, dividing);
SAME_MEMBER(pafi_result_t, samples);
SAME_MEMBER(pafi_result_t, evaluations);
SAME_SIZE(ohtst_config_t);
SAME_MEMBER(ohtst_config_t, version);
SAME_MEMBER(ohtst_config_t, flags);
SAME_MEMBER(ohtst_config_t, thermal);
SAME_MEMBER(ohtst_config_t, sample_time_step);
SAME_MEMBER(ohtst_config_t, sample_friction);
SAME_MEMBER(ohtst_config_t, sample_burn_in);
SAME_MEMBER(ohtst_config_t, sample_stride);
SAME_MEMBER(ohtst_config_t, sample_records);
SAME_MEMBER(ohtst_config_t, sample_blocks);
SAME_MEMBER(ohtst_config_t, sample_seed);
SAME_MEMBER(ohtst_config_t, sample_retain);
SAME_MEMBER(ohtst_config_t, sample_integrator);
SAME_MEMBER(ohtst_config_t, shooting_friction);
SAME_MEMBER(ohtst_config_t, shooting_time_step);
SAME_MEMBER(ohtst_config_t, shooting_steps);
SAME_MEMBER(ohtst_config_t, shooting_check_every);
SAME_MEMBER(ohtst_config_t, shooting_commit);
SAME_MEMBER(ohtst_config_t, shooting_shots);
SAME_MEMBER(ohtst_config_t, shooting_blocks);
SAME_MEMBER(ohtst_config_t, shooting_seed);
SAME_MEMBER(ohtst_config_t, counting);
SAME_SIZE(ohtst_result_t);
SAME_MEMBER(ohtst_result_t, version);
SAME_MEMBER(ohtst_result_t, flags);
SAME_MEMBER(ohtst_result_t, kappa);
SAME_MEMBER(ohtst_result_t, error);
SAME_MEMBER(ohtst_result_t, shots);
SAME_MEMBER(ohtst_result_t, unassigned);
SAME_MEMBER(ohtst_result_t, reactive);
SAME_MEMBER(ohtst_result_t, recrossed);
SAME_MEMBER(ohtst_result_t, evaluations);
SAME_STATUS(OK);
SAME_STATUS(NULL_SESSION);
SAME_STATUS(NULL_BAND);
SAME_STATUS(NULL_SURFACE);
SAME_STATUS(NULL_REPORT);
SAME_STATUS(SHAPE);
SAME_STATUS(SURFACE_FAILED);
SAME_STATUS(NON_FINITE);
SAME_STATUS(SOLVER);
SAME_STATUS(ABI_MISMATCH);
SAME_STATUS(ALLOC);
SAME_STATUS(INVALID_PARAMETER);
SAME_STATUS(NO_EVALUATION);
SAME_STATUS(STALLED);
SAME_STATUS(NOT_EQUILIBRATED);
SAME_STATUS(INSUFFICIENT_EFFECTIVE_SAMPLES);
SAME_STATUS(NOT_CONVERGED);
SAME_STATUS(LANDSCAPE_BOUND);

int main(void) {
  puts("RGFLUX_RGSADDLE_LAYOUT_OK");
  return 0;
}
