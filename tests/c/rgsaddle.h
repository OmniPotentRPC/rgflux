/* PAFI layout extract of rgsaddle.h@fa535a12 for sizeof tests only. */
#ifndef RGSADDLE_H
#define RGSADDLE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RGSADDLE_ABI_MAJOR 1u
#define RGSADDLE_ABI_MINOR 72u
typedef struct { uint32_t major; uint32_t minor; } rgsaddle_version_t;
typedef enum {
  RGSADDLE_OK=0,RGSADDLE_NULL_SESSION=-1,RGSADDLE_NULL_BAND=-2,RGSADDLE_NULL_SURFACE=-3,
  RGSADDLE_NULL_REPORT=-4,RGSADDLE_SHAPE=-5,RGSADDLE_SURFACE_FAILED=-6,RGSADDLE_NON_FINITE=-7,
  RGSADDLE_SOLVER=-8,RGSADDLE_ABI_MISMATCH=-9,RGSADDLE_ALLOC=-10,RGSADDLE_INVALID_PARAMETER=-11,
  RGSADDLE_NO_EVALUATION=-12,RGSADDLE_STALLED=-13,RGSADDLE_NOT_EQUILIBRATED=-14,
  RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES=-15,RGSADDLE_NOT_CONVERGED=-16,RGSADDLE_LANDSCAPE_BOUND=-17
} rgsaddle_status_t;
typedef rgsaddle_status_t (*rgsaddle_point_surface_fn)(void*,int64_t,const double*,double*,double*);
typedef struct {
  rgsaddle_version_t version; uint64_t flags; double thermal,mobility,time_step;
  int64_t thermalize,stride,samples,blocks; uint64_t seed; int32_t fix_com;
  int64_t retain; double target_error; int64_t max_rounds;
} rgsaddle_pafi_config_t;
typedef struct {
  rgsaddle_version_t version; uint64_t flags; double barrier,barrier_error;
  int64_t dividing,samples,evaluations;
} rgsaddle_pafi_result_t;
#ifdef __cplusplus
}
#endif
#endif
