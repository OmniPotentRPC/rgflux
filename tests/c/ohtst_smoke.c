#include "../../include/rgflux.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *message) {
  fprintf(stderr, "fail: %s\n", message);
  return 1;
}

/* V = (-x^2 + 4 y^2) / 2: a saddle at the origin with unit barrier frequency. */
static rgflux_status_t quadratic_saddle(void *user, int64_t n_dof, const double *x, double *energy,
                                        double *gradient) {
  (void)user;
  if (n_dof != 2 || !x || !energy || !gradient) {
    return RGFLUX_INVALID_PARAMETER;
  }
  *energy = 0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]);
  gradient[0] = -x[0];
  gradient[1] = 4.0 * x[1];
  return RGFLUX_OK;
}

int main(void) {
  if (sizeof(rgflux_ohtst_config_t) != 168 || offsetof(rgflux_ohtst_config_t, counting) != 160 ||
      offsetof(rgflux_ohtst_config_t, shooting_friction) != 96 ||
      sizeof(rgflux_ohtst_result_t) != 72 || offsetof(rgflux_ohtst_result_t, evaluations) != 64) {
    return fail("layout");
  }
  rgflux_ohtst_abi_stamp_t stamp;
  memset(&stamp, 0, sizeof stamp);
  if (rgflux_ohtst_abi_stamp(NULL) != RGFLUX_INVALID_PARAMETER) {
    return fail("stamp null");
  }
  if (rgflux_ohtst_abi_stamp(&stamp) != RGFLUX_OK || stamp.major != RGFLUX_ABI_MAJOR ||
      stamp.minor != RGFLUX_ABI_MINOR || stamp.sizeof_ohtst_config != sizeof(rgflux_ohtst_config_t) ||
      stamp.sizeof_ohtst_result != sizeof(rgflux_ohtst_result_t)) {
    return fail("stamp");
  }
  puts("RGFLUX_OHTST_LAYOUT_OK");

  rgflux_ohtst_config_t ocfg;
  memset(&ocfg, 0, sizeof ocfg);
  ocfg.version.major = RGFLUX_ABI_MAJOR;
  ocfg.version.minor = RGFLUX_ABI_MINOR;
  ocfg.thermal = 0.5;
  ocfg.sample_time_step = 0.1;
  ocfg.sample_friction = 1.0;
  ocfg.sample_burn_in = 300;
  ocfg.sample_stride = 5;
  ocfg.sample_records = 1000;
  ocfg.sample_blocks = 16;
  ocfg.sample_seed = 9;
  ocfg.sample_retain = 512;
  ocfg.sample_integrator = RGFLUX_OHTST_INTEGRATOR_BAOAB;
  ocfg.shooting_friction = 1.5;
  ocfg.shooting_time_step = 0.05;
  ocfg.shooting_steps = 400;
  ocfg.shooting_check_every = 40;
  ocfg.shooting_commit = 0;
  ocfg.shooting_shots = 4096;
  ocfg.shooting_blocks = 32;
  ocfg.shooting_seed = 17;
  ocfg.counting = RGFLUX_OHTST_COUNT_FINAL;

  const double point[2] = {0.0, 0.0};
  const double normal[2] = {1.0, 0.0};
  const double zero_normal[2] = {0.0, 0.0};
  if (rgflux_ohtst_create(NULL, 2, point, normal) != NULL ||
      rgflux_ohtst_create(&ocfg, 2, point, zero_normal) != NULL) {
    return fail("ohtst create bad args");
  }
  rgflux_ohtst_config_t bad_ocfg = ocfg;
  bad_ocfg.sample_retain = 0;
  if (rgflux_ohtst_create(&bad_ocfg, 2, point, normal) != NULL) {
    return fail("ohtst create zero retain");
  }
  RgfluxOhtst *ohtst = rgflux_ohtst_create(&ocfg, 2, point, normal);
  if (!ohtst) {
    return fail("ohtst create");
  }
  rgflux_ohtst_result_t ores;
  memset(&ores, 0, sizeof ores);
  if (rgflux_ohtst_result(NULL, &ores) != RGFLUX_NULL_SESSION ||
      rgflux_ohtst_result(ohtst, NULL) != RGFLUX_NULL_REPORT ||
      rgflux_ohtst_result(ohtst, &ores) != RGFLUX_NO_EVALUATION ||
      rgflux_ohtst_run(NULL, quadratic_saddle, NULL) != RGFLUX_NULL_SESSION ||
      rgflux_ohtst_run(ohtst, NULL, NULL) != RGFLUX_NULL_SURFACE ||
      rgflux_ohtst_set_config(ohtst, &bad_ocfg) != RGFLUX_INVALID_PARAMETER) {
    return fail("ohtst pre-run guards");
  }
  if (rgflux_ohtst_run(ohtst, quadratic_saddle, NULL) != RGFLUX_OK ||
      rgflux_ohtst_result(ohtst, &ores) != RGFLUX_OK) {
    return fail("ohtst run/result");
  }
  /* Kramers: sqrt(1 + (gamma / 2 omega)^2) - gamma / 2 omega with gamma 1.5, omega 1. */
  const double kramers = sqrt(1.0 + 0.75 * 0.75) - 0.75;
  if (fabs(ores.kappa - kramers) > 4.0 * ores.error + 1e-12) {
    fprintf(stderr, "kappa=%.17g error=%.17g kramers=%.17g\n", ores.kappa, ores.error, kramers);
    return fail("ohtst kappa");
  }
  int64_t written = 0;
  if (rgflux_ohtst_curve(ohtst, NULL, NULL, -1, &written) != RGFLUX_SHAPE ||
      rgflux_ohtst_curve(ohtst, NULL, NULL, 0, &written) != RGFLUX_INVALID_PARAMETER ||
      written < 1 || written > 16) {
    return fail("ohtst curve query");
  }
  double times[16], kappas[16];
  if (rgflux_ohtst_curve(ohtst, times, kappas, 16, &written) != RGFLUX_OK ||
      fabs(kappas[written - 1] - kramers) > 4.0 * ores.error + 1e-12) {
    return fail("ohtst curve values");
  }
  printf("RGFLUX_OHTST kappa=%.17g error=%.17g shots=%lld\n", ores.kappa, ores.error,
         (long long)ores.shots);
  rgflux_ohtst_free(ohtst);
  rgflux_ohtst_free(NULL);
  puts("RGFLUX_OHTST_SMOKE_OK");
  return 0;
}
