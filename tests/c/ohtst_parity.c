/* Dump the OH-TST transmission of one library, loaded by name, as bit
 * patterns. The driver runs it on librgflux and on a librgsaddle that
 * still exports rgsaddle_ohtst_* and compares the two dumps. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint32_t major, minor;
} version_t;
typedef struct {
  version_t version;
  uint64_t flags;
  double thermal, sample_time_step, sample_friction;
  int64_t sample_burn_in, sample_stride, sample_records, sample_blocks;
  uint64_t sample_seed;
  int64_t sample_retain;
  int32_t sample_integrator;
  double shooting_friction, shooting_time_step;
  int64_t shooting_steps, shooting_check_every, shooting_commit, shooting_shots, shooting_blocks;
  uint64_t shooting_seed;
  int32_t counting;
} ohtst_config_t;
typedef struct {
  version_t version;
  uint64_t flags;
  double kappa, error;
  int64_t shots, unassigned, reactive, recrossed, evaluations;
} ohtst_result_t;
typedef int32_t (*point_fn)(void *, int64_t, const double *, double *, double *);
typedef void *(*create_fn)(const ohtst_config_t *, int64_t, const double *, const double *);
typedef int32_t (*run_fn)(void *, point_fn, void *);
typedef int32_t (*result_fn)(const void *, ohtst_result_t *);
typedef int32_t (*curve_fn)(const void *, double *, double *, int64_t, int64_t *);
typedef void (*free_fn)(void *);

static int32_t saddle(void *u, int64_t n, const double *x, double *e, double *g) {
  (void)u;
  if (n != 2 || !x || !e || !g)
    return -11;
  *e = 0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]);
  g[0] = -x[0];
  g[1] = 4.0 * x[1];
  return 0;
}
static uint64_t bits(double v) {
  uint64_t o;
  memcpy(&o, &v, sizeof o);
  return o;
}
int main(int argc, char **argv) {
  if (argc != 5 || strcmp(argv[1], "dump")) {
    fprintf(stderr, "usage: %s dump LIB PREFIX ABI_MAJOR\n", argv[0]);
    return 2;
  }
  void *h = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  char name[96];
  create_fn create;
  run_fn run;
  result_fn result;
  curve_fn curve;
  free_fn freef;
#define L(field, suf, ty)                                                      \
  do {                                                                         \
    snprintf(name, sizeof name, "%s_%s", argv[3], suf);                        \
    field = (ty)dlsym(h, name);                                                \
    if (!field) {                                                              \
      fprintf(stderr, "dlsym %s\n", name);                                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)
  L(create, "ohtst_create", create_fn);
  L(run, "ohtst_run", run_fn);
  L(result, "ohtst_result", result_fn);
  L(curve, "ohtst_curve", curve_fn);
  L(freef, "ohtst_free", free_fn);
#undef L
  ohtst_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.version.major = (uint32_t)strtoul(argv[4], NULL, 10);
  cfg.thermal = 0.5;
  cfg.sample_time_step = 0.1;
  cfg.sample_friction = 1.0;
  cfg.sample_burn_in = 300;
  cfg.sample_stride = 5;
  cfg.sample_records = 1000;
  cfg.sample_blocks = 16;
  cfg.sample_seed = 9;
  cfg.sample_retain = 512;
  cfg.shooting_friction = 1.5;
  cfg.shooting_time_step = 0.05;
  cfg.shooting_steps = 400;
  cfg.shooting_check_every = 40;
  cfg.shooting_shots = 4096;
  cfg.shooting_blocks = 32;
  cfg.shooting_seed = 17;
  const double point[2] = {0.0, 0.0};
  const double normal[2] = {0.9063077870366499, 0.42261826174069944};
  void *s = create(&cfg, 2, point, normal);
  ohtst_result_t res;
  memset(&res, 0, sizeof res);
  if (!s || run(s, saddle, NULL) || result(s, &res)) {
    fprintf(stderr, "run failed\n");
    return 1;
  }
  double times[32], kappas[32];
  int64_t w = 0;
  if (curve(s, times, kappas, 32, &w) || w < 1)
    return 1;
  freef(s);
  printf("kappa=%016llx error=%016llx shots=%lld unassigned=%lld reactive=%lld recrossed=%lld evaluations=%lld\n",
         (unsigned long long)bits(res.kappa), (unsigned long long)bits(res.error),
         (long long)res.shots, (long long)res.unassigned, (long long)res.reactive,
         (long long)res.recrossed, (long long)res.evaluations);
  for (int64_t i = 0; i < w; ++i)
    printf("kappa[%lld]=%016llx t=%016llx\n", (long long)i, (unsigned long long)bits(kappas[i]),
           (unsigned long long)bits(times[i]));
  fprintf(stderr, "kappa=%.17g error=%.17g\n", res.kappa, res.error);
  puts("RGFLUX_OHTST_DUMP_OK");
  return 0;
}
