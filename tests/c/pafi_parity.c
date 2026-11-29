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
  double thermal, mobility, time_step;
  int64_t thermalize, stride, samples, blocks;
  uint64_t seed;
  int32_t fix_com;
  int64_t retain;
  double target_error;
  int64_t max_rounds;
} pafi_config_t;
typedef struct {
  version_t version;
  uint64_t flags;
  double barrier, barrier_error;
  int64_t dividing, samples, evaluations;
} pafi_result_t;
typedef int32_t (*point_fn)(void *, int64_t, const double *, double *, double *);
typedef void *(*create_fn)(const pafi_config_t *, int64_t, int64_t, const double *,
                           const double *, int64_t);
typedef int32_t (*run_fn)(void *, point_fn, void *);
typedef int32_t (*result_fn)(const void *, pafi_result_t *);
typedef int32_t (*profile_fn)(const void *, double *, double *, double *, double *,
                              double *, int64_t, int64_t *);
typedef void (*free_fn)(void *);
static int32_t well(void *u, int64_t n, const double *x, double *e, double *g) {
  (void)u;
  if (n < 1 || !x || !e || !g)
    return -11;
  double q = x[0];
  *e = (1.0 - q * q) * (1.0 - q * q);
  for (int64_t i = 0; i < n; ++i)
    g[i] = 0.0;
  g[0] = -4.0 * q * (1.0 - q * q);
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
  profile_fn profile;
  free_fn freef;
#define L(field, suf, ty)                                                      \
  do {                                                                         \
    snprintf(name, sizeof name, "%s_%s", argv[3], suf);                        \
    field = (ty)dlsym(h, name);                                                \
    if (!field) {                                                              \
      fprintf(stderr, "dlsym %s\n", name);                                     \
      return 1;                                                               \
    }                                                                          \
  } while (0)
  L(create, "pafi_create", create_fn);
  L(run, "pafi_run", run_fn);
  L(result, "pafi_result", result_fn);
  L(profile, "pafi_profile", profile_fn);
  L(freef, "pafi_free", free_fn);
#undef L
  pafi_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.version.major = (uint32_t)strtoul(argv[4], NULL, 10);
  cfg.thermal = 0.02;
  cfg.mobility = 1.0;
  cfg.time_step = 0.01;
  cfg.thermalize = 5;
  cfg.stride = 1;
  cfg.samples = 16;
  cfg.blocks = 2;
  cfg.seed = 3;
  cfg.retain = 1;
  cfg.max_rounds = 1;
  double frames[41];
  for (int i = 0; i < 41; ++i)
    frames[i] = -1.0 + 2.0 * (double)i / 40.0;
  void *s = create(&cfg, 41, 1, frames, NULL, 0);
  pafi_result_t pres;
  memset(&pres, 0, sizeof pres);
  if (!s || run(s, well, NULL) || result(s, &pres)) {
    fprintf(stderr, "run failed\n");
    return 1;
  }
  double free_e[41];
  int64_t w = 0;
  if (profile(s, NULL, NULL, NULL, free_e, NULL, 41, &w) || w != 41)
    return 1;
  freef(s);
  printf("barrier=%016llx dividing=%lld samples=%lld\n",
         (unsigned long long)bits(pres.barrier), (long long)pres.dividing,
         (long long)pres.samples);
  for (int i = 0; i < 41; ++i)
    printf("F[%d]=%016llx\n", i, (unsigned long long)bits(free_e[i]));
  puts("RGFLUX_PAFI_DUMP_OK");
  return 0;
}
