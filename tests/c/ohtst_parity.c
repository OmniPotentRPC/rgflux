/* OH-TST transmission of one library. The cases cover both integrators, both
 * ways to count, a commit rule, and shots without friction. */
#include "parity.h"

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

static void *(*create)(const ohtst_config_t *, int64_t, const double *, const double *);
static int32_t (*run)(void *, point_fn, void *);
static int32_t (*result)(const void *, ohtst_result_t *);
static int32_t (*curve)(const void *, double *, double *, int64_t, int64_t *);
static void (*release)(void *);

/* V = (-x^2 + 4 y^2) / 2. */
static int32_t saddle(void *user, int64_t n, const double *x, double *energy, double *gradient) {
  (void)user;
  if (n != 2)
    return 1;
  *energy = 0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]);
  gradient[0] = -x[0];
  gradient[1] = 4.0 * x[1];
  return 0;
}

/* V = x^4 / 4 - x^2 / 2 + 2 (y - 0.3 x^2)^2 + z^2: two wells joined by a
 * bent valley. */
static int32_t bent(void *user, int64_t n, const double *x, double *energy, double *gradient) {
  (void)user;
  if (n != 3)
    return 1;
  const double q = x[0], bend = x[1] - 0.3 * q * q;
  *energy = 0.25 * q * q * q * q - 0.5 * q * q + 2.0 * bend * bend + x[2] * x[2];
  gradient[0] = q * q * q - q - 2.4 * bend * q;
  gradient[1] = 4.0 * bend;
  gradient[2] = 2.0 * x[2];
  return 0;
}

enum { MOST = 64 };

static void run_case(const char *name, point_fn surface, const ohtst_config_t *config,
                     int64_t n_dof, const double *point, const double *normal) {
  void *session = create(config, n_dof, point, normal);
  if (!session) {
    fprintf(stderr, "%s: %s_ohtst_create refused\n", name, prefix);
    exit(1);
  }
  expect_ok(run(session, surface, NULL), "ohtst_run");
  ohtst_result_t out;
  memset(&out, 0, sizeof out);
  expect_ok(result(session, &out), "ohtst_result");
  printf("%s kappa=%.17g error=%.17g shots=%lld unassigned=%lld reactive=%lld recrossed=%lld "
         "evaluations=%lld\n",
         name, out.kappa, out.error, (long long)out.shots, (long long)out.unassigned,
         (long long)out.reactive, (long long)out.recrossed, (long long)out.evaluations);
  double times[MOST], kappa[MOST];
  int64_t written = 0;
  expect_ok(curve(session, times, kappa, MOST, &written), "ohtst_curve");
  for (int64_t i = 0; i < written; ++i)
    printf("%s[%lld] t=%.17g kappa=%.17g\n", name, (long long)i, times[i], kappa[i]);
  release(session);
}

int main(int argc, char **argv) {
  const version_t version = open_library(argc, argv);
  LOAD(create, "ohtst_create");
  LOAD(run, "ohtst_run");
  LOAD(result, "ohtst_result");
  LOAD(curve, "ohtst_curve");
  LOAD(release, "ohtst_free");

  ohtst_config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.5;
  config.sample_time_step = 0.1;
  config.sample_friction = 1.0;
  config.sample_burn_in = 300;
  config.sample_stride = 5;
  config.sample_records = 1000;
  config.sample_blocks = 16;
  config.sample_seed = 9;
  config.sample_retain = 512;
  config.shooting_friction = 1.5;
  config.shooting_time_step = 0.05;
  config.shooting_steps = 400;
  config.shooting_check_every = 40;
  config.shooting_shots = 4096;
  config.shooting_blocks = 32;
  config.shooting_seed = 17;
  const double corner[3] = {0.0, 0.0, 0.0};
  const double oblique[2] = {0.9063077870366499, 0.42261826174069944};
  run_case("oblique", saddle, &config, 2, corner, oblique);

  config.thermal = 0.1;
  config.shooting_shots = 512;
  config.shooting_blocks = 16;
  const double tilted[3] = {0.96, 0.28, 0.0};
  run_case("bent", bent, &config, 3, corner, tilted);
  config.sample_integrator = 1; /* GHMC */
  config.counting = 1;          /* first crossing */
  config.shooting_commit = 3;
  config.shooting_check_every = 10;
  run_case("commit", bent, &config, 3, corner, tilted);
  config.counting = 0;
  config.shooting_commit = 0;
  config.shooting_friction = 0.0;
  config.shooting_steps = 200;
  run_case("newtonian", bent, &config, 3, corner, tilted);
  puts("RGFLUX_PARITY_DUMP_OK");
  return 0;
}
