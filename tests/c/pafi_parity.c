/* PAFI profiles of one library. The cases cover the point plane of a line,
 * a transverse mode with adaptive rounds, and three atoms with the center of
 * mass held. */
#include "parity.h"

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

static void *(*create)(const pafi_config_t *, int64_t, int64_t, const double *, const double *,
                       int64_t);
static int32_t (*run)(void *, point_fn, void *);
static int32_t (*result)(const void *, pafi_result_t *);
static int32_t (*profile)(const void *, double *, double *, double *, double *, double *, int64_t,
                          int64_t *);
static void (*release)(void *);

/* V = (1 - x^2)^2: every plane of the path is a point. */
static int32_t line(void *user, int64_t n, const double *x, double *energy, double *gradient) {
  (void)user;
  if (n != 1)
    return 1;
  const double q = x[0];
  *energy = (1.0 - q * q) * (1.0 - q * q);
  gradient[0] = -4.0 * q * (1.0 - q * q);
  return 0;
}

/* V = (1 - x^2)^2 + k(x) y^2 / 2 with k = 1.5 + x / 2. */
static int32_t valley(void *user, int64_t n, const double *x, double *energy, double *gradient) {
  (void)user;
  if (n != 2)
    return 1;
  const double q = x[0], y = x[1], k = 1.5 + 0.5 * q;
  *energy = (1.0 - q * q) * (1.0 - q * q) + 0.5 * k * y * y;
  gradient[0] = -4.0 * q * (1.0 - q * q) + 0.25 * y * y;
  gradient[1] = k * y;
  return 0;
}

/* Atom 1 crosses between atoms 0 and 2. The energy depends on two relative
 * vectors, so it is translation invariant: u = r1 - (r0 + r2) / 2, a double
 * well along x with a transverse stiffness that grows with u_x, and
 * w = r2 - r0, held at (4, 0, 0). */
static int32_t exchange(void *user, int64_t n, const double *x, double *energy, double *gradient) {
  (void)user;
  if (n != 9)
    return 1;
  double u[3], w[3], du[3], dw[3];
  for (int c = 0; c < 3; ++c) {
    u[c] = x[3 + c] - 0.5 * (x[c] + x[6 + c]);
    w[c] = x[6 + c] - x[c];
  }
  w[0] -= 4.0;
  const double q = u[0], k = 2.0 + 0.6 * q, side = u[1] * u[1] + u[2] * u[2];
  *energy = (1.0 - q * q) * (1.0 - q * q) + 0.5 * k * side +
            1.5 * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  du[0] = -4.0 * q * (1.0 - q * q) + 0.3 * side;
  du[1] = k * u[1];
  du[2] = k * u[2];
  for (int c = 0; c < 3; ++c) {
    dw[c] = 3.0 * w[c];
    gradient[c] = -0.5 * du[c] - dw[c];
    gradient[3 + c] = du[c];
    gradient[6 + c] = -0.5 * du[c] + dw[c];
  }
  return 0;
}

enum { MOST = 41 };

static void run_case(const char *name, point_fn surface, const pafi_config_t *config,
                     int64_t n_frames, int64_t n_dof, const double *frames) {
  void *session = create(config, n_frames, n_dof, frames, NULL, 0);
  if (!session) {
    fprintf(stderr, "%s: %s_pafi_create refused\n", name, prefix);
    exit(1);
  }
  expect_ok(run(session, surface, NULL), "pafi_run");
  pafi_result_t out;
  memset(&out, 0, sizeof out);
  expect_ok(result(session, &out), "pafi_result");
  printf("%s barrier=%.17g error=%.17g dividing=%lld samples=%lld evaluations=%lld\n", name,
         out.barrier, out.barrier_error, (long long)out.dividing, (long long)out.samples,
         (long long)out.evaluations);
  double column[5][MOST];
  int64_t written = 0;
  expect_ok(profile(session, column[0], column[1], column[2], column[3], column[4], MOST, &written),
            "pafi_profile");
  for (int64_t i = 0; i < written; ++i)
    printf("%s[%lld] arc=%.17g gradient=%.17g +- %.17g free=%.17g +- %.17g\n", name, (long long)i,
           column[0][i], column[1][i], column[2][i], column[3][i], column[4][i]);
  release(session);
}

int main(int argc, char **argv) {
  const version_t version = open_library(argc, argv);
  LOAD(create, "pafi_create");
  LOAD(run, "pafi_run");
  LOAD(result, "pafi_result");
  LOAD(profile, "pafi_profile");
  LOAD(release, "pafi_free");

  double frames[MOST * 9];
  pafi_config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.02;
  config.mobility = 1.0;
  config.time_step = 0.01;
  config.thermalize = 5;
  config.stride = 1;
  config.samples = 16;
  config.blocks = 2;
  config.seed = 3;
  config.retain = 1;
  config.max_rounds = 1;
  for (int i = 0; i < 41; ++i)
    frames[i] = -1.0 + 2.0 * (double)i / 40.0;
  run_case("line", line, &config, 41, 1, frames);

  config.thermal = 0.2;
  config.time_step = 0.05;
  config.thermalize = 200;
  config.stride = 4;
  config.samples = 400;
  config.blocks = 8;
  config.seed = 11;
  config.retain = 5;
  config.target_error = 0.004;
  config.max_rounds = 4;
  for (int i = 0; i < 11; ++i) {
    frames[2 * i] = -1.0 + (double)i / 10.0;
    frames[2 * i + 1] = 0.0;
  }
  run_case("valley", valley, &config, 11, 2, frames);

  config.thermal = 0.05;
  config.fix_com = 1;
  config.target_error = 0.0;
  for (int i = 0; i < 17; ++i) {
    const double q = -1.0 + 2.0 * (double)i / 16.0;
    double *atom = frames + 9 * i;
    memset(atom, 0, 9 * sizeof *atom);
    atom[0] = -2.0 - q / 3.0;
    atom[3] = 2.0 * q / 3.0;
    atom[6] = 2.0 - q / 3.0;
  }
  run_case("exchange", exchange, &config, 17, 9, frames);
  puts("RGFLUX_PARITY_DUMP_OK");
  return 0;
}
