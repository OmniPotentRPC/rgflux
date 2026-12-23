/* Fixed-plane lambda integration of one library over the sampler below, with
 * every request the library makes. */
#include "parity.h"

typedef struct {
  version_t version;
  uint64_t flags;
  double thermal;
  uint64_t seed;
  int64_t thermalize, stride, samples;
  double lambda;
  int32_t positions;
} budget_t;
typedef struct {
  double constraint_force;
  const double *position, *projected_force;
  double thermodynamic_derivative;
} observation_t;
typedef int32_t (*emit_fn)(void *, const observation_t *);
typedef int32_t (*sample_fn)(void *, const double *, const double *, size_t, const budget_t *,
                             emit_fn, void *);
typedef struct {
  version_t version;
  uint64_t flags;
  double thermal;
  int64_t nodes, thermalize, stride, samples, blocks;
  uint64_t seed;
} config_t;
typedef struct {
  double free_energy, error;
  int64_t evaluations;
} result_t;

/* A uniform double in (0, 1]. */
static double uniform(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  z ^= z >> 31;
  return ((double)(z >> 11) + 1.0) / 9007199254740992.0;
}

/* Independent draws of the plane through `point`, whose basis is `context`:
 * V_harmonic = |q|^2, V_full = V_harmonic + (q_0^4 + q_1^4) / 2. A harmonic
 * draw is kept with probability exp(-lambda (V_full - V_harmonic) / kT). */
static int32_t sample(void *context, const double *point, const double *normal, size_t n,
                      const budget_t *budget, emit_fn emit, void *emit_context) {
  const double(*basis)[3] = context;
  if (n != 3)
    return 1;
  printf("request thermal=%.17g seed=%llu thermalize=%lld stride=%lld samples=%lld lambda=%.17g "
         "positions=%d flags=%llu\n",
         budget->thermal, (unsigned long long)budget->seed, (long long)budget->thermalize,
         (long long)budget->stride, (long long)budget->samples, budget->lambda,
         (int)budget->positions, (unsigned long long)budget->flags);
  printf("plane point=%.17g,%.17g,%.17g normal=%.17g,%.17g,%.17g\n", point[0], point[1], point[2],
         normal[0], normal[1], normal[2]);
  uint64_t state = budget->seed;
  for (int64_t kept = 0; kept < budget->samples;) {
    const double radius = sqrt(-budget->thermal * log(uniform(&state)));
    const double angle = 6.283185307179586 * uniform(&state);
    const double q[2] = {radius * cos(angle), radius * sin(angle)};
    const double excess = 0.5 * (q[0] * q[0] * q[0] * q[0] + q[1] * q[1] * q[1] * q[1]);
    if (uniform(&state) > exp(-budget->lambda * excess / budget->thermal))
      continue;
    double position[3];
    for (int c = 0; c < 3; ++c)
      position[c] = point[c] + q[0] * basis[0][c] + q[1] * basis[1][c];
    const observation_t observation = {0.0, position, NULL, excess};
    const int32_t status = emit(emit_context, &observation);
    if (status)
      return status;
    ++kept;
  }
  return 0;
}

int main(int argc, char **argv) {
  const version_t version = open_library(argc, argv);
  void *(*create)(void *, sample_fn);
  int32_t (*integrate)(void *, const double *, const double *, size_t, const config_t *,
                       result_t *);
  const char *(*observable)(void);
  void (*release)(void *);
  LOAD(create, "hyperplane_sampler_create");
  LOAD(integrate, "hyperplane_thermodynamic_integration");
  LOAD(observable, "thermodynamic_derivative_observable");
  LOAD(release, "hyperplane_sampler_free");

  double basis[2][3] = {{-0.8, 0.6, 0.0}, {0.0, 0.0, 1.0}};
  const double point[3] = {0.5, -1.0, 2.0};
  const double normal[3] = {1.2, 1.6, 0.0};
  config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.5;
  config.thermalize = 20;
  config.stride = 3;
  config.samples = 2000;
  config.blocks = 10;
  config.seed = 5;
  void *sampler = create(basis, sample);
  if (!sampler) {
    fprintf(stderr, "%s_hyperplane_sampler_create refused\n", prefix);
    return 1;
  }
  printf("observable %s\n", observable());
  const int64_t nodes[] = {1, 2, 5, 8};
  for (size_t i = 0; i < sizeof nodes / sizeof *nodes; ++i) {
    config.nodes = nodes[i];
    result_t out = {0.0, 0.0, 0};
    expect_ok(integrate(sampler, point, normal, 3, &config, &out),
              "hyperplane_thermodynamic_integration");
    printf("nodes=%lld free=%.17g error=%.17g evaluations=%lld\n", (long long)nodes[i],
           out.free_energy, out.error, (long long)out.evaluations);
  }
  release(sampler);
  puts("RGFLUX_PARITY_DUMP_OK");
  return 0;
}
