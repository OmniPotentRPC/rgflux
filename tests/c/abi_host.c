/* A host that compiles against rgflux.h alone and takes the library at run
 * time: no rgflux symbol is linked. The path of the shared library is
 * argv[1], or RGFLUX_LIBRARY. The ABI the header names is checked against the
 * library before any other call. Every operation then comes from the table,
 * and each method is compared with a value known in closed form or by
 * quadrature.
 * Exit 0 on success; a failure prints its line and exits 1. */
#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rgflux.h"

/* The frozen layouts of ABI major 1. */
_Static_assert(RGFLUX_ABI_MAJOR == 1u, "these are the layouts of major 1");
_Static_assert(sizeof(rgflux_status_t) == 4, "a status is 32 bits");
_Static_assert(sizeof(rgflux_version_t) == 8, "rgflux_version_t is frozen");
_Static_assert(sizeof(rgflux_abi_stamp_t) == 32, "rgflux_abi_stamp_t is frozen");
_Static_assert(offsetof(rgflux_abi_stamp_t, sizeof_version) == 8, "stamp.sizeof_version");
_Static_assert(sizeof(rgflux_pafi_config_t) == 112, "PAFI config is frozen");
_Static_assert(sizeof(rgflux_pafi_result_t) == 56, "PAFI result is frozen");
_Static_assert(sizeof(rgflux_ohtst_config_t) == 168, "OH-TST config is frozen");
_Static_assert(sizeof(rgflux_ohtst_result_t) == 72, "OH-TST result is frozen");
_Static_assert(sizeof(rgflux_hyperplane_budget_t) == 72, "hyperplane budget is frozen");
_Static_assert(offsetof(rgflux_hyperplane_budget_t, lambda) == 56, "budget.lambda");
_Static_assert(sizeof(rgflux_hyperplane_observation_t) == 16 + 2 * sizeof(double *),
               "hyperplane observation is frozen");
_Static_assert(sizeof(rgflux_hyperplane_ti_config_t) == 72, "hyperplane config is frozen");
_Static_assert(sizeof(rgflux_hyperplane_ti_result_t) == 24, "hyperplane result is frozen");
_Static_assert(sizeof(rgflux_bennett_chandler_config_t) == 96,
               "Bennett-Chandler config is frozen");
_Static_assert(sizeof(rgflux_bennett_chandler_result_t) == 48,
               "Bennett-Chandler result is frozen");
/* The two structs that grow keep the offsets of the members they have. */
_Static_assert(offsetof(rgflux_caps_t, size) == 0, "caps.size");
_Static_assert(offsetof(rgflux_caps_t, pafi) == 4, "caps.pafi");
_Static_assert(offsetof(rgflux_caps_t, ohtst) == 8, "caps.ohtst");
_Static_assert(offsetof(rgflux_caps_t, hyperplane_ti) == 12, "caps.hyperplane_ti");
_Static_assert(offsetof(rgflux_caps_t, bennett_chandler) == 16, "caps.bennett_chandler");
_Static_assert(offsetof(rgflux_caps_t, pafi_transmission) == 20, "caps.pafi_transmission");
_Static_assert(sizeof(rgflux_caps_t) >= 24, "caps grows, never shrinks");
#define OPS_SLOT(member, index)                                                              \
  _Static_assert(offsetof(rgflux_ops_t, member) == 8 + (index) * sizeof(void (*)(void)), \
                 "rgflux_ops_t." #member)
_Static_assert(offsetof(rgflux_ops_t, reserved) == 4, "ops.reserved");
OPS_SLOT(last_error, 0);
OPS_SLOT(version, 1);
OPS_SLOT(capabilities, 2);
OPS_SLOT(ohtst_abi_stamp, 3);
OPS_SLOT(hyperplane_abi_stamp, 4);
OPS_SLOT(bennett_chandler_abi_stamp, 5);
OPS_SLOT(pafi_create, 6);
OPS_SLOT(pafi_set_config, 7);
OPS_SLOT(pafi_run, 8);
OPS_SLOT(pafi_result, 9);
OPS_SLOT(pafi_profile, 10);
OPS_SLOT(pafi_free, 11);
OPS_SLOT(ohtst_create, 12);
OPS_SLOT(ohtst_set_config, 13);
OPS_SLOT(ohtst_run, 14);
OPS_SLOT(ohtst_result, 15);
OPS_SLOT(ohtst_curve, 16);
OPS_SLOT(ohtst_free, 17);
OPS_SLOT(hyperplane_sampler_create, 18);
OPS_SLOT(hyperplane_sampler_free, 19);
OPS_SLOT(hyperplane_thermodynamic_integration, 20);
OPS_SLOT(thermodynamic_derivative_observable, 21);
OPS_SLOT(bennett_chandler_create, 22);
OPS_SLOT(bennett_chandler_set_config, 23);
OPS_SLOT(bennett_chandler_run, 24);
OPS_SLOT(bennett_chandler_result, 25);
OPS_SLOT(bennett_chandler_curve, 26);
OPS_SLOT(bennett_chandler_free, 27);
OPS_SLOT(pafi_transmission_config_default, 28);
OPS_SLOT(pafi_transmission, 29);
_Static_assert(sizeof(rgflux_ops_t) >= 8 + 30 * sizeof(void (*)(void)),
               "ops grows, never shrinks");

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

/* The three entry points of the negotiation, resolved by name. */
static rgflux_status_t (*abi_stamp)(rgflux_abi_stamp_t *);
static rgflux_status_t (*abi_compatible)(const rgflux_abi_stamp_t *);
static rgflux_status_t (*ops_get)(rgflux_ops_t *);
static rgflux_ops_t ops;

static void *symbol(void *library, const char *name) {
  void *found = dlsym(library, name);
  if (found == NULL) {
    fprintf(stderr, "missing symbol %s\n", name);
    exit(1);
  }
  return found;
}

/* A function pointer through an object pointer, as dlsym returns it. */
#define LOAD(slot, name)                 \
  do {                                   \
    void *symbol_ = symbol(library, name); \
    memcpy(&(slot), &symbol_, sizeof symbol_); \
  } while (0)

static void expect_ok(rgflux_status_t status) {
  if (status != RGFLUX_OK) {
    const char *text = ops.last_error();
    fprintf(stderr, "status %d: %s\n", (int)status, text != NULL ? text : "(no message)");
    exit(1);
  }
  CHECK(ops.last_error() == NULL);
}

static const rgflux_version_t version = RGFLUX_VERSION_INIT;

/* The negotiation: the stamp, the compatibility rule, and the two
 * size-prefixed structs as an older and a newer host see them. */
static void negotiate(void) {
  rgflux_abi_stamp_t stamp = {99, 99, 99, 99, 99};
  CHECK(abi_stamp(&stamp) == RGFLUX_OK);
  printf("header ABI %u.%u, library ABI %u.%u\n", RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR,
         (unsigned)stamp.major, (unsigned)stamp.minor);
  CHECK(stamp.major == RGFLUX_ABI_MAJOR);
  CHECK(stamp.sizeof_version == sizeof(rgflux_version_t));
  CHECK(stamp.sizeof_pafi_config == sizeof(rgflux_pafi_config_t));
  CHECK(stamp.sizeof_pafi_result == sizeof(rgflux_pafi_result_t));
  CHECK(abi_stamp(NULL) == RGFLUX_INVALID_PARAMETER);

  rgflux_abi_stamp_t host = {RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR, sizeof(rgflux_version_t),
                             sizeof(rgflux_pafi_config_t), sizeof(rgflux_pafi_result_t)};
  CHECK(abi_compatible(&host) == RGFLUX_OK);
  /* The minor is informational. */
  host.minor += 5;
  CHECK(abi_compatible(&host) == RGFLUX_OK);
  host.major += 1;
  CHECK(abi_compatible(&host) == RGFLUX_ABI_MISMATCH);
  host.major -= 1;
  host.sizeof_pafi_result += 8;
  CHECK(abi_compatible(&host) == RGFLUX_ABI_MISMATCH);
  CHECK(abi_compatible(NULL) == RGFLUX_INVALID_PARAMETER);

  /* The table as this header knows it. */
  memset(&ops, 0, sizeof ops);
  ops.size = (uint32_t)sizeof ops;
  CHECK(ops_get(&ops) == RGFLUX_OK);
  CHECK(ops.size == sizeof ops && ops.reserved == 0);

  /* An older host that knows the first two operations: the bytes it declared
   * are written and nothing past them. */
  rgflux_ops_t older;
  memset(&older, 0xff, sizeof older);
  older.size = (uint32_t)offsetof(rgflux_ops_t, capabilities);
  CHECK(ops_get(&older) == RGFLUX_OK);
  CHECK(older.size == offsetof(rgflux_ops_t, capabilities));
  CHECK(older.last_error == ops.last_error && older.version == ops.version);
  unsigned char untouched[sizeof older.capabilities];
  memset(untouched, 0xff, sizeof untouched);
  CHECK(memcmp(&older.capabilities, untouched, sizeof untouched) == 0);

  /* A newer host whose table has operations this library lacks: they read as
   * null, which is how a host learns they are unsupported. */
  struct {
    rgflux_ops_t known;
    void (*later[3])(void);
  } newer;
  memset(&newer, 0xff, sizeof newer);
  newer.known.size = (uint32_t)sizeof newer;
  CHECK(ops_get(&newer.known) == RGFLUX_OK);
  CHECK(newer.known.size == sizeof ops);
  CHECK(newer.known.bennett_chandler_free == ops.bennett_chandler_free);
  for (size_t k = 0; k < 3; ++k)
    CHECK(newer.later[k] == NULL);

  rgflux_ops_t tiny;
  tiny.size = 2;
  CHECK(ops_get(&tiny) == RGFLUX_SHAPE);
  CHECK(ops.last_error() != NULL);
  CHECK(ops_get(NULL) == RGFLUX_INVALID_PARAMETER);

  /* The capabilities, in the same three ways. */
  rgflux_caps_t caps;
  memset(&caps, 0, sizeof caps);
  caps.size = (uint32_t)sizeof caps;
  expect_ok(ops.capabilities(&caps));
  CHECK(caps.size == sizeof caps);
  CHECK(caps.pafi == 1 && caps.ohtst == 1);
  CHECK(caps.hyperplane_ti == 1 && caps.bennett_chandler == 1);
  CHECK(caps.pafi_transmission == 1);

  rgflux_caps_t fewer;
  memset(&fewer, 0xff, sizeof fewer);
  fewer.size = (uint32_t)offsetof(rgflux_caps_t, hyperplane_ti);
  expect_ok(ops.capabilities(&fewer));
  CHECK(fewer.size == offsetof(rgflux_caps_t, hyperplane_ti));
  CHECK(fewer.pafi == 1 && fewer.ohtst == 1);
  CHECK(fewer.hyperplane_ti == UINT32_MAX && fewer.bennett_chandler == UINT32_MAX);

  struct {
    rgflux_caps_t known;
    uint32_t later[4];
  } more;
  memset(&more, 0xff, sizeof more);
  more.known.size = (uint32_t)sizeof more;
  expect_ok(ops.capabilities(&more.known));
  CHECK(more.known.size == sizeof caps);
  for (size_t k = 0; k < 4; ++k)
    CHECK(more.later[k] == 0);
  caps.size = 3;
  CHECK(ops.capabilities(&caps) == RGFLUX_SHAPE);
  CHECK(ops.capabilities(NULL) == RGFLUX_INVALID_PARAMETER);
}

/* Each member of the table is the entry point of its name. */
static void check_table(void *library) {
#define SAME(member)                                                     \
  do {                                                                   \
    void *linked = symbol(library, "rgflux_" #member);                   \
    CHECK(ops.member != NULL);                                           \
    CHECK(memcmp(&ops.member, &linked, sizeof linked) == 0);             \
  } while (0)
  SAME(last_error);
  SAME(version);
  SAME(capabilities);
  SAME(ohtst_abi_stamp);
  SAME(hyperplane_abi_stamp);
  SAME(bennett_chandler_abi_stamp);
  SAME(pafi_create);
  SAME(pafi_set_config);
  SAME(pafi_run);
  SAME(pafi_result);
  SAME(pafi_profile);
  SAME(pafi_free);
  SAME(ohtst_create);
  SAME(ohtst_set_config);
  SAME(ohtst_run);
  SAME(ohtst_result);
  SAME(ohtst_curve);
  SAME(ohtst_free);
  SAME(hyperplane_sampler_create);
  SAME(hyperplane_sampler_free);
  SAME(hyperplane_thermodynamic_integration);
  SAME(thermodynamic_derivative_observable);
  SAME(bennett_chandler_create);
  SAME(bennett_chandler_set_config);
  SAME(bennett_chandler_run);
  SAME(bennett_chandler_result);
  SAME(bennett_chandler_curve);
  SAME(bennett_chandler_free);
  SAME(pafi_transmission_config_default);
  SAME(pafi_transmission);
#undef SAME
}

static void check_stamps(void) {
  rgflux_ohtst_abi_stamp_t ohtst;
  expect_ok(ops.ohtst_abi_stamp(&ohtst));
  CHECK(ohtst.major == RGFLUX_ABI_MAJOR);
  CHECK(ohtst.sizeof_ohtst_config == sizeof(rgflux_ohtst_config_t));
  CHECK(ohtst.sizeof_ohtst_result == sizeof(rgflux_ohtst_result_t));
  rgflux_hyperplane_abi_stamp_t hyperplane;
  expect_ok(ops.hyperplane_abi_stamp(&hyperplane));
  CHECK(hyperplane.major == RGFLUX_ABI_MAJOR);
  CHECK(hyperplane.sizeof_hyperplane_budget == sizeof(rgflux_hyperplane_budget_t));
  CHECK(hyperplane.sizeof_hyperplane_observation == sizeof(rgflux_hyperplane_observation_t));
  CHECK(hyperplane.sizeof_hyperplane_ti_config == sizeof(rgflux_hyperplane_ti_config_t));
  CHECK(hyperplane.sizeof_hyperplane_ti_result == sizeof(rgflux_hyperplane_ti_result_t));
  rgflux_bennett_chandler_abi_stamp_t shooting;
  expect_ok(ops.bennett_chandler_abi_stamp(&shooting));
  CHECK(shooting.major == RGFLUX_ABI_MAJOR);
  CHECK(shooting.sizeof_bennett_chandler_config == sizeof(rgflux_bennett_chandler_config_t));
  CHECK(shooting.sizeof_bennett_chandler_result == sizeof(rgflux_bennett_chandler_result_t));
  CHECK(ops.ohtst_abi_stamp(NULL) == RGFLUX_INVALID_PARAMETER);
  CHECK(ops.hyperplane_abi_stamp(NULL) == RGFLUX_INVALID_PARAMETER);
  CHECK(ops.bennett_chandler_abi_stamp(NULL) == RGFLUX_INVALID_PARAMETER);
}

/* V = (1 - x^2)^2 + k(x) y^2 / 2 with k = 1.5 + x / 2. */
static rgflux_status_t valley(void *user, int64_t n, const double *x, double *energy,
                              double *gradient) {
  (void)user;
  if (n != 2)
    return RGFLUX_SHAPE;
  const double q = x[0], y = x[1], k = 1.5 + 0.5 * q;
  *energy = (1.0 - q * q) * (1.0 - q * q) + 0.5 * k * y * y;
  gradient[0] = -4.0 * q * (1.0 - q * q) + 0.25 * y * y;
  gradient[1] = k * y;
  return RGFLUX_OK;
}

/* V = (-x^2 + 4 y^2) / 2: a saddle with unit barrier frequency. */
static rgflux_status_t saddle(void *user, int64_t n, const double *x, double *energy,
                              double *gradient) {
  (void)user;
  if (n != 2)
    return RGFLUX_SHAPE;
  *energy = 0.5 * (-x[0] * x[0] + 4.0 * x[1] * x[1]);
  gradient[0] = -x[0];
  gradient[1] = 4.0 * x[1];
  return RGFLUX_OK;
}

static rgflux_status_t refuse(void *user, int64_t n, const double *x, double *energy,
                              double *gradient) {
  (void)user;
  (void)n;
  (void)x;
  (void)energy;
  (void)gradient;
  return RGFLUX_SOLVER;
}

/* Kramers: sqrt(1 + (gamma / 2)^2) - gamma / 2 on a unit barrier frequency. */
static double kramers(double friction) {
  return sqrt(1.0 + 0.25 * friction * friction) - 0.5 * friction;
}

static void pafi(void) {
  rgflux_pafi_config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.2;
  config.mobility = 1.0;
  config.time_step = 0.05;
  config.thermalize = 200;
  config.stride = 4;
  config.samples = 2000;
  config.blocks = 10;
  config.seed = 11;
  config.max_rounds = 1;
  double frames[11][2];
  for (int i = 0; i < 11; ++i) {
    frames[i][0] = -1.0 + (double)i / 10.0;
    frames[i][1] = 0.0;
  }
  CHECK(ops.pafi_create(NULL, 11, 2, frames[0], NULL, 0) == NULL);
  CHECK(ops.last_error() != NULL);
  RgfluxPafi *session = ops.pafi_create(&config, 11, 2, frames[0], NULL, 0);
  CHECK(session != NULL && ops.last_error() == NULL);
  rgflux_pafi_result_t out;
  CHECK(ops.pafi_result(session, &out) == RGFLUX_NO_EVALUATION);
  CHECK(ops.pafi_run(session, refuse, NULL) == RGFLUX_SURFACE_FAILED);
  CHECK(ops.last_error() != NULL);
  expect_ok(ops.pafi_run(session, valley, NULL));
  expect_ok(ops.pafi_result(session, &out));
  /* The potential barrier 1 and the transverse entropy kT ln(1.5) / 2. The
   * trapezoid rule at spacing h integrates the cubic slope h^2 short. */
  const double exact = 1.0 - 0.1 * 0.1 + 0.5 * config.thermal * log(1.5);
  printf("PAFI barrier %.6f +- %.6f, exact %.6f\n", out.barrier, out.barrier_error, exact);
  CHECK(out.barrier_error > 0.0 && fabs(out.barrier - exact) < 4.0 * out.barrier_error);
  CHECK(out.dividing == 10);
  int64_t written = 0;
  double free_energy[11];
  CHECK(ops.pafi_profile(session, NULL, NULL, NULL, free_energy, NULL, 10, &written) ==
        RGFLUX_INVALID_PARAMETER);
  CHECK(written == 11);
  expect_ok(ops.pafi_profile(session, NULL, NULL, NULL, free_energy, NULL, 11, &written));
  CHECK(free_energy[10] - free_energy[0] == out.barrier);
  expect_ok(ops.pafi_set_config(session, &config));
  CHECK(ops.pafi_result(session, &out) == RGFLUX_NO_EVALUATION);
  ops.pafi_free(session);
  ops.pafi_free(NULL);
}

static void ohtst(void) {
  rgflux_ohtst_config_t config;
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
  config.sample_integrator = RGFLUX_OHTST_INTEGRATOR_BAOAB;
  config.shooting_friction = 1.5;
  config.shooting_time_step = 0.05;
  config.shooting_steps = 400;
  config.shooting_check_every = 40;
  config.shooting_shots = 4096;
  config.shooting_blocks = 32;
  config.shooting_seed = 17;
  config.counting = RGFLUX_OHTST_COUNT_FINAL;
  const double point[2] = {0.0, 0.0}, normal[2] = {1.0, 0.0};
  RgfluxOhtst *session = ops.ohtst_create(&config, 2, point, normal);
  CHECK(session != NULL);
  expect_ok(ops.ohtst_set_config(session, &config));
  expect_ok(ops.ohtst_run(session, saddle, NULL));
  rgflux_ohtst_result_t out;
  expect_ok(ops.ohtst_result(session, &out));
  printf("OH-TST kappa %.6f +- %.6f, exact %.6f\n", out.kappa, out.error, kramers(1.5));
  CHECK(out.error > 0.0 && fabs(out.kappa - kramers(1.5)) < 4.0 * out.error);
  double times[10], kappa[10];
  int64_t written = 0;
  expect_ok(ops.ohtst_curve(session, times, kappa, 10, &written));
  CHECK(written == 10 && kappa[9] == out.kappa);
  ops.ohtst_free(session);
}

static void bennett_chandler(void) {
  rgflux_bennett_chandler_config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.5;
  config.mass = 1.0;
  config.friction = 1.5;
  config.time_step = 0.05;
  config.steps = 240;
  config.record_every = 40;
  config.shots = 4096;
  config.blocks = 16;
  config.seed = 17;
  config.plateau_record = 5;
  /* The motion along x does not depend on y, so neither does kappa. */
  const double starts[3][2] = {{0.0, 0.1}, {0.0, -0.3}, {0.0, 0.2}};
  const double reference[2] = {0.0, 0.0}, tangent[2] = {1.0, 0.0};
  RgfluxBennettChandler *session =
      ops.bennett_chandler_create(&config, 3, 2, starts[0], reference, tangent);
  CHECK(session != NULL);
  expect_ok(ops.bennett_chandler_set_config(session, &config));
  rgflux_bennett_chandler_result_t out;
  CHECK(ops.bennett_chandler_result(session, &out) == RGFLUX_NO_EVALUATION);
  expect_ok(ops.bennett_chandler_run(session, saddle, NULL));
  expect_ok(ops.bennett_chandler_result(session, &out));
  printf("Bennett-Chandler kappa %.6f +- %.6f, exact %.6f\n", out.kappa, out.error, kramers(1.5));
  CHECK(out.error > 0.0 && fabs(out.kappa - kramers(1.5)) < 4.0 * out.error);
  double times[6], kappa[6];
  int64_t written = 0;
  expect_ok(ops.bennett_chandler_curve(session, times, kappa, 6, &written));
  CHECK(written == 6 && out.records == 6 && kappa[5] == out.kappa);
  CHECK(fabs(times[5] - 12.0) < 1e-12);
  ops.bennett_chandler_free(session);
}

/* A uniform double in (0, 1]. */
static double uniform(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  z ^= z >> 31;
  return ((double)(z >> 11) + 1.0) / 9007199254740992.0;
}

/* Independent draws on the plane x = 0 of three coordinates, with
 * V_harmonic = |q|^2 and V_full = V_harmonic + (q_0^4 + q_1^4) / 2. A harmonic
 * draw is kept with probability exp(-lambda (V_full - V_harmonic) / kT). */
static int32_t quartic(void *context, const double *point, const double *normal, size_t dimension,
                       const rgflux_hyperplane_budget_t *budget, rgflux_hyperplane_emit_fn emit,
                       void *emit_context) {
  int64_t *requests = context;
  CHECK(dimension == 3 && normal[0] == 1.0 && normal[1] == 0.0 && normal[2] == 0.0);
  CHECK(budget->version.major == RGFLUX_ABI_MAJOR && budget->flags == 0);
  CHECK(budget->lambda > 0.0 && budget->lambda < 1.0);
  ++*requests;
  uint64_t state = budget->seed;
  for (int64_t kept = 0; kept < budget->samples;) {
    const double radius = sqrt(-budget->thermal * log(uniform(&state)));
    const double angle = 6.283185307179586 * uniform(&state);
    const double q[2] = {radius * cos(angle), radius * sin(angle)};
    const double excess = 0.5 * (q[0] * q[0] * q[0] * q[0] + q[1] * q[1] * q[1] * q[1]);
    if (uniform(&state) > exp(-budget->lambda * excess / budget->thermal))
      continue;
    const double position[3] = {point[0], point[1] + q[0], point[2] + q[1]};
    const rgflux_hyperplane_observation_t observation = {0.0, position, NULL, excess};
    const int32_t status = emit(emit_context, &observation);
    if (status != RGFLUX_OK)
      return status;
    ++kept;
  }
  return RGFLUX_OK;
}

/* Integral of exp(-(q^2 + c q^4) / kT) by the trapezoid rule, which converges
 * faster than any power of the spacing for this integrand. */
static double partition(double c, double thermal) {
  double sum = 0.0;
  for (int i = -4000; i <= 4000; ++i) {
    const double q = 2e-3 * (double)i;
    sum += exp(-(q * q + c * q * q * q * q) / thermal);
  }
  return 2e-3 * sum;
}

static void hyperplane(void) {
  CHECK(strcmp(ops.thermodynamic_derivative_observable(), "potential.full_minus_harmonic") == 0);
  int64_t requests = 0;
  CHECK(ops.hyperplane_sampler_create(&requests, NULL) == NULL);
  RgfluxHyperplaneSampler *sampler = ops.hyperplane_sampler_create(&requests, quartic);
  CHECK(sampler != NULL);
  rgflux_hyperplane_ti_config_t config;
  memset(&config, 0, sizeof config);
  config.version = version;
  config.thermal = 0.5;
  config.nodes = 6;
  config.stride = 1;
  config.samples = 4000;
  config.blocks = 10;
  config.seed = 5;
  const double point[3] = {0.0, 0.0, 0.0}, normal[3] = {2.0, 0.0, 0.0};
  rgflux_hyperplane_ti_result_t out;
  CHECK(ops.hyperplane_thermodynamic_integration(NULL, point, normal, 3, &config, &out) ==
        RGFLUX_NULL_SESSION);
  config.version.major += 1;
  CHECK(ops.hyperplane_thermodynamic_integration(sampler, point, normal, 3, &config, &out) ==
        RGFLUX_ABI_MISMATCH);
  config.version.major -= 1;
  CHECK(requests == 0);
  expect_ok(ops.hyperplane_thermodynamic_integration(sampler, point, normal, 3, &config, &out));
  const double exact =
      -2.0 * config.thermal * log(partition(0.5, config.thermal) / partition(0.0, config.thermal));
  printf("lambda integration %.6f +- %.6f, exact %.6f\n", out.free_energy, out.error, exact);
  CHECK(out.error > 0.0 && fabs(out.free_energy - exact) < 4.0 * out.error);
  CHECK(requests == 6 && out.evaluations == 24000);
  ops.hyperplane_sampler_free(sampler);
  ops.hyperplane_sampler_free(NULL);
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : getenv("RGFLUX_LIBRARY");
  if (path == NULL) {
    fprintf(stderr, "usage: %s LIBRARY\n", argv[0]);
    return 2;
  }
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (library == NULL) {
    fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  LOAD(abi_stamp, "rgflux_abi_stamp");
  LOAD(abi_compatible, "rgflux_abi_compatible");
  LOAD(ops_get, "rgflux_ops_get");
  negotiate();
  printf("library version %s\n", ops.version());
  check_table(library);
  check_stamps();
  pafi();
  ohtst();
  bennett_chandler();
  hyperplane();
  puts("RGFLUX_ABI_HOST_OK");
  return 0;
}
