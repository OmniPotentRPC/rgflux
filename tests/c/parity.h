/* What the parity programs share: one library loaded by path and its entry
 * points resolved by name under a prefix. The driver runs a program on
 * librgflux and on a librgsaddle and compares the two outputs. Doubles are
 * printed with 17 significant digits, which identify a double. */
#ifndef RGFLUX_PARITY_H
#define RGFLUX_PARITY_H
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint32_t major, minor;
} version_t;
typedef int32_t (*point_fn)(void *, int64_t, const double *, double *, double *);

static void *library;
static const char *prefix;

/* Entry point `<prefix>_<suffix>`. The driver looks for "dlsym" in the
 * message to tell a library without the method from a failure. */
static void *entry(const char *suffix) {
  char name[96];
  snprintf(name, sizeof name, "%s_%s", prefix, suffix);
  void *found = dlsym(library, name);
  if (!found) {
    fprintf(stderr, "dlsym %s\n", name);
    exit(1);
  }
  return found;
}

/* A function pointer through an object pointer, as dlsym returns it. */
#define LOAD(slot, suffix)               \
  do {                                   \
    void *entry_ = entry(suffix);        \
    memcpy(&(slot), &entry_, sizeof entry_); \
  } while (0)

/* The version a config of this library carries. The stamp of each library
 * starts with its major and minor and is far shorter than the buffer. */
static version_t open_library(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s LIB PREFIX\n", argv[0]);
    exit(2);
  }
  library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    fprintf(stderr, "dlopen: %s\n", dlerror());
    exit(1);
  }
  prefix = argv[2];
  int32_t (*abi_stamp)(void *);
  LOAD(abi_stamp, "abi_stamp");
  uint64_t stamp[512] = {0};
  version_t version;
  if (abi_stamp(stamp)) {
    fprintf(stderr, "%s_abi_stamp failed\n", prefix);
    exit(1);
  }
  memcpy(&version, stamp, sizeof version);
  return version;
}

static void expect_ok(int32_t status, const char *what) {
  if (status) {
    fprintf(stderr, "%s_%s: status %d\n", prefix, what, (int)status);
    exit(1);
  }
}
#endif
