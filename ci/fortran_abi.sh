#!/usr/bin/env bash
# Build the Fortran bindings and run their tests.
# gfortran is required and is run with -fcheck=all.
# flang-20 and ifx are used when they are on PATH. They compile the
# module from source; neither can read a gfortran .mod.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
build_dir="$work/meson-fortran"

cd "$root"

if ! command -v gfortran >/dev/null 2>&1; then
  echo "missing gfortran" >&2
  exit 1
fi

cargo_version="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)"
meson_version="$(sed -n "s/^    version: '\(.*\)',$/\1/p" meson.build | head -n 1)"
if [[ -z "$cargo_version" || "$cargo_version" != "$meson_version" ]]; then
  echo "meson.build version '$meson_version' is not Cargo.toml's '$cargo_version'" >&2
  exit 1
fi

cargo rustc --lib --locked --features capi --crate-type cdylib
lib_dir="${CARGO_TARGET_DIR:-$root/target}/debug"
if [[ ! -f "$lib_dir/librgflux.so" && ! -f "$lib_dir/librgflux.dylib" ]]; then
  echo "cargo did not write librgflux under $lib_dir" >&2
  exit 1
fi

export FFLAGS="${FFLAGS:--std=f2008 -Wall -Wextra -fcheck=all}"
meson setup "$build_dir" -Dfortran=enabled -Dcapi_libdir="$lib_dir" --werror
meson compile -C "$build_dir"
meson test -C "$build_dir" --print-errorlogs

pass=4
fail=0

run_assign() {
  local fc="$1"
  local exe="$2"
  local kind rc
  for kind in pafi ohtst; do
    set +e
    "$exe" "$kind"
    rc=$?
    set -e
    if [[ "$rc" -eq 17 ]]; then
      pass=$((pass + 1))
    else
      echo "FAIL $fc assign $kind rc=$rc" >&2
      fail=$((fail + 1))
    fi
  done
}

compile_and_run() {
  local fc="$1"
  local name="$2"
  shift 2
  local exe="$work/${name}.${fc##*/}.x"
  "$fc" "$@" -o "$exe"
  if "$exe"; then
    pass=$((pass + 1))
  else
    echo "FAIL $fc $name" >&2
    fail=$((fail + 1))
  fi
}

link_runtime() {
  printf '%s\n' -L"$lib_dir" -lrgflux -Wl,-rpath,"$lib_dir"
}

run_assign gfortran "$build_dir/fortran/test_assign"
run_assign gfortran "$build_dir/fortran/test_assign_only"

test_dir="$root/tests/fortran"
declare -a tests=(
  test_pafi
  test_ohtst
  test_handles
  test_callbacks
)

# Every runnable program of the how-to, compiled from the module source.
mkdir -p "$work/doc-examples" "$work/doc-mods"
python3 - "$root/docs/orgmode/howto/fortran.org" "$work/doc-examples" <<'PY'
import pathlib, re, sys

doc = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out_dir = pathlib.Path(sys.argv[2])
count = 0
for block in re.findall(r"#\+begin_src fortran\n(.*?)#\+end_src", doc, flags=re.S):
    m = re.search(r"(?m)^\s*end\s+program\s+([A-Za-z0-9_]+)\s*$", block)
    if m:
        (out_dir / f"{m.group(1)}.f90").write_text(block, encoding="utf-8")
        count += 1
if count == 0:
    raise SystemExit("no runnable Fortran program found in howto/fortran.org")
PY
for doc_src in "$work/doc-examples"/*.f90; do
  doc_name="$(basename "$doc_src" .f90)"
  # shellcheck disable=SC2046
  compile_and_run gfortran "doc_${doc_name}" \
    -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/doc-mods" \
    "$root/fortran/rgflux.f90" "$doc_src" \
    $(link_runtime)
done

abi_minor="$(
  sed -n 's/^#define RGFLUX_ABI_MINOR \([0-9][0-9]*\)u$/\1/p' include/rgflux.h
)"
if [[ -z "${abi_minor}" ]]; then
  echo "include/rgflux.h does not define RGFLUX_ABI_MINOR" >&2
  exit 1
fi

# The module constants and the linked library agree with the header.
cat >"$work/smoke.f90" <<SMOKE
program smoke
  use, intrinsic :: iso_c_binding
  use rgflux
  implicit none
  type(rgflux_version_t) :: version
  integer(c_int) :: status
  status = abi_stamp(version)
  if (status /= RGFLUX_OK) stop 1
  if (version%major /= 1 .or. version%minor /= ${abi_minor}) stop 2
  if (RGFLUX_ABI_MINOR /= ${abi_minor}) stop 3
end program smoke
SMOKE
mkdir -p "$work/smoke-mods"
# shellcheck disable=SC2046
compile_and_run gfortran smoke \
  -std=f2008 -Wall -Wextra -Werror -fcheck=all \
  -J"$work/smoke-mods" \
  "$root/fortran/rgflux.f90" "$work/smoke.f90" \
  $(link_runtime)

if command -v flang-20 >/dev/null 2>&1; then
  mkdir -p "$work/flang-mods"
  for name in "${tests[@]}"; do
    # shellcheck disable=SC2046
    compile_and_run flang-20 "$name" \
      -std=f2018 \
      -module-dir "$work/flang-mods" \
      "$root/fortran/rgflux.f90" \
      "$test_dir/support.f90" "$test_dir/$name.f90" \
      $(link_runtime)
  done
  for name in test_assign test_assign_only; do
    # shellcheck disable=SC2046
    flang-20 -std=f2018 \
      -module-dir "$work/flang-mods" \
      "$root/fortran/rgflux.f90" \
      "$test_dir/$name.f90" \
      $(link_runtime) \
      -o "$work/$name.flang-20.x"
    run_assign flang-20 "$work/$name.flang-20.x"
  done
fi

if command -v ifx >/dev/null 2>&1; then
  mkdir -p "$work/ifx-mods"
  for name in "${tests[@]}"; do
    # shellcheck disable=SC2046
    compile_and_run ifx "$name" \
      -stand f18 \
      -module "$work/ifx-mods" \
      "$root/fortran/rgflux.f90" \
      "$test_dir/support.f90" "$test_dir/$name.f90" \
      $(link_runtime)
  done
  for name in test_assign test_assign_only; do
    # shellcheck disable=SC2046
    ifx -stand f18 \
      -module "$work/ifx-mods" \
      "$root/fortran/rgflux.f90" \
      "$test_dir/$name.f90" \
      $(link_runtime) \
      -o "$work/$name.ifx.x"
    run_assign ifx "$work/$name.ifx.x"
  done
fi

echo "fortran-tests passed=$pass failed=$fail"
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
