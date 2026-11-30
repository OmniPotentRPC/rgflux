project(
    'rgflux',
    # [[[cog import rgflux_version as v; cog.outl(f"    version: '{v.VERSION}',")]]]
    version: '0.3.0',
    # [[[end]]]
    license: 'MIT',
    meson_version: '>=0.63.0',
)

# The Fortran bindings only. The runtime is the Rust cdylib, built with
# `cargo rustc --lib --features capi --crate-type cdylib`; hosts link it
# themselves. ci/fortran_abi.sh keeps the version above equal to
# Cargo.toml's.

rgflux_inc = include_directories('include')

fortran_opt = get_option('fortran')
if fortran_opt.enabled()
    add_languages('fortran', native: false, required: true)
    subdir('fortran')
endif
