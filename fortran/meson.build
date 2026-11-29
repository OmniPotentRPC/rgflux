rgflux_fortran_lib = static_library(
    'rgflux_fortran',
    files('rgflux.f90'),
    include_directories: rgflux_inc,
)

rgflux_fortran_dep = declare_dependency(
    link_with: rgflux_fortran_lib,
    version: meson.project_version(),
)
meson.override_dependency('rgflux-fortran', rgflux_fortran_dep)

# The tests call into the C library, which cargo builds. They exist only
# when the caller says where it is.
capi_libdir = get_option('capi_libdir')
if capi_libdir != ''
    fc = meson.get_compiler('fortran')
    rgflux_capi = fc.find_library('rgflux', dirs: capi_libdir, required: true)
    test_dir = '..' / 'tests' / 'fortran'

    rgflux_fortran_test_support = static_library(
        'rgflux_fortran_test_support',
        files(test_dir / 'support.f90'),
        link_with: rgflux_fortran_lib,
    )

    foreach name : ['test_pafi', 'test_ohtst', 'test_handles', 'test_callbacks']
        exe = executable(
            name,
            files(test_dir / name + '.f90'),
            link_with: [rgflux_fortran_test_support, rgflux_fortran_lib],
            dependencies: rgflux_capi,
            build_rpath: capi_libdir,
        )
        test(name, exe, timeout: 900)
    endforeach

    # `b = a` on a handle ends in `error stop 17`. ci/fortran_abi.sh runs
    # these two and compares the exit code.
    foreach name : ['test_assign', 'test_assign_only']
        executable(
            name,
            files(test_dir / name + '.f90'),
            link_with: rgflux_fortran_lib,
            dependencies: rgflux_capi,
            build_rpath: capi_libdir,
        )
    endforeach
endif
