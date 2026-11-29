program test_handles
  use, intrinsic :: iso_c_binding
  use rgflux
  use rgflux_fortran_test_support
  implicit none

  call check_create_status()
  call check_moves()
  call check_trampoline_shape()
  write(*, '(a)') 'PASS handles'

contains

  subroutine check_create_status()
    type(rgflux_pafi_config_t) :: pafi_cfg
    type(rgflux_ohtst_config_t) :: ohtst_cfg
    type(pafi_handle) :: pafi
    type(ohtst_handle) :: ohtst
    real(c_double) :: frames(2), plane(2), normal(2)
    integer(c_int) :: status
    frames = [-1.0_c_double, 1.0_c_double]
    plane = 0.0_c_double
    normal = [1.0_c_double, 0.0_c_double]

    call init_pafi_config(pafi_cfg)
    pafi_cfg%version%major = 3_c_int32_t
    status = pafi%create(pafi_cfg, 2_c_int64_t, 1_c_int64_t, frames)
    call check_i64("pafi major", status, RGFLUX_ABI_MISMATCH)
    call init_pafi_config(pafi_cfg)
    status = pafi%create(pafi_cfg, 1_c_int64_t, 1_c_int64_t, frames)
    call check_i64("pafi shape", status, RGFLUX_SHAPE)

    call init_ohtst_config(ohtst_cfg)
    ohtst_cfg%version%major = 0_c_int32_t
    status = ohtst%create(ohtst_cfg, 2_c_int64_t, plane, normal)
    call check_i64("ohtst major", status, RGFLUX_ABI_MISMATCH)
    call init_ohtst_config(ohtst_cfg)
    status = ohtst%create(ohtst_cfg, 0_c_int64_t, plane, normal)
    call check_i64("ohtst shape", status, RGFLUX_SHAPE)
  end subroutine check_create_status

  subroutine check_moves()
    call move_pafi()
    call move_ohtst()
  end subroutine check_moves

  subroutine move_pafi()
    type(pafi_handle) :: src, dest
    type(rgflux_pafi_config_t) :: config
    type(rgflux_pafi_result_t) :: result
    real(c_double) :: frames(2)
    integer(c_int) :: status
    frames = [-1.0_c_double, 1.0_c_double]
    call init_pafi_config(config)
    status = src%create(config, 2_c_int64_t, 1_c_int64_t, frames)
    call check_status("move pafi create", status)
    call dest%move_from(src)
    status = src%result(result)
    call check_i64("pafi source", status, RGFLUX_NULL_SESSION)
    status = dest%result(result)
    call check_i64("pafi dest", status, RGFLUX_NO_EVALUATION)
  end subroutine move_pafi

  subroutine move_ohtst()
    type(ohtst_handle) :: src, dest
    type(rgflux_ohtst_config_t) :: config
    type(rgflux_ohtst_result_t) :: result
    real(c_double) :: point(2), normal(2)
    integer(c_int) :: status
    point = 0.0_c_double
    normal = [1.0_c_double, 0.0_c_double]
    call init_ohtst_config(config)
    status = src%create(config, 2_c_int64_t, point, normal)
    call check_status("move ohtst create", status)
    call dest%move_from(src)
    status = src%result(result)
    call check_i64("ohtst source", status, RGFLUX_NULL_SESSION)
    status = dest%result(result)
    call check_i64("ohtst dest", status, RGFLUX_NO_EVALUATION)
  end subroutine move_ohtst

  subroutine check_trampoline_shape()
    interface
      integer(c_int) function rgflux_fortran_point_trampoline(user, n_dof, position, energy, gradient) &
          bind(C) result(status)
        import :: c_int, c_ptr, c_int64_t, c_double
        type(c_ptr), value :: user
        integer(c_int64_t), value :: n_dof
        type(c_ptr), value :: position
        real(c_double), intent(out) :: energy
        type(c_ptr), value :: gradient
      end function rgflux_fortran_point_trampoline
    end interface
    real(c_double) :: energy
    integer(c_int) :: status
    energy = 1.0_c_double
    status = rgflux_fortran_point_trampoline(c_null_ptr, 2_c_int64_t ** 31, c_null_ptr, energy, c_null_ptr)
    call check_i64("point shape", status, RGFLUX_SHAPE)
  end subroutine check_trampoline_shape

end program test_handles
