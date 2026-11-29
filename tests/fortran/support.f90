module rgflux_fortran_test_support
  use, intrinsic :: iso_c_binding
  use rgflux
  implicit none
  private

  public :: pafi_along_x_surface, pafi_widening_surface, ohtst_quadratic_surface, &
    close_enough, check_status, check_i64

contains

  recursive integer(c_int) function pafi_along_x_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    integer :: i
    real(c_double) :: x
    if (c_associated(user)) continue
    if (n_dof < 1_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    x = position(1)
    energy = (1.0_c_double - x * x) * (1.0_c_double - x * x)
    do i = 1, int(n_dof, kind=kind(0))
      gradient(i) = 0.0_c_double
    end do
    gradient(1) = -4.0_c_double * x * (1.0_c_double - x * x)
    status = RGFLUX_OK
  end function pafi_along_x_surface

  recursive integer(c_int) function pafi_widening_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    real(c_double) :: x, y, well, stiffness
    if (c_associated(user)) continue
    if (n_dof /= 2_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    x = position(1)
    y = position(2)
    well = (1.0_c_double - x * x) * (1.0_c_double - x * x)
    stiffness = 1.5_c_double + 0.5_c_double * x
    energy = well + 0.5_c_double * stiffness * y * y
    gradient(1) = -4.0_c_double * x * (1.0_c_double - x * x) + 0.25_c_double * y * y
    gradient(2) = stiffness * y
    status = RGFLUX_OK
  end function pafi_widening_surface

  recursive integer(c_int) function ohtst_quadratic_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    if (c_associated(user)) continue
    if (n_dof /= 2_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    energy = 0.5_c_double * (-position(1) * position(1) + 4.0_c_double * position(2) * position(2))
    gradient(1) = -position(1)
    gradient(2) = 4.0_c_double * position(2)
    status = RGFLUX_OK
  end function ohtst_quadratic_surface

  logical function close_enough(a, b, scale) result(ok)
    real(c_double), value, intent(in) :: a, b, scale
    real(c_double) :: tol
    tol = scale * sqrt(epsilon(1.0_c_double))
    ok = abs(a - b) <= tol * max(1.0_c_double, abs(a), abs(b))
  end function close_enough

  subroutine check_status(label, status)
    character(len=*), intent(in) :: label
    integer(c_int), value, intent(in) :: status
    if (status /= RGFLUX_OK) then
      write(*, '(a,1x,a,1x,i0,1x,a)') 'FAIL', trim(label), status, trim(status_name(status))
      stop 1
    end if
  end subroutine check_status

  subroutine check_i64(label, got, expect)
    character(len=*), intent(in) :: label
    integer(c_int), value, intent(in) :: got
    integer(c_int), value, intent(in) :: expect
    if (got /= expect) then
      write(*, '(a,1x,a,1x,i0,1x,a,1x,i0,1x,a)') 'FAIL', trim(label), got, &
        'expected', expect, trim(status_name(got))
      stop 1
    end if
  end subroutine check_i64

end module rgflux_fortran_test_support
