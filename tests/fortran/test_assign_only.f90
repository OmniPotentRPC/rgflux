program test_assign_only
  implicit none

  character(len=32) :: which
  if (command_argument_count() /= 1) then
    write(*, '(a)') 'FAIL usage: test_assign_only pafi|ohtst'
    stop 2
  end if
  call get_command_argument(1, which)
  select case (trim(which))
  case ('pafi')
    call assign_pafi_only()
  case ('ohtst')
    call assign_ohtst_only()
  case default
    write(*, '(a)') 'FAIL unknown handle'
    stop 2
  end select
  write(*, '(a)') 'FAIL assignment returned'
  stop 3

contains

  subroutine assign_pafi_only()
    use rgflux, only: pafi_handle
    type(pafi_handle) :: a, b
    b = a
  end subroutine assign_pafi_only

  subroutine assign_ohtst_only()
    use rgflux, only: ohtst_handle
    type(ohtst_handle) :: a, b
    b = a
  end subroutine assign_ohtst_only

end program test_assign_only
