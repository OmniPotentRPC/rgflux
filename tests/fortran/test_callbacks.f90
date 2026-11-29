module rgflux_fortran_callback_fixtures
  use, intrinsic :: iso_c_binding
  use rgflux
  implicit none
  private

  integer(c_int64_t), parameter, public :: POINT_CTX_MAGIC = 7042002_c_int64_t
  integer(c_int64_t), parameter, public :: OUTER_CTX_MAGIC = 7042003_c_int64_t

  type, public :: point_ctx
    integer(c_int64_t) :: magic = 0_c_int64_t
    type(c_ptr) :: self_ptr = c_null_ptr
    real(c_double) :: scale = 1.0_c_double
    real(c_double) :: shift = 0.0_c_double
  end type point_ctx

  public :: scaled_pafi_surface, scaled_ohtst_surface, &
    null_user_point_surface, c_scaled_point_surface, &
    c_null_user_point_surface, nested_outer_pafi_surface, &
    nested_outer_ohtst_surface

contains

  recursive integer(c_int) function scaled_pafi_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    type(point_ctx), pointer :: ctx
    real(c_double) :: u
    integer :: i
    if (.not. c_associated(user) .or. n_dof < 1_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, ctx)
    if (ctx%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, ctx%self_ptr)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    u = position(1) - ctx%shift
    energy = ctx%scale * (1.0_c_double - u * u) ** 2
    do i = 1, int(n_dof, kind=kind(0))
      gradient(i) = 0.0_c_double
    end do
    gradient(1) = -4.0_c_double * ctx%scale * u * (1.0_c_double - u * u)
    status = RGFLUX_OK
  end function scaled_pafi_surface

  recursive integer(c_int) function scaled_ohtst_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    type(point_ctx), pointer :: ctx
    real(c_double) :: dx, y
    if (.not. c_associated(user) .or. n_dof /= 2_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, ctx)
    if (ctx%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, ctx%self_ptr)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    dx = position(1) - ctx%shift
    y = position(2)
    energy = 0.5_c_double * (-ctx%scale * dx * dx + 4.0_c_double * y * y)
    gradient(1) = -ctx%scale * dx
    gradient(2) = 4.0_c_double * y
    status = RGFLUX_OK
  end function scaled_ohtst_surface

  recursive integer(c_int) function null_user_point_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    real(c_double) :: x
    if (c_associated(user)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    if (n_dof == 1_c_int64_t) then
      x = position(1)
      energy = (1.0_c_double - x * x) ** 2
      gradient(1) = -4.0_c_double * x * (1.0_c_double - x * x)
      status = RGFLUX_OK
    else if (n_dof == 2_c_int64_t) then
      energy = 0.5_c_double * (-position(1) ** 2 + 4.0_c_double * position(2) ** 2)
      gradient(1) = -position(1)
      gradient(2) = 4.0_c_double * position(2)
      status = RGFLUX_OK
    else
      status = RGFLUX_INVALID_PARAMETER
    end if
  end function null_user_point_surface

  recursive integer(c_int) function c_scaled_point_surface(user, n_dof, pos_ptr, energy, grad_ptr) &
      bind(C) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    type(c_ptr), value :: pos_ptr
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: grad_ptr
    type(point_ctx), pointer :: ctx
    real(c_double), pointer :: pos(:), grad(:)
    real(c_double) :: u
    energy = 0.0_c_double
    if (.not. c_associated(user) .or. n_dof < 1_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, ctx)
    if (ctx%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, ctx%self_ptr)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(pos_ptr, pos, [int(n_dof, kind=kind(0))])
    call c_f_pointer(grad_ptr, grad, [int(n_dof, kind=kind(0))])
    if (n_dof == 1_c_int64_t) then
      u = pos(1) - ctx%shift
      energy = ctx%scale * (1.0_c_double - u * u) ** 2
      grad(1) = -4.0_c_double * ctx%scale * u * (1.0_c_double - u * u)
      status = RGFLUX_OK
    else if (n_dof == 2_c_int64_t) then
      u = pos(1) - ctx%shift
      energy = 0.5_c_double * (-ctx%scale * u * u + 4.0_c_double * pos(2) * pos(2))
      grad(1) = -ctx%scale * u
      grad(2) = 4.0_c_double * pos(2)
      status = RGFLUX_OK
    else
      status = RGFLUX_INVALID_PARAMETER
    end if
  end function c_scaled_point_surface

  recursive integer(c_int) function c_null_user_point_surface(user, n_dof, pos_ptr, energy, grad_ptr) &
      bind(C) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    type(c_ptr), value :: pos_ptr
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: grad_ptr
    real(c_double), pointer :: pos(:), grad(:)
    real(c_double) :: x
    energy = 0.0_c_double
    if (c_associated(user) .or. n_dof < 1_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(pos_ptr, pos, [int(n_dof, kind=kind(0))])
    call c_f_pointer(grad_ptr, grad, [int(n_dof, kind=kind(0))])
    if (n_dof == 1_c_int64_t) then
      x = pos(1)
      energy = (1.0_c_double - x * x) ** 2
      grad(1) = -4.0_c_double * x * (1.0_c_double - x * x)
      status = RGFLUX_OK
    else if (n_dof == 2_c_int64_t) then
      energy = 0.5_c_double * (-pos(1) * pos(1) + 4.0_c_double * pos(2) * pos(2))
      grad(1) = -pos(1)
      grad(2) = 4.0_c_double * pos(2)
      status = RGFLUX_OK
    else
      status = RGFLUX_INVALID_PARAMETER
    end if
  end function c_null_user_point_surface

  recursive integer(c_int) function nested_outer_pafi_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    type(point_ctx), pointer :: outer
    type(point_ctx), target :: inner_ctx
    type(rgflux_pafi_config_t) :: icfg
    type(rgflux_pafi_result_t) :: ires
    type(pafi_handle) :: inner
    procedure(point_surface_proc), pointer :: icb
    real(c_double) :: iframes(21), u
    integer(c_int) :: st
    integer :: k

    if (.not. c_associated(user) .or. n_dof /= 1_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, outer)
    if (outer%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, outer%self_ptr)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if

    inner_ctx%magic = POINT_CTX_MAGIC
    inner_ctx%self_ptr = c_loc(inner_ctx)
    inner_ctx%scale = 1.75_c_double
    inner_ctx%shift = -0.2_c_double
    do k = 1, 21
      iframes(k) = inner_ctx%shift - 1.0_c_double + 2.0_c_double * real(k - 1, c_double) / 20.0_c_double
    end do
    call init_pafi_config(icfg)
    icfg%thermal = 0.02_c_double
    icfg%time_step = 0.01_c_double
    icfg%thermalize = 1_c_int64_t
    icfg%stride = 1_c_int64_t
    icfg%samples = 4_c_int64_t
    icfg%blocks = 2_c_int64_t
    icfg%seed = 5_c_int64_t
    icfg%fix_com = 0_c_int32_t
    icfg%retain = 1_c_int64_t
    icfg%max_rounds = 1_c_int64_t
    st = inner%create(icfg, 21_c_int64_t, 1_c_int64_t, iframes)
    if (st /= RGFLUX_OK) then
      status = st
      return
    end if
    icb => scaled_pafi_surface
    st = inner%run(icb, c_loc(inner_ctx))
    if (st /= RGFLUX_OK) then
      status = st
      return
    end if
    st = inner%result(ires)
    if (st /= RGFLUX_OK .or. ires%evaluations < 1_c_int64_t) then
      status = RGFLUX_SURFACE_FAILED
      return
    end if
    if (abs(ires%barrier - inner_ctx%scale) > 5.0e-2_c_double) then
      status = RGFLUX_SURFACE_FAILED
      return
    end if

    if (outer%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, outer%self_ptr)) then
      status = RGFLUX_SURFACE_FAILED
      return
    end if
    u = position(1) - outer%shift
    energy = outer%scale * (1.0_c_double - u * u) ** 2
    gradient(1) = -4.0_c_double * outer%scale * u * (1.0_c_double - u * u)
    status = RGFLUX_OK
  end function nested_outer_pafi_surface

  recursive integer(c_int) function nested_outer_ohtst_surface(user, n_dof, position, energy, gradient) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: position(*)
    real(c_double), intent(inout) :: energy
    real(c_double), intent(inout) :: gradient(*)
    type(point_ctx), pointer :: outer
    type(point_ctx), target :: inner_ctx
    type(rgflux_ohtst_config_t) :: icfg
    type(rgflux_ohtst_result_t) :: ires
    type(ohtst_handle) :: inner
    procedure(point_surface_proc), pointer :: icb
    real(c_double) :: pt(2), nrm(2), dx, y
    integer(c_int) :: st

    if (.not. c_associated(user) .or. n_dof /= 2_c_int64_t) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, outer)
    if (outer%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, outer%self_ptr)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if

    inner_ctx%magic = POINT_CTX_MAGIC
    inner_ctx%self_ptr = c_loc(inner_ctx)
    inner_ctx%scale = 2.25_c_double
    inner_ctx%shift = -0.1_c_double
    pt = [-0.1_c_double, 0.0_c_double]
    nrm = [1.0_c_double, 0.0_c_double]
    call init_ohtst_config(icfg)
    icfg%thermal = 0.5_c_double
    icfg%sample_burn_in = 2_c_int64_t
    icfg%sample_stride = 1_c_int64_t
    icfg%sample_records = 4_c_int64_t
    icfg%sample_blocks = 2_c_int64_t
    icfg%sample_retain = 2_c_int64_t
    icfg%shooting_steps = 4_c_int64_t
    icfg%shooting_check_every = 2_c_int64_t
    icfg%shooting_shots = 4_c_int64_t
    icfg%shooting_blocks = 2_c_int64_t
    st = inner%create(icfg, 2_c_int64_t, pt, nrm)
    if (st /= RGFLUX_OK) then
      status = st
      return
    end if
    icb => scaled_ohtst_surface
    st = inner%run(icb, c_loc(inner_ctx))
    if (st /= RGFLUX_OK) then
      status = st
      return
    end if
    st = inner%result(ires)
    if (st /= RGFLUX_OK .or. ires%evaluations < 1_c_int64_t) then
      status = RGFLUX_SURFACE_FAILED
      return
    end if

    if (outer%magic /= POINT_CTX_MAGIC .or. .not. c_associated(user, outer%self_ptr)) then
      status = RGFLUX_SURFACE_FAILED
      return
    end if
    dx = position(1) - outer%shift
    y = position(2)
    energy = 0.5_c_double * (-outer%scale * dx * dx + 4.0_c_double * y * y)
    gradient(1) = -outer%scale * dx
    gradient(2) = 4.0_c_double * y
    status = RGFLUX_OK
  end function nested_outer_ohtst_surface

end module rgflux_fortran_callback_fixtures

module rgflux_fortran_callback_forwarders
  use, intrinsic :: iso_c_binding
  use rgflux
  implicit none
  private

  public :: forward_pafi_run_c, forward_ohtst_run_c

contains

  subroutine forward_pafi_run_c(session, surface, status, user)
    type(pafi_handle), intent(inout) :: session
    type(c_funptr), value :: surface
    integer(c_int), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    status = session%run_c(surface, user)
  end subroutine forward_pafi_run_c

  subroutine forward_ohtst_run_c(session, surface, status, user)
    type(ohtst_handle), intent(inout) :: session
    type(c_funptr), value :: surface
    integer(c_int), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    status = session%run_c(surface, user)
  end subroutine forward_ohtst_run_c

end module rgflux_fortran_callback_forwarders

program test_callbacks
  use, intrinsic :: iso_c_binding
  use rgflux
  use rgflux_fortran_test_support, only: check_status
  use rgflux_fortran_callback_fixtures
  use rgflux_fortran_callback_forwarders
  implicit none

  call check_pafi_user_forwarding()
  call check_ohtst_user_forwarding()
  call check_forwarded_c_user()
  call check_nested_point_reentrancy()
  write(*, '(a)') 'PASS callbacks and re-entrancy'

contains

  subroutine check_pafi_user_forwarding()
    integer, parameter :: n_frames = 21
    type(point_ctx), target :: ctx, c_ctx
    type(rgflux_pafi_config_t) :: config
    type(rgflux_pafi_result_t) :: result
    type(pafi_handle) :: session, omitted, raw_c, raw_c_omitted
    real(c_double) :: frames(n_frames), zero_frames(n_frames)
    procedure(point_surface_proc), pointer :: cb, null_cb
    integer(c_int) :: status
    integer :: i

    ctx%magic = POINT_CTX_MAGIC
    ctx%self_ptr = c_loc(ctx)
    ctx%scale = 2.5_c_double
    ctx%shift = 0.25_c_double

    do i = 1, n_frames
      zero_frames(i) = -1.0_c_double + 2.0_c_double * real(i - 1, c_double) / real(n_frames - 1, c_double)
      frames(i) = zero_frames(i) + ctx%shift
    end do

    call init_pafi_config(config)
    config%thermal = 0.02_c_double
    config%mobility = 1.0_c_double
    config%time_step = 0.01_c_double
    config%thermalize = 5_c_int64_t
    config%stride = 1_c_int64_t
    config%samples = 60_c_int64_t
    config%blocks = 2_c_int64_t
    config%seed = 7_c_int64_t
    config%fix_com = 0_c_int32_t
    config%retain = 1_c_int64_t
    config%target_error = 0.0_c_double
    config%max_rounds = 1_c_int64_t

    status = session%create(config, int(n_frames, c_int64_t), 1_c_int64_t, frames)
    call check_status("create pafi user", status)
    cb => scaled_pafi_surface
    status = session%run(cb, c_loc(ctx))
    call check_status("pafi user run", status)
    status = session%result(result)
    call check_status("pafi user result", status)
    if (abs(result%barrier - ctx%scale) > 5.0e-2_c_double) then
      write(*, '(a,1x,f12.6,1x,f12.6)') 'FAIL pafi user barrier', result%barrier, ctx%scale
      stop 4
    end if

    status = omitted%create(config, int(n_frames, c_int64_t), 1_c_int64_t, zero_frames)
    call check_status("create pafi omitted user", status)
    null_cb => null_user_point_surface
    status = omitted%run(null_cb)
    call check_status("pafi omitted user run", status)

    c_ctx%magic = POINT_CTX_MAGIC
    c_ctx%self_ptr = c_loc(c_ctx)
    c_ctx%scale = 3.25_c_double
    c_ctx%shift = ctx%shift
    status = raw_c%create(config, int(n_frames, c_int64_t), 1_c_int64_t, frames)
    call check_status("create pafi run_c user", status)
    status = raw_c%run_c(c_funloc(c_scaled_point_surface), c_loc(c_ctx))
    call check_status("pafi run_c user", status)
    status = raw_c%result(result)
    call check_status("pafi run_c result", status)
    if (abs(result%barrier - c_ctx%scale) > 5.0e-2_c_double) stop 4

    status = raw_c_omitted%create(config, int(n_frames, c_int64_t), 1_c_int64_t, zero_frames)
    call check_status("create pafi run_c omitted user", status)
    status = raw_c_omitted%run_c(c_funloc(c_null_user_point_surface))
    call check_status("pafi run_c omitted user", status)
    status = raw_c_omitted%result(result)
    call check_status("pafi run_c omitted result", status)
    if (abs(result%barrier - 1.0_c_double) > 5.0_c_double / 100.0_c_double) stop 4
  end subroutine check_pafi_user_forwarding

  subroutine check_ohtst_user_forwarding()
    type(point_ctx), target :: ctx, c_ctx
    type(rgflux_ohtst_config_t) :: config
    type(rgflux_ohtst_result_t) :: result
    type(ohtst_handle) :: session, omitted, raw_c, raw_c_omitted
    real(c_double) :: point(2), zero_point(2), normal(2)
    real(c_double) :: omega_b, eta, kramers, margin
    procedure(point_surface_proc), pointer :: cb, null_cb
    integer(c_int) :: status

    ctx%magic = POINT_CTX_MAGIC
    ctx%self_ptr = c_loc(ctx)
    ctx%scale = 2.25_c_double
    ctx%shift = 0.30_c_double

    point = [ctx%shift, 0.0_c_double]
    zero_point = [0.0_c_double, 0.0_c_double]
    normal = [1.0_c_double, 0.0_c_double]

    call init_ohtst_config(config)
    config%thermal = 0.5_c_double
    config%sample_time_step = 0.1_c_double
    config%sample_friction = 1.0_c_double
    config%sample_burn_in = 200_c_int64_t
    config%sample_stride = 4_c_int64_t
    config%sample_records = 600_c_int64_t
    config%sample_blocks = 12_c_int64_t
    config%sample_seed = 9_c_int64_t
    config%sample_retain = 256_c_int64_t
    config%shooting_friction = 1.5_c_double
    config%shooting_time_step = 0.05_c_double
    config%shooting_steps = 300_c_int64_t
    config%shooting_check_every = 30_c_int64_t
    config%shooting_commit = 0_c_int64_t
    config%shooting_shots = 2048_c_int64_t
    config%shooting_blocks = 16_c_int64_t
    config%shooting_seed = 17_c_int64_t

    status = session%create(config, 2_c_int64_t, point, normal)
    call check_status("create ohtst user", status)
    cb => scaled_ohtst_surface
    status = session%run(cb, c_loc(ctx))
    call check_status("ohtst user run", status)
    status = session%result(result)
    call check_status("ohtst user result", status)

    omega_b = sqrt(ctx%scale)
    eta = config%shooting_friction / (2.0_c_double * omega_b)
    kramers = sqrt(1.0_c_double + eta * eta) - eta
    margin = 4.0_c_double * result%error + epsilon(1.0_c_double)
    if (abs(result%kappa - kramers) > margin) then
      write(*, '(a,1x,f12.6,1x,f12.6,1x,f12.6)') 'FAIL ohtst user kappa', result%kappa, kramers, margin
      stop 5
    end if

    config%sample_burn_in = 10_c_int64_t
    config%sample_records = 32_c_int64_t
    config%sample_blocks = 4_c_int64_t
    config%sample_retain = 16_c_int64_t
    config%shooting_steps = 40_c_int64_t
    config%shooting_check_every = 10_c_int64_t
    config%shooting_shots = 64_c_int64_t
    config%shooting_blocks = 4_c_int64_t
    status = omitted%create(config, 2_c_int64_t, zero_point, normal)
    call check_status("create ohtst omitted user", status)
    null_cb => null_user_point_surface
    status = omitted%run(null_cb)
    call check_status("ohtst omitted user run", status)

    c_ctx%magic = POINT_CTX_MAGIC
    c_ctx%self_ptr = c_loc(c_ctx)
    c_ctx%scale = ctx%scale
    c_ctx%shift = ctx%shift
    status = raw_c%create(config, 2_c_int64_t, point, normal)
    call check_status("create ohtst run_c user", status)
    status = raw_c%run_c(c_funloc(c_scaled_point_surface), c_loc(c_ctx))
    call check_status("ohtst run_c user", status)

    status = raw_c_omitted%create(config, 2_c_int64_t, zero_point, normal)
    call check_status("create ohtst run_c omitted user", status)
    status = raw_c_omitted%run_c(c_funloc(c_null_user_point_surface))
    call check_status("ohtst run_c omitted user", status)
    status = raw_c_omitted%result(result)
    call check_status("ohtst run_c omitted result", status)
    if (result%evaluations < 1_c_int64_t) stop 5
  end subroutine check_ohtst_user_forwarding

  subroutine check_nested_point_reentrancy()
    integer, parameter :: n_frames = 21
    type(point_ctx), target :: pafi_outer, ohtst_outer
    type(rgflux_pafi_config_t) :: pcfg
    type(rgflux_pafi_result_t) :: pres
    type(pafi_handle) :: pafi
    type(rgflux_ohtst_config_t) :: ocfg
    type(rgflux_ohtst_result_t) :: ores
    type(ohtst_handle) :: ohtst
    real(c_double) :: frames(n_frames), pt(2), nrm(2)
    procedure(point_surface_proc), pointer :: pcb, ocb
    integer(c_int) :: status
    integer :: i

    pafi_outer%magic = POINT_CTX_MAGIC
    pafi_outer%self_ptr = c_loc(pafi_outer)
    pafi_outer%scale = 1.5_c_double
    pafi_outer%shift = 0.1_c_double
    do i = 1, n_frames
      frames(i) = pafi_outer%shift - 1.0_c_double + 2.0_c_double * real(i - 1, c_double) / real(n_frames - 1, c_double)
    end do
    call init_pafi_config(pcfg)
    pcfg%thermal = 0.02_c_double
    pcfg%time_step = 0.01_c_double
    pcfg%thermalize = 1_c_int64_t
    pcfg%stride = 1_c_int64_t
    pcfg%samples = 4_c_int64_t
    pcfg%blocks = 2_c_int64_t
    pcfg%seed = 11_c_int64_t
    pcfg%fix_com = 0_c_int32_t
    pcfg%retain = 1_c_int64_t
    pcfg%max_rounds = 1_c_int64_t
    status = pafi%create(pcfg, int(n_frames, c_int64_t), 1_c_int64_t, frames)
    call check_status("create nested outer pafi", status)
    pcb => nested_outer_pafi_surface
    status = pafi%run(pcb, c_loc(pafi_outer))
    call check_status("run nested outer pafi", status)
    status = pafi%result(pres)
    call check_status("result nested outer pafi", status)
    if (abs(pres%barrier - pafi_outer%scale) > 5.0e-2_c_double) then
      write(*, '(a,1x,f12.6)') 'FAIL nested outer pafi barrier', pres%barrier
      stop 7
    end if

    ohtst_outer%magic = POINT_CTX_MAGIC
    ohtst_outer%self_ptr = c_loc(ohtst_outer)
    ohtst_outer%scale = 1.0_c_double
    ohtst_outer%shift = 0.2_c_double
    pt = [ohtst_outer%shift, 0.0_c_double]
    nrm = [1.0_c_double, 0.0_c_double]
    call init_ohtst_config(ocfg)
    ocfg%thermal = 0.5_c_double
    ocfg%sample_burn_in = 2_c_int64_t
    ocfg%sample_stride = 1_c_int64_t
    ocfg%sample_records = 6_c_int64_t
    ocfg%sample_blocks = 2_c_int64_t
    ocfg%sample_retain = 3_c_int64_t
    ocfg%shooting_steps = 6_c_int64_t
    ocfg%shooting_check_every = 3_c_int64_t
    ocfg%shooting_shots = 6_c_int64_t
    ocfg%shooting_blocks = 2_c_int64_t
    status = ohtst%create(ocfg, 2_c_int64_t, pt, nrm)
    call check_status("create nested outer ohtst", status)
    ocb => nested_outer_ohtst_surface
    status = ohtst%run(ocb, c_loc(ohtst_outer))
    call check_status("run nested outer ohtst", status)
    status = ohtst%result(ores)
    call check_status("result nested outer ohtst", status)
    if (ores%evaluations < 1_c_int64_t) stop 7
  end subroutine check_nested_point_reentrancy

  subroutine check_forwarded_c_user()
    type(point_ctx), target :: p_ctx, o_ctx
    type(rgflux_pafi_config_t) :: pcfg
    type(rgflux_ohtst_config_t) :: ocfg
    type(rgflux_pafi_result_t) :: pres
    type(rgflux_ohtst_result_t) :: ores
    type(pafi_handle) :: p_omitted, p_present
    type(ohtst_handle) :: o_omitted, o_present
    real(c_double) :: zero_frames(3), shifted_frames(3), pt(2), zero_pt(2), nrm(2)
    integer(c_int) :: status

    zero_frames = [-1.0_c_double, 0.0_c_double, 1.0_c_double]
    p_ctx%magic = POINT_CTX_MAGIC
    p_ctx%self_ptr = c_loc(p_ctx)
    p_ctx%scale = 2.0_c_double
    p_ctx%shift = 0.25_c_double
    shifted_frames = zero_frames + p_ctx%shift
    call init_pafi_config(pcfg)
    pcfg%thermalize = 1_c_int64_t
    pcfg%stride = 1_c_int64_t
    pcfg%samples = 4_c_int64_t
    pcfg%blocks = 2_c_int64_t
    pcfg%fix_com = 0_c_int32_t
    pcfg%retain = 1_c_int64_t
    pcfg%max_rounds = 1_c_int64_t
    status = p_omitted%create(pcfg, 3_c_int64_t, 1_c_int64_t, zero_frames)
    call check_status("create pafi forwarded omitted", status)
    call forward_pafi_run_c(p_omitted, c_funloc(c_null_user_point_surface), status)
    call check_status("pafi forwarded omitted run_c", status)
    status = p_present%create(pcfg, 3_c_int64_t, 1_c_int64_t, shifted_frames)
    call check_status("create pafi forwarded user", status)
    call forward_pafi_run_c(p_present, c_funloc(c_scaled_point_surface), status, c_loc(p_ctx))
    call check_status("pafi forwarded user run_c", status)
    status = p_present%result(pres)
    call check_status("pafi forwarded user result", status)
    if (pres%evaluations < 1_c_int64_t) stop 8

    o_ctx%magic = POINT_CTX_MAGIC
    o_ctx%self_ptr = c_loc(o_ctx)
    o_ctx%scale = 2.25_c_double
    o_ctx%shift = 0.30_c_double
    zero_pt = [0.0_c_double, 0.0_c_double]
    pt = [o_ctx%shift, 0.0_c_double]
    nrm = [1.0_c_double, 0.0_c_double]
    call init_ohtst_config(ocfg)
    ocfg%sample_burn_in = 2_c_int64_t
    ocfg%sample_stride = 1_c_int64_t
    ocfg%sample_records = 4_c_int64_t
    ocfg%sample_blocks = 2_c_int64_t
    ocfg%sample_retain = 2_c_int64_t
    ocfg%shooting_steps = 4_c_int64_t
    ocfg%shooting_check_every = 2_c_int64_t
    ocfg%shooting_shots = 4_c_int64_t
    ocfg%shooting_blocks = 2_c_int64_t
    status = o_omitted%create(ocfg, 2_c_int64_t, zero_pt, nrm)
    call check_status("create ohtst forwarded omitted", status)
    call forward_ohtst_run_c(o_omitted, c_funloc(c_null_user_point_surface), status)
    call check_status("ohtst forwarded omitted run_c", status)
    status = o_present%create(ocfg, 2_c_int64_t, pt, nrm)
    call check_status("create ohtst forwarded user", status)
    call forward_ohtst_run_c(o_present, c_funloc(c_scaled_point_surface), status, c_loc(o_ctx))
    call check_status("ohtst forwarded user run_c", status)
    status = o_present%result(ores)
    call check_status("ohtst forwarded user result", status)
    if (ores%evaluations < 1_c_int64_t) stop 8
  end subroutine check_forwarded_c_user

end program test_callbacks
