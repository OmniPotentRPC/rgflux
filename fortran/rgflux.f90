module rgflux
  use, intrinsic :: iso_c_binding
  implicit none
  private

  integer(c_int), parameter, public :: RGFLUX_ABI_MAJOR = 1_c_int
  integer(c_int), parameter, public :: RGFLUX_ABI_MINOR = 3_c_int
  integer(c_int), parameter, public :: RGFLUX_OK = 0_c_int
  integer(c_int), parameter, public :: RGFLUX_NULL_SESSION = -1_c_int
  integer(c_int), parameter, public :: RGFLUX_NULL_BAND = -2_c_int
  integer(c_int), parameter, public :: RGFLUX_NULL_SURFACE = -3_c_int
  integer(c_int), parameter, public :: RGFLUX_NULL_REPORT = -4_c_int
  integer(c_int), parameter, public :: RGFLUX_SHAPE = -5_c_int
  integer(c_int), parameter, public :: RGFLUX_SURFACE_FAILED = -6_c_int
  integer(c_int), parameter, public :: RGFLUX_NON_FINITE = -7_c_int
  integer(c_int), parameter, public :: RGFLUX_SOLVER = -8_c_int
  integer(c_int), parameter, public :: RGFLUX_ABI_MISMATCH = -9_c_int
  integer(c_int), parameter, public :: RGFLUX_ALLOC = -10_c_int
  integer(c_int), parameter, public :: RGFLUX_INVALID_PARAMETER = -11_c_int
  integer(c_int), parameter, public :: RGFLUX_NO_EVALUATION = -12_c_int
  integer(c_int), parameter, public :: RGFLUX_STALLED = -13_c_int
  integer(c_int), parameter, public :: RGFLUX_NOT_EQUILIBRATED = -14_c_int
  integer(c_int), parameter, public :: RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES = -15_c_int
  integer(c_int), parameter, public :: RGFLUX_NOT_CONVERGED = -16_c_int
  integer(c_int), parameter, public :: RGFLUX_LANDSCAPE_BOUND = -17_c_int
  integer(c_int), parameter, public :: RGFLUX_OHTST_INTEGRATOR_BAOAB = 0_c_int
  integer(c_int), parameter, public :: RGFLUX_OHTST_INTEGRATOR_GHMC = 1_c_int
  integer(c_int), parameter, public :: RGFLUX_OHTST_COUNT_FINAL = 0_c_int
  integer(c_int), parameter, public :: RGFLUX_OHTST_COUNT_FIRST_CROSSING = 1_c_int
  ! `error stop` code for `b = a` on a handle. Assignment would copy the
  ! raw pointer and both finalizers would free it.
  integer, parameter, public :: RGFLUX_HANDLE_NOT_ASSIGNABLE = 17

  type, bind(C), public :: rgflux_version_t
    integer(c_int32_t) :: major
    integer(c_int32_t) :: minor
  end type rgflux_version_t

  type, bind(C), public :: rgflux_pafi_config_t
    type(rgflux_version_t) :: version
    integer(c_int64_t) :: flags
    real(c_double) :: thermal
    real(c_double) :: mobility
    real(c_double) :: time_step
    integer(c_int64_t) :: thermalize
    integer(c_int64_t) :: stride
    integer(c_int64_t) :: samples
    integer(c_int64_t) :: blocks
    ! C `uint64_t` bit pattern. Values above 2^63-1 are negative here;
    ! `uint64_bits` builds them. The bits are passed through unchanged.
    integer(c_int64_t) :: seed
    integer(c_int32_t) :: fix_com
    integer(c_int64_t) :: retain
    real(c_double) :: target_error
    integer(c_int64_t) :: max_rounds
  end type rgflux_pafi_config_t

  type, bind(C), public :: rgflux_pafi_result_t
    type(rgflux_version_t) :: version
    integer(c_int64_t) :: flags
    real(c_double) :: barrier
    real(c_double) :: barrier_error
    integer(c_int64_t) :: dividing
    integer(c_int64_t) :: samples
    integer(c_int64_t) :: evaluations
  end type rgflux_pafi_result_t

  type, bind(C), public :: rgflux_ohtst_config_t
    type(rgflux_version_t) :: version
    integer(c_int64_t) :: flags
    real(c_double) :: thermal
    real(c_double) :: sample_time_step
    real(c_double) :: sample_friction
    integer(c_int64_t) :: sample_burn_in
    integer(c_int64_t) :: sample_stride
    integer(c_int64_t) :: sample_records
    integer(c_int64_t) :: sample_blocks
    ! C `uint64_t` bit pattern; see `seed` on `rgflux_pafi_config_t`.
    integer(c_int64_t) :: sample_seed
    integer(c_int64_t) :: sample_retain
    integer(c_int32_t) :: sample_integrator
    real(c_double) :: shooting_friction
    real(c_double) :: shooting_time_step
    integer(c_int64_t) :: shooting_steps
    integer(c_int64_t) :: shooting_check_every
    integer(c_int64_t) :: shooting_commit
    integer(c_int64_t) :: shooting_shots
    integer(c_int64_t) :: shooting_blocks
    ! C `uint64_t` bit pattern; see `seed` on `rgflux_pafi_config_t`.
    integer(c_int64_t) :: shooting_seed
    integer(c_int32_t) :: counting
  end type rgflux_ohtst_config_t

  type, bind(C), public :: rgflux_ohtst_result_t
    type(rgflux_version_t) :: version
    integer(c_int64_t) :: flags
    real(c_double) :: kappa
    real(c_double) :: error
    integer(c_int64_t) :: shots
    integer(c_int64_t) :: unassigned
    integer(c_int64_t) :: reactive
    integer(c_int64_t) :: recrossed
    integer(c_int64_t) :: evaluations
  end type rgflux_ohtst_result_t

  ! ABI minor 3: PAFI transmission shooting of the dividing plane.
  type, bind(C), public :: rgflux_pafi_transmission_config_t
    type(rgflux_version_t) :: version
    real(c_double) :: thermal
    real(c_double) :: friction
    real(c_double) :: time_step
    integer(c_int64_t) :: steps
    integer(c_int64_t) :: check_every
    integer(c_int64_t) :: commit
    integer(c_int64_t) :: shots
    integer(c_int64_t) :: blocks
    ! C uint64_t bit pattern; see seed on rgflux_pafi_config_t.
    integer(c_int64_t) :: seed
    integer(c_int32_t) :: counting
    integer(c_int32_t) :: hold_excluded
  end type rgflux_pafi_transmission_config_t

  type, bind(C), public :: rgflux_pafi_transmission_report_t
    type(rgflux_version_t) :: version
    real(c_double) :: kappa
    real(c_double) :: error
    integer(c_int64_t) :: dividing
    integer(c_int64_t) :: shots
    integer(c_int64_t) :: unassigned
    integer(c_int64_t) :: reactive
    integer(c_int64_t) :: recrossed
    integer(c_int64_t) :: evaluations
  end type rgflux_pafi_transmission_report_t

  abstract interface
    integer(c_int) function point_surface_proc(user, n_dof, position, energy, gradient) result(status)
      import :: c_ptr, c_int, c_int64_t, c_double
      type(c_ptr), value :: user
      integer(c_int64_t), value :: n_dof
      real(c_double), intent(in) :: position(*)
      real(c_double), intent(inout) :: energy
      real(c_double), intent(inout) :: gradient(*)
    end function point_surface_proc
  end interface

  type, public :: pafi_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: pafi_finalize
    procedure, private :: assign_pafi
    generic, public :: assignment(=) => assign_pafi
    procedure, public :: create => pafi_create
    procedure, public :: set_config => pafi_set_config
    procedure, public :: run => pafi_run
    procedure, public :: run_c => pafi_run_c
    procedure, public :: result => pafi_result
    procedure, public :: profile => pafi_profile
    procedure, public :: release => release_pafi
    procedure, public :: move_from => move_from_pafi
  end type pafi_handle

  type, public :: ohtst_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: ohtst_finalize
    procedure, private :: assign_ohtst
    generic, public :: assignment(=) => assign_ohtst
    procedure, public :: create => ohtst_create
    procedure, public :: set_config => ohtst_set_config
    procedure, public :: run => ohtst_run
    procedure, public :: run_c => ohtst_run_c
    procedure, public :: result => ohtst_result
    procedure, public :: curve => ohtst_curve
    procedure, public :: release => release_ohtst
    procedure, public :: move_from => move_from_ohtst
  end type ohtst_handle

  ! One call's callback and the host pointer, passed as the C user
  ! argument. Workers read it; the caller keeps it alive until the
  ! C call returns. There is no module-level callback.
  type :: callback_box
    procedure(point_surface_proc), pointer, nopass :: point => null()
    type(c_ptr) :: user = c_null_ptr
  end type callback_box

  public :: init_pafi_config, init_ohtst_config, abi_stamp, status_name, &
    point_surface_proc, uint64_bits, init_pafi_transmission_config, pafi_transmission

  ! `rgflux_abi_stamp_t` of the header: the version and the sizes of the
  ! PAFI wire structs in the linked library.
  type, bind(C) :: rgflux_abi_stamp_t
    integer(c_int32_t) :: major
    integer(c_int32_t) :: minor
    integer(c_int64_t) :: sizeof_version
    integer(c_int64_t) :: sizeof_pafi_config
    integer(c_int64_t) :: sizeof_pafi_result
  end type rgflux_abi_stamp_t

  interface
    function c_rgflux_abi_stamp(out) bind(C, name="rgflux_abi_stamp") result(status)
      import :: c_int, rgflux_abi_stamp_t
      type(rgflux_abi_stamp_t), intent(out) :: out
      integer(c_int) :: status
    end function c_rgflux_abi_stamp

    function c_rgflux_pafi_create(config, n_frames, n_dof, frames, arcs, n_arcs) &
        bind(C, name="rgflux_pafi_create") result(handle)
      import :: c_ptr, c_int64_t, c_double, rgflux_pafi_config_t
      type(rgflux_pafi_config_t), intent(in) :: config
      integer(c_int64_t), value :: n_frames
      integer(c_int64_t), value :: n_dof
      real(c_double), intent(in) :: frames(*)
      type(c_ptr), value :: arcs
      integer(c_int64_t), value :: n_arcs
      type(c_ptr) :: handle
    end function c_rgflux_pafi_create

    function c_rgflux_pafi_set_config(session, config) bind(C, name="rgflux_pafi_set_config") result(status)
      import :: c_ptr, c_int, rgflux_pafi_config_t
      type(c_ptr), value :: session
      type(rgflux_pafi_config_t), intent(in) :: config
      integer(c_int) :: status
    end function c_rgflux_pafi_set_config

    function c_rgflux_pafi_run(session, surface, user) bind(C, name="rgflux_pafi_run") result(status)
      import :: c_ptr, c_funptr, c_int
      type(c_ptr), value :: session
      type(c_funptr), value :: surface
      type(c_ptr), value :: user
      integer(c_int) :: status
    end function c_rgflux_pafi_run

    function c_rgflux_pafi_result(session, out) bind(C, name="rgflux_pafi_result") result(status)
      import :: c_ptr, c_int, rgflux_pafi_result_t
      type(c_ptr), value :: session
      type(rgflux_pafi_result_t), intent(out) :: out
      integer(c_int) :: status
    end function c_rgflux_pafi_result

    function c_rgflux_pafi_profile(session, arcs, gradients, gradient_errors, &
        free_energy, free_energy_errors, capacity, written) &
        bind(C, name="rgflux_pafi_profile") result(status)
      import :: c_ptr, c_double, c_int64_t, c_int
      type(c_ptr), value :: session
      real(c_double), intent(out) :: arcs(*)
      real(c_double), intent(out) :: gradients(*)
      real(c_double), intent(out) :: gradient_errors(*)
      real(c_double), intent(out) :: free_energy(*)
      real(c_double), intent(out) :: free_energy_errors(*)
      integer(c_int64_t), value :: capacity
      integer(c_int64_t), intent(out) :: written
      integer(c_int) :: status
    end function c_rgflux_pafi_profile

    subroutine c_rgflux_pafi_free(session) bind(C, name="rgflux_pafi_free")
      import :: c_ptr
      type(c_ptr), value :: session
    end subroutine c_rgflux_pafi_free

    function c_rgflux_ohtst_create(config, n_dof, point, normal) bind(C, name="rgflux_ohtst_create") result(handle)
      import :: c_ptr, c_int64_t, c_double, rgflux_ohtst_config_t
      type(rgflux_ohtst_config_t), intent(in) :: config
      integer(c_int64_t), value :: n_dof
      real(c_double), intent(in) :: point(*)
      real(c_double), intent(in) :: normal(*)
      type(c_ptr) :: handle
    end function c_rgflux_ohtst_create

    function c_rgflux_ohtst_set_config(session, config) bind(C, name="rgflux_ohtst_set_config") result(status)
      import :: c_ptr, c_int, rgflux_ohtst_config_t
      type(c_ptr), value :: session
      type(rgflux_ohtst_config_t), intent(in) :: config
      integer(c_int) :: status
    end function c_rgflux_ohtst_set_config

    function c_rgflux_ohtst_run(session, surface, user) bind(C, name="rgflux_ohtst_run") result(status)
      import :: c_ptr, c_funptr, c_int
      type(c_ptr), value :: session
      type(c_funptr), value :: surface
      type(c_ptr), value :: user
      integer(c_int) :: status
    end function c_rgflux_ohtst_run

    function c_rgflux_ohtst_result(session, out) bind(C, name="rgflux_ohtst_result") result(status)
      import :: c_ptr, c_int, rgflux_ohtst_result_t
      type(c_ptr), value :: session
      type(rgflux_ohtst_result_t), intent(out) :: out
      integer(c_int) :: status
    end function c_rgflux_ohtst_result

    function c_rgflux_ohtst_curve(session, times, kappa_of_t, capacity, written) &
        bind(C, name="rgflux_ohtst_curve") result(status)
      import :: c_ptr, c_int, c_double, c_int64_t
      type(c_ptr), value :: session
      real(c_double), intent(out) :: times(*)
      real(c_double), intent(out) :: kappa_of_t(*)
      integer(c_int64_t), value :: capacity
      integer(c_int64_t), intent(out) :: written
      integer(c_int) :: status
    end function c_rgflux_ohtst_curve

    subroutine c_rgflux_ohtst_free(session) bind(C, name="rgflux_ohtst_free")
      import :: c_ptr
      type(c_ptr), value :: session
    end subroutine c_rgflux_ohtst_free
    function c_rgflux_pafi_transmission_config_default(config) &
        bind(C, name="rgflux_pafi_transmission_config_default") result(status)
      import :: c_int, rgflux_pafi_transmission_config_t
      type(rgflux_pafi_transmission_config_t), intent(out) :: config
      integer(c_int) :: status
    end function c_rgflux_pafi_transmission_config_default

    function c_rgflux_pafi_transmission(config, n_dof, n_planes, free_energy, points, normals, &
        start_offsets, starts, masses, surface, user, report) &
        bind(C, name="rgflux_pafi_transmission") result(status)
      import :: c_ptr, c_funptr, c_int, c_int64_t, c_double, rgflux_pafi_transmission_config_t, &
        rgflux_pafi_transmission_report_t
      type(rgflux_pafi_transmission_config_t), intent(in) :: config
      integer(c_int64_t), value :: n_dof, n_planes
      real(c_double), intent(in) :: free_energy(*), points(*), normals(*), starts(*)
      integer(c_int64_t), intent(in) :: start_offsets(*)
      type(c_ptr), value :: masses, user
      type(c_funptr), value :: surface
      type(rgflux_pafi_transmission_report_t), intent(out) :: report
      integer(c_int) :: status
    end function c_rgflux_pafi_transmission
  end interface

contains

  ! ABI major and minor of the linked library.
  recursive function abi_stamp(out) result(status)
    type(rgflux_version_t), intent(out) :: out
    integer(c_int) :: status
    type(rgflux_abi_stamp_t) :: stamp
    status = c_rgflux_abi_stamp(stamp)
    out%major = stamp%major
    out%minor = stamp%minor
  end function abi_stamp

  ! Name of a status code. The C library has no name table, so the
  ! names of `rgflux_status_t` in the header are written here.
  recursive function status_name(status) result(name)
    integer(c_int), value :: status
    character(len=:), allocatable :: name
    select case (status)
    case (RGFLUX_OK)
      name = "RGFLUX_OK"
    case (RGFLUX_NULL_SESSION)
      name = "RGFLUX_NULL_SESSION"
    case (RGFLUX_NULL_BAND)
      name = "RGFLUX_NULL_BAND"
    case (RGFLUX_NULL_SURFACE)
      name = "RGFLUX_NULL_SURFACE"
    case (RGFLUX_NULL_REPORT)
      name = "RGFLUX_NULL_REPORT"
    case (RGFLUX_SHAPE)
      name = "RGFLUX_SHAPE"
    case (RGFLUX_SURFACE_FAILED)
      name = "RGFLUX_SURFACE_FAILED"
    case (RGFLUX_NON_FINITE)
      name = "RGFLUX_NON_FINITE"
    case (RGFLUX_SOLVER)
      name = "RGFLUX_SOLVER"
    case (RGFLUX_ABI_MISMATCH)
      name = "RGFLUX_ABI_MISMATCH"
    case (RGFLUX_ALLOC)
      name = "RGFLUX_ALLOC"
    case (RGFLUX_INVALID_PARAMETER)
      name = "RGFLUX_INVALID_PARAMETER"
    case (RGFLUX_NO_EVALUATION)
      name = "RGFLUX_NO_EVALUATION"
    case (RGFLUX_STALLED)
      name = "RGFLUX_STALLED"
    case (RGFLUX_NOT_EQUILIBRATED)
      name = "RGFLUX_NOT_EQUILIBRATED"
    case (RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES)
      name = "RGFLUX_INSUFFICIENT_EFFECTIVE_SAMPLES"
    case (RGFLUX_NOT_CONVERGED)
      name = "RGFLUX_NOT_CONVERGED"
    case (RGFLUX_LANDSCAPE_BOUND)
      name = "RGFLUX_LANDSCAPE_BOUND"
    case default
      name = "UNKNOWN"
    end select
  end function status_name

  recursive subroutine init_pafi_config(config)
    type(rgflux_pafi_config_t), intent(out) :: config
    integer(c_int) :: status
    config = rgflux_pafi_config_t(rgflux_version_t(0_c_int32_t, 0_c_int32_t), 0_c_int64_t, &
      0.02585_c_double, 1.0_c_double, 1.0e-3_c_double, 200_c_int64_t, 5_c_int64_t, 200_c_int64_t, &
      5_c_int64_t, 1_c_int64_t, 1_c_int32_t, 16_c_int64_t, 0.0_c_double, 4_c_int64_t)
    status = abi_stamp(config%version)
  end subroutine init_pafi_config

  recursive subroutine init_ohtst_config(config)
    type(rgflux_ohtst_config_t), intent(out) :: config
    integer(c_int) :: status
    config = rgflux_ohtst_config_t(rgflux_version_t(0_c_int32_t, 0_c_int32_t), 0_c_int64_t, &
      0.02585_c_double, 0.05_c_double, 1.0_c_double, 500_c_int64_t, 5_c_int64_t, 2000_c_int64_t, &
      20_c_int64_t, 1_c_int64_t, 16_c_int64_t, int(RGFLUX_OHTST_INTEGRATOR_BAOAB, c_int32_t), &
      0.0_c_double, 0.05_c_double, 400_c_int64_t, 40_c_int64_t, 0_c_int64_t, 256_c_int64_t, &
      16_c_int64_t, 1_c_int64_t, int(RGFLUX_OHTST_COUNT_FIRST_CROSSING, c_int32_t))
    status = abi_stamp(config%version)
  end subroutine init_ohtst_config

  recursive integer(c_int) function pafi_create(self, config, n_frames, n_dof, frames, arcs) result(status)
    class(pafi_handle), intent(inout) :: self
    type(rgflux_pafi_config_t), intent(in) :: config
    integer(c_int64_t), value :: n_frames
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: frames(*)
    real(c_double), intent(in), contiguous, target, optional :: arcs(:)
    type(c_ptr) :: arcs_ptr, ptr
    integer(c_int64_t) :: n_arcs
    logical :: shape_ok
    call pafi_finalize(self)
    arcs_ptr = c_null_ptr
    n_arcs = 0_c_int64_t
    if (present(arcs)) then
      n_arcs = size(arcs, kind=c_int64_t)
      if (n_arcs > 0_c_int64_t) then
        arcs_ptr = c_loc(arcs(1))
      end if
    end if
    shape_ok = n_frames >= 2_c_int64_t .and. n_dof >= 1_c_int64_t
    if (shape_ok) then
      if (n_dof > huge(n_dof) / n_frames) shape_ok = .false.
    end if
    if (config%version%major /= int(RGFLUX_ABI_MAJOR, c_int32_t) .or. .not. shape_ok) then
      status = create_status(c_null_ptr, config%version%major, shape_ok)
      return
    end if
    ptr = c_rgflux_pafi_create(config, n_frames, n_dof, frames, arcs_ptr, n_arcs)
    status = create_status(ptr, config%version%major, .true.)
    if (status == RGFLUX_OK) call store_raw(self%raw, ptr)
  end function pafi_create

  recursive integer(c_int) function pafi_set_config(self, config) result(status)
    class(pafi_handle), intent(inout) :: self
    type(rgflux_pafi_config_t), intent(in) :: config
    type(c_ptr) :: ptr
    ptr = raw_ptr(self%raw)
    if (.not. c_associated(ptr)) then
      status = RGFLUX_NULL_SESSION
      return
    end if
    status = c_rgflux_pafi_set_config(ptr, config)
  end function pafi_set_config

  recursive integer(c_int) function pafi_run(self, callback, user) result(status)
    class(pafi_handle), intent(inout) :: self
    procedure(point_surface_proc), pointer, intent(in) :: callback
    type(c_ptr), intent(in), optional :: user
    type(callback_box), target :: box
    box%point => callback
    box%user = c_null_ptr
    if (present(user)) box%user = user
    status = c_rgflux_pafi_run(raw_ptr(self%raw), c_funloc(fortran_point_surface_trampoline), c_loc(box))
  end function pafi_run

  recursive integer(c_int) function pafi_run_c(self, surface, user) result(status)
    class(pafi_handle), intent(inout) :: self
    type(c_funptr), value :: surface
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: user_ptr
    user_ptr = c_null_ptr
    if (present(user)) user_ptr = user
    status = c_rgflux_pafi_run(raw_ptr(self%raw), surface, user_ptr)
  end function pafi_run_c

  recursive integer(c_int) function pafi_result(self, out) result(status)
    class(pafi_handle), intent(in) :: self
    type(rgflux_pafi_result_t), intent(out) :: out
    status = c_rgflux_pafi_result(raw_ptr(self%raw), out)
  end function pafi_result

  recursive integer(c_int) function pafi_profile(self, arcs, gradients, gradient_errors, &
      free_energy, free_energy_errors, written) result(status)
    class(pafi_handle), intent(in) :: self
    real(c_double), intent(out) :: arcs(:)
    real(c_double), intent(out) :: gradients(:)
    real(c_double), intent(out) :: gradient_errors(:)
    real(c_double), intent(out) :: free_energy(:)
    real(c_double), intent(out) :: free_energy_errors(:)
    integer(c_int64_t), intent(out), optional :: written
    integer(c_int64_t) :: n_written
    integer(c_int64_t) :: cap
    n_written = 0_c_int64_t
    cap = min(size(arcs, kind=c_int64_t), size(gradients, kind=c_int64_t), &
      size(gradient_errors, kind=c_int64_t), size(free_energy, kind=c_int64_t), &
      size(free_energy_errors, kind=c_int64_t))
    status = c_rgflux_pafi_profile(raw_ptr(self%raw), arcs, gradients, gradient_errors, &
      free_energy, free_energy_errors, cap, n_written)
    if (present(written)) written = n_written
  end function pafi_profile

  recursive integer(c_int) function ohtst_create(self, config, n_dof, point, normal) result(status)
    class(ohtst_handle), intent(inout) :: self
    type(rgflux_ohtst_config_t), intent(in) :: config
    integer(c_int64_t), value :: n_dof
    real(c_double), intent(in) :: point(*)
    real(c_double), intent(in) :: normal(*)
    type(c_ptr) :: ptr
    logical :: shape_ok
    call ohtst_finalize(self)
    shape_ok = n_dof >= 1_c_int64_t
    if (config%version%major /= int(RGFLUX_ABI_MAJOR, c_int32_t) .or. .not. shape_ok) then
      status = create_status(c_null_ptr, config%version%major, shape_ok)
      return
    end if
    ptr = c_rgflux_ohtst_create(config, n_dof, point, normal)
    status = create_status(ptr, config%version%major, .true.)
    if (status == RGFLUX_OK) call store_raw(self%raw, ptr)
  end function ohtst_create

  recursive integer(c_int) function ohtst_set_config(self, config) result(status)
    class(ohtst_handle), intent(inout) :: self
    type(rgflux_ohtst_config_t), intent(in) :: config
    type(c_ptr) :: ptr
    ptr = raw_ptr(self%raw)
    if (.not. c_associated(ptr)) then
      status = RGFLUX_NULL_SESSION
      return
    end if
    status = c_rgflux_ohtst_set_config(ptr, config)
  end function ohtst_set_config

  recursive integer(c_int) function ohtst_run(self, callback, user) result(status)
    class(ohtst_handle), intent(inout) :: self
    procedure(point_surface_proc), pointer, intent(in) :: callback
    type(c_ptr), intent(in), optional :: user
    type(callback_box), target :: box
    box%point => callback
    box%user = c_null_ptr
    if (present(user)) box%user = user
    status = c_rgflux_ohtst_run(raw_ptr(self%raw), c_funloc(fortran_point_surface_trampoline), c_loc(box))
  end function ohtst_run

  recursive integer(c_int) function ohtst_run_c(self, surface, user) result(status)
    class(ohtst_handle), intent(inout) :: self
    type(c_funptr), value :: surface
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: user_ptr
    user_ptr = c_null_ptr
    if (present(user)) user_ptr = user
    status = c_rgflux_ohtst_run(raw_ptr(self%raw), surface, user_ptr)
  end function ohtst_run_c

  recursive integer(c_int) function ohtst_result(self, out) result(status)
    class(ohtst_handle), intent(in) :: self
    type(rgflux_ohtst_result_t), intent(out) :: out
    status = c_rgflux_ohtst_result(raw_ptr(self%raw), out)
  end function ohtst_result

  recursive integer(c_int) function ohtst_curve(self, times, kappa_of_t, written) result(status)
    class(ohtst_handle), intent(in) :: self
    real(c_double), intent(out) :: times(:)
    real(c_double), intent(out) :: kappa_of_t(:)
    integer(c_int64_t), intent(out), optional :: written
    integer(c_int64_t) :: n_written
    integer(c_int64_t) :: cap
    n_written = 0_c_int64_t
    cap = min(size(times, kind=c_int64_t), size(kappa_of_t, kind=c_int64_t))
    status = c_rgflux_ohtst_curve(raw_ptr(self%raw), times, kappa_of_t, cap, n_written)
    if (present(written)) written = n_written
  end function ohtst_curve

  recursive subroutine pafi_finalize(self)
    type(pafi_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call c_rgflux_pafi_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine pafi_finalize

  recursive subroutine ohtst_finalize(self)
    type(ohtst_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call c_rgflux_ohtst_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine ohtst_finalize

  recursive integer(c_int) function fortran_point_surface_trampoline(user, n_dof, position_ptr, energy, gradient_ptr) &
      bind(C, name="rgflux_fortran_point_trampoline") result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_dof
    type(c_ptr), value :: position_ptr
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: gradient_ptr
    type(callback_box), pointer :: box
    real(c_double), pointer :: position(:)
    real(c_double), pointer :: gradient(:)
    energy = 0.0_c_double
    if (n_dof < 1_c_int64_t .or. n_dof > int(huge(0), c_int64_t)) then
      status = RGFLUX_SHAPE
      return
    end if
    call c_f_pointer(user, box)
    if (.not. associated(box)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    if (.not. associated(box%point)) then
      status = RGFLUX_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(position_ptr, position, [int(n_dof, kind=kind(0))])
    call c_f_pointer(gradient_ptr, gradient, [int(n_dof, kind=kind(0))])
    status = box%point(box%user, n_dof, position, energy, gradient)
  end function fortran_point_surface_trampoline

  pure recursive function raw_ptr(slot) result(ptr)
    type(c_ptr), allocatable, intent(in) :: slot
    type(c_ptr) :: ptr
    if (allocated(slot)) then
      ptr = slot
    else
      ptr = c_null_ptr
    end if
  end function raw_ptr

  recursive subroutine store_raw(slot, ptr)
    type(c_ptr), allocatable, intent(inout) :: slot
    type(c_ptr), value :: ptr
    if (allocated(slot)) deallocate(slot)
    if (c_associated(ptr)) then
      allocate(slot)
      slot = ptr
    end if
  end subroutine store_raw

  recursive integer(c_int) function create_status(handle, major, shape_ok) result(status)
    type(c_ptr), intent(in) :: handle
    integer(c_int32_t), intent(in) :: major
    logical, intent(in) :: shape_ok
    if (major /= int(RGFLUX_ABI_MAJOR, c_int32_t)) then
      status = RGFLUX_ABI_MISMATCH
    else if (.not. shape_ok) then
      status = RGFLUX_SHAPE
    else if (.not. c_associated(handle)) then
      status = RGFLUX_INVALID_PARAMETER
    else
      status = RGFLUX_OK
    end if
  end function create_status

  pure recursive function uint64_bits(high, low) result(bits)
    integer(c_int64_t), intent(in) :: high, low
    integer(c_int64_t) :: bits
    integer(c_int64_t), parameter :: mask32 = int(z'FFFFFFFF', c_int64_t)
    bits = ior(shiftl(iand(high, mask32), 32), iand(low, mask32))
  end function uint64_bits

  recursive subroutine release_pafi(self)
    class(pafi_handle), intent(inout) :: self
    call pafi_finalize(self)
  end subroutine release_pafi

  recursive subroutine release_ohtst(self)
    class(ohtst_handle), intent(inout) :: self
    call ohtst_finalize(self)
  end subroutine release_ohtst

  recursive subroutine move_from_pafi(self, src)
    class(pafi_handle), intent(inout) :: self
    type(pafi_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call pafi_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_from_pafi

  recursive subroutine move_from_ohtst(self, src)
    class(ohtst_handle), intent(inout) :: self
    type(ohtst_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call ohtst_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_from_ohtst


  recursive subroutine assign_pafi(lhs, rhs)
    class(pafi_handle), intent(inout) :: lhs
    class(pafi_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGFLUX_HANDLE_NOT_ASSIGNABLE
    error stop RGFLUX_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_pafi

  recursive subroutine assign_ohtst(lhs, rhs)
    class(ohtst_handle), intent(inout) :: lhs
    class(ohtst_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGFLUX_HANDLE_NOT_ASSIGNABLE
    error stop RGFLUX_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_ohtst


  ! Bennett-Chandler defaults for PAFI transmission shooting (ABI minor 3).
  recursive integer(c_int) function init_pafi_transmission_config(config) result(status)
    type(rgflux_pafi_transmission_config_t), intent(out) :: config
    status = c_rgflux_pafi_transmission_config_default(config)
  end function init_pafi_transmission_config

  ! Shoot the maximum-free-energy plane of a PAFI band. surface is a C
  ! function pointer of a point-surface callback. masses is optional.
  recursive integer(c_int) function pafi_transmission(config, n_dof, n_planes, free_energy, &
      points, normals, start_offsets, starts, surface, user, report, masses) result(status)
    type(rgflux_pafi_transmission_config_t), intent(in) :: config
    integer(c_int64_t), value :: n_dof, n_planes
    real(c_double), intent(in) :: free_energy(*), points(*), normals(*), starts(*)
    integer(c_int64_t), intent(in) :: start_offsets(*)
    type(c_funptr), value :: surface
    type(c_ptr), value :: user
    type(rgflux_pafi_transmission_report_t), intent(out) :: report
    real(c_double), intent(in), contiguous, target, optional :: masses(:)
    type(c_ptr) :: masses_ptr
    masses_ptr = c_null_ptr
    if (present(masses)) masses_ptr = c_loc(masses(1))
    status = c_rgflux_pafi_transmission(config, n_dof, n_planes, free_energy, points, normals, &
      start_offsets, starts, masses_ptr, surface, user, report)
  end function pafi_transmission

end module rgflux
