module mlx_grayscale_support
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t
    use, intrinsic :: iso_fortran_env, only: int64, error_unit
    use mlxf, only: mlx_array, mlx_from, mlx_bitcast, mlx_astype, mlx_to, &
        mlx_device_count, mlx_set_default_device, mlx_last_error, &
        mlxf_runtime_description, mlx_synchronize, mlx_live_count, MLX_DEVICES, MLX_DTYPES
    implicit none
    private
    public :: prepare_rgba, copy_gray, grayscale_mlx_synchronize, grayscale_mlx_live_count
    logical, save :: described = .false.
contains
    integer(c_int) function grayscale_mlx_live_count() result(n) bind(C, name='grayscale_mlx_live_count')
        n = int(mlx_live_count(), c_int)
    end function grayscale_mlx_live_count

    integer(c_int) function grayscale_mlx_synchronize() result(status) &
            bind(C, name='grayscale_mlx_synchronize')
        integer :: st
        call mlx_synchronize(status=st)
        status = int(st, c_int)
        if (st /= 0) write(error_unit, '(a)') mlx_last_error()
    end function grayscale_mlx_synchronize

    ! Signed interoperable bytes carry the original bits, including channel values >127.
    subroutine prepare_rgba(rgba, width, height, input, n, status)
        integer(c_int8_t), intent(in) :: rgba(4, *)
        integer(c_int), intent(in) :: width, height
        type(mlx_array), intent(out) :: input
        integer, intent(out) :: n
        integer(c_int), intent(out) :: status
        type(mlx_array) :: bytes
        integer :: st
        status = 1_c_int
        n = 0
        if (width < 1 .or. height < 1) return
        if (int(width, int64)*int(height, int64) > int(huge(n), int64)) return
        if (mlx_device_count(MLX_DEVICES%gpu) < 1) then
            write(error_unit, '(a)') 'No Apple GPU is accessible to MLX in this session.'
            status = 2_c_int
            return
        end if
        call mlx_set_default_device(MLX_DEVICES%gpu, status=st)
        if (st /= 0) then
            write(error_unit, '(a)') mlx_last_error()
            return
        end if
        n = int(width)*int(height)
        bytes = mlx_from(rgba(:, 1:n))
        input = mlx_bitcast(bytes, MLX_DTYPES%uint8)
        if (.not. described) then
            write(*, '(a)') mlxf_runtime_description()
            described = .true.
        end if
        status = 0_c_int
    end subroutine prepare_rgba

    ! Unsigned output cannot be transferred directly to Fortran; reinterpret its bytes.
    subroutine copy_gray(gray, values, n, status)
        integer(c_int8_t), intent(out) :: gray(*)
        type(mlx_array), intent(in) :: values
        integer, intent(in) :: n
        integer(c_int), intent(out) :: status
        type(mlx_array) :: unsigned, bytes
        integer :: st
        unsigned = mlx_astype(values, MLX_DTYPES%uint8)
        bytes = mlx_bitcast(unsigned, MLX_DTYPES%int8)
        call mlx_to(gray(1:n), bytes, status=st)
        status = int(st, c_int)
        if (st /= 0) write(error_unit, '(a)') mlx_last_error()
    end subroutine copy_gray
end module mlx_grayscale_support
