module grayscale_mlx_metal_backend
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t
    use, intrinsic :: iso_fortran_env, only: error_unit, int32
    use mlxf, only: mlx_array, mlx_custom_kernel, mlx_custom_kernel_spec, &
        mlx_from, mlx_last_error, MLX_DTYPES
    use mlx_grayscale_support, only: prepare_rgba, copy_gray
    implicit none
    ! Read source once; warm-up excludes file I/O and first compilation from samples.
    character(len=:), allocatable, save :: kernel_source
    type(mlx_custom_kernel), save :: cached_kernel
    type(mlx_array), save :: cached_count
    integer, save :: cached_width = 0, cached_height = 0, setups = 0
contains
    integer(c_int) function grayscale_mlx_convert(rgba, gray, width, height) &
        result(status) bind(C, name='grayscale_mlx_convert')
        integer(c_int8_t), intent(in) :: rgba(4, *)
        integer(c_int8_t), intent(out) :: gray(*)
        integer(c_int), value, intent(in) :: width, height
        type(mlx_array) :: input
        type(mlx_array), allocatable :: outputs(:)
        integer :: n, st
        call prepare_rgba(rgba, width, height, input, n, status)
        if (status /= 0_c_int) return
        call prepare_kernel(int(width), int(height), n, status)
        if (status /= 0_c_int) return
        call cached_kernel%apply([input, cached_count], outputs, status=st)
        if (st /= 0) then
            status = int(st, c_int)
            write(error_unit, '(a)') mlx_last_error()
            return
        end if
        call copy_gray(gray, outputs(1), n, status)
#ifdef GRAYSCALE_METAL_NO_CACHE
        call cached_kernel%kill()
        call cached_count%kill()
        cached_width = 0
        cached_height = 0
#endif
    end function grayscale_mlx_convert
    subroutine prepare_kernel(width, height, n, status)
        integer, intent(in) :: width, height, n
        integer(c_int), intent(out) :: status
        type(mlx_custom_kernel_spec) :: spec
        integer :: unit, length, st
        status = 0_c_int
#ifndef GRAYSCALE_METAL_NO_CACHE
        if (width == cached_width .and. height == cached_height) return
#endif
        status = 3_c_int
        if (.not. allocated(kernel_source)) then
            inquire(file=GRAYSCALE_METAL_SOURCE, size=length, iostat=st)
            if (st /= 0) return
            if (length < 1) return
            open(newunit=unit, file=GRAYSCALE_METAL_SOURCE, access='stream', &
                form='unformatted', status='old', action='read', iostat=st)
            if (st /= 0) then
                write(error_unit, '(a)') 'Cannot open the configured grayscale.metal source.'
                return
            end if
            allocate(character(len=length) :: kernel_source)
            read(unit, iostat=st) kernel_source
            close(unit)
            if (st /= 0) then
                deallocate(kernel_source)
                return
            end if
        end if
        spec%source = kernel_source
        spec%name = 'udacity_rgba_to_grayscale'
        spec%input_names = [character(len=5) :: 'rgba', 'count']
        spec%output_names = ['gray']
        spec%output_shapes = [n]
        spec%output_dtypes = [MLX_DTYPES%uint8]
        spec%grid = [n, 1, 1]
        spec%threadgroup = [256, 1, 1]
        ! Explicitly release the previous shape's resources before replacing them.
        call cached_kernel%kill()
        call cached_count%kill()
        cached_kernel = mlx_custom_kernel(spec)
        cached_count = mlx_from(int(n, int32))
        cached_width = width
        cached_height = height
        setups = setups + 1
        status = 0_c_int
    end subroutine prepare_kernel

    subroutine resident_graph(input, output, width, height, status)
        type(mlx_array), intent(in) :: input
        type(mlx_array), intent(out) :: output
        integer, intent(in) :: width, height
        integer(c_int), intent(out) :: status
        type(mlx_array), allocatable :: outputs(:)
        integer :: st
        call prepare_kernel(width, height, width * height, status)
        if (status /= 0_c_int) return
        call cached_kernel%apply([input, cached_count], outputs, status=st)
        status = int(st, c_int)
        if (st == 0) output = outputs(1)
    end subroutine resident_graph

    subroutine grayscale_mlx_reset_cache() bind(C, name='grayscale_mlx_reset_cache')
        call cached_kernel%kill()
        call cached_count%kill()
        if (allocated(kernel_source)) deallocate(kernel_source)
        cached_width = 0
        cached_height = 0
        setups = 0
    end subroutine grayscale_mlx_reset_cache

    integer(c_int) function grayscale_mlx_setup_count() result(n) bind(C, name='grayscale_mlx_setup_count')
        n = int(setups, c_int)
    end function grayscale_mlx_setup_count

    integer(c_int) function grayscale_mlx_trace_count() result(n) bind(C, name='grayscale_mlx_trace_count')
        n = 0_c_int
    end function grayscale_mlx_trace_count
end module grayscale_mlx_metal_backend
