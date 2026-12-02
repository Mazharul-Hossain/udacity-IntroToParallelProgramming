module grayscale_mlx_ops_backend
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t
    use mlxf, only: mlx_array, mlx_function, mlx_compile, mlx_astype, MLX_DTYPES
    use mlx_grayscale_graph, only: weighted_gray
    use mlx_grayscale_support, only: prepare_rgba, copy_gray
    implicit none
    type(mlx_function), save :: compiled
    logical, save :: ready = .false.
contains
    integer(c_int) function grayscale_mlx_convert(rgba, gray, width, height) &
            result(status) bind(C, name='grayscale_mlx_convert')
        integer(c_int8_t), intent(in) :: rgba(4, *)
        integer(c_int8_t), intent(out) :: gray(*)
        integer(c_int), value, intent(in) :: width, height
        type(mlx_array) :: input, output
        integer :: n
        call prepare_rgba(rgba, width, height, input, n, status)
        if (status /= 0_c_int) return
        call resident_graph(input, output, int(width), int(height), status)
        if (status /= 0_c_int) return
        call copy_gray(gray, output, n, status)
    end function grayscale_mlx_convert
    subroutine resident_graph(input, output, width, height, status)
        type(mlx_array), intent(in) :: input
        type(mlx_array), intent(out) :: output
        integer, intent(in) :: width, height
        integer(c_int), intent(out) :: status
        type(mlx_function) :: callback
        type(mlx_array), allocatable :: outputs(:)
        integer :: st
        if (.not. ready) then
            callback = mlx_function(grayscale_graph)
            ! Fixed-shape compilation retraces for new shapes, reuses fresh data.
            compiled = mlx_compile(callback)
            ready = .true.
        end if
        call compiled%apply([input], outputs, status=st)
        status = int(st, c_int)
        if (st == 0) output = outputs(1)
    end subroutine resident_graph

    subroutine grayscale_graph(inputs, outputs, status)
        type(mlx_array), intent(in) :: inputs(:)
        type(mlx_array), allocatable, intent(out) :: outputs(:)
        integer, intent(out) :: status
        allocate(outputs(1))
        outputs(1) = mlx_astype(weighted_gray(inputs(1)), MLX_DTYPES%uint8)
        status = 0
    end subroutine grayscale_graph

    subroutine grayscale_mlx_reset_cache() bind(C, name='grayscale_mlx_reset_cache')
        call compiled%kill()
        ready = .false.
    end subroutine grayscale_mlx_reset_cache

    integer(c_int) function grayscale_mlx_setup_count() result(n) bind(C, name='grayscale_mlx_setup_count')
        n = 0_c_int
        if (ready) n = 1_c_int
    end function grayscale_mlx_setup_count

    integer(c_int) function grayscale_mlx_trace_count() result(n) bind(C, name='grayscale_mlx_trace_count')
        n = 0_c_int
        if (ready) n = int(compiled%trace_count(), c_int)
    end function grayscale_mlx_trace_count
end module grayscale_mlx_ops_backend
