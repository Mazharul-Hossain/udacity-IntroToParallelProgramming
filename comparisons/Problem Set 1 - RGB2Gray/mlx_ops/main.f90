module grayscale_mlx_ops_backend
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t
    use mlxf, only: mlx_array, mlx_astype, MLX_DTYPES
    use mlx_grayscale_graph, only: weighted_gray
    use mlx_grayscale_support, only: prepare_rgba, copy_gray
    implicit none
contains
    integer(c_int) function grayscale_mlx_convert(rgba, gray, width, height) &
            result(status) bind(C, name='grayscale_mlx_convert')
        integer(c_int8_t), intent(in) :: rgba(4, *)
        integer(c_int8_t), intent(out) :: gray(*)
        integer(c_int), value, intent(in) :: width, height
        type(mlx_array) :: input, weighted
        integer :: n
        call prepare_rgba(rgba, width, height, input, n, status)
        if (status /= 0_c_int) return
        weighted = weighted_gray(input)
        call copy_gray(gray, weighted, n, status)
    end function grayscale_mlx_convert
    subroutine resident_graph(input, output, width, height, status)
        type(mlx_array), intent(in) :: input
        type(mlx_array), intent(out) :: output
        integer, intent(in) :: width, height
        integer(c_int), intent(out) :: status
        output = mlx_astype(weighted_gray(input), MLX_DTYPES%uint8)
        status = 0_c_int
    end subroutine resident_graph

    subroutine grayscale_mlx_reset_cache() bind(C, name='grayscale_mlx_reset_cache')
    end subroutine grayscale_mlx_reset_cache

    integer(c_int) function grayscale_mlx_setup_count() result(n) bind(C, name='grayscale_mlx_setup_count')
        n = 0_c_int
    end function grayscale_mlx_setup_count

    integer(c_int) function grayscale_mlx_trace_count() result(n) bind(C, name='grayscale_mlx_trace_count')
        n = 0_c_int
    end function grayscale_mlx_trace_count
end module grayscale_mlx_ops_backend
