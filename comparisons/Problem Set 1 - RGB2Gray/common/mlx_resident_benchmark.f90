! Benchmark-only interface: input stays in MLX; rebuild/evaluate output every step.
module grayscale_resident_benchmark
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t
    use mlxf, only: mlx_array, mlx_eval
    use mlx_grayscale_support, only: prepare_rgba, copy_gray
#ifdef GRAYSCALE_RESIDENT_OPS
    use grayscale_mlx_ops_backend, only: resident_graph
#else
    use grayscale_mlx_metal_backend, only: resident_graph
#endif
    implicit none
    type(mlx_array), save :: input, output
    integer, save :: w = 0, h = 0, n = 0
contains
    integer(c_int) function resident_begin(rgba, width, height) result(status) bind(C)
        integer(c_int8_t), intent(in) :: rgba(4, *)
        integer(c_int), value :: width, height
        integer :: st
        call resident_end()
        call prepare_rgba(rgba, width, height, input, n, status)
        if (status /= 0_c_int) return
        call mlx_eval(input, status=st)
        status = int(st, c_int)
        w = int(width)
        h = int(height)
    end function resident_begin

    integer(c_int) function resident_step() result(status) bind(C)
        integer :: st
        status = 1_c_int
        if (w < 1 .or. h < 1) return
        ! Discard the old output and construct a fresh graph, avoiding lazy-result reuse.
        call output%kill()
        call resident_graph(input, output, w, h, status)
        if (status /= 0_c_int) return
        call mlx_eval(output, status=st)
        status = int(st, c_int)
    end function resident_step

    integer(c_int) function resident_read(gray) result(status) bind(C)
        integer(c_int8_t), intent(out) :: gray(*)
        call copy_gray(gray, output, n, status)
    end function resident_read

    subroutine resident_end() bind(C)
        call output%kill()
        call input%kill()
        w = 0
        h = 0
        n = 0
    end subroutine resident_end
end module grayscale_resident_benchmark
