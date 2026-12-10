module mlx_grayscale_graph
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf, only: mlx_array, mlx_astype, mlx_slice, MLX_DTYPES
    implicit none
    private
    public :: weighted_channels
contains
    subroutine weighted_channels(input, red, green, blue)
        type(mlx_array), intent(in) :: input
        type(mlx_array), intent(out) :: red, green, blue
        integer :: n
        n = int(input%size() / 4)
        ! Select bytes first: alpha never needs a float32 allocation/conversion.
        red = mlx_astype(mlx_slice(input, [1, 1], [1, n]), MLX_DTYPES%float32)
        green = mlx_astype(mlx_slice(input, [2, 1], [2, n]), MLX_DTYPES%float32)
        blue = mlx_astype(mlx_slice(input, [3, 1], [3, n]), MLX_DTYPES%float32)
        ! Only products are compiled together; additions follow materialization.
        red = 0.299_real32*red
        green = 0.587_real32*green
        blue = 0.114_real32*blue
    end subroutine weighted_channels
end module mlx_grayscale_graph
