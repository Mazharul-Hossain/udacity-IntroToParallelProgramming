module mlx_grayscale_graph
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf, only: mlx_array, mlx_astype, mlx_slice, reshape, MLX_DTYPES
    implicit none
    private
    public :: weighted_gray
contains
    function weighted_gray(input) result(weighted)
        type(mlx_array), intent(in) :: input
        type(mlx_array) :: red, green, blue, weighted
        integer :: n
        n = int(input%size() / 4)
        ! Select bytes first: alpha never needs a float32 allocation/conversion.
        red = mlx_astype(mlx_slice(input, [1, 1], [1, n]), MLX_DTYPES%float32)
        green = mlx_astype(mlx_slice(input, [2, 1], [2, n]), MLX_DTYPES%float32)
        blue = mlx_astype(mlx_slice(input, [3, 1], [3, n]), MLX_DTYPES%float32)
        weighted = 0.299_real32*red + 0.587_real32*green + 0.114_real32*blue
        weighted = reshape(weighted, [n])
    end function weighted_gray
end module mlx_grayscale_graph
