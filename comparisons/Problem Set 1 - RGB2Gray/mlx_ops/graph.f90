module mlx_grayscale_graph
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf, only: mlx_array, mlx_astype, mlx_slice, reshape, MLX_DTYPES
    implicit none
    private
    public :: weighted_gray
contains
    function weighted_gray(input) result(weighted)
        type(mlx_array), intent(in) :: input
        type(mlx_array) :: channels, red, green, blue, weighted
        integer :: n
        n = int(input%size() / 4)
        channels = mlx_astype(input, MLX_DTYPES%float32)
        red = mlx_slice(channels, [1, 1], [1, n])
        green = mlx_slice(channels, [2, 1], [2, n])
        blue = mlx_slice(channels, [3, 1], [3, n])
        weighted = 0.299_real32*red + 0.587_real32*green + 0.114_real32*blue
        weighted = reshape(weighted, [n])
    end function weighted_gray
end module mlx_grayscale_graph
