module eye_backend
    use, intrinsic :: iso_fortran_env, only: int64
    use mlxf, only: mlx_array, mlx_from, mlx_astype, mlx_argsort, mlx_take_along_dim, reshape, MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    type(mlx_array), save :: ordinal,bias,scale
contains
    subroutine prepare(n,b,status)
        integer, intent(in) :: n,b
        integer, intent(out) :: status
        integer :: i
        ordinal=reshape(mlx_from([(int(i,int64),i=0,n-1)]),[n,1])
        bias=mlx_from(2147483648_int64)
        scale=mlx_from(4294967296_int64)
        status=0
    end subroutine
    subroutine execute(keys,positions,sorted_keys,sorted_positions,n,b,status)
        type(mlx_array), intent(in) :: keys,positions
        type(mlx_array), intent(out) :: sorted_keys,sorted_positions
        integer, intent(in) :: n,b
        integer, intent(out) :: status
        type(mlx_array) :: composite,order
        ! Preserve uint32 ordering and make ties follow input order even if argsort is unstable.
        composite=(mlx_astype(keys,MLX_DTYPES%int64)-bias)*scale+ordinal
        order=mlx_argsort(composite,dim=1)
        sorted_keys=mlx_take_along_dim(keys,order,dim=1)
        sorted_positions=mlx_take_along_dim(positions,order,dim=1)
        status=0
    end subroutine
    subroutine release()
        call ordinal%kill()
        call bias%kill()
        call scale%kill()
    end subroutine
end module
