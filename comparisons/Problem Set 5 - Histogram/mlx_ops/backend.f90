module histogram_backend
    use mlxf, only: mlx_array, mlx_from, mlx_full, mlx_scatter_add, reshape, MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    type(mlx_array), save :: offsets
contains
    subroutine prepare(n,bins,frames,status)
        integer, intent(in) :: n,bins,frames
        integer, intent(out) :: status
        integer :: frame
        ! One-based indices into the flattened, frame-major output.
        offsets=reshape(mlx_from([(frame*bins+1,frame=0,frames-1)]),[1,frames])
        status=0
    end subroutine
    subroutine execute(values,counts,n,bins,frames,status)
        type(mlx_array), intent(in) :: values
        type(mlx_array), intent(out) :: counts
        integer, intent(in) :: n,bins,frames
        integer, intent(out) :: status
        type(mlx_array) :: indices,zero,ones
        indices=reshape(reshape(values,[n,frames])+offsets,[n*frames])
        zero=mlx_full([bins*frames],0,dtype=MLX_DTYPES%uint32)
        ones=mlx_full([n*frames],1,dtype=MLX_DTYPES%uint32)
        counts=mlx_scatter_add(zero,indices,ones,dim=1)
        status=0
    end subroutine
    subroutine release()
        call offsets%kill()
    end subroutine
end module
