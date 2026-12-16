! Shared array preparation/output conversion for both MLX implementations.
module clone_problem
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf
    implicit none
    private
    public :: initialize, pack_output

contains

    subroutine initialize(source,destination,w,h,b,guess,inside,g,boundary,status)
        type(mlx_array), intent(in) :: source,destination
        integer, intent(in) :: w,h,b
        type(mlx_array), intent(out) :: guess,inside,g,boundary
        integer, intent(out) :: status
        type(mlx_array) :: rgb,dst,mask,valid,zero,neighbor
        integer, allocatable :: spatial(:)
        integer :: x,y,j,offset,axis
        rgb=mlx_astype(mlx_slice(reshape(source,[4,w,h,b]),[1,1,1,1],[3,w,h,b]),MLX_DTYPES%float32)
        dst=mlx_astype(mlx_slice(reshape(destination,[4,w,h,b]),[1,1,1,1],[3,w,h,b]),MLX_DTYPES%float32)
        mask=any(rgb/=255._real32,dim=1,keepdims=.true.)
        allocate(spatial(w*h))
        spatial=0
        do y=2,h-1
            do x=2,w-1
                spatial((y-1)*w+x)=1
            end do
        end do
        valid=reshape(mlx_from(spatial),[1,w,h,1])/=0
        inside=mask.and.cshift(mask,-1,dim=2).and.cshift(mask,1,dim=2) &
            .and.cshift(mask,-1,dim=3).and.cshift(mask,1,dim=3).and.valid
        g=4._real32*rgb
        g=g-(cshift(rgb,-1,dim=2)+cshift(rgb,1,dim=2))
        g=g-(cshift(rgb,1,dim=3)+cshift(rgb,-1,dim=3))
        zero=mlx_full([3,w,h,b],0._real32)
        boundary=zero
        ! Match the CPU neighbor accumulation order: left, right, up, down.
        do j=1,4
            axis=2+(j-1)/2
            offset=merge(-1,1,mod(j,2)==1)
            neighbor=merge(zero,cshift(dst,offset,dim=axis),cshift(inside,offset,dim=axis))
            boundary=boundary+neighbor
        end do
        guess=rgb
        call mlx_eval([guess,inside,g,boundary],status=status)
    end subroutine

    function pack_output(guess,inside,destination,w,h,b) result(output)
        type(mlx_array), intent(in) :: guess,inside,destination
        integer, intent(in) :: w,h,b
        type(mlx_array) :: output,dst,rgb,alpha
        dst=reshape(destination,[4,w,h,b])
        rgb=merge(mlx_astype(guess,MLX_DTYPES%uint8), &
            mlx_slice(dst,[1,1,1,1],[3,w,h,b]),inside)
        alpha=mlx_slice(dst,[4,1,1,1],[4,w,h,b])
        output=reshape(mlx_concatenate([rgb,alpha],dim=1),[4,w*h*b])
    end function
end module
