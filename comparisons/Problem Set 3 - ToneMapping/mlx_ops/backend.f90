module tone_backend
    use, intrinsic :: iso_fortran_env, only: real32,int32
    use mlxf, only: mlx_array,mlx_from,mlx_full,mlx_astype,mlx_clip,mlx_scatter_add, &
        mlx_cumsum,mlx_concatenate,reshape,minval,maxval,merge,MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    integer,save :: n=0,b=0,m=0
    type(mlx_array),save :: offsets

contains

    subroutine prepare(size,batch,bins,status)
        integer,intent(in) :: size,batch,bins
        integer,intent(out) :: status
        integer(int32),allocatable :: base(:,:)
        integer :: j
        n=size;b=batch;m=bins
        allocate(base(1,b))
        do j=1,b
            base(1,j)=(j-1)*m
        end do
        offsets=mlx_from(base)
        status=0
    end subroutine

    subroutine execute(input,cdf,ranges,status)
        type(mlx_array),intent(in) :: input
        type(mlx_array),intent(out) :: cdf,ranges
        integer,intent(out) :: status
        type(mlx_array) :: lo,hi,span,safe,one,mask,scaled,idx,zero,updates,hist,flatidx
        lo=minval(input,dim=1,keepdims=.true.)
        hi=maxval(input,dim=1,keepdims=.true.)
        span=hi-lo
        one=mlx_full([1,b],1._real32)
        mask=span==0._real32
        safe=merge(one,span,mask)
        scaled=((input-lo)/safe)*real(m,real32)
        idx=mlx_astype(mlx_clip(scaled,0._real32,real(m-1,real32)),MLX_DTYPES%int32)
        idx=idx+1+offsets
        flatidx=reshape(idx,[n*b])
        zero=mlx_full([m*b],0,dtype=MLX_DTYPES%uint32)
        updates=mlx_full([n*b],1,dtype=MLX_DTYPES%uint32)
        hist=mlx_scatter_add(zero,flatidx,updates,dim=1)
        hist=reshape(hist,[m,b])
        cdf=mlx_cumsum(hist,dim=1,inclusive=.false.)
        ranges=mlx_concatenate([lo,hi],dim=1)
        status=0
    end subroutine

    subroutine release()
        call offsets%kill()
        n=0;b=0;m=0
    end subroutine
end module
