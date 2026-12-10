module blur_backend
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf, only: mlx_array, mlx_function, mlx_compile, mlx_from, mlx_astype, mlx_pad, mlx_slice, mlx_full, &
        mlx_concatenate, reshape, MLX_DTYPES
    implicit none
    integer, save :: w=0,h=0,b=0,k=0
    type(mlx_array), save :: weights
    type(mlx_function), save :: compiled
    logical, save :: ready=.false.

contains

    subroutine prepare(width,height,batch,filter_width,filter,status)
        integer, intent(in) :: width,height,batch,filter_width
        real(real32), intent(in) :: filter(:)
        integer, intent(out) :: status
        ! The callback captures this configuration; invalidate before changing it.
        call release()
        w=width;h=height;b=batch;k=filter_width
        ! Runtime input: do not generate a new CUDA kernel for every literal tap.
        weights=mlx_from(filter)
        status=0
    end subroutine

    subroutine execute(input,output,status)
        type(mlx_array), intent(in) :: input
        type(mlx_array), intent(out) :: output
        integer, intent(out) :: status
        type(mlx_function) :: callback
        type(mlx_array), allocatable :: outputs(:)
        if(.not.ready) then
            callback=mlx_function(blur_graph)
            compiled=mlx_compile(callback)
            ready=.true.
        end if
        call compiled%apply([input,weights],outputs,status=status)
        if(status==0) output=outputs(1)
    end subroutine

    subroutine blur_graph(inputs,outputs,status)
        type(mlx_array), intent(in) :: inputs(:)
        type(mlx_array), allocatable, intent(out) :: outputs(:)
        integer, intent(out) :: status
        type(mlx_array) :: channels,padded,accum,window,rgb,alpha,weight
        integer :: x,y,p,tap
        ! Fortran dimensions: channel,x,y,image. Pad spatial axes only.
        channels=mlx_slice(reshape(inputs(1),[4,w,h,b]),[1,1,1,1],[3,w,h,b])
        channels=mlx_astype(channels,MLX_DTYPES%float32)
        p=k/2
        padded=mlx_pad(channels,[0,p,p,0],[0,p,p,0],mode='edge')
        accum=mlx_full([3,w,h,b],0._real32)
        do y=1,k
            do x=1,k
                window=mlx_slice(padded,[1,x,y,1],[3,x+w-1,y+h-1,b])
                tap=(y-1)*k+x
                weight=mlx_slice(inputs(2),[tap],[tap])
                accum=accum+window*weight
            end do
        end do
        rgb=mlx_astype(accum,MLX_DTYPES%uint8)
        alpha=mlx_full([1,w,h,b],255,dtype=MLX_DTYPES%uint8)
        allocate(outputs(1))
        outputs(1)=reshape(mlx_concatenate([rgb,alpha],dim=1),[4,w*h*b])
        status=0
    end subroutine

    subroutine release()
        call compiled%kill()
        ready=.false.
        call weights%kill()
        w=0;h=0;b=0;k=0
    end subroutine
end module
