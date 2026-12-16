module blur_backend
    use, intrinsic :: iso_fortran_env, only: real32,int32
    use mlxf, only: mlx_array,mlx_custom_kernel,mlx_custom_kernel_spec,mlx_from, &
        reshape,MLX_DTYPES
    implicit none
    type(mlx_custom_kernel), save :: kernel
    type(mlx_array), save :: weights,info
    character(len=:),allocatable,save :: source
    integer,save :: n=0
contains
    subroutine prepare(width,height,batch,k,filter,status)
        integer,intent(in) :: width,height,batch,k
        real(real32),intent(in) :: filter(:)
        integer,intent(out) :: status
        type(mlx_custom_kernel_spec) :: spec
        integer :: unit,length
        status=1
        if(.not.allocated(source))then
            inquire(file=BLUR_METAL_SOURCE,size=length,iostat=status)
            if(status/=0)return
            if(length<1)then
                status=1
                return
            end if
            open(newunit=unit,file=BLUR_METAL_SOURCE,access='stream',form='unformatted', &
                status='old',iostat=status)
            if(status/=0)return
            allocate(character(len=length)::source)
            read(unit,iostat=status)source
            close(unit)
            if(status/=0)then
                deallocate(source)
                return
            end if
        end if
        n=width*height*batch
        spec%name='udacity_blur'
        spec%source=source
        spec%input_names=[character(len=7)::'rgba','weights','info']
        spec%output_names=['blurred']
        spec%output_shapes=[4*n]
        spec%output_dtypes=[MLX_DTYPES%uint8]
        spec%grid=[n,1,1]
        spec%threadgroup=[256,1,1]
        kernel=mlx_custom_kernel(spec)
        weights=mlx_from(filter)
        info=mlx_from(int([width,height,batch,k],int32))
        status=0
    end subroutine
    subroutine execute(input,output,status)
        type(mlx_array),intent(in) :: input
        type(mlx_array),intent(out) :: output
        integer,intent(out) :: status
        type(mlx_array),allocatable :: outputs(:)
        call kernel%apply([input,weights,info],outputs,status=status)
        if(status==0)output=reshape(outputs(1),[4,n])
    end subroutine
    subroutine release()
        call kernel%kill()
        call weights%kill()
        call info%kill()
        ! Retain source text; release all MLX resources, no output pixels cached.
        n=0
    end subroutine
end module
