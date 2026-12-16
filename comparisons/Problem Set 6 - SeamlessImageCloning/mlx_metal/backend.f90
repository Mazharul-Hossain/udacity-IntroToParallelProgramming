module clone_backend
    use mlxf
    implicit none
    private
    public :: prepare,advance,release
    type(mlx_custom_kernel), save :: kernel
    type(mlx_array), save :: meta
    character(len=:), allocatable, save :: source_text

contains

    subroutine prepare(w,h,b,status)
        integer, intent(in) :: w,h,b
        integer, intent(out) :: status
        type(mlx_custom_kernel_spec) :: spec
        integer :: unit,bytes
        status=0
        if(.not.allocated(source_text))then
            open(newunit=unit,file=CLONE_SHADER,access='stream',form='unformatted',status='old',iostat=status)
            if(status/=0)return
            inquire(unit=unit,size=bytes,iostat=status)
            if(status==0.and.bytes>0)then
                allocate(character(len=bytes)::source_text)
                read(unit,iostat=status)source_text
                if(status/=0)deallocate(source_text)
            else
                status=1
            end if
            close(unit)
            if(status/=0)return
        end if
        meta=mlx_from([w,h,b])
        spec%name='clone_jacobi'
        spec%source=source_text
        spec%input_names=[character(len=8)::'previous','inside','forcing','boundary','meta']
        spec%output_names=['next']
        spec%output_shapes=[3,w,h,b]
        spec%output_dtypes=[MLX_DTYPES%float32]
        spec%grid=[3*w*h*b,1,1]
        spec%threadgroup=[256,1,1]
        kernel=mlx_custom_kernel(spec)
    end subroutine

    subroutine advance(guess,inside,g,boundary,next,status)
        type(mlx_array), intent(in) :: guess,inside,g,boundary
        type(mlx_array), intent(out) :: next
        integer, intent(out) :: status
        type(mlx_array), allocatable :: results(:)
        call kernel%apply([guess,inside,g,boundary,meta],results,status=status)
        if(status==0)next=results(1)
    end subroutine

    subroutine release()
        call kernel%kill()
        call meta%kill()
    end subroutine
end module
