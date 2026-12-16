module histogram_backend
    use mlxf, only: mlx_array, mlx_custom_kernel, mlx_custom_kernel_spec, mlx_from, MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    type(mlx_custom_kernel), save :: kernel
    type(mlx_array), save :: meta
    character(len=:), allocatable, save :: source
contains
    subroutine prepare(n,bins,frames,status)
        integer, intent(in) :: n,bins,frames
        integer, intent(out) :: status
        type(mlx_custom_kernel_spec) :: spec
        integer :: unit,bytes
        status=0
        bytes=0
        if(.not.allocated(source))then
            open(newunit=unit,file=HIST_SHADER,access='stream',form='unformatted',status='old',iostat=status)
            if(status/=0)return
            inquire(unit=unit,size=bytes,iostat=status)
            if(status==0.and.bytes>0)then
                allocate(character(len=bytes)::source)
                read(unit,iostat=status)source
                if(status/=0)deallocate(source)
            else
                status=1
            end if
            close(unit)
            if(status/=0)return
        end if
        meta=mlx_from([n,bins])
        spec%name='histogram_shared'
        spec%source=source
        spec%input_names=[character(len=6)::'values','meta']
        spec%output_names=['counts']
        spec%output_shapes=[bins*frames]
        spec%output_dtypes=[MLX_DTYPES%uint32]
        spec%grid=[256*((n+255)/256)*frames,1,1]
        spec%threadgroup=[256,1,1]
        spec%atomic_outputs=.true.
        spec%init_value=0.
        kernel=mlx_custom_kernel(spec)
    end subroutine
    subroutine execute(values,counts,n,bins,frames,status)
        type(mlx_array), intent(in) :: values
        type(mlx_array), intent(out) :: counts
        integer, intent(in) :: n,bins,frames
        integer, intent(out) :: status
        type(mlx_array), allocatable :: out(:)
        call kernel%apply([values,meta],out,status=status)
        if(status==0)counts=out(1)
    end subroutine
    subroutine release()
        call meta%kill()
        call kernel%kill()
    end subroutine
end module
