module eye_backend
    use, intrinsic :: iso_fortran_env, only: int32
    use mlxf, only: mlx_array, mlx_custom_kernel, mlx_custom_kernel_spec, mlx_from, MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    type(mlx_custom_kernel), save :: kernel
    type(mlx_array), save :: meta
    type(mlx_array), allocatable, save :: passes(:)
    character(len=:), allocatable, save :: source
contains
    subroutine prepare(n,b,status)
        integer, intent(in) :: n,b
        integer, intent(out) :: status
        type(mlx_custom_kernel_spec) :: spec
        integer :: unit,bytes,stages,run,i
        status=0
        if(.not.allocated(source))then
            inquire(file=EYE_SHADER_DIR//'/merge.metal',size=bytes,iostat=status)
            if(status/=0)return
            if(bytes<1)then
                status=1
                return
            end if
            open(newunit=unit,file=EYE_SHADER_DIR//'/merge.metal',access='stream',form='unformatted', &
                status='old',iostat=status)
            if(status/=0)return
            allocate(character(len=bytes)::source)
            read(unit,iostat=status)source
            close(unit)
            if(status/=0)then
                deallocate(source)
                return
            end if
        end if
        stages=0
        run=1
        do while(run<n)
            stages=stages+1
            run=run*2
        end do
        allocate(passes(stages))
        do i=1,stages
            passes(i)=mlx_from(shiftl(1_int32,i-1))
        end do
        if(stages==0)return
        meta=mlx_from(int([n,b],int32))
        spec%name='redeye_stable_merge'
        spec%source=source
        spec%input_names=[character(len=9)::'keys','positions','meta','pass']
        spec%output_names=[character(len=13)::'out_keys','out_positions']
        spec%output_shapes=[n,b,n,b]
        spec%output_dtypes=[MLX_DTYPES%uint32,MLX_DTYPES%uint32]
        spec%grid=[n*b,1,1]
        spec%threadgroup=[256,1,1]
        kernel=mlx_custom_kernel(spec)
    end subroutine
    subroutine execute(keys,positions,sorted_keys,sorted_positions,n,b,status)
        type(mlx_array), intent(in) :: keys,positions
        type(mlx_array), intent(out) :: sorted_keys,sorted_positions
        integer, intent(in) :: n,b
        integer, intent(out) :: status
        type(mlx_array), allocatable :: out(:)
        integer :: i
        sorted_keys=keys
        sorted_positions=positions
        status=0
        do i=1,size(passes)
            call kernel%apply([sorted_keys,sorted_positions,meta,passes(i)],out,status=status)
            if(status/=0)return
            sorted_keys=out(1)
            sorted_positions=out(2)
        end do
    end subroutine
    subroutine release()
        if(allocated(passes))deallocate(passes)
        call meta%kill()
        call kernel%kill()
    end subroutine
end module
