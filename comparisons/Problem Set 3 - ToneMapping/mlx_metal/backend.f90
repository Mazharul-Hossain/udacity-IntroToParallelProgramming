module tone_backend
    use, intrinsic :: iso_fortran_env, only: int32
    use mlxf, only: mlx_array,mlx_custom_kernel,mlx_custom_kernel_spec,mlx_from,MLX_DTYPES
    implicit none
    private
    public :: prepare,execute,release
    type(mlx_custom_kernel),save :: partial_kernel,reduce_kernel,hist_kernel,scan_kernel
    type(mlx_array),save :: meta
    character(len=:),allocatable,save :: partial_source,reduce_source,hist_source,scan_source
    integer,parameter :: histogram_chunk=1024

contains

    subroutine load_source(name,source,status)
        character(len=*),intent(in) :: name
        character(len=:),allocatable,intent(inout) :: source
        integer,intent(out) :: status
        integer :: unit,length
        status=0
        if(allocated(source))return
        inquire(file=TONE_SHADER_DIR//'/'//name,size=length,iostat=status)
        if(status/=0)return
        if(length<1)then
            status=1
            return
        end if
        open(newunit=unit,file=TONE_SHADER_DIR//'/'//name,access='stream',form='unformatted',status='old',iostat=status)
        if(status/=0)return
        allocate(character(len=length)::source)
        read(unit,iostat=status)source
        close(unit)
        if(status/=0)deallocate(source)
    end subroutine

    subroutine prepare(n,b,m,status)
        integer,intent(in) :: n,b,m
        integer,intent(out) :: status
        type(mlx_custom_kernel_spec) :: p,r,h,s
        integer :: groups
        call load_source('partial.metal',partial_source,status)
        if(status/=0)return
        call load_source('reduce.metal',reduce_source,status)
        if(status/=0)return
        call load_source('histogram.metal',hist_source,status)
        if(status/=0)return
        call load_source('scan.metal',scan_source,status)
        if(status/=0)return
        meta=mlx_from(int([n,b,m,histogram_chunk],int32))
        groups=(n+255)/256
        p%name='tone_partial';p%source=partial_source
        p%input_names=[character(len=4)::'lum','meta'];p%output_names=['partial']
        p%output_shapes=[2,groups,b];p%output_dtypes=[MLX_DTYPES%float32]
        p%grid=[256*groups*b,1,1];p%threadgroup=[256,1,1]
        partial_kernel=mlx_custom_kernel(p)
        r%name='tone_limits';r%source=reduce_source
        r%input_names=[character(len=7)::'partial','meta'];r%output_names=['limits']
        r%output_shapes=[2,b];r%output_dtypes=[MLX_DTYPES%float32]
        r%grid=[256*b,1,1];r%threadgroup=[256,1,1]
        reduce_kernel=mlx_custom_kernel(r)
        h%name='tone_hist';h%source=hist_source
        h%input_names=[character(len=6)::'lum','limits','meta'];h%output_names=['hist']
        h%output_shapes=[m,b];h%output_dtypes=[MLX_DTYPES%uint32]
        h%grid=[256*((n+histogram_chunk-1)/histogram_chunk)*b,1,1];h%threadgroup=[256,1,1]
        h%atomic_outputs=.true.;h%init_value=0.
        hist_kernel=mlx_custom_kernel(h)
        s%name='tone_scan';s%source=scan_source
        s%input_names=[character(len=4)::'hist','meta'];s%output_names=['cdf']
        s%output_shapes=[m,b];s%output_dtypes=[MLX_DTYPES%uint32]
        s%grid=[256*b,1,1];s%threadgroup=[256,1,1]
        scan_kernel=mlx_custom_kernel(s)
        status=0
    end subroutine

    subroutine execute(input,cdf,ranges,status)
        type(mlx_array),intent(in) :: input
        type(mlx_array),intent(out) :: cdf,ranges
        integer,intent(out) :: status
        type(mlx_array),allocatable :: outputs(:)
        type(mlx_array) :: hist,partial
        call partial_kernel%apply([input,meta],outputs,status=status)
        if(status/=0)return
        partial=outputs(1)
        deallocate(outputs)
        call reduce_kernel%apply([partial,meta],outputs,status=status)
        if(status/=0)return
        ranges=outputs(1)
        deallocate(outputs)
        call hist_kernel%apply([input,ranges,meta],outputs,status=status)
        if(status/=0)return
        hist=outputs(1)
        deallocate(outputs)
        call scan_kernel%apply([hist,meta],outputs,status=status)
        if(status==0)cdf=outputs(1)
    end subroutine

    subroutine release()
        call partial_kernel%kill()
        call reduce_kernel%kill()
        call hist_kernel%kill()
        call scan_kernel%kill()
        call meta%kill()
    end subroutine
end module
