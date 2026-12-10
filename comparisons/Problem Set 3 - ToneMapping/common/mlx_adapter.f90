module tone_adapter
    use, intrinsic :: iso_c_binding, only: c_int,c_float
    use mlxf, only: mlx_array,mlx_from,mlx_to,mlx_eval,mlx_bitcast,reshape, &
        mlx_set_default_device,mlx_device_count,mlx_synchronize,mlx_live_count, &
        mlxf_runtime_description,MLX_DEVICES,MLX_DTYPES
    use tone_backend, only: prepare,execute,release
    implicit none
    private
    public :: tone_begin,tone_step,tone_read,tone_end,tone_sync,tone_live_count
    type(mlx_array), save :: input,cdf,ranges
    integer, save :: n=0,b=0,m=0
    logical, save :: described=.false.

contains

    integer(c_int) function tone_begin(values,w,h,batch,bins) result(status) bind(C)
        real(c_float),intent(in) :: values(*)
        integer(c_int),value :: w,h,batch,bins
        type(mlx_array) :: flat
        integer :: st
        status=tone_end()
        status=1
        if(min(w,h,batch,bins)<1.or.bins>1024.or.batch>1024)return
        if(w>32000000/h/batch)return
        if(mlx_device_count(MLX_DEVICES%gpu)<1)return
        call mlx_set_default_device(MLX_DEVICES%gpu,status=st)
        if(st/=0)return
        n=w*h;b=batch;m=bins
        flat=mlx_from(values(1:n*b))
        input=reshape(flat,[n,b])
        call mlx_eval(input,status=st)
        if(st/=0)return
        call prepare(n,b,m,st)
        status=st
        if(.not.described)then
            write(*,'(a)')mlxf_runtime_description()
            described=.true.
        end if
    end function

    integer(c_int) function tone_step() result(status) bind(C)
        integer :: st
        status=1
        if(n<1)return
        call cdf%kill()
        call ranges%kill()
        call execute(input,cdf,ranges,st)
        if(st==0)call mlx_eval([cdf,ranges],status=st)
        status=st
    end function

    integer(c_int) function tone_read(counts,bounds) result(status) bind(C)
        integer(c_int),intent(out) :: counts(*)
        real(c_float),intent(out) :: bounds(*)
        type(mlx_array) :: bits,flat
        integer :: st
        status=1
        if(n<1)return
        bits=mlx_bitcast(reshape(cdf,[m*b]),MLX_DTYPES%int32)
        call mlx_to(counts(1:m*b),bits,status=st)
        if(st/=0)return
        flat=reshape(ranges,[2*b])
        call mlx_to(bounds(1:2*b),flat,status=st)
        status=st
    end function

    integer(c_int) function tone_end() result(status) bind(C)
        call cdf%kill()
        call ranges%kill()
        call input%kill()
        call release()
        n=0;b=0;m=0;status=0
    end function

    integer(c_int) function tone_sync() result(status) bind(C)
        integer :: st
        call mlx_synchronize(status=st)
        status=st
    end function

    integer(c_int) function tone_live_count() result(count) bind(C)
        count=mlx_live_count()
    end function
end module
