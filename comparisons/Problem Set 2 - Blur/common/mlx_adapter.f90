module blur_mlx_adapter
    use, intrinsic :: iso_c_binding, only: c_int, c_int8_t, c_float
    use, intrinsic :: iso_fortran_env, only: error_unit, int64
    use mlxf, only: mlx_array, mlx_from, mlx_to, mlx_bitcast, mlx_astype, mlx_eval, &
        mlx_synchronize, mlx_live_count, mlx_device_count, mlx_set_default_device, &
        mlx_last_error, mlxf_runtime_description, MLX_DEVICES, MLX_DTYPES
    use blur_backend, only: prepare, execute, release
    implicit none
    type(mlx_array), save :: input, output
    integer, save :: w=0,h=0,b=0,n=0
    logical, save :: described=.false.
contains
    integer(c_int) function blur_begin(rgba,filter,width,height,batch,k) result(status) bind(C)
        integer(c_int8_t), intent(in) :: rgba(4,*)
        real(c_float), intent(in) :: filter(*)
        integer(c_int), value :: width,height,batch,k
        type(mlx_array) :: bytes
        integer :: st
        status=blur_end()
        if(status/=0) return
        status=1
        if(min(width,height,batch,k)<1.or.mod(k,2)==0.or.k>31) return
        ! Prove the bound before multiplying, including extreme C integer inputs.
        if(int(width,int64)>32000000_int64/int(height,int64)/int(batch,int64)) return
        if(mlx_device_count(MLX_DEVICES%gpu)<1) return
        call mlx_set_default_device(MLX_DEVICES%gpu,status=st)
        if(st/=0) return
        w=width;h=height;b=batch;n=w*h*b
        bytes=mlx_from(rgba(:,1:n))
        input=mlx_bitcast(bytes,MLX_DTYPES%uint8)
        call mlx_eval(input,status=st)
        if(st/=0) return
        call prepare(w,h,b,int(k),filter(1:k*k),st)
        status=int(st,c_int)
        if(.not.described) then
            write(*,'(a)') mlxf_runtime_description()
            described=.true.
        end if
    end function
    integer(c_int) function blur_step() result(status) bind(C)
        integer :: st
        status=1
        if(n<1) return
        call output%kill()
        call execute(input,output,st)
        if(st==0) call mlx_eval(output,status=st)
        status=st
        if(st/=0) write(error_unit,'(a)') mlx_last_error()
    end function
    integer(c_int) function blur_read(rgba) result(status) bind(C)
        integer(c_int8_t), intent(out) :: rgba(4,*)
        type(mlx_array) :: bytes
        integer :: st
        status=1
        if(n<1) return
        bytes=mlx_bitcast(output,MLX_DTYPES%int8)
        call mlx_to(rgba(:,1:n),bytes,status=st)
        status=st
    end function
    integer(c_int) function blur_end() result(status) bind(C)
        call output%kill()
        call input%kill()
        call release()
        w=0;h=0;b=0;n=0;status=0
    end function
    integer(c_int) function blur_sync() result(status) bind(C)
        integer :: st
        call mlx_synchronize(status=st)
        status=st
    end function
    integer(c_int) function blur_live_count() result(count) bind(C)
        count=mlx_live_count()
    end function
end module
