module clone_mlx_adapter
    use, intrinsic :: iso_c_binding, only: c_int,c_int8_t
    use, intrinsic :: iso_fortran_env, only: int64,error_unit
    use mlxf
    use clone_backend, only: prepare,advance,release
    use clone_problem, only: initialize,pack_output
    implicit none
    private
    type(mlx_array), save :: source,destination,output
    integer, save :: w=0,h=0,b=0,n=0
    logical, save :: described=.false.

contains

    integer(c_int) function clone_begin(s,d,width,height,batch) result(status) bind(C)
        integer(c_int8_t), intent(in) :: s(4,*),d(4,*)
        integer(c_int), value :: width,height,batch
        type(mlx_array) :: bytes
        integer :: st
        status=clone_end()
        status=1
        if(min(width,height,batch)<1.or.batch>64)return
        if(int(width,int64)>4000000_int64/int(height,int64)/int(batch,int64))return
        if(mlx_device_count(MLX_DEVICES%gpu)<1)return
        call mlx_set_default_device(MLX_DEVICES%gpu,status=st)
        if(st/=0)return
        w=width;h=height;b=batch;n=w*h*b
        bytes=mlx_from(s(:,1:n))
        source=mlx_bitcast(bytes,MLX_DTYPES%uint8)
        bytes=mlx_from(d(:,1:n))
        destination=mlx_bitcast(bytes,MLX_DTYPES%uint8)
        call mlx_eval([source,destination],status=st)
        if(st==0)call prepare(w,h,b,st)
        status=st
        if(.not.described)then
            write(*,'(a)')mlxf_runtime_description()
            described=.true.
        end if
    end function

    integer(c_int) function clone_step() result(status) bind(C)
        type(mlx_array) :: guess,inside,g,boundary,next
        integer :: st,iteration
        status=1
        if(n<1)return
        call output%kill()
        call initialize(source,destination,w,h,b,guess,inside,g,boundary,st)
        if(st==0)then
            do iteration=1,800
                call advance(guess,inside,g,boundary,next,st)
                if(st/=0)exit
                guess=next
                ! Bound lazy graph depth without copying intermediate values to the CPU.
                call mlx_eval(guess,status=st)
                if(st/=0)exit
            end do
        end if
        if(st==0)then
            output=pack_output(guess,inside,destination,w,h,b)
            call mlx_eval(output,status=st)
        end if
        status=st
        if(st/=0)write(error_unit,'(a)')mlx_last_error()
    end function

    integer(c_int) function clone_read(rgba) result(status) bind(C)
        integer(c_int8_t), intent(out) :: rgba(4,*)
        type(mlx_array) :: bytes
        integer :: st
        status=1
        if(n<1)return
        bytes=mlx_bitcast(output,MLX_DTYPES%int8)
        call mlx_to(rgba(:,1:n),bytes,status=st)
        status=st
    end function

    integer(c_int) function clone_end() result(status) bind(C)
        call output%kill()
        call source%kill()
        call destination%kill()
        call release()
        w=0;h=0;b=0;n=0
        status=0
    end function

    integer(c_int) function clone_sync() result(status) bind(C)
        integer :: st
        call mlx_synchronize(status=st)
        status=st
    end function

    integer(c_int) function clone_live() result(count) bind(C)
        count=mlx_live_count()
    end function
end module
