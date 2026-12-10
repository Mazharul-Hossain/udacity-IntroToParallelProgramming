module eye_adapter
    use, intrinsic :: iso_c_binding, only: c_int
    use mlxf, only: mlx_array, mlx_from, mlx_to, mlx_eval, mlx_synchronize, mlx_live_count, &
        mlx_bitcast, reshape, mlx_device_count, mlx_set_default_device, mlxf_runtime_description, MLX_DEVICES, MLX_DTYPES
    use eye_backend, only: prepare, execute, release
    implicit none
    private
    type(mlx_array), save :: keys, positions, sorted_keys, sorted_positions
    integer, save :: count=0, frames=0
    logical, save :: described=.false.
contains
    integer(c_int) function eye_begin(k,p,n,b) result(status) bind(C)
        integer(c_int), intent(in) :: k(*), p(*)
        integer(c_int), value :: n,b
        integer :: st
        status=eye_end()
        status=1
        if(min(n,b)<1)return
        if(n>16000000/b)return
        if(mlx_device_count(MLX_DEVICES%gpu)<1)return
        call mlx_set_default_device(MLX_DEVICES%gpu,status=st)
        if(st/=0)return
        keys=reshape(mlx_bitcast(mlx_from(k(1:n*b)),MLX_DTYPES%uint32),[n,b])
        positions=reshape(mlx_bitcast(mlx_from(p(1:n*b)),MLX_DTYPES%uint32),[n,b])
        call mlx_eval([keys,positions],status=st)
        if(st==0)call prepare(int(n),int(b),st)
        status=st
        if(st/=0)return
        count=n
        frames=b
        if(.not.described)then
            write(*,'(a)')mlxf_runtime_description()
            described=.true.
        end if
    end function
    integer(c_int) function eye_step() result(status) bind(C)
        integer :: st
        status=1
        if(count==0)return
        call sorted_keys%kill()
        call sorted_positions%kill()
        call execute(keys,positions,sorted_keys,sorted_positions,count,frames,st)
        if(st==0)call mlx_eval([sorted_keys,sorted_positions],status=st)
        status=st
    end function
    integer(c_int) function eye_read(k,p) result(status) bind(C)
        integer(c_int), intent(out) :: k(*),p(*)
        type(mlx_array) :: bits
        integer :: st,n
        status=1
        if(count==0)return
        n=count*frames
        bits=mlx_bitcast(reshape(sorted_keys,[n]),MLX_DTYPES%int32)
        call mlx_to(k(1:n),bits,status=st)
        status=st
        if(st/=0)return
        bits=mlx_bitcast(reshape(sorted_positions,[n]),MLX_DTYPES%int32)
        call mlx_to(p(1:n),bits,status=st)
        status=st
    end function
    integer(c_int) function eye_end() result(status) bind(C)
        call sorted_keys%kill()
        call sorted_positions%kill()
        call keys%kill()
        call positions%kill()
        call release()
        count=0
        frames=0
        status=0
    end function
    integer(c_int) function eye_sync() result(status) bind(C)
        integer :: st
        call mlx_synchronize(status=st)
        status=st
    end function
    integer(c_int) function eye_live() result(n) bind(C)
        n=mlx_live_count()
    end function
end module
