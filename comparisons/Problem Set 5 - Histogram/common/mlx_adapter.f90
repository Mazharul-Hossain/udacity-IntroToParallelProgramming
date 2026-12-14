module histogram_adapter
    use, intrinsic :: iso_c_binding, only: c_int
    use mlxf, only: mlx_array, mlx_from, mlx_to, mlx_eval, mlx_synchronize, mlx_live_count, &
        mlx_bitcast, mlx_device_count, mlx_set_default_device, mlxf_runtime_description, MLX_DEVICES, MLX_DTYPES
    use histogram_backend, only: prepare, execute, release
    implicit none
    private
    type(mlx_array), save :: input, output
    integer, save :: count=0, bins=0, frames=0
    logical, save :: described=.false.
contains
    integer(c_int) function hist_begin(values,n,nbins,batch) result(status) bind(C)
        integer(c_int), intent(in) :: values(*)
        integer(c_int), value :: n,nbins,batch
        integer :: st
        status=hist_end()
        status=1
        if(min(n,nbins,batch)<1.or.nbins>1024.or.batch>1024)return
        if(n>16777216/batch)return
        if(mlx_device_count(MLX_DEVICES%gpu)<1)return
        call mlx_set_default_device(MLX_DEVICES%gpu,status=st)
        if(st/=0)return
        input=mlx_from(values(1:n*batch))
        call mlx_eval(input,status=st)
        if(st==0)call prepare(int(n),int(nbins),int(batch),st)
        status=st
        if(st/=0)return
        count=n
        bins=nbins
        frames=batch
        if(.not.described)then
            write(*,'(a)')mlxf_runtime_description()
            described=.true.
        end if
    end function
    integer(c_int) function hist_step() result(status) bind(C)
        integer :: st
        status=1
        if(count==0)return
        call output%kill()
        call execute(input,output,count,bins,frames,st)
        if(st==0)call mlx_eval(output,status=st)
        status=st
    end function
    integer(c_int) function hist_read(counts) result(status) bind(C)
        integer(c_int), intent(out) :: counts(*)
        type(mlx_array) :: bits
        integer :: st
        status=1
        if(count==0)return
        bits=mlx_bitcast(output,MLX_DTYPES%int32)
        call mlx_to(counts(1:bins*frames),bits,status=st)
        status=st
    end function
    integer(c_int) function hist_end() result(status) bind(C)
        call output%kill()
        call input%kill()
        call release()
        count=0
        bins=0
        frames=0
        status=0
    end function
    integer(c_int) function hist_sync() result(status) bind(C)
        integer :: st
        call mlx_synchronize(status=st)
        status=st
    end function
    integer(c_int) function hist_live() result(n) bind(C)
        n=mlx_live_count()
    end function
end module
