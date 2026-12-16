module clone_backend
    use, intrinsic :: iso_fortran_env, only: real32
    use mlxf
    implicit none
    private
    public :: prepare,advance,release
    type(mlx_function), save :: compiled
    logical, save :: ready=.false.

contains

    subroutine prepare(w,h,b,status)
        integer, intent(in) :: w,h,b
        integer, intent(out) :: status
        type(mlx_function) :: callback
        if(.not.ready)then
            callback=mlx_function(jacobi_graph)
            compiled=mlx_compile(callback)
            ready=.true.
        end if
        status=0
    end subroutine

    subroutine jacobi_graph(inputs,outputs,status)
        type(mlx_array), intent(in) :: inputs(:)
        type(mlx_array), allocatable, intent(out) :: outputs(:)
        integer, intent(out) :: status
        type(mlx_array) :: total,zero,term,candidate
        integer :: j,axis,offset
        zero=inputs(1)*0._real32
        total=zero
        do j=1,4
            axis=2+(j-1)/2
            offset=merge(-1,1,mod(j,2)==1)
            term=merge(cshift(inputs(1),offset,dim=axis),zero, &
                cshift(inputs(2),offset,dim=axis))
            total=total+term
        end do
        candidate=((total+inputs(4))+inputs(3))*0.25_real32
        allocate(outputs(1))
        outputs(1)=merge(mlx_clip(candidate,0._real32,255._real32),inputs(1),inputs(2))
        status=0
    end subroutine

    subroutine advance(guess,inside,g,boundary,next,status)
        type(mlx_array), intent(in) :: guess,inside,g,boundary
        type(mlx_array), intent(out) :: next
        integer, intent(out) :: status
        type(mlx_array), allocatable :: results(:)
        call compiled%apply([guess,inside,g,boundary],results,status=status)
        if(status==0)next=results(1)
    end subroutine

    subroutine release()
        call compiled%kill()
        ready=.false.
    end subroutine
end module
