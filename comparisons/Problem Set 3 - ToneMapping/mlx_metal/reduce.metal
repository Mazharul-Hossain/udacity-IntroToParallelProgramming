uint lane = thread_position_in_threadgroup.x, frame = threadgroup_position_in_grid.x;
uint groups = (uint(meta[0]) + 255) / 256;
threadgroup float low[256], high[256];
float lo = INFINITY, hi = -INFINITY;
for (uint i = lane; i < groups; i += 256)
{
    lo = min(lo, partial[2 * (frame * groups + i)]);
    hi = max(hi, partial[2 * (frame * groups + i) + 1]);
}
low[lane] = lo;
high[lane] = hi;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint step = 128; step > 0; step >>= 1)
{
    if (lane < step)
    {
        low[lane] = min(low[lane], low[lane + step]);
        high[lane] = max(high[lane], high[lane + step]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lane == 0)
{
    limits[2 * frame] = low[0];
    limits[2 * frame + 1] = high[0];
}
