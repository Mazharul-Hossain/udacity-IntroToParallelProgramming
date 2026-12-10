uint lane = thread_position_in_threadgroup.x, group = threadgroup_position_in_grid.x;
uint n = uint(meta[0]), groups = (n + 255) / 256, frame = group / groups, chunk = group % groups;
uint i = chunk * 256 + lane;
threadgroup float low[256], high[256];
float value = i < n ? lum[frame * n + i] : 0.0f;
low[lane] = i < n ? value : INFINITY;
high[lane] = i < n ? value : -INFINITY;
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
    partial[2 * group] = low[0];
    partial[2 * group + 1] = high[0];
}
