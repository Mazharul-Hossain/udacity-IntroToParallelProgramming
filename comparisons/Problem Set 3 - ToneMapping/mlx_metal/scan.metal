uint lane = thread_position_in_threadgroup.x, frame = threadgroup_position_in_grid.x;
uint bins = uint(meta[2]);
threadgroup uint temp[2048];
for (uint i = lane; i < bins; i += 256)
    temp[i] = i ? hist[frame * bins + i - 1] : 0u;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint current = 0;
for (uint offset = 1; offset < bins; offset <<= 1)
{
    uint next = 1 - current;
    for (uint i = lane; i < bins; i += 256)
        temp[next * 1024 + i] = temp[current * 1024 + i] + (i >= offset ? temp[current * 1024 + i - offset] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    current = next;
}
for (uint i = lane; i < bins; i += 256)
    cdf[frame * bins + i] = temp[current * 1024 + i];
