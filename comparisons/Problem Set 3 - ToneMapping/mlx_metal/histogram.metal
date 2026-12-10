uint lane = thread_position_in_threadgroup.x;
uint n = uint(meta[0]), bins = uint(meta[2]), chunk = uint(meta[3]);
uint groups = (n + chunk - 1) / chunk;
uint group = threadgroup_position_in_grid.x;
uint frame = group / groups, start = (group % groups) * chunk;
threadgroup atomic_uint local_hist[1024];

for (uint bin = lane; bin < bins; bin += 256)
    atomic_store_explicit(&local_hist[bin], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

float lo = limits[2 * frame], hi = limits[2 * frame + 1];
// Each threadgroup owns a chunk of one image, including a partial final chunk.
for (uint offset = lane; offset < chunk && start + offset < n; offset += 256)
{
    uint bin = 0;
    if (hi > lo)
    {
        volatile float normalized = (lum[frame * n + start + offset] - lo) / (hi - lo);
        bin = min(bins - 1, uint(normalized * float(bins)));
    }
    atomic_fetch_add_explicit(&local_hist[bin], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint bin = lane; bin < bins; bin += 256)
{
    uint count = atomic_load_explicit(&local_hist[bin], memory_order_relaxed);
    if (count != 0)
        atomic_fetch_add_explicit(&hist[frame * bins + bin], count, memory_order_relaxed);
}
