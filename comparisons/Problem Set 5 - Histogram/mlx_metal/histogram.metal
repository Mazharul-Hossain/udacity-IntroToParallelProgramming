uint lane = thread_position_in_threadgroup.x;
uint group = threadgroup_position_in_grid.x;
uint n = uint(meta[0]), bins = uint(meta[1]);
uint groups_per_frame = (n + 255) / 256;
uint frame = group / groups_per_frame;
uint i = (group % groups_per_frame) * 256 + lane;

threadgroup atomic_uint local_counts[1024];
for (uint bin = lane; bin < bins; bin += 256)
    atomic_store_explicit(&local_counts[bin], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

if (i < n)
    atomic_fetch_add_explicit(&local_counts[values[frame * n + i]], 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint bin = lane; bin < bins; bin += 256)
{
    uint count = atomic_load_explicit(&local_counts[bin], memory_order_relaxed);
    if (count != 0)
        atomic_fetch_add_explicit(&counts[frame * bins + bin], count, memory_order_relaxed);
}
