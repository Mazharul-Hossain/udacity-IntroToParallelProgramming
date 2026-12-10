uint i = thread_position_in_grid.x;
uint count = uint(meta[0]), frames = uint(meta[1]), run = uint(pass);
if (i >= count * frames) return;
uint base = (i / count) * count, local_index = i % count;
uint start = (local_index / (2 * run)) * (2 * run);
uint split = min(start + run, count), end = min(start + 2 * run, count);
bool left = local_index < split;
uint other_start = left ? split : start;
uint lo = other_start, hi = left ? end : split;
uint key = keys[i];
while (lo < hi) {
    uint mid = (lo + hi) / 2;
    uint candidate = keys[base + mid];
    // Equal keys from the left run precede equal keys from the right run.
    if (candidate < key || (!left && candidate == key)) lo = mid + 1;
    else hi = mid;
}
uint destination = base + start + (local_index - (left ? start : split)) + (lo - other_start);
out_keys[destination] = key;
out_positions[destination] = positions[i];
