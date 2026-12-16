uint k = thread_position_in_grid.x;
uint w = uint(meta[0]), h = uint(meta[1]);
uint pixels = w * h;
if (k >= 3 * pixels * uint(meta[2]))
    return;
uint p = k / 3;
// Spatial edge pixels are never strict interior; avoid all neighbor reads there.
if (!inside[p])
{
    next[k] = previous[k];
}
else
{
    uint neighbors[4] = {p - 1, p + 1, p - w, p + w};
    float total = 0.0f;
    for (uint j = 0; j < 4; ++j)
        if (inside[neighbors[j]])
            total += previous[3 * neighbors[j] + k % 3];
    next[k] = clamp(((total + boundary[k]) + forcing[k]) * 0.25f, 0.0f, 255.0f);
}
