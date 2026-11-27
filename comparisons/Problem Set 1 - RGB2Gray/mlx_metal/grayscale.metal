// MLX supplies uchar rgba[], scalar int count, and uchar gray[].
uint pixel = thread_position_in_grid.x;
if (pixel >= uint(count)) return;
size_t offset = size_t(pixel) * 4;
// Non-volatile experiment: validate contraction/rounding against the CPU reference.
float red = 0.299f * float(rgba[offset]);
float green = 0.587f * float(rgba[offset + 1]);
float blue = 0.114f * float(rgba[offset + 2]);
float red_green = red + green;
gray[pixel] = uchar(red_green + blue);
