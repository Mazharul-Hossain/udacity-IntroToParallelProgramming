#pragma once
// Reuse Problem 1's portable RGBA buffer and CUDA error helpers.
#include "utils.h"
#include <vector>
#ifndef GRAYSCALE_USE_CUDA
inline uchar4 make_uchar4(unsigned char r, unsigned char g, unsigned char b, unsigned char a)
{
    return {r, g, b, a};
}
#endif
void referenceCalculation(const uchar4 *, uchar4 *, size_t, size_t, const float *, int);
extern "C" int blur_begin(const uchar4 *, const float *, int, int, int, int);
extern "C" int blur_step();
extern "C" int blur_read(uchar4 *);
extern "C" int blur_end();
extern "C" int blur_sync();
extern "C" int blur_live_count();
std::vector<float> gaussianFilter(int width);
