#pragma once
#include <cstddef>
#ifdef CLONE_USE_CUDA
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
inline void clone_check(cudaError_t status, const char *file, int line)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", file, line, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define checkCudaErrors(value) clone_check((value), __FILE__, __LINE__)
#else
struct uchar4
{
    unsigned char x, y, z, w;
};
struct uint2
{
    unsigned int x, y;
};
inline uint2 make_uint2(unsigned int x, unsigned int y)
{
    return {x, y};
}
#endif
static_assert(sizeof(uchar4) == 4, "Expected four packed RGBA bytes");
