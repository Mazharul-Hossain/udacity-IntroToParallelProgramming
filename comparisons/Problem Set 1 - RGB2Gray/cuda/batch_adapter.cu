#include "grayscale.hpp"

extern "C" int grayscale_cuda_launch(const uchar4 *, unsigned char *, int, int);
namespace
{
    uchar4 *input = nullptr;
    unsigned char *output = nullptr;
    int w = 0, h = 0;
    size_t pixels = 0;
}

extern "C" int grayscale_cuda_end()
{
    const cudaError_t a = cudaFree(output);
    const cudaError_t b = cudaFree(input);
    output = nullptr;
    input = nullptr;
    w = h = 0;
    pixels = 0;
    return static_cast<int>(a != cudaSuccess ? a : b);
}

extern "C" int grayscale_cuda_begin(const uchar4 *rgba, int width, int height)
{
    int status = grayscale_cuda_end();
    if (status)
        return status;
    if (width < 1 || height < 1)
        return static_cast<int>(cudaErrorInvalidValue);
    w = width;
    h = height;
    pixels = static_cast<size_t>(w) * h;
    cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&input), pixels * sizeof(uchar4));
    if (error != cudaSuccess)
        return static_cast<int>(error);
    return static_cast<int>(cudaMemcpy(input, rgba, pixels * sizeof(uchar4), cudaMemcpyHostToDevice));
}

extern "C" int grayscale_cuda_step()
{
    if (!input)
        return static_cast<int>(cudaErrorInvalidValue);
    // Match the MLX resident scope: replace the previous output inside the timer.
    cudaError_t error = cudaFree(output);
    output = nullptr;
    if (error != cudaSuccess)
        return static_cast<int>(error);
    error = cudaMalloc(reinterpret_cast<void **>(&output), pixels);
    if (error != cudaSuccess)
        return static_cast<int>(error);
    return grayscale_cuda_launch(input, output, w, h);
}

extern "C" int grayscale_cuda_read(unsigned char *gray)
{
    if (!output)
        return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaMemcpy(gray, output, pixels, cudaMemcpyDeviceToHost));
}

extern "C" int grayscale_cuda_convert(const uchar4 *rgba, unsigned char *gray, int width, int height)
{
    int status = grayscale_cuda_begin(rgba, width, height);
    if (!status)
        status = grayscale_cuda_step();
    if (!status)
        status = grayscale_cuda_read(gray);
    const int cleanup = grayscale_cuda_end();
    return status ? status : cleanup;
}
