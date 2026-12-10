#include "blur.hpp"
#include "student_func.cu"
namespace
{
    uchar4 *input = nullptr, *output = nullptr;
    unsigned char *redOut = nullptr, *greenOut = nullptr, *blueOut = nullptr;
    int w = 0, h = 0, b = 0, k = 0;
}
extern "C" int blur_end()
{
    cudaError_t first = cudaSuccess;
    for (void *p : {static_cast<void *>(input), static_cast<void *>(output), static_cast<void *>(redOut),
                    static_cast<void *>(greenOut), static_cast<void *>(blueOut), static_cast<void *>(d_red),
                    static_cast<void *>(d_green), static_cast<void *>(d_blue), static_cast<void *>(d_filter)})
    {
        cudaError_t e = cudaFree(p);
        if (first == cudaSuccess)
            first = e;
    }
    input = output = nullptr;
    redOut = greenOut = blueOut = nullptr;
    d_red = d_green = d_blue = nullptr;
    d_filter = nullptr;
    w = h = b = k = 0;
    return int(first);
}
extern "C" int blur_begin(const uchar4 *rgba, const float *filter, int width, int height, int batch, int fw)
{
    int st = blur_end();
    if (st)
        return st;
    if (!rgba || !filter || width < 1 || height < 1 || batch < 1 || fw < 1)
        return int(cudaErrorInvalidValue);
    st = int(validate_blur_dimensions(size_t(height), size_t(width), size_t(fw)));
    if (st)
        return st;
    const size_t pixels = size_t(width) * height;
    if (size_t(batch) > std::numeric_limits<size_t>::max() / sizeof(uchar4) / pixels)
        return int(cudaErrorInvalidValue);
    w = width;
    h = height;
    b = batch;
    k = fw;
    size_t n = size_t(w) * h * b;
#define TRY(call)               \
    do                          \
    {                           \
        cudaError_t e = (call); \
        if (e != cudaSuccess)   \
        {                       \
            blur_end();         \
            return int(e);      \
        }                       \
    } while (0)
    TRY(cudaMalloc(&input, 4 * n));
    TRY(cudaMalloc(&output, 4 * n));
    TRY(cudaMalloc(&d_red, n));
    TRY(cudaMalloc(&d_green, n));
    TRY(cudaMalloc(&d_blue, n));
    TRY(cudaMalloc(&redOut, n));
    TRY(cudaMalloc(&greenOut, n));
    TRY(cudaMalloc(&blueOut, n));
    TRY(cudaMalloc(&d_filter, k * k * sizeof(float)));
    TRY(cudaMemcpy(input, rgba, 4 * n, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(d_filter, filter, k * k * sizeof(float), cudaMemcpyHostToDevice));
#undef TRY
    return 0;
}
extern "C" int blur_step()
{
    if (!input)
        return int(cudaErrorInvalidValue);
    // Match MLX's fresh output lifecycle inside the resident timer.
    cudaError_t error = cudaFree(output);
    output = nullptr;
    if (error != cudaSuccess)
        return int(error);
    error = cudaMalloc(&output, size_t(w) * h * b * 4);
    if (error != cudaSuccess)
        return int(error);
    // Reuse the supplied separation, shared-memory convolution and recombination kernels.
    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y), grid(1 + (w - 1) / BLOCK_SIZE_X, 1 + (h - 1) / BLOCK_SIZE_Y);
    size_t n = size_t(w) * h;
    size_t shared = (32 + k - 1) * (32 + k - 1);
    for (int image = 0; image < b; ++image)
    {
        size_t offset = n * image;
        separateChannels<<<grid, block>>>(input + offset, h, w, d_red + offset, d_green + offset, d_blue + offset);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return int(error);
        gaussian_blur<<<grid, block, shared>>>(d_red + offset, redOut + offset, h, w, d_filter, k);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return int(error);
        gaussian_blur<<<grid, block, shared>>>(d_green + offset, greenOut + offset, h, w, d_filter, k);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return int(error);
        gaussian_blur<<<grid, block, shared>>>(d_blue + offset, blueOut + offset, h, w, d_filter, k);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return int(error);
        recombineChannels<<<grid, block>>>(redOut + offset, greenOut + offset, blueOut + offset, output + offset, h, w);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return int(error);
    }
    return 0;
}
extern "C" int blur_read(uchar4 *rgba)
{
    if (!rgba || !output)
        return int(cudaErrorInvalidValue);
    return int(cudaMemcpy(rgba, output, size_t(w) * h * b * 4, cudaMemcpyDeviceToHost));
}
extern "C" int blur_sync() { return int(cudaDeviceSynchronize()); }
extern "C" int blur_live_count() { return 0; }
