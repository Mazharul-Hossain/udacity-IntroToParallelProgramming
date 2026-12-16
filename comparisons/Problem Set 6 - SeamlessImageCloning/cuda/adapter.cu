#include "kernels.hpp"

namespace
{
    Pixel *source = nullptr, *destination = nullptr, *output = nullptr;
    unsigned char *mask = nullptr, *inside = nullptr;
    float *first = nullptr, *second = nullptr, *g = nullptr, *boundary = nullptr;
    int width = 0, height = 0, frames = 0;
} // namespace

extern "C" int clone_end()
{
    cudaError_t result = cudaSuccess;
    auto release = [&](auto *&p)
    {
        const auto st = cudaFree(p);
        p = nullptr;
        if (result == cudaSuccess)
            result = st;
    };
    release(source);
    release(destination);
    release(output);
    release(mask);
    release(inside);
    release(first);
    release(second);
    release(g);
    release(boundary);
    width = height = frames = 0;
    return result;
}

extern "C" int clone_begin(const Pixel *s, const Pixel *d, int w, int h, int batch)
{
    auto status = static_cast<cudaError_t>(clone_end());
    if (status != cudaSuccess)
        return status;
    if (!s || !d || w < 1 || h < 1 || batch < 1 || batch > 64 || w > clone_max_pixels / h / batch)
        return cudaErrorInvalidValue;

    const std::size_t n = std::size_t(w) * h * batch;
    auto allocate = [&](auto **p, std::size_t bytes)
    {
        if (status == cudaSuccess)
            status = cudaMalloc(p, bytes);
    };
    allocate(&source, n * sizeof(Pixel));
    allocate(&destination, n * sizeof(Pixel));
    allocate(&output, n * sizeof(Pixel));
    allocate(&mask, n);
    allocate(&inside, n);
    allocate(&first, 3 * n * sizeof(float));
    allocate(&second, 3 * n * sizeof(float));
    allocate(&g, 3 * n * sizeof(float));
    allocate(&boundary, 3 * n * sizeof(float));

    if (status == cudaSuccess)
        status = cudaMemcpy(source, s, n * sizeof(Pixel), cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        status = cudaMemcpy(destination, d, n * sizeof(Pixel), cudaMemcpyHostToDevice);
    if (status != cudaSuccess)
    {
        clone_end();
        return status;
    }
    width = w;
    height = h;
    frames = batch;
    return cudaSuccess;
}

extern "C" int clone_step()
{
    if (width == 0)
        return cudaErrorInvalidValue;
    return clone_cuda_run(source, destination, output, mask, inside, first, second, g, boundary, width, height, frames);
}

extern "C" int clone_read(Pixel *out)
{
    if (width == 0 || !out)
        return cudaErrorInvalidValue;
    return cudaMemcpy(out, output, sizeof(Pixel) * std::size_t(width) * height * frames, cudaMemcpyDeviceToHost);
}

extern "C" int clone_sync()
{
    return cudaDeviceSynchronize();
}

extern "C" int clone_live()
{
    return (source != nullptr) + (destination != nullptr) + (output != nullptr) + (mask != nullptr) +
           (inside != nullptr) + (first != nullptr) + (second != nullptr) + (g != nullptr) + (boundary != nullptr);
}
