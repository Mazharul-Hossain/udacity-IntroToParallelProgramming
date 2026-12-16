// Udacity HW6: Poisson blending using the original 800-step Jacobi algorithm.
// The legacy source is retained in the local migration archive and Git history.
#include "kernels.hpp"

namespace
{
    constexpr int threads = 256;

    __device__ unsigned char channel(Pixel p, int c)
    {
        return c == 0 ? p.x : c == 1 ? p.y
                                     : p.z;
    }

    __global__ void classify(const Pixel *source, unsigned char *mask, int n)
    {
        const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (p >= n)
            return;
        const std::size_t i = std::size_t(blockIdx.y) * n + p;
        const Pixel s = source[i];
        mask[i] = s.x != 255 || s.y != 255 || s.z != 255;
    }

    __global__ void initialize(const Pixel *source, const Pixel *destination, const unsigned char *mask,
                               unsigned char *inside, float *guess, float *g, float *boundary, int w, int h)
    {
        const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
        const int n = w * h;
        if (p >= n)
            return;
        const std::size_t i = std::size_t(blockIdx.y) * n + p;
        const int x = p % w, y = p / w;
        inside[i] =
            x > 0 && y > 0 && x + 1 < w && y + 1 < h && mask[i] && mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w];
        for (int c = 0; c < 3; ++c)
        {
            const std::size_t k = 3 * i + c;
            guess[k] = channel(source[i], c);
            g[k] = boundary[k] = 0;
            if (!inside[i])
                continue;
            float gradient = 4.f * channel(source[i], c);
            gradient -= float(channel(source[i - 1], c)) + channel(source[i + 1], c);
            gradient -= float(channel(source[i + w], c)) + channel(source[i - w], c);
            g[k] = gradient;
            // Interior classification needs all mask writes, so boundary is computed below.
        }
    }

    __global__ void boundaries(const Pixel *destination, const unsigned char *inside, float *boundary, int w, int h)
    {
        const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
        const int n = w * h;
        if (p >= n)
            return;
        const std::size_t i = std::size_t(blockIdx.y) * n + p;
        if (!inside[i])
            return;

        const std::size_t neighbors[] = {i - 1, i + 1, i - w, i + w};
        for (int c = 0; c < 3; ++c)
        {
            float sum = 0;
            for (auto q : neighbors)
                if (!inside[q])
                    sum += channel(destination[q], c);
            boundary[3 * i + c] = sum;
        }
    }

    __global__ void jacobi(const float *previous, float *next, const unsigned char *inside, const float *g,
                           const float *boundary, int w, int n)
    {
        const int local = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (local >= 3 * n)
            return;
        const std::size_t k = std::size_t(blockIdx.y) * 3 * n + local;
        const std::size_t i = k / 3;
        if (!inside[i])
        {
            next[k] = previous[k];
            return;
        }

        const std::size_t neighbors[] = {i - 1, i + 1, i - w, i + w};
        float sum = 0;
        for (auto q : neighbors)
            if (inside[q])
                sum += previous[3 * q + local % 3];
        next[k] = fminf(255.f, fmaxf(0.f, ((sum + boundary[k]) + g[k]) * 0.25f));
    }

    __global__ void finish(const Pixel *destination, const unsigned char *inside, const float *guess, Pixel *output, int n)
    {
        const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (p >= n)
            return;
        const std::size_t i = std::size_t(blockIdx.y) * n + p;
        Pixel result = destination[i];
        if (inside[i])
        {
            result.x = static_cast<unsigned char>(guess[3 * i]);
            result.y = static_cast<unsigned char>(guess[3 * i + 1]);
            result.z = static_cast<unsigned char>(guess[3 * i + 2]);
        }
        output[i] = result;
    }
} // namespace

cudaError_t clone_cuda_run(const Pixel *source, const Pixel *destination, Pixel *output, unsigned char *mask,
                           unsigned char *inside, float *first, float *second, float *g, float *boundary, int w, int h,
                           int batch)
{
    const int n = w * h;
    const dim3 pixels((n + threads - 1) / threads, batch);
    const dim3 channels((3 * n + threads - 1) / threads, batch);
    classify<<<pixels, threads>>>(source, mask, n);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;

    initialize<<<pixels, threads>>>(source, destination, mask, inside, first, g, boundary, w, h);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;

    boundaries<<<pixels, threads>>>(destination, inside, boundary, w, h);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;

    float *previous = first, *next = second;
    for (int step = 0; step < clone_iterations; ++step)
    {
        jacobi<<<channels, threads>>>(previous, next, inside, g, boundary, w, n);
        status = cudaGetLastError();
        if (status != cudaSuccess)
            return status;

        float *swap = previous;
        previous = next;
        next = swap;
    }
    finish<<<pixels, threads>>>(destination, inside, previous, output, n);
    return cudaGetLastError();
}

// Preserve the supplied synchronous, host-pointer homework entry point.
void your_blend(const uchar4 *const source, const std::size_t rows, const std::size_t cols,
                const uchar4 *const destination, uchar4 *const output)
{
    if (rows < 1 || cols < 1 || rows > clone_max_pixels || cols > clone_max_pixels / rows)
        checkCudaErrors(cudaErrorInvalidValue);

    checkCudaErrors(static_cast<cudaError_t>(clone_begin(source, destination, int(cols), int(rows), 1)));
    checkCudaErrors(static_cast<cudaError_t>(clone_step()));
    checkCudaErrors(static_cast<cudaError_t>(clone_sync()));
    checkCudaErrors(static_cast<cudaError_t>(clone_read(output)));
    checkCudaErrors(static_cast<cudaError_t>(clone_end()));
}
