#include "histogram.hpp"
#include <cuda_runtime.h>

// void computeHistogram(const Word *, Word *, unsigned int, unsigned int);
cudaError_t computeHistogramBatch(
    const Word *, Word *, unsigned int, unsigned int, unsigned int);

namespace
{
    Word *input = nullptr, *output = nullptr;
    int count = 0, bins = 0, frames = 0;
}

extern "C" int hist_end()
{
    auto output_status = cudaFree(output);
    auto input_status = cudaFree(input);
    input = output = nullptr;
    count = bins = frames = 0;
    return output_status != cudaSuccess ? output_status : input_status;
}

extern "C" int hist_begin(const Word *values, int n, int nbins, int batch)
{
    int status = hist_end();
    if (status)
        return status;
    if (!values || n <= 0 || nbins <= 0 || nbins > 1024 || batch <= 0 || batch > 1024 || n > 16777216 / batch)
        return cudaErrorInvalidValue;
    auto bytes = sizeof(Word) * n * batch;
    auto error = cudaMalloc(&input, bytes);
    if (error == cudaSuccess)
        error = cudaMalloc(&output, sizeof(Word) * nbins * batch);
    if (error == cudaSuccess)
        error = cudaMemcpy(input, values, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        hist_end();
        return error;
    }
    count = n;
    bins = nbins;
    frames = batch;
    return cudaSuccess;
}

extern "C" int hist_step()
{
    if (!count)
        return cudaErrorInvalidValue;
    auto status = cudaMemset(output, 0, sizeof(Word) * bins * frames);
    if (status != cudaSuccess)
        return status;
    // for (int frame = 0; frame < frames; ++frame)
    //     computeHistogram(input + frame * count, output + frame * bins, bins, count);

    return computeHistogramBatch(input, output, bins, count, frames);
}

extern "C" int hist_read(Word *counts)
{
    if (!count || !counts)
        return cudaErrorInvalidValue;
    return cudaMemcpy(counts, output, sizeof(Word) * bins * frames, cudaMemcpyDeviceToHost);
}
extern "C" int hist_sync() { return cudaDeviceSynchronize(); }
extern "C" int hist_live() { return (input != nullptr) + (output != nullptr); }
