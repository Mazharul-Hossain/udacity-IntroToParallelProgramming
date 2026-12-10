#include "batch.hpp"
#include "tone.hpp"
#include <initializer_list>

namespace
{
    float *input = nullptr;
    unsigned int *cdf = nullptr;
    ToneCudaWorkspace workspace;
    bool has_output = false;
} // namespace

extern "C" int tone_end()
{
    cudaError_t status = tone_cuda_release(workspace);
    for (void *pointer : {static_cast<void *>(cdf), static_cast<void *>(input)})
    {
        if (!pointer)
            continue;
        const cudaError_t error = cudaFree(pointer);
        if (status == cudaSuccess)
            status = error;
    }
    cdf = nullptr;
    input = nullptr;
    has_output = false;
    return int(status);
}

extern "C" int tone_begin(const float *values, int width, int height, int batch, int bins)
{
    int status = tone_end();
    if (status)
        return status;
    if (!values || std::min(width, std::min(height, batch)) < 1 || bins < 1 || bins > 1024 || batch > 1024)
        return int(cudaErrorInvalidValue);
    if (width > 32000000 / height / batch)
        return int(cudaErrorInvalidValue);
    const int pixels = width * height;
    cudaError_t error = tone_cuda_prepare(workspace, pixels, batch, bins);
    if (error == cudaSuccess)
        error = cudaMalloc(&input, size_t(pixels) * batch * sizeof(float));
    if (error == cudaSuccess)
        error = cudaMalloc(&cdf, size_t(bins) * batch * sizeof(unsigned int));
    if (error == cudaSuccess)
        error = cudaMemcpy(input, values, size_t(pixels) * batch * sizeof(float), cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        tone_end();
        return int(error);
    }
    return 0;
}

extern "C" int tone_step()
{
    has_output = false;
    const cudaError_t error = tone_cuda_launch(input, cdf, workspace);
    has_output = error == cudaSuccess;
    return int(error);
}

extern "C" int tone_read(unsigned int *out, float *ranges)
{
    if (!out || !ranges || !has_output)
        return int(cudaErrorInvalidValue);
    cudaError_t error =
        cudaMemcpy(out, cdf, size_t(workspace.bins) * workspace.batch * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    static_assert(sizeof(float2) == 2 * sizeof(float), "Expected packed min/max pairs");
    if (error == cudaSuccess)
        error = cudaMemcpy(ranges, workspace.ranges, size_t(workspace.batch) * sizeof(float2), cudaMemcpyDeviceToHost);
    return int(error);
}

extern "C" int tone_sync()
{
    return int(cudaDeviceSynchronize());
}
extern "C" int tone_live_count()
{
    return int(input != nullptr) + int(cdf != nullptr) + int(workspace.histogram != nullptr) +
           int(workspace.ranges != nullptr) + int(workspace.partial_a != nullptr) + int(workspace.partial_b != nullptr);
}
