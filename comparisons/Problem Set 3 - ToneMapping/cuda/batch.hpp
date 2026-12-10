#pragma once
#include <cuda_runtime.h>

// One prepared batch owns these reusable device buffers.
struct ToneCudaWorkspace
{
    unsigned int *histogram = nullptr;
    float2 *ranges = nullptr;
    float2 *partial_a = nullptr;
    float2 *partial_b = nullptr;
    int pixels = 0, batch = 0, bins = 0;
};

cudaError_t tone_cuda_prepare(ToneCudaWorkspace &, int pixels, int batch, int bins);
cudaError_t tone_cuda_release(ToneCudaWorkspace &);
cudaError_t tone_cuda_launch(const float *, unsigned int *, const ToneCudaWorkspace &);
