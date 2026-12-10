/* Udacity Homework 3
   HDR Tone-mapping

  Background HDR
  ==============

  A High Dynamic Range (HDR) image contains a wider variation of intensity
  and color than is allowed by the RGB format with 1 byte per channel that we
  have used in the previous assignment.

  To store this extra information we use single precision floating point for
  each channel.  This allows for an extremely wide range of intensity values.

  In the image for this assignment, the inside of church with light coming in
  through stained glass windows, the raw input floating point values for the
  channels range from 0 to 275.  But the mean is .41 and 98% of the values are
  less than 3!  This means that certain areas (the windows) are extremely bright
  compared to everywhere else.  If we linearly map this [0-275] range into the
  [0-255] range that we have been using then most values will be mapped to zero!
  The only thing we will be able to see are the very brightest areas - the
  windows - everything else will appear pitch black.

  The problem is that although we have cameras capable of recording the wide
  range of intensity that exists in the real world our monitors are not capable
  of displaying them.  Our eyes are also quite capable of observing a much wider
  range of intensities than our image formats / monitors are capable of
  displaying.

  Tone-mapping is a process that transforms the intensities in the image so that
  the brightest values aren't nearly so far away from the mean.  That way when
  we transform the values into [0-255] we can actually see the entire image.
  There are many ways to perform this process and it is as much an art as a
  science - there is no single "right" answer.  In this homework we will
  implement one possible technique.

  Background Chrominance-Luminance
  ================================

  The RGB space that we have been using to represent images can be thought of as
  one possible set of axes spanning a three dimensional space of color.  We
  sometimes choose other axes to represent this space because they make certain
  operations more convenient.

  Another possible way of representing a color image is to separate the color
  information (chromaticity) from the brightness information.  There are
  multiple different methods for doing this - a common one during the analog
  television days was known as Chrominance-Luminance or YUV.

  We choose to represent the image in this way so that we can remap only the
  intensity channel and then recombine the new intensity values with the color
  information to form the final image.

  Old TV signals used to be transmitted in this way so that black & white
  televisions could display the luminance channel while color televisions would
  display all three of the channels.


  Tone-mapping
  ============

  In this assignment we are going to transform the luminance channel (actually
  the log of the luminance, but this is unimportant for the parts of the
  algorithm that you will be implementing) by compressing its range to [0, 1].
  To do this we need the cumulative distribution of the luminance values.

  Example
  -------

  input : [2 4 3 3 1 7 4 5 7 0 9 4 3 2]
  min / max / range: 0 / 9 / 9

  histo with 3 bins: [4 7 3]

  exclusive cdf : [0 4 11]


  Your task is to calculate this cumulative distribution by following these
  steps.

*/

#include "batch.hpp"
#include "utils.h"
#include <initializer_list>
#include <math_constants.h>

namespace
{
const int BLOCK_SIZE = 1024;

__device__ float2 combine(float2 a, float2 b)
{
    return make_float2(a.x < b.x ? a.x : b.x, a.y > b.y ? a.y : b.y);
}

__device__ void reduce_block(float2 *values)
{
    const int lane = threadIdx.x;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1)
    {
        if (lane < offset)
            values[lane] = combine(values[lane], values[lane + offset]);
        __syncthreads();
    }
}

// grid.x selects a contiguous pixel chunk; grid.y selects its image.
__global__ void minmax_reduce(float2 *out, const float *input, int pixels)
{
    extern __shared__ float2 values[];
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t frame = blockIdx.y;
    const float value = pixel < pixels ? input[frame * pixels + pixel] : 0.f;
    values[threadIdx.x] = pixel < pixels ? make_float2(value, value) : make_float2(CUDART_INF_F, -CUDART_INF_F);
    reduce_block(values);
    if (threadIdx.x == 0)
        out[frame * gridDim.x + blockIdx.x] = values[0];
}

__global__ void minmax_reduce_partials(float2 *out, const float2 *input, int count)
{
    extern __shared__ float2 values[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t frame = blockIdx.y;
    values[threadIdx.x] = i < count ? input[frame * count + i] : make_float2(CUDART_INF_F, -CUDART_INF_F);
    reduce_block(values);
    if (threadIdx.x == 0)
        out[frame * gridDim.x + blockIdx.x] = values[0];
}

cudaError_t reduce(const float *input, const ToneCudaWorkspace &workspace)
{
    int count = (workspace.pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float2 *current = count == 1 ? workspace.ranges : workspace.partial_a;
    minmax_reduce<<<dim3(count, workspace.batch), BLOCK_SIZE, BLOCK_SIZE * sizeof(float2)>>>(current, input,
                                                                                             workspace.pixels);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    while (count > 1)
    {
        const int next_count = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        float2 *next = next_count == 1 ? workspace.ranges
                                       : (current == workspace.partial_a ? workspace.partial_b : workspace.partial_a);
        minmax_reduce_partials<<<dim3(next_count, workspace.batch), BLOCK_SIZE, BLOCK_SIZE * sizeof(float2)>>>(
            next, current, count);
        status = cudaGetLastError();
        if (status != cudaSuccess)
            return status;
        current = next;
        count = next_count;
    }
    return cudaSuccess;
}

__global__ void histo_atomic(unsigned int *histogram, const float *input, const float2 *ranges, int pixels, int bins)
{
    extern __shared__ unsigned int local_histogram[];
    const int lane = threadIdx.x;
    const int pixel = blockIdx.x * blockDim.x + lane;
    const size_t frame = blockIdx.y;
    for (int bin = lane; bin < bins; bin += blockDim.x)
        local_histogram[bin] = 0;
    __syncthreads();

    // Every lane reaches both barriers, including an image's partial tail.
    if (pixel < pixels)
    {
        const float2 limits = ranges[frame];
        const float span = limits.y - limits.x;
        const float value = input[frame * pixels + pixel];
        int bin = span > 0.f ? int(((value - limits.x) / span) * bins) : 0;
        bin = min(bins - 1, max(0, bin));
        atomicAdd(&local_histogram[bin], 1u);
    }
    __syncthreads();

    for (int bin = lane; bin < bins; bin += blockDim.x)
    {
        const unsigned int count = local_histogram[bin];
        if (count != 0)
            atomicAdd(&histogram[frame * bins + bin], count);
    }
}

cudaError_t compute_histogram(const float *input, const ToneCudaWorkspace &workspace)
{
    cudaError_t status =
        cudaMemsetAsync(workspace.histogram, 0, size_t(workspace.bins) * workspace.batch * sizeof(unsigned int));
    if (status != cudaSuccess)
        return status;
    const int chunks = (workspace.pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;
    histo_atomic<<<dim3(chunks, workspace.batch), BLOCK_SIZE, workspace.bins * sizeof(unsigned int)>>>(
        workspace.histogram, input, workspace.ranges, workspace.pixels, workspace.bins);
    return cudaGetLastError();
}

// Hillis-Steele exclusive scan: one block per image, up to 1024 bins.
__global__ void scan_hillis_steele(unsigned int *out, const unsigned int *histogram, int bins)
{
    extern __shared__ unsigned int temp[];
    const int lane = threadIdx.x;
    const size_t base = size_t(blockIdx.y) * bins;
    int current = 0;
    temp[lane] = lane > 0 ? histogram[base + lane - 1] : 0u;
    __syncthreads();
    for (int offset = 1; offset < bins; offset <<= 1)
    {
        const int next = 1 - current;
        temp[next * bins + lane] =
            temp[current * bins + lane] + (lane >= offset ? temp[current * bins + lane - offset] : 0u);
        __syncthreads();
        current = next;
    }
    out[base + lane] = temp[current * bins + lane];
}
} // namespace

cudaError_t tone_cuda_release(ToneCudaWorkspace &workspace)
{
    cudaError_t status = cudaSuccess;
    // Attempt every free even when an earlier operation reports an error.
    for (void *pointer : {static_cast<void *>(workspace.histogram), static_cast<void *>(workspace.ranges),
                          static_cast<void *>(workspace.partial_a), static_cast<void *>(workspace.partial_b)})
    {
        if (!pointer)
            continue;
        cudaError_t error = cudaFree(pointer);
        if (status == cudaSuccess)
            status = error;
    }
    workspace = ToneCudaWorkspace{};
    return status;
}

cudaError_t tone_cuda_prepare(ToneCudaWorkspace &workspace, int pixels, int batch, int bins)
{
    cudaError_t status = tone_cuda_release(workspace);
    if (status != cudaSuccess)
        return status;
    if (pixels < 1 || batch < 1 || batch > 1024 || bins < 1 || bins > 1024 || pixels > 32000000 / batch)
        return cudaErrorInvalidValue;
    const size_t chunks = (pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;
    status = cudaMalloc(&workspace.histogram, size_t(bins) * batch * sizeof(unsigned int));
    if (status == cudaSuccess)
        status = cudaMalloc(&workspace.ranges, size_t(batch) * sizeof(float2));
    if (status == cudaSuccess)
        status = cudaMalloc(&workspace.partial_a, chunks * batch * sizeof(float2));
    if (status == cudaSuccess)
        status = cudaMalloc(&workspace.partial_b, chunks * batch * sizeof(float2));
    if (status != cudaSuccess)
    {
        tone_cuda_release(workspace);
        return status;
    }
    workspace.pixels = pixels;
    workspace.batch = batch;
    workspace.bins = bins;
    return cudaSuccess;
}

cudaError_t tone_cuda_launch(const float *input, unsigned int *cdf, const ToneCudaWorkspace &workspace)
{
    if (!input || !cdf || !workspace.histogram || !workspace.ranges || !workspace.partial_a || !workspace.partial_b ||
        workspace.pixels < 1)
        return cudaErrorInvalidValue;
    cudaError_t status = reduce(input, workspace);
    if (status == cudaSuccess)
        status = compute_histogram(input, workspace);
    if (status != cudaSuccess)
        return status;
    scan_hillis_steele<<<dim3(1, workspace.batch), workspace.bins, 2 * workspace.bins * sizeof(unsigned int)>>>(
        cdf, workspace.histogram, workspace.bins);
    // Same-stream ordering connects stages; tone_sync/read checks completion.
    return cudaGetLastError();
}

// Preserve the homework entry point using the same pipeline with batch=1.
void your_histogram_and_prefixsum(const float *const input, unsigned int *const cdf, float &minimum, float &maximum,
                                  const size_t rows, const size_t columns, const size_t bins)
{
    if (rows == 0 || columns == 0 || rows > 32000000 / columns || bins < 1 || bins > 1024)
        checkCudaErrors(cudaErrorInvalidValue);
    ToneCudaWorkspace workspace;
    checkCudaErrors(tone_cuda_prepare(workspace, int(rows * columns), 1, int(bins)));
    cudaError_t status = tone_cuda_launch(input, cdf, workspace);
    float2 limits;
    if (status == cudaSuccess)
        status = cudaMemcpy(&limits, workspace.ranges, sizeof(limits), cudaMemcpyDeviceToHost);
    const cudaError_t cleanup = tone_cuda_release(workspace);
    checkCudaErrors(status);
    checkCudaErrors(cleanup);
    minimum = limits.x;
    maximum = limits.y;
}
