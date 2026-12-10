// Shared input/output ownership and lifecycle for both CUDA sorting components.
#include "sort_backend.hpp"
#include <new>

namespace
{
    Word *keys = nullptr, *positions = nullptr, *work_keys = nullptr, *work_positions = nullptr;
    Word *sorted_keys = nullptr, *sorted_positions = nullptr;
    eye_sort::Backend sorter;
    int count = 0, frames = 0;
    bool submitted = false;
}

extern "C" int eye_end()
{
    cudaError_t first = sorter.release();
    for (Word **buffer : {&keys, &positions, &work_keys, &work_positions, &sorted_keys, &sorted_positions})
    {
        auto status = cudaFree(*buffer);
        *buffer = nullptr;
        if (first == cudaSuccess)
            first = status;
    }
    count = frames = 0;
    submitted = false;
    return first;
}

extern "C" int eye_begin(const Word *host_keys, const Word *host_positions, int n, int batch)
{
    int status = eye_end();
    if (status)
        return status;
    if (!host_keys || !host_positions || n < 1 || batch < 1 || n > 16000000 / batch)
        return cudaErrorInvalidValue;
    const auto bytes = sizeof(Word) * size_t(n) * batch;
    for (Word **buffer : {&keys, &positions, &work_keys, &work_positions, &sorted_keys, &sorted_positions})
    {
        auto error = cudaMalloc(buffer, bytes);
        if (error != cudaSuccess)
        {
            eye_end();
            return error;
        }
    }
    cudaError_t error;
    try
    {
        error = sorter.prepare(n, batch);
    }
    catch (const std::bad_alloc &)
    {
        eye_end();
        return cudaErrorMemoryAllocation;
    }
    if (error == cudaSuccess)
        error = cudaMemcpy(keys, host_keys, bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
        error = cudaMemcpy(positions, host_positions, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        eye_end();
        return error;
    }
    count = n;
    frames = batch;
    return 0;
}

extern "C" int eye_step()
{
    if (!count)
        return cudaErrorInvalidValue;
    auto status = sorter.execute(keys, positions, work_keys, work_positions,
                                 sorted_keys, sorted_positions, count, frames);
    submitted = status == cudaSuccess;
    return status;
}

extern "C" int eye_read(Word *host_keys, Word *host_positions)
{
    if (!submitted || !host_keys || !host_positions)
        return cudaErrorInvalidValue;
    const auto bytes = sizeof(Word) * size_t(count) * frames;
    auto error = cudaMemcpy(host_keys, sorted_keys, bytes, cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
        error = cudaMemcpy(host_positions, sorted_positions, bytes, cudaMemcpyDeviceToHost);
    return error;
}
extern "C" int eye_sync() { return cudaDeviceSynchronize(); }
extern "C" int eye_live()
{
    int live = 0;
    for (auto buffer : {keys, positions, work_keys, work_positions, sorted_keys, sorted_positions})
        live += buffer != nullptr;
    live += sorter.live_buffers();
    return live;
}
