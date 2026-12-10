#pragma once
#include "redeye.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace eye_batch
{
    constexpr int threads = 1024;
    constexpr int tile = 2 * threads;
    struct Level
    {
        int count, blocks;
        Word *prefix = nullptr, *totals = nullptr;
    };
    struct Workspace
    {
        std::vector<Level> levels;
    };
    cudaError_t prepare(Workspace &, int count, int frames);
    cudaError_t release(Workspace &);
    // bit >= 0 scans that key bit; bit == -1 scans the input words themselves.
    cudaError_t scan(Workspace &, const Word *, int bit, int frames);
    cudaError_t sort(Workspace &, const Word *, const Word *, Word *, Word *, Word *, Word *, int frames);
}

// One compile-time sorting component plugs into the shared adapter lifecycle.
// Only the selected component is linked; the original sorter remains unchanged.
#ifndef EYE_CUDA_BATCHED
void your_sort(Word *, Word *, Word *, Word *, std::size_t);
#endif

namespace eye_sort
{
#ifdef EYE_CUDA_BATCHED
    class Backend
    {
        eye_batch::Workspace workspace;

    public:
        cudaError_t prepare(int count, int frames) { return eye_batch::prepare(workspace, count, frames); }
        cudaError_t release() { return eye_batch::release(workspace); }
        cudaError_t execute(const Word *keys, const Word *positions,
                            Word *work_keys, Word *work_positions,
                            Word *sorted_keys, Word *sorted_positions, int count, int frames)
        {
            (void)count;
            return eye_batch::sort(workspace, keys, positions, work_keys, work_positions,
                                   sorted_keys, sorted_positions, frames);
        }
        int live_buffers() const
        {
            int live = 0;
            for (const auto &level : workspace.levels)
                live += int(level.prefix != nullptr) + int(level.totals != nullptr);
            return live;
        }
    };
#else
    class Backend
    {
    public:
        cudaError_t prepare(int, int) { return cudaSuccess; }
        cudaError_t release() { return cudaSuccess; }
        int live_buffers() const { return 0; }
        cudaError_t execute(const Word *keys, const Word *positions,
                            Word *work_keys, Word *work_positions,
                            Word *sorted_keys, Word *sorted_positions, int count, int frames)
        {
            // The reference sorter mutates input, so restore its working copies.
            const auto bytes = sizeof(Word) * size_t(count) * frames;
            auto status = cudaMemcpy(work_keys, keys, bytes, cudaMemcpyDeviceToDevice);
            if (status == cudaSuccess)
                status = cudaMemcpy(work_positions, positions, bytes, cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess)
                return status;
            for (int frame = 0; frame < frames; ++frame)
            {
                const size_t offset = size_t(frame) * count;
                your_sort(work_keys + offset, work_positions + offset,
                          sorted_keys + offset, sorted_positions + offset, count);
            }
            return cudaGetLastError();
        }
    };
#endif
}
