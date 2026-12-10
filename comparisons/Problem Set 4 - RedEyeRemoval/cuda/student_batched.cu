// Batched alternative: the original student_func.cu remains the reference.
#include "sort_backend.hpp"
#include <algorithm>

namespace eye_batch
{
    namespace
    {
        // grid.y identifies images; grid.z extends it when frames exceeds 65,535.
        __device__ int image_index()
        {
            return int(blockIdx.y + blockIdx.z * gridDim.y);
        }
        dim3 grid(int blocks, int frames)
        {
            const int rows = std::min(frames, 65535);
            return dim3(blocks, rows, (frames + rows - 1) / rows);
        }

        __global__ void scan_blocks(const Word *input, Word *prefix, Word *totals,
                                    int count, int blocks, int frames, int bit)
        {
            const int frame = image_index();
            if (frame >= frames)
                return; // Uniform across the entire block.
            __shared__ Word data[tile];
            const int tid = threadIdx.x;
            const int first = int(blockIdx.x) * tile + tid;
            const int second = first + threads;
            const size_t base = size_t(frame) * count;
            Word a = first < count ? input[base + first] : 0;
            Word b = second < count ? input[base + second] : 0;
            if (bit >= 0)
            {
                a = (a >> bit) & 1u;
                b = (b >> bit) & 1u;
            }
            data[tid] = a;
            data[tid + threads] = b;
            __syncthreads();
            // Blelloch upsweep: each level combines disjoint pairs.
            for (int stride = 1; stride < tile; stride <<= 1)
            {
                const int right = (tid + 1) * (2 * stride) - 1;
                if (right < tile)
                    data[right] += data[right - stride];
                __syncthreads();
            }
            if (tid == 0)
            {
                totals[size_t(frame) * blocks + blockIdx.x] = data[tile - 1];
                data[tile - 1] = 0;
            }
            __syncthreads();
            // Downsweep turns the reduction tree into an exclusive prefix sum.
            for (int stride = tile / 2; stride >= 1; stride >>= 1)
            {
                const int right = (tid + 1) * (2 * stride) - 1;
                if (right < tile)
                {
                    Word left = data[right - stride];
                    data[right - stride] = data[right];
                    data[right] += left;
                }
                __syncthreads();
            }
            if (first < count)
                prefix[base + first] = data[tid];
            if (second < count)
                prefix[base + second] = data[tid + threads];
        }

        __global__ void add_block_offsets(Word *prefix, const Word *block_prefix,
                                          int count, int blocks, int frames)
        {
            const int frame = image_index();
            if (frame >= frames)
                return;
            const Word offset = block_prefix[size_t(frame) * blocks + blockIdx.x];
            const int first = int(blockIdx.x) * tile + threadIdx.x;
            const int second = first + threads;
            const size_t base = size_t(frame) * count;
            if (first < count)
                prefix[base + first] += offset;
            if (second < count)
                prefix[base + second] += offset;
        }

        __global__ void scatter_pairs(const Word *keys, const Word *positions,
                                      Word *out_keys, Word *out_positions,
                                      const Word *ones_prefix, const Word *image_totals,
                                      int count, int frames, int bit)
        {
            const int frame = image_index();
            const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
            if (frame >= frames || i >= count)
                return;
            const size_t base = size_t(frame) * count;
            const Word key = keys[base + i];
            const Word ones_before = ones_prefix[base + i];
            const Word zeros = Word(count) - image_totals[frame];
            const Word destination = ((key >> bit) & 1u) ? zeros + ones_before : Word(i) - ones_before;
            out_keys[base + destination] = key;
            out_positions[base + destination] = positions[base + i];
        }
    }

    cudaError_t release(Workspace &work)
    {
        cudaError_t first = cudaSuccess;
        for (auto &level : work.levels)
        {
            for (Word **buffer : {&level.prefix, &level.totals})
            {
                auto status = cudaFree(*buffer);
                *buffer = nullptr;
                if (first == cudaSuccess)
                    first = status;
            }
        }
        work.levels.clear();
        return first;
    }

    cudaError_t prepare(Workspace &work, int count, int frames)
    {
        if (count < 1 || frames < 1 || count > 16000000 / frames || !work.levels.empty())
            return cudaErrorInvalidValue;
        while (true)
        {
            const int blocks = (count + tile - 1) / tile;
            work.levels.push_back({count, blocks});
            auto &level = work.levels.back();
            auto status = cudaMalloc(&level.prefix, sizeof(Word) * size_t(count) * frames);
            if (status != cudaSuccess)
                return status;
            status = cudaMalloc(&level.totals, sizeof(Word) * size_t(blocks) * frames);
            if (status != cudaSuccess)
                return status;
            if (blocks == 1)
                return cudaSuccess;
            count = blocks;
        }
    }

    cudaError_t scan(Workspace &work, const Word *input, int bit, int frames)
    {
        if (work.levels.empty() || !input || frames < 1 || bit < -1 || bit > 31)
            return cudaErrorInvalidValue;
        // Each level scans one image's block totals independently.
        for (size_t i = 0; i < work.levels.size(); ++i)
        {
            auto &level = work.levels[i];
            const Word *source = i == 0 ? input : work.levels[i - 1].totals;
            scan_blocks<<<grid(level.blocks, frames), threads>>>(source, level.prefix,
                                                                 level.totals, level.count, level.blocks, frames, i == 0 ? bit : -1);
            auto status = cudaGetLastError();
            if (status != cudaSuccess)
                return status;
        }
        // Parent prefixes must be global before they adjust their children.
        for (int i = int(work.levels.size()) - 2; i >= 0; --i)
        {
            auto &level = work.levels[i];
            add_block_offsets<<<grid(level.blocks, frames), threads>>>(level.prefix,
                                                                       work.levels[i + 1].prefix, level.count, level.blocks, frames);
            auto status = cudaGetLastError();
            if (status != cudaSuccess)
                return status;
        }
        return cudaSuccess;
    }

    cudaError_t sort(Workspace &work, const Word *keys, const Word *positions,
                     Word *work_keys, Word *work_positions,
                     Word *sorted_keys, Word *sorted_positions, int frames)
    {
        if (work.levels.empty())
            return cudaErrorInvalidValue;
        const int count = work.levels.front().count;
        const Word *source_keys = keys;
        const Word *source_positions = positions;
        Word *destination_keys = work_keys;
        Word *destination_positions = work_positions;
        for (int bit = 0; bit < 32; ++bit)
        {
            auto status = scan(work, source_keys, bit, frames);
            if (status != cudaSuccess)
                return status;
            scatter_pairs<<<grid((count + threads - 1) / threads, frames), threads>>>(
                source_keys, source_positions, destination_keys, destination_positions,
                work.levels.front().prefix, work.levels.back().totals, count, frames, bit);
            status = cudaGetLastError();
            if (status != cudaSuccess)
                return status;
            source_keys = destination_keys;
            source_positions = destination_positions;
            destination_keys = destination_keys == work_keys ? sorted_keys : work_keys;
            destination_positions = destination_positions == work_positions ? sorted_positions : work_positions;
        }
        // With 32 passes the last scatter writes sorted_*; no final copy is needed.
        // Same-stream ordering handles dependencies. The caller owns completion sync.
        return cudaSuccess;
    }
}
