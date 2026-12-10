#include "grayscale.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

extern "C" int grayscale_cuda_launch(const uchar4 *, unsigned char *, int, int);

int main()
{
    // Include single rows/columns, exact blocks, partial blocks and stacked images.
    const int shapes[][2] = {{1, 1}, {1, 65}, {65, 1}, {3, 5}, {31, 33}, {32, 32}, {64, 64}, {33, 65}, {65, 33}, {257, 99}};
    const uchar4 anchors[] = {{0, 0, 0, 0}, {255, 255, 255, 255}, {255, 0, 0, 0}, {0, 255, 0, 255}, {0, 0, 255, 0}, {10, 20, 30, 0}, {10, 20, 30, 255}};
    const unsigned char anchorGray[] = {0, 255, 76, 149, 29, 18, 18};
    std::mt19937 random(344);
    for (const auto &shape : shapes)
    {
        const int width = shape[0], height = shape[1];
        const size_t count = size_t(width) * height;
        std::vector<uchar4> input(count);
        std::vector<unsigned char> expected(count), actual(count + 64);
        uchar4 *deviceInput = nullptr;
        unsigned char *deviceOutput = nullptr;
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&deviceInput), count * sizeof(uchar4)));
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&deviceOutput), actual.size()));
        // Reuse dimensions and allocations with fresh input to detect stale output.
        for (int pass = 0; pass < 2; ++pass)
        {
            for (auto &pixel : input)
            {
                pixel.x = random() & 255;
                pixel.y = random() & 255;
                pixel.z = random() & 255;
                pixel.w = random() & 255;
            }
            const size_t anchorCount = std::min(count, sizeof(anchors) / sizeof(anchors[0]));
            std::copy(anchors, anchors + anchorCount, input.begin());
            referenceCalculation(input.data(), expected.data(), height, width);
            if (std::memcmp(expected.data(), anchorGray, anchorCount) != 0)
                return 1;
            checkCudaErrors(cudaMemcpy(deviceInput, input.data(), count * sizeof(uchar4),
                                       cudaMemcpyHostToDevice));
            for (int entry = 0; entry < 2; ++entry)
            {
                checkCudaErrors(cudaMemset(deviceOutput, 0xa5, actual.size()));
                if (entry == 0)
                {
                    your_rgba_to_greyscale(input.data(), deviceInput, deviceOutput, height, width);
                }
                else
                {
                    checkCudaErrors(static_cast<cudaError_t>(
                        grayscale_cuda_launch(deviceInput, deviceOutput, width, height)));
                    checkCudaErrors(cudaDeviceSynchronize());
                }
                checkCudaErrors(cudaMemcpy(actual.data(), deviceOutput, actual.size(),
                                           cudaMemcpyDeviceToHost));
                if (std::memcmp(actual.data(), expected.data(), count) != 0 ||
                    !std::all_of(actual.begin() + count, actual.end(),
                                 [](unsigned char value)
                                 { return value == 0xa5; }))
                {
                    std::cerr << "Incorrect output or output overrun: " << width << 'x' << height
                              << ", entry=" << entry << ", pass=" << pass << '\n';
                    return 1;
                }
            }
        }
        checkCudaErrors(cudaFree(deviceOutput));
        checkCudaErrors(cudaFree(deviceInput));
    }
    if (grayscale_cuda_launch(nullptr, nullptr, 0, 1) != cudaErrorInvalidValue ||
        grayscale_cuda_launch(nullptr, nullptr, 1, -1) != cudaErrorInvalidValue ||
        grayscale_cuda_launch(nullptr, nullptr, 1, 1) != cudaErrorInvalidValue)
        return 1;
    std::cout << "PASS: both CUDA entry points, 10 shapes, two inputs per shape, exact bytes and guards\n";
}
