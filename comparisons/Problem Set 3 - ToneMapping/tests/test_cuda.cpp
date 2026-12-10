#include "tone.hpp"
#include <array>
#include <stdexcept>

void your_histogram_and_prefixsum(const float *, unsigned int *, float &, float &, size_t, size_t, size_t);

int main()
{
    const std::vector<float> anchor = {2, 4, 3, 3, 1, 7, 4, 5, 7, 0, 9, 4, 3, 2};
    const std::vector<unsigned int> expected = {0, 4, 11};
    float *input = nullptr;
    unsigned int *cdf = nullptr;
    checkCudaErrors(cudaMalloc(&input, anchor.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&cdf, expected.size() * sizeof(unsigned int)));
    for (bool flat : {false, true})
    {
        const std::vector<float> values = flat ? std::vector<float>(anchor.size(), -3.f) : anchor;
        checkCudaErrors(cudaMemcpy(input, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        float lo = 0.f, hi = 0.f;
        your_histogram_and_prefixsum(input, cdf, lo, hi, 1, values.size(), expected.size());
        std::vector<unsigned int> actual(3);
        checkCudaErrors(cudaMemcpy(actual.data(), cdf, actual.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        const std::vector<unsigned int> want = flat ? std::vector<unsigned int>{0, 14, 14} : expected;
        if (actual != want || lo != (flat ? -3.f : 0.f) || hi != (flat ? -3.f : 9.f))
            throw std::runtime_error("Legacy CUDA entry point differs from known answer");
    }
    checkCudaErrors(cudaFree(cdf));
    checkCudaErrors(cudaFree(input));

    // The reusable adapter must reject reads before execution or after cleanup.
    std::array<unsigned int, 3> counts;
    std::array<float, 2> ranges;
    checkCudaErrors(static_cast<cudaError_t>(tone_begin(anchor.data(), 14, 1, 1, 3)));
    if (tone_read(counts.data(), ranges.data()) == 0)
        throw std::runtime_error("Read before step was accepted");
    checkCudaErrors(static_cast<cudaError_t>(tone_step()));
    checkCudaErrors(static_cast<cudaError_t>(tone_read(counts.data(), ranges.data())));
    if (!std::equal(counts.begin(), counts.end(), expected.begin()) || ranges[0] != 0.f || ranges[1] != 9.f)
        throw std::runtime_error("CUDA adapter differs from known answer");
    checkCudaErrors(static_cast<cudaError_t>(tone_end()));
    if (tone_live_count() != 0 || tone_read(counts.data(), ranges.data()) == 0 || tone_step() == 0)
        throw std::runtime_error("CUDA adapter cleanup/lifecycle failed");
    std::cout << "PASS: legacy entry point, constant input and adapter lifecycle\n";
}
