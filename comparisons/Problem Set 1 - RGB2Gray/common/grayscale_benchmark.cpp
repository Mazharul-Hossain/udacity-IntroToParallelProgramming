#include "grayscale.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef GRAYSCALE_USE_CUDA
namespace
{
    int positiveCount(const char *text)
    {
        const std::string value(text);
        if (value.empty() || !std::all_of(value.begin(), value.end(),
                                          [](char c)
                                          { return c >= '0' && c <= '9'; }))
            throw std::invalid_argument("Counts must be positive integers");
        const unsigned long count = std::stoul(value);
        if (count < 1 || count > 1000000)
            throw std::out_of_range("Counts must be between 1 and 1000000");
        return static_cast<int>(count);
    }

    int synchronize()
    {
#ifdef GRAYSCALE_USE_MLX
        return grayscale_mlx_synchronize();
#else
        return 0; // The CPU loop completes before returning.
#endif
    }

    int convert(const uchar4 *rgba, unsigned char *gray, size_t rows, size_t cols)
    {
#ifdef GRAYSCALE_USE_MLX
        return grayscale_mlx_convert(rgba, gray, static_cast<int>(cols), static_cast<int>(rows));
#else
        referenceCalculation(rgba, gray, rows, cols);
        return 0;
#endif
    }

    double percentile(const std::vector<double> &sorted, double fraction)
    {
        const double position = fraction * (sorted.size() - 1);
        const size_t lower = static_cast<size_t>(position);
        const size_t upper = std::min(lower + 1, sorted.size() - 1);
        return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
    }
} // namespace
#endif

int benchmarkGrayscale(const uchar4 *rgba, unsigned char *gray, size_t rows, size_t cols,
                       const char *warmupText, const char *repeatText)
{
#ifdef GRAYSCALE_USE_CUDA
    std::cerr << "This benchmark mode currently supports CPU and MLX targets only.\n";
    return 2;
#else
    int warmups, repeats;
    try
    {
        warmups = positiveCount(warmupText);
        repeats = positiveCount(repeatText);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 2;
    }
    if (rows == 0 || cols == 0 || rows > std::numeric_limits<size_t>::max() / cols)
        return 2;
    const size_t pixels = rows * cols;
#ifdef GRAYSCALE_USE_MLX
    if (pixels > static_cast<size_t>(std::numeric_limits<int>::max()))
        return 2;
#endif
    std::vector<unsigned char> expected(pixels);
    referenceCalculation(rgba, expected.data(), rows, cols);
    std::vector<double> samples;
    samples.reserve(repeats);

    for (int i = 0; i < warmups; ++i)
    {
        int status = convert(rgba, gray, rows, cols);
        if (status == 0)
            status = synchronize();
        if (status != 0)
            return status;
        if (std::memcmp(gray, expected.data(), pixels) != 0)
        {
            std::cerr << "Incorrect output during warm-up " << i << '\n';
            return 1;
        }
    }
    for (int i = 0; i < repeats; ++i)
    {
        // Drain previous work outside the interval; include completion of fresh work.
        int status = synchronize();
        if (status != 0)
            return status;
        const auto start = std::chrono::steady_clock::now();
        status = convert(rgba, gray, rows, cols);
        if (status == 0)
            status = synchronize();
        const auto finish = std::chrono::steady_clock::now();
        if (status != 0)
            return status;
        samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
        // Validate every iteration, outside the measured interval.
        if (std::memcmp(gray, expected.data(), pixels) != 0)
        {
            std::cerr << "Incorrect output during measured repetition " << i << '\n';
            return 1;
        }
    }
    std::vector<double> sorted(samples);
    std::sort(sorted.begin(), sorted.end());
    const double median = percentile(sorted, 0.5);
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    std::cout << std::fixed << std::setprecision(9)
              << "BENCHMARK_JSON {\"backend\":\"" << GRAYSCALE_BACKEND_NAME
              << "\",\"scope\":\"warm_host_rgba_to_host_gray\",\"width\":" << cols
              << ",\"height\":" << rows << ",\"warmups\":" << warmups
              << ",\"repeats\":" << repeats << ",\"correctness\":\"exact\""
              << ",\"median_ms\":" << median << ",\"p10_ms\":" << percentile(sorted, 0.1)
              << ",\"p90_ms\":" << percentile(sorted, 0.9) << ",\"mean_ms\":" << mean
              << ",\"min_ms\":" << sorted.front() << ",\"max_ms\":" << sorted.back()
              << ",\"megapixels_per_second\":" << (static_cast<double>(pixels) / median / 1000.0)
              << ",\"samples_ms\":[";
    for (size_t i = 0; i < samples.size(); ++i)
    {
        if (i)
            std::cout << ',';
        std::cout << samples[i];
    }
    std::cout << "]";
#ifdef GRAYSCALE_USE_MLX
    std::cout << ",\"setup_count\":" << grayscale_mlx_setup_count()
              << ",\"trace_count\":" << grayscale_mlx_trace_count();
#endif
    std::cout << "}\nPASS: every warm-up and timed output matched the CPU reference\n";
    return 0;
#endif
}
