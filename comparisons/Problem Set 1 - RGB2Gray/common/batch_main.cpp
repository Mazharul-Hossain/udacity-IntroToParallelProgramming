#include "grayscale.hpp"
#include "mlx_stage_timing.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef GRAYSCALE_USE_CUDA
extern "C" int grayscale_cuda_begin(const uchar4 *, int, int);
extern "C" int grayscale_cuda_step();
extern "C" int grayscale_cuda_read(unsigned char *);
extern "C" int grayscale_cuda_end();
extern "C" int grayscale_cuda_convert(const uchar4 *, unsigned char *, int, int);
#endif
#ifdef GRAYSCALE_USE_MLX
extern "C" int resident_begin(const uchar4 *, int, int);
extern "C" int resident_step();
extern "C" int resident_read(unsigned char *);
extern "C" void resident_end();
#endif

static int count(const char *text)
{
    std::string s(text);
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Counts must be positive integers");
    const unsigned long v = std::stoul(s);
    if (v < 1 || v > 1000000)
        throw std::out_of_range("Count outside 1..1000000");
    return static_cast<int>(v);
}

static int syncGpu()
{
#ifdef GRAYSCALE_USE_MLX
    return grayscale_mlx_synchronize();
#elif defined(GRAYSCALE_USE_CUDA)
    return static_cast<int>(cudaDeviceSynchronize());
#else
    return 0;
#endif
}

static void check(int status)
{
    if (status)
        throw std::runtime_error("GPU status " + std::to_string(status));
}

static int run(int argc, char **argv)
{
    if (argc != 7)
        throw std::invalid_argument(
            "Usage: batch_driver image batch_size host|resident|stages warmups repeats same|varied");
    // argc includes the executable: six user arguments are required.
    const int batch = count(argv[2]), warmups = count(argv[4]), repeats = count(argv[5]);
    // The final argument is a data-pattern check selector for test reproducibility.
    const bool varied = std::string(argv[6]) == "varied";
    if (!varied && std::string(argv[6]) != "same")
        throw std::invalid_argument("Last argument must be same or varied");
    const std::string scope(argv[3]);
    if (scope != "host" && scope != "resident" && scope != "stages")
        throw std::invalid_argument("Unknown scope");
#ifndef GRAYSCALE_RESIDENT_OPS
    if (scope == "stages")
        throw std::invalid_argument("Stage timing requires batch_mlx_ops");
#endif
#if !defined(GRAYSCALE_USE_MLX) && !defined(GRAYSCALE_USE_CUDA)
    if (scope != "host")
        throw std::invalid_argument("CPU baseline uses host memory; choose host");
#endif
    cv::Mat bgr = cv::imread(argv[1], cv::IMREAD_COLOR), image;
    if (bgr.empty())
        throw std::invalid_argument("Cannot load image");
    cv::cvtColor(bgr, image, cv::COLOR_BGR2RGBA);
    if (!image.isContinuous())
        image = image.clone();
    const size_t perImage = image.total();
    if (perImage > static_cast<size_t>(std::numeric_limits<int>::max()) / batch)
        throw std::out_of_range("Batch exceeds MLX int32 pixel limit");
    const size_t pixels = perImage * batch;
    // Bound total host allocations; the MLX graph needs additional working memory.
    if (pixels > 256ULL * 1024 * 1024)
        throw std::out_of_range("Batch exceeds 256M pixel safety limit");
    std::vector<uchar4> input(pixels);
    for (int b = 0; b < batch; ++b)
    {
        std::memcpy(input.data() + perImage * b, image.data, perImage * sizeof(uchar4));
        // Smoke tests distinguish batch entries to detect indexing/repetition errors.
        if (varied)
            input[perImage * b] = {static_cast<unsigned char>(b & 255), 255, 0, 13};
    }
    std::vector<unsigned char> expected(pixels), output(pixels);
    referenceCalculation(input.data(), expected.data(), 1, pixels);
#ifdef GRAYSCALE_USE_MLX
    const int liveBefore = grayscale_mlx_live_count();
    if (scope == "resident")
    {
        check(resident_begin(input.data(), static_cast<int>(pixels), 1));
        check(syncGpu());
    }
#endif
#ifdef GRAYSCALE_USE_CUDA
    // Preserve the original kernel's 2-D mapping; images are stacked vertically.
    if (scope == "resident")
    {
        check(grayscale_cuda_begin(input.data(), image.cols, image.rows * batch));
        check(syncGpu());
    }
#endif
    std::vector<double> samples;
    samples.reserve(repeats);
    std::vector<std::array<double, 4>> stageSamples;
    std::unique_ptr<MlxProfileRange> measuredRange;
    for (int i = -warmups; i < repeats; ++i)
    {
        check(syncGpu());
#ifdef MLX_PROFILE_NVTX
        if (i == 0)
            measuredRange.reset(new MlxProfileRange("mlx.measured"));
#endif
#ifdef GRAYSCALE_RESIDENT_OPS
        if (scope == "stages")
        {
            const auto stages = measureMlxStages(
                [&]
                { check(resident_begin(input.data(), static_cast<int>(pixels), 1)); },
                [&]
                { check(resident_step()); },
                [&]
                { check(resident_read(output.data())); },
                [&]
                { resident_end(); grayscale_mlx_reset_cache(); },
                [&]
                { check(syncGpu()); });
            if (grayscale_mlx_live_count() != liveBefore)
                throw std::runtime_error("Leaked MLX handles");
            if (std::memcmp(expected.data(), output.data(), pixels))
                throw std::runtime_error("Stage-timed batch differs from CPU reference");
            if (i >= 0)
            {
                samples.push_back(mlxStageTotal(stages));
                stageSamples.push_back(stages);
            }
            continue;
        }
#endif
        const auto start = std::chrono::steady_clock::now();
#ifdef GRAYSCALE_USE_MLX
        if (scope == "resident")
            check(resident_step());
        else
            check(grayscale_mlx_convert(input.data(), output.data(), static_cast<int>(pixels), 1));
#elif defined(GRAYSCALE_USE_CUDA)
        if (scope == "resident")
            check(grayscale_cuda_step());
        else
            check(grayscale_cuda_convert(input.data(), output.data(), image.cols, image.rows * batch));
#else
        referenceCalculation(input.data(), output.data(), 1, pixels);
#endif
        check(syncGpu());
        const auto end = std::chrono::steady_clock::now();
        if (i >= 0)
            samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
#ifdef GRAYSCALE_USE_MLX
        // Readback and validation are explicitly outside resident timing.
        if (scope == "resident")
            check(resident_read(output.data()));
#endif
#ifdef GRAYSCALE_USE_CUDA
        if (scope == "resident")
            check(grayscale_cuda_read(output.data()));
#endif
        if (std::memcmp(expected.data(), output.data(), pixels))
            throw std::runtime_error("Batch differs from CPU reference");
    }
    measuredRange.reset();
#ifdef GRAYSCALE_USE_MLX
    resident_end();
    grayscale_mlx_reset_cache();
    if (grayscale_mlx_live_count() != liveBefore)
        throw std::runtime_error("Leaked MLX handles");
#endif
#ifdef GRAYSCALE_USE_CUDA
    check(grayscale_cuda_end());
#endif
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double median = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2;
    std::cout << std::fixed << std::setprecision(9)
              << "BATCH_JSON {\"backend\":\"" << GRAYSCALE_BACKEND_NAME << "\",\"scope\":\"" << scope
              << "\",\"pattern\":\"" << (varied ? "varied" : "same") << "\",\"batch\":" << batch
              << ",\"width\":" << image.cols << ",\"height\":" << image.rows
              << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
              << ",\"correctness\":\"exact\",\"median_ms\":" << median
              << ",\"images_per_second\":" << batch * 1000.0 / median
              << ",\"megapixels_per_second\":" << pixels / median / 1000.0
              << ",\"samples_ms\":[";
    for (size_t i = 0; i < samples.size(); ++i)
    {
        if (i)
            std::cout << ',';
        std::cout << samples[i];
    }
    std::cout << ']';
    if (scope == "stages")
        writeMlxStageJson(std::cout, stageSamples);
    std::cout << "}\n";
    return 0;
}

int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
#ifdef GRAYSCALE_USE_MLX
        resident_end();
        grayscale_mlx_reset_cache();
#endif
#ifdef GRAYSCALE_USE_CUDA
        grayscale_cuda_end();
#endif
        std::cerr << e.what() << '\n';
        return 1;
    }
}
