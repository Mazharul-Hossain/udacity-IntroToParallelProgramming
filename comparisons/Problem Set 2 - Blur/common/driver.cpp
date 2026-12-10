#include "blur.hpp"
#include "mlx_stage_timing.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

namespace
{
    void check(int status)
    {
        if (status)
            throw std::runtime_error("GPU status " + std::to_string(status));
    }
    void cpu(const std::vector<uchar4> &input, std::vector<uchar4> &output,
             int w, int h, int batch, const std::vector<float> &f, int k)
    {
        const size_t n = static_cast<size_t>(w) * h;
        for (int b = 0; b < batch; ++b)
            referenceCalculation(input.data() + b * n, output.data() + b * n, h, w, f.data(), k);
    }
    void equal(const std::vector<uchar4> &a, const std::vector<uchar4> &b)
    {
        const auto *x = reinterpret_cast<const unsigned char *>(a.data());
        const auto *y = reinterpret_cast<const unsigned char *>(b.data());
        size_t differences = 0, first = 0;
        int maximum = 0;
        for (size_t i = 0; i < a.size() * 4; ++i)
            if (x[i] != y[i])
            {
                if (!differences)
                    first = i;
                ++differences;
                maximum = std::max(maximum, std::abs(int(x[i]) - int(y[i])));
            }
        if (differences)
            throw std::runtime_error("mismatched bytes=" + std::to_string(differences) +
                                     " max_difference=" + std::to_string(maximum) + " first_byte=" + std::to_string(first));
    }
    void verify(const std::vector<uchar4> &input, int w, int h, int batch, const std::vector<float> &f, int k)
    {
        std::vector<uchar4> expected(input.size()), output(input.size());
        cpu(input, expected, w, h, batch, f, k);
#ifdef BLUR_GPU
        int live = blur_live_count();
        check(blur_begin(input.data(), f.data(), w, h, batch, k));
        for (int iteration = 0; iteration < 3; ++iteration)
        {
            check(blur_step());
            check(blur_sync());
            check(blur_read(output.data()));
            equal(expected, output);
        }
        check(blur_end());
        if (blur_live_count() != live)
            throw std::runtime_error("MLX handles remain after release");
#else
        cpu(input, output, w, h, batch, f, k);
        equal(expected, output);
#endif
    }
    void tests()
    {
#if defined(BLUR_GPU) && !defined(GRAYSCALE_USE_CUDA)
        // The MLX adapter must reject oversized shapes before reading host buffers.
        const int maximum = std::numeric_limits<int>::max();
        const int invalidShapes[][3] = {{maximum, maximum, 3}, {maximum, maximum, maximum}, {32000001, 1, 1}, {1, 32000001, 1}, {1, 1, 32000001}, {4000, 4000, 3}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}, {-1, 1, 1}};
        const uchar4 tinyInput[3] = {};
        const float identity[] = {1.f};
        const int liveBefore = blur_live_count();
        for (const auto &shape : invalidShapes)
        {
            int status = blur_begin(tinyInput, identity, shape[0], shape[1], shape[2], 1);
            check(blur_end());
            if (status == 0)
                throw std::runtime_error("Invalid MLX dimensions were accepted");
            if (blur_live_count() != liveBefore)
                throw std::runtime_error("Failed MLX setup left live handles");
        }
#endif
        for (int width : {-1, 0, 2, 32, 33, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        {
            bool rejected = false;
            try
            {
                gaussianFilter(width);
            }
            catch (const std::invalid_argument &)
            {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("Invalid filter width was accepted");
        }
        // Independent anchor: horizontal right-neighbor averaging, with edge clamp.
        std::vector<uchar4> anchor = {{64, 128, 192, 0}, {0, 0, 0, 17}}, out(2);
        std::vector<float> directional(9, 0.f);
        directional[4] = directional[5] = 0.5f;
        cpu(anchor, out, 2, 1, 1, directional, 3);
        equal(out, {{32, 64, 96, 255}, {0, 0, 0, 255}});
        verify(anchor, 2, 1, 1, directional, 3);
        std::mt19937 random(3442);
        const int shapes[][2] = {{1, 1}, {1, 17}, {17, 1}, {3, 5}, {5, 3}, {31, 33}, {33, 65}, {3, 5}};
        for (const auto &shape : shapes)
            for (int batch : {1, 3})
                for (int k : {1, 3, 9, 31})
                {
                    int w = shape[0], h = shape[1];
                    std::vector<uchar4> input(w * h * batch);
                    for (auto &p : input)
                        p = {static_cast<unsigned char>(random()), static_cast<unsigned char>(random()),
                             static_cast<unsigned char>(random()), static_cast<unsigned char>(random())};
                    // Distinct neighboring frames detect accidental blur across batch boundaries.
                    if (batch > 1)
                        for (int i = 0; i < w * h; ++i)
                        {
                            input[i] = {0, 0, 0, 0};
                            input[w * h + i] = {255, 255, 255, 37};
                        }
                    auto f = gaussianFilter(k);
                    if (k == 3)
                    {
                        const int taps[] = {1, 2, 3, 4, 5, 6, 7, 8, 28};
                        for (int i = 0; i < 9; ++i)
                            f[i] = taps[i] / 64.f;
                    }
                    try
                    {
                        const bool progress = std::getenv("BLUR_TEST_PROGRESS") != nullptr;
                        const auto started = std::chrono::steady_clock::now();
                        if (progress)
                            std::cerr << "CASE " << w << 'x' << h << " batch=" << batch << " filter=" << k << std::endl;
                        verify(input, w, h, batch, f, k);
                        if (progress)
                            std::cerr << "CASE PASS " << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << " seconds" << std::endl;
                    }
                    catch (const std::exception &e)
                    {
                        throw std::runtime_error(std::to_string(w) + "x" + std::to_string(h) +
                                                 " batch=" + std::to_string(batch) + " filter=" + std::to_string(k) + ": " + e.what());
                    }
                }
        std::cout << "PASS: anchors, asymmetric filters, clamp, alpha, singleton/tail shapes, distinct batches, repeated execution and cleanup\n";
    }
    int positive(const char *text)
    {
        std::string s(text);
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Invalid count");
        unsigned long n = std::stoul(s);
        if (n < 1 || n > 1000000)
            throw std::out_of_range("Count outside 1..1000000");
        return int(n);
    }
    int run(int argc, char **argv)
    {
        if (argc == 2 && std::string(argv[1]) == "--test")
        {
            tests();
            return 0;
        }
        bool benchmark = argc == 8 && std::string(argv[1]) == "--benchmark";
        if (!benchmark && !((argc == 3 || argc == 4) && std::string(argv[1]) == "--image"))
            throw std::invalid_argument("Usage: --test | --image input | --benchmark input batch host|resident|stages warmups repeats filter_width");
        int batch = benchmark ? positive(argv[3]) : 1, warmups = benchmark ? positive(argv[5]) : 1, repeats = benchmark ? positive(argv[6]) : 1, k = benchmark ? positive(argv[7]) : 9;
        std::string scope = benchmark ? argv[4] : "host";
        if (k % 2 == 0 || k > 31)
            throw std::invalid_argument("Filter width must be odd and <=31");
        if (scope != "host" && scope != "resident" && scope != "stages")
            throw std::invalid_argument("Unknown scope");
#ifndef BLUR_PROFILE_MLX_OPS
        if (scope == "stages")
            throw std::invalid_argument("Stage timing requires blur_mlx_ops");
#endif
#ifndef BLUR_GPU
        if (scope == "resident")
            throw std::invalid_argument("CPU baseline uses host buffers");
#endif
        cv::Mat bgr = cv::imread(argv[2], cv::IMREAD_COLOR), image;
        if (bgr.empty())
            throw std::runtime_error("Cannot load image");
        cv::cvtColor(bgr, image, cv::COLOR_BGR2RGBA);
        size_t n = image.total();
        if (n > 32000000ULL / batch)
            throw std::out_of_range("Batch exceeds 32M pixels");
        std::vector<uchar4> input(n * batch), expected(n * batch), output(n * batch);
        for (int b = 0; b < batch; ++b)
            std::memcpy(input.data() + b * n, image.data, n * 4);
        auto f = gaussianFilter(k);
        cpu(input, expected, image.cols, image.rows, batch, f, k);
#ifdef BLUR_GPU
        int live = blur_live_count();
        if (scope == "resident")
        {
            check(blur_begin(input.data(), f.data(), image.cols, image.rows, batch, k));
            check(blur_sync());
        }
#endif
        std::vector<double> samples;
        std::vector<std::array<double, 4>> stageSamples;
        std::unique_ptr<MlxProfileRange> measuredRange;
        for (int i = -warmups; i < repeats; ++i)
        {
#ifdef BLUR_GPU
            check(blur_sync());
#endif
#ifdef MLX_PROFILE_NVTX
            if (i == 0)
                measuredRange.reset(new MlxProfileRange("mlx.measured"));
#endif
#ifdef BLUR_PROFILE_MLX_OPS
            if (scope == "stages")
            {
                const auto stages = measureMlxStages(
                    [&]
                    { check(blur_begin(input.data(), f.data(), image.cols, image.rows, batch, k)); },
                    [&]
                    { check(blur_step()); },
                    [&]
                    { check(blur_read(output.data())); },
                    [&]
                    { check(blur_end()); },
                    [&]
                    { check(blur_sync()); });
                if (blur_live_count() != live)
                    throw std::runtime_error("Live handle leak");
                equal(expected, output);
                if (i >= 0)
                {
                    samples.push_back(mlxStageTotal(stages));
                    stageSamples.push_back(stages);
                }
                continue;
            }
#endif
            auto start = std::chrono::steady_clock::now();
#ifdef BLUR_GPU
            if (scope == "host")
                check(blur_begin(input.data(), f.data(), image.cols, image.rows, batch, k));
            check(blur_step());
            check(blur_sync());
            if (scope == "host")
            {
                check(blur_read(output.data()));
                check(blur_end());
                check(blur_sync());
            }
#else
            cpu(input, output, image.cols, image.rows, batch, f, k);
#endif
            auto stop = std::chrono::steady_clock::now();
            if (i >= 0)
                samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
#ifdef BLUR_GPU
            if (scope == "resident")
                check(blur_read(output.data()));
#endif
            equal(expected, output);
        }
        measuredRange.reset();
#ifdef BLUR_GPU
        check(blur_end());
        if (blur_live_count() != live)
            throw std::runtime_error("Live handle leak");
#endif
        if (!benchmark && argc == 4)
        {
            cv::Mat rgba(image.rows, image.cols, CV_8UC4, output.data()), blurred;
            cv::cvtColor(rgba, blurred, cv::COLOR_RGBA2BGR);
            if (!cv::imwrite(argv[3], blurred))
                throw std::runtime_error("Cannot write output image");
        }
        auto ordered = samples;
        std::sort(ordered.begin(), ordered.end());
        double median = (ordered[(ordered.size() - 1) / 2] + ordered[ordered.size() / 2]) / 2;
        std::cout << std::fixed << std::setprecision(9) << "BLUR_JSON {\"backend\":\"" << BLUR_BACKEND << "\",\"scope\":\"" << scope
                  << "\",\"batch\":" << batch << ",\"width\":" << image.cols << ",\"height\":" << image.rows << ",\"filter_width\":" << k
                  << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats << ",\"correctness\":\"exact\",\"median_ms\":" << median
                  << ",\"images_per_second\":" << batch * 1000. / median << ",\"samples_ms\":[";
        for (size_t i = 0; i < samples.size(); ++i)
        {
            if (i)
                std::cout << ',';
            std::cout << samples[i];
        }
        std::cout << ']';
        if (scope == "stages")
            writeMlxStageJson(std::cout, stageSamples);
        std::cout << "}\nPASS\n";
        return 0;
    }
}
int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
#ifdef BLUR_GPU
        blur_end();
#endif
        std::cerr << e.what() << '\n';
        return 1;
    }
}
