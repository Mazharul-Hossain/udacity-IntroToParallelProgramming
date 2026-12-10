#include "tone.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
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
    void oracle(const std::vector<float> &input, int n, int batch, int bins, std::vector<unsigned int> &cdf, std::vector<float> &ranges)
    {
        for (int b = 0; b < batch; ++b)
        {
            const float *p = input.data() + size_t(n) * b;
            float lo = *std::min_element(p, p + n), hi = *std::max_element(p, p + n);
            if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(hi - lo))
                throw std::runtime_error("Nonfinite range");
            for (int i = 0; i < n; ++i)
                if (!std::isfinite(p[i]))
                    throw std::runtime_error("Nonfinite luminance");
            referenceCalculation(p, cdf.data() + b * bins, 1, n, bins, lo, hi);
            ranges[2 * b] = lo;
            ranges[2 * b + 1] = hi;
        }
    }
    void compare(const std::vector<unsigned int> &a, const std::vector<unsigned int> &b, const std::vector<float> &x, const std::vector<float> &y)
    {
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i])
                throw std::runtime_error("CDF index " + std::to_string(i) + ": expected " + std::to_string(a[i]) + ", got " + std::to_string(b[i]));
        if (std::memcmp(x.data(), y.data(), x.size() * sizeof(float)))
            throw std::runtime_error("Minimum/maximum mismatch");
    }
    void verify(const std::vector<float> &input, int w, int h, int batch, int bins)
    {
        std::vector<unsigned int> expected(bins * batch), out(expected.size());
        std::vector<float> limits(2 * batch), actual(limits.size());
        oracle(input, w * h, batch, bins, expected, limits);
#ifdef TONE_GPU
        int live = tone_live_count();
        check(tone_begin(input.data(), w, h, batch, bins));
        for (int i = 0; i < 3; ++i)
        {
            check(tone_step());
            check(tone_sync());
            check(tone_read(out.data(), actual.data()));
            compare(expected, out, limits, actual);
        }
        check(tone_end());
        if (tone_live_count() != live)
            throw std::runtime_error("Live handle leak");
#else
        oracle(input, w * h, batch, bins, out, actual);
        compare(expected, out, limits, actual);
#endif
    }
    void knownCpuAnswers()
    {
        struct Case
        {
            const char *name;
            std::vector<float> input;
            std::vector<unsigned int> histogram, cdf;
            float lo, hi;
        };
        // Literal answers worked out by hand, independent of the reference routine.
        const Case cases[] = {
            {"singleton", {-3}, {1, 0, 0}, {0, 1, 1}, -3, -3},
            {"constant", {-2, -2, -2, -2}, {4, 0, 0, 0}, {0, 4, 4, 4}, -2, -2},
            {"one bin", {-4, 0, 4}, {3}, {0}, -4, 4},
            {"negative values and exact edges", {-4, -2, 0, 2, 4}, {1, 1, 1, 2}, {0, 1, 2, 3}, -4, 4},
            {"unsorted repeats", {4, 0, 2, 2, 1, 4}, {1, 1, 2, 2}, {0, 1, 2, 4}, 0, 4},
            {"empty middle bins", {0, 0, 8, 8}, {2, 0, 0, 0, 0, 0, 0, 2}, {0, 2, 2, 2, 2, 2, 2, 2}, 0, 8}};
        for (const auto &test : cases)
        {
            std::vector<unsigned int> actual(test.cdf.size(), std::numeric_limits<unsigned int>::max());
            std::vector<float> bounds(2, std::numeric_limits<float>::quiet_NaN());
            try
            {
                referenceCalculation(test.input.data(), actual.data(), 1, test.input.size(), actual.size(), bounds[0], bounds[1]);
                compare(test.cdf, actual, {test.lo, test.hi}, bounds);
                // Exclusive CDF differences recover each bin; the last uses total N.
                for (size_t i = 0; i < actual.size(); ++i)
                {
                    unsigned int next = i + 1 < actual.size() ? actual[i + 1] : unsigned(test.input.size());
                    if (next - actual[i] != test.histogram[i])
                        throw std::runtime_error("Histogram bin " + std::to_string(i) + " mismatch");
                }
            }
            catch (const std::exception &e)
            {
                throw std::runtime_error(std::string("CPU known answer (") + test.name + "): " + e.what());
            }
        }
        std::cout << "PASS: 6 hand-calculated CPU histogram/CDF/extrema cases\n";
    }
    void tests()
    {
        knownCpuAnswers();
        std::vector<float> anchor = {2, 4, 3, 3, 1, 7, 4, 5, 7, 0, 9, 4, 3, 2}, ranges(2);
        std::vector<unsigned int> counts(3);
        oracle(anchor, 14, 1, 3, counts, ranges);
        if (counts != std::vector<unsigned int>({0, 4, 11}) || ranges != std::vector<float>({0, 9}))
            throw std::runtime_error("Independent CDF anchor failed");
        verify(anchor, 14, 1, 1, 3);
        // Regression: multiply-before-divide originally put this value in bin 14, not 15.
        std::vector<float> rounding = {-3.25f, -3.25f + 3.1f, std::nextafter(-1.75f, -INFINITY)};
        std::vector<unsigned int> edge(31);
        std::vector<float> extrema(2);
        oracle(rounding, 3, 1, 31, edge, extrema);
        if (edge[15] != 1 || edge[16] != 2)
            throw std::runtime_error("Binning-order anchor failed");
        verify(rounding, 3, 1, 1, 31);
        std::mt19937 random(3443);
        const int shapes[][2] = {{1, 1}, {1, 17}, {17, 1}, {31, 33}, {33, 65}, {1023, 1}, {1024, 1}, {1025, 1}};
        for (auto &shape : shapes)
            for (int batch : {1, 3})
                for (int bins : {1, 2, 3, 31, 256, 1024})
                {
                    int n = shape[0] * shape[1];
                    std::vector<float> values(n * batch);
                    for (float &x : values)
                        x = (int(random() % 8192) - 4096) / 256.f;
                    if (batch > 1)
                        std::fill(values.begin(), values.begin() + n, -3.25f);
                    try
                    {
                        verify(values, shape[0], shape[1], batch, bins);
                    }
                    catch (const std::exception &e)
                    {
                        throw std::runtime_error("shape=" + std::to_string(shape[0]) + "x" + std::to_string(shape[1]) + " batch=" + std::to_string(batch) + " bins=" + std::to_string(bins) + ": " + e.what());
                    }
                }
        // Probe both sides of bin boundaries, exact endpoints, and recursively reduced tails.
        for (int bins : {3, 31, 256, 1024})
        {
            std::vector<float> v = {0, 1};
            for (int i = 1; i < bins; ++i)
            {
                float x = float(i) / bins;
                v.push_back(std::nextafter(x, 0.f));
                v.push_back(x);
                v.push_back(std::nextafter(x, 1.f));
            }
            verify(v, int(v.size()), 1, 1, bins);
        }
        std::vector<float> large(1048577);
        for (size_t i = 0; i < large.size(); ++i)
            large[i] = float(i % 127);
        large.back() = 4096.f;
        verify(large, int(large.size()), 1, 1, 1024);
        // More than 1024 partial reductions per frame: exercise recursive
        // reduction strides with distinct per-image extrema and distributions.
        const size_t n = large.size();
        std::vector<float> largeBatch(3 * n);
        for (size_t i = 0; i < n; ++i)
        {
            largeBatch[i] = large[i];
            largeBatch[n + i] = -large[i] - 3.f;
            largeBatch[2 * n + i] = large[i] * 0.25f + 7.f;
        }
        verify(largeBatch, int(n), 1, 3, 31);
        std::cout << "PASS: independent exclusive CDF, flat inputs, extrema, bin edges, scan sizes, reduction tails, distinct batches, repeated execution and cleanup\n";
    }
    int positive(const char *text)
    {
        std::string s(text);
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Invalid count");
        auto n = std::stoul(s);
        if (n < 1 || n > 1000000)
            throw std::out_of_range("Count");
        return int(n);
    }
    int run(int argc, char **argv)
    {
        if (argc == 2 && std::string(argv[1]) == "--test")
        {
            tests();
            return 0;
        }
        bool bench = argc == 8 && std::string(argv[1]) == "--benchmark";
        if (!bench && !((argc == 3 || argc == 4) && std::string(argv[1]) == "--image"))
            throw std::invalid_argument("Usage: --test | --image HDR [output.png] | --benchmark HDR batch host|resident warmups repeats bins");
        auto image = loadToneImage(argv[2]);
        int batch = bench ? positive(argv[3]) : 1, warmups = bench ? positive(argv[5]) : 1, repeats = bench ? positive(argv[6]) : 1, bins = bench ? positive(argv[7]) : 1024;
        std::string scope = bench ? argv[4] : "host";
        if (batch > 1024 || bins > 1024 || (scope != "host" && scope != "resident"))
            throw std::invalid_argument("Bins 1..1024; host or resident");
#ifndef TONE_GPU
        if (scope != "host")
            throw std::invalid_argument("CPU uses host buffers");
#endif
        size_t n = image.luminance.size();
        if (n > 32000000ULL / batch)
            throw std::out_of_range("Batch exceeds 32M samples");
        std::vector<float> input;
        input.reserve(n * batch);
        for (int i = 0; i < batch; ++i)
            input.insert(input.end(), image.luminance.begin(), image.luminance.end());
        std::vector<unsigned int> expected(bins * batch), out(expected.size());
        std::vector<float> limits(2 * batch), actual(limits.size());
        oracle(input, int(n), batch, bins, expected, limits);
#ifdef TONE_GPU
        int live = tone_live_count();
        if (scope == "resident")
        {
            check(tone_begin(input.data(), image.width, image.height, batch, bins));
            check(tone_sync());
        }
#endif
        std::vector<double> samples;
        for (int i = -warmups; i < repeats; ++i)
        {
#ifdef TONE_GPU
            check(tone_sync());
#endif
            auto start = std::chrono::steady_clock::now();
#ifdef TONE_GPU
            if (scope == "host")
                check(tone_begin(input.data(), image.width, image.height, batch, bins));
            check(tone_step());
            check(tone_sync());
            if (scope == "host")
            {
                check(tone_read(out.data(), actual.data()));
                check(tone_end());
                check(tone_sync());
            }
#else
            if (bench)
            {
                // Time the CPU reference without the validation scans.
                for (int frame = 0; frame < batch; ++frame)
                    referenceCalculation(input.data() + n * frame, out.data() + bins * frame, 1, n, bins, actual[2 * frame], actual[2 * frame + 1]);
            }
            else
                oracle(input, int(n), batch, bins, out, actual);
#endif
            auto stop = std::chrono::steady_clock::now();
            if (i >= 0)
                samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
#ifdef TONE_GPU
            if (scope == "resident")
                check(tone_read(out.data(), actual.data()));
#endif
            compare(expected, out, limits, actual);
        }
#ifdef TONE_GPU
        check(tone_end());
        if (tone_live_count() != live)
            throw std::runtime_error("Leaked handles");
#endif
        if (!bench && argc == 4)
        {
            std::vector<unsigned int> first(out.begin(), out.begin() + bins);
            saveToneImage(argv[3], image, first, actual[0], actual[1]);
        }
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        double median = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2;
        std::cout << std::fixed << std::setprecision(9) << "TONE_JSON {\"backend\":\"" << TONE_BACKEND << "\",\"scope\":\"" << scope << "\",\"batch\":" << batch
                  << ",\"width\":" << image.width << ",\"height\":" << image.height << ",\"bins\":" << bins << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
                  << ",\"correctness\":\"exact\",\"median_ms\":" << median << ",\"images_per_second\":" << batch * 1000. / median << ",\"samples_ms\":[";
        for (size_t i = 0; i < samples.size(); ++i)
        {
            if (i)
                std::cout << ',';
            std::cout << samples[i];
        }
        std::cout << "]}\nPASS\n";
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
#ifdef TONE_GPU
        tone_end();
#endif
        std::cerr << e.what() << '\n';
        return 1;
    }
}
