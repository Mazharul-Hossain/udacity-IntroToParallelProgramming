#include "histogram.hpp"
#include <stddef.h>
#include "reference_calc.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    void check(int status)
    {
        if (status)
            throw std::runtime_error("GPU status " + std::to_string(status));
    }

    std::vector<Word> generate(int n, int bins, int frames)
    {
        std::vector<Word> input(n * frames);
        std::mt19937 rng(3445);
        // A sum of twelve uniform bytes approximates a normal distribution.
        // Integer arithmetic and mt19937 make the sequence portable across hosts.
        for (auto &value : input)
        {
            int sum = 0;
            for (int k = 0; k < 12; ++k)
                sum += rng() & 255u;
            value = std::clamp(bins / 2 + (sum - 1530) * 100 / 256, 0, bins - 1);
        }
        return input;
    }

    void reference(const std::vector<Word> &values, std::vector<Word> &counts, int n, int bins, int frames)
    {
        for (int b = 0; b < frames; ++b)
            reference_calculation(values.data() + b * n, counts.data() + b * bins, bins, n);
    }

    void exact(const std::vector<Word> &expected, const std::vector<Word> &actual)
    {
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (expected[i] != actual[i])
                throw std::runtime_error("Bin " + std::to_string(i) + " expected " +
                                         std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
    }

    std::vector<double> run(const std::vector<Word> &input, int n, int bins, int frames,
                            bool resident, int warmups, int repeats, const std::vector<Word> &known = {})
    {
        std::vector<Word> expected(bins * frames), found(bins * frames);
        reference(input, expected, n, bins, frames);
        if (!known.empty())
            exact(known, expected);
#ifdef HIST_GPU
        int live = hist_live();
        if (resident)
        {
            check(hist_begin(input.data(), n, bins, frames));
            check(hist_sync());
        }
#else
        if (resident)
            throw std::invalid_argument("CPU uses host buffers");
#endif
        std::vector<double> times;
        for (int i = -warmups; i < repeats; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
#ifdef HIST_GPU
            if (!resident)
                check(hist_begin(input.data(), n, bins, frames));
            check(hist_step());
            check(hist_sync());
            if (!resident)
            {
                check(hist_read(found.data()));
                check(hist_end());
            }
#else
            reference(input, found, n, bins, frames);
#endif
            const auto stop = std::chrono::steady_clock::now();
            if (i >= 0)
                times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
#ifdef HIST_GPU
            if (resident)
                check(hist_read(found.data()));
#endif
            exact(expected, found);
            for (int frame = 0; frame < frames; ++frame)
                if (std::accumulate(found.begin() + frame * bins, found.begin() + (frame + 1) * bins, 0ull) != Word(n))
                    throw std::runtime_error("Count conservation failed");
        }
#ifdef HIST_GPU
        check(hist_end());
        if (hist_live() != live)
            throw std::runtime_error("Live handle count changed");
#endif
        return times;
    }

    void tests()
    {
        run({0, 3, 3, 1, 3, 2}, 3, 4, 2, false, 0, 1, {1, 0, 0, 2, 0, 1, 1, 1});
        for (int n : {1, 255, 256, 257, 1023, 1024, 1025, 4099})
        {
            for (int bins : {1, 7, 1024})
            {
                std::vector<Word> values(3 * n);
                std::vector<Word> expected(3 * bins);
                for (int i = 0; i < n; ++i)
                {
                    values[i] = 0;
                    values[n + i] = bins - 1;
                    values[2 * n + i] = i % bins;
                }
                expected[0] = n;
                expected[2 * bins - 1] = n;
                for (int bin = 0; bin < bins; ++bin)
                    expected[2 * bins + bin] = n / bins + (bin < n % bins);
                run(values, n, bins, 3, false, 0, 1, expected);
#ifdef HIST_GPU
                run(values, n, bins, 3, true, 1, 2, expected);
#endif
            }
        }
        std::cout << "PASS: independent bin counts, contention, block tails, separate frames, repeated execution and cleanup\n";
    }

    int positive(const char *text)
    {
        const std::string str(text);
        if (str.empty() || str.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Expected a positive integer");
        auto n = std::stoull(str);
        if (n < 1 || n > 16777216)
            throw std::out_of_range("Argument outside range");
        return int(n);
    }

    int main_impl(int argc, char **argv)
    {
        std::string mode = argc > 1 ? argv[1] : "";
        if (argc == 2 && mode == "--test")
        {
            tests();
            return 0;
        }
        if (argc == 2 && mode == "--assignment")
        {
            run(generate(10240000, 1024, 1), 10240000, 1024, 1, false, 0, 1);
            std::cout << "PASS: 10,240,000 generated values, 1024 bins\n";
            return 0;
        }
        if (argc != 8 || mode != "--benchmark")
            throw std::invalid_argument("Use --test, --assignment, or --benchmark count bins batch host|resident warmups repeats");
        int n = positive(argv[2]), bins = positive(argv[3]), frames = positive(argv[4]);
        std::string scope = argv[5];
        int warmups = positive(argv[6]), repeats = positive(argv[7]);
        if (bins > 1024 || frames > 1024 || n > 16777216 / frames || warmups > 1000 || repeats > 1000 ||
            (scope != "host" && scope != "resident"))
            throw std::invalid_argument("Invalid benchmark configuration");
        auto times = run(generate(n, bins, frames), n, bins, frames, scope == "resident", warmups, repeats);
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        double median = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2.;
        std::cout << std::setprecision(12) << "HIST_JSON {\"backend\":\"" << HIST_BACKEND << "\",\"scope\":\"" << scope
                  << "\",\"batch\":" << frames << ",\"count\":" << n << ",\"bins\":" << bins
                  << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats << ",\"correctness\":\"exact\",\"median_ms\":"
                  << median << ",\"values_per_second\":" << 1000. * n * frames / median << ",\"samples_ms\":[";
        for (std::size_t i = 0; i < times.size(); ++i)
            std::cout << (i ? "," : "") << times[i];
        std::cout << "]}\nPASS\n";
        return 0;
    }
}

int main(int argc, char **argv)
{
    try
    {
        return main_impl(argc, argv);
    }
    catch (const std::exception &error)
    {
#ifdef HIST_GPU
        hist_end();
#endif
        std::cerr << error.what() << '\n';
        return 1;
    }
}
