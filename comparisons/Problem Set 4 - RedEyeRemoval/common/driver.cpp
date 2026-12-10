#include "redeye.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace
{
    struct Pairs
    {
        std::vector<Word> keys, positions;
        explicit Pairs(std::size_t n) : keys(n), positions(n) {}
    };

    void check(int status)
    {
        if (status)
            throw std::runtime_error("GPU status " + std::to_string(status));
    }

    void same(const Pairs &expected, const Pairs &actual)
    {
        for (std::size_t i = 0; i < expected.keys.size(); ++i)
        {
            if (expected.keys[i] != actual.keys[i] || expected.positions[i] != actual.positions[i])
                throw std::runtime_error("Pair mismatch at " + std::to_string(i) +
                                         ", expected key/position " + std::to_string(expected.keys[i]) + "/" +
                                         std::to_string(expected.positions[i]) + ", got " + std::to_string(actual.keys[i]) +
                                         "/" + std::to_string(actual.positions[i]));
        }
    }

    void cpu_sort(const Pairs &input, Pairs &work, Pairs &output, int n, int batch)
    {
        std::copy(input.keys.begin(), input.keys.end(), work.keys.begin());
        std::copy(input.positions.begin(), input.positions.end(), work.positions.begin());
        for (int b = 0; b < batch; ++b)
        {
            std::size_t offset = std::size_t(b) * n;
            reference_calculation(work.keys.data() + offset, work.positions.data() + offset,
                                  output.keys.data() + offset, output.positions.data() + offset, n);
        }
    }

    std::vector<double> run(const Pairs &input, Pairs &output, int n, int batch,
                            bool resident, int warmups, int repeats)
    {
        Pairs expected(input.keys.size()), work(input.keys.size());
        cpu_sort(input, work, expected, n, batch);
#ifdef EYE_GPU
        const int live = eye_live();
        if (resident)
        {
            check(eye_begin(input.keys.data(), input.positions.data(), n, batch));
            check(eye_sync());
        }
#else
        if (resident)
            throw std::invalid_argument("CPU uses host buffers");
#endif
        std::vector<double> times;
        for (int sample = -warmups; sample < repeats; ++sample)
        {
#ifdef EYE_GPU
            check(eye_sync());
#endif
            const auto start = std::chrono::steady_clock::now();
#ifdef EYE_GPU
            if (!resident)
                check(eye_begin(input.keys.data(), input.positions.data(), n, batch));
            check(eye_step());
            check(eye_sync());
            if (!resident)
            {
                check(eye_read(output.keys.data(), output.positions.data()));
                check(eye_end());
            }
#else
            cpu_sort(input, work, output, n, batch);
#endif
            const auto stop = std::chrono::steady_clock::now();
            if (sample >= 0)
                times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
#ifdef EYE_GPU
            if (resident)
                check(eye_read(output.keys.data(), output.positions.data()));
#endif
            same(expected, output);
        }
#ifdef EYE_GPU
        check(eye_end());
        if (eye_live() != live)
            throw std::runtime_error("MLX handles remain after cleanup");
#endif
        return times;
    }

    void tests()
    {
        std::mt19937 random(3444);
        for (int n : {1, 3, 31, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 3199})
            for (int batch : {1, 3})
            {
                Pairs input(n * batch), output(n * batch), expected(n * batch);
                std::vector<int> order(n);
                for (int frame = 0; frame < batch; ++frame)
                {
                    int offset = frame * n;
                    for (int i = 0; i < n; ++i)
                    {
                        const Word pool[] = {0u, 0x7fffffffu, 0x80000000u, 0xffffffffu};
                        input.keys[offset + i] = frame == 1 ? 0xffffffffu : (i % 2 ? pool[random() % 4] : Word(random()));
                        input.positions[offset + i] = Word(random());
                    }
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](int a, int b)
                                     { return input.keys[offset + a] < input.keys[offset + b]; });
                    for (int i = 0; i < n; ++i)
                    {
                        expected.keys[offset + i] = input.keys[offset + order[i]];
                        expected.positions[offset + i] = input.positions[offset + order[i]];
                    }
                }
                try
                {
                    run(input, output, n, batch, false, 0, 1);
                    same(expected, output);
#ifdef EYE_GPU
                    run(input, output, n, batch, true, 1, 2);
                    same(expected, output);
#endif
                }
                catch (const std::exception &error)
                {
                    throw std::runtime_error("Length " + std::to_string(n) + ", batch " +
                                             std::to_string(batch) + ": " + error.what());
                }
            }
        std::cout << "PASS: stable unsigned pairs, full uint32, duplicate keys, arbitrary payloads, scan tails, distinct batches, repeated work and cleanup\n";
    }

    int positive(const char *text)
    {
        std::string value(text);
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Expected a positive integer");
        auto number = std::stoul(value);
        if (number < 1 || number > 1000000)
            throw std::out_of_range("Count outside limits");
        return int(number);
    }

    int main_impl(int argc, char **argv)
    {
        if (argc == 2 && std::string(argv[1]) == "--test")
        {
            tests();
            return 0;
        }
        const bool bench = argc == 8 && std::string(argv[1]) == "--benchmark";
        if (!bench && !((argc >= 4 && argc <= 6) && std::string(argv[1]) == "--image"))
            throw std::invalid_argument("Use --test, --image photo template [output [gold]], or --benchmark photo template batch host|resident warmups repeats");
        Scene scene = load_scene(argv[2], argv[3]);
        int n = int(scene.keys.size()), batch = bench ? positive(argv[4]) : 1;
        if (n > 16000000 / batch)
            throw std::out_of_range("Batch exceeds 16 million pairs");
        std::string scope = bench ? argv[5] : "host";
        if (scope != "host" && scope != "resident")
            throw std::invalid_argument("Unknown timing scope");
        Pairs input(n * batch), output(n * batch);
        for (int i = 0; i < batch; ++i)
        {
            std::copy(scene.keys.begin(), scene.keys.end(), input.keys.begin() + i * n);
            std::iota(input.positions.begin() + i * n, input.positions.begin() + (i + 1) * n, 0u);
        }
        int warmups = bench ? positive(argv[6]) : 0, repeats = bench ? positive(argv[7]) : 1;
        auto times = run(input, output, n, batch, scope == "resident", warmups, repeats);
        if (!bench && argc >= 5)
            render(scene, output.positions.data(), argv[4]);
        if (!bench && argc == 6)
            verify_rendered_image(argv[4], argv[5]);
        auto ordered = times;
        std::sort(ordered.begin(), ordered.end());
        double median = (ordered[(ordered.size() - 1) / 2] + ordered[ordered.size() / 2]) / 2;
        std::cout << std::fixed << std::setprecision(9)
                  << "EYE_JSON {\"backend\":\"" << EYE_BACKEND << "\",\"scope\":\"" << scope
                  << "\",\"batch\":" << batch << ",\"width\":" << scene.width << ",\"height\":" << scene.height
                  << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats << ",\"correctness\":\"exact\",\"median_ms\":"
                  << median << ",\"images_per_second\":" << batch * 1000. / median << ",\"samples_ms\":[";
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
#ifdef EYE_GPU
        eye_end();
#endif
        std::cerr << error.what() << '\n';
        return 1;
    }
}
