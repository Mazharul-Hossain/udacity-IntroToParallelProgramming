#include "clone.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace
{
    void check(int status)
    {
        if (status)
            throw std::runtime_error("Backend status " + std::to_string(status));
    }

    bool interior(const Pixel *s, int x, int y, int w, int h)
    {
        if (x == 0 || y == 0 || x + 1 == w || y + 1 == h)
            return false;
        auto mask = [&](int i)
        { return s[i].x != 255 || s[i].y != 255 || s[i].z != 255; };
        const int i = y * w + x;
        return mask(i) && mask(i - 1) && mask(i + 1) && mask(i - w) && mask(i + w);
    }

    void same(const std::vector<Pixel> &expected, const std::vector<Pixel> &actual, const std::vector<Pixel> &source, int w,
              int h)
    {
        const int n = w * h;
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            const int p = int(i % n);
            const bool active = interior(source.data() + i / n * n, p % w, p / w, w, h);
            const int tolerance = active ? 1 : 0;
            const auto a = actual[i], e = expected[i];
            if (std::abs(int(a.x) - e.x) > tolerance || std::abs(int(a.y) - e.y) > tolerance ||
                std::abs(int(a.z) - e.z) > tolerance || a.w != e.w)
                throw std::runtime_error("Pixel mismatch at " + std::to_string(i));
        }
    }

    void cpu(const std::vector<Pixel> &s, const std::vector<Pixel> &d, std::vector<Pixel> &out, int w, int h, int batch)
    {
        for (int frame = 0; frame < batch; ++frame)
        {
            const std::size_t base = std::size_t(frame) * w * h;
            reference_calc(s.data() + base, h, w, d.data() + base, out.data() + base);
        }
    }

    std::vector<double> run(const std::vector<Pixel> &s, const std::vector<Pixel> &d, std::vector<Pixel> &out, int w, int h,
                            int batch, bool resident, int warmups, int repeats)
    {
        std::vector<Pixel> expected(s.size());
        cpu(s, d, expected, w, h, batch);
#ifdef CLONE_GPU
        const int live = clone_live();
        if (resident)
        {
            check(clone_begin(s.data(), d.data(), w, h, batch));
            check(clone_sync());
        }
#else
        if (resident)
            throw std::invalid_argument("CPU supports host timing only");
#endif
        std::vector<double> times;
        for (int sample = -warmups; sample < repeats; ++sample)
        {
#ifdef CLONE_GPU
            check(clone_sync());
#endif
            const auto start = std::chrono::steady_clock::now();
#ifdef CLONE_GPU
            if (!resident)
                check(clone_begin(s.data(), d.data(), w, h, batch));
            check(clone_step());
            check(clone_sync());
            if (!resident)
            {
                check(clone_read(out.data()));
                check(clone_end());
            }
#else
            cpu(s, d, out, w, h, batch);
#endif
            const auto end = std::chrono::steady_clock::now();
#ifdef CLONE_GPU
            if (resident)
                check(clone_read(out.data()));
#endif
            same(expected, out, s, w, h);
            if (sample >= 0)
                times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
#ifdef CLONE_GPU
        check(clone_end());
        if (clone_live() != live)
            throw std::runtime_error("Backend handle leak");
#endif
        return times;
    }

    Scene synthetic(int w, int h, int frame, int mode)
    {
        Scene scene{w, h, {}, {}};
        scene.source.resize(w * h);
        scene.destination.resize(w * h);
        std::mt19937 rng(3446 + frame);
        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                const int i = y * w + x;
                scene.destination[i] = {static_cast<unsigned char>(rng() % 256), static_cast<unsigned char>(rng() % 256),
                                        static_cast<unsigned char>(rng() % 256),
                                        static_cast<unsigned char>(100 + frame % 100)};
                scene.source[i] = {255, 255, 255, 255};
                bool active = mode == 1 || ((mode == 2 || mode == 3) && x > 0 && y > 0 && x + 1 < w && y + 1 < h);
                if (mode == 3 && x == w / 2 && y == h / 2)
                    active = false;
                if (mode == 4 && x == w / 2 && y == h / 2)
                    active = true;
                if (active)
                    scene.source[i] = {static_cast<unsigned char>(rng() % 255), static_cast<unsigned char>(rng() % 255),
                                       static_cast<unsigned char>(rng() % 255), 255};
            }
        }
        return scene;
    }

    void tests()
    {
        // Hand-calculated anchor: a single strict interior pixel, zero source gradient.
        // Its four destination neighbors are all 40,60,80, so one iteration yields that value.
        for (bool resident : {false, true})
        {
#ifndef CLONE_GPU
            if (resident)
                continue;
#endif
            std::vector<Pixel> s(25, {255, 255, 255, 255}), d(25, {40, 60, 80, 123}), out(25);
            for (int y = 1; y < 4; ++y)
                for (int x = 1; x < 4; ++x)
                    s[y * 5 + x] = {100, 100, 100, 255};
            run(s, d, out, 5, 5, 1, resident, 0, 1);
            for (const auto p : out)
                if (p.x != 40 || p.y != 60 || p.z != 80 || p.w != 123)
                    throw std::runtime_error("Hand-calculated constant anchor failed");
            // Large positive/negative source gradients must clamp the center to [0,255].
            s[12] = {254, 0, 100, 255};
            for (int j : {7, 11, 13, 17})
                s[j] = {0, 254, 100, 255};
            run(s, d, out, 5, 5, 1, resident, 0, 1);
            if (out[12].x != 255 || out[12].y != 0 || out[12].z != 80)
                throw std::runtime_error("Hand-calculated clipping anchor failed");
        }
        for (const auto shape : {std::pair<int, int>{1, 1}, {2, 7}, {7, 2}, {3, 3}, {17, 19}, {33, 9}})
        {
            std::vector<Pixel> s, d, out;
            // Different masks in one batch exercise empty, edge-touching, padded, holed and single-pixel masks.
            for (int frame = 0; frame < 5; ++frame)
            {
                const auto scene = synthetic(shape.first, shape.second, frame, frame);
                s.insert(s.end(), scene.source.begin(), scene.source.end());
                d.insert(d.end(), scene.destination.begin(), scene.destination.end());
            }
            out.resize(s.size());
            for (bool resident : {false, true})
            {
#ifndef CLONE_GPU
                if (resident)
                    continue;
#endif
                run(s, d, out, shape.first, shape.second, 5, resident, 0, resident ? 2 : 1);
                if (std::memcmp(out.data(), d.data(), shape.first * shape.second * sizeof(Pixel)) != 0)
                    throw std::runtime_error("Empty mask must preserve destination exactly");
            }
        }
        std::cout << "PASS: independent anchors, clipping, empty masks, image edges, tails, batch isolation and repeated "
                     "execution\n";
    }

    int positive(const char *arg)
    {
        const std::string text(arg);
        if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Expected a positive integer");
        const auto v = std::stoull(text);
        if (v < 1 || v > clone_max_pixels)
            throw std::out_of_range("Argument exceeds limit");
        return int(v);
    }

    int main_impl(int argc, char **argv)
    {
        if (argc == 2 && std::string(argv[1]) == "--test")
        {
            tests();
            return 0;
        }
        if ((argc == 5 || argc == 6) && std::string(argv[1]) == "--image")
        {
            const auto scene = load_scene(argv[2], argv[3]);
            std::vector<Pixel> out(scene.source.size());
            run(scene.source, scene.destination, out, scene.width, scene.height, 1, false, 0, 1);
            save_image(out.data(), scene.width, scene.height, argv[4]);
            // Check the saved bytes as well as the in-memory result.
            verify_image(out.data(), scene.width, scene.height, argv[4], 0);
            if (argc == 6)
                verify_image(out.data(), scene.width, scene.height, argv[5], 1);
            std::cout << "PASS: fixture computation, rendered output and gold comparison\n";
            return 0;
        }
        if (argc != 9 || std::string(argv[1]) != "--benchmark")
            throw std::invalid_argument("Use --test, --image source destination output [gold], or --benchmark width height "
                                        "batch host|resident warmups repeats iterations");
        const int w = positive(argv[2]), h = positive(argv[3]), batch = positive(argv[4]);
        const std::string scope(argv[5]);
        const int warmups = positive(argv[6]), repeats = positive(argv[7]);
        // Keep a final explicit iteration argument so timing records state the fixed homework work.
        if (positive(argv[8]) != clone_iterations || batch > 64 || w > clone_max_pixels / h / batch || warmups > 100 ||
            repeats > 100 || (scope != "host" && scope != "resident"))
            throw std::invalid_argument("Invalid benchmark configuration (iterations must be 800)");
        std::vector<Pixel> s, d, out;
        for (int f = 0; f < batch; ++f)
        {
            auto scene = synthetic(w, h, f, 2);
            s.insert(s.end(), scene.source.begin(), scene.source.end());
            d.insert(d.end(), scene.destination.begin(), scene.destination.end());
        }
        out.resize(s.size());
        auto times = run(s, d, out, w, h, batch, scope == "resident", warmups, repeats);
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        const double median = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2;
        std::cout << std::setprecision(12) << "CLONE_JSON {\"backend\":\"" << CLONE_BACKEND << "\",\"scope\":\"" << scope
                  << "\",\"batch\":" << batch << ",\"width\":" << w << ",\"height\":" << h
                  << ",\"iterations\":800,\"correctness\":\"within_1_rgb_exact_boundary_alpha\",\"median_ms\":" << median
                  << ",\"samples_ms\":[";
        for (std::size_t i = 0; i < times.size(); ++i)
            std::cout << (i ? "," : "") << times[i];
        std::cout << "]}\n";
        return 0;
    }
} // namespace
int main(int argc, char **argv)
{
    try
    {
        return main_impl(argc, argv);
    }
    catch (const std::exception &e)
    {
#ifdef CLONE_GPU
        clone_end();
#endif
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
