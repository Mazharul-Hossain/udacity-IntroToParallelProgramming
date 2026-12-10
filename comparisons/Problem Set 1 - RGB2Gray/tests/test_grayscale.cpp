#include "grayscale.hpp"
#include <iostream>
#include <random>
#include <vector>

static bool verify(const std::vector<uchar4> &rgba, int width, int height,
                   const std::vector<unsigned char> &expected)
{
    std::vector<unsigned char> output(expected.size(), 0);
    const int status = grayscale_mlx_convert(rgba.data(), output.data(), width, height);
    if (status != 0)
    {
        std::cerr << "MLX conversion failed: " << status << '\n';
        return false;
    }
    int differences = 0;
    for (size_t i = 0; i < expected.size(); ++i)
    {
        if (output[i] != expected[i])
        {
            if (differences == 0)
                std::cerr << "First mismatch at pixel " << i << " RGB=("
                          << unsigned(rgba[i].x) << ',' << unsigned(rgba[i].y) << ',' << unsigned(rgba[i].z)
                          << "): expected " << unsigned(expected[i]) << ", got " << unsigned(output[i]) << '\n';
            ++differences;
        }
    }
    if (differences)
        std::cerr << differences << " incorrect pixels in " << width << 'x' << height << '\n';
    return differences == 0;
}

int main()
{
    grayscale_mlx_reset_cache();
    const int liveBefore = grayscale_mlx_live_count();
    // Independent, hand-computed anchors; values >127 exercise unsigned transfers.
    // CUDA fused multiply-add produces 164.999985 for (1,233,245), versus 165.
    const std::vector<uchar4> colors = {{0, 0, 0, 0}, {255, 255, 255, 255}, {255, 0, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {10, 20, 30, 0}, {10, 20, 30, 255}, {1, 233, 245, 255}};
    if (!verify(colors, 8, 1, {0, 255, 76, 149, 29, 18, 18, 165}))
        return 1;
    // Identical shape with new data must execute again without rebuilding the cache.
    auto changed = colors;
    changed[0] = {255, 0, 0, 13};
    if (!verify(changed, 8, 1, {76, 255, 76, 149, 29, 18, 18, 165}))
        return 1;
#ifdef GRAYSCALE_EXPECT_CACHED_METAL
    if (grayscale_mlx_setup_count() != 1)
        return 1;
#endif
#ifdef GRAYSCALE_EXPECT_COMPILED
    if (grayscale_mlx_setup_count() != 1 || grayscale_mlx_trace_count() != 1)
        return 1;
#endif

    std::mt19937 generator(344);
    const int shapes[][2] = {{1, 1}, {3, 5}, {5, 3}, {31, 33}, {33, 65}, {3, 5}};
    for (const auto &shape : shapes)
    {
        const int width = shape[0], height = shape[1];
        std::vector<uchar4> input(width * height);
        for (auto &pixel : input)
        {
            pixel = {static_cast<unsigned char>(generator() & 255),
                     static_cast<unsigned char>(generator() & 255),
                     static_cast<unsigned char>(generator() & 255),
                     static_cast<unsigned char>(generator() & 255)};
        }
        std::vector<unsigned char> expected(input.size());
        referenceCalculation(input.data(), expected.data(), height, width);
        const int setupsBefore = grayscale_mlx_setup_count();
        if (!verify(input, width, height, expected))
            return 1;
#ifdef GRAYSCALE_EXPECT_CACHED_METAL
        if (grayscale_mlx_setup_count() != setupsBefore + 1)
            return 1;
#endif
    }
    // Rounding changes can affect rare byte boundaries: cover all 256^3 RGB colors
    // through every MLX backend, including the compiled array-operation graph.
    // One red slice per call also checks fresh data with a constant input shape.
    std::vector<uchar4> allGreenBlue(256 * 256);
    std::vector<unsigned char> allExpected(allGreenBlue.size());
    for (int red = 0; red < 256; ++red)
    {
        for (int green = 0; green < 256; ++green)
        {
            for (int blue = 0; blue < 256; ++blue)
            {
                allGreenBlue[green * 256 + blue] = {
                    static_cast<unsigned char>(red), static_cast<unsigned char>(green),
                    static_cast<unsigned char>(blue), 255};
            }
        }
        referenceCalculation(allGreenBlue.data(), allExpected.data(), 256, 256);
        if (!verify(allGreenBlue, 256, 256, allExpected))
        {
            std::cerr << "Exhaustive RGB check failed at red=" << red << '\n';
            return 1;
        }
    }
    std::cout << "PASS: all 16,777,216 RGB colors match the CPU reference\n";
    grayscale_mlx_reset_cache();
    if (grayscale_mlx_live_count() != liveBefore)
    {
        std::cerr << "Reset left live MLX handles\n";
        return 1;
    }
    // Reinitialization after release is also a supported lifecycle.
    if (!verify(colors, 8, 1, {0, 255, 76, 149, 29, 18, 18, 165}))
        return 1;
    grayscale_mlx_reset_cache();
    if (grayscale_mlx_live_count() != liveBefore)
        return 1;
    std::cout << "PASS: known colors, alpha independence, unsigned bytes, and non-square/tail cases\n";
}
