#include "redeye.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

Scene load_scene(const char *image, const char *eye)
{
    const cv::Mat input = cv::imread(image, cv::IMREAD_COLOR);
    const cv::Mat pattern = cv::imread(eye, cv::IMREAD_COLOR);
    if (input.empty() || pattern.empty() || pattern.cols % 2 != 1 || pattern.rows % 2 != 1)
        throw std::runtime_error("Expected a color image and an odd-sized color template");
    if (input.total() > 16000000 || pattern.total() > 100000 ||
        !input.isContinuous() || !pattern.isContinuous())
        throw std::runtime_error("Image or template layout exceeds limits");
    Scene scene{input.cols, input.rows, {}, {}};
    const int n = input.rows * input.cols;
    const int taps = pattern.rows * pattern.cols;
    scene.bgr.assign(input.data, input.data + 3 * n);
    scene.keys.resize(n);
    std::vector<float> response(n, 1.f);
    // Retain the legacy channel product order: R, G, B.
    for (int channel : {2, 1, 0})
    {
        int sum = 0;
        for (int i = 0; i < taps; ++i)
            sum += pattern.data[3 * i + channel];
        float mean = float(double(sum) / taps);
        std::vector<float> centered(taps);
        float variance = 0.f;
        for (int i = 0; i < taps; ++i)
        {
            centered[i] = pattern.data[3 * i + channel] - mean;
            variance += centered[i] * centered[i];
        }
        for (int y = 0; y < input.rows; ++y)
        {
            for (int x = 0; x < input.cols; ++x)
            {
                auto pixel = [&](int row, int col)
                {
                    int r = std::max(0, std::min(input.rows - 1, y + row - pattern.rows / 2));
                    int c = std::max(0, std::min(input.cols - 1, x + col - pattern.cols / 2));
                    return float(input.ptr<unsigned char>(r)[3 * c + channel]);
                };
                float total = 0.f;
                for (int r = 0; r < pattern.rows; ++r)
                    for (int c = 0; c < pattern.cols; ++c)
                        total += pixel(r, c);
                float average = total / taps, cov = 0.f, energy = 0.f;
                for (int r = 0; r < pattern.rows; ++r)
                {
                    for (int c = 0; c < pattern.cols; ++c)
                    {
                        float value = pixel(r, c);
                        float diff = value - average;
                        cov += value * centered[r * pattern.cols + c];
                        energy += diff * diff;
                    }
                }
                response[y * input.cols + x] *= energy && variance ? cov / std::sqrt(energy * variance) : 0.f;
            }
        }
    }
    float minimum = *std::min_element(response.begin(), response.end());
    for (int i = 0; i < n; ++i)
    {
        float positive = response[i] - minimum;
        std::memcpy(&scene.keys[i], &positive, sizeof(positive));
    }
    return scene;
}

void verify_rendered_image(const char *filename, const char *gold)
{
    const cv::Mat actual = cv::imread(filename, cv::IMREAD_UNCHANGED);
    const cv::Mat expected = cv::imread(gold, cv::IMREAD_UNCHANGED);
    if (actual.empty() || expected.empty())
        throw std::runtime_error("Cannot read rendered image or gold image");
    if (actual.size() != expected.size() || actual.type() != expected.type() ||
        cv::norm(actual, expected, cv::NORM_INF) != 0)
        throw std::runtime_error("Rendered image differs from gold pixels");
}

void render(const Scene &scene, const Word *positions, const char *filename)
{
    std::vector<unsigned char> pixels = scene.bgr;
    const int n = scene.width * scene.height;
    for (int i = 0; i < std::min(40, n); ++i)
    {
        Word position = positions[n - i - 1];
        int x = position % scene.width, y = position / scene.width;
        for (int r = std::max(0, y - 9); r <= std::min(scene.height - 1, y + 9); ++r)
        {
            for (int c = std::max(0, x - 9); c <= std::min(scene.width - 1, x + 9); ++c)
            {
                int p = 3 * (r * scene.width + c);
                pixels[p + 2] = (pixels[p] + pixels[p + 1]) / 2;
            }
        }
    }
    cv::Mat image(scene.height, scene.width, CV_8UC3, pixels.data());
    if (!cv::imwrite(filename, image))
        throw std::runtime_error("Cannot write corrected image");
}
