#include "clone.hpp"
#include <algorithm>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

Scene load_scene(const char *source, const char *destination)
{
    const cv::Mat s = cv::imread(source, cv::IMREAD_COLOR);
    const cv::Mat d = cv::imread(destination, cv::IMREAD_COLOR);
    if (s.empty() || d.empty() || s.size() != d.size() || s.total() > clone_max_pixels)
        throw std::runtime_error("Expected two readable, equally sized color images within the pixel limit");
    Scene scene{s.cols, s.rows, {}, {}};
    scene.source.resize(s.total());
    scene.destination.resize(s.total());
    for (int y = 0; y < s.rows; ++y)
    {
        for (int x = 0; x < s.cols; ++x)
        {
            const auto a = s.at<cv::Vec3b>(y, x), b = d.at<cv::Vec3b>(y, x);
            scene.source[y * s.cols + x] = {a[2], a[1], a[0], 255};
            scene.destination[y * s.cols + x] = {b[2], b[1], b[0], 255};
        }
    }
    return scene;
}

void save_image(const Pixel *pixels, int width, int height, const char *filename)
{
    cv::Mat image(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const auto p = pixels[y * width + x];
            image.at<cv::Vec3b>(y, x) = {p.z, p.y, p.x};
        }
    if (!cv::imwrite(filename, image))
        throw std::runtime_error("Cannot write output image");
}

void verify_image(const Pixel *pixels, int width, int height, const char *filename, int tolerance)
{
    const cv::Mat gold = cv::imread(filename, cv::IMREAD_COLOR);
    if (gold.empty() || gold.cols != width || gold.rows != height)
        throw std::runtime_error("Invalid gold/output image dimensions");
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const auto p = pixels[y * width + x];
            const auto q = gold.at<cv::Vec3b>(y, x);
            if (std::abs(int(p.x) - q[2]) > tolerance || std::abs(int(p.y) - q[1]) > tolerance ||
                std::abs(int(p.z) - q[0]) > tolerance)
                throw std::runtime_error("Rendered/gold pixels differ at " + std::to_string(y * width + x));
        }
}
