#include "tone.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <stdexcept>

ToneImage loadToneImage(const char *name)
{
    cv::Mat raw = cv::imread(name, cv::IMREAD_COLOR | cv::IMREAD_ANYDEPTH), image;
    if (raw.empty())
        throw std::runtime_error("Cannot open HDR image");
    raw.convertTo(image, CV_32FC3);
    ToneImage out;
    out.width = image.cols;
    out.height = image.rows;
    size_t n = image.total();
    out.luminance.resize(n);
    out.x.resize(n);
    out.y.resize(n);
    const float *pixels = image.ptr<float>();
    for (size_t i = 0; i < n; ++i)
    {
        float b = pixels[3 * i], g = pixels[3 * i + 1], r = pixels[3 * i + 2];
        // Same xyY constants and evaluation order as the original HW3.cu.
        float X = (r * 0.4124f) + (g * 0.3576f) + (b * 0.1805f);
        float Y = (r * 0.2126f) + (g * 0.7152f) + (b * 0.0722f);
        float Z = (r * 0.0193f) + (g * 0.1192f) + (b * 0.9505f);
        float L = X + Y + Z;
        out.x[i] = L > 0.f ? X / L : 0.f;
        out.y[i] = L > 0.f ? Y / L : 1.f;
        out.luminance[i] = log10f(0.0001f + Y);
        if (!std::isfinite(out.luminance[i]))
            throw std::runtime_error("Image has unsupported luminance");
    }
    return out;
}

void saveToneImage(const char *name, const ToneImage &image, const std::vector<unsigned int> &cdf, float lo, float hi)
{
    cv::Mat result(image.height, image.width, CV_32FC3);
    float *p = result.ptr<float>();
    int bins = int(cdf.size());
    float scale = cdf.back() ? 1.f / cdf.back() : 0.f;
    for (size_t i = 0; i < image.luminance.size(); ++i)
    {
        int bin = hi > lo ? std::min(bins - 1, int((image.luminance[i] - lo) / (hi - lo) * bins)) : 0;
        float x = image.x[i], y = image.y[i], Y = cdf[bin] * scale;
        float X = y > 0.f ? x * (Y / y) : 0.f, Z = y > 0.f ? (1 - x - y) * (Y / y) : 0.f;
        p[3 * i] = ((X * 0.0557f) + (Y * -0.2040f) + (Z * 1.0570f)) * 255.f;
        p[3 * i + 1] = ((X * -0.9689f) + (Y * 1.8758f) + (Z * 0.0415f)) * 255.f;
        p[3 * i + 2] = ((X * 3.2406f) + (Y * -1.5372f) + (Z * -0.4986f)) * 255.f;
    }
    cv::Mat bytes;
    result.convertTo(bytes, CV_8UC3);
    if (!cv::imwrite(name, bytes))
        throw std::runtime_error("Cannot save tone-mapped image");
}
