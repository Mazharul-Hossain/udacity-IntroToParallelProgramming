#include "blur.hpp"
#include <cmath>
#include <stdexcept>
std::vector<float> gaussianFilter(int width)
{
    if (width < 1 || width > 31 || width % 2 == 0)
        throw std::invalid_argument("Filter width must be odd and in 1..31");
    const float sigma = 2.f;
    std::vector<float> filter(width * width);
    float filterSum = 0.f; // for normalization

    for (int r = -width / 2; r <= width / 2; ++r)
    {
        for (int c = -width / 2; c <= width / 2; ++c)
        {
            float filterValue = expf(-(float)(c * c + r * r) / (2.f * sigma * sigma));
            filter.data()[(r + width / 2) * width + c + width / 2] = filterValue;
            filterSum += filterValue;
        }
    }

    float normalizationFactor = 1.f / filterSum;

    for (int r = -width / 2; r <= width / 2; ++r)
    {
        for (int c = -width / 2; c <= width / 2; ++c)
        {
            filter.data()[(r + width / 2) * width + c + width / 2] *= normalizationFactor;
        }
    }

    return filter;
}
