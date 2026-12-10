#pragma once
#include "utils.h"
#include <vector>
void referenceCalculation(const float *, unsigned int *, size_t, size_t, size_t, float &, float &);
struct ToneImage
{
    int width, height;
    std::vector<float> luminance, x, y;
};
ToneImage loadToneImage(const char *filename);
void saveToneImage(const char *, const ToneImage &, const std::vector<unsigned int> &, float, float);
extern "C" int tone_begin(const float *, int, int, int, int);
extern "C" int tone_step();
extern "C" int tone_read(unsigned int *, float *);
extern "C" int tone_end();
extern "C" int tone_sync();
extern "C" int tone_live_count();
