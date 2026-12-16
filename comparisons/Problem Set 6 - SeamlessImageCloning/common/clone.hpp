#pragma once
#include "reference_calc.h"
#include "utils.h"
#include <vector>

constexpr int clone_iterations = 800;
constexpr int clone_max_pixels = 4000000;
using Pixel = uchar4;
struct Scene
{
    int width, height;
    std::vector<Pixel> source, destination;
};
Scene load_scene(const char *source, const char *destination);
void save_image(const Pixel *pixels, int width, int height, const char *filename);
void verify_image(const Pixel *pixels, int width, int height, const char *filename, int tolerance);
#ifdef CLONE_GPU
extern "C"
{
    int clone_begin(const Pixel *, const Pixel *, int width, int height, int batch);
    int clone_step();
    int clone_read(Pixel *);
    int clone_sync();
    int clone_end();
    int clone_live();
}
#endif
