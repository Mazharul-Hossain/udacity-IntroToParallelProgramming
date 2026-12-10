#pragma once
#include <cstddef>
#include <vector>

using Word = unsigned int;
static_assert(sizeof(Word) == 4, "The exercise uses 32-bit words");

void reference_calculation(Word *, Word *, Word *, Word *, std::size_t);
struct Scene
{
    int width, height;
    std::vector<unsigned char> bgr;
    std::vector<Word> keys;
};
Scene load_scene(const char *image, const char *eye);
void render(const Scene &, const Word *positions, const char *filename);
void verify_rendered_image(const char *filename, const char *gold);

// Each frame has count keys and payloads. Inputs and outputs use frame-major order.
extern "C" int eye_begin(const Word *, const Word *, int count, int batch);
extern "C" int eye_step();
extern "C" int eye_read(Word *, Word *);
extern "C" int eye_end();
extern "C" int eye_sync();
extern "C" int eye_live();
