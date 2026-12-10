#ifndef REFERENCE_H__
#define REFERENCE_H__

#include "utils.h"

// RGBA bytes in row-major pixel order; grayscale output is one byte per pixel.
// Ignore alpha; calculate in float32 and truncate to unsigned char.
// Fortran's corresponding shapes are (4, width, height) and (width, height).

void referenceCalculation(const uchar4 *const rgbaImage,
                          unsigned char *const greyImage,
                          size_t numRows,
                          size_t numCols);

#ifdef GRAYSCALE_USE_CUDA
void your_rgba_to_greyscale(const uchar4 *const h_rgbaImage,
                            uchar4 *const d_rgbaImage,
                            unsigned char *const d_greyImage,
                            size_t numRows, size_t numCols);
#endif

#ifdef GRAYSCALE_USE_MLX
extern "C" int grayscale_mlx_synchronize();
extern "C" void grayscale_mlx_reset_cache();
extern "C" int grayscale_mlx_setup_count();
extern "C" int grayscale_mlx_trace_count();
extern "C" int grayscale_mlx_live_count();
extern "C" int grayscale_mlx_convert(const uchar4 *rgba, unsigned char *gray,
                                     int width, int height);
#endif

// Host-buffer conversion timings; image decoding and correctness checks are excluded.
int benchmarkGrayscale(const uchar4 *rgba, unsigned char *gray, size_t rows, size_t cols,
                       const char *warmupText, const char *repeatText);

#endif
