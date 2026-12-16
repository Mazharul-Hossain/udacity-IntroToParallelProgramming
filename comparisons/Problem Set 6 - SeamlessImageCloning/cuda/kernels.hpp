#pragma once
#include "clone.hpp"
#include <cuda_runtime.h>
cudaError_t clone_cuda_run(const Pixel *, const Pixel *, Pixel *, unsigned char *, unsigned char *, float *, float *,
                           float *, float *, int, int, int);
