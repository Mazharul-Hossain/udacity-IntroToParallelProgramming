// Homework 1
// Color to Greyscale Conversion

// A common way to represent color images is known as RGBA - the color
// is specified by how much Red, Green and Blue is in it.
// The 'A' stands for Alpha and is used for transparency, it will be
// ignored in this homework.

// Each channel Red, Blue, Green and Alpha is represented by one byte.
// Since we are using one byte for each color there are 256 different
// possible values for each color.  This means we use 4 bytes per pixel.

// Greyscale images are represented by a single intensity value per pixel
// which is one byte in size.

// To convert an image from color to grayscale one simple method is to
// set the intensity to the average of the RGB channels.  But we will
// use a more sophisticated method that takes into account how the eye
// perceives color and weights the channels unequally.

// The eye responds most strongly to green followed by red and then blue.
// The NTSC (National Television System Committee) recommends the following
// formula for color to greyscale conversion:

// I = .299f * R + .587f * G + .114f * B

// Notice the trailing f's on the numbers which indicate that they are
// single precision floating point constants and not double precision
// constants.

#include "utils.h"
#include "device_launch_parameters.h"
#include <limits>

const size_t blockWidth = 32; // threads per block on one dimension (32*32 total)

__global__ void rgba_to_greyscale(const uchar4 *const rgbaImage,
                                  unsigned char *const greyImage,
                                  size_t numRows, size_t numCols)
{
    // Adjacent x threads access adjacent pixels in the row-major image.
    // Widen before multiplication so index arithmetic uses size_t throughout.
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y;

    if ((row >= numRows) || (col >= numCols))
    {
        return;
    }

    const size_t idx = row * numCols + col;

    uchar4 rgba = rgbaImage[idx];
    float channelSum = .299f * rgba.x + .587f * rgba.y + .114f * rgba.z;
    greyImage[idx] = (unsigned char)channelSum;
}

// Shared submission path for the image driver and batch benchmarks.
// The caller owns synchronization; launch errors are returned immediately.
static cudaError_t launch_grayscale(const uchar4 *rgba, unsigned char *gray,
                                    size_t numRows, size_t numCols)
{
    if (!rgba || !gray || numRows == 0 || numCols == 0 ||
        numRows > std::numeric_limits<size_t>::max() / sizeof(uchar4) / numCols)
        return cudaErrorInvalidValue;

    const dim3 blockSize(blockWidth, blockWidth, 1);
    // Ceiling division without an extra block or overflow in dimension + 31.
    const size_t gridCols = 1 + (numCols - 1) / blockWidth;
    const size_t gridRows = 1 + (numRows - 1) / blockWidth;
    if (gridCols > std::numeric_limits<unsigned int>::max() ||
        gridRows > std::numeric_limits<unsigned int>::max())
        return cudaErrorInvalidConfiguration;
    const dim3 gridSize(static_cast<unsigned int>(gridCols),
                        static_cast<unsigned int>(gridRows), 1);

    // CUDA also validates the active device's grid and block limits at launch.
    rgba_to_greyscale<<<gridSize, blockSize>>>(rgba, gray, numRows, numCols);
    return cudaGetLastError();
}

void your_rgba_to_greyscale(const uchar4 *const h_rgbaImage, uchar4 *const d_rgbaImage,
                            unsigned char *const d_greyImage, size_t numRows, size_t numCols)
{
    (void)h_rgbaImage; // The driver has already uploaded the input.
    checkCudaErrors(launch_grayscale(d_rgbaImage, d_greyImage, numRows, numCols));
    checkCudaErrors(cudaDeviceSynchronize());
}

// Batch entry point: concatenate images vertically and reuse the original kernel.
// Submission only; the benchmark owns synchronization and transfer timing.
extern "C" int grayscale_cuda_launch(const uchar4 *rgba, unsigned char *gray,
                                     int width, int height)
{
    if (width < 1 || height < 1)
        return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(launch_grayscale(rgba, gray, size_t(height), size_t(width)));
}
