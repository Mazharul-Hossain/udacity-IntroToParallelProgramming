// Homework 1
// Color to Greyscale Conversion

// A common way to represent color images is known as RGBA - the color
// is specified by how much Red, Grean and Blue is in it.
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

// You should fill in the kernel as well as set the block and grid sizes
// so that the entire image is processed.

#include "utils.h"
#include "device_launch_parameters.h"

const size_t blockWidth = 32; // threads per block on one dimension (32*32 total)

__global__ void rgba_to_greyscale(const uchar4 *const rgbaImage,
                                  unsigned char *const greyImage,
                                  size_t numRows, size_t numCols)
{
    // TODO
    // Fill in the kernel to convert from color to greyscale
    // the mapping from components of a uchar4 to RGBA is:
    // .x -> R ; .y -> G ; .z -> B ; .w -> A
    //
    // The output (greyImage) at each pixel should be the result of
    // applying the formula: output = .299f * R + .587f * G + .114f * B;
    // Note: We will be ignoring the alpha channel for this conversion

    // First create a mapping from the 2D block and grid locations
    // to an absolute 2D location in the image, then use that to
    // calculate a 1D offset

    size_t i = (size_t)(threadIdx.x + blockDim.x * blockIdx.x);
    size_t j = (size_t)(threadIdx.y + blockDim.y * blockIdx.y);

    if ((i >= numRows) || (j >= numCols))
    {
        return;
    }

    // expression must have pointer-to-object type but it has type "size_t" (aka "unsigned long")C/C++(142).
    // Use linear indexing to access elements in the arrays
    size_t idx = i * numCols + j;

    uchar4 rgba = rgbaImage[idx];
    float channelSum = .299f * rgba.x + .587f * rgba.y + .114f * rgba.z;
    greyImage[idx] = (unsigned char) channelSum;
}

void your_rgba_to_greyscale(const uchar4 *const h_rgbaImage, uchar4 *const d_rgbaImage,
                            unsigned char *const d_greyImage, size_t numRows, size_t numCols)
{
    // You must fill in the correct sizes for the blockSize and gridSize
    // currently only one block with one thread is being launched

    const dim3 blockSize(blockWidth, blockWidth, 1); // TODO

    unsigned int gridRow = (unsigned int)((numRows / blockWidth) + 1);
    unsigned int gridCol = (unsigned int)((numCols / blockWidth) + 1);
    const dim3 gridSize(gridRow, gridCol, 1); // TODO

    rgba_to_greyscale<<<gridSize, blockSize>>>(d_rgbaImage, d_greyImage, numRows, numCols);

    cudaDeviceSynchronize();
    checkCudaErrors(cudaGetLastError());
}

// Batch entry point: concatenate images vertically and reuse the original kernel.
// Submission only; the benchmark owns synchronization and transfer timing.
extern "C" int grayscale_cuda_launch(const uchar4* rgba, unsigned char* gray,
                                     int width, int height)
{
    if (width < 1 || height < 1) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 block(blockWidth, blockWidth, 1);
    const dim3 grid((static_cast<unsigned int>(height) + blockWidth - 1) / blockWidth,
                    (static_cast<unsigned int>(width) + blockWidth - 1) / blockWidth, 1);
    rgba_to_greyscale<<<grid, block>>>(rgba, gray, height, width);
    return static_cast<int>(cudaGetLastError());
}
