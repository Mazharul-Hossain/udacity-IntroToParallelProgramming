// Udacity HW1 Solution

#include <iostream>
#include <limits>
#ifdef GRAYSCALE_USE_CUDA
#include "timer.h"
#endif
#include "utils.h"
#include <string>
#include <stdio.h>
#include "grayscale.hpp"
#include "compare.h"

// include the definitions of the above functions for this homework
#include "HW1.cpp"

int main(int argc, char **argv)
{
    uchar4 *h_rgbaImage, *d_rgbaImage;
    unsigned char *h_greyImage, *d_greyImage;

    std::string input_file = "cinque_terre_small.jpg";
    std::string output_file = "HW1_output.png";
    std::string reference_file = "HW1_reference.png";
    double perPixelError = 0.0;
    double globalError = 0.0;
    bool useEpsCheck = false;
    const bool benchmark = argc > 1 && std::string(argv[1]) == "--benchmark";
    if (benchmark)
    {
        if (argc != 3 && argc != 5)
        {
            std::cerr << "Usage: " << argv[0]
                      << " --benchmark input_file [warmups repeats]" << std::endl;
            return 2;
        }
        input_file = argv[2];
    }
    else
        switch (argc)
        {
        case 2:
            input_file = std::string(argv[1]);
            break;
        case 3:
            input_file = std::string(argv[1]);
            output_file = std::string(argv[2]);
            break;
        case 4:
            input_file = std::string(argv[1]);
            output_file = std::string(argv[2]);
            reference_file = std::string(argv[3]);
            break;
        case 6:
            useEpsCheck = true;
            input_file = std::string(argv[1]);
            output_file = std::string(argv[2]);
            reference_file = std::string(argv[3]);
            perPixelError = atof(argv[4]);
            globalError = atof(argv[5]);
            break;
        default:
            std::cerr << "Usage: ./HW1 input_file [output_filename] [reference_filename] [perPixelError] [globalError]" << std::endl;
            exit(1);
        }

    printf("Start main: %s\n", input_file.c_str());

    // load the image and give us our input and output pointers
    preProcess(&h_rgbaImage, &h_greyImage, &d_rgbaImage, &d_greyImage, input_file);

    if (benchmark)
    {
        const int status = benchmarkGrayscale(h_rgbaImage, h_greyImage, numRows(), numCols(),
                                              argc == 5 ? argv[3] : "10",
                                              argc == 5 ? argv[4] : "100");
#ifdef GRAYSCALE_USE_MLX
        grayscale_mlx_reset_cache();
#endif
        cleanup();
        return status;
    }

#ifdef GRAYSCALE_USE_CUDA
    GpuTimer timer;
    timer.Start();
    // call the students' code
    your_rgba_to_greyscale(h_rgbaImage, d_rgbaImage, d_greyImage, numRows(), numCols());
    timer.Stop();

    int err = printf("Your code ran in: %f msecs.\n", timer.Elapsed());

    if (err < 0)
    {
        // Couldn't print! Probably the student closed stdout - bad news
        std::cerr << "Couldn't print timing information! STDOUT Closed!" << std::endl;
        exit(1);
    }

    size_t numPixels = numRows() * numCols();
    checkCudaErrors(cudaMemcpy(h_greyImage, d_greyImage, sizeof(unsigned char) * numPixels, cudaMemcpyDeviceToHost));

#elif defined(GRAYSCALE_USE_MLX)
    static_assert(sizeof(uchar4) == 4, "MLX requires packed RGBA bytes");
    const size_t maxPixels = static_cast<size_t>(std::numeric_limits<int>::max());
    if (numCols() > maxPixels || numRows() > maxPixels / numCols())
    {
        std::cerr << "Image exceeds the MLX adapter's dimension limit." << std::endl;
        return 1;
    }
    int status = grayscale_mlx_convert(h_rgbaImage, h_greyImage,
                                       static_cast<int>(numCols()), static_cast<int>(numRows()));
    if (status != 0)
    {
        std::cerr << "MLX grayscale conversion failed (status " << status << ")." << std::endl;
        grayscale_mlx_reset_cache();
        return status;
    }
#else
    referenceCalculation(h_rgbaImage, h_greyImage, numRows(), numCols());
#endif

    // check results and output the grey image
    postProcess(output_file, h_greyImage);

    referenceCalculation(h_rgbaImage, h_greyImage, numRows(), numCols());

    postProcess(reference_file, h_greyImage);

    // generateReferenceImage(input_file, reference_file);
    compareImages(reference_file, output_file, useEpsCheck, perPixelError,
                  globalError);

#ifdef GRAYSCALE_USE_MLX
    grayscale_mlx_reset_cache();
#endif
    cleanup();

    return 0;
}
