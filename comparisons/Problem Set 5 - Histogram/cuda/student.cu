/* Udacity HW5
   Histogramming for Speed

   The goal of this assignment is compute a histogram
   as fast as possible.  We have simplified the problem as much as
   possible to allow you to focus solely on the histogramming algorithm.

   The input values that you need to histogram are already the exact
   bins that need to be updated.  This is unlike in HW3 where you needed
   to compute the range of the data and then do:
   bin = (val - valMin) / valRange to determine the bin.

   Here the bin is just:
   bin = val

   so the serial histogram calculation looks like:
   for (i = 0; i < numElems; ++i)
	 histo[val[i]]++;

   That's it!  Your job is to make it run as fast as possible!

   The values are normally distributed - you may take
   advantage of this fact in your implementation.

*/

#include "utils.h"
#include "device_launch_parameters.h"

const int N_THREADS = 1024;

__global__ void naiveHisto(const unsigned int *const vals, // INPUT
						   unsigned int *const histo,	   // OUPUT
						   int numVals)
{
	int tid = threadIdx.x;
	int global_id = tid + blockDim.x * blockIdx.x;
	if (global_id >= numVals)
		return;
	atomicAdd(&(histo[vals[global_id]]), 1);
}

__global__ void perBlockHisto(const unsigned int *const vals, // INPUT
							  unsigned int *const histo,	  // OUPUT
							  unsigned int numVals, int numBins)
{
	const size_t frame = blockIdx.y;
	const size_t valueBase = frame * numVals;
	const size_t histBase = frame * numBins;

	extern __shared__ unsigned int sharedHisto[]; // size as original histo

	// coalesced initialization: multiple blocks could manage the same shared histo
	for (int i = threadIdx.x; i < numBins; i += blockDim.x)
	{
		sharedHisto[i] = 0;
	}

	__syncthreads();

	size_t globalid = threadIdx.x + size_t(blockIdx.x) * blockDim.x;
	if (globalid < numVals)
		atomicAdd(&sharedHisto[vals[valueBase + globalid]], 1);

	__syncthreads();

	for (int i = threadIdx.x; i < numBins; i += blockDim.x)
	{
		const unsigned int count = sharedHisto[i];
		if (count != 0)
			atomicAdd(&histo[histBase + i], count);
	}
}

cudaError_t computeHistogramBatch(const unsigned int *const d_vals, // INPUT
						   unsigned int *const d_histo,		 // OUTPUT
						   const unsigned int numBins,
						   const unsigned int numElems,
						   const unsigned int numFrames)
{
	// TODO Launch the yourHisto kernel

	if (numFrames == 0 || numElems == 0)
		return cudaSuccess;

	const unsigned int blocks = 1 + (numElems - 1) / N_THREADS;
	const dim3 grid(blocks, numFrames);

	// naiveHisto <<< blocks, N_THREADS >>> (d_vals, d_histo, numElems);

	// more than 7x speedup over naiveHisto
	perBlockHisto<<<grid, N_THREADS, sizeof(unsigned int) * numBins>>>(d_vals, d_histo, numElems, numBins);

	// if you want to use/launch more than one kernel,
	// feel free

	return cudaGetLastError();
}

void computeHistogram(const unsigned int *const d_vals, // INPUT
					  unsigned int *const d_histo,		// OUTPUT
					  const unsigned int numBins,
					  const unsigned int numElems)
{
	checkCudaErrors(
		computeHistogramBatch(d_vals, d_histo, numBins, numElems, 1)
	);
	checkCudaErrors(cudaDeviceSynchronize());
}
