#ifndef GPU_TIMER_H__
#define GPU_TIMER_H__

#include <cuda_runtime.h>
#include "utils.h"

struct GpuTimer
{
  cudaEvent_t start;
  cudaEvent_t stop;

  GpuTimer()
  {
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
  }

  ~GpuTimer()
  {
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
  }

  void Start()
  {
    checkCudaErrors(cudaEventRecord(start, 0));
  }

  void Stop()
  {
    checkCudaErrors(cudaEventRecord(stop, 0));
  }

  float Elapsed()
  {
    float elapsed;
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&elapsed, start, stop));
    return elapsed;
  }
};

#endif  /* GPU_TIMER_H__ */
