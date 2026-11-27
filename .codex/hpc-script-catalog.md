# Grayscale HPC script catalog

Canonical scripts live in this repository's `.codex`; the transferred copies are
frozen by each campaign's SHA-256 manifest. No SIMPLE script is replaced.

| Script | Purpose |
| --- | --- |
| `submit_hpc_rgb2gray.sh` | Submit bounded build and dependent L40S CPU/CUDA comparison |
| `hpc_rgb2gray_build.sh` | Run-local OpenCV 4.10.0 and CPU/CUDA Release build |
| `hpc_rgb2gray_run.sh` | Run both implementations; retain statuses, logs and images |
| `hpc_rgb2gray_compare.cpp` | Independently count unequal output pixels and maximum byte error |
| `submit_hpc_rgb2gray_batch.sh` | Submit isolated 8-CPU build and dependent one-CPU, one-L40S batch sweep |
| `hpc_rgb2gray_batch_build.sh` | Freeze prior qualified OpenCV dependency and build CPU/CUDA batch drivers |
| `hpc_rgb2gray_batch_run.sh` | Gate on batch correctness, then run host/resident throughput sweep |

This coursework follows SIMPLE's HPC policy for identity, logs, bounded allocations,
submission dependencies and a single queue check. SIMPLE-specific source mirror,
Fortran build recipe, application environment and scientific-arm defaults do not
apply to this C++/CUDA exercise. An isolated run-local source snapshot needs no
shared mirror synchronization or shared-source lock. The run-local build lock is
released on exit. No retries or cleanup are automatic.
