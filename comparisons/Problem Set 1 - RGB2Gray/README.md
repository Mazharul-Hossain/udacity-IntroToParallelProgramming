# Problem Set 1 - RGB2Gray

Detailed reports, logs and evidence are local-only under
`.local-reports/comparisons/Problem Set 1 - RGB2Gray/results/` (from the repository root).
This README retains the shareable summary; local reports are not needed to build
or run the correctness tests.

CPU, CUDA, MLX array operations, and custom Metal implementations of
`uint8(0.299f*R + 0.587f*G + 0.114f*B)`, ignoring alpha and truncating the result.
The CPU loop and CUDA kernel originate in the original descriptive Problem
Set 1 directory. The numbered `Problem Sets/Problem Set 1` is unchanged.

```text
common/       Shared image/batch drivers, buffer interface and MLX support
cpu/          Original CPU reference
cuda/         CUDA kernel with checked launches, batch adapter and timer
mlx_ops/      Compiled Fortran array graph and legacy compiled-target alias
mlx_metal/    Fortran cached-kernel adapter and Metal kernel
tests/        Correctness cases and benchmark runners
results/      Readable summaries and one archive of detailed evidence
data/         Original image fixtures
CMakeLists.txt
Makefile
```

The image driver, batch driver and CPU reference are shared across backends.
The `mlx_ops` and legacy `mlx_compiled` targets share the compiled MLX graph;
cached and uncached Metal targets reuse the same adapter. Generated PNGs, the historical `cuda/HW1` binary,
builds, and extracted benchmark records are excluded from Git. Use freshly built
executables; the old binary is not runnable on this Mac.

## OpenCV 5 migration

Current builds require OpenCV 5 and C++17 (including CUDA host compilation).
On macOS use `brew install opencv` and
`-DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"`. Reconfigure existing
build directories with that path; old CMake caches may still select OpenCV 4.
Algorithms and CPU arithmetic are unchanged. Earlier benchmark tables and frozen
HPC jobs retain their recorded OpenCV 4 dependency; they do not qualify OpenCV 5
on NVIDIA. Fresh OpenCV 5 HPC validation remains required.

Local OpenCV 5.1.0 validation passed **14/14 tests** on CPU and Apple GPU
backends. Decoded fixture pixels and CPU/MLX/Metal output pixels matched the
OpenCV 4 baseline exactly. Fresh builds are in `build/opencv5`; the usual local
build directories were also reconfigured to OpenCV 5.

## Build CPU and CUDA

Requires CMake 3.25+, a C++ compiler and OpenCV development libraries
(core/imgproc/imgcodecs). From this directory:

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel 4
./build/cpu/HW1_cpu data/cinque_terre_small.jpg
```

On a Mac, dependencies are available through `brew install cmake opencv`.
If needed, pass `-DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"`.

CUDA requires an NVIDIA GPU/toolkit, on HPC or another NVIDIA machine:

```bash
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DGRAYSCALE_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --parallel 8
ctest --test-dir build/cuda --output-on-failure
./build/cuda/HW1_cuda data/cinque_terre_small.jpg
```

Architecture 89 targets L40S; use the target GPU's architecture elsewhere.
`make`, `make cuda`, and `make mlx` remain convenience wrappers accepting
`CMAKE_ARGS`. Use Release builds for timings. `make clean` removes local builds.

## Build MLX on Apple Silicon

Install `gcc`, `cmake`, `opencv`, and `mlx` with Homebrew, and build a matching
mlx-c dependency prefix. The current API validation uses GFortran 16.2.0,
OpenCV 5.1.0_2, MLX 0.32.5, and upstream mlx-c `3a68346`.
The older Homebrew mlx-c 0.8.0 installation is not the dependency used here.
Earlier measurements below used OpenCV 4. Python's
`mlx` package is not required. Use the same GFortran version for mlx-fortran and
this project; Fortran module files depend on the producing compiler.

```bash
MLXF_REPO="$HOME/Documents/GitHub/mlx-fortran"
MLXF_PREFIX="$MLXF_REPO/install_comparisons"
MLXC_PREFIX="/absolute/path/to/matching/mlx-c-prefix"
cmake -S "$MLXF_REPO" -B "$MLXF_REPO/build_comparisons" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DFORTLS=OFF \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$MLXF_PREFIX"
cmake --build "$MLXF_REPO/build_comparisons" --parallel 4
cmake --install "$MLXF_REPO/build_comparisons" --component mlxf

cmake -S . -B build/mlx -DCMAKE_BUILD_TYPE=Release \
  -DGRAYSCALE_BUILD_MLX=ON \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
  -Dmlxf_DIR="$MLXF_PREFIX/lib/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"
cmake --build build/mlx --parallel 4
ctest --test-dir build/mlx --output-on-failure

MLX_ENABLE_TF32=0 ./build/mlx/grayscale_mlx_ops data/cinque_terre_small.jpg
MLX_ENABLE_TF32=0 ./build/mlx/grayscale_mlx_metal data/cinque_terre_small.jpg
```

Image drivers accept `input [output.png reference.png]`; default PNG names are
reused, so run in separate output directories when retaining multiple outputs.
Metal reads its source from the absolute path recorded by CMake: reconfigure if
the checkout moves. An inaccessible Apple GPU is an error, not a CPU fallback.

For NVIDIA, use a CUDA-enabled mlx-fortran/mlx-c installation and add
`-DGRAYSCALE_MLX_BACKENDS=mlx_ops` when configuring this project. Custom Metal
targets require Apple hardware. The compiled `mlx_ops` path passed L40S
application validation on December 16, 2026; results are recorded below.

## Correctness and implementation details

C++ uses `-ffp-contract=off`, CUDA `--fmad=false`; comparisons remain byte-exact.
MLX bitcasts preserve unsigned RGBA bytes through Fortran's signed `int8` buffers.
CTest covers known colors, alpha independence, unsigned values, non-square/tail
sizes, shape changes, cache cleanup, and batches with changed pixels per entry.
Each of the four MLX correctness variants checks **all 16,777,216 RGB colors**
against the CPU reference.
The earlier comparison passed **13 Mac tests** and **5 HPC tests**. The CPU
driver itself is a self-check; known-color anchors provide independent expected
values. Those historical counts do not qualify the later compiled update on HPC.
A fresh December 2 Mac Release build passed all **14 CPU/MLX tests**, including
the four exhaustive RGB variants and the new stage diagnostic.

- `mlx_ops` saves an `mlx_compile` function for weighted channel products and
  reuses its trace for fixed input shapes. Products are materialized before two
  ordered additions and the uint8 cast. This prevents CUDA JIT multiply-add
  contraction from changing CPU byte boundaries: RGB `(1,233,245)` must give165,
  not164. The saved L40S binary used FFMA and a host float32 control reproduced
  the discrepancy. Both host and resident paths use the corrected pipeline;
  reset releases the function. L40S job55847746 validated this fix: all12 CPU,
  native CUDA and compiled-MLX tests passed, including all16,777,216 RGB colors.
  RGB bytes are selected before casting, so alpha is never converted to float.
  `grayscale_mlx_compiled` is retained as a compatibility target using the same
  implementation; it is no longer an independent optimization comparison.
  Fresh input/output work executes each call. A callback trace count is not a
  GPU dispatch count. Historical tables below precede this December 1 change.
  The updated implementation passed exhaustive Mac GPU correctness tests.
  December 2 job55833022 passed native CUDA but failed all6 compiled MLX tests;
  it is superseded by successful job55847746. Dispatch counts were not profiled.
  The new batch64 host timings were4.837ms CPU,3.506ms CUDA and19.851ms MLX;
  the remaining MLX host overhead is a performance limitation, not a passed
  optimization claim. Standalone CUDA Compute Sanitizer coverage remains outstanding.
- Metal saves its kernel, pixel-count array, and launch configuration for one
  width/height pair. New dimensions rebuild the cache; new images reuse setup,
  not previously computed grayscale pixels. The driver releases saved resources.
- The current Metal kernel uses ordinary `float` intermediates. Removing
  `volatile` preserved exact output for every RGB color on the tested toolchain,
  but demonstrated no speedup: historical medians were 0.201917 ms with it and
  0.203500 ms without it. Fused operations can round differently; recheck after
  compiler changes. `MLX_ENABLE_TF32` controls matrix operations, not FMA here.
- CUDA batching stacks images vertically and retains the original 32×32 block.
  The current kernel maps adjacent x threads to adjacent row-major pixels;
  historical tables below used the earlier row-strided x-lane mapping.
  Metal uses consecutive flattened pixels. Those historical results are not
  measurements of the updated CUDA mapping or compiled `mlx_ops` path.

## Reproduce throughput tests

Batch drivers physically repeat the image in contiguous RGBA storage and process
all images together. The final argument is `same` for timings or `varied` for
batch-indexing checks. Example individual runs:

```bash
./build/mlx/batch_cpu data/cinque_terre_small.jpg 64 host 10 30 same
MLX_ENABLE_TF32=0 ./build/mlx/batch_mlx_ops data/cinque_terre_small.jpg 64 host 10 30 same
MLX_ENABLE_TF32=0 ./build/mlx/batch_mlx_metal data/cinque_terre_small.jpg 64 resident 10 30 same
./build/cuda/batch_cuda data/cinque_terre_small.jpg 64 resident 10 30 same
```

Use the existing runners for complete sweeps:

```bash
python3 tests/run_batch_benchmarks.py --batches 1 4 16 64 256 \
  --rounds 3 --warmups 10 --repeats 30
# Inside an allocated HPC GPU job:
python3 tests/run_hpc_batch_benchmarks.py --build "$PWD/build/cuda" \
  --input "$PWD/data/cinque_terre_small.jpg" --output "$PWD/results/hpc-batch-new"
```

For single-image timings, executables accept `--benchmark image warmups repeats`.
`tests/run_mac_benchmarks.py --include-compiled --include-uncached-metal` also
compares compiled MLX and kernel caching. HPC submissions use the registered
[script catalog](../../.codex/hpc-script-catalog.md) and the HPC policy.

## Measured batch comparison — 2026-11-27

Input: **557×313**, `data/cinque_terre_small.jpg`, SHA-256
`ada3d70936e55050174f2159eb734fc9bfa523c19a2437e68d9e89787acce79d`.
Each cell pools **90 samples**: three process rounds, ten warm-ups and 30 measured
calls per round. Orders rotated; every warm-up and sample matched exactly.
Rates are batch size divided by pooled median batch latency.

| Machine | CPU/GPU and software |
| --- | --- |
| Mac | Mac15,6 M3 Pro, 11 CPU cores, 14 GPU cores, 18 GB; macOS 26.7.3; Clang 21.0.0, GFortran 16.2.0, OpenCV 4.14.0_12, MLX 0.32.4, mlx-c 0.8.0 |
| HPC `cn177` | Xeon Platinum 8562Y+, one CPU allocated, NVIDIA L40S (46,068 MiB, PCIe Gen4 ×16); Oracle Linux 8.10; GCC 14.3.0, CUDA toolkit 12.8.61, driver 595.112.07, OpenCV 4.10.0 |

Both CPU baselines use the original **single-thread** loop with Release `-O3`;
no `-march=native` or explicit AVX-512 optimization was added on HPC. Runtime
`OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` were 1; Mac `MLX_ENABLE_TF32=0`.
`nvidia-smi`'s CUDA 13.2 denotes driver capability, not the compiled toolkit.

**Host-to-host images/s:** populated host RGBA to completed host grayscale.
GPU allocations, input/output copies, submission, resource cleanup and final
synchronization are included. CPU uses preallocated host buffers.

| Batch | Mac CPU | Mac MLX ops | Mac Metal | HPC CPU | HPC CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 22,191 | 2,730 | 4,576 | 14,684 | 5,614 |
| 4 | 21,462 | 3,863 | 11,373 | 14,599 | 8,855 |
| 16 | 21,359 | 5,092 | 23,750 | 14,566 | 14,893 |
| 64 | 21,887 | 5,521 | 30,045 | 12,970 | 17,813 |
| 256 | 22,450 | 5,665 | 34,360 | 10,213 | 13,956 |

**GPU-resident images/s:** input uploaded once before warm-up. Each call creates
and evaluates fresh output work and synchronizes. Upload and validation readback
are excluded; host graph/submission and output replacement/allocation remain
included. CUDA uses `cudaFree`/`cudaMalloc`; MLX uses its own allocator. These are
host-wall-clock operation timings, **not GPU-event kernel-only timings**.

| Batch | Mac MLX ops | Mac Metal | HPC CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2,642 | 5,172 | 77,128 |
| 4 | 4,509 | 15,977 | 33,336 |
| 16 | 6,024 | 48,737 | 73,068 |
| 64 | 6,574 | 76,608 | 111,907 |
| 256 | 6,375 | 88,444 | 126,830 |

At batch 256, Metal beat its Mac CPU baseline **1.53×** host-to-host; CUDA beat
its HPC CPU baseline **1.37×**. The first tested host-to-host crossover was batch
16 on both machines; CUDA's margin there was about 2%. Host-to-host median batch
latencies at 256 were CPU/ops/Metal **11.4029/45.1861/7.4505 ms** on Mac and
CPU/CUDA **25.0655/18.3430 ms** on HPC. Resident Metal/CUDA were **2.8945/2.0184 ms**.

These compare implementations **and different machines**, not intrinsic framework
speed. Allocation strategies and kernel layouts differ. Validation is outside
all timers but affects cache state; image decoding, packing and warm-ups are
excluded. The Mac was interactive; clocks, thermals and host load were not
controlled. Resident CUDA throughput was non-monotonic (batch 4 below batch 1);
allocator/kernel costs were not profiled. Ordinary uncompiled MLX operations
remained slower. GPU-resident rates do not represent host-output throughput.

HPC run `rgb2gray-batch-20261127T211456Z` used build job **55786154** (8 CPUs,
8 GB, 10 minutes, `norm`) and dependent job **55786155** (one L40S, one CPU,
8 GB, 10 minutes, `gpu`). Both completed **0:0**, in **13/21 seconds**, with
**21.201/18.036 CPU seconds** and peak host RSS **1.74 GiB/321 MiB**. All 45
benchmark processes passed. The small build had limited parallel utilization.
The copied run-local OpenCV installation and source/executable hashes are saved.
The earlier Python 3.6 runner failure is retained separately; no numerical or
measurement settings changed in the approved retry.

Selected results and settings (local-only records) remain available locally.
Detailed evidence and archive instructions (local-only records) preserve all nine
records, raw samples, logs, source snapshots and earlier explanations
in the ignored local report folder.

## Problem Set 1 completion

The four requested implementations and their single-image correctness and
batched host-to-host/resident comparisons are complete. As a final consumer-level
check, all 16,777,216 RGB colors matched the CPU reference through **ordinary MLX,
compiled MLX, cached Metal, and uncached Metal**; all 13 local CTest cases passed.
The existing five HPC checks and 45 measured process runs also passed.

**No mlx-fortran defect was reproduced in these tested Problem Set 1 workflows.**
This is acceptance of the exercised public interfaces on the recorded toolchain,
not a claim that every framework function, input contract, or device is correct.
No further material gap was identified within this comparison's scope. Framework
internals were not changed. The final test log, tested source hashes and acceptance
record are included in the evidence archive and indexed in `.local-reports/comparisons/Problem Set 1 - RGB2Gray/results/summary.json`.

## Current framework API

The Metal consumer uses `mlx_custom_kernel` and `mlx_custom_kernel_spec`, as
exported by mlx-fortran `6a12aae`. Rebuild and install that framework before
configuring a fresh comparison build; the older `install_grayscale` binaries
used for historical results do not provide this API. Set `MLXF_PREFIX` to the
current installation and `MLXC_PREFIX` to the same dependency prefix used to
build it. Keep the framework and its mlx-c headers/library together.

MLX 0.32.5 and upstream mlx-c `3a68346` are the pair used for local API
validation. Historical timing tables above retain their original provenance.
Benchmark metadata now hashes the framework selected by the comparison's CMake
cache instead of assuming an installation directory.

On December 16, 2026, a fresh Apple M3 Pro Release build against framework
`6a12aae` with the test-harness fixes passed **14/14 CTests**, covering CPU,
`mlx_ops` and `mlx_metal`. Framework Debug and Release gates each passed
16/16 tests. Numerical tolerances are unchanged. This validates the current
API locally; the L40S results below validate the updated stack on NVIDIA.

## L40S validation — December 16, 2026

Jobs **56023654–56023657** completed with exit **0:0**. After the framework passed 16/16
CTests, this comparison passed **12/12 CTests** for CPU, CUDA and `mlx_ops`. Memcheck,
Racecheck and Synccheck reported zero errors; Memcheck found no leaks and Racecheck no
hazards or warnings. Sanitizer workloads were bounded. Metal remains validated
separately on the Mac.

The shared benchmark node was `cn175` (`fsitgl-hpc175p`), with one L40S, GCC/GFortran
15.2, CUDA 13.0.88, driver 595.112.13 and OpenCV 5.1. Dependencies were MLX 0.32.5,
mlx-c `3a68346`, and mlx-fortran `6a12aae` plus the tested runtime-version exception and
NFS test-fixture fixes. Numerical thresholds are unchanged. Median batch latencies below
are **milliseconds**; each cell pools 90 samples (three rounds, 10 warmups and 30
measured calls per round). Host and resident retain the scopes defined above; clocks and
host load were uncontrolled. Earlier tables retain their historical source/software
identities.

| Batch | CPU host | CUDA host | MLX ops host | CUDA resident | MLX ops resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.070 | 0.173 | 4.701 | 0.008 | 1.028 |
| 4 | 0.278 | 0.427 | 14.024 | 0.105 | 1.063 |
| 16 | 1.105 | 1.018 | 5.848 | 0.160 | 1.362 |
| 64 | 4.981 | 3.689 | 19.553 | 0.347 | 3.059 |
| 256 | 25.469 | 18.024 | 76.520 | 1.261 | 9.451 |

RGB2Gray MLX host latency is nonmonotonic: batch 4 took 14.024 ms, versus 5.848 ms at
batch 16. The December 1 run already showed the same pattern (13.496 versus 5.694 ms).
This is a persistent performance anomaly, not a newly introduced correctness failure;
this run did not profile its cause.
