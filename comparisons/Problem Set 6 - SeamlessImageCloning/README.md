# Problem Set 6 - Seamless Image Cloning

This is the active Poisson-blending comparison. Given an RGBA source and an
equally sized destination, it blends the source's nonwhite region into the
destination using the homework's fixed **800 Jacobi iterations**.

## Layout and algorithm

| Directory | Responsibility |
| --- | --- |
| `cpu/` | Teacher's serial reference with portability and boundary-safety fixes |
| `cuda/` | Batched mask/gradient preparation, Jacobi updates and output kernels |
| `mlx_ops/` | Compiled Jacobi update using the public mlx-fortran array API |
| `mlx_metal/` | Custom Metal Jacobi update loaded through mlx-fortran |
| `common/` | Shared driver, OpenCV 5 image I/O, validation and MLX lifecycle/preparation |
| `tests/` | Rotated host/resident benchmark runner |
| `data/` | Original source, destination and gold image fixtures |

A source pixel belongs to the mask when any RGB channel differs from 255.
Strict interior pixels have four in-bounds masked neighbors. Image-edge pixels
are boundary conditions and remain equal to the destination. Source alpha does
not affect the mask; destination alpha is preserved everywhere.

Each iteration updates an interior pixel using its four previous interior
neighbors, destination values at boundary neighbors, and the source's discrete
Laplacian. Results are clipped to [0,255]. Guesses start from the source; RGB
results are truncated to bytes after the final iteration. Noninterior pixels
are copied unchanged from the destination.

CUDA uses a two-dimensional launch: chunks along `grid.x`, independent frames
along `grid.y`. It allocates temporary buffers once per lifecycle, precomputes
mask/gradient/boundary terms for each solve and enqueues 800 Jacobi updates
without intermediate CPU readbacks. The supplied synchronous host-pointer
`your_blend` entry point is retained as a wrapper around the same implementation.

Both MLX variants share mask/gradient preparation, output conversion, lifecycle
and the 800-iteration loop. Only the update implementation differs: compiled
array operations versus a Metal kernel. All three GPU paths batch frames
independently. MLX evaluates each iteration to keep lazy graph depth bounded;
this is not a fused 800-iteration solver and may incur substantial dispatch cost.

## Build and run on macOS

From this folder:

```bash
MLXF_PREFIX="/absolute/path/to/current/mlx-fortran-install"
MLXC_PREFIX="/absolute/path/to/matching/mlx-c-prefix"
cmake -S . -B build/mac -DCMAKE_BUILD_TYPE=Release \
  -DCLONE_BUILD_MLX=ON -DCLONE_MLX_BACKENDS='mlx_ops;mlx_metal' \
  -Dmlxf_DIR="$MLXF_PREFIX/lib/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)"
cmake --build build/mac --parallel 4
ctest --test-dir build/mac --output-on-failure
```

CPU is always built. For CPU-only configuration, omit the MLX options.
OpenCV **5.1 or newer within major version 5**, a C++17 compiler and CMake 3.25+
are required; MLX consumers also require the installed mlx-fortran framework
and a compatible Fortran compiler.

To render the supplied image explicitly:

```bash
./build/mac/clone_mlx_metal --image data/source.png data/destination.png \
  build/mac/blended.png data/blended.gold
```

Each image CTest writes an output file, reloads it to verify rendering, and
compares it with the supplied gold image. Missing images, unequal dimensions
and input exceeding 4,000,000 pixels are rejected.

## CUDA / NVIDIA configuration

Inside a suitable NVIDIA build environment, use:

```bash
cmake -S . -B build/hpc -DCMAKE_BUILD_TYPE=Release \
  -DCLONE_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCLONE_BUILD_MLX=ON -DCLONE_MLX_BACKENDS=mlx_ops \
  -Dmlxf_DIR="$MLXF_PREFIX/lib64/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" -DCMAKE_PREFIX_PATH="$OPENCV_PREFIX"
cmake --build build/hpc --parallel "$SLURM_CPUS_PER_TASK"
ctest --test-dir build/hpc --output-on-failure
```

Set the prefix variables to the existing verified installations. CUDA requires
an NVIDIA GPU/toolkit; custom Metal cannot run there. This setup does not submit
an HPC job or claim CUDA validation from a Mac build.

## Validation and timing protocol

`--test` covers independently calculated constant and clipping anchors, empty
and single-pixel masks, masks with holes, masks touching image edges, dimensions
1x1/2x7/7x2/3x3/17x19/33x9, partial thread blocks, five distinct frames in a
batch, repeated solves, alpha preservation and live-handle cleanup.

Floating-point operation grouping can change a truncated RGB result by one
level. GPU comparisons allow **at most 1 per channel at strict interior pixels**;
all other RGB pixels and every alpha byte must match exactly. The independent
anchors require exact known results. Gold-image comparisons allow 1 RGB level.
This threshold does not measure Poisson residual or prove convergence: all
implementations intentionally use the fixed homework iteration count.

```bash
python3 tests/run_benchmarks.py --platform mac --build build/mac
# On an allocated NVIDIA GPU:
python3 tests/run_benchmarks.py --platform hpc --include-mlx --build build/hpc
```

The default benchmark uses deterministic 65x49 synthetic images, batches
1/4/16, three rounds with rotated backend/scope order, three warmups and ten
measured repetitions. Every sample is validated; input generation, CPU expected
results and validation are excluded from timing. Dimensions and repetition
counts can be selected using `--width`, `--height`, `--batches`, `--rounds`,
`--warmups` and `--repeats`. The native driver ends its benchmark arguments with
an explicit iteration count, which must be 800:

```bash
./build/mac/clone_cpu --benchmark 65 49 1 host 3 10 800
```

- **Host:** upload/setup, mask/gradient preparation, solve, completion, output
  readback and cleanup. CPU timing includes its full reference calculation.
- **Resident:** uploaded source/destination and CUDA allocations are retained;
  each sample starts a fresh solve, including mask/gradient preparation and all
  800 updates. MLX intermediate/output arrays are recreated. Input upload,
  readback and final cleanup are excluded.

The CPU is serial and visits a precomputed interior list; GPU updates dispatch
over the full frame. Sparse masks can therefore favor the CPU. CUDA, MLX ops
and Metal also use different execution schedules.
GPU clocks and host load are uncontrolled. Small synthetic timings need not
predict performance on the larger fixture or a different mask distribution.

## Validation status

On December 14, 2026, the Apple M3 Pro build using MLX 0.32.5, mlx-c 0.8.0,
OpenCV 5.1.0, AppleClang 21 and GNU Fortran 16.2 passed **6/6 CTests** for CPU,
MLX ops and Metal. A separate CPU AddressSanitizer/UndefinedBehaviorSanitizer
build passed **2/2 tests**, including the supplied image and rendered output.

The full default Mac sweep completed **45 validated processes** with **30 measured
samples per cell**. Median milliseconds for the 65x49 synthetic workload:

| Batch | CPU host | MLX ops host | Metal host | MLX ops resident | Metal resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.742 | 144.150 | 102.772 | 143.083 | 101.642 |
| 4 | 37.616 | 151.843 | 105.863 | 149.530 | 102.901 |
| 16 | 149.505 | 187.122 | 121.290 | 179.617 | 117.989 |

These are fixed-800-iteration measurements, not converged-solver comparisons.
NVIDIA compilation, L40S correctness, bounded CUDA Compute Sanitizer checks and
benchmarks subsequently passed on December 16, 2026; results are recorded below.

Local records: `mac-validation-20261214/` holds CTest and CPU sanitizer logs;
`mac-batch-20261214T194742Z/` holds timing samples and artifact identities under
the local-only results directory described below.

## Migration and reference repairs

The original descriptive folder was archived and SHA-256 verified before being
moved. Its legacy driver, Visual Studio project and generated outputs are kept
locally rather than added to the active comparison. The original source and
fixture history remain available through Git.

The teacher reference retains its calculation and 800-iteration count. Changes
remove an unused empty-list read, zero-initialize image-edge classification
flags, make tiny-image loop bounds safe, remove the unnecessary Thrust include
and make the public header self-contained.

The old CUDA implementation had grid/block arguments reversed in Jacobi and
recombination launches, unchecked synchronization/stream operations, and fragile
bounding-box/edge behavior. The active implementation keeps the Jacobi algorithm
and original public entry point while replacing that launch/temporary-buffer
plumbing with a single batched component. It is a new CUDA implementation that
passed NVIDIA validation on December 16, 2026; performance of the archived
version is not claimed.

Detailed evidence and the verified original archive are local-only under
`.local-reports/comparisons/Problem Set 6 - SeamlessImageCloning/results/`.
Builds, rendered outputs, logs and profiling reports are excluded from commits.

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
`6a12aae` with the test-harness fixes passed **6/6 CTests**, covering CPU,
`mlx_ops` and `mlx_metal`. Framework Debug and Release gates each passed
16/16 tests. Numerical tolerances are unchanged. This validates the current
API locally; the L40S results below validate the updated stack on NVIDIA.

## L40S validation — December 16, 2026

Jobs **56023654–56023657** completed with exit **0:0**. After the framework passed 16/16
CTests, this comparison passed **6/6 CTests** for CPU, CUDA and `mlx_ops`. Memcheck,
Racecheck and Synccheck reported zero errors; Memcheck found no leaks and Racecheck no
hazards or warnings. Sanitizer workloads were bounded to a 5x5, two-frame, 800-iteration
solve. Metal remains validated separately on the Mac.

The shared benchmark node was `cn175` (`fsitgl-hpc175p`), with one L40S, GCC/GFortran
15.2, CUDA 13.0.88, driver 595.112.13 and OpenCV 5.1. Dependencies were MLX 0.32.5,
mlx-c `3a68346`, and mlx-fortran `6a12aae` plus the tested runtime-version exception and
NFS test-fixture fixes. Numerical thresholds are unchanged. Median batch latencies below
are **milliseconds**; each cell pools 30 samples (three rounds, three warmups and 10
measured calls per round). Host and resident retain the scopes defined above; clocks and
host load were uncontrolled. Earlier tables retain their historical source/software
identities.

| Batch | CPU host | CUDA host | MLX ops host | CUDA resident | MLX ops resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.148 | 1.782 | 131.624 | 1.658 | 134.967 |
| 4 | 52.439 | 1.857 | 140.600 | 1.714 | 134.450 |
| 16 | 209.817 | 2.390 | 149.997 | 2.083 | 153.232 |

This is the first NVIDIA validation of this implementation. At batch 1, MLX host took
131.624 ms versus CPU 13.148 ms and CUDA 1.782 ms. At batch 16 MLX host beat the serial
CPU but remained much slower than CUDA. MLX evaluates each of the 800 iterations
separately; dispatch/evaluation overhead is a candidate, not a measured attribution.
Resident can be slightly slower than host in these separate samples (153.232 versus
149.997 ms at batch 16); the scopes are not paired subtractions and round variability
overlaps.
