# Problem Set 2 - Blur

Detailed reports, logs and evidence are local-only under
`.local-reports/comparisons/Problem Set 2 - Blur/results/` (from the repository root).
This README retains the shareable summary; local reports are not needed to build
or run the correctness tests.

Consumer-level testing of mlx-fortran using the existing Udacity blur exercise.
This is the **only active descriptive Blur folder**. The CPU implementation,
CUDA kernels and fixtures were moved from `Problem Sets/Problem Set 2 - Blur`;
the old folder was removed after checksum comparison and archival. The numbered
`Problem Sets/Problem Set 2` variant is unchanged. Problem 1's portable RGBA/CUDA
helpers remain shared by reference.

```text
common/       Shared image, correctness, batch and timing driver; original filter arithmetic
cpu/          Original CPU reference implementation
cuda/         Runs the original separation/shared-memory blur/recombination kernels
mlx_ops/      Compiled mlx-fortran edge padding, slicing and array arithmetic
mlx_metal/    Public mlx-fortran custom-kernel adapter and Metal source
data/         Original JPEG/gold fixtures, moved byte-for-byte
tests/        One benchmark runner for Mac and HPC
results/      Summaries and compact evidence; extracted runs ignored by Git
CMakeLists.txt
```

As of December 1, `mlx_ops` uses `mlx_compile` for its array graph. RGB is sliced
before conversion to float32, omitting alpha. A prepared image/filter configuration
reuses the compiled function across resident steps; `blur_end` releases it. A new
begin invalidates the function. As of December 3, weights are runtime MLX array
inputs, rather than captured float literals. This prevents generation of a new
CUDA JIT kernel for each distinct filter coefficient. In job55833022, the full
MLX test hit120seconds while new coefficient-specialized kernels kept appearing;
image and stage checks passed. The cached sources include tiny31x31 Gaussian
coefficients, identifying the expensive large-filter path. The revised code
retains exact arithmetic order and the120second test limit. Set
`BLUR_TEST_PROGRESS=1` for per-case progress and elapsed seconds.
Host/stage timings include graph compilation and cleanup on every conversion;
resident timings amortize them. Historical measurements below used uncompiled
operations. The update passed exact Mac GPU tests; NVIDIA correctness, dispatch
counts and performance still require validation.

## OpenCV 5 migration

Current builds require OpenCV 5 and C++17 (including CUDA host compilation).
On macOS use `brew install opencv` and
`-DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"`. Reconfigure existing
build directories with that path; old CMake caches may still select OpenCV 4.
Algorithms and CPU arithmetic are unchanged. Earlier benchmark tables and frozen
HPC jobs retain their recorded OpenCV 4 dependency; they do not qualify OpenCV 5
on NVIDIA. Fresh OpenCV 5 HPC validation remains required.

Local OpenCV 5.1.0 validation passed **7/7 tests** on CPU and Apple GPU
backends. Decoded fixture pixels and CPU/MLX/Metal output pixels matched the
OpenCV 4 baseline exactly. Fresh builds are in `build/opencv5`; the usual local
build directories were also reconfigured to OpenCV 5.

## Build and run

Use the same OpenCV and mlx-fortran installation as Problem 1. From this directory:

```bash
MLXF_PREFIX="/absolute/path/to/current/mlx-fortran-install"
MLXC_PREFIX="/absolute/path/to/matching/mlx-c-prefix"
cmake -S . -B build/mlx -DCMAKE_BUILD_TYPE=Release -DBLUR_BUILD_MLX=ON \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
  -Dmlxf_DIR="$MLXF_PREFIX/lib/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"
cmake --build build/mlx --parallel 4
ctest --test-dir build/mlx --output-on-failure
INPUT="data/cinque_terre_small.jpg"
MLX_ENABLE_TF32=0 ./build/mlx/blur_mlx_ops --image "$INPUT" ops.png
MLX_ENABLE_TF32=0 ./build/mlx/blur_mlx_metal --image "$INPUT" metal.png
```

CPU-only: omit `-DBLUR_BUILD_MLX=ON` and Fortran options. CUDA on an NVIDIA node:

```bash
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DBLUR_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --parallel 8
ctest --test-dir build/cuda --output-on-failure
./build/cuda/blur_cuda --image "$INPUT" cuda.png
```

Architecture 89 targets L40S. The old Makefile/CMake/Visual Studio projects and
legacy image driver are archived, not maintained as another live build. The CUDA
adapter supplies the missing `cleanup()` forward declaration before including
`cuda/student_func.cu`; its kernel bytes remain identical to the original.
No mlx-fortran source is modified.
Metal source paths are set by CMake; reconfigure if the checkout moves.

## Numerical contract and consumer checks

### MLX operations stage diagnostics

From this comparison directory, use:

```bash
MLX_ENABLE_TF32=0 ./build/mlx/blur_mlx_ops --benchmark data/cinque_terre_small.jpg 16 stages 3 10 9
```

The optional `stages` scope measures four synchronized host wall-clock phases of
a fresh conversion: `input_prepare` (GPU selection, input creation/copy/evaluation
and filter preparation), `compute` (graph construction, blur, dtype conversion
and evaluation), `readback` (byte reinterpretation and host output copy), and
`cleanup` (release input/output/filter state and wait). MLX allocator caches may
remain after handles are released. Image loading, batch/filter generation, CPU
reference construction, exact validation and handle checks are outside timing.

`BLUR_JSON` adds raw `stage_samples_ms` and `stage_median_ms` for the complete
batch. Its `samples_ms` are the sums of each iteration's four stages; individual
stage medians need not sum to the median total. Every warm-up and sample checks
exact output and handle release. `mlx_ops_stages_correctness` is a CTest smoke
check. CPU/CUDA/Metal reject the diagnostic scope.

Add `--profile-stages` to `tests/run_benchmarks.py` to save diagnostic cells alongside
existing baselines (`--include-mlx` is also required on HPC). The runner checks raw
stage counts/sums/medians and pools the stage data across rounds. Historical run
snapshots are unchanged. This does not submit a job.

Extra synchronization changes scheduling versus ordinary host scope. Treat the
breakdown as a diagnostic, not a replacement end-to-end benchmark or isolated
transfer/kernel timing. The original host/resident paths remain available.

The original default is a normalized **9×9 Gaussian**, sigma **2**, using its
original float32 filter-generation routine. Correlation visits filter rows then
columns, clamps each neighbor to its own image boundary, truncates each RGB sum
to uint8, ignores input alpha and sets output alpha to 255. C++ uses
`-ffp-contract=off`; CUDA uses `--fmad=false`. Metal uses volatile product and
accumulator intermediates to retain the reference's rounding order. No comparison
tolerance is added. Filters are generated per host; cross-host coefficient bits
and decoded JPEG buffers are not assumed identical.

`--test` runs an independently calculated directional-filter anchor, asymmetric
3×3 weights to expose axis/filter reversal, filter widths 1/3/9/31, and shapes
1×1, 1×17, 17×1, 3×5, 5×3, 31×33 and 33×65 (including a return to an earlier
shape). Batches 1 and 3 include adjacent black/white images to detect cross-frame
blur. It checks alpha and unsigned values, three resident executions per case,
new inputs, release/reinitialization, and return of tracked MLX handles to baseline.
The supplied image is a separate CTest case. Current Mac CPU/compiled-ops/Metal
checks pass 7/7. They also reject invalid filter widths and extreme MLX shapes
before allocation; the CPU oracle arithmetic is unchanged. Earlier L40S job
55814980 passed CPU/CUDA/uncompiled-ops checks with CUDA13.0. Job55833022 also
passed current CPU/CUDA checks, but compiled-ops full correctness timed out;
its image and stage checks passed. Repeat job55847746 passed all7 tests after
the December3 weight-input fix; full MLX correctness completed in35.33seconds
under the unchanged120second limit. CPU/CUDA/MLX host/resident/stage smoke checks
also passed. CUDA Compute Sanitizer coverage remains outstanding. Finite application
cases are not a general framework correctness guarantee.

MLX operations represent `[channel,x,y,image]`, pad only x/y with `mode='edge'`,
and accumulate ordered sliced neighborhoods. This tests public rank-4 reshape,
padding, slice, broadcast arithmetic, concatenate, dtype conversion and transfer.
Metal receives image dimensions and filter weights through the public custom
kernel interface and guards partial threadgroups. Batch images stay independent.
There is no framework-internal test code and no confirmed mlx-fortran defect so far.

## Repeated batch throughput

```bash
python3 tests/run_benchmarks.py --platform mac --build build/mlx
# Inside a GPU allocation on HPC:
python3 tests/run_benchmarks.py --platform hpc --build build/cuda \
  --output "$PWD/results/hpc-batch-new"
```

Both use batches **1/4/16**, three rotated process rounds, **3 warm-ups and
10 measured calls** per process: 30 samples per cell. The shorter sweep bounds
81-tap RGB convolution cost. Every warm-up/sample is checked exactly outside
timing. JPEG decoding, batch packing, reference generation and validation are
excluded; rates derive from pooled median batch latency.

- **Host-to-host:** populated host RGBA/filter to completed host output; setup,
  allocations, transfers, fresh work, cleanup and synchronization included.
- **Resident:** image and filter prepared once before warm-up; output replacement,
  graph/kernel submission and synchronization timed. Readback/validation excluded.
  CUDA retains channel temporaries; MLX manages its own intermediates. Ops keeps
  coefficients as Fortran values embedded in each graph; Metal/CUDA upload arrays.
  These are host-wall-clock operation timings, not GPU-event kernel timings.
- CPU is the original serial reference, including its six temporary channel
  allocations per image. CUDA runs the original five-kernel pipeline separately
  for each frame; MLX handles a tensor batch. Different native allocators and
  layouts remain part of this implementation comparison. No pinned memory,
  separable-filter replacement, compiled MLX transform or kernel retuning is used.

The Mac was interactive; clocks/thermals and host load were not controlled.
Resident rates can be lower than host rates in separate noisy processes. A zero
tracked-handle delta does not prove absence of native runtime memory growth.
Current machine/settings and rates are recorded in results (local-only records).

## Historical HPC execution (November 27)

The archived November 27 campaign used the configuration below. Current CUDA
build and benchmark commands are given above; run them inside a GPU allocation.
An isolated `blur-<UTC timestamp>` run under the resolved user scratch directory
contains a pinned source snapshot, separate file modes, dirty-tree provenance,
run-local OpenCV copy, full build, logs and measurements. No shared SIMPLE mirror,
previous runs or external inputs are modified. The OpenCV 4.10.0 installation
is reused from `rgb2gray-20261127T171357Z`, copied and hashed inside the new run.

Modules: GCC 14.3.0, CUDA 12.8 and CMake 3.31.0. Build allocation: `norm`, 8 CPUs,
8 GB, 10 minutes (small project using prebuilt OpenCV). GPU allocation: `gpu`,
one L40S, one CPU, 8 GB, 10 minutes. One host CPU matches the original serial
reference and submission thread. GPU job depends on build success; tests gate
benchmarks. No automatic retries or cleanup; check accounting and exit markers,
not queue disappearance. The scientific SIMPLE build recipe is not applicable
here; isolated coursework handling follows the existing Problem 1 catalog.

## Verified consolidation (November 27)

Comparison was performed **before removing the old folder**:

| Component | Comparison |
| --- | --- |
| CPU | Original arithmetic unchanged; only the portable-header guard differs from Git baseline. The complete implementation now lives in `cpu/reference_calc.cpp`. |
| CUDA | `cuda/student_func.cu` is byte-identical to the original. Only its adapter include path changed during consolidation. |
| Filter | Gaussian construction matches the original `HW2.cpp` arithmetic and loop order. |
| Fixtures | Both JPEGs and `cinque_terre.gold` moved with identical SHA-256 values. |
| Tests | The shared consumer driver is byte-identical before/after consolidation. All six Mac tests passed; fresh CPU-only configure/build and both tests passed with the old folder absent. |

The old image test harness was **adapted, not moved verbatim**: it uses the same
JPEG decoding, RGBA conversion, Gaussian filter and CPU oracle. Default exact
RGB image comparison is now exact in-memory **RGBA** comparison, including alpha,
plus the additional consumer cases above. The original driver/build files remain
recoverable in the migration audit archive. There is no second live implementation.

The November 27 HPC run predates the filesystem consolidation. Its CUDA source
and numerical test driver matched the moved versions at consolidation. Later
CUDA checks and validation fixes are described above. Old source paths in
historical records refer to that frozen snapshot, not a current build dependency.
See the comparison report indexed in
`.local-reports/comparisons/Problem Set 2 - Blur/results/summary.json` for hashes, changes and the test mapping.

## Mac/HPC measurements — 2026-11-27

Mac: M3 Pro (Mac15,6), 11 CPU cores, 14 GPU cores, 18 GB, macOS 26.7.3;
Clang 21.0.0, GFortran 16.2.0, OpenCV 4.14.0_12, MLX 0.32.4, mlx-c 0.8.0.
HPC: `cn180`, Xeon Platinum 8562Y+ (one allocated CPU), NVIDIA L40S;
Oracle Linux 8.10, GCC 14.3.0, CUDA toolkit 12.8.61, driver 595.112.07,
OpenCV 4.10.0. Each rate uses the protocol above and 30 samples per cell.

### Host-to-host images/s

| Batch | Mac CPU | Mac MLX ops | Mac Metal | HPC CPU | HPC CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 43.5 | 199.9 | 991.7 | 29.9 | 2,252.6 |
| 4 | 45.3 | 135.2 | 1,506.5 | 29.8 | 3,107.1 |
| 16 | 45.6 | 125.4 | 1,822.7 | 29.8 | 4,045.2 |

### GPU-resident images/s

| Batch | Mac MLX ops | Mac Metal | HPC CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 207.0 | 973.9 | 20,348.8 |
| 4 | 126.2 | 1,630.9 | 12,383.9 |
| 16 | 124.5 | 1,846.6 | 16,575.3 |

At batch 16, host-to-host median batch latency was **351.0014 ms CPU**,
**127.5556 ms MLX ops**, and **8.7784 ms Metal** on Mac; **536.4787 ms CPU**
and **3.9553 ms CUDA** on HPC. This is about **2.75×/40.0×** the serial Mac CPU
throughput for ops/Metal, and **135.6×** the serial HPC CPU throughput for CUDA.
CUDA resident latency was **0.9653 ms/batch**. These compare current implementations
on different machines, not intrinsic framework speed. CPU retains the original
allocations and scalar convolution; native GPU allocation strategies differ.
All 45 Mac and 27 HPC benchmark processes matched their host reference exactly.

## Completed HPC run

Run root: `/scratch/cluster_scratch/hossainm7/blur-20261127T215021Z`.
Build **55786369** completed **0:0** in **12 seconds** (11.682 CPU seconds,
8 CPUs allocated, peak RSS 680,788 KiB); the small build had limited parallel
utilization. GPU job **55786370** completed **0:0** in **44 seconds** on `cn180`
(40.591 CPU seconds, one CPU, peak host RSS 106,508 KiB). All four CPU/CUDA
CTest cases passed before all 27 benchmark processes. The earlier pending state
is retained in the evidence; no retry was needed.

Selected results and migration comparison (local-only records) and the
evidence guide (local-only records) retain hashes, source snapshots, raw samples,
validation and build logs. No mlx-fortran defect was reproduced in these tested
consumer workflows. These archived measurements precede the later compiled-ops
and validation changes described above.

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
`6a12aae` with the test-harness fixes passed **7/7 CTests**, covering CPU,
`mlx_ops` and `mlx_metal`. Framework Debug and Release gates each passed
16/16 tests. Numerical tolerances are unchanged. This validates the current
API locally; the L40S results below validate the updated stack on NVIDIA.

## L40S validation — December 16, 2026

Jobs **56023654–56023657** completed with exit **0:0**. After the framework passed 16/16
CTests, this comparison passed **7/7 CTests** for CPU, CUDA and `mlx_ops`. Memcheck,
Racecheck and Synccheck reported zero errors; Memcheck found no leaks and Racecheck no
hazards or warnings. Sanitizer workloads were bounded. Metal remains validated
separately on the Mac.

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
| 1 | 33.353 | 0.411 | 3.707 | 0.047 | 1.043 |
| 4 | 133.385 | 1.213 | 4.992 | 0.308 | 1.925 |
| 16 | 534.158 | 3.743 | 11.290 | 0.936 | 6.071 |

Against the December 1 snapshot, batch-16 MLX host latency fell from 19.308 to 11.290 ms
and resident latency from 15.473 to 6.071 ms. That snapshot predates later
implementation changes; these cross-run gains do not isolate a framework-version effect.
