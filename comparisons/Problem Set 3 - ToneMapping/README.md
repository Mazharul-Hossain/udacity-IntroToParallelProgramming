# Problem Set 3 - ToneMapping

Detailed reports, logs and evidence are local-only under
`.local-reports/comparisons/Problem Set 3 - ToneMapping/results/` (from the repository root).
This README retains the shareable summary; local reports are not needed to build
or run the correctness tests.

One active comparison for the Udacity HDR assignment: CPU, native CUDA,
mlx-fortran array operations, and Fortran-driven Metal. The teacher CPU reference
is reused in `cpu/` with a zero-range binning fix; the student CUDA implementation is reused in
`cuda/` with the focused corrections listed below. The old descriptive folder is
removed. The numbered Problem Set 3 variant is untouched. No framework source is
modified.

```text
common/       Shared HDR preprocessing/rendering, test/image/batch driver, MLX adapter
cpu/          Teacher reference with constant-input binning fixed
cuda/         Batched reduction/histogram/scan kernels and reusable host adapter
mlx_ops/      Public MLX reductions, scatter-add histogram, exclusive cumsum
mlx_metal/    Public Metal kernel interface: partial/final reduction, histogram, scan
data/         Original EXR/JPEG/PNG/gold fixtures
tests/        Same bounded benchmark protocol used by the previous comparisons
```

## OpenCV 5 migration

Current builds require OpenCV 5 and C++17 (including CUDA host compilation).
On macOS use `brew install opencv` and
`-DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"`. Reconfigure existing
build directories with that path; old CMake caches may still select OpenCV 4.
Algorithms and CPU arithmetic are unchanged. Earlier benchmark tables and frozen
HPC jobs retain their recorded OpenCV 4 dependency; they do not qualify OpenCV 5
on NVIDIA. Fresh OpenCV 5 HPC validation remains required.

Local OpenCV 5.1.0 validation passed **6/6 tests** on CPU and Apple GPU
backends. Decoded fixture pixels and CPU/MLX/Metal output pixels matched the
OpenCV 4 baseline exactly. Fresh builds are in `build/opencv5`; the usual local
build directories were also reconfigured to OpenCV 5.

## Build and use

From this directory, using the existing Mac dependencies and installed
mlx-fortran consumer package:

```bash
MLXF_PREFIX="/absolute/path/to/current/mlx-fortran-install"
MLXC_PREFIX="/absolute/path/to/matching/mlx-c-prefix"
cmake -S . -B build/mac -DCMAKE_BUILD_TYPE=Release -DTONE_BUILD_MLX=ON \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
  -Dmlxf_DIR="$MLXF_PREFIX/lib/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"
cmake --build build/mac --parallel 4
ctest --test-dir build/mac --output-on-failure
OPENCV_IO_ENABLE_OPENEXR=1 MLX_ENABLE_TF32=0 ./build/mac/tone_mlx_ops \
  --image data/memorial.exr ops.png
OPENCV_IO_ENABLE_OPENEXR=1 MLX_ENABLE_TF32=0 ./build/mac/tone_mlx_metal \
  --image data/memorial.exr metal.png
```

CPU-only: omit MLX/Fortran options. CUDA requires an allocated NVIDIA GPU and
its toolkit; configure with `-DTONE_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`
for L40S. `-DTONE_MLX_BACKENDS=mlx_ops` selects only array operations for MLX's
CUDA backend. Native CUDA and MLX-on-NVIDIA are separately identified consumers.
The installed Mac library exposes `mlx_metal_kernel`; the newer framework-tree
`mlx_custom_kernel` spelling is not in that installed module. Tests identify the
actual installed library/module hashes rather than claiming coverage of the
owner's unrelated dirty framework worktree. Shader paths are configured by
CMake; reconfigure if the checkout moves.

## Reuse and numerical contract

The assignment's computational task is **per-image log-luminance min/max,
histogram and exclusive CDF**. Exact full CDF and min/max comparisons replace
reliance only on a saved output PNG. Shared CPU image code preserves the original
xyY constants, `log10f(0.0001f+Y)` and CDF normalization. Rendering now divides
before multiplying when selecting a bin, matching the histogram at float32 boundaries.
Image preprocessing/rendering are outside the timed core. Their division-by-zero
cases are explicitly guarded for black/flat images. OpenCV 4's current enum
replaces the original removed `CV_LOAD_IMAGE_ANYDEPTH` spelling.

For finite values and positive finite range, use the teacher's float32
`min(bins-1, uint((value-min)/range*bins))`, with divide **before** multiply.
CDF is exclusive, starts at zero, and uses exact uint32 counts. Each image in a
batch has independent extrema/histogram/CDF. Supported limits: 1..1024 bins,
1..1024 images and at most 32M samples total. Empty and nonfinite input/ranges
are outside the supported image workload. Constant images are defined as all
samples in bin zero. The CPU reference handles this directly, avoiding the
original undefined zero-range conversion; the wrapper always calls that same
reference. Constant images are also accepted for timing. The timed CPU baseline
calls only the reference function; finite/range validation stays outside every timer.

Focused changes to the original student CUDA source:

- Match the CPU's divide-then-multiply order. A recorded float32 example gives
  CPU bin 15 versus original CUDA bin 14; the consumer suite includes it.
- Define zero-range binning and clamp endpoint bins.
- Free the final reduction allocation before returning its host value.
- Use integer ceiling division and check scan launch/completion.

The histogram now accumulates in a per-block shared-memory histogram, then
merges each occupied bin into the global histogram with one atomic addition per
block. All threads participate in initialization/counting barriers, including
inactive tail threads. The launch reserves `numBins * sizeof(unsigned int)`
shared bytes (at most 4 KiB). Launch/API errors are checked at each stage;
`tone_sync` and synchronous readback report execution errors. These later changes
were validated in L40S job55848877 and are not included in the older historical
timings or the first frozen HPC run.

CUDA now processes batches in a two-dimensional grid: x selects a contiguous
pixel chunk and y selects the image. Min/max are reduced together as float2
pairs, with further reduction levels covering every image in the same launch.
The final GPU extrema feed the batched histogram directly; a separate scan
block computes each image's exclusive CDF. The tree reduction, Hillis-Steele
scan, 1,024-thread reduction/histogram blocks and divide-before-multiply
binning are retained.

`tone_begin` allocates input, CDF and reusable workspace once per prepared batch.
`tone_step` performs no allocation, per-image host loop, host readback or device
synchronization; same-stream ordering connects all stages. `tone_read` downloads
the batch's CDFs and extrema, and `tone_end` releases all buffers. The original
`your_histogram_and_prefixsum` signature is preserved as a batch-one wrapper
around this same pipeline. L40S job55848877 passed all7 CPU/CUDA/MLX tests,
CUDA memcheck/leak checks on both entry paths and synccheck (zero errors/leaks).
All45 benchmark processes passed exact output checks. The older historical
CUDA measurements use the earlier per-image loop.

C++ uses `-ffp-contract=off`, CUDA `--fmad=false`; no output
tolerance is relaxed. The original CUDA bytes, exact patch, CPU hash and obsolete
image driver are retained as evidence. No legacy CUDA defect is attributed to
mlx-fortran.

MLX operations exercise public reductions, leading-dimension broadcasting,
1-based scatter-add indices with repeated-bin accumulation, uint32 counts and
`mlx_cumsum(inclusive=.false.)`. Metal uses staged reductions, a per-threadgroup
shared atomic histogram, and a barrier-synchronized exclusive scan. Each
256-thread histogram group processes up to 1,024 samples of a single image,
then merges each occupied bin once into the initialized global histogram.
The local histogram uses 4 KiB of threadgroup memory. Partial chunks still
participate in both barriers; batches never share a local histogram. This
optimization postdates the historical timings and frozen HPC snapshot.
Setup is reused
within a prepared resident session; output graphs are fresh every call.

## Consumer tests and throughput

`--test` first checks the CPU reference directly against six hand-calculated
histogram/CDF/extrema cases: a singleton, constant values, one bin, negative
values at exact bin edges, unsorted repeats and empty middle bins. Expected
answers are literal constants, not computed by the reference. Histogram counts
are recovered from CDF differences (the last bin uses the input sample count).

It also includes a hand-calculated CDF, the binning-order regression, constant
and negative inputs, bins 1/2/3/31/256/1024, singleton/non-square/tail dimensions,
1,023/1,024/1,025 samples, a 1,048,577-sample recursive-reduction tail, values on
both sides of bin edges, distinct batches, three executions per input and tracked
handle cleanup. A three-image 1,048,577-sample-per-image case also exercises
recursive batched reduction strides and distinct extrema. CUDA builds add a
`cuda_legacy_entrypoint` test with hand-calculated CDFs, constant input and
adapter lifecycle checks. `--image` separately checks the original HDR fixture.

```bash
python3 tests/run_benchmarks.py --platform mac --build build/mac
# Inside an allocated, correctly configured NVIDIA consumer environment:
python3 tests/run_benchmarks.py --platform hpc --include-mlx --build build/hpc \
  --output "$PWD/results/hpc-new"
# Individual invocation: input, batch, scope, warmups, repeats, bins
OPENCV_IO_ENABLE_OPENEXR=1 ./build/mac/tone_cpu \
  --benchmark data/memorial.exr 16 host 3 10 1024
```

Protocol: batches 1/4/16, three rotated process rounds, three warm-ups and ten
measured calls per process (30 samples/cell); every output checked outside the
interval. Results use batch size divided by pooled median batch latency.

- Host-to-host includes log-luminance upload, allocations/setup, fresh work,
  output readback, cleanup and synchronization; CPU uses the original serial
  reference, including its temporary histogram allocation.
- Resident retains input, times recomputed output and completed work,
  and excludes final readback. Batched CUDA reuses output/workspace allocations
  and keeps intermediate extrema on the GPU; MLX constructs fresh output graphs.
  Earlier CUDA records included intermediate extrema readbacks through the
  legacy API. These are synchronized host-wall-clock
  operation times, not GPU-event kernel-only timings.
- HDR decoding, xyY/log preprocessing, rendering, packing and checks are excluded.
  Different native allocation strategies and algorithms remain visible. No claim
  of cross-host transcendental bit identity, controlled clocks/thermals, or
  intrinsic framework/hardware superiority is made.

Current measurements, source identities, migration comparison and HPC state are
in results (local-only records). No mlx-fortran defect was reproduced in the Mac
consumer cases; that is scoped evidence, not general framework certification.

## HPC plan

Reuse the existing pinned dependency verifier/copier and CUDA-only MLX GPU probe.
One isolated L40S allocation: **36 CPUs, 64 GiB, 30 minutes**, 10 GiB run storage
budget, compact retrieval under 100 MiB, zero automatic retries/cleanup. Fresh
build uses up to 36 compiler processes; correctness/timing use one host thread
serially, so CPU underuse during those phases is explicit. No shared source or
framework build is overwritten. Modules and exact artifact pins are preserved
with the source snapshot. Tests and the GPU probe gate timing. The coursework
[script catalog](../../.codex/hpc-script-catalog.md) applies alongside the HPC
policy; scientific SIMPLE recipes do not replace this C++/Fortran configuration.

## Mac results — December 2, 2026

Mac15,6 M3 Pro (11 CPU cores, 14 GPU cores, 18 GB), macOS 26.7.3;
Apple Clang 21.0.0, GFortran 16.2.0, OpenCV 4.14.0_12, MLX 0.32.4 and
mlx-c 0.8.0. The actual installed `libmlxf.a` and module hashes are in the metadata.
Six CTest cases passed. All three backends also passed the larger original EXR
and produced identical rendered PNG hashes. All 45 benchmark processes matched
min/max and every exclusive-CDF count exactly; 30 samples contribute to each cell.

### Host-to-host images/s

| Batch | cpu | mlx_ops | mlx_metal |
| ---: | ---: | ---: | ---: |
| 1 | 4,071.6 | 1,230.5 | 1,461.0 |
| 4 | 3,947.3 | 3,535.0 | 4,638.9 |
| 16 | 3,384.8 | 7,041.0 | 9,939.9 |

### Input-resident images/s

| Batch | mlx_ops | mlx_metal |
| ---: | ---: | ---: |
| 1 | 1,443.2 | 1,867.2 |
| 4 | 4,245.2 | 6,138.9 |
| 16 | 8,183.6 | 11,546.1 |

At batch 16, host-to-host median batch latencies were **4.7270 ms CPU**,
**2.2724 ms MLX ops**, and **1.6097 ms Metal**, about **2.08×/2.94×** CPU
throughput for ops/Metal in this run. Resident Metal was **1.3857 ms/batch**.
Single-image CPU was faster than either complete GPU pipeline. These are current
implementation measurements on this Mac, not general performance guarantees.

The first trial mistakenly included repeated CPU validation scans inside timing;
its record is retained as superseded. The table uses only the corrected run
`mac-batch-20261202T203553Z`, where validation is outside all timers and the timed
CPU branch called the then-unmodified teacher function directly. That source
was frozen before the first HPC submission. The later constant-input and rendering
fixes described above are not included in that frozen run or these historical timings.

## Submitted HPC run

Job **55834405** completed **0:0** in 76 seconds on L40S node cn183.
The NVIDIA MLX GPU probe, all six tests, and all 45 benchmark processes passed.
At batch 16, host-to-host throughput was 3,129 images/s for CPU, 9,210 for
native CUDA, and 4,258 for NVIDIA MLX operations. Resident CUDA and MLX operations
reached 13,056 and 9,677 images/s. This job used the earlier CUDA snapshot.
Job **55848877** completed with exit **0:0** on NVIDIA L40S node `cn183`
in **00:01:36**. All **7/7 CTests** passed and the MLX probe confirmed
GPU execution on `sm_89` (MLX 0.32.4, CUDA toolkit 13.0.88 and driver 595.112.13).
CUDA memcheck with full leak checking passed on the batch and legacy entry points. CUDA synccheck also reported zero errors.
Memcheck reported **zero errors and zero leaked bytes**.

All **45 benchmark processes** passed exact CPU comparisons. Each cell pools
30 measured samples. Rates are images/s for min/max and exclusive CDF.

| Batch | CPU host | CUDA host | NVIDIA MLX ops host | CUDA resident | NVIDIA MLX ops resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,110.7 | 6,309.7 | 513.2 | 61,606.7 | 904.2 |
| 4 | 3,087.4 | 16,063.0 | 1,645.0 | 190,853.4 | 3,087.2 |
| 16 | 3,078.4 | 23,282.5 | 4,770.9 | 418,689.2 | 10,903.6 |

The detailed HPC audit and evidence archive are stored locally with the reports.

The initial preflight directory `tonemap-20261202T203354Z` submitted no job:
its default Python 3.6 could not run the existing dependency verifier's
`Path.readlink`. Verification succeeded using the declared miniconda 25.9.1
Python 3.13.9 environment. Its source/diagnostic record is retained; no compute
allocation was consumed by that preflight failure.

Selected summary (local-only records) and evidence instructions (local-only records)
preserve the original source comparison, CUDA patch, raw measurements, exact
source snapshot, compiler/package identity and current job state. Framework changes are outside this comparison.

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
| 1 | 0.323 | 0.157 | 2.079 | 0.016 | 1.120 |
| 4 | 1.291 | 0.253 | 2.369 | 0.021 | 1.285 |
| 16 | 5.203 | 0.684 | 3.846 | 0.038 | 1.587 |

Against the December 7 OpenCV 5 run, batch-16 MLX host latency increased from 2.940 to
3.846 ms (+31%) and resident latency from 0.968 to 1.587 ms (+64%). CPU and resident
CUDA were approximately unchanged. This is an observed MLX performance regression across
snapshots, requiring controlled comparison/profiling before attributing a cause.
