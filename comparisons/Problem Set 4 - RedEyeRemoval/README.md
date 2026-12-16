# Problem Set 4 - RedEyeRemoval

Detailed reports, logs and evidence are local-only under
`.local-reports/comparisons/Problem Set 4 - RedEyeRemoval/results/` (from the repository root).
This README retains the shareable summary; local reports are not needed to build
or run the correctness tests.

This is the active comparison for the descriptive Udacity exercise. The original
CPU radix reference, CUDA student sort, photo, eye template and gold image moved
from `Problem Sets/Problem Set 4 - RedEyeRemoval`. The numbered exercise stays in
its own directory. The migration archive preserves the legacy driver and files.

The assignment sorts unsigned 32-bit scores in ascending order and carries each
associated position with it. Equal scores retain their original order. All four
backends consume the same score/payload pairs. The shared host image stage ports
the original clamped normalized cross-correlation, channel-product order and
top-40 red-channel correction. OpenCV decodes the JPEGs and writes the PNG.

- **CPU** uses the byte-identical teacher reference. It mutates its inputs, so
  the driver restores the pairs for every timed call.
- **CUDA** keeps the 32-pass radix sort, 1,024-thread geometry and original
  entry point. The migration patch frees block sums on recursive scan paths,
  uses integer grid sizing and returns early for empty inputs. The adapter
  preserves resident inputs and passes working copies to the original sorter.
- **Batched CUDA** builds as a separate `eye_cuda_batched` executable. The
  original `eye_cuda` student sorter remains the sequential reference; both paths
  now share one adapter.
  The alternative processes images in `grid.y`, retains scan workspace, and
  computes all per-pass counts and scatter destinations on the GPU.
- **MLX operations** reinterpret the unsigned input bytes, construct signed
  64-bit keys that encode the score and ordinal, use `mlx_argsort` and gather
  scores and payloads along the per-image axis. The ordinal enforces stability.
- **Metal** merges doubling runs using one thread per element and binary
  searches into the opposite run. Left-run ties precede right-run ties. The
  Fortran adapter uses the installed Mac package's public `mlx_metal_kernel` API.

## Build and run

From this directory, use the same installed consumer package as ToneMapping:

```bash
MLXF_PREFIX="/absolute/path/to/current/mlx-fortran-install"
MLXC_PREFIX="/absolute/path/to/matching/mlx-c-prefix"
cmake -S . -B build/mac -DCMAKE_BUILD_TYPE=Release -DEYE_BUILD_MLX=ON \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
  -Dmlxf_DIR="$MLXF_PREFIX/lib/cmake/mlxf" \
  -DMLXC_ROOT="$MLXC_PREFIX" \
  -DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv5"
cmake --build build/mac --parallel 4
ctest --test-dir build/mac --output-on-failure
MLX_ENABLE_TF32=0 ./build/mac/eye_mlx_metal --image \
  data/red_eye_effect_5.jpg data/red_eye_effect_template_5.jpg corrected.png
python3 tests/run_benchmarks.py --platform mac --build build/mac
```

For a CPU-only build use a separate build directory and omit the MLX options.
On NVIDIA, enable `-DEYE_BUILD_CUDA=ON` and choose the appropriate CUDA
architecture (89 for L40S). With an installed CUDA-enabled MLX package, use
`-DEYE_BUILD_MLX=ON -DEYE_MLX_BACKENDS=mlx_ops` and provide its CMake paths.
Inside the GPU allocation run:

```bash
python3 tests/run_benchmarks.py --platform hpc --include-mlx --build build/hpc
```

## Correctness and timing

Tests compare every score and position with the teacher reference and use an
independent `std::stable_sort` oracle on synthetic pairs. Coverage includes
all-equal frames, duplicates, the full unsigned range, arbitrary payloads, odd
sizes, scan boundaries (including 2,049 elements), distinct batch frames and
repeated execution. The Mac also compared each backend's rendered PNG and
checked decoded pixels against the original gold image. Each backend's image
CTest now writes its own PNG in the build directory and compares its dimensions,
type and every decoded pixel against the supplied gold image automatically.

The sweep uses the same 424×520 image repeated in batches 1, 4 and 16. Each
cell pools 30 samples across three rotated rounds, with three warm-ups and ten
samples per process. Every sample checks the full sorted pairs outside timing.

- Host-to-host includes transfers, setup, sorting, synchronization, readback
  and cleanup. The CPU timing includes copying its mutable input pairs.
- Resident timing keeps inputs on device, measures fresh sorting and
  synchronization, and excludes final readback. Native CUDA retains its
  original scan synchronization and scalar reads. It also copies the mutable
  pairs on device for each invocation.
- Both scopes exclude photo decoding, template scoring, image rendering and
  batch setup. Rates measure the sort stage and compare different algorithms.

The Mac runs use the installed mlx-fortran package with MLX 0.32.4 on the
M3 Pro GPU. No mlx-fortran defect was reproduced in these tested workflows.
The framework source was outside the scope of this exercise.

## HPC

Job **55849712** completed with exit **0:0** on NVIDIA L40S node `cn180`
in **00:03:44**. All **6/6 CTests** passed and the MLX probe confirmed
GPU execution on `sm_89` (MLX 0.32.4, CUDA toolkit 13.0.88 and driver 595.112.13).
CUDA memcheck with full leak checking passed on the native sort tests. This run used memcheck as its sanitizer gate.
Memcheck reported **zero errors and zero leaked bytes**.

All **45 benchmark processes** passed exact CPU comparisons. Each cell pools
30 measured samples. Rates are images/s for stable sort of score and position pairs.

| Batch | CPU host | CUDA host | NVIDIA MLX ops host | CUDA resident | NVIDIA MLX ops resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 54.0 | 256.0 | 264.0 | 304.9 | 675.9 |
| 4 | 53.6 | 273.0 | 573.5 | 311.8 | 1,600.7 |
| 16 | 53.3 | 281.6 | 815.1 | 308.2 | 3,244.9 |

The detailed HPC audit and evidence archive are stored locally with the reports.

## Learning: CUDA batching and Nsight Systems

### What we measured

OpenCV 5.1.0 profiling job **55954612** completed successfully in **1m30s**
on L40S node `cn183`, using GCC 15.2, CUDA 13 and Nsight Systems 2026.5.2.
All ten unprofiled benchmark cases and ten short captures passed exact pair
validation. Source, executable, original object and dependency identities were
checked. The CUDA algorithm was unchanged.

The 424×520 photo supplies 220,480 scores per image. Batches repeat those pairs.
The adapter supports batches, but [its image loop](cuda/adapter.cu#L66) calls
`your_sort` sequentially. These are sort-stage measurements: decoding, template
scoring, batch packing, rendering and correctness comparisons are outside timing.

| Images in batch | Host median, ms | Resident median, ms | Resident images/s |
| ---: | ---: | ---: | ---: |
| 1 | 3.941 | 3.283 | 304.6 |
| 2 | 7.768 | 6.558 | 305.0 |
| 4 | 14.780 | 12.883 | 310.5 |
| 8 | 28.689 | 25.609 | 312.4 |
| 16 | 56.992 | 51.475 | 310.8 |

Each cell has three warmups and ten unprofiled measurements. Increasing batch
size from 1 to 16 increases resident time about 15.7×, with nearly flat throughput.
This is consistent with repeated sequential sorting. A single ascending sweep
does not establish a controlled speedup result; clocks and host load were not fixed.

### What the trace revealed

The following counts are inside the `redeye.sort` NVTX region in the host trace,
excluding initial upload and final output readback. Resident traces show the same
sort work. Counts apply to this image size and its scan recursion depth.

| Operation during sorting | Batch 1 | Batch 16 |
| --- | ---: | ---: |
| GPU kernels | 320 | 5,120 |
| `cudaMalloc` calls | 196 | 3,136 |
| `cudaFree` calls | 196 | 3,136 |
| `cudaDeviceSynchronize` calls | 321 | 5,121 |
| Four-byte device-to-host copies | 64 | 1,024 |
| Eight-byte host-to-device copies | 32 | 512 |

The small copies are important because they force frequent CPU/GPU interaction,
even though they move little data:

- [The scan reads its total back to CPU](cuda/student_func.cu#L184). Two scans
  per bit × 32 bits explain 64 four-byte readbacks per image.
- [The CPU uploads histogram offsets](cuda/student_func.cu#L241) once per bit:
  32 eight-byte copies per image.
- [Recursive scan storage](cuda/student_func.cu#L164) is allocated repeatedly.
  Keeping outer inputs resident does not retain this inner workspace.
- Every image repeats the same launches and waits. The extra synchronization
  above `320 × batch` is the profiling driver's final completion check.

For batch 16, the instrumented sort region lasted 65.145 ms. The union of recorded
GPU kernel/copy/memset intervals occupied 15.374 ms, leaving about 76.4% of the
region without recorded GPU work. This identifies timeline gaps worth investigating;
it is **not an SM occupancy or hardware utilization measurement**. Profiling adds
overhead, and tracing alone does not assign every gap to one particular API.

### How to practice

1. Start with `b1-host.nsys-rep` in a compatible Nsight Systems GUI. Expand the
   NVTX, CUDA API and GPU kernel/memory-copy tracks. Zoom into `redeye.sort`.
2. Find a scan kernel, its completion wait and a four-byte device-to-host copy.
   Follow the CPU/GPU correlation and inspect the time before the next launch.
3. Search for `cudaMalloc` and `cudaFree`. Notice that allocations occur inside
   sorting, after input preparation has finished.
4. Open `b16-host.nsys-rep` and compare the repeated pattern and call counts.
   Then compare `b16-resident.nsys-rep`: input upload is gone, but the inner
   allocations, scalar readbacks and synchronization remain.
5. Compare performance using the **unprofiled** medians above. Use traced timings
   to locate work and gaps; do not treat them as the unprofiled benchmark.

Local captures and CSV summaries are in `.local-reports/comparisons/Problem Set 4 - RedEyeRemoval/results/hpc-nsys-20261208-01/` (ignored
generated evidence). Original artifacts remain under
`/scratch/cluster_scratch/hossainm7/redeye-nsys-20261208-01` on HPC.

To inspect existing reports from a shell with `nsys` available:

```bash
RUN=/scratch/cluster_scratch/hossainm7/redeye-nsys-20261208-01
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_size_sum \
  "$RUN/traces/b1-host.nsys-rep"
```

The capture command used this pattern **inside an allocated L40S job**:

```bash
BASE=/scratch/cluster_scratch/hossainm7/redeye-opencv5-20261207-01
APP="$BASE/source/comparisons/Problem Set 4 - RedEyeRemoval"
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --cuda-memory-usage=true \
  --capture-range=nvtx --nvtx-capture=redeye.measured \
  --capture-range-end=stop --output="$RUN/traces/practice-b1-host" \
  "$RUN/probe/redeye-nsys" "$APP/data/red_eye_effect_5.jpg" \
  "$APP/data/red_eye_effect_template_5.jpg" 1 host
```

The probe warms up three times before the marked capture, then records one
iteration. Its registered NVTX labels are `redeye.prepare`, `redeye.sort`,
`redeye.readback` and `redeye.cleanup`. Resident preparation is outside capture;
the resident diagnostic trace includes final readback and cleanup, whereas the
resident benchmark times only sorting and synchronization.

`cuda_api_sum` reports CPU time spent in CUDA calls. `cuda_gpu_kern_sum` reports
GPU kernel execution. A CPU wait can overlap the GPU execution it waits for:
**do not add those durations together**. Likewise, the outer measured NVTX range
contains the stage ranges; their percentages are not independent costs.

### What to improve next

The evidence supports testing persistent scan workspace, keeping scan totals and
offsets on GPU, and processing images together in batched kernels. Retain the
current correctness and sanitizer checks, change one factor at a time and compare
unprofiled timings plus trace counts. These optimizations have not been implemented
or measured in the December 8 baseline. The December 9 alternative below implements
them; NVIDIA qualification and measurements passed in jobs 55962774/55962775. Nsight Compute (`ncu`)
can follow when we select a kernel whose
execution efficiency needs closer examination.

## Batched CUDA alternative

`-DEYE_BUILD_CUDA=ON` builds both `eye_cuda` and `eye_cuda_batched`; the same
driver, exact CPU oracle and rendered-gold checks exercise both. The reference
sorter `cuda/student_func.cu` retains its validated bytes. Both paths now compile
the same `cuda/adapter.cu` with a selected sorting component.

- [adapter.cu](cuda/adapter.cu) owns immutable input pairs, two
  alternating output pairs, and the selected sorting component. `eye_begin` allocates
  and uploads; `eye_step` queues the sort; `eye_read` reads final pairs;
  `eye_end` releases all buffers. Repeated steps always start from the original
  input. Each executable has its own adapter state, but uses the same lifecycle
  code. [sort_backend.hpp](cuda/sort_backend.hpp) selects the sequential or batched
  component: only the batched component owns persistent scan workspace. The
  sequential component restores mutable working copies and invokes `your_sort`.
- [student_batched.cu](cuda/student_batched.cu) runs one exclusive scan of the
  current bit per pass. Each block scans 2,048 values with 1,024 threads. Grid x
  covers chunks and grid y identifies the image; grid z extends the image axis
  beyond 65,535 frames. Each image has separate prefixes and block totals.
- Block totals are scanned through preallocated levels, then parent offsets are
  added downward. The final per-image totals stay in GPU memory. A zero bit goes
  to `index - preceding_ones`; a one bit goes to `zero_count + preceding_ones`.
  These disjoint destinations preserve stability and move keys/payloads together.
- The 32 passes alternate buffers and end directly in the output buffer. There
  are no allocations, host copies or device-wide synchronizations in the batched
  component's `eye_step`.
  Dependent kernels use the same default stream; the shared driver calls
  `eye_sync` at its existing completion boundary. Launch errors and completion
  errors are checked separately. This adapter remains single-session, as before.

The same lifecycle test runs against both components, covering setup/cleanup,
invalid calls, reinitialization and repeated steps. Batched tests also cover independent scan prefixes
and totals across three distinct images, 65,536 frames, and stable sorting of
4,194,305 elements to exercise three scan levels. The latter has an independent
`std::stable_sort` oracle. Targeted Racecheck uses the small scan cases rather
than the entire benchmark.

For the original/batched comparison inside an L40S allocation:

```bash
ctest --test-dir build/hpc --output-on-failure
python3 tests/run_benchmarks.py --platform hpc --build build/hpc \
  --include-batched --batches 1 2 4 8 16
```

The benchmark rotates CPU, original CUDA and batched CUDA cells for three rounds,
with three warmups and ten measured samples per cell per round. Host and resident
scopes keep their existing definitions. Paired Nsight captures use the same
marker driver and GPU. This compares the combined batching/workspace/scan changes;
it does not isolate each optimization's contribution. NVIDIA correctness and
sanitizer gates passed (10/10 CTests, clean sanitizers); all 75 benchmark processes
and 20 captures passed. See the paired results (local-only records).
The shared-adapter/component refactor is now implemented. `adapter_batched.cu`
was removed; the existing header was renamed to `sort_backend.hpp`, and the
CUDA test source is now `tests/test_cuda.cpp`. Sorting algorithms are preserved
(the batched source only changes its header include). This refactor passed a fresh NVIDIA build and all 11 tests, with clean memory,
leak, synchronization and targeted race checks in jobs 55963188/55963189.
The earlier speedup figures describe the pre-refactor frozen build; paired
shared-adapter profiling job 55963217 completed successfully. All 75 exact
benchmark processes and 20 captures passed; batch-16 host/resident speedups
were 7.0×/20.6× in this run. See the shared-adapter results (local-only records).

### Learning follow-up: verify the optimization in the timeline

Use the current shared-adapter captures under
`.local-reports/comparisons/Problem Set 4 - RedEyeRemoval/results/hpc-refactor-nsys-20261209-01/traces/`:

1. Open `cuda-b16-resident.nsys-rep` and zoom into `redeye.sort`. Locate
   allocations, tiny scalar transfers and repeated completion waits.
2. Open `cuda_batched-b16-resident.nsys-rep` at the same NVTX stage. It has
   128 launches rather than5,120, zero allocations/frees/copies inside sorting,
   and one explicit completion sync. Output readback and cleanup are later
   stages; resident inputs and workspace were prepared before capture.
3. Inspect a batched kernel's launch details: `grid.y = 16`. Each image has
   independent data and offsets; one launch processes all sixteen frames.
4. Compare the empty spaces between recorded GPU activities. Atbatch16 the
   fraction of the traced sort window without recorded kernel/copy/memset
   activity fell from76.4% to5.5%. This measures the recorded timeline gaps,
   not hardwareutilization or occupancy, and it includes profiler effects.
5. Use unprofiled medians to assess performance:51.765ms→2.509ms resident,
   and57.419ms→8.164ms host. Counts explain the structural change; timings
   measure the combined result. They do not isolate batching from the other
   improvements. The already-large batch1gain also reflects workspace/scan
   improvements, since there is no cross-image parallelism atbatch1.

The largest remaining kernel-time share is `scan_blocks` (62.5% atbatch16),
followed by `scatter_pairs` (25.7%). That makes the scan a concrete candidate
for the next Nsight Compute (`ncu`) lesson. Nsight Compute job 55963343 attempted the first two measured scan launches at
batches 1 and 16, but failed at batch 1 with `ERR_NVGPUCTRPERM`: GPU performance
counter access is restricted on the node. The application still passed its
exact-output check; no counter reports were collected. Batch 16 did not run.
The owner stopped this optional counter investigation; no permission changes or
retries are planned. Nsight Systems timeline collection and previous correctness
results remain valid. Counter profiling is not an outstanding coursework fix.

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
CTests, this comparison passed **13/13 CTests** for CPU, CUDA and `mlx_ops`. Memcheck,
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
| 1 | 18.542 | 1.244 | 3.583 | 0.455 | 1.138 |
| 4 | 74.756 | 3.007 | 6.473 | 0.936 | 1.991 |
| 16 | 299.618 | 8.051 | 19.084 | 2.524 | 4.482 |

CUDA columns use the batched implementation; the original path also passed.

The earlier December 9 batched CUDA run measured batch-16 host/resident at 8.164/2.509
ms; this run measured 8.051/2.524 ms. The batching improvement persists: original
sequential CUDA measured 56.597/51.496 ms in this same new run. NCC image work is
outside these sort-only timings.
