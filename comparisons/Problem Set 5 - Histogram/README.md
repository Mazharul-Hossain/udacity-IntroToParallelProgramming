# Problem Set 5 - Histogram

This is the active Histogram exercise. It counts preassigned integer bin IDs
and returns one independent histogram per frame. It needs no image fixtures
or OpenCV.

The CPU counting logic comes from the descriptive OptimizedHistogram project;
its header now includes its own size definition. The active CUDA implementation retains the
original per-block shared histogram and 1,024-thread block. Its grid now
rounds up and masks tail reads while every lane reaches both barriers. Launch
and synchronization statuses are checked. The legacy CUDA entry point still
adds into caller-initialized counts. The adapter clears counts before each call.

MLX operations use the public mlx-fortran array interface. Per-frame
one-based offsets map bin IDs to a flattened unsigned output, then
`mlx_scatter_add` accumulates counts. The Metal backend uses threadgroup
atomics and merges nonempty bins into a zero-initialized global output.
Its padded dispatch keeps all lanes at both barriers. All GPU backends process the batch in parallel. CUDA launches one two-dimensional
grid: `blockIdx.x` selects a chunk and `blockIdx.y` selects the frame. Each
frame has separate input/output offsets. The original single-frame entry point
wraps this batch launcher and retains its checked synchronization. The adapter
launches the batch once and waits through the common synchronization interface.

## Build and run

From this comparison folder, using the same installed mlx-fortran package as
the other Mac comparisons:

```bash
MLXF_REPO="$HOME/Documents/GitHub/mlx-fortran"
cmake -S . -B build/mac -DCMAKE_BUILD_TYPE=Release -DHIST_BUILD_MLX=ON \
  -Dmlxf_DIR="$MLXF_REPO/install_grayscale/lib/cmake/mlxf" \
  -DMLXC_ROOT="$(brew --prefix mlx-c)" \
  -DCMAKE_Fortran_COMPILER="$(command -v gfortran)"
cmake --build build/mac --parallel 4
ctest --test-dir build/mac --output-on-failure
python3 tests/run_benchmarks.py --platform mac --build build/mac
```

For CPU only, omit the MLX options. For NVIDIA use
`-DHIST_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` for L40S.
With a CUDA-enabled mlx-fortran install, also enable
`-DHIST_BUILD_MLX=ON -DHIST_MLX_BACKENDS=mlx_ops` and give its CMake paths.
Inside the GPU allocation, run:

```bash
python3 tests/run_benchmarks.py --platform hpc --include-mlx --build build/hpc
```

The input contract is 1–1,024 bins and prevalidated bin IDs in
`[0, bins)`. The comparison caps a call at 1,024 frames and 16,777,216
input values. `--test` checks independent expected counts, contention,
boundary bins, partial blocks, batch isolation, and repeatability.
`--assignment` checks the original 10,240,000-value, 1,024-bin workload
size using a portable seed and a deterministic approximate normal
distribution. It compares every bin against the original CPU function.

## Benchmark settings and timing scopes

Both platforms use 655,363 values per frame, 1,024 bins, seed 3445, and batches
1, 4 and 16. Three rounds rotate backend/scope order and alternate batch order.
Each process performs three warmups and ten measured repetitions: 30 measured
samples per cell and 45 processes per platform. Every measured output is checked
against the CPU reference. Tables report median milliseconds; lower is better.

- **Host:** CPU input to CPU counts, including GPU setup, input upload, output
  initialization, histogram computation, synchronization, readback and cleanup.
- **Resident:** input and persistent CUDA buffers are already allocated on the
  device. Timing includes output initialization, computation and completion;
  MLX also creates its intermediate index/ones/output arrays. Input upload,
  output readback and final cleanup are excluded.
- Input generation, CPU reference calculation and validation are outside both
  timing scopes. CPU host timing uses the serial teacher reference and includes
  clearing/counting its output.

## Mac validation and timings

The December 13 local build (`build/mac-review-20261213`) passed **6/6 CTests**
for CPU, MLX operations and Metal. The benchmark completed December 14 UTC on
Apple M3 Pro with MLX 0.32.5; all **45 processes** produced exact bin counts.

| Batch | CPU host | MLX ops host | Metal host | MLX ops resident | Metal resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.263 | 1.050 | 0.961 | 1.074 | 0.782 |
| 4 | 1.066 | 2.342 | 1.571 | 1.373 | 1.240 |
| 16 | 4.186 | 4.295 | 2.843 | 2.914 | 1.689 |

## L40S validation and timings

Build/correctness job **55992888** completed with exit **0:0** in **1m 05s**.
CPU, batched CUDA and NVIDIA MLX operations passed **6/6 CTests**, including
independent expected counts, batch isolation, partial blocks, repeated execution
and the 10,240,000-value assignment case. The MLX probe confirmed the NVIDIA
GPU backend. Final source, executable and dependency hash checks passed.

The subsequent interactive CUDA sanitizer checks used the same `hist_cuda --test`
executable and a 240-second limit per tool. All returned exit status zero:

| Tool | Result |
| --- | --- |
| Memcheck | 0 errors; 0 bytes leaked |
| Racecheck | 0 hazards, errors or warnings |
| Synccheck | 0 errors |

Benchmark allocation **55993121** ran all three backends sequentially on the same
L40S node (`fsitgl-hpc180p`); all **45 processes** produced exact outputs.
The environment used CUDA 13.0.88, driver 595.112.13, GCC/GFortran 15.2 and MLX
0.32.4. CUDA uses parallel batching in these measurements.

| Batch | CPU host | CUDA host | MLX ops host | CUDA resident | MLX ops resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.224 | 0.446 | 1.799 | 0.013 | 0.651 |
| 4 | 0.867 | 1.000 | 5.007 | 0.030 | 1.055 |
| 16 | 3.554 | 3.500 | 18.183 | 0.092 | 3.038 |

## Interpretation and limitations

At batch 16, L40S MLX host time is about 5.1 times the CPU time, while its
resident time is slightly lower than CPU host time. The approximately 15 ms
difference between MLX host and resident includes allocation, upload, readback
and cleanup; it does not isolate transfer cost or establish an allocator bug.
Separate stage timings or profiling are needed to attribute this overhead.

CUDA uses a custom shared-memory histogram; MLX ops uses scatter-add plus
intermediate arrays. Batching is parallel in both, but their algorithms and
allocation behavior differ. Resident timings describe reuse of device inputs,
not complete host-to-host application throughput. GPU clocks and host load were
not controlled, and some Mac cells varied between rounds. Do not treat timing
ratios as guarantees across machines or input distributions.

The Mac cannot validate CUDA; L40S cannot run the custom Metal backend.
Sanitizer results cover the bounded correctness suite rather than every possible
input or the full assignment under instrumentation. Bin IDs must satisfy the
validated input contract. The benchmark runner's frozen historical metadata
incorrectly describes CUDA as sequential; the current runner corrects that text.

Detailed evidence remains local-only under `.local-reports/comparisons/Problem Set 5 - Histogram/results/`:

- `mac-batch-20261214T013740Z/`: Mac timings and artifact records.
- `histogram-batch-20261214T174204Z/`: frozen source, preparation records and
  retrieved HPC test/sanitizer logs and timings in `completed/`.
- `migration/`: verified archive of the legacy directories and ZIP, with source
  hashes and the CUDA patch. Git history also preserves the former tracked files.

The latest L40S run supersedes the pre-batching measurements from job 55968422.
No raw logs, profiling data or HPC scripts are needed in a fresh clone.
