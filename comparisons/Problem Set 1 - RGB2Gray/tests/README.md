# Correctness cases and comparison criteria

With `GRAYSCALE_BUILD_MLX=ON`, run:

```bash
ctest --test-dir build/mlx --output-on-failure
```

`test_grayscale.cpp` is built against each backend separately. The MLX tests require
an accessible Apple GPU. Hand-computed anchors establish expected values; larger
fixed-seed cases use the existing CPU reference with float contraction disabled.

The existing CUDA driver compares its output with `referenceCalculation` using
`common/compare.cpp` and `common/utils.h`. Keep that check when adapting MLX.
The CPU-only driver's comparison is a self-check, not an independent oracle.
CTest registers `mlx_ops_correctness`, `mlx_compiled_correctness`,
`mlx_metal_correctness`, and `mlx_metal_uncached_correctness`. Tests verify cache
reuse with new data, dimension invalidation, explicit release/reinitialization,
and no remaining counted MLX handles after release.

Cases for all four backends:

- Known pixels: black -> 0, white -> 255, red -> 76, green -> 149, blue -> 29,
  and RGB (10,20,30) -> 18.
- Identical RGB with alpha 0 and 255 must give the same output.
- Non-square and partial-block images, including 3x5, 31x33 and 33x65.
- The existing image in `../data/cinque_terre_small.jpg`.
- Fixed-seed random RGBA bytes shared unchanged across machines.

Keep the float32 weights 0.299, 0.587, 0.114 and truncate to uint8. Match channel
order and pixel order. Fortran int8 values above 127 require unsigned handling.
Report maximum byte difference and mismatched-pixel count. Investigate rounding
and fused multiply-add differences before accepting a cross-backend tolerance;
no new tolerance is approved here. A missing GPU is a failure, not a skipped correctness check.

## Timing validation

`run_mac_benchmarks.py` runs CPU, MLX operations and Metal serially with rotated
process order. Each executable checks every warm-up and measured output against
the CPU reference outside the timed interval. The runner rejects missing samples,
invalid durations, backend/count mismatches and nonzero exits. Raw samples,
commands, metadata and hashes are retained in a new directory under `results/`.
See the main README for commands and timing boundaries.

The benchmark runner accepts `--include-compiled`, `--include-uncached-metal`,
and `--rounds N`. It checks one trace for a fixed-shape compiled process, one
setup for cached Metal, and warmups+repeats setups for uncached Metal. These
counters validate host-side reuse, not GPU dispatch counts.

Each of the four MLX correctness variants also exhaustively compares all
16,777,216 RGB colors against the CPU reference, in 256 same-shape slices. This guards byte
rounding at integer boundaries when changing compiler optimizations or the
Metal kernel's intermediates.

## Batched throughput

`batch_main.cpp` provides CPU, MLX operations, and Metal batch drivers. CTest
adds nine batch checks: CPU plus both MLX backends in host and resident scopes,
using batch sizes 1 and 3 for GPU paths. `varied` input changes the first pixel
of each batch entry to catch incorrect indexing; the complete output is checked
on every call. Drivers verify that resident and kernel resources are released.

Run `python3 tests/run_batch_benchmarks.py` from the comparison directory to sweep
batches 1, 4, 16, 64, and 256. Same-image batches are materialized in full; a fresh
output graph is evaluated on every resident step. Resident readback and all
comparisons are outside timing. CPU uses its original loop over the entire batch.
The main README describes the timing scopes and records results.

## CUDA batch and HPC tests

Enable `GRAYSCALE_BUILD_CUDA=ON` to build `batch_cuda` and register four CUDA
batch correctness checks (batch 1/3, host/resident). CPU batch validation is also
registered in CUDA-only/CPU builds. CUDA reuses the original kernel and stacks
images vertically. Both GPU modes include allocation costs; resident mode
excludes input upload and output readback. See the main README for details.

Inside an allocated HPC GPU job, `run_hpc_batch_benchmarks.py` runs CPU host,
CUDA host, and CUDA resident cells with the same 1/4/16/64/256 batch sweep and
10 warm-ups/30 repeats/three rounds as the Mac record. It saves every raw sample,
validates output and count/backend identities, and records CPU/GPU/compiler
metadata. The submitter runs CTest first and does not benchmark if it fails.
