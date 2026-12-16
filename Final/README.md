# Final CUDA Exercises

Small CUDA exercises covering sorting networks, shared-memory stencils and
warp reductions from the Udacity CS344 course materials.

The checked-in implementations are incomplete. Completed solutions may have
been submitted separately and never committed here; this directory does not
establish what was submitted or graded.

## Exercises

| Directory | Goal | Current status |
| --- | --- | --- |
| [`batcher`](batcher/batcher.cu) | Sort 64 floats with a shared-memory bitonic sorting network. | Compare/exchange steps are missing; the kernel copies input to output. |
| [`smooth`](smooth/smooth.cu) | Compute a three-point smoothing stencil using shared memory and neighboring halo values. | Shared-memory kernel is unfinished and contains a compilation error. |
| [`warpreduce/part_a`](warpreduce/part_a/warpreduce.cu) | Sum 32 Boolean flags with a shared-memory reduction in five addition stages. | Shared-memory initialization and reduction are missing. |
| [`warpreduce/part_b`](warpreduce/part_b/warpreduce.cu) | Count true flags using warp voting and population count, without shared memory. | Function implementation and return value are missing. |

Each exercise includes a driver, a comparison helper and a CUDA-event timer.

## Build and Run

Requires an NVIDIA GPU, a compatible CUDA toolkit and a supported host C++
compiler. CUDA execution is unavailable on this project's macOS development
machine. No build system is provided in this directory.

For example, from the repository root on an NVIDIA development machine:

```bash
mkdir -p /tmp/cs344-final
nvcc Final/batcher/batcher.cu -o /tmp/cs344-final/batcher
/tmp/cs344-final/batcher
```

Use the corresponding `.cu` path for another exercise. These commands are
starting points, not a claim of successful compilation or GPU validation.
In particular, `smooth.cu` requires the correction described below before it
can compile.

## Review Findings

Source review completed December 16, 2026. No exercise code was changed and no
CUDA compilation or execution was performed during this review.

### Incomplete implementations

- [`batcher/batcher.cu:20`](batcher/batcher.cu#L20): the nested sorting stages
  contain only a TODO. The output retains the input order and generally fails
  comparison with the CPU-sorted array.
- [`smooth/smooth.cu:23`](smooth/smooth.cu#L23): `return v[0];` returns a value
  from a `void` kernel, which is invalid. The shared-memory implementation also
  needs its loads, boundary handling, synchronization and output calculation.
- [`warpreduce/part_a/warpreduce.cu:28`](warpreduce/part_a/warpreduce.cu#L28):
  `s[0]` is read without initialization. No reduction is implemented.
- [`warpreduce/part_b/warpreduce.cu:20`](warpreduce/part_b/warpreduce.cu#L20):
  the function returns an unsigned integer but has no implementation or return
  statement.

### Driver and validation issues

- All four drivers ignore the failure value returned by `compare()`. They can
  print an incorrect-result message and still exit successfully.
- CUDA allocation, copy, launch, synchronization and timer errors are unchecked.
  Report these failures before interpreting output or timing.
- Each driver times a single kernel invocation without warmups or repeated
  samples. Those measurements are insufficient for reliable performance claims.
- Inputs cover only one fixed size per exercise and one generated data pattern.
  Additional known-answer cases are needed before treating a solution as
  validated.

### Supplied smoothing reference

The reference computes:

```text
output[i] = 0.25 × input[left] + 0.50 × input[i] + 0.25 × input[right]
```

At either end, the missing neighbor is replaced by the endpoint itself.
Its unusual index expression, `threadIdx.x * gridDim.x + blockIdx.x`, covers
all 4,096 elements exactly once for the supplied launch. A host-side index and
stencil check confirmed that mapping. However, adjacent threads access elements
16 positions apart, which is a memory-access performance concern. This check
does not establish GPU execution correctness.

## Guided Practice Exam

Keep the unfinished kernels as exercises until a guided session. A suggested
order is smoothing, shared-memory reduction, warp voting, then bitonic sorting.

For each exercise:

1. Explain the input, expected output and thread-to-data mapping.
2. Work through a tiny example by hand.
3. Implement the missing algorithm and explain its synchronization.
4. Check CUDA errors and propagate comparison failures to the process exit code.
5. Validate against known answers and appropriate boundary or contention cases.
   Preserve fixed-size assumptions explicitly where required by the exercise.
6. Run bounded Compute Sanitizer checks before benchmarking.
7. Measure repeated warm runs, recording the GPU, toolkit and timing scope.

The historical warp-reduction instructions also need review against the target
GPU's current synchronization and intrinsic requirements when implementing the
solutions.
