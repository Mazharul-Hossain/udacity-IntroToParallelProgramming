# Repository Guidelines

Agent handoffs and HPC scripts are local-only under the ignored `.codex/`
directory. If `.codex/agent.md` exists, read it for current decisions and
validation context. Detailed reports and logs live in the ignored
`.local-reports/` directory; public summaries stay in comparison READMEs.
Neither local directory is required in a fresh clone.

## Project Structure & Module Organization

This repository contains Udacity CS344 CUDA exercises and proposed solutions.
- `Problem Sets/`: homework implementations, CPU references, comparison helpers, image fixtures, and per-exercise build files. Numbered and descriptive directories coexist; identify the intended variant before editing.
- `Lesson Code Snippets/`: small examples of indexing, reductions, histograms, transpose, tiling, Thrust, and CUB.
- `Final/`: final exercises, including unfinished templates.
- `Lesson Slides/` and `Student Contributions/`: teaching material and supplementary examples.

Keep algorithm changes in `student_func.cu` or `student.cu`; preserve supplied entry-point signatures and reference implementations.

## Build, Test, and Development Commands

CUDA execution requires an NVIDIA GPU and a compatible CUDA toolkit. Image exercises also require OpenCV, a C++ compiler, and often `pkg-config`.

```bash
cd "comparisons/Problem Set 1 - RGB2Gray"
make                         # Compile and link HW1
./HW1 cinque_terre_small.jpg # Run against the CPU reference
make clean                   # Remove intermediate object files
```

Inspect each Makefile before building: CUDA architecture flags, OpenCV paths, and libraries vary. Some clean targets leave `HW*` executables behind. The root CMake configuration is legacy and references absent `HW1`–`HW6` directories; do not assume it builds this checkout unchanged.

## Coding Style & Naming Conventions

Use CUDA C++ and match the surrounding file's indentation and brace style; prefer four spaces for new code. Preserve established kernel and wrapper names. Make indexing, bounds checks, synchronization, and buffer ownership explicit. Check CUDA errors using the exercise's existing helpers. No repository-wide formatter or linter is configured; avoid unrelated reformatting.

## Testing Guidelines

Validation uses exercise drivers, `reference_calc.cpp`, and comparison helpers rather than a centralized test framework. No coverage threshold is configured. Run the affected driver on supplied fixtures and add cases for non-square dimensions, partial blocks, and boundary behavior. Establish correctness before timing; report GPU model, toolkit, input sizes, synchronization, and whether transfers are included. Never report GPU execution based only on compilation.

## Commit & Pull Request Guidelines

History uses short, descriptive messages naming the exercise or change, such as `ProblemSet1 complete`; no formal prefix convention is enforced. Keep changes focused. PRs should explain the algorithm, affected exercise variant, validation commands and results, and any performance comparison. Link relevant issues and include output images when visual behavior changes. Exclude generated binaries, object files, and incidental benchmark outputs.
