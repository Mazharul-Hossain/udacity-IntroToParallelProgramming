#!/bin/bash -l
set -euo pipefail
RUN=${1:?absolute run directory required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-* ]] || exit 2
cd "$RUN"
exec > >(tee "$RUN/logs/comparison.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/comparison.exit"; exit "$rc"' EXIT
module load gcc/14.3.0 cuda/12.8 cmake/3.31.0
export LD_LIBRARY_PATH="$RUN/tools/opencv/lib64:$RUN/tools/opencv/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi
module list 2>&1
(cd "$RUN/source" && sha256sum -c SHA256SUMS --quiet)
sha256sum -c "$RUN/executables.sha256"
INPUT="$RUN/source/rgb2gray/data/cinque_terre_small.jpg"
mkdir -p "$RUN/cpu" "$RUN/cuda"
set +e
(cd "$RUN/cpu" && /usr/bin/time -v "$RUN/build_rgb2gray/HW1_cpu" "$INPUT") > "$RUN/logs/cpu.log" 2>&1
CPU_RC=$?
(cd "$RUN/cuda" && /usr/bin/time -v "$RUN/build_rgb2gray/HW1_cuda" "$INPUT") > "$RUN/logs/cuda.log" 2>&1
CUDA_RC=$?
"$RUN/build_rgb2gray/compare_outputs" "$RUN/cpu/HW1_output.png" "$RUN/cuda/HW1_output.png" > "$RUN/pixel_comparison.txt" 2>&1
COMPARE_RC=$?
set -e
cat "$RUN/pixel_comparison.txt"
printf 'cpu_exit=%s\ncuda_exit=%s\ncomparison_exit=%s\n' "$CPU_RC" "$CUDA_RC" "$COMPARE_RC" | tee "$RUN/status.txt"
cat "$RUN/logs/cpu.log" "$RUN/logs/cuda.log"
[[ "$CPU_RC" == 0 && "$CUDA_RC" == 0 && "$COMPARE_RC" == 0 ]]
