#!/bin/bash -l
set -euo pipefail
RUN=${1:?absolute run required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-batch-* ]] || exit 2
cd "$RUN"
exec > >(tee "$RUN/logs/build.log") 2>&1
mkdir "$RUN/source-build.lock"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/build.exit"; rmdir "$RUN/source-build.lock"; exit "$rc"' EXIT
printf 'job=%s host=%s run=%s time=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$RUN" "$(date -u +%FT%TZ)" > "$RUN/build-owner.txt"
module load gcc/14.3.0 cuda/12.8 cmake/3.31.0
module list 2>&1
g++ --version
nvcc --version
cmake --version
(cd "$RUN/source" && sha256sum -c SHA256SUMS --quiet)
# Freeze the previously qualified OpenCV install; do not modify the prior run.
DEPENDENCY=/scratch/cluster_scratch/hossainm7/rgb2gray-20261127T171357Z/tools/opencv
cp -a "$DEPENDENCY" "$RUN/tools/opencv"
printf '%s\n' "$DEPENDENCY" > "$RUN/opencv-origin.txt"
(cd "$RUN/tools/opencv" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN/opencv.sha256"
CONFIG=$(find "$RUN/tools/opencv" -name OpenCVConfig.cmake -print -quit)
[[ -n "$CONFIG" ]]
export LD_LIBRARY_PATH="$RUN/tools/opencv/lib64:$RUN/tools/opencv/lib:${LD_LIBRARY_PATH:-}"
cmake -S "$RUN/source/rgb2gray" -B "$RUN/build_rgb2gray" \
 -DCMAKE_BUILD_TYPE=Release -DGRAYSCALE_BUILD_CPU=ON -DGRAYSCALE_BUILD_CUDA=ON \
 -DGRAYSCALE_BUILD_MLX=OFF -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
 -DOpenCV_DIR="$(dirname "$CONFIG")"
cmake --build "$RUN/build_rgb2gray" --parallel "$SLURM_CPUS_PER_TASK"
sha256sum "$RUN/build_rgb2gray/batch_cpu" "$RUN/build_rgb2gray/batch_cuda" \
 "$RUN/build_rgb2gray/HW1_cpu" "$RUN/build_rgb2gray/HW1_cuda" > "$RUN/executables.sha256"
date -u +%FT%TZ
