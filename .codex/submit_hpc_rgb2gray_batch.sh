#!/bin/bash
set -euo pipefail
RUN=${1:?absolute run required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-batch-* ]] || exit 2
mkdir -p "$RUN/logs"
cd "$RUN"
# Small coursework build reuses a frozen OpenCV install; eight build CPUs suffice.
BUILD=$(sbatch --parsable --partition=norm --nodes=1 --ntasks=1 --cpus-per-task=8 \
 --mem=8G --time=00:10:00 --chdir="$RUN" --output="$RUN/logs/build-%j.out" \
 --error="$RUN/logs/build-%j.err" --job-name=rgb-batch-build "$RUN/source/.codex/hpc_rgb2gray_batch_build.sh" "$RUN")
printf 'build_job=%s\n' "$BUILD" | tee "$RUN/jobs.txt"
# Serial CPU reference and GPU launch thread; do not reserve unused CPU cores.
BATCH=$(sbatch --parsable --partition=gpu --gres=gpu:l40s:1 --nodes=1 --ntasks=1 \
 --cpus-per-task=1 --mem=8G --time=00:10:00 --dependency="afterok:${BUILD%%;*}" \
 --kill-on-invalid-dep=yes --chdir="$RUN" --output="$RUN/logs/batch-%j.out" \
 --error="$RUN/logs/batch-%j.err" --job-name=rgb-batch-throughput "$RUN/source/.codex/hpc_rgb2gray_batch_run.sh" "$RUN")
printf 'batch_job=%s\n' "$BATCH" | tee -a "$RUN/jobs.txt"
