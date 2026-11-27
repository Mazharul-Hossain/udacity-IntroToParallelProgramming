#!/bin/bash
set -euo pipefail
RUN=${1:?absolute run directory required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-* ]] || exit 2
mkdir -p "$RUN/logs"
cd "$RUN"
BUILD=$(sbatch --parsable --partition=norm --nodes=1 --ntasks=1 --cpus-per-task=36 \
 --mem=48G --time=00:30:00 --chdir="$RUN" --output="$RUN/logs/build-%j.out" \
 --error="$RUN/logs/build-%j.err" --job-name=rgb2gray-build "$RUN/source/.codex/hpc_rgb2gray_build.sh" "$RUN")
printf 'build_job=%s\n' "$BUILD" | tee "$RUN/jobs.txt"
COMPARE=$(sbatch --parsable --partition=gpu --gres=gpu:l40s:1 --nodes=1 --ntasks=1 \
 --cpus-per-task=4 --mem=8G --time=00:05:00 --dependency="afterok:${BUILD%%;*}" \
 --kill-on-invalid-dep=yes --chdir="$RUN" --output="$RUN/logs/compare-%j.out" \
 --error="$RUN/logs/compare-%j.err" --job-name=rgb2gray-cpu-cuda "$RUN/source/.codex/hpc_rgb2gray_run.sh" "$RUN")
printf 'comparison_job=%s\n' "$COMPARE" | tee -a "$RUN/jobs.txt"
