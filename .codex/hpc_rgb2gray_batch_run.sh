#!/bin/bash -l
set -euo pipefail
RUN=${1:?absolute run required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-batch-* ]] || exit 2
cd "$RUN"
exec > >(tee "$RUN/logs/batch.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/batch.exit"; exit "$rc"' EXIT
module load gcc/14.3.0 cuda/12.8 cmake/3.31.0
module list 2>&1
export LD_LIBRARY_PATH="$RUN/tools/opencv/lib64:$RUN/tools/opencv/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CTEST_PARALLEL_LEVEL=1
(cd "$RUN/source" && sha256sum -c SHA256SUMS --quiet)
sha256sum -c "$RUN/executables.sha256"
nvidia-smi
ctest --test-dir "$RUN/build_rgb2gray" --output-on-failure | tee "$RUN/logs/correctness.log"
python3 "$RUN/source/rgb2gray/tests/run_hpc_batch_benchmarks.py" \
 --build "$RUN/build_rgb2gray" --input "$RUN/source/rgb2gray/data/cinque_terre_small.jpg" \
 --output "$RUN/metrics"
cp "$RUN/build_rgb2gray/CMakeCache.txt" "$RUN/metrics/CMakeCache.txt"
date -u +%FT%TZ
