#!/bin/bash -l
set -euo pipefail
RUN=${1:?absolute run directory required}
[[ "$RUN" == /scratch/cluster_scratch/hossainm7/rgb2gray-* ]] || exit 2
cd "$RUN"
exec > >(tee "$RUN/logs/build.log") 2>&1
mkdir "$RUN/source-build.lock"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/build.exit"; rm -rf "$RUN/source-build.lock"; exit "$rc"' EXIT
printf '%s\n' "job=$SLURM_JOB_ID host=$(hostname) run=$RUN" > "$RUN/source-build.lock/owner"
module load gcc/14.3.0 cuda/12.8 cmake/3.31.0
module list 2>&1
g++ --version
nvcc --version
cmake --version
(cd "$RUN/source" && sha256sum -c SHA256SUMS --quiet)
sha256sum "$RUN/tools/opencv-4.10.0.tar.gz"
tar -xzf "$RUN/tools/opencv-4.10.0.tar.gz" -C "$RUN/tools"
cmake -S "$RUN/tools/opencv-4.10.0" -B "$RUN/build_opencv" \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$RUN/tools/opencv" \
 -DBUILD_LIST=core,imgproc,imgcodecs,highgui -DBUILD_SHARED_LIBS=ON \
 -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
 -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
 -DWITH_CUDA=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF \
 -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF \
 -DOPENCV_GENERATE_PKGCONFIG=ON -DCPU_BASELINE=SSE3 -DCPU_DISPATCH=
cmake --build "$RUN/build_opencv" --parallel "$SLURM_CPUS_PER_TASK"
cmake --install "$RUN/build_opencv"
CONFIG=$(find "$RUN/tools/opencv" -name OpenCVConfig.cmake -print -quit)
[[ -n "$CONFIG" ]]
export PKG_CONFIG_PATH="$RUN/tools/opencv/lib64/pkgconfig:$RUN/tools/opencv/lib/pkgconfig"
export LD_LIBRARY_PATH="$RUN/tools/opencv/lib64:$RUN/tools/opencv/lib:${LD_LIBRARY_PATH:-}"
cmake -S "$RUN/source/rgb2gray" -B "$RUN/build_rgb2gray" \
 -DCMAKE_BUILD_TYPE=Release -DGRAYSCALE_BUILD_CPU=ON -DGRAYSCALE_BUILD_CUDA=ON \
 -DGRAYSCALE_BUILD_MLX=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DOpenCV_DIR="$(dirname "$CONFIG")"
cmake --build "$RUN/build_rgb2gray" --parallel "$SLURM_CPUS_PER_TASK"
read -ra FLAGS <<< "$(pkg-config --cflags --libs opencv4)"
g++ -std=c++11 "$RUN/source/.codex/hpc_rgb2gray_compare.cpp" "${FLAGS[@]}" -o "$RUN/build_rgb2gray/compare_outputs"
sha256sum "$RUN/build_rgb2gray/HW1_cpu" "$RUN/build_rgb2gray/HW1_cuda" \
 "$RUN/build_rgb2gray/compare_outputs" > "$RUN/executables.sha256"
date -u +%FT%TZ
