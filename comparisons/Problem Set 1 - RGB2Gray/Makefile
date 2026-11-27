.PHONY: all cpu cuda mlx clean

all: cpu

cpu:
	cmake -S . -B build/cpu $(CMAKE_ARGS)
	cmake --build build/cpu --target HW1_cpu

cuda:
	cmake -S . -B build/cuda -DGRAYSCALE_BUILD_CUDA=ON $(CMAKE_ARGS)
	cmake --build build/cuda --target HW1_cuda

mlx:
	cmake -S . -B build/mlx -DGRAYSCALE_BUILD_MLX=ON $(CMAKE_ARGS)
	cmake --build build/mlx

clean:
	rm -rf build/cpu build/cuda build/mlx
