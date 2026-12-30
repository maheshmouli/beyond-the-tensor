CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
NVCCFLAGS ?= -O3 -std=c++17
# Optional: make gpu CUDA_ARCH=sm_80 (choose your GPU's compute capability).
CUDA_ARCH ?=
ARCH_FLAG = $(if $(CUDA_ARCH),-arch=$(CUDA_ARCH),)
.PHONY: all cpu gpu clean
all: cpu gpu
cpu: build/cpu_vector_add
gpu: build/gpu_vector_add build/thread_indexing
build:
	mkdir -p build
build/cpu_vector_add: src/cpu_vector_add.cpp src/common.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/gpu_vector_add: src/gpu_vector_add.cu src/common.hpp src/cuda_utils.cuh | build
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAG) $< -o $@
build/thread_indexing: src/thread_indexing.cu src/common.hpp src/cuda_utils.cuh | build
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAG) $< -o $@
clean:
	rm -rf build
