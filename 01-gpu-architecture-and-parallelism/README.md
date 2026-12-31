# Week 01 — How does a GPU execute millions of threads with only thousands of CUDA cores?

A CUDA thread is a logical execution instance, not a physical core. This installment explores the distinction using a simple vector addition experiment and an indexing experiment.

## 1. CPU and GPU architecture

CPUs generally emphasize low-latency execution and performance on varied workloads. GPUs dedicate a greater share of hardware resources to arithmetic and aim for aggregate throughput across many threads. Both can execute work in parallel; the difference is their architectural emphasis, not serial versus parallel exclusivity.

![Conceptual CPU versus GPU architecture](diagrams/cpu_vs_gpu.png)

Matrix multiplication illustrates why this matters for AI. Two 1024 × 1024 matrices produce 1,048,576 output elements and require about 2.15 billion FLOPs under the usual 2MNK convention. Each output element depends on a row of A and a column of B, but different output elements can be computed independently. Real GPU matrix multiplication exploits tiling and reuse; this week starts with a simpler operation.

## 2. CUDA execution model

| Term | Meaning |
| --- | --- |
| Kernel | Device function launched to execute across multiple CUDA threads. |
| Thread | Logical instance of kernel execution, with its own indices and state. |
| Block | Group of threads able to cooperate through shared memory and block synchronization. |
| Grid | Collection of blocks in one kernel launch. |
| Warp | Group of 32 threads from the same block, scheduled for SIMT execution. |
| SM | Streaming Multiprocessor, a physical hardware unit containing execution resources and scheduling hardware. |

![From CUDA kernel launch to SMs and warp schedulers](diagrams/cuda_execution_model.png)

Blocks are assigned to SMs with available resources. An SM can support multiple resident blocks and warps, depending on architectural limits and kernel resource use. Warp schedulers select ready warps and issue instructions; as blocks finish, other blocks can become resident. No permanent one-to-one association exists between a logical CUDA thread and a CUDA core.

The figures show conceptual relationships, not actual hardware specifications or a guaranteed block placement.

## 3. Experiment A — vector addition

Given two float32 vectors, compute C[i] = A[i] + B[i]. The CPU implementation uses one software thread (compiler vectorization is allowed). The CUDA implementation uses one logical GPU thread per output element:

```cpp
__global__ void vector_add(const float* a, const float* b,
                           float* c, std::size_t n) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
```

For N = 1,048,576, a launch with 256 threads per block creates 4,096 blocks and 32,768 logical warps. The hardware can execute only a finite set of resident warps at a time. The boundary condition prevents out-of-range access when N is not divisible by the block size.

## 4. Experiment B — thread indexing

`thread_indexing.cu` logs each thread's block, local thread index, global thread index, warp index within its block, lane, and whether the thread corresponds to an input element. Records are collected in device memory and printed in index order on the host; the output order is **not** GPU scheduling order.

Formulas for a 1-D launch:

- blocks = ceil(N / threads_per_block)
- launched threads = blocks × threads_per_block
- global index = blockIdx.x × blockDim.x + threadIdx.x
- warps per block = ceil(threads_per_block / 32)
- warp within block = threadIdx.x / 32 (integer division)
- lane = threadIdx.x % 32
- threads outside data range = launched threads − N

The default N=73, threads/block=40 intentionally exhibits both seven launched threads outside the data range and partially populated warps. Unused lanes are not extra threads. This experiment demonstrates the logical grouping; it does not observe physical warp-issue ordering or SM placement.

## 5. How to execute locally

### Prerequisites

- CUDA-capable NVIDIA GPU and working driver.
- Installed CUDA Toolkit (`nvcc`).
- C++17 host compiler supported by the installed toolkit.
- GNU Make for the convenient build commands (or use the direct commands below).
- Python 3 for optional merging of benchmark CSVs; Matplotlib only if regenerating diagrams.

From the repository root:

```bash
cd 01-gpu-architecture-and-parallelism
nvidia-smi
nvcc --version
g++ --version
make cpu
make gpu
```

If necessary, select the GPU's architecture explicitly (the example below targets compute capability 8.0, such as an A100; replace it with the correct value for your GPU):

```bash
make clean
make gpu CUDA_ARCH=sm_80
make cpu
```

Without Make (Linux/WSL):

```bash
mkdir -p build
g++ -O3 -std=c++17 src/cpu_vector_add.cpp -o build/cpu_vector_add
nvcc -O3 -std=c++17 src/gpu_vector_add.cu -o build/gpu_vector_add
nvcc -O3 -std=c++17 src/thread_indexing.cu -o build/thread_indexing
```

For native Windows, use a Visual Studio Developer Command Prompt with the Toolkit on PATH, `mkdir build`, and compile the CPU example with `cl /O2 /std:c++17 /EHsc src\cpu_vector_add.cpp /Fe:build\cpu_vector_add.exe`; compile both CUDA files using `nvcc -O3 -std=c++17` and `-o build\<program>.exe`. Adapt the commands below to Windows paths. CUDA GPU execution requires a supported NVIDIA device; installing the Toolkit alone does not provide one.

### Run the benchmarks

```bash
./build/cpu_vector_add > results/cpu_local.csv
./build/gpu_vector_add > results/gpu_local.csv 2> results/gpu_environment.txt
./build/thread_indexing > results/thread_indexing_local.csv
python3 scripts/compare.py results/cpu_local.csv results/gpu_local.csv > results/comparison_local.md
```

For the default indexing run, compare the device output against the analytical CSV:

```bash
diff -u <(tr -d '\r' < results/thread_indexing_expected.csv) results/thread_indexing_local.csv
```

Save your local CPU, compiler and GPU environment alongside the results (for example, `lscpu`, `g++ --version`, `nvcc --version`, and `nvidia-smi`).

Both benchmarks default to sizes 1,024; 16,384; 65,536; 1,048,576; and 16,777,216, with three warm-ups and 21 measured trials per size. The GPU benchmark defaults to 256 threads/block.

To run a smaller or non-divisible workload:

```bash
./build/cpu_vector_add 1000 21
./build/gpu_vector_add 256 1000 21
./build/thread_indexing 73 40
```

To explore launch configurations on the same workload:

```bash
for t in 64 128 256 512 1024; do
  ./build/gpu_vector_add "$t" 1048576 21 > "results/block_${t}.csv"
done
```

Use only block sizes supported by your device and kernel. Each CSV has its own header; do not concatenate headers into a data file.

For a correctness/memory check with the CUDA Toolkit's Compute Sanitizer (if installed):

```bash
compute-sanitizer --tool memcheck ./build/gpu_vector_add 256 1000 3
compute-sanitizer --tool memcheck ./build/thread_indexing 73 40
```

## 6. Results and interpretation
### 6.1 Hardware Configuration

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 9 5900HX |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU |
| Streaming Multiprocessors | 40 |
| GPU Memory | 8 GB |
| Compute Capability | 8.6 |
| CUDA Toolkit | 12.4 |
| Timed Iterations | 21 |

### 6.2 CPU vs. GPU Benchmark

| Vector Size | CPU (ms) | GPU Kernel (ms) | GPU Including Transfers (ms) | Kernel Speedup |
|---:|---:|---:|---:|---:|
| 1,024 | 0.000200 | 0.022528 | 0.058400 | 0.009x |
| 16,384 | 0.004900 | 0.030720 | 0.127000 | 0.16x |
| 65,536 | 0.026700 | 0.034816 | 0.419000 | 0.77x |
| 1,048,576 | 0.505300 | 0.052224 | 3.005400 | 9.68x |
| 16,777,216 | 12.658200 | 0.577536 | 33.561500 | 21.92x |

![CPU vs GPU Execution Time](results/cpu_gpu_latency.png)

![GPU Speedup](results/cpu_gpu_speedup.png)

### 6.3 Impact of Thread Block Size

Fixed workload: 1,048,576 elements.

| Threads per Block | Blocks | Total Warps | Kernel Time (µs) | Transfer-Inclusive Time (ms) |
|---:|---:|---:|---:|---:|
| 64 | 16,384 | 32,768 | 49.152 | 2.9891 |
| 128 | 8,192 | 32,768 | 52.224 | 4.1293 |
| 256 | 4,096 | 32,768 | 51.200 | 2.4657 |
| 512 | 2,048 | 32,768 | 51.200 | 2.5090 |
| 1024 | 1,024 | 32,768 | 60.416 | 2.7132 |

![Thread Block Size Comparison](results/block_size_sweep.png)

### 6.4 Key Findings

- The GPU achieved a 21.92x kernel-only speedup over
  the single-threaded CPU baseline at the largest
  tested workload.

- The GPU kernel first outperformed the CPU at
  1,048,576 elements among the tested input sizes.

- Host-device data transfers outweighed the GPU
  computational advantage across all tested workloads.

- Different block configurations produced different
  execution times despite launching the same total
  number of logical threads and warps.

- 64 threads per block produced the lowest observed
  kernel execution time, while 256 threads per block
  produced the lowest transfer-inclusive execution time.

- Increasing the number of threads per block does
  not necessarily improve GPU performance.

### 6.5 Benchmark Limitations

- The CPU baseline uses one software thread, rather
  than all eight physical CPU cores.
- GPU kernel timing excludes host-device transfers.
- Transfer-inclusive timing excludes allocations
  and initialization.
- Results are hardware- and workload-dependent.
- Additional profiling and repeated experiments
  are required to establish optimal block sizes
  and explain occupancy-related performance differences.

### 6.6 Detailed Results

The complete benchmark methodology, analysis,
raw measurements and hardware specifications
are available below.

- [Detailed Benchmark Analysis](results/benchmark_results.md)
- [CPU Measurements](results/cpu_local.csv)
- [GPU Measurements](results/gpu_local.csv)
- [Hardware Information](results/hardware_info.txt)
- [CPU vs GPU Comparison](results/comparison_local.md)

## 7. Repository files

- `src/` — CPU baseline, CUDA vector addition, thread indexing and shared utilities.
- `diagrams/` — PNGs for LinkedIn, editable SVGs, and a Matplotlib regeneration script.
- `results/` — actual CPU example, environment, and results report.
- `scripts/compare.py` — combines measured CSVs into a Markdown comparison.
- [references.md](references.md) — source documentation and further reading.

## Next week

Understanding the GPU execution hierarchy: kernels, grids, blocks, warps and threads.
