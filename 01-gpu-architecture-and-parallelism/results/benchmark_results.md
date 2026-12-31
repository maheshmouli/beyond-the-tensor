# Week 01 — Local benchmark results

**Beyond the Tensor** · FP32 vector addition and CUDA launch configuration

Measured on December 30, 2026, on the author's Windows workstation. All fifteen measured rows across the CPU, GPU workload and GPU launch-configuration sweeps report correctness verification. Raw results are included below; no simulated GPU timings are used.

## Hardware and software

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen 9 5900HX, 8 cores / 16 logical processors |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU |
| GPU SMs / warp size | 40 / 32 |
| Compute capability | 8.6 |
| VRAM | 8192 MiB |
| OS / GPU driver model | Windows / WDDM |
| NVIDIA driver | 566.07 |
| CUDA Toolkit | 12.4.99 |
| Driver API capability / runtime | 12.7 / 12.4 |
| Host compiler | MSVC 19.42.34435, x64 |

Hardware and compiler details: [hardware_info.txt](hardware_info.txt), [gpu_environment.txt](gpu_environment.txt). The power and temperature snapshot is not a record of conditions throughout the benchmark.

## Method

The benchmark uses an optimized single-software-thread CPU loop (compiler SIMD vectorization is possible), and a CUDA kernel with one logical thread per element. It adds two float32 vectors, verifies correctness, and reports the median of 21 trials. The companion implementation warms up three times and excludes allocation, initialization and verification from timing. GPU kernel timing uses CUDA events with data already on the device. Transfer-inclusive timing includes two H2D copies, kernel launch, one D2H copy and completion synchronization with preallocated pageable host buffers. This is not full application startup latency. The submitted measurements do not establish the exact compiler flags or whether source code was modified locally; the timing method refers to the supplied companion implementation.

## CPU vs. GPU

| Elements | CPU (ms) | GPU kernel (ms) | GPU transfer-inclusive (ms) | Kernel speedup | Transfer-inclusive speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.000200 | 0.022528 | 0.058400 | 0.009x | 0.003x |
| 16,384 | 0.004900 | 0.030720 | 0.127000 | 0.160x | 0.039x |
| 65,536 | 0.026700 | 0.034816 | 0.419000 | 0.767x | 0.064x |
| 1,048,576 | 0.505300 | 0.052224 | 3.005400 | 9.676x | 0.168x |
| 16,777,216 | 12.658200 | 0.577536 | 33.561500 | 21.918x | 0.377x |

![CPU and GPU latency](cpu_gpu_latency.png)

![Speedup relative to CPU](cpu_gpu_speedup.png)

- The first sampled size with a GPU kernel advantage is 1,048,576 elements (9.68x); the comparison changes sign between 65,536 and 1,048,576 on the sampled workload curve. The exact crossover is not measured.
- At 16,777,216 elements, the GPU kernel median is 0.577536 ms versus 12.6582 ms for CPU: **21.92x kernel-only speedup**. The transfer-inclusive GPU path is 33.5615 ms, **2.65x the CPU latency** (0.377x speedup).
- The CPU baseline wins all five transfer-inclusive comparisons.
- The gap between the two GPU timing scopes reflects extra work and overhead, not an independently measured PCIe transfer duration. Medians of different timing distributions cannot be decomposed exactly by subtraction.
- A GPU can be efficient on sufficiently parallel, resident workloads while unnecessary host/device round trips erase the advantage.

## Why this happens

Vector addition performs one useful addition per output, with two float32 inputs and one float32 output (12 requested data bytes per element). Its low arithmetic intensity makes data movement important. For small workloads, fixed costs and timing overhead can dominate. Larger workloads expose more parallelism. To improve end-to-end performance in a longer GPU pipeline, keep intermediate data on the device where possible; pinned host buffers and asynchronous overlapping transfers are useful experiments, not measured improvements in this run.

## Block-size sweep

Fixed input: 1,048,576 elements, 21 trials per configuration.

| Threads/block | Blocks | Warps/block | Total logical warps | Kernel (µs) | Transfer-inclusive (ms) |
|---:|---:|---:|---:|---:|---:|
| 64 | 16,384 | 2 | 32,768 | 49.152 | 2.9891 |
| 128 | 8,192 | 4 | 32,768 | 52.224 | 4.1293 |
| 256 | 4,096 | 8 | 32,768 | 51.200 | 2.4657 |
| 512 | 2,048 | 16 | 32,768 | 51.200 | 2.5090 |
| 1,024 | 1,024 | 32 | 32,768 | 60.416 | 2.7132 |

![Block size sweep](block_size_sweep.png)

- 64 threads/block has the lowest observed kernel-event median (49.152 µs), about 4% lower latency than 256 or 512 threads/block.
- 256 threads/block has the lowest transfer-inclusive median (2.4657 ms) in this separate sweep.
- 1024 threads/block has the highest observed kernel-event median (60.416 µs), about 22.9% higher than the 64-thread setting.
- The 256-thread measurement in the workload sweep was 52.224 µs and 3.0054 ms, versus 51.200 µs and 2.4657 ms in the independent block-size sweep. Run-to-run variability is evident. Without individual trial timings or repeats we cannot establish a statistically significant winner or attribute the differences to a particular occupancy mechanism.
- All configurations launch 1,048,576 logical threads and 32,768 warps. They differ in the number of blocks and warps per block. Total logical warps are not the number of simultaneously resident warps. Resource use and scheduling may affect performance, but neither achieved occupancy nor SM assignment was measured.

## Limitations and next experiments

1. CPU baseline is single-threaded; this does not compare the GPU to the full eight-core CPU.
2. CUDA events report elapsed device timeline between events, not necessarily isolated arithmetic time. Small timings may be sensitive to event overhead, scheduling and submission gaps on WDDM. No profiler trace or per-trial spread was supplied.
3. Repeat the sweep across multiple runs, vary order, record median and dispersion, and inspect with Nsight Systems/Compute before making stronger claims.
4. Measure H2D and D2H separately; compare pageable vs. pinned host buffers and persistent device memory.
5. Probe finer sizes between 65,536 and 1,048,576 elements to locate the crossover under the same conditions.
6. Thread indexing output was not supplied in this batch. The theoretical launch counts were validated from CSV fields; the indexing CSV itself was not checked.

## Raw data and reproducibility

- [CPU](cpu_local.csv) and [GPU](gpu_local.csv) workload sweeps.
- Block-size sweep: [64](block_64.csv), [128](block_128.csv), [256](block_256.csv), [512](block_512.csv), [1024](block_1024.csv).
- [Regenerated comparison](comparison_local.md), calculated directly from the numeric CSVs (ASCII multiplier notation prevents the original Windows encoding issue).
- [Chart generator](generate_benchmark_charts.py) (requires Matplotlib; run `python results/generate_benchmark_charts.py` from the weekly folder).
- The raw GPU CSV field names `wraps_per_block` and `total_wraps` are user-supplied; the correct technical term is **warp**. Raw CSVs are preserved.

## References

- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) — timing and host/device transfer optimizations.
- [NVIDIA CUDA Programming Guide — Hardware Multithreading](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) — warps, resource constraints and scheduling.
