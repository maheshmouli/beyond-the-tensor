# References — Week 01

Official sources checked for this installment. Diagrams are original conceptual illustrations; colors, counts and relative areas do not represent a particular chip.

1. [NVIDIA CUDA Programming Guide — Introduction (CUDA 13.5 archive)](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/01-introduction/introduction.html) — §1.1.2, architectural emphasis on throughput, latency, data processing, caching and control.
2. [NVIDIA CUDA Programming Guide — Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) — kernels, thread hierarchy and warp grouping. It explains that warps contain 32 threads and the final warp can have unused lanes.
3. [NVIDIA CUDA Programming Guide — Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) — hardware multithreading, resident warp context, scheduling and resource constraints.
4. [NVIDIA CUDA C++ Best Practices Guide — Performance Metrics](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) — §9.1, CPU wall-clock timing, synchronization, and CUDA event timing.
5. [NVIDIA Deep Learning Performance — Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/) — output dot products, conventional 2MNK FLOP count, tiling and memory considerations.
6. [Intel — Comparing CPUs, GPUs, and FPGAs for oneAPI Workloads](https://www.intel.com/content/www/us/en/developer/articles/technical/comparing-cpus-gpus-and-fpgas-for-oneapi.html) — CPU and GPU design trade-offs, instruction-level parallelism and throughput.

## Further reading

- *Programming Massively Parallel Processors: A Hands-on Approach*, 5th edition — programming model and GPU compute architecture chapters.
- Johns Hopkins University, GPU Programming Specialization — course material on CUDA programming and hardware/software fundamentals.
