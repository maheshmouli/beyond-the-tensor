# Beyond the Tensor

**From GPU architecture and CUDA programming to high-performance LLM inference engineering.**

Most machine learning frameworks abstract away the hardware and systems that execute our models. This repository is my attempt to understand what happens beneath those abstractions — how GPUs execute instructions, how data moves through memory, how kernels are optimized, and how modern inference engines serve large language models efficiently.

Beyond the Tensor is an ongoing weekly learning series where I explore these concepts through technical explanations, hands-on implementations, experiments, benchmarks, and visualizations. I share the learnings on LinkedIn, with this repository serving as the technical companion to the series.

## Getting started

Start with Week 01 and follow the installments in order. Each installment has its own documentation, source code, execution instructions, and references where applicable.

```bash
git clone https://github.com/maheshmouli/beyond-the-tensor.git
cd beyond-the-tensor
```

### GPU architecture & CUDA fundamentals

| Week | Topic | Status |
| :---: | --- | --- |
| 01 | [How does a GPU execute millions of threads with only thousands of CUDA cores?](01-gpu-architecture-and-parallelism/) | Published |
| 02 | Understanding the GPU execution hierarchy: Kernels, Grids, Blocks, Warps and Threads | Upcoming |
| 03 | What actually happens inside a Streaming Multiprocessor? | Planned |
| 04 | SIMD vs. SIMT: How GPUs execute instructions | Planned |
| 05 | Warp scheduling: How GPUs hide memory latency | Planned |
| 06 | Control divergence: The hidden cost of an `if-else` statement | Planned |
| 07 | From CPU to GPU: What happens when you launch a CUDA kernel? | Planned |
| 08 | Writing your first CUDA kernel: From thread indexing to parallel execution | Planned |

This index will grow as new installments are published. Additional experiments and deep dives may be added between weekly posts.

## Learning roadmap

The roadmap currently spans 110+ topics across 12 phases, progressing from fundamentals to advanced GPU kernel and inference engineering. It is intended to evolve as the field changes.

| Phase | Weeks | Focus |
| :---: | :---: | --- |
| 1 | 01–08 | GPU architecture and CUDA fundamentals |
| 2 | 09–18 | GPU memory architecture and data movement |
| 3 | 19–30 | CUDA programming and parallel algorithms |
| 4 | 31–37 | GPU profiling and performance engineering |
| 5 | 38–47 | Deep learning on GPUs |
| 6 | 48–55 | Transformer and LLM inference internals |
| 7 | 56–67 | Modern inference optimization |
| 8 | 68–77 | Inference engine architecture and scheduling |
| 9 | 78–86 | Multi-GPU and distributed inference |
| 10 | 87–96 | Advanced GPU kernel engineering |
| 11 | 97–104 | Production inference engineering |
| 12 | 105–110+ | Hands-on projects and research paper implementations |

Topics include warp scheduling, memory coalescing, occupancy, tiling, parallel reductions, Tensor Cores, FlashAttention, PagedAttention, KV-cache management, continuous batching, quantization, distributed inference, and inference performance optimization.

## Hands-on projects

Will updating soon

## Repository structure

Each weekly topic follows a consistent structure, with directories included as needed.

```text
beyond-the-tensor/
├── README.md
├── .gitignore
└── 01-gpu-architecture-and-parallelism/
    ├── README.md          # Technical explanation and run instructions
    ├── src/               # CUDA and C++ implementations
    ├── diagrams/          # Original technical illustrations
    ├── results/           # Raw benchmarks, charts and analysis
    ├── scripts/           # Benchmark and visualization utilities
    ├── references.md      # Technical references
    └── Makefile           # Optional build automation
```

Future installments will use the same numbered folder convention.

## Development environment

Requirements vary by installment. The initial CUDA experiments use:

- A CUDA-capable NVIDIA GPU and compatible driver.
- NVIDIA CUDA Toolkit (`nvcc`).
- A C++17-compatible host compiler (MSVC on Windows or GCC on Linux).
- Python 3 for optional analysis and visualization; Matplotlib for chart generation.
- GNU Make where applicable, or direct compiler commands.

CPU-only examples can be run independently without a CUDA-capable GPU. Follow each installment's README for the specific prerequisites, build commands, and benchmark instructions.

## Approach and benchmark standards

The focus of this series is to **understand, implement, measure, and explain** rather than simply use existing abstractions.

- Develop an understanding of the underlying architecture and algorithms.
- Implement concepts from scratch where it helps explain them.
- Verify correctness before comparing performance.
- Record hardware, software, workload sizes and timing methodology.
- Distinguish measured results from theoretical estimates.
- Document limitations and trade-offs instead of treating benchmark results as universal conclusions.

## Learning resources

Primary resources used throughout the series include:

- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- *Programming Massively Parallel Processors: A Hands-on Approach* (PMPP)
- Johns Hopkins University — GPU Programming Specialization
- Stanford CS149 — Parallel Computing
- MIT 6.5930 — Hardware Architecture for Deep Learning
- Original research papers, technical documentation and open-source implementations

Relevant references are documented within each installment.

## Feedback and contributions

Technical discussions, corrections and suggestions are welcome. If you find an issue or have an alternative implementation, feel free to open an issue or pull request. When sharing benchmark results, please include the hardware, software versions, workload and measurement methodology so the comparison can be reproduced.

## Author

**Mouli** · [GitHub](https://github.com/maheshmouli)

I'm building Beyond the Tensor to deepen my understanding of GPU programming, parallel computing, ML systems and high-performance inference engineering, and to share what I learn along the way.
