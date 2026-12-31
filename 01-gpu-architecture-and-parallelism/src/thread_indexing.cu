#include "common.hpp"
#include "cuda_utils.cuh"
#include <iostream>

struct ThreadInfo {
    unsigned block, thread, block_size, grid_size, warp_in_block, lane;
    unsigned global_index, valid;
};
__global__ void inspect(ThreadInfo* records, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Storage is sized for every launched thread, even those beyond n.
    records[i] = {blockIdx.x, threadIdx.x, blockDim.x, gridDim.x, 
                  threadIdx.x / warpSize, threadIdx.x % warpSize, i, i < n};    
}

int main(int argc, char** argv) {
    try {
        if (argc > 3) throw std::invalid_argument("usage: thread_indexing [N] [threads_per_block]");
        const auto n = argc > 1 ? demo::positive(argv[1], 4096) : 73;
        const auto threads = argc > 2 ? demo::positive(argv[2], 1024) : 40;
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, device));
        cudaFuncAttributes attrs{};
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, inspect));
        if (threads > static_cast<std::size_t>(p.maxThreadsPerBlock) ||
            threads > static_cast<std::size_t>(p.maxThreadsDim[0]) ||
            threads > static_cast<std::size_t>(attrs.maxThreadsPerBlock))
            throw std::invalid_argument("unsupported block size");
        auto blocks = demo::ceil_div(n, threads);
        if (blocks > static_cast<std::size_t>(p.maxGridSize[0]))
            throw std::invalid_argument("unsupported grid size");
        auto total=blocks*threads;
        auto w=static_cast<std::size_t>(p.warpSize);
        auto wpb=demo::ceil_div(threads, w);
        DeviceBuffer<ThreadInfo> d(total);
        inspect<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads)>>>(d.get(), static_cast<unsigned>(n));
        CUDA_CHECK(cudaGetLastError());
        std::vector<ThreadInfo> rows(total);
        CUDA_CHECK(cudaMemcpy(rows.data(), d.get(), total*sizeof(ThreadInfo), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cerr << "GPU: " << p.name << " | N = " << n << " | blocks = " << blocks
                  << " | threads/block = " << threads << " | launched = " << total
                  << " | extra = " << total - n << " | warp slots = " << blocks*wpb
                  << " | unused lanes = " << blocks*(wpb*w - threads) << '\n';
        std::cout << "block,thread,block_dim,grid_dim,warp_in_block,lane,global_index,valid\n";
        for (std::size_t i = 0; i < total; ++i) {
            const auto& r = rows[i];
            if (r.global_index != i || r.block != i/threads || r.thread != i%threads ||
                r.block_size != threads || r.grid_size != blocks ||
                r.warp_in_block != (i%threads)/w || r.lane != (i%threads)%w || 
                r.valid != (i < n)) throw std::runtime_error("index validation failed");
            std::cout << r.block << ',' << r.thread << ',' << r.block_size << ','
                      << r.grid_size << ',' << r.warp_in_block << ',' << r.lane
                      << ',' << r.global_index << ',' << r.valid << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}