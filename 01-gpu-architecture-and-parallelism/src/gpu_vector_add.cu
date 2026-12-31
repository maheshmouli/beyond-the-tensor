#include "common.hpp"
#include "cuda_utils.cuh"
#include <iostream>
#include <iomanip>

// Once logical thread computes at most one output element
__global__ void vector_add(const float* a, const float* b, float* c, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i< n) c[i] = a[i] + b[i];
}

int main(int argc, char** argv) {
    try {
        if (argc > 4)
            throw std::runtime_error("usage: gpu_vector_add [threads_per_block] [N] [trials]");
        const auto block = argc > 1 ? demo::positive(argv[1], 1024) : 256;
        const auto ns = argc > 2 ? std::vector<std::size_t>{demo::positive(argv[2],1u<<26)} : demo::sizes;
        const auto trials = argc > 3 ? demo::positive(argv[3], 10000) : 21;
        int device=-1, driver=0, runtime=0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        CUDA_CHECK(cudaDriverGetVersion(&driver));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, vector_add));
        if (block > static_cast<std::size_t>(prop.maxThreadsPerBlock) || 
            block > static_cast<std::size_t>(prop.maxThreadsDim[0]) ||
            block > static_cast<std::size_t>(attr.maxThreadsPerBlock))
            throw std::invalid_argument("block size exceeds GPU or kernel limit");

        std::cerr << "GPU: " << prop.name << "\nSMs: " << prop.multiProcessorCount
                  << "\nWarp size: " << prop.warpSize << "\n Compute capability: "
                  << prop.major << '.' << prop.minor << "\nCUDA driver/runtime: "
                  << driver << '/' << runtime << '\n';
        std::cout << "elements,trials,threads_per_block,blocks,launched_threads,wraps_per_block,total_wraps,extra_threads,gpu_kernel_ms,gpu_e2e_ms,verified\n"
                  << std::fixed << std::setprecision(9);
        
        for (auto n : ns) {
            const auto blocks = demo::ceil_div(n, block);
            if (blocks > static_cast<std::size_t>(prop.maxGridSize[0]))
                throw std::invalid_argument("grid size exceeds device limit");
            const auto warps = demo::ceil_div(block, static_cast<std::size_t>(prop.warpSize));
            const auto bytes = n * sizeof(float);
            std::vector<float> a(n), b(n), c(n);
            demo::init(a, b);
            DeviceBuffer<float> da(n), db(n), dc(n);
            Event start, stop;
            const auto launch = [&] {
                vector_add<<<static_cast<unsigned>(blocks),static_cast<unsigned>(block)>>>
                    (da.get(), db.get(), dc.get(), n);
                CUDA_CHECK(cudaGetLastError());
            };
            const auto upload = [&] {
                CUDA_CHECK(cudaMemcpy(da.get(), a.data(), bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(db.get(), b.data(), bytes, cudaMemcpyHostToDevice));
            };
            const auto download = [&] {
                CUDA_CHECK(cudaMemcpy(c.data(), dc.get(), bytes, cudaMemcpyDeviceToHost));
            };

            // Warm up both transfer and kernel paths; no allocation during samples.
            for (int i = 0; i<3; ++i) { upload(); launch(); download(); }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> kernel_times, e2e_times;
            for (std::size_t t=0; t<trials; ++t) {
                CUDA_CHECK(cudaEventRecord(start.get()));
                launch();
                CUDA_CHECK(cudaEventRecord(stop.get()));
                CUDA_CHECK(cudaEventSynchronize(stop.get()));
                float elapsed=0;
                CUDA_CHECK(cudaEventElapsedTime(&elapsed, start.get(), stop.get()));
                kernel_times.push_back(elapsed);
            }
            download();
            demo::verify(a, b, c); // Verify kernel-only path

            for (std::size_t t=0; t<trials; ++t){
                a[0] = static_cast<float>(t % 97);
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto begin=demo::Clock::now();
                upload(); launch(); download();
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto end=demo::Clock::now();
                e2e_times.push_back(demo::ms(begin, end));
            }
            demo::verify(a, b, c); // Verify transfer-inclusive path
            std::cout << n << ',' << trials << ',' << block << ',' << blocks << ','
                      << blocks*block << ',' << warps << ',' << blocks*warps << ','
                      << blocks*block - n << ',' << demo::median(kernel_times) << ','
                      << demo::median(e2e_times) << ",true\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; 
        return 1;
    }
}