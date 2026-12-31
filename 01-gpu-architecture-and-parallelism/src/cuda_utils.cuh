#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

inline void check_cuda(cudaError_t status, const char* expr, const char* file, int line) {
    if (status != cudaSuccess){
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line)
            + " " + expr + ": " + cudaGetErrorString(status));
    }
}
#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

template <typename T> class DeviceBuffer {
    public:
        explicit DeviceBuffer(std::size_t count) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count*sizeof(T)));
        }
        ~DeviceBuffer() {
            if (ptr_) (void)cudaFree(ptr_);
        }
        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;
        T* get() const { return ptr_; }
    private:
        T* ptr_ = nullptr;
};

class Event {
    public:
        Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
        ~Event() { (void)cudaEventDestroy(event_); }
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;
        cudaEvent_t get() const { return event_;}
    private:
        cudaEvent_t event_ = nullptr;
};