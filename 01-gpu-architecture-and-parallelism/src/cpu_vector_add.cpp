#include "common.hpp"
#include <iomanip>

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif

void vector_add(const float* a, const float* b, float* c, std::size_t n) {
    for (std::size_t i=0; i < n; ++i){
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char** argv) {
    try {
        if (argc > 3) throw std::invalid_argument("usage: cpu_vector_add [N] [trials]");
        const auto ns = argc > 1 ? std::vector<std::size_t>{demo::positive(argv[1], 1u<<26)} : demo::sizes;
        const auto trails = 
    }
}
