#include "common.hpp"
#include <iomanip>
#include <iostream>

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
        const auto trials = argc > 2 ? demo::positive(argv[2], 10000) : 21;
        std::cout << "elements,trials,cpu_ms,verified\n" << std::fixed <<std::setprecision(9);
        for (auto n: ns) {
            std::vector<float> a(n), b(n), c(n);
            demo::init(a, b);
            for (int warmup=0; warmup<3; ++warmup) {
                vector_add(a.data(), b.data(), c.data(), n);
            }
            std::vector<double> timings;
            volatile float observed = 0.0f;
            for (std::size_t t=0; t<trials; ++t){
                // Change one input outside timing; observe output so work is not dead code.
                a[0] = static_cast<float>(t % 97);
                const auto start = demo::Clock::now();
                vector_add(a.data(), b.data(), c.data(), n);
                const auto stop = demo::Clock::now();
                observed = c[0];
                timings.push_back(demo::ms(start, stop));
            }
            (void)observed;
            demo::verify(a, b, c);
            std::cout << n << ',' << trials << ',' << demo::median(timings) << ",true\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
