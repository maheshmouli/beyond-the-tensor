#pragma once
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace demo {
    using Clock = std::chrono::steady_clock;
    inline const std::vector<std::size_t> sizes{1024, 16384, 65536, 1048576, 16777216};
    inline std::size_t positive(const char* s, std::size_t max) {
        std::string v(s);
        if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("expected a positive integer");
        auto n = std::stoull(v);
        if (n == 0 || n > max) throw std::out_of_range("argument out of range");
        return static_cast<std::size_t>(n);
    }
    inline std::size_t ceil_div(std::size_t n, std::size_t d){
        return n / d + (n % d != 0);
    }
    inline double ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    inline double median(std::vector<double> samples) {
        if (samples.empty()) throw std::invalid_argument("no samples");
        std::sort(samples.begin(), samples.end());
        auto m = samples.size() / 2;
        return samples.size() % 2 ? samples[m] : (samples[m-1] + samples[m]) / 2;
    }
    inline void init(std::vector<float>& a, std::vector<float>& b) {
        for (std::size_t i = 0; i < a.size(); ++i){
            a[i] = static_cast<float>(i % 97);
            b[i] = static_cast<float>(i % 53);
        }
    }
    inline void verify(const std::vector<float>& a, const std::vector<float>& b,
                       const std::vector<float>& c) {
        for (std::size_t i = 0; i < a.size(); ++i)
            if (c[i] != a[i] + b[i])
                throw std::runtime_error("incorrect result at index " + std::to_string(i));
    }
}