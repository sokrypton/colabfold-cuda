// g++ -O1 -std=c++17 dev/probes/matrixjson.cpp -o /tmp/matrixjson && /tmp/matrixjson
#include "../../af3/src/matrixjson.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>

static void reference(std::string& j, const std::vector<float>& m, int n) {
  j += "[";
  for (int i = 0; i < n; ++i) {
    j += i ? ",\n  [" : "[";
    for (int k = 0; k < n; ++k) {
      if (k) j += ", ";
      char b[64];
      auto r = std::to_chars(b, b + sizeof b, m[(size_t)i * n + k], std::chars_format::fixed, 2);
      j.append(b, r.ptr);
    }
    j += "]";
  }
  j += "]";
}

int main() {
  std::mt19937 gen(100);
  for (int n : {0, 1, 261, 522, 1044, 1400}) {
    std::vector<float> m((size_t)n * n);
    for (auto& v : m) v = std::uniform_real_distribution<float>(0, 32)(gen);
    if (m.size() >= 30010) {
      // Probe the nearest float and its two neighbors around every rounding boundary.
      for (int i = 0; i < 10000; ++i) {
        float v = (float)((i + 0.5) / 100);
        m[3*i] = v;
        m[3*i+1] = std::nextafter(v, 0.f);
        m[3*i+2] = std::nextafter(v, 101.f);
      }
      size_t k = 30000;
      for (float v : {-0.f, 0.f, -1.f, 100.f, INFINITY, -INFINITY, NAN,
                      std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()})
        m[k++] = v;
    }
    std::string expected;
    reference(expected, m, n);
    std::printf("n=%d bytes=%zu", n, expected.size());
    for (auto fn : {reference, matrixjson::append}) {
      std::vector<double> times;
      std::string j;
      j.reserve(expected.size());
      for (int k = 0; k < 7; ++k) {
        j.clear();
        auto start = std::chrono::steady_clock::now();
        fn(j, m, n);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        if (j != expected) { std::fprintf(stderr, "mismatch at n=%d\n", n); return 1; }
      }
      std::sort(times.begin(), times.end());
      std::printf(" %.3f ms", times[3]);
    }
    std::puts(" matched");
  }
}
