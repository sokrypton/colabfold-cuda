// Full Hopper 128-tile selector, using synthetic cached bias metadata and zero Q/K.
// nvcc -std=c++17 -arch=sm_90a -Iaf3 -O3 --use_fast_math --default-stream per-thread -DLF_FL_SP_128TILE=1 af3/test_sp128_rank.cu af3/src/flash90_sp_128_tu.cu -lcuda -o /tmp/test-sp128-rank
#include "src/flash90_sp_128.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace {
namespace sp = fl90::sp128;
constexpr int heads = 4, rows = 4, guard = 16;
constexpr uint32_t poison = 0xa5a5a5a5u;

void check(cudaError_t rc) {
  if (rc != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
    std::exit(1);
  }
}

template<class T> T* allocate(size_t count) {
  T* p;
  check(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

// Subtracting 12 gives the device negative logits while preserving the order.
// Softmax masses are proportional to these exact integer powers of two.
int exponent(int head, int q, int k, int tiles) {
  if (head == 0) return 0;
  if (head == 1) return k % 32 == 0 || k % 32 == 31 || k == tiles - 1 ? 12 : 0;
  return (k * 17 + q * 5 + k / 32) % 9;
}

void run(int n) {
  constexpr int stride = sp::MAX_TILES;
  const int tiles = (n + 63) / 64;
  std::vector<float> bias(heads * stride * stride, std::numeric_limits<float>::quiet_NaN());
  std::vector<uint32_t> want(2 * guard + sp::HEADER_U32 + heads * stride * 4, poison);
  std::fill_n(want.begin() + guard, sp::HEADER_U32, 0);
  want[guard] = sp::BUF_TAG;
  want[guard + 2] = tiles;
  want[guard + 3] = heads;
  want[guard + 5] = rows;
  for (int h = 0; h < heads; ++h) {
    for (int q = 0; q < tiles; ++q) {
      std::array<int, stride> order, mass{};
      std::iota(order.begin(), order.end(), 0);
      int total = 0;
      for (int k = 0; k < tiles; ++k) {
        const int exp = exponent(h, q, k, tiles);
        float score = float(exp - 12);
        if (h == 3 || (h == 2 && q == 1)) score = -1e30f;
        if (h == 2 && q == 2 && k == tiles - 1) score = std::numeric_limits<float>::quiet_NaN();
        bias[(h * stride + q) * stride + k] = score;
        mass[k] = 1 << exp;
        total += mass[k];
      }
      std::stable_sort(order.begin(), order.begin() + tiles, [&](int a, int b) { return mass[a] > mass[b]; });
      const bool dense = h == 3 || (h == 2 && (q == 1 || q == 2));
      const size_t off = guard + sp::HEADER_U32 + 4 * (h * stride + q);
      std::fill_n(want.begin() + off, 4, 0);
      int kept = 0;
      for (int i = 0; i < tiles; ++i) {
        int key = order[i];
        want[off + key / 32] |= uint32_t{1} << (key % 32);
        kept += mass[key];
        if (!dense && i + 1 >= 3 && 4 * kept >= 3 * total) break;
      }
    }
  }

  auto* qkvg = allocate<half>(size_t(rows) * n * 4 * heads * 32);
  auto* packed = allocate<uint8_t>(size_t(tiles) * heads * 16384);
  auto* metadata = allocate<float>(bias.size());
  auto* bad = allocate<uint32_t>(heads);
  auto* output = allocate<uint32_t>(want.size());
  check(cudaMemset(qkvg, 0, size_t(rows) * n * 4 * heads * 32 * sizeof(half)));
  check(cudaMemset(packed, 0, size_t(tiles) * heads * 16384));
  check(cudaMemset(bad, 0, heads * sizeof(uint32_t)));
  check(cudaMemcpy(metadata, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<uint32_t> got(want.size());
  for (int layout = 0; layout < 4; ++layout) {
    check(cudaMemset(output, 0xa5, want.size() * sizeof(uint32_t)));
    check(sp::launchSelectorTU(qkvg, packed, qkvg, false, n, rows, 0, n, heads, layout,
                               false, 0, 3, {}, {}, 0, 75, .70f, 1.f, false,
                               metadata, metadata, bad, output + guard, nullptr));
    check(cudaMemcpy(got.data(), output, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    auto mismatch = std::mismatch(got.begin(), got.end(), want.begin());
    if (mismatch.first != got.end()) {
      std::fprintf(stderr, "n=%d layout=%d word=%zu got=%08x want=%08x\n", n, layout,
                   size_t(mismatch.first - got.begin()), *mismatch.first, *mismatch.second);
      std::exit(1);
    }
  }
  std::printf("PASS n=%d tiles=%d layouts=4 words/check=%zu\n", n, tiles, want.size());
  check(cudaFree(output));
  check(cudaFree(bad));
  check(cudaFree(metadata));
  check(cudaFree(packed));
  check(cudaFree(qkvg));
}
}  // namespace

int main() {
  run(4097);
  run(6209);
  run(8192);
}
