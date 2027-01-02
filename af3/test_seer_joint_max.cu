// Exercise the production joint row softmax with LF_FL_SEER_JOINT_MAX_REDUX=0 and 1.
// nvcc -std=c++17 -arch=sm_90a -Iaf3 -O3 --use_fast_math -DLF_FL_SEER_JOINT_MAX_REDUX=1 af3/test_seer_joint_max.cu -o /tmp/seer-joint-max
#include "src/flash90_4x4_common.cuh"
#define LF_SEER_KERNEL_TU 1
#include "src/seer_meta.cuh"
#undef LF_SEER_KERNEL_TU
#include "src/flash90_seer_common.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
enum Case { NegativePeak, ZeroTie, BelowCutoff, AtCutoff, AboveCutoff, Nonfinite, AllMasked };

void check(cudaError_t rc) {
  if (rc != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
    std::exit(1);
  }
}

template<int Capacity>
__global__ void rowSoftmax(int tiles, const float* maxima, float* weights, unsigned* bad) {
  using CTA = seer::JointCTA<Capacity>;
  __shared__ half q[Capacity][32], k[Capacity][34];
  __shared__ float w[1][Capacity][CTA::cols];
  __shared__ uint32_t badRow[1];
  const int tid = threadIdx.x;
  for (int i = tid; i < Capacity * 32; i += blockDim.x) {
    q[i / 32][i % 32] = __float2half(0.f);
    k[i / 32][i % 32] = __float2half(0.f);
  }
  if (tid == 0) badRow[0] = 0;
  __syncthreads();
  seer::jointPhaseB<Capacity>(0, 0, tiles, tid / 32, tid % 32, q, k, maxima, w, badRow);
  __syncthreads();
  for (int i = tid; i < tiles * CTA::cols; i += blockDim.x) {
    weights[i] = w[0][i / CTA::cols][i % CTA::cols];
  }
  if (tid == 0) *bad = badRow[0];
}

template<int Capacity>
void run(int tiles) {
  constexpr int cols = seer::JointCTA<Capacity>::cols;
  constexpr int stride = seer::MAX_TILES16;
  std::vector<float> bias(stride * stride, -1e30f);
  std::vector<float> got(tiles * cols);
  float* deviceBias;
  float* weights;
  unsigned* bad;
  check(cudaMalloc(&deviceBias, bias.size() * sizeof(float)));
  check(cudaMalloc(&weights, got.size() * sizeof(float)));
  check(cudaMalloc(&bad, sizeof(unsigned)));
  const float cutoff = 1e29f;
  for (Case test : {NegativePeak, ZeroTie, BelowCutoff, AtCutoff, AboveCutoff, Nonfinite, AllMasked}) {
    const bool fallback = test >= AtCutoff;
    for (int q = 0; q < tiles; ++q) {
      float* row = bias.data() + q * stride;
      row[0] = test == ZeroTie ? -0.f : -1e30f;
      float& last = row[tiles - 1];
      switch (test) {
        case NegativePeak: last = -7.f; break;
        case ZeroTie: last = 0.f; break;
        case BelowCutoff: last = std::nextafter(cutoff, 0.f); break;
        case AtCutoff: last = cutoff; break;
        case AboveCutoff: last = std::nextafter(cutoff, std::numeric_limits<float>::infinity()); break;
        case Nonfinite: last = std::numeric_limits<float>::quiet_NaN(); break;
        case AllMasked: last = -1e30f; break;
      }
    }
    check(cudaMemcpy(deviceBias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemset(weights, 0xa5, got.size() * sizeof(float)));
    check(cudaMemset(bad, 0xa5, sizeof(unsigned)));
    rowSoftmax<Capacity><<<1, seer::JointCTA<Capacity>::threads>>>(tiles, deviceBias, weights, bad);
    check(cudaGetLastError());
    check(cudaMemcpy(got.data(), weights, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    unsigned flag;
    check(cudaMemcpy(&flag, bad, sizeof(flag), cudaMemcpyDeviceToHost));
    if (flag != unsigned(fallback)) {
      std::fprintf(stderr, "tiles=%d case=%d bad=%u\n", tiles, int(test), flag);
      std::exit(1);
    }
    for (int q = 0; q < tiles; ++q) {
      for (int key = 0; key < cols; ++key) {
        const bool peak = key == tiles - 1;
        const float want = fallback ? 0.f : (test == ZeroTie ? (key == 0 || peak ? 0.5f : 0.f) : float(peak));
        if (got[q * cols + key] != want) {
          std::fprintf(stderr, "tiles=%d case=%d query=%d key=%d got=%g want=%g\n",
                       tiles, int(test), q, key, got[q * cols + key], want);
          std::exit(1);
        }
      }
    }
  }
  check(cudaFree(bad));
  check(cudaFree(weights));
  check(cudaFree(deviceBias));
  std::printf("PASS tiles=%d capacity=%d cases=7 weights=%d\n", tiles, Capacity, 7 * tiles * cols);
}
}  // namespace

int main() {
  run<16>(15);
  run<32>(31);
  run<64>(33);
  run<64>(64);
}
