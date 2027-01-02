// Separate translation unit for Biohub ESM-C SAE kernels and CUB radix sort (plm/sae.cuh).
// Keeps <cub/...> out of plm.cu and the kshardN_tu.cu units so plm.cu has an empty device pass.
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <math.h>
#include <stddef.h>

namespace sae {

// Center first, then sample standard deviation (correction=1), epsilon outside sqrt.
__global__ void centerK(const float* x, const float* prev, const float* bias, float* y, int C) {
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ Reduce::TempStorage tmp;
  __shared__ float mean, scale;
  const int base = blockIdx.x * C;
  float sum = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = x[base+c] - (prev ? prev[base+c] : 0.f);
    y[base+c] = a;
    sum += a;
  }
  sum = Reduce(tmp).Sum(sum);
  if (!threadIdx.x) mean = sum / C;
  __syncthreads();
  float ss = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = y[base+c] - mean;
    ss += a * a;
  }
  ss = Reduce(tmp).Sum(ss);
  if (!threadIdx.x) scale = sqrtf(ss / (C - 1)) + 1e-5f;
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    y[base+c] = (y[base+c] - mean) / scale - bias[c];
}

// Propagate NaN through SAE ReLU and clear its sign bit so CUB's descending radix
// sort (TwiddleIn) ranks both +NaN and -NaN above +Inf (within top-k) rather than
// dropping -NaN below +0.0f at the bottom of the tile or row.
__device__ __forceinline__ float saeRelu(float v) {
  return v <= 0.f ? 0.f : fabsf(v);
}

// Each block keeps the best k entries of a contiguous tile. A dropped entry
// already has k predecessors in its own tile, so it cannot enter the row's top k.
// Stable passes in tile order preserve the lowest feature IDs for equal keys.
constexpr int tile = 2048;
__global__ void reduceK(const float* in, const int* ids, float* out, int* order,
                        int width, int k, const float* maxima, const float* idf) {
  using Sort = cub::BlockRadixSort<float, 256, tile / 256, int>;
  __shared__ Sort::TempStorage storage;
  float keys[tile / 256];
  int indices[tile / 256];
  int row = blockIdx.y;
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int col = blockIdx.x * tile + threadIdx.x * (tile / 256) + j;
    int i = row * width + col;
    // Padding follows real zeros, including when the last tile has fewer than k entries.
    keys[j] = col < width ? saeRelu(in[i]) : 0.f;
    indices[j] = col < width ? (ids ? ids[i] : col) : 0;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, indices);
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int rank = j * 256 + threadIdx.x;
    if (rank < k) {
      int i = (row * gridDim.x + blockIdx.x) * k + rank;
      int id = indices[j];
      order[i] = id;
      out[i] = (keys[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
    }
  }
}

__global__ void reluK(float* scores, int* ids, int* offsets, int rows, int D) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= rows) offsets[i] = i * D;
  if (i < rows * D) {
    scores[i] = saeRelu(scores[i]);
    ids[i] = i % D;
  }
}

__global__ void gatherK(const float* scores, const int* ids, const float* maxima, const float* idf,
                        int* indices, float* values, int rows, int D, int k) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * k) return;
  unsigned j = (i / k) * D + i % k;
  int id = ids[j];
  indices[i] = id;
  values[i] = (scores[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
}

void tu_launchCenter(const float* x, const float* prev, const float* bias, float* y,
                     int rows, int C, cudaStream_t stream) {
  centerK<<<rows, 256, 0, stream>>>(x, prev, bias, y, C);
}

void tu_launchReduce(const float* in, const int* ids, float* out, int* order,
                     int tiles, int rows, int width, int k,
                     const float* maxima, const float* idf, cudaStream_t stream) {
  reduceK<<<dim3(tiles, rows), 256, 0, stream>>>(in, ids, out, order, width, k, maxima, idf);
}

void tu_launchRelu(float* scores, int* ids, int* offsets, int rows, int D,
                   unsigned grid, cudaStream_t stream) {
  reluK<<<grid, 256, 0, stream>>>(scores, ids, offsets, rows, D);
}

cudaError_t tu_sortPairsDescending(void* temp, size_t& bytes, const float* scores, float* sorted,
                                   const int* ids, int* order, int numItems, int numSegments,
                                   int* offsets, cudaStream_t stream) {
  return cub::DeviceSegmentedRadixSort::SortPairsDescending(
      temp, bytes, scores, sorted, ids, order, numItems, numSegments, offsets, offsets + 1, 0, 32, stream);
}

void tu_launchGather(const float* scores, const int* ids, const float* maxima, const float* idf,
                     int* indices, float* values, int rows, int D, int k,
                     unsigned grid, cudaStream_t stream) {
  gatherK<<<grid, 256, 0, stream>>>(scores, ids, maxima, idf, indices, values, rows, D, k);
}

}  // namespace sae
