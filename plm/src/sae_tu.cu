// Separate translation unit for Biohub ESM-C SAE kernels and CUB radix sort (plm/sae.cuh).
// Keeps <cub/...> out of plm.cu and the kshardN_tu.cu units so plm.cu has an empty device pass.
#include "../sae_kernels.cuh"

namespace sae {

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
