// Separate translation unit for Hopper denoiser GEMM kernels (denoisegemm90.cuh).
#define LF_DENOISEGEMM90_TU 1
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return gPdl; }
static inline bool hopperKernels() { return true; }
static inline bool fp8TriHopper() { return true; }
static inline bool fp8Asked90() { return true; }
static inline bool fp8Denoiser() { return true; }

namespace tc5a {
inline lf_tu::TmaEncodeFn encoder() { return lf_tu::tmaEncoder(); }
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#ifndef DG90_PART
#define DG90_PART 0
#endif

#include "denoisegemm90.cuh"
#if DG90_PART == 1
#include "zy8out90.cuh"
#include "qkvw8.cuh"
#endif

namespace dgemm90 {

#if DG90_PART == 1
void tu_launchQkvBytes(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, const float* qBias, uint8_t* qk8,
                       uint8_t* vt, uint8_t* g8, int ntok, int samples, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  zy8::launchQkvBytes(x8, w8, xSc, wSc, qBias, qk8, vt, g8, ntok, samples, sms);
}
#endif

#if DG90_PART == 0
#if LF_CHAI_HN8_RHT
void tu_launchPackColW8(const half* wKM, uint8_t* w8, float* wSc, int N, int K, bool had, bool bent, cudaStream_t stream) {
  gStream = stream;
  launchPackColW8(wKM, w8, wSc, N, K, had, bent);
}
void tu_launchQuantRowE4(const half* x, uint8_t* x8, float* xSc, int M, int K, bool had, bool bent, cudaStream_t stream) {
  gStream = stream;
  launchQuantRowE4(x, x8, xSc, M, K, had, bent);
}
#else
void tu_launchPackColW8(const half* wKM, uint8_t* w8, float* wSc, int N, int K, bool had, cudaStream_t stream) {
  gStream = stream;
  launchPackColW8(wKM, w8, wSc, N, K, had);
}
void tu_launchQuantRowE4(const half* x, uint8_t* x8, float* xSc, int M, int K, bool had, cudaStream_t stream) {
  gStream = stream;
  launchQuantRowE4(x, x8, xSc, M, K, had);
}
#endif
void tu_launchQkvHybrid(const half* x16, const half* w16KM, const uint8_t* x8, const uint8_t* w8,
                        const float* xSc, const float* wSc, half* out, int M, int NQ, cudaStream_t stream, bool usePdl,
                        uint8_t* vt, int ntok) {
  gStream = stream; gPdl = usePdl;
  launchQkvHybrid(x16, w16KM, x8, w8, xSc, wSc, out, M, NQ, vt, ntok);
}
void tu_launchQkvAllE8(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc,
                       half* out, int M, int NQ, cudaStream_t stream, bool usePdl,
                       uint8_t* vt, int ntok, uint8_t* qk8, const float* qBiasSc) {
  gStream = stream; gPdl = usePdl;
  launchQkvAllE8(x8, w8, xSc, wSc, out, M, NQ, vt, ntok, qk8, qBiasSc);
}
void tu_runFp8Out(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, bool wsSmall, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runFp8Out(x8, w8, out, M, alpha, wsSmall);
}
void tu_runFp8Down(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runFp8Down(x8, w8, out, M, alpha);
}
#endif  // DG90_PART == 0

#if DG90_PART == 1
void tu_runZy8(bool down, const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (down) zy8::run<1536>(x8, w8, out, M, alpha, sms);
  else      zy8::run<768>(x8, w8, out, M, alpha, sms);
}
void tu_runZy8Qkv(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, half* out, int M, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  zy8::runQkv(x8, w8, xSc, wSc, out, M, sms);
}
void tu_runQkv16(const half* x, const half* w, half* out, int M, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (hacc) zy8::runQkv16<true>(x, w, out, M, sms); else zy8::runQkv16<false>(x, w, out, M, sms);
}
void tu_runOut16(bool down, const half* x, const half* w, half* out, int M, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (down) { if (hacc) zy8::runOut16<true, 1536>(x, w, out, M, sms); else zy8::runOut16<false, 1536>(x, w, out, M, sms); }
  else      { if (hacc) zy8::runOut16<true, 768>(x, w, out, M, sms);  else zy8::runOut16<false, 768>(x, w, out, M, sms); }
}
#endif  // DG90_PART == 1

#if DG90_PART == 4
bool tu_tryLaunchF16ZeroY192OutExact1w(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  return tryLaunchF16ZeroY192OutExact1w(x, wKMajor, out, M, N, K, alpha, hacc, sms);
}
void tu_runF16Qkv(const half* x, const half* wKMajor, half* out, int M, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16Qkv(x, wKMajor, out, M);
}
void tu_runF16QkvChai(const half* x, const half* wKMajor, half* out, int M, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16QkvChai(x, wKMajor, out, M);
}
void tu_runF16Out(const half* x, const half* wKMajor, half* out, int M, float alpha, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16Out(x, wKMajor, out, M, alpha);
}
void tu_launchF16SpDown(const half* xComp, const uint32_t* meta, const half* wKMajor, half* out, int M, int N, int K, bool hacc, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16SpDown(xComp, meta, wKMajor, out, M, N, K, hacc);
}
void tu_launchF16Ct(int NW, int BM, int ST, int CTA_SM, bool SCALE, int KFIX,
                    const half* x, const half* wKMajor, half* out, int M, int N, int K,
                    float alpha, bool hacc, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (NW == 3 && BM == 192 && ST == 4 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<3, 192, 4, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 4 && BM == 224 && ST == 3 && CTA_SM == 1 && !SCALE && KFIX == 768) {
    launchF16Ct<4, 224, 3, 1, false, 768>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 4 && BM == 152 && ST == 4 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<4, 152, 4, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 8 && CTA_SM == 1 && !SCALE && KFIX == 1536) {
    launchF16Ct<1, 152, 8, 1, false, 1536>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 8 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<1, 152, 8, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 6 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<1, 152, 6, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 5 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<1, 152, 5, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 2 && BM == 144 && ST == 6 && CTA_SM == 1 && !SCALE && KFIX == 1536) {
    launchF16Ct<2, 144, 6, 1, false, 1536>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 2 && BM == 144 && ST == 6 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<2, 144, 6, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else {
    fprintf(stderr, "dgemm90::tu_launchF16Ct unsupported shape (%d,%d,%d,%d,%d,%d)\n", NW, BM, ST, CTA_SM, (int)SCALE, KFIX);
    exit(1);
  }
}
#endif  // DG90_PART == 4

#if DG90_PART == 2
void tu_launchF16ZeroY192(const half* x, const half* wKMajor, half* out, int M, int N, int K, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192(x, wKMajor, out, M, N, K);
}
void tu_launchF16ZeroY192OutHacc(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192OutT<true>(x, wKMajor, out, M, N, K, alpha);
}
#endif  // DG90_PART == 2

#if DG90_PART == 3
void tu_launchF16ZeroY192OutHacc(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, cudaStream_t stream, bool usePdl);
void tu_launchF16ZeroY192Out(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, bool hacc, cudaStream_t stream, bool usePdl) {
  if (hacc) { tu_launchF16ZeroY192OutHacc(x, wKMajor, out, M, N, K, alpha, stream, usePdl); return; }
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192OutT<false>(x, wKMajor, out, M, N, K, alpha);
}
#endif  // DG90_PART == 3

}  // namespace dgemm90
