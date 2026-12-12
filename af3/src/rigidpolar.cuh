// The samplers' weighted rigid alignment (cpp/af3/src/rigid.cuh's rigidAlignK: boltz2's realignment, ESMFold2's every step) with
// the serial part taken out. rigidAlignK is two passes over the atoms and then ONE thread solving a 3x3 SVD by Jacobi sweeps
// in float64 out of shared memory: 68 us a call at 2,000 atoms on an RTX PRO 6000, 44 us at 300 - 7% of ESMFold2's sampler.
// 🔴 Nearly all of that is FLOAT64 ARITHMETIC, which an RTX card runs at a sixty-fourth of its float32 rate: the per-atom
// float64 sums cost more than the serial solve. Here: one pass (the raw moments sum w, sum w x, sum w t, sum w t x^T, a
// thread's and a warp's part in float32 and the warps' parts added in float64 by sixteen lanes; the covariance from them),
// the atoms rotated in float32, and the rotation as the orthogonal POLAR factor of the covariance by
// scaled Newton steps X <- (g X + X^-T / g) / 2 in registers - the same U V^T the SVD gives whenever det H > 0, to the last
// bits of a float64. A covariance that is singular, reflected (det <= 0) or does not converge takes rigid.cuh's Jacobi
// path, copied below, so the degenerate cases are answered as they were.
#pragma once
#include "../../cpp/af3/src/rigid.cuh"

#ifdef __CUDACC__
namespace rigidpolar {
// rigid.cuh's serial solve, as it is there: R = U diag(1, 1, sign) V^T of h, through the eigenvectors of h^T h
__device__ __noinline__ void jacobi(double* h, double (*sRed)[9], double* sR) {
  double* m = sRed[0];
  double* v = sRed[1];
  double* vv = sRed[2];
  double* uu = sRed[3];
  double* uvt = sRed[4];
  double* ev = sRed[5];
  for (int i = 0; i < 9; ++i) { v[i] = (i % 4 == 0) ? 1.0 : 0.0; uu[i] = 0.0; }
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double s = 0; for (int k = 0; k < 3; ++k) s += h[k * 3 + i] * h[k * 3 + j];
    m[i * 3 + j] = s;
  }
  for (int sweep = 0; sweep < 32; ++sweep) {
    double off = m[1] * m[1] + m[2] * m[2] + m[5] * m[5];
    if (off <= 1e-30 * (m[0] * m[0] + m[4] * m[4] + m[8] * m[8])) break;
    const int P[3][2] = {{0, 1}, {0, 2}, {1, 2}};
#pragma unroll
    for (int pi = 0; pi < 3; ++pi) {
      int p = P[pi][0], q = P[pi][1];
      double apq = m[p * 3 + q];
      if (fabs(apq) < 1e-300) continue;
      double theta = (m[q * 3 + q] - m[p * 3 + p]) / (2 * apq);
      double t = (theta >= 0 ? 1 : -1) / (fabs(theta) + sqrt(theta * theta + 1));
      double c = rsqrt(t * t + 1), s = t * c;
#pragma unroll
      for (int k = 0; k < 3; ++k) { double akp = m[k * 3 + p], akq = m[k * 3 + q]; m[k * 3 + p] = c * akp - s * akq; m[k * 3 + q] = s * akp + c * akq; }
#pragma unroll
      for (int k = 0; k < 3; ++k) { double apk = m[p * 3 + k], aqk = m[q * 3 + k]; m[p * 3 + k] = c * apk - s * aqk; m[q * 3 + k] = s * apk + c * aqk; }
#pragma unroll
      for (int k = 0; k < 3; ++k) { double vkp = v[k * 3 + p], vkq = v[k * 3 + q]; v[k * 3 + p] = c * vkp - s * vkq; v[k * 3 + q] = s * vkp + c * vkq; }
    }
  }
  ev[0] = m[0]; ev[1] = m[4]; ev[2] = m[8];
  int o0 = 0, o1 = 1, o2 = 2;
  if (ev[o1] > ev[o0]) { int tmp = o0; o0 = o1; o1 = tmp; }
  if (ev[o2] > ev[o1]) { int tmp = o1; o1 = o2; o2 = tmp; }
  if (ev[o1] > ev[o0]) { int tmp = o0; o0 = o1; o1 = tmp; }
  int order[3] = {o0, o1, o2};
  bool good[3] = {false, false, false};
  double floor = 1e-12 * fabs(ev[o0] ? ev[o0] : 1);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    int oc = order[c];
    for (int r = 0; r < 3; ++r) vv[r * 3 + c] = v[r * 3 + oc];
    if (ev[oc] <= floor) continue;
    double invSig = rsqrt(ev[oc]);
    for (int r = 0; r < 3; ++r) { double s = 0; for (int k = 0; k < 3; ++k) s += h[r * 3 + k] * vv[k * 3 + c]; uu[r * 3 + c] = s * invSig; }
    double lenSq = uu[c] * uu[c] + uu[3 + c] * uu[3 + c] + uu[6 + c] * uu[6 + c];
    if (fabs(lenSq - 1.0) > 2e-6) { uu[c] = uu[3 + c] = uu[6 + c] = 0; } else good[c] = true;
  }
  for (int c = 0; c < 3; ++c) {
    if (good[c]) continue;
    double best0 = 0, best1 = 0, best2 = 0, bestLen = -1;
    for (int sd = 0; sd < 3; ++sd) {
      double w0 = sd == 0 ? 1 : 0, w1 = sd == 1 ? 1 : 0, w2 = sd == 2 ? 1 : 0;
      for (int k = 0; k < 3; ++k) if (good[k]) {
        double dot = w0 * uu[k] + w1 * uu[3 + k] + w2 * uu[6 + k];
        w0 -= dot * uu[k]; w1 -= dot * uu[3 + k]; w2 -= dot * uu[6 + k];
      }
      double len = sqrt(w0 * w0 + w1 * w1 + w2 * w2);
      if (len > bestLen) { bestLen = len; best0 = w0; best1 = w1; best2 = w2; }
    }
    double invBest = 1.0 / bestLen;
    uu[c] = best0 * invBest; uu[3 + c] = best1 * invBest; uu[6 + c] = best2 * invBest;
    good[c] = true;
  }
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double s = 0; for (int k = 0; k < 3; ++k) s += uu[i * 3 + k] * vv[j * 3 + k]; uvt[i * 3 + j] = s; }
  double det = uvt[0] * (uvt[4] * uvt[8] - uvt[5] * uvt[7]) - uvt[1] * (uvt[3] * uvt[8] - uvt[5] * uvt[6]) + uvt[2] * (uvt[3] * uvt[7] - uvt[4] * uvt[6]);
  double sign = det < 0 ? -1 : 1;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double s = 0; for (int k = 0; k < 3; ++k) s += uu[i * 3 + k] * (k == 2 ? sign : 1) * vv[j * 3 + k]; sR[i * 3 + j] = s; }
}

// the polar factor of h (det h > 0), false if it is not to be trusted. Float32 Newton steps to float32's digits, then ONE
// float64 correction against h itself: with Q the float answer, Q^T h = E P for the small rotation E = I + [w]x still owed
// and P symmetric, so the antisymmetric part of Q^T h is [(tr(P) I - P) w]x - three equations for w. (The float steps alone
// would answer for a matrix 1e-7 away, which an elongated covariance amplifies; in float64 throughout the solve was 20 us.)
__device__ __forceinline__ bool polar(const double* h, double* r) {
  double nf = 0;
#pragma unroll
  for (int i = 0; i < 9; ++i) nf += h[i] * h[i];
  if (!(nf > 0) || !(nf < 1e300)) return false;
  const double inv = rsqrt(nf);
  double hn[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) hn[i] = h[i] * inv;
  float x0 = (float)hn[0], x1 = (float)hn[1], x2 = (float)hn[2], x3 = (float)hn[3], x4 = (float)hn[4], x5 = (float)hn[5],
        x6 = (float)hn[6], x7 = (float)hn[7], x8 = (float)hn[8];
  bool done = false;
  for (int it = 0; it < 40 && !done; ++it) {
    // cofactors: X^-T = C / det
    const float c0 = x4 * x8 - x5 * x7, c1 = x5 * x6 - x3 * x8, c2 = x3 * x7 - x4 * x6;
    const float c3 = x2 * x7 - x1 * x8, c4 = x0 * x8 - x2 * x6, c5 = x1 * x6 - x0 * x7;
    const float c6 = x1 * x5 - x2 * x4, c7 = x2 * x3 - x0 * x5, c8 = x0 * x4 - x1 * x3;
    const float det = x0 * c0 + x1 * c1 + x2 * c2;
    if (!(det > (it ? 1e-3f : 1e-5f))) return false;               // (a reflection, or a rank the Jacobi path's floors decide)
    const float nx = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7 + x8 * x8;
    const float nc = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7 + c8 * c8;
    const float g = sqrtf(sqrtf(nc / nx) / det);                   // (Higham's Frobenius scaling: sqrt(|X^-1| / |X|))
    const float a = 0.5f * g, b = 0.5f / (g * det);
    const float y0 = a * x0 + b * c0, y1 = a * x1 + b * c1, y2 = a * x2 + b * c2, y3 = a * x3 + b * c3, y4 = a * x4 + b * c4,
                y5 = a * x5 + b * c5, y6 = a * x6 + b * c6, y7 = a * x7 + b * c7, y8 = a * x8 + b * c8;
    const float d = (y0 - x0) * (y0 - x0) + (y1 - x1) * (y1 - x1) + (y2 - x2) * (y2 - x2) + (y3 - x3) * (y3 - x3) + (y4 - x4) * (y4 - x4)
                  + (y5 - x5) * (y5 - x5) + (y6 - x6) * (y6 - x6) + (y7 - x7) * (y7 - x7) + (y8 - x8) * (y8 - x8);
    x0 = y0; x1 = y1; x2 = y2; x3 = y3; x4 = y4; x5 = y5; x6 = y6; x7 = y7; x8 = y8;
    if (!(d == d)) return false;
    done = d < 1e-11f;                                             // (a step of 3e-6: the next is at float32's floor)
  }
  if (!done) return false;
  const double q[9] = {x0, x1, x2, x3, x4, x5, x6, x7, x8};
  double m[9];                                                     // Q^T hn
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) m[i * 3 + j] = q[i] * hn[j] + q[3 + i] * hn[3 + j] + q[6 + i] * hn[6 + j];
  }
  const double p01 = 0.5 * (m[1] + m[3]), p02 = 0.5 * (m[2] + m[6]), p12 = 0.5 * (m[5] + m[7]);
  const double tr = m[0] + m[4] + m[8];
  // K = tr(P) I - P, K w = axial(M - M^T) / 1 ... (M - M^T = [k]x with k = (M21 - M12, M02 - M20, M10 - M01))
  const double k00 = tr - m[0], k11 = tr - m[4], k22 = tr - m[8], k01 = -p01, k02 = -p02, k12 = -p12;
  const double b0 = m[7] - m[5], b1 = m[2] - m[6], b2 = m[3] - m[1];
  const double i00 = k11 * k22 - k12 * k12, i01 = k02 * k12 - k01 * k22, i02 = k01 * k12 - k02 * k11;
  const double i11 = k00 * k22 - k02 * k02, i12 = k01 * k02 - k00 * k12, i22 = k00 * k11 - k01 * k01;
  const double dk = k00 * i00 + k01 * i01 + k02 * i02;
  if (!(dk > 1e-9)) return false;
  const double id = 1.0 / dk;
  const double w0 = (i00 * b0 + i01 * b1 + i02 * b2) * id, w1 = (i01 * b0 + i11 * b1 + i12 * b2) * id, w2 = (i02 * b0 + i12 * b1 + i22 * b2) * id;
  if (!(w0 * w0 + w1 * w1 + w2 * w2 < 1e-6)) return false;         // (more than float32's floor explains: not converged)
  // U = Q (I + [w]x)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const double qa = q[i * 3], qb = q[i * 3 + 1], qc = q[i * 3 + 2];
    r[i * 3]     = qa + qb * w2 - qc * w1;
    r[i * 3 + 1] = qb + qc * w0 - qa * w2;
    r[i * 3 + 2] = qc + qa * w1 - qb * w0;
  }
  return true;
}
}  // namespace rigidpolar

template <typename TX, typename TT>
__global__ void __launch_bounds__(256)
rigidAlignPolarK(TX* __restrict__ xAll, const TT* __restrict__ targetAll, const float* __restrict__ w, int n) {
  __shared__ float sRed[8][16];
  __shared__ double sTot[16];
  __shared__ double sJac[6][9];
  __shared__ float sR[9], sC[6];
  __shared__ double sRd[9];
  TX* x = xAll + (size_t)blockIdx.x * n * 3;
  const TT* target = targetAll + (size_t)blockIdx.x * n * 3;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0;
  float rx[16][3];
  const bool reg = n <= 4096;
#define RIGID_POLAR_ACC(wa, x0, x1, x2, t0, t1, t2) {                                                  \
    const float wx0 = wa * x0, wx1 = wa * x1, wx2 = wa * x2;                                           \
    acc[0] += wa;                                                                                      \
    acc[1] += wx0; acc[2] += wx1; acc[3] += wx2;                                                       \
    acc[4] += wa * t0; acc[5] += wa * t1; acc[6] += wa * t2;                                           \
    acc[7] += t0 * wx0; acc[8] += t0 * wx1; acc[9] += t0 * wx2;                                        \
    acc[10] += t1 * wx0; acc[11] += t1 * wx1; acc[12] += t1 * wx2;                                     \
    acc[13] += t2 * wx0; acc[14] += t2 * wx1; acc[15] += t2 * wx2; }
  if (reg) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int a = tx + k * 256;
      if (a < n) {
        const float wa = w[a];
        const float x0 = (float)x[a * 3], x1 = (float)x[a * 3 + 1], x2 = (float)x[a * 3 + 2];
        const float t0 = (float)target[a * 3], t1 = (float)target[a * 3 + 1], t2 = (float)target[a * 3 + 2];
        rx[k][0] = x0; rx[k][1] = x1; rx[k][2] = x2;
        RIGID_POLAR_ACC(wa, x0, x1, x2, t0, t1, t2)
      }
    }
  } else {
    for (int a = tx; a < n; a += 256) {
      const float wa = w[a];
      const float x0 = (float)x[a * 3], x1 = (float)x[a * 3 + 1], x2 = (float)x[a * 3 + 2];
      const float t0 = (float)target[a * 3], t1 = (float)target[a * 3 + 1], t2 = (float)target[a * 3 + 2];
      RIGID_POLAR_ACC(wa, x0, x1, x2, t0, t1, t2)
    }
  }
#undef RIGID_POLAR_ACC
#pragma unroll
  for (int i = 0; i < 16; ++i) {
#pragma unroll
    for (int o = 16; o; o >>= 1) acc[i] += __shfl_xor_sync(~0u, acc[i], o);
    if (lane == 0) sRed[warp][i] = acc[i];
  }
  __syncthreads();
  if (tx < 16) {                                 // (a lane a sum: the eight warps' parts, in float64)
    double s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += (double)sRed[k][tx];
    sTot[tx] = s;
  }
  __syncthreads();
  if (tx == 0) {
    const double raw = sTot[0], tot = raw < 1e-8 ? 1e-8 : raw, invT = 1.0 / tot;
    const double cx[3] = {sTot[1] * invT, sTot[2] * invT, sTot[3] * invT};
    const double ct[3] = {sTot[4] * invT, sTot[5] * invT, sTot[6] * invT};
    double h[9];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < 3; ++j)        // sum w (t_i - ct_i)(x_j - cx_j)
        h[i * 3 + j] = sTot[7 + i * 3 + j] - ct[i] * sTot[1 + j] - cx[j] * sTot[4 + i] + ct[i] * cx[j] * raw;
    }
    // (float32 sums: a covariance that is nothing but their rounding - one weighted atom, or none - is the zero rigid.cuh
    // would have had, and takes its path as that)
    double hh = 0, ss = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) { hh += h[i] * h[i]; ss += sTot[7 + i] * sTot[7 + i]; }
    const double c2 = (ct[0] * ct[0] + ct[1] * ct[1] + ct[2] * ct[2]) * (cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]) * raw * raw;
    if (hh <= 1e-10 * (ss + c2)) {
#pragma unroll
      for (int i = 0; i < 9; ++i) h[i] = 0;
    }
    double r[9];
    if (rigidpolar::polar(h, r)) {
#pragma unroll
      for (int i = 0; i < 9; ++i) sR[i] = (float)r[i];
    } else {
      rigidpolar::jacobi(h, sJac, sRd);
#pragma unroll
      for (int i = 0; i < 9; ++i) sR[i] = (float)sRd[i];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) { sC[i] = (float)cx[i]; sC[3 + i] = (float)ct[i]; }
  }
  __syncthreads();
  const float r00 = sR[0], r01 = sR[1], r02 = sR[2];
  const float r10 = sR[3], r11 = sR[4], r12 = sR[5];
  const float r20 = sR[6], r21 = sR[7], r22 = sR[8];
  const float cx0 = sC[0], cx1 = sC[1], cx2 = sC[2], ct0 = sC[3], ct1 = sC[4], ct2 = sC[5];
  if (reg) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int a = tx + k * 256;
      if (a < n) {
        const float d0 = rx[k][0] - cx0, d1 = rx[k][1] - cx1, d2 = rx[k][2] - cx2;
        x[a * 3]     = (TX)(d0 * r00 + d1 * r01 + d2 * r02 + ct0);
        x[a * 3 + 1] = (TX)(d0 * r10 + d1 * r11 + d2 * r12 + ct1);
        x[a * 3 + 2] = (TX)(d0 * r20 + d1 * r21 + d2 * r22 + ct2);
      }
    }
  } else {
    for (int a = tx; a < n; a += 256) {
      const float d0 = (float)x[a * 3] - cx0, d1 = (float)x[a * 3 + 1] - cx1, d2 = (float)x[a * 3 + 2] - cx2;
      x[a * 3]     = (TX)(d0 * r00 + d1 * r01 + d2 * r02 + ct0);
      x[a * 3 + 1] = (TX)(d0 * r10 + d1 * r11 + d2 * r12 + ct1);
      x[a * 3 + 2] = (TX)(d0 * r20 + d1 * r21 + d2 * r22 + ct2);
    }
  }
}
#endif
