// The triangle's output kernel on an Ampere card's INT8 tensor cores, at 256 channels: triangleOutK's work (the centre norm
// of the contraction's product, the output projection, the gate and the residual into a bf16 pair) with the normed rows
// s8 at a scale a row and the weight tiles s8 at a scale an output column (trii8.cuh's form: int32 accumulators, converted
// in the epilogue). A block is 128 rows of the padded plane, the product tile staged 64 rows a round: three blocks an SM
// as the f16 form, of twice its rows, at half the tensor instructions. (Four blocks an SM - 128 registers - spill, and
// lose the residual's and the gate's loads ahead of the MMAs: 1.01x where this is 1.22x at 512 tokens, 1.26x at 1,024.)
// A bf16 product, no output bias; the whole padded plane or a rectangle of it (rm's i0, J, j0 and size, triangleOutK's
// meaning: the blocked triangle's), not transposed or strided.
// (included by fused256.cuh, after triangleOutK)
#pragma once
#include "../../ef2/src/i8mma.cuh"

namespace to8 {
constexpr int MT = 2, NC = 16, WARPS = 4, R = 16 * WARPS * MT, XR = 16 * WARPS, NTH = 32 * WARPS, LDP = XR + 8, LDO = 36;
template <int C> struct Sz {
  static constexpr int LDW = C + 16;
  static constexpr size_t TILE = (size_t)NC * C + NC * 4;                 // global: [NC][C] s8, then [NC] f32 inverse scales
  static constexpr size_t TSM = (size_t)NC * LDW + NC * 4, STAGE = 2 * TSM;
  static constexpr size_t PS = (size_t)C * LDP * 2, WS = 2 * STAGE + (size_t)WARPS * 16 * LDO * 4;
  static constexpr size_t MAIN = PS > WS ? PS : WS;
  static constexpr size_t smem = MAIN + (size_t)3 * XR * 4 + (size_t)2 * C * 4 + (size_t)R * 4;   // + mean, 1/sd, |max| a row; scale, offset; a row's pair
};
template <int C = 256> constexpr size_t smem() { return Sz<C>::smem; }

template <class PT, class T2, int C = 256>
__global__ void __launch_bounds__(NTH, C <= 256 ? 3 : 2)      // (512 channels: the rows' fragments alone are 128 registers)
triOutI8K(const __nv_bfloat16* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
          const unsigned char* __restrict__ Wq, const T2* __restrict__ t2, PT* __restrict__ pair, int L, int Lp, RectMap rm) {
  constexpr int LDW = Sz<C>::LDW;
  constexpr size_t TILE = Sz<C>::TILE, TSM = Sz<C>::TSM, STAGE = Sz<C>::STAGE;
  static_assert(sizeof(PT) == 2, "a 16-bit pair");
  static_assert(C % 32 == 0 && (NC * C / 16) % NTH == 0 && (C * (XR / 8)) % NTH == 0 && TILE % 16 == 0 && TSM % 16 == 0, "whole pieces a thread");
  using B16 = __nv_bfloat16;
  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps = (B16*)smem;                                       // [C][LDP]: a round's 64 rows, channel-major
  float* stat = (float*)(smem + Sz<C>::MAIN);                 // [XR] mean, [XR] 1/sd, [XR] |max| of the normed row
  float* nsc = stat + 3 * XR;                                 // [C] scale, [C] offset
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp, row0 = (size_t)blockIdx.x * R;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  for (int c = threadIdx.x; c < C; c += NTH) { nsc[c] = cnScale[c]; nsc[C + c] = cnOffset[c]; }
  unsigned* prs = (unsigned*)(nsc + 2 * C);                   // [R] a row's pair, ~0 for padding
  for (int r = threadIdx.x; r < R; r += NTH) {
    size_t row = row0 + r;
    unsigned u = (unsigned)row, iq = u / Jr, ii = rm.i0 + iq, jj = rm.j0 + (u - iq * Jr);
    prs[r] = row < plane && ii < (unsigned)L && jj < (unsigned)L ? ii * (unsigned)L + jj : ~0u;
  }
  auto issue = [&](int j, int st) {
    unsigned char* dst = smem + st * STAGE;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned char* src = Wq + (size_t)(2 * j + h) * TILE;
      unsigned char* d = dst + h * TSM;
#pragma unroll
      for (int it = 0; it < (NC * C / 16) / NTH; ++it) {
        int piece = it * NTH + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
        cpAsync16(d + row * LDW + col, src + (size_t)row * C + col, true);
      }
      if (threadIdx.x < NC * 4 / 16) cpAsync16(d + NC * LDW + threadIdx.x * 16, src + (size_t)NC * C + threadIdx.x * 16, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][C / 32][4];
  float invR[MT][2];
  const int ra = warp * 16 + g, rb = ra + 8;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    // the round's rows: tile row p 8 + i is the block's row ((p / 2) MT + mt) 16 + (p % 2) 8 + i - 16 bytes of a channel
#pragma unroll
    for (int t0_ = 0; t0_ < C * (XR / 8); t0_ += NTH) {
      int t = t0_ + (int)threadIdx.x, c = t / (XR / 8), p = t % (XR / 8);
      size_t row = row0 + ((p >> 1) * MT + mt) * 16 + (p & 1) * 8;
      cpAsync16(Ps + c * LDP + p * 8, prod + (size_t)c * plane + (row < plane ? row : 0), row < plane);
    }
    cpCommit(); cpWait<0>();
    __syncthreads();
    // the centre norm's mean and 1/sd and the normed row's |max|, a warp two rows at a time (triangleOutK's sums)
    for (int r = 2 * warp; r < XR; r += 2 * WARPS) {
      float v[2][C / 32], s[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < C / 32; ++k) {
        uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
        v[0][k] = (float)reinterpret_cast<const B16*>(&w)[0]; v[1][k] = (float)reinterpret_cast<const B16*>(&w)[1];
        s[0] += v[0][k]; s[1] += v[1][k];
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum = s[e];
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        float mean = sum / C, q = 0.f;
#pragma unroll
        for (int k = 0; k < C / 32; ++k) { float d = v[e][k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        float inv = rsqrtf(q / C + 1e-5f), mx = 0.f;
#pragma unroll
        for (int k = 0; k < C / 32; ++k) mx = fmaxf(mx, fabsf((v[e][k] - mean) * inv * nsc[lane + 32 * k] + nsc[C + lane + 32 * k]));
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
        if (lane == 0) { stat[r + e] = mean; stat[XR + r + e] = inv; stat[2 * XR + r + e] = mx; }
      }
    }
    __syncthreads();
    const float ma = stat[ra], ia = stat[XR + ra], xa_ = stat[2 * XR + ra], mb = stat[rb], ib = stat[XR + rb], xb_ = stat[2 * XR + rb];
    const float sa = xa_ > 0.f ? 127.f / xa_ : 0.f, sb = xb_ > 0.f ? 127.f / xb_ : 0.f;
    invR[mt][0] = xa_ * (1.f / 127.f); invR[mt][1] = xb_ * (1.f / 127.f);
    auto q4 = [&](int r, float mean, float inv, float s, int k) {
      uint32_t o = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = (((float)Ps[(k + e) * LDP + r] - mean) * inv * nsc[k + e] + nsc[C + k + e]) * s;
        o |= (__float_as_uint(x + 12582912.f) & 255u) << (8 * e);       // (|x| <= 127: the sum's low byte is round(x))
      }
      return o;
    };
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
      int k = ks * 32 + tig * 4;
      xa[mt][ks][0] = q4(ra, ma, ia, sa, k); xa[mt][ks][1] = q4(rb, mb, ib, sb, k);
      xa[mt][ks][2] = q4(ra, ma, ia, sa, k + 16); xa[mt][ks][3] = q4(rb, mb, ib, sb, k + 16);
    }
    __syncthreads();                  // the round's rows are fragments: the next round, or the stages, take the memory
  }
  issue(0, 0);
  // an item: four columns of a row (16 bytes of the gate, 8 of the pair); a lane's four a tile - rows i 4 + lane / 8
  float* Os = (float*)(smem + 2 * STAGE) + warp * 16 * LDO;
  const int q0_ = (lane & 7) * 4;
  auto prOf = [&](int mt, int i) { return prs[(warp * MT + mt) * 16 + i * 4 + (lane >> 3)]; };
  constexpr int steps = C / (2 * NC);
  for (int j = 0; j < steps; ++j) {
    const int st = j & 1;
    // the step's residual and gate, loaded before its MMAs so they cover the latency
    uint2 pv[MT][4]; G4<T2> gv[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned pr = prOf(mt, i);
        if (pr != ~0u) {
          size_t row = row0 + (warp * MT + mt) * 16 + i * 4 + (lane >> 3);
          gv[mt][i] = *reinterpret_cast<const G4<T2>*>(t2 + row * C + j * 32 + q0_);
          pv[mt][i] = *reinterpret_cast<const uint2*>(pair + (size_t)pr * C + j * 32 + q0_);
        }
      }
    cpWait<0>();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    const unsigned char* P = smem + st * STAGE;
    const unsigned char* Q = P + TSM;
    int pI[MT][NC / 8][4] = {}, qI[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
      const int off = ((m >> 1) * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
      uint32_t f[4], h[4];
      ldsm4(f, reinterpret_cast<const half*>(P + off));
      ldsm4(h, reinterpret_cast<const half*>(Q + off));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ti8::mmaS8(pI[mt][0], xa[mt][ks], f[0], f[1]); ti8::mmaS8(pI[mt][1], xa[mt][ks], f[2], f[3]);
        ti8::mmaS8(qI[mt][0], xa[mt][ks], h[0], h[1]); ti8::mmaS8(qI[mt][1], xa[mt][ks], h[2], h[3]);
      }
    }
    const float* invP = reinterpret_cast<const float*>(P + NC * LDW);
    const float* invQ = reinterpret_cast<const float*>(Q + NC * LDW);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const float2 ip = *reinterpret_cast<const float2*>(invP + nt * 8 + tig * 2), iq = *reinterpret_cast<const float2*>(invQ + nt * 8 + tig * 2);
        const float r0 = invR[mt][0], r1 = invR[mt][1];
        const int c = nt * 8 + tig * 2;
        *reinterpret_cast<float2*>(Os + g * LDO + c) = make_float2(ti8::fi(pI[mt][nt][0]) * (r0 * ip.x), ti8::fi(pI[mt][nt][1]) * (r0 * ip.y));
        *reinterpret_cast<float2*>(Os + (g + 8) * LDO + c) = make_float2(ti8::fi(pI[mt][nt][2]) * (r1 * ip.x), ti8::fi(pI[mt][nt][3]) * (r1 * ip.y));
        *reinterpret_cast<float2*>(Os + g * LDO + 16 + c) = make_float2(ti8::fi(qI[mt][nt][0]) * (r0 * iq.x), ti8::fi(qI[mt][nt][1]) * (r0 * iq.y));
        *reinterpret_cast<float2*>(Os + (g + 8) * LDO + 16 + c) = make_float2(ti8::fi(qI[mt][nt][2]) * (r1 * iq.x), ti8::fi(qI[mt][nt][3]) * (r1 * iq.y));
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned pr = prOf(mt, i);
        if (pr == ~0u) continue;
        const float4 o = *reinterpret_cast<const float4*>(Os + (i * 4 + (lane >> 3)) * LDO + q0_);
        float2 g01, g23; t2Dec4<T2>(gv[mt][i], g01, g23);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[mt][i].x)), hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[mt][i].y));
        uint2 w;
        *reinterpret_cast<__nv_bfloat162*>(&w.x) = __floats2bfloat162_rn(lo.x + o.x * sigmH(g01.x), lo.y + o.y * sigmH(g01.y));
        *reinterpret_cast<__nv_bfloat162*>(&w.y) = __floats2bfloat162_rn(hi.x + o.z * sigmH(g23.x), hi.y + o.w * sigmH(g23.y));
        *reinterpret_cast<uint2*>(pair + (size_t)pr * C + j * 32 + q0_) = w;
      }
      __syncwarp();
    }
  }
}

// Wout [C][C] (f16, row k column n) -> C / 16 s8 tiles of 16 columns ([16][C] s8, then 16 f32 inverse scales)
template <int C>
__global__ void packK(const half* __restrict__ W, unsigned char* __restrict__ q) {
  const int col = blockIdx.x, T = col / NC, nn = col % NC, k = threadIdx.x;
  __shared__ float mx_[C];
  const float w = __half2float(W[(size_t)k * C + col]);
  mx_[k] = fabsf(w);
  __syncthreads();
  for (int len = C; len > 1;) {
    const int s = (len + 1) / 2;
    if (k + s < len) mx_[k] = fmaxf(mx_[k], mx_[k + s]);
    __syncthreads();
    len = s;
  }
  const float mx = mx_[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* t = q + (size_t)T * Sz<C>::TILE;
  t[(size_t)nn * C + k] = (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(t + (size_t)NC * C)[nn] = mx / 127.f;
}
// (the packed weight of each Wout, kept: a fold's forty-eight)
template <int C> inline const unsigned char* packed(const half* Wout) {
  static LF_TLS std::map<const half*, unsigned char*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wout);
  if (it != made.end()) return it->second;
  unsigned char* d; CK(cudaMalloc(&d, (size_t)(C / NC) * Sz<C>::TILE));
  packK<C><<<C, C, 0, STREAM>>>(Wout, d);
  return made.emplace(Wout, d).first->second;
}
// true where it ran: an Ampere card (int8Tensor) whose SM holds three blocks, a bf16 pair
template <class T2, int C = 256>
inline bool run(const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const T2* t2, float* pair, int L, int Lp, RectMap rm = {}) {
  static const int perSm = [] { int dev = 0, v = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return v; }();
  constexpr int bytes = (int)Sz<C>::smem;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp;
  static const int sms = [] { int dev = 0, v = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev)); return v; }();
  // (from 1.5 blocks an SM: the f16 form's 64-row blocks are ahead below it - 0.87x at 128 tokens, 0.99x at 144, 1.38x at 160)
  // (512 channels from half a block an SM: 1.11x at 96 tokens, 1.38x at 128, where the f16 form is 0.188 ms)
  // (an RTX PRO 6000 with an e4m3 gate - ESMFold2's: triangleOutK at 32-column stages is ahead, the trunk 232.7 against 237.6 ms at
  // 512 residues, 953.8 against 957.7 at 1,024; with the f16 gate - Protenix-2, Chai-1 - this form is, 170 -> 164 ms of a 512-token fold)
  if (i8AtTwo() && !std::is_same_v<T2, half>) return false;
  if (!PAIR16 || !int8Tensor() || (size_t)perSm < (i8AtTwo() ? 2 : C <= 256 ? 3 : 2) * ((size_t)bytes + 1024) || (plane + R - 1) / R * 2 < (size_t)sms * (C <= 256 ? 3 : 1)) return false;
  using PT = __nv_bfloat16;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((triOutI8K<PT, T2, C>), bytes); attr = true; }
  triOutI8K<PT, T2, C><<<(unsigned)((plane + R - 1) / R), NTH, bytes, STREAM>>>(prod, sc, of, packed<C>(Wout), t2, (PT*)pair, L, Lp, rm);
  return true;
}
}  // namespace to8
