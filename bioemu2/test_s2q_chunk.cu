// Regression test for BioEmu2 s2qMixerHalf whole, chunked-unsplit, chunked-split (including uneven final
// sample chunk), progressive-shrink (with exact dimension assertions), already-resident reuse, cold
// weight-mirror VRAM accounting, beyond-tokCap monotonicity, production adaLnQ2SK producer, rank-3 stacked
// weights, negative validation (JobFailure), and unfactored fallback paths (sm_75 non-fused and sm_80+ fused
// packed/unpacked).
// Build (packed):   nvcc -O2 -std=c++17 -arch=sm_<cc> --default-stream per-thread -I. -DLF_BE2_S2Q_PACKED=1 bioemu2/test_s2q_chunk.cu -lcublas -lcublasLt -o /tmp/test_s2q_p1
// Build (unpacked): nvcc -O2 -std=c++17 -arch=sm_<cc> --default-stream per-thread -I. -DLF_BE2_S2Q_PACKED=0 bioemu2/test_s2q_chunk.cu -lcublas -lcublasLt -o /tmp/test_s2q_p0
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include "bioemu2/src/denoise_call.cuh"
using namespace be2;

static void stats(const std::vector<float>& a, const std::vector<float>& b,
                  float& maxAbs, double& relRmsOut, bool& allFinite) {
  maxAbs = 0.f; double num = 0.0, den = 0.0; allFinite = true;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) allFinite = false;
    double d = (double)a[i] - (double)b[i];
    maxAbs = fmaxf(maxAbs, (float)fabs(d));
    num += d * d;
    den += (double)a[i] * (double)a[i];
  }
  relRmsOut = den > 0.0 ? sqrt(num / den) : sqrt(num);
}

struct MemHog {
  void* ptr = nullptr;
  size_t achievedFree = 0;
  bool holdBytes(size_t leaveBytes, size_t maxAllowedFree, bool releaseFirst = true) {
    release();
    if (leaveBytes == 0) {
      size_t fr = 0, tot = 0; deviceMemInfo(&fr, &tot); achievedFree = fr;
      return true;
    }
    if (releaseFirst) releaseScratch();
    CK(cudaStreamSynchronize(STREAM));
    trimPool();
    ++MEM_GEN;
    size_t fr = 0, tot = 0;
    deviceMemInfo(&fr, &tot);
    constexpr size_t GRAN = 2ull << 20;
    if (fr > leaveBytes + GRAN) {
      size_t take = ((fr - leaveBytes) / GRAN) * GRAN;
      CK(cudaMalloc(&ptr, take));
      ++MEM_GEN;
    }
    deviceMemInfo(&fr, &tot);
    achievedFree = fr;
    return maxAllowedFree == 0 || fr <= maxAllowedFree;
  }
  void release() {
    if (ptr) {
      CK(cudaFree(ptr));
      ptr = nullptr;
      ++MEM_GEN;
    }
  }
  ~MemHog() { release(); }
};

struct BufInfo {
  void* ptr = nullptr;
  size_t bytes = 0;
};
static BufInfo scratchInfo(const char* name) {
  auto it = SCRATCH.find(heldAs(name));
  if (it == SCRATCH.end() || !it->second.first) return {};
  return { it->second.first, it->second.second };
}
struct S2QSnap {
  BufInfo sqh, h12t, g, h12, sqha, ascl, uvb, tstat;
  static S2QSnap take() {
    return {
      scratchInfo("be2.dn.sqh"),
      scratchInfo("be2.s2q.h12t"),
      scratchInfo("be2.tr.g"),
      scratchInfo("be2.tr.h12"),
      scratchInfo("be2.s2q.sqha"),
      scratchInfo("be2.s2q.ascl"),
      scratchInfo("be2.s2q.uvb"),
      scratchInfo("be2.s2q.tstat")
    };
  }
  bool sameFactored(const S2QSnap& o) const {
    auto eq = [](BufInfo a, BufInfo b) { return a.ptr == b.ptr && a.bytes == b.bytes; };
    return eq(sqh, o.sqh) && eq(h12t, o.h12t) && eq(g, o.g) && eq(h12, o.h12) &&
           eq(sqha, o.sqha) && eq(ascl, o.ascl) && eq(uvb, o.uvb) && eq(tstat, o.tstat);
  }
};

struct TestCfg {
  const char* name;
  int S, T, N, I, Co;
  const char* expectMode;
  bool passMap = true;
  bool canonical = true;
  bool usePre = true;
  size_t leaveBytes = 0;
  size_t maxFreeBytes = 0;
  bool compareWhole = false;
  bool preAllocTr = false;
  bool checkResidentReuse = false;
  bool useAdaLnQ2SK = false;
  const char* weightPrefix = "test/";
  int layer = -1;
  size_t expectTokBufRows = 0;   // 0 = skip exact check
  size_t expectAtomBufRows = 0;  // 0 = skip exact check
};

static bool runTestCase(const TestCfg& cfg) {
  const int S = cfg.S, T = cfg.T, N = cfg.N, I = cfg.I, Co = cfg.Co;
  const int C = 896, Dt = 768, Ca = 128, ldgA = 6 * Ca, ldc = 2 * C + Ca;
  const size_t RN = (size_t)S * N, RT = (size_t)S * T;
  std::mt19937 rng(42 + S * 7 + T * 13 + N + (cfg.layer + 2) * 31);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  const size_t condRows = cfg.passMap ? (size_t)(T + 1) : RN;
  std::vector<float> hA(RT * Dt), hQ(RN * Ca), hTAtom(RN * Ca);
  std::vector<float> hGateA(condRows * ldgA);
  std::vector<float> hAlpha(condRows * ldc), hBeta(condRows * ldc);
  for (auto& v : hA) v = dist(rng);
  for (auto& v : hQ) v = dist(rng);
  for (auto& v : hTAtom) v = dist(rng);
  for (auto& v : hGateA) v = dist(rng);
  for (auto& v : hAlpha) v = dist(rng) * 0.25f;
  for (auto& v : hBeta) v = dist(rng) * 0.25f;

  std::vector<int> hAtomTok(N), hAtomPad(N), hMap(RN), hCentre(T);
  const int nLive = std::max(T, N - std::max(1, N / 10));
  for (int i = 0; i < N; ++i) {
    if (i < nLive) {
      hAtomPad[i] = 1;
      hAtomTok[i] = (int)(((size_t)i * (size_t)T) / (size_t)nLive);
    } else {
      hAtomPad[i] = 0;
      hAtomTok[i] = cfg.canonical ? -1 : (i % T);
    }
  }
  for (int t = 0; t < T; ++t) {
    int c = (int)(((size_t)t * (size_t)nLive) / (size_t)T);
    hAtomPad[c] = 1;
    hAtomTok[c] = t;
    hCentre[t] = c;
  }
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < N; ++i) {
      hMap[(size_t)s * N + i] = cfg.canonical ? (hAtomPad[i] ? hAtomTok[i] : T) : (hAtomPad[i] ? ((hAtomTok[i] + 1) % T) : T);
    }
  }

  float *dA, *dQ1, *dQ2, *dQ3, *dTAtom, *dGateA, *dAlpha, *dBeta, *dOutRef, *dOutWhole, *dOutNew;
  int *dAtomTok, *dAtomPad, *dMap = nullptr;
  CK(cudaMalloc(&dA, hA.size() * 4));
  CK(cudaMalloc(&dQ1, hQ.size() * 4));
  CK(cudaMalloc(&dQ2, hQ.size() * 4));
  CK(cudaMalloc(&dQ3, hQ.size() * 4));
  CK(cudaMalloc(&dTAtom, hTAtom.size() * 4));
  CK(cudaMalloc(&dGateA, hGateA.size() * 4));
  CK(cudaMalloc(&dAlpha, hAlpha.size() * 4));
  CK(cudaMalloc(&dBeta, hBeta.size() * 4));
  CK(cudaMalloc(&dAtomTok, N * 4));
  CK(cudaMalloc(&dAtomPad, N * 4));
  if (cfg.passMap) CK(cudaMalloc(&dMap, RN * 4));
  CK(cudaMalloc(&dOutRef, RN * Co * 4));
  CK(cudaMalloc(&dOutWhole, RN * Co * 4));
  CK(cudaMalloc(&dOutNew, RN * Co * 4));

  CK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQ1, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQ2, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQ3, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dTAtom, hTAtom.data(), hTAtom.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dGateA, hGateA.data(), hGateA.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAlpha, hAlpha.data(), hAlpha.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dBeta, hBeta.data(), hBeta.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAtomTok, hAtomTok.data(), N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAtomPad, hAtomPad.data(), N * 4, cudaMemcpyHostToDevice));
  if (dMap) CK(cudaMemcpy(dMap, hMap.data(), RN * 4, cudaMemcpyHostToDevice));

  // Optional production adaLnQ2SK producer buffers (also updates dA in place just like denoise())
  float *dTTok = nullptr, *dGateT = nullptr, *dCsc = nullptr;
  int *dCentre = nullptr, *dTokMap = nullptr;
  half *dQsh = nullptr;
  std::vector<float> hAForRef = hA, hQshRef;
  if (cfg.useAdaLnQ2SK) {
    const int ldgT = 6 * Dt, ldcS = 2 * C + Dt;
    std::vector<float> hTTok(RT * Dt), hGateT((size_t)(T + 1) * ldgT), hCsc((size_t)(T + 1) * ldcS);
    std::vector<int> hTokMap(RT);
    for (auto& v : hTTok) v = dist(rng) * 0.25f;
    for (auto& v : hGateT) v = dist(rng) * 0.25f;
    for (auto& v : hCsc) v = dist(rng) * 0.25f;
    for (size_t r = 0; r < RT; ++r) hTokMap[r] = (int)(r % (size_t)T);
    CK(cudaMalloc(&dTTok, hTTok.size() * 4));
    CK(cudaMalloc(&dGateT, hGateT.size() * 4));
    CK(cudaMalloc(&dCsc, hCsc.size() * 4));
    CK(cudaMalloc(&dCentre, T * 4));
    CK(cudaMalloc(&dTokMap, RT * 4));
    CK(cudaMalloc(&dQsh, RT * C * sizeof(half)));
    CK(cudaMemcpy(dTTok, hTTok.data(), hTTok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGateT, hGateT.data(), hGateT.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dCsc, hCsc.data(), hCsc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dCentre, hCentre.data(), T * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTokMap, hTokMap.data(), RT * 4, cudaMemcpyHostToDevice));
    // Compute host references for updated a AND adaLnQ2SK's dQsh (testing the centre-atom conditioning lookup).
    hQshRef.resize(RT * C);
    for (size_t r = 0; r < RT; ++r) {
      const size_t s = r / (size_t)T;
      const int tl = (int)(r - s * (size_t)T);
      const int tr = hTokMap[r];
      const size_t caRow = s * (size_t)N + (size_t)hCentre[tl];
      const int caCr = hMap[caRow];
      float rowBuf[896];
      double sum = 0.0;
      for (int c = 0; c < Ca; ++c) {
        float v = hQ[caRow * Ca + c] + hGateA[(size_t)caCr * ldgA + c] * hTAtom[caRow * Ca + c];
        rowBuf[c] = v;
        sum += v;
      }
      for (int c = 0; c < Dt; ++c) {
        float v = hA[r * Dt + c] + hGateT[(size_t)tr * ldgT + c] * hTTok[r * Dt + c];
        hAForRef[r * Dt + c] = v;
        rowBuf[Ca + c] = v;
        sum += v;
      }
      const double mean = sum / (double)C;
      double var = 0.0;
      for (int c = 0; c < C; ++c) { double d = (double)rowBuf[c] - mean; var += d * d; }
      const float inv = 1.f / sqrtf((float)(var / (double)C) + 1e-5f);
      for (int c = 0; c < C; ++c) {
        float n = (rowBuf[c] - (float)mean) * inv;
        hQshRef[r * C + c] = n * (1.f + hCsc[(size_t)tr * ldcS + c]) + hCsc[(size_t)tr * ldcS + C + c];
      }
    }
  }

  // Reference 1: unfactored adaLnS2QK<half> + transitionHalf (using updated a if useAdaLnQ2SK)
  if (cfg.useAdaLnQ2SK) CK(cudaMemcpy(dA, hAForRef.data(), hAForRef.size() * 4, cudaMemcpyHostToDevice));
  half* sqh = scratch<half>("test.sqh", RN * C);
  adaLnS2QK<half><<<(unsigned)((RN + 3) / 4), 128, 0, STREAM>>>(
      dA, dQ1, dTAtom, dGateA, ldgA, dAtomTok, dAtomPad, sqh, RN, N, T, dAlpha, dBeta, ldc, dMap);
  transitionHalf(nullptr, sqh, dOutRef, RN, C, cfg.weightPrefix, cfg.layer, false, false, 0);
  CK(cudaStreamSynchronize(STREAM));
  std::vector<float> ref(RN * Co), q1(RN * 128);
  CK(cudaMemcpy(ref.data(), dOutRef, ref.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(q1.data(), dQ1, q1.size() * 4, cudaMemcpyDeviceToHost));

  // Reference 2: unconstrained whole factored (and explicitly assert WHOLE executed!)
  std::vector<float> wholeOut;
  bool wholeRefOk = true;
  const size_t Rtok = RT + 2 * ((size_t)T + 1);
  if (cfg.compareWhole) {
    releaseScratch();
    s2qMixerHalf(dA, dQ3, dTAtom, dGateA, ldgA, dAtomTok, dAtomPad,
                 dOutWhole, RN, N, T, RT, dAlpha, dBeta, ldc, dMap, cfg.weightPrefix, cfg.layer,
                 nullptr, nullptr, cfg.canonical);
    CK(cudaStreamSynchronize(STREAM));
    const S2QSnap wholeSnap = S2QSnap::take();
    wholeRefOk = (wholeSnap.sqh.bytes == 0 &&
                  wholeSnap.g.bytes >= RN * (size_t)I * 2 &&
                  wholeSnap.h12t.bytes == Rtok * 2 * (size_t)I * 2);
    wholeOut.resize(RN * Co);
    CK(cudaMemcpy(wholeOut.data(), dOutWhole, wholeOut.size() * 4, cudaMemcpyDeviceToHost));
  }

  // Restore original dA if production adaLnQ2SK will update it
  if (cfg.useAdaLnQ2SK) CK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));

  releaseScratch();
  const size_t chunk = std::max<size_t>(1, ((size_t)128 << 20) / (4 * (size_t)I * 2));
  if (cfg.preAllocTr) {
    (void)scratch<half>("be2.tr.g", chunk * (size_t)I);
    (void)scratch<half>("be2.tr.h12", chunk * 2 * (size_t)I);
  }
  half* preUvb = nullptr; float4* preTs = nullptr;
  bool qshOk = true;
  if (cfg.usePre && cfg.passMap) {
    preUvb = scratch<half>("test.uvb", Rtok * 768);
    preTs = scratch<float4>("test.tstat", RT);
    if (cfg.useAdaLnQ2SK) {
      CK(cudaMemset(dQsh, 0xFF, RT * C * sizeof(half)));
      adaLnQ2SK<half><<<(unsigned)((Rtok + 3) / 4), 128, 0, STREAM>>>(
          dQ2, dTAtom, dGateA, ldgA, dMap, dA, dTTok, dGateT, 6 * Dt, dCentre,
          dQsh, RT, N, T, dCsc, dCsc + C, 2 * C + Dt, dTokMap,
          preUvb, preTs, dAlpha, dBeta, ldc);
    } else {
      prepS2QTokK<<<(unsigned)((Rtok + 3) / 4), 128, 0, STREAM>>>(dA, preUvb, preTs, RT, T, dAlpha, dBeta, ldc);
    }
    CK(cudaStreamSynchronize(STREAM));
    if (cfg.useAdaLnQ2SK) {
      std::vector<half> hQshGotH(RT * C);
      CK(cudaMemcpy(hQshGotH.data(), dQsh, RT * C * sizeof(half), cudaMemcpyDeviceToHost));
      std::vector<float> hQshGot(RT * C);
      for (size_t i = 0; i < RT * C; ++i) hQshGot[i] = __half2float(hQshGotH[i]);
      float qshMax = 0.f; double qshRrms = 0.0; bool qshFin = true;
      stats(hQshRef, hQshGot, qshMax, qshRrms, qshFin);
      qshOk = qshFin && qshMax < 2e-2f && qshRrms < 1e-2;
    }
  }
  MemHog hog;
  bool memSetupOk = (cfg.leaveBytes == 0) || hog.holdBytes(cfg.leaveBytes, cfg.maxFreeBytes, false);

  auto validateRun = [&](const std::vector<float>& got, const std::vector<float>& qGot,
                         const char* actualMode, float& maxAbs, double& rrms, float& wMax, double& wrrms, float& qMax) -> bool {
    bool fin = true, qfin = true, wfin = true;
    stats(ref, got, maxAbs, rrms, fin);
    double qrrms = 0.0;
    stats(q1, qGot, qMax, qrrms, qfin);
    wMax = 0.f; wrrms = 0.0;
    if (cfg.compareWhole) stats(wholeOut, got, wMax, wrrms, wfin);
    const bool wholeOk = !cfg.compareWhole || (wholeRefOk && wMax < 2e-3f && wrrms < 1e-4);
    const bool fallbackExact = (strcmp(actualMode, "FALLBACK") != 0) || (maxAbs == 0.f);
    return fin && qfin && wfin && maxAbs < 2e-2f && rrms < 2e-2 && qMax < 1e-6f && qrrms < 1e-6 && wholeOk && fallbackExact;
  };

  // Poison output with NaN before initial execution and validate its outputs independently.
  CK(cudaMemset(dOutNew, 0xFF, RN * Co * sizeof(float)));
  s2qMixerHalf(dA, dQ2, dTAtom, dGateA, ldgA, dAtomTok, dAtomPad,
               dOutNew, RN, N, T, RT, dAlpha, dBeta, ldc, dMap, cfg.weightPrefix, cfg.layer,
               preUvb, preTs, cfg.canonical);
  CK(cudaStreamSynchronize(STREAM));

  const S2QSnap snap1 = S2QSnap::take();
  const char* actualMode = "UNKNOWN";
  if (snap1.sqh.bytes > 0 && snap1.h12t.bytes == 0) actualMode = "FALLBACK";
  else if (snap1.g.bytes >= RN * (size_t)I * 2 && snap1.h12t.bytes == Rtok * 2 * (size_t)I * 2) actualMode = "WHOLE";
  else if (snap1.g.bytes < RN * (size_t)I * 2 && snap1.h12t.bytes == Rtok * 2 * (size_t)I * 2) actualMode = "CHUNK_UNSPLIT";
  else if (snap1.g.bytes < RN * (size_t)I * 2 && snap1.h12t.bytes < Rtok * 2 * (size_t)I * 2 && snap1.h12t.bytes > 0) actualMode = "CHUNK_SPLIT";

  const size_t gotTokRows = snap1.h12t.bytes / (2 * (size_t)I * sizeof(half));
  const size_t gotAtomRows = snap1.g.bytes / ((size_t)I * sizeof(half));
  const bool dimOk = (!cfg.expectTokBufRows || gotTokRows == cfg.expectTokBufRows) &&
                     (!cfg.expectAtomBufRows || gotAtomRows == cfg.expectAtomBufRows);

  std::vector<float> got1(RN * Co), q2_1(RN * 128);
  CK(cudaMemcpy(got1.data(), dOutNew, got1.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(q2_1.data(), dQ2, q2_1.size() * 4, cudaMemcpyDeviceToHost));
  float maxAbs = 0.f, wMax = 0.f, qMax = 0.f; double rrms = 0.0, wrrms = 0.0;
  bool run1Ok = validateRun(got1, q2_1, actualMode, maxAbs, rrms, wMax, wrrms, qMax);

  // Independently validate resident reuse: drop free memory below reserve, poison dOutNew,
  // re-run, and assert every scratch pointer/capacity stayed unchanged AND outputs match bit-for-bit.
  bool residentOk = true;
  if (cfg.checkResidentReuse) {
    MemHog hog2;
    hog.release();
    size_t frNow = 0, totNow = 0; deviceMemInfo(&frNow, &totNow);
    const size_t tightTarget = std::min<size_t>(256ull << 20, (spareKept(totNow, 8) + LEVER_FLOOR) / 4);
    (void)hog2.holdBytes(tightTarget, 0, false);
    CK(cudaMemcpy(dQ2, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dOutNew, 0xFF, RN * Co * sizeof(float)));
    s2qMixerHalf(dA, dQ2, dTAtom, dGateA, ldgA, dAtomTok, dAtomPad,
                 dOutNew, RN, N, T, RT, dAlpha, dBeta, ldc, dMap, cfg.weightPrefix, cfg.layer,
                 preUvb, preTs, cfg.canonical);
    CK(cudaStreamSynchronize(STREAM));
    const S2QSnap snap2 = S2QSnap::take();
    std::vector<float> got2(RN * Co), q2_2(RN * 128);
    CK(cudaMemcpy(got2.data(), dOutNew, got2.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q2_2.data(), dQ2, q2_2.size() * 4, cudaMemcpyDeviceToHost));
    float m2 = 0.f, wm2 = 0.f, qm2 = 0.f; double r2 = 0.0, wr2 = 0.0;
    const bool run2Ok = validateRun(got2, q2_2, actualMode, m2, r2, wm2, wr2, qm2);
    const bool bitEq = (memcmp(got1.data(), got2.data(), got1.size() * 4) == 0);
    residentOk = snap1.sameFactored(snap2) && run2Ok && bitEq;
    hog2.release();
  }

  const bool useFused = (2 * I) % 128 == 0 && ccMajor() >= 8 && fitsSmem(S2Q_SMEM);
  const bool fusedBufOk = (!useFused || cfg.preAllocTr || strcmp(actualMode, "FALLBACK") == 0 || snap1.h12.bytes == 0);
  const bool modeOk = (strcmp(actualMode, cfg.expectMode) == 0);
  printf("%-28s mode=%-13s(exp=%-13s ok=%d dim=%d mem=%d res=%d fbuf=%d wref=%d qsh=%d) tok=%zu atom=%zu vsUnfac(max=%.5f rrms=%.2e) vsWhole(max=%.2e rrms=%.2e) qMax=%.1e\n",
         cfg.name, actualMode, cfg.expectMode, modeOk ? 1 : 0, dimOk ? 1 : 0, memSetupOk ? 1 : 0, residentOk ? 1 : 0,
         fusedBufOk ? 1 : 0, wholeRefOk ? 1 : 0, qshOk ? 1 : 0, gotTokRows, gotAtomRows, maxAbs, rrms, wMax, wrrms, qMax);

  hog.release();
  if (dTTok) cudaFree(dTTok);
  if (dGateT) cudaFree(dGateT);
  if (dCsc) cudaFree(dCsc);
  if (dCentre) cudaFree(dCentre);
  if (dTokMap) cudaFree(dTokMap);
  if (dQsh) cudaFree(dQsh);
  cudaFree(dA); cudaFree(dQ1); cudaFree(dQ2); cudaFree(dQ3); cudaFree(dTAtom);
  cudaFree(dGateA); cudaFree(dAlpha); cudaFree(dBeta);
  cudaFree(dAtomTok); cudaFree(dAtomPad); if (dMap) cudaFree(dMap);
  cudaFree(dOutRef); cudaFree(dOutWhole); cudaFree(dOutNew);
  return modeOk && dimOk && memSetupOk && residentOk && fusedBufOk && wholeRefOk && qshOk && run1Ok;
}

template <class Fn>
static bool expectJobFail(const char* label, Fn&& fn, const char* expectSubstr = nullptr) {
  struct ThrowGuard {
    bool prev;
    ThrowGuard() : prev(lfdone::failThrows) { lfdone::failThrows = true; }
    ~ThrowGuard() { lfdone::failThrows = prev; }
  } guard;
  try {
    fn();
    printf("FAIL negative test did not throw JobFailure: %s\n", label);
    return false;
  } catch (const JobFailure& e) {
    if (expectSubstr && std::strstr(e.what(), expectSubstr) == nullptr) {
      printf("FAIL negative test wrong JobFailure message (%s): got '%s', want '%s'\n",
             label, e.what(), expectSubstr);
      return false;
    }
    return true;
  }
}

int main() {
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  const int C = 896, I = 3584, Co = 128;
  const size_t w12El = (size_t)I * C, w3El = (size_t)Co * I;
  const size_t oneSetEl = w12El * 2 + w3El;
  // Allocate 4 sets: [0]=cold mirror test (rank 2), [1]=warm rank-2 test, [2..3]=rank-3 2-layer stacked test
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
  Segment seg{};
  seg.bytes = 4 * oneSetEl * sizeof(float);
  seg.deviceBytes = seg.bytes;
  CK(cudaMalloc(&seg.device, seg.bytes));
  std::vector<float> wbuf(4 * oneSetEl);
  for (auto& v : wbuf) v = dist(rng);
  CK(cudaMemcpy(seg.device, wbuf.data(), seg.bytes, cudaMemcpyHostToDevice));
  M.segs.push_back(std::move(seg));

  auto addW2 = [&](const std::string& name, size_t off, int d0, int d1) {
    M.index[SCOPE + name] = Entry{'t', off, (size_t)d0 * d1, 0.0, 0, off, -1};
    M.index[SCOPE + name + "#r"] = Entry{'m', 0, 0, 2.0, 0, 0, -1};
    M.index[SCOPE + name + "#0"] = Entry{'m', 0, 0, (double)d0, 0, 0, -1};
    M.index[SCOPE + name + "#1"] = Entry{'m', 0, 0, (double)d1, 0, 0, -1};
  };
  auto addW3 = [&](const std::string& name, size_t off, int nL, int d0, int d1) {
    M.index[SCOPE + name] = Entry{'t', off, (size_t)nL * (size_t)d0 * d1, 0.0, 0, off, -1};
    M.index[SCOPE + name + "#r"] = Entry{'m', 0, 0, 3.0, 0, 0, -1};
    M.index[SCOPE + name + "#0"] = Entry{'m', 0, 0, (double)nL, 0, 0, -1};
    M.index[SCOPE + name + "#1"] = Entry{'m', 0, 0, (double)d0, 0, 0, -1};
    M.index[SCOPE + name + "#2"] = Entry{'m', 0, 0, (double)d1, 0, 0, -1};
  };
  // Set 0: cold mirror test
  addW2("cold/fc1/weight", 0, I, C);
  addW2("cold/fc2/weight", w12El, I, C);
  addW2("cold/fc3/weight", w12El * 2, Co, I);
  // Set 1: main rank-2 test
  addW2("test/fc1/weight", oneSetEl, I, C);
  addW2("test/fc2/weight", oneSetEl + w12El, I, C);
  addW2("test/fc3/weight", oneSetEl + w12El * 2, Co, I);
  // Sets 2..3: rank-3 stacked 2-layer test
  addW3("stack/fc1/weight", 2 * oneSetEl, 2, I, C);
  addW3("stack/fc2/weight", 2 * oneSetEl + 2 * w12El, 2, I, C);
  addW3("stack/fc3/weight", 2 * oneSetEl + 4 * w12El, 2, Co, I);
  // Malformed stacked set: inconsistent layer counts (fc1=2, fc2=1, fc3=2)
  addW3("badstack/fc1/weight", 2 * oneSetEl, 2, I, C);
  addW3("badstack/fc2/weight", 2 * oneSetEl + 2 * w12El, 1, I, C);
  addW3("badstack/fc3/weight", 2 * oneSetEl + 4 * w12El, 2, Co, I);

  size_t fr = 0, tot = 0; deviceMemInfo(&fr, &tot);
  const size_t baseSpare = spareKept(tot, 8) + LEVER_FLOOR;
  printf("GPU cc=%d.%d tot=%zuMB free=%zuMB spare+floor=%zuMB\n",
         ccMajor(), ccOf() % 10, tot >> 20, fr >> 20, baseSpare >> 20);

  bool ok = true;

  // m1 cold weight-mirror planning test: before ANY wpool<half> chunk exists, cold/ needs a 256 MiB wpool
  // slab on top of WHOLE (~135 MiB). With baseSpare + 200 MiB free, WHOLE must NOT be selected!
  {
    const size_t coldNeed = wpoolAllocBytes<half>({2 * w12El, w3El});
    const bool coldPredOk = (coldNeed == (256ull << 20));
    const int S = 8, T = 255, N = 2040;
    const size_t RN = (size_t)S * N, RT = (size_t)S * T, Rtok = RT + 2 * ((size_t)T + 1);
    float *dA, *dQ, *dTAtom, *dGateA, *dAlpha, *dBeta, *dOut;
    int *dAtomTok, *dAtomPad, *dMap;
    CK(cudaMalloc(&dA, RT * 768 * 4)); CK(cudaMemset(dA, 0, RT * 768 * 4));
    CK(cudaMalloc(&dQ, RN * 128 * 4)); CK(cudaMemset(dQ, 0, RN * 128 * 4));
    CK(cudaMalloc(&dTAtom, RN * 128 * 4)); CK(cudaMemset(dTAtom, 0, RN * 128 * 4));
    CK(cudaMalloc(&dGateA, (T + 1) * 768 * 4)); CK(cudaMemset(dGateA, 0, (T + 1) * 768 * 4));
    CK(cudaMalloc(&dAlpha, (T + 1) * (2 * C + 128) * 4)); CK(cudaMemset(dAlpha, 0, (T + 1) * (2 * C + 128) * 4));
    CK(cudaMalloc(&dBeta, (T + 1) * (2 * C + 128) * 4)); CK(cudaMemset(dBeta, 0, (T + 1) * (2 * C + 128) * 4));
    CK(cudaMalloc(&dOut, RN * Co * 4));
    std::vector<int> hTok(N, 0), hPad(N, 1), hMap(RN, 0);
    CK(cudaMalloc(&dAtomTok, N * 4)); CK(cudaMemcpy(dAtomTok, hTok.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dAtomPad, N * 4)); CK(cudaMemcpy(dAtomPad, hPad.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dMap, RN * 4)); CK(cudaMemcpy(dMap, hMap.data(), RN * 4, cudaMemcpyHostToDevice));
    // Pre-allocate factored scratch except be2.tr.g (111.6 MiB for WHOLE): with 200 MiB above baseSpare,
    // WHOLE would fit on scratch alone (111.6 <= 200 MiB) but MUST decline once cold 256 MiB wpool is counted!
    (void)scratch<half>("be2.s2q.h12t", Rtok * 2 * (size_t)I);
    (void)scratch<half>("be2.tr.h12", RN * 2 * (size_t)I);
    (void)scratch<half>("be2.s2q.sqha", RN * 128);
    (void)scratch<float2>("be2.s2q.ascl", RN);
    (void)scratch<half>("be2.s2q.uvb", Rtok * 768);
    (void)scratch<float4>("be2.s2q.tstat", RT);
    MemHog hog;
    bool memOk = hog.holdBytes(baseSpare + (200ull << 20), baseSpare + (220ull << 20), false);
    s2qMixerHalf(dA, dQ, dTAtom, dGateA, 768, dAtomTok, dAtomPad, dOut, RN, N, T, RT,
                 dAlpha, dBeta, 2 * C + 128, dMap, "cold/", -1, nullptr, nullptr, true);
    CK(cudaStreamSynchronize(STREAM));
    const S2QSnap coldSnap = S2QSnap::take();
    const bool declinedWhole = (coldSnap.g.bytes == 128 * (size_t)I * sizeof(half));
    const float* coldW1 = P("cold/fc1/weight");
    const float* coldW3 = P("cold/fc3/weight");
    const bool warmCacheOk = (interleavedSwigluMirrors().count(coldW1) == 1 &&
                              mirrors<half>().count(coldW3) == 1 &&
                              wpoolAllocBytes<half>({2 * w12El, w3El}) == 0);
    printf("%-28s coldNeed=%zuMB declinedWhole=%d mem=%d cache=%d ok=%d\n",
           "m1 cold mirror budget", coldNeed >> 20, declinedWhole ? 1 : 0, memOk ? 1 : 0, warmCacheOk ? 1 : 0,
           (coldPredOk && declinedWhole && memOk && warmCacheOk) ? 1 : 0);
    ok &= coldPredOk && declinedWhole && memOk && warmCacheOk;
    hog.release();
    cudaFree(dA); cudaFree(dQ); cudaFree(dTAtom); cudaFree(dGateA);
    cudaFree(dAlpha); cudaFree(dBeta); cudaFree(dOut);
    cudaFree(dAtomTok); cudaFree(dAtomPad); cudaFree(dMap);
    releaseScratch();
  }

  // RN == 0 && RT == 0 early return
  s2qMixerHalf(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
               nullptr, 0, 0, 0, 0, nullptr, nullptr, 0, nullptr, "test/", -1);

  // Negative validation & extreme-OOM tests (B1/M1/M3/M4/m2/m3/m5): all must fail closed via JobFailure
  {
    bool negOk = true;
    negOk &= expectJobFail("wrong rank (layer=0 on rank-2)", [&] {
      validateS2QMixerWeights("test/", 0, 0);
    });
    negOk &= expectJobFail("wrong rank (layer=-1 on rank-3)", [&] {
      validateS2QMixerWeights("stack/", 0, -1);
    });
    negOk &= expectJobFail("inconsistent stacked layer counts", [&] {
      validateS2QMixerWeights("badstack/", 2);
    });
    negOk &= expectJobFail("layer count mismatch vs denoiser", [&] {
      validateS2QMixerWeights("stack/", 3);
    });
    // Prefix-layer check used by denoise()/denoiseVjp() allows 1 <= d.layers <= nL1 (e.g. test_bioemu2den --layers)
    negOk &= (validateS2QMixerWeights("stack/", -1, 0) == I);
    negOk &= (validateS2QMixerWeights("stack/", -1, 1) == I);
    negOk &= expectJobFail("layer out of range", [&] {
      validateS2QMixerWeights("stack/", -1, 2);
    });
    negOk &= expectJobFail("layer < -1", [&] {
      validateS2QMixerWeights("test/", 0, -2);
    });
    // M3: denoiser layer count > 16 (WinBiasPtrs fixed size 16) must fail via JobFailure
    {
      Denoiser dBad{};
      dBad.T = 4; dBad.N = 32; dBad.layers = 17;
      negOk &= expectJobFail("denoise d.layers > 16", [&] {
        denoise(dBad, nullptr, 1.0f, nullptr);
      });
    }
    // Missing or fractional metadata must fail via JobFailure (not lfExit/UB)
    M.index[SCOPE + "badmeta/fc1/weight"] = Entry{'t', oneSetEl, w12El, 0.0, 0, oneSetEl, -1};
    M.index[SCOPE + "badmeta/fc2/weight"] = Entry{'t', oneSetEl + w12El, w12El, 0.0, 0, oneSetEl + w12El, -1};
    M.index[SCOPE + "badmeta/fc3/weight"] = Entry{'t', oneSetEl + 2 * w12El, w3El, 0.0, 0, oneSetEl + 2 * w12El, -1};
    negOk &= expectJobFail("missing #r metadata", [&] {
      validateS2QMixerWeights("badmeta/", 0, -1);
    });
    M.index[SCOPE + "badmeta/fc1/weight#r"] = Entry{'m', 0, 0, 2.5, 0, 0, -1};
    M.index[SCOPE + "badmeta/fc2/weight#r"] = Entry{'m', 0, 0, 2.0, 0, 0, -1};
    M.index[SCOPE + "badmeta/fc3/weight#r"] = Entry{'m', 0, 0, 2.0, 0, 0, -1};
    negOk &= expectJobFail("fractional #r metadata", [&] {
      validateS2QMixerWeights("badmeta/", 0, -1);
    });
    // validateJobInputs checks (B1/M3/M4/m3): integer inputs have kind=='i' (matching bioemu2_export.h).
    // Supply full N=33 entries so ONLY 33 % WQ != 0 fails the alignment test!
    const int Ncap = 33, Nvalid = 32, Tbad = 4, Smsa = 6;
    const size_t stLen = (size_t)Smsa * (size_t)Tbad;
    std::vector<int> hIdx(Ncap * 3 + Tbad * 2 + stLen);
    int* tok = hIdx.data();
    int* pad = tok + Ncap;
    int* amask = pad + Ncap;
    int* cen = amask + Ncap;
    int* tpad = cen + Tbad;
    int* msaArr = tpad + Tbad;
    for (int i = 0; i < Ncap; ++i) { tok[i] = i % Tbad; pad[i] = 1; amask[i] = 1; }
    for (int t = 0; t < Tbad; ++t) { cen[t] = t; tpad[t] = 1; }
    for (size_t k = 0; k < stLen; ++k) msaArr[k] = (int)(k % 33);
    msaArr[stLen - 1] = 32;  // max valid MSA residue class [0, 33)
    Segment iseg{};
    iseg.data = reinterpret_cast<const float*>(hIdx.data());
    iseg.bytes = hIdx.size() * sizeof(int);
    const int segId = (int)M.segs.size();
    M.segs.push_back(std::move(iseg));
    M.index["token_idx_at_atom"] = Entry{'i', 0, (size_t)Ncap, 0.0, segId, 0, -1};
    M.index["atom_pad_mask"] = Entry{'i', (size_t)Ncap, (size_t)Ncap, 0.0, segId, (size_t)Ncap, -1};
    M.index["atom_mask"] = Entry{'i', (size_t)2 * Ncap, (size_t)Ncap, 0.0, segId, (size_t)2 * Ncap, -1};
    M.index["token_center_atom_index"] = Entry{'i', (size_t)3 * Ncap, (size_t)Tbad, 0.0, segId, (size_t)3 * Ncap, -1};
    M.index["token_pad_mask"] = Entry{'i', (size_t)3 * Ncap + Tbad, (size_t)Tbad, 0.0, segId, (size_t)3 * Ncap + Tbad, -1};
    validateJobInputs(Tbad, Nvalid);  // valid baseline
    M.index["token_idx_at_atom"].kind = 't';
    negOk &= expectJobFail("wrong kind 't' on integer token_idx_at_atom", [&] { validateJobInputs(Tbad, Nvalid); });
    M.index["token_idx_at_atom"].kind = 'm';
    negOk &= expectJobFail("wrong kind 'm' on integer token_idx_at_atom", [&] { validateJobInputs(Tbad, Nvalid); });
    M.index["token_idx_at_atom"].kind = 'i';
    negOk &= expectJobFail("N not multiple of WQ (with 33 full entries)", [&] { validateJobInputs(Tbad, 33); });
    M.index["atom_mask"].length = (size_t)(Nvalid - 1);
    negOk &= expectJobFail("truncated atom_mask", [&] { validateJobInputs(Tbad, Nvalid); });
    M.index["atom_mask"].length = (size_t)Ncap;
    M.index["token_pad_mask"].length = (size_t)(Tbad - 1);
    negOk &= expectJobFail("truncated token_pad_mask", [&] { validateJobInputs(Tbad, Nvalid); });
    M.index["token_pad_mask"].length = (size_t)Tbad;
    cen[0] = Nvalid;
    negOk &= expectJobFail("centre >= N", [&] { validateJobInputs(Tbad, Nvalid); });
    cen[0] = 1;  // belongs to token 1, not token 0
    negOk &= expectJobFail("cross-token centre", [&] { validateJobInputs(Tbad, Nvalid); });
    cen[0] = 0; pad[0] = 0;
    negOk &= expectJobFail("padding centre", [&] { validateJobInputs(Tbad, Nvalid); });
    pad[0] = 1;
    // RowMaps (samples, T, N) cache invalidation check
    {
      forgetRowMaps();
      const RowMaps& rm1 = rowMaps(1, Tbad, Nvalid);
      negOk &= (rm1.samples == 1 && rm1.T == Tbad && rm1.N == Nvalid && rm1.atomTok != nullptr);
      // Rebuild with a smaller T (same samples=1 and N=Nvalid) must invalidate the cached RowMaps
      for (int i = 0; i < Nvalid; ++i) tok[i] = i % 2;
      const RowMaps& rm2 = rowMaps(1, 2, Nvalid);
      negOk &= (rm2.samples == 1 && rm2.T == 2 && rm2.N == Nvalid && rm2.atomTok != nullptr);
      for (int i = 0; i < Ncap; ++i) tok[i] = i % Tbad;
      forgetRowMaps();
    }
    // M4: validateMsaInputs positive & negative checks (including msa element range [0, 33) and S*Tp <= INT_MAX bound)
    const size_t msaOff = (size_t)(Ncap * 3 + Tbad * 2);
    M.index["msa"] = Entry{'i', msaOff, stLen, 0.0, segId, msaOff, -1};
    M.index["has_deletion"] = Entry{'i', 0, stLen, 0.0, segId, 0, -1};
    M.index["msa_paired"] = Entry{'i', 0, stLen, 0.0, segId, 0, -1};
    M.index["deletion_value"] = Entry{'t', 0, stLen, 0.0, segId, 0, -1};
    validateMsaInputs(Tbad, Smsa, 4);  // valid baseline (includes class 32)
    msaArr[0] = -1;
    negOk &= expectJobFail("MSA element < 0", [&] { validateMsaInputs(Tbad, Smsa, 4); }, "outside [0, 33)");
    msaArr[0] = 33;
    negOk &= expectJobFail("MSA element >= 33", [&] { validateMsaInputs(Tbad, Smsa, 4); }, "outside [0, 33)");
    msaArr[0] = 0;
    negOk &= expectJobFail("MSA S <= 0", [&] { validateMsaInputs(Tbad, 0, 1); }, "invalid MSA geometry");
    negOk &= expectJobFail("MSA T > INT_MAX/32", [&] { validateMsaInputs(INT_MAX / 32 + 1, 1, 1); }, "invalid MSA geometry");
    negOk &= expectJobFail("MSA S > INT_MAX/32", [&] { validateMsaInputs(1, INT_MAX / 32 + 1, 1); }, "invalid MSA geometry");
    negOk &= expectJobFail("MSA nValidRows <= 0", [&] { validateMsaInputs(Tbad, Smsa, 0); }, "invalid MSA geometry");
    negOk &= expectJobFail("MSA nValidRows > S", [&] { validateMsaInputs(Tbad, Smsa, Smsa + 1); }, "invalid MSA geometry");
    negOk &= expectJobFail("MSA S*Tp > INT_MAX (padded)", [&] { validateMsaInputs(1025, INT_MAX / 1032 + 1, 1); }, "invalid MSA geometry");
    // Deep valid MSA (S=12285, T=1366 -> S*T=16,781,310 > INT_MAX/128, S*Tp=16,805,880 <= INT_MAX) must pass!
    {
      const int Tdeep = 1366, Sdeep = 12285;
      const size_t deepLen = (size_t)Sdeep * (size_t)Tdeep;
      std::vector<int> hDeep(deepLen, 0);
      Segment dseg{};
      dseg.data = reinterpret_cast<const float*>(hDeep.data());
      dseg.bytes = hDeep.size() * sizeof(int);
      const int dSegId = (int)M.segs.size();
      M.segs.push_back(std::move(dseg));
      M.index["msa"] = Entry{'i', 0, deepLen, 0.0, dSegId, 0, -1};
      M.index["has_deletion"] = Entry{'i', 0, deepLen, 0.0, dSegId, 0, -1};
      M.index["msa_paired"] = Entry{'i', 0, deepLen, 0.0, dSegId, 0, -1};
      M.index["deletion_value"] = Entry{'t', 0, deepLen, 0.0, dSegId, 0, -1};
      validateMsaInputs(Tdeep, Sdeep, Sdeep);
      M.segs.pop_back();
      M.index["msa"] = Entry{'i', msaOff, stLen, 0.0, segId, msaOff, -1};
      M.index["has_deletion"] = Entry{'i', 0, stLen, 0.0, segId, 0, -1};
      M.index["msa_paired"] = Entry{'i', 0, stLen, 0.0, segId, 0, -1};
      M.index["deletion_value"] = Entry{'t', 0, stLen, 0.0, segId, 0, -1};
    }
    M.index["msa"].kind = 't';
    negOk &= expectJobFail("MSA wrong kind on msa", [&] { validateMsaInputs(Tbad, Smsa, 4); });
    M.index["msa"].kind = 'i';
    M.index["deletion_value"].kind = 'i';
    negOk &= expectJobFail("MSA wrong kind on deletion_value", [&] { validateMsaInputs(Tbad, Smsa, 4); });
    M.index["deletion_value"].kind = 't';
    M.index["msa_paired"].length = stLen - 1;
    negOk &= expectJobFail("MSA truncated msa_paired", [&] { validateMsaInputs(Tbad, Smsa, 4); });
    M.index.erase("msa");
    M.index.erase("has_deletion");
    M.index.erase("msa_paired");
    M.index.erase("deletion_value");
    M.index.erase("token_idx_at_atom");
    M.index.erase("atom_pad_mask");
    M.index.erase("atom_mask");
    M.index.erase("token_center_atom_index");
    M.index.erase("token_pad_mask");
    M.segs.pop_back();
    // M1: extreme low VRAM OOM must fail closed via JobFailure without mutating WPoolState or killing --serve
    {
      releaseScratch();
      const WPoolState bfBefore = wpoolState<__nv_bfloat16>();
      MemHog oomHog;
      const bool oomMemOk = oomHog.holdBytes(8ull << 20, 32ull << 20, false);
      negOk &= oomMemOk;
      const size_t oomNeed = (bfBefore.have > bfBefore.used
          ? (bfBefore.have - bfBefore.used) / sizeof(__nv_bfloat16) : 0) + 1024;
      negOk &= expectJobFail("M1 wpool<bf16> OOM", [&] {
        (void)be2::wpool<__nv_bfloat16>(oomNeed);
      });
      const WPoolState bfAfter = wpoolState<__nv_bfloat16>();
      negOk &= (bfAfter.chunk == bfBefore.chunk && bfAfter.used == bfBefore.used && bfAfter.have == bfBefore.have);
      // Warm test/ weights first wouldn't fit while hogged, so use already-warm cold/ weights to exercise s2qMixerHalf OOM!
      const int So = 4, To = 1024, No = 8192;
      negOk &= expectJobFail("M1 s2qMixerHalf extreme OOM", [&] {
        s2qMixerHalf(nullptr, nullptr, nullptr, nullptr, 768, nullptr, nullptr, nullptr,
                     (size_t)So * No, No, To, (size_t)So * To, nullptr, nullptr, 2 * C + 128,
                     reinterpret_cast<const int*>(0x1000), "cold/", -1,
                     reinterpret_cast<const half*>(0x1000), reinterpret_cast<const float4*>(0x1000), true);
      });
      negOk &= expectJobFail("M1 s2qMixerHalf fallback extreme OOM", [&] {
        s2qMixerHalf(nullptr, nullptr, nullptr, nullptr, 768, nullptr, nullptr, nullptr,
                     (size_t)So * No, No, To, (size_t)So * To, nullptr, nullptr, 2 * C + 128,
                     nullptr, "cold/", -1, nullptr, nullptr, false);
      });
      negOk &= expectJobFail("M1 s2qScratch non-fatal OOM", [&] {
        (void)be2::s2qScratch<half>("test.oom", 32ull << 20);
      });
      const BufInfo oomBuf = scratchInfo("test.oom");
      negOk &= (oomBuf.ptr == nullptr && oomBuf.bytes == 0);
      SCRATCH.erase("test.oom");
      oomHog.release();
      releaseScratch();
    }
    printf("%-28s ok=%d\n", "negative JobFailure checks", negOk ? 1 : 0);
    ok &= negOk;
  }

  const bool useFused = (2 * I) % 128 == 0 && ccMajor() >= 8 && fitsSmem(S2Q_SMEM);
  const size_t atomMul = useFused ? 1u : 3u;
  auto wholeBytes = [&](int S, int T, int N) -> size_t {
    const size_t RN = (size_t)S * N, Rtok = (size_t)S * T + 2 * ((size_t)T + 1);
    return RN * (size_t)I * 2 * atomMul + Rtok * 2 * (size_t)I * 2 + RN * (128 * 2 + 8);
  };
  constexpr size_t SLOP = 8ull << 20;

  // Whole + production adaLnQ2SK producer
  ok &= runTestCase({ "whole 8x255mer (adaLnQ2SK)", 8, 255, 2040, I, Co, "WHOLE", true, true, true,
                      0, 0, false, false, false, /*useAdaLnQ2SK=*/true });
  // Rank-3 stacked weights (layer 1 of 2) with production adaLnQ2SK producer
  ok &= runTestCase({ "stacked L1/2 (adaLnQ2SK)", 4, 128, 1024, I, Co, "WHOLE", true, true, true,
                      0, 0, false, false, true, /*useAdaLnQ2SK=*/true, "stack/", 1 });
  // Chunk unsplit
  const size_t b10 = wholeBytes(10, 250, 2000) - (20ull << 20);
  ok &= runTestCase({ "chunkUnsplit 10x2000", 10, 250, 2000, I, Co, "CHUNK_UNSPLIT", true, true, true,
                      baseSpare + b10, baseSpare + wholeBytes(10, 250, 2000), true, false, true });
  // Partial non-128-aligned N > chunk
  const size_t bOdd = wholeBytes(2, 800, 4805) - (16ull << 20);
  ok &= runTestCase({ "chunkUnsplit N>chunk odd", 2, 800, 4805, I, Co, "CHUNK_UNSPLIT", true, true, true,
                      baseSpare + bOdd, baseSpare + wholeBytes(2, 800, 4805), true, false, false });
  // Chunk split (even)
  const size_t b20 = wholeBytes(20, 500, 3000) - (64ull << 20);
  ok &= runTestCase({ "chunkSplit 20x3000", 20, 500, 3000, I, Co, "CHUNK_SPLIT", true, true, true,
                      baseSpare + b20, baseSpare + wholeBytes(20, 500, 3000), true, false, true });
  // Uneven final split sample chunk (7 = 3 + 3 + 1) with valid N >= T live same-token centres:
  // T=1400, N=1536 -> Rtok=12602 > tokCap=9362, sChunkAtom=floor(4681/1536)=3, (9362-2802)/1400=4 -> sChunk=3!
  const size_t bUneven = wholeBytes(7, 1400, 1536) - (20ull << 20);
  ok &= runTestCase({ "chunkSplit uneven 7=3+3+1", 7, 1400, 1536, I, Co, "CHUNK_SPLIT", true, true, true,
                      baseSpare + bUneven, baseSpare + wholeBytes(7, 1400, 1536), true, false, false,
                      false, "test/", -1, /*expectTokBufRows=*/2 * 1401 + 3 * 1400, /*expectAtomBufRows=*/3 * 1536 });
  // Progressive sChunkSplit shrink with EXACT chunk dimension assertions:
  // sChunkAtom=4 -> 2-sample chunk fits in 25 MiB above reserve (tokRows = 2*129 + 2*128 = 514;
  // preAllocTr=true intentionally holds be2.tr.g at chunk=4681 so only h12t shrinks).
  const size_t trChunk = std::max<size_t>(1, ((size_t)128 << 20) / (4 * (size_t)I * 2));
  ok &= runTestCase({ "M1 sChunk shrink 64x1024", 64, 128, 1024, I, Co, "CHUNK_SPLIT", true, true, true,
                      baseSpare + (25ull << 20), baseSpare + (27ull << 20), true, true, true,
                      false, "test/", -1, /*expectTokBufRows=*/2 * 129 + 2 * 128, /*expectAtomBufRows=*/trChunk });
  // Single-sample al shrink with EXACT shrunk al assertion:
  // S=1, T=128, N=4096 -> h12t=5.27MB, sqha+ascl=1.03MB; 24 MiB budget leaves ~17.7 MiB for atom buf:
  // al=4096 needs 28 MiB (fused) / 84 MiB (unfused) -> shrinks to al=2048 (14 MiB fused) or al=512 (10.5 MiB unfused).
  ok &= runTestCase({ "M1 al shrink 1x4096", 1, 128, 4096, I, Co, "CHUNK_UNSPLIT", true, true, true,
                      baseSpare + (24ull << 20), baseSpare + (34ull << 20), true, false, true,
                      false, "test/", -1, /*expectTokBufRows=*/3 * 128 + 2,
                      /*expectAtomBufRows=*/useFused ? 2048u : 512u });
  // Round-3 M1: inside reserve, min factored < fallback -> stays CHUNK_UNSPLIT with exact minAl=128!
  ok &= runTestCase({ "R3-M1 lowMem minFac<fb", 1, 512, 4096, I, Co, "CHUNK_UNSPLIT", true, true, true,
                      std::min<size_t>(128ull << 20, baseSpare / 2), baseSpare, true, false, true,
                      false, "test/", -1, /*expectTokBufRows=*/3 * 512 + 2, /*expectAtomBufRows=*/128 });
  // Round-6 m1: canonical below-reserve sub-128 case (S=4, T=8, N=32 -> minAl=32, minSplitTokRows=2*9+8=26 < Rtok=50)
  ok &= runTestCase({ "R6-m1 sub128 lowMem 4x32", 4, 8, 32, I, Co, "CHUNK_SPLIT", true, true, true,
                      baseSpare / 2, baseSpare - SLOP, false, false, false,
                      false, "test/", -1, /*expectTokBufRows=*/26, /*expectAtomBufRows=*/32 });
  // Round-4 M2: beyond tokCap (3*3200+2 = 9602 > 9362), S=8 N=16000 -> minFac (~165 MiB) < fallback (~250+ MiB) -> CHUNK_SPLIT!
  ok &= runTestCase({ "R4-M2 T>tokCap minFac<fb", 8, 3200, 16000, I, Co, "CHUNK_SPLIT", true, true, true,
                      baseSpare / 2, baseSpare - SLOP, false, false, false,
                      false, "test/", -1, /*expectTokBufRows=*/3 * 3200 + 2, /*expectAtomBufRows=*/128 });
  // Round-5 m2: Ampere/Ada PLAIN fallback accounting separator (S=1, T=2048, N=16384, usePre=true):
  // min factored = 89.03 MiB (fused) / 90.78 MiB (unfused) lies strictly between PLAIN fallback (60 MiB)
  // and non-PLAIN fallback (124 MiB), so usePlain cards MUST pick FALLBACK while non-PLAIN pick CHUNK_UNSPLIT!
  const bool plain16k = glu80::usePlain(C, I);
  ok &= runTestCase({ "R5-m2 PLAIN fb 1x16384", 1, 2048, 16384, I, Co,
                      plain16k ? "FALLBACK" : "CHUNK_UNSPLIT", true, true, true,
                      baseSpare / 2, baseSpare - SLOP, false, false, false });
  // Cold low-memory fallback where min factored > fallback on all cards
  ok &= runTestCase({ "lowMem cold fallback", 1, 3000, 24000, I, Co, "FALLBACK", true, true, false,
                      baseSpare / 2, baseSpare - SLOP, false, false, false });
  // Beyond tokCap where min factored (~135 MiB) > fallback (~71 MiB) -> still cleanly picks FALLBACK
  ok &= runTestCase({ "T>tokCap minFac>fb", 1, 3200, 3200, I, Co, "FALLBACK", true, true, false,
                      baseSpare + (100ull << 20), baseSpare + (120ull << 20), false, false, false });
  ok &= runTestCase({ "map==nullptr", 1, 20, 120, I, Co, "FALLBACK", false, false, false });
  ok &= runTestCase({ "noncanonical map", 2, 20, 120, I, Co, "FALLBACK", true, false, false });

  printf("ALL_TESTS_OK=%d\n", ok ? 1 : 0);
  return ok ? 0 : 1;
}
