// Standalone unit, parity, forced-overflow rerun, and opt-in gate test for
// Ada (sm_89) FP16-accum E4M3 MMAs in ef2 (LF_EF2_H16_SM89, default 0):
//   - ef2tr12::halfSumsOvf() gating (default-off vs -DLF_EF2_H16_SM89=1, --approx, OVF_HOLD, OVF_OFF, --no-fp8)
//   - f8t::triIn (triIn8HalfK256) parity (BF16 square + FP32 transposed padded) + forced overflow & bit-exact FP32 retry
//   - tf8::transitionUpF8HalfK parity + forced overflow detection & bit-exact FP32 retry
//
// Compile (default-off inert check):
//   nvcc -O1 -std=c++17 -arch=sm_89 --default-stream per-thread -I. \
//     ef2/test_ada_fp8_h16.cu ef2/src/fp8tri.cu ef2/src/ef2trans12_tu.cu -lcublas -lcublasLt -ldl -o /tmp/test_ada_fp8_h16_off
// Compile (opt-in enabled check):
//   nvcc -O1 -std=c++17 -arch=sm_89 --default-stream per-thread -I. -DLF_EF2_H16_SM89=1 \
//     ef2/test_ada_fp8_h16.cu ef2/src/fp8tri.cu ef2/src/ef2trans12_tu.cu -lcublas -lcublasLt -ldl -o /tmp/test_ada_fp8_h16_on
#define LF_EF2_MAIN_TU 1
#define LF_TC5_EF2_TRANS 0
#define LF_TC5_EF2_TRI 0
#define LF_EF2_OUTIN16 0
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "ef2/src/inference.cuh"
#include "ef2/src/shim.cuh"
#include "ef2/src/trunk.cuh"

static void addDevWeight(const std::string& key, const std::vector<float>& vals) {
  float* d = nullptr;
  CK(cudaMalloc(&d, vals.size() * sizeof(float)));
  CK(cudaMemcpy(d, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
  deviceWeight(key, d, vals.size());
}

struct ParStats {
  double maxAbs = 0.0;
  double relRms = 0.0;
  bool bitEq = false;
  bool finite = true;
};

static ParStats statsF8(const __nv_fp8_e4m3* dA, const __nv_fp8_e4m3* dB, size_t n) {
  std::vector<__nv_fp8_e4m3> ha(n), hb(n);
  CK(cudaMemcpy(ha.data(), dA, n, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hb.data(), dB, n, cudaMemcpyDeviceToHost));
  ParStats st;
  st.bitEq = (std::memcmp(ha.data(), hb.data(), n) == 0);
  double s2 = 0.0, d2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double va = (double)(float)ha[i], vb = (double)(float)hb[i];
    if (!std::isfinite(va) || !std::isfinite(vb)) { st.finite = false; continue; }
    double df = std::fabs(va - vb);
    if (df > st.maxAbs) st.maxAbs = df;
    s2 += va * va;
    d2 += df * df;
  }
  st.relRms = (s2 > 0.0) ? std::sqrt(d2 / s2) : std::sqrt(d2);
  return st;
}

static ParStats statsBf16(const __nv_bfloat16* dA, const __nv_bfloat16* dB, size_t n) {
  std::vector<__nv_bfloat16> ha(n), hb(n);
  CK(cudaMemcpy(ha.data(), dA, n * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hb.data(), dB, n * 2, cudaMemcpyDeviceToHost));
  ParStats st;
  st.bitEq = (std::memcmp(ha.data(), hb.data(), n * 2) == 0);
  double s2 = 0.0, d2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double va = __bfloat162float(ha[i]), vb = __bfloat162float(hb[i]);
    if (!std::isfinite(va) || !std::isfinite(vb)) { st.finite = false; continue; }
    double df = std::fabs(va - vb);
    if (df > st.maxAbs) st.maxAbs = df;
    s2 += va * va;
    d2 += df * df;
  }
  st.relRms = (s2 > 0.0) ? std::sqrt(d2 / s2) : std::sqrt(d2);
  return st;
}

static bool gateExpectedOnThisRun() {
  const int cc = ccOf();
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  const bool ada = (LF_EF2_H16_SM89 != 0) && (cc == 89) && fp8Tensor();
#else
  const bool ada = false;
#endif
  return (cc == 120 || ada);
}

static bool triInH16Expected() {
#if LF_EF2_TRIIN8_H16 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  return f8t::applies(256) && (f8t::form() == f8t::TILES4) && gateExpectedOnThisRun();
#else
  return false;
#endif
}

static bool tf8H16Expected() {
#if LF_EF2_TF8_H16 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  int dev = 0, perSm = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  const bool mid = (size_t)perSm < 2 * (transitionUpSmem<256, 8>() + 1024);
  return mid && fp8Tensor() && tf8::BUILT && gateExpectedOnThisRun();
#else
  return false;
#endif
}

int main(int argc, char** argv) {
  CK(cudaSetDevice(0));
  const bool forceNoFp8 = (argc > 1 && std::strcmp(argv[1], "--no-fp8") == 0);
  processSettingsHeld().noFp8 = forceNoFp8;
  processSettingsHeld().approx = 0;
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  FAST = true;

  bool ok = true;

  // 1. Policy gate verification: --approx=0, --approx=1, OVF_HOLD=true, OVF_OFF=true, --no-fp8
  {
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 0;
    const bool rNoApprox = (ef2tr12::halfSumsOvf() != nullptr);

    processSettingsHeld().approx = 1;
    const bool rApprox = (ef2tr12::halfSumsOvf() != nullptr);

    ef2tr12::OVF_HOLD = true;  // full model sets OVF_HOLD=true; E4M3 kernels must still engage
    const bool rHold = (ef2tr12::halfSumsOvf() != nullptr);

    ef2tr12::OVF_OFF = true;
    const bool rOff = (ef2tr12::halfSumsOvf() != nullptr);
    ef2tr12::resetJobOvf();

    const bool expectGate = gateExpectedOnThisRun();
    const bool gateOk = !rNoApprox && (rApprox == expectGate) && (rHold == expectGate) && !rOff;
    ok &= gateOk;
    printf("gate (cc=%d LF_EF2_H16_SM89=%d noFp8=%d fp8Tensor=%d): noApprox=%d approx=%d hold=%d off=%d expect=%d %s\n",
           ccOf(), (int)LF_EF2_H16_SM89, (int)forceNoFp8, (int)fp8Tensor(),
           (int)rNoApprox, (int)rApprox, (int)rHold, (int)rOff, (int)expectGate, gateOk ? "PASS" : "FAIL");
  }

  if (forceNoFp8) {
    forgetDerivedWeights(); releaseScratch(); trimPool(); CB(cublasDestroy(H));
    CK(cudaDeviceSynchronize());
    printf("ALL_TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }

  // 2. End-to-end triIn8HalfK256 & transitionUpF8HalfK parity + forced-overflow detection/recovery
  if (fp8Tensor() && bf16Kernels()) {
    constexpr int C = 256, I = 1024;
    const bool expectTriH16 = triInH16Expected();
    const bool expectTf8H16 = tf8H16Expected();
    std::mt19937 rng(2026);
    std::normal_distribution<float> nw(0.f, 0.05f);
    std::uniform_real_distribution<float> us(0.8f, 1.2f);
    auto mk = [&](size_t n, bool scale) {
      std::vector<float> v(n);
      for (float& x : v) x = scale ? us(rng) : nw(rng);
      return v;
    };
    addDevWeight("f/t8/leftNormInputScale", mk(C, true));
    addDevWeight("f/t8/leftNormInputOffset", mk(C, false));
    addDevWeight("f/t8/projection", mk((size_t)C * 2 * C, false));
    addDevWeight("f/t8/gate", mk((size_t)C * 2 * C, false));
    addDevWeight("f/t8/gatingLinear", mk((size_t)C * C, false));
    addDevWeight("f/t8/inputLayerNormScale", mk(C, true));
    addDevWeight("f/t8/inputLayerNormOffset", mk(C, false));
    addDevWeight("f/t8/transition1", mk((size_t)C * 2 * I, false));
    addDevWeight("f/t8/transition2", mk((size_t)I * C, false));

    const int L = 64, Lp = 64;
    const size_t P = (size_t)L * L;
    std::vector<__nv_bfloat16> hPair(P * C);
    for (size_t i = 0; i < P * C; ++i) hPair[i] = __float2bfloat16(nw(rng) * 8.f);
    // Construct deterministic non-constant row for overflow check so LN produces +/-1 pattern
    std::vector<__nv_bfloat16> hOvf(P * C);
    for (size_t r = 0; r < P; ++r) {
      for (int c = 0; c < C; ++c) hOvf[r * C + c] = __float2bfloat16((c & 1) ? 2.f : -2.f);
    }

    __nv_bfloat16 *dPair = nullptr, *dOvfPair = nullptr;
    __nv_fp8_e4m3 *aRef = nullptr, *bRef = nullptr, *tRef = nullptr;
    __nv_fp8_e4m3 *aNew = nullptr, *bNew = nullptr, *tNew = nullptr;
    CK(cudaMalloc(&dPair, P * C * 2));
    CK(cudaMalloc(&dOvfPair, P * C * 2));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOvfPair, hOvf.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&aRef, P * C)); CK(cudaMalloc(&bRef, P * C)); CK(cudaMalloc(&tRef, P * C));
    CK(cudaMalloc(&aNew, P * C)); CK(cudaMalloc(&bNew, P * C)); CK(cudaMalloc(&tNew, P * C));

    // 2A. f8t::triIn parity (PAIR16=true, L==Lp, rm.T=false): approx=0 FP32-accum vs approx=1
    RectMap rm{};
    PAIR16 = true;
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 0;
    const bool ranRef = f8t::triIn("t8/", reinterpret_cast<const float*>(dPair), nullptr,
                                   F("t8/leftNormInputScale"), F("t8/leftNormInputOffset"),
                                   aRef, bRef, tRef, L, Lp, P, rm, C);
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 1;
    const bool ranNew = f8t::triIn("t8/", reinterpret_cast<const float*>(dPair), nullptr,
                                   F("t8/leftNormInputScale"), F("t8/leftNormInputOffset"),
                                   aNew, bNew, tNew, L, Lp, P, rm, C);
    const bool normOvf = ef2tr12::overflowed();
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    ParStats sA = statsF8(aRef, aNew, P * C);
    ParStats sB = statsF8(bRef, bNew, P * C);
    ParStats sT = statsF8(tRef, tNew, P * C);
    const bool triParOk = ranRef && ranNew && !normOvf && sA.finite && sB.finite && sT.finite &&
                          (expectTriH16 ? (sA.relRms < 8e-2 && sB.relRms < 8e-2 && sT.relRms < 8e-2)
                                        : (sA.bitEq && sB.bitEq && sT.bitEq));
    ok &= triParOk;
    printf("triIn8 parity (expectH16=%d): ovf=%d bitEq=(%d,%d,%d) fin=(%d,%d,%d) relRms=(%.3e, %.3e, %.3e) %s\n",
           (int)expectTriH16, (int)normOvf, (int)sA.bitEq, (int)sB.bitEq, (int)sT.bitEq,
           (int)sA.finite, (int)sB.finite, (int)sT.finite, sA.relRms, sB.relRms, sT.relRms,
           triParOk ? "PASS" : "FAIL");

    // 2B. f8t::triIn forced overflow detection + bit-exact OVF_OFF FP32 retry recovery
    // Alternating +/-2 pair rows normalize to +/-400 (XN_SCALE_H * LN = +/-192 in E4M3);
    // sign-matched +/-1 weights quantize to +/-256 (triIn8) and +/-448 (transition1),
    // so even a single k=32 MMA step sums >> 65504 and overflows FP16 immediately.
    std::vector<float> ovfW((size_t)C * 2 * C);
    for (int k = 0; k < C; ++k) {
      float sign = (k & 1) ? 1.f : -1.f;
      for (int j = 0; j < 2 * C; ++j) ovfW[(size_t)k * 2 * C + j] = sign;
    }
    addDevWeight("f/t8ovf2/leftNormInputScale", std::vector<float>(C, 400.f));
    addDevWeight("f/t8ovf2/leftNormInputOffset", std::vector<float>(C, 0.f));
    addDevWeight("f/t8ovf2/projection", ovfW);
    addDevWeight("f/t8ovf2/gate", ovfW);
    addDevWeight("f/t8ovf2/gatingLinear", std::vector<float>((size_t)C * C, 1.f));
    std::vector<float> ovfW1((size_t)C * 2 * I);
    for (int k = 0; k < C; ++k) {
      float sign = (k & 1) ? 1.f : -1.f;
      for (int j = 0; j < 2 * I; ++j) ovfW1[(size_t)k * 2 * I + j] = sign;
    }
    addDevWeight("f/t8ovf2/inputLayerNormScale", std::vector<float>(C, 400.f));
    addDevWeight("f/t8ovf2/inputLayerNormOffset", std::vector<float>(C, 0.f));
    addDevWeight("f/t8ovf2/transition1", ovfW1);
    addDevWeight("f/t8ovf2/transition2", std::vector<float>((size_t)I * C, 0.01f));

    PAIR16 = true;
    // Reference FP32-accum E4M3 run (approx=0) on the same high-magnitude inputs
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 0;
    f8t::triIn("t8ovf2/", reinterpret_cast<const float*>(dOvfPair), nullptr,
               F("t8ovf2/leftNormInputScale"), F("t8ovf2/leftNormInputOffset"),
               aRef, bRef, tRef, L, Lp, P, rm, C);
    // H16 run (approx=1) must trip overflow when H16 is expected
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 1;
    f8t::triIn("t8ovf2/", reinterpret_cast<const float*>(dOvfPair), nullptr,
               F("t8ovf2/leftNormInputScale"), F("t8ovf2/leftNormInputOffset"),
               aNew, bNew, tNew, L, Lp, P, rm, C);
    const bool triTripped = ef2tr12::overflowed();
    // Poison outputs with E4M3 NaN (0x7F) then retry with OVF_OFF=true under approx=1;
    // retry must take the FP32-accum kernel and match the approx=0 reference bit-for-bit.
    CK(cudaMemsetAsync(aNew, 0x7F, P * C, STREAM));
    CK(cudaMemsetAsync(bNew, 0x7F, P * C, STREAM));
    CK(cudaMemsetAsync(tNew, 0x7F, P * C, STREAM));
    ef2tr12::OVF_OFF = true;
    const bool triGateOff = (ef2tr12::halfSumsOvf() == nullptr);
    f8t::triIn("t8ovf2/", reinterpret_cast<const float*>(dOvfPair), nullptr,
               F("t8ovf2/leftNormInputScale"), F("t8ovf2/leftNormInputOffset"),
               aNew, bNew, tNew, L, Lp, P, rm, C);
    const bool triRetryOvf = ef2tr12::overflowed();
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    ParStats rA = statsF8(aRef, aNew, P * C);
    ParStats rB = statsF8(bRef, bNew, P * C);
    ParStats rT = statsF8(tRef, tNew, P * C);
    const bool triRetryMatch = rA.finite && rB.finite && rT.finite && rA.bitEq && rB.bitEq && rT.bitEq;
    const bool triOvfOk = (triTripped == expectTriH16) && triGateOff && !triRetryOvf && triRetryMatch;
    ok &= triOvfOk;
    printf("triIn8 forced-overflow (expectH16=%d): tripped=%d gateOff=%d retryOvf=%d retryBitEq=(%d,%d,%d) fin=(%d,%d,%d) %s\n",
           (int)expectTriH16, (int)triTripped, (int)triGateOff, (int)triRetryOvf,
           (int)rA.bitEq, (int)rB.bitEq, (int)rT.bitEq, (int)rA.finite, (int)rB.finite, (int)rT.finite,
           triOvfOk ? "PASS" : "FAIL");

    // 2C. transition256 (tf8::transitionUpF8HalfK) parity + forced-overflow detection & bit-exact FP32 retry
    Entry em{}; em.kind = 'm'; em.value = (double)I;
    M.index["f/t8/transition2#0"] = em;
    M.index["f/t8ovf2/transition2#0"] = em;
    __nv_bfloat16 *dTrRef = nullptr, *dTrNew = nullptr, *dTrOvfRef = nullptr, *dTrOvf = nullptr;
    CK(cudaMalloc(&dTrRef, P * C * 2));
    CK(cudaMalloc(&dTrNew, P * C * 2));
    CK(cudaMalloc(&dTrOvfRef, P * C * 2));
    CK(cudaMalloc(&dTrOvf, P * C * 2));
    CK(cudaMemcpy(dTrRef, hPair.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTrNew, hPair.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTrOvfRef, hOvf.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTrOvf, hOvf.data(), P * C * 2, cudaMemcpyHostToDevice));

    PAIR16 = true;
    ef2tr12::resetJobOvf();
    ef2tr12::OVF_HOLD = true;  // exercise tf8 path (not fused ef2tr12)
    processSettingsHeld().approx = 0;
    transition256(reinterpret_cast<float*>(dTrRef), P, C, "t8/");
    ef2tr12::resetJobOvf();
    ef2tr12::OVF_HOLD = true;
    processSettingsHeld().approx = 1;
    transition256(reinterpret_cast<float*>(dTrNew), P, C, "t8/");
    const bool trNormOvf = ef2tr12::overflowed();

    // Reference FP32-accum run (approx=0) on hOvf
    ef2tr12::resetJobOvf();
    ef2tr12::OVF_HOLD = true;
    processSettingsHeld().approx = 0;
    transition256(reinterpret_cast<float*>(dTrOvfRef), P, C, "t8ovf2/");
    // Forced overflow on transition256 under approx=1
    ef2tr12::resetJobOvf();
    ef2tr12::OVF_HOLD = true;
    processSettingsHeld().approx = 1;
    transition256(reinterpret_cast<float*>(dTrOvf), P, C, "t8ovf2/");
    const bool trTripped = ef2tr12::overflowed();
    // Restore pre-block input from hOvf (mirroring ef2.cu/confidence.cuh retry) and rerun with OVF_OFF=true
    CK(cudaMemcpyAsync(dTrOvf, hOvf.data(), P * C * 2, cudaMemcpyHostToDevice, STREAM));
    ef2tr12::OVF_OFF = true;
    const bool trGateOff = (ef2tr12::halfSumsOvf() == nullptr);
    transition256(reinterpret_cast<float*>(dTrOvf), P, C, "t8ovf2/");
    const bool trRetryOvf = ef2tr12::overflowed();
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));

    ParStats sTr = statsBf16(dTrRef, dTrNew, P * C);
    ParStats sTrRetry = statsBf16(dTrOvfRef, dTrOvf, P * C);
    const bool trOk = !trNormOvf && (trTripped == expectTf8H16) && trGateOff && !trRetryOvf &&
                      sTr.finite && sTrRetry.finite && sTrRetry.bitEq &&
                      (expectTf8H16 ? (sTr.relRms < 5e-2) : sTr.bitEq);
    ok &= trOk;
    printf("transitionUpF8 (expectH16=%d): bitEq=%d fin=%d relRms=%.3e normOvf=%d tripped=%d gateOff=%d retryBitEq=%d retryFin=%d %s\n",
           (int)expectTf8H16, (int)sTr.bitEq, (int)sTr.finite, sTr.relRms, (int)trNormOvf,
           (int)trTripped, (int)trGateOff, (int)sTrRetry.bitEq, (int)sTrRetry.finite, trOk ? "PASS" : "FAIL");

    // 2D. f8t::triIn extra coverage: PAIR16=false (FP32 pair), transposed rm.T=true, padded L=57 < Lp=64
    const int Lpad = 57;
    const size_t PpadIn = (size_t)Lpad * Lpad;
    std::vector<float> hPairF32(PpadIn * C);
    for (size_t i = 0; i < PpadIn * C; ++i) hPairF32[i] = nw(rng) * 8.f;
    float* dPairF32 = nullptr;
    CK(cudaMalloc(&dPairF32, PpadIn * C * sizeof(float)));
    CK(cudaMemcpy(dPairF32, hPairF32.data(), PpadIn * C * sizeof(float), cudaMemcpyHostToDevice));
    RectMap rmT{};
    rmT.T = true;
    PAIR16 = false;
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 0;
    const bool ranPadRef = f8t::triIn("t8/", dPairF32, nullptr,
                                      F("t8/leftNormInputScale"), F("t8/leftNormInputOffset"),
                                      aRef, bRef, tRef, Lpad, Lp, P, rmT, C);
    ef2tr12::resetJobOvf();
    processSettingsHeld().approx = 1;
    const bool ranPadNew = f8t::triIn("t8/", dPairF32, nullptr,
                                      F("t8/leftNormInputScale"), F("t8/leftNormInputOffset"),
                                      aNew, bNew, tNew, Lpad, Lp, P, rmT, C);
    const bool padOvf = ef2tr12::overflowed();
    CK(cudaStreamSynchronize(STREAM));
    ParStats pA = statsF8(aRef, aNew, P * C);
    ParStats pB = statsF8(bRef, bNew, P * C);
    ParStats pT = statsF8(tRef, tNew, P * C);
    const bool padOk = ranPadRef && ranPadNew && !padOvf && pA.finite && pB.finite && pT.finite &&
                       (expectTriH16 ? (pA.relRms < 8e-2 && pB.relRms < 8e-2 && pT.relRms < 8e-2)
                                     : (pA.bitEq && pB.bitEq && pT.bitEq));
    ok &= padOk;
    printf("triIn8 fp32+T+pad (L=%d Lp=%d expectH16=%d): ovf=%d bitEq=(%d,%d,%d) fin=(%d,%d,%d) relRms=(%.3e, %.3e, %.3e) %s\n",
           Lpad, Lp, (int)expectTriH16, (int)padOvf, (int)pA.bitEq, (int)pB.bitEq, (int)pT.bitEq,
           (int)pA.finite, (int)pB.finite, (int)pT.finite, pA.relRms, pB.relRms, pT.relRms,
           padOk ? "PASS" : "FAIL");

    M.index.erase("f/t8/transition2#0");
    M.index.erase("f/t8ovf2/transition2#0");
    CK(cudaFree(dPairF32));
    CK(cudaFree(dPair)); CK(cudaFree(dOvfPair));
    CK(cudaFree(aRef)); CK(cudaFree(bRef)); CK(cudaFree(tRef));
    CK(cudaFree(aNew)); CK(cudaFree(bNew)); CK(cudaFree(tNew));
    CK(cudaFree(dTrRef)); CK(cudaFree(dTrNew)); CK(cudaFree(dTrOvfRef)); CK(cudaFree(dTrOvf));
  }

  forgetDerivedWeights();
  releaseScratch();
  for (void* p : CONCAT_FREE) if (p) CK(cudaFree(p));
  CONCAT_FREE.clear();
  trimPool();
  CB(cublasDestroy(H));
  CK(cudaDeviceSynchronize());
  printf("ALL_TESTS: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
