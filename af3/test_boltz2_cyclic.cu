// Host + GPU regression test for Boltz-2 cyclic polymer period inference and kernel wiring.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "af3/src/trunk.cuh"
#include "af3/src/atom.cuh"
#include "af3/src/diffusion.cuh"

#define CHECK(cond)                                                                             \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

static void testHostPolicy() {
  // A crop of residues 2..7 of an eight-residue chain. An internal
  // bond is now at both visible ends. The original endpoints are gone.
  {
    const int n = 6;
    const std::vector<int> asym(n, 1), res = {2, 3, 4, 5, 6, 7}, lig(n, 0), full(n, 8);
    std::vector<float> bonds(n * n, 0.f);
    bonds[n - 1] = 1.f;
    const auto cropped = [&](const int* period) {
      return af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), period, true);
    };
    CHECK(cropped(nullptr) == std::vector<float>(n, 0.f));
    CHECK(cropped(full.data()) == std::vector<float>(n, 8.f));
    bonds[n - 1] = 0.f;
    CHECK(cropped(full.data()) == std::vector<float>(n, 8.f));
  }
  // 1. 12-residue multi-atom-token Boltz-2 peptide with first-to-last bond -> period == 12.
  {
    const int n = 12;
    std::vector<int> asym(n, 1), res(n), lig(n, 0);
    for (int i = 0; i < n; ++i) res[i] = i + 1;
    std::vector<float> bonds((size_t)n * n, 0.f);
    bonds[0 * n + 11] = 1.f;
    bonds[11 * n + 0] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(p.size() == (size_t)n);
    CHECK(af3::hasPositiveCyclicPeriod(p));
    for (int i = 0; i < n; ++i) CHECK(p[(size_t)i] == 12.f);
  }

  // Six residues spanning seven model positions. The closing delta -6 wraps to +1.
  {
    const int n = 6;
    const std::vector<int> asym(n, 1), res = {1, 2, 3, 5, 6, 7}, lig(n, 0);
    std::vector<float> bonds(n * n, 0.f);
    bonds[n - 1] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(p == std::vector<float>(n, 7.f));
  }

  // 2. First-to-last disulfide (atomized multi-token terminals) -> cyclic; internal disulfide -> not cyclic.
  {
    const std::vector<int> asym = {1, 1, 1, 1, 1, 1, 1, 1};
    const std::vector<int> res = {1, 1, 2, 3, 4, 5, 6, 6};
    const std::vector<int> lig(8, 0);
    std::vector<float> bonds(64, 0.f);
    bonds[1 * 8 + 7] = bonds[7 * 8 + 1] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(af3::hasPositiveCyclicPeriod(p));
    for (float v : p) CHECK(v == 6.f);

    std::fill(bonds.begin(), bonds.end(), 0.f);
    bonds[2 * 8 + 5] = bonds[5 * 8 + 2] = 1.f;
    const auto pInt = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(pInt));
    for (float v : pInt) CHECK(v == 0.f);
  }

  // 3. <= 2 residues NOT cyclic.
  {
    const std::vector<int> asym = {1, 1}, res = {1, 7}, lig = {0, 0};
    const std::vector<float> bonds = {0.f, 1.f, 1.f, 0.f};
    const auto p2 = af3::resolveBoltz2CyclicPeriod(2, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p2));
    CHECK(p2[0] == 0.f && p2[1] == 0.f);

    const std::vector<int> asym1 = {1}, res1 = {1}, lig1 = {0};
    const std::vector<float> bonds1 = {1.f};
    const auto p1 = af3::resolveBoltz2CyclicPeriod(1, asym1.data(), res1.data(), lig1.data(), bonds1.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p1));
    CHECK(p1[0] == 0.f);
  }

  // 4. Inter-chain bond and ligand ring NOT cyclic.
  {
    const std::vector<int> asym = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    const std::vector<int> res = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    const std::vector<int> lig = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1};
    std::vector<float> bonds(144, 0.f);
    bonds[0 * 12 + 7] = bonds[7 * 12 + 0] = 1.f;
    bonds[3 * 12 + 4] = bonds[4 * 12 + 3] = 1.f;
    bonds[8 * 12 + 11] = bonds[11 * 12 + 8] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(12, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p));
    for (float v : p) CHECK(v == 0.f);
  }

  // 5. Explicit cyclic period combines elementwise via max(explicit, inferred).
  {
    const std::vector<int> asym = {1, 1, 1, 1, 2, 2, 2, 2};
    const std::vector<int> res = {1, 2, 3, 4, 1, 2, 3, 4};
    const std::vector<int> lig(8, 0);
    const std::vector<int> explicitCyc = {0, 3, 4, 9, 7, 0, -2, 5};
    std::vector<float> bonds(64, 0.f);
    bonds[0 * 8 + 3] = bonds[3 * 8 + 0] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), explicitCyc.data());
    const std::vector<float> want = {4.f, 4.f, 4.f, 9.f, 7.f, 0.f, 0.f, 5.f};
    CHECK(p == want);
  }
}

template <class T>
static T* uploadVec(const std::vector<T>& v) {
  T* d = nullptr;
  CK(cudaMalloc(&d, v.size() * sizeof(T)));
  CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

static void testGpuKernels() {
  // 12-residue cyclic peptide (asym 1, period 12) + 4-residue linear chain (asym 2, period 0).
  const int n = 16;
  std::vector<int> asym(n), res(n), tok(n), ent(n), sym(n, 0), lig(n, 0);
  for (int i = 0; i < 12; ++i) { asym[i] = 1; res[i] = i + 1; tok[i] = i; ent[i] = 1; }
  for (int i = 12; i < 16; ++i) { asym[i] = 2; res[i] = i - 11; tok[i] = i; ent[i] = 2; }
  std::vector<float> bonds((size_t)n * n, 0.f);
  bonds[0 * n + 11] = bonds[11 * n + 0] = 1.f;

  const std::vector<float> period = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
  for (int i = 0; i < 12; ++i) CHECK(period[i] == 12.f);
  for (int i = 12; i < 16; ++i) CHECK(period[i] == 0.f);
  const std::vector<float> zeroPeriod(n, 0.f);

  int *dAsym = uploadVec(asym), *dRes = uploadVec(res), *dTok = uploadVec(tok), *dEnt = uploadVec(ent), *dSym = uploadVec(sym);
  float *dCyc = uploadVec(period), *dZeroCyc = uploadVec(zeroPeriod);

  // --- 1. relativeEncodingK (vectorized C=8 and scalar C=6) ---
  for (int C : {8, 6}) {
    const int relRows = 139;
    std::vector<float> wpos((size_t)relRows * C, 0.f);
    // Encode row index directly in channel 0 for position bins [0..65] so we can verify exact c0 selection.
    for (int r = 0; r < 66; ++r) wpos[(size_t)r * C + 0] = (float)(1000 + r);
    for (int r = 66; r < relRows; ++r) wpos[(size_t)r * C + 1] = (float)r;
    float* dW = uploadVec(wpos);
    float *dPairNull = nullptr, *dPairZero = nullptr, *dPairCyc = nullptr;
    const size_t elems = (size_t)n * n * C;
    CK(cudaMalloc(&dPairNull, elems * sizeof(float)));
    CK(cudaMalloc(&dPairZero, elems * sizeof(float)));
    CK(cudaMalloc(&dPairCyc, elems * sizeof(float)));
    CK(cudaMemset(dPairNull, 0, elems * sizeof(float)));
    CK(cudaMemset(dPairZero, 0, elems * sizeof(float)));
    CK(cudaMemset(dPairCyc, 0, elems * sizeof(float)));

    const size_t launches = (C & 3) == 0 ? ((size_t)n * n * (C >> 2)) : elems;
    relativeEncodingK<float><<<blocks(launches), 256>>>(dRes, dTok, dAsym, dEnt, dSym, dW, dPairNull, n, C, 32, 2, 0, 0, false, nullptr);
    relativeEncodingK<float><<<blocks(launches), 256>>>(dRes, dTok, dAsym, dEnt, dSym, dW, dPairZero, n, C, 32, 2, 0, 0, false, dZeroCyc);
    relativeEncodingK<float><<<blocks(launches), 256>>>(dRes, dTok, dAsym, dEnt, dSym, dW, dPairCyc, n, C, 32, 2, 0, 0, false, dCyc);
    CK(cudaDeviceSynchronize());

    std::vector<float> hNull(elems), hZero(elems), hCyc(elems);
    CK(cudaMemcpy(hNull.data(), dPairNull, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hZero.data(), dPairZero, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hCyc.data(), dPairCyc, elems * sizeof(float), cudaMemcpyDeviceToHost));

    // Non-cyclic (nullptr vs all-zero) must be bit-identical.
    CHECK(std::memcmp(hNull.data(), hZero.data(), elems * sizeof(float)) == 0);

    // Cyclic wrapping checks on 12-residue chain:
    // (0, 11): dRes = 1 - 12 = -11 -> -11 - 12*rint(-11/12) = +1 -> bin 33.
    CHECK(hCyc[((size_t)0 * n + 11) * C + 0] == 1033.f);
    CHECK(hNull[((size_t)0 * n + 11) * C + 0] == 1021.f);
    // (11, 0): dRes = 12 - 1 = +11 -> +11 - 12*rint(+11/12) = -1 -> bin 31.
    CHECK(hCyc[((size_t)11 * n + 0) * C + 0] == 1031.f);
    CHECK(hNull[((size_t)11 * n + 0) * C + 0] == 1043.f);
    // (0, 6): dRes = -6 -> rint(-0.5) = 0 (round-to-even) -> -6 -> bin 26.
    CHECK(hCyc[((size_t)0 * n + 6) * C + 0] == 1026.f);
    // Linear chain (12..15) stays bit-identical to non-cyclic.
    for (int i = 12; i < 16; ++i)
      for (int j = 12; j < 16; ++j)
        CHECK(std::memcmp(&hCyc[((size_t)i * n + j) * C], &hNull[((size_t)i * n + j) * C], C * sizeof(float)) == 0);

    CK(cudaFree(dW)); CK(cudaFree(dPairNull)); CK(cudaFree(dPairZero)); CK(cudaFree(dPairCyc));
  }

  // --- 2. pairFeaturesK ---
  {
    const int Cz = 128, rel = 139, width = Cz + rel;
    const size_t pairs = (size_t)n * n;
    std::vector<float> hTrunk(pairs * Cz);
    for (size_t i = 0; i < hTrunk.size(); ++i) hTrunk[i] = 0.01f * (float)((int)(i % 37) - 18);
    float* dTrunk = uploadVec(hTrunk);
    float *dPfNull = nullptr, *dPfZero = nullptr, *dPfCyc = nullptr;
    CK(cudaMalloc(&dPfNull, pairs * width * sizeof(float)));
    CK(cudaMalloc(&dPfZero, pairs * width * sizeof(float)));
    CK(cudaMalloc(&dPfCyc, pairs * width * sizeof(float)));

    pairFeaturesK<<<blocks(pairs * width), 256>>>(dTrunk, dRes, dTok, dAsym, dEnt, dSym, dPfNull, n, Cz, 32, 2, 0, pairs, false, nullptr);
    pairFeaturesK<<<blocks(pairs * width), 256>>>(dTrunk, dRes, dTok, dAsym, dEnt, dSym, dPfZero, n, Cz, 32, 2, 0, pairs, false, dZeroCyc);
    pairFeaturesK<<<blocks(pairs * width), 256>>>(dTrunk, dRes, dTok, dAsym, dEnt, dSym, dPfCyc, n, Cz, 32, 2, 0, pairs, false, dCyc);
    CK(cudaDeviceSynchronize());

    std::vector<float> hPfNull(pairs * width), hPfZero(pairs * width), hPfCyc(pairs * width);
    CK(cudaMemcpy(hPfNull.data(), dPfNull, pairs * width * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hPfZero.data(), dPfZero, pairs * width * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hPfCyc.data(), dPfCyc, pairs * width * sizeof(float), cudaMemcpyDeviceToHost));

    // Bit-identical non-cyclic path.
    CHECK(std::memcmp(hPfNull.data(), hPfZero.data(), pairs * width * sizeof(float)) == 0);

    // Cyclic one-hot bin check on (0, 11) and (11, 0).
    CHECK(hPfCyc[((size_t)0 * n + 11) * width + Cz + 33] == 1.f);
    CHECK(hPfCyc[((size_t)0 * n + 11) * width + Cz + 21] == 0.f);
    CHECK(hPfCyc[((size_t)11 * n + 0) * width + Cz + 31] == 1.f);
    CHECK(hPfCyc[((size_t)11 * n + 0) * width + Cz + 43] == 0.f);

    CK(cudaFree(dTrunk));
    CK(cudaFree(dPfNull)); CK(cudaFree(dPfZero)); CK(cudaFree(dPfCyc));
  }

  // --- 3. targetFeatSumK cyclic conditioning ---
  {
    const int C = 16;
    std::vector<int> aatype(n, 0), isDna(n, 0), isRna(n, 0), isLig(n, 0), isMod(n, 0);
    std::vector<float> prof((size_t)n * 31, 0.f), delMean(n, 0.f);
    std::vector<float> wRes(31 * C, 0.f), wProf(32 * C, 0.f), wMol(4 * C, 0.f), wMethod(8 * C, 0.f), wMod(2 * C, 0.f);
    std::vector<float> wCyclic(C);
    for (int c = 0; c < C; ++c) wCyclic[c] = 0.25f * (float)(c + 1);

    int *dAa = uploadVec(aatype), *dDna = uploadVec(isDna), *dRna = uploadVec(isRna), *dLig = uploadVec(isLig), *dMod = uploadVec(isMod);
    float *dProf = uploadVec(prof), *dDel = uploadVec(delMean);
    float *dWRes = uploadVec(wRes), *dWProf = uploadVec(wProf), *dWMol = uploadVec(wMol), *dWMethod = uploadVec(wMethod), *dWMod = uploadVec(wMod);
    float* dWCyc = uploadVec(wCyclic);
    float *dTfNull = nullptr, *dTfZero = nullptr, *dTfCyc = nullptr;
    CK(cudaMalloc(&dTfNull, (size_t)n * C * sizeof(float)));
    CK(cudaMalloc(&dTfZero, (size_t)n * C * sizeof(float)));
    CK(cudaMalloc(&dTfCyc, (size_t)n * C * sizeof(float)));
    CK(cudaMemset(dTfNull, 0, (size_t)n * C * sizeof(float)));
    CK(cudaMemset(dTfZero, 0, (size_t)n * C * sizeof(float)));
    CK(cudaMemset(dTfCyc, 0, (size_t)n * C * sizeof(float)));

    targetFeatSumK<<<blocks((size_t)n * C), 256>>>(dTfNull, dAa, dProf, dDel, dDna, dRna, dLig, dMod, dWRes, dWProf, dWMol, dWMethod, dWMod, nullptr, nullptr, 1, n, C, nullptr, dWCyc);
    targetFeatSumK<<<blocks((size_t)n * C), 256>>>(dTfZero, dAa, dProf, dDel, dDna, dRna, dLig, dMod, dWRes, dWProf, dWMol, dWMethod, dWMod, nullptr, nullptr, 1, n, C, dZeroCyc, dWCyc);
    targetFeatSumK<<<blocks((size_t)n * C), 256>>>(dTfCyc, dAa, dProf, dDel, dDna, dRna, dLig, dMod, dWRes, dWProf, dWMol, dWMethod, dWMod, nullptr, nullptr, 1, n, C, dCyc, dWCyc);
    CK(cudaDeviceSynchronize());

    std::vector<float> hTfNull((size_t)n * C), hTfZero((size_t)n * C), hTfCyc((size_t)n * C);
    CK(cudaMemcpy(hTfNull.data(), dTfNull, (size_t)n * C * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hTfZero.data(), dTfZero, (size_t)n * C * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hTfCyc.data(), dTfCyc, (size_t)n * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Bit-identical non-cyclic path.
    CHECK(std::memcmp(hTfNull.data(), hTfZero.data(), (size_t)n * C * sizeof(float)) == 0);

    // Cyclic tokens (0..11) add min(12, 1) * wCyclic[c] = wCyclic[c]; linear tokens (12..15) stay identical.
    for (int t = 0; t < 12; ++t)
      for (int c = 0; c < C; ++c)
        CHECK(std::fabs((hTfCyc[(size_t)t * C + c] - hTfNull[(size_t)t * C + c]) - wCyclic[c]) < 1e-6f);
    for (int t = 12; t < 16; ++t)
      CHECK(std::memcmp(&hTfCyc[(size_t)t * C], &hTfNull[(size_t)t * C], C * sizeof(float)) == 0);

    CK(cudaFree(dAa)); CK(cudaFree(dDna)); CK(cudaFree(dRna)); CK(cudaFree(dLig)); CK(cudaFree(dMod));
    CK(cudaFree(dProf)); CK(cudaFree(dDel)); CK(cudaFree(dWRes)); CK(cudaFree(dWProf)); CK(cudaFree(dWMol));
    CK(cudaFree(dWMethod)); CK(cudaFree(dWMod)); CK(cudaFree(dWCyc));
    CK(cudaFree(dTfNull)); CK(cudaFree(dTfZero)); CK(cudaFree(dTfCyc));
  }

  CK(cudaFree(dAsym)); CK(cudaFree(dRes)); CK(cudaFree(dTok)); CK(cudaFree(dEnt)); CK(cudaFree(dSym));
  CK(cudaFree(dCyc)); CK(cudaFree(dZeroCyc));
}

__global__ void wrapBoltz2CyclicTestK(const int* dRes, const float* period, int* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = wrapBoltz2Cyclic(dRes[i], period[i]);
}

// Regression test for --use_fast_math IEEE division / ties-to-even rounding on half-integer ratios:
// raw float division under --use_fast_math (-prec-div=false) misrounds exact ±0.5 / ±1.5 quotients
// (e.g. ±123/246 and ±111/74), flipping cyclic position bins between 0 and 64.
static void testFastMathExactWrapping() {
  // 1. Direct helper checks (explicit cases + sweep over all even periods in [4, 512]).
  {
    std::vector<int> hDRes = {-123, 123, 111, -111, -11, 11, -6, 6, 42, -42};
    std::vector<float> hP = {246.f, 246.f, 74.f, 74.f, 12.f, 12.f, 12.f, 12.f, 0.f, -5.f};
    std::vector<int> want = {-123, 123, -37, 37, 1, -1, -6, 6, 42, -42};
    for (int p = 4; p <= 512; p += 2) {
      const int half = p / 2;
      const int threeHalf = 3 * half;
      // ±0.5 -> rint(±0.5) = 0 (round-to-even) -> stays ±half.
      hDRes.push_back(-half); hP.push_back((float)p); want.push_back(-half);
      hDRes.push_back(half); hP.push_back((float)p); want.push_back(half);
      // ±1.5 -> rint(±1.5) = ±2 (round-to-even) -> wraps to ∓half.
      hDRes.push_back(threeHalf); hP.push_back((float)p); want.push_back(-half);
      hDRes.push_back(-threeHalf); hP.push_back((float)p); want.push_back(half);
    }
    const int count = (int)hDRes.size();
    int* dDRes = uploadVec(hDRes);
    float* dP = uploadVec(hP);
    int* dOut = nullptr;
    CK(cudaMalloc(&dOut, (size_t)count * sizeof(int)));
    wrapBoltz2CyclicTestK<<<blocks((size_t)count), 256>>>(dDRes, dP, dOut, count);
    CK(cudaDeviceSynchronize());
    std::vector<int> hOut(count);
    CK(cudaMemcpy(hOut.data(), dOut, (size_t)count * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) CHECK(hOut[i] == want[i]);
    CK(cudaFree(dDRes)); CK(cudaFree(dP)); CK(cudaFree(dOut));
  }

  // 2. End-to-end GPU kernel checks across all 5 modified kernel sites:
  // Chain 1 (tokens 0,1): p = 246, res = {1, 124} -> (0,1): dRes=-123 (bin 0), (1,0): dRes=+123 (bin 64).
  // Chain 2 (tokens 2,3): p = 74,  res = {1, 112} -> (2,3): dRes=-111 -> +37 (bin 64), (3,2): dRes=+111 -> -37 (bin 0).
  const int n = 4;
  const std::vector<int> asym = {1, 1, 2, 2};
  const std::vector<int> res = {1, 124, 1, 112};
  const std::vector<int> tok = {0, 1, 2, 3};
  const std::vector<int> ent = {1, 1, 2, 2};
  const std::vector<int> sym = {0, 0, 0, 0};
  const std::vector<float> period = {246.f, 246.f, 74.f, 74.f};

  int *dAsym = uploadVec(asym), *dRes = uploadVec(res), *dTok = uploadVec(tok), *dEnt = uploadVec(ent), *dSym = uploadVec(sym);
  float* dCyc = uploadVec(period);

  // relativeEncodingK (vectorized C=8 and scalar C=6)
  for (int C : {8, 6}) {
    const size_t elems = (size_t)n * n * C;
    std::vector<float> wpos((size_t)139 * C, 0.f);
    for (int r = 0; r < 66; ++r) wpos[(size_t)r * C + 0] = (float)(1000 + r);
    float* dW = uploadVec(wpos);
    float* dPair = nullptr;
    CK(cudaMalloc(&dPair, elems * sizeof(float)));
    CK(cudaMemset(dPair, 0, elems * sizeof(float)));
    const size_t launches = (C & 3) == 0 ? ((size_t)n * n * (C >> 2)) : elems;
    relativeEncodingK<float><<<blocks(launches), 256>>>(dRes, dTok, dAsym, dEnt, dSym, dW, dPair, n, C, 32, 2, 0, 0, false, dCyc);
    CK(cudaDeviceSynchronize());
    std::vector<float> hPair(elems);
    CK(cudaMemcpy(hPair.data(), dPair, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(hPair[((size_t)0 * n + 1) * C + 0] == 1000.f);  // p=246, dRes=-123 -> bin 0
    CHECK(hPair[((size_t)1 * n + 0) * C + 0] == 1064.f);  // p=246, dRes=+123 -> bin 64
    CHECK(hPair[((size_t)2 * n + 3) * C + 0] == 1064.f);  // p=74,  dRes=-111 -> +37 -> bin 64
    CHECK(hPair[((size_t)3 * n + 2) * C + 0] == 1000.f);  // p=74,  dRes=+111 -> -37 -> bin 0
    CHECK(hPair[((size_t)0 * n + 2) * C + 0] == 1065.f);  // inter-chain -> bin 65
    CHECK(hPair[((size_t)2 * n + 0) * C + 0] == 1065.f);  // inter-chain -> bin 65
    CK(cudaFree(dW)); CK(cudaFree(dPair));
  }

  // pairFeaturesK
  {
    const int Cz = 128, rel = 139, width = Cz + rel;
    const size_t pairs = (size_t)n * n;
    std::vector<float> hTrunk(pairs * Cz, 0.f);
    float* dTrunk = uploadVec(hTrunk);
    float* dPf = nullptr;
    CK(cudaMalloc(&dPf, pairs * width * sizeof(float)));
    pairFeaturesK<<<blocks(pairs * width), 256>>>(dTrunk, dRes, dTok, dAsym, dEnt, dSym, dPf, n, Cz, 32, 2, 0, pairs, false, dCyc);
    CK(cudaDeviceSynchronize());
    std::vector<float> hPf(pairs * width);
    CK(cudaMemcpy(hPf.data(), dPf, pairs * width * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(hPf[((size_t)0 * n + 1) * width + Cz + 0] == 1.f);
    CHECK(hPf[((size_t)0 * n + 1) * width + Cz + 64] == 0.f);
    CHECK(hPf[((size_t)1 * n + 0) * width + Cz + 64] == 1.f);
    CHECK(hPf[((size_t)1 * n + 0) * width + Cz + 0] == 0.f);
    CHECK(hPf[((size_t)2 * n + 3) * width + Cz + 64] == 1.f);
    CHECK(hPf[((size_t)2 * n + 3) * width + Cz + 0] == 0.f);
    CHECK(hPf[((size_t)3 * n + 2) * width + Cz + 0] == 1.f);
    CHECK(hPf[((size_t)3 * n + 2) * width + Cz + 64] == 0.f);
    CHECK(hPf[((size_t)0 * n + 2) * width + Cz + 65] == 1.f);

    CK(cudaFree(dTrunk)); CK(cudaFree(dPf));
  }

  CK(cudaFree(dAsym)); CK(cudaFree(dRes)); CK(cudaFree(dTok)); CK(cudaFree(dEnt)); CK(cudaFree(dSym));
  CK(cudaFree(dCyc));
}

int main() {
  testHostPolicy();
  testGpuKernels();
  testFastMathExactWrapping();
  std::printf("test_boltz2_cyclic: PASS\n");
  return 0;
}
