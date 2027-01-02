// g++ -O2 -std=c++17 tests/af2_pdb_format_test.cpp -o /tmp/af2_pdb_format_test && /tmp/af2_pdb_format_test
// CPU-only differential and safety test for af2/src/af2_pdb.h.
// Verifies byte-exact parity against snprintf across normal, boundary, and extreme inputs,
// including wide-coordinate cases (FLT_MAX, DBL_MAX) that previously over-read line[128].
#include "../af2/src/af2_pdb.h"
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
      std::abort();                                                                                   \
    }                                                                                                 \
  } while (0)

namespace {

char pdbChainRef(int k) {
  static const char CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  return CHAINS[k % 62];
}

const char* RESTYPE3[21] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                            "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK"};
const char* ATOM37[37] = {"N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
                          "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1",
                          "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT"};

std::string refFormatPdb(int L, const int* asym, int firstAsym, const int* aatype, const int* ri,
                         const float* mask37, const float* pos, const float* plddt) {
  std::string pdb;
  pdb.reserve((size_t)L * 8 * 82);
  int serial = 1;
  char line[2048];
  for (int i = 0; i < L; ++i) {
    if (i > 0 && asym[i] != asym[i - 1]) pdb += "TER\n";
    int aa = std::min(std::max(aatype[i], 0), 20);
    char chain = pdbChainRef(asym[i] - firstAsym);
    const int resSeq = ri[i] + 1;
    char resField[16];
    if (resSeq >= -999 && resSeq <= 9999) std::snprintf(resField, sizeof resField, "%4d    ", resSeq);
    else if (resSeq >= -9999 && resSeq <= 99999) std::snprintf(resField, sizeof resField, "%5d   ", resSeq);
    else std::snprintf(resField, sizeof resField, "%5d   ", ((resSeq % 100000) + 100000) % 100000);
    for (int a = 0; a < 37; ++a) {
      if (mask37[aa * 37 + a] == 0.f) continue;
      const float* p = &pos[((size_t)i * 37 + a) * 3];
      const int s = (serial++) % 100000;
      const int n = std::snprintf(line, sizeof line,
                                  "ATOM  %5d %-4s %3s %c%s%8.3f%8.3f%8.3f%6.2f%6.2f           %c\n",
                                  s, std::strlen(ATOM37[a]) < 4 ? (std::string(" ") + ATOM37[a]).c_str() : ATOM37[a],
                                  RESTYPE3[aatype[i] > 19 ? 20 : aa], chain, resField,
                                  p[0], p[1], p[2], 1.0, plddt[i], ATOM37[a][0]);
      CHECK(n > 0 && (size_t)n < sizeof(line));
      pdb.append(line, (size_t)n);
    }
  }
  if (L > 0) pdb += "TER\n";
  pdb += "END\n";
  return pdb;
}

std::string refPassLine(int serial, const char* atomName, const char* resName, char chain, int resSeq,
                        double x, double y, double z, float bfactor) {
  char line[2048];
  const int n = std::snprintf(line, sizeof line,
                              "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f           %c\n",
                              serial, std::strlen(atomName) < 4 ? (std::string(" ") + atomName).c_str() : atomName,
                              resName, chain, resSeq, x, y, z, 1.0, bfactor, atomName[0]);
  CHECK(n > 0 && (size_t)n < sizeof(line));
  return std::string(line, (size_t)n);
}

void testFixedFormatEdgeCases() {
  const double edges[] = {
      0.0, -0.0, 0.0005, -0.0005, 0.0015, -0.0015, 0.0025, -0.0025, 0.0035, -0.0035,
      0.005, -0.005, 0.015, -0.015, 0.025, -0.025, 0.9995, -0.9995, 99.995, -99.995,
      999.9995, -999.9995, 9999.9995, -9999.9995, 1e6, -1e6, 1e6 + 0.125, -1e6 - 0.125,
      1e20, -1e20, (double)FLT_MAX, -(double)FLT_MAX, DBL_MAX, -DBL_MAX,
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
  };
  for (double v : edges) {
    char ref3[512], ref2[512];
    const int n3 = std::snprintf(ref3, sizeof ref3, "%8.3f", v);
    const int n2 = std::snprintf(ref2, sizeof ref2, "%6.2f", v);
    CHECK(n3 > 0 && (size_t)n3 < sizeof(ref3));
    CHECK(n2 > 0 && (size_t)n2 < sizeof(ref2));
    std::string got3, got2;
    af2_pdb_detail::appendFixed3Width(got3, v, 8);
    af2_pdb_detail::appendFixed2Width(got2, v, 6);
    if (got3 != std::string(ref3, (size_t)n3)) {
      std::fprintf(stderr, "fixed3 mismatch for %.17g: got='%s' ref='%s'\n", v, got3.c_str(), ref3);
      std::abort();
    }
    if (got2 != std::string(ref2, (size_t)n2)) {
      std::fprintf(stderr, "fixed2 mismatch for %.17g: got='%s' ref='%s'\n", v, got2.c_str(), ref2);
      std::abort();
    }
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(-1e6, 1e6);
  for (int i = 0; i < 200000; ++i) {
    const double v = dist(rng);
    char ref3[64], ref2[64];
    const int n3 = std::snprintf(ref3, sizeof ref3, "%8.3f", v);
    const int n2 = std::snprintf(ref2, sizeof ref2, "%6.2f", v);
    std::string got3, got2;
    af2_pdb_detail::appendFixed3Width(got3, v, 8);
    af2_pdb_detail::appendFixed2Width(got2, v, 6);
    CHECK(got3 == std::string(ref3, (size_t)n3));
    CHECK(got2 == std::string(ref2, (size_t)n2));
  }
}

void testPdbParityAndOverflowSafety() {
  std::vector<float> mask37(21 * 37, 0.f);
  for (int aa = 0; aa < 21; ++aa) {
    for (int a = 0; a < 37; ++a) {
      // Enable ~10 atoms per residue, covering every one of the 37 atom slots across aa=0..20.
      if (a < 5 || ((aa + a) % 5 == 0)) mask37[aa * 37 + a] = 1.f;
    }
  }

  // L=0 empty structure
  {
    std::string got = formatAf2Pdb(0, nullptr, 0, nullptr, nullptr, mask37.data(), nullptr, nullptr,
                                   ATOM37, RESTYPE3, pdbChainRef);
    CHECK(got == "END\n");
  }

  // Boundary resSeq, >62 chains, negative/out-of-range aatype, wide coordinates (FLT_MAX stack-over-read regression)
  {
    const int resSeqs[] = {-1000000, -10000, -9999, -1000, -999, -1, 0, 1, 9999, 10000, 99999, 100000, 1234567};
    const int L = 130;
    std::vector<int> asym(L), aatype(L), ri(L);
    std::vector<float> pos((size_t)L * 37 * 3, 0.f), plddt(L, 85.25f);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> coord(-500.f, 500.f);
    std::uniform_real_distribution<float> bf(0.f, 100.f);
    for (int i = 0; i < L; ++i) {
      asym[i] = 10 + (i / 2);  // 65 chains -> wraps past 62
      aatype[i] = (i == 0) ? -3 : (i == 1) ? 25 : (i % 21);
      ri[i] = resSeqs[i % (int)(sizeof(resSeqs) / sizeof(resSeqs[0]))] - 1;
      plddt[i] = bf(rng);
      for (int a = 0; a < 37; ++a) {
        pos[((size_t)i * 37 + a) * 3 + 0] = coord(rng);
        pos[((size_t)i * 37 + a) * 3 + 1] = coord(rng);
        pos[((size_t)i * 37 + a) * 3 + 2] = coord(rng);
      }
    }
    // Inject extreme wide coordinates that exceeded line[128] in the baseline af2.cu writer.
    pos[0] = FLT_MAX;
    pos[1] = -FLT_MAX;
    pos[2] = FLT_MAX;
    plddt[0] = -0.0f;

    const std::string ref = refFormatPdb(L, asym.data(), 10, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data());
    const std::string got = formatAf2Pdb(L, asym.data(), 10, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data(),
                                         ATOM37, RESTYPE3, pdbChainRef);
    CHECK(got == ref);
  }

  // Serial wrapping past 100,000 atoms
  {
    const int L = 3000;
    std::vector<float> fullMask(21 * 37, 1.f);  // 3000 * 37 = 111,000 atoms -> wraps 100,000
    std::vector<int> asym(L, 0), aatype(L, 0), ri(L);
    std::vector<float> pos((size_t)L * 37 * 3, 1.25f), plddt(L, 90.0f);
    for (int i = 0; i < L; ++i) ri[i] = i;
    const std::string ref = refFormatPdb(L, asym.data(), 0, aatype.data(), ri.data(), fullMask.data(), pos.data(), plddt.data());
    const std::string got = formatAf2Pdb(L, asym.data(), 0, aatype.data(), ri.data(), fullMask.data(), pos.data(), plddt.data(),
                                         ATOM37, RESTYPE3, pdbChainRef);
    CHECK(got == ref);
  }

  // Recycle-pass double-coordinate writer (including DBL_MAX > 300 chars per coordinate)
  {
    std::string got;
    appendAf2PassPdbAtomLine(got, 1, "CA", "ALA", 'A', 42, DBL_MAX, -DBL_MAX, 1.2345, 91.5f);
    const std::string ref = refPassLine(1, "CA", "ALA", 'A', 42, DBL_MAX, -DBL_MAX, 1.2345, 91.5f);
    CHECK(got == ref);

    got.clear();
    appendAf2PassPdbAtomLine(got, 99999, "OXT", "UNK", '9', -12, -0.0, 0.0005, -999.9995, -0.0f);
    const std::string ref2 = refPassLine(99999, "OXT", "UNK", '9', -12, -0.0, 0.0005, -999.9995, -0.0f);
    CHECK(got == ref2);
  }

  // Empty atomName must not embed a NUL byte in PDB element column 78.
  {
    std::string got;
    appendAf2PdbAtomLine(got, 1, "", "ALA", 'A', "   1    ", 8, 1.0, 2.0, 3.0, 50.0f);
    CHECK(got.find('\0') == std::string::npos);
    CHECK(got.size() >= 2 && got[got.size() - 2] == ' ' && got.back() == '\n');

    got.clear();
    appendAf2PassPdbAtomLine(got, 1, "", "ALA", 'A', 1, 1.0, 2.0, 3.0, 50.0f);
    CHECK(got.find('\0') == std::string::npos);
    CHECK(got.size() >= 2 && got[got.size() - 2] == ' ' && got.back() == '\n');
  }

  // Negative L returns "END\n" without size_t wraparound in reserve().
  {
    std::string got = formatAf2Pdb(-1, nullptr, 0, nullptr, nullptr, mask37.data(), nullptr, nullptr,
                                   ATOM37, RESTYPE3, pdbChainRef);
    CHECK(got == "END\n");
  }

  // Signed-overflow and negative-delta boundary checks for ri[i] + 1 and asym[i] - firstAsym.
  {
    const int L = 3;
    const int asym[L] = {std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), -1};
    const int aatype[L] = {0, 0, 0};
    const int ri[L] = {std::numeric_limits<int>::max(), std::numeric_limits<int>::min(), -1000000};
    std::vector<float> pos((size_t)L * 37 * 3, 1.0f), plddt(L, 75.0f);
    const std::string got = formatAf2Pdb(L, asym, 1, aatype, ri, mask37.data(), pos.data(), plddt.data(),
                                         ATOM37, RESTYPE3, pdbChainRef);
    CHECK(got.find('\0') == std::string::npos);
    // ri[0] = INT_MAX -> (int64_t)INT_MAX + 1 = 2147483648 -> 83648 mod 100000.
    CHECK(got.find("83648   ") != std::string::npos);
    // ri[1] = INT_MIN -> (int64_t)INT_MIN + 1 = -2147483647 -> 16353 mod 100000.
    CHECK(got.find("16353   ") != std::string::npos);
    // asym[2] - firstAsym = -2 -> (-2 mod 62) = 60 -> '8'.
    CHECK(got.find("ALA 8") != std::string::npos);
  }
}

void runBench() {
  const int L = 1250;  // ~10,000 atoms
  const int reps = 50;
  std::vector<float> mask37(21 * 37, 0.f);
  for (int aa = 0; aa < 21; ++aa)
    for (int a = 0; a < 8; ++a) mask37[aa * 37 + a] = 1.f;  // 10,000 atoms exact
  std::vector<int> asym(L), aatype(L), ri(L);
  std::vector<float> pos((size_t)L * 37 * 3), plddt(L);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> coord(-200.f, 200.f);
  std::uniform_real_distribution<float> bf(20.f, 99.f);
  for (int i = 0; i < L; ++i) {
    asym[i] = i / 400;
    aatype[i] = i % 20;
    ri[i] = i % 400;
    plddt[i] = bf(rng);
    for (int a = 0; a < 37; ++a) {
      pos[((size_t)i * 37 + a) * 3 + 0] = coord(rng);
      pos[((size_t)i * 37 + a) * 3 + 1] = coord(rng);
      pos[((size_t)i * 37 + a) * 3 + 2] = coord(rng);
    }
  }
  const std::string refCheck = refFormatPdb(L, asym.data(), 0, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data());
  const std::string gotCheck = formatAf2Pdb(L, asym.data(), 0, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data(),
                                            ATOM37, RESTYPE3, pdbChainRef);
  CHECK(gotCheck == refCheck);

  auto t0 = std::chrono::steady_clock::now();
  size_t refBytes = 0;
  for (int r = 0; r < reps; ++r)
    refBytes += refFormatPdb(L, asym.data(), 0, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data()).size();
  auto t1 = std::chrono::steady_clock::now();
  size_t gotBytes = 0;
  for (int r = 0; r < reps; ++r)
    gotBytes += formatAf2Pdb(L, asym.data(), 0, aatype.data(), ri.data(), mask37.data(), pos.data(), plddt.data(),
                             ATOM37, RESTYPE3, pdbChainRef).size();
  auto t2 = std::chrono::steady_clock::now();
  CHECK(refBytes == gotBytes);

  const double refMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double gotMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
  std::printf("BENCH 10000 atoms x %d: baseline=%.2f ms, opt=%.2f ms, speedup=%.2fx\n",
              reps, refMs, gotMs, refMs / gotMs);
}

}  // namespace

int main(int argc, char** argv) {
  testFixedFormatEdgeCases();
  testPdbParityAndOverflowSafety();
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) runBench();
  std::printf("af2_pdb_format_test: PASS\n");
  return 0;
}
