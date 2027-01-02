// Fast, allocation-free AlphaFold2 PDB record formatting (shared by af2.cu and CPU tests).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace af2_pdb_detail {

inline char* writeUIntRev(char* p, uint64_t v) noexcept {
  do { *--p = (char)('0' + (v % 10ULL)); v /= 10ULL; } while (v != 0ULL);
  return p;
}

// Right-aligned signed decimal integer of minimum width `width` (matches "%*d").
inline void appendIntWidth(std::string& out, int v, size_t width) {
  char buf[24];
  char* end = buf + sizeof(buf);
  char* p;
  if (v < 0) {
    p = writeUIntRev(end, (uint64_t)(-(int64_t)v));
    *--p = '-';
  } else {
    p = writeUIntRev(end, (uint64_t)v);
  }
  const size_t len = (size_t)(end - p);
  if (len < width) out.append(width - len, ' ');
  out.append(p, len);
}

// Byte-exact equivalent of snprintf("%*.*f", width, 3, dv) without stack buffer over-read on huge values.
inline void appendFixed3Width(std::string& out, double dv, size_t width) {
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 1000.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const uint64_t n = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
      const uint64_t r = n % 1000ULL;
      char buf[32];
      char* end = buf + sizeof(buf);
      char* p = end;
      *--p = (char)('0' + (r % 10ULL));
      *--p = (char)('0' + ((r / 10ULL) % 10ULL));
      *--p = (char)('0' + (r / 100ULL));
      *--p = '.';
      p = writeUIntRev(p, n / 1000ULL);
      if (std::signbit(dv)) *--p = '-';
      const size_t len = (size_t)(end - p);
      if (len < width) out.append(width - len, ' ');
      out.append(p, len);
      return;
    }
  }
  char b[64];
  const int len = std::snprintf(b, sizeof b, "%*.3f", (int)width, dv);
  if (len > 0) {
    if ((size_t)len < sizeof(b)) {
      out.append(b, (size_t)len);
    } else {
      std::string dyn((size_t)len + 1, '\0');
      const int n2 = std::snprintf(&dyn[0], dyn.size(), "%*.3f", (int)width, dv);
      if (n2 > 0) out.append(dyn.data(), std::min<size_t>((size_t)n2, dyn.size() - 1));
    }
  }
}

// Byte-exact equivalent of snprintf("%*.*f", width, 2, (double)fv) without stack buffer over-read on huge values.
inline void appendFixed2Width(std::string& out, double dv, size_t width) {
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 100.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const uint64_t n = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
      const uint64_t r = n % 100ULL;
      char buf[32];
      char* end = buf + sizeof(buf);
      char* p = end;
      *--p = (char)('0' + (r % 10ULL));
      *--p = (char)('0' + (r / 10ULL));
      *--p = '.';
      p = writeUIntRev(p, n / 100ULL);
      if (std::signbit(dv)) *--p = '-';
      const size_t len = (size_t)(end - p);
      if (len < width) out.append(width - len, ' ');
      out.append(p, len);
      return;
    }
  }
  char b[64];
  const int len = std::snprintf(b, sizeof b, "%*.2f", (int)width, dv);
  if (len > 0) {
    if ((size_t)len < sizeof(b)) {
      out.append(b, (size_t)len);
    } else {
      std::string dyn((size_t)len + 1, '\0');
      const int n2 = std::snprintf(&dyn[0], dyn.size(), "%*.2f", (int)width, dv);
      if (n2 > 0) out.append(dyn.data(), std::min<size_t>((size_t)n2, dyn.size() - 1));
    }
  }
}

// Left-aligned 4-char PDB atom name field matching "%-4s" of (strlen(name) < 4 ? " " + name : name).
inline void appendAtomNameField(std::string& out, const char* atomName) {
  const size_t len = std::strlen(atomName);
  if (len < 4) {
    out.push_back(' ');
    out.append(atomName, len);
    if (len < 3) out.append(3 - len, ' ');
  } else {
    out.append(atomName, len);
  }
}

// Formats the 8-byte residue sequence + insertion/padding field used by AF2 final PDB output.
inline void formatResField(char out[8], int64_t resSeq) noexcept {
  int val;
  size_t width;
  if (resSeq >= -999 && resSeq <= 9999) {
    val = (int)resSeq;
    width = 4;
  } else if (resSeq >= -9999 && resSeq <= 99999) {
    val = (int)resSeq;
    width = 5;
  } else {
    val = (int)(((resSeq % 100000LL) + 100000LL) % 100000LL);
    width = 5;
  }
  char buf[24];
  char* end = buf + sizeof(buf);
  char* p;
  if (val < 0) {
    p = writeUIntRev(end, (uint64_t)(-(int64_t)val));
    *--p = '-';
  } else {
    p = writeUIntRev(end, (uint64_t)val);
  }
  const size_t len = (size_t)(end - p);
  size_t pos = 0;
  while (pos + len < width) out[pos++] = ' ';
  std::memcpy(out + pos, p, len);
  pos += len;
  while (pos < 8) out[pos++] = ' ';
}

}  // namespace af2_pdb_detail

// Appends one ATOM record matching:
// "ATOM  %5d %-4s %3s %c%s%8.3f%8.3f%8.3f%6.2f%6.2f           %c\n"
inline void appendAf2PdbAtomLine(std::string& out, int serial, const char* atomName, const char* resName,
                                 char chain, const char* resField, size_t resFieldLen,
                                 double x, double y, double z, float bfactor) {
  out.append("ATOM  ", 6);
  af2_pdb_detail::appendIntWidth(out, serial, 5);
  out.push_back(' ');
  af2_pdb_detail::appendAtomNameField(out, atomName);
  out.push_back(' ');
  const size_t rlen = std::strlen(resName);
  if (rlen < 3) out.append(3 - rlen, ' ');
  out.append(resName, rlen);
  out.push_back(' ');
  out.push_back(chain);
  out.append(resField, resFieldLen);
  af2_pdb_detail::appendFixed3Width(out, x, 8);
  af2_pdb_detail::appendFixed3Width(out, y, 8);
  af2_pdb_detail::appendFixed3Width(out, z, 8);
  out.append("  1.00", 6);
  af2_pdb_detail::appendFixed2Width(out, (double)bfactor, 6);
  out.append("           ", 11);
  out.push_back(atomName[0] ? atomName[0] : ' ');
  out.push_back('\n');
}

// Appends one recycle-pass ATOM record matching:
// "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f           %c\n"
inline void appendAf2PassPdbAtomLine(std::string& out, int serial, const char* atomName, const char* resName,
                                     char chain, int resSeq, double x, double y, double z, float bfactor) {
  out.append("ATOM  ", 6);
  af2_pdb_detail::appendIntWidth(out, serial, 5);
  out.push_back(' ');
  af2_pdb_detail::appendAtomNameField(out, atomName);
  out.push_back(' ');
  const size_t rlen = std::strlen(resName);
  if (rlen < 3) out.append(3 - rlen, ' ');
  out.append(resName, rlen);
  out.push_back(' ');
  out.push_back(chain);
  af2_pdb_detail::appendIntWidth(out, resSeq, 4);
  out.append("    ", 4);
  af2_pdb_detail::appendFixed3Width(out, x, 8);
  af2_pdb_detail::appendFixed3Width(out, y, 8);
  af2_pdb_detail::appendFixed3Width(out, z, 8);
  out.append("  1.00", 6);
  af2_pdb_detail::appendFixed2Width(out, (double)bfactor, 6);
  out.append("           ", 11);
  out.push_back(atomName[0] ? atomName[0] : ' ');
  out.push_back('\n');
}

inline std::string formatAf2Pdb(int L, const int* asym, int firstAsym, const int* aatype, const int* ri,
                                const float* mask37, const float* pos, const float* plddt,
                                const char* const* atom37, const char* const* restype3,
                                char (*chainFn)(int)) {
  std::string pdb;
  if (L > 0) pdb.reserve((size_t)L * 8 * 82);
  int serial = 1;
  char resField[8];
  for (int i = 0; i < L; ++i) {
    if (i > 0 && asym[i] != asym[i - 1]) pdb.append("TER\n", 4);
    const int aa = std::min(std::max(aatype[i], 0), 20);
    const int64_t chainDelta = (int64_t)asym[i] - (int64_t)firstAsym;
    const char chain = chainFn((int)(((chainDelta % 62LL) + 62LL) % 62LL));
    af2_pdb_detail::formatResField(resField, (int64_t)ri[i] + 1LL);
    const char* resName = restype3[aatype[i] > 19 ? 20 : aa];
    const float b = plddt[i];
    for (int a = 0; a < 37; ++a) {
      if (mask37[aa * 37 + a] == 0.f) continue;
      const float* p = &pos[((size_t)i * 37 + a) * 3];
      const int s = serial;
      if (++serial == 100000) serial = 0;
      appendAf2PdbAtomLine(pdb, s, atom37[a], resName, chain, resField, 8,
                           (double)p[0], (double)p[1], (double)p[2], b);
    }
  }
  if (L > 0) pdb.append("TER\n", 4);
  pdb.append("END\n", 4);
  return pdb;
}
