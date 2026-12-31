// Standalone CPU regression test for host safety hardening in af3/src/weightcache.h.
// Build & run (no CUDA toolkit required):
//   c++ -std=c++20 -O2 -Wall -Wextra -pthread -Iaf3/src af3/weightcache_safety_test.cpp -ldl -o /tmp/weightcache_safety_test && /tmp/weightcache_safety_test

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

struct TestExitError : std::runtime_error {
  int code;
  explicit TestExitError(int c) : std::runtime_error("lfExit(" + std::to_string(c) + ")"), code(c) {}
};
inline std::function<void()> gBeforeExitHook;
[[noreturn]] inline void testLfExit(int code) {
  if (gBeforeExitHook) gBeforeExitHook();
  throw TestExitError(code);
}
#define LF_WEIGHTCACHE_EXIT(code) testLfExit(code)

#include "weightcache.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailures;
  }
}

template <class Fn>
void checkExits(Fn&& fn, const char* msg) {
  bool exited = false;
  try {
    fn();
  } catch (const TestExitError& e) {
    exited = (e.code == 1);
  }
  check(exited, msg);
}

void writeFile(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "FATAL: cannot write %s\n", path.c_str()); std::exit(2); }
  f.write(data.data(), (std::streamsize)data.size());
  if (!f) { std::fprintf(stderr, "FATAL: cannot flush %s\n", path.c_str()); std::exit(2); }
}

void appendRecord(std::string& out, const std::string& scope, const std::string& name,
                  const std::string& dtype, const std::vector<int32_t>& shape,
                  const void* payload, uint32_t payloadBytes) {
  int32_t h[5] = {(int32_t)scope.size(), (int32_t)name.size(), (int32_t)dtype.size(),
                  (int32_t)shape.size(), (int32_t)payloadBytes};
  out.append(reinterpret_cast<const char*>(h), sizeof h);
  out.append(scope);
  out.append(name);
  out.append(dtype);
  if (!shape.empty()) out.append(reinterpret_cast<const char*>(shape.data()), shape.size() * 4);
  if (payloadBytes > 0) {
    if (payload) out.append(reinterpret_cast<const char*>(payload), payloadBytes);
    else out.append(payloadBytes, '\0');
  }
}

void put16(std::string& s, uint16_t v) {
  s.push_back((char)(v & 0xff));
  s.push_back((char)((v >> 8) & 0xff));
}

void put32(std::string& s, uint32_t v) {
  for (int i = 0; i < 4; ++i) s.push_back((char)((v >> (8 * i)) & 0xff));
}

void put64(std::string& s, uint64_t v) {
  for (int i = 0; i < 8; ++i) s.push_back((char)((v >> (8 * i)) & 0xff));
}

std::string makeNpyF32(const std::vector<int>& shape, const std::vector<float>& vals) {
  std::string shp = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    shp += std::to_string(shape[i]);
    if (shape.size() == 1 || i + 1 < shape.size()) shp += ", ";
  }
  shp += ")";
  std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shp + ", }";
  while ((10 + hdr.size() + 1) % 16 != 0) hdr.push_back(' ');
  hdr.push_back('\n');
  std::string npy = "\x93NUMPY";
  npy.push_back(1);
  npy.push_back(0);
  put16(npy, (uint16_t)hdr.size());
  npy += hdr;
  npy.append(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
  return npy;
}

void writeCustomNpz(const std::string& path, const std::string& name, const std::string& npy,
                    uint16_t method, const std::string& zipComment, bool forceZip64) {
  std::string body, cd;
  const uint32_t localOff = 0;
  const std::string fname = name + ".npy";
  body.append("PK\x03\x04", 4);
  put16(body, 20); put16(body, 0); put16(body, method); put16(body, 0); put16(body, 0);
  put32(body, 0); put32(body, (uint32_t)npy.size()); put32(body, (uint32_t)npy.size());
  put16(body, (uint16_t)fname.size()); put16(body, 0);
  body += fname;
  body += npy;

  cd.append("PK\x01\x02", 4);
  put16(cd, 20); put16(cd, 20); put16(cd, 0); put16(cd, method); put16(cd, 0); put16(cd, 0);
  put32(cd, 0); put32(cd, (uint32_t)npy.size()); put32(cd, (uint32_t)npy.size());
  put16(cd, (uint16_t)fname.size()); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0);
  put32(cd, 0); put32(cd, localOff);
  cd += fname;

  const uint64_t cdOff = body.size();
  body += cd;

  if (forceZip64) {
    const uint64_t e64Off = body.size();
    body.append("PK\x06\x06", 4);
    put64(body, 44);
    put16(body, 45); put16(body, 45);
    put32(body, 0); put32(body, 0);
    put64(body, 1); put64(body, 1);
    put64(body, cd.size());
    put64(body, cdOff);

    // Zip64 EOCD locator immediately before EOCD.
    body.append("PK\x06\x07", 4);
    put32(body, 0);
    put64(body, e64Off);
    put32(body, 1);
  }

  body.append("PK\x05\x06", 4);
  put16(body, 0); put16(body, 0);
  put16(body, forceZip64 ? 0xffffu : 1u);
  put16(body, forceZip64 ? 0xffffu : 1u);
  put32(body, (uint32_t)cd.size());
  put32(body, forceZip64 ? 0xffffffffu : (uint32_t)cdOff);
  put16(body, (uint16_t)zipComment.size());
  body += zipComment;
  writeFile(path, body);
}

struct TempDir {
  std::string path;
  TempDir() {
    auto base = std::filesystem::temp_directory_path() /
                ("lf_wc_safety_" + std::to_string((long)::getpid()) + "_XXXXXX");
    path = base.string();
    for (char& c : path) if (c == '\\') c = '/';
    if (!::mkdtemp(path.data())) {
      std::fprintf(stderr, "FATAL: mkdtemp failed for %s\n", path.c_str());
      std::exit(2);
    }
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

bool endsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void testFindBlobSourceTrimming(const std::string& root) {
  const std::string dir = root + "/two_blobs";
  std::filesystem::create_directories(dir);
  writeFile(dir + "/esmfold2_1.bin.zst", "a");
  writeFile(dir + "/esmfold2_1.int8.bin.zst", "b");

  // 1. Trailing LF (standard echo / Python write_text).
  writeFile(dir + "/.source", "https://huggingface.co/sokrypton/af3-any-model/resolve/main/esmfold2/esmfold2_1.int8.bin.zst\n");
  try {
    check(endsWith(findBlob(dir), "/esmfold2_1.int8.bin.zst"), "findBlob trims trailing LF in .source");
  } catch (const TestExitError&) {
    check(false, "findBlob trims trailing LF in .source (threw exit)");
  }

  // 2. Trailing CRLF.
  writeFile(dir + "/.source", "https://huggingface.co/sokrypton/af3-any-model/resolve/main/esmfold2/esmfold2_1.bin.zst\r\n");
  try {
    check(endsWith(findBlob(dir), "/esmfold2_1.bin.zst"), "findBlob trims trailing CRLF in .source");
  } catch (const TestExitError&) {
    check(false, "findBlob trims trailing CRLF in .source (threw exit)");
  }

  // 3. Trailing spaces and tabs + LF.
  writeFile(dir + "/.source", "https://example.org/esmfold2_1.int8.bin.zst \t \n");
  try {
    check(endsWith(findBlob(dir), "/esmfold2_1.int8.bin.zst"), "findBlob trims trailing spaces/tabs in .source");
  } catch (const TestExitError&) {
    check(false, "findBlob trims trailing spaces/tabs in .source (threw exit)");
  }

  // 4. Bare filename without slash + leading/trailing whitespace.
  writeFile(dir + "/.source", "  esmfold2_1.bin.zst\n");
  try {
    check(endsWith(findBlob(dir), "/esmfold2_1.bin.zst"), "findBlob handles bare filename with whitespace in .source");
  } catch (const TestExitError&) {
    check(false, "findBlob handles bare filename with whitespace in .source (threw exit)");
  }

  // 5. Trailing slash, whitespace-only, unknown name, and missing .source must still refuse.
  writeFile(dir + "/.source", "https://example.org/esmfold2/\n");
  checkExits([&] { (void)findBlob(dir); }, "findBlob refuses trailing-slash .source");

  writeFile(dir + "/.source", "  \t\r\n");
  checkExits([&] { (void)findBlob(dir); }, "findBlob refuses whitespace-only .source");

  writeFile(dir + "/.source", "https://example.org/other.bin.zst\n");
  checkExits([&] { (void)findBlob(dir); }, "findBlob refuses unmatched .source");

  std::filesystem::remove(dir + "/.source");
  checkExits([&] { (void)findBlob(dir); }, "findBlob refuses multi-blob dir without .source");
}

void testFindNpzMultiDisambiguation(const std::string& root) {
  // 0 and 1 npz preserve existing behavior.
  const std::string d0 = root + "/npz_zero";
  std::filesystem::create_directories(d0);
  check(findNpz(d0).empty(), "findNpz returns empty when none present");

  const std::string d1 = root + "/npz_one";
  std::filesystem::create_directories(d1);
  writeFile(d1 + "/esmfold2_1.lm.npz", "x");
  check(endsWith(findNpz(d1), "/esmfold2_1.lm.npz"), "findNpz returns sole *.lm.npz");

  // 2 *.lm.npz files: must honor .source for BOTH choices, and refuse if ambiguous.
  const std::string d2 = root + "/npz_two";
  std::filesystem::create_directories(d2);
  writeFile(d2 + "/esmfold2.lm.npz", "x");
  writeFile(d2 + "/esmfold2_1.lm.npz", "y");

  writeFile(d2 + "/.source", "https://example.org/esmfold2.int8.bin.zst\n");
  try {
    check(endsWith(findNpz(d2), "/esmfold2.lm.npz"), "findNpz selects esmfold2.lm.npz matching .source");
  } catch (const TestExitError&) {
    check(false, "findNpz selects esmfold2.lm.npz matching .source (threw exit)");
  }

  writeFile(d2 + "/.source", "https://example.org/esmfold2_1.int8.bin.zst\n");
  try {
    check(endsWith(findNpz(d2), "/esmfold2_1.lm.npz"), "findNpz selects esmfold2_1.lm.npz matching .source");
  } catch (const TestExitError&) {
    check(false, "findNpz selects esmfold2_1.lm.npz matching .source (threw exit)");
  }

  std::filesystem::remove(d2 + "/.source");
  checkExits([&] { (void)findNpz(d2); }, "findNpz refuses ambiguous multi-*.lm.npz without .source");

  // Stale .source naming absent b.bin.zst must not cross-pair lone a.bin.zst with b.lm.npz.
  {
    const std::string ds = root + "/npz_stale_source";
    std::filesystem::create_directories(ds);
    writeFile(ds + "/a.bin.zst", "blob_a");
    writeFile(ds + "/a.lm.npz", "npz_a");
    writeFile(ds + "/b.lm.npz", "npz_b");
    writeFile(ds + "/.source", "b.bin.zst\n");
    try {
      check(endsWith(findBlob(ds), "/a.bin.zst"), "findBlob selects lone a.bin.zst despite stale .source");
      check(endsWith(findNpz(ds), "/a.lm.npz"), "findNpz pairs lone a.bin.zst with a.lm.npz despite stale .source");
    } catch (const TestExitError&) {
      check(false, "findNpz pairs lone a.bin.zst with a.lm.npz despite stale .source (threw exit)");
    }
  }
  {
    const std::string ds2 = root + "/npz_stale_source_unmatched";
    std::filesystem::create_directories(ds2);
    writeFile(ds2 + "/a.bin.zst", "blob_a");
    writeFile(ds2 + "/b.lm.npz", "npz_b");
    writeFile(ds2 + "/c.lm.npz", "npz_c");
    writeFile(ds2 + "/.source", "b.bin.zst\n");
    checkExits([&] { (void)findNpz(ds2); }, "findNpz refuses stale .source when lone blob has no matching .lm.npz");
  }
}

void testManifestConsistency(const std::string& root) {
  std::string s0, s1;
  appendRecord(s0, "trunk", "a", "float32", {4}, nullptr, 16);
  appendRecord(s1, "trunk", "b", "float32", {4}, nullptr, 16);

  // 1. Truncated done (only 000) while sizes lists both 000 and 001.
  {
    const std::string dir = root + "/trunc_done";
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/001", s1);
    writeFile(dir + "/done", "000\n");
    writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n001 " + std::to_string(s1.size()) + "\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects truncated done missing shard listed in sizes");
  }

  // 2. Duplicate shard entry in done (with and without sizes).
  for (bool withSizes : {false, true}) {
    const std::string dir = root + (withSizes ? "/dup_done_sz" : "/dup_done_nosz");
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000\n000\n");
    if (withSizes) writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects duplicate shard in done");
  }

  // 3. Trailing garbage on a done line.
  {
    const std::string dir = root + "/garbage_done";
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000 corrupt\n");
    writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects trailing tokens in done");
  }

  // 4. Malformed line in sizes (extra token / non-numeric line).
  {
    const std::string dir = root + "/bad_sizes_extra";
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000\n");
    writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + " extra\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects extra token in sizes");
  }
  {
    const std::string dir = root + "/bad_sizes_tail";
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000\n");
    writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n001 badsize\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects malformed trailing line in sizes");
  }

  // 5. Unreadable / non-regular sizes entry must reject cache rather than silently setting hasSizes = false.
  {
    const std::string dir = root + "/sizes_is_dir";
    std::filesystem::create_directories(dir + "/sizes");
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000\n");
    std::vector<WeightCacheRecord> recs;
    check(weightCacheShards(dir, &recs, 0).empty() && recs.empty(),
          "weightCacheShards rejects directory sizes instead of treating cache as legacy");
  }
#ifndef _WIN32
  if (::geteuid() != 0) {
    const std::string dir = root + "/sizes_chmod000";
    std::filesystem::create_directories(dir);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/done", "000\n");
    writeFile(dir + "/sizes", "000 999999\n");
    ::chmod((dir + "/sizes").c_str(), 0000);
    std::vector<WeightCacheRecord> recs;
    const auto got = weightCacheShards(dir, &recs, 0);
    ::chmod((dir + "/sizes").c_str(), 0644);
    check(got.empty() && recs.empty(),
          "weightCacheShards rejects chmod 000 sizes instead of silently skipping size check");
  }
#endif
}

void testNpzZipCommentAndZip64Locator(const std::string& root) {
  const std::string npy = makeNpyF32({2, 2}, {1.f, 2.f, 3.f, 4.f});

  // 1. Valid ZIP whose comment contains "PK\x05\x06" within the final 21 bytes.
  {
    const std::string npz = root + "/comment_eocd_sig.lm.npz";
    std::string comment = "prefix";
    comment.append("PK\x05\x06", 4);
    comment += "tail";
    writeCustomNpz(npz, "w_comment", npy, 0, comment, false);
    std::vector<WeightCacheRecord> recs;
    try {
      const auto shards = npzShards(npz, &recs, 0);
      check(shards.size() == 1 && recs.size() == 1 && recs[0].name == "w_comment",
            "npzShards parses valid ZIP with PK\\x05\\x06 inside comment");
    } catch (const TestExitError&) {
      check(false, "npzShards parses valid ZIP with PK\\x05\\x06 inside comment (threw exit)");
    }
  }

  // 2. Valid Zip64 archive whose comment contains "PK\x06\x07" (fake Zip64 locator signature).
  {
    const std::string npz = root + "/zip64_comment_loc_sig.lm.npz";
    std::string comment = "meta";
    comment.append("PK\x06\x07", 4);
    comment.append(20, 'x');
    writeCustomNpz(npz, "w_zip64", npy, 0, comment, true);
    std::vector<WeightCacheRecord> recs;
    try {
      const auto shards = npzShards(npz, &recs, 0);
      check(shards.size() == 1 && recs.size() == 1 && recs[0].name == "w_zip64",
            "npzShards locates Zip64 locator at eocd-20 despite PK\\x06\\x07 in comment");
    } catch (const TestExitError&) {
      check(false, "npzShards locates Zip64 locator at eocd-20 despite PK\\x06\\x07 in comment (threw exit)");
    }
  }

  // 3. Valid 2-entry ZIP whose comment is a forged 22-byte EOCD pointing to only entry 2 ("y"):
  //    npzShards must validate CD consistency, skip the forged EOCD, and extract BOTH ["x", "y"].
  {
    const std::string npz = root + "/two_forged_eocd.lm.npz";
    const std::string npyX = makeNpyF32({1}, {1.f});
    const std::string npyY = makeNpyF32({1}, {2.f});
    std::string body, cdX, cdY;
    auto appendEntry = [&](const std::string& name, const std::string& data, std::string& cdOut) {
      const uint32_t localOff = (uint32_t)body.size();
      const std::string fname = name + ".npy";
      body.append("PK\x03\x04", 4);
      put16(body, 20); put16(body, 0); put16(body, 0); put16(body, 0); put16(body, 0);
      put32(body, 0); put32(body, (uint32_t)data.size()); put32(body, (uint32_t)data.size());
      put16(body, (uint16_t)fname.size()); put16(body, 0);
      body += fname;
      body += data;
      cdOut.append("PK\x01\x02", 4);
      put16(cdOut, 20); put16(cdOut, 20); put16(cdOut, 0); put16(cdOut, 0); put16(cdOut, 0); put16(cdOut, 0);
      put32(cdOut, 0); put32(cdOut, (uint32_t)data.size()); put32(cdOut, (uint32_t)data.size());
      put16(cdOut, (uint16_t)fname.size()); put16(cdOut, 0); put16(cdOut, 0); put16(cdOut, 0); put16(cdOut, 0);
      put32(cdOut, 0); put32(cdOut, localOff);
      cdOut += fname;
    };
    appendEntry("x", npyX, cdX);
    appendEntry("y", npyY, cdY);
    const uint32_t cdOff = (uint32_t)body.size();
    const uint32_t cdYOff = cdOff + (uint32_t)cdX.size();
    body += cdX;
    body += cdY;
    std::string forgedEocd;
    forgedEocd.append("PK\x05\x06", 4);
    put16(forgedEocd, 0); put16(forgedEocd, 0);
    put16(forgedEocd, 1); put16(forgedEocd, 1);
    put32(forgedEocd, (uint32_t)cdY.size());
    put32(forgedEocd, cdYOff);
    put16(forgedEocd, 0);
    // Real EOCD with forgedEocd as its comment.
    body.append("PK\x05\x06", 4);
    put16(body, 0); put16(body, 0);
    put16(body, 2); put16(body, 2);
    put32(body, (uint32_t)(cdX.size() + cdY.size()));
    put32(body, cdOff);
    put16(body, (uint16_t)forgedEocd.size());
    body += forgedEocd;
    writeFile(npz, body);
    std::vector<WeightCacheRecord> recs;
    try {
      const auto shards = npzShards(npz, &recs, 0);
      check(shards.size() == 1 && recs.size() == 2 && recs[0].name == "x" && recs[1].name == "y",
            "npzShards ignores forged EOCD inside ZIP comment and extracts both x and y");
    } catch (const TestExitError&) {
      check(false, "npzShards ignores forged EOCD inside ZIP comment (threw exit)");
    }
  }

  // 4. Malformed .npy shapes "(1,,1)", "(,1)", "(,)", and embedded-NUL "(1\0x,)" must be rejected.
  {
    auto makeRawShapeNpy = [](const std::string& shapeInner, const std::vector<float>& vals) {
      std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + shapeInner + "), }";
      while ((10 + hdr.size() + 1) % 16 != 0) hdr.push_back(' ');
      hdr.push_back('\n');
      std::string out = "\x93NUMPY";
      out.push_back(1);
      out.push_back(0);
      put16(out, (uint16_t)hdr.size());
      out += hdr;
      out.append(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
      return out;
    };
    const std::string badShapes[] = {
        "1,,1",
        ",1",
        ",",
        std::string("1\0x,", 4),
    };
    for (size_t idx = 0; idx < sizeof(badShapes) / sizeof(badShapes[0]); ++idx) {
      const std::string npz = root + "/bad_shape_" + std::to_string(idx) + ".lm.npz";
      writeCustomNpz(npz, "bad", makeRawShapeNpy(badShapes[idx], {1.f}), 0, "", false);
      checkExits([&] { (void)npzShards(npz); }, "npzShards rejects malformed .npy shape");
    }
    // Valid 0-D scalar "()" must still succeed.
    const std::string scalarNpz = root + "/scalar_shape.lm.npz";
    writeCustomNpz(scalarNpz, "s0", makeRawShapeNpy("", {42.f}), 0, "", false);
    std::vector<WeightCacheRecord> recs;
    try {
      const auto shards = npzShards(scalarNpz, &recs, 0);
      check(shards.size() == 1 && recs.size() == 1 && recs[0].name == "s0" && recs[0].shape.empty(),
            "npzShards accepts valid 0-D scalar shape ()");
    } catch (const TestExitError&) {
      check(false, "npzShards accepts valid 0-D scalar shape () (threw exit)");
    }
  }
}

void testErrorPathCleanupNoPartLeaks(const std::string& root) {
  const std::string sub = root + "/err_cleanup";
  std::filesystem::create_directories(sub);
  const std::string npz = sub + "/bad_compressed.lm.npz";
  const std::string npy = makeNpyF32({2}, {1.f, 2.f});
  // method=8 (deflate) fails inside the entry loop AFTER weightCacheTemporary() and fopen(tmp+"/000").
  writeCustomNpz(npz, "w_deflate", npy, 8, "", false);

  // Verify .part.* is already deleted BEFORE LF_WEIGHTCACHE_EXIT runs (production lfExit calls _exit,
  // which bypasses C++ stack unwinding and ~TempDirGuard()).
  bool sawPartBeforeExit = false;
  gBeforeExitHook = [&]() {
    for (const auto& e : std::filesystem::directory_iterator(sub)) {
      if (e.path().filename().string().find(".part.") != std::string::npos) sawPartBeforeExit = true;
    }
  };
  checkExits([&] { (void)npzShards(npz); }, "npzShards rejects compressed member");
  gBeforeExitHook = {};
  check(!sawPartBeforeExit, "npzShards cleans up .part.* temp dir BEFORE LF_WEIGHTCACHE_EXIT (_exit safety)");

  // Also verify weightCacheComplete failure (empty 0-entry ZIP -> 0-byte shard) removes .part.* BEFORE exit.
  {
    const std::string emptyNpz = sub + "/empty.lm.npz";
    std::string eocdOnly;
    eocdOnly.append("PK\x05\x06", 4);
    eocdOnly.append(18, '\0');
    writeFile(emptyNpz, eocdOnly);
    bool sawEmptyPartBeforeExit = false;
    gBeforeExitHook = [&]() {
      for (const auto& e : std::filesystem::directory_iterator(sub)) {
        if (e.path().filename().string().find(".part.") != std::string::npos) sawEmptyPartBeforeExit = true;
      }
    };
    checkExits([&] { (void)npzShards(emptyNpz); }, "npzShards rejects empty ZIP in weightCacheComplete");
    gBeforeExitHook = {};
    check(!sawEmptyPartBeforeExit, "weightCacheComplete cleans up .part.* temp dir BEFORE LF_WEIGHTCACHE_EXIT");
  }

  // Verify no stale .part.* directory remains on disk.
  bool foundPart = false;
  for (const auto& e : std::filesystem::directory_iterator(sub)) {
    const std::string n = e.path().filename().string();
    if (n.find(".part.") != std::string::npos) foundPart = true;
  }
  check(!foundPart, "npzShards cleans up .part.* temp dir on extraction failure");

  // Verify no open FILE* handle blocks directory removal.
  std::error_code ec;
  std::filesystem::remove_all(sub, ec);
  check(!ec, "npzShards closes output FILE* on error so temp subtree is immediately removable");

  // If libzstd is present on this host, also verify blobShards cleans up .part.* on truncated zstd stream.
  void* lib = dlopen("libzstd.so.1", RTLD_NOW);
  if (!lib) lib = dlopen("libzstd.so", RTLD_NOW);
  if (lib) {
    dlclose(lib);
    const std::string bsub = root + "/blob_err_cleanup";
    std::filesystem::create_directories(bsub);
    const std::string blob = bsub + "/trunc.bin.zst";
    // Valid zstd magic bytes, truncated immediately.
    writeFile(blob, std::string("\x28\xb5\x2f\xfd", 4));
    checkExits([&] { (void)blobShards(blob); }, "blobShards rejects truncated zstd stream");
    bool foundBlobPart = false;
    for (const auto& e : std::filesystem::directory_iterator(bsub)) {
      if (e.path().filename().string().find(".part.") != std::string::npos) foundBlobPart = true;
    }
    check(!foundBlobPart, "blobShards cleans up .part.* temp dir on zstd failure");
  }
}

void testWeightCacheTemporaryTrailingSlash(const std::string& root) {
  const std::string sub = root + "/trailing_slash";
  std::filesystem::create_directories(sub + "/cache.raw");
  std::filesystem::create_directories(sub + "/cache.raw.part.stale");
  writeFile(sub + "/.part.unrelated", "keep");

  try {
    const std::string tmp = weightCacheTemporary(sub + "/cache.raw/");
    check(std::filesystem::exists(tmp), "weightCacheTemporary creates temp dir for trailing-slash input");
    check(std::filesystem::exists(sub + "/.part.unrelated"),
          "weightCacheTemporary does not delete unrelated .part.* entry");
    check(!std::filesystem::exists(sub + "/cache.raw.part.stale"),
          "weightCacheTemporary still cleans matching stem.part.* entry");
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
  } catch (const TestExitError&) {
    check(false, "weightCacheTemporary handles trailing slash without failing");
  }
}

}  // namespace

int main() {
  TempDir tmp;
  testFindBlobSourceTrimming(tmp.path);
  testFindNpzMultiDisambiguation(tmp.path);
  testManifestConsistency(tmp.path);
  testNpzZipCommentAndZip64Locator(tmp.path);
  testErrorPathCleanupNoPartLeaks(tmp.path);
  testWeightCacheTemporaryTrailingSlash(tmp.path);
  if (gFailures != 0) {
    std::fprintf(stderr, "weightcache_safety_test: %d FAILED\n", gFailures);
    return 1;
  }
  std::printf("weightcache_safety_test: ok\n");
  return 0;
}
