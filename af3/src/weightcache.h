// Pure-C++ weight cache validation and single-walk metadata retention for af3-any-model blobs and companion .lm.npz.
// Included by af3/src/common.cuh and directly testable on CPU without CUDA headers.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef LF_WEIGHTCACHE_EXIT
#define LF_WEIGHTCACHE_EXIT(code) lfExit(code)
#endif

#ifndef LF_BREC_DEFINED
#define LF_BREC_DEFINED 1
struct BRec {
  int file;
  size_t byteOffset, scaleOffset, elements, dst, first = 0;
  int kind, block;
  size_t rows = 0;
  int rowBlocks = 0;
};
#endif

// ---------------------------------------------------------------- af3-any-model's published blobs
// sokrypton/af3-any-model on Hugging Face publishes each model as ONE zstd-compressed stream of haiku records
// (alphafold3/model/params.py encode_record: <5i> scope, name, dtype, shape lengths and the payload's bytes,
// then the strings, the shape and the C-order payload). Its tensor names are the ones LocalFold's bundles were
// exported under, so a port's .map reads a blob as it reads a bundle. Decompressed ONCE, to `<blob>.raw` beside
// it, through the system's libzstd (dlopen: no headers, no build dependency), and read as a one-shard bundle.
struct ZstdIn { const void* src; size_t size, pos; };
struct ZstdOut { void* dst; size_t size, pos; };
// decompressed into `<blob>.raw/NNN` shards of at most BLOB_SHARD bytes, split at record boundaries, so the upload
// reads it as it reads a bundle's shards: two pinned buffers of one shard each, not two of a 2.8 GB stream
inline constexpr size_t BLOB_SHARD = 256ull << 20;

// Parsed record metadata captured during weightCacheShards()'s validating walk so Model::loadBundle()
// can build its BRec table without reopening and re-scanning every shard a second time.
struct WeightCacheRecord {
  std::string scope, name, dtype;
  std::vector<int32_t> shape;
  size_t offset = 0, bytes = 0;
  int file = 0;
  int32_t convention = 0;
  bool hasConvention = false;
};

// Separate processes (or --multi workers) may initialize the same language
// tower concurrently. Publish one complete extraction, then reuse it.
struct WeightCacheLock {
  int fd = -1;
  explicit WeightCacheLock(const std::string& path) {
    fd = open(path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd < 0) {
      fprintf(stderr, "cannot lock weight cache %s: %s\n", path.c_str(), strerror(errno));
      LF_WEIGHTCACHE_EXIT(1);
    }
    while (flock(fd, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      close(fd);
      fd = -1;
      fprintf(stderr, "cannot lock weight cache %s: %s\n", path.c_str(), strerror(err));
      LF_WEIGHTCACHE_EXIT(1);
    }
  }
  ~WeightCacheLock() { if (fd >= 0) { flock(fd, LOCK_UN); close(fd); } }
  WeightCacheLock(const WeightCacheLock&) = delete;
  WeightCacheLock& operator=(const WeightCacheLock&) = delete;
};

namespace weightcache_detail {

// Only the first four lengths are signed. The payload can use all 32 bits of the fifth word.
inline bool recordHeaderValid(const int32_t* h) {
  return h[0] >= 0 && h[1] >= 0 && h[2] >= 0 && h[3] >= 0 &&
         h[0] <= 65536 && h[1] <= 65536 && h[2] <= 256 && h[3] <= 128;
}

inline bool elementCount(const std::vector<int32_t>& shape, size_t& n) {
  n = std::find(shape.begin(), shape.end(), 0) == shape.end() ? 1 : 0;     // a scalar has one element
  for (int32_t d : shape) {
    if (d < 0 || (d > 0 && n > SIZE_MAX / (size_t)d)) return false;
    n *= (size_t)d;
  }
  return true;
}

#ifdef O_BINARY
inline constexpr int kOpenReadOnly = O_RDONLY | O_BINARY;
#else
inline constexpr int kOpenReadOnly = O_RDONLY;
#endif

struct FdGuard {
  int fd = -1;
  explicit FdGuard(int f) noexcept : fd(f) {}
  ~FdGuard() noexcept { if (fd >= 0) close(fd); }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
};

struct FileGuard {
  FILE* fp = nullptr;
  FileGuard() noexcept = default;
  explicit FileGuard(FILE* f) noexcept : fp(f) {}
  int close() noexcept {
    if (!fp) return 0;
    FILE* f = fp;
    fp = nullptr;
    return fclose(f);
  }
  ~FileGuard() noexcept { if (fp) fclose(fp); }
  FileGuard(const FileGuard&) = delete;
  FileGuard& operator=(const FileGuard&) = delete;
};

struct DlGuard {
  void* lib = nullptr;
  explicit DlGuard(void* h) noexcept : lib(h) {}
  ~DlGuard() noexcept { if (lib) dlclose(lib); }
  DlGuard(const DlGuard&) = delete;
  DlGuard& operator=(const DlGuard&) = delete;
};

struct ZstdStreamGuard {
  void* ds = nullptr;
  size_t (*release)(void*) = nullptr;
  ZstdStreamGuard(void* s, size_t (*fn)(void*)) noexcept : ds(s), release(fn) {}
  void reset() noexcept {
    if (ds && release) release(ds);
    ds = nullptr;
  }
  ~ZstdStreamGuard() noexcept { reset(); }
  ZstdStreamGuard(const ZstdStreamGuard&) = delete;
  ZstdStreamGuard& operator=(const ZstdStreamGuard&) = delete;
};

struct TempDirGuard {
  std::string path;
  explicit TempDirGuard(std::string p) : path(std::move(p)) {}
  void disarm() noexcept { path.clear(); }
  void cleanup() noexcept {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
      path.clear();
    }
  }
  ~TempDirGuard() noexcept { cleanup(); }
  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;
};

inline bool parseUint64Exact(const std::string& s, uint64_t& out) noexcept {
  if (s.empty()) return false;
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    const uint64_t d = (uint64_t)(c - '0');
    if (v > (UINT64_MAX - d) / 10u) return false;
    v = v * 10u + d;
  }
  out = v;
  return true;
}

inline std::string stripTrailingSlashes(std::string s) {
  while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) s.pop_back();
  return s;
}

inline std::string readSourceBasename(const std::string& dir) {
  std::ifstream src(dir + "/.source");
  if (!src) return {};
  std::string url((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
  auto isSpace = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (!url.empty() && isSpace(url.back())) url.pop_back();
  size_t first = 0;
  while (first < url.size() && isSpace(url[first])) ++first;
  if (first > 0) url.erase(0, first);
  const size_t slash = url.find_last_of("/\\");
  return slash == std::string::npos ? url : url.substr(slash + 1);
}

inline bool preadAll(int fd, void* dst, size_t n, uint64_t off) noexcept {
  auto* p = static_cast<unsigned char*>(dst);
  size_t got = 0;
  while (got < n) {
    ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    got += (size_t)r;
  }
  return true;
}

// 4 KiB sliding window over a shard fd: reads 1 filesystem page per large tensor and coalesces
// clusters of adjacent small headers (biases, norms, __q_scale) into a single pread() syscall.
struct SlidingReader {
  int fd;
  uint64_t fileBytes;
  uint64_t bufOff = 0;
  size_t bufLen = 0;
  unsigned char buf[4096];

  SlidingReader(int f, uint64_t sz) noexcept : fd(f), fileBytes(sz) {}

  bool ensure(uint64_t at, size_t need) noexcept {
    if (need > sizeof(buf) || at > fileBytes || need > fileBytes - at) return false;
    if (bufLen > 0 && at >= bufOff && at - bufOff <= bufLen && need <= bufLen - (at - bufOff)) return true;
    const size_t want = (size_t)std::min<uint64_t>(fileBytes - at, sizeof(buf));
    if (want < need) return false;
    if (!preadAll(fd, buf, want, at)) {
      bufLen = 0;
      return false;
    }
    bufOff = at;
    bufLen = want;
    return true;
  }

  const unsigned char* ptr(uint64_t at) const noexcept { return buf + (size_t)(at - bufOff); }

  bool readHeaderBytes(uint64_t at, size_t hdrLen, std::vector<unsigned char>& bigHdr,
                       const unsigned char*& outPtr) {
    if (hdrLen <= sizeof(buf)) {
      if (!ensure(at, hdrLen)) return false;
      outPtr = ptr(at);
      return true;
    }
    if (at > fileBytes || hdrLen > fileBytes - at) return false;
    bigHdr.resize(hdrLen);
    size_t copied = 0;
    if (bufLen > 0 && at >= bufOff && at < bufOff + bufLen) {
      copied = std::min(hdrLen, bufLen - (size_t)(at - bufOff));
      std::memcpy(bigHdr.data(), ptr(at), copied);
    }
    if (copied < hdrLen && !preadAll(fd, bigHdr.data() + copied, hdrLen - copied, at + copied)) return false;
    outPtr = bigHdr.data();
    return true;
  }
};

}  // namespace weightcache_detail

// Keep the filename-only done marker compatible with existing native binaries.
// New caches record byte sizes in a separate manifest.
// Check every record boundary in either format before trusting a published cache.
// When outRecs != nullptr, retains parsed header metadata from the same validating walk
// (committed only after every shard in `done` passes validation).
inline std::vector<std::string> weightCacheShards(const std::string& dir,
                                                  std::vector<WeightCacheRecord>* outRecs = nullptr,
                                                  int fileOffset = 0) {
  std::vector<std::string> files;
  std::vector<WeightCacheRecord> localRecs;
  std::ifstream done(dir + "/done");
  std::string line;
  const std::string sizesPath = dir + "/sizes";
  struct stat sst;
  const bool sizesPresent = (lstat(sizesPath.c_str(), &sst) == 0);
  if (!sizesPresent && errno != ENOENT) return {};
  std::ifstream sizes;
  const bool hasSizes = sizesPresent;
  std::map<std::string, uint64_t> sizeOf;
  if (hasSizes) {
    if (!S_ISREG(sst.st_mode)) {
      if (stat(sizesPath.c_str(), &sst) != 0 || !S_ISREG(sst.st_mode)) return {};
    }
    sizes.open(sizesPath);
    if (!sizes) return {};
    std::string sline;
    while (std::getline(sizes, sline)) {
      std::istringstream row(sline);
      std::string file, sizeStr, extra;
      uint64_t size = 0;
      if (!(row >> file >> sizeStr) || (row >> extra)) return {};
      if (file.find_first_not_of("0123456789") != std::string::npos) return {};
      if (!weightcache_detail::parseUint64Exact(sizeStr, size) || size == 0) return {};
      if (!sizeOf.emplace(file, size).second) return {};
    }
    if (sizes.bad()) return {};
  }
  std::set<std::string> seen;
  std::vector<unsigned char> bigHdr;
  while (std::getline(done, line)) {
    std::istringstream row(line);
    std::string name, extra;
    if (!(row >> name) || (row >> extra)) return {};
    if (name.find_first_not_of("0123456789") != std::string::npos) return {};
    if (!seen.insert(name).second) return {};
    if (hasSizes && !sizeOf.count(name)) return {};
    uint64_t expected = hasSizes ? sizeOf[name] : 0;
    const std::string path = dir + "/" + name;
    int fd = open(path.c_str(), weightcache_detail::kOpenReadOnly);
    struct stat st;
    if (fd < 0) return {};
    weightcache_detail::FdGuard fdGuard(fd);
    bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
                 (!expected || (uint64_t)st.st_size == expected);
    uint64_t at = 0, bytes = valid ? (uint64_t)st.st_size : 0;
    weightcache_detail::SlidingReader reader(fd, bytes);
    const int shardIdx = fileOffset + (int)files.size();
    while (valid && at < bytes) {
      const uint64_t rem = bytes - at;
      int32_t h[5];
      if (rem < sizeof h || !reader.ensure(at, sizeof h)) { valid = false; break; }
      std::memcpy(h, reader.ptr(at), sizeof h);
      valid = weightcache_detail::recordHeaderValid(h);
      if (!valid) break;
      const uint64_t hdrLen = 20ull + (uint64_t)h[0] + (uint64_t)h[1] + (uint64_t)h[2] + 4ull * (uint64_t)h[3];
      const uint64_t payloadBytes = (uint64_t)(uint32_t)h[4];
      const uint64_t length = hdrLen + payloadBytes;
      valid = length <= rem;
      if (!valid) break;
      if (outRecs) {
        const unsigned char* hp = nullptr;
        if (!reader.readHeaderBytes(at, (size_t)hdrLen, bigHdr, hp)) { valid = false; break; }
        WeightCacheRecord rec;
        const size_t s0 = (size_t)h[0], s1 = (size_t)h[1], s2 = (size_t)h[2], nd = (size_t)h[3];
        rec.scope.assign(reinterpret_cast<const char*>(hp + 20), s0);
        rec.name.assign(reinterpret_cast<const char*>(hp + 20 + s0), s1);
        rec.dtype.assign(reinterpret_cast<const char*>(hp + 20 + s0 + s1), s2);
        rec.shape.resize(nd);
        if (nd > 0) std::memcpy(rec.shape.data(), hp + 20 + s0 + s1 + s2, nd * 4);
        rec.offset = (size_t)(at + hdrLen);
        rec.bytes = (size_t)payloadBytes;
        rec.file = shardIdx;
        if (rec.scope == "__meta__" && rec.name == "__convention__" && rec.dtype == "int32" && payloadBytes == 4) {
          if (std::all_of(rec.shape.begin(), rec.shape.end(), [](int32_t d) { return d == 1; })) {
            if (!reader.ensure(at + hdrLen, 4)) { valid = false; break; }
            std::memcpy(&rec.convention, reader.ptr(at + hdrLen), 4);
            rec.hasConvention = true;
          }
        }
        localRecs.push_back(std::move(rec));
      }
      at += length;
    }
    if (!valid || at != bytes) return {};
    files.push_back(path);
  }
  if (done.bad()) return {};
  if (hasSizes && sizeOf.size() != files.size()) return {};
  if (outRecs && !files.empty()) {
    if (outRecs->empty()) outRecs->swap(localRecs);
    else {
      outRecs->reserve(outRecs->size() + localRecs.size());
      for (auto& r : localRecs) outRecs->push_back(std::move(r));
    }
  }
  return files;
}

inline std::string weightCacheTemporary(const std::string& rawDir) {
  const std::string dir = weightcache_detail::stripTrailingSlashes(rawDir);
  // (called with the cache's lock held, so nothing else is writing beside it: a damaged published cache and any
  // <dir>.part.* left by a process that died mid-write are deleted, not kept - each can be several GB)
  auto removeTree = [](const std::string& path) {
    std::error_code ec; std::filesystem::remove_all(path, ec);
    if (ec) { fprintf(stderr, "cannot remove %s: %s\n", path.c_str(), ec.message().c_str()); LF_WEIGHTCACHE_EXIT(1); }
  };
  struct stat st;
  if (lstat(dir.c_str(), &st) == 0) {
    fprintf(stderr, "replacing an incomplete or damaged weight cache at %s\n", dir.c_str());
    removeTree(dir);
  }
  {
    std::filesystem::path base(dir);
    std::error_code ec;
    const std::string stem = base.filename().string();
    if (!stem.empty()) {
      std::vector<std::string> stale;
      for (auto& e : std::filesystem::directory_iterator(base.parent_path().empty() ? "." : base.parent_path(), ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind(stem + ".part.", 0) == 0 || n.rfind(stem + ".invalid.", 0) == 0) stale.push_back(e.path().string());
      }
      for (const auto& s : stale) removeTree(s);
    }
  }
  std::string tmp = dir + ".part.XXXXXX";
  if (!mkdtemp(tmp.data())) { fprintf(stderr, "cannot create cache beside %s\n", dir.c_str()); LF_WEIGHTCACHE_EXIT(1); }
  chmod(tmp.c_str(), 0755);       // (mkdtemp makes it 0700: the published cache is shared, like the weights it holds)
  return tmp;
}

inline void weightCacheComplete(const std::string& tmp, const std::vector<std::string>& names,
                                weightcache_detail::TempDirGuard* guard = nullptr) {
  std::ofstream done(tmp + "/done"), sizes(tmp + "/sizes");
  auto failComplete = [&]() {
    done.close();
    sizes.close();
    if (guard) guard->cleanup();
    LF_WEIGHTCACHE_EXIT(1);
  };
  for (auto& name : names) {
    struct stat st;
    if (stat((tmp + "/" + name).c_str(), &st)) {
      fprintf(stderr, "cannot stat cache %s\n", tmp.c_str());
      failComplete();
    }
    done << name << "\n";
    sizes << name << " " << st.st_size << "\n";
  }
  done.close(); sizes.close();
  if (!done || !sizes || weightCacheShards(tmp).size() != names.size() || names.empty()) {
    fprintf(stderr, "incomplete weight cache %s\n", tmp.c_str());
    failComplete();
  }
}

inline std::vector<std::string> blobShards(const std::string& blob,
                                           std::vector<WeightCacheRecord>* outRecs = nullptr,
                                           int fileOffset = 0) {
  std::string dir = blob + ".raw";
  auto listed = [&]() { return weightCacheShards(dir, outRecs, fileOffset); };
  if (auto have = listed(); !have.empty()) return have;
  WeightCacheLock cacheLock(dir + ".lock");
  if (auto have = listed(); !have.empty()) return have;
  void* lib = dlopen("libzstd.so.1", RTLD_NOW);
  if (!lib) lib = dlopen("libzstd.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "reading %s needs libzstd (libzstd.so.1): %s\n", blob.c_str(), dlerror()); LF_WEIGHTCACHE_EXIT(1); }
  weightcache_detail::DlGuard libGuard(lib);
  auto sym = [&](const char* n) { void* f = dlsym(lib, n); if (!f) { fprintf(stderr, "libzstd has no %s\n", n); LF_WEIGHTCACHE_EXIT(1); } return f; };
  auto create = (void* (*)())sym("ZSTD_createDStream");
  auto init = (size_t (*)(void*))sym("ZSTD_initDStream");
  auto step = (size_t (*)(void*, ZstdOut*, ZstdIn*))sym("ZSTD_decompressStream");
  auto isError = (unsigned (*)(size_t))sym("ZSTD_isError");
  auto errName = (const char* (*)(size_t))sym("ZSTD_getErrorName");
  auto release = (size_t (*)(void*))sym("ZSTD_freeDStream");
  weightcache_detail::FileGuard inGuard(fopen(blob.c_str(), "rb"));
  if (!inGuard.fp) { fprintf(stderr, "cannot read %s\n", blob.c_str()); LF_WEIGHTCACHE_EXIT(1); }
  std::string tmp = weightCacheTemporary(dir);
  weightcache_detail::TempDirGuard tmpGuard(tmp);
  // the decompressed stream in order; whole records cut into shards as they complete
  std::vector<char> pending; std::vector<std::string> names; weightcache_detail::FileGuard outGuard; size_t inShard = 0;
  auto failBlob = [&]() {
    outGuard.close();
    tmpGuard.cleanup();
    LF_WEIGHTCACHE_EXIT(1);
  };
  auto emit = [&](bool flushAll) {
    size_t at = 0;
    for (;;) {
      if (pending.size() - at < 20) break;
      int32_t h[5]; memcpy(h, pending.data() + at, 20);
      if (!weightcache_detail::recordHeaderValid(h)) {
        fprintf(stderr, "%s: malformed record header\n", blob.c_str()); failBlob();
      }
      const uint64_t length = 20ull + h[0] + h[1] + h[2] + 4ull * h[3] + (uint32_t)h[4];
      if (length > SIZE_MAX) { fprintf(stderr, "%s: record too large\n", blob.c_str()); failBlob(); }
      const size_t len = (size_t)length;
      if (pending.size() - at < len) break;
      // (never before a `__q_scale`: an int8 tensor's scales share its shard)
      std::string nm(pending.data() + at + 20 + h[0], (size_t)h[1]);
      bool scale = nm.size() > 9 && !nm.compare(nm.size() - 9, 9, "__q_scale");
      if (!outGuard.fp || (inShard > 0 && inShard + len > BLOB_SHARD && !scale)) {
        if (outGuard.fp && outGuard.close()) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); failBlob(); }
        char file[16]; snprintf(file, sizeof file, "%03zu", names.size()); names.push_back(file);
        outGuard.fp = fopen((tmp + "/" + file).c_str(), "wb"); inShard = 0;
        if (!outGuard.fp) { fprintf(stderr, "cannot write %s/%s\n", tmp.c_str(), file); failBlob(); }
      }
      if (fwrite(pending.data() + at, 1, len, outGuard.fp) != len) {
        fprintf(stderr, "cannot write %s\n", tmp.c_str()); failBlob();
      }
      inShard += len; at += len;
    }
    pending.erase(pending.begin(), pending.begin() + at);
    if (flushAll && !pending.empty()) { fprintf(stderr, "%s: a truncated record\n", blob.c_str()); failBlob(); }
  };
  void* ds = create();
  if (!ds) { fprintf(stderr, "%s: ZSTD_createDStream failed\n", blob.c_str()); failBlob(); }
  weightcache_detail::ZstdStreamGuard dsGuard(ds, release);
  if (const size_t initRes = init(ds); isError(initRes)) {
    fprintf(stderr, "%s: %s\n", blob.c_str(), errName(initRes)); failBlob();
  }
  std::vector<char> ib(1 << 20), ob(1 << 22);
  size_t got, last = 0;
  auto take = [&](ZstdIn& zi) {
    ZstdOut zo{ ob.data(), ob.size(), 0 };
    last = step(ds, &zo, &zi);
    if (isError(last)) { fprintf(stderr, "%s: %s\n", blob.c_str(), errName(last)); failBlob(); }
    pending.insert(pending.end(), ob.data(), ob.data() + zo.pos);
    if (pending.size() > (64u << 20)) emit(false);
    return zo.pos;
  };
  while ((got = fread(ib.data(), 1, ib.size(), inGuard.fp)) > 0) {
    ZstdIn zi{ ib.data(), got, 0 };
    while (zi.pos < zi.size) {
      const size_t before = zi.pos;
      if (take(zi) == 0 && zi.pos == before) {
        fprintf(stderr, "%s: zstd decompression made no progress\n", blob.c_str()); failBlob();
      }
    }
  }
  while (last != 0) { ZstdIn zi{ nullptr, 0, 0 }; if (take(zi) == 0) break; }   // (0: the frame is done)
  bool readBad = ferror(inGuard.fp) != 0;
  dsGuard.reset();
  if (inGuard.close() || readBad) { fprintf(stderr, "cannot read %s\n", blob.c_str()); failBlob(); }
  if (last != 0) { fprintf(stderr, "%s: a truncated stream\n", blob.c_str()); failBlob(); }
  emit(true);
  if (outGuard.fp && outGuard.close()) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); failBlob(); }
  weightCacheComplete(tmp, names, &tmpGuard);
  if (rename(tmp.c_str(), dir.c_str())) { fprintf(stderr, "cannot write %s\n", dir.c_str()); failBlob(); }
  tmpGuard.disarm();
  auto have = listed();
  if (have.empty()) { fprintf(stderr, "incomplete weight cache %s\n", dir.c_str()); LF_WEIGHTCACHE_EXIT(1); }
  return have;
}

// A blob's companion `<model>.lm.npz` (af3-any-model's ESMFold2: its language-model shim, published beside the blob):
// numpy's zip of .npy arrays, stored uncompressed. Written ONCE as blob records - scope `lm`, the array's name - into
// `<npz>.raw/000`, so the blob's own reader takes them as one more shard. Only what numpy writes for these: stored
// members (method 0), little-endian float32, C order; anything else is refused by name.
inline std::vector<std::string> npzShards(const std::string& npz,
                                          std::vector<WeightCacheRecord>* outRecs = nullptr,
                                          int fileOffset = 0) {
  std::string dir = npz + ".raw", shard = dir + "/000";
  if (auto have = weightCacheShards(dir, outRecs, fileOffset); !have.empty()) return have;
  WeightCacheLock cacheLock(dir + ".lock");
  if (auto have = weightCacheShards(dir, outRecs, fileOffset); !have.empty()) return have;
  std::ifstream in(npz, std::ios::binary);
  weightcache_detail::TempDirGuard tmpGuard("");
  weightcache_detail::FileGuard outGuard;
  auto fail = [&](const std::string& why) {
    fprintf(stderr, "%s: %s\n", npz.c_str(), why.c_str());
    outGuard.close();
    tmpGuard.cleanup();
    LF_WEIGHTCACHE_EXIT(1);
  };
  if (!in) fail("cannot read");
  std::string z((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (in.bad()) fail("cannot read");
  auto rawU16 = [&](size_t at) noexcept -> uint32_t {
    return (uint32_t)(uint8_t)z[at] | ((uint32_t)(uint8_t)z[at + 1] << 8);
  };
  auto rawU32 = [&](size_t at) noexcept -> uint32_t { return rawU16(at) | (rawU16(at + 2) << 16); };
  auto rawU64 = [&](size_t at) noexcept -> uint64_t {
    return (uint64_t)rawU32(at) | ((uint64_t)rawU32(at + 4) << 32);
  };
  auto need = [&](size_t at, size_t n) {
    if (at > z.size() || n > z.size() - at) fail("truncated or malformed zip");
  };
  auto u16 = [&](size_t at) { need(at, 2); return rawU16(at); };
  auto u32 = [&](size_t at) { need(at, 4); return rawU32(at); };
  auto u64 = [&](size_t at) { need(at, 8); return rawU64(at); };
  if (z.size() < 22) fail("not a zip");
  auto tryParseEocd = [&](size_t pos, uint64_t& entriesOut, uint64_t& cdOut) noexcept -> bool {
    if (z.compare(pos, 4, "PK\x05\x06", 4) != 0) return false;
    if (pos + 22 + (size_t)rawU16(pos + 20) != z.size()) return false;
    uint64_t ent = rawU16(pos + 10);
    uint64_t cdSz = rawU32(pos + 12);
    uint64_t cdOff = rawU32(pos + 16);
    size_t cdLimit = pos;
    if (cdOff == 0xffffffffu || cdSz == 0xffffffffu || ent == 0xffffu) {
      if (pos < 20 || rawU32(pos - 20) != 0x07064b50u) return false;
      const uint64_t e64 = rawU64(pos - 20 + 8);
      if (e64 > pos - 20 || (pos - 20) - e64 < 56 || rawU32((size_t)e64) != 0x06064b50u) return false;
      ent = rawU64((size_t)e64 + 32);
      cdSz = rawU64((size_t)e64 + 40);
      cdOff = rawU64((size_t)e64 + 48);
      cdLimit = (size_t)e64;
    }
    if (cdOff > cdLimit || cdSz > cdLimit - cdOff || cdOff + cdSz != cdLimit) return false;
    size_t cur = (size_t)cdOff;
    for (uint64_t k = 0; k < ent; ++k) {
      if (cdLimit - cur < 46 || rawU32(cur) != 0x02014b50u) return false;
      const size_t tail = (size_t)rawU16(cur + 28) + (size_t)rawU16(cur + 30) + (size_t)rawU16(cur + 32);
      if (cdLimit - cur - 46 < tail) return false;
      cur += 46 + tail;
    }
    if (cur != cdLimit) return false;
    entriesOut = ent;
    cdOut = cdOff;
    return true;
  };
  size_t eocd = std::string::npos;
  uint64_t entries = 0, cd = 0;
  const size_t minEocd = z.size() > 65557 ? z.size() - 65557 : 0;
  for (size_t pos = z.size() - 22; ; --pos) {
    if (tryParseEocd(pos, entries, cd)) {
      eocd = pos;
      break;
    }
    if (pos == minEocd) break;
  }
  if (eocd == std::string::npos) fail("not a zip");
  std::string tmp = weightCacheTemporary(dir);
  tmpGuard.path = tmp;
  outGuard.fp = fopen((tmp + "/000").c_str(), "wb");
  FILE* out = outGuard.fp;
  if (!out) fail("cannot write " + tmp);
  size_t at = (size_t)cd;
  for (uint64_t k = 0; k < entries; ++k) {
    need(at, 46);
    if (u32(at) != 0x02014b50u) fail("a malformed central directory");
    uint32_t method = u16(at + 10), nameLen = u16(at + 28), extraLen = u16(at + 30), commentLen = u16(at + 32);
    uint64_t csize = u32(at + 20), local = u32(at + 42);
    const bool needCsize64 = (csize == 0xffffffffu), needLocal64 = (local == 0xffffffffu);
    bool gotCsize64 = false, gotLocal64 = false;
    size_t tail = (size_t)nameLen + (size_t)extraLen + (size_t)commentLen;
    need(at + 46, tail);
    std::string name = z.substr(at + 46, nameLen);
    size_t extraEnd = at + 46 + nameLen + extraLen;
    for (size_t e = at + 46 + nameLen; e + 4 <= extraEnd;) {     // (zip64 sizes and offset)
      uint32_t id = u16(e), len = u16(e + 2); size_t f = e + 4;
      if (len > extraEnd - f) fail(name + ": malformed zip extra field");
      if (id == 1) {
        size_t fieldEnd = f + len;
        if (u32(at + 24) == 0xffffffffu) { if (fieldEnd - f < 8) fail(name + ": malformed zip64 extra"); f += 8; }
        if (needCsize64 && !gotCsize64) { if (fieldEnd - f < 8) fail(name + ": malformed zip64 extra"); csize = u64(f); f += 8; gotCsize64 = true; }
        if (needLocal64 && !gotLocal64) { if (fieldEnd - f < 8) fail(name + ": malformed zip64 extra"); local = u64(f); gotLocal64 = true; }
      }
      e += 4 + len;
    }
    if ((needCsize64 && !gotCsize64) || (needLocal64 && !gotLocal64)) fail(name + ": missing zip64 extra");
    at += 46 + tail;
    if (method != 0) fail(name + " is compressed");
    if (local > z.size() || z.size() - (size_t)local < 30 || u32((size_t)local) != 0x04034b50u)
      fail(name + ": malformed local header");
    size_t localTail = (size_t)u16((size_t)local + 26) + (size_t)u16((size_t)local + 28);
    need((size_t)local + 30, localTail);
    size_t data = (size_t)local + 30 + localTail;
    need(data, 10);
    if (z.compare(data, 6, "\x93NUMPY") != 0) fail(name + " is not a .npy");
    uint8_t ver = (uint8_t)z[data + 6];
    size_t hlen = 0, hstart = 0;
    if (ver == 1) { hlen = u16(data + 8); hstart = data + 10; }
    else if (ver == 2 || ver == 3) { need(data, 12); hlen = u32(data + 8); hstart = data + 12; }
    else fail(name + ": unsupported .npy version");
    need(hstart, hlen);
    std::string h = z.substr(hstart, hlen);
    const bool fortran = h.find("'fortran_order': True") != std::string::npos;
    if (h.find("'descr': '<f4'") == std::string::npos || (!fortran && h.find("'fortran_order': False") == std::string::npos))
      fail(name + " is not little-endian float32: " + h);
    std::vector<int32_t> shape;
    { size_t a0 = h.find("'shape': ("), a1 = a0 == std::string::npos ? std::string::npos : h.find(')', a0 + 10);
      if (a0 == std::string::npos || a1 == std::string::npos) fail(name + ": malformed .npy shape");
      const std::string shapeStr = h.substr(a0 + 10, a1 - (a0 + 10));
      std::vector<std::string> toks;
      size_t start = 0;
      for (;;) {
        const size_t comma = shapeStr.find(',', start);
        if (comma == std::string::npos) {
          toks.push_back(shapeStr.substr(start));
          break;
        }
        toks.push_back(shapeStr.substr(start, comma - start));
        start = comma + 1;
      }
      auto trimSpaces = [](const std::string& s) -> std::string {
        size_t lo = 0, hi = s.size();
        while (lo < hi && (s[lo] == ' ' || s[lo] == '\t')) ++lo;
        while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t')) --hi;
        return s.substr(lo, hi - lo);
      };
      if (toks.size() == 1 && trimSpaces(toks[0]).empty()) {
        // 0-D scalar shape "()"
      } else {
        for (size_t ti = 0; ti < toks.size(); ++ti) {
          const std::string tok = trimSpaces(toks[ti]);
          if (tok.empty()) {
            if (ti + 1 == toks.size() && ti > 0) break;
            fail(name + ": malformed .npy shape");
          }
          uint64_t dv = 0;
          if (!weightcache_detail::parseUint64Exact(tok, dv) || dv > (uint64_t)INT32_MAX)
            fail(name + ": malformed .npy shape");
          shape.push_back((int32_t)dv);
        }
      } }
    size_t n;
    if (!weightcache_detail::elementCount(shape, n) || n > UINT32_MAX / 4u)
      fail(name + ": payload exceeds a 32-bit blob record");
    const size_t headerBytes = (hstart + hlen) - data;
    if (csize > z.size() - data || csize < headerBytes || csize - headerBytes != 4 * n)
      fail(name + ": its size disagrees with its header");
    std::string key = name.size() > 4 && !name.compare(name.size() - 4, 4, ".npy") ? name.substr(0, name.size() - 4) : name;
    const std::string scope = "lm", dtype = "float32";
    if (key.size() > 65536 || shape.size() > 128) fail(name + ": record exceeds the cache header limits");
    const uint32_t rh[5] = {(uint32_t)scope.size(), (uint32_t)key.size(), (uint32_t)dtype.size(), (uint32_t)shape.size(), (uint32_t)(4 * n)};
    fwrite(rh, 4, 5, out); fwrite(scope.data(), 1, scope.size(), out); fwrite(key.data(), 1, key.size(), out);
    fwrite(dtype.data(), 1, dtype.size(), out);
    if (!shape.empty()) fwrite(shape.data(), 4, shape.size(), out);
    if (n == 0) continue;
    if (!fortran) { fwrite(z.data() + hstart + hlen, 1, 4 * n, out); continue; }
    // (a Fortran-order array - numpy writes a transposed view so - written in C order, as a blob's record is)
    std::vector<float> f(n), c(n);
    memcpy(f.data(), z.data() + hstart + hlen, 4 * n);
    std::vector<size_t> idx(shape.size(), 0);
    for (size_t e = 0; e < n; ++e) {
      size_t src = 0, stride = 1;
      for (size_t d = 0; d < shape.size(); ++d) { src += idx[d] * stride; stride *= (size_t)shape[d]; }
      c[e] = f[src];
      for (size_t d = shape.size(); d-- > 0;) { if (++idx[d] < (size_t)shape[d]) break; idx[d] = 0; }
    }
    fwrite(c.data(), 4, n, out);
  }
  const bool writeBad = ferror(outGuard.fp) != 0;
  if (outGuard.close() || writeBad) fail("cannot write " + tmp);
  weightCacheComplete(tmp, {"000"}, &tmpGuard);
  if (rename(tmp.c_str(), dir.c_str())) fail("cannot write " + dir);
  tmpGuard.disarm();
  if (outRecs) {
    auto have = weightCacheShards(dir, outRecs, fileOffset);
    if (have.empty()) fail("incomplete weight cache " + dir);
    return have;
  }
  return {shard};
}

// a blob directory's companion *.lm.npz ("" for none)
inline std::string findNpz(const std::string& dir) {
  std::vector<std::string> found, blobs;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 7 && !n.compare(n.size() - 7, 7, ".lm.npz")) found.push_back(std::move(n));
      else if (n.size() > 8 && !n.compare(n.size() - 8, 8, ".bin.zst")) blobs.push_back(std::move(n));
    }
    closedir(d);
  }
  if (found.size() > 1) {
    std::string activeBlob;
    if (blobs.size() == 1) {
      activeBlob = blobs[0];
    } else {
      const std::string named = weightcache_detail::readSourceBasename(dir);
      if (blobs.empty()) {
        activeBlob = named;
      } else {
        for (const std::string& b : blobs) {
          if (b == named) { activeBlob = b; break; }
        }
      }
    }
    if (activeBlob.size() > 8 && activeBlob.compare(activeBlob.size() - 8, 8, ".bin.zst") == 0) {
      const std::string stem = activeBlob.substr(0, activeBlob.size() - 8);
      std::string stripped = stem;
      for (const char* suf : {".int8", ".fp16", ".bf16"}) {
        const size_t sl = std::strlen(suf);
        if (stripped.size() > sl && !stripped.compare(stripped.size() - sl, sl, suf)) {
          stripped.resize(stripped.size() - sl);
          break;
        }
      }
      const std::string exact = stem + ".lm.npz", base = stripped + ".lm.npz";
      for (const std::string& n : found) if (n == exact) { found = {n}; break; }
      if (found.size() > 1 && base != exact) {
        for (const std::string& n : found) if (n == base) { found = {n}; break; }
      }
    }
  }
  if (found.size() > 1) {
    fprintf(stderr, "%s holds more than one *.lm.npz\n", dir.c_str());
    LF_WEIGHTCACHE_EXIT(1);
  }
  return found.empty() ? "" : dir + "/" + found[0];
}

// the one *.bin.zst a directory holds (refused when it holds none: a LocalFold bundle - manifest.json and shards - is
// not read)
inline std::string findBlob(const std::string& dir) {
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 8 && n.compare(n.size() - 8, 8, ".bin.zst") == 0) found.push_back(n); }
    closedir(d);
  }
  // 🔴 TWO BLOBS: TAKE THE ONE THE FETCHER LAST RECORDED (<dir>/.source names it), not a refusal. Two releases sharing one
  // cache can each fetch their own form - ESMFold2.1 is <name>.int8.bin.zst from colabfold-cpp a37e069 and
  // <name>.bin.zst before it - so the directory holds both and the older fetcher does not clear the newer's file.
  if (found.size() > 1) {
    const std::string named = weightcache_detail::readSourceBasename(dir);
    for (const std::string& n : found) if (n == named) { found = {n}; break; }
  }
  if (found.size() != 1) {
    struct stat st;
    fprintf(stderr, "%s holds %s%s\n", dir.c_str(), found.empty() ? "no *.bin.zst" : "more than one *.bin.zst",
            !stat((dir + "/manifest.json").c_str(), &st) ? " (a LocalFold bundle, which is no longer read: af3-any-model's files)" : "");
    LF_WEIGHTCACHE_EXIT(1);
  }
  char* real = realpath((dir + "/" + found[0]).c_str(), nullptr);      // (absolute: its shards' paths are)
  std::string path = real ? real : dir + "/" + found[0];
  free(real);
  return path;
}

// Build BRec entries from in-memory metadata collected during weightCacheShards()'s single validating walk.
// Preserves exact insertion order (blob shards then optional NPZ shards; last same-name record wins).
inline std::vector<std::tuple<std::string, BRec, std::vector<double>>> blobRecordsFromCache(
    const std::vector<std::string>& shards, const std::vector<WeightCacheRecord>& rawRecs, bool forWalk) {
  // rawRecs owns every shape for the duration of this walk, including overwritten names.
  struct Rec { const WeightCacheRecord* raw; size_t elements; };
  std::map<std::string, Rec> recs;
  int32_t convention = 0;
  for (const auto& r : rawRecs) {
    size_t count;
    if (!weightcache_detail::elementCount(r.shape, count)) {
      fprintf(stderr, "%s/%s: malformed record shape\n", r.scope.c_str(), r.name.c_str()); LF_WEIGHTCACHE_EXIT(1);
    }
    recs[r.scope + "/" + r.name] = {&r, count};
    // (read by its dtype: af3-any-model writes one int32; anything else is refused rather than reinterpreted)
    if (r.scope == "__meta__" && r.name == "__convention__") {
      if (r.dtype != "int32" || count != 1 || r.bytes != 4 || !r.hasConvention) {
        const char* shardName = (r.file >= 0 && (size_t)r.file < shards.size()) ? shards[(size_t)r.file].c_str() : "<shard>";
        fprintf(stderr, "%s: __meta__/__convention__ is %s with %zu element(s) in %u bytes, not one int32\n",
                shardName, r.dtype.c_str(), count, (unsigned)r.bytes);
        LF_WEIGHTCACHE_EXIT(1);
      }
      convention = r.convention;
    }
  }
  std::vector<std::tuple<std::string, BRec, std::vector<double>>> out;
  // (named, with no data, for a weight walk: chai-1's reads this record's presence as convention 3 or later)
  if (forWalk && convention >= 3) out.emplace_back("__meta__/__convention__", BRec{}, std::vector<double>{1});
  for (const auto& [name, rec] : recs) {
    if (!name.compare(0, 9, "__meta__/")) continue;
    if (name.size() > 9 && !name.compare(name.size() - 9, 9, "__q_scale")) continue;
    const auto& r = *rec.raw;
    BRec b{}; b.file = r.file; b.byteOffset = r.offset;
    const size_t n = rec.elements;
    b.elements = n;
    size_t elemBytes = 0;
    if (r.dtype == "float32") { b.kind = 0; elemBytes = 4; }
    else if (r.dtype == "float16") { b.kind = 1; elemBytes = 2; }
    else if (r.dtype == "uint16" || r.dtype == "bfloat16") { b.kind = 7; elemBytes = 2; }
    else if (r.dtype == "int8") {
      elemBytes = 1;
      auto sc = recs.find(name + "__q_scale");
      if (sc == recs.end() || sc->second.raw->dtype != "float32" || r.shape.empty() || sc->second.raw->file != r.file) {
        fprintf(stderr, "%s: int8 with no float32 __q_scale\n", name.c_str()); LF_WEIGHTCACHE_EXIT(1);
      }
      const auto& scale = *sc->second.raw;
      const auto& ss = scale.shape;
      if (!n || r.shape.back() <= 0 || (ss.size() != 1 && ss.size() != 2) ||
          ss.back() != r.shape.back() || ss.front() <= 0 || sc->second.elements > scale.bytes / 4) {
        fprintf(stderr, "%s: a __q_scale of an unknown layout\n", name.c_str()); LF_WEIGHTCACHE_EXIT(1);
      }
      b.kind = 6; b.scaleOffset = scale.offset; b.block = (int)r.shape.back(); b.rows = n / b.block;
      b.rowBlocks = ss.size() == 1 ? 1 : (int)ss[0];
    } else { fprintf(stderr, "%s: unsupported blob dtype %s\n", name.c_str(), r.dtype.c_str()); LF_WEIGHTCACHE_EXIT(1); }
    if (n > r.bytes / elemBytes) {
      fprintf(stderr, "%s: %zu bytes do not cover the declared %s shape\n", name.c_str(), r.bytes, r.dtype.c_str());
      LF_WEIGHTCACHE_EXIT(1);
    }
    out.emplace_back(name, b, std::vector<double>(r.shape.begin(), r.shape.end()));
  }
  return out;
}
