// One Biohub ESM-C SAE per cf-plm invocation. Only residue rows reach the encoder.
#pragma once
#include "../af3/src/kshard.h"
#include "esmc.cuh"
#include "safetensors.cuh"
#if !defined(LF_PLM_MAIN_TU)
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#endif
#include <atomic>
#include <future>

namespace sae {

struct Snapshot : plm::SafeTensors {
  int width, features, k, layer;
  bool difference = false;
  uint64_t fingerprint = 14695981039346656037ull;

  Snapshot(const std::string& dir, int C, int last, int requested) : SafeTensors("--sae"), width(C) {
    std::string path = dir + "/config.json";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(bool(f), "cannot read " + path);
    auto size = f.tellg();
    f.seekg(0);
    auto config = readObject(f, size, path);
    for (const auto& [name, v] : config.o) {
      if (name == "use_residual_update_instead_of_states") {
        require(v.kind == Json::Bool, "invalid " + name);
        difference = v.b;
      } else if (name == "model_type") require(v.isString() && v.s == "esmc_sae", "unsupported model_type");
      else if (name == "transformers_version") require(v.isString(), "invalid " + name);
      else require(name == "d_model" || name == "codebook_dim" || name == "k" || name == "available_layers",
                   "unknown config field " + name);
    }
    require(integer(field(config, "d_model"), INT_MAX, "d_model") == (size_t)C, "d_model disagrees with ESM-C tower");
    features = (int)integer(field(config, "codebook_dim"), INT_MAX, "codebook_dim");
    require(features > 0, "empty codebook_dim");
    k = (int)integer(field(config, "k"), features, "k");
    require(k > 0, "k must be positive");
    const auto& layers = field(config, "available_layers");
    require(layers.isArray() && !layers.a.empty(), "invalid available_layers");
    std::set<int> available;
    for (auto& v : layers.a)
      require(available.insert((int)integer(v, last, "available_layers")).second, "duplicate layer in available_layers");
    require(requested >= 0 || available.size() == 1, "specify --layer=K for a multi-layer snapshot");
    layer = requested < 0 ? *available.begin() : requested;
    require(available.count(layer), "--layer=" + std::to_string(layer) + " is not in available_layers");
    difference = difference && layer > 0;

    open(dir + "/layer_" + std::to_string(layer) + ".safetensors");
    // Validate even the skipped decoder.
    const std::map<std::string, std::vector<int>> shapes = {
      {"W_enc", {C, features}}, {"W_dec", {features, C}}, {"b_dec", {C}}, {"idf", {features}}, {"max", {features}}};
    for (const auto& [name, pos] : positions) {
      require(shapes.count(name), "unexpected tensor " + name);
      checkShape(name, shapes.at(name));
    }
    for (auto name : {"W_enc", "b_dec"}) require(positions.count(name), std::string("missing ") + name);
  }

  // Mix W_enc then b_dec, independent of filenames and optional statistics.
  // All widths and staging chunks are even, so the last float has a partner.
  void mix(const float* buf, size_t n) {
    uint64_t h = fingerprint;
    for (size_t i = 0; i < n; i += 2) {
      uint64_t word;
      memcpy(&word, buf + i, sizeof(word));
      h = (h ^ word) * 1099511628211ull;
    }
    fingerprint = h;
  }

  float* upload(const std::string& name, size_t n, float* dest = nullptr) {
    if (!positions.count(name)) return nullptr;   // missing idf or max acts as one
    shard.seekg(positions.at(name));
    cudaStream_t stream = dest ? cudaStreamPerThread : STREAM;
    if (!dest) dest = scratch<float>("sae." + name, n);

    // Read one 4 MiB piece while the previous one goes to the GPU and is hashed.
    // Finish the previous copy and callback before queueing another or reusing its buffer.
    const size_t piece = std::min<size_t>(n, 1 << 20), space = n > piece ? 2 * piece : piece;
    float* pinned = nullptr;
    if (name == "W_enc" && n > piece && lfMallocHost(&pinned, space * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      pinned = nullptr;
    }
    std::vector<float> host(pinned ? 0 : space);
    struct Part { Snapshot* owner; const float* data; size_t count; } part;
    const bool stats = name == "max" || name == "idf";
    for (size_t i = 0; i < n; i += piece) {
      float* buf = (pinned ? pinned : host.data()) + i % space;
      size_t count = std::min(n - i, piece);
      if (!shard.read(reinterpret_cast<char*>(buf), count * sizeof(float))) break;
      if (i) CK(cudaStreamSynchronize(stream));
      if (stats) require(std::all_of(buf, buf + count, [&](float x) {
        return std::isfinite(x) && (name == "max" ? x > 0 : x >= 0);
      }), "invalid " + name);
      CK(cudaMemcpyAsync(dest + i, buf, count * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (!stats) {
        part = {this, buf, count};
        CK(cudaLaunchHostFunc(stream, [](void* p) {
          auto& c = *static_cast<Part*>(p);
          c.owner->mix(c.data, c.count);
        }, &part));
      }
    }
    CK(cudaStreamSynchronize(stream));
    if (pinned) CK(lfFreeHost(pinned));
    require(bool(shard), "cannot read " + name);
    return dest;
  }
};

constexpr int tile = 2048;

#if defined(LF_PLM_MAIN_TU)
void tu_launchCenter(const float* x, const float* prev, const float* bias, float* y,
                     int rows, int C, cudaStream_t stream);
void tu_launchReduce(const float* in, const int* ids, float* out, int* order,
                     int tiles, int rows, int width, int k,
                     const float* maxima, const float* idf, cudaStream_t stream);
void tu_launchRelu(float* scores, int* ids, int* offsets, int rows, int D,
                   unsigned grid, cudaStream_t stream);
cudaError_t tu_sortPairsDescending(void* temp, size_t& bytes, const float* scores, float* sorted,
                                   const int* ids, int* order, int numItems, int numSegments,
                                   int* offsets, cudaStream_t stream);
void tu_launchGather(const float* scores, const int* ids, const float* maxima, const float* idf,
                     int* indices, float* values, int rows, int D, int k,
                     unsigned grid, cudaStream_t stream);
#else
// Center first, then sample standard deviation (correction=1), epsilon outside sqrt.
__global__ void centerK(const float* x, const float* prev, const float* bias, float* y, int C)
#if LF_OWN(0)
{
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ Reduce::TempStorage tmp;
  __shared__ float mean, scale;
  const int base = blockIdx.x * C;
  float sum = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = x[base+c] - (prev ? prev[base+c] : 0.f);
    y[base+c] = a;
    sum += a;
  }
  sum = Reduce(tmp).Sum(sum);
  if (!threadIdx.x) mean = sum / C;
  __syncthreads();
  float ss = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float a = y[base+c] - mean;
    ss += a * a;
  }
  ss = Reduce(tmp).Sum(ss);
  if (!threadIdx.x) scale = sqrtf(ss / (C - 1)) + 1e-5f;
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    y[base+c] = (y[base+c] - mean) / scale - bias[c];
}
#else
;
#endif

// Propagate NaN through SAE ReLU and clear its sign bit so CUB's descending radix
// sort (TwiddleIn) ranks both +NaN and -NaN above +Inf (within top-k) rather than
// dropping -NaN below +0.0f at the bottom of the tile or row.
__device__ __forceinline__ float saeRelu(float v) {
  return v <= 0.f ? 0.f : fabsf(v);
}

// Each block keeps the best k entries of a contiguous tile. A dropped entry
// already has k predecessors in its own tile, so it cannot enter the row's top k.
// Stable passes in tile order preserve the lowest feature IDs for equal keys.
__global__ void reduceK(const float* in, const int* ids, float* out, int* order,
                        int width, int k, const float* maxima, const float* idf)
#if LF_OWN(0)
{
  using Sort = cub::BlockRadixSort<float, 256, tile / 256, int>;
  __shared__ Sort::TempStorage storage;
  float keys[tile / 256];
  int indices[tile / 256];
  int row = blockIdx.y;
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int col = blockIdx.x * tile + threadIdx.x * (tile / 256) + j;
    int i = row * width + col;
    // Padding follows real zeros, including when the last tile has fewer than k entries.
    keys[j] = col < width ? saeRelu(in[i]) : 0.f;
    indices[j] = col < width ? (ids ? ids[i] : col) : 0;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, indices);
  #pragma unroll
  for (int j = 0; j < tile / 256; ++j) {
    int rank = j * 256 + threadIdx.x;
    if (rank < k) {
      int i = (row * gridDim.x + blockIdx.x) * k + rank;
      int id = indices[j];
      order[i] = id;
      out[i] = (keys[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
    }
  }
}
#else
;
#endif

__global__ void reluK(float* scores, int* ids, int* offsets, int rows, int D)
#if LF_OWN(0)
{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= rows) offsets[i] = i * D;
  if (i < rows * D) {
    scores[i] = saeRelu(scores[i]);
    ids[i] = i % D;
  }
}
#else
;
#endif

__global__ void gatherK(const float* scores, const int* ids, const float* maxima, const float* idf,
                        int* indices, float* values, int rows, int D, int k)
#if LF_OWN(0)
{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * k) return;
  unsigned j = (i / k) * D + i % k;
  int id = ids[j];
  indices[i] = id;
  values[i] = (scores[j] / (maxima ? maxima[id] : 1.f)) * (idf ? idf[id] : 1.f);
}
#else
;
#endif
#endif

struct Encoder : Snapshot {
  using Snapshot::Snapshot;
  float *prev = nullptr, *weights = nullptr, *bias = nullptr, *maxima = nullptr, *idf = nullptr;
  std::future<void> pending;

  void onState(int l, const float* x, size_t count) {
    // At state 0 the tower has chosen its precision, or no blocks are needed.
    // Overlap the encoder read with the first record. Scratch is stream ordered.
    if (!l && !weights) {
      size_t n = (size_t)width * features;
      weights = scratch<float>("sae.W_enc", n);
      CK(cudaStreamSynchronize(STREAM));
      int device;
      CK(cudaGetDevice(&device));
      pending = std::async([this, device, n] {
        CK(cudaSetDevice(device));
        upload("W_enc", n, weights);
      });
    }
    // The next block overwrites the residual stream in place.
    if (difference && l == layer - 1) {
      prev = scratch<float>("sae.prev", count);
      CK(cudaMemcpyAsync(prev, x, count * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
  }

  std::pair<int*, float*> topK(float* scores, int rows) {
    int D = features;
    if (k <= tile / 2) {
      int* ids = nullptr;
      for (int pass = 0; ; pass ^= 1) {
        int tiles = 1 + (D - 1) / tile;
        size_t count = (size_t)rows * tiles * k;
        float* out = scratch<float>(pass ? "sae.values1" : "sae.values0", count);
        int* order = scratch<int>(pass ? "sae.ids1" : "sae.ids0", count);
        // Apply optional scaling only after the final ranking.
#if defined(LF_PLM_MAIN_TU)
        tu_launchReduce(scores, ids, out, order, tiles, rows, D, k,
                        tiles == 1 ? maxima : nullptr, tiles == 1 ? idf : nullptr, STREAM);
#else
        reduceK<<<dim3(tiles, rows), 256, 0, STREAM>>>(scores, ids, out, order, D, k,
            tiles == 1 ? maxima : nullptr, tiles == 1 ? idf : nullptr);
#endif
        if (tiles == 1) return {order, out};
        D = tiles * k;
        scores = out;
        ids = order;
      }
    }
    // For larger k the tile reduction may not shrink. Sort whole rows instead.
    float* sorted = scratch<float>("sae.sorted", rows * D);
    int* ids = scratch<int>("sae.ids", rows * D);
    int* order = scratch<int>("sae.order", rows * D);
    int* offsets = scratch<int>("sae.offsets", rows + 1);
#if defined(LF_PLM_MAIN_TU)
    tu_launchRelu(scores, ids, offsets, rows, D, blocks((size_t)rows * D + 1), STREAM);
    auto sort = [&](void* temp, size_t& bytes) {
      CK(tu_sortPairsDescending(temp, bytes, scores, sorted, ids, order, rows * D, rows, offsets, STREAM));
    };
#else
    reluK<<<blocks((size_t)rows * D + 1), 256, 0, STREAM>>>(scores, ids, offsets, rows, D);
    auto sort = [&](void* temp, size_t& bytes) {
      CK(cub::DeviceSegmentedRadixSort::SortPairsDescending(temp, bytes, scores, sorted, ids, order,
                                                           rows * D, rows, offsets, offsets + 1, 0, 32, STREAM));
    };
#endif
    size_t bytes = 0;
    sort(nullptr, bytes);
    sort(scratch<unsigned char>("sae.sort", bytes), bytes);
#if defined(LF_PLM_MAIN_TU)
    tu_launchGather(sorted, order, maxima, idf, ids, scores, rows, D, k, blocks(rows * k), STREAM);
#else
    gatherK<<<blocks(rows * k), 256, 0, STREAM>>>(sorted, order, maxima, idf, ids, scores, rows, D, k);
#endif
    return {ids, scores};
  }

  void write(const float* x, int n, bool normalize, FILE* indices, FILE* values) {
    if (!bias) {
      pending.get();
      bias = upload("b_dec", width);
      if (normalize) { maxima = upload("max", features); idf = upload("idf", features); }
      shard.close();
    }
    const int D = features, C = width;
    // Keep the GEMM shape fixed, even for a one-row tail where cuBLAS otherwise
    // switches to a different reduction. Tiling frees room for a 32 MiB score buffer
    // and lets the widest published encoders project 64 rows per weight read.
    const int budget = k <= tile / 2 ? (1 << 23) : (1 << 22);
    const int chunk = std::min(128, std::max(1, budget / std::max(C, D)));
    float* input = scratch<float>("sae.input", chunk * C);
    float* scores = scratch<float>("sae.scores", chunk * D);
    std::vector<int> hi(chunk * k);
    std::vector<float> hv(chunk * k);
    const float one = 1, zero = 0;
    for (int start = 0; start < n; start += chunk) {
      int rows = std::min(n - start, chunk);
#if defined(LF_PLM_MAIN_TU)
      tu_launchCenter(x + start*C, prev ? prev + start*C : nullptr, bias, input, rows, C, STREAM);
#else
      centerK<<<rows, 256, 0, STREAM>>>(x + start*C, prev ? prev + start*C : nullptr, bias, input, C);
#endif
      if (rows < chunk) CK(cudaMemsetAsync(input + rows*C, 0, (chunk - rows) * C * sizeof(float), STREAM));
      // Explicit pedantic FP32 even when the tower handle allows TF32.
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, D, chunk, C, &one, weights, CUDA_R_32F, D,
                      input, CUDA_R_32F, C, &zero, scores, CUDA_R_32F, D, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      auto [ids, activations] = topK(scores, rows);
      size_t count = (size_t)rows * k;
      CK(cudaMemcpyAsync(hi.data(), ids, count * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(hv.data(), activations, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      fwrite(hi.data(), sizeof(int), count, indices);
      fwrite(hv.data(), sizeof(float), count, values);
    }
    memReport("SAE features");
  }
};

// cf-plm knows where the tower stops. Read just those int8 matrices straight
// into the bundle's resident slots, without staging and copying whole shards.
struct Read {
  int file;
  size_t offset, bytes;
  unsigned char* dest;
};

// Independent preads into bounded pinned buffers. Only the thread that issued
// a copy waits for it, so other readers can keep filling the device queue.
inline void copyRanges(const Segment& s, std::vector<Read>& jobs, unsigned char* stage, int readers, size_t piece) {
  std::sort(jobs.begin(), jobs.end(), [](const Read& a, const Read& b) {
    return std::tie(a.file, a.offset) < std::tie(b.file, b.offset);
  });
  int device;
  CK(cudaGetDevice(&device));
  std::atomic<size_t> next{0};
  auto worker = [&](int t) {
    CK(cudaSetDevice(device));
    auto* buf = stage + t * piece;
    int file = -1, fd = -1;
    for (size_t j = next++; j < jobs.size(); j = next++) {
      const auto& job = jobs[j];
      if (file != job.file) {
        if (fd >= 0) close(fd);
        file = job.file;
        fd = open(Model::shardPath(s, s.files[file]).c_str(), O_RDONLY);
      }
      for (size_t off = 0; off < job.bytes;) {
        ssize_t n = pread(fd, buf, std::min(piece, job.bytes - off), job.offset + off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { fprintf(stderr, "cf-plm: cannot read %s\n", s.files[file].c_str()); lfExit(1); }
        CK(cudaMemcpyAsync(job.dest + off, buf, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        off += n;
      }
    }
    if (fd >= 0) close(fd);
  };
  std::vector<std::thread> pool;
  pool.reserve(readers - 1);
  for (int t = 1; t < readers; ++t) {
    try { pool.emplace_back(worker, t); }
    catch (const std::system_error&) { break; }  // use the available threads
  }
  worker(0);
  for (auto& th : pool) th.join();
}

inline bool uploadTower(int layer) {
  if (M.segs.size() != 1) return false;
  Segment& s = M.segs.front();
  if (!s.bundle || !s.residentBytes || !s.srcRecs.empty() || !s.parts.empty() ||
      s.deviceBytes > (16 << 20) || s.recs.empty() || s.recs.size() > 65535)
    return false;

  // The small tensors (embedding and norms) still use the shared GPU decoder.
  // Leave other bundle layouts to the normal loader.
  std::vector<BDecode> table;
  size_t bytes = 0;
  for (const auto& b : s.recs) {
    if (b.first || (b.kind != 0 && b.kind != 1 && b.kind != 6 && b.kind != 7)) return false;
    size_t n = b.elements * (b.kind == 0 ? 4 : b.kind == 6 ? 1 : 2);
    table.push_back({bytes, b.dst, b.elements, bytes + n, 0, b.rows, b.kind, b.block, b.rowBlocks});
    bytes += n + (b.kind == 6 ? residentScaleBytes(b) : 0);
  }
  const bool large = s.residentBytes > (1ull << 30) && layer > 0;
  const size_t piece = large ? 4 << 20 : 1 << 20;
  const int readers = std::clamp((int)std::thread::hardware_concurrency(), 1, large ? 8 : 4);
  unsigned char* stage;
  if (lfMallocHost(&stage, readers * piece) != cudaSuccess) { cudaGetLastError(); return false; }

  // Keep the original offsets and memory budget for the tower's FP8 decision.
  // At layer 0 esmcTower returns before that decision and reads no blocks.
  CK(devMalloc(&s.device, s.deviceBytes));
  if (layer) CK(devMalloc(&s.resident, s.residentBytes));
  std::vector<Read> jobs;
  for (int l = 0; l < layer; ++l) {
    std::string block = "blocks/" + std::to_string(l) + "/";
    for (const char* name : {"qkv", "attn_out", "fc1", "fc2"}) {
      const auto& e = M.at(towerKey(block + name + "/weights"));
      if (e.kind != 'q') continue;
      const auto& r = s.residentRecs[e.rec];
      jobs.push_back({r.b.file, r.b.byteOffset, r.b.elements, s.resident + r.codes});
      jobs.push_back({r.b.file, r.b.scaleOffset, residentScaleBytes(r.b), s.resident + r.scales});
    }
  }
  unsigned char* raw;
  CK(devMalloc(&raw, bytes));
  for (size_t i = 0; i < s.recs.size(); ++i) {
    const auto& b = s.recs[i];
    const auto& d = table[i];
    jobs.push_back({b.file, b.byteOffset, d.scale - d.src, raw + d.src});
    if (b.kind == 6) jobs.push_back({b.file, b.scaleOffset, residentScaleBytes(b), raw + d.scale});
  }
  copyRanges(s, jobs, stage, readers, piece);
  CK(lfFreeHost(stage));
  BDecode* dt;
  CK(devMalloc(&dt, table.size() * sizeof(BDecode)));
  CK(cudaMemcpy(dt, table.data(), table.size() * sizeof(BDecode), cudaMemcpyHostToDevice));
  bundleDecodeK<<<dim3(16, (unsigned)table.size()), 256, 0, STREAM>>>(raw, dt, s.device);
  CK(lfFree(dt));
  CK(lfFree(raw));
  return true;
}

#if LF_PLM_ESMC_SLAB_DIRECT
#ifndef LF_PLM_DIRECT_STAGE_MB
#define LF_PLM_DIRECT_STAGE_MB 128
#endif
// Single-copy direct streaming loader for int8-resident ESM-C towers on FP8 cards.
// Streams each matrix via bounded double-buffered device staging straight into TOWER_W8_ARENA,
// avoiding the full s.resident allocation (~50% lower peak weight VRAM on ESM-C 6B).
// Non-fatal on OOM/validation failures: rolls back all partial allocations and resets TOWER_FP8 = -1.
inline bool directLoadEsmcTower(int layer, int layers, int C, int ffn, size_t stageMb = LF_PLM_DIRECT_STAGE_MB) {
#if !PLM_ESMC_OPT
  (void)layer; (void)layers; (void)C; (void)ffn; (void)stageMb;
  return false;
#else
  if (layer <= 0 || M.segs.size() != 1) return false;
  Segment& s = M.segs.front();
  if (!s.bundle || !s.residentBytes || !s.srcRecs.empty() || !s.parts.empty() ||
      s.deviceBytes > (16 << 20) || s.recs.empty() || s.recs.size() > 65535)
    return false;
  if (!towerFp8Possible() || !towerResident("blocks/0/qkv/weights") || (C & 15) != 0 || (ffn & 15) != 0)
    return false;

  static const char* kMats[4] = {"qkv", "attn_out", "fc1", "fc2"};
  struct MatJob {
    std::string key;
    Segment::Res r;
    int in, out, g;
    size_t scaleOff, totalBytes;
  };
  std::vector<MatJob> mats;
  mats.reserve((size_t)layer * 4);
  size_t maxMatBytes = 0;
  size_t maxPartialElems = 0;
  size_t arenaBytes = 0;
  for (int l = 0; l < layer; ++l) {
    std::string block = "blocks/" + std::to_string(l) + "/";
    for (int mIdx = 0; mIdx < 4; ++mIdx) {
      std::string wName = block + kMats[mIdx] + "/weights";
      std::string tk = towerKey(wName);
      if (!M.has(tk)) return false;
      const auto& e = M.at(tk);
      if (e.kind != 'q') return false;
      const auto& r = s.residentRecs[e.rec];
      if (r.b.kind != 6 || r.b.rowBlocks <= 0 || r.b.rows == 0 || r.b.block <= 0 ||
          r.b.elements != r.b.rows * (size_t)r.b.block)
        return false;
      const size_t sb = residentScaleBytes(r.b);
      const size_t scaleOff = (r.b.elements + 255u) & ~size_t(255u);
      const size_t tot = scaleOff + sb;
      if (tot > maxMatBytes) maxMatBytes = tot;
      arenaBytes += towerAlign256((size_t)r.b.rows * (size_t)r.b.block) +
                    towerAlign256((size_t)r.b.block * sizeof(float));
      const size_t pElems = (size_t)std::min<int64_t>(64, std::max<int64_t>(1, ((int64_t)r.b.rows + 31) / 32)) * (size_t)r.b.block;
      if (pElems > maxPartialElems) maxPartialElems = pElems;
      const int g = (int)((r.b.rows + r.b.rowBlocks - 1) / r.b.rowBlocks);
      mats.push_back({wName, r, (int)r.b.rows, r.b.block, g, scaleOff, tot});
    }
  }

  std::vector<BDecode> table;
  size_t bytes = 0;
  for (const auto& b : s.recs) {
    if (b.first || (b.kind != 0 && b.kind != 1 && b.kind != 6 && b.kind != 7)) return false;
    size_t n = b.elements * (b.kind == 0 ? 4 : b.kind == 6 ? 1 : 2);
    table.push_back({bytes, b.dst, b.elements, bytes + n, 0, b.rows, b.kind, b.block, b.rowBlocks});
    bytes += n + (b.kind == 6 ? residentScaleBytes(b) : 0);
  }

  const size_t clampedMb = std::max<size_t>(32, std::min<size_t>(512, stageMb));
  size_t actualStageCap = std::max(maxMatBytes, clampedMb << 20);
  // Reserve for s.device + one staging buffer (NOT s.residentBytes, which direct load avoids).
  if (!towerFp8Decide(layers, C, ffn, layer, s.deviceBytes + maxMatBytes + maxPartialElems * sizeof(float))) {
    TOWER_FP8 = -1;
    TOWER_W8_ARENA_HINT = 0;
    return false;
  }

  struct DirectGuard {
    Segment& seg;
    std::map<std::string, TowerW8>& cache;
    unsigned char* stageHost = nullptr;
    unsigned char* stageDev[2] = {nullptr, nullptr};
    unsigned char* raw = nullptr;
    BDecode* dt = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};
    bool ownsDevice = false;
    bool ownsArena = false;
    bool committed = false;
    ~DirectGuard() {
      if (raw || dt || stageDev[0] || stageDev[1]) cudaStreamSynchronize(STREAM);
      if (raw) { lfFree(raw); raw = nullptr; }
      if (dt) { lfFree(dt); dt = nullptr; }
      for (int b = 0; b < 2; ++b) {
        if (ready[b]) { cudaEventDestroy(ready[b]); ready[b] = nullptr; }
        if (stageDev[b]) { lfFree(stageDev[b]); stageDev[b] = nullptr; }
      }
      if (stageHost) { lfFreeHost(stageHost); stageHost = nullptr; }
      if (!committed) {
        if (ownsDevice && seg.device) { lfFree(seg.device); seg.device = nullptr; }
        if (ownsArena) {
          dropTowerCopies(cache, true);
        }
        towerW8DirectOnly() = false;
        TOWER_FP8 = -1;
        TOWER_W8_ARENA_HINT = 0;
        cudaGetLastError();
      }
    }
  } g{s, towerW8Cache()};

  // Allocate exact TOWER_W8_ARENA first so staging buffers never starve the persistent FP8 copy.
  if (TOWER_W8_ARENA || !TOWER_W8_MEM.empty()) return false;
  if (devMalloc(&TOWER_W8_ARENA, arenaBytes) != cudaSuccess) return false;
  TOWER_W8_MEM.push_back(TOWER_W8_ARENA);
  TOWER_W8_BYTES += arenaBytes;
  TOWER_W8_ARENA_CAP = arenaBytes;
  TOWER_W8_ARENA_USED = 0;
  g.ownsArena = true;

  if (devMalloc(&s.device, s.deviceBytes) != cudaSuccess) return false;
  g.ownsDevice = true;

  const size_t piece = 4 << 20;
  const int readers = std::clamp((int)std::thread::hardware_concurrency(), 1, 8);
  if (lfMallocHost(&g.stageHost, readers * piece) != cudaSuccess) return false;

  if (devMalloc(&g.raw, bytes) != cudaSuccess) return false;
  std::vector<Read> smallJobs;
  smallJobs.reserve(s.recs.size() * 2);
  for (size_t i = 0; i < s.recs.size(); ++i) {
    const auto& b = s.recs[i];
    const auto& d = table[i];
    smallJobs.push_back({b.file, b.byteOffset, d.scale - d.src, g.raw + d.src});
    if (b.kind == 6) smallJobs.push_back({b.file, b.scaleOffset, residentScaleBytes(b), g.raw + d.scale});
  }
  copyRanges(s, smallJobs, g.stageHost, readers, piece);
  if (devMalloc(&g.dt, table.size() * sizeof(BDecode)) != cudaSuccess) return false;
  if (cudaMemcpy(g.dt, table.data(), table.size() * sizeof(BDecode), cudaMemcpyHostToDevice) != cudaSuccess) return false;
  bundleDecodeK<<<dim3(16, (unsigned)table.size()), 256, 0, STREAM>>>(g.raw, g.dt, s.device);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(STREAM) != cudaSuccess) return false;
  lfFree(g.dt); g.dt = nullptr;
  lfFree(g.raw); g.raw = nullptr;

  if (maxPartialElems > 0 && !scratch<float>("tower.amax", maxPartialElems, /*fatal=*/false)) return false;
  int nBuf = 0;
  if (devMalloc(&g.stageDev[0], actualStageCap) != cudaSuccess) {
    cudaGetLastError();
    actualStageCap = maxMatBytes;
    if (devMalloc(&g.stageDev[0], actualStageCap) != cudaSuccess) return false;
  }
  nBuf = 1;
  if (devMalloc(&g.stageDev[1], actualStageCap) == cudaSuccess) nBuf = 2;
  else cudaGetLastError();
  for (int b = 0; b < nBuf; ++b) {
    if (cudaEventCreateWithFlags(&g.ready[b], cudaEventDisableTiming) != cudaSuccess) return false;
  }

  std::vector<Read> mJobs;
  std::vector<std::pair<size_t, size_t>> batchMats;
  size_t batchIdx = 0;
  for (size_t i = 0; i < mats.size(); ) {
    const int b = (int)(batchIdx % (size_t)nBuf);
    if (batchIdx >= (size_t)nBuf && cudaEventSynchronize(g.ready[b]) != cudaSuccess) return false;
    mJobs.clear();
    batchMats.clear();
    size_t off = 0;
    while (i < mats.size()) {
      const auto& m = mats[i];
      const size_t alignedTot = (m.totalBytes + 255u) & ~size_t(255u);
      if (!batchMats.empty() && off + alignedTot > actualStageCap) break;
      mJobs.push_back({m.r.b.file, m.r.b.byteOffset, m.r.b.elements, g.stageDev[b] + off});
      mJobs.push_back({m.r.b.file, m.r.b.scaleOffset, residentScaleBytes(m.r.b), g.stageDev[b] + off + m.scaleOff});
      batchMats.emplace_back(i, off);
      off += alignedTot;
      ++i;
    }
    copyRanges(s, mJobs, g.stageHost, readers, piece);
    for (const auto& bm : batchMats) {
      const auto& m = mats[bm.first];
      const size_t moff = bm.second;
      const size_t wBytes = (size_t)m.in * m.out;
      const size_t swBytes = (size_t)m.out * sizeof(float);
      if (TOWER_W8_ARENA_USED + towerAlign256(wBytes) + towerAlign256(swBytes) > TOWER_W8_ARENA_CAP) return false;
      auto* w8 = reinterpret_cast<__nv_fp8_e4m3*>(towerW8Alloc(wBytes));
      auto* sw = reinterpret_cast<float*>(towerW8Alloc(swBytes));
      quantizeInt8ToTowerW8(reinterpret_cast<const signed char*>(g.stageDev[b] + moff),
                            reinterpret_cast<const float*>(g.stageDev[b] + moff + m.scaleOff),
                            m.in, m.out, m.g, w8, sw);
      if (cudaGetLastError() != cudaSuccess) return false;
      g.cache[m.key] = TowerW8{w8, sw};
    }
    if (cudaEventRecord(g.ready[b], STREAM) != cudaSuccess) return false;
    ++batchIdx;
  }
  if (cudaStreamSynchronize(STREAM) != cudaSuccess) return false;
  plmSampleFreeBytes();
  towerW8DirectOnly() = true;
  g.committed = true;
  return true;
#endif
}
#endif
}  // namespace sae
