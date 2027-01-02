// Replay one static Hopper FP8 sparse consumer with two prebuilt masks at the same address.
// Build the E4M3 sparse consumer used by the packed V oracle, with static scheduling.
// From the repository root, with CUDA 12+ on Hopper (bash):
//   nvcc -std=c++17 -O1 -arch=sm_90a --use_fast_math --default-stream per-thread -DLF_FL_SP_DYN=0 -DLF_FL8_PV8_E5=0 \
//     af3/test_flash90_packed_graph.cu af3/src/flash90_4x4_8*_tu.cu -o /tmp/test-packed-graph
//   /tmp/test-packed-graph
#include "src/flash90_4x4_common.cuh"
#include "src/tu_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr int n = 385, tiles = 7, rows = 2, heads = 4, channels = 32 * heads;
constexpr int stride = (n + 7) / 8 * 8;
constexpr size_t values = rows * n * channels;

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}
void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template<class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(size_t size) { check(cudaMalloc(&ptr, size * sizeof(T))); }
  ~Device() { check(cudaFree(ptr)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

// Tiles 0..2 and 3..5 have opposite signs. Tile 6 has only one live key.
// At n=385 the V scale packs k/16 as k/256. For k=1..3 these are multiples of
// the E4M3 subnormal step 1/512, and k=4..16 fit its three fraction bits.
float value(int row, int head, int quarter, int tile) {
  if (tile == tiles - 1) return 4.f;
  // Distinguish all 16 head/quarter pairs and rotate the codes for the second row.
  const float magnitude = (1 + (4 * head + quarter + 5 * row) % 16) * 0.0625f;
  return tile < 3 ? magnitude : -magnitude;
}

bool secondTriplet(bool flip, int head, int query) {
  return flip ^ (head & 1) ^ (query >= 256);
}

void checkScalar(const std::vector<half>& output, bool flip) {
  for (int r = 0; r < rows; ++r) {
    for (int q = 0; q < n; ++q) {
      for (int c = 0; c < channels; ++c) {
        const int head = c / 32, quarter = (c % 32) / 8;
        const int first = secondTriplet(flip, head, q) ? 3 : 0;
        const float expected = (192.f * value(r, head, quarter, first) + 4.f) / 193.f;
        const float got = __half2float(output[(r * n + q) * channels + c]);
        if (!std::isfinite(got) || std::abs(got - expected) > 0.002f) {
          std::fprintf(stderr, "flip=%d row=%d query=%d channel=%d got=%g expected=%g\n",
                       int(flip), r, q, c, got, expected);
          std::exit(1);
        }
      }
    }
  }
}
}  // namespace

int main() {
  int device;
  cudaDeviceProp props{};
  check(cudaGetDevice(&device));
  check(cudaGetDeviceProperties(&props, device));
  require(props.major == 9 && props.minor == 0, "requires a Hopper sm_90a GPU");

  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Device<uint8_t> q(4 * n * channels), kv(tiles * heads * 16384);
  Device<half> bias(heads * n * stride), out(values);
  Device<uint64_t> meta(8 + heads * 64);
  Device<unsigned> overflow(1);

  std::vector<uint8_t> packed(tiles * heads * 16384);  // zero K
  for (int t = 0; t < tiles; ++t) {
    for (int h = 0; h < heads; ++h) {
      const size_t base = (t * heads + h) * 16384 + 8192;
      for (int plane = 0; plane < 4; ++plane) {
        for (int r = 0; r < rows; ++r) {
          const __nv_fp8_e4m3 v(value(r, h, plane, t) * fl90::v8tVScale(n));
          std::fill_n(packed.data() + base + plane * 2048 + r * 512, 512, v.__x);
        }
      }
    }
  }
  check(cudaMemcpyAsync(kv.ptr, packed.data(), packed.size(), cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(q.ptr, 0, 4 * n * channels, stream));
  check(cudaMemsetAsync(bias.ptr, 0, heads * n * stride * sizeof(half), stream));

  fl90::Params p{};
  p.n = n;
  p.rows = rows;
  p.heads = heads;
  p.items = 2 * heads;  // one quad and one triple of query tiles per head
  p.approx = p.noGate = p.pv8t = p.pv8tPack = p.spPrebuilt = true;
  p.spBuf = reinterpret_cast<uint32_t*>(meta.ptr);
  p.out = out.ptr;
  p.pvOvf = overflow.ptr;
  p.outRowStride = n * channels;
  p.outPosStride = channels;
  p.outSc = 1.f / fl90::v8tVScale(n);
  using lf_tu::makeMap3;
  p.mq8 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q.ptr, {channels, n, 4},
                   {channels, n * channels}, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mg = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv.ptr, {128, tiles * heads * 128, 1},
                  {128, tiles * heads * 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias.ptr, {stride, n, heads},
                  {2 * stride, 2 * stride * n}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);

  const auto launch = [&] {
    fl90::launchStreamRows8_4x4TU(p, 1, 1, true, 2, 0, stream, false, false);
    check(cudaGetLastError());
  };
  const auto capture = [&] {
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    cudaGraph_t graph;
    check(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == 1, "expected one captured sparse consumer");
    cudaGraphNode_t node;
    check(cudaGraphGetNodes(graph, &node, &nodes));
    cudaGraphNodeType kind;
    check(cudaGraphNodeGetType(node, &kind));
    require(kind == cudaGraphNodeTypeKernel, "expected a kernel node");
    cudaGraphExec_t graphExec;
    check(cudaGraphInstantiate(&graphExec, graph, 0));
    check(cudaGraphDestroy(graph));
    return graphExec;
  };
  cudaGraphExec_t exec = nullptr;

  std::vector<uint64_t> masks(8 + heads * 64);
  masks[0] = 3;  // mode 3, no diagonal pins
  masks[1] = tiles | (uint64_t{heads} << 32);
  for (bool flip : {false, true}) {
    for (int h = 0; h < heads; ++h) {
      for (int t = 0; t < tiles; ++t) {
        const int first = secondTriplet(flip, h, 64 * t) ? 3 : 0;
        // Each query tile selects two full key tiles and the tail. The last query tile
        // in both the quad and the triple contributes the third full tile.
        const unsigned pair = (t == 3 || t == 6) ? 6u : 3u;
        masks[8 + h * 64 + t] = (pair << first) | (1u << (tiles - 1));
      }
    }
    check(cudaMemcpyAsync(meta.ptr, masks.data(), masks.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    std::vector<half> direct(values), replay(values);
    for (bool captured : {false, true}) {
      check(cudaMemsetAsync(out.ptr, 0xff, values * sizeof(half), stream));
      check(cudaMemsetAsync(overflow.ptr, 0, sizeof(unsigned), stream));
      if (captured) {
        // Warm direct dispatch first so the graph shape also detects a ticket-enabled build.
        if (!exec) exec = capture();
        check(cudaGraphLaunch(exec, stream));
      } else {
        launch();
      }
      auto& output = captured ? replay : direct;
      unsigned bad = 0;
      check(cudaMemcpyAsync(output.data(), out.ptr, values * sizeof(half), cudaMemcpyDeviceToHost, stream));
      check(cudaMemcpyAsync(&bad, overflow.ptr, sizeof(bad), cudaMemcpyDeviceToHost, stream));
      check(cudaStreamSynchronize(stream));
      require(bad == 0, "packed attention overflow");
    }
    checkScalar(direct, flip);
    require(std::memcmp(direct.data(), replay.data(), values * sizeof(half)) == 0, "graph replay differs from direct");
  }
  check(cudaGraphExecDestroy(exec));
  check(cudaStreamDestroy(stream));
  std::puts("PASS static Hopper8 packed sparse direct and graph parity");
}
