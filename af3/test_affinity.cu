// Boltz-2's affinity head (src/affinity.cuh) against genuine Boltz-2's own tensors: each ensemble is handed the inputs
// boltz2.py handed it (the cross-masked trunk pair, s_inputs, the representative atoms, the binder and receptor sets),
// and its pair is compared at three seams (zIn, zCond, zStack), its masked mean g, its value and its logit.
//
//   af3/boltz2_affinity_oracle.py <input.yaml> <oracle dir>     (genuine Boltz-2 2.2.1, its own environment)
//   nvcc -std=c++17 -arch=sm_80 af3/test_affinity.cu af3/src/fp8pair.cu -o af3/test-affinity -lcublas -lcublasLt -ldl -lcurand
//   af3/test-affinity --weights=<boltz2 blob dir with the affinity head> --oracle=<oracle dir>
#include "src/common.cuh"
#include "src/trunk.cuh"
#include "src/affinity.cuh"
#include "../cpp/featurise/af3_weights.h"
#include <fstream>

static std::vector<float> readF32(const std::string& path, size_t expect = 0) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  size_t bytes = (size_t)in.tellg(); in.seekg(0);
  std::vector<float> v(bytes / 4);
  in.read(reinterpret_cast<char*>(v.data()), bytes);
  if (expect && v.size() != expect) { fprintf(stderr, "%s: %zu values, %zu expected\n", path.c_str(), v.size(), expect); exit(1); }
  return v;
}

static float* toDevice(const std::vector<float>& h) {
  float* d; CK(cudaMalloc(&d, h.size() * 4));
  CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  return d;
}

static double relRms(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
  return std::sqrt(num / (den > 0 ? den : 1));
}

int main(int argc, char** argv) {
  std::string weights, oracle;
  double bound = 1e-5;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--weights=", 10)) weights = argv[i] + 10;
    else if (!strncmp(argv[i], "--oracle=", 9)) oracle = argv[i] + 9;
    else if (!strncmp(argv[i], "--bound=", 8)) bound = atof(argv[i] + 8);
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 1; }
  }
  if (weights.empty() || oracle.empty()) { fprintf(stderr, "usage: test-affinity --weights=<dir> --oracle=<dir>\n"); return 1; }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  M.loadBundle(weights, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; return lf::weights::af3WeightLines("boltz2", S); });
  if (M.flag("affinity.absent")) { fprintf(stderr, "%s: no affinity head in this blob\n", weights.c_str()); return 1; }
  const int n = (int)readF32(oracle + "/m1/binder.f32").size();
  const int C = (int)M.meta("affinity.m1.pairChannels"), Cs = (int)M.meta("affinity.m1.singleChannels");
  const size_t pairs = (size_t)n * n;
  int failed = 0;
  printf("%d tokens, pair %d, single %d, bound %.1e on relative RMS\n", n, C, Cs, bound);
  for (int m = 1; m <= 2; ++m) {
    const std::string dir = oracle + "/m" + std::to_string(m), P = "affinity.m" + std::to_string(m);
    float* z = toDevice(readF32(dir + "/z.f32", pairs * C));
    float* s = toDevice(readF32(dir + "/s.f32", (size_t)n * Cs));
    float* rep = toDevice(readF32(dir + "/rep.f32", (size_t)n * 3));
    float* binder = toDevice(readF32(dir + "/binder.f32", n));
    float* receptor = toDevice(readF32(dir + "/receptor.f32", n));
    std::map<std::string, double> seam;
    auto tap = [&](const std::string& name, const float* d, size_t len) {
      std::string leaf = name.substr(name.rfind('.') + 1);
      seam[leaf] = relRms(download(d, len), readF32(dir + "/" + leaf + ".f32", len));
    };
    affinityRequire(P);
    TRUNK_PAIR16 = false;
    AffinityOut o = affinityModule(z, s, rep, binder, receptor, n, P, tap);
    const float value = readF32(dir + "/value.f32", 1)[0], logit = readF32(dir + "/logit.f32", 1)[0];
    printf("module %d:", m);
    for (const char* k : { "zIn", "zCond", "zStack", "g" }) {
      bool bad = !(seam[k] <= bound);
      failed += bad;
      printf("  %s %.2e%s", k, seam[k], bad ? " FAIL" : "");
    }
    double dv = std::fabs(o.value - value), dl = std::fabs(o.logit - logit);
    bool bad = !(dv <= 1e-3) || !(dl <= 1e-3);
    failed += bad;
    printf("\n          value %.6f (Boltz-2 %.6f)  logit %.6f (Boltz-2 %.6f)%s\n", o.value, value, o.logit, logit, bad ? "  FAIL" : "");
    for (float* p : { z, s, rep, binder, receptor }) CK(cudaFree(p));
  }
  printf(failed ? "FAILED: %d\n" : "ok\n", failed);
  return failed ? 1 : 0;
}
