// ESMFold2's EDM sampler (biohub's DiffusionStructureHead.sample, cpu/esmfold2/sampler.js):
//   schedule: sigma_data (sMax^(1/p) + k/(n-1) (sMin^(1/p) - sMax^(1/p)))^p, k < n, then 0; the levels
//             above max_sigma dropped and max_sigma prepended (the released checkpoint, rho 7: 200 scheduled -> 134
//             steps run, 14 -> 10)
//   x = schedule[0] N(0, 1)
//   each step (sigma -> sigma'): centre, rotate at random, translate by N(0, 1);
//     t = sigma (1 + gamma), gamma = gamma0 where the NEXT level exceeds gammaMin;
//     x_noisy = x + noiseScale sqrt(t^2 - sigma^2) N(0, 1);  d = D(x_noisy, t);
//     x_noisy = Kabsch(x_noisy onto d);  x = x_noisy + stepScale (sigma' - t) (x_noisy - d) / t
// The draws are this port's own (a seeded mt19937), so a fold is a different sample from the
// reference's; the denoiser is held to the reference's own recorded inputs instead.
#pragma once
#include <random>
#include "diffusion.cuh"

// geometric, exponential, churn: the discretisation options af3/src/sampler.cuh's DiffusionOptions has (after
// Blitz) - the levels evenly spaced in log sigma (the zero and max_sigma's cap kept), the step
// x = r^S x_noisy + (1 - r^S) d with r = sigma' / t in place of Euler's, and the noise injection off. The defaults
// are biohub's own sampler. 200 scheduled steps is what biohub's own fold() runs (esm 3.5.0's
// ESMFold2Processor.fold: num_sampling_steps=200, the 256 cap kept - 134 run); the checkpoint's
// inference_num_steps (14, 10 run) is only model.forward's default when called bare
struct SamplerSettings { int steps = 200; double sMax = 160, sMin = 4e-4, p = 8, maxSigma = 256, gamma0 = 0.605,
                         gammaMin = 1.107, noiseScale = 0.901, stepScale = 1.638;
                         bool geometric = false, exponential = false, churn = true; };
// a discretisation flag read into s (--schedule=karras|geometric, --update=euler|exponential, --no-churn): 1 taken, 0
// not one of these, -1 refused (its value named on stderr) - the caller fails the fold, or on a server the job
inline int samplerFlag(const char* f, SamplerSettings& s) {
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (value("--schedule=", "karras", "geometric", s.geometric) || value("--update=", "euler", "exponential", s.exponential)) return bad ? -1 : 1;
  if (!strcmp(f, "--no-churn")) { s.churn = false; return 1; }
  return 0;
}

inline std::vector<double> noiseSchedule(const SamplerSettings& s, double sigmaData) {
  std::vector<double> v;
  if (s.steps == 1) v = {s.sMax * sigmaData, 0};
  else {
    double hi = pow(s.sMax, 1 / s.p), lo = pow(s.sMin, 1 / s.p);
    for (int k = 0; k < s.steps; ++k)
      v.push_back(s.geometric ? sigmaData * exp(log(s.sMax) + (double)k / (s.steps - 1) * (log(s.sMin) - log(s.sMax)))
                              : sigmaData * pow(hi + (double)k / (s.steps - 1) * (lo - hi), s.p));
    v.push_back(0);
  }
  if (s.maxSigma <= 0) return v;
  std::vector<double> out{s.maxSigma};
  for (double x : v) if (x <= s.maxSigma) out.push_back(x);
  return out;
}

#include "../../cpp/af3/src/rigid.cuh"   // rigidAlign, shared with boltz2's sampler

// the whole sampler; returns the final coordinates [A, 3] on the host
// what a sampler step's prediction is handed to (ef2.cu's --frames): the denoised positions on the device
inline std::function<void(const float*, int, int)> FRAME_HOOK;
inline std::vector<float> sample(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int* stepsRun = nullptr) {
  int A = d.A;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0, 1);
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  std::vector<float> x(A * 3), xd(A * 3), noise(A * 3), nextNoise(A * 3);
  for (auto& v : x) v = (float)(sched[0] * N(rng));
  float* dx = scratch<float>("samp.dx", (size_t)A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)A * 3);
  int steps = (int)sched.size() - 1;
  cudaGraphExec_t graph = nullptr;
  double R[9], sh[3], nextR[9], nextSh[3];
  auto drawStep = [&](int idx, double* rot, double* shift, std::vector<float>& ns) {
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& v : q) v = N(rng);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    shift[0] = N(rng); shift[1] = N(rng); shift[2] = N(rng);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (int k = 0; k < A * 3; ++k) ns[k] = (float)(eps * N(rng));
  };
  if (steps > 0) drawStep(0, R, sh, noise);
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    // centre, a uniform random rotation (a normalised Gaussian quaternion), a N(0, 1) translation
    double tot = 0, c[3] = {0, 0, 0};
    for (int a = 0; a < A; ++a) { tot += mask[a]; for (int k = 0; k < 3; ++k) c[k] += mask[a] * x[a * 3 + k]; }
    for (int k = 0; k < 3; ++k) c[k] /= std::max(tot, 1.0);
    for (int a = 0; a < A; ++a) {
      double p[3] = {x[a * 3] - c[0], x[a * 3 + 1] - c[1], x[a * 3 + 2] - c[2]};
      for (int k = 0; k < 3; ++k)
        x[a * 3 + k] = (float)(p[0] * R[0 * 3 + k] + p[1] * R[1 * 3 + k] + p[2] * R[2 * 3 + k] + sh[k]) + noise[a * 3 + k];
    }
    double t = sigma * (1 + gamma);
    CK(cudaMemcpyAsync(dx, x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
    setLevel(d, (float)t);
    // the first step runs as it is (every scratch buffer and cuBLAS plan made), the second is captured
    // and every later one replays it: ~350 launches a step become one (one GPU: on several a fence cannot be in a graph)
    if (i == 0 || EF2_SPLIT) denoiseAtLevel(d, dx, dd);
    else {
      if (!graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        denoiseAtLevel(d, dx, dd);
        CK(cudaStreamEndCapture(STREAM, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    if (FRAME_HOOK) FRAME_HOOK(dd, i + 1, steps);
    CK(cudaMemcpyAsync(xd.data(), dd, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
    if (i + 1 < steps) {
      drawStep(i + 1, nextR, nextSh, nextNoise);
      memcpy(R, nextR, sizeof(R));
      memcpy(sh, nextSh, sizeof(sh));
      noise.swap(nextNoise);
    }
    CK(cudaStreamSynchronize(STREAM));
    rigidAlign(x, xd, mask, A);
    // (Euler's x + f (x - d) is the exponential step's r^S x + (1 - r^S) d at f = r^S - 1)
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    for (int k = 0; k < A * 3; ++k) x[k] = (float)(x[k] + f * (x[k] - xd[k]));
  }
  if (graph) CK(cudaGraphExecDestroy(graph));
  if (stepsRun) *stepsRun = steps;
  return x;
}

// K samples of one trunk, walked together (the A100 branch's 8da4e456): a step's conditioning once (it reads the noise
// level alone), then each sample's own denoiser body on a stream of its own (its own cuBLAS handle, its scratch named
// apart and private - SCRATCH_NS), so the K bodies - small kernels, a few SMs each - overlap on the card, and each
// sample's host work (its draws, alignment and update) overlaps the others' bodies. Every sample's every step is
// computed by the same kernels on the same numbers as sample() one after another, its draws from its own generator in
// the same order: the coordinates are the same bytes. One after another where a step's frames are tapped, the trunk is
// sharded; and as many at once as the card has room for (each further body's scratch beside the first's, a twentieth of
// the card to spare, measured on the first step): the rest in waves of that many, one after another on a card with room
// for no second (the extra scratch is given back when the samples are done, before the confidence head). Eight at most.
// The control build: build.sh ef2 --define=LF_EF2_SAMPLES_TOGETHER=0
#ifndef LF_EF2_SAMPLES_TOGETHER
#define LF_EF2_SAMPLES_TOGETHER 1
#endif
struct SampleLane { cudaStream_t s = nullptr; cublasHandle_t h = nullptr; cudaEvent_t body = nullptr, back = nullptr; };
inline SampleLane& sampleLane(int k) {
  static std::vector<SampleLane> lanes;
  while ((int)lanes.size() <= k) {
    SampleLane x;
    if (lanes.empty()) { x.s = STREAM; x.h = H; }
    else {
      CK(cudaStreamCreateWithFlags(&x.s, cudaStreamNonBlocking)); CB(cublasCreate(&x.h)); CB(cublasSetStream(x.h, x.s));
    }
    CK(cudaEventCreateWithFlags(&x.body, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&x.back, cudaEventDisableTiming));
    lanes.push_back(x);
  }
  if (k == 0) { lanes[0].s = STREAM; lanes[0].h = H; }
  return lanes[k];
}
inline std::vector<std::vector<float>> sampleMany(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds,
                                                  int* stepsRun = nullptr) {
  const int K = (int)seeds.size(), A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  auto inTurn = [&] {
    std::vector<std::vector<float>> out;
    for (int k = 0; k < K; ++k) out.push_back(sample(d, s, seeds[k], k == 0 ? stepsRun : nullptr));
    return out;
  };
  static const char* NS[8] = {nullptr, "@s1", "@s2", "@s3", "@s4", "@s5", "@s6", "@s7"};
  if (!LF_EF2_SAMPLES_TOGETHER || K == 1 || FRAME_HOOK || EF2_SPLIT || steps <= 0) return inTurn();
  // in waves of at most `lanes` samples (each sample's every step is its own arithmetic, whichever wave it walks in: the
  // same bytes), the first wave reporting the steps run
  auto inWaves = [&](int lanes) {
    std::vector<std::vector<float>> out;
    for (int k0 = 0; k0 < K; k0 += lanes) {
      std::vector<uint64_t> wave(seeds.begin() + k0, seeds.begin() + std::min(K, k0 + lanes));
      for (auto& x : sampleMany(d, s, wave, k0 == 0 ? stepsRun : nullptr)) out.push_back(std::move(x));
    }
    return out;
  };
  if (K > 8) return inWaves(8);     // (eight lanes at most)
  const cudaStream_t mainS = STREAM; const cublasHandle_t mainH = H;
  struct Walk {
    std::mt19937_64 rng; std::normal_distribution<double> N{0, 1};
    std::vector<float> x, xd, noise; double R[9], sh[3];
    float *dx = nullptr, *dd = nullptr, *back = nullptr;     // (back: pinned, the denoised positions' way home)
  };
  std::vector<Walk> w(K);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  // (sample()'s own draws, each sample from its own generator)
  auto drawStep = [&](Walk& v, int idx) {
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& e : q) e = v.N(v.rng);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    double* rot = v.R;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    v.sh[0] = v.N(v.rng); v.sh[1] = v.N(v.rng); v.sh[2] = v.N(v.rng);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (int k = 0; k < A * 3; ++k) v.noise[k] = (float)(eps * v.N(v.rng));
  };
  for (int k = 0; k < K; ++k) {
    Walk& v = w[k];
    v.rng.seed(seeds[k]);
    v.x.resize(A * 3); v.xd.resize(A * 3); v.noise.resize(A * 3);
    for (auto& e : v.x) e = (float)(sched[0] * v.N(v.rng));
    drawStep(v, 0);
  }
  static float* pinned = nullptr; static size_t pinnedN = 0;
  if ((size_t)K * A * 3 > pinnedN) {
    if (pinned) CK(cudaFreeHost(pinned));
    pinnedN = (size_t)K * A * 3; CK(cudaMallocHost(&pinned, pinnedN * 4));
  }
  for (int k = 0; k < K; ++k) w[k].back = pinned + (size_t)k * A * 3;
  static cudaEvent_t evC = nullptr;
  if (!evC) CK(cudaEventCreateWithFlags(&evC, cudaEventDisableTiming));
  cudaGraphExec_t gC = nullptr, gB[8] = {};
  auto captured = [&](cudaGraphExec_t& g, int part, const float* x, float* y) {
    if (!g) {
      cudaGraph_t cg;
      CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
      denoiseAtLevel(d, x, y, false, part);
      CK(cudaStreamEndCapture(STREAM, &cg));
      CK(cudaGraphInstantiate(&g, cg, 0));
      CK(cudaGraphDestroy(cg));
    }
    CK(cudaGraphLaunch(g, STREAM));
  };
  auto done = [&] {
    STREAM = mainS; H = mainH; SCRATCH_NS = nullptr; SCRATCH_TALLY = nullptr;
    CK(lfDeviceSynchronize());
    if (gC) CK(cudaGraphExecDestroy(gC));
    for (auto g : gB) if (g) CK(cudaGraphExecDestroy(g));
    bool freed = false;     // (the other samples' scratch given back: the stages after the sampler have the card main gave them)
    for (auto& [name, slot] : SCRATCH)
      if (slot.first && name.find("@s") != std::string::npos) { scratchFree(slot.first); slot = {nullptr, 0}; freed = true; }
    if (freed) { ++SCRATCH_RELEASES; ++MEM_GEN; CK(lfDeviceSynchronize()); pages::keepCardFree(); }
  };
  std::map<std::string, size_t> tally;     // (the first sample's body's scratch, asked for on its first step)
  for (int i = 0; i < steps; ++i) {
    const double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    const double t = sigma * (1 + gamma);
    // the conditioning, once every sample's last body is behind it (they read what it writes, and the level)
    if (i > 0) for (int k = 1; k < K; ++k) CK(cudaStreamWaitEvent(mainS, sampleLane(k).body, 0));
    setLevel(d, (float)t);
    if (i == 0) denoiseAtLevel(d, nullptr, nullptr, false, 1); else captured(gC, 1, nullptr, nullptr);
    CK(cudaEventRecord(evC, mainS));
    for (int k = 0; k < K; ++k) {
      Walk& v = w[k];
      SampleLane& L = sampleLane(k);
      STREAM = L.s; H = L.h; SCRATCH_NS = NS[k];
      if (k > 0) CK(cudaStreamWaitEvent(L.s, evC, 0));
      if (i == 0 && k > 0) CK(cudaStreamWaitEvent(L.s, sampleLane(k - 1).body, 0));   // (the eager first step: in turn)
      if (i == 0) {
        v.dx = scratch<float>("samp.dx", (size_t)A * 3); v.dd = scratch<float>("samp.dd", (size_t)A * 3);
        if (k > 0) {     // (graph capture needs it; the size cuBLAS chooses its kernels by, as H's)
          void* ws = scratch<char>("samp.cublas", (size_t)64 << 20);
          CB(cublasSetWorkspace(L.h, ws, (size_t)64 << 20));
          cublasMath_t mode; CB(cublasGetMathMode(mainH, &mode)); CB(cublasSetMathMode(L.h, mode));
        }
      }
      // centre, a uniform random rotation (a normalised Gaussian quaternion), a N(0, 1) translation - sample()'s
      double tot = 0, c[3] = {0, 0, 0};
      for (int a = 0; a < A; ++a) { tot += mask[a]; for (int e = 0; e < 3; ++e) c[e] += mask[a] * v.x[a * 3 + e]; }
      for (int e = 0; e < 3; ++e) c[e] /= std::max(tot, 1.0);
      for (int a = 0; a < A; ++a) {
        double p[3] = {v.x[a * 3] - c[0], v.x[a * 3 + 1] - c[1], v.x[a * 3 + 2] - c[2]};
        for (int e = 0; e < 3; ++e)
          v.x[a * 3 + e] = (float)(p[0] * v.R[0 * 3 + e] + p[1] * v.R[1 * 3 + e] + p[2] * v.R[2 * 3 + e] + v.sh[e]) + v.noise[a * 3 + e];
      }
      CK(cudaMemcpyAsync(v.dx, v.x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
      if (i == 0) {
        if (k == 0) SCRATCH_TALLY = &tally;
        denoiseAtLevel(d, v.dx, v.dd, false, 2);
        SCRATCH_TALLY = nullptr;
      } else captured(gB[k], 2, v.dx, v.dd);
      CK(cudaEventRecord(L.body, STREAM));
      CK(cudaMemcpyAsync(v.back, v.dd, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaEventRecord(L.back, STREAM));
      if (i == 0 && k == 0) {
        // room for the other samples' bodies' scratch (private: never a shared slot) beside this one's? If not, in turn
        size_t one = (size_t)64 << 20, freeB = 0, totalB = 0;
        for (auto& [name, bytes] : tally) one += bytes;
        deviceMemInfo(&freeB, &totalB);
        // as many lanes as the card holds beside this one, a twentieth of it to spare; fewer than K: the samples in waves
        // of that many (a card with room for no second lane: one after another)
        const size_t spare = totalB / 20;
        int lanes = 1 + (int)std::min<size_t>(K - 1, freeB > spare ? (freeB - spare) / one : 0);
#ifdef LF_EF2_TEST_LANES
        lanes = std::min(lanes, LF_EF2_TEST_LANES);     // (a test build's small card: build.sh ef2 --define=LF_EF2_TEST_LANES=2)
#endif
        if (lanes < K) { done(); return lanes > 1 ? inWaves(lanes) : inTurn(); }
      }
    }
    STREAM = mainS; H = mainH; SCRATCH_NS = nullptr;
    // each sample's next draws, alignment and update (sample()'s) while the later samples' bodies run
    for (int k = 0; k < K; ++k) {
      Walk& v = w[k];
      if (i + 1 < steps) drawStep(v, i + 1);
      CK(cudaEventSynchronize(sampleLane(k).back));
      memcpy(v.xd.data(), v.back, (size_t)A * 12);
      rigidAlign(v.x, v.xd, mask, A);
      // (Euler's x + f (x - d) is the exponential step's r^S x + (1 - r^S) d at f = r^S - 1)
      double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
      for (int e = 0; e < A * 3; ++e) v.x[e] = (float)(v.x[e] + f * (v.x[e] - v.xd[e]));
    }
  }
  done();
  if (stepsRun) *stepsRun = steps;
  std::vector<std::vector<float>> out;
  for (auto& v : w) out.push_back(std::move(v.x));
  return out;
}

// the page's records (pdb.template, from export_input.mjs) with these coordinates
inline void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
                     const std::vector<float>* bfactor = nullptr) {
  std::ifstream in(templatePath);
  if (!in) lfFailJob("no " + templatePath + " (cpp/featurise/ef2-featurise writes it)");
  FILE* f = openOut(out, "w");
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      if (atom < 0 || (size_t)atom * 3 + 2 >= x.size() || (bfactor && (size_t)atom >= bfactor->size())) {
        fclose(f);
        lfFailJob("pdb.template atom index " + std::to_string(atom) + " out of range (" + std::to_string(x.size() / 3) + ")");
      }
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[(size_t)atom * 3], x[(size_t)atom * 3 + 1],
               x[(size_t)atom * 3 + 2], bfactor ? (*bfactor)[(size_t)atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  closeOut(f, out);
}


#include "../../cpp/structure.h"

// Use full chain and component identities for mmCIF; PDB keeps its legacy layout.
inline void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                           const std::vector<float>& bfactor, int tokens) {
  if (!cifPath(out)) { writePdb(dir + "/pdb.template", out, x, &bfactor); return; }
  std::ifstream in(dir + "/pdb.template");
  if (!in) throw std::runtime_error("Missing " + dir + "/pdb.template");
  std::vector<float> slots;
  auto atoms = pdbAtoms(in, &slots);
  std::vector<int> a2t(x.size() / 3), asym(tokens), molecule(tokens);
  CK(cudaMemcpy(a2t.data(), Idev("atom_to_token"), a2t.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(asym.data(), Idev("asym_id"), tokens * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(molecule.data(), Idev("mol_type"), tokens * sizeof(int), cudaMemcpyDeviceToHost));
  std::ifstream cf(dir + "/components.txt");
  std::map<int, std::string> components;
  for (int from, count; cf >> from >> count;) {
    std::string code; cf >> code;
    for (int k = 0; k < count; ++k) components[from + k] = code;
  }
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto& a = atoms[i];
    a.slot = (size_t)std::lround(slots[i * 3]) * 1000 + (size_t)std::lround(slots[i * 3 + 1]);
    int token = a2t.at(a.slot);
    a.chain = chainLabel(asym.at(token) + 1);
    // pdb.template already carries authored residue IDs. Positional features
    // may use a separate topology-derived map and must not rename output atoms.
    a.molecule = molecule.at(token) + 1;
    if (components.count(token)) a.comp = components.at(token);
  }
  try { writeCif(out, x, bfactor.data(), atoms, pdbLinks(dir + "/pdb.template")); }   // (a file it cannot write: named, and the job ends - #6)
  catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
}
