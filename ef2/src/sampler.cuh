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
#include "host_once.h"
#include "../../af3/src/kshard.h"
#include "../../af3/src/pdb_template_index.h"
#include <cfenv>
#include <climits>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <random>
#include <thread>
#include "diffusion.cuh"
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8 && defined(LF_TEST_DN8_OVF) && LF_TEST_DN8_OVF
#include <cstdlib>
#endif

// geometric, exponential, churn: the discretisation options af3/src/sampler.cuh's DiffusionOptions has (after
// Blitz) - the levels evenly spaced in log sigma (the zero and max_sigma's cap kept), the step
// x = r^S x_noisy + (1 - r^S) d with r = sigma' / t in place of Euler's, and the noise injection off. The defaults
// are biohub's own sampler. 200 scheduled steps is what biohub's own fold() runs (esm 3.5.0's
// ESMFold2Processor.fold: num_sampling_steps=200, the 256 cap kept - 134 run); the checkpoint's
// inference_num_steps (14, 10 run) is only model.forward's default when called bare
struct SamplerSettings { int steps = 200; double sMax = 160, sMin = 4e-4, p = 8, maxSigma = 256, gamma0 = 0.605,
                         gammaMin = 1.107, noiseScale = 0.901, stepScale = 1.638;
                         bool geometric = false, exponential = false, dpm2m = false, churn = true; };
// a discretisation flag read into s (--schedule=karras|geometric, --update=euler|exponential|dpm2m, --no-churn): 1 taken, 0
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
  if (value("--schedule=", "karras", "geometric", s.geometric)) return bad ? -1 : 1;
  if (!strncmp(f, "--update=", 9)) {
    const char* v = f + 9;
    if (!strcmp(v, "euler")) { s.exponential = false; s.dpm2m = false; return 1; }
    if (!strcmp(v, "exponential")) { s.exponential = true; s.dpm2m = false; return 1; }
    if (!strcmp(v, "dpm2m")) { s.exponential = true; s.dpm2m = true; return 1; }
    fprintf(stderr, "--update= takes euler, exponential or dpm2m, not %s\n", v);
    return -1;
  }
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

#include "../../af3/src/rigid_part.cuh"   // rigidAlign, shared with boltz2's sampler
#include "../../af3/src/rigidpolar.cuh"   // rigidAlignPolarK: a sample a block

// A sampler step's update on the device (the host's arithmetic, float64): the masked centroid out, the step's rotation, shift and noise in
struct StepFrame { double R[9], sh[3]; };
struct StepMeta { float level[4]; double f; };
__global__ void __launch_bounds__(256) samplerPreBatchMetaK(float* __restrict__ xAll, const float* __restrict__ mask,
                                                            const float* __restrict__ noiseAll, const StepFrame* __restrict__ frames,
                                                            const StepMeta* __restrict__ meta, float* __restrict__ dLevel, int A)
#if LF_OWN(0)
{
  __shared__ double red[8][4];
  __shared__ double cen[3];
  const int s = (int)blockIdx.x;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  if (s == 0 && tx < 4) dLevel[tx] = meta->level[tx];
  float* x = xAll + (size_t)s * A * 3;
  const float* noise = noiseAll + (size_t)s * A * 3;
  const StepFrame f = frames[s];
  double tot = 0, c0 = 0, c1 = 0, c2 = 0;
  for (int a = tx; a < A; a += 256) { const double m = mask[a]; tot += m; c0 += m * x[a * 3]; c1 += m * x[a * 3 + 1]; c2 += m * x[a * 3 + 2]; }
  for (int o = 16; o; o >>= 1) {
    tot += __shfl_xor_sync(~0u, tot, o); c0 += __shfl_xor_sync(~0u, c0, o); c1 += __shfl_xor_sync(~0u, c1, o); c2 += __shfl_xor_sync(~0u, c2, o);
  }
  if (lane == 0) { red[warp][0] = tot; red[warp][1] = c0; red[warp][2] = c1; red[warp][3] = c2; }
  __syncthreads();
  if (tx == 0) {
    double t = 0, s0 = 0, s1 = 0, s2 = 0;
    for (int k = 0; k < 8; ++k) { t += red[k][0]; s0 += red[k][1]; s1 += red[k][2]; s2 += red[k][3]; }
    if (t < 1.0) t = 1.0;
    cen[0] = s0 / t; cen[1] = s1 / t; cen[2] = s2 / t;
  }
  __syncthreads();
  const double c[3] = {cen[0], cen[1], cen[2]};
  for (int a = tx; a < A; a += 256) {
    const double p0 = x[a * 3] - c[0], p1 = x[a * 3 + 1] - c[1], p2 = x[a * 3 + 2] - c[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) x[a * 3 + k] = (float)(p0 * f.R[k] + p1 * f.R[3 + k] + p2 * f.R[6 + k] + f.sh[k]) + noise[a * 3 + k];
  }
}
#else
;
#endif
__global__ void samplerEulerMetaK(float* __restrict__ x, const float* __restrict__ d, const StepMeta* __restrict__ meta, int n)
#if LF_OWN(0)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) {
    const double f = meta->f;
    x[k] = (float)(x[k] + f * (x[k] - d[k]));
  }
}
#else
;
#endif
// Second-order SE(3)-aligned DPM-Solver++(2M) update (Lu et al., Algorithm 2):
// r0 = prevH / curH, halfR = 1 / (2 * r0) = curH / (2 * prevH),
// dTilde = (1 + halfR) * d - halfR * dPrev, x += f * (x - dTilde), then dPrev <- d.
// dPrev must already be rigidly aligned onto d.
__global__ void samplerDpm2mMetaK(float* __restrict__ x, const float* __restrict__ d, float* __restrict__ dPrev,
                                  const StepMeta* __restrict__ meta, double halfR, int n)
#if LF_OWN(0)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) {
    const double f = meta->f;
    const double dk = d[k];
    const double dTilde = (1.0 + halfR) * dk - halfR * dPrev[k];
    x[k] = (float)(x[k] + f * (x[k] - dTilde));
    dPrev[k] = (float)dk;
  }
}
#else
;
#endif
// the whole sampler; returns the final coordinates [A, 3] on the host
// what a sampler step's prediction is handed to (ef2.cu's --frames): the denoised positions on the device
// On a failed sample, drain its copies while the host vectors are still alive.
// Successful samples already synchronized and retain the checked destroy.
struct SampleGraphGuard {
  cudaGraphExec_t& graph;
  cudaStream_t stream;
  bool finished = false;
  void drop() {
    if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear(); }
  }
  void finish() {
    drop();
    finished = true;
  }
  ~SampleGraphGuard() noexcept {
    if (!finished) {
      (void)cudaStreamSynchronize(stream);
      if (graph) { (void)cudaGraphExecDestroy(graph); graph = nullptr; SLOT_CAPTURED.clear(); }
    }
  }
};

inline std::function<void(const float*, int, int)> FRAME_HOOK;
LF_ONCE_EF2H std::vector<float> sample(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int* stepsRun = nullptr)
#if LF_BODY_EF2H
{
  int A = d.A;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0, 1);
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  std::vector<float> x(A * 3), xd(A * 3), xdPrev(s.dpm2m ? A * 3 : 0), noise(A * 3), nextNoise(A * 3);
  bool hasPrev = false;
  double prevH = 0.0;
  for (auto& v : x) v = (float)(sched[0] * N(rng));
  float* dx = scratch<float>("samp.dx", (size_t)A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)A * 3);
  int steps = (int)sched.size() - 1;
  cudaGraphExec_t graph = nullptr;
  bool graphRefused = false;
  SampleGraphGuard graphGuard{graph, STREAM};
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
    if (i == 0 || ef2MultiSplit() || graphRefused) denoiseAtLevel(d, dx, dd);
    else {
      if (!graph) {
        const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        const char* const prevScribble = SCRIBBLE_LAST;
#endif
        cudaGraph_t g = lfCaptureJobGraph(STREAM, [&] { denoiseAtLevel(d, dx, dd); });
        if (!lfInstantiateGraphOrRefuse(&graph, g, STREAM, true)) {
          graphRefused = true;
          SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
          SCRIBBLE_LAST = prevScribble;
#endif
          denoiseAtLevel(d, dx, dd);
        } else {
          CK(cudaGraphLaunch(graph, STREAM));
        }
      } else {
        CK(cudaGraphLaunch(graph, STREAM));
      }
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
    if (s.dpm2m) {
      const double curH = (next > 0 && t > 0) ? -log(next / t) : 0.0;
      if (hasPrev && next > 0 && curH > 1e-12 && prevH > 1e-12 && gamma == 0.0) {
        rigidAlign(xdPrev, xd, mask, A);
        const double r0 = prevH / curH;
        const double halfR = 0.5 / r0;
        for (int k = 0; k < A * 3; ++k) {
          const double dk = xd[k];
          const double dTilde = (1.0 + halfR) * dk - halfR * xdPrev[k];
          x[k] = (float)(x[k] + f * (x[k] - dTilde));
          xdPrev[k] = (float)dk;
        }
      } else {
        for (int k = 0; k < A * 3; ++k) x[k] = (float)(x[k] + f * (x[k] - xd[k]));
        if (next > 0) xdPrev = xd;
      }
      prevH = curH;
      hasPrev = (next > 0 && curH > 1e-12 && gamma == 0.0);
    } else {
      for (int k = 0; k < A * 3; ++k) x[k] = (float)(x[k] + f * (x[k] - xd[k]));
    }
  }
  graphGuard.finish();
  if (stepsRun) *stepsRun = steps;
  return x;
}
#else
;
#endif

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
LF_ONCE_EF2H std::vector<std::vector<float>> sampleMany(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds,
                                                  int* stepsRun = nullptr)
#if LF_BODY_EF2H
{
  const int K = (int)seeds.size(), A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  auto inTurn = [&] {
    std::vector<std::vector<float>> out;
    for (int k = 0; k < K; ++k) out.push_back(sample(d, s, seeds[k], k == 0 ? stepsRun : nullptr));
    return out;
  };
  static const char* NS[8] = {nullptr, "@s1", "@s2", "@s3", "@s4", "@s5", "@s6", "@s7"};
  if (!LF_EF2_SAMPLES_TOGETHER || K == 1 || FRAME_HOOK || ef2MultiSplit() || steps <= 0) return inTurn();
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
    std::vector<float> x, xd, xdPrev, noise; double R[9], sh[3]; bool hasPrev = false; double prevH = 0.0;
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
  const size_t needPinned = (size_t)K * A * 3;
  if (needPinned > pinnedN) {
    if (pinned) { float* old = pinned; pinned = nullptr; pinnedN = 0; CK(cudaFreeHost(old)); }
    CK(cudaMallocHost(&pinned, needPinned * 4));
    pinnedN = needPinned;
  }
  for (int k = 0; k < K; ++k) w[k].back = pinned + (size_t)k * A * 3;
  static cudaEvent_t evC = nullptr;
  if (!evC) CK(cudaEventCreateWithFlags(&evC, cudaEventDisableTiming));
  cudaGraphExec_t gC = nullptr, gB[8] = {};
  bool gCRefused = false, gBRefused[8] = {};
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
  const char *gCEndsIn = nullptr, *gB0EndsIn = nullptr;
  const char **const gCEndsPtr = &gCEndsIn, **const gB0EndsPtr = &gB0EndsIn;
#else
  const char **const gCEndsPtr = nullptr, **const gB0EndsPtr = nullptr;
#endif
  auto captured = [&](cudaGraphExec_t& g, bool& refused, int part, const float* x, float* y,
                      cudaEvent_t waitPrev = nullptr, const char** endsIn = nullptr) {
#if !defined(LF_SCRATCH_PROOF) || LF_SCRATCH_PROOF < 1
    (void)endsIn;
#endif
    auto runEager = [&] {
      if (waitPrev) CK(cudaStreamWaitEvent(STREAM, waitPrev, 0));
      DN_PART = part; denoiseAtLevel(d, x, y); DN_PART = 0;
    };
    if (refused) { runEager(); return; }
    if (!g) {
      const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
      const char* const prevScribble = SCRIBBLE_LAST;
      const char* capEndsIn = nullptr;
#endif
      cudaGraph_t cg = lfCaptureJobGraph(STREAM, [&] {
        DN_PART = part; denoiseAtLevel(d, x, y); DN_PART = 0;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        capEndsIn = SCRIBBLE_LAST;
#endif
      });
      if (!lfInstantiateGraphOrRefuse(&g, cg, STREAM, true)) {
        refused = true;
        SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        SCRIBBLE_LAST = prevScribble;
#endif
        runEager();
        return;
      }
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
      if (endsIn) *endsIn = capEndsIn;
#endif
    }
    CK(cudaGraphLaunch(g, STREAM));
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
    if (endsIn && *endsIn) SCRIBBLE_LAST = *endsIn;
#endif
  };
  std::map<std::string, size_t> tally;     // first sample's eager scratch sizes
  const char* const mainNs = SCRATCH_NS;
  auto* const mainTally = SCRATCH_TALLY;
  const int mainPart = DN_PART;
  bool closed = false;
  auto closeLanes = [&] {
    if (closed) return;
    closed = true;
    STREAM = mainS; H = mainH; SCRATCH_NS = mainNs; SCRATCH_TALLY = mainTally; DN_PART = mainPart;
    CK(lfDeviceSynchronize());
    if (gC) { CK(cudaGraphExecDestroy(gC)); gC = nullptr; }
    for (auto& g : gB) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
    SLOT_CAPTURED.clear();
  };
  // Close before entering a smaller wave. On a throw close while w and tally
  // are alive, leaving scratch release to the failed job's outer cleanup.
  struct LaneGuard {
    decltype(closeLanes)& close;
    ~LaneGuard() noexcept { close(); }
  } laneGuard{closeLanes};
  auto done = [&] {
    closeLanes();
    bool freed = false;     // (the other samples' scratch given back: the stages after the sampler have the card main gave them)
    for (auto& [name, slot] : SCRATCH)
      if (slot.first && name.find("@s") != std::string::npos) { scratchFree(slot.first); slot = {nullptr, 0}; freed = true; }
    if (freed) { ++SCRATCH_RELEASES; ++MEM_GEN; CK(lfDeviceSynchronize()); pages::keepCardFree(); }
  };

  for (int i = 0; i < steps; ++i) {
    const double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    const double t = sigma * (1 + gamma);
    // the conditioning, once every sample's last body is behind it (they read what it writes, and the level)
    if (i > 0) for (int k = 1; k < K; ++k) CK(cudaStreamWaitEvent(mainS, sampleLane(k).body, 0));
    setLevel(d, (float)t);
    if (i == 0) { DN_PART = 1; denoiseAtLevel(d, nullptr, nullptr); DN_PART = 0; } else captured(gC, gCRefused, 1, nullptr, nullptr, nullptr, gCEndsPtr);
    CK(cudaEventRecord(evC, mainS));
    for (int k = 0; k < K; ++k) {
      Walk& v = w[k];
      SampleLane& L = sampleLane(k);
      STREAM = L.s; H = L.h; SCRATCH_NS = NS[k];
      if (k > 0) CK(cudaStreamWaitEvent(L.s, evC, 0));
      // Step 0 runs fully in turn. For i >= 1, ordering around refused lanes is pairwise (so (T,F,F,T) is not transitive across lane 1/2; safe because k >= 1 are scratch-private).
      if (k > 0 && (i == 0 || (gBRefused[k - 1] && !gBRefused[k]))) CK(cudaStreamWaitEvent(L.s, sampleLane(k - 1).body, 0));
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
        DN_PART = 2; denoiseAtLevel(d, v.dx, v.dd); DN_PART = 0;
        SCRATCH_TALLY = nullptr;
      } else captured(gB[k], gBRefused[k], 2, v.dx, v.dd, k > 0 ? sampleLane(k - 1).body : nullptr, k == 0 ? gB0EndsPtr : nullptr);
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
      if (s.dpm2m) {
        const double curH = (next > 0 && t > 0) ? -log(next / t) : 0.0;
        if (v.hasPrev && next > 0 && curH > 1e-12 && v.prevH > 1e-12 && gamma == 0.0) {
          rigidAlign(v.xdPrev, v.xd, mask, A);
          const double r0 = v.prevH / curH;
          const double halfR = 0.5 / r0;
          for (int e = 0; e < A * 3; ++e) {
            const double dk = v.xd[e];
            const double dTilde = (1.0 + halfR) * dk - halfR * v.xdPrev[e];
            v.x[e] = (float)(v.x[e] + f * (v.x[e] - dTilde));
            v.xdPrev[e] = (float)dk;
          }
        } else {
          for (int e = 0; e < A * 3; ++e) v.x[e] = (float)(v.x[e] + f * (v.x[e] - v.xd[e]));
          if (next > 0) v.xdPrev = v.xd;
        }
        v.prevH = curH;
        v.hasPrev = (next > 0 && curH > 1e-12 && gamma == 0.0);
      } else {
        for (int e = 0; e < A * 3; ++e) v.x[e] = (float)(v.x[e] + f * (v.x[e] - v.xd[e]));
      }
    }
  }
  done();
  if (stepsRun) *stepsRun = steps;
  std::vector<std::vector<float>> out;
  for (auto& v : w) out.push_back(std::move(v.x));
  return out;
}
#else
;
#endif



// The samples of one trunk as ONE BATCH, one sample included (WARP's sampleBatch, opus-55-opt-h100 21e9e65c): a step's conditioning
// once, then every kernel over all the samples' atoms and tokens - where sampleMany launches each kernel once a sample. Each sample
// draws what it would alone, from its own generator. The centring, the alignment and the step run on the device (sample()'s on the
// host, in float64, a round trip a step), so the atoms are sampleMany's to rounding, and across batch sizes to cuBLAS's choice of
// kernel by row count. On an A100, ESMFold2-Fast at 200 / 400 / 600 / 1,000 tokens: one sample 219 -> 176, 340 -> 254, 472 -> 322,
// 693 -> 471 ms; five 549 -> 342, 970 -> 643, 1,471 -> 863, 2,479 -> 1,510. A card without room for the batch, --f32, --frames and
// a split fold walk them with sampleMany.
#ifndef LF_EF2_SAMPLES_BATCHED
#define LF_EF2_SAMPLES_BATCHED 1       // (build.sh ef2 --define=LF_EF2_SAMPLES_BATCHED=0: sampleMany alone)
#endif

// Keep at most two pages of large host schedules. A page contains every
// sample's frame and noise for consecutive steps. The launch thread waits
// for the page's last H2D copy before letting any RNG worker refill it.
// Small schedules use one slot per step and need no CUDA events.
struct SampleNoisePages {
  static constexpr size_t budget = size_t{64} << 20;
  const int page, slots;
  int writable;
  std::mutex mu;
  std::condition_variable cv;
  cudaEvent_t copied[2]{};

  // Leave room for the initial coordinates in their own slot. Even one
  // very large step needs two working slots to overlap generation and DMA.
  SampleNoisePages(int steps, size_t stepBytes)
      : page(std::max(1, ((int)(budget / stepBytes) - 1) / 2)),
        slots(std::min(steps, 2 * page)), writable(slots) {
    if (steps > slots) for (auto& ev : copied)
      CK(cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming));
  }
  ~SampleNoisePages() {
    for (auto ev : copied) if (ev) (void)cudaEventDestroy(ev);
  }
  int slot(int i) const { return i < slots ? i : i % slots; }

  bool waitForSpace(int i) {
    if (i < slots || i % page) return true;
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return writable < 0 || i < writable; });
    return writable >= 0;
  }
  void cancel() {
    if (!copied[0]) return;
    { std::lock_guard<std::mutex> lock(mu); writable = -1; }
    cv.notify_all();
  }
  void allowRefill(int i) {
    if (i < slots || i % page) return;
    CK(cudaEventSynchronize(copied[(i / page) & 1]));
    { std::lock_guard<std::mutex> lock(mu); writable = i + page; }
    cv.notify_all();
  }
  void afterCopies(int i, cudaStream_t stream) {
    if (copied[0] && (i + 1) % page == 0)
      CK(cudaEventRecord(copied[(i / page) & 1], stream));
  }
};

LF_ONCE_EF2H std::vector<std::vector<float>> sampleBatch(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds, int* stepsRun = nullptr, bool allowDn8 = true)
#if LF_BODY_EF2H
{
  const int S = (int)seeds.size();
  if (!S) return {};
  if (S > 5) {            // (the attention kernels take five rows of samples at most)
    std::vector<std::vector<float>> out;
    for (int k0 = 0; k0 < S; k0 += 5) {
      std::vector<uint64_t> wave(seeds.begin() + k0, seeds.begin() + std::min(S, k0 + 5));
      for (auto& x : sampleBatch(d, s, wave, k0 == 0 ? stepsRun : nullptr, allowDn8)) out.push_back(std::move(x));
    }
    return out;
  }
  const int A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  // Estimate extra device scratch for S samples before allocating the batch.
  const size_t estBytes = (size_t)S * ((size_t)A * 192 + (size_t)d.T * 64 * 1024);
  if (!LF_EF2_SAMPLES_BATCHED || !FAST || !d.flashBias || FRAME_HOOK || ef2MultiSplit() || steps <= 0 || !roomFor(estBytes))
    return sampleMany(d, s, seeds, stepsRun);
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8 && defined(LF_TEST_DN8_OVF) && LF_TEST_DN8_OVF
  auto testDn8Ovf = []() {
    const char* v = std::getenv("LF_TEST_DN8_OVF");
    return v && v[0] && v[0] != '0';
  };
#endif
  for (bool tryDn8 = allowDn8; ; tryDn8 = false) {
    bool dn8Ovf = false;
    std::vector<float> flat;
    {
      SampleNoisePages pages(steps, (size_t)S * ((size_t)A * 3 * sizeof(float) + sizeof(StepFrame)));
      // One high-water mark across jobs, even when the largest noise and frame
      // arrays would have come from different batches. Frames need double alignment.
      static LF_TLS char* storage = nullptr; static LF_TLS size_t capacity = 0;
      const size_t noiseBytes = (size_t)(pages.slots + 1) * S * A * 3 * sizeof(float);
      const size_t align = std::max(alignof(StepFrame), alignof(StepMeta));
      const size_t framesAt = (noiseBytes + align - 1) / align * align;
      const size_t metaAt = (framesAt + (size_t)pages.slots * S * sizeof(StepFrame) + align - 1) / align * align;
      const size_t need = metaAt + (size_t)steps * sizeof(StepMeta);
      if (need > capacity) {
        if (storage) { char* old = storage; storage = nullptr; capacity = 0; CK(cudaFreeHost(old)); }
        CK(cudaMallocHost(&storage, need));
        capacity = need;
      }
      float* pinned = reinterpret_cast<float*>(storage);
      StepFrame* pinnedFr = reinterpret_cast<StepFrame*>(storage + framesAt);
      StepMeta* pinnedMeta = reinterpret_cast<StepMeta*>(storage + metaAt);
      for (int i = 0; i < steps; ++i) {
        double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
        double t = sigma * (1 + gamma);
        NoiseLevel lv = noiseLevel((float)t, d.sigma);
        for (int j = 0; j < 4; ++j) pinnedMeta[i].level[j] = lv.v[j];
        pinnedMeta[i].f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
      }

      // Parallel per-sample RNG workers produce each step's frame + noise ahead of the GPU queue
      std::vector<std::atomic<int>> ready(S);
      for (int k = 0; k < S; ++k) ready[k].store(0, std::memory_order_relaxed);
      std::vector<std::thread> workers;
      workers.reserve(S);
      float* initX = pinned + (size_t)pages.slots * S * A * 3;
      // (joined on the way out too: a thread that cannot be started, or a step that throws, must not end the server)
      struct Join {
        std::vector<std::thread>& w;
        SampleNoisePages& pages;
        ~Join() {
          pages.cancel();    // an interrupted launch can leave producers waiting for a future page
          for (auto& th : w) if (th.joinable()) th.join();
        }
      } joinWorkers{workers, pages};
      for (int k = 0; k < S; ++k) {
        workers.emplace_back([&, k, noise = pinned, frames = pinnedFr] {
          std::mt19937_64 rng(seeds[k]);
          std::normal_distribution<double> N(0, 1);
          float* x0 = initX + (size_t)k * A * 3;
          for (int a = 0; a < A * 3; ++a) x0[a] = (float)(sched[0] * N(rng));
          ready[k].store(1, std::memory_order_release);
          for (int i = 0; i < steps; ++i) {
            if (!pages.waitForSpace(i)) return;
            const int slot = pages.slot(i);
            double sig = sched[i], nxt = sched[i + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
            double q[4]; for (auto& v : q) v = N(rng);
            double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
            StepFrame& fr = frames[(size_t)slot * S + k];
            fr.R[0] = 1 - 2 * (qj * qj + qk * qk); fr.R[1] = 2 * (qi * qj - qk * qr); fr.R[2] = 2 * (qi * qk + qj * qr);
            fr.R[3] = 2 * (qi * qj + qk * qr);     fr.R[4] = 1 - 2 * (qi * qi + qk * qk); fr.R[5] = 2 * (qj * qk - qi * qr);
            fr.R[6] = 2 * (qi * qk - qj * qr);     fr.R[7] = 2 * (qj * qk + qi * qr);     fr.R[8] = 1 - 2 * (qi * qi + qj * qj);
            fr.sh[0] = N(rng); fr.sh[1] = N(rng); fr.sh[2] = N(rng);
            double t = sig * (1 + gam);
            double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
            float* ns = noise + ((size_t)slot * S + k) * A * 3;
            for (int a = 0; a < A * 3; ++a) ns[a] = (float)(eps * N(rng));
            ready[k].store(i + 2, std::memory_order_release);
          }
        });
      }
      auto waitReady = [&](int target) {
        for (int k = 0; k < S; ++k)
          while (ready[k].load(std::memory_order_acquire) < target) std::this_thread::yield();
      };

      float* dx = scratch<float>("samp.dx", (size_t)S * A * 3);
      float* dd = scratch<float>("samp.dd", (size_t)S * A * 3);
      float* ddPrev = s.dpm2m ? scratch<float>("samp.ddPrev", (size_t)S * A * 3) : nullptr;
      bool hasPrev = false;
      double prevH = 0.0;
      float* dn = scratch<float>("samp.noise", (size_t)S * A * 3);
      StepFrame* dfr = scratch<StepFrame>("samp.frames", (size_t)S);
      StepMeta* dMeta = scratch<StepMeta>("samp.meta", 1);
      waitReady(1);
      CK(cudaMemcpyAsync(dx, initX, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
      cudaGraphExec_t graph = nullptr;
      bool graphRefused = false;
      SampleGraphGuard graphGuard{graph, STREAM};
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
      bool useDn8 = false;
      if (tryDn8) {
        struct RestoreGemm16 { bool was = GEMM16; ~RestoreGemm16() { GEMM16 = was; } } restoreGemm16;
        GEMM16 = FAST;
        const size_t dn8Bytes = (size_t)d.T * S * 4096 + ef2dn8Host::coldPackBytes();
        useDn8 = ef2dn8Host::eligible(d.Ct, d.T * S, gHalf(d), ef2Dn8Sharded(d.T), estBytes + dn8Bytes);
      }
      bool inHi = false;
      bool dn8SawHi = false;
      if (useDn8) ef2dn8Host::resetOvf();
#else
      (void)tryDn8;
#endif
      for (int i = 0; i < steps; ++i) {
        double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
        pages.allowRefill(i);
        const int slot = pages.slot(i);
        waitReady(i + 2);
        CK(cudaMemcpyAsync(dn, pinned + (size_t)slot * S * A * 3, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
        CK(cudaMemcpyAsync(dfr, pinnedFr + (size_t)slot * S, (size_t)S * sizeof(StepFrame), cudaMemcpyHostToDevice, STREAM));
        CK(cudaMemcpyAsync(dMeta, pinnedMeta + i, sizeof(StepMeta), cudaMemcpyHostToDevice, STREAM));
        pages.afterCopies(i, STREAM);
        double t = sigma * (1 + gamma);
        bool epochFirst = (i == 0);
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
        const bool wantHi = useDn8 && ef2dn8Host::wantHi(gamma, t);
        if (wantHi != inHi) {
          if (i > 0) {
            CK(cudaStreamSynchronize(STREAM));
            graphGuard.drop();
            graphRefused = false;
            if (inHi && !wantHi) {
              uint32_t ovf = ef2dn8Host::readOvf();
#if defined(LF_TEST_DN8_OVF) && LF_TEST_DN8_OVF
              if (testDn8Ovf()) ovf = 1u;
#endif
              if (ovf) { dn8Ovf = true; break; }
            }
          }
          inHi = wantHi;
          epochFirst = true;
        }
        if (inHi) dn8SawHi = true;
        ef2dn8Host::HiGuard hiGuard(inHi);
#endif
        if (!s.dpm2m) {
          auto runStep = [&] {
            samplerPreBatchMetaK<<<(unsigned)S, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, dfr, dMeta, d.level, A);
            denoiseAtLevel(d, dx, dd, false, S);
            rigidAlignPolarK<float, float><<<(unsigned)S, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
            samplerEulerMetaK<<<(unsigned)(((size_t)S * A * 3 + 255) / 256), 256, 0, STREAM>>>(dx, dd, dMeta, S * A * 3);
          };
          if (epochFirst || graphRefused) runStep();
          else {
            if (!graph) {
              const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
              const char* const prevScribble = SCRIBBLE_LAST;
#endif
              cudaGraph_t g = lfCaptureJobGraph(STREAM, runStep);
              if (!lfInstantiateGraphOrRefuse(&graph, g, STREAM, true)) {
                graphRefused = true;
                SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
                SCRIBBLE_LAST = prevScribble;
#endif
                runStep();
              } else {
                CK(cudaGraphLaunch(graph, STREAM));
              }
            } else {
              CK(cudaGraphLaunch(graph, STREAM));
            }
          }
        } else {
          auto runDenoise = [&] {
            samplerPreBatchMetaK<<<(unsigned)S, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, dfr, dMeta, d.level, A);
            denoiseAtLevel(d, dx, dd, false, S);
            rigidAlignPolarK<float, float><<<(unsigned)S, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
          };
          if (epochFirst || graphRefused) runDenoise();
          else {
            if (!graph) {
              const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
              const char* const prevScribble = SCRIBBLE_LAST;
#endif
              cudaGraph_t g = lfCaptureJobGraph(STREAM, runDenoise);
              if (!lfInstantiateGraphOrRefuse(&graph, g, STREAM, true)) {
                graphRefused = true;
                SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
                SCRIBBLE_LAST = prevScribble;
#endif
                runDenoise();
              } else {
                CK(cudaGraphLaunch(graph, STREAM));
              }
            } else {
              CK(cudaGraphLaunch(graph, STREAM));
            }
          }
          const double curH = (next > 0 && t > 0) ? -log(next / t) : 0.0;
          if (hasPrev && next > 0 && curH > 1e-12 && prevH > 1e-12 && gamma == 0.0) {
            rigidAlignPolarK<float, float><<<(unsigned)S, 256, 0, STREAM>>>(ddPrev, dd, d.atoms.ctx.mask, A);
            const double r0 = prevH / curH;
            const double halfR = 0.5 / r0;
            samplerDpm2mMetaK<<<(unsigned)(((size_t)S * A * 3 + 255) / 256), 256, 0, STREAM>>>(dx, dd, ddPrev, dMeta, halfR, S * A * 3);
          } else {
            samplerEulerMetaK<<<(unsigned)(((size_t)S * A * 3 + 255) / 256), 256, 0, STREAM>>>(dx, dd, dMeta, S * A * 3);
            if (next > 0) CK(cudaMemcpyAsync(ddPrev, dd, (size_t)S * A * 12, cudaMemcpyDeviceToDevice, STREAM));
          }
          prevH = curH;
          hasPrev = (next > 0 && curH > 1e-12 && gamma == 0.0);
        }
      }
      pages.cancel();
      for (auto& th : workers) if (th.joinable()) th.join();
      if (!dn8Ovf) {
        flat.resize((size_t)S * A * 3);
        CK(cudaMemcpyAsync(flat.data(), dx, (size_t)S * A * 12, cudaMemcpyDeviceToHost, STREAM));
      }
      CK(cudaStreamSynchronize(STREAM));
      graphGuard.finish();
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
      if (useDn8 && dn8SawHi && !dn8Ovf) {
        uint32_t ovf = ef2dn8Host::readOvf();
#if defined(LF_TEST_DN8_OVF) && LF_TEST_DN8_OVF
        if (testDn8Ovf()) ovf = 1u;
#endif
        if (ovf) dn8Ovf = true;
      }
#endif
    }
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
    if (dn8Ovf) {
      std::vector<float>().swap(flat);
      releaseScratch({"tb.dn8x8", "tb.dn8xs", "tb.dn8gh8", "tb.dn8ghs", "dc.dn8x8", "dc.dn8xs"});
      if (tryDn8) {
        fprintf(stderr, "ef2dn8: overflow detected, retrying sample batch in exact FP16\n");
        continue;
      }
    }
#endif
    if (stepsRun) *stepsRun = steps;
    std::vector<std::vector<float>> out(S);
    for (int k = 0; k < S; ++k)
      out[k].assign(flat.begin() + (size_t)k * A * 3, flat.begin() + (size_t)(k + 1) * A * 3);
    return out;
  }
}
#else
;
#endif
struct Ef2PdbTemplateSlot {
  size_t offset;
  int64_t atom;
};

struct Ef2PdbTemplate {
  std::string text;
  std::vector<Ef2PdbTemplateSlot> slots;
  bool loaded = false;
};

LF_ONCE_EF2H bool tryLoadEf2PdbTemplate(const std::string& templatePath, Ef2PdbTemplate& t, std::string& err)
#if LF_BODY_EF2H
{
  t = Ef2PdbTemplate{};
  std::ifstream in(templatePath);
  if (!in) { err = "no " + templatePath + " (cpp/featurise/ef2-featurise writes it)"; return false; }
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) {
      const size_t len = (!line.empty() && line.back() == '\r') ? line.size() - 1 : line.size();
      if (len < 66) { err = "pdb.template has truncated ATOM/HETATM record"; return false; }
      int64_t atom;
      if (!lfpdb::templateAtomIndex(line, atom)) {
        err = "pdb.template has non-finite or out-of-range atom index";
        return false;
      }
      t.slots.push_back({t.text.size() + 30, atom});
    }
    t.text.append(line);
    t.text.push_back('\n');
  }
  if (in.bad()) { err = "error reading " + templatePath; return false; }
  t.loaded = true;
  return true;
}
#else
;
#endif

inline Ef2PdbTemplate loadEf2PdbTemplate(const std::string& templatePath) {
  Ef2PdbTemplate t;
  std::string err;
  if (!tryLoadEf2PdbTemplate(templatePath, t, err)) lfFailJob(err);
  return t;
}

// Fast printf-exact fixed-width formatter (%8.3f or %6.2f): falls back to snprintf near half-way ties,
// for non-finite values, or when the formatted width exceeds `width`.
inline bool formatEf2FixedInPlace(char* dst, double v, int width, int digits, double scale, double maxAbs) noexcept {
  if (!std::isfinite(v)) return false;
  const bool neg = std::signbit(v);
  const double a = std::fabs(v);
  if (a >= maxAbs) return false;
  const double scaled = a * scale;
  const double fl = std::floor(scaled);
  const double rem = scaled - fl;
  if (std::fabs(rem - 0.5) <= 1e-5) return false;
  int64_t val = (int64_t)fl + (rem >= 0.5 ? 1 : 0);
  char tmp[16];
  int n = 0;
  for (int d = 0; d < digits; ++d) {
    tmp[n++] = (char)('0' + (val % 10));
    val /= 10;
  }
  tmp[n++] = '.';
  do {
    tmp[n++] = (char)('0' + (val % 10));
    val /= 10;
  } while (val > 0);
  if (neg) tmp[n++] = '-';
  if (n > width) return false;
  const int pad = width - n;
  for (int i = 0; i < pad; ++i) dst[i] = ' ';
  for (int i = 0; i < n; ++i) dst[pad + i] = tmp[n - 1 - i];
  return true;
}

// the template's records (pdb.template, from ef2-featurise / export_input.mjs) with these coordinates
LF_ONCE_EF2H void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
                     const std::vector<float>* bfactor = nullptr, const Ef2PdbTemplate* cached = nullptr)
#if LF_BODY_EF2H
{
  Ef2PdbTemplate owned;
  const Ef2PdbTemplate& tpl = (cached && cached->loaded) ? *cached : (owned = loadEf2PdbTemplate(templatePath));
  const uint64_t nAtoms = x.size() / 3;
  const bool useFast = (std::fegetround() == FE_TONEAREST);
  std::string body = tpl.text;
  char* base = body.data();
  size_t wideAt = tpl.slots.size();
  for (size_t i = 0; i < tpl.slots.size(); ++i) {
    const auto& s = tpl.slots[i];
    if (s.atom < 0 || (uint64_t)s.atom >= nAtoms || (bfactor && (uint64_t)s.atom >= bfactor->size()))
      lfFailJob("pdb.template atom index " + std::to_string(s.atom) + " out of range (" + std::to_string(nAtoms) + ")");
    const size_t idx = (size_t)s.atom * 3;
    const double x0 = x[idx], x1 = x[idx + 1], x2 = x[idx + 2];
    const double bf = bfactor ? (double)(*bfactor)[(size_t)s.atom] : 0.0;
    char* p = base + s.offset;
    if (useFast &&
        formatEf2FixedInPlace(p,      x0, 8, 3, 1000.0, 9999.0) &&
        formatEf2FixedInPlace(p + 8,  x1, 8, 3, 1000.0, 9999.0) &&
        formatEf2FixedInPlace(p + 16, x2, 8, 3, 1000.0, 9999.0) &&
        formatEf2FixedInPlace(p + 30, bf, 6, 2,  100.0,  999.0)) {
      std::memcpy(p + 24, "  1.00", 6);
    } else {
      char coords[256];
      const int n = snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x0, x1, x2, bf);
      if (n < 0 || (size_t)n >= sizeof coords) lfFailJob("PDB coordinate formatting failed");
      if (n == 36) {
        std::memcpy(p, coords, 36);
      } else {
        wideAt = i;
        break;
      }
    }
  }
  if (wideAt < tpl.slots.size()) {
    std::string wide;
    wide.reserve(body.size() + 256);
    size_t pos = tpl.slots[wideAt].offset;
    wide.append(body, 0, pos);
    for (size_t i = wideAt; i < tpl.slots.size(); ++i) {
      const auto& s = tpl.slots[i];
      if (s.atom < 0 || (uint64_t)s.atom >= nAtoms || (bfactor && (uint64_t)s.atom >= bfactor->size()))
        lfFailJob("pdb.template atom index " + std::to_string(s.atom) + " out of range (" + std::to_string(nAtoms) + ")");
      wide.append(tpl.text, pos, s.offset - pos);
      const size_t idx = (size_t)s.atom * 3;
      const double x0 = x[idx], x1 = x[idx + 1], x2 = x[idx + 2];
      const double bf = bfactor ? (double)(*bfactor)[(size_t)s.atom] : 0.0;
      char fast[36];
      if (useFast &&
          formatEf2FixedInPlace(fast,      x0, 8, 3, 1000.0, 9999.0) &&
          formatEf2FixedInPlace(fast + 8,  x1, 8, 3, 1000.0, 9999.0) &&
          formatEf2FixedInPlace(fast + 16, x2, 8, 3, 1000.0, 9999.0) &&
          formatEf2FixedInPlace(fast + 30, bf, 6, 2,  100.0,  999.0)) {
        std::memcpy(fast + 24, "  1.00", 6);
        wide.append(fast, 36);
      } else {
        char coords[256];
        const int n = snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x0, x1, x2, bf);
        if (n < 0 || (size_t)n >= sizeof coords) lfFailJob("PDB coordinate formatting failed");
        wide.append(coords, (size_t)n);
      }
      pos = s.offset + 36;
    }
    wide.append(tpl.text, pos, tpl.text.size() - pos);
    body = std::move(wide);
  }
  FILE* f = openOut(out, "w");
  if (!body.empty()) fwrite(body.data(), 1, body.size(), f);
  closeOut(f, out);
}
#else
;
#endif


#include "../../cpp/structure.h"

// Use full chain and component identities for mmCIF; PDB keeps its legacy layout.
// The features the output files are written from, read off the device once a fold: the writers then run on any thread
struct OutputFeatures {
  std::vector<int> asym, res, mol, a2t; std::vector<float> refPos;
  // (number: the residue numbers the structure file prints. `res` is the MODEL's position, which a job's residueNumbering does not
  // touch: a job numbered from 101 had its structure from 101 and its confidences from 1. Read off pdb.template when dir names it)
  std::vector<int> number;
  OutputFeatures(int T, int A, const std::string& dir = "") : asym(T), res(T), mol(T), a2t(A), refPos((size_t)A * 3) {
    CK(cudaMemcpy(asym.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(res.data(), Idev("residue_index"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mol.data(), Idev("mol_type"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a2t.data(), Idev("atom_to_token"), (size_t)A * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(refPos.data(), W("ref_pos"), (size_t)A * 12, cudaMemcpyDeviceToHost));
    if (dir.empty()) return;
    std::ifstream in(dir + "/pdb.template");
    if (!in) throw std::runtime_error("Missing " + dir + "/pdb.template");
    std::vector<float> slots;
    const auto atoms = pdbAtoms(in, &slots);
    number.assign(T, INT_MIN);
    for (size_t i = 0; i < atoms.size(); ++i) {
      const size_t slot = (size_t)std::lround(slots[i * 3]) * 1000 + (size_t)std::lround(slots[i * 3 + 1]);
      int& n = number.at(a2t.at(slot));
      if (n == INT_MIN) n = atoms[i].seq;
    }
    for (int t = 0; t < T; ++t)
      if (number[t] == INT_MIN) throw std::runtime_error("token " + std::to_string(t) + " has no atom in pdb.template");
  }
};
LF_ONCE_EF2H std::vector<ScoreAtom> structureAtoms(const std::string& dir, const OutputFeatures& ft)
#if LF_BODY_EF2H
{
  std::ifstream in(dir + "/pdb.template");
  if (!in) throw std::runtime_error("Missing " + dir + "/pdb.template");
  std::vector<float> slots;
  auto atoms = pdbAtoms(in, &slots);
  std::ifstream cf(dir + "/components.txt");
  std::map<int, std::string> components;
  for (int from, count; cf >> from >> count;) {
    std::string code; cf >> code;
    for (int k = 0; k < count; ++k) components[from + k] = code;
  }
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto& a = atoms[i];
    a.slot = (size_t)std::lround(slots[i * 3]) * 1000 + (size_t)std::lround(slots[i * 3 + 1]);
    int token = ft.a2t.at(a.slot);
    a.chain = chainLabel(ft.asym.at(token) + 1);
    // pdb.template already carries authored residue IDs. Positional features
    // may use a separate topology-derived map and must not rename output atoms.
    a.molecule = ft.mol.at(token) + 1;
    if (components.count(token)) a.comp = components.at(token);
  }
  return atoms;
}
#else
;
#endif
inline void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                           const std::vector<float>& bfactor, const OutputFeatures& ft,
                           const Ef2PdbTemplate* pdbCache = nullptr) {
  if (!cifPath(out)) { writePdb(dir + "/pdb.template", out, x, &bfactor, pdbCache); return; }
  auto atoms = structureAtoms(dir, ft);
  try { writeCif(out, x, bfactor.data(), atoms, pdbLinks(dir + "/pdb.template")); }   // (a file it cannot write: named, and the job ends - #6)
  catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
}
