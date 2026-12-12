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
#include "../../af3/src/rigidpolar.cuh"   // rigidAlignPolarK: the same alignment without the float64 per-atom sums and the serial Jacobi

// A sampler step's update on the device (the host's arithmetic, float64): the masked centroid out, the step's rotation, shift and noise in
struct StepFrame { double R[9], sh[3]; };
// (the per-atom arithmetic float32, the eight warps' sums added in float64: an RTX card's float64 runs at a sixty-fourth of
// its float32 rate, and in float64 throughout this was 20 us a step at 4,300 atoms on an RTX PRO 6000 - rigidpolar.cuh)
__global__ void __launch_bounds__(256) samplerPreK(float* __restrict__ x, const float* __restrict__ mask, const float* __restrict__ noise,
                                                    StepFrame f, int A) {
  __shared__ float red[8][4];
  __shared__ float cen[3];
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  float tot = 0, c0 = 0, c1 = 0, c2 = 0;
  for (int a = tx; a < A; a += 256) { const float m = mask[a]; tot += m; c0 += m * x[a * 3]; c1 += m * x[a * 3 + 1]; c2 += m * x[a * 3 + 2]; }
  for (int o = 16; o; o >>= 1) {
    tot += __shfl_xor_sync(~0u, tot, o); c0 += __shfl_xor_sync(~0u, c0, o); c1 += __shfl_xor_sync(~0u, c1, o); c2 += __shfl_xor_sync(~0u, c2, o);
  }
  if (lane == 0) { red[warp][0] = tot; red[warp][1] = c0; red[warp][2] = c1; red[warp][3] = c2; }
  __syncthreads();
  if (tx == 0) {
    double t = 0, s0 = 0, s1 = 0, s2 = 0;
    for (int k = 0; k < 8; ++k) { t += red[k][0]; s0 += red[k][1]; s1 += red[k][2]; s2 += red[k][3]; }
    if (t < 1.0) t = 1.0;
    const double it = 1.0 / t;
    cen[0] = (float)(s0 * it); cen[1] = (float)(s1 * it); cen[2] = (float)(s2 * it);
  }
  __syncthreads();
  const float c[3] = {cen[0], cen[1], cen[2]};
  float R[9], sh[3];
#pragma unroll
  for (int k = 0; k < 9; ++k) R[k] = (float)f.R[k];
#pragma unroll
  for (int k = 0; k < 3; ++k) sh[k] = (float)f.sh[k];
  for (int a = tx; a < A; a += 256) {
    const float p0 = x[a * 3] - c[0], p1 = x[a * 3 + 1] - c[1], p2 = x[a * 3 + 2] - c[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) x[a * 3 + k] = (p0 * R[k] + p1 * R[3 + k] + p2 * R[6 + k] + sh[k]) + noise[a * 3 + k];
  }
}
// x += f (x - d)
__global__ void samplerEulerK(float* __restrict__ x, const float* __restrict__ d, double f, int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const float ff = (float)f;
  if (k < n) x[k] = x[k] + ff * (x[k] - d[k]);
}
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
  auto drawStep = [&](int idx, double* rot, double* shift, float* ns) {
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
  // One GPU and no frame hook: the walk stays on the device. A step's centring, rotation and noise, its realignment onto the
  // prediction and its update are three small kernels around the captured denoiser, and nothing waits on the host: its draws (the
  // same stream of them, a pinned slot a step) run ahead of the queue. The host round trip - the prediction down, the noisy
  // positions up, a synchronisation a step - was 5 / 10 / 21 ms of a 256 / 512 / 1,024-residue fold's sampler.
  if (!FRAME_HOOK && !EF2_SPLIT && steps > 0) {
    static float* pinned = nullptr; static size_t pinnedN = 0;
    const size_t need = (size_t)steps * A * 3;
    if (need > pinnedN) { if (pinned) CK(cudaFreeHost(pinned)); CK(cudaMallocHost(&pinned, need * 4)); pinnedN = need; }
    float* dn = scratch<float>("samp.noise", (size_t)A * 3);
    CK(cudaMemcpyAsync(dx, x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));                    // (x is pageable: its copy done before the vector is touched again)
    for (int i = 0; i < steps; ++i) {
      double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
      float* ns = pinned + (size_t)i * A * 3;
      StepFrame fr;
      drawStep(i, fr.R, fr.sh, ns);
      CK(cudaMemcpyAsync(dn, ns, (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
      samplerPreK<<<1, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, fr, A);
      double t = sigma * (1 + gamma);
      setLevel(d, (float)t);
      if (i == 0) denoiseAtLevel(d, dx, dd);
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
      rigidAlignPolarK<float, float><<<1, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
      double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
      samplerEulerK<<<(A * 3 + 255) / 256, 256, 0, STREAM>>>(dx, dd, f, A * 3);
    }
    CK(cudaMemcpyAsync(x.data(), dx, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (graph) CK(cudaGraphExecDestroy(graph));
    if (stepsRun) *stepsRun = steps;
    return x;
  }
  if (steps > 0) drawStep(0, R, sh, noise.data());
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
      drawStep(i + 1, nextR, nextSh, nextNoise.data());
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

// the page's records (pdb.template, from export_input.mjs) with these coordinates
inline void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
                     const std::vector<float>* bfactor = nullptr) {
  std::ifstream in(templatePath);
  if (!in) { fprintf(stderr, "no %s (cpp/featurise/ef2-featurise writes it)\n", templatePath.c_str()); lfExit(1); }
  FILE* f = openOut(out, "w");
  if (!f) { fprintf(stderr, "cannot write %s: %s\n", out.c_str(), strerror(errno)); lfExit(1); }
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2],
               bfactor ? (*bfactor)[atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  fclose(f);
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
  catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
}
