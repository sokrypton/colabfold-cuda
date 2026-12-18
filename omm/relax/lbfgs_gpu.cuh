// omm's relax: liblbfgs's L-BFGS (its control flow: cpp/relax/lbfgs_run.h) with every vector on the GPU, in float, on a
// GpuEval's energy: the positions are the evaluator's own displacement x (from its start x0), the gradient its forces
// negated (and zeroed on the atoms a mask holds fixed); per-thread and per-block sums in float, the blocks' added and
// the recursion's scalars in double. The host keeps only the control flow and its scalars, which the kernels read
// from and write to pinned host memory directly: a line-search trial is one graph (x = xp + step d, the energy,
// g, g.d), an iteration's update another (s, y, the norms, the two-loop recursion in its compact form, the next g.d:
// one cooperative kernel; then the next line search's first trial, at step 1, ahead of knowing whether there is one).
// The dot products sum in a different order from liblbfgs's serial loops, and the recursion is taken through them -
// the same algorithm, rounded differently.
#pragma once
#include "relax_gpu.cuh"
#include <cooperative_groups.h>
#include "lbfgs_run.h"

namespace omm_relax {

constexpr int LBT = 256, LBM = LBFGS_M, LBP = 128;   // threads a block, liblbfgs's m, at most this many blocks (partial sums)
constexpr int LBQ = 6 + 5 * (LBM - 1);         // lbUpdate's first-pass sums
static_assert(LBT >= LBQ, "lbPartN writes a sum a thread");

// the scalars between host and device (pinned, mapped): in ctl (the newest slot - liblbfgs's end before its ++ - and
// bound), stp; out each kernel's per-block partial sums (the host adds them in block order) or sums
struct LbHost { int ctl[2]; double stp; double trial[LBP]; double energy; double norm2[2]; double next[LBP]; double start[2][LBP]; };

struct LbDev {
    int n3, nb; const float* x0; float *x, *g, *xp, *gp, *d, *S, *Y, *f; double *ys, *energy;
    double *u1;        // lbUpdate's first-pass partial sums (LBQ x LBP)
    double *sy, *yy;   // the Gram matrices s_i.y_j, y_i.y_j by slot (m x m)
    const char* mask; LbHost* h;
};

// a block's partials of N per-thread values at once: out[q * stride + blockIdx.x]
template <int N> __device__ void lbPartN(const float (&v)[N], double* out, int stride) {   // (summed in float; out in double)
    __shared__ float shn[LBT / 32][N];
    #pragma unroll
    for (int q = 0; q < N; q++) { float a = v[q]; for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o); if ((threadIdx.x & 31) == 0) shn[threadIdx.x >> 5][q] = a; }
    __syncthreads();
    if (threadIdx.x < N) { float t = 0; for (int w = 0; w < LBT / 32; w++) t += shn[w][threadIdx.x]; out[(size_t)threadIdx.x * stride + blockIdx.x] = t; }
}
#define LB_FOR(k) for (int k = blockIdx.x * LBT + threadIdx.x; k < L.n3; k += L.nb * LBT)

// a trial: x = xp + step d, and the forces and energy zeroed for the evaluation
__global__ void lbTrial(LbDev L) {
    __shared__ float s; if (threadIdx.x == 0) s = (float)L.h->stp; __syncthreads();
    LB_FOR(k) { L.x[k] = L.xp[k] + s * L.d[k]; L.f[k] = 0; }
    if (blockIdx.x == 0 && threadIdx.x == 0) *L.energy = 0;
}
// its gradient, g.d and the energy
__global__ void lbGrad(LbDev L) {
    float v[1] = {0};
    LB_FOR(k) { const float gk = (!L.mask || L.mask[k / 3]) ? -L.f[k] : 0.f; L.g[k] = gk; v[0] += gk * L.d[k]; }
    lbPartN<1>(v, L.h->trial, LBP);
    if (blockIdx.x == 0 && threadIdx.x == 0) L.h->energy = *L.energy;
}
// the start: xp = x, gp = g, and |x|^2, |g|^2
__global__ void lbStart(LbDev L) {
    float v[2] = {0, 0};
    LB_FOR(k) { L.xp[k] = L.x[k]; L.gp[k] = L.g[k]; const float a = L.x0[k] + L.x[k]; v[0] += a * a; v[1] += L.g[k] * L.g[k]; }
    lbPartN<2>(v, L.h->start[0], LBP);
}
__global__ void lbScaleNeg(LbDev L, float s) { LB_FOR(k) L.d[k] = -s * L.g[k]; }

// an iteration's update, one cooperative kernel: liblbfgs's two-loop recursion in its compact form - every dot product
// it takes, written through the ones a pass can compute at once. Pass 1: s = x - xp, y = g - gp into the newest slot
// e, xp = x, gp = g; partials of |x|^2, |g|^2, and with the newest pair and each older one u: s_e.y_u, s_u.y_e,
// y_e.y_u (the Gram matrices sy, yy, kept per slot), s.g and y.g. A grid sync; then (every block alike) the recursion
// on scalars: t = 0..bound-1 newest first (slot (e - t) mod m); alpha_t = (s_t.q_t) / ys_t with
// s_t.q_t = -s_t.g - sum_u<t alpha_u s_t.y_u; gamma = ys / yy of the newest; beta_t = (y_t.r_t) / ys_t from
// t = bound-1 down, y_t.r_t = gamma (-y_t.g - sum_u alpha_u y_t.y_u) + sum_v>t c_v s_v.y_t, c_t = alpha_t - beta_t.
// Pass 2: d = -gamma g + sum_t (c_t s_t - gamma alpha_t y_t), and g.d (the next line search's start). The same
// direction as the loops' in exact arithmetic, rounded differently.
__global__ void __launch_bounds__(LBT) lbUpdate(LbDev L) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    __shared__ double sum[LBQ], coef[2 * LBM + 1]; __shared__ int ctl[2];
    if (threadIdx.x < 2) ctl[threadIdx.x] = L.h->ctl[threadIdx.x];
    __syncthreads();
    const int e = ctl[0], bound = ctl[1], m = LBM;
    int slot[LBM]; const float* sp[LBM]; const float* yp[LBM];
    #pragma unroll
    for (int t = 0; t < LBM; t++) { slot[t] = ((e - t) % m + m) % m; sp[t] = L.S + (size_t)slot[t] * L.n3; yp[t] = L.Y + (size_t)slot[t] * L.n3; }
    {
        float acc[LBQ];
        #pragma unroll
        for (int q = 0; q < LBQ; q++) acc[q] = 0;
        float* se = L.S + (size_t)e * L.n3; float* ye = L.Y + (size_t)e * L.n3;
        LB_FOR(k) {
            const float xk = L.x[k], gk = L.g[k], sk = xk - L.xp[k], yk = gk - L.gp[k], ak = L.x0[k] + xk;
            se[k] = sk; ye[k] = yk; L.xp[k] = xk; L.gp[k] = gk;
            acc[0] += ak * ak; acc[1] += gk * gk; acc[2] += yk * sk; acc[3] += yk * yk; acc[4] += sk * gk; acc[5] += yk * gk;
            #pragma unroll
            for (int t = 1; t < LBM; t++) if (t < bound) {
                const float su = sp[t][k], yu = yp[t][k]; float* a = acc + 6 + 5 * (t - 1);
                a[0] += sk * yu; a[1] += su * yk; a[2] += yk * yu; a[3] += su * gk; a[4] += yu * gk;
            }
        }
        lbPartN<LBQ>(acc, L.u1, LBP);
    }
    grid.sync();
    {   // the sums, a warp each (every block the same), then the recursion on one thread
        const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
        for (int q = w; q < LBQ; q += LBT / 32) {
            double v = 0; for (int b = l; b < L.nb; b += 32) v += L.u1[(size_t)q * LBP + b];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (l == 0) sum[q] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // (the entries with t or u = 0 read here are block 0's to rewrite below, possibly mid-write: every one of them is
            // overwritten from this pass's sums before use)
            double SY[LBM][LBM], YY[LBM][LBM], sg[LBM], yg[LBM], ys[LBM], al[LBM], c[LBM];   // (by t; unrolled: registers)
            #pragma unroll
            for (int t = 0; t < LBM; t++) {
                #pragma unroll
                for (int u = 0; u < LBM; u++) { const bool on = t < bound && u < bound; SY[t][u] = on ? L.sy[slot[t] * m + slot[u]] : 0; YY[t][u] = on ? L.yy[slot[t] * m + slot[u]] : 0; }
            }
            ys[0] = sum[2]; SY[0][0] = sum[2]; YY[0][0] = sum[3]; sg[0] = sum[4]; yg[0] = sum[5];
            #pragma unroll
            for (int t = 1; t < LBM; t++) {
                const double* a = sum + 6 + 5 * (t - 1); const bool on = t < bound;
                SY[0][t] = on ? a[0] : 0; SY[t][0] = on ? a[1] : 0; YY[0][t] = YY[t][0] = on ? a[2] : 0; sg[t] = on ? a[3] : 0; yg[t] = on ? a[4] : 0; ys[t] = on ? L.ys[slot[t]] : 1;
            }
            #pragma unroll
            for (int t = 0; t < LBM; t++) {
                double v = -sg[t];
                #pragma unroll
                for (int u = 0; u < t; u++) v -= al[u] * SY[t][u];
                al[t] = t < bound ? v / ys[t] : 0;
            }
            const double gamma = sum[2] / sum[3];
            #pragma unroll
            for (int t = LBM - 1; t >= 0; t--) {
                double v = -yg[t];
                #pragma unroll
                for (int u = 0; u < LBM; u++) v -= al[u] * YY[t][u];
                v *= gamma;
                #pragma unroll
                for (int u = t + 1; u < LBM; u++) v += c[u] * SY[u][t];
                c[t] = t < bound ? al[t] - v / ys[t] : 0;
            }
            #pragma unroll
            for (int t = 0; t < LBM; t++) { coef[t] = c[t]; coef[LBM + t] = -gamma * al[t]; }
            coef[2 * LBM] = gamma;
            if (blockIdx.x == 0) {   // (the newest pair's Gram entries and y.s for later iterations; the norms to the host)
                L.ys[e] = sum[2]; L.sy[e * m + e] = sum[2]; L.yy[e * m + e] = sum[3];
                #pragma unroll
                for (int t = 1; t < LBM; t++) if (t < bound) { const int u = slot[t]; L.sy[e * m + u] = SY[0][t]; L.sy[u * m + e] = SY[t][0]; L.yy[e * m + u] = L.yy[u * m + e] = YY[0][t]; }
                L.h->norm2[0] = sum[0]; L.h->norm2[1] = sum[1];
            }
        }
        __syncthreads();
    }
    float v[1] = {0}; const float gamma = (float)coef[2 * LBM]; float cs[LBM], cy[LBM];
    #pragma unroll
    for (int t = 0; t < LBM; t++) { cs[t] = (float)coef[t]; cy[t] = (float)coef[LBM + t]; }
    LB_FOR(k) {
        const float gk = L.g[k]; float dk = -gamma * gk;
        #pragma unroll
        for (int t = 0; t < LBM; t++) if (t < bound) dk += cs[t] * sp[t][k] + cy[t] * yp[t][k];
        L.d[k] = dk; v[0] += gk * dk;
    }
    lbPartN<1>(v, L.h->next, LBP);
}

// L-BFGS on E's energy from E.x (device) - x left there (the last accepted point; the previous on a failed line
// search, as liblbfgs reverts); only the atoms E.mask() names move (null: all). run() returns liblbfgs's status. The
// operations lbfgsRun asks for (lbfgs_run.h's Ops) are its members.
struct GpuLbfgs {
    GpuEval& E; LbDev L{}; LbHost* H = nullptr;   // (H pinned and mapped: L.h its device address)
    cudaGraphExec_t trialGraph = nullptr, updateGraph = nullptr;
    template <class Eval> explicit GpuLbfgs(Eval& e) : GpuLbfgs(e, e.mask()) {}
    GpuLbfgs(GpuEval& e, const char* mask) : E(e) {
        L.n3 = 3 * E.n; L.nb = std::min(LBP, (L.n3 + LBT - 1) / LBT);
        {   // (lbUpdate's blocks must all be resident at once)
            int dev, sms, per; RCK(cudaGetDevice(&dev)); RCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            RCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, lbUpdate, LBT, 0));
            L.nb = std::min(L.nb, sms * per); if (L.nb < 1) fail("lbUpdate cannot run on this GPU");
        }
        L.g = E.alloc<float>(L.n3); L.xp = E.alloc<float>(L.n3); L.gp = E.alloc<float>(L.n3); L.d = E.alloc<float>(L.n3);
        L.S = E.alloc<float>((size_t)LBM * L.n3); L.Y = E.alloc<float>((size_t)LBM * L.n3); L.ys = E.alloc<double>(LBM);
        L.u1 = E.alloc<double>((size_t)LBQ * LBP); L.sy = E.alloc<double>(LBM * LBM); L.yy = E.alloc<double>(LBM * LBM);
        L.x0 = E.x0; L.x = E.x; L.f = E.f; L.energy = E.energy; L.mask = mask;
        RCK(cudaHostAlloc(&H, sizeof(LbHost), cudaHostAllocMapped)); RCK(cudaHostGetDevicePointer((void**)&L.h, H, 0));
    }
    ~GpuLbfgs() {
        if (trialGraph) cudaGraphExecDestroy(trialGraph);
        if (updateGraph) cudaGraphExecDestroy(updateGraph);
        if (H) cudaFreeHost(H);
    }
    GpuLbfgs(const GpuLbfgs&) = delete; GpuLbfgs& operator=(const GpuLbfgs&) = delete;
    double hsum(const double* p) const { double t = 0; for (int b = 0; b < L.nb; b++) t += p[b]; return t; }
    template <class F> cudaGraphExec_t capture(F body) {
        cudaGraph_t g; cudaGraphExec_t x; RCK(cudaStreamBeginCapture(E.st, cudaStreamCaptureModeThreadLocal)); body();
        RCK(cudaStreamEndCapture(E.st, &g)); RCK(cudaGraphInstantiate(&x, g, 0)); RCK(cudaGraphDestroy(g)); return x;
    }
    void trialKernels() {   // (x = xp + stp d, the energy there, g and g.d)
        lbTrial<<<L.nb, LBT, 0, E.st>>>(L); E.launchEval(false); lbGrad<<<L.nb, LBT, 0, E.st>>>(L);
    }
    void launch(cudaGraphExec_t g) { RCK(cudaGraphLaunch(g, E.st)); RCK(cudaStreamSynchronize(E.st)); }
    // lbfgsRun's operations
    double trial(double step, double& dg) {
        if (!trialGraph) trialGraph = capture([&] { trialKernels(); });
        H->stp = step; launch(trialGraph);
        dg = hsum(H->trial); return H->energy;
    }
    double start(double& xnorm, double& gnorm) {   // (a trial of step 0 from xp = x, d = 0; then xp, gp and the norms)
        RCK(cudaMemcpyAsync(L.xp, L.x, L.n3 * 4, cudaMemcpyDeviceToDevice, E.st)); RCK(cudaMemsetAsync(L.d, 0, L.n3 * 4, E.st));
        double dg; const double fx = trial(0.0, dg);
        lbStart<<<L.nb, LBT, 0, E.st>>>(L); RCK(cudaStreamSynchronize(E.st)); RCK(cudaGetLastError());
        xnorm = std::sqrt(hsum(H->start[0])); gnorm = std::sqrt(hsum(H->start[1]));
        return fx;
    }
    void steepest(double s) { lbScaleNeg<<<L.nb, LBT, 0, E.st>>>(L, (float)s); }
    double updateTrial(int end, int bound, double& xnorm, double& gnorm, double& dginit, double& dg) {
        if (!updateGraph) updateGraph = capture([&] {
            void* args[] = {&L}; RCK(cudaLaunchCooperativeKernel((void*)lbUpdate, L.nb, LBT, args, 0, E.st));
            trialKernels();
        });
        H->ctl[0] = end; H->ctl[1] = bound; H->stp = 1.0; launch(updateGraph);
        xnorm = std::sqrt(H->norm2[0]); gnorm = std::sqrt(H->norm2[1]); dginit = hsum(H->next);
        dg = hsum(H->trial); return H->energy;
    }
    void revert() {   // (x, g back to the iteration's point: a speculative trial taken back)
        RCK(cudaMemcpyAsync(L.x, L.xp, L.n3 * 4, cudaMemcpyDeviceToDevice, E.st)); RCK(cudaMemcpyAsync(L.g, L.gp, L.n3 * 4, cudaMemcpyDeviceToDevice, E.st));
        RCK(cudaStreamSynchronize(E.st));
    }
    void idle() { RCK(cudaStreamSynchronize(E.st)); }
    int run(double epsilon, int maxIterations, int& evaluations) { return lbfgsRun(*this, epsilon, maxIterations, evaluations); }
};

}  // namespace omm_relax
