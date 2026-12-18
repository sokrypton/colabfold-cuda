// omm's relax on the GPU: a System's energy and forces (cpp/relax/relax.h's, as energyHost computes them) for the
// minimizer, and the hydrogens' force field for the cleaning - in float throughout, the design a GPU without float64
// (Metal) runs too:
//   - the positions on the device are displacements from a start x0 fixed for the evaluator's life (both float): a
//     step's rounding is the displacement's (~1e-8 nm), not the position's (~5e-7 nm at 5 nm, which stalls the line
//     search: a second relax pass on 4 of 15 seeds of 5CAJ, none so). A difference of two atoms is
//     (x0_i - x0_j) + (d_i - d_j).
//   - every term and every sum in float; the forces accumulated in float, the energy's per-warp float sums added in
//     double (a device without float64 adds its per-group sums on the host).
// Nonbonded: every pair, no cutoff (amber99sb in vacuum, as AlphaFold's relax runs it), over 32 x 32 tiles (rxTiles),
// relative to each 32-atom block's first atom; a pair the exceptions replace is skipped by a mask over the 128 atoms
// after the lower one (the exceptions of a protein's atoms in residue order lie within ~35 of each other; one further
// - a disulfide's - is taken out again by rxPair, leaving the pair's rounding; those within its C-S-S-C are skipped).
// The exceptions, bonded terms, restraints and the minimizer's constraint springs: one kernel, a thread a term
// (rxTerms), on a branch of the evaluation's graph beside the pairs.
#pragma once
#include "relax.h"
#include <cuda_runtime.h>
#include <cstring>

namespace omm_relax {

#define RCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) fail(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x); } while (0)

constexpr int EXW = 128;   // the exclusion mask's window: bit d - 1 for the pair (i, i + d), d = 1..128

// the positions as the kernels read them: x0 the start, x the displacement (3n each, nm)
struct Pos {
    const float* x0; const float* x;
    __device__ float at(int k) const { return x0[k] + x[k]; }
    __device__ float dif(int i, int j, int m) const { return (x0[3 * i + m] - x0[3 * j + m]) + (x[3 * i + m] - x[3 * j + m]); }
};

// Every pair once over tiles of 32 x 32 atoms (blocks I <= J of 32 consecutive atoms; a diagonal tile its pairs j > i),
// a warp a tile, four tiles a block: thread l holds atom I*32+l and walks the J block's 32 (held in shared memory) in a
// rotated order, so each step every lane touches a different j and the j's forces accumulate in shared memory without
// atomics. Each atom's position relative to its block's first (rxPrep), the pair's difference that plus the two
// blocks' first atoms' difference; the tile's forces and energy summed in float. P says what a pair is: P::I / P::J an
// atom's parameters, P::pair(i-params, j-params, i, j, r2, &e, &g) whether it counts, its energy and g (the force on i
// is g (x_i - x_j)).
// (and each block's box: its centre and half extent relative to its first atom, for a pair term with a cutoff to skip
// a tile whose boxes are further apart)
__global__ void rxPrep(int n, Pos X, float4* xf, float4* box) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, o = i & ~31;
    float v[3] = {0, 0, 0}; const bool live = i < n;
    if (live) { for (int m = 0; m < 3; m++) v[m] = X.dif(i, o, m); xf[i] = make_float4(v[0], v[1], v[2], 0.f); }
    float lo[3], hi[3]; for (int m = 0; m < 3; m++) lo[m] = hi[m] = live ? v[m] : 0.f;   // (atom o itself is 0: always in)
    for (int k = 16; k; k >>= 1) for (int m = 0; m < 3; m++) { lo[m] = fminf(lo[m], __shfl_xor_sync(0xffffffffu, lo[m], k)); hi[m] = fmaxf(hi[m], __shfl_xor_sync(0xffffffffu, hi[m], k)); }
    if (live && i == o) box[i >> 5] = make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]),
                                                  0.5f * sqrtf((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2])));
}
template <class P, bool NEAR, bool FULL>   // (FULL: every i and j real, no exclusion near - no test a pair)
__device__ __forceinline__ void rxTileLoop(const P& p, const typename P::I& pi, const float4& xi, const float4 (&sx)[32], const typename P::J (&sj)[32], int i, int jb, int n, bool diag,
                                           float ox, float oy, float oz, int l, float& fx, float& fy, float& fz, float& ax, float& ay, float& az, float& e) {
    const bool live = i < n;
    const float4 xo = make_float4(xi.x + ox, xi.y + oy, xi.z + oz, 0.f);   // (i relative to the J block's first atom)
    #pragma unroll 4
    for (int s = 0; s < 32; s++) {
        const int k = (l + s) & 31, j = jb + k;
        if (FULL || (live && j < n && (!diag || j > i))) {
            const float4 xj = sx[k];
            const float dx = xo.x - xj.x, dy = xo.y - xj.y, dz = xo.z - xj.z;
            float ee, g;
            if (p.template pair<NEAR>(pi, sj[k], i, j, dx * dx + dy * dy + dz * dz, ee, g)) {
                e += ee; fx = fmaf(g, dx, fx); fy = fmaf(g, dy, fy); fz = fmaf(g, dz, fz); ax = fmaf(-g, dx, ax); ay = fmaf(-g, dy, ay); az = fmaf(-g, dz, az);
            }
        }
        // (the accumulator for j = jb + k passes to the lane that takes that j next step)
        ax = __shfl_sync(0xffffffffu, ax, (l + 1) & 31); ay = __shfl_sync(0xffffffffu, ay, (l + 1) & 31); az = __shfl_sync(0xffffffffu, az, (l + 1) & 31);
    }
}
template <class P>
__global__ void __launch_bounds__(128) rxTiles(int n, int nt, const int4* __restrict__ tiles, const float4* __restrict__ xf, Pos X, const float4* __restrict__ box, P p, float* f, double* energy) {
    __shared__ float4 sx[4][32]; __shared__ typename P::J sj[4][32];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, t = blockIdx.x * 4 + w;
    if (t >= nt) return;   // (a whole warp: nothing below synchronizes more than a warp)
    const int4 T = tiles[t]; const int I = T.x, i = I * 32 + l;   // (a row of tiles: I against J = T.y .. T.y + T.z - 1)
    float4 xi = make_float4(0, 0, 0, 0); typename P::I pi{};
    if (i < n) { xi = xf[i]; pi = p.i(i); }
    float fx = 0, fy = 0, fz = 0, e = 0;
    for (int Jt = T.y; Jt < T.y + T.z; Jt++) {
        const float ox = X.dif(I * 32, Jt * 32, 0), oy = X.dif(I * 32, Jt * 32, 1), oz = X.dif(I * 32, Jt * 32, 2);   // (the two blocks' first atoms apart)
        if (P::cutoff2 > 0) {   // (the boxes' centres apart by more than the cutoff and both radii: no pair counts)
            const float4 a = box[I], b = box[Jt];
            const float cx = ox + a.x - b.x, cy = oy + a.y - b.y, cz = oz + a.z - b.z;
            const float reach = sqrtf(P::cutoff2) + a.w + b.w;
            if (cx * cx + cy * cy + cz * cz > reach * reach) continue;   // (the same in every lane)
        }
        const int jl = Jt * 32 + l;
        __syncwarp();
        if (jl < n) { sx[w][l] = xf[jl]; sj[w][l] = p.j(jl); }
        __syncwarp();
        float ax = 0, ay = 0, az = 0;
        if ((Jt - I) * 32 <= EXW + 32) rxTileLoop<P, true, false>(p, pi, xi, sx[w], sj[w], i, Jt * 32, n, I == Jt, ox, oy, oz, l, fx, fy, fz, ax, ay, az, e);
        else if ((Jt + 1) * 32 <= n) rxTileLoop<P, false, true>(p, pi, xi, sx[w], sj[w], i, Jt * 32, n, false, ox, oy, oz, l, fx, fy, fz, ax, ay, az, e);   // (I < Jt: i real too)
        else rxTileLoop<P, false, false>(p, pi, xi, sx[w], sj[w], i, Jt * 32, n, false, ox, oy, oz, l, fx, fy, fz, ax, ay, az, e);
        if (jl < n) { atomicAdd(&f[3 * jl], ax); atomicAdd(&f[3 * jl + 1], ay); atomicAdd(&f[3 * jl + 2], az); }
    }
    if (i < n) { atomicAdd(&f[3 * i], fx); atomicAdd(&f[3 * i + 1], fy); atomicAdd(&f[3 * i + 2], fz); }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (l == 0 && e != 0) atomicAdd(energy, (double)e);
}
// the tiles of n atoms in rows (I, the first J, how many): every I <= J, or those with a block flagged in need (a
// mobile atom's). A row's i forces are summed in registers and added once, so longer rows mean fewer atomics but
// fewer warps: one tile a row below ~3000 tiles, two to ~20000, three above (A100: 1170, 3758 and 7516 atoms best so)
inline std::vector<int4> tileList(int n, const std::vector<char>* need = nullptr) {
    const int nb = (n + 31) / 32; std::vector<char> nd(nb, need ? 0 : 1);
    if (need) for (int i = 0; i < n; i++) if ((*need)[i]) nd[i / 32] = 1;
    long long all = 0; for (int a = 0; a < nb; a++) for (int b = a; b < nb; b++) all += nd[a] || nd[b];
    const int ROW = 1 + (all >= 3000) + (all >= 20000);
    std::vector<int4> t;
    for (int a = 0; a < nb; a++) {
        int first = -1, cnt = 0;
        for (int b = a; b < nb; b++) {
            if (!(nd[a] || nd[b])) { if (cnt) t.push_back(make_int4(a, first, cnt, 0)); cnt = 0; continue; }
            if (!cnt) first = b; cnt++;
            if (cnt == ROW) { t.push_back(make_int4(a, first, cnt, 0)); cnt = 0; }
        }
        if (cnt) t.push_back(make_int4(a, first, cnt, 0));
    }
    return t;
}
// amber99sb's nonbonded pair, no cutoff: Coulomb and Lennard-Jones (Lorentz-Berthelot), but a pair an exception
// replaces within EXW in atom order (the mask of the lower atom; one further is taken out by rxPair). Per atom: q
// (times sqrt(138.935456)), sigma / 2 and sqrt(4 epsilon)
struct AmberPair {
    static constexpr float cutoff2 = 0;
    const float4* qse; const ulonglong2* exm;
    struct I { float4 p; ulonglong2 m; }; using J = float4;
    __device__ I i(int a) const { return {qse[a], exm[a]}; }
    __device__ J j(int a) const { return qse[a]; }
    template <bool NEAR> __device__ bool pair(const I& a, const J& b, int i, int j, float r2, float& e, float& g) const {
        const int d = j - i;
        if (a.p.w != 0 && a.p.w == b.w) return false;   // (within a disulfide's C-S-S-C: GpuSystem::setup)
        if (NEAR && d <= EXW) { const unsigned long long w = d <= 64 ? a.m.x : a.m.y; if ((w >> ((d - 1) & 63)) & 1ull) return false; }
        float ir; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(ir) : "f"(r2));   // (r2 is never denormal: no fix-up)
        const float ir2 = ir * ir, sg = a.p.y + b.y, ep4 = a.p.z * b.z, s2 = sg * sg * ir2, s6 = s2 * s2 * s2;
        const float qq = a.p.x * b.x * ir;
        e = fmaf(ep4, fmaf(s6, s6, -s6), qq); g = fmaf(6.f * ep4, s6 * fmaf(2.f, s6, -1.f), qq) * ir2;
        return true;
    }
};

// the terms as the device holds them (the host's Bond, Angle, Torsion in float); a pair's sign +1 adds it, -1 takes
// it out (an excluded pair the mask did not cover)
struct FPair { int i, j; float qq, sig, ep, sign; };          // qq: 138.935456 q_i q_j; ep: 4 epsilon
struct FBond { int i, j; float r0, k; };
struct FAngle { int i, j, l; float th0, k; };
struct FTorsion { int i, j, l, m; float per, phase, k; };
// harmonic springs to fixed points (the restraints: 0.5 k |x - p|^2) and between atoms (the minimizer's constraints:
// 0.5 k (r - d)^2), each k given per term so one kernel serves both. To a point (j < 0): off = x0_i - p, so that
// x_i - p = off + the displacement
struct FSpring { int i, j; float d, k; float off[3]; };

__device__ __forceinline__ float termPair(const FPair& P, Pos X, float* f) {
    float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(P.i, P.j, m);
    const float r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], ir2 = 1.f / r2, ir = sqrtf(ir2), s2 = P.sig * P.sig * ir2, s6 = s2 * s2 * s2;
    const float e = P.sign * (P.qq * ir + P.ep * (s6 * s6 - s6));
    const float g = P.sign * (P.qq * ir + 6.f * P.ep * (2.f * s6 * s6 - s6)) * ir2;
    for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * P.i + m], g * d[m]); atomicAdd(&f[3 * P.j + m], -g * d[m]); }
    return e;
}
__device__ __forceinline__ float termBond(const FBond& B, Pos X, float* f) {
    float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(B.i, B.j, m);
    const float r = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - B.r0, g = B.k * dr / r;
    for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * B.i + m], -g * d[m]); atomicAdd(&f[3 * B.j + m], g * d[m]); }
    return 0.5f * B.k * dr * dr;
}
__device__ __forceinline__ float termAngle(const FAngle& A, Pos X, float* f) {
    float u[3], v[3]; for (int m = 0; m < 3; m++) { u[m] = X.dif(A.i, A.j, m); v[m] = X.dif(A.l, A.j, m); }
    const float ru = sqrtf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), rv = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    float c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv); c = fmaxf(-1.f, fminf(1.f, c));
    const float dth = acosf(c) - A.th0, s = fmaxf(1e-12f, sqrtf(1.f - c * c)), g = -A.k * dth / s;
    for (int m = 0; m < 3; m++) {
        const float dci = (v[m] / (ru * rv) - c * u[m] / (ru * ru)), dcl = (u[m] / (ru * rv) - c * v[m] / (rv * rv));
        atomicAdd(&f[3 * A.i + m], -g * dci); atomicAdd(&f[3 * A.l + m], -g * dcl); atomicAdd(&f[3 * A.j + m], g * (dci + dcl));
    }
    return 0.5f * A.k * dth * dth;
}
__device__ __forceinline__ float termTorsion(const FTorsion& T, Pos X, float* f) {
    float rij[3], rkj[3], rkl[3]; for (int q = 0; q < 3; q++) { rij[q] = X.dif(T.i, T.j, q); rkj[q] = X.dif(T.l, T.j, q); rkl[q] = X.dif(T.l, T.m, q); }
    const float mv[3] = {rij[1] * rkj[2] - rij[2] * rkj[1], rij[2] * rkj[0] - rij[0] * rkj[2], rij[0] * rkj[1] - rij[1] * rkj[0]};
    const float nv[3] = {rkj[1] * rkl[2] - rkj[2] * rkl[1], rkj[2] * rkl[0] - rkj[0] * rkl[2], rkj[0] * rkl[1] - rkj[1] * rkl[0]};
    const float m2 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2], n2 = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
    const float rkjn = sqrtf(rkj[0] * rkj[0] + rkj[1] * rkj[1] + rkj[2] * rkj[2]);
    float c = (mv[0] * nv[0] + mv[1] * nv[1] + mv[2] * nv[2]) / sqrtf(m2 * n2); c = fmaxf(-1.f, fminf(1.f, c));
    const float phi = ((rij[0] * nv[0] + rij[1] * nv[1] + rij[2] * nv[2]) < 0 ? -1.f : 1.f) * acosf(c);
    const float dV = -T.k * T.per * sinf(T.per * phi - T.phase);
    const float p_ = (rij[0] * rkj[0] + rij[1] * rkj[1] + rij[2] * rkj[2]) / (rkjn * rkjn), q_ = (rkl[0] * rkj[0] + rkl[1] * rkj[1] + rkl[2] * rkj[2]) / (rkjn * rkjn);
    for (int q = 0; q < 3; q++) {
        const float fi = -dV * rkjn / m2 * mv[q], fl = dV * rkjn / n2 * nv[q];
        atomicAdd(&f[3 * T.i + q], fi); atomicAdd(&f[3 * T.m + q], fl);
        atomicAdd(&f[3 * T.j + q], -fi + p_ * fi - q_ * fl); atomicAdd(&f[3 * T.l + q], -fl - p_ * fi + q_ * fl);
    }
    return T.k * (1.f + cosf(T.per * phi - T.phase));
}
__device__ __forceinline__ float termSpring(const FSpring& S, Pos X, float* f) {
    if (S.j < 0) {
        float d[3]; for (int m = 0; m < 3; m++) d[m] = S.off[m] + X.x[3 * S.i + m];
        for (int m = 0; m < 3; m++) atomicAdd(&f[3 * S.i + m], -S.k * d[m]);
        return 0.5f * S.k * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    }
    float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(S.j, S.i, m);
    const float r = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - S.d;
    for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * S.i + m], S.k * dr * d[m] / r); atomicAdd(&f[3 * S.j + m], -S.k * dr * d[m] / r); }
    return 0.5f * S.k * dr * dr;
}

// every bonded term, a thread a term: the exceptions out of the mask's reach (pairs), bonds, angles, torsions, the
// restraints and the constraint springs (k 0 when off: nothing), in one kernel
struct Terms { const FPair* p; const FBond* b; const FAngle* a; const FTorsion* t; const FSpring* s; const FSpring* c; int np, nb, na, nt, ns, nc; int total() const { return np + nb + na + nt + ns + nc; } };
__global__ void rxTerms(Terms T, Pos X, float* f, double* energy) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; float e = 0;
    if (k < T.np) e = termPair(T.p[k], X, f); else { k -= T.np;
    if (k < T.nb) e = termBond(T.b[k], X, f); else { k -= T.nb;
    if (k < T.na) e = termAngle(T.a[k], X, f); else { k -= T.na;
    if (k < T.nt) e = termTorsion(T.t[k], X, f); else { k -= T.nt;
    if (k < T.ns) e = termSpring(T.s[k], X, f); else { k -= T.ns;
    if (k < T.nc) e = termSpring(T.c[k], X, f); } } } } }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, (double)e);
}
inline std::vector<FBond> fbonds(const std::vector<Bond>& v) { std::vector<FBond> o; for (const Bond& b : v) o.push_back({b.i, b.j, (float)b.r0, (float)b.k}); return o; }
inline std::vector<FAngle> fangles(const std::vector<Angle>& v) { std::vector<FAngle> o; for (const Angle& a : v) o.push_back({a.i, a.j, a.l, (float)a.th0, (float)a.k}); return o; }
inline std::vector<FTorsion> ftorsions(const std::vector<Torsion>& v) { std::vector<FTorsion> o; for (const Torsion& t : v) o.push_back({t.i, t.j, t.l, t.m, (float)t.per, (float)t.phase, (float)t.k}); return o; }

// What a GPU evaluation shares: the start x0 and the displacement in, forces and energy out, through pinned buffers,
// the kernels between them captured once as a graph
struct GpuEval {
    int n = 0; float *x0 = nullptr, *x = nullptr, *f = nullptr, *hx = nullptr, *hf = nullptr; double *energy = nullptr, *he = nullptr;
    std::vector<double> base;   // (x0 as the host gave it)
    float4 *xf = nullptr, *box = nullptr; cudaStream_t st = nullptr;
    cudaGraphExec_t graph = nullptr; std::vector<void*> owned;
    Terms terms{}; cudaStream_t st2 = nullptr; cudaEvent_t fork = nullptr, join = nullptr;
    GpuEval() = default; GpuEval(const GpuEval&) = delete; GpuEval& operator=(const GpuEval&) = delete;
    virtual ~GpuEval() {   // (a resident server relaxes job after job: nothing kept)
        if (graph) cudaGraphExecDestroy(graph);
        for (void* p : owned) cudaFree(p);
        if (hx) cudaFreeHost(hx);
        if (hf) cudaFreeHost(hf);
        if (he) cudaFreeHost(he);
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
        if (st2) cudaStreamDestroy(st2);
        if (st) cudaStreamDestroy(st);
    }
    template <typename T> T* alloc(size_t k) { T* d; RCK(cudaMalloc(&d, std::max<size_t>(1, k) * sizeof(T))); owned.push_back(d); return d; }
    // a copy in st's order, finished on return (cf-af2 builds with a per-thread default stream, which a plain cudaMemcpy
    // would not order against st)
    void copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) { RCK(cudaMemcpyAsync(dst, src, bytes, kind, st)); RCK(cudaStreamSynchronize(st)); }
    template <typename T> T* up(const std::vector<T>& v) { T* d = alloc<T>(v.size()); if (!v.empty()) copy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
    // n atoms starting at start (3n, nm): x0 = start (float), the displacement zero
    void init(int atoms, const std::vector<double>& start) {
        n = atoms; if ((int)start.size() != 3 * n) fail("relax: the start positions are not 3 per atom");
        RCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); RCK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));   // (no tie to the legacy default stream: another thread's work there cannot touch a capture)
        RCK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming)); RCK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
        base = start; x0 = up(std::vector<float>(start.begin(), start.end())); x = alloc<float>(3 * n); f = alloc<float>(3 * n); energy = alloc<double>(1);
        xf = alloc<float4>(n); box = alloc<float4>((n + 31) / 32);
        RCK(cudaMemsetAsync(x, 0, 3 * n * 4, st));
        RCK(cudaMallocHost(&hx, 3 * n * 4)); RCK(cudaMallocHost(&hf, 3 * n * 4)); RCK(cudaMallocHost(&he, 8));
    }
    Pos pos() const { return {x0, x}; }
    double start(int k) const { return (double)(float)base[k]; }   // (x0 as the device holds it)
    virtual void launchPairs() = 0;   // (the pair kernel on st, after rxPrep)
    // the energy and forces at x into energy and f, on st: the bonded terms on a branch beside the pairs (zero: f and
    // energy zeroed first - else already)
    void launchEval(bool zero = true) {
        if (zero) { RCK(cudaMemsetAsync(f, 0, 3 * n * 4, st)); RCK(cudaMemsetAsync(energy, 0, 8, st)); }
        RCK(cudaEventRecord(fork, st)); RCK(cudaStreamWaitEvent(st2, fork, 0));
        if (terms.total()) rxTerms<<<(terms.total() + 127) / 128, 128, 0, st2>>>(terms, pos(), f, energy);
        RCK(cudaEventRecord(join, st2));
        rxPrep<<<(n + 127) / 128, 128, 0, st>>>(n, pos(), xf, box); launchPairs();
        RCK(cudaStreamWaitEvent(st, join, 0));
    }
    // the positions (host, 3n, nm) onto the device, and back
    void putX(const double* in) { for (int k = 0; k < 3 * n; k++) hx[k] = (float)(in[k] - start(k)); copy(x, hx, 3 * n * 4, cudaMemcpyHostToDevice); }
    void getX(double* out) { copy(hx, x, 3 * n * 4, cudaMemcpyDeviceToHost); for (int k = 0; k < 3 * n; k++) out[k] = start(k) + hx[k]; }
    // energy at in (host, 3n, nm); forces into force (host, 3n, kJ/mol/nm)
    double evaluate(const double* in, double* force) {
        if (!graph) {
            cudaGraph_t g; RCK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            RCK(cudaMemcpyAsync(x, hx, 3 * n * 4, cudaMemcpyHostToDevice, st));
            launchEval();
            RCK(cudaMemcpyAsync(hf, f, 3 * n * 4, cudaMemcpyDeviceToHost, st)); RCK(cudaMemcpyAsync(he, energy, 8, cudaMemcpyDeviceToHost, st));
            RCK(cudaStreamEndCapture(st, &g)); RCK(cudaGraphInstantiate(&graph, g, 0)); RCK(cudaGraphDestroy(g));
        }
        for (int k = 0; k < 3 * n; k++) hx[k] = (float)(in[k] - start(k));
        RCK(cudaGraphLaunch(graph, st)); RCK(cudaStreamSynchronize(st)); RCK(cudaGetLastError());
        for (int k = 0; k < 3 * n; k++) force[k] = hf[k];
        return *he;
    }
};

// A System on the device: energy and forces at any positions, the restraints (k to x0 on the restrained atoms) and
// the constraint springs (k, set per call) included. The start is x0.
struct GpuSystem : GpuEval {
    AmberPair amber{}; int4* tiles = nullptr; FSpring* cons = nullptr; int ntl = 0;
    std::vector<FSpring> hcons;
    void setup(const System& S, const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint) {
        init(S.n, x0);
        std::vector<float4> hqse(n); for (int i = 0; i < n; i++) hqse[i] = make_float4((float)(S.q[i] * std::sqrt(138.935456)), (float)(0.5 * S.sig[i]), (float)std::sqrt(4 * S.eps[i]), 0.f);
        std::vector<ulonglong2> hm(n, make_ulonglong2(0, 0)); std::vector<FPair> hp;
        // (the pairs among a disulfide's C-S-S-C, all exceptions, are skipped by a tag the four share: a prediction can put
        // them under 1 A apart, where the pair's rounding, left when it is taken out again, stops the line search)
        for (const Angle& a : S.angles) for (int end : {a.i, a.l})
            if (S.element[a.j] == "S" && S.element[end] == "S") hqse[a.i].w = hqse[a.j].w = hqse[a.l].w = 1.f + std::min(a.j, end);
        auto pairOf = [](int i, int j, double qq, double sig, double eps, float sign) { return FPair{i, j, (float)(138.935456 * qq), (float)sig, (float)(4 * eps), sign}; };
        for (const Exception& e : S.exceptions) {
            const int lo = std::min(e.i, e.j), d = std::abs(e.i - e.j);
            if (d <= EXW) { if (d <= 64) hm[lo].x |= 1ull << (d - 1); else hm[lo].y |= 1ull << (d - 65); }
            else if (hqse[e.i].w == 0 || hqse[e.i].w != hqse[e.j].w) hp.push_back(pairOf(e.i, e.j, S.q[e.i] * S.q[e.j], 0.5 * (S.sig[e.i] + S.sig[e.j]), std::sqrt(S.eps[e.i] * S.eps[e.j]), -1.f));   // (out of the all-pairs sum)
            if (e.qq != 0 || e.eps != 0) hp.push_back(pairOf(e.i, e.j, e.qq, e.sig, e.eps, 1.f));
        }
        std::vector<FSpring> hsp; for (int i = 0; i < n; i++) if (restrain[i]) hsp.push_back({i, -1, 0.f, (float)kRestraint, {(float)(start(3 * i) - x0[3 * i]), (float)(start(3 * i + 1) - x0[3 * i + 1]), (float)(start(3 * i + 2) - x0[3 * i + 2])}});
        for (const Constraint& c : S.cons) hcons.push_back({c.i, c.j, (float)c.d, 0.f, {0, 0, 0}});
        amber = {up(hqse), up(hm)};
        const std::vector<int4> tl = tileList(n); tiles = up(tl); ntl = tl.size();
        cons = up(hcons);
        terms = {up(hp), up(fbonds(S.bonds)), up(fangles(S.angles)), up(ftorsions(S.torsions)), up(hsp), cons,
                 (int)hp.size(), (int)S.bonds.size(), (int)S.angles.size(), (int)S.torsions.size(), (int)hsp.size(), (int)hcons.size()};
    }
    void setConstraintK(double k) { for (auto& c : hcons) c.k = (float)k; if (!hcons.empty()) copy(cons, hcons.data(), hcons.size() * sizeof(FSpring), cudaMemcpyHostToDevice); }
    const char* mask() const { return nullptr; }   // (every atom moves)
    void launchPairs() override { rxTiles<<<(ntl + 3) / 4, 128, 0, st>>>(n, ntl, tiles, xf, pos(), box, amber, f, energy); }
};

// Modeller's hydrogen force field (cleanup.h) on the device: 100 / (r / 0.1)^4 between every pair with a mobile atom
// within 1 nm, the H-parent bonds (0.1 nm, k 1e5) and the X-O-H angles (1.894, k 460.24). The start is x.
struct HydrogenPair {
    static constexpr float cutoff2 = 1.f;
    const char* mobile;
    struct I { char m; }; struct J { char m; };
    __device__ I i(int a) const { return {mobile[a]}; }
    __device__ J j(int a) const { return {mobile[a]}; }
    template <bool> __device__ bool pair(const I& a, const J& b, int, int, float r2, float& e, float& g) const {
        if (!(a.m | b.m) || r2 >= 1.f) return false;
        const float ir2 = 1.f / r2; e = 0.01f * ir2 * ir2; g = 4.f * e * ir2; return true;
    }
};
struct GpuHydrogens : GpuEval {
    HydrogenPair hyd{}; int4* tiles = nullptr; int ntl = 0;
    void setup(const std::vector<char>& mobile, const std::vector<Bond>& b, const std::vector<Angle>& a, const std::vector<double>& x) {
        init(mobile.size(), x);
        hyd = {up(mobile)}; const std::vector<int4> tl = tileList(n, &mobile); tiles = up(tl); ntl = tl.size();
        terms = {nullptr, up(fbonds(b)), up(fangles(a)), nullptr, nullptr, nullptr, 0, (int)b.size(), (int)a.size(), 0, 0, 0};
    }
    const char* mask() const { return hyd.mobile; }   // (only the mobile atoms move)
    void launchPairs() override { if (ntl) rxTiles<<<(ntl + 3) / 4, 128, 0, st>>>(n, ntl, tiles, xf, pos(), box, hyd, f, energy); }
};

}  // namespace omm_relax
