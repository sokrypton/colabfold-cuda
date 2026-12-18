// omm's nonbonded force on an exported system, once: forces written for the reference checkers, and timed.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/nbtest omm/src/nbtest.cu -lcufft -lcuda
//   omm/nbtest --system=<file.ommsys> [--c=9.99] [--degree=7] [--skin=0.1] [--col=0.45] [--P=5] [--c1=12] [--nf=N]
//              [--short] [--out=<forces.bin>] [--reps=200]
//
// --out writes int32 n, the forces as float64 n*3 in the system's atom order, and the energy as float64: the whole
// nonbonded force (pairs, exceptions, mesh, self, background), or with --short the pairs and exceptions alone
// (ref/check_shortrange.py).
#include "../openmm-opt/src/nonbonded.cuh"   // (the engine: openmm-opt, a submodule)
#include <cstring>
#include <string>

using namespace omm;

__global__ void toPosq(int n, const double* pos, const double* q, float4* posq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    posq[i] = make_float4(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], q[i]);
}

static int run(int argc, char** argv) {
    std::string sys_path, out; NonbondedParams prm; bool shortOnly = false; int reps = 200; double scale = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* k) { size_t m = strlen(k); return a.compare(0, m, k) == 0 ? a.substr(m) : std::string(); };
        if (!val("--system=").empty()) sys_path = val("--system=");
        else if (!val("--c=").empty()) prm.c = std::stod(val("--c="));
        else if (!val("--degree=").empty()) prm.degree = std::stoi(val("--degree="));
        else if (!val("--skin=").empty()) prm.skin = std::stod(val("--skin="));
        else if (!val("--skin-h=").empty()) prm.skinH = std::stod(val("--skin-h="));
        else if (!val("--col=").empty()) prm.colw = std::stod(val("--col="));
        else if (!val("--P=").empty()) prm.P = std::stoi(val("--P="));
        else if (!val("--c1=").empty()) prm.c1 = std::stod(val("--c1="));
        else if (!val("--nf=").empty()) prm.nf = std::stoi(val("--nf="));
        else if (a == "--short") shortOnly = true;
        else if (!val("--out=").empty()) out = val("--out=");
        else if (!val("--reps=").empty()) reps = std::stoi(val("--reps="));
        else if (!val("--scale=").empty()) scale = std::stod(val("--scale="));
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (sys_path.empty()) { fprintf(stderr, "--system=<file.ommsys> is required\n"); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    const int n = hs.n;
    Nonbonded nb; nb.setup(hs, prm);
    if (scale != 1) {   // --scale: the box and the positions scaled after setup (the engine's setBox: a barostat's move)
        double b[3]; for (int k = 0; k < 3; k++) b[k] = hs.box[k] * scale;
        for (double& x : hs.pos) x *= scale;
        nb.setBox(b);
    }
    double *dpos, *dq; float4 *posq, *f;
    CK(cudaMalloc(&dpos, 3 * n * 8)); CK(cudaMalloc(&dq, n * 8)); CK(cudaMalloc(&posq, n * sizeof(float4))); CK(cudaMalloc(&f, n * sizeof(float4)));
    CK(cudaMemcpy(dpos, hs.pos.data(), 3 * n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq, hs.q.data(), n * 8, cudaMemcpyHostToDevice));
    toPosq<<<(n + 255) / 256, 256>>>(n, dpos, dq, posq);
    cudaStream_t st = 0;
    nb.rebuild(posq, st); nb.gather(posq, st); nb.relistIfNotTaken(posq, st);   // (a layout that did not fit: the old one's lists)
    CK(cudaDeviceSynchronize()); nb.checkFlags("rebuild");
    std::vector<int> hl(nb.maxGroups); CK(cudaMemcpy(hl.data(), nb.llen, nb.maxGroups * 4, cudaMemcpyDeviceToHost));
    long long tot = 0; int mx = 0; for (int v : hl) { tot += v; mx = std::max(mx, v); }
    printf("%d atoms, %d x %d columns of %.3f x %.3f nm, list %lld entries (max %d), mesh %d x %d x %d (P %d, c1 %g), self %.2f, background %.2f kJ/mol\n",
           n, nb.ncx, nb.ncy, nb.colwx, nb.colwy, tot, mx, nb.nm[0], nb.nm[1], nb.nm[2], prm.P, prm.c1, nb.eSelf, nb.eBg);

    CK(cudaMemset(f, 0, n * sizeof(float4)));
    if (shortOnly) {
        CK(cudaMemset(nb.fslot, 0, nb.maxSlots * sizeof(float4))); CK(cudaMemset(nb.energy, 0, 8));
        nb.pairs(true, 0);
        exceptionForces<<<(nb.nexc + 255) / 256, 256>>>(nb.nexc, nb.ei, nb.ej, nb.eprm, nb.inv, nb.spos, nb.img, nb.fslot, nb.energy, nb.sc6, (float)nb.prm.ljBeta);   // (as forces() calls it)
    } else nb.forces(true, st);
    nb.addForces(f, st);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); nb.checkFlags("forces");
    double en; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost));
    if (!shortOnly) en += nb.eSelf + nb.eBg;
    printf("%s energy %.3f kJ/mol\n", shortOnly ? "short-range" : "nonbonded", en);
    if (!out.empty()) {
        std::vector<float4> hf(n); CK(cudaMemcpy(hf.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        std::vector<double> F(3 * (size_t)n);
        for (int i = 0; i < n; i++) { F[3 * i] = hf[i].x; F[3 * i + 1] = hf[i].y; F[3 * i + 2] = hf[i].z; }
        FILE* fo = fopen(out.c_str(), "wb"); fwrite(&n, 4, 1, fo); fwrite(F.data(), 8, F.size(), fo); fwrite(&en, 8, 1, fo); fclose(fo);
    }
    // timing: the step's nonbonded work (forces only) as a captured graph, and the rebuild
    cudaStream_t s2; CK(cudaStreamCreate(&s2));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s2, cudaStreamCaptureModeGlobal));
    nb.gather(posq, s2); nb.forces(false, s2); nb.addForces(f, s2);
    CK(cudaStreamEndCapture(s2, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    for (int r = 0; r < 10; r++) CK(cudaGraphLaunch(ge, s2));
    CK(cudaEventRecord(t0, s2)); for (int r = 0; r < reps; r++) CK(cudaGraphLaunch(ge, s2)); CK(cudaEventRecord(t1, s2));
    CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventRecord(t0, s2)); for (int r = 0; r < 20; r++) nb.rebuild(posq, s2); CK(cudaEventRecord(t1, s2));
    CK(cudaEventSynchronize(t1)); float mr; CK(cudaEventElapsedTime(&mr, t0, t1));
    CK(cudaEventRecord(t0, s2));
    for (int r = 0; r < reps; r++) nb.pairs(false, s2);
    CK(cudaEventRecord(t1, s2)); CK(cudaEventSynchronize(t1)); float mp; CK(cudaEventElapsedTime(&mp, t0, t1));
    printf("nonbonded step (graph, forces only) %.1f us; pair kernel alone %.1f us; rebuild %.1f us\n", ms / reps * 1e3, mp / reps * 1e3, mr / 20 * 1e3);
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions: stop with the message)
    try { return run(argc, argv); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
