// omm-md: molecular dynamics on an exported OpenMM system, NVT, Langevin middle integration - OpenMM's physics, omm's
// kernels. The nonbonded force is ESP (nonbonded.cuh), the bonded ones OpenMM's forms (bonded.cuh), the integrator and
// constraints integrate.cuh.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/omm-md omm/src/md.cu -lcufft -lcuda  (CUDA 12.4 or later: graph conditionals)
//   omm/omm-md --system=<file.ommsys> [--steps=10000] [--dt=0.002] [--temperature=300] [--friction=1] [--seed=1]
//              [--graph=50] [--report=1000] [--tolerance=1e-5] [--check]
//              [nonbonded: --skin=S --skin-h=S --overflow=N --c=9.99 --P=5 --c1=12 --col=0.45 --nf=N]
//
// --check: forces at the starting positions against OpenMM's (the export's references); then, after a warm-up, 2,000
// steps of dynamics, which fail unless the temperature changes from report to report and stays near --temperature, the
// constraints hold to --tolerance and the list is rebuilt; then the dynamics until a step hands on overflow atoms, and that step's
// nonbonded forces against a fresh list's.
// The list holds every pair within cutoff + the two atoms' half skins (--skin for heavy atoms, --skin-h for hydrogens,
// nm). An atom past its half skin since the list was built is an overflow atom the next step: its pairs leave the pair
// kernel and are computed directly; past --overflow of them the list is rebuilt (0: rebuilt at the first, OpenMM's
// criterion). Whichever of the skins and --overflow is not given is chosen by timing at the start. The atoms are
// re-sorted into their columns every --graph steps, the length of the CUDA graph that is replayed.
#include "../openmm-opt/src/nonbonded.cuh"   // (the engine: openmm-opt, a submodule)
#include "../openmm-opt/src/bonded.cuh"
#include "../openmm-opt/src/integrate.cuh"
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <numeric>
#include <set>

using namespace omm;

static int run(int argc, char** argv) {
    std::string sys_path; NonbondedParams prm;
    bool autoSkin = true, autoCap = true;   // chosen by timing unless given: the skins (--skin, --skin-h), the overflow cap (--overflow)
    int ovCap = 0;
    long long steps = 10000; int K = 50, report = 1000; double dt = 0.002, T = 300, gamma = 1.0, tol = 1e-5; unsigned seed = 1; bool check = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* k) { size_t m = strlen(k); return a.compare(0, m, k) == 0 ? a.substr(m) : std::string(); };
        if (a == "--help" || a == "-h") { printf("usage: omm-md --system=<file.ommsys> [--steps=10000] [--dt=0.002] [--temperature=300] [--friction=1] [--seed=1]\n"
               "              [--report=1000] [--graph=50] [--tolerance=1e-5] [--check]\n"
               "  (advanced: --skin= --skin-h= --overflow= --c= --P= --c1= --col= --nf= --sorted; see omm/README.md)\n"); return 0; }
        if (!val("--system=").empty()) sys_path = val("--system=");
        else if (!val("--steps=").empty()) steps = std::stoll(val("--steps="));
        else if (!val("--dt=").empty()) dt = std::stod(val("--dt="));
        else if (!val("--temperature=").empty()) T = std::stod(val("--temperature="));
        else if (!val("--friction=").empty()) gamma = std::stod(val("--friction="));
        else if (!val("--seed=").empty()) seed = std::stoul(val("--seed="));
        else if (!val("--graph=").empty()) K = std::stoi(val("--graph="));
        else if (!val("--report=").empty()) report = std::stoi(val("--report="));
        else if (!val("--tolerance=").empty()) tol = std::stod(val("--tolerance="));
        else if (a == "--check") check = true;
        else if (!val("--skin=").empty()) { prm.skin = std::stod(val("--skin=")); autoSkin = false; }
        else if (!val("--skin-h=").empty()) { prm.skinH = std::stod(val("--skin-h=")); autoSkin = false; }
        else if (!val("--overflow=").empty()) { ovCap = std::stoi(val("--overflow=")); autoCap = false; }
        else if (!val("--c=").empty()) prm.c = std::stod(val("--c="));
        else if (!val("--P=").empty()) prm.P = std::stoi(val("--P="));
        else if (!val("--c1=").empty()) prm.c1 = std::stod(val("--c1="));
        else if (!val("--col=").empty()) prm.colw = std::stod(val("--col="));
        else if (!val("--nf=").empty()) prm.nf = std::stoi(val("--nf="));
        else if (a == "--sorted") prm.sorted = true;
        else { fprintf(stderr, "Error: unknown argument %s (--help)\n", a.c_str()); return 1; }
    }
    if (prm.sorted) { autoSkin = autoCap = false; ovCap = 0; }   // (no list: no skins, no overflow atoms)
    if (sys_path.empty()) { fprintf(stderr, "Error: --system=<file.ommsys> is required (--help)\n"); return 1; }
    if (report % K) { fprintf(stderr, "--report must be a multiple of --graph\n"); return 1; }
    if (!check && steps <= report) { fprintf(stderr, "--steps (%lld) must be past --report (%d): the first report interval warms up untimed\n", steps, report); return 1; }
    if (K < 2 || K % 2) { fprintf(stderr, "--graph must be even and at least 2 (the momentum sums alternate)\n"); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    if (!hs.full) { fprintf(stderr, "%s has no bonded terms or masses: re-export it with omm/tools/export_system.py\n", sys_path.c_str()); return 1; }
    const int n = hs.n;
    if (ovCap < 0 || ovCap > EXCAP) { fprintf(stderr, "--overflow takes 0 to %d\n", EXCAP); return 1; }
    Nonbonded nb; nb.setup(hs, prm); nb.ovCap = ovCap;

    // bonded terms
    std::vector<BondTerm> hb; std::vector<AngleTerm> ha; std::vector<TorsionTerm> ht;
    for (size_t k = 0; k < hs.bi.size(); k++) hb.push_back({hs.bi[k], hs.bj[k], (float)hs.br0[k], (float)hs.bk[k]});
    for (size_t k = 0; k < hs.ai.size(); k++) ha.push_back({hs.ai[k], hs.aj[k], hs.ak[k], (float)hs.at0[k], (float)hs.akk[k]});
    for (size_t k = 0; k < hs.ti.size(); k++) ht.push_back({hs.ti[k], hs.tj[k], hs.tk[k], hs.tl[k], hs.tn[k], (float)hs.tph[k], (float)hs.tkk[k]});
    const int nB = hb.size(), nA = ha.size(), nT = ht.size(), nBonded = nB + nA + nT;
    BondTerm* dB; AngleTerm* dA; TorsionTerm* dT;
    CK(cudaMalloc(&dB, std::max(1, nB) * sizeof(BondTerm))); CK(cudaMalloc(&dA, std::max(1, nA) * sizeof(AngleTerm))); CK(cudaMalloc(&dT, std::max(1, nT) * sizeof(TorsionTerm)));
    CK(cudaMemcpy(dB, hb.data(), nB * sizeof(BondTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dA, ha.data(), nA * sizeof(AngleTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dT, ht.data(), nT * sizeof(TorsionTerm), cudaMemcpyHostToDevice));

    std::vector<ExceptionTerm> hxAll, hxFree;
    { std::set<std::pair<int, int>> constrained;
      for (size_t k = 0; k < hs.ci.size(); k++) constrained.insert({std::min(hs.ci[k], hs.cj[k]), std::max(hs.ci[k], hs.cj[k])});
      for (int e = 0; e < hs.nexc; e++) {
          ExceptionTerm t{hs.ei[e], hs.ej[e], (float)hs.eqq[e], (float)hs.esig[e], (float)hs.eeps[e]};
          hxAll.push_back(t);
          // an exception between two atoms a constraint joins acts along the constrained bond, and the constraint takes
          // that component out of the motion exactly: dynamics skips it (energy reports and --check keep it)
          if (!constrained.count({std::min(t.i, t.j), std::max(t.i, t.j)})) hxFree.push_back(t);
      } }
    TermSet tsAll, tsDyn; tsAll.build(n, hb, ha, ht, hxAll); tsDyn.build(n, hb, ha, ht, hxFree);
    nb.exceptionsHere = false;

    // constraint clusters: connected components of the constraint graph
    std::vector<int> parent(n); std::iota(parent.begin(), parent.end(), 0);
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    for (size_t k = 0; k < hs.ci.size(); k++) parent[root(hs.ci[k])] = root(hs.cj[k]);
    std::vector<int> clusterOf(n, -1); std::vector<Cluster> hc;
    for (size_t k = 0; k < hs.ci.size(); k++) {
        int r = root(hs.ci[k]);
        if (clusterOf[r] < 0) { clusterOf[r] = hc.size(); Cluster C{}; C.na = 0; C.nc = 0; hc.push_back(C); }
        Cluster& C = hc[clusterOf[r]];
        auto local = [&](int a) { for (int t = 0; t < C.na; t++) if (C.atom[t] == a) return t;
                                  if (C.na == 4) { fprintf(stderr, "a constraint cluster of more than 4 atoms (atom %d)\n", a); exit(1); }
                                  C.atom[C.na] = a; return C.na++; };
        if (C.nc == 3) { fprintf(stderr, "a constraint cluster of more than 3 constraints (atoms %d, %d)\n", hs.ci[k], hs.cj[k]); exit(1); }
        int p = local(hs.ci[k]), q = local(hs.cj[k]);
        C.ca[C.nc] = p; C.cb[C.nc] = q; C.d2[C.nc] = hs.cd[k] * hs.cd[k]; C.nc++;
    }
    // waters: three atoms, three constraints, two of one length meeting at the oxygen - SETTLE
    for (Cluster& C : hc) {
        C.water = 0;
        if (C.na != 3 || C.nc != 3) continue;
        int deg[3] = {0, 0, 0}; for (int k = 0; k < 3; k++) { deg[C.ca[k]]++; deg[C.cb[k]]++; }
        int o = -1; for (int t = 0; t < 3; t++) if (hs.mass[C.atom[t]] > 10) o = t;
        if (o < 0) continue;
        double dOH = -1, dHH = -1; bool ok = true;
        for (int k = 0; k < 3; k++) {
            double d = std::sqrt(C.d2[k]);
            if (C.ca[k] == o || C.cb[k] == o) { if (dOH < 0) dOH = d; else if (std::fabs(d - dOH) > 1e-9) ok = false; }
            else dHH = d;
        }
        int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
        if (!ok || dHH < 0 || std::fabs(hs.mass[C.atom[h1]] - hs.mass[C.atom[h2]]) > 1e-9) continue;
        int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
        // re-index the constraints for the new atom order
        for (int k = 0; k < 3; k++) { auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); }; C.ca[k] = rm(C.ca[k]); C.cb[k] = rm(C.cb[k]); }
        C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2];
        C.water = 1; C.dOH = dOH; C.dHH = dHH;
    }
    // every other cluster must be a STAR: one atom in all its bonds, local 0, bond k = (0, k+1) - the integrator's shapes
    for (Cluster& C : hc) {
        if (C.water) continue;
        int centre = -1;
        for (int t = 0; t < C.na && centre < 0; t++) { bool all = true; for (int k = 0; k < C.nc; k++) all &= (C.ca[k] == t || C.cb[k] == t); if (all) centre = t; }
        if (centre < 0 || C.na != C.nc + 1) { fprintf(stderr, "a constraint cluster that is neither a water nor a star (atom %d): omm-md's integrator takes those two shapes\n", C.atom[0]); return 1; }
        Cluster S = C; int at[4]; double d2[3]; at[0] = C.atom[centre];
        for (int k = 0; k < C.nc; k++) { int other = C.ca[k] == centre ? C.cb[k] : C.ca[k]; at[k + 1] = C.atom[other]; d2[k] = C.d2[k]; }
        for (int t = 0; t < C.na; t++) S.atom[t] = at[t];
        for (int k = 0; k < C.nc; k++) { S.ca[k] = 0; S.cb[k] = k + 1; S.d2[k] = d2[k]; }
        C = S;
    }
    const int nCl = hc.size();
    int nWater = 0; for (auto& C : hc) nWater += C.water;
    // units for the fused step: every cluster, then every atom in none
    std::vector<Cluster> hu = hc;
    { std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
      for (int i = 0; i < n; i++) if (!inCl[i]) { Cluster U{}; U.atom[0] = i; U.na = 1; U.nc = 0; U.water = 0; hu.push_back(U); } }
    const int nU = hu.size();
    // (the fused step's own form of them: integrate.cuh's Unit and UnitShape)
    std::vector<Unit> hUnit(nU); std::vector<UnitShape> hShape;
    { std::map<std::vector<double>, int> seen;
      for (int u = 0; u < nU; u++) { const Cluster& C = hu[u]; UnitShape S{}; S.na = C.na; S.nc = C.nc; S.water = C.water; S.dOH = C.dOH; S.dHH = C.dHH;
        std::vector<double> key = {(double)C.na, (double)C.nc, (double)C.water, C.dOH, C.dHH};
        for (int k = 0; k < 3; k++) { S.d2[k] = k < C.nc ? C.d2[k] : 0.f; key.push_back(S.d2[k]); }
        for (int a = 0; a < 4; a++) { S.w[a] = a < C.na && hs.mass[C.atom[a]] > 0 ? 1 / hs.mass[C.atom[a]] : 0; key.push_back(S.w[a]); hUnit[u].atom[a] = C.atom[a < C.na ? a : 0];
                                      S.m[a] = S.w[a] != 0 ? 1 / S.w[a] : 0; S.sw[a] = std::sqrt(S.w[a]); }   // (the step's masses and noise scales, from w)
        auto it = seen.find(key); if (it == seen.end()) { it = seen.emplace(key, (int)hShape.size()).first; hShape.push_back(S); }
        hUnit[u].shape = it->second; } }
    Unit* dU; CK(cudaMalloc(&dU, nU * sizeof(Unit))); CK(cudaMemcpy(dU, hUnit.data(), nU * sizeof(Unit), cudaMemcpyHostToDevice));
    UnitShape* dShape; CK(cudaMalloc(&dShape, hShape.size() * sizeof(UnitShape))); CK(cudaMemcpy(dShape, hShape.data(), hShape.size() * sizeof(UnitShape), cudaMemcpyHostToDevice));
    Cluster* dC; CK(cudaMalloc(&dC, std::max(1, nCl) * sizeof(Cluster))); CK(cudaMemcpy(dC, hc.data(), nCl * sizeof(Cluster), cudaMemcpyHostToDevice));

    // state
    std::vector<double> invm(n), totalMass(1, 0);
    for (int i = 0; i < n; i++) { invm[i] = hs.mass[i] > 0 ? 1 / hs.mass[i] : 0; totalMass[0] += hs.mass[i]; }
    const double kB = 0.00831446261815324;     // kJ/mol/K
    std::vector<double3> hv(n);
    { std::mt19937_64 rng(seed); std::normal_distribution<double> N(0, 1); double px = 0, py = 0, pz = 0;
      for (int i = 0; i < n; i++) { double s = invm[i] > 0 ? std::sqrt(kB * T * invm[i]) : 0; hv[i] = make_double3(s * N(rng), s * N(rng), s * N(rng));
                                    px += hs.mass[i] * hv[i].x; py += hs.mass[i] * hv[i].y; pz += hs.mass[i] * hv[i].z; }
      for (int i = 0; i < n; i++) { hv[i].x -= px / totalMass[0]; hv[i].y -= py / totalMass[0]; hv[i].z -= pz / totalMass[0]; } }
    double3 *x, *xp, *xu, *v; double *dinvm, *dmass, *dq, *mom, *ke, *P; float4 *posq, *f; unsigned long long* step;
    CK(cudaMalloc(&x, n * sizeof(double3))); CK(cudaMalloc(&xp, n * sizeof(double3))); CK(cudaMalloc(&xu, n * sizeof(double3))); CK(cudaMalloc(&v, n * sizeof(double3)));
    CK(cudaMalloc(&dinvm, n * 8)); CK(cudaMalloc(&dmass, n * 8)); CK(cudaMalloc(&dq, n * 8)); CK(cudaMalloc(&mom, 3 * 8)); CK(cudaMalloc(&P, (3 + 4 * PBINS) * 8)); CK(cudaMemset(P, 0, (3 + 4 * PBINS) * 8)); CK(cudaMalloc(&ke, 8));   // (P: the momentum's total, then the bins a step adds into)
    CK(cudaMalloc(&posq, n * sizeof(float4))); CK(cudaMalloc(&f, n * sizeof(float4))); CK(cudaMalloc(&step, 8)); CK(cudaMemset(step, 0, 8));
    { std::vector<double3> hx(n); std::vector<float4> hp(n);
      for (int i = 0; i < n; i++) { hx[i] = make_double3(hs.pos[3 * i], hs.pos[3 * i + 1], hs.pos[3 * i + 2]); hp[i] = make_float4(hx[i].x, hx[i].y, hx[i].z, hs.q[i]); }
      CK(cudaMemcpy(x, hx.data(), n * sizeof(double3), cudaMemcpyHostToDevice)); CK(cudaMemcpy(posq, hp.data(), n * sizeof(float4), cudaMemcpyHostToDevice)); }
    CK(cudaMemcpy(v, hv.data(), n * sizeof(double3), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinvm, invm.data(), n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dmass, hs.mass.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hs.q.data(), n * 8, cudaMemcpyHostToDevice));
    IntegratorConsts ic{}; ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-gamma * dt); ic.kT = kB * T; ic.seed = seed; ic.tol = tol;
    ic.bn = std::sqrt(ic.kT * (1 - ic.a * ic.a));   // (the noise's scale before an atom's sqrt(1/m))
    for (int k = 0; k < 3; k++) { ic.L[k] = hs.box[k]; ic.invL[k] = 1 / hs.box[k]; ic.off[k] = hs.boxOff[k]; }   // (off: a triclinic box's)
    CK(cudaMemcpyToSymbol(IC, &ic, sizeof ic));
    const int dof = 3 * n - (int)hs.ci.size() - 3;
    printf("%zu of %d exceptions along constraints (left out of the dynamics)\n", hxAll.size() - hxFree.size(), hs.nexc);
    printf("%d atoms, %d bonds, %d angles, %d torsions, %zu constraints in %d clusters (%d waters by SETTLE), %d degrees of freedom; box %.3f x %.3f x %.3f nm, mesh %d x %d x %d, skin %.2f nm (hydrogens %.2f)\n",
           n, nB, nA, nT, hs.ci.size(), nCl, nWater, dof, nb.box[0], nb.box[1], nb.box[2], nb.nm[0], nb.nm[1], nb.nm[2], prm.skin, prm.skinH);

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int B = 256, gN = (n + B - 1) / B, gC = (nCl + B - 1) / B, gBd = (nBonded + B - 1) / B;
    // every force once, with energy if asked (reports, --check): system-order f gets the bonded terms, the exceptions and
    // the slot forces. bondedE gets the bonded terms' and the exceptions' energy.
    auto forcesAll = [&](bool withEnergy, double* bondedE) {
        nb.rebuild(posq, st);     // the lists from here (a step's may hold overflow atoms, which only the dynamics handle)
        nb.gather(posq, st);
        nb.relistIfNotTaken(posq, st);   // (a layout that did not fit is not taken: the old one's lists from where the atoms are)
        nb.forces(withEnergy, st);
        const TermSet& T = tsAll;
        if (withEnergy) { CK(cudaMemsetAsync(bondedE, 0, 8, st)); termForces<true><<<(T.nTerms + 255) / 256, 256, 0, st>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, bondedE); }
        else termForces<false><<<(T.nTerms + 255) / 256, 256, 0, st>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, nullptr);
        CK(cudaMemsetAsync(f, 0, n * sizeof(float4), st)); sumSlotsChunk<<<((T.nSlots + SCH - 1) / SCH * 32 + 127) / 128, 128, 0, st>>>(T.nSlots, T.slot, f);
        nb.addForces(f, st);
    };
    double* bondedE; CK(cudaMalloc(&bondedE, 8));
    // the potential and the temperature (reports, --check), and the worst constraint, |r^2 - d^2| / d^2
    auto measure = [&](double& pe, double& temp) {
        forcesAll(true, bondedE);
        CK(cudaMemsetAsync(ke, 0, 8, st)); kinetic<<<gN, B, 0, st>>>(n, v, dmass, ke);
        CK(cudaStreamSynchronize(st)); CK(cudaGetLastError()); nb.checkFlags("run");
        double en, eb, k; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&k, ke, 8, cudaMemcpyDeviceToHost));
        pe = en + nb.eSelf + nb.eBg + eb + hs.disp / (nb.box[0] * nb.box[1] * nb.box[2]); temp = 2 * k / (dof * kB);   // (+ the dispersion correction; the
        // kinetic energy from the integrator's half-step velocities, as OpenMM reports its LangevinMiddleIntegrator's)
    };
    unsigned* cerr; CK(cudaMalloc(&cerr, 4));
    auto worstConstraint = [&]() {
        CK(cudaMemsetAsync(cerr, 0, 4, st)); constraintError<<<gC, B, 0, st>>>(nCl, dC, x, cerr);
        unsigned ce; CK(cudaMemcpyAsync(&ce, cerr, 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
        float cef; memcpy(&cef, &ce, 4); return (double)cef;
    };
    nb.rebuild(posq, st);
    // the starting velocities obey the constraints
    constrainVelocities<<<gC, B, 0, st>>>(nCl, dC, x, dinvm, v);

    bool checkDynamics = false;
    if (check) {
        forcesAll(true, bondedE); CK(cudaStreamSynchronize(st)); nb.checkFlags("check");
        std::vector<float4> hf(n); CK(cudaMemcpy(hf.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double en, eb; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost));
        en += nb.eSelf + nb.eBg;
        // the bonded terms alone (the old by-term kernel), against OpenMM's all-force minus its nonbonded
        CK(cudaMemset(f, 0, n * sizeof(float4)));
        bondedForces<false><<<gBd, B>>>(nB, dB, nA, dA, nT, dT, posq, f, nullptr);
        std::vector<float4> hfb(n); CK(cudaMemcpy(hfb.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double s1 = 0, s2 = 0, b1 = 0, b2 = 0;
        for (int i = 0; i < n; i++) {
            double r[3] = {hs.all_force[3 * i], hs.all_force[3 * i + 1], hs.all_force[3 * i + 2]}, g[3] = {hf[i].x, hf[i].y, hf[i].z};
            double gb[3] = {hfb[i].x, hfb[i].y, hfb[i].z};
            for (int k = 0; k < 3; k++) {
                s1 += (g[k] - r[k]) * (g[k] - r[k]); s2 += r[k] * r[k];
                double rb = r[k] - hs.ref_force[3 * i + k]; b1 += (gb[k] - rb) * (gb[k] - rb); b2 += rb * rb;
            }
        }
        printf("bonded (by term) vs OpenMM: force rel RMS %.2e\n", std::sqrt(b1 / b2));
        printf("all forces vs OpenMM: energy %.3f vs %.3f kJ/mol (diff %+.3f), force rel RMS %.2e\n", en + eb, hs.all_energy, en + eb - hs.all_energy, std::sqrt(s1 / s2));
        checkDynamics = true;
    }

    // K steps as one graph: the atoms re-sorted into columns at its start, then each step relists if an atom moved half
    // the skin the step before (early-exit kernels on a flag; the flags alternate with the step's parity, and the gather
    // clears the one the next step's integration will set)
    unsigned long long* nrebuild; CK(cudaMalloc(&nrebuild, 8)); CK(cudaMemset(nrebuild, 0, 8));
    constexpr int FL = 2 + EXCAP;   // a step's flags: relist, the overflow count, the overflow atoms (pairlist.cuh)
    int* flags; CK(cudaMalloc(&flags, 2 * FL * 4)); CK(cudaMemset(flags, 0, 2 * FL * 4));
    int* bwork; CK(cudaMalloc(&bwork, 16)); CK(cudaMemset(bwork, 0, 16));   // (the bonded kernel's term counter, zeroed by each step's gather)
    int nSM = 0; CK(cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, 0));
    int perSM = 2048; CK(cudaDeviceGetAttribute(&perSM, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
    const int lanes = stepLanes(nU, nSM, perSM);   // (the step kernel's threads a unit, 4 or 1: integrate.cuh)
    cudaGraphExec_t ge = nullptr;
    auto capture = [&]() {
    if (ge) CK(cudaGraphExecDestroy(ge));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    nb.rebuild(posq, st);
    for (int s = 0; s < K; s++) {
        double* Pprev = P; double* Pnext = P + 3;   // (the last step's total, summed by the gather; this step's bins)
        int* seen = flags + (s + 1) % 2 * FL;     // set by the step before
        int* mine = flags + s % 2 * FL;           // this step's integration sets it; cleared here first
        nb.gatherAndClear(posq, f, n, st, StepStart{mine, step, P, nullptr, P + 3, bwork});
        if (s > 0) nb.beforePairs = [&](cudaStream_t s1) { nb.relist(posq, s1, seen, nrebuild); };
        else nb.beforePairs = [&](cudaStream_t s1) { nb.relistIfNotTaken(posq, s1); };   // (the re-sort's layout, if it did not fit: the old one's lists)
        nb.extra = [&](cudaStream_t s2) { const TermSet& T = tsDyn;
                                          const int plain = (T.nTerms + 255) / 256; const bool persistent = plain > 16 * nSM;   // (bonded.cuh: where the plain grid is many times what the device holds)
                                          termForces<false><<<persistent ? nSM : plain, 256, 0, s2>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, nullptr, persistent ? bwork : nullptr);
                                          sumSlotsChunk<<<((T.nSlots + SCH - 1) / SCH * 32 + 127) / 128, 128, 0, s2>>>(T.nSlots, T.slot, f); };
        nb.overflow = s > 0 && nb.ovCap > 0 ? seen : nullptr;     // (a graph starts with a rebuild: nothing overflows)
        nb.forces(false, st, true);
        nb.extra = nullptr; nb.beforePairs = nullptr; nb.overflow = nullptr;
        StepArgs sa{nU, dU, dShape, x, v, f, nb.fslot, nb.inv, posq, nb.sorted ? nullptr : nb.ref, (float)(0.25 * prm.skin * prm.skin), mine, Pprev, Pnext, 1.0 / totalMass[0], step,
                    nb.sortRef, nb.driftBits, nb.ovCap};
        sa.blown = nb.blown; { const double w = std::min({nb.width(0), nb.width(1), nb.width(2)}); sa.far2 = (float)(0.25 * w * w); }
        if (lanes == 4) stepUnits<4><<<(4 * nU + 31) / 32, 32, 0, st>>>(sa);
        else stepUnits<1><<<(nU + 31) / 32, 32, 0, st>>>(sa);
    }
    CK(cudaGetLastError());   // (a launch refused while capturing is left out of the graph: said here, not run without)
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
    };
    capture();
    // --check, the dynamics: 2,000 steps after a warm-up of 2,500, reported every 500 (the warm-up: an export's positions
    // need not meet the constraints - ApoA1's are 6.5e-2 off - and the first steps snap them, cooling the system for a few
    // ps; the normal run's skin trials do the same before its step 0). Each report's temperature and potential must
    // differ from the last's (a step kernel that moved nothing passed the force checks), every temperature be within 10%
    // of --temperature and their mean within 5%, the worst constraint stay under --tolerance (|r^2 - d^2| / d^2), and,
    // with a list, the list be rebuilt at least once (overflow atoms off unless --overflow is given: a relist at the
    // first atom past its half skin)
    if (checkDynamics) {
        const int every = std::max(1, 500 / K) * K, nrep = 4;
        nb.ovCap = autoCap ? 0 : ovCap; capture();
        const int warm = std::max(1, 2500 / K) * K;
        for (int g = 0; g < warm / K; g++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st)); nb.checkFlags("check"); CK(cudaMemset(nrebuild, 0, 8));
        double pePrev, tPrev; measure(pePrev, tPrev);
        printf("dynamics: after a %d-step warm-up: step 0  potential %.1f kJ/mol  temperature %.2f K  worst constraint %.1e\n", warm, pePrev, tPrev, worstConstraint());
        bool ok = true; double sumT = 0;
        for (int r = 1; r <= nrep; r++) {
            for (int g = 0; g < every / K; g++) CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st)); nb.checkFlags("check");
            double pe, temp; measure(pe, temp); const double ce = worstConstraint();
            printf("dynamics: step %d  potential %.1f kJ/mol  temperature %.2f K  worst constraint %.1e\n", r * every, pe, temp, ce);
            if (!(pe != pePrev && temp != tPrev)) { fprintf(stderr, "omm --check: the dynamics did not move (step %d: the potential or the temperature as at the report before)\n", r * every); ok = false; }
            if (!(std::fabs(temp - T) <= 0.1 * T)) { fprintf(stderr, "omm --check: temperature %.2f K at step %d, more than 10%% from %.2f K\n", temp, r * every, T); ok = false; }
            if (!(ce < tol)) { fprintf(stderr, "omm --check: worst constraint %.1e at step %d, not under the tolerance %.1e\n", ce, r * every, tol); ok = false; }
            sumT += temp; pePrev = pe; tPrev = temp;
        }
        if (!(std::fabs(sumT / nrep - T) <= 0.05 * T)) { fprintf(stderr, "omm --check: mean temperature %.2f K, more than 5%% from %.2f K\n", sumT / nrep, T); ok = false; }
        unsigned long long hr; CK(cudaMemcpy(&hr, nrebuild, 8, cudaMemcpyDeviceToHost));
        if (!nb.sorted) {
            printf("dynamics: the list rebuilt %llu times in %d steps\n", hr, nrep * every);
            if (hr == 0) { fprintf(stderr, "omm --check: the list was never rebuilt in %d steps\n", nrep * every); ok = false; }
        }
        if (!ok) return 1;
        printf("dynamics: passed\n");
    }
    // --check, the dynamics' half: run until a step hands the next overflow atoms (atoms past their half skin, with no
    // relist), then the nonbonded forces that step would compute - the list as it stands, the overflow atoms by
    // overflowForces - against a fresh list's
    if (checkDynamics && nb.sorted) { printf("(the sorted layout: no list, no overflow atoms to check)\n"); return 0; }
    if (checkDynamics) {
        if (autoCap) nb.ovCap = EXCAP;   // (the check needs overflow atoms; a given --overflow is kept)
        capture();
        // a graph's last step is read: with relists at fixed points in the graph, a length can end each one just after a
        // relist, with nothing past its half skin yet - so several lengths
        int hf[2] = {0, 0}, runs = 0; int* last = nullptr;
        for (int Kc : {10, 20, 30, 50, 100}) {
            K = Kc; capture(); last = flags + (K - 1) % 2 * FL;
            for (int r = 0; r < 20; r++) {
                CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); nb.checkFlags("check"); runs++;
                CK(cudaMemcpy(hf, last, 8, cudaMemcpyDeviceToHost));
                if (!hf[0] && hf[1] > 0) break;
            }
            if (!hf[0] && hf[1] > 0) break;
        }
        if (hf[0] || hf[1] == 0) { fprintf(stderr, "omm --check: no step with overflow atoms and no relist in %d graphs\n", runs); return 1; }
        std::vector<float4> a(n), b(n);
        auto nonbondedOnly = [&](const int* ov, std::vector<float4>& out) {
            nb.gather(posq, st); if (!ov) nb.relistIfNotTaken(posq, st);   // (after a rebuild: its layout, or the old one's lists)
            nb.overflow = ov; nb.forces(false, st); nb.overflow = nullptr;
            CK(cudaMemsetAsync(f, 0, n * sizeof(float4), st)); nb.addForces(f, st); CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(out.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        };
        nonbondedOnly(last, a);
        nb.rebuild(posq, st); nonbondedOnly(nullptr, b);
        double s1 = 0, s2 = 0;
        for (int i = 0; i < n; i++) { double d[3] = {a[i].x - b[i].x, a[i].y - b[i].y, a[i].z - b[i].z}; s1 += d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; s2 += (double)b[i].x * b[i].x + (double)b[i].y * b[i].y + (double)b[i].z * b[i].z; }
        printf("overflow atoms vs a fresh list (%d atoms past their half skin, after %d graphs): nonbonded force rel RMS %.2e\n", hf[1], runs, std::sqrt(s1 / s2));
        return 0;
    }
    // the skins, chosen by timing: the cost of a step is the pair kernel's (growing with the skin) and the list's rebuilds
    // (fewer with it), and where they balance depends on the system and the time step - 0.05 / 0.15 nm on ApoA1 at 2 fs,
    // 0.08 / 0.15 on STMV, 0.15 / 0.2 on ApoA1 at 4 fs. Each trial runs whole graphs for at least 0.15 s (and two), the
    // first graph of a trial untimed.
    if (autoSkin || autoCap) {
        auto trial = [&](double sk, double skH) {
            nb.setSkins(hs, sk, skH); capture();
            CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); nb.checkFlags("skin trial");
            auto a = std::chrono::steady_clock::now(); int runs = 0; double t = 0;
            while (runs < 2 || t < 0.15) { CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); runs++; t = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); }
            nb.checkFlags("skin trial");
            return t / (runs * K);
        };
        // a grid, not a coordinate search: the two interact (a coordinate search stopped at 0.07 / 0.077 on ApoA1 at 4 fs,
        // 6% slower than the grid's 0.13 / 0.17) - and with them the overflow cap: carrying atoms past their half skin pays
        // on a million atoms and costs on 23,000, where relisting at once is cheaper
        double sk = prm.skin, skH = prm.skinH, best = 1e30; int cap = ovCap;
        std::vector<int> caps = autoCap ? std::vector<int>{0, 128, 1024, EXCAP} : std::vector<int>{ovCap};
        std::vector<std::pair<double, double>> skins;
        if (autoSkin) { for (double a : {0.04, 0.07, 0.11, 0.17}) for (double b : {0.12, 0.17, 0.24}) skins.push_back({a, b}); }
        else skins.push_back({prm.skin, prm.skinH});
        for (int c : caps)
            for (auto [a, b] : skins) { nb.ovCap = c; double t = trial(a, b); if (t < best) { best = t; sk = a; skH = b; cap = c; } }
        nb.ovCap = cap;
        // then the skins refined around the best, at its cap (the grid's steps are ~1.5x)
        if (autoSkin) {
            const double a0 = sk, b0 = skH;
            for (double fa : {0.8, 1.0, 1.25})
                for (double fb : {0.8, 1.0, 1.25}) {
                    if (fa == 1.0 && fb == 1.0) continue;
                    double t = trial(a0 * fa, b0 * fb); if (t < best) { best = t; sk = a0 * fa; skH = b0 * fb; }
                }
        }
        nb.setSkins(hs, sk, skH); capture();
        printf("list by timing: skins %.3f nm (hydrogens %.3f), overflow atoms up to %d, %.1f us a step in the trials\n", sk, skH, nb.ovCap, best * 1e6);
        CK(cudaMemset(nrebuild, 0, 8));
    }
    // warm up one report interval, then time the rest
    long long done = 0; double sumPE = 0, sumT = 0; int nrep = 0;
    { double pe, temp; measure(pe, temp); printf("step 0  potential %.1f kJ/mol  temperature %.2f K\n", pe, temp); }
    for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st)); nb.checkFlags("warm-up"); done += report;
    auto t0 = std::chrono::steady_clock::now(); double tMeasure = 0;
    while (done < steps) {
        for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        auto m0 = std::chrono::steady_clock::now();
        double pe, temp; measure(pe, temp); done += report;
        tMeasure += std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        sumPE += pe; sumT += temp; nrep++;
        const double cef = worstConstraint();
        printf("step %lld  t %.1f ps  potential %.1f kJ/mol  temperature %.2f K  total %.1f kJ/mol  worst constraint %.1e\n", done, done * dt, pe, temp, pe + 0.5 * dof * kB * temp, cef);
        fflush(stdout);
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - tMeasure;
    long long timed = done - report;
    if (nrep) printf("mean potential %.1f kJ/mol, mean temperature %.2f K over %d reports\n", sumPE / nrep, sumT / nrep, nrep);
    unsigned long long hr; CK(cudaMemcpy(&hr, nrebuild, 8, cudaMemcpyDeviceToHost));
    printf("%lld steps in %.2f s: %.1f us a step, %.1f ns/day; the list rebuilt %llu times (every %.1f steps)\n",
           timed, wall, wall / timed * 1e6, timed * dt * 1e-3 * 86400 / wall, hr, (double)done / std::max(1ull, hr));
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions: stop with the message)
    try { return run(argc, argv); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
