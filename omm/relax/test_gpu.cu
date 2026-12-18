// omm's relax energy on the GPU against the host's (double): a cleaned structure, its positions jittered (so the
// restraints pull), energy and forces.   test_gpu <clean.pdb>
#include "relax_backend.h"
#include <fstream>
#include <iterator>
#include <random>
#include <chrono>
using namespace omm_relax;
int main(int argc, char** argv) {
    std::ifstream f1(argv[1]); std::string pdb((std::istreambuf_iterator<char>(f1)), {});
    System S = buildSystem(readPdb(pdb));
    std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i];
    std::vector<double> x = S.x; std::mt19937 g(1); std::normal_distribution<double> N(0, 0.005); for (auto& v : x) v += N(g);
    std::vector<double> fh(3 * S.n), fg(3 * S.n);
    Energies E = energyHost(S, x.data(), fh.data(), rs, S.x, 4184.0);
    GpuSystem G; G.setup(S, rs, S.x, 4184.0);
    double eg = G.evaluate(x.data(), fg.data());
    auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < 50; r++) eg = G.evaluate(x.data(), fg.data());
    const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3 / 50;
    double s1 = 0, s2 = 0; for (int i = 0; i < 3 * S.n; i++) { s1 += (fg[i] - fh[i]) * (fg[i] - fh[i]); s2 += fh[i] * fh[i]; }
    printf("%d atoms: energy host %.4f gpu %.4f (diff %.2e), forces rel RMS %.2e, %.3f ms an evaluation\n", S.n, E.total(), eg, eg - E.total(), std::sqrt(s1 / s2), ms);
}
