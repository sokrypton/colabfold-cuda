// omm-relax: AlphaFold2's amber relax, natively on the GPU - a predicted PDB in, the relaxed PDB (hydrogens included,
// B-factors per residue) out, as alphafold.relax.AmberRelaxation with run_alphafold.py's settings.
//   omm-relax --pdb=<prediction.pdb> --out=<relaxed.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]
// (--max-iterations: L-BFGS iterations a pass, 0 none - AlphaFold's run_alphafold.py 0, ColabFold 2000; --tolerance:
// kJ/mol/nm, AlphaFold's 9.99976 = 2.39 kcal/mol/nm, ColabFold's fork 99.9976)
#include "pipeline.h"
#include <fstream>
#include <iterator>
#include <chrono>
#include <cstring>
using namespace omm_relax;
static int run(int argc, char** argv) {
    std::string in, out; RelaxOptions opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto val = [&](const char* k) { size_t m = strlen(k); return a.compare(0, m, k) == 0 ? a.substr(m) : std::string(); };
        if (a == "--help" || a == "-h") { printf("usage: omm-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"); return 0; }
        if (!val("--pdb=").empty()) in = val("--pdb=");
        else if (!val("--out=").empty()) out = val("--out=");
        else if (!val("--max-outer=").empty()) opt.maxOuter = std::stoi(val("--max-outer="));
        else if (!val("--seed=").empty()) opt.seed = std::stoul(val("--seed="));
        else if (!val("--max-iterations=").empty()) opt.maxIterations = std::stoi(val("--max-iterations="));
        else if (!val("--tolerance=").empty()) opt.tolerance = std::stod(val("--tolerance="));
        else { fprintf(stderr, "Error: omm-relax: unknown argument %s (--help)\n", argv[i]); return 1; }
    }
    if (in.empty() || out.empty()) { fprintf(stderr, "usage: omm-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"); return 1; }
    std::ifstream f(in); if (!f) { fprintf(stderr, "omm-relax: cannot read %s\n", in.c_str()); return 1; }
    std::string text((std::istreambuf_iterator<char>(f)), {});
    auto t0 = std::chrono::steady_clock::now();
    RelaxResult r = relaxProtein(readPdb(text), opt);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // (checked, as --pdb is above: an unwritable --out printed the energies and exited 0 with no file)
    std::ofstream o(out); o << writePdb(r.relaxed); o.close();
    if (!o) throw std::runtime_error("cannot write " + out);
    printf("{\"initial_energy\": %.4f, \"final_energy\": %.4f, \"rmsd\": %.4f, \"passes\": %d, \"evaluations\": %d, \"residues_with_violations\": %d, \"excluded\": %d, \"seconds\": %.3f}\n",
           r.einit, r.efinal, r.rmsd, r.passes, r.evaluations, r.violatingResidues, r.excluded, dt);
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions, as omm-md's and cf-plm's main: stop with the message)
    try { return run(argc, argv); } catch (const std::exception& e) { fprintf(stderr, "omm-relax: %s\n", e.what()); return 1; }
    catch (...) { fprintf(stderr, "omm-relax: unknown error\n"); return 1; }
}
