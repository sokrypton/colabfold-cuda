// omm's relax as a library unit (cf-af2 --relax links it): AlphaFold2's amber relax (cpp/relax/pipeline.h) on PDB
// text, on this backend (relax_backend.h).
#include "pipeline.h"
#include "lbfgs/lbfgs.cpp"   // (OpenMM's bundled liblbfgs, MIT: one unit with the relax)

namespace omm_relax {
std::string relaxPdbText(const std::string& pdb, int maxOuter, int maxIterations, unsigned seed, std::string& summary) {
    return relaxToPdbText(pdb, maxOuter, maxIterations, seed, summary);
}
}  // namespace omm_relax
