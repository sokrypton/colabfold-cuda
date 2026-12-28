// The OpenMM plugin: OmmNonbondedForce, its ForceImpl, the CUDA kernel that runs omm's engine (omm/src/nonbonded.cuh)
// inside OpenMM's CUDA context, the kernel factory and the serialization proxy. One library: OpenMM loads it with
// Platform.loadPluginsFromDirectory, which calls registerKernelFactories below.
//
// Each force evaluation: OpenMM's positions (its own atom order, mixed precision's correction added) into the engine's
// system-order posq; atoms past their half skin since the list was built found here (OpenMM integrates, not omm) - the
// list relisted past the overflow cap, else those atoms computed directly; a full rebuild (the atoms re-sorted into
// columns) every RESORT evaluations, when the box changes (a barostat), when OpenMM reorders its atoms, and whenever
// energy is asked for (the overflow path computes forces only); the forces added into OpenMM's 64-bit fixed-point buffer.
#include "OmmForce.h"
#include "OmmIntegrator.h"
#include <set>
#include "../src/nonbonded.cuh"
#include "../src/bonded.cuh"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/KernelImpl.h"
#include "openmm/KernelFactory.h"
#include "openmm/kernels.h"
#include "openmm/common/CommonKernels.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/cuda/CudaKernelFactory.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/SerializationNode.h"
#include <cmath>
#include <functional>

using namespace OpenMM;

#include <mutex>
#include <map>
#include <algorithm>
namespace OmmPlugin {
// OpenMM's context current while a kernel is destroyed - its device memory, streams, events and the engine's cuFFT plans
// freed in it - and put back after: a member declared first is destroyed last (a GPU in exclusive-process mode refuses
// any other context)
struct OmmCtxGuard {
    CudaContext* cu = nullptr;
    void enter(CudaContext& c) { c.pushAsCurrent(); cu = &c; }
    ~OmmCtxGuard() { if (cu) cu->popAsCurrent(); }
};
// CutoffNonPeriodic below this many atoms takes every pair (allpairs.cuh, the cutoff applied in the pair kernel) rather
// than the list in an internal box: measured on water droplets on an A100 (mixed, us a LangevinMiddle step, all pairs
// against the list): 774 atoms 46 / 91, 1,692 56 / 105, 3,222 74 / 115, 5,310 132 / 129, 8,301 229 / 133
static constexpr int CNP_ALLPAIRS_MAX = 5000;
// the all-pairs path reads OpenMM's positions where they are (no ommIn) up to this many atoms: ommIn is 2.5 us of a
// 2,489-atom solute's ~26 us force, and past here the kernel reading charges from the positions' w is the faster
// (23,558 atoms NoCutoff 152 against 148 ns/day the other way)
static constexpr int DIRECT_ORDER_MAX = 5000;

// ---- the force
// omm's split (c), window (P points an axis, shape c1) for an Ewald error tolerance: the cheapest measured to keep the
// forces' relative RMS error under it on DHFR, JAC, ApoA1, Cellulose and STMV against OpenMM's PME in double (dev/omm.md):
//   tolerance >= 4e-4      P 5, c 9.99, c1 12    2.9-3.6e-4 (the default: OpenMM's tolerance is 5e-4)
//   >= 2.5e-4               P 5, c 11, c1 11.5    1.8-2.4e-4   (+0-1.5% a step)
//   >= 1.4e-4               P 6, c 11, c1 13      1.0-1.3e-4   (+2-9%)
//   >= 1e-4                 P 6, c 12, c1 13      0.7-1.25e-4  (+3-11%; the large systems' references are good to 1e-5..3e-5)
// LJPME's split (1/nm), its Ewald beta: 2.9 / rc, measured on DHFR against stock's LJPME converged (1e-6, double), the
// shift at the cutoff taken in its limit (C6 / rc^6) to see the split alone: beta rc 2.6 / 2.9 / 3.2 / 3.5 - forces
// 3.1e-4 / 3.2e-4 / 3.8e-4 / 6.5e-4 and energy +16.6 / +8.7 / +25.7 / +95.6 kJ/mol at the default tolerance (the same mesh as
// the Coulomb's), 7.3e-5 / 7.6e-5 / 1.1e-4 / 2.7e-4 and +17.9 / +7.9 / +16.4 / +60.7 at 1e-4: below it the tail past the
// cutoff the split leaves out (C6 (1 - g(beta r))/r^6), above it the mesh. The shift itself is OpenMM's, at this beta
// (C6 g(beta rc)/rc^6: each pair's energy continuous at the cutoff - in the limit's form NVE drifted 5x stock's, every
// pair crossing the cutoff a jump), which puts DHFR's energy +30.6 from the converged; stock's own at its default
// tolerance is +73.8 (forces 6.3e-4).
static double ljpmeBeta(double, double rc) { return 2.9 / rc; }
// past float's reach (under 1e-4), double precision's tiers - measured in double on DHFR against stock's classical Ewald
// at 1e-8 (window points 6 / 8 / 10, split shapes 12-24, each with its best window shape): P 8 c 15 3.4e-6; P 8 c 24 5.9e-7;
// P 10 c 24 7.9e-8 - the floor (8e-8 at P 10 from c 21 up). 0.6 / 0.6 / 0.9 ms an evaluation
static void accuracyFor(double tol, omm::NonbondedParams& p) {
    if (tol < 1e-4) {
        if (tol >= 1e-5) { p.P = 8; p.c = 15; p.c1 = 16; }
        else if (tol >= 1e-6) { p.P = 8; p.c = 24; p.c1 = 17.6; }
        else { p.P = 10; p.c = 24; p.c1 = 21; }
        return;
    }
    if (tol >= 4e-4) { p.P = 5; p.c = 9.99; p.c1 = 12; }
    else if (tol >= 2.5e-4) { p.P = 5; p.c = 11; p.c1 = 11.5; }
    else if (tol >= 1.4e-4) { p.P = 6; p.c = 11; p.c1 = 13; }
    else { p.P = 6; p.c = 12; p.c1 = 13; }
}
OmmNonbondedForce::OmmNonbondedForce(const NonbondedForce& src) {
    // the Ewald error tolerance taken as OpenMM's PME takes it, a bound on the forces' relative error: omm's split and window
    // chosen to stay under it (accuracyFor, below)
    // (below what omm can reach: OpenMM's own kernel computes it - OmmNonbondedForceImpl::initialize)
    cutoff = src.getCutoffDistance(); dispersionCorrection = src.getUseDispersionCorrection(); ewaldTolerance = src.getEwaldErrorTolerance(); method = src.getNonbondedMethod();
    useSwitching = src.getUseSwitchingFunction(); switchingDistance = src.getSwitchingDistance();
    if (useSwitching && (switchingDistance < 0 || switchingDistance >= cutoff))
        throw OpenMMException("OmmNonbondedForce: the switching distance must be at least 0 and under the cutoff (NonbondedForce's own rule)");
    const int n = src.getNumParticles();
    q.resize(n); sig.resize(n); eps.resize(n);
    for (int i = 0; i < n; i++) src.getParticleParameters(i, q[i], sig[i], eps[i]);
    const int ne = src.getNumExceptions();
    ei.resize(ne); ej.resize(ne); eqq.resize(ne); esig.resize(ne); eeps.resize(ne);
    for (int k = 0; k < ne; k++) src.getExceptionParameters(k, ei[k], ej[k], eqq[k], esig[k], eeps[k]);
    for (int g = 0; g < src.getNumGlobalParameters(); g++) { globalNames.push_back(src.getGlobalParameterName(g)); globalDefaults.push_back(src.getGlobalParameterDefaultValue(g)); }
    auto paramIndex = [&](const std::string& pn) { for (size_t g = 0; g < globalNames.size(); g++) if (globalNames[g] == pn) return (int)g;
                                                   throw OpenMMException("OmmNonbondedForce: an offset's parameter " + pn + " is not a global parameter"); };
    for (int k = 0; k < src.getNumParticleParameterOffsets(); k++) {
        std::string pn; Offset o; src.getParticleParameterOffset(k, pn, o.index, o.q, o.sig, o.eps); o.param = paramIndex(pn); particleOffsets.push_back(o);
    }
    for (int k = 0; k < src.getNumExceptionParameterOffsets(); k++) {
        std::string pn; Offset o; src.getExceptionParameterOffset(k, pn, o.index, o.q, o.sig, o.eps); o.param = paramIndex(pn); exceptionOffsets.push_back(o);
    }
    reciprocalGroup = src.getReciprocalSpaceForceGroup(); includeDirectSpace = src.getIncludeDirectSpace();
    rfDielectric = src.getReactionFieldDielectric(); exceptionsPBC = src.getExceptionsUsePeriodicBoundaryConditions();
    src.getLJPMEParameters(ljAlpha, ljGrid[0], ljGrid[1], ljGrid[2]);
    src.getPMEParameters(pmeAlpha, pmeGrid[0], pmeGrid[1], pmeGrid[2]);
    setForceGroup(src.getForceGroup());
}
NonbondedForce OmmNonbondedForce::toNonbondedForce() const {
    NonbondedForce f;
    f.setNonbondedMethod((NonbondedForce::NonbondedMethod)method); f.setCutoffDistance(cutoff); f.setUseDispersionCorrection(dispersionCorrection); f.setEwaldErrorTolerance(ewaldTolerance);
    f.setUseSwitchingFunction(useSwitching); if (switchingDistance >= 0) f.setSwitchingDistance(switchingDistance);
    for (size_t i = 0; i < q.size(); i++) f.addParticle(q[i], sig[i], eps[i]);
    for (size_t k = 0; k < ei.size(); k++) f.addException(ei[k], ej[k], eqq[k], esig[k], eeps[k]);
    for (size_t g = 0; g < globalNames.size(); g++) f.addGlobalParameter(globalNames[g], globalDefaults[g]);
    for (const Offset& o : particleOffsets) f.addParticleParameterOffset(globalNames[o.param], o.index, o.q, o.sig, o.eps);
    for (const Offset& o : exceptionOffsets) f.addExceptionParameterOffset(globalNames[o.param], o.index, o.q, o.sig, o.eps);
    f.setForceGroup(getForceGroup()); f.setReciprocalSpaceForceGroup(reciprocalGroup); f.setIncludeDirectSpace(includeDirectSpace);
    f.setReactionFieldDielectric(rfDielectric); f.setExceptionsUsePeriodicBoundaryConditions(exceptionsPBC);
    f.setLJPMEParameters(ljAlpha, ljGrid[0], ljGrid[1], ljGrid[2]);
    f.setPMEParameters(pmeAlpha, pmeGrid[0], pmeGrid[1], pmeGrid[2]);
    return f;
}

// what omm's forces and omm's integrator share in one OpenMM context (OpenMM gives each Context a CUDA context of its
// own, and with it its own copy of the engine's __constant__s: contexts are independent; two omm forces in one context
// share the constants, and each uploads its own at the start of each evaluation - Nonbonded::uploadConsts)
//   dynamicsOnly: set by omm's integrator while it captures its steps - those evaluations are for its dynamics alone,
//     which constrain every constraint of the System, so the exceptions between two constrained atoms are left out (a
//     central force along a constrained bond is taken entirely by the constraint - omm-md leaves them out the same
//     way). Energies, and forces anyone else asks for, keep them.
//   each force's link: its engine (the integrator checks its flags: its graphs replay the force's kernels without
//     calling the force, which checks them itself only when called); the reorder count it last saw (which the graphs'
//     steps move on without calling it: the integrator sets it after a run as the force would have seen it on the run's
//     last step, so the force's next evaluation does not take the run for positions set from outside); and, while its
//     dynamics-only evaluation runs on a stream of its own forked from OpenMM's (so OpenMM's bonded terms, issued after
//     it, run beside the pairs - the forces go into the buffer atomically then), the event the integrator joins before
//     it integrates (pending: recorded and not yet waited on)
//   generation: moved when a force joins or leaves, so the others capture their graphs again (with or without the
//     constants' upload)
// from this many atoms the relist's kernels go ahead of the mesh and the exceptions (Nonbonded::relistFirst): under omm's
// integrator ApoA1 540 -> 557 ns/day, Cellulose +0.5%, STMV +0.2%, and DHFR and JAC, under it, -1%; under OpenMM's
// integrator ApoA1 438 -> 446, DHFR 1110 -> 1098
constexpr int RELIST_FIRST_MIN = 50000;
constexpr int OMM_RESORT = 50;   // a force's evaluations between re-sorts (omm's integrator places them in its graphs: OmmIntegrator.cuh)
// the next step's positions handed to the engine by the step kernel that made them (omm's integrator, inside a graph):
// what ommIn does at an evaluation's start - the float position at the atom's system index, an atom past its half skin
// counted (an overflow atom up to cap, the relist flag past it), the drift since the re-sort, a position that is not
// finite or far from its reference - done where the new position is in registers
// (the gather too - the position at the atom's slot less its image, the slot's force zeroed - was tried: its writes are
// scattered from the units' order, Cellulose 140.4 -> 138.7 ns/day, STMV 58.8 -> 56.9, DHFR +0.5%)
struct OmmNextIn { double4* outD = nullptr;   // (the engine in double: its double positions too)
                   float4* out = nullptr; const float4* ref = nullptr; const float4* sortRef = nullptr;
                   int* flags = nullptr; unsigned* driftBits = nullptr; int* blown = nullptr; float far2 = 3e38f; int cap = 0; };
// ...and the forces taken by it where they are: an atom's slot (slotOf) and the slots' forces
struct OmmSlotForces { const float4* fslot = nullptr; const int* slotOf = nullptr; };
struct OmmLink { omm::Nonbonded* nb = nullptr; int* seenReorder = nullptr; int* sinceSort = nullptr; cudaEvent_t done = nullptr; bool pending = false;
                 std::function<bool()> wantsDirect;
                 // a barostat's move on the device (OmmBarostat.cuh; set by omm's integrator around the step it captures):
                 // run between the engine's forces - evaluated with their energy, the list rebuilt first - and their way
                 // out. baroOk: this force's engine can take one; boxMoved: the box a graph's moves left, for the host's
                 // mirrors; volumeEnergy: the energy's part over the volume, times the volume
                 std::function<void(cudaStream_t)> beforeOut; const int* relistIf = nullptr;   // (relistIf: the step after a move - the list rebuilt if this is set, the move accepted)
                 // nextIn: this force's engine can take its next evaluation's positions from the step kernel (move: that
                 // evaluation is a barostat's, with no overflow atoms); posIn: the step before did so - no ommIn
                 std::function<bool(OmmNextIn&, bool)> nextIn; bool posIn = false;
                 const std::vector<double> *sig = nullptr, *eps = nullptr;   // (the particles', as this context has them: pairLJTable)
                 std::function<int()> excFree;   // (the exceptions the dynamics take, the engine's first: omm-md's loop in the integrator's graphs)
                 // noOut: this evaluation's forces stay in the engine's slots - the step kernel adds them itself
                 // (OmmSlotForces, where nextIn holds) - so no ommOut, and OpenMM's buffer holds the other forces alone
                 bool noOut = false;
                 std::function<bool()> baroOk; std::function<void(const double*, const double*, cudaStream_t)> boxMoved; std::function<double()> volumeEnergy;
                 // the list's settings by timing (omm's integrator, OmmIntegrator.cuh): tunable when the skins and the
                 // overflow cap were all left out; setList takes new ones (the list rebuilt at the force's next call)
                 std::function<void(ContextImpl&)> listOnly;   // (the list rebuilt for the context as it is, no forces: executeIn)
                 std::function<bool()> tunable; std::function<void(double&, double&, int&)> getList; std::function<void(double, double, int)> setList; };   // (true: the force wants to be called directly before more graphed steps)
struct OmmShared { bool dynamicsOnly = false; std::vector<OmmLink*> links; int generation = 0;
                   int paramGeneration = 0;   // (moved when an omm force's parameters on the device change, or its engine is built again: the integrator's own copies - omm-md's loop's exception terms - are read again)
                   // a barostat's move and the step after it (OmmBarostat.cuh, OmmIntegrator.cuh): OpenMM's barostat asks for
                   // the energy before and after its scaling, and every kernel behind those evaluations fills the force
                   // buffer too - so the buffer after the move holds the forces of the state the move left (the trial's
                   // when accepted; when rejected, the ones saved beside the coordinates, put back with them), and the
                   // step taken directly after it needs no third evaluation. evalsSinceStep: omm's force called since the
                   // last integration (the save is only good if the first energy came before it)
                   int evalsSinceStep = 0; bool baroMoved = false, baroRejected = false, baroForcesOk = false;
                   bool baroRigid = true;   // (the barostat scales molecules, not atoms: from OpenMM 8.6 any of the four may scale atoms)
                   // inside omm's integrator's capture, from a graph's second step on: the end of the step before (evPrev,
                   // recorded on OpenMM's stream after its step kernels). An omm force's kernels wait for that alone - not for
                   // what OpenMM queues at a step's start (the momentum's removal, its buffers cleared: ~5 us of DHFR's 100),
                   // which only the forces' way out needs (evaluate's waitOut)
                   cudaEvent_t evPrev = nullptr; bool prevSet = false;
                   const void* constsOf = nullptr;   // (the integrator kernel whose constants omm::IC holds: a context has one set)
                   std::set<const void*> deviceForces;   // (OpenMM forces whose kernels here are omm's, all on the device - a CustomGBForce: OmmGB.cuh - which omm's integrator may take into its graphs)
                   };
static std::mutex ommSharedMu;
static std::map<const void*, std::unique_ptr<OmmShared>> ommShared;
static OmmShared& ommSharedOf(const CudaContext& cu) {
    std::lock_guard<std::mutex> l(ommSharedMu);
    auto& p = ommShared[&cu]; if (!p) p = std::make_unique<OmmShared>(); return *p;
}

// ---- the kernels: omm's on CUDA; elsewhere (Reference, CPU, OpenCL - OpenMM's minimizer moves to Reference when
// forces are too large for mixed precision, a clashing start) OpenMM's own NonbondedForce kernel for the same parameters
class OmmNonbondedKernel : public KernelImpl {
public:
    static std::string Name() { return "CalcOmmNonbonded"; }
    OmmNonbondedKernel(std::string name, const Platform& platform) : KernelImpl(name, platform) {}
    virtual void initialize(const System& system, const OmmNonbondedForce& force) = 0;
    virtual double execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) = 0;
    virtual void copyParametersToContext(ContextImpl& context, const OmmNonbondedForce& force) = 0;
    virtual void stepBegins() {}
};
class DelegateOmmNonbondedKernel : public OmmNonbondedKernel {
public:
    DelegateOmmNonbondedKernel(std::string name, const Platform& platform, ContextImpl& context)
        : OmmNonbondedKernel(name, platform), inner(platform.createKernel(CalcNonbondedForceKernel::Name(), context)) {}
    void initialize(const System& system, const OmmNonbondedForce& force) override { nbf = force.toNonbondedForce(); inner.getAs<CalcNonbondedForceKernel>().initialize(system, nbf); }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) override {
        return inner.getAs<CalcNonbondedForceKernel>().execute(context, includeForces, includeEnergy, includeDirect, includeReciprocal);
    }
    void copyParametersToContext(ContextImpl& context, const OmmNonbondedForce& force) override {
        nbf = force.toNonbondedForce();   // (the member: OpenMM's GPU kernels keep a reference to it)
        inner.getAs<CalcNonbondedForceKernel>().copyParametersToContext(context, nbf, 0, nbf.getNumParticles() - 1, 0, nbf.getNumExceptions() - 1);
    }
private:
    NonbondedForce nbf; Kernel inner;
};
class CalcOmmNonbondedKernel : public OmmNonbondedKernel {
    OmmCtxGuard ctxGuard;   // (first: destroyed last)
public:
    CalcOmmNonbondedKernel(std::string name, const Platform& platform, CudaContext& cu, bool multiDevice = false) : OmmNonbondedKernel(name, platform), cu(cu), multiDevice(multiDevice) {}
    ~CalcOmmNonbondedKernel();
    void initialize(const System& system, const OmmNonbondedForce& force) override;
    // (the engine's errors - a limit passed - handed on as OpenMM's: an exception, never the process ended)
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) override {
        try { return executeIn(context, includeForces, includeEnergy, includeDirect, includeReciprocal); } catch (std::runtime_error& e) { throw OpenMMException(std::string("OmmNonbondedForce: ") + e.what()); }
    }
    void copyParametersToContext(ContextImpl& context, const OmmNonbondedForce& force) override {
        try { copyParametersIn(context, force); } catch (std::runtime_error& e) { throw OpenMMException(std::string("OmmNonbondedForce: ") + e.what()); }
    }
    double executeIn(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal, bool listOnly = false);
    void copyParametersIn(ContextImpl& context, const OmmNonbondedForce& force);
    void stepBegins() override { const int rc = cu.getStepsSinceReorder(); seen->stepAt[rc & 1] = rc; }
private:
    // what tells a step from positions set from outside (executeIn): OpenMM's reorder counter as the last two steps began,
    // and whether it has reordered the atoms or loaded a checkpoint since (it calls its listeners for both, and owns them)
    struct Seen : ComputeContext::ReorderListener {
        int stepAt[2] = {-1, -1}; bool replaced = false;
        void execute() override { replaced = true; stepAt[0] = stepAt[1] = -1; }
    };
    Seen* seen = nullptr; int* jumpFlag = nullptr;   // (jumpFlag: mapped)
    bool atomsJumped(cudaStream_t st);
    void setup(ContextImpl& context);
    // the parameters as the force holds them (copyParametersToContext replaces them), the exceptions in the engine's
    // order (excOrder: the force's index of each), and the global values last applied
    std::vector<double> q0, sig0, eps0, eqq0, esig0, eeps0; std::vector<int> excOrder; std::vector<double> applied;
    std::vector<int> ei0, ej0; bool exceptionsChanged = false;   // (the exception pairs as last given: updateParametersInContext may change them)
    std::vector<OmmNonbondedForce::Offset> pOff, eOff;
    bool parametersCurrent(ContextImpl& context);
    double givenAccuracy(const double* box) const;
    void rebuildChecked(ContextImpl& context, cudaStream_t st);
    void applyParameters(ContextImpl& context, cudaStream_t st);
    CudaContext& cu;
    const OmmNonbondedForce* force = nullptr; const System* system = nullptr;
    std::unique_ptr<omm::Nonbonded> nb;
    float4* posq = nullptr; float* qf = nullptr; int* flags = nullptr;
    int* oidx = nullptr;   // (each system atom's OpenMM index, from ommIn: the all-pairs path writes OpenMM's buffer itself)
    int orderIdentity = -1;   // (OpenMM's atom order the system's: 1, not: 0, unknown: -1 - checked at a reorder, outside captures)
    double4* posqD = nullptr; double* qd = nullptr; std::vector<double> qdh;   // (double precision: positions and charges in double)
    double box[3] = {0, 0, 0}, boxO[3] = {0, 0, 0} /* a triclinic box's off-diagonal */, dispCoef = 0; int n = 0, cap = 0, sinceSort = 0, nexcFree = 0, lastReorderCount = 0; bool rebuildNext = true, virtualSites = false;
    static constexpr int RESORT = OMM_RESORT;
    // an evaluation's kernels as CUDA graphs, replayed on OpenMM's stream (launched one by one, the host was a quarter of
    // a DHFR step): the ordinary one and the rebuild, captured for the pointers and box they were captured with
    // (one a part set: the direct space, the mesh, both - OpenMM's reciprocal-space force group asking for them apart)
    cudaGraphExec_t gStep[4] = {}, gRebuild[4] = {}; cudaStream_t sCap = nullptr;
    const void *capPos = nullptr, *capForce = nullptr, *capIndex = nullptr;
    void evaluate(cudaStream_t st, bool rebuild, bool energy, const void* pos, const float4* corr, const int* atomIndex, long long* force, int capNow, bool atomicOut = false, int parts = 3, const std::function<void(cudaStream_t)>* beforeOut = nullptr);
    cudaStream_t sDyn = nullptr; cudaEvent_t evDyn = nullptr;
    OmmShared* shared = nullptr; OmmLink link; int seenGeneration = -1;
    omm::HostSystem hsMass; double skinRoom = 1e9;   // (setList: the masses setSkins sorts hydrogens by; the skin a periodic box has room for)
    cudaStream_t holdSt = nullptr; cudaEvent_t evHold = nullptr;   // (evaluate: OpenMM's stream, held until the pairs)
    cudaEvent_t waitOut = nullptr;   // (evaluate: what the forces' way out into OpenMM's buffer waits for - its clearing, on OpenMM's stream)
    // a context over several GPUs: OpenMM clears each device's force buffer on that device's own thread, which this
    // force - called on the context's thread - must wait for before it adds into the first device's (and the sum of the
    // devices' forces, on that thread after, is ordered after this force's kernels on the same stream)
    bool multiDevice = false;
    // a non-periodic method: no box (periodic: false); with a cutoff (CutoffNonPeriodic), an internal box the list works in
    // - every atom inside its width less the cutoff, so no image of an atom comes within the cutoff of another - its extent
    // tracked each evaluation (bbox, ext: mapped, extLimit) and the engine built again, in a box sized for where the atoms
    // are, at a check when they spread toward its edge (or a rebuild finds their layout past its slots)
    bool periodic = true, internalBox = false; unsigned* bbox = nullptr; float *ext = nullptr, *extDev = nullptr, *extLimit = nullptr;
    bool wantsGrowth() const { for (int k = 0; k < 3; k++) if (ext[k] > box[k] - force->cutoff - GROW_SLACK) return true; return false; }
    static constexpr double GROW_SLACK = 1.0;   // nm of the box's width short of its limit at which the engine is rebuilt
    bool outgrown(ContextImpl& context);         // (the positions now: past the box's slack, or past the layout's slots)
    void dropGraphs() { for (int p = 0; p < 4; p++) for (auto* g : {&gStep[p], &gRebuild[p]}) if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; } }
};
CalcOmmNonbondedKernel::~CalcOmmNonbondedKernel() {
    ctxGuard.enter(cu);
    if (shared) { auto& v = shared->links; v.erase(std::remove(v.begin(), v.end(), &link), v.end()); shared->generation++; for (OmmLink* o : v) o->nb->sharedConsts = v.size() > 1; }
    for (int p = 0; p < 4; p++) for (auto* g : {&gStep[p], &gRebuild[p]}) if (*g) { cudaGraphExecDestroy(*g); *g = nullptr; }   // (no throw from a destructor)
    // (its own buffers, streams and events: the engine's go with nb; OpenMM's context, current here, outlives them)
    for (void* p : {(void*)posq, (void*)oidx, (void*)qf, (void*)flags, (void*)posqD, (void*)qd, (void*)bbox, (void*)extLimit}) if (p) cudaFree(p);
    for (void* p : {(void*)ext, (void*)jumpFlag}) if (p) cudaFreeHost(p);
    for (cudaStream_t s : {sCap, sDyn}) if (s) cudaStreamDestroy(s);
    for (cudaEvent_t e : {evDyn, link.done, evHold}) if (e) cudaEventDestroy(e);
}

void CalcOmmNonbondedKernel::initialize(const System& sys, const OmmNonbondedForce& f) {
    force = &f; system = &sys; n = sys.getNumParticles();
    cu.addReorderListener(seen = new Seen);
    if ((int)f.q.size() != n) throw OpenMMException("OmmNonbondedForce: its particle count is not the system's");
    if (f.dispersionCorrection && f.usesPeriodicBoundaryConditions() && f.method != NonbondedForce::LJPME) dispCoef = NonbondedForceImpl::calcDispersionCorrection(sys, f.toNonbondedForce());
    // (the parameters held here from the start: an update before the first evaluation, which sets the engine up, is kept)
    q0 = f.q; sig0 = f.sig; eps0 = f.eps; eqq0 = f.eqq; esig0 = f.esig; eeps0 = f.eeps; pOff = f.particleOffsets; eOff = f.exceptionOffsets; ei0 = f.ei; ej0 = f.ej;
}

// OpenMM's positions (internal order, P float4 or double4, mixed precision's correction) into system order with charges;
// given ref, the atoms past their half skin since the list was
// built in the same pass - listed for the overflow path (flags[1] of them from flags[2]), past cap the relist flag
// (flags[0]) - and the largest drift since the re-sort (driftBits, the searches' slack)
// a float's bits in an order unsigned comparison keeps (atomicMin / atomicMax over floats of either sign)
__device__ __forceinline__ unsigned orderedBits(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float fromOrdered(unsigned u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
struct ExtentArgs { unsigned* bbox = nullptr; unsigned* done = nullptr; volatile float* ext = nullptr; const float* limit = nullptr; int* fallback = nullptr;
                    // (a position that is not finite, or further than sqrt(far2) from the list's reference for it: *blown set,
                    // and the engine given the reference (or the origin) in its place - a NaN or a far position indexed past
                    // the engine's arrays, and the process ended on a CUDA error where stock OpenMM says the coordinate is NaN)
                    int* blown = nullptr; float far2 = 3e38f; bool fromSort = false; };   // (fromSort: no list reference - a routine re-sort - so against the last re-sort's)
template <typename P>
__global__ void ommIn(int n, const P* pos, const float4* corr, const int* atomIndex, const float* q, float4* out,
                      const float4* ref, const float4* sortRef, const float* halfSkin, int cap, int* flags, unsigned* driftBits, ExtentArgs X,
                      double4* outD = nullptr, const double* qd = nullptr, int* oidx = nullptr) {
    unsigned* bbox = X.bbox;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (oidx && k == 0) flags[0] = flags[1] = 0;   // (the all-pairs path: no ommOut after it to reset them; no list, so nothing counts)
    float drift = 0.f; float lo[3] = {3e38f, 3e38f, 3e38f}, hi[3] = {-3e38f, -3e38f, -3e38f};
    if (k < n) {
        const int a = atomIndex[k]; const P p = pos[k];
        double x = p.x, y = p.y, z = p.z;
        if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
        float4 pq = make_float4((float)x, (float)y, (float)z, q[a]);
        bool bad = !(fabsf(pq.x) < 1e6f && fabsf(pq.y) < 1e6f && fabsf(pq.z) < 1e6f);
        const float4* from = ref ? ref : (X.fromSort ? sortRef : nullptr);
        if (from && !bad) { const float4 r = from[a]; const float dx = pq.x - r.x, dy = pq.y - r.y, dz = pq.z - r.z; bad = !(dx * dx + dy * dy + dz * dz < X.far2); }
        if (bad) {
            if (X.blown) *X.blown = 1;
            if (from) { const float4 r = from[a]; pq.x = r.x; pq.y = r.y; pq.z = r.z; } else pq.x = pq.y = pq.z = 0.f;
            x = pq.x; y = pq.y; z = pq.z;
        }
        out[a] = pq;
        if (oidx) oidx[a] = k;
        if (outD) outD[a] = make_double4(x, y, z, qd[a]);   // (double precision: the positions and charges in double too)
        if (bbox) { lo[0] = hi[0] = pq.x; lo[1] = hi[1] = pq.y; lo[2] = hi[2] = pq.z; }
        if (ref) {
            const float4 r = ref[a], s = sortRef[a];
            const float dx = pq.x - r.x, dy = pq.y - r.y, dz = pq.z - r.z, h = halfSkin[a];
            if (dx * dx + dy * dy + dz * dz > h * h) { const int m = atomicAdd(flags + 1, 1); if (m < cap) flags[2 + m] = a; else atomicOr(flags, 1); }
            const float ex = pq.x - s.x, ey = pq.y - s.y, ez = pq.z - s.z; drift = ex * ex + ey * ey + ez * ez;
        }
    }
    if (bbox) {   // the atoms' bounding box: a non-periodic system's extent - and the last block to finish, from it, the extent
                  // published to the host (mapped: the force builds its engine again in a bigger box at a check -
                  // CalcOmmNonbondedKernel::outgrown) and against the box's limit, the width less the cutoff, past which an
                  // atom's image could come within the cutoff of another: past it, this evaluation's pairs are the all-pairs
                  // fallback's (Nonbonded::fallback); the box and the count reset for the next
        for (int o = 16; o; o >>= 1) for (int c = 0; c < 3; c++) { lo[c] = fminf(lo[c], __shfl_xor_sync(0xffffffffu, lo[c], o)); hi[c] = fmaxf(hi[c], __shfl_xor_sync(0xffffffffu, hi[c], o)); }
        if ((threadIdx.x & 31) == 0) for (int c = 0; c < 3; c++) { atomicMin(bbox + c, orderedBits(lo[c])); atomicMax(bbox + 3 + c, orderedBits(hi[c])); }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            if (atomicAdd(X.done, 1u) == gridDim.x - 1) {
                __threadfence();
                int past = 0;
                for (int c = 0; c < 3; c++) {
                    const float e = fromOrdered(atomicAdd(bbox + 3 + c, 0u)) - fromOrdered(atomicAdd(bbox + c, 0u));
                    X.ext[c] = e; past |= e > X.limit[c];
                    bbox[c] = 0xffffffffu; bbox[3 + c] = 0u;
                }
                *X.fallback = past; *X.done = 0;
            }
        }
    }
    if (ref) {
        for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
        if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(driftBits, __float_as_uint(sqrtf(drift)));
    }
}
// the slot forces straight into OpenMM's buffer: 64-bit fixed point (2^32), x then y then z each paddedNumAtoms long
// (an atom has one slot, so no atomics)
// the slot forces into OpenMM's buffer, in its order (one gathered read an atom, its writes coalesced; in slot order the
// three read-modify-writes were scattered, 4.4 us of a DHFR step to 2.x); and the next evaluation's relist flag and
// overflow count zeroed - everything reading them has run (a memset node of its own costs ~4 us of a step in latency)
// the relist flag set when *when is (the step after a barostat's accepted move on the device: the list is the old box's)
__global__ void ommOrFlag(int* flags, const int* when) { if (*when) flags[0] = 1; }
// (the flags zeroed for the next evaluation as ommOut does, where the step kernel takes the forces - OmmLink's noOut)
__global__ void ommZeroFlags(int* flags) { flags[0] = flags[1] = 0; }
template <bool ATOMIC, class F = float4>
__global__ void ommOut(int n, const int* atomIndex, const int* slotOf, F* fslot, int padded, long long* force, int* flags) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k == 0) flags[0] = flags[1] = 0; if (k >= n) return;
    const int s = slotOf[atomIndex[k]]; const F v = fslot[s];
    const long long f[3] = {__double2ll_rn((double)v.x * 4294967296.0), __double2ll_rn((double)v.y * 4294967296.0), __double2ll_rn((double)v.z * 4294967296.0)};
    for (int c = 0; c < 3; c++)
        if (ATOMIC) atomicAdd((unsigned long long*)&force[k + c * padded], (unsigned long long)f[c]);
        else force[k + c * padded] += f[c];
}

// the box as OpenMM holds it (its reduced form: a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz)): the diagonal into b,
// the off-diagonal (bx, cx, cy) into o
static void boxOf(ContextImpl& context, double* b, double* o) {
    Vec3 a, bb, c; context.getPeriodicBoxVectors(a, bb, c);
    if (a[1] != 0 || a[2] != 0 || bb[2] != 0) throw OpenMMException("OmmNonbondedForce: the box is not in OpenMM's reduced form");
    b[0] = a[0]; b[1] = bb[1]; b[2] = c[2]; o[0] = bb[0]; o[1] = c[0]; o[2] = c[1];
}

void CalcOmmNonbondedKernel::setup(ContextImpl& context) {
    if (nb) {   // (built again: the old engine's link out, its graphs dropped)
        auto& v = shared->links; v.erase(std::remove(v.begin(), v.end(), &link), v.end());
        dropGraphs(); nb.reset(); excOrder.clear(); rebuildNext = true;
    }
    omm::HostSystem hs;
    exceptionsChanged = false; if (shared) shared->paramGeneration++;
    hs.n = n; hs.nexc = ei0.size(); hs.cutoff = force->cutoff; hs.tol = 0;
    periodic = force->usesPeriodicBoundaryConditions();
    // CutoffNonPeriodic: a small system takes every pair within the cutoff directly (no list, no box: a launch or two),
    // a large one the list in an internal box
    const bool cnpAllPairs = force->method == NonbondedForce::CutoffNonPeriodic && n < CNP_ALLPAIRS_MAX;
    internalBox = force->method == NonbondedForce::CutoffNonPeriodic && !cnpAllPairs;
    if (periodic) boxOf(context, hs.box, hs.boxOff); else for (int k = 0; k < 3; k++) hs.box[k] = 1;   // (an internal box: below)
    for (int k = 0; k < 3; k++) boxO[k] = hs.boxOff[k];
    std::vector<Vec3> pos; context.getPositions(pos);
    hs.pos.resize(3 * n); for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) hs.pos[3 * i + k] = pos[i][k];
    hs.q = q0; hs.sig = sig0; hs.eps = eps0;
    // the exceptions, those between constrained atoms last (the dynamics-only evaluations take the first nexcFree)
    { std::set<std::pair<int, int>> constrained;
      for (int k = 0; k < system->getNumConstraints(); k++) { int i, j; double d; system->getConstraintParameters(k, i, j, d); constrained.insert({std::min(i, j), std::max(i, j)}); }
      std::vector<int> order[2];
      for (size_t e = 0; e < ei0.size(); e++) order[constrained.count({std::min(ei0[e], ej0[e]), std::max(ei0[e], ej0[e])})].push_back(e);
      nexcFree = order[0].size();
      for (auto& o : order) for (int e : o) excOrder.push_back(e);
      for (auto& o : order) for (int e : o) { hs.ei.push_back(ei0[e]); hs.ej.push_back(ej0[e]); hs.eqq.push_back(eqq0[e]); hs.esig.push_back(esig0[e]); hs.eeps.push_back(eeps0[e]); } }
    for (int i = 0; i < n && !virtualSites; i++) virtualSites = system->isVirtualSite(i);
    hs.full = true; hs.mass.resize(n); for (int i = 0; i < n; i++) hs.mass[i] = system->getParticleMass(i);
    // the list's skins and overflow cap: given, or as omm-md's timing chose them at 2 fs (DHFR / ApoA1 / STMV sizes)
    omm::NonbondedParams prm;
    const double tolNow = givenAccuracy(hs.box);
    accuracyFor(tolNow, prm);
    if (force->meshP > 0) prm.P = force->meshP; if (force->splitC > 0) prm.c = force->splitC; if (force->windowC1 > 0) prm.c1 = force->windowC1;   // (by hand)
    // double precision: a double context, or an accuracy float cannot reach (the forces' arithmetic in double; the list in float)
    prm.dbl = cu.getUseDoublePrecision() || tolNow < 1e-4;
    if (force->useSwitching) prm.switchDist = force->switchingDistance;
    prm.reactionField = force->method == NonbondedForce::CutoffPeriodic || internalBox; prm.rfDielectric = force->rfDielectric; prm.excPBC = force->exceptionsPBC && periodic;
    prm.allPairs = force->method == NonbondedForce::NoCutoff || cnpAllPairs; prm.allPairsCut = cnpAllPairs; prm.internalBox = internalBox;
    if (cnpAllPairs) prm.reactionField = true;
    if (force->method == NonbondedForce::LJPME) { prm.ljpme = true; prm.ljBeta = force->ljAlpha > 0 ? force->ljAlpha : ljpmeBeta(force->ewaldTolerance, force->cutoff); prm.ljShiftAtBeta = true; }
    const bool small = n < 50000, mid = n < 200000;
    // (the skins left out: by the system's size and the integrator's step as it is now - an atom's way between rebuilds
    // grows with the step, and the 2 fs skins at 4 fs (hydrogens 1.5 amu) rebuilt the list too often: DHFR 2410 ns/day
    // under omm's integrator, 2825 with these, ApoA1 936 -> 997; between 2 and 4 fs in proportion)
    const double stepF = std::min(1.0, std::max(0.0, (context.getIntegrator().getStepSize() - 0.002) / 0.002));
    auto byStep = [&](double at2, double at4) { return at2 + stepF * (at4 - at2); };
    prm.skin = force->skin >= 0 ? force->skin : (small ? byStep(0.06, 0.13) : mid ? byStep(0.05, 0.11) : byStep(0.088, 0.13));
    prm.skinH = force->skinH >= 0 ? force->skinH : (small ? byStep(0.17, 0.20) : mid ? byStep(0.12, 0.17) : byStep(0.15, 0.20));
    // (a small box: the list's reach, the cutoff and the larger skin, under half its width - OpenMM's own bound is the
    // cutoff alone - so the skins chosen here are cut to fit, a tenth to spare for a barostat's squeeze; given ones that
    // do not fit are refused)
    if (periodic) {
        const double bx = hs.boxOff[0], cx = hs.boxOff[1], cy = hs.boxOff[2], A = hs.box[0], B = hs.box[1], C = hs.box[2];
        const double m10 = -bx / (A * B), m20 = (bx * cy - B * cx) / (A * B * C), m21 = -cy / (B * C);
        const double w = std::min({1 / std::sqrt(1 / (A * A) + m10 * m10 + m20 * m20), 1 / std::sqrt(1 / (B * B) + m21 * m21), C});
        const double room = 0.9 * (w / 2 - force->cutoff); skinRoom = room;
        if (std::max(prm.skin, prm.skinH) > room) {
            if (force->skin >= 0 || force->skinH >= 0) throw OpenMMException("OmmNonbondedForce: the given skins (" + std::to_string(prm.skin) + ", " + std::to_string(prm.skinH) + " nm) do not fit a box " + std::to_string(w) + " nm across with a " + std::to_string(force->cutoff) + " nm cutoff (the cutoff and skin must be under half its width: at most " + std::to_string(room) + ")");
            if (room < 0.005) throw OpenMMException("OmmNonbondedForce: the box (" + std::to_string(w) + " nm across) leaves no room for a pair list's skin beyond twice the " + std::to_string(force->cutoff) + " nm cutoff");
            prm.skin = std::min(prm.skin, room); prm.skinH = std::min(prm.skinH, room);
        }
    }
    cap = force->overflowCap >= 0 ? force->overflowCap : (small ? 0 : mid ? 1024 : omm::EXCAP);
    if (cap > omm::EXCAP) throw OpenMMException("OmmNonbondedForce: the overflow cap is at most " + std::to_string(omm::EXCAP));
    if (prm.allPairs) cap = 0;
    if (internalBox) {
        // the internal box: each width the atoms' extent and half again, the cutoff and 2 nm (at least twice the cutoff and
        // skin, the list's own bound) - the columns as many as fit the sort key's 4096 at 0.45 nm or wider
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], hs.pos[3 * i + k]); hi[k] = std::max(hi[k], hs.pos[3 * i + k]); }
        for (int k = 0; k < 3; k++) hs.box[k] = std::max(1.5 * (hi[k] - lo[k]) + force->cutoff + 2.0, 2 * (force->cutoff + std::max(prm.skin, prm.skinH)) + 0.2);
        prm.colw = std::max(0.45, std::max(hs.box[0], hs.box[1]) / 60);
    }
    for (int k = 0; k < 3; k++) box[k] = hs.box[k];
    nb = std::make_unique<omm::Nonbonded>(); nb->setup(hs, prm); nb->ovCap = cap; nb->exceptionsHere = true; nb->growOnOverflow = true;
    shared = &ommSharedOf(cu); link.nb = nb.get(); link.seenReorder = &lastReorderCount; link.sinceSort = &sinceSort;
    if (internalBox) {
        const unsigned init[6] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0u, 0u, 0u};
        if (!bbox) { CK(cudaMalloc(&bbox, 28)); CK(cudaHostAlloc(&ext, 12, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&extDev, ext, 0)); CK(cudaMalloc(&extLimit, 12)); }
        CK(cudaMemcpy(bbox, init, 24, cudaMemcpyHostToDevice)); CK(cudaMemset(bbox + 6, 0, 4)); for (int k = 0; k < 3; k++) ext[k] = 0;
        const float lim[3] = {(float)(box[0] - force->cutoff), (float)(box[1] - force->cutoff), (float)(box[2] - force->cutoff)};
        CK(cudaMemcpy(extLimit, lim, 12, cudaMemcpyHostToDevice));
    }
    // (omm's integrator steps directly - this force called - to let it be built again: the atoms past the internal box, or
    // exception pairs changed by updateParametersInContext)
    // (...and its box with room: a box squeezed to where the skins are cut to fit - setBox's fitSkins, the host's - is OpenMM's barostat's)
    link.baroOk = [this] {
        if (!periodic || nb->prm.allPairs || nb->sorted || nb->sharedConsts || multiDevice || !force->includeDirectSpace || force->reciprocalGroup >= 0) return false;
        const double w = std::min({nb->width(0), nb->width(1), nb->width(2)});
        return 0.9 * (0.97 * w / 2 - nb->rc) >= std::max(nb->skin0, nb->skinH0);
    };
    link.boxMoved = [this](const double* b, const double* o, cudaStream_t st) { nb->setBox(b, st, o, true); for (int k = 0; k < 3; k++) { box[k] = b[k]; boxO[k] = o[k]; } };
    link.volumeEnergy = [this] { return nb->eBg * box[0] * box[1] * box[2] + dispCoef; };
    nb->relistFirst = n >= RELIST_FIRST_MIN;
    link.nextIn = [this](OmmNextIn& N, bool move) {
        if (!periodic || bbox || nb->prm.allPairs || nb->sorted || nb->sharedConsts || multiDevice || !force->includeDirectSpace || force->reciprocalGroup >= 0) return false;
        const double w = std::min({nb->width(0), nb->width(1), nb->width(2)});
        N.out = posq; N.outD = nb->prm.dbl ? posqD : nullptr; N.ref = nb->ref; N.sortRef = nb->sortRef; N.flags = flags; N.driftBits = nb->driftBits; N.blown = nb->blown;
        N.far2 = (float)(0.25 * w * w); N.cap = move ? 0 : cap;
        return true;
    };
    link.excFree = [this] { return nexcFree; }; link.sig = &sig0; link.eps = &eps0;
    link.wantsDirect = [this] { return exceptionsChanged || (internalBox && wantsGrowth()); };
    hsMass = omm::HostSystem(); hsMass.n = n; hsMass.full = true; hsMass.mass = hs.mass;
    link.listOnly = [this](ContextImpl& c) { try { executeIn(c, true, false, false, false, true); } catch (std::runtime_error& e) { throw OpenMMException(std::string("OmmNonbondedForce: ") + e.what()); } };
    link.tunable = [this] { return force->skin < 0 && force->skinH < 0 && force->overflowCap < 0 && periodic && !nb->prm.allPairs; };
    link.getList = [this](double& a, double& b, int& c) { a = nb->skin0; b = nb->skinH0; c = cap; };
    link.setList = [this](double a, double b, int c) {
        nb->setSkins(hsMass, std::min(a, skinRoom), std::min(b, skinRoom)); cap = c; nb->ovCap = c;
        rebuildNext = true; dropGraphs(); shared->generation++;
    };
    shared->links.push_back(&link); shared->generation++; for (OmmLink* o : shared->links) o->nb->sharedConsts = shared->links.size() > 1;
    std::vector<float> q(q0.begin(), q0.end());
    if (!posq) { CK(cudaMalloc(&posq, n * sizeof(float4))); CK(cudaMalloc(&oidx, n * 4)); CK(cudaMalloc(&qf, n * 4)); CK(cudaMalloc(&flags, (2 + omm::EXCAP) * 4)); }
    CK(cudaMemset(flags, 0, 8)); CK(cudaMemcpy(qf, q.data(), n * 4, cudaMemcpyHostToDevice));
    {   // (OpenMM's atom order now - setup runs outside any capture: a graph captured before the first direct evaluation
        // still finds it known; evaluate)
        std::vector<int> ix(n); CK(cudaMemcpy(ix.data(), (const void*)cu.getAtomIndexArray().getDevicePointer(), n * 4, cudaMemcpyDeviceToHost));
        orderIdentity = 1; for (int k = 0; k < n; k++) if (ix[k] != k) { orderIdentity = 0; break; }
    }
    if (prm.dbl) {
        if (!posqD) { CK(cudaMalloc(&posqD, n * sizeof(double4))); CK(cudaMalloc(&qd, n * 8)); }
        CK(cudaMemcpy(qd, q0.data(), n * 8, cudaMemcpyHostToDevice)); nb->sysPosD = posqD;
    } else { posqD = nullptr; }
    nb->sysPos = posq;   // (the all-pairs fallback's positions: ommIn's)
    if (!force->globalNames.empty()) applyParameters(context, (cudaStream_t)cu.getCurrentStream());
}

// the global parameters' values as the context has them, against those last applied
bool CalcOmmNonbondedKernel::parametersCurrent(ContextImpl& context) {
    for (size_t g = 0; g < force->globalNames.size(); g++) if (context.getParameter(force->globalNames[g]) != applied[g]) return false;
    return true;
}
// the parameters at the context's global values (OpenMM's offsets: a particle's charge, sigma and epsilon plus value
// times scale; an exception's likewise) into the engine and the charges, with what follows them: the self and background
// energies (the engine's). Not the dispersion correction: OpenMM keeps it at the parameters the context was made with
// (its offsets at their defaults) through Context.setParameter, and recomputes it on updateParametersInContext - here
// likewise (initialize, copyParametersToContext)
void CalcOmmNonbondedKernel::applyParameters(ContextImpl& context, cudaStream_t st) {
    const size_t ng = force->globalNames.size(); applied.resize(ng);
    for (size_t g = 0; g < ng; g++) applied[g] = context.getParameter(force->globalNames[g]);
    std::vector<double> q = q0, sg = sig0, ep = eps0, eqq = eqq0, esg = esig0, eep = eeps0;
    for (const auto& o : pOff) { const double v = applied[o.param]; q[o.index] += v * o.q; sg[o.index] += v * o.sig; ep[o.index] += v * o.eps; }
    for (const auto& o : eOff) { const double v = applied[o.param]; eqq[o.index] += v * o.q; esg[o.index] += v * o.sig; eep[o.index] += v * o.eps; }
    std::vector<double> xq(excOrder.size()), xs(excOrder.size()), xe(excOrder.size());
    for (size_t k = 0; k < excOrder.size(); k++) { xq[k] = eqq[excOrder[k]]; xs[k] = esg[excOrder[k]]; xe[k] = eep[excOrder[k]]; }
    std::vector<float> qfh(q.begin(), q.end());
    CK(cudaMemcpyAsync(qf, qfh.data(), n * 4, cudaMemcpyHostToDevice, st));
    if (qd) { qdh = q; CK(cudaMemcpyAsync(qd, qdh.data(), n * 8, cudaMemcpyHostToDevice, st)); }
    nb->setParameters(q, sg, ep, xq, xs, xe, st);   // (synchronises st: qfh is read by then)
    if (shared) shared->paramGeneration++;
}
// NonbondedForce::updateParametersInContext's contract - the same particles and offsets' targets, new values, applied
// now (a run of omm's integrator's graphs reads them from the device without calling the force) - and past it, which
// OpenMM's kernel refuses: exceptions added, removed or moved to other particles, the engine then built again for
// them at the next evaluation (its exclusions are its layout's)
void CalcOmmNonbondedKernel::copyParametersIn(ContextImpl& context, const OmmNonbondedForce& f) {
    if ((int)f.q.size() != n)
        throw OpenMMException("OmmNonbondedForce: updateParametersInContext cannot change the number of particles (" + std::to_string(f.q.size()) + " against " + std::to_string(n) + ")");
    bool pairs = f.ei.size() != ei0.size();
    for (size_t e = 0; e < f.ei.size() && !pairs; e++) pairs = f.ei[e] != ei0[e] || f.ej[e] != ej0[e];
    for (size_t e = 0; e < f.ei.size(); e++)
        if (f.ei[e] < 0 || f.ei[e] >= n || f.ej[e] < 0 || f.ej[e] >= n || f.ei[e] == f.ej[e]) throw OpenMMException("OmmNonbondedForce: exception " + std::to_string(e) + " names particles " + std::to_string(f.ei[e]) + " and " + std::to_string(f.ej[e]));
    if (f.particleOffsets.size() != pOff.size() || f.exceptionOffsets.size() != eOff.size()) throw OpenMMException("OmmNonbondedForce: updateParametersInContext cannot add or remove parameter offsets");
    for (size_t k = 0; k < pOff.size(); k++) if (f.particleOffsets[k].index != pOff[k].index || f.particleOffsets[k].param != pOff[k].param) throw OpenMMException("OmmNonbondedForce: updateParametersInContext cannot change which particle or parameter an offset is for");
    for (size_t k = 0; k < eOff.size(); k++) if (f.exceptionOffsets[k].index != eOff[k].index || f.exceptionOffsets[k].param != eOff[k].param) throw OpenMMException("OmmNonbondedForce: updateParametersInContext cannot change which exception or parameter an offset is for");
    for (auto& o : f.exceptionOffsets) if (o.index < 0 || o.index >= (int)f.ei.size()) throw OpenMMException("OmmNonbondedForce: an exception offset names exception " + std::to_string(o.index) + " of " + std::to_string(f.ei.size()));
    q0 = f.q; sig0 = f.sig; eps0 = f.eps; eqq0 = f.eqq; esig0 = f.esig; eeps0 = f.eeps; pOff = f.particleOffsets; eOff = f.exceptionOffsets;
    if (pairs) { ei0 = f.ei; ej0 = f.ej; exceptionsChanged = true; if (shared) shared->generation++; }   // (omm's integrator: its graphs dropped, the next step direct)
    if (force->dispersionCorrection && force->usesPeriodicBoundaryConditions() && force->method != NonbondedForce::LJPME) dispCoef = NonbondedForceImpl::calcDispersionCorrection(*system, f.toNonbondedForce());
    if (!nb || exceptionsChanged) return;   // (not set up yet, or new pairs: the next evaluation builds the engine with them)
    if (multiDevice) cu.getWorkThread().flush();
    cu.pushAsCurrent(); applyParameters(context, (cudaStream_t)cu.getCurrentStream()); cu.popAsCurrent();
}

// an evaluation's kernels, on st (or captured from it): positions in, the list kept (rebuilt, or relisted past the cap
// with the overflow atoms computed directly), the forces out into OpenMM's buffer
void CalcOmmNonbondedKernel::evaluate(cudaStream_t st, bool rebuild, bool energy, const void* pos, const float4* corr, const int* atomIndex, long long* force, int capNow, bool atomicOut, int parts, const std::function<void(cudaStream_t)>* beforeOut) {
    const int G = (n + 255) / 256;
    if (nb->sharedConsts) nb->uploadConsts(st);   // (another omm force in this context: its constants are on the device)
    const float4* ref = rebuild ? nullptr : nb->ref;
    ExtentArgs X; if (bbox) { X.bbox = bbox; X.done = (unsigned*)(bbox + 6); X.ext = extDev; X.limit = extLimit; X.fallback = nb->fallback; }
    X.blown = nb->blown; if (periodic) { double w = std::min({nb->width(0), nb->width(1), nb->width(2)}); X.far2 = (float)(0.25 * w * w); }   // (half the box since the reference: no stable run's atom, a blown one's at once)
    X.fromSort = rebuild && !cu.getAtomsWereReordered();   // (a jump's rebuild is rebuildChecked's, with no reference to hold it to; nor has a re-sort after OpenMM reordered its atoms, which wraps molecules by whole boxes)
    if (nb->prm.allPairs) {   // (all pairs: the short way - no slots, no list; the pair and exception kernels add into
                              // OpenMM's buffer themselves at each atom's OpenMM index, so no ommOut: 2.7 us of a 2,489-atom
                              // solute's ~30 us force)
        // (and with OpenMM's atoms in the system's own order, its positions are read where they are, the charges apart:
        // no ommIn, 2.5 us of a 2,489-atom solute's step. OpenMM reorders atoms only for a cutoff of its own nonbonded
        // utilities (ComputeContext::reorderAtoms), which a system whose only nonbonded force is this one without
        // periodicity does not have: then the order, checked on the host once outside a capture, holds in every graph
        // after - OpenMM's integrator captures its steps too. With such a cutoff, checked at each reorder and never
        // captured: a graph replayed across a reorder would read the old order)
        // (its kernels add into OpenMM's buffer as they go - no way out of their own for waitOut to hold: inside a capture
        // they wait for the buffer's clearing on OpenMM's stream. Started from the step before's end alone they raced it,
        // and a clear landing after them wiped forces already added: a vacuum protein with a CMMotionRemover, whose
        // kernels at the step's start moved the clear later, blew up within 200 steps)
        if (waitOut) CK(cudaStreamWaitEvent(st, waitOut, 0));
        cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs));
        const bool canReorder = cu.getNonbondedUtilities().getUseCutoff();
        if (!multiDevice && !nb->prm.dbl && n <= DIRECT_ORDER_MAX) {
            if (cs == cudaStreamCaptureStatusNone && (orderIdentity < 0 || cu.getAtomsWereReordered())) {
                std::vector<int> ix(n); CK(cudaMemcpyAsync(ix.data(), atomIndex, n * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
                orderIdentity = 1; for (int k = 0; k < n; k++) if (ix[k] != k) { orderIdentity = 0; break; }
            }
            if (cs != cudaStreamCaptureStatusNone && canReorder) orderIdentity = -1;
            if (orderIdentity == 1) {
                nb->forcesAllPairs(energy, st, (const float4*)pos, nullptr, omm::FixedOut{(unsigned long long*)force, nullptr, cu.getPaddedNumAtoms()}, qf);
                return;
            }
        }
        if (cu.getUseDoublePrecision()) ommIn<double4><<<G, 256, 0, st>>>(n, (const double4*)pos, nullptr, atomIndex, qf, posq, nullptr, nb->sortRef, nb->halfSkin, capNow, flags, nb->driftBits, X, posqD, qd, oidx);
        else ommIn<float4><<<G, 256, 0, st>>>(n, (const float4*)pos, corr, atomIndex, qf, posq, nullptr, nb->sortRef, nb->halfSkin, capNow, flags, nb->driftBits, X, posqD, qd, oidx);
        nb->forcesAllPairs(energy, st, posq, posqD, omm::FixedOut{(unsigned long long*)force, oidx, cu.getPaddedNumAtoms()});
        return;
    }
    // (beside OpenMM's kernels, holdSt: OpenMM's stream held until the pair kernel is next - its bonded kernel, started with
    // the step, slowed the positions' way in, the gather and the relist ahead of the pairs (gatherSlots 20 -> 117 us on
    // Cellulose) and the pairs started 130 us later for it; held, it runs beside the pairs: 132.7 -> 138.8 ns/day there)
    auto release = [&](cudaStream_t s1) { if (holdSt) { CK(cudaEventRecord(evHold, s1)); CK(cudaStreamWaitEvent(holdSt, evHold, 0)); } };
    // (posIn: the step kernel before this evaluation handed the positions in - OmmNextIn. A rebuild takes them again:
    // it has no reference, so nothing is counted twice)
    const bool handed = link.posIn && !rebuild; link.posIn = false;
    if (handed) {}
    else if (cu.getUseDoublePrecision()) ommIn<double4><<<G, 256, 0, st>>>(n, (const double4*)pos, nullptr, atomIndex, qf, posq, ref, nb->sortRef, nb->halfSkin, capNow, flags, nb->driftBits, X, posqD, qd);
    else ommIn<float4><<<G, 256, 0, st>>>(n, (const float4*)pos, corr, atomIndex, qf, posq, ref, nb->sortRef, nb->halfSkin, capNow, flags, nb->driftBits, X, posqD, qd);
    // (gatherAndClear: the slot forces, the mesh and the list kernels' counters zeroed in the gather, not by memset nodes)
    if (rebuild) {   // (a layout that did not fit is not taken: the old one's lists then relisted from where the atoms are)
        nb->rebuild(posq, st); nb->gatherAndClear(posq, nullptr, 0, st);
        nb->beforePairs = [&](cudaStream_t s1) { nb->relistIfNotTaken(posq, s1); release(s1); };
    }
    else {
        if (link.relistIf) ommOrFlag<<<1, 1, 0, st>>>(flags, link.relistIf);
        nb->gatherAndClear(posq, nullptr, 0, st);
        // (before a barostat's move on the device the list is rebuilt whatever the drift: its trial reuses it)
        nb->beforePairs = [&](cudaStream_t s1) { nb->relist(posq, s1, beforeOut ? nullptr : flags, nullptr); release(s1); };
        if (capNow > 0) nb->overflow = flags;
    }
    try { nb->forces(energy, st, true, parts); }
    catch (...) { nb->beforePairs = nullptr; nb->overflow = nullptr; throw; }   // (the lambdas hold this frame's locals)
    nb->beforePairs = nullptr; nb->overflow = nullptr;
    if (beforeOut) (*beforeOut)(st);
    if (waitOut) CK(cudaStreamWaitEvent(st, waitOut, 0));
    if (link.noOut) { link.noOut = false; ommZeroFlags<<<1, 1, 0, st>>>(flags); return; }
    if (nb->prm.dbl) {   // (double precision: the slots' forces in double)
        if (atomicOut) ommOut<true, double4><<<G, 256, 0, st>>>(n, atomIndex, nb->inv, nb->fslotD, cu.getPaddedNumAtoms(), force, flags);
        else ommOut<false, double4><<<G, 256, 0, st>>>(n, atomIndex, nb->inv, nb->fslotD, cu.getPaddedNumAtoms(), force, flags);
    } else if (atomicOut) ommOut<true><<<G, 256, 0, st>>>(n, atomIndex, nb->inv, nb->fslot, cu.getPaddedNumAtoms(), force, flags);
    else ommOut<false><<<G, 256, 0, st>>>(n, atomIndex, nb->inv, nb->fslot, cu.getPaddedNumAtoms(), force, flags);
}

// the positions now against the internal box (their extent past its width less the cutoff and the slack) and against
// the engine's slots (their column layout past them)
bool CalcOmmNonbondedKernel::outgrown(ContextImpl& context) {
    std::vector<Vec3> p; context.getPositions(p);
    std::vector<double> x(3 * (size_t)n); double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) { x[3 * i + k] = p[i][k]; lo[k] = std::min(lo[k], p[i][k]); hi[k] = std::max(hi[k], p[i][k]); }
    for (int k = 0; k < 3; k++) if (hi[k] - lo[k] > box[k] - force->cutoff - GROW_SLACK) return true;
    return !nb->layoutFits(x);
}
// the tolerance omm holds the forces to: the NonbondedForce's - or, with its PME parameters given (setPMEParameters),
// the accuracy they imply, by OpenMM's own rules inverted (alpha = sqrt(-ln(2 tol)) / rc, a grid of 2 alpha L / (3
// tol^(1/5)) points an axis: NonbondedForceImpl::calcPMEParameters) - the coarser of the two; omm's split is its own,
// so the parameters say how accurate, not how. Past omm's reach (1e-4), refused, as the tolerance is
// the accuracy a force asks for: its tolerance, or its given PME parameters' (OpenMM's rules inverted, the coarser of the
// two parts) - in a box of these widths
static double impliedTolerance(const OmmNonbondedForce& f, const double* box) {
    if (f.pmeAlpha <= 0 || !(f.method == NonbondedForce::PME || f.method == NonbondedForce::Ewald || f.method == NonbondedForce::LJPME)) return f.ewaldTolerance;
    double tol = 0.5 * std::exp(-std::pow(f.pmeAlpha * f.cutoff, 2));
    if (f.method != NonbondedForce::Ewald)
        for (int k = 0; k < 3; k++) if (f.pmeGrid[k] > 0) tol = std::max(tol, std::pow(2 * f.pmeAlpha * box[k] / (3.0 * f.pmeGrid[k]), 5));
    return tol;
}
static constexpr double OMM_REACH = 1e-7;   // (the finest accuracy omm's kernels reach: 8e-8 on DHFR in double)
double CalcOmmNonbondedKernel::givenAccuracy(const double* box) const {
    const double tol = impliedTolerance(*force, box);
    // (past omm's reach at setup the force is OpenMM's own kernel's from the start - OmmNonbondedForceImpl::initialize;
    // here only a box squeezed since, by a barostat, which a kernel cannot be swapped for mid-run)
    if ((force->method == NonbondedForce::PME || force->method == NonbondedForce::Ewald || force->method == NonbondedForce::LJPME) && tol < OMM_REACH)
        throw OpenMMException("OmmNonbondedForce: in this box the NonbondedForce's PME parameters (alpha " + std::to_string(force->pmeAlpha) + " /nm, grid " + std::to_string(force->pmeGrid[0]) + "x" +
                              std::to_string(force->pmeGrid[1]) + "x" + std::to_string(force->pmeGrid[2]) + ") ask for forces good to ~" + std::to_string(tol) +
                              " relative; omm's reach ~1e-7 at best - leave them to be chosen (setPMEParameters(0, 0, 0, 0)) and set the Ewald error tolerance to 1e-7 or looser");
    return tol;
}
// whether any atom is over 0.1 nm, further than a step takes it, from where the engine last had it, or by smaller moves
// a quarter of the box from where it was sorted (half is a blown run's: ommIn). A synchronisation
template <typename P>
__global__ void ommJumped(int n, const P* pos, const int* atomIndex, const float4* last, const float4* sortRef, float quarter, int* jumped) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    auto from = [&](const float4* ref) { const float4 r = ref[atomIndex[k]]; return norm3df(pos[k].x - r.x, pos[k].y - r.y, pos[k].z - r.z); };
    if (__syncthreads_or(k < n && (from(last) > 0.1f || from(sortRef) > quarter)) && threadIdx.x == 0) *jumped = 1;
}
bool CalcOmmNonbondedKernel::atomsJumped(cudaStream_t st) {
    cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs));
    if (nb->prm.allPairs || cs != cudaStreamCaptureStatusNone) return false;   // (no list; omm's integrator steps directly after new positions)
    if (!jumpFlag) CK(cudaHostAlloc(&jumpFlag, sizeof(int), cudaHostAllocMapped));
    const void* pos = (const void*)cu.getPosq().getDevicePointer(); const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
    const float quarter = 0.25 * std::min({nb->width(0), nb->width(1), nb->width(2)}); *jumpFlag = 0;
    if (cu.getUseDoublePrecision()) ommJumped<<<(n + 255) / 256, 256, 0, st>>>(n, (const double4*)pos, atomIndex, posq, nb->sortRef, quarter, jumpFlag);
    else ommJumped<<<(n + 255) / 256, 256, 0, st>>>(n, (const float4*)pos, atomIndex, posq, nb->sortRef, quarter, jumpFlag);
    CK(cudaStreamSynchronize(st));
    return *jumpFlag;
}
void CalcOmmNonbondedKernel::rebuildChecked(ContextImpl& context, cudaStream_t st) {
    for (int attempt = 0;; attempt++) {
        const void* pos = (const void*)cu.getPosq().getDevicePointer();
        const float4* corr = cu.getUseMixedPrecision() ? (const float4*)cu.getPosqCorrection().getDevicePointer() : nullptr;
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        const int G = (n + 255) / 256;
        if (nb->sharedConsts) nb->uploadConsts(st);
        ExtentArgs X; if (bbox) { X.bbox = bbox; X.done = (unsigned*)(bbox + 6); X.ext = extDev; X.limit = extLimit; X.fallback = nb->fallback; }
    X.blown = nb->blown; if (periodic) { double w = std::min({nb->width(0), nb->width(1), nb->width(2)}); X.far2 = (float)(0.25 * w * w); }   // (half the box since the reference: no stable run's atom, a blown one's at once)
        if (cu.getUseDoublePrecision()) ommIn<double4><<<G, 256, 0, st>>>(n, (const double4*)pos, nullptr, atomIndex, qf, posq, nullptr, nb->sortRef, nb->halfSkin, 0, flags, nb->driftBits, X, posqD, qd);
        else ommIn<float4><<<G, 256, 0, st>>>(n, (const float4*)pos, corr, atomIndex, qf, posq, nullptr, nb->sortRef, nb->halfSkin, 0, flags, nb->driftBits, X, posqD, qd);
        nb->rebuild(posq, st);
        CK(cudaStreamSynchronize(st));
        int a = 0; CK(cudaMemcpy(&a, nb->ovf, 4, cudaMemcpyDeviceToHost));
        const bool layout = (a >= 200000 && a < 300000) || (a >= 500000 && a < 600000);
        if (!layout) { rebuildNext = false; return; }
        // (a position not a number past the layout: the instability said, not an engine built again for it)
        { int z = 0; CK(cudaMemcpy(&z, nb->blown, 4, cudaMemcpyDeviceToHost)); if (z) nb->checkFlags("OpenMM plugin"); }
        // (built again twice and still past: the message - growOnOverflow would clear the flag and loop)
        if (attempt == 2) { nb->growOnOverflow = false; nb->checkFlags("OpenMM plugin"); }
        setup(context);   // (the engine for where the atoms are: its columns and slots counted from them)
    }
}
double CalcOmmNonbondedKernel::executeIn(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal, bool listOnly) {
    const int parts = (includeDirect ? 1 : 0) | (includeReciprocal ? 2 : 0);
    if (!parts && !listOnly) return 0;   // (listOnly: the list brought up to the box and positions as they are, no forces - after a barostat's rejected move)
    if (shared) shared->evalsSinceStep++;
    if (multiDevice) cu.getWorkThread().flush();
    ContextSelector selector(cu);   // (popped on an exception too)
    if (!nb) { setup(context); CK(cudaStreamCreateWithFlags(&sCap, cudaStreamNonBlocking)); }
    else if (nb->needSetup || exceptionsChanged) setup(context);   // (its layout outgrew the engine inside a graph, or new exception pairs: built again)
    if (nb->prm.allPairs && !(parts & 1) && !listOnly) return 0;   // (all pairs has direct space only: nothing asked of it)
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    if (!force->globalNames.empty() && !parametersCurrent(context)) {
        cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs));
        if (cs != cudaStreamCaptureStatusNone) throw OpenMMException("OmmNonbondedForce: a global parameter changed inside a captured run of steps");
        applyParameters(context, st);
    }
    if (!periodic) {
        // (a non-periodic system's engine built again, outside a capture, when the atoms reached its box's slack)
        if (internalBox && wantsGrowth() && [&] { cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); return cs == cudaStreamCaptureStatusNone; }()) setup(context);
    } else {
    double b[3], o[3]; boxOf(context, b, o);
    // a new box (a barostat's move): its constants on OpenMM's stream, read at run time, so the graphs stay; the list is
    // rebuilt (an atom's slot is a box's multiple from it, so a new box moves the imaged atoms against the rest; a list
    // kept across the change - its references moved with the images, the half skins and slack cut by the change - was
    // tried and missed pairs across the box's faces once the atoms did not move with the box: test_integrator.py's box-keep)
    if (b[0] != box[0] || b[1] != box[1] || b[2] != box[2] || o[0] != boxO[0] || o[1] != boxO[1] || o[2] != boxO[2]) {
        nb->setBox(b, st, o); for (int k = 0; k < 3; k++) { box[k] = b[k]; boxO[k] = o[k]; } rebuildNext = true;
    }
    }
    // positions set from outside (Context.setPositions, setState: a replica's swap, a far configuration) are invisible
    // to a force except as OpenMM's reorder counter, which a step moves by one and setPositions by one more: past one
    // since the last evaluation, the list is rebuilt rather than relisted from atoms that may be anywhere (an
    // evaluation between steps - getState - sees it unmoved, and needs nothing)
    // (moved by one with no step begun at the count before, or a checkpoint loaded: the positions themselves are asked)
    { const int rc = cu.getStepsSinceReorder(), last = lastReorderCount;
      if (rc != last && rc != last + 1) rebuildNext = true;
      else if (!rebuildNext && (seen->replaced || (rc != last && seen->stepAt[last & 1] != last))) rebuildNext = atomsJumped(st);
      lastReorderCount = rc; seen->replaced = false; }
    const void* pos = (const void*)cu.getPosq().getDevicePointer();   // (non-const: setup may move nothing, but reads it again)
    const float4* corr = cu.getUseMixedPrecision() ? (const float4*)cu.getPosqCorrection().getDevicePointer() : nullptr;
    const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
    long long* force = (long long*)cu.getLongForceBuffer().getDevicePointer();
    if (pos != capPos || force != capForce || atomIndex != capIndex || seenGeneration != shared->generation) { dropGraphs(); capPos = pos; capForce = force; capIndex = atomIndex; seenGeneration = shared->generation; }
    if (nb->listsStale) { rebuildNext = true; dropGraphs(); }   // (its lists grown at a check: rebuilt in the new room)
    // (rebuilds outside omm's integrator's graphs: the re-sort's count moves on direct calls only - inside a graph nothing
    // could see a layout past its room, and the relists keep the list without one)
    const bool capturing = [&] { cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); return cs != cudaStreamCaptureStatusNone; }();
    bool rebuild = rebuildNext || cu.getAtomsWereReordered() || (++sinceSort >= RESORT);
    // (before a rebuild after a jump outside a capture - positions set from outside may be anywhere - a non-periodic
    // system's positions checked against its box and its layout's slots, and its engine built again for them if they are
    // past either. Only after a jump: the check downloads every position, and on every routine re-sort under OpenMM's
    // integrator - every ~10 steps - it was most of a small system's step (a 1,692-atom droplet 113 us against stock's
    // 49); a routine re-sort has the device's own checks - the extent each evaluation (wantsGrowth) and a layout past
    // its room not taken (layoutCommit))
    if (internalBox && rebuild && rebuildNext && [&] { cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); return cs == cudaStreamCaptureStatusNone; }() && outgrown(context)) {
        setup(context); CK(cudaStreamSynchronize(st));
        pos = (const void*)cu.getPosq().getDevicePointer();
    }
    const bool jumped = rebuildNext;   // (a box changed, positions set from outside, an engine built again)
    if (rebuild) { rebuildNext = false; sinceSort = 0; }
    // a rebuild after a jump: launched and checked before the forces - a layout past its room (a column past the sort's,
    // the slots past theirs: the atoms crowded or spread since the setup) builds the engine again for where they are, so no
    // evaluation is made from a layout missing atoms
    // (a routine re-sort, in the same box, need not wait: one that does not fit is not taken, the old layout relisted -
    // layoutCommit - and the engine built again at the next check. After a jump the old layout is no guide: checked here)
    if (rebuild && !capturing && jumped) { rebuildChecked(context, st); rebuild = false; pos = (const void*)cu.getPosq().getDevicePointer(); }
    double energy = 0;
    if (includeEnergy || !includeForces) {
        // (energy is asked for rarely - reports, a barostat's moves: launched directly, with no overflow atoms - the
        // overflow path computes no energy - so relisted at the first atom past its half skin)
        evaluate(st, rebuild, includeEnergy, pos, corr, atomIndex, force, 0, false, parts);
        if (!includeForces) { /* the forces went into the buffer too; OpenMM clears it before the next force evaluation */ }
        if (includeEnergy) {
            double e; CK(cudaMemcpyAsync(&e, nb->energy, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
            nb->checkFlags("OpenMM plugin");   // (synchronised already: an energy is never reported from a list past its room)
            energy = e + (includeReciprocal ? nb->eSelf + nb->eBg + nb->eSelf6 : 0) + (includeDirect ? dispCoef / (box[0] * box[1] * box[2]) : 0);
        }
    } else if ([&] { cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); return cs != cudaStreamCaptureStatusNone; }()) {
        // inside a capture (omm's integrator taking a run of steps as one graph): the kernels go into that graph directly
        // (an instantiated graph cannot be launched into a capturing stream)
        // (forked only without virtual sites: OpenMM moves a site's force onto its atoms at the end of the evaluation, on
        // its stream, which must then see this force's share - joined here, before OpenMM's later kernels)
        // (and with another omm force in the context, on OpenMM's stream: the two share the device's constants)
        if (shared->dynamicsOnly && (virtualSites || nb->sharedConsts)) {
            nb->nexcNow = nexcFree;
            try {
            if (link.beforeOut) {   // (a barostat's move this step, as below - the sites move with their molecules)
                if (parts != 3) throw OpenMMException("OmmNonbondedForce: a barostat's move on the device needs the force whole in the integration's force groups");
                evaluate(st, rebuild, true, pos, corr, atomIndex, force, 0, false, parts, &link.beforeOut);
            } else
            evaluate(st, rebuild, false, pos, corr, atomIndex, force, cap, false, parts);
            } catch (...) { nb->nexcNow = -1; throw; }   // (the exceptions' count whole again for the next evaluation)
            nb->nexcNow = -1;
        } else if (shared->dynamicsOnly) {
            if (!sDyn) { CK(cudaStreamCreateWithFlags(&sDyn, cudaStreamNonBlocking)); CK(cudaEventCreateWithFlags(&evDyn, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&link.done, cudaEventDisableTiming)); }
            nb->nexcNow = nexcFree;
            CK(cudaEventRecord(evDyn, st));
            if (shared->prevSet) { CK(cudaStreamWaitEvent(sDyn, shared->evPrev, 0)); waitOut = evDyn; }
            else CK(cudaStreamWaitEvent(sDyn, evDyn, 0));   // (a graph's first step: the stream joins the capture here)
            if (!evHold) CK(cudaEventCreateWithFlags(&evHold, cudaEventDisableTiming));
            holdSt = nb->prm.allPairs ? nullptr : st;
            try {
            if (link.beforeOut) {   // (a barostat's move this step: the energy with the forces, no overflow atoms - the list whole)
                if (parts != 3) throw OpenMMException("OmmNonbondedForce: a barostat's move on the device needs the force whole in the integration's force groups");
                evaluate(sDyn, rebuild, true, pos, corr, atomIndex, force, 0, true, parts, &link.beforeOut);
            } else
            evaluate(sDyn, rebuild, false, pos, corr, atomIndex, force, cap, true, parts);
            } catch (...) { holdSt = nullptr; waitOut = nullptr; nb->nexcNow = -1; throw; }
            holdSt = nullptr; waitOut = nullptr;
            CK(cudaEventRecord(link.done, sDyn)); link.pending = true;
            nb->nexcNow = -1;
        } else evaluate(st, rebuild, false, pos, corr, atomIndex, force, cap, false, parts);
    } else {
        cudaGraphExec_t& g = rebuild ? gRebuild[parts] : gStep[parts];
        if (!g) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(sCap, cudaStreamCaptureModeThreadLocal));
            try { evaluate(sCap, rebuild, false, pos, corr, atomIndex, force, cap, false, parts); }
            catch (...) { cudaGraph_t gg = nullptr; cudaStreamEndCapture(sCap, &gg); if (gg) cudaGraphDestroy(gg); throw; }   // (the stream out of capture: else every later capture fails)
            CK(cudaStreamEndCapture(sCap, &graph)); CK(cudaGraphInstantiate(&g, graph, cudaGraphInstantiateFlagUseNodePriority)); CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(g, st));
    }
    nb->checkFlagsIfDue(st);
    return energy;
}

// ---- the ForceImpl
class OmmNonbondedForceImpl : public ForceImpl {
public:
    explicit OmmNonbondedForceImpl(const OmmNonbondedForce& owner) : owner(owner) {}
    void initialize(ContextImpl& context) override {
        // an accuracy past omm's reach (a tolerance under 1e-7, or given PME parameters implying one): OpenMM's own
        // NonbondedForce kernel computes it, as for a platform other than CUDA, the reason said
        if (context.getPlatform().getName() == "CUDA" && (owner.method == NonbondedForce::PME || owner.method == NonbondedForce::Ewald || owner.method == NonbondedForce::LJPME)) {
            Vec3 a, b, c; context.getSystem().getDefaultPeriodicBoxVectors(a, b, c); const double box[3] = {a[0], b[1], c[2]};
            const double tol = impliedTolerance(owner, box);
            if (tol < OMM_REACH) {
                fprintf(stderr, "OmmNonbondedForce: forces good to %.1e relative asked for, past omm's reach (%.0e): OpenMM's NonbondedForce kernel computes them\n", tol, OMM_REACH);
                kernel = Kernel(new DelegateOmmNonbondedKernel(OmmNonbondedKernel::Name(), context.getPlatform(), context));
                kernel.getAs<OmmNonbondedKernel>().initialize(context.getSystem(), owner);
                return;
            }
        }
        kernel = context.getPlatform().createKernel(OmmNonbondedKernel::Name(), context);
        kernel.getAs<OmmNonbondedKernel>().initialize(context.getSystem(), owner);
    }
    const OmmNonbondedForce& getOwner() const override { return owner; }
    void updateContextState(ContextImpl&, bool&) override { kernel.getAs<OmmNonbondedKernel>().stepBegins(); }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override {
        // (NonbondedForceImpl's rule: the direct space in the force's group, the reciprocal in its own if it has one)
        const bool direct = owner.includeDirectSpace && (groups & (1 << owner.getForceGroup()));
        // (without a reciprocal space - a reaction field, no cutoff - everything is the direct space's)
        const bool recip = owner.ewaldLike() ? (groups & (1 << (owner.reciprocalGroup >= 0 ? owner.reciprocalGroup : owner.getForceGroup()))) != 0 : direct;
        if (!direct && !recip) return 0;
        return kernel.getAs<OmmNonbondedKernel>().execute(context, includeForces, includeEnergy, direct, recip);
    }
    std::map<std::string, double> getDefaultParameters() override {
        std::map<std::string, double> m; for (size_t g = 0; g < owner.globalNames.size(); g++) m[owner.globalNames[g]] = owner.globalDefaults[g]; return m;
    }
    std::vector<std::string> getKernelNames() override { return {OmmNonbondedKernel::Name()}; }
    void updateParametersInContext(ContextImpl& context, const OmmNonbondedForce& f) { kernel.getAs<OmmNonbondedKernel>().copyParametersToContext(context, f); context.systemChanged(); }
private:
    const OmmNonbondedForce& owner; Kernel kernel;
};
ForceImpl* OmmNonbondedForce::createImpl() const { return new OmmNonbondedForceImpl(*this); }
void OmmNonbondedForce::updateFromNonbondedForce(const NonbondedForce& changed, Context& context, int source) { OmmNonbondedForce f(changed); f.source = source; f.updateContextsForce(context); }
void OmmNonbondedForce::updateContextsForce(Context& context) const {
    ContextImpl& ci = const_cast<OmmNonbondedForce*>(this)->getContextImpl(context);
    std::vector<OmmNonbondedForceImpl*> all, mine;   // (of several omm forces, the one made from the same NonbondedForce)
    for (ForceImpl* fi : ci.getForceImpls())
        if (auto* impl = dynamic_cast<OmmNonbondedForceImpl*>(fi)) { all.push_back(impl); if (source && static_cast<const OmmNonbondedForce&>(impl->getOwner()).source == source) mine.push_back(impl); }
    if (all.empty()) throw OpenMMException("OmmNonbondedForce: the context has no OmmNonbondedForce to update");
    if (all.size() > 1 && mine.size() != 1) throw OpenMMException("OmmNonbondedForce: cannot tell which of the context's omm forces to update: pass the object that one of them was made from, and don't copy the System after converting");
    OmmNonbondedForceImpl* impl = (all.size() == 1 ? all : mine)[0]; impl->updateParametersInContext(ci, *this);
    // and into the System's force, where a NonbondedForce's own changes are: Context::reinitialize, a new context and
    // the System's XML start from it (the System's other contexts keep their own values, as OpenMM's do)
    OmmNonbondedForce& f = const_cast<OmmNonbondedForce&>(impl->getOwner()); std::lock_guard<std::mutex> l(ommSharedMu);
    f.q = q; f.sig = sig; f.eps = eps; f.ei = ei; f.ej = ej; f.eqq = eqq; f.esig = esig; f.eeps = eeps;
    if (f.globalNames == globalNames) { f.globalDefaults = globalDefaults; f.particleOffsets = particleOffsets; f.exceptionOffsets = exceptionOffsets; }
}
void OmmNonbondedForce::updateParametersInContext(Context& context) { static_cast<OmmNonbondedForceImpl&>(getImplInContext(context)).updateParametersInContext(getContextImpl(context), *this); }

// ---- the factory and the proxy
KernelImpl* createIntegrator(std::string name, const Platform& platform, CudaContext& cu);   // (OmmIntegrator.cuh)
KernelImpl* createBarostat(std::string name, const Platform& platform, CudaContext& cu);     // (OmmBarostat.cuh)
KernelImpl* createCustomGB(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context);   // (OmmGB.cuh)
KernelImpl* createGBSAOBC(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context);   // (OmmGB.cuh)
class OmmKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (name == ApplyMonteCarloBarostatKernel::Name()) {   // (omm's, for a System with omm's force; OpenMM's own otherwise)
            bool omm = false; for (int i = 0; i < context.getSystem().getNumForces(); i++) omm |= dynamic_cast<const OmmNonbondedForce*>(&context.getSystem().getForce(i)) != nullptr;
            if (!omm || data.contexts.size() != 1) return new CommonApplyMonteCarloBarostatKernel(name, platform, *data.contexts[0]);
            return createBarostat(name, platform, *data.contexts[0]);
        }
        if (name == CalcCustomGBForceKernel::Name()) {   // (omm's, for a System with omm's force on one GPU; OpenMM's own otherwise)
            bool omm = false; for (int i = 0; i < context.getSystem().getNumForces(); i++) omm |= dynamic_cast<const OmmNonbondedForce*>(&context.getSystem().getForce(i)) != nullptr;
            if (!omm || data.contexts.size() != 1) return CudaKernelFactory().createKernelImpl(name, platform, context);
            return createCustomGB(name, platform, *data.contexts[0], context);
        }
        if (name == CalcGBSAOBCForceKernel::Name()) {   // (the same rule, and omm's integrator: OpenMM's hand-written GBSAOBC kernel
                                                        // is faster than omm's generic ones step for step - 1062 against 962 ns/day on
                                                        // DHFR's protein - and omm's win only by keeping the step in its graphs, 1153)
            bool omm = false; for (int i = 0; i < context.getSystem().getNumForces(); i++) omm |= dynamic_cast<const OmmNonbondedForce*>(&context.getSystem().getForce(i)) != nullptr;
            if (!omm || data.contexts.size() != 1 || !dynamic_cast<OmmLangevinMiddleIntegrator*>(&context.getIntegrator())) return CudaKernelFactory().createKernelImpl(name, platform, context);
            return createGBSAOBC(name, platform, *data.contexts[0], context);
        }
        // a context over several GPUs (DeviceIndex "0,1"): omm's force on the first, whose force buffer OpenMM sums the
        // others' into; omm's integrator takes one GPU (OpenMM's integrators take several)
        if (name == OmmNonbondedKernel::Name()) return new CalcOmmNonbondedKernel(name, platform, *data.contexts[0], data.contexts.size() > 1);
        if (data.contexts.size() != 1) throw OmmNotNative("a context over " + std::to_string(data.contexts.size()) + " GPUs (omm's step takes one)");
        if (name == "IntegrateOmmLangevinMiddle") return createIntegrator(name, platform, *data.contexts[0]);
        throw OpenMMException("omm: no kernel " + name);
    }
};
class OmmDelegateFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        if (name == OmmNonbondedKernel::Name()) return new DelegateOmmNonbondedKernel(name, platform, context);
        throw OpenMMException("omm: no kernel " + name + " on the " + platform.getName() + " platform");
    }
};
// serialized as the NonbondedForce it stands for, under its own type, with omm's settings beside: so Python makes one by
// serializing a NonbondedForce and renaming its type (omm_openmm.py), with no wrapper build
class OmmNonbondedForceProxy : public SerializationProxy {
public:
    OmmNonbondedForceProxy() : SerializationProxy("OmmNonbondedForce") {}
    void serialize(const void* object, SerializationNode& node) const override {
        const OmmNonbondedForce& f = *static_cast<const OmmNonbondedForce*>(object);
        NonbondedForce nbf = f.toNonbondedForce();
        SerializationProxy::getProxy(typeid(NonbondedForce)).serialize(&nbf, node);
        node.setDoubleProperty("ommSkin", f.skin).setDoubleProperty("ommSkinH", f.skinH).setIntProperty("ommOverflow", f.overflowCap);
        node.setIntProperty("ommP", f.meshP).setDoubleProperty("ommC", f.splitC).setDoubleProperty("ommC1", f.windowC1);
    }
    void* deserialize(const SerializationNode& node) const override {
        // (ommFrom: the address of a NonbondedForce in this process, the node carrying omm's settings alone -
        // omm_openmm.NonbondedForce, which has the force itself: its XML written and read back was 19 s for STMV's
        // million particles. A serialized OmmNonbondedForce never has it: serialize writes the force whole)
        OmmNonbondedForce* f;
        if (node.hasProperty("ommFrom")) f = new OmmNonbondedForce(*reinterpret_cast<const NonbondedForce*>((uintptr_t)std::stoull(node.getStringProperty("ommFrom"))));
        else { NonbondedForce* nbf = static_cast<NonbondedForce*>(SerializationProxy::getProxy("NonbondedForce").deserialize(node)); f = new OmmNonbondedForce(*nbf); delete nbf; }
        f->source = node.getIntProperty("ommSource", 0);
        f->skin = node.getDoubleProperty("ommSkin", -1); f->skinH = node.getDoubleProperty("ommSkinH", -1); f->overflowCap = node.getIntProperty("ommOverflow", -1);
        f->meshP = node.getIntProperty("ommP", -1); f->splitC = node.getDoubleProperty("ommC", -1); f->windowC1 = node.getDoubleProperty("ommC1", -1);
        return f;
    }
};

}  // namespace OmmPlugin

#include "OmmBarostat.cuh"
#include "OmmGB.cuh"
#include "OmmIntegrator.cuh"
namespace OmmPlugin { KernelImpl* createBarostat(std::string name, const Platform& platform, CudaContext& cu) { return new OmmApplyMonteCarloBarostatKernel(name, platform, cu); } }

extern "C" OPENMM_EXPORT void registerPlatforms() {}
// for Python (omm_openmm.updateParametersInContext), which has the NonbondedForce and Context as SWIG pointers: 0, or 1
// with the exception's message in err
extern "C" OPENMM_EXPORT int ommUpdateParametersInContext(void* nonbonded, void* context, char* err, int errLen, int source) {
    try { OmmPlugin::OmmNonbondedForce::updateFromNonbondedForce(*static_cast<const NonbondedForce*>(nonbonded), *static_cast<Context*>(context), source); return 0; }
    catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
// the device barostat's state (omm_openmm.barostat_state): 0 and out[0..34], 2 when the context's integrator makes no
// moves on the device, 1 with the exception's message in err
extern "C" OPENMM_EXPORT int ommBarostatState(void* context, double* out, char* err, int errLen) {
    try {
        auto* i = dynamic_cast<OmmPlugin::OmmLangevinMiddleIntegrator*>(&static_cast<Context*>(context)->getIntegrator());
        return i && i->barostatState(out) ? 0 : 2;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
// whether the context's omm integrator runs omm-md's loop in its graphs (omm_openmm.native_loop): 0 yes, 2 no - why in
// err - and 1 with an exception's message in err
// the list's settings timed again in the context's omm integrator's next graphs (omm_openmm.tune_list): 0, 2 when the
// integrator is not omm's, 1 with an exception's message in err
// 0 when the context's omm integrator has its list's settings (timed, or not to be), 3 while it is still timing them, 2
// when the integrator is not omm's, 1 with an exception's message in err (omm_openmm.list_tuned)
extern "C" OPENMM_EXPORT int ommListTuned(void* context, char* err, int errLen) {
    try {
        auto* i = dynamic_cast<OmmPlugin::OmmLangevinMiddleIntegrator*>(&static_cast<Context*>(context)->getIntegrator());
        if (!i) return 2;
        return i->listTuned() ? 0 : 3;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
extern "C" OPENMM_EXPORT int ommTuneList(void* context, char* err, int errLen) {
    try {
        auto* i = dynamic_cast<OmmPlugin::OmmLangevinMiddleIntegrator*>(&static_cast<Context*>(context)->getIntegrator());
        if (!i) return 2;
        i->retuneList(); return 0;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
extern "C" OPENMM_EXPORT int ommNativeLoop(void* context, char* err, int errLen) {
    try {
        auto* i = dynamic_cast<OmmPlugin::OmmLangevinMiddleIntegrator*>(&static_cast<Context*>(context)->getIntegrator());
        std::string why = "not an omm integrator";
        const bool on = i && i->nativeState(why);
        snprintf(err, errLen, "%s", on ? "" : why.c_str()); return on ? 0 : 2;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
extern "C" OPENMM_EXPORT void registerKernelFactories() {
    using namespace OmmPlugin;
    // (the engine keeps the caller's context around cuFFT's calls through these: nonbonded.cuh, KeepContext)
    omm::ctxGet = [](void** c) { return (int)cuCtxGetCurrent((CUcontext*)c); };
    omm::ctxSet = [](void* c) { return (int)cuCtxSetCurrent((CUcontext)c); };
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& p = Platform::getPlatform(i);
        if (p.getName() == "CUDA") { p.registerKernelFactory(OmmNonbondedKernel::Name(), new OmmKernelFactory()); p.registerKernelFactory("IntegrateOmmLangevinMiddle", new OmmKernelFactory());
                                    p.registerKernelFactory(ApplyMonteCarloBarostatKernel::Name(), new OmmKernelFactory());   // (OmmBarostat.cuh)
                                    p.registerKernelFactory(CalcCustomGBForceKernel::Name(), new OmmKernelFactory());   // (OmmGB.cuh)
                                    p.registerKernelFactory(CalcGBSAOBCForceKernel::Name(), new OmmKernelFactory()); }
        if (p.getName() != "CUDA") p.registerKernelFactory(OmmNonbondedKernel::Name(), new OmmDelegateFactory());   // (Reference, CPU, OpenCL, HIP...: OpenMM's own kernel)
    }
    SerializationProxy::registerProxy(typeid(OmmNonbondedForce), new OmmNonbondedForceProxy());
    SerializationProxy::registerProxy(typeid(OmmLangevinMiddleIntegrator), new OmmLangevinMiddleIntegratorProxy());
}
