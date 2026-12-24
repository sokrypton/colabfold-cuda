// Standalone pure-CPU test for omm::HostSystem::load edge cases (n == 0 non-full/full, negative counts).
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include "system.h"

static void writeMinimal(const std::string& path, int32_t n, int32_t nexc, bool addFull = false, int32_t bondCount = 0) {
  FILE* f = fopen(path.c_str(), "wb");
  int32_t h[3] = {0x4f4d4d31, n, nexc};
  double hd[5] = {3.0, 3.0, 3.0, 1.0, 1e-4};
  double refE = 1.25;
  fwrite(h, 4, 3, f);
  fwrite(hd, 8, 5, f);
  fwrite(&refE, 8, 1, f);
  if (addFull) {
    int32_t counts[4] = {bondCount, 0, 0, 0};
    fwrite(counts, 4, 4, f);
    double allE = 2.5, disp = 0.0;
    fwrite(&allE, 8, 1, f);
    fwrite(&disp, 8, 1, f);
  }
  fclose(f);
}

int main() {
  const std::string pNonFull = "/tmp/omm_sys_n0_nonfull.bin";
  const std::string pFull = "/tmp/omm_sys_n0_full.bin";
  const std::string pNeg = "/tmp/omm_sys_neg.bin";
  const std::string pNegM = "/tmp/omm_sys_negm.bin";

  // 1. Valid non-full system with n == 0 previously entered full=true and threw "short read".
  writeMinimal(pNonFull, 0, 0, false);
  omm::HostSystem s0 = omm::HostSystem::load(pNonFull);
  if (s0.n != 0 || s0.full || s0.ref_energy != 1.25) {
    fprintf(stderr, "FAIL: non-full n=0 load mismatch\n");
    return 1;
  }

  // 2. Valid full system with n == 0 still loads with full=true.
  writeMinimal(pFull, 0, 0, true, 0);
  omm::HostSystem s1 = omm::HostSystem::load(pFull);
  if (s1.n != 0 || !s1.full || s1.all_energy != 2.5) {
    fprintf(stderr, "FAIL: full n=0 load mismatch\n");
    return 1;
  }

  // 3. Negative n throws runtime_error cleanly instead of bad_alloc/length_error.
  writeMinimal(pNeg, -1, 0, false);
  bool caught = false;
  try { (void)omm::HostSystem::load(pNeg); } catch (const std::runtime_error&) { caught = true; }
  if (!caught) {
    fprintf(stderr, "FAIL: negative n did not throw runtime_error\n");
    return 1;
  }

  // 4. Negative section count m throws runtime_error instead of silently skipping 0 entries.
  writeMinimal(pNegM, 0, 0, true, -5);
  caught = false;
  try { (void)omm::HostSystem::load(pNegM); } catch (const std::runtime_error&) { caught = true; }
  if (!caught) {
    fprintf(stderr, "FAIL: negative section count m did not throw runtime_error\n");
    return 1;
  }

  remove(pNonFull.c_str()); remove(pFull.c_str()); remove(pNeg.c_str()); remove(pNegM.c_str());
  printf("PASS system_load_test\n");
  return 0;
}
