// nvcc -std=c++17 -Iaf3/src tests/scratch_credit_history_test.cu -o /tmp/scratch-credit-history
#include "common.cuh"
#include <cstdio>

int main() {
  // The first decision has already been made. Re-asking at the same size
  // exercises only the host bookkeeping, without querying device memory.
  auto& plan = LEVERS["grid.chain"];
  plan.decided = plan.taken = true;
  plan.reserved = 128;
  SHARED_SLOT["grid.a"] = SHARED_SLOT["grid.b"] = 0;
  int backing = 0;
  SCRATCH["slot.0"] = {&backing, 64};

  lever("grid.chain", 128, {{"grid.a", 12}, {"grid.b", 10}});
  for (int block = 0; block < 64; ++block)
    lever("grid.chain", 128, {{"grid.b", 40}, {"grid.a", 32}});
  if (plan.held.size() != 2 || othersReserved("other") != 116) {
    std::fputs("repeated requests must retain two logical names and credit the shared slot once\n", stderr);
    return 1;
  }

  SHARED_SLOT.erase("grid.b");
  int second = 0;
  SCRATCH["grid.b"] = {&second, 32};
  if (othersReserved("other") != 106) {
    std::fputs("separate backings must each receive their first recorded credit\n", stderr);
    return 1;
  }

  // Grow the plan past the short-history path. A late alias of an early
  // operand still receives no second credit, even with a larger limit.
  for (int i = 0; i < 7; ++i) {
    const std::string name = "operand." + std::to_string(i);
    SCRATCH[name] = {&backing, 1};
    lever("grid.chain", 128, {{name.c_str(), 1}});
    if (othersReserved("other") != 105u - i) return 1;
  }
  SHARED_SLOT["late.alias"] = 0;
  lever("grid.chain", 128, {{"late.alias", 64}});
  if (othersReserved("other") != 99) {
    std::fputs("long reservations must credit each physical slot once\n", stderr);
    return 1;
  }
  std::puts("PASS bounded scratch credit history");
  return 0;
}
