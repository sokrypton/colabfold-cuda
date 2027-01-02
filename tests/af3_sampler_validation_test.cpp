// g++ -std=c++17 -O2 -fsanitize=address,undefined -Iaf3/src tests/af3_sampler_validation_test.cpp -o /tmp/af3_sampler_validation_test && /tmp/af3_sampler_validation_test
// Regression test for validateDiffusionOptions(opt, steps) in af3/src/sampler.cuh:
// verifies incompatible per-job sampler flags return false instead of terminating --serve via lfExit(1).
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

struct MockModel {
  std::map<std::string, double> values;
  bool flag(const std::string& k) const {
    auto it = values.find(k);
    return it != values.end() && it->second != 0.0;
  }
  bool has(const std::string& k) const { return values.count(k) != 0; }
  double meta(const std::string& k) const { return values.at(k); }
};
static MockModel M;

#define LF_SAMPLER_OPTIONS_ONLY
#include "sampler.cuh"

int main() {
  // 1. Chai-1 dialect rejects --update=multistep and --schedule-split.
  M.values.clear();
  M.values["trunk.dialect.chaiSampler"] = 1.0;
  {
    DiffusionOptions opt;
    assert(validateDiffusionOptions(opt, 25));

    DiffusionOptions ms;
    assert(diffusionFlag("--update=multistep", ms) == 1);
    assert(!validateDiffusionOptions(ms, 25));

    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 25));

    // Non-finite or negative splitAt must be rejected on chai-1 too (NaN bypasses splitAt > 0).
    for (double badAt : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         -1.0}) {
      DiffusionOptions bad;
      bad.splitAt = badAt;
      bad.splitAbove = 5;
      assert(!validateDiffusionOptions(bad, 25));
    }
  }

  // 2. AF3 dialect (scheduleTail == 0) checks 1 <= splitAbove < steps and finite splitAt >= 0.
  M.values.clear();
  {
    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 10));  // splitAbove == steps -> invalid
    assert(!validateDiffusionOptions(sp, 5));   // splitAbove > steps  -> invalid
    assert(validateDiffusionOptions(sp, 11));   // splitAbove < steps  -> valid

    // Programmatic/server DiffusionOptions with splitAbove < 1 must be rejected (avoids 0/0 NaN schedule).
    for (int badAbove : {0, -1, -2}) {
      DiffusionOptions bad;
      bad.splitAt = 3.0;
      bad.splitAbove = badAbove;
      assert(!validateDiffusionOptions(bad, 20));
    }
    {
      DiffusionOptions edge;
      edge.splitAt = 3.0;
      edge.splitAbove = 1;
      assert(!validateDiffusionOptions(edge, 1));
      assert(validateDiffusionOptions(edge, 2));
    }
    for (double badAt : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         -0.5}) {
      DiffusionOptions bad;
      bad.splitAt = badAt;
      bad.splitAbove = 5;
      assert(!validateDiffusionOptions(bad, 20));
    }
  }

  // 3. Non-AF3 scheduleTail (e.g. Boltz=1, Protenix=2, IntelliFold=3) rejects --schedule-split, allows default.
  for (int tail : {1, 2, 3}) {
    M.values.clear();
    M.values["trunk.dialect.sampler.scheduleTail"] = (double)tail;
    DiffusionOptions def;
    assert(validateDiffusionOptions(def, 25));

    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 25));
  }

  // 4. The float flags refuse what is not a number (#574, doubleFlag): strtod alone takes "1,6" as 1 and "0x10" as 16.
  for (const char* flag : {"--step-scale=", "--motif-until=", "--multistep-below="}) {
    for (const char* bad : {"", "abc", "1,6", "0x10", "0X1p4", "-1", "+1", " 1", "1 ", "1x", "nan", "inf", "1e999"}) {
      DiffusionOptions o;
      const DiffusionOptions was;
      assert(diffusionFlag((std::string(flag) + bad).c_str(), o) == -1);
      assert(o.stepScale == was.stepScale && o.motifUntil == was.motifUntil && o.multistepBelow == was.multistepBelow);
      assert(!o.given);
    }
  }
  {
    DiffusionOptions o;
    assert(diffusionFlag("--step-scale=1.5", o) == 1 && o.stepScale == 1.5 && o.given);
    assert(diffusionFlag("--step-scale=.5", o) == 1 && o.stepScale == 0.5);
    assert(diffusionFlag("--step-scale=1e2", o) == 1 && o.stepScale == 100.0);   // (scientific notation is a number)
    assert(diffusionFlag("--step-scale=0", o) == -1);                            // (its own positive-number guard)
    assert(diffusionFlag("--motif-until=0", o) == 1 && o.motifUntil == 0.0);
    assert(diffusionFlag("--motif-until=4", o) == 1 && o.motifUntil == 4.0);
    assert(diffusionFlag("--multistep-below=4.0", o) == 1 && o.multistepBelow == 4.0);
  }

  std::printf("af3_sampler_validation_test: ok\n");
  return 0;
}
