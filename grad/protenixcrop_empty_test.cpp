// Standalone pure-CPU test for pxcrop::crop ContiguousCropping on empty tokens and negative chain IDs.
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "protenixcrop.h"

int main() {
  pxcrop::Draws D;
  D.choice = [](const std::vector<double>&) { return 0; };   // ContiguousCropping
  D.randint = [](int lo, int) { return lo; };
  D.randperm = [](int n) { std::vector<int> p(n); for (int i = 0; i < n; ++i) p[i] = i; return p; };

  // 1. Empty token vector previously hit uniq.back() UB/crash in ContiguousCropping.
  bool caught = false;
  try {
    (void)pxcrop::crop({}, 64, {}, D);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  if (!caught) {
    fprintf(stderr, "FAIL: empty tok did not throw std::runtime_error\n");
    return 1;
  }

  // 2. Negative chain ID throws std::runtime_error instead of underflowing len[c].
  caught = false;
  try {
    pxcrop::Token t{-1, {0, 0, 0}, true, 0, 1};
    (void)pxcrop::crop({t}, 64, {}, D);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  if (!caught) {
    fprintf(stderr, "FAIL: negative chain did not throw std::runtime_error\n");
    return 1;
  }

  printf("PASS protenixcrop_empty_test\n");
  return 0;
}
