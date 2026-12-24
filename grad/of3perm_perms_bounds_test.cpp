// Standalone pure-CPU test for of3::permuteTruth with empty or short P.perms naming lists.
#include <cstdio>
#include <string>
#include <vector>
#include "of3perm.h"

int main() {
  of3::PermInput P;
  P.n = 1;
  P.dense = 2;
  P.ent = {1};
  P.sym = {0};
  P.asym = {0};
  P.molTok = {0};
  P.ri = {0};
  P.centre = {0};
  P.ligand = {0};
  P.name = {"OD1", "OD2"};
  P.xt = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  P.gm = {1.0, 1.0};

  // Case 1: alternative naming shorter than base -> previously OOB read pit->second[q][1].
  P.perms[{0, 0}] = {{"OD1", "OD2"}, {"OD2"}};
  std::vector<int> keep = {0};
  std::vector<double> xp = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  std::vector<double> xtOut, gmOut;
  of3::permuteTruth(P, keep, xp, xtOut, gmOut);
  if (gmOut.size() != 2 || gmOut[0] != 1.0 || gmOut[1] != 1.0) {
    fprintf(stderr, "FAIL: short naming corrupted output\n");
    return 1;
  }

  // Case 2: empty P.perms vector for a component -> previously OOB read pit->second[0].
  P.perms[{0, 0}] = {};
  of3::permuteTruth(P, keep, xp, xtOut, gmOut);
  if (gmOut.size() != 2 || gmOut[0] != 1.0 || gmOut[1] != 1.0) {
    fprintf(stderr, "FAIL: empty perms corrupted output\n");
    return 1;
  }
  printf("PASS of3perm_perms_bounds_test\n");
  return 0;
}
