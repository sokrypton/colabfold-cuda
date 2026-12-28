// Hold projectPairs to Protenix on REAL exported bounds, not a synthetic case.
//
// The earlier test used 12 atoms and 7 pairs. That proved the arithmetic; it said nothing about 570
// pairs over two ligands, where many pairs share atoms, the Gram matrix is far larger, and the
// bounds are whatever ATP and NAG actually imply. The case here is the featuriser's own exported
// tables, perturbed by 0.35 A so the projection has work to do, with Protenix's delta alongside.
//
// Built against the case file af3/test/fixtures/pxpairwise_atp_nag.txt.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include "../src/pxproject.cuh"

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: pxpairwise_real_test <case.txt>\n"); return 2; }
  std::ifstream in(argv[1]);
  if (!in) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }

  size_t atoms = 0, m = 0;
  in >> atoms >> m;
  std::vector<double> coords(atoms * 3);
  for (size_t k = 0; k < atoms * 3; ++k) in >> coords[k];

  std::vector<int> idx(m * 2), isBond(m), isAngle(m);
  lf::pxproject::PairBounds b;
  b.lower.resize(m); b.upper.resize(m); b.state.resize(m);
  for (size_t k = 0; k < m; ++k) {
    std::string up;
    in >> idx[k] >> idx[m + k] >> b.lower[k] >> up >> isBond[k] >> isAngle[k];
    b.upper[k] = (up == "inf") ? INFINITY : std::strtod(up.c_str(), nullptr);
    b.state[k] = (isBond[k] ? 1 : 0) + (isAngle[k] ? 2 : 0);
  }
  std::vector<double> want(atoms * 3);
  for (size_t k = 0; k < atoms * 3; ++k) in >> want[k];

  int nb = 0, na = 0;
  for (size_t k = 0; k < m; ++k) { nb += isBond[k]; na += isAngle[k]; }
  std::printf("  %zu slots, %zu pairs: %d bond, %d angle, %zu clash\n", atoms, m, nb, na,
              m - (size_t)nb - (size_t)na);

  int violated = 0;
  for (size_t k = 0; k < m; ++k) {
    const int i = idx[k], j = idx[m + k];
    double d2 = 0;
    for (int c = 0; c < 3; ++c) {
      const double r = coords[(size_t)i * 3 + c] - coords[(size_t)j * 3 + c];
      d2 += r * r;
    }
    const double len = std::sqrt(d2);
    if (len < b.lower[k] || len > b.upper[k]) ++violated;
  }
  std::printf("  violated before: %d\n", violated);

  std::vector<double> delta(atoms * 3, 0.0);
  lf::pxproject::projectPairs(coords.data(), atoms, idx.data(), m, b, isBond.data(), isAngle.data(),
                              delta.data());

  double worst = 0.0;
  int moved = 0;
  for (size_t a = 0; a < atoms; ++a) {
    double mag = 0;
    for (int c = 0; c < 3; ++c) {
      worst = std::fmax(worst, std::fabs(delta[a * 3 + c] - want[a * 3 + c]));
      mag += std::fabs(delta[a * 3 + c]);
    }
    if (mag > 0) ++moved;
  }
  std::printf("  moved %d slot(s)\n", moved);
  std::printf("  worst difference from protenix: %.3e\n", worst);
  std::printf("  %s\n", worst < 1e-9 ? "MATCHES" : "DOES NOT MATCH");
  return worst < 1e-9 ? 0 : 1;
}
