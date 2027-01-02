#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

namespace {
constexpr int BQ = 64;
#define LF_FL_FASTDIV 1
#define __device__
#define __forceinline__ inline
uint32_t __umulhi(uint32_t x, uint32_t y) { return (uint64_t(x) * y) >> 32; }
struct Params { int n, rows, heads; bool rowHeads = false; };
#include "schedule_common.inc"

struct Launch { BalSched bal; SplitTail st; int grid, items; };
template<int SP_MODE>
Launch setup(Params p, int sms) {
  const int qt1 = (p.n + 63) / 64, rg4 = (p.rows + 3) / 4, grid = sms;
  constexpr bool p8Rem1 = true, usePair8 = true, usePair8_8d = false;
  BalSched bal;
#include "schedule_host.inc"
  SplitTail st;
  fillFastDivs(st, p, gridP8);
  fillBalDivs(bal, p);
  return {bal, st, gridP8, totalItemsP8};
}

int cases = 0, balanced = 0, permutedPrefixes = 0;
long long cells = 0;
template<bool ROW_HEADS>
void check(Params p, int sms) {
  p.rowHeads = ROW_HEADS;
  const Launch launch = setup<0>(p, sms);
  const Launch sparseOnly = setup<2>(p, sms);
  const auto& bal = launch.bal;
  const auto& st = launch.st;
  const int G = launch.grid, heads = p.heads, rg4 = (p.rows + 3) / 4, qt1 = (p.n + 63) / 64;
  constexpr bool IS_P8 = true, SPARSE = true, GATED = false, dynOn = false;
  constexpr int PAIR8 = 2, V8T = 2, LAST = 32, dynItem = 0;
  const int rowGroups = (p.rows + 7) / 8, itemsPerGroup = launch.items / (rowGroups * heads);
  std::vector<uint8_t> seen(p.rows * heads * qt1);
  std::vector<int> loads(G);
  const auto fail = [&](const char* why, int block, int k) {
    std::fprintf(stderr, "%s at N=%d rows=%d row_heads=%d grid=%d block=%d k=%d balanced=%d\n",
                 why, p.n, p.rows, int(ROW_HEADS), G, block, k, bal.on);
    std::exit(1);
  };
  if (sparseOnly.bal.on || sparseOnly.grid != G || sparseOnly.items != launch.items)
    fail("sparse-only balance or launch shape", -1, -1);
  int assigned = 0;
  for (int b = 0; b < G; ++b) {
    struct { unsigned x; } blockIdx{unsigned(b)};
#include "schedule_device.inc"
    for (int k = 0;; ++k) {
      int q0, row0, head;
      bool trip, pair;
      int scalarQ, scalarRow, scalarHead;
      bool scalarTrip, scalarPair;
      const bool live = itemAt(k, q0, row0, head, trip, pair);
      const bool scalarLive = scalarAt(k, scalarQ, scalarRow, scalarHead, scalarTrip, scalarPair);
      if (live != scalarLive) fail("terminal iteration differs from scalar decoder", b, k);
      if (!live) break;
      if (std::tie(q0, row0, head, trip, pair) != std::tie(scalarQ, scalarRow, scalarHead, scalarTrip, scalarPair))
        fail("per-block item order differs from scalar decoder", b, k);
      if (k > launch.items / G || head < 0 || head >= heads || row0 < 0 || row0 >= p.rows ||
          row0 % (pair ? 8 : 4) || q0 < 0 || q0 % BQ) fail("invalid item", b, k);
      if (!bal.on) {
        const int group = ROW_HEADS ? (row0 / 8) * heads + head : head * rowGroups + row0 / 8;
        if (group != (b + k * G) / itemsPerGroup) fail("wrong row/head traversal order", b, k);
      }
      const int qt = q0 / BQ, count = pair ? 2 : trip ? 3 : 4;
      const bool validPair = pair && !trip && qt == qt1 - 2;
      const bool validTriple = trip && !pair && qt == qt1 - 5;
      const bool validQuad = !pair && !trip && qt % 4 == 0 && qt + 4 <= qt1 - 5;
      if (!(validPair || validTriple || validQuad)) fail("wrong query group", b, k);
      for (int r = row0; r < std::min(row0 + (pair ? 8 : 4), p.rows); ++r) {
        for (int t = qt; t < qt + count; ++t) {
          if (seen[(r * heads + head) * qt1 + t]++) fail("duplicate output tile", b, k);
        }
      }
      ++assigned;
      loads[b] += trip ? 3 : 4;  // computeBalSchedGS's light and heavy item weights
    }
  }
  if (assigned != launch.items || std::find(seen.begin(), seen.end(), 0) != seen.end())
    fail("missing output tile", -1, -1);
  const auto extremes = std::minmax_element(loads.begin(), loads.end());
  if (bal.on && *extremes.second - *extremes.first > 1) fail("uneven balanced weights", -1, -1);
  ++cases;
  balanced += bal.on;
  permutedPrefixes += bal.on && bal.P > 0 && bal.d > 1;
  cells += seen.size();
}
}  // namespace

int main() {
  for (int tiles = 13; tiles <= 61; tiles += 4) {
    const int n = (tiles - 1) * 64 + 32;
    for (int rows : {5, 8, 13, 16, 37, 40, 125, 128, 253, 256, n}) {
      for (int sms : {1, 7, 31, 48, 114, 131, 132}) {
        const Params p{n, rows, 4};
        check<false>(p, sms);
        check<true>(p, sms);
      }
    }
  }
  if (!balanced || balanced == cases || !permutedPrefixes) return 1;
  std::printf("PASS Hopper8 static PAIR8 schedule (%d cases, %d balanced, %d permuted prefixes, %lld output tiles)\n",
              cases, balanced, permutedPrefixes, cells);
}
