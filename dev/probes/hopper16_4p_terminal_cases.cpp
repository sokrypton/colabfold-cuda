// Keep these fixture assertions active with release compiler flags.
#undef NDEBUG

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "terminal_select.inc"

constexpr int BK = 64, BIAS_B = 8192, STG = 65536;
constexpr uint16_t NegInf = 0xfc00u;
constexpr uint32_t Stale = 0x40003c00u;

int requests = 0;
uint32_t readAddress = 0;
bool readTransposed = false;

uint16_t value(int index, int half) {
  return 0x3200u + 32 * half + index;
}

uint32_t expectedWord(int index, int lane, int live) {
  const int key = 8 * (index / 2) + 2 * lane;
  const uint32_t low = key < live ? value(index, 0) : NegInf;
  const uint32_t high = key + 1 < live ? value(index, 1) : NegInf;
  return (high << 16) | low;
}

void loadHigh(uint32_t (&out)[4], uint32_t address, bool transpose) {
  ++requests;
  readAddress = address;
  readTransposed = transpose;
  for (int i = 0; i < 4; ++i) out[i] = expectedWord(i + 12, 0, BK);
}

void ldsm4x(uint32_t (&out)[4], uint32_t address) { loadHigh(out, address, false); }
void ldsm4x_t(uint32_t (&out)[4], uint32_t address) { loadHigh(out, address, true); }

template <int NW, bool BIAS_T>
int check(int live, int tile, int tig, int stage, int bSlot) {
  constexpr bool NLAST = true;
  constexpr uint32_t bBase0 = 0x150u;
  const int n = tile * BK + live;
  uint32_t carry[16], hold[12], reloaded[16];
  std::fill_n(carry, 16, Stale);
  std::fill_n(reloaded, 16, Stale);

  // Model a correctly masked short bias load. Registers beyond its width
  // still hold data from a previous stage until the production fill runs.
  for (int i = 0; i < NW / 4; ++i) carry[i] = expectedWord(i, tig, live);
#include "terminal_fill.inc"
  std::copy_n(carry, 12, hold);

  // The remaining two QK operations reload the high panel and restore
  // the low twelve words from the held terminal prefetch.
#include "terminal_reload.inc"
  requests = 0;
  biasTo4P(tile, stage, reloaded, std::true_type{});
  const uint32_t offset = stage * STG + bSlot * BIAS_B;
  // The standard layout toggles address bits 5 and 6 of fixture base 0x150.
  const uint32_t highPanel = BIAS_T ? bBase0 + 3 * 2048u : 0x130u;
  assert(requests == 1 && readAddress == highPanel + offset && readTransposed == BIAS_T);

  for (int i = 0; i < 16; ++i) {
    const uint32_t expected = expectedWord(i, tig, live);
    assert(carry[i] == expected);
    assert(reloaded[i] == expected);
  }
  return 32;
}

template <int Width>
int checkBucket(int firstLive = Width - 15) {
  int checked = 0;
  for (int live = firstLive; live <= Width; ++live) {
    for (int lane = 0; lane < 4; ++lane) {
      checked += check<Width, false>(live, 2, lane, 0, 0);
      checked += check<Width, true>(live, 2, lane, 1, 0);
      checked += check<Width, false>(live, 63, lane, 1, 3);
      checked += check<Width, true>(live, 63, lane, 0, 3);
    }
  }
  return checked;
}

int main() {
  const int checked = checkBucket<16>() + checkBucket<32>() + checkBucket<48>() + checkBucket<64>(1);
  std::printf("Hopper16 4P terminal carry (reload select=%d): %d exact register-word checks across live widths 1-64\n",
              LF_FL16_4P_RELOAD_SELECT, checked);
}
