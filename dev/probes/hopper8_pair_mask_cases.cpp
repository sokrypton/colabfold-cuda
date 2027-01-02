#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define __device__
#define __forceinline__ inline
#include "group.inc"

#define LF_FL_SP_SEER 1
#define LF_FL8_SP_SEER_4K 1
#define LF_FL_SEER_JOINT 1

namespace {
constexpr int heads = 4;
constexpr uint64_t bit(int key) { return uint64_t{1} << key; }
int __popcll(uint64_t value) { return __builtin_popcountll(value); }

struct Params { const uint32_t* spBuf; int rows; };

template<int PAIR8>
uint64_t read(const Params& p, int tiles, int row, int head, int queryTile, bool trip, bool pair) {
  constexpr bool SPARSE = true;
  using SpMaskT = uint64_t;
  const int qt1 = tiles;
#include "reader.inc"
  return getItemMask(64 * queryTile, row, head, trip, pair);
}

// Tag 2 has 32-bit words and a 32-slot stride; tag 3 has 64-bit words and a 64-slot stride.
template<class Word>
struct Table {
  uint32_t header[16]{};
  Word words[4][heads][8 * sizeof(Word)]{};
};

int checks = 0;
void expect(uint64_t got, uint64_t wanted, int n, int row, int head, int qt) {
  if (got != wanted) {
    std::fprintf(stderr, "N=%d row=%d head=%d qt=%d: got %llx, expected %llx\n", n, row, head, qt,
                 static_cast<unsigned long long>(got), static_cast<unsigned long long>(wanted));
    std::exit(1);
  }
  ++checks;
}

template<class Word, int PAIR8>
void check(int n) {
  static_assert(offsetof(Table<Word>, words) == 16 * sizeof(uint32_t));
  const int tiles = (n + 63) / 64, pairQt = tiles - 2;
  // A remainder-one PAIR8 has a triple immediately before the pair. Remainder two has a quad.
  constexpr bool trip = PAIR8 == 2;
  constexpr int count = trip ? 3 : 4;
  const int previousQt = pairQt - count;
  for (int rows = 13; rows <= 16; ++rows) {
    for (int row : {0, 8}) {
      for (int h = 0; h < heads; ++h) {
        Table<Word> table{};
        table.header[0] = sizeof(Word) == 4 ? 2 : 3;
        table.header[2] = tiles;
        table.header[3] = heads;
        // Poison unrelated heads, row groups and all query padding with a distinct key.
        for (auto& group : table.words)
          for (auto& head : group)
            for (auto& word : head) word = 7u | bit(3);
        auto& lo = table.words[row / 4][h];
        auto& hi = table.words[row / 4 + 1][h];
        lo[pairQt]     = 7u | bit(4);
        lo[pairQt + 1] = 7u | bit(5);
        hi[pairQt]     = 7u | bit(6);
        hi[pairQt + 1] = 7u | bit(tiles - 1);

        const Params p{table.header, rows};
        expect(read<PAIR8>(p, tiles, row, h, pairQt, false, true),
               7u | bit(4) | bit(5) | bit(6) | bit(tiles - 1), n, row, h, pairQt);

        // The preceding triple/quad uses one four-row group at a time.
        uint64_t previous = 7;
        for (int i = 0; i < count; ++i) {
          lo[previousQt + i] = 7u | bit(8 + i);
          previous |= bit(8 + i);
        }
        expect(read<PAIR8>(p, tiles, row, h, previousQt, trip, false), previous, n, row, h, previousQt);
        expect(read<PAIR8>(p, tiles, row + 4, h, previousQt, trip, false),
               7u | bit(3), n, row + 4, h, previousQt);
      }
    }
  }
}

// A PAIR8 reads two four-row groups. The last pair before a 64-row
// boundary and the first pair after it each pin just one diagonal tile.
void checkPairDiagonal() {
  constexpr int tiles = 10, qt = tiles - 2;
  Table<uint32_t> table{};
  const Params p{table.header, 69};
  // Tag 1 indexes one table per head, independent of row group.
  table.header[0] = 1;
  const uint32_t source = bit(4) | bit(5) | bit(6);
  table.words[0][0][qt] = table.words[0][0][qt + 1] = source;
  for (uint32_t diag : {2u, 10u}) {
    table.header[1] = diag;
    expect(read<1>(p, tiles, 56, 0, qt, false, true),
           source | (diag == 2 ? bit(0) : bit(0) | bit(1)), tiles * 64, 56, 0, qt);
    expect(read<1>(p, tiles, 64, 0, qt, false, true),
           source | (diag == 2 ? bit(1) : bit(0) | bit(1) | bit(2)), tiles * 64, 64, 0, qt);
  }
}

template<class Word>
void checkFloor(unsigned tag) {
  Table<Word> table{};
  table.header[0] = tag;
  table.header[3] = heads;
  const Params p{table.header, 1};
  for (int tiles : {1, 2, 3, 6, 31, 32, 33, 63, 64}) {
    if (tiles > int(8 * sizeof(Word))) continue;
    table.header[2] = tiles;
    const uint64_t live = tiles == 64 ? ~uint64_t{0} : bit(tiles) - 1;
    const uint64_t floor = 7u & live, last = bit(tiles - 1);
    auto checkWord = [&](uint64_t selected, uint64_t wanted) {
      // Nonlive bits must neither reach the result nor count toward the minimum.
      const Word dirty = static_cast<Word>(selected | ~live);
      for (int i = 0; i < 4; ++i) table.words[0][0][i] = dirty;
      const auto got = read<0>(p, tiles, 0, 0, 0, false, false);
      if (got != wanted) std::fprintf(stderr, "floor tag=%u tiles=%d selected=%llx\n",
                                      tag, tiles, static_cast<unsigned long long>(selected));
      expect(got, wanted, tiles * 64, 0, 0, 0);
    };
    checkWord(0, floor);
    checkWord(last, last | floor);
    if (tiles >= 6) {
      checkWord(bit(3) | last, bit(3) | last | floor);
      // Exactly three selected keys must survive without adding any low keys.
      const uint64_t three = bit(3) | bit(4) | last;
      checkWord(three, three);
    }
  }
  if (tag == JointGroups::TAG) return;  // Compact words already describe the whole item.
  constexpr int tiles = 18, pairQt = tiles - 2, quadQt = pairQt - 4;
  table.header[2] = tiles;
  const Params paired{table.header, 8};
  auto& lo = table.words[0][0];
  // The quad reaches three keys across query words. The pair reaches three across row groups.
  lo[quadQt] = bit(3);
  lo[quadQt + 1] = bit(4);
  lo[quadQt + 2] = bit(5);
  lo[pairQt] = bit(3);
  lo[pairQt + 1] = bit(4);
  table.words[1][0][pairQt] = bit(5);
  const uint64_t three = bit(3) | bit(4) | bit(5);
  expect(read<1>(paired, tiles, 0, 0, quadQt, false, false), three, tiles * 64, 0, 0, quadQt);
  expect(read<1>(paired, tiles, 0, 0, pairQt, false, true), three, tiles * 64, 0, 0, pairQt);
}
}  // namespace

int main() {
  check<uint32_t, 2>(1056);
  check<uint64_t, 2>(1056);
  check<uint32_t, 1>(1152);
  check<uint64_t, 1>(1152);
  check<uint64_t, 2>(3872);
  check<uint64_t, 1>(3968);
  checkPairDiagonal();
  std::printf("PASS Hopper8 PAIR8 mask unions (%d checks)\n", checks);
  const int unionChecks = checks;
  checkFloor<uint32_t>(2);
  checkFloor<uint64_t>(3);
  checkFloor<uint64_t>(JointGroups::TAG);
  std::printf("PASS Hopper8 live mask floor (%d checks)\n", checks - unionChecks);
}
