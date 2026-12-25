#pragma once
#include <charconv>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// The confidence files use fixed two-place decimals. Store the separator
// with each field so every common value needs one seven-byte copy.
namespace matrixjson {
struct Fields {
  char text[10000][8]{};
  Fields() {
    for (int i = 0; i < 10000; ++i) {
      auto p = text[i];
      p[0] = '0' + i / 1000; p[1] = '0' + i / 100 % 10; p[2] = '.';
      p[3] = '0' + i / 10 % 10; p[4] = '0' + i % 10; p[5] = ','; p[6] = ' ';
    }
  }
};

inline void append(std::string& json, const std::vector<float>& values, int n) {
  static const Fields fields;
  char buf[8192];
  json += '[';
  for (int i = 0; i < n; ++i) {
    json += i ? ",\n  [" : "[";
    char* out = buf;
    for (int k = 0; k < n; ++k) {
      if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
      float v = values[(size_t)i * n + k];
      if (v >= 0 && v < 99.99f && !std::signbit(v)) {
        // Scaling binary32 by 100 is exact in binary64. Round half to
        // even as in to_chars, including exactly representable ties.
        double x = (double)v * 100;
        unsigned q = (unsigned)(x + 0.5);
        q -= (q - x == 0.5) & (q & 1);
        unsigned skip = q < 1000;
        std::memcpy(out, fields.text[q] + skip, 7);
        out += 7 - skip;
      } else {
        out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
        *out++ = ','; *out++ = ' ';
      }
    }
    json.append(buf, out - 2);
    json += ']';
  }
  json += ']';
}
}  // namespace matrixjson
