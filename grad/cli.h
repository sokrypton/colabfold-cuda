// A grad test's command line: every setting is a flag (no environment is read), an unknown flag is refused, and a
// value that does not parse is refused.
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace grad::cli {

// `--name=<value>`'s value when `a` is that flag, else nullptr (`name` is given with its dashes, without the =)
inline const char* value(const char* a, const char* name) {
  const size_t n = strlen(name);
  return !strncmp(a, name, n) && a[n] == '=' ? a + n + 1 : nullptr;
}
[[noreturn]] inline void refuse(const char* a, const char* why) { fprintf(stderr, "%s: %s\n", a, why); exit(2); }
inline double number(const char* a, const char* v) {
  if (!*v || std::isspace((unsigned char)*v)) refuse(a, "not a number");
  char* end = nullptr;
  errno = 0;
  const double x = strtod(v, &end);
  if (*end || errno == ERANGE || !std::isfinite(x)) refuse(a, "not a number");
  return x;
}
inline int count(const char* a, const char* v) {
  if (!*v || std::isspace((unsigned char)*v)) refuse(a, "not a count");
  char* end = nullptr;
  errno = 0;
  const long x = strtol(v, &end, 10);
  if (*end || errno == ERANGE || x < 0 || x > INT_MAX) refuse(a, "not a count");
  return (int)x;
}
inline const char* path(const char* a, const char* v) { if (!*v) refuse(a, "names no file"); return v; }
[[noreturn]] inline void unknown(const char* a) { fprintf(stderr, "unknown flag %s\n", a); exit(2); }

}  // namespace grad::cli
