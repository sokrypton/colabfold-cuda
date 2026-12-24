// Standalone pure-CPU test for grad::cli::count and grad::cli::number validation.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>
#include "cli.h"

template <class Fn>
static bool mustRefuse(Fn&& fn, const char* label) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    if (!freopen("/dev/null", "w", stderr)) _exit(99);
    fn();
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 2) {
    fprintf(stderr, "FAIL %s: expected exit(2), got status=%d\n", label, status);
    return false;
  }
  return true;
}

int main() {
  if (grad::cli::count("--n=0", "0") != 0) return 1;
  if (grad::cli::count("--n=2147483647", "2147483647") != 2147483647) return 1;
  if (std::fabs(grad::cli::number("--x=-3.5", "-3.5") + 3.5) > 1e-12) return 1;

  // Overflow past INT_MAX previously truncated to -2147483648 / -1.
  if (!mustRefuse([] { (void)grad::cli::count("--n=2147483648", "2147483648"); }, "count_int_max_plus_1")) return 1;
  if (!mustRefuse([] { (void)grad::cli::count("--n=99999999999999999999", "99999999999999999999"); }, "count_erange")) return 1;
  if (!mustRefuse([] { (void)grad::cli::count("--n= 5", " 5"); }, "count_leading_space")) return 1;

  // Non-finite numbers and overflow previously passed number().
  if (!mustRefuse([] { (void)grad::cli::number("--x=nan", "nan"); }, "number_nan")) return 1;
  if (!mustRefuse([] { (void)grad::cli::number("--x=inf", "inf"); }, "number_inf")) return 1;
  if (!mustRefuse([] { (void)grad::cli::number("--x=1e400", "1e400"); }, "number_overflow")) return 1;
  if (!mustRefuse([] { (void)grad::cli::number("--x= 1.0", " 1.0"); }, "number_leading_space")) return 1;

  printf("PASS cli_test\n");
  return 0;
}
