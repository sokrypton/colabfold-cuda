"""Exercise OFold's command and resident job parsers on the CPU."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_ofold_serve_defaults():
    root = Path(__file__).resolve().parents[1]
    src = (root / "af3/src/ofold.cuh").read_text()

    def section(start, end):
        i = src.index(start)
        return src[i:src.index(end, i) + len(end)]

    # Compile the real option handling through settle(), without the GPU paths.
    code = r"""
#include "cpp/featurise/run_flags.h"
#include "cpp/featurise/run_defaults.h"
struct DiffusionOptions {};
double ORACLE_BAR;
int diffusionFlag(const char*, DiffusionOptions&) { return 0; }
int jobPrecisionFlag(const std::string&, bool) { return 0; }
""" + section("struct Opts {", "\n};") + "\n" + section("inline int foldFlag(", "\n}") + "\n" + section("inline bool settle(", "\n}") + r"""
using Flags = std::vector<std::string>;
int served(const Opts& server, const Flags& flags, Opts& result) {
    std::string input;
    bool f32 = false;
""" + section("Opts job = server;", "if (!settle(job, jd, ja)) return 1;") + r"""
    result = job;
    return 0;
}
int main() {
    Opts server, job;
    bool seed = false, defaults = false, af3 = false;
    for (auto f : {"--samples=7", "--steps=37", "--recycles=0"})
        if (foldFlag(f, server, seed, defaults, af3) != 1) return 1;
    if (!settle(server, defaults, af3)) return 2;
    for (auto preset : {"--af3-defaults", "--defaults"}) {
        if (served(server, {preset}, job)) return 3;
        if (job.samples != 7 || job.steps != 37 || job.recycles != 0) {
            fprintf(stderr, "%s: got samples=%d steps=%d recycles=%d\n", preset, job.samples, job.steps, job.recycles);
            return 4;
        }
        if (served(server, {"--samples=2", preset, "--steps=42", "--recycles=1"}, job)
            || job.samples != 2 || job.steps != 42 || job.recycles != 1) return 5;
        if (served(server, {}, job) || job.samples != 7 || job.steps != 37 || job.recycles != 0) return 6;
    }
    Opts partial;
    if (foldFlag("--samples=7", partial, seed, defaults, af3) != 1) return 9;
    if (served(partial, {"--af3-defaults"}, job) || job.samples != 7 || job.recycles != 10) return 10;
    if (served({}, {"--af3-defaults"}, job) || job.samples != 5 || job.recycles != 10) return 7;
    if (served({}, {"--defaults"}, job) || job.samples != 5 || job.recycles != 9) return 8;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ofold_defaults"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(root), "-x", "c++", "-", "-o", str(exe)],
                       input=code, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_ofold_serve_defaults()
