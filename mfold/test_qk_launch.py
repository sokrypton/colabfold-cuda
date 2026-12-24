"""CPU/static check of supported head widths and Q/K launch indexing."""
from pathlib import Path
import os
import re
import subprocess
import tempfile


def host_source(root):
    def source(file):
        return re.sub(r"//[^\n]*", "", (root / file).read_text(encoding="utf-8"))

    driver = source("mfold/src/mfold.cu")
    paths = driver.split("M.load(weights);")[1:]
    assert len(paths) == 2
    for path in paths:
        assert re.match(r"\s*(?:mfold::Config c|cc) = mfold::readConfig\(\);", path)
        assert path.index("mfold::readConfig()") < path.index("cublasCreate(") < path.index("M.upload(0)")

    src = source("mfold/src/qwen3.cuh")
    config = src[src.index("struct Config {"):src.index("\n}", src.index("inline Config readConfig()")) + 2]
    blocks = re.search(r"inline unsigned blocks\([^\n]+", source("af3/src/common.cuh"))[0]
    forward = src.split("inline void forward(", 1)[1]
    assert "D = c.headDim," in forward and "dim3 g(rows, c.heads + c.kvHeads);" in forward
    assert "qkNormRopeK<<<g, qkThreads, D * sizeof(float), STREAM>>>" in forward
    assert "attnK<TILE><<<ga, D, shared, STREAM>>>" in forward
    threads = re.search(r"const unsigned qkThreads = [^;]+;", forward)[0]
    shared = re.search(r"constexpr int TILE = 64;\s+size_t shared = [^;]+;", forward)[0]

    kernel = src.split("void qkNormRopeK(", 1)[1].split("\n}", 1)[0]
    assert "__shared__ float red[32];" in kernel and "__shfl_down_sync(0xffffffff, sum, o)" in kernel
    assert "float sum = v * v;" in kernel and "red[threadIdx.x >> 5] = sum;" in kernel
    assert "for (int w = 0; w < nwarps; ++w) tot += red[w];" in kernel
    warps = re.search(r"const int nwarps = [^;]+;", kernel)[0]
    load = re.search(r"float v = threadIdx.x [^;]+;", kernel)[0]
    store = re.search(r"if \(threadIdx.x < D\) s\[[^;]+;", kernel)[0]
    rotate = kernel.rsplit("__syncthreads();", 1)[1]

    return f"""
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>
struct {{ double width; double meta(const std::string& k) const {{ return k == "meta/headDim" ? width : 1; }} }} M;
[[noreturn]] void lfExit(int code) {{ throw code; }}
{config}
{blocks}

int readWidth(double width) {{
  M.width = width;
  try {{ return readConfig().headDim; }}
  catch (int code) {{ assert(code == 1); return -1; }}
}}

int main() {{
  for (double width : {{-2.0, 0.0, 64.5, 186.5}}) assert(readWidth(width) == -1);
  for (int D = 1; D <= 1024; ++D) {{
    {threads}
    {shared}
    unsigned expected = 64;
    while (expected < (unsigned)D) expected += 32;
    struct {{ unsigned x; }} blockDim{{qkThreads}};
    {warps}
    assert(qkThreads == expected && nwarps <= 32 && nwarps * 32u == expected);
    assert(shared == 4u * (65 * D + 128));
    int width = readWidth(D);
    assert(width == (D % 2 == 0 && shared <= 48 * 1024 ? D : -1));
    if (D == 32 || D == 64 || D == 66 || D == 128 || D == 186 || D == 188 || D == 1024)
      printf("%4d %7u %9zu %s\\n", D, qkThreads, shared, width > 0 ? "accept" : "reject");
    if (D % 2) continue;

    // Use unit scale and inverse RMS with distinct synthetic coefficients for each rotation pair.
    struct float2 {{ float x, y; }};
    std::vector<float2> cosSin(D / 2);
    std::vector<float> p(D), s(D), scale(D, 1);
    const int r = 0;
    float red[32] = {{1}};
    for (int j = 0; j < D; ++j) p[j] = j + 1;
    for (int j = 0; j < D / 2; ++j) cosSin[j] = {{1, float(2 * j + 3)}};
    struct {{ int x; }} threadIdx;
    for (threadIdx.x = 0; threadIdx.x < (int)qkThreads; ++threadIdx.x) {{
      {load}
      assert(v == (threadIdx.x < D ? threadIdx.x + 1 : 0));
      {store}
    }}
    auto rotate = [&] {{ {rotate} }};
    for (threadIdx.x = 0; threadIdx.x < (int)qkThreads; ++threadIdx.x) rotate();
    for (int j = 0; j < D / 2; ++j) {{
      int a = j + 1, b = a + D / 2, tag = 2 * j + 3;
      assert(s[j] == a && s[j + D / 2] == b);
      assert(p[j] == a - b * tag && p[j + D / 2] == b + a * tag);
    }}
  }}
}}
"""


def test_qk():
    root = Path(__file__).resolve().parents[1]
    cpp = host_source(root)
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp)
        Path(tmp, "check.cpp").write_text(cpp, encoding="utf-8")
        for flags in (["-O2"], ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]):
            print("C++17", *flags, flush=True)
            cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags, "check.cpp", "-o", "check"]
            subprocess.run(cmd, cwd=tmp, env=env, check=True)
            print("   D QK-only attnBytes config", flush=True)
            run = subprocess.run([Path(tmp, "check")], cwd=tmp, env=env, stderr=subprocess.PIPE, text=True)
            # readConfig diagnoses each deliberately rejected width.
            unexpected = [s for s in run.stderr.splitlines() if not s.startswith("Error: ")]
            if unexpected:
                raise RuntimeError("\n".join(unexpected))
            run.check_returncode()
    print("PASS: both config paths, 93 accepted widths, 512 even widths for qkNormRopeK indexing alone.")


if __name__ == "__main__":
    test_qk()
