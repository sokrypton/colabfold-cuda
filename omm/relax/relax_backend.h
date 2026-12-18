// omm's relax, the CUDA backend: what cpp/relax's shared code asks of a backend (cpp/relax/README.md, "A backend") -
// DeviceSystem, DeviceHydrogens, DeviceLbfgs and deviceClashes - on the GPU, in float throughout (relax_gpu.cuh).
#pragma once
#include "relax_gpu.cuh"
#include "lbfgs_gpu.cuh"
#include <array>

namespace omm_relax {

using DeviceSystem = GpuSystem;
using DeviceHydrogens = GpuHydrogens;
using DeviceLbfgs = GpuLbfgs;

// residues i, j (a thread the pair, i < j by number) clash: an atom pair closer than its radii's sum less 1.5 A, but
// the peptide bond C(i)-N(i+1) and slot 5 with slot 5 (CYS SG, masked for every residue as AlphaFold masks it).
// x: N x 14 x (x, y, z, radius; radius < 0 an absent atom), A
__global__ void rxClashes(int N, const float* __restrict__ x, const int* __restrict__ index, char* hit) {
    const int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N || !(index[i] < index[j])) return;
    const bool next = index[i] + 1 == index[j];
    const float* A = x + (size_t)i * 56; const float* B = x + (size_t)j * 56;
    for (int a = 0; a < 14; a++) { if (A[4 * a + 3] < 0) continue;
        for (int b = 0; b < 14; b++) { if (B[4 * b + 3] < 0) continue;
            if ((next && a == 2 && b == 0) || (a == 5 && b == 5)) continue;
            float s = 1e-10f; for (int m = 0; m < 3; m++) s += (A[4 * a + m] - B[4 * b + m]) * (A[4 * a + m] - B[4 * b + m]);
            if (sqrtf(s) < A[4 * a + 3] + B[4 * b + 3] - 1.5f) { hit[i] = 1; hit[j] = 1; return; }
        } }
}
inline std::vector<char> deviceClashes(int N, const std::vector<float>& hx, const std::vector<int>& hidx) {
    std::vector<char> hit(N, 0); if (N == 0) return hit;
    cudaStream_t st; RCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float* x; int* idx; char* h;
    RCK(cudaMalloc(&x, hx.size() * 4)); RCK(cudaMalloc(&idx, N * 4)); RCK(cudaMalloc(&h, N));
    RCK(cudaMemcpyAsync(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, st)); RCK(cudaMemcpyAsync(idx, hidx.data(), N * 4, cudaMemcpyHostToDevice, st)); RCK(cudaMemsetAsync(h, 0, N, st));
    rxClashes<<<dim3((N + 127) / 128, N), 128, 0, st>>>(N, x, idx, h);
    RCK(cudaMemcpyAsync(hit.data(), h, N, cudaMemcpyDeviceToHost, st)); RCK(cudaStreamSynchronize(st)); RCK(cudaGetLastError());
    cudaFree(x); cudaFree(idx); cudaFree(h); cudaStreamDestroy(st);
    return hit;
}

}  // namespace omm_relax
