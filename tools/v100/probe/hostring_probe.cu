// hostring_probe: the engine's HOSTRING exchange pattern in isolation. Two cards, one page-locked mapped portable host buffer per card
// (the receiver's "mailbox"). Each card's kernel stores tagged 64-bit words (value | tag << 32) into the OTHER card's mailbox with volatile
// stores, then spins (volatile loads, clock64 timeout) until every word of its own mailbox carries the tag: a ping-pong of `iters` rounds.
// Reports per round time and timeouts. argv: words rounds fence hostalloc-flags peer(0/1). Build: nvcc -O3 -gencode arch=compute_70,code=sm_70 hostring_probe.cu -o hostring_probe
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)

__global__ void k_xchg(unsigned long long* out, const unsigned long long* in, int n, unsigned tag, unsigned* err, int fence) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
    for (int e = tid; e < n; e += nt) *(volatile unsigned long long*) (out + e) = (unsigned long long) e | ((unsigned long long) tag << 32);
    if (fence) __threadfence_system();
    for (int e = tid; e < n; e += nt) {
        const long long t0 = clock64();
        for (;;) {
            const unsigned long long w = *(const volatile unsigned long long*) (in + e);
            if ((unsigned) (w >> 32) == tag) { if ((unsigned) w != (unsigned) e) atomicOr(err, 2u); break; }
            if (clock64() - t0 > 2000000000LL) { atomicOr(err, 1u); return; }
        }
    }
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4096, iters = argc > 2 ? std::atoi(argv[2]) : 200, fence = argc > 3 ? std::atoi(argv[3]) : 0;
    const unsigned flags = argc > 4 ? (unsigned) std::strtoul(argv[4], 0, 0) : (cudaHostAllocPortable | cudaHostAllocMapped);
    unsigned long long* box[2];
    unsigned* err[2];
    cudaStream_t st[2];
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking));
        CK(cudaHostAlloc(&err[d], 4, cudaHostAllocPortable | cudaHostAllocMapped));
        *err[d] = 0;
    }
    const bool peer = argc > 5 && std::atoi(argv[5]) != 0;   // 1: each mailbox in its card's VRAM, the other card stores into it over P2P (NVLink here)
    if (peer) {
        int can01 = 0, can10 = 0;
        CK(cudaDeviceCanAccessPeer(&can01, 0, 1)); CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
        std::printf("cudaDeviceCanAccessPeer 0->1 %d, 1->0 %d\n", can01, can10);
        if (!can01 || !can10) return 4;
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceEnablePeerAccess(1 - d, 0)); CK(cudaMalloc(&box[d], n * 8ull)); CK(cudaMemset(box[d], 0, n * 8ull)); CK(cudaDeviceSynchronize()); }
    } else
        for (int d = 0; d < 2; ++d) { CK(cudaHostAlloc(&box[d], n * 8ull, flags)); for (int i = 0; i < n; ++i) box[d][i] = 0; }
    std::printf("n=%d words, %d rounds, fence=%d, %s\n", n, iters, fence, peer ? "mailboxes in VRAM, peer stores (P2P)" : "mailboxes in page-locked host memory (HOSTRING)");
    double worst = 0, sum = 0;
    for (int it = 1; it <= iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            k_xchg<<<8, 256, 0, st[d]>>>(box[1 - d], box[d], n, (unsigned) it, err[d], fence);
            CK(cudaGetLastError());
        }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        sum += us; if (us > worst) worst = us;
        if (*err[0] || *err[1]) { std::printf("round %d: err card0=%u card1=%u (%.0f us) -> FAIL\n", it, *err[0], *err[1], us); return 2; }
    }
    std::printf("PASS: mean %.1f us / round, worst %.1f us\n", sum / iters, worst);
    return 0;
}
