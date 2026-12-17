// its_probe: hc.cuh k_hc's pattern in isolation. A 544-thread block whose last warp has 16 live lanes: those run a full-mask
// __shfl_xor_sync reduction over groups of 4 lanes, the other 16 skip it, then __syncthreads. Pascal hardware: completes.
// Volta independent thread scheduling: the 16 lanes wait for lanes that never come -> the kernel hangs (watchdog below).
//   nvcc -gencode arch=compute_70,code=sm_70 its_probe.cu -> hangs; so does compute_60,code=sm_70 (the 'Pascal scheduling' opt-in).
//   -DLIVE_MASK (mask = __ballot_sync of the live lanes, the hc.cuh fix) -> completes with the same sums.
#include <cstdio>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
__global__ void k(float* out) {
    const int t = threadIdx.x, live_rows = 132, row = t / 4;
    const bool live = row < live_rows;
    float acc = (float) t;
#ifdef LIVE_MASK
    const unsigned m = __ballot_sync(0xffffffffu, live);   // the fix: the lanes that take the branch
#else
    const unsigned m = 0xffffffffu;                        // as hc.cuh: every lane, though only the live ones arrive
#endif
    if (!live) {
    } else {
        for (int o = 1; o < 4; o <<= 1) acc += __shfl_xor_sync(m, acc, o);
        if (t % 4 == 0) out[row] = acc;
    }
    __syncthreads();
    if (t == 0) out[200] = 1.f;
}
int main() {
    float* d; cudaMalloc(&d, 256 * 4); cudaMemset(d, 0, 256 * 4);
    float* h; cudaHostAlloc(&h, 4, cudaHostAllocMapped); *h = 0;
    k<<<1, 544>>>(d);
    cudaMemcpyAsync(h, d + 200, 4, cudaMemcpyDeviceToHost);
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaStreamQuery(0) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { std::printf("HANG: kernel not done after 5 s\n"); std::fflush(stdout); std::_Exit(3); }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    float r[132]; cudaMemcpy(r, d, sizeof r, cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int row = 0; row < 132; ++row) ok &= r[row] == (float) (16 * row + 6);   // 4 lanes 4row..4row+3 summed
    std::printf("completed, sums %s\n", ok ? "correct" : "WRONG");
    return 0;
}
