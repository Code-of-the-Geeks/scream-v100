// HIP stand-in for the CUDA driver API calls src/split makes: stream memory operations (the prompt path's copy-engine ring and
// attention flags). The sources include <cuda.h>; the HIP build puts this directory first on the include path.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

typedef hipError_t CUresult;
typedef hipStream_t CUstream;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS hipSuccess
#define CU_STREAM_WAIT_VALUE_GEQ hipStreamWaitValueGte

inline CUresult cuGetErrorString(CUresult e, const char** s) {
    *s = hipGetErrorString(e);
    return hipSuccess;
}
// a 32-bit write / wait on the stream (host memory the card maps). Two implementations, chosen once by FNX_HIP_MEMOP:
//   kernel (default): a one-thread kernel writes the flag (after a system fence) or spins on it, in stream order: 20 us for a cross-card round trip on
//                     two R9700 (phaseA-tests/sfnx/RESULTS-HIP.md), repeatable in the engine.
//   native (FNX_HIP_MEMOP=native): hipStreamWriteValue32 / hipStreamWaitValue32, the runtime's own stream memory operations: 13 us, but not reliable
//                     in the engine's multi-stream use (answers varied from start to start).
// A wait that does not see its value within ~4 s sets bit 1 of nothing and returns (the engine's ring error check then catches the sum).
#include <cstdlib>
#include <cstring>
static __global__ void fnx_memop_write(volatile unsigned* p, unsigned v) {
    __threadfence_system();   // everything this stream wrote before (the copy engine's / kernels' stores into host memory) first
    *p = v;
    __threadfence_system();
}
// Task H (FNX_WAIT_STATS=1): host-mapped counters, filled by every fnx_memop_wait. ticks = wall_clock64 (constant-rate) units.
struct FnxWaitStats {
    unsigned long long n, timeouts, ticks, t_ticks;   // waits, waits that gave up, total ticks waited, ticks inside the timed-out waits
    unsigned long long hist[6], hist_ticks[6];         // waits by duration: <1ms, <10ms, <100ms, <1s, <4s, >=4s (count, ticks)
};
static __global__ void fnx_memop_wait(volatile unsigned* p, unsigned v, FnxWaitStats* st, unsigned long long tpms) {
    const long long t0 = clock64();
    const unsigned long long w0 = st ? wall_clock64() : 0;
    bool to = false;
    while ((int) (*p - v) < 0) {   // wrapping >=
        __builtin_amdgcn_s_sleep(1);
        if (clock64() - t0 > 8000000000LL) { to = true; break; }
    }
    __threadfence_system();
    if (st) {
        const unsigned long long d = wall_clock64() - w0;
        const int b = d < tpms ? 0 : d < 10 * tpms ? 1 : d < 100 * tpms ? 2 : d < 1000 * tpms ? 3 : d < 4000 * tpms ? 4 : 5;
        atomicAdd(&st->n, 1ull);
        atomicAdd(&st->ticks, d);
        atomicAdd(&st->hist[b], 1ull);
        atomicAdd(&st->hist_ticks[b], d);
        if (to) { atomicAdd(&st->timeouts, 1ull); atomicAdd(&st->t_ticks, d); }
        __threadfence_system();
    }
}
inline unsigned long long fnx_wait_tpms() {   // wall_clock64 ticks per ms
    static const unsigned long long t = [] { int khz = 0; hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0); return (unsigned long long) (khz > 0 ? khz : 100000); }();
    return t;
}
extern "C" void fnx_wait_stats_report(const char* tag);
inline FnxWaitStats* fnx_wait_stats() {
    static FnxWaitStats* s = []() -> FnxWaitStats* {
        const char* e = std::getenv("FNX_WAIT_STATS");
        if (!e || !*e || *e == '0') return nullptr;
        void* q = nullptr;
        if (hipHostMalloc(&q, sizeof(FnxWaitStats), hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
        std::memset(q, 0, sizeof(FnxWaitStats));
        std::atexit([] { fnx_wait_stats_report("exit"); });
        return (FnxWaitStats*) q;
    }();
    return s;
}
inline bool fnx_native_memops() {
    // default: kernels (see the comment above). With the runtime's native stream memory ops the prompt path's text varied from start to start on 4 cards
    // (3 distinct outputs of 5 at 26K tokens); with kernel flags it did not (5 of 5 identical, same speed)
    static const bool native = [] { const char* e = std::getenv("FNX_HIP_MEMOP"); return e && !std::strcmp(e, "native"); }();
    return native;
}
inline CUresult cuStreamWriteValue32(CUstream s, CUdeviceptr p, uint32_t v, unsigned flags) {
    if (fnx_native_memops()) return hipStreamWriteValue32(s, reinterpret_cast<void*>(p), static_cast<int32_t>(v), flags);
    fnx_memop_write<<<1, 1, 0, s>>>(reinterpret_cast<volatile unsigned*>(p), v);
    return hipGetLastError();
}
inline CUresult cuStreamWaitValue32(CUstream s, CUdeviceptr p, uint32_t v, unsigned flags) {
    if (fnx_native_memops()) return hipStreamWaitValue32(s, reinterpret_cast<void*>(p), static_cast<int32_t>(v), flags, 0xffffffffu);
    fnx_memop_wait<<<1, 1, 0, s>>>(reinterpret_cast<volatile unsigned*>(p), v, fnx_wait_stats(), fnx_wait_tpms());
    return hipGetLastError();
}
inline CUresult cuInit(unsigned) { return hipInit(0); }
