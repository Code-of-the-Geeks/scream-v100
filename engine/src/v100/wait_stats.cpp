// FNX_WAIT_STATS=1 on CUDA. The prompt path's waits are the driver's own stream waits (cuStreamWaitValue32), which never give up:
// a deadlock hangs instead of timing out. So each wait is bracketed by two timestamp events on its stream and the report says how
// long the stream stood at it. "stalls" = waits of 1 s and more; "pending" = waits not yet satisfied at report time (a hang shows
// here). Linked with -Wl,--wrap=cuStreamWaitValue32_v2. With the variable unset the wrapper only forwards.
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>

extern "C" CUresult __real_cuStreamWaitValue32_v2(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

namespace {
struct Pending {
    CUevent a, b;
};
std::mutex mu;
std::deque<Pending> pending;
struct Stats {
    unsigned long long n = 0, errors = 0, hist[6] = {};
    double ms = 0, max_ms = 0, hist_ms[6] = {};
} tot, last;

bool on() {
    static const bool v = [] {
        const char* e = std::getenv("FNX_WAIT_STATS");
        return e && *e && *e != '0';
    }();
    return v;
}

void harvest() {   // mu held
    for (size_t i = 0, n = pending.size(); i < n; ++i) {
        const Pending p = pending.front();
        pending.pop_front();
        if (cuEventQuery(p.b) == CUDA_ERROR_NOT_READY) {
            pending.push_back(p);
            continue;
        }
        float ms = 0;
        if (cuEventElapsedTime(&ms, p.a, p.b) != CUDA_SUCCESS) ++tot.errors;
        else {
            const int h = ms < 1 ? 0 : ms < 10 ? 1 : ms < 100 ? 2 : ms < 1000 ? 3 : ms < 4000 ? 4 : 5;
            ++tot.n, ++tot.hist[h], tot.ms += ms, tot.hist_ms[h] += ms;
            if (ms > tot.max_ms) tot.max_ms = ms;
        }
        cuEventDestroy(p.a);
        cuEventDestroy(p.b);
    }
}
}  // namespace

extern "C" void fnx_wait_stats_report(const char* tag) {
    if (!on()) return;
    std::lock_guard<std::mutex> g(mu);
    harvest();
    std::fprintf(stderr,
                 "fnx waitstats [%s] waits=%llu (+%llu) stalls_ge_1s=%llu (+%llu) pending=%zu wait_s=%.3f (+%.3f) max_ms=%.1f errors=%llu | delta hist "
                 "<1ms %llu/%.3fs <10ms %llu/%.3fs <100ms %llu/%.3fs <1s %llu/%.3fs <4s %llu/%.3fs >=4s %llu/%.3fs\n",
                 tag, tot.n, tot.n - last.n, tot.hist[4] + tot.hist[5], tot.hist[4] + tot.hist[5] - last.hist[4] - last.hist[5], pending.size(),
                 tot.ms / 1e3, (tot.ms - last.ms) / 1e3, tot.max_ms, tot.errors, tot.hist[0] - last.hist[0], (tot.hist_ms[0] - last.hist_ms[0]) / 1e3,
                 tot.hist[1] - last.hist[1], (tot.hist_ms[1] - last.hist_ms[1]) / 1e3, tot.hist[2] - last.hist[2], (tot.hist_ms[2] - last.hist_ms[2]) / 1e3,
                 tot.hist[3] - last.hist[3], (tot.hist_ms[3] - last.hist_ms[3]) / 1e3, tot.hist[4] - last.hist[4], (tot.hist_ms[4] - last.hist_ms[4]) / 1e3,
                 tot.hist[5] - last.hist[5], (tot.hist_ms[5] - last.hist_ms[5]) / 1e3);
    std::fflush(stderr);
    last = tot;
}

extern "C" CUresult __wrap_cuStreamWaitValue32_v2(CUstream s, CUdeviceptr p, cuuint32_t v, unsigned int flags) {
    if (!on()) return __real_cuStreamWaitValue32_v2(s, p, v, flags);
    Pending e{};
    CUcontext ctx = nullptr;
    bool ok = cuStreamGetCtx(s, &ctx) == CUDA_SUCCESS && cuCtxPushCurrent(ctx) == CUDA_SUCCESS;
    const bool pushed = ok;
    ok = ok && cuEventCreate(&e.a, CU_EVENT_DEFAULT) == CUDA_SUCCESS && cuEventCreate(&e.b, CU_EVENT_DEFAULT) == CUDA_SUCCESS &&
         cuEventRecord(e.a, s) == CUDA_SUCCESS;
    const CUresult r = __real_cuStreamWaitValue32_v2(s, p, v, flags);
    ok = ok && cuEventRecord(e.b, s) == CUDA_SUCCESS;
    if (pushed) cuCtxPopCurrent(&ctx);
    std::lock_guard<std::mutex> g(mu);
    if (ok) pending.push_back(e);
    else ++tot.errors;
    if (pending.size() > 4096) harvest();
    return r;
}
