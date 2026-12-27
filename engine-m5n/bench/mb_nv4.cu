// mb_nv4.cu (27 Dec 2026): the 4-bit dense products (m5n_nv4.cuh) against the Q8_0 ones the engine writes with, one P100, for the dense
// shapes a card holds: the bits against a host emulation, the same bits for every form and window, and us a product
//   bash bench/build_bench.sh bench/mb_nv4.cu mb_nv4 && ./mb_nv4 [REPS] [ONLY]
#include "../src/m5n_win.cuh"
#include "../src/m5n_nv4.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static float hv(int n) { static const float m[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return n & 8 ? -m[n & 7] : m[n & 7]; }
static float hs(int c) { const int e = (c >> 3) & 15, m = c & 7; return e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf((float) m, -9); }

// a double rounded to the nearest f16 (ties to even, denormals kept)
static double rh(double v) {
    if (v == 0) return v;
    int e;
    frexp(v, &e);
    const double q = ldexp(1.0, (e - 1 < -14 ? -14 : e - 1) - 10);
    return nearbyint(v / q) * q;
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 100;
    const std::string only = argc > 2 ? argv[2] : "";
    struct Sh { const char* name; int rows, cols, n; };   // n: how many a card has (the token path)
    const Sh sh[] = {{"gw", GROWS_C, N, 32}, {"gwo", N, GZ_C, 32}, {"aw", AROWS_C - ID, N, 8}, {"awo", N, QHC * HD, 8}, {"fu", FDC, N, 4}, {"fd", N, FDC, 4},
                     {"su", FSC, N, 28}, {"sd", N, FSC, 28}, {"ldown", LAT, N, 28}, {"lup", N, LATC, 28}};
    std::mt19937 rng(1);
    const size_t MX = (size_t) GROWS_C * N;
    std::vector<int8_t> q(MX);
    for (size_t i = 0; i < q.size(); i += 4) { uint32_t v = rng(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> sc(MX / 32);
    for (auto& v : sc) v = (uint16_t) (0x1400 + rng() % 0x0c00);
    std::vector<uint8_t> V(MX / 2), S(MX / 16);
    for (size_t i = 0; i < V.size(); i += 4) { uint32_t v = rng(); memcpy(&V[i], &v, 4); }
    for (auto& v : S) v = (uint8_t) (rng() % 40 == 0 ? rng() % 8 : 24 + rng() % 95);
    const float k2 = 0.000193278f;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(4 * 8192);
    for (auto& v : x) v = nd(rng);
    std::vector<uint32_t> W(MX / 8);
    for (size_t i = 0; i < W.size(); ++i) { uint32_t v; memcpy(&v, &V[4 * i], 4); W[i] = nv4_word(v); }
    uint32_t* dW;
    float* dk;
    const std::vector<float> kr(65536, k2 * 16384.f);
    CK(cudaMalloc(&dk, kr.size() * 4));
    CK(cudaMemcpy(dk, kr.data(), kr.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dW, W.size() * 4));
    CK(cudaMemcpy(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
    int8_t* dq; uint16_t* ds; uint8_t *dV, *dS; float *dx, *y1, *y2;
    CK(cudaMalloc(&dq, q.size())); CK(cudaMalloc(&ds, sc.size() * 2)); CK(cudaMalloc(&dV, V.size())); CK(cudaMalloc(&dS, S.size())); CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&y1, (size_t) 4 * GROWS_C * 4)); CK(cudaMalloc(&y2, (size_t) 4 * GROWS_C * 4));
    CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, V.data(), V.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dS, S.data(), S.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto us = [&](auto fn) {
        fn(); fn();
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.f * ms / reps;
    };
    std::map<std::string, double> tot[5];
    int bad = 0;
    for (const Sh& s : sh) {
        if (!only.empty() && ("," + only + ",").find("," + std::string(s.name) + ",") == std::string::npos) continue;
        const int M = s.rows, C = s.cols, nc32 = C / 32;
        const size_t s4 = (size_t) 4 * C;
        auto on = [&](int r) { return r < 500 || r >= M - 40; };   // the rows checked
        // host emulation: the kernels' order bit for bit (powers of two apart)
        std::vector<float> ref((size_t) 4 * M);
        for (int t = 0; t < 4; ++t)
            for (int r = 0; r < M; ++r) if (on(r)) {
                float l[32] = {};
                for (int c = 0; c < nc32; ++c)
                    for (int h = 0; h < 2; ++h) {
                        float p = 0.f;
                        for (int i = 0; i < 16; ++i) {
                            const int j = 32 * c + 16 * h + i;
                            const uint8_t by = V[(size_t) r * (C / 2) + j / 2];
                            p = fmaf(hv(j & 1 ? by >> 4 : by & 15), x[(size_t) t * C + j], p);
                        }
                        l[c & 31] = fmaf(p, hs(S[(size_t) r * (C / 16) + 2 * c + h]), l[c & 31]);
                    }
                for (int o = 16; o; o >>= 1) { float u[32]; for (int i = 0; i < 32; ++i) u[i] = l[i] + l[i ^ o]; memcpy(l, u, sizeof l); }
                ref[(size_t) t * M + r] = l[0] * k2;
            }
        // the FP16 form (k_mv4): x scaled, chains of 8 pairs in f16
        std::vector<float> refh((size_t) 4 * M);
        double d2 = 0, r2 = 0;
        for (int t = 0; t < 4; ++t) {
            float mx = 0;
            for (int j = 0; j < C; ++j) mx = std::max(mx, fabsf(x[(size_t) t * C + j]));
            int ex;
            frexpf(mx, &ex);   // mx in [2^(ex - 1), 2^ex)
            std::vector<double> xh(C);
            for (int j = 0; j < C; ++j) xh[j] = rh(ldexp((double) x[(size_t) t * C + j], 15 - ex));
            for (int r = 0; r < M; ++r) if (on(r)) {
                float l[32] = {};
                for (int c = 0; c < nc32; ++c)
                    for (int h = 0; h < 2; ++h) {
                        double p[2] = {0, 0};
                        for (int b = 0; b < 2; ++b)
                            for (int k = 0; k < 4; ++k)
                                for (int u = 0; u < 2; ++u) {
                                    const int j = 32 * c + 16 * h + 8 * b + k + 4 * u;
                                    const uint8_t by = V[(size_t) r * (C / 2) + j / 2];
                                    p[u] = rh(ldexp((double) hv(j & 1 ? by >> 4 : by & 15), -14) * xh[j] + p[u]);
                                }
                        l[c & 31] = fmaf((float) p[0] + (float) p[1], hs(S[(size_t) r * (C / 16) + 2 * c + h]), l[c & 31]);
                    }
                for (int o = 16; o; o >>= 1) { float u[32]; for (int i = 0; i < 32; ++i) u[i] = l[i] + l[i ^ o]; memcpy(l, u, sizeof l); }
                refh[(size_t) t * M + r] = l[0] * (k2 * 16384.f) * ldexpf(1.f, ex - 15);
                const double df = refh[(size_t) t * M + r] - ref[(size_t) t * M + r];
                d2 += df * df, r2 += (double) ref[(size_t) t * M + r] * ref[(size_t) t * M + r];
            }
        }
        const std::vector<float>* want = &refh;
        std::vector<float> got((size_t) 4 * M);
        auto check = [&](int T) {
            CK(cudaGetLastError());
            CK(cudaMemcpy(got.data(), y2, (size_t) T * M * 4, cudaMemcpyDeviceToHost));
            size_t d = 0;
            for (size_t i = 0; i < (size_t) T * M; ++i) d += on((int) (i % M)) && memcmp(&got[i], &(*want)[i], 4) != 0;
            CK(cudaMemset(y2, 0, (size_t) 4 * GROWS_C * 4));
            if (d) ++bad;
            return d ? std::string("!DIFF ") + std::to_string(d) : std::string();
        };
        CK(cudaMemset(y2, 0, (size_t) 4 * GROWS_C * 4));
        const double gb = (double) M * C * 0.5625 / 1e3;
        // Q8_0 as M5N_MVS=5 picks it
#define OLD(T, R, B) us([&] { k_mvTs<T, R><<<(M + (B) / 32 * R - 1) / ((B) / 32 * R), B, s4 * T>>>(dq, ds, C, M, dx, C, y1, M, 0, 0); })
        float t1;
        if (C < 2048 || (M > 4096 && M < 8192)) t1 = M >= 1024 ? us([&] { k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx, y1, 0, 0); }) : us([&] { k_mv3q<2, 1><<<(M + 15) / 16, 256>>>(dq, ds, C, M, dx, y1, 0, 0); });
        else if (C == N) t1 = OLD(1, 1, 512);
        else t1 = OLD(1, 2, 512);
        printf("%-5s %5dx%-5d T1 Q8_0 %6.1f us (%3.0f GB/s) |", s.name, M, C, t1, (double) M * C * 1.0625 / 1e3 / t1);
        tot[1]["Q8_0"] += t1 * s.n;
        float best = 1e9f;
        auto put = [&](int T, const char* nm, float t) {
            const std::string c = check(T);
            printf(" %s %.1f%s", nm, t, c.c_str());
            tot[T][nm] += t * s.n;
            best = std::min(best, t);
        };
#define P4(T, R, B, K) put(T, "p" #R "/" #B "x" #K, us([&] { k_mv4<T, R, (T > 2)><<<56 * K, B, nv4_sh(T, C, T > 2)>>>(dW, dS, dk, C, M, dx, C, y2, M, 0, 0); }));
        tot[1]["best"] += best * s.n;
        printf(" FP16 against f32: %.2g |", sqrt(d2 / r2));
        best = 1e9f;
        P4(1, 1, 512, 1) P4(1, 1, 512, 2) P4(1, 2, 256, 2) P4(1, 2, 512, 1) P4(1, 2, 512, 2) P4(1, 4, 256, 1) P4(1, 4, 256, 2) P4(1, 4, 512, 1)
        printf(" | best %.1f (%.0f GB/s, %.2f of Q8_0)\n", best, gb / best, best / t1);
        tot[1]["best h"] += best * s.n;
#define TT(T) if (s4 * T <= 49152) { float o = M < 1024 ? OLD(T, 1, 512) : OLD(T, 4, 512); tot[T]["Q8_0"] += o * s.n; best = 1e9f; \
            printf("%17s T%d Q8_0 %6.1f |", "", T, o); P4(T, 1, 512, 1) P4(T, 2, 256, 1) P4(T, 2, 512, 1) P4(T, 2, 256, 2) P4(T, 4, 256, 1) P4(T, 4, 256, 2) printf(" | best %.1f (%.2f)\n", best, best / o); tot[T]["best h"] += best * s.n; }
        TT(2) TT(3) TT(4)
        fflush(stdout);
    }
    printf("a card's dense products (without the output head and the indexer's rows), us a token or window:\n");
    for (int T = 1; T <= 4; ++T) { printf("  T%d:", T); for (const auto& k : tot[T]) printf(" %s %.0f |", k.first.c_str(), k.second); printf("\n"); }
    printf(bad ? "%d DIFFER\n" : "all the same bits as the host's\n", bad);
    return bad != 0;
}
