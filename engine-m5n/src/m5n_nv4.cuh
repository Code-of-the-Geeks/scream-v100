// m5n_nv4.cuh (27 Dec 2026): the dense weights in 4 bits for writing (M5N_NV4, off by default, LOSSY). A written token's time goes
// mostly into fetching the Q8_0 dense matrices from the cards' memory (2.3 GiB a card a token); an NVFP4 matrix has 0.5625 byte a
// weight instead of 1.0625. The weights come from a side file calibrated for this model (HelgeKeck/Mistral-5-Nano-95B-A7B-Nibbler,
// trunk-nvfp4.safetensors): E2M1 values (the experts' value format), an E4M3 scale for every 16 of them, one f32 scale a matrix.
//
// An FP32 form of these products was measured too: decoding a nibble to f32 costs more than its product, so it gained half as much.
#pragma once
#include "m5n_kern.cuh"

namespace m5n {

// an E4M3 code (scales are never negative) in f32: its bits at 20.. are the value * 2^-120, a code below 8 a denormal of both formats
__device__ __forceinline__ float e4m3f(uint32_t c) { return __uint_as_float(c << 20) * 0x1p120f; }
// ------------------------------------------------------------------ the same matrices with FP16 products (27 Dec night). Decoding a nibble to
// f32 costs more than its product; two weights at once as an f16 pair are half the instructions a weight and HFMA2 runs at the P100's
// double rate. A weight's bits in f16: magnitude at 9..11 (value * 2^-14, 0.5 a denormal), the sign at 15. The card's words hold 8
// columns in an order of bits of their own (nv4_word), so that the four pairs (column k, column k + 4), k = 0..3, come out with 12 issue
// slots instead of 32:
//   a byte: bits 0 1 2 = magnitude of the pair's odd half, 6 its sign; bits 3 4 5 = the even one's magnitude (msb of the exponent first),
//   7 its sign; pair 0 in bytes 1 / 3 (even), 1 there (odd), 2 in bytes 0 / 2 (even), 3 there (odd).
// x goes in as f16 pairs scaled by a power of two of its own (the largest |x| just below 2^15), so no sum of 8 products overflows and
// nothing that matters is lost to denormals. Order: a lane's half chunk (16 columns) is one HFMA2 chain over its 8 pairs, then
// (low + high) in f32 times the scale onto the lane's f32 sum; warp_sum; times k2 * 2^14, then times the vector's inverse scale.
__host__ __device__ __forceinline__ uint32_t nv4_word(uint32_t f) {   // the file's word (8 nibbles, column k at 4 k: magnitude 0..2, sign 3) -> the card's
    uint32_t w = 0;
    for (int h = 0; h < 2; ++h) {   // columns 0..3 the low half word, 4..7 the high one
        const uint32_t a = f >> (16 * h);
        const uint32_t n0 = a & 15, n1 = (a >> 4) & 15, n2 = (a >> 8) & 15, n3 = (a >> 12) & 15;
        // even ones (pairs 0, 2): the mantissa bit -> 4, the exponent's low bit -> 5, its high bit -> 3, the sign -> 7; odd (1, 3): 0 1 2, 6
        auto ev = [](uint32_t n) { return ((n & 1u) << 4) | ((n & 2u) << 4) | ((n & 4u) << 1) | ((n & 8u) << 4); };
        auto od = [](uint32_t n) { return (n & 7u) | ((n & 8u) << 3); };
        w |= ((ev(n0) | od(n1)) << 8 | ev(n2) | od(n3)) << (16 * h);
    }
    return w;
}
__device__ __forceinline__ half2 h2b(uint32_t u) { half2 h; *(uint32_t*) &h = u; return h; }
__device__ __forceinline__ uint32_t b2h(half2 h) { return *(const uint32_t*) &h; }
__device__ __forceinline__ void nv4_pairs(uint32_t w, half2 (&v)[4]) {
    constexpr uint32_t KM = 0x8E008E00u;
    const uint32_t u = bsel(0x06060606u, w >> 3, w);
    v[0] = h2b(u & KM), v[1] = h2b((w + w) & KM);
    v[2] = h2b((u << 8) & KM), v[3] = h2b((w << 9) & KM);
}
// the largest m >= 0 of a block's threads (every one gets it; a barrier before and after): bits of f32 >= 0 order as integers
__device__ __forceinline__ float block_max(float m) {
    __shared__ int g[1];
    if (threadIdx.x == 0) g[0] = 0;
    __syncthreads();
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(&g[0], __float_as_int(m));
    __syncthreads();
    const float r = __int_as_float(g[0]);
    __syncthreads();
    return r;
}
// the same matrix as Q8_0 rows (32 columns: one f16 scale, 32 int8) for the reading kernels, when the cards hold no Q8_0 copy (M5N_NV4_READ=1):
// the group's largest value takes 127 steps, so this rounding is ~40 times finer than the 4 bits' own; a thread 32 columns
__global__ void k_nv4_q8(const uint32_t* __restrict__ V, const uint8_t* __restrict__ S, const float* __restrict__ kr, int nc32, size_t n32,
                         int8_t* __restrict__ Q, uint16_t* __restrict__ sc) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n32; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 w = __ldg((const uint4*) V + i);
        const uint32_t e = __ldg((const uint16_t*) S + i);
        const float k2 = __ldg(kr + i / nc32) * (1.f / 16384.f), k[2] = {e4m3f(e & 0xffu) * k2, e4m3f(e >> 8) * k2};
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        float v[32], m = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 p[4];
            nv4_pairs(ws[j], p);
#pragma unroll
            for (int c = 0; c < 4; ++c) {   // (f16 bits * 2^14: the E2M1 value)
                v[8 * j + c] = __half2float(__low2half(p[c])) * 16384.f * k[j >> 1], v[8 * j + c + 4] = __half2float(__high2half(p[c])) * 16384.f * k[j >> 1];
                m = fmaxf(m, fmaxf(fabsf(v[8 * j + c]), fabsf(v[8 * j + c + 4])));
            }
        }
        const __half d = __float2half_ru(m * (1.f / 127.f));
        const float df = __half2float(d), id = df > 0.f ? 1.f / df : 0.f;
        uint32_t o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) u |= (uint32_t) (max(-127, min(127, __float2int_rn(v[4 * j + c] * id))) & 0xff) << (8 * c);
            o[j] = u;
        }
        ((uint4*) Q)[2 * i] = make_uint4(o[0], o[1], o[2], o[3]);
        ((uint4*) Q)[2 * i + 1] = make_uint4(o[4], o[5], o[6], o[7]);
        *(__half*) &sc[i] = d;
    }
}
__device__ __forceinline__ float h2sum(half2 a) { return __half2float(__low2half(a)) + __half2float(__high2half(a)); }

// y[t][r] (+)= W[r] . x[t]. The grid is a multiple of the 56 SMs and stays: a block stages x once (shared: nv4_sh bytes) and its warps
// then take groups of RPW rows in turn, dealt out block by block, so that every SM gets the same share and x is staged few times
// kr: a row's matrix scale (scale_2) times 2^14: the GDP's rows come from six matrices of the file
// AGAIN 0: x goes to shared memory as f32 and becomes f16 pairs there; 1: read a second time instead (half the shared memory)
constexpr size_t nv4_sh(int T, int ncols, bool again) { return (size_t) (again ? 2 : 4) * T * ncols; }
template <int T, int RPW, bool AGAIN>
__global__ void k_mv4(const uint32_t* __restrict__ V, const uint8_t* __restrict__ S, const float* __restrict__ kr, int ncols, int nrows,
                      const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int act, int acc) {
    extern __shared__ float xs[];
    float4* xf = (float4*) xs;
    uint4* xs4 = (uint4*) xs;
    constexpr int U = AGAIN ? 1 : 2;   // word i of a chunk: vector U i
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5, nc32 = ncols >> 5;
    if ((size_t) blockIdx.x * RPW >= (size_t) nrows) return;
    float inv[T];
    {
        float m[T];
#pragma unroll
        for (int t = 0; t < T; ++t) m[t] = 0.f;
        // x[t][32 c + 4 i ..] at [t][i][c]: consecutive lanes read consecutive vectors
        for (int j = threadIdx.x; j < 8 * nc32; j += blockDim.x)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 v = __ldg((const float4*) (x + (size_t) t * ldx) + j);
                if (!AGAIN) xf[(t * 8 + (j & 7)) * nc32 + (j >> 3)] = v;
                m[t] = fmaxf(m[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
#pragma unroll
        for (int t = 0; t < T; ++t) m[t] = block_max(m[t]);
        float k[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint32_t e = __float_as_uint(m[t]) >> 23, f = e < 14u ? 254u : 268u - e;
            k[t] = __uint_as_float(f << 23), inv[t] = __uint_as_float((254u - f) << 23);
        }
        // the f16 pairs in place: vectors 2 i and 2 i + 1 of a chunk -> vector 2 i, its columns k and k + 4 a pair
        for (int j = threadIdx.x; j < 4 * nc32; j += blockDim.x)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int o = U * (t * 4 + (j & 3)) * nc32 + (j >> 2);
                const float4* xg = (const float4*) (x + (size_t) t * ldx) + 2 * j;
                const float4 a = AGAIN ? __ldg(xg) : xf[o], b = AGAIN ? __ldg(xg + 1) : xf[o + nc32];
                xs4[o] = make_uint4(b2h(__floats2half2_rn(a.x * k[t], b.x * k[t])), b2h(__floats2half2_rn(a.y * k[t], b.y * k[t])),
                                    b2h(__floats2half2_rn(a.z * k[t], b.z * k[t])), b2h(__floats2half2_rn(a.w * k[t], b.w * k[t])));
            }
        __syncthreads();
    }
    for (int g = wp;; g += nw) {
        const int r0 = (g * gridDim.x + blockIdx.x) * RPW;
        if (r0 >= nrows) return;
        const uint4* w = (const uint4*) (V + (size_t) r0 * (ncols >> 3));
        const uint16_t* sc = (const uint16_t*) S + (size_t) r0 * nc32;
        float s[RPW][T], ks[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            ks[r] = r0 + r < nrows ? __ldg(kr + r0 + r) : 0.f;
#pragma unroll
            for (int t = 0; t < T; ++t) s[r][t] = 0.f;
        }
        for (int c = lane; c < nc32; c += 32) {
            uint4 q[RPW];
            uint32_t e[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const bool in = r0 + r < nrows;
                q[r] = in ? __ldg(w + (size_t) r * nc32 + c) : make_uint4(0u, 0u, 0u, 0u);
                e[r] = in ? (uint32_t) __ldg(sc + (size_t) r * nc32 + c) : 0u;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                half2 p[RPW][T];
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    uint4 xx[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) xx[t] = xs4[U * (t * 4 + 2 * h + b) * nc32 + c];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        half2 v[4];
                        nv4_pairs(h ? (b ? q[r].w : q[r].z) : (b ? q[r].y : q[r].x), v);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            half2 a = b ? __hfma2(v[0], h2b(xx[t].x), p[r][t]) : __hmul2(v[0], h2b(xx[t].x));
                            a = __hfma2(v[1], h2b(xx[t].y), a);
                            a = __hfma2(v[2], h2b(xx[t].z), a);
                            p[r][t] = __hfma2(v[3], h2b(xx[t].w), a);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const float k = e4m3f(h ? e[r] >> 8 : e[r] & 0xffu);
#pragma unroll
                    for (int t = 0; t < T; ++t) s[r][t] = fmaf(h2sum(p[r][t]), k, s[r][t]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(s[r][t]) * ks[r] * inv[t];
                if (lane == 0 && r0 + r < nrows) {
                    if (act == 1) v = relu2c(v);
                    float* o = y + (size_t) t * ldy + r0 + r;
                    *o = acc ? *o + v : v;
                }
            }
    }
}

}  // namespace m5n
