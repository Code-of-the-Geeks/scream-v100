// q4e_ep.cuh: the routed experts by owner (expert-parallel, shard::Widths::ep; three cards). Every card routes over all 256
// experts on the same replicated input (the same picks on every card: no exchange), keeps the picks it holds (shard::ep_pick: in
// expert-index order) and runs them at an expert's full FF: gate|up rows ff, down's ff columns (ff / 256 superblocks). A card's
// partial sum is its held picks' rows added in that order; the exchange then adds the cards' partials in card order. Each expert
// is computed once, on its card, with the same sums wherever it sits among the picks.
#pragma once
#include "q4e_fast.cuh"
#include "q4e_shard.hpp"

namespace q4e {

constexpr int EP_K = 8;      // a token's picks (TOPK)
constexpr int EP_FF = 512;   // an expert's FF rows at most

// each token's held picks: lsel [t][EP_K] the local experts, lw [t][EP_K] their weights, ln [t] how many (blocks T)
__global__ void k_ep_pick(const int* __restrict__ sel, const float* __restrict__ wsel, int e0, int ne, int* __restrict__ lsel,
                          float* __restrict__ lw, int* __restrict__ ln, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0] || threadIdx.x) return;
    ln[t] = shard::ep_pick(sel + t * EP_K, wsel + t * EP_K, EP_K, e0, ne, lsel + t * EP_K, lw + t * EP_K);
}

// h[t][j ff + r] = silu(gate_j[r] . x[t]) up_j[r] . x[t] for token t's held picks j < ln[t]: items (j, r) a warp each, rpw a warp,
// lane = superblock * 4 + quarter (x: N columns, 8 superblocks); blocks (T, blocks_for(EP_K ff, rpw)), the ones past ln[t] ff return
template <int TY>
__global__ void __launch_bounds__(256) k_ep_gu(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t eb,
                                               const int* __restrict__ lsel, const int* __restrict__ ln, const float* __restrict__ x, int ldx,
                                               float* __restrict__ h, int ff, int rpw, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int items = ln[t] * ff;
    if ((int) blockIdx.y * rpw * 8 >= items) return;
    __shared__ float xs[N + N / 64];
    stage_padded(x + (size_t) t * ldx, xs, N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int w = (blockIdx.y * rpw + rr) * 8 + warp;
        if (w >= items) return;
        const int j = w / ff, r = w % ff;
        const size_t off = (size_t) lsel[t * EP_K + j] * eb + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        float a = dotq2<TY>(G + off, qq, xs + 260 * sb), b = dotq2<TY>(U + off, qq, xs + 260 * sb);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) h[((size_t) t * EP_K + j) * ff + r] = silu(a) * b;
    }
}

// y[t][r] = sum over the held picks j < ln[t], in their order, of lw[t][j] D_j[r] . h[t][j]: a warp an output row at a time (rpw a
// warp), lane = pick * 4 + quarter; a pick's ff / 256 superblocks in turn, its 4 quarters added (lanes 4 j .. 4 j + 3, the same
// two shuffles for every pick), then lane 0 adds the picks one after the other. h staged padded; blocks (T, blocks_for(N, rpw))
template <int TY>
__global__ void __launch_bounds__(256) k_ep_down(const uint8_t* __restrict__ Dw, size_t rb, size_t eb, const int* __restrict__ lsel,
                                                 const float* __restrict__ lw, const int* __restrict__ ln, const float* __restrict__ h, int ff,
                                                 float* __restrict__ y, int ldy, int rpw, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float hs[EP_K * EP_FF + EP_K * EP_FF / 64];
    const int n = ln[t], nsb = ff / 256;
    stage_padded(h + (size_t) t * EP_K * ff, hs, EP_K * ff);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = lane >> 2, qq = lane & 3;
    const bool held = j < n;
    const size_t eoff = held ? (size_t) lsel[t * EP_K + j] * eb : 0;
    const float wj = held ? lw[t * EP_K + j] : 0.f;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.y * rpw + rr) * 8 + warp;
        if (r >= N) return;
        float d = 0.f;
        if (held)
            for (int s = 0; s < nsb; ++s) d += dotq2<TY>(Dw + eoff + (size_t) r * rb + (size_t) s * KSB<TY>::B, qq, hs + 260 * (j * nsb + s));
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < EP_K; ++i) {
            const float di = __shfl_sync(0xffffffffu, d, 4 * i), wi = __shfl_sync(0xffffffffu, wj, 4 * i);
            if (i < n) acc += wi * di;
        }
        if (lane == 0) y[(size_t) t * ldy + r] = acc;
    }
}

// ---------------------------------------------------------------- the chunked read's experts by owner (q4e_pf_read.cuh)
// the slots s < n (s = t * 8 + k) that picked expert blockIdx.x, 0 for an expert this card does not hold
__global__ void k_pf_ep_count(const int* __restrict__ sel, int n, int* __restrict__ cnt, int e0, int ne) {
    const int e = blockIdx.x;
    int c = 0;
    if (e >= e0 && e < e0 + ne)
        for (int s = threadIdx.x; s < n; s += blockDim.x) c += sel[s] == e;
    c = (int) block_sum((float) c);
    if (threadIdx.x == 0) cnt[e] = c;
}
// held expert e0 + blockIdx.x's slots in order into list[off[e] ..] (k_pf_moe_list over the held experts)
__global__ void __launch_bounds__(256) k_pf_ep_list(const int* __restrict__ sel, int n, const int* __restrict__ off, int* __restrict__ list,
                                                    int e0) {
    const int e = e0 + blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ int wc[8];
    int base = off[e];
    for (int s0 = 0; s0 < n; s0 += 256) {
        const int s = s0 + threadIdx.x;
        const bool hit = s < n && sel[s] == e;
        const unsigned b = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        int before = 0, all = 0;
        for (int w = 0; w < 8; ++w) {
            before += w < warp ? wc[w] : 0;
            all += wc[w];
        }
        if (hit) list[base + before + __popc(b & ((1u << lane) - 1u))] = s;
        base += all;
        __syncthreads();
    }
}
// part[t][r] = the held picks' rows of ye in expert-index order (shard::ep_order), then the shared expert's row when ysh is given
// (card 0): blocks (N / 256, T)
__global__ void k_pf_ep_sum(const float* __restrict__ ye, const float* __restrict__ ysh, const int* __restrict__ sel, int e0, int ne,
                            float* __restrict__ part) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    int slot[EP_K];
    const int n = shard::ep_order(sel + t * EP_K, EP_K, e0, ne, slot);
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += ye[((size_t) t * EP_K + slot[i]) * N + r];
    part[(size_t) t * N + r] = ysh ? s + ysh[(size_t) t * N + r] : s;
}

}  // namespace q4e
