// test_ep.cpp: the per-card kernel widths and the expert-parallel rules (src/q4e_shard.hpp: widths, ep_order / ep_pick) on the
// CPU, no CUDA. Run by serve/test_ep.sh. The N=2 goldens are today's literals written out (FFH = 256 an expert's and the shared
// expert's FF rows a card, VOCAB / 2 output rows at c VOCAB / 2, every pick on every card, every card adding its shared rows);
// the N=3 goldens are the P2b-1 range table (experts 86 / 85 / 85 at the full FF 512, the shared expert whole, card 0 adding it,
// vocabulary 82774 / 82773 / 82773).
#include "q4e_shard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace q4e;
using namespace q4e::shard;

static int runs = 0, fails = 0;
static void expect(bool ok, const std::string& name) {
    ++runs;
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", name.c_str());
    }
}
static void group(const char* name, int r0, int f0) { std::printf("%s %-62s %d checks\n", fails == f0 ? "ok  " : "FAIL", name, runs - r0); }
static Map map_of(int nc, const Model& m = Model{}) {
    Map mp;
    std::string e;
    if (!make(m, nc, mp, e)) std::printf("make %d: %s\n", nc, e.c_str());
    return mp;
}
static const std::string S(int c) { return " (card " + std::to_string(c) + ")"; }

// today's (two-card) literals, as q4e.cu / q4e_pf_read.cuh wrote them before the widths
constexpr int NEXP = 256, TOPK = 8, FF = 512, FFH = FF / 2, VOCAB = 248320, TMAX = 16, N = 2048;

// ---------------------------------------------------------------- widths: N=2 == today's literals, N=3 == the map
static void widths2() {
    const int r0 = runs, f0 = fails;
    const Map mp = map_of(2);
    for (int c = 0; c < 2; ++c) {
        const Widths w = widths(mp, c);
        expect(!w.ep, "N=2: the FF split (no expert-parallel)" + S(c));
        expect(w.ffw == FFH, "N=2: an expert's FF rows = FFH (256)" + S(c));
        expect(w.shw == FFH, "N=2: the shared expert's FF rows = FFH" + S(c));
        expect(w.sh_add, "N=2: every card adds its shared rows" + S(c));
        expect(w.e0 == 0 && w.ne == NEXP, "N=2: all 256 experts on the card" + S(c));
        expect(w.v0 == c * (VOCAB / 2) && w.vn == VOCAB / 2, "N=2: vocabulary base c VOCAB/2, width VOCAB/2" + S(c));
        // the buffers and launches that took the literals (q4e.cu load_card, enqueue_part, enqueue_wpart; q4e_pf_read.cuh Bufs, Chunk)
        expect((size_t) TOPK * w.ffw == (size_t) TOPK * FFH, "N=2: moe_h TOPK x FFH" + S(c));
        expect(w.shw == FFH && w.shw / 8 == FFH / 8 && w.shw * 4 == FFH * 4, "N=2: sh_a/b/h FFH, k_sh_gu grid FFH/8, k_mv_q8_gated FFH*4 bytes" + S(c));
        expect((size_t) TMAX * TOPK * w.ffw == (size_t) TMAX * TOPK * FFH, "N=2: w_h TMAX x TOPK x FFH" + S(c));
        expect((size_t) TMAX * 2 * w.shw == (size_t) TMAX * 2 * FFH && (size_t) TMAX * w.shw == (size_t) TMAX * FFH,
               "N=2: w_shgu TMAX x 2FFH, w_shh TMAX x FFH" + S(c));
        expect(2 * w.shw == 2 * FFH, "N=2: shared gate|up rows (bq8's ldy, k_w_swiglu's lda) 2FFH" + S(c));
        for (int T : {1, 64, 1028})
            expect((size_t) T * 8 * w.ffw == (size_t) T * 8 * FFH && (size_t) T * 2 * w.shw == (size_t) T * 2 * FFH &&
                       (size_t) T * w.shw == (size_t) T * FFH,
                   "N=2: the read's h, shgu, shh at T " + std::to_string(T) + S(c));
        expect((size_t) w.vn == (size_t) VOCAB / 2 && (size_t) TMAX * w.vn == (size_t) TMAX * (VOCAB / 2), "N=2: logits VOCAB/2, w_logits TMAX x VOCAB/2" + S(c));
        expect(w.v0 + 0 == c * (VOCAB / 2), "N=2: argmax base (k_argmax, k_w_argmax) c VOCAB/2" + S(c));
        for (int row : {0, 7, 15})
            expect((size_t) row * w.vn == (size_t) row * (VOCAB / 2), "N=2: logits row " + std::to_string(row) + " offset row x VOCAB/2" + S(c));
    }
    group("widths: N=2 == today's literals", r0, f0);
}
static void widths3() {
    const int r0 = runs, f0 = fails;
    const Map mp = map_of(3);
    const int e0[3] = {0, 86, 171}, ne[3] = {86, 85, 85};
    const int v0[3] = {0, 82774, 165547}, vn[3] = {82774, 82773, 82773};
    int ve = 0, ee = 0;
    for (int c = 0; c < 3; ++c) {
        const Widths w = widths(mp, c);
        expect(w.ep, "N=3: expert-parallel" + S(c));
        expect(w.e0 == e0[c] && w.ne == ne[c], "N=3: experts 86/85/85 at 0/86/171" + S(c));
        expect(w.ffw == 512 && w.shw == 512, "N=3: the full FF 512 (experts and the shared expert)" + S(c));
        expect(w.sh_add == (c == 0), "N=3: the shared expert added by card 0 only" + S(c));
        expect(w.v0 == v0[c] && w.vn == vn[c], "N=3: vocabulary 82774/82773/82773 at 0/82774/165547" + S(c));
        expect(w.ffw % 256 == 0 && w.ffw <= 512, "N=3: k_ep_down's superblocks a pick (ff / 256 = 2, at most EP_FF)" + S(c));
        expect(w.v0 == ve && w.e0 == ee, "N=3: bases contiguous in card order" + S(c));
        ve += w.vn, ee += w.ne;
    }
    expect(ve == VOCAB && ee == NEXP, "N=3: the cards' vocabulary and experts cover all");
    int adders = 0;
    for (int c = 0; c < 3; ++c) adders += widths(mp, c).sh_add;
    expect(adders == 1, "N=3: exactly one card adds the shared expert");
    group("widths: N=3 == the map", r0, f0);
}

// ---------------------------------------------------------------- expert-parallel picks and combine
// k_route3's picks on the host: the top 8 of 256 logits, ties to the lower index (the rank order the router gives)
static std::vector<int> top8(const std::vector<float>& lg) {
    std::vector<int> ix(lg.size());
    std::iota(ix.begin(), ix.end(), 0);
    std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
    ix.resize(8);
    return ix;
}
// k_ep_down's sum for one row: lane 0 adds lw[j] d[j] over the held picks in their order
static float ep_row(const int* lsel, const float* lw, int n, int e0, const std::vector<float>& y) {
    float acc = 0.f;
    for (int j = 0; j < n; ++j) acc += lw[j] * y[(size_t) (e0 + lsel[j])];
    return acc;
}
static void picks() {
    const int r0 = runs, f0 = fails;
    std::mt19937 rng(20261217);
    std::uniform_real_distribution<float> u(-4.f, 4.f);
    const Map mp3 = map_of(3), mp2 = map_of(2);
    bool once = true, order = true, local = true, weights = true, same = true, perm = true, shared_once = true, all8 = true, deterministic = true;
    bool ff_all = true;
    for (int it = 0; it < 4000; ++it) {
        std::vector<float> lg(256);
        for (float& v : lg) v = u(rng);
        if (it % 7 == 0) lg[(size_t) (it % 256)] = lg[(size_t) ((it + 1) % 256)];   // a tie now and then
        // the router on every card over the same input: the same picks (replicated, no exchange)
        const std::vector<int> s0 = top8(lg), s1 = top8(lg), s2 = top8(lg);
        same &= s0 == s1 && s1 == s2;
        float ws[8], wsum = 0.f;
        for (int k = 0; k < 8; ++k) wsum += (ws[k] = std::exp(lg[(size_t) s0[(size_t) k]]));
        for (float& w : ws) w /= wsum;
        int seen[256] = {};
        std::vector<float> y(256);   // each expert's output row (synthetic)
        for (float& v : y) v = u(rng);
        const float sh = u(rng);     // the shared expert's gated row
        float part[3], part0[3];
        int total = 0;
        for (int c = 0; c < 3; ++c) {
            const Widths w = widths(mp3, c);
            int lsel[8];
            float lw[8];
            const int n = ep_pick(s0.data(), ws, 8, w.e0, w.ne, lsel, lw);
            total += n;
            for (int j = 0; j < n; ++j) {
                const int e = w.e0 + lsel[j];
                local &= lsel[j] >= 0 && lsel[j] < w.ne;
                ++seen[e];
                if (j) order &= w.e0 + lsel[j - 1] < e;
                const int k = (int) (std::find(s0.begin(), s0.end(), e) - s0.begin());
                weights &= k < 8 && lw[j] == ws[k];
            }
            part[c] = ep_row(lsel, lw, n, w.e0, y) + (w.sh_add ? sh : 0.f);
            part0[c] = ep_row(lsel, lw, n, w.e0, y);
            shared_once &= w.sh_add ? (c == 0 && part[c] == part0[c] + sh) : part[c] == part0[c];
            // the same picks in another rank order (the router's order is not the sum's): the same bits
            std::vector<int> ps(s0.begin(), s0.end());
            std::vector<float> pw(ws, ws + 8);
            for (int a = 7; a > 0; --a) {
                const int b = (int) (rng() % (unsigned) (a + 1));
                std::swap(ps[(size_t) a], ps[(size_t) b]);
                std::swap(pw[(size_t) a], pw[(size_t) b]);
            }
            int lsel2[8];
            float lw2[8];
            const int n2 = ep_pick(ps.data(), pw.data(), 8, w.e0, w.ne, lsel2, lw2);
            perm &= n2 == n && ep_row(lsel2, lw2, n2, w.e0, y) == part0[c];
        }
        for (int k = 0; k < 8; ++k) once &= seen[s0[(size_t) k]] == 1;
        all8 &= total == 8;
        // the cards' partials in card order (q4e::card_sum), twice: the same bits
        const float full = q4e::card_sum(3, [&](int j) { return part[j]; }), again = q4e::card_sum(3, [&](int j) { return part[j]; });
        deterministic &= full == again && full == (part[0] + part[1]) + part[2];
        // the FF split's picks (N=2: every card holds every expert): all 8 on each card
        for (int c = 0; c < 2; ++c) {
            const Widths w = widths(mp2, c);
            int lsel[8];
            float lw[8];
            ff_all &= ep_pick(s0.data(), ws, 8, w.e0, w.ne, lsel, lw) == 8;
        }
    }
    expect(same, "the router's top-8 the same on every card (the same input and rule)");
    expect(once, "every pick held by exactly one card (86/85/85)");
    expect(all8, "the cards' held picks add up to the token's 8");
    expect(order, "a card's held picks in expert-index order");
    expect(local, "local expert index e - e0 inside the card's experts");
    expect(weights, "each held pick keeps its router weight");
    expect(perm, "the router's rank order does not change a card's sum (expert-index order, the same bits)");
    expect(shared_once, "the shared expert in card 0's partial only");
    expect(deterministic, "card-order sum (p0 + p1) + p2, the same bits every time");
    expect(ff_all, "N=2 widths: ep_pick over all 256 experts keeps every pick (the FF split runs them all)");
    // a token whose picks all sit on one card (the worst case a card's kernels see): 8 held, 0 on the others
    {
        const int sel[8] = {171, 200, 255, 180, 190, 172, 250, 199};
        const float w[8] = {.2f, .1f, .1f, .1f, .1f, .1f, .1f, .2f};
        int counts[3];
        for (int c = 0; c < 3; ++c) {
            const Widths wd = widths(mp3, c);
            int lsel[8];
            float lw[8];
            counts[c] = ep_pick(sel, w, 8, wd.e0, wd.ne, lsel, lw);
        }
        expect(counts[0] == 0 && counts[1] == 0 && counts[2] == 8, "all 8 picks on card 2: 8 held there, none elsewhere (fixed grid covers 8)");
    }
    // boundaries: experts 85 / 86 and 170 / 171 change owner
    {
        const int sel[8] = {85, 86, 170, 171, 0, 255, 1, 254};
        const float w[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        int lsel[8];
        float lw[8];
        const int n0 = ep_pick(sel, w, 8, 0, 86, lsel, lw);
        expect(n0 == 3 && lsel[0] == 0 && lsel[1] == 1 && lsel[2] == 85 && lw[0] == 5 && lw[1] == 7 && lw[2] == 1, "card 0: experts 0, 1, 85 in order");
        const int n1 = ep_pick(sel, w, 8, 86, 85, lsel, lw);
        expect(n1 == 2 && lsel[0] == 0 && lsel[1] == 84 && lw[0] == 2 && lw[1] == 3, "card 1: experts 86, 170 (local 0, 84)");
        const int n2 = ep_pick(sel, w, 8, 171, 85, lsel, lw);
        expect(n2 == 3 && lsel[0] == 0 && lsel[1] == 83 && lsel[2] == 84 && lw[0] == 4 && lw[1] == 8 && lw[2] == 6, "card 2: experts 171, 254, 255 (local 0, 83, 84)");
        int slot[8];
        expect(ep_order(sel, 8, 0, 86, slot) == 3 && slot[0] == 4 && slot[1] == 6 && slot[2] == 0, "ep_order: the read's slots in expert order (k_pf_ep_sum)");
    }
    group("expert-parallel picks, combine order, shared once", r0, f0);
}

// ---------------------------------------------------------------- the drafter's vocabulary (S2)
// load_drafter: card c's dout rows = the draft ids part(n, nc, c); its kernels take nd = their count (k_bk, k_w_argmax_p over
// m_logits of TMAX x nd) and draft_of maps (card, index) back through the same ids
static void drafter() {
    const int r0 = runs, f0 = fails;
    bool cover = true, halves = true;
    for (int n : {1, 2, 3, 1000, 4099, 32768}) {
        for (int nc : {2, 3}) {
            int at = 0;
            for (int c = 0; c < nc; ++c) {
                const Range r = part(n, nc, c);
                cover &= r.r0 == at;
                at = r.end();
                if (nc == 2) halves &= r.r0 == c * ((n + 1) / 2) && r.end() == std::min(n, (c + 1) * ((n + 1) / 2));
            }
            cover &= at == n;
        }
    }
    expect(cover, "drafter: the cards' draft ids cover the draft vocabulary in card order (nd = part.n)");
    expect(halves, "drafter: N=2 == the old (n + 1) / 2 halves");
    group("drafter vocabulary", r0, f0);
}

int main() {
    widths2();
    widths3();
    picks();
    drafter();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
