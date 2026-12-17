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
// repeated picks (a router whose logits are all NaN picks expert 0 eight times): ep_order ranks equal experts by their place in
// sel, so every held pick has its own rank and slot[0 .. n) is written; ep_pick's lsel / lw likewise
static void dup_picks() {
    const int r0 = runs, f0 = fails;
    constexpr int SENT = -12345;
    const Map mp3 = map_of(3);
    // the slots ep_order gave: n as wanted, slot[0 .. n) each in [0, k), each pick once, no sentinel left, == want
    auto order_case = [&](const char* name, const int (&sel)[8], int c, const std::vector<int>& want) {
        const Widths w = widths(mp3, c);
        int slot[8];
        std::fill(slot, slot + 8, SENT);
        const int n = ep_order(sel, 8, w.e0, w.ne, slot);
        bool in = n == (int) want.size(), seen[8] = {};
        for (int i = 0; in && i < n; ++i) {
            in &= slot[i] != SENT && slot[i] >= 0 && slot[i] < 8 && !seen[slot[i]];
            if (in) seen[slot[i]] = true;
        }
        expect(n == (int) want.size(), std::string("ep_order ") + name + ": n " + std::to_string(want.size()) + S(c));
        expect(in, std::string("ep_order ") + name + ": slot[0 .. n) written, each in [0, 8), each pick once" + S(c));
        expect(in && std::equal(want.begin(), want.end(), slot), std::string("ep_order ") + name + ": expert order, equal experts in pick order" + S(c));
    };
    const int all0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    order_case("8 equal picks (expert 0)", all0, 0, {0, 1, 2, 3, 4, 5, 6, 7});
    order_case("8 equal picks (expert 0)", all0, 1, {});
    order_case("8 equal picks (expert 0)", all0, 2, {});
    const int all200[8] = {200, 200, 200, 200, 200, 200, 200, 200};
    order_case("8 equal picks (expert 200)", all200, 2, {0, 1, 2, 3, 4, 5, 6, 7});
    order_case("8 equal picks (expert 200)", all200, 0, {});
    const int pair1[8] = {5, 3, 5, 100, 200, 7, 1, 2};   // 5 twice; card 0 holds 1 2 3 5 5 7
    order_case("one repeated pair", pair1, 0, {6, 7, 1, 0, 2, 5});
    order_case("one repeated pair", pair1, 1, {3});
    order_case("one repeated pair", pair1, 2, {4});
    const int pair2[8] = {9, 4, 9, 4, 0, 30, 172, 172};   // 9 and 4 twice on card 0, 172 twice on card 2
    order_case("two repeated pairs", pair2, 0, {4, 1, 3, 0, 2, 5});
    order_case("two repeated pairs", pair2, 1, {});
    order_case("two repeated pairs", pair2, 2, {6, 7});
    const int pair2b[8] = {90, 90, 255, 3, 255, 3, 3, 120};   // 90 twice (card 1), 255 twice (card 2), 3 three times (card 0)
    order_case("two repeated pairs and a triple", pair2b, 0, {3, 5, 6});
    order_case("two repeated pairs and a triple", pair2b, 1, {0, 1, 7});
    order_case("two repeated pairs and a triple", pair2b, 2, {2, 4});
    // ep_pick (the windows' picks): lsel / lw [0 .. n) written, local experts in [0, ne), the weights in pick order for equal experts
    {
        const float ws[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        int lsel[8];
        float lw[8];
        std::fill(lsel, lsel + 8, SENT);
        std::fill(lw, lw + 8, -1.f);
        const int n = ep_pick(all0, ws, 8, 0, 86, lsel, lw);
        bool ok = n == 8;
        for (int i = 0; ok && i < 8; ++i) ok &= lsel[i] == 0 && lw[i] == ws[i];
        expect(ok, "ep_pick 8 equal picks (expert 0): n 8, lsel all 0, lw 1 .. 8 (card 0)");
        std::fill(lsel, lsel + 8, SENT);
        std::fill(lw, lw + 8, -1.f);
        const int n2 = ep_pick(pair2, ws, 8, 0, 86, lsel, lw);
        const int wl[6] = {0, 4, 4, 9, 9, 30};
        const float ww[6] = {5, 2, 4, 1, 3, 6};
        ok = n2 == 6;
        for (int i = 0; ok && i < 6; ++i) ok &= lsel[i] == wl[i] && lw[i] == ww[i];
        for (int i = 6; ok && i < 8; ++i) ok &= lsel[i] == SENT;
        expect(ok, "ep_pick two repeated pairs: n 6, lsel 0 4 4 9 9 30, lw 5 2 4 1 3 6, nothing past n (card 0)");
        std::fill(lsel, lsel + 8, SENT);
        const int n3 = ep_pick(pair2, ws, 8, 171, 85, lsel, lw);
        expect(n3 == 2 && lsel[0] == 1 && lsel[1] == 1 && lw[0] == 7 && lw[1] == 8, "ep_pick two repeated pairs: n 2, lsel 1 1, lw 7 8 (card 2)");
    }
    // every held pick of k_pf_ep_sum's ye rows (slot t EP_K + slot[i]) in [t EP_K, t EP_K + EP_K) for any repeats
    {
        std::mt19937 rng(497);
        bool ok = true;
        for (int it = 0; it < 2000; ++it) {
            int sel[8];
            const int span = 1 + (int) (rng() % 4);   // 1 .. 4 distinct experts: many repeats
            for (int& s : sel) s = (int) (rng() % 256) % span * 70;
            for (int c = 0; c < 3; ++c) {
                const Widths w = widths(mp3, c);
                int slot[8];
                std::fill(slot, slot + 8, SENT);
                const int n = ep_order(sel, 8, w.e0, w.ne, slot);
                int held = 0, seen = 0;
                for (int s : sel) held += s >= w.e0 && s < w.e0 + w.ne;
                ok &= n == held;
                for (int i = 0; i < n; ++i) {
                    ok &= slot[i] >= 0 && slot[i] < 8 && !(seen >> slot[i] & 1);
                    if (slot[i] >= 0 && slot[i] < 8) seen |= 1 << slot[i];
                    if (i && ok) ok &= sel[slot[i - 1]] < sel[slot[i]] || (sel[slot[i - 1]] == sel[slot[i]] && slot[i - 1] < slot[i]);
                }
            }
        }
        expect(ok, "ep_order random repeats: n = held picks, slot[0 .. n) a permutation of them in (expert, place) order");
    }
    group("expert-parallel repeated picks (every slot written)", r0, f0);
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

// ---------------------------------------------------------------- GDN and attention slots (S3)
using R = std::vector<std::pair<int, int>>;
// a list of ranges as the rows (columns) they take, in order (-1 for a zero row)
static std::vector<int> expand(const R& r) {
    std::vector<int> v;
    for (auto [a, n] : r)
        for (int i = 0; i < n; ++i) v.push_back(a < 0 ? -1 : a + i);
    return v;
}
static void gdn_slots() {
    const int r0 = runs, f0 = fails;
    const Model m;
    constexpr int HS = 128, NKH = 16, NVH = 32;
    // N=2: the loader's lists before the slots (q4e.cu at 7a256d2: kh = 8c + j, vh = 8c + j then 16 + 8c + j)
    const Map mp2 = map_of(2);
    for (int c = 0; c < 2; ++c) {
        const CardMap& cm = mp2.card[c];
        std::vector<int> kh, vh;
        for (int j = 0; j < 8; ++j) kh.push_back(8 * c + j);
        for (int j = 0; j < 8; ++j) vh.push_back(8 * c + j);
        for (int j = 0; j < 8; ++j) vh.push_back(16 + 8 * c + j);
        expect(gdn_kslots(cm, m) == kh && gdn_vslots(cm, m) == vh, "N=2: GDN slots == the heads 8c+j, 16+8c+j" + S(c));
        expect(gdn_kslots(cm, m) == gdn_kh(cm) && gdn_vslots(cm, m) == gdn_vh(cm, NKH), "N=2: slots == P2b-1's gdn_kh / gdn_vh" + S(c));
        R r, rb, cr;
        std::vector<int> ch;
        for (int h : kh) r.push_back({h * HS, HS});
        for (int h : kh) r.push_back({NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + NVH * HS + h * HS, HS});
        for (int h : vh) rb.push_back({h, 1});
        for (int h : vh) rb.push_back({NVH + h, 1});
        for (int h : vh) cr.push_back({h * HS, HS});
        for (int h : kh) ch.push_back(h * HS);
        for (int h : kh) ch.push_back(NKH * HS + h * HS);
        for (int h : vh) ch.push_back(2 * NKH * HS + h * HS);
        expect(gdn_qkvz_rows(cm, m) == r, "N=2: attn_qkv_gate rows == the old list" + S(c));
        expect(gdn_ba_rows(cm, m) == rb, "N=2: ssm_beta_alpha rows == the old list" + S(c));
        expect(gdn_out_cols(cm, m) == cr && (int) cr.size() * HS == 16 * HS, "N=2: ssm_out columns == the old list, 16 HS wide" + S(c));
        expect(gdn_conv_ch(cm, m) == ch, "N=2: conv channel blocks == the old list" + S(c));
        bool nozero = true;
        for (int v : expand(gdn_qkvz_rows(cm, m))) nozero &= v >= 0;
        expect(nozero, "N=2: no zero rows (every slot a head)" + S(c));
    }
    // N=3: 6 / 5 / 5 key heads in 8 slots, value heads kh and 16 + kh in 16
    const Map mp3 = map_of(3);
    const int k0[3] = {0, 6, 11}, kn[3] = {6, 5, 5};
    int seenk[16] = {}, seenv[32] = {};
    for (int c = 0; c < 3; ++c) {
        const CardMap& cm = mp3.card[c];
        const std::vector<int> ks = gdn_kslots(cm, m), vs = gdn_vslots(cm, m);
        bool ok = ks.size() == 8 && vs.size() == 16, pair = true;
        for (int s = 0; s < 8; ++s) {
            ok &= ks[(size_t) s] == (s < kn[c] ? k0[c] + s : -1);
            pair &= vs[(size_t) s] == ks[(size_t) s] && vs[(size_t) (8 + s)] == (ks[(size_t) s] < 0 ? -1 : 16 + ks[(size_t) s]);
            if (ks[(size_t) s] >= 0) ++seenk[ks[(size_t) s]];
        }
        for (int h : vs)
            if (h >= 0) ++seenv[h];
        expect(ok, "N=3: key slots " + std::to_string(kn[c]) + " heads from " + std::to_string(k0[c]) + ", the rest zero" + S(c));
        expect(pair, "N=3: value slot s and 8 + s are key slot s's heads h and 16 + h (k_gdn_core's h % 8)" + S(c));
        const std::vector<int> rows = expand(gdn_qkvz_rows(cm, m));
        int zero = 0;
        for (int v : rows) zero += v < 0;
        expect(rows.size() == 6144 && zero == (8 - kn[c]) * 6 * HS, "N=3: 6144 q|k|v|z rows (the kernels' 6176 with beta|alpha), zero rows for the empty slots" + S(c));
        expect(gdn_ba_rows(cm, m).size() == 32 && (int) gdn_out_cols(cm, m).size() * HS == 2048, "N=3: 32 beta|alpha rows, ssm_out 2048 columns" + S(c));
    }
    bool once = true;
    for (int h = 0; h < 16; ++h) once &= seenk[h] == 1;
    for (int h = 0; h < 32; ++h) once &= seenv[h] == 1;
    expect(once, "N=3: every GDN key and value head on exactly one card");
    group("GDN slots: N=2 == the old lists, N=3 padded", r0, f0);
}
static void gqa() {
    const int r0 = runs, f0 = fails;
    const Model m;
    constexpr int HD = 256;
    expect(slots(m).qg == 8 && slots(m).kh == 8 && slots(m).vh == 16, "slots: 8 query heads a KV head, 8 key / 16 value heads a card");
    const Map mp2 = map_of(2);
    for (int c = 0; c < 2; ++c) {
        const CardMap& cm = mp2.card[c];
        expect(kv_groups(cm) == std::vector<int>{c}, "N=2: one group, KV head c" + S(c));
        std::vector<int> q;
        for (int j = 0; j < 8; ++j) q.push_back(8 * c + j);
        expect(attn_qslots(cm, m, c) == q && live(q), "N=2: query slots 8c .. 8c+7" + S(c));
        // the loader's old ranges: attn_q rows qh.pr(2 HD), attn_output columns qh.pr(HD) (one range each)
        std::vector<int> oq, oo;
        for (int i = 0; i < 8 * 2 * HD; ++i) oq.push_back(cm.qh.pr(2 * HD).first + i);
        for (int i = 0; i < 8 * HD; ++i) oo.push_back(cm.qh.pr(HD).first + i);
        expect(expand(attn_q_rows(cm, m, c)) == oq, "N=2: attn_q rows == the old range [c 4096, +4096) row for row" + S(c));
        expect(expand(attn_o_cols(cm, m, c)) == oo, "N=2: attn_output columns == the old range [c 2048, +2048)" + S(c));
        expect((int) attn_o_cols(cm, m, c).size() * HD == cm.qh.n * HD, "N=2: wo columns 8 HD == qh.n HD" + S(c));
        expect(std::make_pair(c * HD, HD) == cm.kvh.pr(HD), "N=2: k / v rows of KV head c == the old kvh.pr(HD)" + S(c));
    }
    // N=3: both KV heads on every card; query head h in KV head h / 8's group, slot h % 8
    const Map mp3 = map_of(3);
    const std::vector<int> want[3][2] = {
        {{0, 1, 2, 3, 4, 5, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}},
        {{-1, -1, -1, -1, -1, -1, 6, 7}, {8, 9, 10, -1, -1, -1, -1, -1}},
        {{-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, 11, 12, 13, 14, 15}},
    };
    const bool lv[3][2] = {{true, false}, {true, true}, {false, true}};
    int seen[16] = {};
    bool rule = true;
    for (int c = 0; c < 3; ++c) {
        const CardMap& cm = mp3.card[c];
        expect(kv_groups(cm) == std::vector<int>({0, 1}), "N=3: both KV heads (replicated), a group each" + S(c));
        for (int g = 0; g < 2; ++g) {
            const std::vector<int> q = attn_qslots(cm, m, g);
            expect(q == want[c][g], "N=3: KV head " + std::to_string(g) + "'s query slots" + S(c));
            expect(live(q) == lv[c][g], "N=3: KV head " + std::to_string(g) + (lv[c][g] ? " in use" : " kept only (no query head)") + S(c));
            for (int s = 0; s < 8; ++s) {
                const int h = q[(size_t) s];
                if (h < 0) continue;
                ++seen[h];
                rule &= h / 8 == g && h % 8 == s && h >= cm.qh.r0 && h < cm.qh.end();
            }
            expect(attn_q_rows(cm, m, g).size() * 2 * HD + 2 * HD == 4608, "N=3: a group's wqkv rows 8 x 512 + k + v = 4608 (the kernels' width)" + S(c));
        }
    }
    bool once = true;
    for (int h = 0; h < 16; ++h) once &= seen[h] == 1;
    expect(once, "N=3: every query head in exactly one card's group");
    expect(rule, "N=3: GQA rule: query head h uses KV head h / 8 (card 0 q0-5 kv0; card 1 q6-7 kv0, q8-10 kv1; card 2 q11-15 kv1)");
    // the slot gate: today's maps fit; a card with more GDN key heads or KV heads than the slots does not
    expect(slot_gate(mp2, m).empty() && slot_gate(mp3, m).empty(), "slot gate: N=2 and N=3 fit");
    Map bad = mp3;
    bad.card[1].kh = Range{6, 9};
    expect(!slot_gate(bad, m).empty(), "slot gate: 9 GDN key heads on a card refused");
    bad = mp3;
    bad.card[2].kvh = Range{0, 3};
    expect(!slot_gate(bad, m).empty(), "slot gate: 3 KV heads on a card refused");
    group("attention groups and GQA mapping", r0, f0);
}
static void kv_bytes() {
    const int r0 = runs, f0 = fails;
    const Model m;
    constexpr int HD = 256, NATT = 11 + 1;   // 11 attention layers + the MTP layer
    for (int nc : {2, 3}) {
        const Map mp = map_of(nc);
        for (int c = 0; c < nc; ++c) {
            const int na = NATT * (int) kv_groups(mp.card[c]).size();   // alloc_kv's K/V layers (a group each)
            const size_t per = (size_t) 2 * HD * 2 * na;
            if (nc == 2) expect(per == (size_t) 2 * HD * 2 * NATT, "N=2: per = 2 HD 2 na, na = 12 (one KV head a card): 12288 bytes" + S(c));
            else expect(per == 2 * (size_t) 2 * HD * 2 * NATT && per == 24576, "N=3: per doubles (both KV heads a card): 24576 bytes a position" + S(c));
        }
    }
    // today's KV-keep tier at N=2 (report only: no default changes): positions a cache of 1870 MiB holds at each N
    const size_t tier = (size_t) 1870 << 20;
    expect(tier / 12288 == 159573 && tier / 24576 == 79786, "KV bytes a position: 1870 MiB = 159573 positions at N=2, 79786 at N=3 (K/V alone)");
    group("K/V bytes a position (replicated KV heads)", r0, f0);
}
// the expert-parallel launches and slots inside the captured graphs: fixed grids for the window's TMAX rows and 8 picks
static void slot_math() {
    const int r0 = runs, f0 = fails;
    auto blocks_for = [](int nrows, int rpw) { return (nrows + 8 * rpw - 1) / (8 * rpw); };   // q4e.cu
    constexpr int XR = 4, EP_K = 8, EP_FF = 512;
    const Map mp3 = map_of(3);
    const Widths w = widths(mp3, 0);
    expect(blocks_for(EP_K * w.ffw, 2) == 256, "k_ep_gu: 256 blocks a token (8 picks x 512 rows, 2 a warp), whatever the routing");
    expect(blocks_for(N, 2) == 128, "k_ep_down: 128 blocks a token (2048 rows, 2 a warp)");
    expect((EP_K * EP_FF + EP_K * EP_FF / 64) * 4 == 16640 && 16640 <= 48 * 1024, "k_ep_down: 16640 bytes of shared h (8 picks x 512, padded) <= 48 KB");
    expect((N + N / 64) * 4 == 8320, "k_ep_gu: 8320 bytes of shared x");
    expect(TMAX * EP_K * 4 == 512 && TMAX * 4 == 64, "the held picks' slots a card: 512 B lsel + 512 B lw + 64 B counts (TMAX rows x 8)");
    // no dispatch: the MoE's input is the replicated residual's mixer (the same bits on every card), only the partial sums move,
    // in the window's exchange slots as at N=2
    const size_t sb = (size_t) XR * TMAX * N * 4;
    expect(sb == 524288, "the exchange slot a card (XR x TMAX x N f32) 524288 bytes, the same at N=2 and N=3");
    expect(topo::host_bytes(3, sb) == 3 * sb + 384 && topo::host_bytes(2, sb) == 2 * sb + 256, "host staging block: N sb + 128 N (N=3: 1573248 bytes)");
    // the chunked read (not captured): a half chunk of the largest read (4096 tokens: 2052 rows a half) moves T x N f32 partials
    // from each of the 2 other cards
    const size_t cap = 4096 / 2 + 4, recv3 = 2 * cap * N * 4, recv2 = 1 * cap * N * 4;
    expect(recv3 == 33619968 && recv2 == 16809984, "read: recv a half chunk at T 2052: N=3 33.6 MB (2 peers), N=2 16.8 MB");
    expect(cap * 8 * (size_t) w.ffw * 2 == 16809984 && cap * 8 * (size_t) FFH * 2 == 8404992, "read: experts' h (f16) a half chunk: N=3 16.8 MB, N=2 8.4 MB");
    group("expert-parallel launch and slot sizes (graph regime)", r0, f0);
}

int main() {
    widths2();
    widths3();
    picks();
    dup_picks();
    drafter();
    gdn_slots();
    gqa();
    kv_bytes();
    slot_math();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
