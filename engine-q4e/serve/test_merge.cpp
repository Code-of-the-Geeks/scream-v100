// test_merge.cpp: the host's draft merge after the drafter (draft_merge: the draft, its probability), Q4E_XT's exchange summary
// (xt_add), the graphs' topology stamp (Topo::same) and the captured exchange arguments' shape (src/q4e_topo.hpp) on the CPU, no
// CUDA. Two cards against the engine's two-card expressions bit for bit; three and four cards against the card-order rules. Run by
// serve/test_merge.sh.
#include "q4e_topo.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace q4e;
using namespace q4e::topo;

static int runs = 0, fails = 0;
static void expect(bool ok, const std::string& name) {
    ++runs;
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", name.c_str());
    }
}
static void group(const char* name, int r0, int f0) { std::printf("%s %-62s %d checks\n", fails == f0 ? "ok  " : "FAIL", name, runs - r0); }
static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static uint64_t bits(double f) {
    uint64_t u;
    std::memcpy(&u, &f, 8);
    return u;
}
static float ibits(int i) {
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}
static Topo legs(const char* s, int nc) {
    Topo t;
    std::string e;
    if (!parse_legs(s, nc, t, e)) std::printf("parse %s: %s\n", s, e.c_str());
    return t;
}
static const float INF = std::numeric_limits<float>::infinity(), NaN = std::numeric_limits<float>::quiet_NaN();

// the two-card expressions of the engine before draft_merge (draft_of, the window's fold merge, mtp_window), verbatim over h_mam
// arrays m0, m1 and the cards' draft ids
static int two_card(const float* m0, const float* m1, const std::vector<int>& d0, const std::vector<int>& d1, int t, float& p) {
    const float v0 = m0[3 * t], v1 = m1[3 * t];
    int i0, i1;
    std::memcpy(&i0, &m0[3 * t + 1], 4);
    std::memcpy(&i1, &m1[3 * t + 1], 4);
    const float m = std::max(v0, v1);   // 1 / sum_c S_c exp(v_c - max)
    p = 1.f / (m0[3 * t + 2] * std::exp(v0 - m) + m1[3 * t + 2] * std::exp(v1 - m));
    return v1 > v0 ? d1[i1] : d0[i0];
}

// nc cards' h_mam rows: value, index bits, S
struct Rows {
    int nc, T;
    std::vector<std::vector<float>> mam;
    std::vector<std::vector<int>> dids;
    const float* ptr[NCMAX];
    Rows(int nc_, int T_, int nd) : nc(nc_), T(T_), mam((size_t) nc_, std::vector<float>((size_t) 3 * T_)), dids((size_t) nc_) {
        for (int c = 0; c < nc; ++c) {
            for (int i = 0; i < nd; ++i) dids[(size_t) c].push_back(c * 100000 + i * 7 + 3);
            ptr[c] = mam[(size_t) c].data();
        }
    }
    void set(int c, int t, float v, int i, float s) {
        mam[(size_t) c][3 * t] = v, mam[(size_t) c][3 * t + 1] = ibits(i), mam[(size_t) c][3 * t + 2] = s;
    }
    int draft(int t, float& p) const {   // the engine's draft_of over draft_merge
        const Draft d = draft_merge(nc, ptr, t);
        p = d.p;
        return dids[(size_t) d.card][(size_t) d.idx];
    }
};

static const int ND = 64;
static float pick_v(std::mt19937& r, int mode) {
    std::uniform_real_distribution<float> u(-30.f, 30.f);
    switch (mode) {
    case 0: return u(r);
    case 1: return std::round(u(r) * 0.25f);   // many ties
    case 2: return (r() & 7) == 0 ? NaN : u(r);
    case 3: return (r() & 7) == 0 ? ((r() & 1) ? INF : -INF) : u(r);
    case 4: return (r() & 3) == 0 ? std::numeric_limits<float>::denorm_min() * (float) (r() & 15) : u(r) * 1e-3f;
    default: return (r() & 1) ? 0.f : -0.f;   // signed zeros: equal values, different bits
    }
}
static float pick_s(std::mt19937& r) {
    std::uniform_real_distribution<float> u(1.f, 5000.f);
    return (r() & 15) == 0 ? 1.f : u(r);
}

// two cards: draft_merge's draft and probability bit for bit as the two-card expressions, over every value class
static void golden_two() {
    const int r0 = runs, f0 = fails;
    std::mt19937 r(46);
    for (int mode = 0; mode < 6; ++mode)
        for (int rep = 0; rep < 2000; ++rep) {
            Rows R(2, 1, ND);
            for (int c = 0; c < 2; ++c) R.set(c, 0, pick_v(r, mode), (int) (r() % ND), pick_s(r));
            float pa, pb;
            const int a = R.draft(0, pa);
            const int b = two_card(R.ptr[0], R.ptr[1], R.dids[0], R.dids[1], 0, pb);
            expect(a == b && bits(pa) == bits(pb), "N=2 mode " + std::to_string(mode) + " rep " + std::to_string(rep));
        }
    // the cases by hand: a tie (card 0), card 1 larger, a NaN on either card, both infinite
    const float cases[][2] = {{1.f, 1.f}, {1.f, 2.f}, {2.f, 1.f}, {NaN, 2.f}, {2.f, NaN}, {INF, INF}, {-INF, -INF}, {0.f, -0.f}, {-0.f, 0.f}};
    for (const auto& cs : cases)
        for (int t = 0; t < 4; ++t) {
            Rows R(2, 4, ND);
            for (int u = 0; u < 4; ++u) R.set(0, u, cs[0], u + 1, 2.5f), R.set(1, u, cs[1], u + 5, 3.25f);
            float pa, pb;
            const int a = R.draft(t, pa);
            const int b = two_card(R.ptr[0], R.ptr[1], R.dids[0], R.dids[1], t, pb);
            expect(a == b && bits(pa) == bits(pb), "N=2 case " + std::to_string(cs[0]) + "," + std::to_string(cs[1]) + " row " + std::to_string(t));
        }
    group("draft merge, two cards: the two-card expressions' bits", r0, f0);
}

// three and four cards: the draft is the first card of the largest value (ties and NaNs to the lowest card, a NaN on card 0 keeps
// card 0), the probability 1 / (((S0 e0 + S1 e1) + S2 e2) + S3 e3) with m = max(max(max(v0, v1), v2), v3)
static void cards_n() {
    const int r0 = runs, f0 = fails;
    std::mt19937 r(3);
    for (int nc = 3; nc <= NCMAX; ++nc)
        for (int mode = 0; mode < 6; ++mode)
            for (int rep = 0; rep < 1000; ++rep) {
                Rows R(nc, 1, ND);
                for (int c = 0; c < nc; ++c) R.set(c, 0, pick_v(r, mode), (int) (r() % ND), pick_s(r));
                float v[NCMAX], s[NCMAX];
                int ix[NCMAX];
                for (int c = 0; c < nc; ++c) v[c] = R.mam[(size_t) c][0], s[c] = R.mam[(size_t) c][2], std::memcpy(&ix[c], &R.mam[(size_t) c][1], 4);
                int b = 0;
                for (int c = 1; c < nc; ++c)
                    if (v[c] > v[b]) b = c;
                float m = v[0];
                for (int c = 1; c < nc; ++c) m = std::max(m, v[c]);
                float sum = s[0] * std::exp(v[0] - m);
                for (int c = 1; c < nc; ++c) sum = sum + s[c] * std::exp(v[c] - m);
                float p;
                const int d = R.draft(0, p);
                const std::string nm = "N=" + std::to_string(nc) + " mode " + std::to_string(mode) + " rep " + std::to_string(rep);
                expect(d == R.dids[(size_t) b][(size_t) ix[b]], nm + ": the draft");
                expect(bits(p) == bits(1.f / sum), nm + ": the probability");
            }
    // by hand: every tie goes to card 0, a later strictly larger card wins, a NaN on card 0 keeps it, a NaN elsewhere is passed over
    for (int nc = 3; nc <= NCMAX; ++nc) {
        const std::string n = "N=" + std::to_string(nc);
        auto card_of = [&](std::vector<float> vs) {
            Rows R(nc, 1, ND);
            for (int c = 0; c < nc; ++c) R.set(c, 0, vs[(size_t) c], c, 1.f);
            const Draft d = draft_merge(nc, R.ptr, 0);
            return d.card;
        };
        std::vector<float> tie((size_t) nc, 4.f), late((size_t) nc, 1.f), mid((size_t) nc, 1.f), nan0((size_t) nc, 5.f), nan1((size_t) nc, 1.f);
        late[(size_t) nc - 1] = 2.f;
        mid[1] = 3.f, mid[(size_t) nc - 1] = 3.f;
        nan0[0] = NaN;
        nan1[1] = NaN, nan1[2] = 2.f;
        expect(card_of(tie) == 0, n + ": a tie of every card: card 0");
        expect(card_of(late) == nc - 1, n + ": the last card strictly larger: it");
        expect(card_of(mid) == 1, n + ": cards 1 and last tie for the largest: card 1");
        expect(card_of(nan0) == 0, n + ": a NaN on card 0: card 0");
        expect(card_of(nan1) == 2, n + ": a NaN on card 1: passed over");
        // equal values and S: the probability is 1 / (nc S), the sum in card order
        Rows R(nc, 1, ND);
        for (int c = 0; c < nc; ++c) R.set(c, 0, 7.f, c, 10.f);
        expect(draft_merge(nc, R.ptr, 0).p == 1.f / (10.f * nc), n + ": equal rows: 1 / (nc S)");
    }
    // the sum is in card order, not any other: S values whose float sum depends on the order
    {
        Rows R(3, 1, ND);
        R.set(0, 0, 0.f, 0, 1e8f), R.set(1, 0, 0.f, 1, 3.f), R.set(2, 0, 0.f, 2, 3.f);   // (1e8 + 3) + 3 = 1e8, 1e8 + (3 + 3) = 1e8 + 8
        expect(bits(draft_merge(3, R.ptr, 0).p) == bits(1.f / ((1e8f + 3.f) + 3.f)), "N=3: (S0 + S1) + S2");
        expect(bits(1.f / ((1e8f + 3.f) + 3.f)) != bits(1.f / (1e8f + (3.f + 3.f))), "N=3: the order test case tells the orders apart");
    }
    // rows: row t reads only row t's three floats
    for (int nc = 2; nc <= NCMAX; ++nc) {
        Rows R(nc, 16, ND);
        for (int t = 0; t < 16; ++t)
            for (int c = 0; c < nc; ++c) R.set(c, t, (float) ((t + c) % nc), (t * 3 + c) % ND, 1.f + t);
        for (int t = 0; t < 16; ++t) {
            float p;
            const int d = R.draft(t, p);
            const int b = (nc - 1 - t % nc + nc) % nc;   // the card whose (t + c) % nc is nc - 1
            expect(d == R.dids[(size_t) b][(size_t) ((t * 3 + b) % ND)], "N=" + std::to_string(nc) + " row " + std::to_string(t) + ": its card's draft");
        }
    }
    group("draft merge, three and four cards: card order", r0, f0);
}

// Q4E_XT: two cards as the engine's two-card loop (bits of every sum); more cards: the means, the least wait and the spread
static void xt() {
    const int r0 = runs, f0 = fails;
    std::mt19937 r(8192);
    const double us = 1e3 / 1328500;   // 1328.5 MHz in kHz
    for (int rep = 0; rep < 50; ++rep) {
        std::vector<long long> a((size_t) 8192 * 3), b(a.size());
        for (size_t i = 0; i < a.size(); ++i) a[i] = (long long) (r() % 100000), b[i] = (long long) (r() % 100000);
        for (int x = 0; x < 8192; x += 37) a[(size_t) x * 3 + 2] = 0;   // exchanges card 0 did not stamp
        for (int x = 5; x < 8192; x += 41) b[(size_t) x * 3 + 2] = 0;
        double put = 0, w0 = 0, w1 = 0, wmin = 0, wdiff = 0, tot = 0;
        int cnt = 0;
        for (int x = 0; x < 8192; ++x) {
            if (!a[x * 3 + 2] || !b[x * 3 + 2]) continue;
            put += (a[x * 3] + b[x * 3]) * 0.5 * us;
            w0 += a[x * 3 + 1] * us, w1 += b[x * 3 + 1] * us;
            wmin += std::min(a[x * 3 + 1], b[x * 3 + 1]) * us;
            wdiff += std::abs(a[x * 3 + 1] - b[x * 3 + 1]) * us;
            tot += (a[x * 3 + 2] + b[x * 3 + 2]) * 0.5 * us;
            ++cnt;
        }
        const long long* st[NCMAX] = {a.data(), b.data()};
        XtSum s;
        for (int x = 0; x < 8192; ++x) xt_add(s, 2, st, x, us);
        expect(s.cnt == cnt && bits(s.put) == bits(put) && bits(s.w[0]) == bits(w0) && bits(s.w[1]) == bits(w1) && bits(s.wmin) == bits(wmin) &&
                   bits(s.wdiff) == bits(wdiff) && bits(s.tot) == bits(tot),
               "N=2 rep " + std::to_string(rep) + ": the two-card sums' bits");
    }
    for (int nc = 3; nc <= NCMAX; ++nc) {
        std::vector<std::vector<long long>> v((size_t) nc, std::vector<long long>(3 * 4));
        const long long* st[NCMAX];
        for (int c = 0; c < nc; ++c) {
            for (int x = 0; x < 4; ++x) v[(size_t) c][(size_t) x * 3] = 10 * (c + 1), v[(size_t) c][(size_t) x * 3 + 1] = 100 + 7 * c, v[(size_t) c][(size_t) x * 3 + 2] = 1000 * (c + 1);
            st[c] = v[(size_t) c].data();
        }
        v[(size_t) nc - 1][3 * 2 + 2] = 0;   // exchange 2: the last card did not stamp it
        XtSum s;
        for (int x = 0; x < 4; ++x) xt_add(s, nc, st, x, 1.0);
        const std::string n = "N=" + std::to_string(nc);
        double put = 0, tot = 0;
        for (int c = 0; c < nc; ++c) put += 10 * (c + 1), tot += 1000 * (c + 1);
        expect(s.cnt == 3, n + ": an exchange a card did not stamp is left out");
        expect(s.put == 3 * put / nc && s.tot == 3 * tot / nc, n + ": put and kernel the mean over the cards");
        bool w = true;
        for (int c = 0; c < nc; ++c) w &= s.w[c] == 3.0 * (100 + 7 * c);
        expect(w, n + ": each card's own wait");
        expect(s.wmin == 300 && s.wdiff == 3.0 * 7 * (nc - 1), n + ": the least wait, the largest less the least");
    }
    group("Q4E_XT summary: two cards' bits, N cards", r0, f0);
}

// the graphs' stamp: the same topology exactly for the same cards and legs; the exchange's kernel arguments (captured by value)
static void graphs() {
    const int r0 = runs, f0 = fails;
    const char* L[] = {"host", "p2p", "p2p:0-1", "p2p:1-2", "p2p:0-1,2-3", "p2p:0-2", "p2p:0-1,1-2,0-2"};
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* a : L)
            for (const char* b : L) {
                std::string e;
                Topo ta, tb;
                if (!parse_legs(a, nc, ta, e) || !parse_legs(b, nc, tb, e)) continue;
                bool eq = true;
                for (int x = 0; x < nc; ++x)
                    for (int y = 0; y < nc; ++y) eq &= ta.leg_p2p(x, y) == tb.leg_p2p(x, y);
                expect(ta.same(tb) == eq && tb.same(ta) == eq, "N=" + std::to_string(nc) + " " + a + " vs " + b);
            }
    expect(legs("p2p", 3).same(legs("p2p:0-1,1-2,0-2", 3)), "N=3: p2p is every leg named");
    expect(legs("p2p", 2).same(legs("p2p:0-1", 2)), "N=2: p2p is leg 0-1");
    expect(!legs("host", 2).same(legs("host", 3)), "the card count differs: not the same");
    expect(!legs("p2p", 2).same(legs("p2p", 3)), "p2p over 2 and 3 cards: not the same");
    expect(legs("host", 2).same(legs(nullptr, 2)), "unset is host");
    // a downgraded leg (CanAccessPeer no) is another topology than the one named
    {
        Topo t = legs("p2p", 3);
        t.p2p[1][2] = t.p2p[2][1] = false;
        expect(!t.same(legs("p2p", 3)) && t.same(legs("p2p:0-1,0-2", 3)), "N=3: a downgraded leg");
    }
    expect(std::is_trivially_copyable<XPut>::value && std::is_trivially_copyable<XGet>::value && std::is_trivially_copyable<XPut8>::value &&
               std::is_trivially_copyable<XGet8>::value,
           "the exchange's kernel arguments copy as bytes (a graph keeps them)");
    expect(sizeof(XPut) + sizeof(XGet) + sizeof(XPut8) + sizeof(XGet8) <= 4096 - 256, "the exchange's arguments within a kernel's 4 KB");
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* l : L) {
            std::string e;
            Topo t;
            if (!parse_legs(l, nc, t, e)) continue;
            for (int c = 0; c < nc; ++c) {
                const CardPlan p = plan(t, c, 4096, 8192);
                expect(p.nput >= 1 && p.nput <= NCMAX - 1, "N=" + std::to_string(nc) + " " + l + " card " + std::to_string(c) + ": puts fit XPut");
            }
        }
    group("graphs: the topology stamp, the captured arguments' shape", r0, f0);
}

int main() {
    golden_two();
    cards_n();
    xt();
    graphs();
    std::printf("%s: %d of %d checks\n", fails ? "FAIL" : "ok", runs - fails, runs);
    return fails ? 1 : 0;
}
