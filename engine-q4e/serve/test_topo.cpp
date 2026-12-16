// test_topo.cpp: the exchange's topology and card-order rules (src/q4e_topo.hpp) on the CPU, no CUDA. Run by serve/test_topo.sh.
#include "q4e_topo.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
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
static void group(const char* name, int r0, int f0) { std::printf("%s %-58s %d checks\n", fails == f0 ? "ok  " : "FAIL", name, runs - r0); }
static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static Topo legs(const char* s, int nc) {
    Topo t;
    std::string e;
    if (!parse_legs(s, nc, t, e)) std::printf("parse %s: %s\n", s, e.c_str());
    return t;
}
// the engine's slot sizes: XR (4) x TMAX (16) x N (2048) floats, the same in 8-byte words
static const size_t SB = (size_t) 4 * 16 * 2048 * 4, S8 = (size_t) 4 * 16 * 2048 * 8;
static const size_t SBS[] = {SB, 64, 4096, 1000};

// N = 2 through the new math gives the pointers setup_exchange made for the pair: host x_slot dp + c sb, x_flag dp + 2 sb + 128 c,
// r_slot dp + (1-c) sb, r_flag dp + 2 sb + 128 (1-c), block 2 sb + 256, words dp8 + c s8 / (1-c) s8; card to card x_slot rs[1-c],
// x_flag rf[1-c], x_slot8 r8[1-c], r_* rs[c] / rf[c] / r8[c] (offset 0), rs sb, rf 128 bytes
static void golden_n2() {
    const int r0 = runs, f0 = fails;
    const Topo h = legs(nullptr, 2), p = legs("p2p", 2);
    for (size_t sb : SBS) {
        const size_t s8 = 2 * sb;
        expect(host_bytes(2, sb) == 2 * sb + 256, "N=2 host block 2 sb + 256");
        expect(host8_bytes(2, s8) == 2 * s8, "N=2 host words 2 s8");
        expect(recv_bytes(2, sb) == sb && recv_flag_bytes(2) == 128, "N=2 p2p rs sb, rf 128");
        for (int c = 0; c < 2; ++c) {
            const CardPlan a = plan(h, c, sb, s8);
            expect(a.nput == 1, "N=2 host one put");
            expect(a.put[0] == Ref{-1, c * sb}, "N=2 host x_slot = dp + c sb");
            expect(a.putf[0] == Ref{-1, 2 * sb + 128 * c}, "N=2 host x_flag = dp + 2 sb + 128 c");
            expect(a.put8[0] == Ref{-1, c * s8}, "N=2 host x_slot8 = dp8 + c s8");
            expect(a.get[1 - c] == Ref{-1, (1 - c) * sb}, "N=2 host r_slot = dp + (1-c) sb");
            expect(a.getf[1 - c] == Ref{-1, 2 * sb + 128 * (1 - c)}, "N=2 host r_flag = dp + 2 sb + 128 (1-c)");
            expect(a.get8[1 - c] == Ref{-1, (1 - c) * s8}, "N=2 host r_slot8 = dp8 + (1-c) s8");
            const CardPlan b = plan(p, c, sb, s8);
            expect(b.nput == 1, "N=2 p2p one put");
            expect(b.put[0] == Ref{1 - c, 0} && b.putf[0] == Ref{1 - c, 0} && b.put8[0] == Ref{1 - c, 0}, "N=2 p2p x_* = rs/rf/r8[1-c]");
            expect(b.get[1 - c] == Ref{c, 0} && b.getf[1 - c] == Ref{c, 0} && b.get8[1 - c] == Ref{c, 0}, "N=2 p2p r_* = rs/rf/r8[c]");
        }
    }
    expect(SB == 524288 && S8 == 1048576, "engine slot sizes");
    group("golden N=2 pointers (host + p2p, 4 slot sizes)", r0, f0);
}

// every get of card c from card j is exactly one of card j's puts (slot, flag and words alike); all puts of all cards are disjoint
// and inside their regions; the flags sit past the slots, 128 bytes apart
static void structure(const Topo& t, const char* name) {
    const int r0 = runs, f0 = fails, nc = t.nc;
    struct Reg { int card; size_t off, n; };
    std::vector<Reg> slots, flags, words;
    for (int c = 0; c < nc; ++c) {
        const CardPlan p = plan(t, c, SB, S8);
        int want = t.any_host(c) ? 1 : 0;
        for (int j = 0; j < nc; ++j) want += t.leg_p2p(c, j);
        expect(p.nput == want, std::string(name) + ": puts = host? + p2p peers");
        for (int d = 0; d < p.nput; ++d) {
            slots.push_back({p.put[d].card, p.put[d].off, SB});
            flags.push_back({p.putf[d].card, p.putf[d].off, 128});
            words.push_back({p.put8[d].card, p.put8[d].off, S8});
            const Ref& s = p.put[d];
            if (s.card < 0) {
                expect(s.off + SB <= (size_t) nc * SB && p.putf[d].off >= (size_t) nc * SB &&
                           p.putf[d].off + 128 <= host_bytes(nc, SB) && p.put8[d].off + S8 <= host8_bytes(nc, S8),
                       std::string(name) + ": host put inside the block");
            } else {
                expect(s.card != c && s.off + SB <= recv_bytes(nc, SB) && p.putf[d].off + 128 <= recv_flag_bytes(nc) &&
                           p.put8[d].off + S8 <= (size_t) (nc - 1) * S8,
                       std::string(name) + ": p2p put inside the peer's region");
            }
        }
        for (int j = 0; j < nc; ++j) {
            if (j == c) continue;
            const CardPlan q = plan(t, j, SB, S8);
            int hit = 0;
            for (int d = 0; d < q.nput; ++d)
                hit += q.put[d] == p.get[j] && q.putf[d] == p.getf[j] && q.put8[d] == p.get8[j];
            expect(hit == 1, std::string(name) + ": card " + std::to_string(c) + " reads card " + std::to_string(j) + "'s put");
            expect(t.leg_p2p(c, j) ? p.get[j].card == c : p.get[j].card == -1, std::string(name) + ": p2p reads stay local");
        }
    }
    auto disjoint = [&](const std::vector<Reg>& v, const char* what) {
        bool ok = true;
        for (size_t a = 0; a < v.size(); ++a)
            for (size_t b = a + 1; b < v.size(); ++b)
                if (v[a].card == v[b].card && v[a].off < v[b].off + v[b].n && v[b].off < v[a].off + v[a].n) ok = false;
        expect(ok, std::string(name) + ": " + what + " disjoint");
    };
    disjoint(slots, "slots"), disjoint(flags, "flags"), disjoint(words, "words");
    group(name, r0, f0);
}

static void layout_n34() {
    const int r0 = runs, f0 = fails;
    for (int nc = 3; nc <= 4; ++nc) {
        expect(host_bytes(nc, SB) == nc * SB + 128 * nc, "host block N sb + 128 N");
        for (int c = 0; c < nc; ++c) {
            const CardPlan p = plan(legs("host", nc), c, SB, S8);
            expect(p.nput == 1 && p.put[0] == Ref{-1, c * SB} && p.putf[0] == Ref{-1, nc * SB + 128 * c}, "x_slot dp + c sb, x_flag dp + N sb + 128 c");
            for (int j = 0; j < nc; ++j)
                if (j != c) expect(p.get[j] == Ref{-1, j * SB} && p.getf[j] == Ref{-1, nc * SB + 128 * j}, "source j at dp + j sb (stride sb)");
            const CardPlan q = plan(legs("p2p", nc), c, SB, S8);
            expect(q.nput == nc - 1, "all p2p: N-1 pushes");
            for (int j = 0, r = 0; j < nc; ++j)
                if (j != c) expect(q.get[j] == Ref{c, (size_t) r++ * SB}, "p2p source j at rank (card order without c)");
        }
    }
    expect(recv_rank(0, 1) == 0 && recv_rank(0, 2) == 1 && recv_rank(1, 0) == 0 && recv_rank(1, 2) == 1 && recv_rank(2, 0) == 0 &&
               recv_rank(2, 1) == 1 && recv_rank(3, 2) == 2,
           "recv_rank");
    const Topo m = legs("p2p:0-1", 3);   // edouble: the NVLink pair card to card, GPU2 through host memory
    const CardPlan p0 = plan(m, 0, SB, S8), p2 = plan(m, 2, SB, S8);
    expect(p0.nput == 2 && p0.put[0].card == -1 && p0.put[1] == Ref{1, 0}, "mixed: card 0 publishes to host, pushes to card 1");
    expect(p0.get[1] == Ref{0, 0} && p0.get[2] == Ref{-1, 2 * SB}, "mixed: card 0 reads 1 locally, 2 from host");
    expect(p2.nput == 1 && p2.put[0] == Ref{-1, 2 * SB}, "mixed: card 2 publishes only to host");
    expect(!m.all_p2p() && legs("p2p", 3).all_p2p() && !legs(nullptr, 2).all_p2p() && legs("p2p:0-1", 2).all_p2p(), "all_p2p");
    expect(m.some_p2p() && !legs("host", 3).some_p2p() && legs("p2p:1-2", 3).some_p2p(), "some_p2p");
    group("N=3/N=4 slot/flag/rank math + mixed legs", r0, f0);
}

static void parsing() {
    const int r0 = runs, f0 = fails;
    Topo t;
    std::string e;
    expect(parse_legs(nullptr, 2, t, e) && !t.leg_p2p(0, 1), "unset: host (no p2p by default)");
    expect(parse_legs("", 3, t, e) && !t.any_p2p(0), "empty: host");
    expect(parse_legs("host", 4, t, e) && !t.any_p2p(3), "host");
    expect(parse_legs("p2p", 3, t, e) && t.leg_p2p(0, 2) && t.leg_p2p(2, 1) && !t.leg_p2p(1, 1), "p2p: every leg");
    expect(parse_legs("p2p:0-1,1-2", 3, t, e) && t.leg_p2p(1, 0) && t.leg_p2p(2, 1) && !t.leg_p2p(0, 2), "p2p:0-1,1-2");
    for (const char* bad : {"p2p:", "p2p:0-0", "p2p:0-3", "p2p:0-1x", "p2p:-1", "p2p:0-", "p2p:0-1,", "nvlink", "P2P", "p2p:a-b"}) {
        e.clear();
        expect(!parse_legs(bad, 3, t, e) && e.find("Q4E_XCHG") != std::string::npos, std::string("rejected: ") + bad);
    }
    group("Q4E_XCHG leg parsing (host default, p2p opt-in)", r0, f0);
}

// the sum as each card's kernel makes it: card_sum with its own partial at its index, and the sequential card_acc form the
// 8-byte-word kernels use
static float card_view(const float* p, int nc, int c) { return card_sum(nc, [&](int j) { return j == c ? p[c] : p[j]; }); }
static float acc_view(const float* p, int nc) {
    float a = 0.f;
    for (int j = 0; j < nc; ++j) a = card_acc(j, a, p[j]);
    return a;
}
static void sums() {
    const int r0 = runs, f0 = fails;
    std::mt19937 rng(46);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::uniform_int_distribution<int> ex(-30, 30);
    const float sp[] = {0.f, -0.f, 1e-38f, -1e-45f, 3.4e38f, -3.4e38f, std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    bool n2 = true, same = true, seq = true, order = true;
    int nonassoc = 0;
    for (int it = 0; it < 200000; ++it) {
        float p[NCMAX];
        for (float& x : p) x = it < 81 * 9 ? sp[(it / 9 + (&x - p) * 7) % 9] : std::ldexp(u(rng), ex(rng));
        for (int c = 0; c < 2; ++c) {   // the pair's kernels: c == 0 ? mine + theirs : theirs + mine
            const float mine = p[c], theirs = p[1 - c], old = c == 0 ? mine + theirs : theirs + mine;
            n2 &= bits(old) == bits(card_view(p, 2, c)) && bits(old) == bits(acc_view(p, 2));
        }
        for (int nc = 2; nc <= NCMAX; ++nc) {
            const uint32_t b0 = bits(card_view(p, nc, 0));
            for (int c = 1; c < nc; ++c) same &= bits(card_view(p, nc, c)) == b0;
            seq &= bits(acc_view(p, nc)) == b0;
        }
        const float left = (p[0] + p[1]) + p[2], right = p[0] + (p[1] + p[2]);
        order &= bits(card_view(p, 3, 2)) == bits(left);
        nonassoc += bits(left) != bits(right) && left == left;
    }
    expect(n2, "N=2: card_sum and card_acc == c == 0 ? mine + theirs : theirs + mine (bits)");
    expect(same, "N=2..4: every card's view gives the same bits");
    expect(seq, "N=2..4: card_acc (8-byte-word kernels) == card_sum");
    expect(order, "N=3: (p0 + p1) + p2");
    expect(nonassoc > 0, "N=3: the other grouping differs somewhere (order matters)");
    std::printf("     (%d of 200000 triples where p0 + (p1 + p2) differs)\n", nonassoc);
    group("card-order sum bit order (200000 random + special values)", r0, f0);
}

static void argmax() {
    const int r0 = runs, f0 = fails;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> small(0, 3);
    bool n2 = true;
    for (int it = 0; it < 100000; ++it) {
        const float v[2] = {it % 97 == 0 ? nan : (float) small(rng), it % 89 == 0 ? nan : (float) small(rng)};
        n2 &= card_argmax(2, [&](int j) { return v[j]; }) == (v[1] > v[0] ? 1 : 0);
    }
    expect(n2, "N=2 == v1 > v0 ? 1 : 0 (ties, NaNs)");
    auto am = [](std::vector<float> v) { return card_argmax((int) v.size(), [&](int j) { return v[(size_t) j]; }); };
    expect(am({5, 5, 5}) == 0 && am({1, 5, 5}) == 1 && am({1, 2, 5, 5}) == 2 && am({1, 2, 3}) == 2 && am({3, 2, 1, 0}) == 0, "ties to the lowest card");
    expect(am({nan, 3, 4}) == 0 && am({1, nan, 4}) == 2 && am({1, nan, 0}) == 0 && am({-INFINITY, -INFINITY, -INFINITY}) == 0, "NaN / -inf");
    group("argmax merge: strict > from card 0, ties to the lowest card", r0, f0);
}

int main() {
    golden_n2();
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* l : {"host", "p2p", "p2p:0-1", "p2p:1-2", "p2p:0-1,2-3"}) {
            Topo t;
            std::string e;
            if (!parse_legs(l, nc, t, e)) continue;   // legs past nc
            structure(t, (std::string("N=") + std::to_string(nc) + " " + l + ": puts/gets/disjoint").c_str());
        }
    layout_n34();
    parsing();
    sums();
    argmax();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
