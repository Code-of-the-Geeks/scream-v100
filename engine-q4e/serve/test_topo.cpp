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

// the pair probe as the engine fills it (q4e.cu probe_pair): bus ids as CUDA writes them on the cards, as NVML on the far ends
static void set_bus(char* d, const char* s) { std::snprintf(d, BUS_LEN, "%s", s); }
static Side side(const char* bus, int nlinks, const char* far, int nvl = 6) {
    Side s;
    set_bus(s.bus, bus);
    s.handle = RC_OK;
    for (int l = 0; l < NVL_MAX; ++l) {
        LinkRead& r = s.l[l];
        if (l >= nvl) {
            r.state = RC_ABSENT;   // past the card's links: NVML_ERROR_INVALID_ARGUMENT
            continue;
        }
        r.state = RC_OK;
        r.active = l < nlinks;
        if (r.active) {
            r.remote = RC_OK;
            set_bus(r.bus, far);
        }
    }
    return s;
}
static Side pcie_only(const char* bus) {   // a card without NVLink: every link NVML_ERROR_NOT_SUPPORTED
    Side s;
    set_bus(s.bus, bus);
    s.handle = RC_OK;
    for (LinkRead& r : s.l) r.state = RC_ABSENT;
    return s;
}
static std::string nvml_bus(const char* cuda) { return std::string("0000") + cuda; }   // 0000:04:00.0 -> 00000000:04:00.0
static PairProbe pair(Side a, Side b, Anc anc) {
    PairProbe p;
    p.nvml = true;
    p.a = a;
    p.b = b;
    p.anc = anc;
    return p;
}
// what pick_legs makes of Q4E_XCHG (env, nullptr = unset) for nc cards over the pair's link: 'p' every leg card to card, 'h' every
// leg through host memory, 'm' mixed, 'e' an error
static char pick(const char* env, int nc, Link l, bool* autod = nullptr) {
    Topo t;
    std::string e;
    bool a = false;
    if (!pick_legs(env, nc, l, t, a, e)) return e.find("Q4E_XCHG") != std::string::npos ? 'e' : '?';
    if (autod) *autod = a;
    return t.all_p2p() ? 'p' : t.some_p2p() ? 'm' : 'h';
}

// edouble (the 12-16 pair-exchange probe): GPU0-GPU1 an NVLink bridge (NV6), GPU1-GPU2 PHB (p2p faults), GPU0-GPU2 SYS. The bus
// ids are illustrative (the classes and the outcome are the record); a topology change shows here first
static const char* const EB[3] = {"0000:04:00.0", "0000:05:00.0", "0000:84:00.0"};
static PairProbe edouble(int a, int b) {
    const bool nv = (a == 0 && b == 1) || (a == 1 && b == 0);
    const std::string fa = nvml_bus(EB[b]), fb = nvml_bus(EB[a]);
    // GPU0 and GPU1 carry the bridge's links; GPU2 has none
    auto mk = [&](int c, const std::string& far) { return c == 2 ? pcie_only(EB[c]) : side(EB[c], nv ? 6 : 0, far.c_str()); };
    const bool sys = a == 2 ? b == 0 : b == 2 && a == 0;
    return pair(mk(a, fa), mk(b, fb), nv ? ANC_PHB : sys ? ANC_SYS : ANC_PHB);
}

static void auto_xchg() {
    const int r0 = runs, f0 = fails;
    // the edouble pairs, both card orders
    for (int o = 0; o < 2; ++o) {
        const int x = o ? 1 : 0, y = o ? 0 : 1;
        expect(classify(edouble(x, y)) == LINK_NVLINK, "edouble GPU0-GPU1: NVLink");
        expect(pick(nullptr, 2, classify(edouble(x, y))) == 'p', "edouble GPU0-GPU1, N=2, unset: p2p");
        const int p = o ? 2 : 1, q = o ? 1 : 2;
        expect(classify(edouble(p, q)) == LINK_PHB, "edouble GPU1-GPU2: PHB");
        expect(pick(nullptr, 2, classify(edouble(p, q))) == 'h', "edouble GPU1-GPU2, N=2, unset: host");
        const int u = o ? 2 : 0, v = o ? 0 : 2;
        expect(classify(edouble(u, v)) == LINK_SYS, "edouble GPU0-GPU2: SYS");
        expect(pick(nullptr, 2, classify(edouble(u, v))) == 'h', "edouble GPU0-GPU2, N=2, unset: host");
    }
    int nab = -1, nba = -1;
    classify(edouble(0, 1), &nab, &nba);
    expect(nab == 6 && nba == 6, "edouble GPU0-GPU1: 6 links each way");
    // three cards: host whatever the pair (no auto card to card at N >= 3)
    for (Link l : {LINK_NVLINK, LINK_PHB, LINK_SYS, LINK_UNKNOWN}) {
        expect(pick(nullptr, 3, l) == 'h', std::string("edouble GPU0-GPU1-GPU2, unset: host over ") + link_name(l));
        expect(pick(nullptr, 4, l) == 'h', std::string("N=4, unset: host over ") + link_name(l));
    }
    // the decision matrix: unset is auto, any set value (even "") goes through parse_legs unchanged
    bool a = false;
    expect(pick(nullptr, 2, LINK_NVLINK, &a) == 'p' && a, "NVLink, N=2, unset: p2p (auto)");
    for (Link l : {LINK_UNKNOWN, LINK_SWITCH, LINK_PHB, LINK_NODE, LINK_SYS}) {
        a = false;
        expect(pick(nullptr, 2, l, &a) == 'h' && a, std::string("N=2, unset over ") + link_name(l) + ": host (auto)");
    }
    for (Link l : {LINK_NVLINK, LINK_UNKNOWN, LINK_PHB, LINK_SYS}) {
        a = true;
        expect(pick("host", 2, l, &a) == 'h' && !a, std::string("Q4E_XCHG=host over ") + link_name(l) + ": host");
        expect(pick("", 2, l) == 'h', std::string("Q4E_XCHG= (empty) over ") + link_name(l) + ": host");
        expect(pick("p2p", 2, l, &a) == 'p' && !a, std::string("Q4E_XCHG=p2p over ") + link_name(l) + ": p2p (the operator's choice)");
        expect(pick("p2p", 3, l) == 'p' && pick("p2p:1-2", 3, l) == 'm', std::string("explicit p2p at N=3 over ") + link_name(l));
        for (const char* bad : {"nvlink", "P2P", "auto", "p2p:0-0", "p2p:"})
            expect(pick(bad, 2, l) == 'e', std::string("rejected: ") + bad + " over " + link_name(l));
    }
    for (Link l : {LINK_NVLINK, LINK_PHB, LINK_UNKNOWN}) {
        Topo t, u;
        std::string e1, e2;
        bool d = false;
        for (const char* v : {"host", "", "p2p", "p2p:0-1", "p2p:0-1,1-2", "bad", "p2p:9-1"}) {
            const bool r1 = pick_legs(v, 3, l, t, d, e1), r2 = parse_legs(v, 3, u, e2);
            expect(r1 == r2 && e1 == e2 && (!r1 || t.same(u)), std::string("explicit == parse_legs: ") + v);
        }
    }
    expect(pick_probes(nullptr, 2) && !pick_probes(nullptr, 3) && !pick_probes(nullptr, 4) && !pick_probes("p2p", 2) &&
               !pick_probes("host", 2) && !pick_probes("", 2),
           "the probe runs only for an unset Q4E_XCHG at N=2");

    // probe failures: every one gives UNKNOWN (host), never NVLINK
    const PairProbe good = edouble(0, 1);
    auto nv = [&](const PairProbe& p) { return classify(p) == LINK_NVLINK; };
    auto host = [&](const PairProbe& p, const char* what) {
        expect(classify(p) == LINK_UNKNOWN && pick(nullptr, 2, classify(p)) == 'h', std::string("probe: ") + what + " -> host");
    };
    expect(nv(good), "probe: the good pair is NVLink");
    {
        PairProbe p = good;
        p.nvml = false;
        host(p, "NVML unavailable");
    }
    host(PairProbe{}, "nothing read");
    for (int s = 0; s < 2; ++s) {
        const char* w = s ? " (card 1)" : " (card 0)";
        auto at = [&](PairProbe& p) -> Side& { return s ? p.b : p.a; };
        PairProbe p = good;
        at(p).handle = RC_ERR;
        host(p, (std::string("handle query fails") + w).c_str());
        p = good;
        at(p).handle = RC_ABSENT;
        host(p, (std::string("no handle") + w).c_str());
        for (int l : {0, 5, 6, NVL_MAX - 1}) {
            p = good;
            at(p).l[l].state = RC_ERR;
            host(p, (std::string("link state query fails, link ") + std::to_string(l) + w).c_str());
        }
        p = good;
        at(p).l[2].remote = RC_ERR;
        host(p, (std::string("far-end query fails") + w).c_str());
        p = good;
        at(p).l[2].remote = RC_ABSENT;
        host(p, (std::string("far end absent on an active link") + w).c_str());
        p = good;
        for (int l = 0; l < NVL_MAX; ++l) at(p).l[l] = LinkRead{};
        host(p, (std::string("links never read (partial data)") + w).c_str());
        p = good;
        for (int l = 3; l < NVL_MAX; ++l) at(p).l[l] = LinkRead{};
        host(p, (std::string("links read part way (partial data)") + w).c_str());
        p = good;
        for (int l = 0; l < 6; ++l) at(p).l[l].active = false;
        host(p, (std::string("one card sees the link, the other not") + w).c_str());
        p = good;
        for (int l = 0; l < 6; ++l) set_bus(at(p).l[l].bus, "00000000:84:00.0");
        host(p, (std::string("links to a third card only") + w).c_str());
        p = good;
        for (int l = 0; l < 6; ++l) set_bus(at(p).l[l].bus, "");
        host(p, (std::string("far end bus id empty") + w).c_str());
        p = good;
        for (int l = 0; l < 6; ++l) set_bus(at(p).l[l].bus, "garbage");
        host(p, (std::string("far end bus id garbage") + w).c_str());
        p = good;
        set_bus(at(p).bus, "");
        host(p, (std::string("own bus id missing") + w).c_str());
        p = good;
        set_bus(at(p).bus, "04:00");
        host(p, (std::string("own bus id malformed") + w).c_str());
    }
    {
        PairProbe p = good;   // one active link each way is enough evidence; the rest of the links absent or idle
        for (int l = 1; l < 6; ++l) p.a.l[l].active = p.b.l[l].active = false;
        expect(nv(p), "probe: one active link each way: NVLink");
        p = good;
        set_bus(p.b.bus, EB[0]);
        host(p, "both cards the same bus id");
        p = pair(side(EB[0], 6, nvml_bus(EB[0]).c_str()), side(EB[0], 6, nvml_bus(EB[0]).c_str()), ANC_PHB);
        host(p, "one card twice, its links to itself");
        p = good;   // links to the other card plus links elsewhere (an NVSwitch, a third card) still count the pair's
        set_bus(p.a.l[5].bus, "00000000:84:00.0");
        expect(nv(p), "probe: some links elsewhere, some to the peer: NVLink");
        p = good;   // an ancestor does not matter once both cards show the link
        p.anc = ANC_UNKNOWN;
        expect(nv(p), "probe: NVLink with no ancestor read");
        PairProbe q = edouble(1, 2);
        q.anc = ANC_UNKNOWN;
        host(q, "PCIe pair, ancestor query fails");
        q = edouble(1, 2);
        q.b.handle = RC_ERR;
        host(q, "PCIe pair, a handle fails");
    }
    // the bus ids: CUDA's 4-digit domain against NVML's 8-digit one, case, other functions
    expect(pci_same("0000:04:00.0", "00000000:04:00.0") && pci_same("0000:0a:00.0", "00000000:0A:00.0"), "pci: domain width, case");
    expect(!pci_same("0000:04:00.0", "0000:04:00.1") && !pci_same("0000:04:00.0", "0000:05:00.0") &&
               !pci_same("0001:04:00.0", "0000:04:00.0"),
           "pci: function, bus, domain differ");
    expect(!pci_ok("") && !pci_ok(nullptr) && !pci_ok("04:00.0") && !pci_ok("0000:04:00") && !pci_ok("0000:04:00.0 ") &&
               !pci_ok("0000::00.0") && !pci_ok("000000000:04:00.0") && !pci_same("", ""),
           "pci: malformed ids rejected");
    group("auto exchange: NVLink pair at N=2 p2p, anything else host", r0, f0);
}

// Q4E_FOLD: unset or "host" the fold over host legs too, "0" no fold, any other value the fold only with every leg card to card
static void fold_env() {
    const int r0 = runs, f0 = fails;
    expect(fold_host(nullptr) && fold_legs(nullptr, false) && fold_legs(nullptr, true) && !fold_off(nullptr),
           "Q4E_FOLD unset: the fold over host legs too");
    expect(fold_host("host") && fold_legs("host", false) && fold_legs("host", true) && !fold_off("host"),
           "Q4E_FOLD=host: the fold over host legs too");
    expect(!fold_host("0") && !fold_legs("0", false) && fold_off("0"), "Q4E_FOLD=0: no fold");
    for (const char* v : {"", "1", "p2p", "HOST", "host ", "00", "off"})
        expect(!fold_host(v) && !fold_off(v) && !fold_legs(v, false) && fold_legs(v, true),
               std::string("Q4E_FOLD=") + v + ": the fold only with every leg card to card");
    // the gate as the engine runs it: fold placed (fold_legs) and not switched off (fold_off)
    auto runs_fold = [](const char* v, bool all_p2p) { return fold_legs(v, all_p2p) && !fold_off(v); };
    expect(runs_fold(nullptr, false) && runs_fold(nullptr, true), "unset: the fold runs on host and card-to-card legs");
    expect(!runs_fold("0", false) && !runs_fold("0", true), "0: the fold never runs");
    expect(runs_fold("host", false) && runs_fold("host", true), "host: the fold runs on host and card-to-card legs");
    group("Q4E_FOLD: fold_host / fold_off / fold_legs", r0, f0);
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
    auto_xchg();
    sums();
    argmax();
    fold_env();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
