// test_rd.cpp: the chunked reader's moves and HCSPLIT ownership, k_pf_add's card-order sum and the fold's words and pick
// (src/q4e_topo.hpp, topo::rd and the fold helpers) on the CPU, no CUDA. Run by serve/test_rd.sh.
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
using namespace q4e::topo::rd;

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
static Topo legs(const char* s, int nc) {
    Topo t;
    std::string e;
    if (!parse_legs(s, nc, t, e)) std::printf("parse %s: %s\n", s, e.c_str());
    return t;
}
static const char* LEGS[] = {"host", "p2p", "p2p:0-1", "p2p:1-2", "p2p:0-1,2-3", "p2p:0-2"};
static const int TS[] = {64, 65, 127, 128, 1000, 1025, 2052, 4099};
static const int XR = 4, TMAX = 16;   // the engine's ring slots and window rows
static std::string nm(int nc, const char* l, const char* what) { return "N=" + std::to_string(nc) + " " + l + ": " + what; }

// Q4E_PF_HCSPLIT's rows at N=2 are the pair's: card 0 the first T / 2, card 1 the rest (own0 = c ? T/2 : 0, ownn = c ? T - T/2 : T/2)
static void golden_own() {
    const int r0 = runs, f0 = fails;
    bool ok = true;
    for (int T = 0; T <= 9000; ++T)
        for (int c = 0; c < 2; ++c) ok &= own0(2, c, T) == (c ? T / 2 : 0) && ownn(2, c, T) == (c ? T - T / 2 : T / 2);
    expect(ok, "N=2 own0 / ownn == the pair's (T 0..9000)");
    for (int nc = 2; nc <= NCMAX; ++nc) {
        bool part = true, even = true;
        for (int T = 0; T <= 9000; ++T) {
            int at = 0;
            for (int c = 0; c < nc; ++c) {
                part &= own0(nc, c, T) == at && ownn(nc, c, T) >= 0;
                even &= ownn(nc, c, T) == T / nc || ownn(nc, c, T) == T / nc + 1;
                at += ownn(nc, c, T);
            }
            part &= at == T;
        }
        expect(part, "N=" + std::to_string(nc) + ": the cards' rows partition 0..T in card order");
        expect(even, "N=" + std::to_string(nc) + ": shares T / N or T / N + 1");
    }
    expect(own0(3, 1, 128) == 42 && ownn(3, 1, 128) == 43 && own0(3, 2, 128) == 85 && ownn(3, 2, 128) == 43 && ownn(3, 0, 128) == 42,
           "N=3 T=128: 42 | 43 | 43");
    expect(own0(4, 3, 1025) == 768 && ownn(4, 3, 1025) == 257, "N=4 T=1025: card 3 768 + 257");
    group("HCSPLIT ownership: golden N=2, partition N=2..4", r0, f0);
}

// N = 2 through the plans gives the pair's copies: send b[c].recv <- b[1-c].part (T rows), send_own rows own(c), mix_own / res_own
// rows own(1-c), share_sel half h from card h to card 1-h; card to card with p2p, staged with host
static void golden_plans() {
    const int r0 = runs, f0 = fails;
    for (const char* l : {"host", "p2p"}) {
        const Topo t = legs(l, 2);
        const bool p2p = std::string(l) == "p2p";
        for (int T : TS) {
            const Plan a = plan(t, ALL, T), o = plan(t, OWN, T), w = plan(t, ROWS, T);
            bool ok = a.npull == 2 && o.npull == 2 && w.npull == 2;
            for (int i = 0; ok && i < 2; ++i) {
                const int c = i, x = 1 - c;
                const Pull &pa = a.pull[i], &po = o.pull[i], &pw = w.pull[i];
                ok &= pa.d == c && pa.s == x && pa.r0 == 0 && pa.n == T && pa.rank == 0 && pa.peer == p2p;
                ok &= po.d == c && po.s == x && po.r0 == (c ? T / 2 : 0) && po.n == (c ? T - T / 2 : T / 2) && po.rank == 0 && po.peer == p2p;
                ok &= pw.d == c && pw.s == x && pw.r0 == (x ? T / 2 : 0) && pw.n == (x ? T - T / 2 : T / 2) && pw.rank == -1 && pw.peer == p2p;
            }
            expect(ok, std::string("N=2 ") + l + ": send / send_own / mix_own pulls == the pair's");
            if (p2p) expect(a.npub == 0 && o.npub == 0 && w.npub == 0, "N=2 p2p: nothing staged");
            else {
                bool st = a.npub == 2 && o.npub == 2 && w.npub == 2;
                for (int s = 0; st && s < 2; ++s) {
                    st &= a.pub[s].s == s && a.pub[s].r0 == 0 && a.pub[s].n == T;
                    st &= o.pub[s].s == s && o.pub[s].r0 == own0(2, 1 - s, T) && o.pub[s].n == ownn(2, 1 - s, T);   // the other card's rows
                    st &= w.pub[s].s == s && w.pub[s].r0 == own0(2, s, T) && w.pub[s].n == ownn(2, s, T);           // its own rows
                }
                expect(st, "N=2 host: each card stages what the other pulls, once");
            }
            for (int h = 0; h < 2; ++h) {
                const Plan s = plan(t, SEL, T, h);
                expect(s.npull == 1 && s.pull[0].d == 1 - h && s.pull[0].s == h && s.pull[0].r0 == 0 && s.pull[0].n == T && s.pull[0].peer == p2p &&
                           s.npub == (p2p ? 0 : 1) && (p2p || (s.pub[0].s == h && s.pub[0].n == T)),
                       std::string("N=2 ") + l + ": share_sel half h from card h to card 1-h");
            }
        }
    }
    group("golden N=2 reader moves (host + p2p, 8 sizes)", r0, f0);
}

// every leg, kind and size: a host leg never goes card to card; every staged pull reads rows its source staged first; a source's
// stages are disjoint and each one is read; receive ranks are recv_rank; and after the moves every card holds what its next step reads
static void structure() {
    const int r0 = runs, f0 = fails;
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* l : LEGS) {
            Topo t;
            std::string e;
            if (!parse_legs(l, nc, t, e)) continue;
            bool peer = true, staged = true, disj = true, used = true, rank = true, cover = true;
            for (int T : TS)
                for (int k = ALL; k <= SEL; ++k)
                    for (int h = 0; h < (k == SEL ? 2 : 1); ++h) {
                        const Plan p = plan(t, (Kind) k, T, h);
                        for (int i = 0; i < p.npull; ++i) {
                            const Pull& q = p.pull[i];
                            peer &= q.peer == t.leg_p2p(q.d, q.s) && q.d != q.s;
                            rank &= (k == ALL || k == OWN) ? q.rank == recv_rank(q.d, q.s) && q.rank < nc - 1 : q.rank == -1;
                            if (q.peer) continue;
                            bool in = false;
                            for (int j = 0; j < p.npub; ++j)
                                in |= p.pub[j].s == q.s && p.pub[j].r0 <= q.r0 && q.r0 + q.n <= p.pub[j].r0 + p.pub[j].n;
                            staged &= in;
                        }
                        for (int a = 0; a < p.npub; ++a) {
                            bool rd = false;
                            for (int i = 0; i < p.npull; ++i) rd |= !p.pull[i].peer && p.pull[i].s == p.pub[a].s && p.pull[i].r0 < p.pub[a].r0 + p.pub[a].n &&
                                                                 p.pub[a].r0 < p.pull[i].r0 + p.pull[i].n;
                            used &= rd;
                            for (int b = a + 1; b < p.npub; ++b)
                                disj &= p.pub[a].s != p.pub[b].s || p.pub[a].r0 + p.pub[a].n <= p.pub[b].r0 || p.pub[b].r0 + p.pub[b].n <= p.pub[a].r0;
                        }
                        for (int d = 0; d < nc; ++d) {   // what card d holds after the moves
                            std::vector<int> got((size_t) nc * T, 0);   // [source][row]
                            for (int i = 0; i < p.npull; ++i)
                                if (p.pull[i].d == d)
                                    for (int r = p.pull[i].r0; r < p.pull[i].r0 + p.pull[i].n; ++r) ++got[(size_t) p.pull[i].s * T + r];
                            for (int s = 0; s < nc; ++s)
                                for (int r = 0; r < T; ++r) {
                                    int want = 0;
                                    if (s != d) {
                                        if (k == ALL) want = 1;
                                        else if (k == OWN) want = r >= own0(nc, d, T) && r < own0(nc, d, T) + ownn(nc, d, T);
                                        else if (k == ROWS) want = r >= own0(nc, s, T) && r < own0(nc, s, T) + ownn(nc, s, T);
                                        else want = sel_maker(s, h);
                                    }
                                    cover &= got[(size_t) s * T + r] == want;
                                }
                        }
                    }
            expect(peer, nm(nc, l, "card to card exactly on the p2p legs (host legs never peer)"));
            expect(staged, nm(nc, l, "every host-leg pull reads staged rows"));
            expect(disj, nm(nc, l, "a source's stages disjoint"));
            expect(used, nm(nc, l, "every stage is read"));
            expect(rank, nm(nc, l, "receive ranks = recv_rank (ALL / OWN), the buffer itself (ROWS / SEL)"));
            expect(cover, nm(nc, l, "each card receives exactly what it reads next, once"));
        }
    const Plan m = plan(legs("p2p:0-1", 3), ALL, 128);   // edouble: the NVLink pair card to card, GPU2 through host memory
    int pr = 0, hs = 0;
    for (int i = 0; i < m.npull; ++i) pr += m.pull[i].peer, hs += !m.pull[i].peer;
    expect(m.npub == 3 && pr == 2 && hs == 4, "edouble p2p:0-1 at N=3: 0<->1 card to card, every leg to card 2 staged");
    expect(plan(legs("host", 3), ALL, 128).npub == 3 && plan(legs("p2p", 3), ROWS, 128).npub == 0, "host: N stages; p2p: none");
    group("reader moves N=2..4 x legs x kinds x 8 sizes", r0, f0);
}

// the moves run on plain memory as the reader runs them (stage copies, then pulls card to card or from the stages), then k_pf_add's
// sum (pf_sum): every card's full sum the same bits, at N=2 the pair's c == 0 ? mine + theirs : theirs + mine; send_own's rows the
// same bits as send's; mix_own's rows after the moves are every card's own rows
static void dataflow() {
    const int r0 = runs, f0 = fails;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::uniform_int_distribution<int> ex(-20, 20);
    const int W = 8;   // values a row
    bool n2 = true, same = true, own = true, rows = true, n3order = true;
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* l : LEGS) {
            Topo t;
            std::string e;
            if (!parse_legs(l, nc, t, e)) continue;
            for (int T : {64, 127, 1025}) {
                const size_t n = (size_t) T * W, stride = n;
                std::vector<std::vector<float>> part(nc), recv(nc), stage(nc), full(nc), mixed(nc);
                for (int c = 0; c < nc; ++c) {
                    part[c].resize(n), mixed[c].assign(n, NAN), recv[c].assign((size_t) (nc - 1) * stride, NAN), stage[c].assign(n, NAN);
                    for (float& x : part[c]) x = std::ldexp(u(rng), ex(rng));
                    for (int r = own0(nc, c, T); r < own0(nc, c, T) + ownn(nc, c, T); ++r)
                        for (int i = 0; i < W; ++i) mixed[c][(size_t) r * W + i] = (float) (c * 100000 + r * W + i);
                }
                auto run = [&](const Plan& p, std::vector<std::vector<float>>& src, bool to_recv) {
                    for (auto& s : stage) std::fill(s.begin(), s.end(), NAN);
                    for (int i = 0; i < p.npub; ++i)
                        std::memcpy(&stage[p.pub[i].s][(size_t) p.pub[i].r0 * W], &src[p.pub[i].s][(size_t) p.pub[i].r0 * W], (size_t) p.pub[i].n * W * 4);
                    for (int i = 0; i < p.npull; ++i) {
                        const Pull& q = p.pull[i];
                        const float* from = q.peer ? &src[q.s][(size_t) q.r0 * W] : &stage[q.s][(size_t) q.r0 * W];
                        float* to = to_recv ? &recv[q.d][(size_t) q.rank * stride + (size_t) q.r0 * W] : &src[q.d][(size_t) q.r0 * W];
                        std::memcpy(to, from, (size_t) q.n * W * 4);
                    }
                };
                run(plan(t, ALL, T), part, true);
                for (int c = 0; c < nc; ++c) {
                    full[c].resize(n);
                    for (size_t i = 0; i < n; ++i) full[c][i] = pf_sum(part[c].data(), recv[c].data(), stride, nc, c, i);
                }
                for (size_t i = 0; i < n; ++i) {
                    for (int c = 1; c < nc; ++c) same &= bits(full[c][i]) == bits(full[0][i]);
                    if (nc == 2)
                        for (int c = 0; c < 2; ++c) {
                            const float mine = part[c][i], theirs = part[1 - c][i];
                            n2 &= bits(full[c][i]) == bits(c == 0 ? mine + theirs : theirs + mine);
                        }
                    if (nc == 3) n3order &= bits(full[1][i]) == bits((part[0][i] + part[1][i]) + part[2][i]);
                }
                for (auto& r : recv) std::fill(r.begin(), r.end(), NAN);
                run(plan(t, OWN, T), part, true);
                for (int c = 0; c < nc; ++c)
                    for (int r = own0(nc, c, T); r < own0(nc, c, T) + ownn(nc, c, T); ++r)
                        for (int i = 0; i < W; ++i) {
                            const size_t x = (size_t) r * W + i;
                            own &= bits(pf_sum(part[c].data(), recv[c].data(), stride, nc, c, x)) == bits(full[c][x]);
                        }
                run(plan(t, ROWS, T), mixed, false);
                for (int c = 0; c < nc; ++c)
                    for (int s = 0; s < nc; ++s)
                        for (int r = own0(nc, s, T); r < own0(nc, s, T) + ownn(nc, s, T); ++r)
                            for (int i = 0; i < W; ++i) rows &= mixed[c][(size_t) r * W + i] == (float) (s * 100000 + r * W + i);
            }
        }
    expect(n2, "N=2: k_pf_add's sum == c == 0 ? mine + theirs : theirs + mine (bits; host and p2p)");
    expect(same, "N=2..4: every card's full sum the same bits, over any legs");
    expect(n3order, "N=3: (p0 + p1) + p2");
    expect(own, "send_own's own rows == send's rows (bits)");
    expect(rows, "mix_own / res_own: every card holds every card's own rows");
    group("reader dataflow on plain memory + k_pf_add's card-order sum", r0, f0);
}

// the fold's words: N=2 places == today's (f_peer = the other card's f_own, f_own XR x TMAX x 2 words; over host legs slot c); then
// N cards write and pick over several folds (the ring wraps): every card the same token, the host's merge (card_argmax) and at
// N=2 v1 > v0 ? i1 : i0
static void fold() {
    const int r0 = runs, f0 = fails;
    const size_t fb = fold_bytes(XR, TMAX);
    expect(fb == (size_t) XR * TMAX * 2 * 8 && recv_bytes(2, fb) == fb, "N=2 f_own: XR x TMAX x 2 words, one source");
    for (int c = 0; c < 2; ++c) {
        const CardPlan p = plan(legs("p2p", 2), c, 0, fb), h = plan(legs("host", 2), c, 0, fb);
        expect(p.nput == 1 && p.put8[0] == Ref{1 - c, 0} && p.get8[1 - c] == Ref{c, 0}, "N=2 p2p: put = the other card's f_own, get = own f_own");
        expect(h.nput == 1 && h.put8[0] == Ref{-1, c * fb} && h.get8[1 - c] == Ref{-1, (1 - c) * fb} && host8_bytes(2, fb) == 2 * fb,
               "N=2 host fold: slot c, reads slot 1-c");
    }
    expect(fold_at(0, 0, XR, TMAX) == 0 && fold_at(1, 3, XR, TMAX) == 32 + 6 && fold_at(5, 15, XR, TMAX) == 32 + 30 && fold_at(4, 0, XR, TMAX) == 0 &&
               fold_at(2, 0, XR, TMAX) == 64 && fold_at(7, 1, XR, TMAX) == 96 + 2,
           "fold_at = (k % XR) TMAX 2 + 2 t");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> small(0, 3), id(0, 248319);
    bool place = true, same = true, host = true, n2 = true;
    for (int nc = 2; nc <= NCMAX; ++nc)
        for (const char* l : LEGS) {
            Topo t;
            std::string e;
            if (!parse_legs(l, nc, t, e)) continue;
            const size_t w = fb / 8;
            std::vector<uint64_t> hb((size_t) nc * w, 0);
            std::vector<std::vector<uint64_t>> rv(nc, std::vector<uint64_t>((size_t) (nc - 1) * w, 0));
            auto mem = [&](const Ref& r) { return r.card < 0 ? &hb[r.off / 8] : &rv[r.card][r.off / 8]; };
            for (unsigned k = 0; k < 11; ++k) {
                const int T = 1 + (int) (k % TMAX);
                std::vector<float> v((size_t) nc * TMAX);
                std::vector<int> ix((size_t) nc * TMAX);
                for (int c = 0; c < nc; ++c)
                    for (int r = 0; r < T; ++r) v[c * TMAX + r] = (k + r) % 7 == 0 && c == 1 ? nan : (float) small(rng), ix[c * TMAX + r] = id(rng);
                const uint64_t tag = (uint64_t) (k + 1) << 32;
                for (int c = 0; c < nc; ++c) {   // every card's words first (the kernel: write, then wait)
                    const CardPlan p = plan(t, c, 0, fb);
                    for (int d = 0; d < p.nput; ++d) {
                        uint64_t* s = mem(p.put8[d]);
                        for (int r = 0; r < T; ++r)
                            s[fold_at(k, r, XR, TMAX)] = tag | bits(v[c * TMAX + r]), s[fold_at(k, r, XR, TMAX) + 1] = tag | (uint32_t) ix[c * TMAX + r];
                    }
                }
                for (int r = 0; r < T; ++r) {
                    const int want = card_argmax(nc, [&](int j) { return v[j * TMAX + r]; });
                    int tok0 = -1;
                    for (int c = 0; c < nc; ++c) {
                        const CardPlan p = plan(t, c, 0, fb);
                        float bv = 0;
                        int bi = 0;
                        for (int q = 0; q < nc; ++q) {
                            float vq = v[q * TMAX + r];
                            int iq = ix[q * TMAX + r];
                            if (q != c) {
                                const uint64_t* o = mem(p.get8[q]);
                                const uint64_t a = o[fold_at(k, r, XR, TMAX)], b = o[fold_at(k, r, XR, TMAX) + 1];
                                place &= (unsigned) (a >> 32) == k + 1 && (unsigned) (b >> 32) == k + 1;
                                place &= bits(vq) == (uint32_t) a && (uint32_t) iq == (uint32_t) b;
                                std::memcpy(&vq, &a, 4);
                                iq = (int) (uint32_t) b;
                                host &= t.leg_p2p(c, q) ? p.get8[q].card == c : p.get8[q].card == -1;
                            }
                            card_pick(q, vq, iq, bv, bi);
                        }
                        if (c == 0) tok0 = bi;
                        same &= bi == tok0 && bi == ix[want * TMAX + r];
                        if (nc == 2) {
                            const float v0 = v[r], v1 = v[TMAX + r];
                            n2 &= bi == (v1 > v0 ? ix[TMAX + r] : ix[r]);
                        }
                    }
                }
            }
        }
    expect(place, "every card reads each source's tagged words of fold k where they were written (11 folds, the ring wraps)");
    expect(host, "fold over host legs reads host slots, card to card legs its own region");
    expect(same, "every card the same token == the host's merge (card_argmax: strict >, ties and NaN to the lowest card)");
    expect(n2, "N=2: == v1 > v0 ? i1 : i0 (c == 0 and c == 1)");
    group("fold words + pick: golden N=2, N=2..4 x legs", r0, f0);
}

int main() {
    golden_own();
    golden_plans();
    structure();
    dataflow();
    fold();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
