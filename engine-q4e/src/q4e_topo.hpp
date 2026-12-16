// q4e_topo.hpp: the exchange's topology for nc cards (2 .. NCMAX), plain C++ for the host and the kernels alike: which legs go card
// to card, where each card's partials are published and where every card reads the others', and the card-order rules that give
// every card the same bits (the sum (p0 + p1) + p2 .., the argmax's strict > from card 0 up). Tested on the CPU by
// engine-q4e/serve/test_topo.sh.
//
// Host legs: one mapped block, [slot 0 | slot 1 | .. | slot nc-1 | flag 0 | .. | flag nc-1], slots of sb bytes, flags on 128 bytes
// each from nc sb on; a card publishes once into its own slot and every host peer reads it there. The 8-byte words: [words 0 | ..
// | words nc-1], s8 bytes each (no flags).
// Card-to-card legs: each card's receive region in its own memory holds one slot (and one 128-byte flag, one 8-byte-word slot) for
// every other card, in card order without itself (recv_rank); a card pushes into each card-to-card peer's region.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>

#ifdef __CUDACC__
#define Q4E_HD __host__ __device__ __forceinline__
#define Q4E_UNROLL _Pragma("unroll")
#else
#define Q4E_HD inline
#define Q4E_UNROLL
#endif

namespace q4e {

constexpr int NCMAX = 4;   // the most cards the exchange's pointer tables hold

// the exchange kernels' arguments (by value, so a captured graph keeps them): where this card's partials go, where every card's are
// read (by card index; the entry of the card itself is unused)
struct XPut {
    float* slot[NCMAX - 1];
    volatile unsigned* flag[NCMAX - 1];
    int n;
};
struct XGet {
    const float* slot[NCMAX];
    volatile unsigned* flag[NCMAX];
    int nc, c;
};
struct XPut8 {
    unsigned long long* slot[NCMAX - 1];
    int n;
};
struct XGet8 {
    const unsigned long long* slot[NCMAX];
    int nc, c;
};

// one step of the card-order sum: card j's partial v onto the sum of cards 0 .. j-1
Q4E_HD float card_acc(int j, float acc, float v) { return j == 0 ? v : acc + v; }
// (p0 + p1) + p2 ..: part(j) card j's partial
template <class F>
Q4E_HD float card_sum(int nc, F part) {
    float s = part(0);
    Q4E_UNROLL
    for (int j = 1; j < NCMAX; ++j)
        if (j < nc) s += part(j);
    return s;
}
// the card whose value is largest, scanning from card 0 up with a strict >: ties (and NaNs) stay with the lowest card (the host's merges)
template <class F>
inline int card_argmax(int nc, F val) {
    int b = 0;
    for (int j = 1; j < nc; ++j)
        if (val(j) > val(b)) b = j;
    return b;
}

namespace topo {

// which legs go card to card (symmetric); every other leg goes through host memory
struct Topo {
    int nc = 2;
    bool p2p[NCMAX][NCMAX] = {};
    bool leg_p2p(int a, int b) const { return a != b && p2p[a][b]; }
    bool any_host(int c) const {
        for (int j = 0; j < nc; ++j)
            if (j != c && !p2p[c][j]) return true;
        return false;
    }
    bool any_p2p(int c) const {
        for (int j = 0; j < nc; ++j)
            if (leg_p2p(c, j)) return true;
        return false;
    }
    bool some_p2p() const {
        for (int c = 0; c < nc; ++c)
            if (any_p2p(c)) return true;
        return false;
    }
    bool all_p2p() const {
        for (int c = 0; c < nc; ++c)
            if (any_host(c)) return false;
        return true;
    }
};

// Q4E_XCHG: unset or "host": every leg through host memory; "p2p": every leg card to card; "p2p:A-B,C-D": those legs card to card,
// the others through host memory. Card to card is never assumed: it is the owner's setting a deployment. false and err on a bad value
inline bool parse_legs(const char* s, int nc, Topo& t, std::string& err) {
    t = Topo{};
    t.nc = nc;
    const std::string v = s ? s : "";
    if (v.empty() || v == "host") return true;
    if (v == "p2p") {
        for (int a = 0; a < nc; ++a)
            for (int b = 0; b < nc; ++b) t.p2p[a][b] = a != b;
        return true;
    }
    if (v.rfind("p2p:", 0) != 0) {
        err = "Q4E_XCHG=" + v + ": host, p2p or p2p:A-B[,C-D..]";
        return false;
    }
    size_t i = 4;
    while (i <= v.size()) {
        const size_t e = std::min(v.find(',', i), v.size());
        const std::string leg = v.substr(i, e - i);
        const size_t m = leg.find('-');
        char* end = nullptr;
        const long a = m == std::string::npos ? -1 : std::strtol(leg.c_str(), &end, 10);
        const bool ok_a = m != std::string::npos && end == leg.c_str() + m && m > 0;
        const long b = ok_a ? std::strtol(leg.c_str() + m + 1, &end, 10) : -1;
        if (!ok_a || *end || m + 1 >= leg.size() || a < 0 || b < 0 || a >= nc || b >= nc || a == b) {
            err = "Q4E_XCHG=" + v + ": leg '" + leg + "' is not A-B of two cards below " + std::to_string(nc);
            return false;
        }
        t.p2p[a][b] = t.p2p[b][a] = true;
        i = e + 1;
    }
    return true;
}

// the host block's layout
inline size_t host_bytes(int nc, size_t sb) { return (size_t) nc * sb + (size_t) 128 * nc; }
inline size_t host_slot(int c, size_t sb) { return (size_t) c * sb; }
inline size_t host_flag(int nc, int c, size_t sb) { return (size_t) nc * sb + (size_t) 128 * c; }
inline size_t host8_bytes(int nc, size_t s8) { return (size_t) nc * s8; }
inline size_t host8_slot(int c, size_t s8) { return (size_t) c * s8; }
// a card-to-card receive region: card j's place in card c's (j != c)
inline int recv_rank(int c, int j) { return j < c ? j : j - 1; }
inline size_t recv_bytes(int nc, size_t sb) { return (size_t) (nc - 1) * sb; }
inline size_t recv_flag_bytes(int nc) { return (size_t) 128 * (nc - 1); }

// a place: in the host block (card = -1) or in card `card`'s receive region, at byte offset off
struct Ref {
    int card = -1;
    size_t off = 0;
    bool operator==(const Ref& o) const { return card == o.card && off == o.off; }
};
// card c's exchange: its puts (the host slot first when it has a host leg, then each card-to-card peer's region in card order), and
// where it reads card j's partials, counter and words (j != c)
struct CardPlan {
    int nput = 0;
    Ref put[NCMAX - 1], putf[NCMAX - 1], put8[NCMAX - 1];
    Ref get[NCMAX], getf[NCMAX], get8[NCMAX];
};
inline CardPlan plan(const Topo& t, int c, size_t sb, size_t s8) {
    CardPlan p;
    if (t.any_host(c)) {
        p.put[p.nput] = {-1, host_slot(c, sb)};
        p.putf[p.nput] = {-1, host_flag(t.nc, c, sb)};
        p.put8[p.nput] = {-1, host8_slot(c, s8)};
        ++p.nput;
    }
    for (int j = 0; j < t.nc; ++j) {
        if (j == c) continue;
        if (t.leg_p2p(c, j)) {
            const int r = recv_rank(j, c);
            p.put[p.nput] = {j, (size_t) r * sb};
            p.putf[p.nput] = {j, (size_t) 128 * r};
            p.put8[p.nput] = {j, (size_t) r * s8};
            ++p.nput;
            const int q = recv_rank(c, j);
            p.get[j] = {c, (size_t) q * sb};
            p.getf[j] = {c, (size_t) 128 * q};
            p.get8[j] = {c, (size_t) q * s8};
        } else {
            p.get[j] = {-1, host_slot(j, sb)};
            p.getf[j] = {-1, host_flag(t.nc, j, sb)};
            p.get8[j] = {-1, host8_slot(j, s8)};
        }
    }
    return p;
}

}  // namespace topo
}  // namespace q4e
