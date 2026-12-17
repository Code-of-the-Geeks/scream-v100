// q4e_topo.hpp: the exchange's topology for nc cards (2 .. NCMAX), plain C++ for the host and the kernels alike: which legs go card
// to card, where each card's partials are published and where every card reads the others', and the card-order rules that give
// every card the same bits (the sum (p0 + p1) + p2 .., the argmax's strict > from card 0 up); the fold's words and the chunked
// reader's moves over the same legs. Tested on the CPU by engine-q4e/serve/test_topo.sh and serve/test_rd.sh.
//
// Host legs: one mapped block, [slot 0 | slot 1 | .. | slot nc-1 | flag 0 | .. | flag nc-1], slots of sb bytes, flags on 128 bytes
// each from nc sb on; a card publishes once into its own slot and every host peer reads it there. The 8-byte words: [words 0 | ..
// | words nc-1], s8 bytes each (no flags).
// Card-to-card legs: each card's receive region in its own memory holds one slot (and one 128-byte flag, one 8-byte-word slot) for
// every other card, in card order without itself (recv_rank); a card pushes into each card-to-card peer's region.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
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
// one step of the fold's pick on the card: card j's (value v, index i) onto the best (bv, bi) of cards 0 .. j-1, a strict > (ties and
// NaNs stay with the lowest card, as card_argmax)
Q4E_HD void card_pick(int j, float v, int i, float& bv, int& bi) {
    if (j == 0 || v > bv) bv = v, bi = i;
}
// the card whose value is largest, scanning from card 0 up with a strict >: ties (and NaNs) stay with the lowest card (the host's merges)
template <class F>
inline int card_argmax(int nc, F val) {
    int b = 0;
    for (int j = 1; j < nc; ++j)
        if (val(j) > val(b)) b = j;
    return b;
}

// the drafter's row t merged over the cards (the host, after mtp_window / mtp_lay / the fold): card c's best of its part of the draft
// vocabulary at mam[c][3 t] (value, its index in the part as float bits, S_c = sum exp(logit - value)). The draft is the best card's
// (card_argmax: ties and NaNs to the lowest card), its probability over the draft vocabulary 1 / sum_c S_c exp(v_c - m), m the
// largest value (std::max from card 0 up), the sum in card order
struct Draft {
    int card, idx;
    float p;
};
inline Draft draft_merge(int nc, const float* const* mam, int t) {
    auto v = [&](int j) { return mam[j][3 * t]; };
    Draft d;
    d.card = card_argmax(nc, v);
    std::memcpy(&d.idx, &mam[d.card][3 * t + 1], 4);
    float m = v(0);
    for (int j = 1; j < nc; ++j) m = std::max(m, v(j));
    float s = 0.f;
    for (int j = 0; j < nc; ++j) s = card_acc(j, s, mam[j][3 * t + 2] * std::exp(v(j) - m));
    d.p = 1.f / s;
    return d;
}

// Q4E_XT's stamps (k_w_xchg8): card c's cycles of exchange x at st[c][3 x ..] (its put, its wait for every other card, the kernel);
// summed over the exchanges every card stamped (cycles x us): the put and kernel as the mean over the cards, each card's wait, the
// least wait (transport) and the largest less the least (skew)
struct XtSum {
    int cnt = 0;
    double put = 0, w[NCMAX] = {}, wmin = 0, wdiff = 0, tot = 0;
};
inline void xt_add(XtSum& s, int nc, const long long* const* st, int x, double us) {
    for (int c = 0; c < nc; ++c)
        if (!st[c][x * 3 + 2]) return;
    long long put = 0, tot = 0, lo = st[0][x * 3 + 1], hi = lo;
    for (int c = 0; c < nc; ++c) {
        const long long w = st[c][x * 3 + 1];
        put += st[c][x * 3], tot += st[c][x * 3 + 2];
        lo = std::min(lo, w), hi = std::max(hi, w);
        s.w[c] += w * us;
    }
    s.put += put * (1.0 / nc) * us;
    s.wmin += lo * us;
    s.wdiff += (hi - lo) * us;
    s.tot += tot * (1.0 / nc) * us;
    ++s.cnt;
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
    // the same cards and the same card-to-card legs (a captured graph's exchange pointers hold for exactly one such topology)
    bool same(const Topo& o) const {
        if (nc != o.nc) return false;
        for (int a = 0; a < nc; ++a)
            for (int b = 0; b < nc; ++b)
                if (leg_p2p(a, b) != o.leg_p2p(a, b)) return false;
        return true;
    }
};

// Q4E_XCHG's values: null, "" or "host": every leg through host memory; "p2p": every leg card to card; "p2p:A-B,C-D": those legs
// card to card, the others through host memory. false and err on a bad value. (The engine reads an unset Q4E_XCHG through
// pick_legs: card to card on positive NVLink evidence only.)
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

// The pair's link as the engine's probe reads it (NVML, q4e.cu probe_pair): card to card is safe only over NVLink. A PCIe pair can
// report peer access (cudaDeviceCanAccessPeer) and still fault under p2p (edouble GPU1-GPU2 over PHB), so peer access is no
// evidence; the evidence is an active NVLink on each card whose far end is the other card.
//
// One query's outcome: OK; ABSENT (no such link on this card: NVML_ERROR_NOT_SUPPORTED / NVML_ERROR_INVALID_ARGUMENT); ERR (any
// other failure)
enum Rc { RC_OK, RC_ABSENT, RC_ERR };
constexpr int NVL_MAX = 18;     // link indices a card is asked about (NVML_NVLINK_MAX_LINKS)
constexpr int BUS_LEN = 32;     // a PCI bus id's buffer (NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE)
struct LinkRead {               // link l of a card: its state, and for an active one the PCI bus id at its far end
    Rc state = RC_ERR;
    bool active = false;
    Rc remote = RC_ERR;
    char bus[BUS_LEN] = {};
};
struct Side {                   // one card of the pair: its PCI bus id (from CUDA), its NVML handle, its links
    char bus[BUS_LEN] = {};
    Rc handle = RC_ERR;
    LinkRead l[NVL_MAX];
};
// the common PCIe ancestor of the pair (nvmlDeviceGetTopologyCommonAncestor), for the log and the class of a pair without NVLink
enum Anc { ANC_UNKNOWN, ANC_SWITCH, ANC_PHB, ANC_NODE, ANC_SYS };
struct PairProbe {
    bool nvml = false;          // libnvidia-ml loaded and nvmlInit succeeded
    Side a, b;
    Anc anc = ANC_UNKNOWN;
};
// the pair's class: NVLINK only on positive evidence from both cards and no failed query; ABSENT-only queries and an ancestor give
// the PCIe class; anything else UNKNOWN
enum Link { LINK_UNKNOWN, LINK_NVLINK, LINK_SWITCH, LINK_PHB, LINK_NODE, LINK_SYS };
inline const char* link_name(Link l) {
    switch (l) {
        case LINK_NVLINK: return "NVLink";
        case LINK_SWITCH: return "PCIe switch";
        case LINK_PHB: return "PCIe host bridge (PHB)";
        case LINK_NODE: return "PCIe across host bridges (NODE)";
        case LINK_SYS: return "the system interconnect (SYS)";
        default: return "unknown";
    }
}
// a PCI bus id, domain:bus:device.function in hex (CUDA writes a 4-digit domain, NVML an 8-digit one); false when it does not parse
inline bool pci_parse(const char* s, unsigned long v[4]) {
    if (!s) return false;
    const char sep[4] = {':', ':', '.', '\0'};
    for (int i = 0; i < 4; ++i) {
        const char* d = s;
        while (std::isxdigit((unsigned char) *d)) ++d;
        if (d == s || d - s > 8 || *d != sep[i]) return false;
        v[i] = std::strtoul(s, nullptr, 16);
        s = d + (i < 3);
    }
    return true;
}
inline bool pci_ok(const char* x) {
    unsigned long v[4];
    return pci_parse(x, v);
}
// two PCI bus ids name the same function; false when either does not parse
inline bool pci_same(const char* x, const char* y) {
    unsigned long p[4], q[4];
    return pci_parse(x, p) && pci_parse(y, q) && p[0] == q[0] && p[1] == q[1] && p[2] == q[2] && p[3] == q[3];
}
// the active links of card s whose far end is the card at bus far; false when a query of s failed (its handle, a state, an active
// link's far end)
inline bool side_links(const Side& s, const char* far, int& n) {
    n = 0;
    if (s.handle != RC_OK) return false;
    for (const LinkRead& l : s.l) {
        if (l.state == RC_ABSENT) continue;
        if (l.state != RC_OK) return false;
        if (!l.active) continue;
        if (l.remote != RC_OK) return false;
        if (pci_same(l.bus, far)) ++n;
    }
    return true;
}
inline Link classify(const PairProbe& p, int* nab = nullptr, int* nba = nullptr) {
    int x = 0, y = 0;
    const bool ok = p.nvml && pci_ok(p.a.bus) && pci_ok(p.b.bus) && !pci_same(p.a.bus, p.b.bus) &&
                    side_links(p.a, p.b.bus, x) && side_links(p.b, p.a.bus, y);
    if (nab) *nab = x;
    if (nba) *nba = y;
    if (!ok) return LINK_UNKNOWN;
    if (x > 0 && y > 0) return LINK_NVLINK;
    if (x > 0 || y > 0) return LINK_UNKNOWN;   // one card sees the link, the other not
    switch (p.anc) {
        case ANC_SWITCH: return LINK_SWITCH;
        case ANC_PHB: return LINK_PHB;
        case ANC_NODE: return LINK_NODE;
        case ANC_SYS: return LINK_SYS;
        default: return LINK_UNKNOWN;
    }
}

// the engine's legs: an explicit Q4E_XCHG (env set, even to "") through parse_legs unchanged (p2p on a PCIe pair is the operator's
// choice); an unset one is auto: two cards whose link (cards 0 and 1, classify) is NVLINK take the legs of Q4E_XCHG=p2p, every other
// case (another class, an unknown or failed probe, three or more cards) the host legs. autod: the auto rule chose. false and err as
// parse_legs
inline bool pick_legs(const char* env, int nc, Link pair01, Topo& t, bool& autod, std::string& err) {
    autod = env == nullptr;
    if (!autod) return parse_legs(env, nc, t, err);
    return parse_legs(nc == 2 && pair01 == LINK_NVLINK ? "p2p" : "host", nc, t, err);
}
// whether pick_legs reads the pair's link (the probe runs only then)
inline bool pick_probes(const char* env, int nc) { return env == nullptr && nc == 2; }

// the host block's layout
inline size_t host_bytes(int nc, size_t sb) { return (size_t) nc * sb + (size_t) 128 * nc; }
inline size_t host_slot(int c, size_t sb) { return (size_t) c * sb; }
inline size_t host_flag(int nc, int c, size_t sb) { return (size_t) nc * sb + (size_t) 128 * c; }
inline size_t host8_bytes(int nc, size_t s8) { return (size_t) nc * s8; }
inline size_t host8_slot(int c, size_t s8) { return (size_t) c * s8; }
// a card-to-card receive region: card j's place in card c's (j != c)
Q4E_HD int recv_rank(int c, int j) { return j < c ? j : j - 1; }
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

// the fold's 8-byte words (k_fold_tok): a ring of xr slots of tmax rows, two words a row ((value, index), tagged), one such ring a
// source card; placed as the exchange's words (plan with s8 = fold_bytes: host slots, or a card's receive region in its memory)
inline size_t fold_bytes(int xr, int tmax) { return (size_t) xr * tmax * 2 * 8; }
// row t's first word of fold k in a source's ring (the index the second word after it)
Q4E_HD size_t fold_at(unsigned k, int t, int xr, int tmax) { return (size_t) (k % xr) * tmax * 2 + 2 * t; }
// Q4E_FOLD, the fold's legs: unset or "host" the fold's words also over the host legs, through mapped host memory (bit-identical,
// cost ~0: G1 window 12-17); "0" no fold (fold_off); any other value the fold only when every leg goes card to card
inline bool fold_host(const char* env) { return env == nullptr || std::string(env) == "host"; }
inline bool fold_off(const char* env) { return env != nullptr && std::string(env) == "0"; }
// whether the fold's words are placed (setup_exchange): every leg card to card, or host legs that fold_host takes
inline bool fold_legs(const char* env, bool all_p2p) { return all_p2p || fold_host(env); }

// the chunked reader (q4e_pf_read.cuh): a half of T rows moves between the cards over every leg as the exchange does, card to card
// (cudaMemcpyPeerAsync) on the card-to-card legs only; over a host leg the source card copies its rows into page-locked host memory
// (its stage, the rows at their own offsets) and every host peer copies them from there. The rows' bits never change on the way
namespace rd {

// Q4E_PF_HCSPLIT: card c owns rows own0 .. own0 + ownn of a half of T rows (in card order, the same share each but the rounding)
inline int own0(int nc, int c, int T) { return (int) ((long long) c * T / nc); }
inline int ownn(int nc, int c, int T) { return own0(nc, c + 1, T) - own0(nc, c, T); }

// what moves: ALL (send) every card's partial sums of the half to every other card, into its receive buffer at recv_rank; OWN
// (send_own) the partial sums of card d's own rows to d; ROWS (mix_own, res_own) card s's own rows to every other card, at the same
// rows of the same buffer; SEL (share_sel) half h's selection lists, rows 0 .. T, from card h (the card that makes them) to every
// other card
enum Kind { ALL, OWN, ROWS, SEL };
struct Pub {    // card s stages rows r0 .. r0 + n in host memory
    int s, r0, n;
};
struct Pull {   // card d's rows r0 .. r0 + n from card s: card to card (peer) or from s's stage; rank: d's receive buffer (-1: the buffer itself)
    int d, s, r0, n, rank;
    bool peer;
};
struct Plan {
    int npub = 0, npull = 0;
    Pub pub[NCMAX * NCMAX];
    Pull pull[NCMAX * NCMAX];
};
// card c's full sum of element i (k_pf_add): its own partial, every other card's from its receive buffer at recv_rank(c, j) x stride,
// in card order
Q4E_HD float pf_sum(const float* __restrict__ mine, const float* __restrict__ recv, size_t stride, int nc, int c, size_t i) {
    return card_sum(nc, [&](int j) { return j == c ? mine[i] : recv[(size_t) recv_rank(c, j) * stride + i]; });
}
// the card that makes half h's selection (split_sel)
inline bool sel_maker(int c, int h) { return c == h; }
inline Plan plan(const Topo& t, Kind k, int T, int h = 0) {
    Plan p;
    auto pub = [&](int s, int r0, int n) {
        if (n > 0) p.pub[p.npub++] = {s, r0, n};
    };
    auto rows_of = [&](int d, int s, int& r0, int& n) {
        if (k == OWN) r0 = own0(t.nc, d, T), n = ownn(t.nc, d, T);
        else if (k == ROWS) r0 = own0(t.nc, s, T), n = ownn(t.nc, s, T);
        else r0 = 0, n = T;
    };
    for (int s = 0; s < t.nc; ++s) {   // the stages first: a pull from a stage waits for its copy
        if (k == SEL && !sel_maker(s, h)) continue;
        if (k == OWN) {
            for (int d = 0; d < t.nc; ++d)
                if (d != s && !t.leg_p2p(d, s)) pub(s, own0(t.nc, d, T), ownn(t.nc, d, T));
        } else if (t.any_host(s)) {
            int r0, n;
            rows_of(-1, s, r0, n);
            pub(s, r0, n);
        }
    }
    for (int d = 0; d < t.nc; ++d)
        for (int s = 0; s < t.nc; ++s) {
            if (s == d || (k == SEL && !sel_maker(s, h))) continue;
            int r0, n;
            rows_of(d, s, r0, n);
            if (n <= 0) continue;
            p.pull[p.npull++] = {d, s, r0, n, k == ALL || k == OWN ? recv_rank(d, s) : -1, t.leg_p2p(d, s)};
        }
    return p;
}

}  // namespace rd
}  // namespace topo
}  // namespace q4e
