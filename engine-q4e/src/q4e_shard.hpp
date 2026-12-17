// q4e_shard.hpp: which part of the model each of nc cards holds (the shard map), plain C++ for the host; the card-count gate and
// the MoE gate. Tested on the CPU by engine-q4e/serve/test_shard.sh.
//
// Every family is split over the cards in card order, the remainder to the lowest cards (part), or replicated (every card holds all
// of it). Row cuts (ne1) are legal anywhere; column cuts (ne0, take_cols) only at whole quant blocks. Per family:
//   - attention query heads: split (attn_q rows 2 hd a head: q | gate; attn_output columns hd a head, hd = 256 = one block);
//   - KV heads: split when the KV heads divide over the cards and each card's query heads use only its own KV heads (2 cards: KV head
//     c), else replicated (3 cards: both KV heads on every card, twice the K/V bytes a position a card);
//   - GDN key heads: split (rows of attn_qkv_gate, beta_alpha, conv, ssm_out columns hs = 128 a value head); value heads are the key
//     heads' kh and nkh + kh;
//   - routed experts: their FF rows (gate, up; down's columns) split while ff / nc is whole down blocks (2 cards: 256 of 512, every
//     expert on every card), else whole experts split (expert-parallel: 3 cards 86 / 85 / 85, the full FF each);
//   - the shared expert: its FF rows split by the same rule, else replicated;
//   - the output head: vocabulary rows split;
//   - replicated always: the router (every card routes over all experts), QSA's indexer (its block selection uses all its heads), the
//     hyper-connection mixers (hc_*, no whole-block 3-way cut of 8192 or 260), norms, PLE's per-layer weights, nextn's projections;
//   - host-resident, never in a card's share: token_embd and per_layer_token_embd (host_resident).
#pragma once
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "q4e_topo.hpp"

namespace q4e {
namespace shard {

// items r0 .. r0 + n
struct Range {
    int r0 = 0, n = 0;
    int end() const { return r0 + n; }
    // as take_rows / take_cols ranges, k rows or columns an item
    std::pair<int, int> pr(int k = 1) const { return {r0 * k, n * k}; }
    bool operator==(const Range& o) const { return r0 == o.r0 && n == o.n; }
};
// card c's part of n items over nc cards: in card order, n / nc each, the remainder one each to the lowest cards
inline Range part(int n, int nc, int c) {
    const int q = n / nc, r = n % nc;
    return {c * q + std::min(c, r), q + (c < r ? 1 : 0)};
}

// the model's shapes the map is made from, and the largest quant block of the tensors whose columns are cut
struct Model {
    int nexp = 256, ff = 512, ff_sh = 512;   // routed experts, their FF, the shared expert's FF
    int nqh = 16, nkvh = 2, hd = 256;        // attention: query heads, KV heads, head size
    int nkh = 16, nvh = 32, hs = 128;        // GDN: key heads, value heads, head size
    int vocab = 248320, nidx = 4;            // output rows, QSA's indexer heads
    int blk = 256;                           // ffn_down_exps / ffn_down_shexp / attn_output: the largest block of their types (QK_K)
    int blk_ssm = 32;                        // ssm_out (Q8_0): its columns are cut a value head (hs)
};

enum Policy { SPLIT, REPLICATE };
enum Moe { FF_SPLIT, EXPERT_PARALLEL };

struct CardMap {
    Range qh;        // attention query heads
    Range kvh;       // KV heads
    Range kh;        // GDN key heads (value heads: kh and nkh + kh)
    Range exp, ff;   // routed experts held and the FF rows of each
    Range sh_ff;     // the shared expert's FF rows
    Range vocab;     // output rows
};
struct Map {
    int nc = 0;
    Moe moe = FF_SPLIT;
    Policy kv = SPLIT, sh = SPLIT;
    Policy router = REPLICATE, idx = REPLICATE, hc = REPLICATE;
    CardMap card[NCMAX];
};

// a column range of whole blocks
inline bool whole(std::pair<int, int> r, int blk) { return r.first % blk == 0 && r.second % blk == 0; }

// the map for nc cards (2 .. NCMAX); false and err when a split cannot be made
inline bool make(const Model& m, int nc, Map& mp, std::string& err) {
    mp = Map{};
    if (nc < 2 || nc > NCMAX) {
        err = "shard map: " + std::to_string(nc) + " cards, 2 .. " + std::to_string(NCMAX);
        return false;
    }
    mp.nc = nc;
    const bool ff_cut = m.ff % nc == 0 && (m.ff / nc) % m.blk == 0;
    const bool sh_cut = m.ff_sh % nc == 0 && (m.ff_sh / nc) % m.blk == 0;
    mp.moe = ff_cut ? FF_SPLIT : EXPERT_PARALLEL;
    mp.sh = sh_cut ? SPLIT : REPLICATE;
    const int grp = m.nqh / m.nkvh;   // query heads a KV head
    bool kv_cut = m.nqh % m.nkvh == 0 && m.nkvh % nc == 0;
    for (int c = 0; c < nc && kv_cut; ++c) {
        const Range q = part(m.nqh, nc, c), v = part(m.nkvh, nc, c);
        kv_cut = q.r0 >= v.r0 * grp && q.end() <= v.end() * grp;
    }
    mp.kv = kv_cut ? SPLIT : REPLICATE;
    for (int c = 0; c < nc; ++c) {
        CardMap& cm = mp.card[c];
        cm.qh = part(m.nqh, nc, c);
        cm.kvh = kv_cut ? part(m.nkvh, nc, c) : Range{0, m.nkvh};
        cm.kh = part(m.nkh, nc, c);
        cm.exp = ff_cut ? Range{0, m.nexp} : part(m.nexp, nc, c);
        cm.ff = ff_cut ? part(m.ff, nc, c) : Range{0, m.ff};
        cm.sh_ff = sh_cut ? part(m.ff_sh, nc, c) : Range{0, m.ff_sh};
        cm.vocab = part(m.vocab, nc, c);
        if (cm.qh.n < 1 || cm.kh.n < 1 || cm.exp.n < 1 || cm.vocab.n < 1) {
            err = "shard map: card " + std::to_string(c) + " of " + std::to_string(nc) + " gets no heads, experts or vocabulary";
            return false;
        }
        if (!whole(cm.qh.pr(m.hd), m.blk) || !whole(cm.ff.pr(), m.blk) || !whole(cm.sh_ff.pr(), m.blk) || m.hs % m.blk_ssm) {
            err = "shard map: card " + std::to_string(c) + " of " + std::to_string(nc) + ": a column cut is not whole quant blocks";
            return false;
        }
    }
    return true;
}

// GDN: card cm's key heads, and its value heads (kh, then nkh + kh)
inline std::vector<int> gdn_kh(const CardMap& cm) {
    std::vector<int> v;
    for (int h = cm.kh.r0; h < cm.kh.end(); ++h) v.push_back(h);
    return v;
}
inline std::vector<int> gdn_vh(const CardMap& cm, int nkh) {
    std::vector<int> v;
    for (int h = cm.kh.r0; h < cm.kh.end(); ++h) v.push_back(h);
    for (int h = cm.kh.r0; h < cm.kh.end(); ++h) v.push_back(nkh + h);
    return v;
}

// the tensors that stay in host memory at every card count (never part of a card's share)
inline bool host_resident(const std::string& name) { return name == "token_embd.weight" || name == "per_layer_token_embd.weight"; }

// the card-count gate: "" for a count the engine runs on, else what to change
inline std::string card_gate(int visible) {
    const std::string n = std::to_string(visible) + " visible CUDA device" + (visible == 1 ? "" : "s");
    const std::string fix = " Set CUDA_VISIBLE_DEVICES (Strata: the config's \"gpu\") to two or three cards.";
    if (visible == 2 || visible == 3) return "";
    if (visible < 2) return "q4e: " + n + ", q4e needs 2 or 3 (every layer is split across the cards)." + fix;
    return "q4e: " + n + ": expert-parallel not validated at N=" + std::to_string(visible) + " — NCMAX (" + std::to_string(NCMAX) +
           ") exists but the MoE path covers N<=3." + fix;
}

// the MoE gate, after the load: "" when this build computes the map's MoE (the FF split and expert-parallel), else the stop
inline std::string moe_gate(const Map& mp) {
    if (mp.moe == FF_SPLIT || mp.moe == EXPERT_PARALLEL) return "";
    return "q4e: a MoE split this build does not compute (" + std::to_string(mp.nc) + " cards)";
}

// ---------------------------------------------------------------- a card's kernel widths and bases (the launches and buffers)
// ep: the routed experts by owner (expert-parallel): every card routes over all experts on the same replicated input, then runs
// the picks it holds (experts e0 .. e0 + ne, local index e - e0) at an expert's full FF; else (the FF split) every pick on every
// card, its ffw FF rows. sh_add: this card's shared expert goes into its partial sum (the FF split: each card its rows; replicated:
// card 0 alone, after its routed experts, so the cards' sum holds it once). v0, vn: the output rows (vocabulary) the card holds.
struct Widths {
    bool ep = false;
    int e0 = 0, ne = 0;
    int ffw = 0;   // an expert's FF rows on the card (gate and up rows, down columns)
    int shw = 0;   // the shared expert's FF rows on the card
    bool sh_add = true;
    int v0 = 0, vn = 0;
};
inline Widths widths(const Map& mp, int c) {
    const CardMap& cm = mp.card[c];
    Widths w;
    w.ep = mp.moe == EXPERT_PARALLEL;
    w.e0 = cm.exp.r0, w.ne = cm.exp.n;
    w.ffw = cm.ff.n;
    w.shw = cm.sh_ff.n;
    w.sh_add = mp.sh == SPLIT || c == 0;
    w.v0 = cm.vocab.r0, w.vn = cm.vocab.n;
    return w;
}

// expert-parallel: a token's k picks sel that this card holds, in (expert index, pick position) order: equal experts rank by
// their place in sel, so every held pick gets its own rank r in [0, n) and slot[0 .. n) is written exactly once; rank i's pick is
// slot[i] (its place among the k); returns how many. The combine adds the held picks in this order on every card, then the cards'
// partials in card order (topo::card_sum): a fixed order whatever the routing
Q4E_HD int ep_order(const int* sel, int k, int e0, int ne, int* slot) {
    int n = 0;
    for (int i = 0; i < k; ++i) {
        if (sel[i] < e0 || sel[i] >= e0 + ne) continue;
        int r = 0;
        for (int j = 0; j < k; ++j)
            r += sel[j] >= e0 && sel[j] < e0 + ne && (sel[j] < sel[i] || (sel[j] == sel[i] && j < i));
        slot[r] = i;
        ++n;
    }
    return n;
}
// the held picks as the expert kernels take them: rank i's local expert lsel[i] (e - e0) and weight lw[i], lsel / lw [0 .. n)
// written; returns the count
Q4E_HD int ep_pick(const int* sel, const float* wsel, int k, int e0, int ne, int* lsel, float* lw) {
    int slot[16];
    const int n = ep_order(sel, k, e0, ne, slot);
    for (int i = 0; i < n; ++i) lsel[i] = sel[slot[i]] - e0, lw[i] = wsel[slot[i]];
    return n;
}

// ---------------------------------------------------------------- GDN and attention: the kernels' slots a card
// The GDN and attention kernels have a fixed geometry a card: kh key heads, vh value heads (two cards' halves), qg query heads
// sharing one KV head (the GQA group). A card's heads go into those slots, the slots past its heads hold zero rows (their outputs
// are zero; their output projection's columns are zero too, so they add nothing): two cards fill every slot.
struct Slots {
    int kh = 0, vh = 0, qg = 0;
};
inline Slots slots(const Model& m) { return {m.nkh / 2, m.nvh / 2, m.nqh / m.nkvh}; }
// GDN: key slot s holds key head kh.r0 + s (-1: none); value slots: [s] the key slot's first value head, [kh + s] its second (nkh
// + key head), as k_gdn_core pairs them (value slot h with key slot h % kh)
inline std::vector<int> gdn_kslots(const CardMap& cm, const Model& m) {
    const Slots sl = slots(m);
    std::vector<int> v((size_t) sl.kh, -1);
    for (int s = 0; s < cm.kh.n && s < sl.kh; ++s) v[(size_t) s] = cm.kh.r0 + s;
    return v;
}
inline std::vector<int> gdn_vslots(const CardMap& cm, const Model& m) {
    const Slots sl = slots(m);
    std::vector<int> v((size_t) sl.vh, -1);
    for (int s = 0; s < cm.kh.n && s < sl.kh; ++s) v[(size_t) s] = cm.kh.r0 + s, v[(size_t) (sl.kh + s)] = m.nkh + cm.kh.r0 + s;
    return v;
}
// attention: the card's KV heads, a group each (its K/V and its query slots); query slot s of KV head g's group holds query head
// g qg + s when the card has it (-1: none). Query head h uses KV head h / qg
inline std::vector<int> kv_groups(const CardMap& cm) {
    std::vector<int> v;
    for (int g = cm.kvh.r0; g < cm.kvh.end(); ++g) v.push_back(g);
    return v;
}
inline std::vector<int> attn_qslots(const CardMap& cm, const Model& m, int g) {
    const int qg = slots(m).qg;
    std::vector<int> v((size_t) qg, -1);
    for (int s = 0; s < qg; ++s) {
        const int h = g * qg + s;
        if (h >= cm.qh.r0 && h < cm.qh.end()) v[(size_t) s] = h;
    }
    return v;
}
// a group with at least one of the card's query heads (the others only keep their KV head's cache)
inline bool live(const std::vector<int>& qs) {
    for (int h : qs)
        if (h >= 0) return true;
    return false;
}
// "" when every card's heads fit the slots (the GDN key heads, two KV heads a card at most), else what does not
inline std::string slot_gate(const Map& mp, const Model& m) {
    const Slots sl = slots(m);
    for (int c = 0; c < mp.nc; ++c) {
        const CardMap& cm = mp.card[c];
        if (cm.kh.n > sl.kh || cm.kvh.n > 2 || m.nqh % m.nkvh)
            return "q4e: card " + std::to_string(c) + " of " + std::to_string(mp.nc) + ": its heads do not fit the kernels' slots (" +
                   std::to_string(cm.kh.n) + " GDN key heads of " + std::to_string(sl.kh) + ", " + std::to_string(cm.kvh.n) + " KV heads)";
        bool seen = false;
        for (int g : kv_groups(cm)) seen |= live(attn_qslots(cm, m, g));
        if (!seen) return "q4e: card " + std::to_string(c) + ": no query head in its KV heads' groups";
    }
    return "";
}

// the loader's ranges in the slots (first, count; first -1: count zero rows or columns). attn_q rows ([q | gate] 2 hd a head) and
// attn_output columns (hd a head) of KV head g's group's query slots
using Ranges = std::vector<std::pair<int, int>>;
inline Ranges attn_q_rows(const CardMap& cm, const Model& m, int g) {
    Ranges r;
    for (int h : attn_qslots(cm, m, g)) r.push_back({h < 0 ? -1 : h * 2 * m.hd, 2 * m.hd});
    return r;
}
inline Ranges attn_o_cols(const CardMap& cm, const Model& m, int g) {
    Ranges r;
    for (int h : attn_qslots(cm, m, g)) r.push_back({h < 0 ? -1 : h * m.hd, m.hd});
    return r;
}
// GDN: attn_qkv_gate rows q | k (key slots) | v | z (value slots), hs a head; ssm_beta_alpha rows beta | alpha (a value slot
// each); ssm_out columns (hs a value slot); the conv's channel blocks (hs each) q | k | v
inline Ranges gdn_qkvz_rows(const CardMap& cm, const Model& m) {
    const std::vector<int> ks = gdn_kslots(cm, m), vs = gdn_vslots(cm, m);
    Ranges r;
    for (int h : ks) r.push_back({h < 0 ? -1 : h * m.hs, m.hs});
    for (int h : ks) r.push_back({h < 0 ? -1 : m.nkh * m.hs + h * m.hs, m.hs});
    for (int h : vs) r.push_back({h < 0 ? -1 : 2 * m.nkh * m.hs + h * m.hs, m.hs});
    for (int h : vs) r.push_back({h < 0 ? -1 : 2 * m.nkh * m.hs + m.nvh * m.hs + h * m.hs, m.hs});
    return r;
}
inline Ranges gdn_ba_rows(const CardMap& cm, const Model& m) {
    const std::vector<int> vs = gdn_vslots(cm, m);
    Ranges r;
    for (int h : vs) r.push_back({h < 0 ? -1 : h, 1});
    for (int h : vs) r.push_back({h < 0 ? -1 : m.nvh + h, 1});
    return r;
}
inline Ranges gdn_out_cols(const CardMap& cm, const Model& m) {
    Ranges r;
    for (int h : gdn_vslots(cm, m)) r.push_back({h < 0 ? -1 : h * m.hs, m.hs});
    return r;
}
inline std::vector<int> gdn_conv_ch(const CardMap& cm, const Model& m) {
    const std::vector<int> ks = gdn_kslots(cm, m), vs = gdn_vslots(cm, m);
    std::vector<int> v;
    for (int h : ks) v.push_back(h < 0 ? -1 : h * m.hs);
    for (int h : ks) v.push_back(h < 0 ? -1 : m.nkh * m.hs + h * m.hs);
    for (int h : vs) v.push_back(h < 0 ? -1 : 2 * m.nkh * m.hs + h * m.hs);
    return v;
}

}  // namespace shard
}  // namespace q4e
