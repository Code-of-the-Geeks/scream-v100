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

// the MoE gate, after the load: "" when this build computes the map's MoE, else the stop
inline std::string moe_gate(const Map& mp) {
    if (mp.moe == FF_SPLIT) return "";
    const CardMap& c0 = mp.card[0];
    return "q4e: expert-parallel MoE not implemented in this build — P2b-2 (" + std::to_string(mp.nc) + " cards: whole experts " +
           std::to_string(c0.exp.n) + " on card 0; the FF split covers 2 cards only). Run on two cards (CUDA_VISIBLE_DEVICES).";
}

}  // namespace shard
}  // namespace q4e
