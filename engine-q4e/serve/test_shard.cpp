// test_shard.cpp: the shard map, the card-count gate and the MoE gate (src/q4e_shard.hpp) on the CPU, no CUDA. Run by
// serve/test_shard.sh. The N=2 golden is the two-card split written out as the loader's range arithmetic for card c (attn_q rows
// c 8 2 HD, attn_k / attn_v rows c HD, attn_output columns c 8 HD, GDN heads 8c + j and 16 + 8c + j, every expert's FF rows c FFH,
// the shared expert's c FFH, output rows c VOCAB / 2, the draft vocabulary by (n + 1) / 2); the N=3 golden is the Decision 0 spike's.
#include "q4e_shard.hpp"

#include <cstdio>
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
using P = std::pair<int, int>;
static const std::string S(int c) { return " (card " + std::to_string(c) + ")"; }

// the model's shapes as the loader's constants and the GGUF's metadata give them
static void model() {
    const int r0 = runs, f0 = fails;
    const Model m;
    expect(m.nexp == 256 && m.ff == 512 && m.ff_sh == 512, "experts 256, expert FF 512, shared FF 512");
    expect(m.nqh == 16 && m.nkvh == 2 && m.hd == 256, "16 query heads, 2 KV heads, head size 256");
    expect(m.nkh == 16 && m.nvh == 32 && m.hs == 128, "GDN 16 key / 32 value heads, head size 128");
    expect(m.vocab == 248320 && m.nidx == 4, "vocabulary 248320, indexer heads 4");
    expect(m.blk == 256 && m.blk_ssm == 32, "blocks: 256 (K-quants, the largest), ssm_out Q8_0 32");
    group("model shapes", r0, f0);
}

static void parts() {
    const int r0 = runs, f0 = fails;
    bool cover = true, low = true;
    for (int nc = 1; nc <= NCMAX; ++nc)
        for (int n = 0; n <= 300; ++n) {
            int at = 0;
            for (int c = 0; c < nc; ++c) {
                const Range r = part(n, nc, c);
                cover &= r.r0 == at && r.n >= 0;
                at = r.end();
                if (c) low &= part(n, nc, c - 1).n >= r.n && part(n, nc, c - 1).n - r.n <= 1;
            }
            cover &= at == n;
        }
    expect(cover, "part: contiguous, in card order, covers 0 .. n (n 0..300, nc 1..4)");
    expect(low, "part: sizes differ by at most one, the remainder to the lowest cards");
    expect(part(248320, 3, 0) == Range{0, 82774} && part(248320, 3, 1) == Range{82774, 82773} && part(248320, 3, 2) == Range{165547, 82773},
           "part(248320, 3): 82774 / 82773 / 82773");
    expect(part(256, 3, 0) == Range{0, 86} && part(256, 3, 1) == Range{86, 85} && part(256, 3, 2) == Range{171, 85}, "part(256, 3): 86 / 85 / 85");
    expect(part(16, 3, 0) == Range{0, 6} && part(16, 3, 1) == Range{6, 5} && part(16, 3, 2) == Range{11, 5}, "part(16, 3): 6 / 5 / 5");
    expect(Range{3, 5}.pr(512) == P{1536, 2560} && Range{3, 5}.pr() == P{3, 5}, "Range::pr: items times k");
    group("part: card order, remainder low, spike sizes", r0, f0);
}

// N=2 == the two-card split: every load range as the loader's own arithmetic for card c
static void golden2() {
    const int r0 = runs, f0 = fails;
    constexpr int NEXP = 256, FF = 512, FFH = FF / 2, NKH = 16, HD = 256, VOCAB = 248320;
    const Map mp = map_of(2);
    expect(mp.nc == 2 && mp.moe == FF_SPLIT && mp.kv == SPLIT && mp.sh == SPLIT, "N=2: FF split, KV split, shared expert split");
    expect(mp.router == REPLICATE && mp.idx == REPLICATE && mp.hc == REPLICATE, "N=2: router, indexer, hc replicated");
    for (int c = 0; c < 2; ++c) {
        const CardMap& cm = mp.card[c];
        expect(cm.qh.pr(2 * HD) == P{c * 8 * 2 * HD, 8 * 2 * HD}, "attn_q rows {c*8*2*HD, 8*2*HD}" + S(c));
        expect(cm.kvh.pr(HD) == P{c * HD, HD}, "attn_k / attn_v rows {c*HD, HD}: KV head c" + S(c));
        expect(cm.qh.pr(HD) == P{c * 8 * HD, 8 * HD} && cm.qh.n * HD == 8 * HD, "attn_output columns {c*8*HD, 8*HD}, ncols 8*HD" + S(c));
        std::vector<int> vh, kh;
        for (int j = 0; j < 8; ++j) vh.push_back(8 * c + j);
        for (int j = 0; j < 8; ++j) vh.push_back(16 + 8 * c + j);
        for (int j = 0; j < 8; ++j) kh.push_back(8 * c + j);
        expect(gdn_kh(cm) == kh, "GDN key heads 8c+j" + S(c));
        expect(gdn_vh(cm, NKH) == vh, "GDN value heads 8c+j, 16+8c+j" + S(c));
        expect((int) gdn_vh(cm, NKH).size() == 16, "ssm_out ncols 16*HS" + S(c));
        expect(cm.exp == Range{0, NEXP}, "every expert on the card (e = 0 .. NEXP)" + S(c));
        expect(cm.ff.pr() == P{c * FFH, FFH} && cm.ff.n == FFH, "experts' gate/up rows, down columns {c*FFH, FFH}" + S(c));
        expect(cm.sh_ff.pr() == P{c * FFH, FFH}, "shared expert's gate/up rows, down columns {c*FFH, FFH}" + S(c));
        expect(cm.vocab.pr() == P{c * VOCAB / 2, VOCAB / 2}, "output rows {c*VOCAB/2, VOCAB/2}" + S(c));
    }
    // load_drafter: card c's draft ids v[c half .. min(n, (c + 1) half)), half = (n + 1) / 2
    bool dr = true;
    for (size_t n = 0; n <= 4099; ++n) {
        const size_t half = (n + 1) / 2;
        for (int c = 0; c < 2; ++c) {
            const size_t b = c * half, e = std::min(n, (c + 1) * half);
            const Range r = part((int) n, 2, c);
            dr &= (size_t) r.r0 == b && (size_t) r.end() == e;
        }
    }
    expect(dr, "draft vocabulary: part(n, 2, c) == [c*half, min(n, (c+1)*half)), n 0..4099");
    group("golden N=2 == the two-card split", r0, f0);
}

// N=3 == the Decision 0 spike's numbers
static void golden3() {
    const int r0 = runs, f0 = fails;
    const Map mp = map_of(3);
    expect(mp.nc == 3 && mp.moe == EXPERT_PARALLEL, "N=3: expert-parallel (512 / 3 is not whole blocks)");
    expect(mp.kv == REPLICATE && mp.sh == REPLICATE, "N=3: KV heads and the shared expert replicated");
    expect(mp.router == REPLICATE && mp.idx == REPLICATE && mp.hc == REPLICATE, "N=3: router, indexer, hc replicated");
    const int e[3][2] = {{0, 86}, {86, 85}, {171, 85}}, q[3][2] = {{0, 6}, {6, 5}, {11, 5}};
    const int v[3][2] = {{0, 82774}, {82774, 82773}, {165547, 82773}};
    for (int c = 0; c < 3; ++c) {
        const CardMap& cm = mp.card[c];
        expect(cm.exp == Range{e[c][0], e[c][1]} && cm.ff == Range{0, 512}, "experts 86/85/85, the full FF 512 each" + S(c));
        expect(cm.qh == Range{q[c][0], q[c][1]}, "query heads 6/5/5" + S(c));
        expect(cm.qh.pr(512) == P{q[c][0] * 512, q[c][1] * 512}, "attn_q rows 512 a head (2 blocks of 256)" + S(c));
        expect(cm.kh == Range{q[c][0], q[c][1]}, "GDN key heads 6/5/5" + S(c));
        expect((int) gdn_vh(cm, 16).size() == 2 * q[c][1], "GDN value heads 12/10/10 (kh and 16 + kh)" + S(c));
        expect(cm.kh.n * 768 == q[c][1] * 768 && 768 % 256 == 0, "GDN fused 768 rows a key head (3 blocks)" + S(c));
        expect(cm.vocab == Range{v[c][0], v[c][1]}, "vocabulary 82774/82773/82773 rows" + S(c));
        expect(cm.kvh == Range{0, 2}, "KV heads 0, 1 on every card" + S(c));
        expect(cm.sh_ff == Range{0, 512}, "the shared expert whole" + S(c));
    }
    group("golden N=3 == the spike", r0, f0);
}

// N=3 attention groups: which KV group each card has query heads in (the reader's live flag; a group without query heads on a
// card writes no attention output there)
static void live_groups() {
    const int r0 = runs, f0 = fails;
    const Model m;
    const Map mp = map_of(3);
    const bool want[3][2] = {{true, false}, {true, true}, {false, true}};
    for (int c = 0; c < 3; ++c) {
        const CardMap& cm = mp.card[c];
        const std::vector<int> g = kv_groups(cm);
        expect(g.size() == 2 && g[0] == 0 && g[1] == 1, "N=3: card's KV groups 0, 1" + S(c));
        for (int i = 0; i < 2 && i < (int) g.size(); ++i) {
            const bool lv = live(attn_qslots(cm, m, g[i]));
            expect(lv == want[c][i], "N=3: group " + std::to_string(g[i]) + (want[c][i] ? " live" : " not live") + S(c));
        }
    }
    expect(slot_gate(mp, m).empty(), "N=3: slot_gate accepts the map (every card has a live group)");
    group("attention groups: N=3 live table", r0, f0);
}

// every map: split families partition, replicated families whole, column cuts whole blocks, each card's query heads on its KV heads
static void legality() {
    const int r0 = runs, f0 = fails;
    const Model m;
    for (int nc = 2; nc <= NCMAX; ++nc) {
        const Map mp = map_of(nc);
        const std::string N = " N=" + std::to_string(nc);
        auto partitions = [&](Range CardMap::*f, int n) {
            int at = 0;
            for (int c = 0; c < nc; ++c) {
                const Range r = mp.card[c].*f;
                if (r.r0 != at || r.n < 1) return false;
                at = r.end();
            }
            return at == n;
        };
        auto whole_all = [&](Range CardMap::*f, int n) {
            for (int c = 0; c < nc; ++c)
                if (!(mp.card[c].*f == Range{0, n})) return false;
            return true;
        };
        expect(mp.nc == nc, "made" + N);
        expect(partitions(&CardMap::qh, m.nqh), "query heads partition" + N);
        expect(partitions(&CardMap::kh, m.nkh), "GDN key heads partition" + N);
        expect(partitions(&CardMap::vocab, m.vocab), "vocabulary partitions" + N);
        std::vector<int> vall;
        for (int c = 0; c < nc; ++c)
            for (int h : gdn_vh(mp.card[c], m.nkh)) vall.push_back(h);
        std::sort(vall.begin(), vall.end());
        bool vp = (int) vall.size() == m.nvh;
        for (int i = 0; i < (int) vall.size() && vp; ++i) vp = vall[i] == i;
        expect(vp, "GDN value heads: every one on exactly one card" + N);
        if (mp.moe == FF_SPLIT) expect(whole_all(&CardMap::exp, m.nexp) && partitions(&CardMap::ff, m.ff), "FF split: all experts, FF partitions" + N);
        else expect(partitions(&CardMap::exp, m.nexp) && whole_all(&CardMap::ff, m.ff), "expert-parallel: experts partition, FF whole" + N);
        expect(mp.sh == SPLIT ? partitions(&CardMap::sh_ff, m.ff_sh) : whole_all(&CardMap::sh_ff, m.ff_sh), "shared expert: partition or whole" + N);
        expect(mp.kv == SPLIT ? partitions(&CardMap::kvh, m.nkvh) : whole_all(&CardMap::kvh, m.nkvh), "KV heads: partition or whole" + N);
        bool blocks = true, gqa = true;
        const int grp = m.nqh / m.nkvh;
        for (int c = 0; c < nc; ++c) {
            const CardMap& cm = mp.card[c];
            blocks &= whole(cm.qh.pr(m.hd), m.blk) && whole(cm.ff.pr(), m.blk) && whole(cm.sh_ff.pr(), m.blk) && m.hs % m.blk_ssm == 0;
            gqa &= cm.qh.r0 >= cm.kvh.r0 * grp && cm.qh.end() <= cm.kvh.end() * grp;
        }
        expect(blocks, "attn_output / down / shared down / ssm_out column cuts: whole blocks" + N);
        expect(gqa, "every card's query heads use only the KV heads it holds" + N);
    }
    // the rules the other way: a cut that is not whole blocks is never made
    Model odd;
    odd.blk = 512;
    const Map m2 = map_of(2, odd);
    expect(m2.moe == EXPERT_PARALLEL && m2.sh == REPLICATE, "blocks of 512: no FF cut at N=2 (expert-parallel, shared replicated)");
    Model gq;
    gq.nkvh = 4;
    expect(map_of(2, gq).kv == SPLIT && map_of(4, gq).kv == SPLIT && map_of(3, gq).kv == REPLICATE, "4 KV heads: split at 2 and 4, replicated at 3");
    Map bad;
    std::string err;
    expect(!make(Model{}, 1, bad, err) && !err.empty() && !make(Model{}, NCMAX + 1, bad, err), "make: 1 and NCMAX+1 cards refused");
    Model tiny;
    tiny.nqh = 2, tiny.nkvh = 1;
    expect(!make(tiny, 3, bad, err) && err.find("no heads") != std::string::npos, "make: a card with no query heads refused");
    Model badwo;
    badwo.hd = 128;
    expect(!make(badwo, 3, bad, err) && err.find("whole quant blocks") != std::string::npos, "make: attn_output cut off a block refused");
    group("legality: partitions, whole blocks, GQA, refusals", r0, f0);
}

// the loader's ranges over the map (load_layer / load_card): GDN's attn_qkv_gate rows, beta_alpha rows, ssm_out columns from the
// card's heads; every expert tensor's bytes over the cards; down's padded Q6_K rows
static void loads() {
    const int r0 = runs, f0 = fails;
    constexpr int NKH = 16, NVH = 32, HS = 128, Q6K_SB = 224;
    for (int nc = 2; nc <= 3; ++nc) {
        const Map mp = map_of(nc);
        const std::string N = " N=" + std::to_string(nc);
        std::vector<int> seen(2 * NKH * HS + 2 * NVH * HS, 0), ba(2 * NVH, 0);
        bool per = true, cols = true;
        long long gu = 0;
        for (int c = 0; c < nc; ++c) {
            const CardMap& cm = mp.card[c];
            const std::vector<int> kh = gdn_kh(cm), vh = gdn_vh(cm, NKH);
            std::vector<std::pair<int, int>> r, rb;
            for (int h : kh) r.push_back({h * HS, HS});
            for (int h : kh) r.push_back({NKH * HS + h * HS, HS});
            for (int h : vh) r.push_back({2 * NKH * HS + h * HS, HS});
            for (int h : vh) r.push_back({2 * NKH * HS + NVH * HS + h * HS, HS});
            for (int h : vh) rb.push_back({h, 1}), rb.push_back({NVH + h, 1});
            int rows = 0;
            for (auto [a, n] : r) {
                rows += n;
                for (int i = a; i < a + n; ++i) ++seen[i];
            }
            for (auto [a, n] : rb) ++ba[a];
            per &= rows == 768 * cm.kh.n;
            for (int h : vh) cols &= whole({h * HS, HS}, 32);
            gu += (long long) cm.exp.n * cm.ff.n;   // gate / up rows held, times the row bytes
            const int d_sb = cm.ff.n / 256;           // down's Q6_K superblocks a row (padded to Q6K_SB each)
            expect(cm.ff.n % 256 == 0 && Q6K_SB * d_sb == (nc == 2 ? Q6K_SB : 2 * Q6K_SB), "down's Q6_K row: Q6K_SB a 256 columns" + N + S(c));
        }
        bool once = true;
        for (int v : seen) once &= v == 1;
        for (int v : ba) once &= v == 1;
        expect(per, "attn_qkv_gate: 768 rows a key head (q | k | 2 v | 2 z)" + N);
        expect(once, "attn_qkv_gate and beta_alpha: every row on exactly one card" + N);
        expect(cols, "ssm_out: each value head's 128 columns whole Q8_0 blocks" + N);
        expect(gu == 256LL * 512, "routed experts: the cards hold every expert's FF rows exactly once" + N);
    }
    group("load ranges: GDN rows, ssm_out columns, expert bytes", r0, f0);
}

static void replicated() {
    const int r0 = runs, f0 = fails;
    for (int nc = 2; nc <= 3; ++nc) {
        const Map mp = map_of(nc);
        expect(mp.router == REPLICATE, "router replicated N=" + std::to_string(nc));
        expect(mp.idx == REPLICATE, "indexer replicated N=" + std::to_string(nc));
        expect(mp.hc == REPLICATE, "hc family replicated N=" + std::to_string(nc));
    }
    expect(host_resident("token_embd.weight") && host_resident("per_layer_token_embd.weight"), "token_embd, per_layer_token_embd host-resident");
    expect(!host_resident("output.weight") && !host_resident("blk.0.ffn_gate_exps.weight") && !host_resident("blk.0.hc_attn_up.weight"),
           "output, experts, hc: not host-resident");
    group("replicated and host-resident families", r0, f0);
}

static void gates() {
    const int r0 = runs, f0 = fails;
    expect(card_gate(2).empty() && card_gate(3).empty(), "card gate: 2 and 3 accepted");
    for (int n : {0, 1}) {
        const std::string e = card_gate(n);
        expect(e.find("needs 2 or 3") != std::string::npos && e.find("CUDA_VISIBLE_DEVICES") != std::string::npos,
               "card gate: " + std::to_string(n) + " refused, what to set");
    }
    for (int n : {4, 5, 8}) {
        const std::string e = card_gate(n);
        expect(e.find("expert-parallel not validated at N=" + std::to_string(n)) != std::string::npos && e.find("NCMAX") != std::string::npos &&
                   e.find("N<=3") != std::string::npos && e.find("CUDA_VISIBLE_DEVICES") != std::string::npos,
               "card gate: " + std::to_string(n) + " refused (N=4+: not validated)");
    }
    expect(card_gate(1).find("1 visible CUDA device,") != std::string::npos, "card gate: singular device");
    expect(moe_gate(map_of(2)).empty(), "MoE gate: N=2 (FF split) runs");
    expect(moe_gate(map_of(3)).empty(), "MoE gate: N=3 (expert-parallel) runs");
    group("card-count gate and MoE gate", r0, f0);
}

int main() {
    model();
    parts();
    golden2();
    golden3();
    live_groups();
    legality();
    loads();
    replicated();
    gates();
    std::printf("%d of %d checks passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
