# PLAN — N-way exchange generalization for the q4e engine (v2.3)

Status: v2.3 — acceptance state reached (2026-12-17). All packets complete: P0, P1, P2, P2b-1, P2b-2, P3, P4, P5.
Gates: G1 PASS (+ re-proof under the P2b-2 build, R1/R2); G2 FAIL (N=3 decode median 171.4/171.8 vs the 193 gate) —
**Q2 RULED 2026-12-17: kill rejected; N=3 stays a working capacity-only system at measured speed.** Speed levers
deferred to future experiments. G3 data + 64k gap; G4 PASS; G5 not measured. Evidence: RESULTS-g1-2026-12-17.md,
RESULTS-g2-2026-12-17.md, nway-audit/P2B1-REPORT.md, nway-audit/P2B2-REPORT.md. N=3-capable exe archived:
`g1/q4e-g2-p2b2-n3proven-23510304.exe`. Deploy notes open (owner-gated): N=2 deploy needs Q4E_XCHG=p2p in the
profile env; ad-hoc N=3 serving = unit stop + Strata with `g1/g2-n3-host.json` (--batch 1, ~19.3 GB pinned K/V
tier at max ctx).

Target board: edouble, 3x V100-SXM2-16GB (GPU0+1 NVLink NV6 pair; GPU2 adapter-mounted, PHB/SYS legs).
Repo: ~/llmstuff/scream-p100-q4e — all work in worktree `~/llmstuff/scream-p100-q4e_wt`, branch `nway-exchange`;
prod tree stays on main, read-only to every packet.

## 1. Goal and prize (corrected arithmetic)

q4e is a pure tensor split: every layer runs on every card, each card holding half of every tensor
(half the attention/GDN heads, ONE KV head per card, half of every expert's rows AND down columns, half the
vocabulary — audit §0.1). At N=2 each card holds ~10.6 GiB of weights (~21 GiB total model) plus KV/buffers →
15.9 GiB footprint per card with ~2.9 GB free total and KV tiered to host.

- N=3: ~7 GiB weights per card → ~3.5 GiB more per-card headroom for on-card KV.
- Q8-class total (~35-40 GiB) fits the 48 GiB pool — the pool math survives; the per-card weights figure in v1
  (10.6 "instead of 15.9") conflated weights with footprint and is corrected here.

## 2. Measured envelope (edouble, 2026-12-16) + composition caveat

| leg | exchange mode | decode | prefill (497 tok) | status |
|---|---|---|---|---|
| GPU0+1 NVLink | p2p + fold | 227-229 t/s | 1862 t/s | baseline (prod config) |
| GPU0+2 UPI/TNS | host auto-downgrade, fold OFF (MTP catch-up #46) | 213.9-219.5 t/s (~95%) | 1737.8 t/s (~93%) | stable, correct |
| GPU1+2 PHB | p2p | crash | 40+ s then fault | unusable |

Caveats found by the audit (verified in source 12-16):
- The two configs differ in MORE than the link: baseline ran fold ON (p2p), the probe ran fold OFF
  (host mode disables fold: q4e.cu:1019, 1238) using the #46 catch-up path. The ~95% figure is
  host+catch-up vs p2p+fold.
- **Q4E_XCHG=host does NOT cover the prefill reader**: the chunked reader always enables peer access where the
  driver allows and uses cudaMemcpyPeerAsync (q4e_pf_read.cuh:565-569, 610) — on the PHB leg, prefill would
  still do the exact P2P DMA that crashed, even in "host" mode. Host-on-PHB is NOT a safe configuration until
  P3 adds a reader host-staging mode.
- MTP does NOT multiply exchanges per token: exchange counts are per window (80 verify + 2 per draft step +
  1 fold — same for every N). What N changes is fan-in per exchange (wait for N-1 peers) and merge width.
  The real risk is per-exchange latency = slowest of the peers.

## 3. Design decisions

- **D1 — exchange topology (target):** host staging as the uniform default for every leg, p2p opt-in for
  NVLink-confirmed legs only, owner-set per deployment; engine never infers p2p safety from CanAccessPeer
  (PHB crash lesson). PREREQUISITE: the reader needs its own host-staging mode (P3) before host-everywhere
  is safe. Fold is p2p-only today; hosting fold over mapped host memory (f_peer/f_own → host slots) is a
  contained option the audit flags as unverified — measure before adopting.
- **D2 — card container:** `Card k[2]` (q4e.cu:940) → N-sized container; all direct k[0]/k[1] refs indexed.
  Note: `for (auto& kc : k)` loops are already N-generic (audit §3); the pair shape lives in the direct refs,
  the [2] arrays, the complements, and the kernel arguments.
- **D3 — slot/flag layout (CORROBORATED by audit):** the host layout is already publish-once/pull-(N-1) —
  all-to-all via host at N=2. Generalize `2*sb + 256` → `N*sb + 128*N`, `x_slot = dp + c*sb`,
  `x_flag = dp + N*sb + 128*c`, reader gets a source stride instead of one r_slot. XR=4 ring argument holds
  for any N. Tagged 8-byte-word protocol works unchanged over host memory. BIT EXACTNESS: with 3+ terms float
  addition is not associative — every card must add partials in card-index order ((p0+p1)+p2); argmax merges
  use strict `>` scanning cards ascending, ties to the lowest card.
- **D4 — REPLACED (v1 was wrong):** there is no layer placement in q4e to generalize. N-way means sharding
  every tensor N ways — governed by shape divisibility = **Decision 0** (section 5).
- **D5 — graphs/MTP:** capture loops are already N-generic; what is pair-shaped are the CAPTURED KERNEL
  ARGUMENTS (raw r_slot/x_slot pointers, kc.c-driven 2-term sums, VOCAB/2 argmax bases, f_peer) → multi-source
  args + recapture. Cross-card ordering assumption widens: all N graphs must be resident at once; a delayed
  launch stalls the others (unchanged risk, wider).
- **D6 — device clamp (audit §1):** engine-side only and structural — `Card k[2]` + hardcoded `k[c].dev = c`
  for c<2; ZERO `cudaGetDeviceCount` matches in src/. Strata passes all 3 cards (server.py:3756-3758) and a
  layer-split value the engine swallows by design (q4e_serve.cpp:403); the server's start line
  (server.py:9242) says something false for q4e. P2 scope: loud card-count error + reject manual
  layer-split. Server-side changes = owner's call, not in P2.

## 4. Change surface

Superseded by the audit's full inventory (NWAY-AUDIT.md §3, kinds D/L/C/A/S/H/M with file:line). Headlines:
q4e.cu 88 pattern lines + semantic sites; q4e_pf_read.cuh 53 grep hits but [card][half] index confusion is the
real shape; q4e_win.cuh/q4e_pf.cuh grep counts were false positives (`c1 - c0`, `dc < 256`) yet both carry
large semantic pair logic (exchange kernels, sum orders, argmax, fold). Per-card H-widths (FFH, 4096/2048
layouts, VOCAB/2) are baked into kernel launches — ~66 sites (audit).

## 5. DECISION 0 — blocking owner ruling (audit §0.2, §9)

The hard blocker: K-quant expert matrices hold exactly two 256-column super-blocks per row; `take_cols`
requires whole blocks (q4e.cu:103, verified); expert down is column-split `c*FFH` with FFH=256 constexpr
(q4e.cu:51, 685, verified). **512 columns split only 1 or 2 ways. No N>2 FF-split works for K-quant experts;
N=4 fails too (128 columns).** Uneven splits fail the same whole-block check. Options:

- **0a — MoE split for N>2:** (i) expert-parallel: assign whole experts to cards (route/gather/down per
  expert) — the natural N>2 design, dominant LOC (P2b estimate 1000-2500+, very high risk). SPIKE 12-16: block-legal at file level (E is ne2; super-blocks run along ne0 and never cross expert boundaries) — the quant obstacle is gone, the routing/gather work remains; (ii) re-quantize
  the GGUF with smaller super-blocks — touches the model file, rejected as presumptive; (iii) abandon N>2
  MoE: MoE stays on the 2-card pair, GPU3 gets non-MoE duty (sidecar/utility) — i.e. no 3-way serving.
- **0b — KV-head policy:** attention has 2 KV heads (one per card at N=2). Over 3 cards: replicate, or run
  attention on 2 cards, or split KV differently — needs a ruling.
- **0c — GDN heads:** 16 key / 32 value → uneven 6/5/5 or 5/5/6 (no quant-block constraint; likely fine).
- **0d — vocabulary:** 248320 → uneven N ranges; argmax merge generalizes (audit §4).
- **0e — verification:** check the GGUF's per-tensor quant types against take_cols whole-blocks before
  committing to any split.

## 6. Work packets (ledger — status updates commit with the packet)

| pkt | goal | est. LOC | risk | gate | status |
|---|---|---|---|---|---|
| Decision 0 | owner ruling on 0a-0e | 0 | blocking | ruling recorded here | EVIDENCE COMPLETE 12-16 (RESULTS-decision0-spike-2026-12-16.md): expert-parallel block-legal at file level; KV replication policy; fan-in +30-43%/exchange, system est ~215-220 t/s > G2 gate. RULING 12-16: option (i) — P1/P3/P4 first, P2b worktree-only experiment |
| P0 | audit: dataflow, clamp, inventory, mock coverage, build recipe, estimates | — | — | NWAY-AUDIT.md on disk; anchors spot-verified 12-16 | DONE (2 sessions; canonical = NWAY-AUDIT.md; session-b corroborates independently) |
| P1 | exchange core: N container, setup_exchange N-way host layout, ~12 exchange kernels with N-1 sources + card-order sums, host merges, fan-out memcpys; extract topology/shard math into a CPU-testable header with golden N=2 pointer check + bit-order check (audit §7) | 450-650 | high | lands at N=2 BIT-IDENTICAL as refactor gate; build + mock + N=2/3/4 indexing tests | DONE 12-16 (f3eba06 + 096a4e2; 489/489 CPU checks supervisor-re-run; mock+protocol supervisor-run after packet deny-block; GPU runtime proof 12-17 G1 window: bit-identical at N=2 under p2p/host/fold-host/PHB, decode 226.4 t/s median = no NCMAX-guard regression (RESULTS-g1-2026-12-17.md); DEPLOY NOTE: profile env must set Q4E_XCHG=p2p before any deploy) |
| P2 | parsing + card-count gate: cudaGetDeviceCount, hard error != 2, --layer-split value rejected not swallowed | 40-80 | low | worktree build clean; mock + protocol tests pass; prod untouched | DONE (0673030 fix-forward verified 12-16; 17/17 CPU tests) |
| P2b | model sharding: load ranges (8*c, c*HD, c*FFH, VOCAB/2), per-card widths as runtime/templated, MoE rewrite per Decision 0, drafter vocab ranges. SPLIT: P2b-1 = shard map (CPU-testable) + GGUF load paths + card-count gate {2,3}; P2b-2 = expert-parallel MoE + per-card kernel widths | 1000-2500+ (P2b-1 300-700) | very high | Decision 0, P1; per-kernel correctness | P2b-1 DONE 12-17 (packets a9f6034/075445b/6dfb4b7/7a256d2; supervisor-verified: test_shard 130/130 NEW + topo 489 + rd 174 + merge 36310 + mock/protocol 12 re-run green; build rc=0 6m20s fresh from final tree; mutation run 5/5 caught; scope clean — q4e.cu/q4e_shard.hpp/tests only, prod intact; P2B1-REPORT.md. Corrections banked: N=2 MoE is FF-split not 128/128 (brief golden wrong, packet kept today's split); hc/indexer/router already replicated at N=2 (spike +0.23 GiB framing void); N=3 tally 8.12/7.96/7.96 GiB/card vs spike ~8.09. Leftovers: check_card_count in q4e_serve.cpp now dead (cleanup = owner OK); N=2 runtime identity proof rides with the post-P2b-2 supervisor window (G1 A/B re-run + N=3 first run). P2b-2 DONE 12-17 (packets 6bb0938/c1ebed5/670832a/9159e52/6fb0aaa; supervisor-verified: test_ep 159/159 NEW + shard 129 + topo 489 + rd 174 + merge 36310 + mock/protocol 12 re-run green; supervisor rebuild rc=0 from final tree, exe 23,510,304 B; mutation run 8/8 caught, baselines green after restore; scope clean — engine src + tests + ledger only, prod untouched; P2B2-REPORT.md. Design deviations banked: no dispatch exchange (MoE input already replicated on every card — nothing to send); zero-padded slots keep ~60 kernel launch sites unchanged at both N (cost: no GDN/attention compute saving at N=3, +~0.5 GiB/card; exact per-card widths = separate packet if G2 needs them); two attention groups per KV head (cards 1/2 run two passes, card 2 dead group adds exact zeros); batch>1 refused at N=3 (configs carry --batch 1); rsh off under EP (card 0 router+shared on side stream). Honest risk flag: spike 215-220 t/s assumed per-card compute shrink — padding + double pass + fan-in may land under the 193 gate; levers listed in P2B2-REPORT. Host RAM at N=3 ~19.3 GB pinned K/V tier (121 GB box; check at window). K/V bytes/position doubled to 24,576 B — tested. Spike 1870 MiB = 63,392-positions claim does not reconcile from K/V bytes alone (flagged, out of scope). N=3 window kit staged: RUNBOOK-g2-n3-window.md + g2-n3-{host,foldhost} configs + window-g2.sh + compare_det.py + g2_verdict.py; P5 = that window. Window RAN 12-17 (owner GO): G2-FAIL — N=3 decode median 171.4 (3A fold-off) / 171.8 (3B fold-host) vs 193 gate (75.7% of the 227 baseline); N=3 correctness proven — sanity 391, within-N determinism both phases, fold-placement identity (3A==3B bit-identical), clean load evidence, peak ~79 W/card 44 C; N=2 regression bit-identical vs the 12-16 baseline (R1 226.5 p2p / R2 218.0 host) = G1 re-proof PASS under the P2b-2 build; exe archived g1/q4e-g2-p2b2-n3proven-23510304.exe; honest stop per §7 — Q2 RULED 12-17: kill rejected, capacity-only at measured speed, levers deferred to future experiments; engine load line says 22 K/V layers vs the report's 24-layer golden — recorded unreconciled, no verdict impact; data gaps: 64k probe, G5 MTP delta, fan-in latency.) |
| P3 | reader + fold: [2][2] arrays → [N][2], send/take/*_own/share_sel N-way, HCSPLIT ownership in N parts, k_pf_add N-way, READER HOST-STAGING MODE (D1 prerequisite, independently valuable at N=2 on PHB), fold N-way + host-capable option | 300-500 | high | build + mock; prefill perf in owner window | DONE 12-16 (packets 737eaa1/1bfba1d/d4b572f/c6176d9; supervisor-verified 12-17: test_topo 489/489 + test_rd 174/174 + mock/protocol 12/12 re-run green, build rc=0 6m17s, scope clean — serve/mock/server.py untouched, prod intact. fold_ok keeps nc==2 pending P4 draft merges; Q4E_FOLD=host opt-in built but unmeasured; first runtime runs 12-17 G1 phases B/C/D — host, fold-host and PHB legs all bit-identical, D1 cost -3.9% decode, fold-host cost ~0; reader pinned-host staging ~270MB only for host-leg configs, none for p2p. DEPLOY NOTE: reader now follows Q4E_XCHG legs — q4e profile env needs Q4E_XCHG=p2p before deploy to keep decode AND prefill on peer copies) |
| P4 | graphs + MTP: multi-source kernel args, recapture, draft_of/mprob Σ over N, #46 vs host-capable fold, diagnostics | 100-200 | medium | build + mock; stress in owner window | DONE 12-17 (packets 0ec1842/c64e775/66d82cb/6dbc7dc; supervisor-verified: test_topo 489/489 + test_rd 174/174 + test_merge 36310/36310 + mock/protocol 12/12 re-run green; build rc=0 377s from the FINAL tree — exe-freshness settled, also settles the P3 question; scope clean — only q4e.cu/q4e_topo.hpp/tests/docs; fold_ok now fold_legs && tok_own && use_graph && Q4E_FOLD!=0, gate order intact (:982/:984); no direct k[1] refs left outside the gate comment; recapture = enforced topology stamp, conservative S5 option; AUDIT/P1 MISLABEL CORRECTED: wms/wcnt/wscale[2] + TREESTAT ts_*[2] are fold/gate flags, not per-card — XT stats were the only pair-shaped diagnostic; supervisor mutation run: all 3 mutants caught — card_argmax >=: 31867/36310 fail, sum-order reversed: 34752/36310 fail, card_pick >=: 2/174 fail; MTP/graph runtime exercised 12-17 G1 window — all serving phases bit-identical, sanity exact) |
| P5 | bench + measurement plan execution | harness only | — | gates in §7 | RAN 12-17 (owner GO 09:22-09:28 UTC, window-g2.sh): G1 re-proof PASS — R1/R2 N=2 bit-identical vs the 12-16 baseline under the P2b-2 build (decode medians 226.5 p2p / 218.0 host; cold prefills 1944.4/1879.7); G2 FAIL — N=3 first runs decode 171.4 (3A fold-off) / 171.8 (3B fold-host) median vs 193 gate, honest stop per §7, no retuning; N=3 correctness gates all PASS (sanity 391, within-N determinism, fold-placement identity 3A==3B, clean load, --batch 1); G4 PASS (peak ~79 W/card, 44 C, no throttling/CUDA errors); G3 partial (N=3 cold prefills 1751.2/1867.0 vs 1862; 64k probe data gap — harness prompt fixed 497 tok); G5 not measured (no MTP-off run, no fan-in instrumentation — data gap). Unit restored + verified serving; RESULTS-g2-2026-12-17.md; exe archived g1/q4e-g2-p2b2-n3proven-23510304.exe. Q2 RULED 12-17: kill rejected — N=3 stays a working capacity-only system at measured speed; speed levers (exact widths / skip card-2 dead group / fused EP router / KV trim) deferred to future experiments. Project at acceptance state. |
| P6 | auto exchange-mode detection: Q4E_XCHG unset → p2p only for N=2 on a pair with positive NVML NVLink evidence (both directions), host otherwise (PHB/SYS/unknown/probe failure, every N>=3); explicit values unchanged; pure decision fn in q4e_topo.hpp + thin NVML probe | 150-400 | low-medium | build rc=0; test_topo goldens (edouble 3 pairs, decision matrix, probe failures) + all suites >= current; runtime proof in a later owner window | DONE 12-17 (packets 4106680/1b94e93/dd3eac3; attempt-1 q4e_topo.hpp diff reviewed and kept with fixes (cctype include, pci_ok parse check); pure pick_legs/classify in q4e_topo.hpp, thin probe_pair in q4e.cu via dlopen(libnvidia-ml.so.1), no link dependency, build.sh checks nvml.h + -ldl; explicit Q4E_XCHG (incl. empty) goes through parse_legs unchanged; test_topo 619/619 (489 + 130 new) + rd 174 + merge 36310 + shard 129 + ep 159 + mock/protocol 12 green; build rc=0 7m11s on the final engine sources; mutation 12/12 caught (p6_mutate.sh); P6-REPORT.md. Open for the window: probe never run on a GPU; check the auto log line on GPU0+1 (NVLink, card to card), GPU1+2 (host), N=3 (host)) |
| P7 | integrate upstream Megla123 main d1fbd26 (22 commits, 32 files: PF QSA2, P2P child check, READ_POWER, first-use alloc, read slicing, T_Q6_KX + new quants, parser, two-agent slots, Titan build) | merge | medium | build rc=0 + all suites + mock + mutation | DONE 12-17 (merge 35c190e; 24 conflict hunks in 5 files; our pick_legs owns exchange mode via pick_exchange, upstream child check + p2p_probe run on its card-to-card legs only, speed demotion rejected, fold-over-host stays Q4E_FOLD=host; T_Q6_KX only on the 2-card FF split; build rc=0 8m43s, test_topo 619 + shard 129 + ep 159 + rd 174 + merge 36310 + protocol 16/16, mutation 12/12 + baseline; P7-REPORT.md. Open for the window: templates now set Q4E_PF_QSA2=1 and Q4E_SLOT_CTX=32768,8192; T_Q6_KX/CKP_LOAD/read slicing default on — re-prove N=2 bits on GPU) |
| P8 | fold-over-host the engine default: Q4E_FOLD unset → host legs fold through mapped host memory (= Q4E_FOLD=host); 0 no fold; other values fold only on all-card-to-card legs; card-to-card unchanged; N-leg form kept (no upstream f_own/f_peer) | 30-60 | low | build rc=0 + all suites + mock + mutation | DONE 12-17 (668a08f/af11766/786cb15; selection now pure topo::fold_host/fold_off/fold_legs in q4e_topo.hpp; test_topo 632 (+13 fold env checks) + shard 129 + ep 159 + rd 174 + merge 36310 + protocol 16/16, build rc=0 8m52s, mutation 12/12 + baseline (p6 mutants do not cover the fold); Q4E.md gains a Q4E_FOLD row; P8-REPORT.md. Open for the window: host-leg configs now page-lock the token table and fold by default — re-prove bits/cost on GPU together with P7's defaults) |

Dependency chain: Decision 0 → P1 (N=2 bit-identical) → P2 → P2b → P3 → P4 → P5. P2 parallel with P1.
Risk ranking: P2b ≫ P1 > P3 > P4 > P2 (audit §9).

## 7. Pre-registered decision gates (P5, owner-approved window)

- **G1 correctness (hard):** 17*23 sanity exact; deterministic heads identical across 3 reps at temp 0.
  **VERDICT 12-17 window: PASS** — sanity 391 exact on all four serving phases; all 12 phase reps bit-identical
  to the 12-16 baseline under p2p (A), host (B), host+fold-host (C) and PHB+host (D); 3-card refusal clean (E).
  D1 cost -3.9% decode (226.4 -> 217.5); evidence RESULTS-g1-2026-12-17.md.
  **RE-PROOF under the P2b-2 build: PASS** (G2 window R1/R2, 12-17) — N=2 bit-identical vs the same baseline at
  p2p (226.5 median) and host (218.0); N=3 within-N determinism + sanity 391 + fold-placement identity (3A==3B).
- **G2 decode:** ≥193 t/s (85% of the 227 baseline), 497-token prompt, 3 reps. Config note: state which
  fold/mode config the number came from (baseline = p2p+fold). Below gate → STOP and report honestly; no
  silent retuning.
  **VERDICT 12-17: FAIL** — N=3 decode median 171.4 (3A, host exchange, fold off, --batch 1, MTP on) /
  171.8 (3B, +Q4E_FOLD=host) vs 193 = 75.7% of the 227 baseline. Honest stop; no retuning. Analysis +
  levers: RESULTS-g2-2026-12-17.md. Q2 RULED 12-17: capacity-only accepted — N=3 is a working system at
  measured speed; levers deferred to future experiments (plan §9).
- **G3 prefill:** report vs 1862 baseline + deep-context probe (64k) as data; no hard gate.
  12-17 data: N=2 cold rep1 1944.4 (R1) / 1879.7 (R2); N=3 cold rep1 1751.2 (3A) / 1867.0 (3B).
  64k probe NOT run — harness prompt fixed 497 tok (data gap).
- **G4 power/thermal:** peaks inside 200 W caps, no throttling.
  **PASS 12-17** — both windows: peaks ~79.5 W/card (G1) / ~79 W (G2 N=3 decode), max 44 C, no throttling,
  no CUDA errors. N=3 cards are not power-bound — the G2 shortfall is padding/double-pass/fan-in, not watts.
- **G5 MTP:** on/off delta at N=3; per-exchange fan-in latency reported (the real MTP risk, §2).
  **NOT measured 12-17** — no MTP-off run at N=3, no fan-in instrumentation (data gap; candidate for the
  next window if the owner pursues levers).
- Anything better than pre-declared values = FLAG for owner, never silently adopted.

## 8. Risks / unverified

- Shape divisibility (Decision 0) — blocking, quantified in §5.
- 3-way flag-sync latency per token (fan-in over N-1 peers, slowest governs) — unmeasured.
- Fold-off configurations change the perf composition of every number (§2 caveat).
- Host staging at deep context 64k+ — bench covered 497-token prefill only.
- Reader p2p leak on PHB-class legs until P3 lands — host-on-PHB unsafe meanwhile.
- Bit-order at N>2: card-order sums mandatory; any deviation = silent bit drift.
- Spin-wait residency: all N graphs must launch together; a delayed card stalls the rest (§3 D5).
- nvcc/toolchain paths on edouble unverified (audit sandbox refused probes) — P2 records them.

## 9. Open questions for the owner

- **Q0 = Decision 0** (§5): MoE split strategy, KV-head policy, GDN heads, vocab. Blocking for P1-N3/P2b. Evidence spike 12-16 (RESULTS-decision0-spike-2026-12-16.md): expert-parallel legal at file level (E=256 is ne2, super-blocks never cross expert boundaries); PLE+token_embd 11.0 GiB host-resident (q4e.cu:255/942-945) -> per-card VRAM 11.37 -> ~8.1 GiB at N=3; KV-head replication is the only legal policy (cache 2x/card; on-card positions 63k -> ~90k Q4 / ~66k Q8-class); hc family needs replication (+0.23 GiB/card); uneven head/vocab splits legal; fan-in microbench +30-43% per exchange (system est ~215-220 t/s > G2 193).
- **Q1.** N ceiling: arbitrary N (vector) or fixed max (e.g. 4)? Interacts with 0a/0c.
- **Q2. RULED 2026-12-17: killing is not an option.** Owner: "I want a working N=3 system, if we have a correct system that sacrifices some speed, it is still a win in terms of capacity. We can always experiment with speed optimizations later on." → capacity-only mode at measured speed (decode median 171.4/171.8 t/s); levers (exact widths, skip card-2 dead group, fused EP router, KV trim) deferred to future experiments.
- **Q3.** Upstream: keep changes on the branch, or prepare a contribution?

## 10. P0 incident note (for the record)

The P0 audit ran as TWO claude sessions: the first dispatch's process survived a cleanup pkill whose pattern
missed it (cmdline shows the ~/.local/bin/claude symlink, not the versions/ path), and the second dispatch
found its deliverable name taken. Claude contained it by writing `NWAY-AUDIT.session-b.md` beside
`NWAY-AUDIT.md` — the two independently reached the same conclusions (corroboration). Lesson recorded:
pgrep/pkill patterns must match how the process ACTUALLY appears in cmdline, and echo text inside the same
command can self-match pkill patterns (bracket-trick covers the pattern string only, not other literals).17 Dec 2026 — fork/main merged into nway-exchange. `fork/main` (`a739b6b`; the 28 ops
commits since `bdb2f60`: the V100/gfx906 repo restructure, `docs/UPSTREAM-README.md`,
`docs/gfx906/*` + `patches/gfx906/*`, the Makefiles, `tools/v100/*`) merged in. Two
conflicts resolved: README.md — main's spec-sheet structure kept and the branch's four
q4e engine highlights transplanted verbatim into a new "q4e engine highlights" section
before Quick start; every docs/Q4E.md anchor those bullets link to verified present
(lines 98, 289, 465); the branch's feature-list/Limits/News edits were not transplanted
(main removed those sections; the facts live in docs/Q4E.md and a pointer line keeps
them discoverable). engine-q4e/build.sh — the branch version taken: `${ARCH:-sm_70}`
+ the Titan sm_61 path + the NVML header check + `-ldl`; main's single line (sm_60 ->
hardcoded sm_70) is subsumed. q4e_win.cuh auto-merged clean: main's `Q4E_GFX906`
guard in `k_l2` sits correctly; the macro is undefined on the sm_70 builds
(evaluates 0, the PTX prefetch path stands) and defined by the gfx906 HIP command
(`-DQ4E_GFX906=1`, docs/gfx906/PORTMAP.md). Merge gates (build, suites, mutation
15/15, mock+protocol, phase-A spot identity) and their results:
MERGE-forkmain-REPORT.md.
