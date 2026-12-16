# PLAN — N-way exchange generalization for the q4e engine

Status: PROPOSED (owner review pending) — 2026-12-16
Target board: edouble, 3x V100-SXM2-16GB (GPU0+1 NVLink NV6 pair; GPU2 adapter-mounted, PHB/SYS legs)
Repo: ~/llmstuff/scream-p100-q4e — work on branch `nway-exchange` in worktree `~/llmstuff/scream-p100-q4e_wt`; prod tree stays on main, read-only to all packets.

## 1. Goal and prize

Generalize q4e tensor-split exchange from the hardwired 2-card pair to N cards, first target N=3.

- 48 GiB pool: ~10.6 GiB weights per card instead of 15.9 → real on-card KV headroom (the pair runs 2.86 GB free total today, KV tiered to host).
- Q8-class quants (~35-40 GiB) become servable.
- Performance envelope pre-registered from the 12-16 probes (section 2).

## 2. Measured envelope (edouble, 2026-12-16, same harness/prompt)

| leg | exchange mode | decode | prefill (497 tok) | status |
|---|---|---|---|---|
| GPU0+1 NVLink | p2p NVLink | 227-229 t/s | 1862 t/s | baseline |
| GPU0+2 UPI/TNS | host staging | 213.9-219.5 t/s (~95%) | 1737.8 t/s (~93%) | stable, correct |
| GPU1+2 PHB | p2p PCIe | crash | 40+ s then fault | unusable |

Key facts:
- Exchange volume is KB-class activation partials → latency-bound, not bandwidth-bound → host-RAM staging is near-parity.
- `cudaDeviceCanAccessPeer` LIES about DMA reliability on this Haswell-EP board (PHB leg: CanAccessPeer=OK, runtime crash). The engine must never infer p2p safety from it.
- `Q4E_XCHG` env already switches host vs card-to-card exchange (q4e.cu:986).

Evidence: RESULTS-split3-2026-12-16.md, RESULTS-pair-probe-2026-12-16.md, bench CSVs + logs in edouble `~/myprojects/scratch/edouble-stage/`.

## 3. Design (pre-registered)

- **D1 — exchange topology:** host staging (Q4E_XCHG=host) is the uniform default for every leg. p2p stays an opt-in per-deployment choice for NVLink-confirmed legs only (owner sets the mode; engine does not auto-probe CanAccessPeer for safety decisions — the PHB crash lesson).
- **D2 — card container:** `Card k[2]` (q4e.cu:940) becomes an N-sized container; every direct `k[0]`/`k[1]` reference becomes indexed/looped.
- **D3 — slot/flag arrays:** `rs[2]`/`rf[2]`, flag offsets (`2*sb + 128*c`), and `(1-c)` complement indexing generalize to N arrays + a topology function. Leading candidate: all-to-all through host (each card publishes its partial to its own host slot; consumers read the N-1 slots they need). Ring is the alternative; the P0 audit dataflow map decides with evidence. Pre-registered default: all-to-all via host, unless the audit shows fold/argmax routing requires pairwise structure.
- **D4 — placement:** layer distribution generalizes to N (40 layers → 14/13/13); per-card KV tier math adjusts (today: 11 layers host-tiered for the pair).
- **D5 — graphs/MTP:** per-card CUDA graph loops → N; MTP drafter+verify multiplies exchanges per token — measured at N=3 (unverified risk).
- **D6 — device parsing:** kill the silent clamp (split-3 evidence: `gpu [0,1,2]` → third device silently ignored, no error). P0 locates the clamp (engine side or Strata server.py side).

## 4. Change surface (from 12-16 grep; P0 refines to file:line)

- `q4e.cu` (4524 L): `setup_exchange` 1176-1238 (CanAccessPeer 1180-81; host alloc `2*sb+256` mapped|portable 1190; c<2 slot loops 1197-1212 with `r_slot8=(1-c)*s8`, `x_flag=2*sb+128*c`, `r_slot=(1-c)*sb`, `r_flag=2*sb+128*(1-c)`; `rs[2]`/`rf[2]` 1217-18; `EnablePeerAccess(k[1-c])` 1222; `x_slot=rs[1-c]` 1234; `f_peer=k[1-c].f_own` fold 1238). c<2 loops at 999/1197/1205/1220/1229/1233. k[0]/k[1] refs at 1051, 1151-52, 2462, 2469, 2659, 2743, 2766, 2797-2809, 2846 (embed memcpys, layer walks, KV math, drafter).
- `q4e_pf_read.cuh` (1113 L): **53 pair refs** — the read-side hotspot.
- `q4e_win.cuh`: 1 ref. `q4e_pf.cuh`: 1 ref. `q4e_kern.cuh`, `q4e_fast.cuh`, `q4e_serve.cpp/hpp`: 0.
- Device-parse location: unknown (no pair patterns in serve) — P0 question 1.
- `q4e_mock.cpp` (245 L): CPU mock — P1 gate depends on its exchange coverage; P0 question 7.

## 5. Hard constraints

- **C1 — prod adjacency:** the live unit's exe IS `engine-q4e/build/q4e` inside the prod tree. Never rebuild in-tree; never touch prod `build/`; all builds land in the worktree. Prod tree read-only to every packet.
- **C2 — git:** no pushes (repo is 1 ahead of origin/main). Commits with inline identity jasper / jasper046@codeofthegeeks.com. No AI co-author trailers.
- **C3 — comment hygiene:** comments describe current state only (owner standing rule 2026-12-16).
- **C4 — GPU discipline:** no engine runs/benches on edouble GPUs without an owner-approved window, unit stopped, and 0 MiB verified. Builds are CPU-only but heavy (6-10 min, ~3 GB RAM per build.sh; its warning about building beside a loaded engine does not apply at edouble's 121 GB RAM, but P5 benches always need the owner window).
- **C5 — owner deploys:** nothing merges, deploys, or restarts. Hand-off = branch + report.
- **C6 — packet discipline:** one contained task per hand-off; verify the delivery on disk before dispatching the next; fresh session per packet (no `--continue` across packets).

## 6. Work packets (ledger — status updates commit with the packet)

| pkt | goal | files | gate | status |
|---|---|---|---|---|
| P0 | Audit: dataflow map, clamp location, pair inventory (file:line), mock coverage, build recipe, change-surface estimates | read-only; writes only to scratch `nway-audit/` | NWAY-AUDIT.md on disk; every claim carries file:line | OPEN (dispatch first) |
| P1 | Exchange core: N container, setup_exchange, slot/flag arrays, topology (D1-D3) | q4e.cu (+ mock) | worktree build clean (sm_70); mock tests pass; N=3 indexing unit checks | OPEN |
| P2 | Device parsing + placement (D4, D6) | q4e_serve.cpp, q4e.cu init | N=3 parse/placement checks on CPU/mock; GPU load test only in owner window | OPEN |
| P3 | Read-side kernels + fold (q4e_pf_read.cuh 53 refs, win/pf, f_peer) | kernels | build + mock pass | OPEN |
| P4 | Graphs + MTP at N (D5) | q4e.cu graph/drafter paths | build + mock; exchange stress only in owner window | OPEN |
| P5 | Bench + measurement plan execution | harness only | gates in section 7 | OPEN |

## 7. Pre-registered decision gates (P5, owner-approved window)

- **G1 correctness (hard):** 17*23 sanity exact; deterministic heads identical across 3 reps at temp 0.
- **G2 decode:** ≥193 t/s (85% of the 227 baseline), 497-token prompt, 3 reps. Below → STOP and report honestly; no silent retuning.
- **G3 prefill:** report vs the 1862 baseline + deep-context probe (64k prompt) as data; no hard gate (chunked path unverified at depth).
- **G4 power/thermal:** peaks inside the 200 W caps, no throttling.
- **G5 MTP:** on/off delta reported at N=3.
- Anything better than pre-declared values is a FLAG for the owner, never silently adopted.

## 8. Risks / unverified

- 3-way flag-sync latency per token could erode the ~5% gap (unmeasured).
- MTP draft+verify exchange multiplication at N=3 (unmeasured).
- Host staging at deep context 64k+ (bench covered a 497-token prefill only).
- q4e_pf_read.cuh pair semantics (fold/argmax routing) may run deeper than the count suggests — P0 quantifies.
- PHB-class crashes prove platform DMA can fault despite capability OK → D1 config-driven mode is the mitigation.

## 9. Open questions for the owner

- **Q1.** N ceiling: generalize to arbitrary N (vector container), or a fixed max (e.g. 4)? Plan assumes a vector with placement validating N against layer count.
- **Q2.** If P5 G2 fails (decode < 193 t/s): kill the 3-way serving idea, or keep it as a capacity-only mode (Q8 quants / deep KV) at the measured slower speed?
- **Q3.** Upstream: keep changes local (branch), or prepare a contribution for the upstream lineage? (Repo has an origin; push rules are the owner's call.)