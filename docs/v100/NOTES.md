# Scream-v100 bring-up — edouble (2x Tesla V100-SXM2 16 GB, sm_70, CUDA 12.9)

Branch `v100` off `gfx906`. Written incrementally; a section without numbers means that step did not run yet.

## 0. Machine
- GPU0 V100-SXM2-16GB (NUMA 0, CPUs 0-13,28-41), GPU1 V100-SXM2-16GB (NUMA 1, CPUs 14-27,42-55), GPU2 Quadro P1000 (display, excluded:
  every run uses `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1`).
- `nvidia-smi topo -m`: GPU0<->GPU1 **NV6** (6 bonded NVLinks, 25.8 GB/s each per direction). 56 threads, 121 GiB RAM.
- The two V100s sit on **different NUMA nodes** — the host-ring buffers of one card are cross-socket for the other.

## 1. Build (`Makefile.v100`)
- `make -f Makefile.v100 -j4` -> `build-v100/strata-split-2`. nvcc 12.9, host g++-13, `-gencode arch=compute_70,code=sm_70`.
- No HIP, no `engine/src/gfx906/` shim: the Makefile lists the CUDA sources explicitly (same set as engine/CMakeLists.txt's CUDA target).
- **Compute paths = FNX_ARCH=60 (the P100 paths), code generated for sm_70.** Upstream's `FNX_ARCH=70` selects the Volta
  tensor-core expert tiles (moe_mma.cu), which have no kernel for this model's repacked experts; the task brief says "no tensor
  cores on these paths". A new macro `FNX_CARD_ARCH=70` is what `check_cards()` demands of the card (model.cpp, 5 lines),
  so the card check still refuses a non-sm_70 GPU.
- `FNX_HOSTRING=1` exactly as upstream's CMake (see section 4: the CUDA tree has no other exchange path).
- Selftest on CUDA: upstream wires `src/selftest.cu` only into the HIP build. `-DFNX_CUDA_SELFTEST=1` calls the same
  `selftest_card()` per card from `check_cards()` when `FNX_SELFTEST=1`; `engine/src/v100/selftest_compat.h` maps the five
  `hip*` calls of the test harness to their `cuda*` twins. Tests, references and tolerances untouched.
- FNX_WAIT_STATS on CUDA: the gfx906 counters live in the HIP shim's spin-wait kernel. On CUDA the cross-card waits are the
  driver's `cuStreamWaitValue32`, which has no timeout (a deadlock would hang, not time out). `engine/src/v100/wait_stats.cpp`
  is linked with `-Wl,--wrap=cuStreamWaitValue32_v2`: each wait is bracketed by two events, the report gives count, total
  stall time, histogram, `stalls_ge_1s` and `pending` (unsatisfied at report time). The gfx906 report in prefill.cu is
  `#if FNX_HIP` now; the CUDA one replaces it. Engine sources otherwise untouched.

## 2. Model
- `/mnt/nvme/modelstore/llm/qwen4-35b-a3b-udxl/Qwen4-35B-A3B-UD-Q4_K_XL.gguf`: 36,239,364,256 bytes, sha256
  `fbb5c8fdc6f1b66b1c478687614428efa688ab34cd25a27e551c30dc6f9f595b` — **verified, matches** (2026-12-07).
- Tokenizer for the drivers: `tools/v100/mkvocab.py` writes vocab.json from the GGUF itself (not committed, 16 MB).

## 3. Build result
- **sm_70 compiles everywhere: no errors in any file.** Only nvcc warnings (`#549-D` "used before its value is set" in
  dense.cuh's lambdas for the SEG=false instantiations — dead branch, 32 warnings, nothing else). STOP condition 7 not hit.
- Wall time: ~40 min at -j4; `kernels_p2` alone ~25 min in cicc (the long pole, as on gfx906).
- One Makefile fix during the build: nvcc does not take `-Wl,...` on the link line -> `-Xlinker --wrap=cuStreamWaitValue32_v2`.
- Binary `build-v100/strata-split-2` (61 MB); `__wrap_cuStreamWaitValue32_v2` linked, the real symbol resolved from libcuda.

## 4. First load (65,536 ctx, spec 2): selftest passes, then the warm-up hangs in the first decode window
- `FNX_SELFTEST=1`: **passed on both cards** — "card N: wmma, expert tile, dense product, dp4a, recurrent step against a scalar
  reference" (selftest.cu unchanged, tolerances unchanged).
- Load: weights placed in 18 s; free VRAM per card: 8,561 MiB after the model, 961 MiB after the arena (the arena takes the rest:
  K/V pool 613 own pages = 117,696 positions, up to 780,864 by lending expert slots). PLE (10,986 MiB) + token_embd locked in RAM.
- Prompt-path warm-up (1,100 tokens, the cuStreamWaitValue32 exchange) **completes**.
- `warm: verify windows ...` (the decode window: kernels store tagged words into host mailboxes and spin on the peer's) then
  **never finishes**: both GPUs at 100 % for >15 min, no window error thrown. Every device spin has a ~2.6 s clock64 timeout but
  per element, so a peer that never writes costs (elements per thread) x 2.6 s per exchange — effectively a hang.
- Not lazy loading alone: cuda-gdb (launched as parent; ptrace_scope=1 forbids attach) showed the main thread in
  `cuModuleGetFunction` (CUDA 12's default `CUDA_MODULE_LOADING=LAZY`, which NVIDIA documents can deadlock spinning
  producer/consumer kernels; upstream's inkling2 engines `setenv(...EAGER)`, the split engine does not). With
  `CUDA_MODULE_LOADING=EAGER` (now in profile-v100.json) the same hang remains.
- Not the host-memory primitive: `tools/v100/probe/hostring_probe.cu` (the engine's pattern: volatile tagged 64-bit stores into the
  other card's page-locked mapped portable mailbox, volatile spin on one's own) **passes** on these two V100s: 4,096 words x 200
  rounds, 18.6 us mean per round trip (fence 20.3 us), 64 words x 1,000 rounds 14.1 us; no timeouts, no torn words.

## 5. Root cause of the hang: a warp-synchronous shuffle in `k_hc` (hc.cuh) — fixed with a live-lane member mask
- cuda-gdb, launched as the parent with `FNX_WARM_PF=0` (upstream's own debugging switch) and EAGER loading, interrupted in the
  hang: on **both** cards the only kernel resident is `k_hc<1, true, false, false>` (the hyper-connection read, 56 blocks x 544
  threads, one grid barrier), and **only the 28 odd blocks** (row group 1) are still resident; the even blocks are gone.
- Row group 1 holds rows 128..259 (LR=256 lo rows + HC=4 inject rows): 132 rows x 4 lanes = 528 live threads of 544. In warp 16,
  lanes 0-15 are the inject rows and run `for (o = 1; o < 4; o <<= 1) acc += __shfl_xor_sync(0xffffffff, acc, o)`; lanes 16-31
  are past the rows and skip both branches. On sm_60 the member mask does not make the warp wait; **from sm_70 on (independent thread
  scheduling) `shfl.sync` waits for every lane the mask names**: the 16 lanes wait forever, the odd blocks never reach the grid
  barrier, the even blocks time out of it (err bit 4) and exit, and the odd blocks stay. No timeout covers a shuffle: a true hang.
- `tools/v100/probe/its_probe.cu` reproduces it in 20 lines: **hangs** built `compute_70 -> sm_70`, **also hangs** built
  `compute_60 -> sm_70` (NVIDIA's documented "Pascal scheduling" opt-in does not cover shfl.sync's mask on CUDA 12.9 — tried
  because it would have needed no source change; Makefile.v100 keeps `PTX ?= 70`), **completes with the right sums** with the fix.
- **Fix (hc.cuh, CUDA only; the HIP build keeps 0xffffffff):** `lmask = __ballot_sync(0xffffffff, live)` taken where the block is
  converged, used as the two reductions' member mask. Liveness is per row = per 4 consecutive lanes and the xor-1/xor-2 reduction
  stays inside those 4 lanes, so the same lanes add the same values in the same order as on a P100: **bit-identical arithmetic**, no
  tolerance or kernel semantics touched. A full warp still gets 0xffffffff. Rebuild: only `kernels_p3.o` (hc_read lives in part 3).
- Note for the Makefile: `kernels_p%.o` depends on kernels.cu only — a header edit needs the part's object deleted by hand.

## 6. Smoke (drive.py, profile-v100.json, 65,536 ctx, spec 2)
- Load 58 s to READY (page cache warm). Selftest passed on both cards (again, with the fix).
- Warm-up: prompt path, verify windows 1..16 rows, draft windows: all complete. Free VRAM per card at READY: **567 MiB** (the arena
  takes the rest by design; the K/V pool grows into expert slots).
- `"The capital of France is"` -> **" Paris. The capital of France is not London. ..."** (32 tokens). STOP mid-reply -> `finish=cancel`. PASS.
- 32 tokens at 201 tok/s (drafts 16/23 accepted), 5-token prompt 13 ms.
- FNX_WAIT_STATS (cuStreamWaitValue32, whole load incl. the 1,100-token warm read): 396 waits, 0 >= 1 s, 0 pending, max 32 ms.

## 7. Bench, 65,536 ctx, spec 2 (tools/v100/bench.py; logs in ~/v100-work/logs/bench-s2-65k.*)
pp = prompt tokens read / read time (the engine's DONE line); tg = generated / decode time. Free VRAM at READY and after depth: 567 MiB/card.

| round | prompt | pp tok/s | gen | tg tok/s | drafts acc/off |
|---|---:|---:|---:|---:|---|
| smoke "The capital of France is" | 5 | — | 16 | 184.1 | 7/12 — " Paris." |
| pp_3k (fresh) | 3,041 | **3,680** | 8 | 164 | |
| pp_3k_b (fresh, other text) | 3,002 | **3,150** | 8 | 163 | |
| tg_shallow (pumps) | 13 | | 395 (EOS) | **272.9** | 273/315 |
| tg_shallow_2 (refrigerator) | 15 | | 512 | **189.3** | 242/381 |
| depth_fill (fresh) | 60,501 | **4,292** | 4 | | |
| depth_decode (49,152 reused + 11,359 read) | 60,511 | 3,505 | 128 | 384 (repetitive text, 113/122 drafts) | |
| needle q1 (fresh read) | 57,115 | 3,959 | 30 | 205 | **PASS** AMBER-HERON-7319 |
| needle q2 (49,152 reused) | 57,119 | 3,101 | 11 | 190 | **PASS** locker 46 |
| needle q3 (fresh read) | 57,116 | 3,940 | 23 | 180 | **PASS** Vellmar |

Needle QA 3/3 at 57k (distinct text: repo docs + man pages, needles at 5/48/88 %, look-alike decoy code at 30 % correctly ignored).

### FNX_WAIT_STATS per request (cuStreamWaitValue32 waits of the prompt path, both cards; the line before each request's slot line)
| request | waits | >= 1 s | pending | max ms | summed stream-wait s |
|---|---:|---:|---:|---:|---:|
| pp_3k (3,041 tok) | 396 | **0** | **0** | 78.8 | 1.56 |
| pp_3k_b (3,002 tok) | 396 | **0** | **0** | 78.8 | 1.55 |
| depth_fill (60,501 tok) | 10,616 | **0** | **0** | 312.5 | 25.8 |
| needle q1/q3 (57k fresh) | 9,912 | **0** | **0** | 323.8 | 25.4 |
| decode-only requests | 0 | — | — | — | — |

There is no gfx906-type queue-sharing deadlock: 0 waits of 1 s or more and 0 left pending in any request (gfx906 two-logical-card
build: 36 timeouts of ~4.5 s per 3k prompt). On CUDA these waits are the driver's stream memory ops with no timeout, so a deadlock
would show as `pending` > 0 and a hang; neither happened in 23,840 + waits. The summed wait time exceeds the read time because
several streams per card wait at once (pipeline waits for the other card's chunk), not stalls.

## 8. Spec 0 vs spec 2 (65,536 ctx)
The engine refuses `--spec 0` with a draft layer loaded ("K must be 1..15 (0 only without a draft layer)"), and its n-gram lookup
drafts are on by default (`--lookup 15`). Pure one-token decode = no `--mtp`, `--lookup 0` (`BENCH_NODRAFT=1`).

| decode mode | tg_shallow (395 tok, EOS) | tg_shallow_2 (512) | decode at 60.5k depth | pp_3k | 60.5k fill |
|---|---:|---:|---:|---:|---:|
| spec 0, no lookup (pure) | **146.2** | **146.2** | 137.9 | — | 4,386 |
| spec 0 + lookup 15 (no MTP) | 221.6 | 147.9 | (413, repetitive) | 3,734 | 4,403 |
| **spec 2 + MTP nextn + lookup 15** | **272.9** | **189.3** | (384, repetitive) | 3,680 | 4,292 |

Spec 2 = +29..87 % over pure one-token decode at shallow depth. The "repetitive" depth_decode prompt (the gfx906 bench's
fill sentence) is n-gram-lookup heaven; the realistic depth decode figures are the needle answers (below).

## 9. Context scaling (spec 2; the arena lends expert slots to the K/V pool past its own pages)
| --max-context | free VRAM/card at READY | K/V own pages (positions) | fill read | fill pp tok/s | needle (fresh read) | needle 3/3 | tg at depth (needle answers) |
|---:|---:|---|---:|---:|---|---|---|
| 65,536 | 567 MiB | 613 (117,696) | 60,501 | 4,292 | 57,115 tok @ 3,959 | **PASS** | 180-205 |
| 131,072 | 385 MiB | 765 (146,880) | 124,301 | 4,113 | 120,972 tok @ 3,921 | **PASS** | 152-183 |
| 262,144 | 383 MiB (369 after) | 763 (146,496) | 250,801 | 3,749 | 241,789 tok @ 3,487 | **PASS** | 122-184 |
| 524,288 | 381 MiB (363 after) | 734 (140,928) | 503,801 | 2,958 | 484,908 tok @ 2,057 | **PASS** | 116-134 |
| **786,432** | 377 MiB (365 after) | 551 (105,792), up to 768,960 by lending | 764,501 | 2,127 | 729,705 tok @ 1,043 | **PASS** | 57-71 |

Shallow tg unchanged by the context size (272-273 / 188-189 at every ctx). pp_3k at 131k: 3,664 / 3,128.
**Max stable context: 786,432** (upstream's own 2x P100-16 GB profile value): loads, fills 764,501 tokens, answers the needle
3/3 at 729,705 tokens, VRAM steady at ~365-377 MiB free per card from READY to the end. Not tried above 786,432 (the pool's
ceiling with every expert slot lent is ~769k-810k positions depending on --max-context).

### Long-context wait stats (the fresh reads > 20k tokens; per request)
| ctx | read tokens | waits | >= 1 s | pending | max wait ms (cumulative) | read s |
|---:|---:|---:|---:|---:|---:|---:|
| 65k | 60,501 | 10,616 | 0 | 0 | 312 | 14.1 |
| 131k | 124,301 | 21,944 | 0 | 0 | 322 | 30.2 |
| 262k | 250,801 | 43,268 | 0 | 0 | 518 | 66.9 |
| 524k | 503,801 / 484,908 | 87,080 / 84,252 | 6 / 136 | 0 | 1,081 / 1,347 | 170 / 236 |
| 786k | 764,501 / 729,705 | 132,392 / 126,732 | 128 / 360 | 0 | 2,534 / 3,510 | 359 / 700 |

Waits of 1 s and more appear only past 262k and grow with depth: one 2,048-row chunk's attention over 500k-760k keys takes
seconds, and the other card's stream waits for it (the wait is for work in flight, every one completes: pending 0, no hang, right
answers). This is not the gfx906 class (waits that never complete and time out at ~4.5 s at 3k tokens): at the 3k prompt there are 0.

## 10. NVLink / P2P (step 4)
- The cards **can** peer: `cudaDeviceCanAccessPeer` 0->1 = 1, 1->0 = 1; `nvidia-smi topo -m` NV6 (6 links x 25.8 GB/s).
- **The engine never uses it on CUDA.** In this tree the card-to-card exchange exists only as `FNX_HOSTRING=1` (page-locked host
  mailboxes): upstream's engine/CMakeLists.txt hard-codes `FNX_HOSTRING=1` for the CUDA target, the CUDA peer-ring sources are not in
  the release (`peer_probe.hpp` is declared but `peer_probe.cu` is absent; `#if !FNX_HOSTRING` survives only in model.cpp's
  IOMMU/BAR1 checks), and `FNX_PEER` / `FNX_PF_RCCL` are compiled only under `FNX_HIP` (engine.cu: "FNX_PEER (AMD only ...)").
  The log says so at every load: "HOSTRING build: ... peer access is never enabled, no peer probe, IOMMU and BAR1 checks skipped".
  => **peer ON vs host-ring cannot be measured in the engine**: only one path exists. Building `FNX_HOSTRING=0` would mean writing
  the CUDA peer ring — a port, out of scope (STOP rule: no kernel semantics hacks).
- What NVLink would buy, measured with `tools/v100/probe/hostring_probe.cu` (the engine's exchange pattern: tagged 64-bit volatile
  stores into the other card's mailbox, volatile spin on one's own; a round = both cards' kernels + host sync, so ~10 us is launch
  overhead):

| words per exchange | host-ring (pinned host, cross-NUMA) | P2P over NVLink (VRAM mailboxes) |
|---:|---:|---:|
| 64 | 13.6 us | 11.5 us |
| 4,096 | 19.6 us | 12.3 us |
| 65,536 | 103.8 us | 25.2 us |

  A decode row's ring sum is N/2 = 1,024 pair-words per card, i.e. the 64-4,096 band: NVLink saves a few us per exchange; with the
  window's ~100 exchanges that bounds the decode gain at roughly 0.3-0.7 ms of a ~7-10 ms round (~5 %). The prompt path's bulk
  exchanges are copy-engine copies and would gain more (4x at 64k words), but they overlap compute already (pp ~3.7k tok/s).
  Worth it only as a later project: a CUDA `FNX_PEER` port (the HIP peer path in src/hip/peer.h is the template).

## 11. llama.cpp, same file, same box (step 6)
- No Qwen4-capable llama.cpp ran here: `~/llama.cpp` (afe77e18f) refuses the GGUF ("unknown pre-tokenizer type: 'qwen4'");
  `/mnt/nvme/qwen4/build-cuda` dies with "Illegal instruction" (built `GGML_NATIVE=ON` on another CPU; this one is a Broadwell
  E5-2690 v4, no AVX-512). Built upstream master `a9d9b7e webgpu : use Taylor series for webgpu ELU, XIELU, and EXPM1 (#33867)` in ~/v100-work/llama.cpp: CUDA 12.9, `CMAKE_CUDA_ARCHITECTURES=70`, native CPU.
- `llama-server -m <UD-Q4_K_XL> -ngl 999 -c 65536 -cb -np 1 -fa on`, with MTP: `--spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf
  -ngld 999 --spec-draft-n-max 2`. Everything on the GPUs (12.4 / 15.8 GiB used). Same prompts (tools/v100/llama_bench.py,
  `cache_prompt=false`, temperature 0); figures from the server's own timings.

| | llama.cpp no draft | llama.cpp MTP (n-max 2) | **Scream-v100 spec 0 (pure)** | **Scream-v100 spec 2 (MTP + lookup)** |
|---|---:|---:|---:|---:|
| tg_shallow (pumps) | 81.3 | 106.2 | 146.2 | **272.9** |
| tg_shallow_2 (refrigerator) | 81.1 | 108.8 | 146.2 | **189.3** |
| pp_3k fresh | 2,646 | 2,356 | 3,734* | **3,680** |
| pp_3k_b fresh | 2,930 | 2,562 | 3,249* | **3,150** |
| fresh 60.5k read | 2,579 | 2,116 | 4,386 | **4,292** |
| decode after the 60.5k read (repetitive) | 65.2 | 96.8 | 137.9 | 384 (lookup) |
| max context on 2x16 GB | 65,536 set (fits) | | | **786,432 (needle 3/3 at 730k)** |
\* the spec-0-with-lookup load; pure spec 0 did not rerun pp (the prompt path does not depend on the draft mode).

Scream-v100 vs llama.cpp, best of each: **decode 1.7-2.6x** (189-273 vs 106-109), **prompt 1.2-1.7x** (3,150-3,680 vs
2,562-2,930 at 3k; 4,292 vs 2,579 at 60k), and 12x the context.

## 12. Results summary (definition of done)
| gate | result |
|---|---|
| sm_70 compile | **clean**, every file (32 nvcc warnings, same dead-branch pattern). Makefile.v100, no HIP/gfx906 shim |
| model | UD-Q4_K_XL, sha256 fbb5c8fd...9f595b **verified**; served this tier (no Q4_K_M fallback needed) |
| FNX_SELFTEST=1 | **pass, both cards** (wmma, expert tile, dense product, dp4a, recurrent step) — tolerances untouched |
| Volta bug found + fixed | k_hc full-mask `__shfl_xor_sync` from 16 of 32 lanes -> hang under ITS; live-lane mask, bit-identical math |
| FNX_WAIT_STATS, pp_3k | **0 waits >= 1 s, 0 pending** (396 waits, max 79 ms) — no gfx906 queue-sharing deadlock |
| tg spec 0 / spec 2 | 146.2 / **189.3-272.9** tok/s (65k ctx; unchanged up to 786k ctx at shallow depth) |
| pp_3k fresh | **3,150-3,680** tok/s |
| depth | 60.5k fill 4,292; 124k 4,113; 251k 3,749; 504k 2,958; 765k 2,127 tok/s |
| max stable ctx | **786,432** (~365-377 MiB free/card throughout) |
| needle QA | **3/3** at 57k, 121k, 242k, 485k and **730k** |
| smoke | "The capital of France is" -> **" Paris."**; STOP -> cancel |
| NVLink | P2P capable (NV6) but **the engine's CUDA tree is HOSTRING-only** — no peer path to switch on; probe: P2P 1.2-4x faster per exchange, est. <= ~5 % decode gain |
| llama.cpp same file | no-draft 81 / MTP 106-109 tg, 2,356-2,930 pp_3k — Scream-v100 wins by 1.7-2.6x tg, 1.2-1.7x pp |

### Reproduce
```sh
make -f Makefile.v100 -j4                                    # build-v100/strata-split-2 (~40 min, kernels_p2 ~25 min)
python3 tools/v100/mkvocab.py <model.gguf> ~/v100-work/prep/vocab.json
cd tools/v100 && python3 drive.py --profile profile-v100.json --prompt "The capital of France is" --max-new 32 --stop-test
BENCH_SPEC=2 BENCH_CTX=65536 BENCH_FILL=5500 BENCH_ROUNDS=smoke,pp,tg,depth,needle BENCH_NEEDLE=<mkneedle.py 60000 out> python3 bench.py
BENCH_NODRAFT=1 BENCH_SPEC=0 ... python3 bench.py          # pure one-token decode
```
Runtime env that matters: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1` (the P1000 display card stays out),
`CUDA_MODULE_LOADING=EAGER` (not the cause of the hang, kept: lazy loading is documented to deadlock spinning kernels),
the rest is upstream's 2x P100-16 GB profile (`FNX_ARENA=1`, `FNX_EXPERT_RAM_GIB=0`, ...) plus `FNX_PLE_RAM=1`.

### Follow-ups
- ~~Audit the other P100 kernels for the full-mask-in-divergent-code pattern~~: done in section 13 (0 new sites); --batch 2 and
  FNX_CPU_EXPERTS verified on sm_70 in section 14; FNX_DFLASH2 still unverified (no drafter GGUF).
- Makefile.v100: `kernels_p%.o` should depend on the .cuh headers.
- A CUDA `FNX_PEER` (NVLink) exchange, if the ~5 % decode headroom is wanted.

## 13. Task M, part A: static audit of every warp primitive in engine/src (the k_hc class)
Scope: every `__shfl*_sync`, `__ballot_sync`, `__any_sync`, `__match_any_sync`, `__syncwarp`, and every call of the warp-reduce
helpers built on them (`wsum`/`wmax` kernels.cu:57, `pf_wsum`/`pf_wmax` prefill.cu:64, `d2_wsum`/`d2_wmax` dflash2.cu:32,
`pa_warp_sum`/`pa_warp_max` p100_attn.cuh:21, `job_store` moe.cuh:637, `selc_scan` qsa.cuh:561, `rr_topk_fast`/`rr_fast_pick`
moe.cuh:254/300, `cache_plan` moe.cuh:24, `pf_plan` p100_moe_rows.cuh:972, `q8_block`/`h_block` hc.cuh:93/100). 171 primitive
call sites (excluding the HIP shim in src/hip and the `#define` remaps in kernels.cu/moe_mma.cu, which are `FNX_HIP`-only); no
inline-PTX `shfl`/`vote`/`bar` anywhere; ggml's vecdotq.cuh (the only ggml header the kernels use for math) has none. Each site
was read with its enclosing scopes (script: ~/v100-work/audit/scopes.py) and every condition / early return / loop bound between
the kernel entry and the primitive was classified as lane-dependent or warp-uniform.

Classes: (i) full mask and every lane of the warp reaches the call (conditions above it are warp- or block-uniform; lane-dependent
work is gated by a `live`-style flag with the shuffle outside it); (ii) the mask names lanes that may not reach it (V100 hang
risk, the k_hc class); (iii) already live-lane-masked; (n/c) not compiled in this build (`FNX_ARCH=60`).

| file:line | primitive / helper | what keeps it convergent | class | reachable under divergence? |
|---|---|---|---|---|
| hc.cuh:250, 270 | `__shfl_xor_sync(lmask)` (k_hc read, inject / lo rows) | Task L fix: `lmask = __ballot_sync(~0, live)` at hc.cuh:226 | **(iii)** | yes, by design (16 of 32 lanes in warp 16) — masked |
| hc.cuh:226 | `__ballot_sync(~0)` | taken before the `live` branch, block converged | (i) | no |
| hc.cuh:196 | `wsum` under `if (grp == 0)` | `grp = vb % H_RG` is block-uniform | (i) | no |
| hc.cuh:209-210, 336-337, 379-380 | `q8_block`/`h_block` -> `wmax` | warp-strided item loops; inject items are warp-uniform (`inj_item`), `active` only gates the store (upstream comment: "every lane runs the same path") | (i) | no |
| hc.cuh:430, 520 | `__shfl_xor_sync` (k_hc up, DUAL and single) | unconditional; `ulive` clamps the operands (`ulive ? uj : 0`), only the store is gated | (i) | no |
| hc.cuh:462, 546 | `wmax`/`wsum` | `for (w = warp; ...)`, `if (warp < T)` | (i) | no |
| kernels.cu:85, 95, 135, 405, 2495 | `block_sum`/`block_max`/quantize `wsum`/`wmax` | whole block, no guard | (i) | no |
| kernels.cu:225 | mmvq `__shfl_xor_sync` | after the `if (live)` loop; `j >= n` break with `n = jb.n` block-uniform | (i) | no |
| kernels.cu:268, 311 | gemv `wsum` | `row` per warp/block (`if (row >= rows) return` uniform), `if (warp < WPR)` | (i) | no |
| kernels.cu:356-357, 1071, 1940-1941 | top-k / argmax butterflies | whole warp (`t >= T` return is per warp) | (i) | no |
| kernels.cu:477-487 | GDN step `__shfl_xor_sync` | whole block, `for t < T` uniform | (i) | no |
| kernels.cu:614, 617 | decode attention `wmax`/`wsum` | `hh = warp + k*...; if (hh >= nh) break` per warp | (i) | no |
| kernels.cu:1846 | k_cvec | `if (add) return` is a kernel argument | (i) | no |
| kernels.cu:1877, 1918 | q8 K/V append `wmax` | `NKVH*HD` and `HD` multiples of 32: whole warps iterate together | (i) | no |
| prefill.cu:158, 213, 257 | `pf_wsum` | `if (!w_inj) return` is an argument; loops' trailing lanes finish before the reduce | (i) | no |
| prefill.cu:306-307 | k_pf_top10 | `t >= C` return per warp | (i) | no |
| prefill.cu:355 | k_pf_fill `__ballot_sync` | loop over `p0 < P` uniform; `mine` is the ballot's predicate | (i) | no |
| moe.cuh:24-232 (13 ballots, 11 `__syncwarp`) | `cache_plan` incl. **FNX_CPU_EXPERTS (`cpu == 1`) and FNX_CPU_SHARE (`cpu == 2`) branches** | called by one whole warp only (k_cache_plan `<<<.,32>>>`, k_route `if (warp == 0)`); `cpu`, `n`, `m`, `k`, `miss`, `victim` are warp-uniform (ballot-derived) | (i) | no |
| moe.cuh:265-326 | `rr_topk_fast`/`rr_fast_pick` | `th`, `n` from shuffles/ballots (uniform); `lam` an argument | (i) | no |
| moe.cuh:401, 457-485, 502, 525 | router sums / pick loops / FNX_RR_FAST check | `for (t = warp; ...)`; `fok` from a uniform helper; `fp` is the ballot predicate | (i) | no |
| moe.cuh:573 | dma publish `__syncwarp` | `if (rt.box && warp == 0)` | (i) | no |
| moe.cuh:644 (`job_store`) | mmvq store reduce | callers (moe.cuh:683, 787, moe_q4k.cuh:108, 125) call it from every thread; `live` gates only the store; `n` block-uniform | (i) | no |
| moe.cuh:702, 735, 813 | down-input quantize | warp-strided loops, `q >= npairs*nb` return per warp | (i) | no |
| p100_moe_rows.cuh:345 | k_moe_rows `G` reduce | outside `if (row < N)` | (i) | no |
| p100_moe_rows.cuh:492-498, 601-602, 752-760 | rows_w / rows_w2 / rows_d | `row` per warp (`row >= N` return per warp), `k >= n` break uniform; `if (k < 4)` only gates the sum | (i) | no |
| p100_moe_rows.cuh:981-1016 | `pf_plan` (FNX_PREFETCH) | k_pf_plan `<<<.,32>>>`; victim loop warp-uniform | (i) | no |
| p100_dma.cuh:55, 95, 118 | `__syncwarp` | `<<<., 32>>>` kernels, trailing-lane loops end before it | (i) | no |
| p100_attn.cuh:22-30, 154-198 | decode attention (FNX_P100_ATTN_DEC) | `va`/`vb` depend on `warp, i` only; `h = warp + ...` loop | (i) | no |
| attn_prompt.cuh:297-357 | prompt attention (P100 path) | `live = warp * 2 < ATT_QPK` is per warp | (i) | no |
| attn_prompt.cuh:129-140 | wmma prompt attention | — | n/c (`FNX_ARCH >= 70`) | — |
| gdn_core.cuh:110-111, 187-190, 213 | GDN decode | whole block / `for (t = warp...)` / `if (!last) return` block-uniform | (i) | no |
| gdn_prompt.cuh:32, 116, 132, 140, 441 | GDN prompt | `h` = blockIdx; whole-block loops | (i) | no |
| gdn_prompt.cuh:256 | `__syncwarp` under `if (tid < GCH)` | GCH == 32 in all three configs (gdn_prompt.cuh:169/175/178): exactly warp 0 | (i) — would become (ii) if GCH < 32 | no |
| dense.cuh:201, 245, 334 | q8s / shexp / h8 reduces | after the column loops; `row0 + r < rows` gates only the store | (i) | no |
| qsa.cuh:41, 389-399, 451-455, 566-579, 606-610, 715-804 | QSA scorer / select (long context) | `tid < 32` = warp 0; `w0, w1` per warp; `nv`, `nc`, `todo`, `shift` uniform | (i) | no |
| qsa.cuh:389, 399 (tc scorer), 432/434 `__match_any_sync` | — | — | n/c (`FNX_ARCH >= 70`) | — |
| topk.cuh:120 | sampler wide pass ballot | `taken` block-uniform (summed from shared) | (i) | no |
| topk.cuh:60/62 `__match_any_sync` | — | — | n/c (`FNX_ARCH >= 70`) | — |
| dflash2.cu:74, 113, 135, 195-197, 366-367 | **FNX_DFLASH2** kernels | blockDim 256 / D2HD = 128; `qi = w*4 + qq` per warp | (i) | no |
| selftest.cu | wmma only | — | (i) | no |

**Verdict: 0 new class-(ii) sites.** The only divergent full-mask shuffle in the tree was k_hc's (fixed in Task L). Everything in the
paths Task L did not exercise — the batched lanes (`--batch` > 1 runs the same kernels with T rows a lane; every T-dependent bound
above is block- or warp-uniform), FNX_DFLASH2 (dflash2.cu), FNX_CPU_EXPERTS / FNX_CPU_SHARE (`cache_plan` `cpu == 1/2`, the
`rt.cpu_dev` publish) — is class (i). No source change from part A. Two observations, no change: gdn_prompt.cuh:256 is safe only
because GCH == 32 (a static_assert would document it, not done: no kernel edits without a failing case); the `FNX_ARCH >= 70`
blocks (upstream's Volta tensor-core paths) are not compiled here and were not part of this audit's runtime coverage.
Static reading cannot see a lane-divergent loop trip count hidden in a helper's argument; part B exercises the three paths.

## 14. Task M, part B: the three paths Task L did not run (gates: selftest, smoke, pp_3k + tg, wait stats)
Tooling: tools/v100/bench.py gained `BENCH_BATCH` (sets `--batch`), `BENCH_ENV=K=V,...` (over the profile's env) and a `batch`
round (BGEN to slots 0 and 1 together: slot 0 decodes while slot 1 reads, then both share the batched windows; T + DONE + BADM,
BT, BDONE parsed). Logs: ~/v100-work/logs/taskm/. Same profile as sections 6-7 (65,536 ctx, spec 2, MTP nextn + lookup 15).

- **(2) FNX_DFLASH2: SKIP — not reachable with this model set.** It is a runtime flag (`FNX_DFLASH2=<gguf>`, sfnx.cpp:1158,
  compiled in: `FNX_Q35=1`, build-v100/dflash2.o) that needs a DFlash 2 drafter GGUF for Qwen4-35B-A3B (`dflash.block_count` 5,
  `embedding_length` N, ...: dflash2.cu:488). None exists on edouble (searched / and /mnt: only
  ~/llmstuff/Strata-data/dflash2/qwen3.8-flash-next-dflash2.q4_0.pack, a Strata pack for another model). Its kernels are class (i)
  in section 13.
- **(1) `--batch 2`: PASS** (log ~/v100-work/logs/taskm/batch2.*). `BENCH_BATCH=2 FNX_SELFTEST=1 BENCH_ROUNDS=smoke,pp,tg,batch`.
  Selftest passed on both cards; warm-up (prompt path, verify 1..16 rows, and the batched windows) completed; READY in 53 s, 379 MiB
  free/card (the second lane's state costs ~190 MiB/card against --batch 1's 567).
  | round | result |
  |---|---|
  | smoke (solo GEN) | " Paris. The capital of France is not London. ..." 16 tok @ 183.7 tok/s |
  | pp_3k / pp_3k_b | 3,687 / 3,063 tok/s (= --batch 1's 3,680 / 3,150) |
  | tg_shallow / _2 | 272.4 (395, EOS) / 189.0 tok/s (= --batch 1) |
  | batch A: slot 0 "The capital of France is" + slot 1 pumps, BGEN together | slot 0 128 tok in 1,026 ms (" Paris. ..."), slot 1 128 tok in 1,055 ms (coherent pump text); slot 1's prompt read between slot 0's windows; the two slots then shared windows (61 / 66 rounds, drafts 66/91, 61/95): ~245 tok/s together |
  | batch B: refrigerator + "The capital of Japan is" | 128 tok in 1,150 ms (coherent) / 113 tok, EOS, " Tokyo, which is located on the island of Honshu. ..." |
  Wait stats (cuStreamWaitValue32, whole run): 1,188 waits (3 x 396, one set per fresh read of >= 1,100 tokens), **stalls_ge_1s 0,
  pending 0**, max 78.7 ms; the batched decode windows add none (their exchange is the host-mailbox spin with its own timeouts, and
  no window error was thrown). Note: the engine prints a request's waitstats line after its DONE, so bench.py shows it under the
  next request; the figures above are from the log.
- **(3) FNX_CPU_EXPERTS=1: path PASS (no hang, CPU lists computed, coherent decode), with one finding about the RAM-expert
  config** (logs ~/v100-work/logs/taskm/cpux*.{out,engine.log}).
  - Reachability: the CPU path only runs for experts that are *not* in VRAM, so it needs `FNX_EXPERT_RAM_GIB` > 0 (the profile's
    0 keeps all 10,240 in VRAM: "every routed expert is in VRAM"). With `FNX_EXPERT_RAM_GIB=4` alone it **refuses**: "a layer's
    experts are of a type the CPU path has no decoder for" — the file's types are Q4_K / Q5_K gate|up and Q5_K / Q6_K down (read
    with ~/v100-work/audit/ggtypes.py), but the loader repacks the 24 Q6_K down tensors (layers 16-39) into `T_Q6_KH` half blocks
    for the P100 kernels (gguf.cpp:189), and cpu_experts.cpp `row_bytes` has no `T_Q6_KH`. Upstream's documented switch
    `FNX_Q6K_Q8=1` loads those 24 as Q8_0 instead ("not exact": up to half a Q8_0 step per value), which the CPU decodes. So the
    path is reachable with this file only as `FNX_CPU_EXPERTS=1 FNX_EXPERT_RAM_GIB=4 FNX_Q6K_Q8=1` (a path test, not the
    bit-exact Task L numerics).
  - Run: selftest passed both cards; 1,873 of 10,240 experts (4.0 GiB) in RAM (host copies NUMA-bound, 10 GiB a node); "card N
    (NUMA node N): the window's experts that are not in VRAM computed on 12 CPU threads of its socket, AVX2". READY 143 s,
    1,577 MiB free/card. Per request the CPU computed 91-3,649 lists a card (1.4-1.8 experts, 1.7-4 rows a list, 89-188 us a list,
    worst 775 us); **0 "waited 3 s for the CPU's rows and went on without them"**, no window error.
  - smoke " Paris. The capital of France is not Lyon. Therefore, ..." (148 tok/s); pp_3k 3,051 tok/s, its 8 tokens echo the text;
    tg_shallow 459 tok EOS @ 156.9, tg_shallow_2 512 @ 155.1, both coherent (the pump / refrigerator texts as in section 7).
  - Wait stats: 1,188 waits, **stalls_ge_1s 0, pending 0**, max 107.4 ms (4 waits in 100 ms-1 s during the RAM-expert reads).
  - Finding: **pp_3k_b's 8 tokens are off-text** ("2025-01-"), unlike --batch 1 / 2 (" Railway signalling evolved ..."). The control
    with the CPU path off (`FNX_EXPERT_RAM_GIB=4 FNX_Q6K_Q8=1`, cpux-ctl.*) is off-text too, and *differently* (' <div
    style="text-align:center"><'): the first token comes from the prompt path, which the CPU path does not touch, so this is not
    the CPU path; it is the RAM-expert / Q8 configuration's prompt read, and it is not reproducible between loads. Isolation below.
  - Isolation (smoke + pp rounds, one load each, logs iso-*):
    | config | experts in VRAM | pp_3k_b's 8 tokens |
    |---|---|---|
    | profile (sections 6-7, --batch 1 and 2) | all | " Railway signalling evolved from hand flags to inter" |
    | `FNX_EXPERT_RAM_GIB=4` (two loads) | all but 4 GiB | " Railway signalling evolved ..." both times (= baseline) |
    | `FNX_Q6K_Q8=1` | all | ' <div style="text-align:center"><' |
    | `FNX_EXPERT_RAM_GIB=4 FNX_Q6K_Q8=1`, CPU off | all but 4 GiB | ' <div style="text-align:center"><' (= Q8 alone) |
    | + `FNX_CPU_EXPERTS=1` (two loads, one with `FNX_CPU_EXACT=1`) | all but 4 GiB | "2025-01-" both times |
    => deterministic in every config; the departure from the text is caused by `FNX_Q6K_Q8`'s documented inexact conversion (24
    down tensors to Q8_0) at a fragile position (the continuation after 150 repeats of one sentence; smoke's "not London" ->
    "not Lyon" is the same effect). The CPU path's further change is its fp32 rows against the card's fp16 ones: `FNX_CPU_EXACT`
    cannot apply here ("a layer's expert types have no exact steps on the CPU (... down IQ4_NL, Q5_1 or Q8_0)": layers 0-15 have
    Q5_K down), and the engine says so. Not a race, not a hang, no V100-specific behaviour; nothing to fix under this task's rules.

### Part B summary
| path | reachable? | selftest | smoke | pp_3k / tg | wait stats | verdict |
|---|---|---|---|---|---|---|
| `--batch 2` | yes | pass x2 | " Paris." | 3,687 / 272.4-189.0; 2 slots together ~245 tok/s, both coherent | 0 >= 1 s, 0 pending | **PASS** |
| FNX_DFLASH2 | no: needs a Qwen4-35B-A3B DFlash 2 GGUF, none on edouble | — | — | — | — | **SKIP** |
| FNX_CPU_EXPERTS | only with `FNX_EXPERT_RAM_GIB` > 0 **and** `FNX_Q6K_Q8=1` (no CPU decoder for the loader's `T_Q6_KH`) | pass x2 | " Paris." | 3,051 / 156.9-155.1, thousands of CPU lists, 0 CPU timeouts | 0 >= 1 s, 0 pending | **PASS** (path); pp_3k_b off-text traced to FNX_Q6K_Q8, not the path |

No hang on any path, so no cuda-gdb session and no source fix were needed in Task M. Open items (not V100 bugs): a `T_Q6_KH`
decoder in cpu_experts.cpp would let FNX_CPU_EXPERTS run this file at its own numerics; FNX_DFLASH2 needs its drafter GGUF
(engine-inkling2/tools/dflash2_gguf.py makes the inkling2 one; none exists here for Qwen4-35B).

## 15. Task N: serving unit on edouble, http://100.64.0.11:8191 (2026-12-07)
- Unit: `~/.config/systemd/user/scream-v100-brain.service` (systemd user unit, enabled; linger already on). Mirrors smallfries's
  scream-brain.service without the ROCm env and the `Conflicts=` line.
- Server: `~/llmstuff/Strata-scream-v100` (Strata v0.2.9 c62d5e3 + the relayed serve patches). **venv: system Python 3.14.4**,
  `pip install -r requirements.txt`; no 3.12 needed.
- Config: `terminal/scream-v100-brain.json` = smallfries's structure + profile-v100.json's args/env, `--max-context 262144`,
  `--spec 2 --lookup 15 --batch 1`, model `qwen4-35b-a3b` (aliases qwen4-35b-a3b-udxl, scream-v100-edouble, qwen4-edouble).
  Engine log: `logs/scream-v100-brain-engine.log`.
- **No `"gpu"` key, on purpose**: with two cards listed the server appends `--layer-split`, which is not how strata-split-2 splits
  (NCARD=2 is built in). The cards come from the env (`CUDA_VISIBLE_DEVICES=0,1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
- Load: engine 54.1 / 54.2 s, /health `loaded: true` ~60 s after start (two starts; cold page cache after a reboot not measured).
  VRAM 15,768 MiB used per V100. FNX_SELFTEST passed on both cards at the first load, then removed from the serve config.
- Listens on 100.64.0.11 only (the LAN address refuses, although the server's banner prints it). No API key: anyone on the tailnet
  who can reach the port can use it. Not tested from genz840 or any other box.

| check (from edouble) | result |
|---|---|
| /health | ok, max_context 262144, model qwen4-35b-a3b, loaded |
| /v1/models | id + 3 aliases, meta.n_ctx 262144; a request by alias answers |
| chat | "The capital of France is **Paris**." finish stop |
| tools | `tool_calls` get_weather {"city":"Ljubljana","unit":"c"}, finish tool_calls; the tool result round trip answers from it |
| streaming | SSE deltas + `[DONE]`; streamed tool call assembles to get_weather {"city":"Paris"}, finish tool_calls |
| tg, 363 / 512 tok, temperature 0 | 193.2 / 191.6 tok/s |
| tg, 326 / 512 tok, server's default sampling | 180.2 / 175.5 tok/s |
| long prompt, 148,274 tok | read 3,914 tok/s, code at the start returned correctly |

## 16. Task O: Qwen4 vision on the edouble brain, :8191 (2026-12-07)
- **mmproj**: `/mnt/nvme/modelstore/llm/qwen4-35b-a3b-udxl/mmproj-BF16.gguf` from `unsloth/Qwen4-35B-A3B-GGUF` (resolve/main),
  902,822,144 B, sha256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`.
- **strata-vision build** (in `~/llmstuff/Strata-scream-v100`, with the patched `tools/vision/gguf_meta.h`: pre-tokenizer
  "qwen4" -> "qwen35", from `engine-q35/serve_qwen4.py`; also pinned in `patches/serve/strata-v0.2.9-qwen4-serve.diff`):
  - the tree had no `third_party/llama.cpp`; it is llama.cpp 3cf03257 (setup.py's LLAMA_CPP_COMMIT) exported with
    `git -C ~/myprojects/project-maya/build/_deps/strata_llamacpp-src archive 3cf03257f219... | tar -x -C third_party/llama.cpp`
    (clean checkout at that commit; tools/ui dropped, as setup.py does).
  - `cmake -S tools/vision -B build-vision-cuda12 -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=$PWD/third_party/llama.cpp
    -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
    -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13`
    then `cmake --build build-vision-cuda12 --target strata-vision -j16` (275 steps, ~2 min). sm_61 only (the P1000); no build-system
    change needed, CMAKE_CUDA_ARCHITECTURES is a plain option. Binary: `build-vision-cuda12/bin/strata-vision` (48 MB, libcudart /
    libcublas from /usr/local/cuda-12 -> 12.9). Clean build, no patch-related error.
  - standalone check on the P1000 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 ... --gpu --max-tokens 1024`, `ENC img out`):
    `READY 2048`, `OK 98 14 7 474`, output 'SVE1' records of width 2048 (= what sfnx's GENI reads).
- **Config** `terminal/scream-v100-brain.json` (text-only copy kept as `scream-v100-brain.json.text-only.bak`): `"--vision"` appended
  to `args`, plus a top-level section mirroring Gyro-M's:
  `"vision": {"exe": ".../build-vision-cuda12/bin/strata-vision", "mmproj": ".../mmproj-BF16.gguf", "model": ".../Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
  "gpu": true, "max_tokens": 1024, "cuda_device": 2}`. No `gpu` / `gpu_roles` / `cuda` keys (section 15: `gpu` would add --layer-split).
- **Why `--vision` is in args by hand**: sfnx (engine/tools/sfnx.cpp) knows `--vision` (it gates GENI: "this engine was started without
  --vision") and throws on any unknown argument. The server (engine_args, #1322) appends `--vision` itself to a config with a vision
  section, but then ALSO appends `--vram-reserve-mib 700` for a GPU reader, which sfnx does not know -> the engine would not start.
  With `--vision` already in args the server adds neither.
- **Placement**: `cuda_device: 2` -> server.py `vision_env` gives the reader `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`
  (the P1000, 82:00.0); the engine keeps its env (0,1). nvidia-smi after load: V100s 15,762 MiB each (15,716 MiB strata-split-2, as
  before), P1000 1,243 MiB (strata-vision 1,240 MiB). Its stderr goes to the engine log.
- Repo copy `tools/v100/serve/scream-v100-brain.json` updated to the vision config.
- **Unit**: unchanged. server.py spawns the reader as its child (`server.py -> strata-vision`, `server.py -> strata-split-2`); no
  separate vision unit. Health `loaded: true` 69 s after restart.

| check (from edouble, after the restart) | result |
|---|---|
| /health | `"images": true`, loaded, max_context 262144 |
| chat | "The capital of France is **Paris**." finish stop |
| tg, temperature 0, 512 max | 512 tok 173.0 / 173.2 tok/s (essay prompt, drafts 203/353); 329 tok 189.9; 512 tok 208.5 (code prompt) |
| tools | get_weather {"city":"Ljubljana","unit":"c"} finish tool_calls; round trip "17°C with light rain", stop |
| vision E2E | test image -> "text is **ZEBRA 42** ... Left: a **red rectangle**. Right: a **blue circle**." stop, 146 prompt tok, 1.08 s |

- The tg spread is the prompt (draft acceptance), not vision: `--vision` only sets the GENI gate in sfnx, the reader runs on the P1000.
- Test image: 448x224 white PNG, "ZEBRA 42" in DejaVu Sans Bold 64 px at (30,40), red rectangle (20,150)-(120,210), blue circle
  (330,145)-(400,215); made with PIL (the serve venv has Pillow 12.3). Request (base64 elided):
  ```
  POST http://100.64.0.11:8191/v1/chat/completions
  {"model":"qwen4-35b-a3b","temperature":0,"max_tokens":300,"reasoning_effort":"none","messages":[{"role":"user","content":[
    {"type":"text","text":"What text is written in this image, and what shapes and colors do you see below it (left and right)?"},
    {"type":"image_url","image_url":{"url":"data:image/png;base64,<zebra42.png>"}}]}]}
  ```
- Changes in `~/llmstuff/Strata-scream-v100` (not a git repo): `third_party/llama.cpp` (new, export above), `build-vision-cuda12/` (new),
  `terminal/scream-v100-brain.json` (vision section + `--vision`), `terminal/scream-v100-brain.json.text-only.bak` (rollback copy).
  Rollback: copy the .bak over the config, `systemctl --user restart scream-v100-brain`.
## 17. Task P: Q4E engine on edouble :8191, Dec-7 MTP blob (2026-12-09)

Owner call after a same-box A/B spike: replace strata-split-2 with the Q4E engine
(`engine-q4e/`, pure CUDA). Build for sm_70 needed zero source changes — only
`-arch=sm_60` -> `-arch=sm_70` in `engine-q4e/build.sh` (CUDA 12.9, `g++-13`, `BENCH=1`);
`cuobjdump` shows `arch = sm_70` on `q4e` and `pf_bench`.

- Checkout: `~/llmstuff/scream-p100-q4e` (upstream `bdb2f60`; moved from `~/tmp/fc/` after the spike).
  Engine exe `engine-q4e/build/q4e`. One-chat env per `profile/qwen4-35b-q4e-768k-one.template.json`
  (`Q4E_KV_KEEP_TIER_MIB 1870`, `Q4E_PF_CHUNK 4096`, `Q4E_SELR 2`, ...), `--max-context 262144
  --spec 2 --lookup 15 --batch 1 --conversation-cache-mib 0` (batch-1 parity with the split config;
  the 768k/batch-4 template was not adopted).
- Unit: `~/.config/systemd/user/scream-v100-q4e.service` (mirrors the brain unit), config
  `terminal/scream-v100-q4e.json`, enabled at boot. The split brain unit/config are untouched and
  disabled — rollback: `systemctl --user disable --now scream-v100-q4e && systemctl --user
  enable --now scream-v100-brain`. Text-only q4e fallback kept as `terminal/scream-v100-q4e.textonly.json`.

Spike A/B (box free, wall tok/s; harness: 12x400 write x3, edit py 4,388 / md 6,691 out, read 36,184 tok x2,
unique run-ID lines so no prefix-cache hits — `cached_tokens` 0 everywhere):

| workload | split | q4e | q4e + MTP blob | blob vs split |
|---|---|---|---|---|
| write | 177.6 | 206.5 | 217.0 | +22.2% |
| edit | 335.1 | 416.4 | 418.8 | +25.0% |
| read 36k | 3,899.7 | 3,701.9 | 3,710.4 | -4.9% |

- `numactl --interleave=all`: +0.4/+1.0/+0.8% vs plain = noise, not adopted (matches `docs/Q4E.md:229`).
- Read flips vs upstream P100 (q4e won read there); split's V100 prefill is ~5% faster. Write/edit win on both.
- MTP blob: HF rev `400b9113` (Dec-7 14:07 UTC) rewrote only the `blk.40.*` draft-layer bytes
  (`docs/Q4E.md:73-86`; `MTP/README.md`: mean accepted length 2.51 -> 3.07 at draft 3, same across UD quants).
  Our merged GGUF (Dec-7 09:28 UTC) predates it. `Q4E_MTP_BLOB=~/llmstuff/scream-p100-q4e/mtp-blob-dec7.bin`
  (593,886,208 B — the exact run length the loader enforces). Extracted by range from the new shard 1
  (bytes 23421977696-24015863903): shard 1's own header has 911 tensor entries vs 912 in the merged file, so
  `data0` differs by 64 B while the relative `blk.40` offsets are identical. Blob effect on q4e:
  write +5.1%, edit +0.6%, read +0.2%; draft acceptance 0.798 split / 0.870 q4e / 0.855 blob; sanity
  `17*23` -> 391 unchanged (docs: same tokens, 32/32 prompts).
- Vision kept: `--vision` + vision block (`strata-vision` from `build-vision-cuda12`, `mmproj-BF16.gguf`,
  P1000 `cuda_device 2`). E2E: red/green/white test PNG -> "red left half, a green right half, and a small
  white square in the lower-left corner" (0.71 s). Text sanity after the vision restart: 391.
- Bench harness, fixtures and the drift analysis live in genz840 `~/.hermes/cache/scratch/q4e-spike` +
  `q4e-diff` (scratch, prunable) — archiving into `docs/v100/` is an open offer, not done yet.
- Fork merge verification (2026-12-09): both engines rebuilt from the merged tree. `strata-split-2`
  (Makefile.v100, out-of-tree `B=build-v100-mergecheck`): `FNX_SELFTEST=1` **passed on both cards**
  (wmma, expert tile, dense product, dp4a, recurrent step), loaded in 47.4 s (ctx 262144, MTP K=2,
  int8 KV pool 808,320 free), sanity 391. q4e (build.sh + sm_70 flag): loaded in 75.7 s, sanity 391,
  generated 202.9 tok/s (drafts 10/16) with the Dec-7 blob. Deployed binaries untouched throughout
  (rollback = the original build-v100 tree); mergecheck artifacts deleted after verification.

## 18. First Flash-Next run on the base engine: IQ3_S on 2× V100 (2026-12-29)

The merged-sync tree (`sync/upstream-2026-12-28` @ `bcea2a9`, probe worktree
`~/llmstuff/scream-p100-fnx-v100-probe`) served Qwen3.8-Flash-Next GSQ-RCO IQ3_S for the first
time — the base FNX engine (`strata-split-2`), owner-directed overnight window. The same window
re-benched the q4e merged build: §17-era numbers reproduced (writing median 223.3 vs 17 Dec
223.6; edits +6 % in both arms — candidate: upstream prefill work since, not bisected;
`Q4E_PF_QSA2` off/on: read 3,776.8 → 3,882.8 (+2.8 %), decode classes flat — a prefill-only knob
as designed).

- Build: `make -f Makefile.v100 GG=<tree>/third_party/llama.cpp MODEL=fnx -j12` (16.3 min, fresh
  `build-v100/`). `MODEL=fnx` = `FNX_Q35=0` (flash-next kernel family); the default `GG`
  (`../ggml-pinned`) is a sibling checkout absent from a fresh clone — point it at a tree
  carrying the pinned headers (3cf03257 worked).
- Model: IQ3_S 2 shards (54,817,524,224 + 28,800,138,432 B, HF sizes verified) staged at
  `/mnt/nvme/flash-next-iq3s/`; MTP = family-level packed `mtp-rt` (23 Nov), draft vocab
  `engine/data/draft_vocab_sl.bin`; config per fill_profile GUIDE: `--ram 96` →
  `FNX_EXPERT_RAM_GIB=29.0` (15,027/24,576 routed experts in RAM; 428 coldest moved for a
  146 MiB VRAM shortfall), `--spec 4 --lookup 15`, `--max-context 524288` (YaRN ×2 from
  262,144), text-only, conversation cache 4,000 MiB.
- Env: `CUDA_MODULE_LOADING=EAGER`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `FNX_SELFTEST=1`.
- Gates all passed: selftest both cards (wmma, expert tile, dense product, dp4a, recurrent step
  vs scalar reference); host-ring confirmed in-log ("cards exchange through page-locked host
  memory; peer access is never enabled"); load 161.7 s; sanity 391 exact; temp-0 determinism;
  no degeneration; K/V int8 pool 520,128 positions free; 303 MiB free per card at serve.
- Numbers (bench.py, fixtures strata-fx-v029; stock 300 W — cards drew 68-78 W, the cap never
  binding; 32-44 °C): writing median **90.4** (90.31/90.53/90.40, ±0.1 %; per-prompt 84.2-98.9);
  edits py **122.95** / md **121.5** (draft acceptance ~95.7 %, verify ~95.5 ms/round); 38.8k
  cold read **1,708.2** (25.4 s wall); write-after **77.3**. N=3 first run: passed 2026-12-29 on this branch — the N=3 section at the end of these notes.
- Run history (full evidence in the genz840 overnight decision log): run-1 died to an ssh drop
  whose EXIT trap mislabelled it "HW abort" (heretic untouched — verified); a fetch-gate bug
  (comparing current sizes against preflight-partial sizes) fixed to consecutive-sample
  stability. Runs 2-3 built through the CMake path: run-2 died on the engine's own guards
  (PF_JOB=96 GP100-only in kernels.hpp; the moe_mma m8n8k4 path laid out for 64-row jobs);
  run-3 (PF_JOB=64) compiled every kernel for sm_70, then died at LINK on undefined
  `fnx_wait_stats_report` — the CUDA def (§1: `engine/src/v100/wait_stats.cpp`) is wired only in
  Makefile.v100, not in CMake. Lesson: the V100 base-engine build system IS Makefile.v100; the
  CMake path is P100/AMD. Run-4 clean (this section).
- Teardown verified: engine stopped, cards 0/1 back at 0 MiB; heretic (nemochonk-minion,
  :8093) stub-gate restarted and serving (HTTP 200 on its tailnet bind); q4e prod untouched.


## N=3 first run (2026-12-29, edouble 3×V100, branch flash-next-n3)

Window 10:08-10:15 UTC, RC-0, stock 300 W (no root on the box — caps not applied; caption every
row). IQ3_S 83.6 GB + mtp-rt, `--ram 96 --expert-ram 29.0`, host-ring, spec 4 / lookup 15,
fixtures v029, bench.py unmodified. Gates passed: selftest all 3 cards, sanity 391 exact,
determinism, no degeneration.

Numbers (median / mean of 3): fresh writing **101.7** (100.63 / 102.35 / 101.72), edits py
**154.5** / md **164.55**, 38.8k read **1,821.3** (23.6 s wall), write-after **92.4** — every
test above the N=2 run above: writing +12.5%, edits +25.7% / +35.4%, read +6.6%. Md-edit draft
acceptance 96.98%, verify ~73 ms/round vs ~95.5 ms at N=2 — the thinner per-card slices make the
verify round faster than the third host-ring leg costs. The q4e nway "capacity play, not a speed
play" precedent does not transfer to base FNX.

Two load-time guards had to be fixed to get there — the engine layers them:
1. The dp4a moe kernels tile columns in 64s (p100_moe.cu:607); card_split.hpp dealt FF in
   32-value blocks (n=3: 224/224/192 — only n=2's 320 was 64-compatible; n=4/6/8 latently off).
   4b44350: FF dealt in whole 64-value units, first cards one unit more when uneven — n=3 gives
   256/192/192; the matches/all_sound/ncard_ok static_asserts verify the rule at compile time.
2. FF_CARD_MAX (model.hpp) sized the down kernels' per-card buffers off the old 32-granularity
   (224 at n=3). 8f58a6e: re-derived as ceil(FF/(64·NCARD))·64 (256 at n=3; 320 at n=2
   unchanged); the load-time slice guard now checks %64. SH_MAXF/DN_MAXB derive the same values
   as before; the dense-FF rule (ffd_lo, 32 blocks) is untouched — no evidence it needs 64s.

Placement: card 0 weights 10.24 GiB (experts 4.72; it carries the wider 256-column FF slice),
cards 1/2 8.23 GiB (experts 3.54 each); 14,599 of 24,576 routed experts in RAM (29.0 GiB).
Vitals far under the stock cap throughout (78.4 / 72.0 / 56.3 W during the long test). Teardown
clean; heretic (:8093) restored and verified serving at 10,297 MiB. Full numbers, deltas and
evidence: the benchmarks park (qwen3.8-flash-next.md, 2026-12-29) and `edouble-stage/
fnx-n3-window*` on edouble.
