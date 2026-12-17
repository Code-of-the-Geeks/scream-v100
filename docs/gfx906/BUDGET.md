# BUDGET — Qwen4-35B-A3B on one MI50 32 GB (smallfries) — Task D, 2026-12-06

Analysis only: no model loaded, no engine run, :8191 untouched. **[measured]** = read from a file or tool on this box today;
**[doc]** = repo docs (P100 numbers); **[assumed]** = my estimate, check at bring-up.

## 0. Bottom line
- **Nothing fits beside :8191.** MI50 total 34,342,961,152 B (31.98 GiB) **[measured, rocm-smi]**, :8191 uses 32,614,920,192 B (30.37 GiB) →
  free 1.73 GB (1.6 GiB). Weights alone are ≥ 20 GiB. Task E needs :8191 stopped (Jasper's go).
- **The "32 GB mode" (engine-32g / FNX_SSD_EXPERTS) is not needed and cannot load this model.** Qwen4's experts are 18.2 GiB; they fit in VRAM.
- **The file on disk cannot be loaded by either ported engine as is** (PLE table is Q5_0; both engines only read IQ4_NL/Q8_0). Small patch needed (§5).
- Single-card operation needs the Task E surgery (device mapping, ndev check, MTP optional). Not done here.

## 1. Model inventory (disk, **[measured]**)
| Path | Size | Use |
|---|---|---|
| /mnt/modelstore/llm/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf (+expected.sha256) | 36,007,915,136 B (33.5 GiB) | **the one candidate.** Identical copy (different inode, so no shared page cache) at ~/q4-bench/model/ — that copy is what :8191 mmaps |
| …/mtp-Qwen4-35B-A3B-Q8_0.gguf | 2.02 GB | llama.cpp-format MTP drafter; the engines want the layer *inside* the GGUF (`blk.40`, `--mtp nextn`) → unusable as is |
| …/mmproj-Qwen4-35B-A3B-BF16.gguf | 0.90 GB | vision; not needed |
| ~/llmstuff/models/ | Qwen3.8-27B-IQ2_XS 10.6 GB, maple-* 5–12 GB | other models, not qwen4exp → the q35 engine cannot run them |
| /mnt/nvme/qwen3.8-27b-ud, /mnt/nvme/inkling, modelstore Flash-Next/DeepSeek | 9–200 GB | not Qwen4; irrelevant |
| ~/q4-brain/ | logs only | no weights |
| **Not on disk:** unsloth UD-Q4_K_XL (setup.sh pins `unsloth/Qwen4-35B-A3B-GGUF@85a51187…/UD-Q4_K_XL`, 2 shards, 36.2 GB, + mmproj 0.9 GB) | ~37 GB download | the file the engines were written for (IQ4_NL PLE, Q5_K/Q6_K experts, `blk.40` MTP inside). No smaller Qwen4 quant (IQ3/IQ2) exists locally; none needed. |

### The 36 GB vs 64 GB discrepancy — settled
Parsed the GGUF header with gguf-py (read-only). Total 33.52 GiB = 36.0 GB:
| Part | Tensors | GiB | Lives |
|---|---|---:|---|
| routed experts: 100 Q4_K + 20 Q6_K (down, layers 0-4,7,10,…,16,19,…,22,25,28,31,34-39) | 120 | 14.06 + 4.10 = **18.16** | VRAM |
| `per_layer_token_embd` (PLE lookup table) **Q5_0** | 1 | **13.11** | host RAM (gathered on CPU each token) |
| dense: attn/ssm/hc/shared-expert (Q4_K 0.55, Q6_K 0.29, BF16 0.67, F32 0.08) | 759 | 1.59 | VRAM (converted to Q8_0/F32 at load) |
| output.weight Q6_K | 1 | 0.39 | VRAM (→Q8_0) |
| token_embd Q4_K | 1 | 0.27 | host RAM (→Q8_0, 0.51 GiB) |
| sum | | 33.52 | |
- **docs/Q4E.md "36 GB model" is right** (UD-Q4_K_XL is the same class: 24.7 GB weights + 11.5 GB table = 36.2 GB, QWEN4-35B.md). Its "64 GB RAM" is q4e's P100 host budget: K/V host tier ~22 GB at 768k + tables ~12 + parked 8 + engine copies — not model size.
- **PLAN's "64 GB weights" is wrong** for Qwen4 (64 GB figures belong to the Flash-Next 72 GiB-expert UD-Q4_K_XL / the `--ram 64` mode). PLAN's premise "only CPU-expert modes fit" is therefore also wrong for this model: VRAM-resident weights are ~21 GiB.
- What `FNX_SSD_EXPERTS` does (ssd.hpp / ssd_patch.py): experts get **no** pinned RAM copy; their bytes are read from the GGUF through page cache on demand (SSD→page cache→VRAM slots). Flash-Next only. Here it would also throw: `ssd_fd()` refuses tensors with `shard<0` ("converted at load"), and every Q6_K expert is repacked to Q6_KH at load (`repack_q6_k_halves` sets `shard=-1`, tensor_convert.hpp). Don't use `--32g` for Qwen4; PORT_NOTES' `--32g` binary is a fallback only.

## 2. VRAM budget (plain strata-split-2, 2 logical cards on device 0, every expert resident: `FNX_ARENA=0`, `FNX_EXPERT_RAM_GIB=off`, model.cpp:1818)
GiB. Usable = 31.98 (rocm-smi total). Weights are the same however split between the two logical cards; per-card buffers are doubled.
| Item | Arithmetic | GiB |
|---|---|---:|
| Experts | Q4_K 14.06 + Q6_K 4.10 × (212/210 for Q6_KH repack, +0.9 %) | 18.20 |
| Dense → Q8_0 | Q4_K 0.55×(1.0625/0.5625)=1.04; Q6_K 0.29×(1.0625/0.82)=0.38; BF16 0.67×(1.0625/2)=0.36; head 0.39→0.51 | 2.29 |
| Replicated per logical card (hc mixes, router, embeddings copies) | **[assumed]** | 0.3 |
| **Weights** | | **20.8** |
| Prompt path buffers + stage | default `FNX_PF_TAIL_MIB` 2450 MiB/card at PF_ROWS 4096 (engine.cu:570); PF_ROWS 2048 ≈ −0.7 GiB/card **[assumed from engine.hpp:417 "1.1 GiB more a card" 4096 vs 1024]** → 1.7×2 | 3.4 |
| HIP ctx, graphs, rocBLAS workspace, rings, arena reserve | 0.5 reserve + 0.5 misc, ×2 cards **[assumed]** | 2.0 |
| Margin (don't run to 0; :8191's 32.6 GB shows the ceiling is real) | | 1.0 |
| **Left for K/V** | 31.98 − 20.8 − 3.4 − 2.0 − 1.0 | **4.8** |

**K/V cost per position:** attention layers = 10 (`is_attn`: every 4th of 40); NKVH 2 × HD 256 × f16 × (K+V) = 2,048 B/layer → **20 KiB**; + QSA indexer keys ≈ 128×2 B×10 = 2.5 KiB + pooled → **≈ 23 KiB** [derived from model.hpp]. Cross-check: docs say K/V host tier ≈ 22 GB at 786,432 pos = 28 KiB/pos [doc] (includes MTP layer, GB≠GiB) → use 23–28 KiB. GDN recurrent state is O(1): 30 layers × 32 heads × 128×128 × 4 B ≈ 63 MB.
| ctx | KV GiB (23 / 28 KiB) | fits in 4.8? |
|---|---|---|
| 65,536 | 1.4 / 1.75 | yes, big margin |
| **131,072** | 2.9 / 3.5 | **yes (profile.json)** |
| 196,608 | 4.3 / 5.25 | borderline; no at 28 KiB |
| 262,144 (llama.cpp's :8191 ctx) | 5.75 / 7.0 | **no** without `FNX_PF_ROWS=1024` etc.; don't promise |
Realistic: **128k**, maybe 192k after measuring. Not 256k. (llama.cpp does 262k with q8_0 KV and 1 logical card of buffers.)
If the UD-Q4_K_XL file were used instead: experts 20.4 GiB [doc] → weights ≈ 23.2 (+0.3 blk.40) → K/V budget ≈ 2.0 GiB → ~64–80k ctx. Another reason to start with the Q4_K_M.

## 3. Host RAM budget (strata-split-2, `FNX_PLE_RAM=1`)
Box: 30 GiB total; MemAvailable ≈ 13 GiB with :8191 resident (its RSS 15.7 GiB = mostly its mmap'd PLE table); ≈ 25–28 GiB stopped. `ulimit -l` = 8 MiB, but `lock_in_ram` uses a private anonymous copy and needs no limit (model.cpp:244); hipHostMalloc pinning not yet verified under that limit **[open]**.
| Item | GiB |
|---|---:|
| PLE table, anon copy (13.11) | 13.1 |
| token_embd as Q8_0 (0.51) | 0.5 |
| engine pinned rings/host buffers, conversation cache (`--conversation-cache-mib 1000`), Python server+tokenizer **[assumed]** | ~3 |
| **steady state** | **≈ 16.6** |
| load transient: repacked experts (4.14) + converted dense (2.3) held until uploaded, + mmap page cache (reclaimable) | +6.5 → **peak ≈ 23** |
- Stopped :8191: 16.6 steady / 23 peak vs 25–28 available → fits, ~2–5 GiB margin at peak (swap 3 GiB). If the load gets close: `FNX_PLE_RAM=0` (table stays reclaimable page cache; steady ≈ 3.5 GiB; risk: cold-page reads slow decode — q4e doc saw 61 vs 107 tok/s on a cold table).
- With :8191 resident: RAM peak 23 vs 13 available fails too, independent of VRAM.
- q4e: K/V on card at 128k, `Q4E_PARK_MIB` default 4000/card ×2 pinned → set 0; its table copies same ~13.6 → similar.

## 4. Expected performance class (speculative; spike numbers are not tuned engine numbers)
Spike **[measured, SPIKE-RESULTS.md, shared card]:** plain-read ceiling 830 GB/s; `k_bq8` 164 GB/s at T=1; `k_gemm` 5.1 TMAC/s (≈10 TFLOP/s).
- **Decode (tg).** Bytes per token ≈ 8/256 × 18.2 GiB experts (0.57) + ~1.7 GiB dense/shared/head ≈ 2.3 GiB = 2.5 GB. Roofline @830 GB/s = 330 tok/s; at the spike's 164 GB/s kernel class = 15 ms → **~65 tok/s**; two logical cards on one device add launches and host-ring exchanges (-), wave64 retune would add (+). No MTP with this file. **Class: ~30–70 tok/s untuned; beating llama.cpp's 72 t/s (MTP) is not expected on the first bring-up.** Milestone 1 (runs, correct) is the realistic goal.
- **Prefill (pp).** ~6 GFLOP/token active; at ~10 TFLOP/s effective × 30–50 % kernel efficiency → **~500–900 tok/s**, vs llama.cpp 919 shallow / 714 at depth. Lookup-only drafting helps edits, not fresh text.

## 5. Why the on-disk Q4_K_M fails today, and the smallest fixes (Task E surgery list additions)
1. **PLE table is Q5_0** → `model.cpp:1638` throws ("neither IQ4_NL nor Q8_0"); the only gather is `engine.cu:1482-1497` (Q8_0/IQ4_NL branches). Fix: allow `T_Q5_0` at 1638 and add a branch (22-byte blocks: f16 d, u32 qh, 16 B qs; `type_info` already knows Q5_0). ~12 lines, host-only; verify vs gguf-py dequant. (q4e: `gguf_min.cpp:14` has no Q5_0 → throws at parse; its token/PLE readers are IQ4_NL-only and `token_embd` here is Q4_K → needs both fixes plus the 2-card redesign.)
2. **No `blk.40`/nextn tensors in this GGUF** (checked) → `--mtp nextn` has nothing to load; `sfnx.cpp:116` requires `--mtp`. Make MTP optional (skip `mtp.emplace`, sfnx.cpp:1151) and run `--spec 0 --lookup 15`. MTP stays a Milestone-2 item (needs UD-Q4_K_XL download or converting the separate Q8_0 MTP GGUF).
3. Already in PORT_NOTES: `check_cards` allow-list add gfx906; `ncard_ok` n≥1 / device mapping; FNX_PEER=0, FNX_PF_RCCL=0, FNX_SELFTEST=0.
4. **New:** `model.cpp:~1560` `ndev != NCARD` throws ("built for 2 cards, 1 visible") — must allow ndev==1 with both logical cards on device 0 (each `cudaSetDevice(c)` → 0). Also check per-card thread/stream/hostring code tolerates two cards sharing a device.
5. `convert_small_tensors` only runs because the file has merged tensors (`merged_>0`: attn_qkv_gate etc. are present, **[measured]**), so token_embd Q4_K→Q8_0 conversion is OK.
6. Link/runtime: always `-L/opt/rocm-6.3.4/lib` (PORT_NOTES); lib_dirs in profile.json; ROCM_PATH=/opt/rocm-6.3.4.

## 6. Serving path (**[read]** setup.sh, run.sh, engine-q4e/src/q4e_serve.cpp, tools/sfnx.cpp)
- Neither engine has an HTTP server. `strata-split-2` (= `engine/tools/sfnx.cpp`, `--serve`) and `q4e` (`q4e_serve.cpp`: "Strata's engine line protocol over ServeEngine, plain C++17") both speak a **line protocol on stdin/stdout** (`GEN <max_new> k=v… <token-id csv>`, `STOP`, `QUIT`; token ids, not text; `serve/test_protocol.py` documents it).
- OpenAI API, tokenizer, chat template, tool calls = **Strata v0.2.9's Python server (github.com/Niko1221/Strata tag v0.2.9, commit c62d5e3a…), NOT in this repo** (`setup.sh` git-clones it, builds a venv, patches in Qwen4 via `engine-q35/serve_qwen4.py`). `run.sh` = `python serve/server.py --engine strata --config profile.json --port N`. `third_party/strata` is only a LICENSE. A local `~/scratch/strata-src` is **v0.1.38** (no Qwen4, no .venv) → unusable. `setup.sh` also assumes CUDA/nvidia-smi (vision build CUDA arch 60, `nvidia-smi` checks): don't run it wholesale on ROCm; use `--check`-style pieces only (clone, venv, tokenizer, `serve_qwen4.py`).
- **Two ways to smoke-test, in order:** (a) drive `strata-split-2 --serve …` directly from a ~40-line Python script over the line protocol with token ids from the GGUF tokenizer (no network; pairs with `engine/tools/fnx_run.cpp` modes `gen`/`rows`/`bench`, not built by Makefile.gfx906 — add it if wanted for timing); (b) Strata v0.2.9 + the profile.json here for the real OpenAI endpoint (needs network + pip; `"tokenizer"` dir from `tools/strata_tokenizer.py --gguf … --out …`).

## RECOMMEND (Task E)
**Engine:** plain `strata-split-2` (`repo/build-gfx906/strata-split-2`), **not** `--32g`, **not** q4e.
- q4e is hard 2-card (`Card k[2]`, ~77 k[0]/k[1] sites, peer exchange), IQ4_NL-only table readers, no Q5_0 in `gguf_min`, and its server is also protocol-only. Highest effort, no benefit at batch 1. Keep as Task F (2×16 GB colleague box) material.
- `--32g` solves a RAM problem Qwen4 doesn't have and refuses converted Q6_K experts.
**Model:** `/mnt/modelstore/llm/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` (on disk, 36.0 GB, 18.2 GiB experts all VRAM-resident) with the §5 patches 1, 2, 4 (+ PORT_NOTES items). Fallback/Milestone 2: download UD-Q4_K_XL (MTP inside, IQ4_NL PLE, no PLE patch) at the cost of ~3 GiB VRAM (ctx ~64–80k).
**Context:** `--max-context 131072`, `FNX_PF_ROWS=2048`, K/V static (`FNX_ARENA=0`, `FNX_EXPERT_RAM_GIB=off`); raise toward 192k only after reading the load-time VRAM report. Profile: `~/scream-work/profile.json` (single device, `FNX_PEER=0 FNX_PF_RCCL=0 FNX_SELFTEST=0`, port 8192 — **verify free before use**; paths for `tokenizer`/`log` live under `~/scream-work/bringup/`, not created yet).
**Prereqs:** :8191 stopped with Jasper's go (VRAM alone rules out co-residency); ~23 GiB RAM peak free (`FNX_PLE_RAM=0` fallback); `mkdir bringup/{prep,logs}`; Strata v0.2.9 clone or the protocol script.
**Honest expectations:** Milestone 1 plausible; tg ~30–70, pp ~500–900 (speculative); beating 72 t/s MTP baseline unlikely before kernel retune and MTP.
