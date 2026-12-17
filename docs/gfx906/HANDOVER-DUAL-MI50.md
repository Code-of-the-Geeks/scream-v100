# Handover: dual-MI50 (2x 16 GB) setup for the Scream-MI50 port

You have 2x MI50 16 GB (gfx906). This repo's `gfx906` branch runs on **one** MI50 32 GB today
(benchmarked: decode ~82 tok/s, fresh prefill ~1150, ctx 262k — see [README.md](../README.md)).
Your target is the **two-card build**: `strata-split-2` with one logical card per physical GPU —
the upstream split design (both cards work on every layer; each holds half of every layer's rows).

Work on a branch off `gfx906`, not `main` (main tracks upstream for clean merges). No Claude/AI
co-author trailers in commits (repo-wide rule).

## 1. What is already done for you

- **HIP shim + build system**: `engine/src/gfx906/gfx906_compat.h` (cuda->hip mapping, warp32
  semantics pinned on wave64, native `v_dot4_i32_i8`/`v_pk_fma_f16`), `Makefile.gfx906`,
  `build-gfx906.sh`. The Makefile compiles `-DFNX_HOSTRING=1`: card-to-card sums travel through
  **pinned host memory — PCIe P2P is not required and must not be enabled** (gfx906 P2P over
  PCIe is flaky; upstream's P100 design never used it either).
- **UD-XL support**: Q5_0/Q5_K PLE paths, embedded `blk.40` nextn draft layer (`--mtp nextn
  --draft-vocab engine/data/draft_vocab_sl.bin`), bit-exact vs gguf-py (2.76M values).
- **Correctness stamp**: `FNX_SELFTEST=1` — expert tile, dense, dp4a, recurrent checks; all pass
  on gfx906 (the check was fixed for the fp16 accumulate path, see PORT_NOTES G).
- **Bring-up kit + driver**: `tools/gfx906/bringup/` (`drive.py` stdio protocol driver, profiles,
  guarded smoke check; `FREE_CARD_CONFIRMED=1` required). Serving config example:
  `scream-qwen4-udxl.json` (Strata v0.2.9 server).

Read first: `docs/gfx906/README.md`, `docs/gfx906/FINDINGS.md`, then the H/G/J addenda in
`docs/gfx906/PORT_NOTES.md` — they contain every trap we already hit.

## 2. Machine requirements

| | |
|---|---|
| GPUs | 2x MI50 16 GB (gfx906), each in its own PCIe Gen3 x16 slot |
| RAM | **64 GB** comfortable (UD-XL: PLE table ~10.7 GiB + token_embd ~0.3 GiB resident in host RAM, pinned ring buffers ~1-2 GiB/card). 32 GB works only with the low-RAM tier (see section 5) |
| OS/toolchain | Linux x86-64, ROCm **6.3.4** (pin it explicitly; gfx906 is deprecated in newer ROCm), hipcc + gcc with libstdc++ headers as in section 3 |
| BIOS | Above 4G Decoding ON (each card needs its full BAR1); on Intel with VT-d set kernel arg `iommu=pt` (host-ring copy throughput roughly 12 GB/s vs 7-8 otherwise) |
| NUMA | Note which NUMA node each card sits on; the host-ring buffers are per-card pinned memory — cross-NUMA placement costs PCIe hops |

## 3. Build

```sh
export ROCM_PATH=/opt/rocm-6.3.4
# hipcc needs distro-header pins (Ubuntu 26 example); adjust paths for your distro:
hipcc --rocm-path=/opt/rocm-6.3.4 \
  -isystem /opt/rocm-6.3.4/include \
  -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 -w
# LINK must use: -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib
# (bare linking picks the distro libamdhip64.so.7 -> runtime undefined symbol
#  hsa_amd_memory_get_preferred_copy_engine)

make -f Makefile.gfx906 MODEL=q35 NCARD=2 B=$PWD/build-gfx906 -j4   # ~12-15 min, -j4 max on 30 GB RAM
```

## 4. Model files + VRAM budget (the tight part)

UD-Q4_K_XL is 36.2 GB total; on **two 16 GB cards** the split puts ~half of every layer on each:

| Tier | Size | Placement |
|---|---|---|
| Experts (Q5_K/Q4_K/Q6_K) | ~19.9 GiB | VRAM, split across both cards (~10 GiB/card) |
| Dense + output + draft layer | ~2.3 GiB | VRAM, split |
| Engine buffers/arena | ~2-4 GiB | VRAM, per-card |
| PLE table (IQ4_NL) + token_embd | ~11 GiB | **host RAM** (gathered CPU-side) |

Per card that is ~13-14 GiB of 16 — **fits, but the KV pool must be sized down**. Start with
`--max-context 65536` (int8 KV = 12,672 bytes/position; 64k ≈ 0.8 GiB/card) and raise once the
first load is stable. Do **not** start at 262k — that pool (~6 GiB) only fits the 32 GB card.
Expected steady VRAM free: ~1-2 GiB/card. If warm-up reports VRAM shortfall, lower ctx first,
then consider `--conversation-cache-mib` reduction (default 1000).

Model download (Apache-2.0): `unsloth/Qwen4-35B-A3B-GGUF`, dir `UD-Q4_K_XL/` — two shards; the
engine wants **one merged file**: `llama-gguf-split --merge <shard1> <merged.gguf>` (cmake target
is `llama-gguf-split`; our helper skill notes: pass shard 1, it follows the -of pair). Merged
size must be 36,239,364,256 bytes (sha256 `fbb5c8fdc6f1b66b1c478687614428efa688ab34cd25a27e551c30dc6f9f595b`).

## 5. Runtime flags (two physical cards)

```
FNX_HC_GRID=60           # grid size for the hc kernels (winner on our single card; A/B 30/45/60 on yours)
FNX_ARENA=0              # arena=1 fails to load on gfx906 (PORT_NOTES I) — keep 0
FNX_SELFTEST=1           # once per build: all 4 checks must pass on BOTH cards before anything else
FNX_PEER=0 FNX_PF_RCCL=0 # our shim never uses device P2P or RCCL — keep these off
```

Copy the single-card profile `tools/gfx906/bringup/profile-udxl.json` and change: exe to
`build-gfx906/strata-split-2`, `--max-context 65536`, keep `--mtp nextn --draft-vocab …` and
`--spec 2`. Do **not** reuse the `ndev==1` device mapping from the single-card build — with two
real GPUs each logical card maps to its own device (native upstream path; the shim's
"both cards on device 0" branch only triggers when one GPU is visible).

## 6. The risk that remains: cross-card spin-waits

On our single-GPU run, the two logical cards deadlocked on device-side spin-waits sharing HIP's
hardware-queue pool (36 silent ~4.5 s timeouts per 3k prompt — FNX_WAIT_STATS instrumentation is
in the shim, keep it). **With two physical GPUs each card gets its own HW queues, so the deadlock
class should disappear** — but verify, don't assume:

1. Load with `FNX_SELFTEST=1` + `FNX_WAIT_STATS=1`.
2. Run `tools/gfx906/bringup/drive.py --profile <your-profile> --prompt "The capital of France is"`
   → must answer "Paris…", and **wait-timeout count must be ~0** at prompt sizes 1k-3k.
3. Watch the engine log for ring error lines / multi-second GEN windows. If stalls appear,
   capture counts + the stage attribution (`FNX_PROF=1`) — that instrumentation already exists;
   this is the one failure mode we have not exercised on real two-GPU hardware.

## 7. Verification gates (report these numbers back)

Same prompt set as `tools/gfx906/bench.py` (it prints pp/tg per round):

| Gate | Our single MI50 32 GB | You should expect |
|---|---|---|
| selftest both cards | pass | pass |
| wait-timeouts per 3k prompt | 0 (after NCARD=1) | ~0 — this is the open question |
| tg shallow (spec 2) | ~82 | similar or slightly better (two cards read weights in parallel) |
| pp_3k fresh | ~1150 | similar; ring copies add host-hop cost on weak PCIe — check slot placement |
| depth: fill 88k, then decode | pp ~1080 / tg 62 | ctx cap differs at 16 GB/card — report your max stable ctx instead |
| needle QA at max ctx | 3/3 pass | `tools/gfx906/taskI`-style needle (build with the mkneedle pattern in PORT_NOTES I) |

If tg is far below ~60: first check NUMA placement of the cards and `iommu=pt`, then HC-grid A/B.
If pp collapses while tg is fine: it's the ring/wait path again — send logs.

## 8. Low-RAM variant (if your box has 32 GB)

Use the Q4_K_M file instead (`Qwen4-35B-A3B-Q4_K_M.gguf`, 33.5 GB, PLE as Q5_0 — supported) with
the `engine-32g` RAM-tier patches (`FNX_SSD_EXPERTS`) from the upstream design; expect notably
slower fresh prefill (PCIe streaming). The UD-XL + 64 GB path is the recommended one.

## 9. What to change in code, if anything

Keep changes minimal and documented in PORT_NOTES-style addenda; every kernel-level fix needs a
CPU-emulation or gguf-py bit-exactness check first (see FINDINGS section 4 — don't trust
tolerances written for other architectures). Do not rename `cuda*` symbols (engine-32g patch
anchors match CUDA spellings). Patches vs upstream live in `patches/gfx906/`; regenerate the
full diff (`git diff <upstream-base> -- engine/src …`) when your branch settles.

Good luck — the port map is `docs/gfx906/PORTMAP.md` if you need per-file verdicts, and the
upstream P100 story (same split design, same host-ring idea) is in `docs/UPSTREAM-README.md`.
