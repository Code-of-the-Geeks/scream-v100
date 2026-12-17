# PORTMAP: Scream-P100 → one MI50 (gfx906, ROCm 6.3.4, hipcc)

Task A deliverable (read-only analysis, no source edits). Written 2026-12-06 against `main` @ 20e8f0b.
Everything marked **[verified]** was compiled or read on smallfries (probes in `~/scream-work/portmap-probe/`);
everything else is from reading the sources and should be treated as a strong hint, not a proof.

## 0. Headlines (read these first)

1. **gfx906 is wave64.** The sources assume 32-lane warps everywhere (`__shfl_*_sync(0xffffffffu, …)`,
   `__ballot_sync` into `unsigned`, `tid & 31`, `tid >> 5`). This is the single biggest port item, bigger than any
   missing instruction. Details and the safe-subset rule in §3.1.
2. **PLAN.md says gfx906 has no dp4a. It does**: `v_dot4_i32_i8` (also `v_dot2_f32_f16`, `v_dot2_i32_i16`).
   **[verified]** `__builtin_amdgcn_sdot4(a, b, c, false)` compiles to `v_dot4_i32_i8` with hipcc 6.3.4 `--offload-arch=gfx906`.
   `__hfma2` compiles to native `v_pk_fma_f16` **[verified]**. So the P100 vmad/xmad emulations should be *replaced* by
   the native op, not ported. Native dp4a is a 1-instruction win over their 4/8-instruction emulation.
3. **The repo already has a HIP branch (`FNX_HIP`, `engine/src/hip/`), but it targets RDNA (gfx1100/gfx12xx, wave32,
   WMMA) and is not self-contained.** It depends on Strata-tree pieces that are *not in this repo*:
   `include/strata/hip_compat/{cuda_runtime.h,intrinsics.hpp}`, CMake targets `strata_hip_runtime`, `STRATA_HIP_BLAS_TARGETS`,
   variable `STRATA_HIP_ARCH_LIST`. `engine/CMakeLists.txt` also hard-rejects every arch except gfx11xx/gfx120x
   (`_fnx_hip_ok`). gfx906 has **no WMMA and no MFMA** (MFMA starts at gfx908), so `hip/mma.h` and every `mma_wmma12`
   path are dead for us.
4. **Right strategy: HIP-ify the P100 (`FNX_ARCH < 70`) code path, not the RDNA one.** The engine already carries a
   complete no-tensor-core path for sm_60 (`p100_moe.cu`, `p100_attn.cuh`, `p100_moe_rows.cuh`, `p100_iq_gemm.cuh`,
   `attn_prompt.cuh:192-371`, `gdn_prompt.cuh:171`). gfx906 maps onto exactly that class (packed fp16 FMA, no matrix unit,
   no bf16 speed, 48 KB→64 KB LDS). Reuse `FNX_HIP` only for the host/API half (hipHostMalloc, streams, graphs, hipBLAS) and
   introduce a new switch (`FNX_GFX906`) that forces the `<70` compute paths. Several `#if FNX_HIP` blocks currently
   *select RDNA compute paths* and must be changed to `#if FNX_HIP && !FNX_GFX906` (listed in §4.1).
5. **Single card.** `FNX_NCARD` is a compile-time constant, `ncard_ok()` requires `n >= 2` (`card_split.hpp:13`), and the
   prompt-path "host ring" / gather machinery is written for ≥2 cards. `engine-q4e/src/q4e.cu` hard-codes `Card k[2]`
   (`:790`). Both need real surgery (§3.3).
6. **Toolchain trap on this box [verified].** Plain `hipcc` from `/opt/rocm-6.3.4` picks up *Ubuntu's* `libamdhip64-dev`
   headers in `/usr/include/hip` (newer, incompatible builtins: `__builtin_amdgcn_wavefrontsize`, 3-arg
   `__builtin_amdgcn_fence`) and gcc-16's libstdc++ (clang 18 chokes on it). The working recipe is the one already in
   `~/llmstuff/llama.cpp-q4/build-q4b/CMakeCache.txt`:
   `--rocm-path=/opt/rocm-6.3.4 -isystem /opt/rocm-6.3.4/include -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15`
   (that makes `__builtin_amdgcn_sdot4` and `__hfma2` compile cleanly **[verified]**). Also note `/opt/rocm` → 6.2.0, not 6.3.4:
   always set `ROCM_PATH=/opt/rocm-6.3.4`.
7. **Model-size discrepancy for Task D.** `docs/Q4E.md:7,108` says q4e's Qwen4-35B-A3B UD-Q4_K_XL is **36 GB** and needs **64 GB RAM**;
   PLAN.md says 64 GB of weights. Resolve against the real file on disk before choosing between q4e and engine-32g.

## 1. Engines and what each is

| Dir | What | Target model | Cards | Build | Port relevance |
|---|---|---|---|---|---|
| `engine/` | "split" engine (sFNX lineage), 9-part `kernels.cu`; `MODEL=q35` selects Qwen4-35B-A3B geometry (`FNX_Q35=1`) | fnx (default) or q35 | `FNX_NCARD` 2..8 (static) | CMake via top `CMakeLists.txt` / `build.sh` | **Primary candidate.** Has FNX_ARCH<70 and FNX_HIP branches. |
| `engine-32g/` | Python patches applied to a *copy* of `engine/` (`build.sh --32g`), `FNX_SSD_EXPERTS` + RAM tier; `ssd.hpp` | same as engine | same | patches `engine/` into `build-32g/engine-32g` | Only low-RAM mode; arch-neutral host code. Applies on top of whatever we do to `engine/` **if the patch anchors still match** (they `check every edit`; see §5.4). |
| `engine-q4e/` | single-TU engine for Qwen4-35B-A3B, batch-4 conversations, own server (`q4e_serve.cpp`) | q35 only | **exactly 2** (`Card k[2]`) | `engine-q4e/build.sh` (raw nvcc) | Second candidate; most P100-specific tuning (`mb_isa`, PRMT/lop3 tricks); biggest 2-card assumptions. |
| `engine-inkling2/` | Inkling-2 Mini engine, 4 near-duplicate source trees (`src`, `src-1c`, `src-pp`, `src-tpb`) | **not our model** | 1–2 | raw nvcc | **drop** (§2.3). |
| `engine-q35/` | Python only (`serve_qwen4.py`, `d2_*.py`) | – | – | – | no CUDA. |

## 2. Per-file inventory and verdicts

Verdict key: **AS-IS** = hipcc compiles it with only the global shim of §4 (no per-file edit);
**EMU** = needs emulation / mechanical rewrite of specific constructs; **REDESIGN** = structural change;
**DROP** = not used on gfx906.
Counts are grep hits (`shfl` = `__shfl*`, `bal` = `__ballot/__any/__all/__match`, `asm` = inline asm statements).
"warp32" means the file bakes in 32-lane logical warps (`& 31`, `>> 5`, `0xffffffff`, `__syncwarp`).

### 2.1 `engine/` (Qwen4-35B-A3B via `FNX_Q35=1`)

| File | Lines | Arch-sensitive content | Verdict | Concrete patch |
|---|---:|---|---|---|
| `p100_compat.h` | 66 | `vmad`/`prmt`/`mad.wide.s16` PTX asm; `#define __dp4a`, `__nanosleep` | **DROP → replace** | New `gfx906_compat.h`: `__device__ int fnx_dp4a(int a,int b,int c){return __builtin_amdgcn_sdot4(a,b,c,false);}`; `#define __dp4a fnx_dp4a_vmad`/`fnx_dp4a_xmad` both → it; `fnx_nanosleep(n){ __builtin_amdgcn_s_sleep(1); }`. Force-include via `-include`. |
| `iq3s_x.cuh` | 41 | generated "xmad" dp4a form; `build.sh` byte-compares it against `gen_iq3s_x.sh` output | **EMU** | Regenerate from the HIP vendor `vecdotq.cuh` or hand-substitute `ggml_cuda_dp4a`; make `build.sh`'s `cmp -s` check skippable (`SKIP_IQ3SX_CHECK=1`). |
| `dense.cuh` | 335 | `__dp4a` (xmad/vmad forms via `FNX_DP4A_FORMS`), `asm prmt.b32` (:263), shfl 2, HFMA2 6 | **EMU** | Map both dp4a forms to sdot4 (above). Replace `asm("prmt.b32 %0,%1,%2,%3;"…)` with `__byte_perm(a,b,c)` (HIP implements it; lowers to `v_perm_b32`). |
| `moe_q4k.cuh` | 156 | `__dp4a` ×4 (:66-69), `asm volatile("" ::: "memory")` | **AS-IS** | After compat header. The empty memory-clobber asm is legal in clang. |
| `kernels.cu` | 2869 | shfl 22, 13 full-mask uses, `asm volatile("ld.global.cg.u32")` (:2809), `FNX_HIP` shim un/redef block (:21), HFMA2 28, `__ldg` | **EMU** | (a) shuffle/ballot macros §3.1; (b) replace the `ld.global.cg` asm with `__builtin_nontemporal_load` or the `__ldcg` from `hip/fnx_hip.h:26`; (c) `FNX_KPART` 9-way split is fine for hipcc. |
| `attn_prompt.cuh` | 388 | `nvcuda::wmma` path (`#if FNX_ARCH >= 70`, :21-190) + **P100 path (`#if FNX_ARCH < 70`, :192-371)**; shfl 10 | **EMU** | Compile with `FNX_ARCH=60` semantics → wmma block is excluded, P100 block is kept. Fix shuffles only. |
| `qsa.cuh` | 862 | wmma block `#if FNX_ARCH >= 70` (:347-402); `#if FNX_HIP … __match_any_sync(0xffffffffull)` (:431-436) *assumes wave32*; shfl 14, 10 ballots | **EMU** | Change :431/:436 guards to `#if FNX_HIP && !FNX_GFX906` / `#if (FNX_HIP && !FNX_GFX906) \|\| FNX_ARCH >= 70` so the existing fallback `if (in) atomicAdd(&hist[bin],1u)` is used (slower histogram, correct). Ballots via §3.1 helper. |
| `topk.cuh` | 157 | same `__match_any_sync` pattern (:59-64), 3 ballots, 7 full-mask | **EMU** | Same guard change as `qsa.cuh`. |
| `gdn_core.cuh`, `gdn_prompt.cuh` | 227 / 471 | shfl 4/2, `#if FNX_HIP` picks gfx12 layout (`GCB=16`, f32 k/q, 58 KB LDS, :166) vs `FNX_ARCH<70` layout (f16 k/q, 41.6 KB, :171) | **AS-IS / EMU** | gfx906 has 64 KB LDS, so the HIP layout (bit-identical to CUDA) fits (58 KB) and is the better choice: keep `FNX_HIP` branch. Check `static_assert` at :275 stays disabled under HIP (it is). Fix shuffles. |
| `hc.cuh` | 565 | grid-wide barrier: `volatile` spin + `__threadfence` + **`__nanosleep(64)`** (:124); `asm volatile("prefetch.global.L2")` ×3 (:301-303); `__ldcg`; shfl 4 | **EMU** | `__nanosleep` → `__builtin_amdgcn_s_sleep`; **delete the PTX prefetches** (gfx906 has no prefetch instruction; the `__builtin_prefetch` is a no-op there). Barrier needs *all blocks co-resident*: the grid is sized from SM count; with hipcc use `hipOccupancyMaxActiveBlocksPerMultiprocessor × 60 CUs` and re-check LDS/VGPR so the 60 CUs hold it. `__ldcg` exists in `hip/fnx_hip.h:26` (agent-scope atomic load). |
| `moe.cuh` | 952 | 12 ballots, 23 full-mask, shfl 11, `asm volatile("mov.u64 %0,%%globaltimer")` (:336), `__nanosleep` | **EMU** | `globaltimer` → `wall_clock64()` (100 MHz on gfx9) or `clock64()`; ballots via §3.1. Heavy use of lane-indexed cache scans (`ballot`→`ffs`) is the most wave64-sensitive code in the repo: every `__ballot_sync` result is consumed as 32 bits. |
| `p100_attn.cuh` | 483 | shfl 17, `__ldg` 25, HFMA2 | **AS-IS** | Shuffle macros only. This is the P100 attention path: the model to follow. |
| `p100_moe.cu` | 770 | `__ldg` 17, HFMA2 3, tiles of 48/96 rows (`FNX_PF_JOB`) | **AS-IS** | Set `-DFNX_PF_JOB=96` (static_assert in `kernels.hpp:34` ties 96 to `FNX_ARCH < 70`). Check occupancy; wave64 doubles threads per wave but the mapping is block-level. |
| `p100_moe_rows.cuh` | 1068 | shfl 10, 1 ballot, `__ldg` 35, HFMA2 32 | **EMU** | Ballot at :995 via helper; otherwise native `v_pk_fma_f16`. |
| `p100_iq_gemm.cuh` | 918 | `__ldg` 26, HFMA2 8, fp16 tiles | **AS-IS** | – |
| `p100_dma.cuh`, `p100_dma_box.cuh` | 391 / 27 | host-mapped DMA/copy kernels, 2 `cudaSetDevice` | **AS-IS** | Needs `cudaHostAlloc(Mapped)`→`hipHostMalloc(hipHostMallocMapped)` via shim. |
| `p100_cpu.cuh` | 1055 | host AVX2 code in a `.cuh` | **AS-IS** | Host only (target-attribute functions); clang accepts. |
| `p100_over.hpp`, `pf_common.cuh`, `pf_ring_plan.hpp` | – / 325 / – | `pf_common.cuh`: host-ring copy/add-gather kernels, 12 device refs, `FNX_HIP` fences & `__hip_atomic_load` (:130-165) | **AS-IS** | The HIP branches there are already system-scope-fence correct; keep. Multi-card content is unused at NCARD=1. |
| `moe_mma.cu` | 113 | `#include <mma.h>`; `FNX_HIP` shim un/redef (:14-29); `#if FNX_ARCH < 70` → forwards `moe_gate_up_mma` to `p100_moe` (:36) | **EMU** | Under `FNX_ARCH=60` this file is already a thin forwarder. Remove the `#include <mma.h>` (no such header with gfx906; `hip/mma.h` is RDNA-only). |
| `moe_mma.cuh`, `moe_mma_iq.cuh` | 509 / 229 | `mma.sync.aligned.m16n8k16 / m8n8k4` PTX asm, `v_wmma` builtins, wmma fragments | **DROP** | Dead under `FNX_ARCH < 70`. No gfx906 equivalent (no MFMA). If a faster gfx906 expert kernel is wanted later, write it with `__builtin_amdgcn_sdot4` over Q4_K nibbles (Task C+). |
| `engine.cu` | 2451 | 111 device/card refs, `asm globaltimer` (:1527), `#if FNX_HIP` includes `hip/peer.h`, `hip/rccl.h` (:27), peer probe (:173), `pxalloc`/`hxalloc` | **REDESIGN (host)** | Gate peer/RCCL includes and probing behind `NCARD>1`; `globaltimer` → `wall_clock64()`; run with `FNX_PEER=0`. Verify NCARD=1 degenerate paths (§3.3). |
| `engine_common.cu` | 1851 | 88 device refs, FNX_HIP branches (:287 `precap`, :328 lazy capture) | **REDESIGN (host)** | Same NCARD=1 audit. The HIP defaults (`FNX_PRECAP=1`, `FNX_CAPTURE_AFTER=2`) are RDNA-measured: A/B them on gfx906. |
| `prefill.cu` | 2318 | 76 device refs, 19 cuBLAS refs (`cublasGemmEx`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, `cublasSetMathMode`), host ring | **REDESIGN (host)** + **EMU** | fnx_hip.h already maps cuBLAS names; on gfx906 hipBLAS→rocBLAS/Tensile fp16 GEMM works (no tensor ops, math-mode setter is a no-op). Check rocBLAS 6.3.4 ships gfx906 Tensile logic (it does for gfx906 in the stock build). Ring paths unused at NCARD=1. |
| `dflash2.cu` | 1001 | 22 device refs, shfl 4, HFMA2 8 | **EMU** | MTP/DFlash-2 drafter for q35: needed for the speed target (llama.cpp baseline uses MTP). Shuffles + NCARD. |
| `selftest.cu` | 324 | wmma test (`nvcuda`), dp4a test, `hip/selftest_policy.hpp` gate | **EMU** | Delete the wmma case from the `tests[]` table (:312), keep dp4a/expert/dense/recurrent tests: a ready-made correctness oracle for Task B/C. |
| `engine.hpp`, `engine_impl.hpp`, `engine_parts.hpp`, `kernels.hpp`, `session.*`, `batch.*`, `elastic.*`, `store.*`, `gguf.*`, `model.*`, `cpu_experts.*`, `numa_ring.hpp`, `owned.hpp`, `env.hpp`, `rope*.hpp`, `stop_iso.hpp`, `tensor_convert.hpp`, `peer_probe.hpp`, `batch_plan.hpp`, `card_check.hpp`, `card_split.hpp`, `dflash2.hpp` | host C++ | CUDA runtime API; `card_check.hpp::require_card_arch` compares `major*10+minor` to `FNX_ARCH`; `model.cpp::check_cards` (BAR1/IOMMU sysfs, VRAM-based refusals) | **AS-IS (+2 patches)** | (1) `require_card_arch`: for HIP compare `hipDeviceProp_t::gcnArchName` to `"gfx906"` (hipDeviceProp major/minor for gfx906 are 9.0 → "cc 90 ≠ arch"); (2) set `FNX_SKIP_BAR1_CHECK=1` or teach `check_cards` the MI50 BAR; (3) `card_split.hpp:13` `ncard_ok`: `n >= 1`. |
| `hip/cuda.h` | 54 | driver-API stream mem-ops via kernels | **AS-IS** | Only the multi-card ring uses it; harmless. |
| `hip/fnx_hip.h` | 85 | extra name maps, `__ldcg`, graph-update shim, memcpy-on-side-stream | **AS-IS** | **Keep and reuse**: it is the best existing cuda→hip supplement. Force-include it. |
| `hip/mma.h` | 102 | `nvcuda::wmma` on `v_wmma_f32_16x16x16_f16` (gfx11/12) | **DROP** | `__builtin_trap()` on gfx906. Remove from include path. |
| `hip/peer.h`, `peer_policy.hpp`, `rccl.h`, `rccl_dl.hpp`, `selftest_policy.hpp` | 150/43/127/85/53 | peer access, RCCL | **DROP (NCARD=1)** | Never compiled when `NCARD==1` and `FNX_PEER=0`. |
| `tools/moe_tile_test.cu`, `tools/cpu_exact_gpu_test.cu` | 135 / 226 | test mains | **AS-IS** | Useful as Task B harness seeds (moe tile vs file). |
| `tools/*.cpp`, `tools/*.hpp` | host | CPU unit tests | **AS-IS** | Pure C++; run them first as a sanity check. |

### 2.2 `engine-q4e/`

| File | Lines | Arch-sensitive content | Verdict | Concrete patch |
|---|---:|---|---|---|
| `src/q4e.cu` | 3802 | `Card k[2]` (:790), `cudaDeviceCanAccessPeer` (:978-979), 60 `cudaSetDevice`, mapped `cudaHostAlloc`, CUDA graphs, 19 warp32 idioms | **REDESIGN** | (1) `Card k[NCARDS]` with `constexpr int NCARDS = Q4E_NCARDS;` default 1; delete `k[1].…` memcpy/compare blocks (:2298-2405) under `if constexpr`. (2) Drop peer probe. (3) Weights that were split across 2×16 GB must all be placed on one card: re-derive per-card sizing (Task D). (4) Compile with `-fgpu-rdc`-free single TU: 3.8k-line TU with every window size instantiated will take far longer than 6-10 min on a Ryzen 5 3600; budget it. |
| `src/q4e_kern.cuh` | 735 | shfl 8 (`o=16` xor loops + argmax with `(v,i)` pair), `__byte_perm`, `lop3`-style PRMT int→float tricks (:115), HFMA2 | **EMU** | Warp macros §3.1. `__byte_perm` is supported. The "integer→float via mantissa of 2^23" trick (`0x4B000000`) is plain IEEE bit math and works unchanged on gfx906 (and AMD has fast `v_cvt_f32_ubyte0..3`, so a simpler `__uint2float_rn` path may be as fast). |
| `src/q4e_fast.cuh` | 572 | shfl 4, `__ldg` 20, HFMA2 8 | **EMU** | Warp macros. |
| `src/q4e_pf.cuh` | 1317 | shfl 16 (incl. `__shfl_up_sync` scan, :1095/:1104), `__ballot_sync` (:924), `__syncwarp`, HFMA2 sums in f16 (`TL`×`RL` registers) | **EMU** | `__shfl_up_sync` needs explicit `width=32` (xor<32 stays inside a 32-half, up/down do not). Registers: f16 accumulators are fine natively; recheck `__launch_bounds__(NT)` against the 256-VGPR limit. |
| `src/q4e_win.cuh` | 3624 | the main decode kernels: shfl 39, 5 ballots (:1683, 1856, 2001, 2230, 2267), `__popc/__ffs` consumers, `asm volatile("prefetch.global.L2")` (:3580), `__syncwarp`, `__launch_bounds__(WPB*32)` | **EMU** | Ballots via helper (they feed `__popc/__ffs` on 32-bit values); delete the prefetch asm; blocks of `WPB*32` threads are half-waves on 32-thread blocks: set `WPB` so threads%64==0. |
| `src/q4e_pf_read.cuh` | 852 | `cudaMemcpyPeerAsync` ×3 (:565, 616, 617), peer exchange of partial sums between the 2 cards, 20 device refs | **DROP (1 card)** | With one card the "other half's partial sum" is local: replace the exchange stage by a no-op and let the GEMM cover all rows. This also removes the 4 GB/card park buffers' 2-card layout. |
| `src/q4e_serve.cpp/.hpp`, `src/gguf_min.*`, `src/q4e_mock.cpp` | host | protocol server, GGUF reader | **AS-IS** | `q4e_mock.cpp` + `serve/build_mock.sh` build with no GPU: use for plumbing tests. |
| `bench/mb_isa.cu` | 82 | `asm lop3.b32` PTX | **EMU / low value** | Microbenchmark of sm_60 ISA rates; delete or rewrite for gfx906 (`v_bfi_b32`, `v_perm_b32`). |
| `bench/mb_moe.cu` | 471 | `asm lop3.b32` (:261), `-arch=sm_60` | **EMU** | Replace with `(w & mask) \| 0x4B000000` in C (clang emits `v_and_or_b32`). |
| `bench/{mb_attn,mb_attn_pf,mb_bq8,mb_gemm_abl,mb_hc,mb_launch,mb_mega,pf_bench}.cu` | 60–892 | `cudaSetDevice`, shfl in `mb_attn_pf`, `mb_mega` | **AS-IS (+§3.1)** | Microbenchmarks; fine as Task B kernel sources (pick `mb_gemm_abl.cu`, `mb_bq8.cu`, `mb_attn.cu`: small, self-contained, little warp code). |

### 2.3 `engine-inkling2/` (not the target model)

`src/`, `src-1c/`, `src-pp/`, `src-tpb/` are four forked copies (`ink2_kern.cuh` alone is 2788/1995/1975/1978 lines),
`ink2_v1.cu` 3.2k–4.3k lines, cuBLAS vision path, `-arch=sm_60`, `cudaSetDevice` ×34, `ink2_dflash2.cuh` HFMA2-heavy.
**Verdict: DROP** (different model; four copies). Same wave64/shuffle issues apply (`ink2_kern.cuh`: 17 shfl, 65 warp32 idioms) if ever revived.

Summary count: 72 `.cu/.cuh` files total = `engine/` 44 (+2 tools), `engine-q4e/` 8 src + 10 bench, `engine-inkling2/` 28 (4 trees).

## 3. Arch-sensitive intrinsic / assumption catalogue

### 3.1 Warp size (wave64) , the main one

| Construct | Where (≈ files / lines) | gfx906 behaviour | Fix |
|---|---|---|---|
| `__shfl_xor_sync / __shfl_up_sync / __shfl_sync (0xffffffffu, …)` | 32 files / ~326 lines | **Compile error [verified]** in ROCm 6.3.4: `_sync` variants are not declared unless `-DHIP_ENABLE_WARP_SYNC_BUILTINS`, and then `static assertion failed: The mask must be a 64-bit integer` for a 32-bit mask | Header `warp32.h` (force-included): `#define __shfl_xor_sync(m,v,o,...) __shfl_xor(v,o,##__VA_ARGS__ , 32)` style wrappers that ignore `m` and fix `width=32`. xor with offset ≤16 never crosses the 32-halves, so reductions are correct without further change; **`up`/`down`/`__shfl` need `width=32`** or lane 32 reads lane 31. (The Strata `hip_compat::shfl_*_sync` wrappers referenced in `moe_mma.cu:26-28` are the missing shim doing this for wave32; rewrite for wave64.) |
| `unsigned b = __ballot_sync(0xffffffffu, p)` then `__popc(b)`, `__ffs(b)`, `b >> lane` | `moe.cuh` (12), `qsa.cuh` (10), `q4e_win.cuh` (5), `topk.cuh`, `p100_moe_rows.cuh`, `prefill.cu`, `q4e_pf.cuh` | HIP ballot returns 64 bits; the odd 32-thread half's result sits in bits 32-63 and a truncating `unsigned` assignment would read the *even* half's bits for both | `__device__ unsigned fnx_ballot32(bool p){ return (unsigned)(__ballot(p) >> (threadIdx.x & 32)); }` (assumes blockDim.x is a multiple of 32 and warps are the tid-aligned 32-groups, true for these kernels). |
| `__match_any_sync(mask, key)` | `qsa.cuh:431`, `topk.cuh:59` (+ the `FNX_ARCH<70` fallback) | exists in HIP but 64-lane semantics; code then does `(tid & 31) == __ffs(peers)-1` | Take the existing no-match fallback (`atomicAdd(&hist[bin],1)`): guard change in §2.1. |
| `__syncwarp()` | `q4e_pf.cuh`, `q4e_win.cuh` (≥6) | HIP: `__syncwarp` is a no-op barrier on a wave (full wave64 executes lockstep) | Fine. Do not rely on independent-thread scheduling anywhere. |
| `tid & 31`, `tid >> 5`, `/ 32` lane/warp math | ~263 lines | still self-consistent (logical 32-lane warps, two per wave) | Safe if each logical warp's data movement is only via xor ≤16 shuffles / LDS. Review every `__launch_bounds__(WPB*32)` where WPB is odd: the odd leftover warp wastes half a wave. |
| `warpSize` | various | 64 | grep for `warpSize` and replace uses that mean "32 logical" with a constexpr `FNX_LANES=32`. |
| Divergent early-exit loops in one half-wave | cache scans in `moe.cuh`, grid barrier in `hc.cuh` | halves share an EXEC mask but not a PC: safe | none. |
| Full-wave64 rewrite (use all 64 lanes per warp) | everywhere | 2× lane parallelism per instruction | **Optimisation, not port**: defer past correctness. |

### 3.2 Instructions / intrinsics

| Intrinsic | Count | Status on gfx906 | Action |
|---|---:|---|---|
| `__dp4a` (emulated vmad / xmad) | 4 files, 11 lines (+ generated `iq3s_x.cuh`) | **native** `v_dot4_i32_i8` **[verified]** | `__builtin_amdgcn_sdot4(a,b,c,false)`; unsigned: `__builtin_amdgcn_udot4`. Both emulations deleted. |
| `__hfma2`, `__hmul2`, `half2` math | 58 files, ~404 lines | native `v_pk_fma_f16` **[verified]**, `v_pk_mul_f16` | none. This is gfx906's good path. |
| `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) | unused today | native on gfx906 | **optional win**: f16×f16→f32 dot for attention QK and the f32 sums that currently use HFMA2→f32 conversions. |
| `nvcuda::wmma`, `mma.sync` | `attn_prompt.cuh`, `qsa.cuh`, `moe_mma.cuh`, selftest; 10 files / 77 lines | **absent** (no WMMA, no MFMA on gfx906) | Take the `FNX_ARCH<70` branches (already present for attention + experts + gdn). |
| `__nanosleep` | `hc.cuh:124`, 1 more | absent | `__builtin_amdgcn_s_sleep(n)`. |
| `asm("prefetch.global.L2")` | `hc.cuh:301-303`, `q4e_win.cuh:3580` | PTX won't assemble; gfx906 has no prefetch op | delete. |
| `asm("ld.global.cg.u32")` | `kernels.cu:2809` | PTX | `__builtin_nontemporal_load` / `__ldcg` (`hip/fnx_hip.h`). |
| `asm("mov.u64 %globaltimer")` | `engine.cu:1527`, `moe.cuh:336` | PTX | `wall_clock64()` (constant 100 MHz) or `clock64()`. |
| `asm("prmt.b32")` / `__byte_perm` | `dense.cuh:263`, `p100_compat.h`, `q4e_kern.cuh` | `__byte_perm` OK; raw PTX not | `__byte_perm`. |
| `asm("lop3.b32")` | `engine-q4e/bench/{mb_isa,mb_moe}.cu` | PTX | plain C. |
| `cp.async`, cooperative groups, `redux`, `__reduce_*`, bf16 types, `ldmatrix` | **0 hits** | n/a | nothing to do (good: PLAN's bf16 rule is already satisfied). |
| `__ldg` / `__ldcg` / `__ldcv` | 46 files / 617 lines (mostly `__ldg`) | HIP provides `__ldg`; `__ldcg` via `fnx_hip.h`; `__ldcv` used only in non-HIP branch | none. |
| Atomics (`atomicAdd` half/float, `atomicOr`) | many | native 32-bit; fp16 atomics absent | check for `atomicAdd(__half*/__half2*)` (none found by grep, verify at compile). |
| Memory model: `volatile` spin flags, `__threadfence`, `__threadfence_system` | `hc.cuh`, `hip/cuda.h`, `pf_common.cuh` | OK; use agent scope for inter-block, system scope for host flags | keep; sanity-test `hc.cuh` barrier for hangs (co-residency). |
| LDS size | gdn/attn tiles up to 58 KB | gfx906: 64 KB/block | `FNX_HIP` GDN layout fits. Anything assuming 96 KB (Volta) is behind `ARCH>=70`. |
| VGPR budget | `__launch_bounds__(256)` kernels | 256 VGPR/lane at 1–4 waves/SIMD | no code change; occupancy will differ, retune `__launch_bounds__` second. |
| Fast math | CMake `--use_fast_math --expt-relaxed-constexpr` | hipcc has `-ffast-math` | **Dangerous**: the engine relies on bit-reproducible sums (selftest, `FNX_CPU_EXACT`). Use `-fgpu-flush-denormals-to-zero` off and avoid `-ffast-math`; try `-fno-fast-math -ffp-contract=fast` first, keep `__expf` etc. |

### 3.3 Device-count / topology assumptions

| Item | Where | Single-MI50 action |
|---|---|---|
| `FNX_NCARD` compile-time, `ncard_ok()` requires `n>=2`, `NQH % NCARD`, `FF/32 >= n` | `model.hpp:18-92`, `card_split.hpp:13,78` | relax to `n>=1`; build `-DFNX_NCARD=1`; audit the 76 (`prefill.cu`) + 111 (`engine.cu`) + 88 (`engine_common.cu`) device refs for `for (c=0;c<NCARD;++c)` rings that assume a neighbour (`(c+1)%NCARD`, `1-c`). With one card the ring/sums should be identity. **This is the highest-risk host change; if it fights back, fall back to REDESIGN of the exchange as no-ops.** |
| `PfGatherDst::p[NCARD]`, `RING_MAX`, host-ring buffers | `pf_common.cuh` | degenerate arrays of 1: fine. |
| Peer access / probe / RCCL | `engine.cu:173`, `hip/peer.h`, `hip/rccl*` | `FNX_PEER=0`; compile out. (The repo's own check `nm -D … | grep peer` in `build.sh` also asserts there are none: keep.) |
| BAR1 / IOMMU sysfs checks | `model.cpp::check_cards` | `FNX_SKIP_BAR1_CHECK=1` (MI50 BAR is 256 MB-or-larger depending on Resizable BAR; check). |
| Arch check `cc == FNX_ARCH` | `card_check.hpp:17` | compare `gcnArchName`. |
| `Card k[2]` | `q4e.cu:790` | see q4e REDESIGN row. |
| `SSD_DEVS` indexing `dev & (SSD_DEVS-1)` | `engine-32g/ssd.hpp:117` | fine for 1 card (device 0). |
| Weight placement: "the cards hold X experts, rest via host" | `FNX_SSD_EXPERTS`, `FNX_CPU_EXPERTS` | with 1×32 GB the *same* code just has twice the per-card budget; the budget is Task D. |

### 3.4 CUDA-only headers and libraries

| Header / lib | Where | HIP replacement |
|---|---|---|
| `<cuda_runtime.h>`, `<cuda_fp16.h>`, `<cuda.h>` | 50+ files | `<hip/hip_runtime.h>`, `<hip/hip_fp16.h>`; keep the `#include <cuda_runtime.h>` spelling by putting a shim dir first on `-I` (what `engine/src/hip/` and the missing Strata `hip_compat/` do). **The shim `cuda_runtime.h` is missing here**: use llama.cpp's `ggml/src/ggml-cuda/vendors/hip.h` (maps `cuda*`→`hip*`, `cublas*`→`hipblas*`, defines `GGML_USE_HIP`) plus `engine/src/hip/fnx_hip.h` for the extras. |
| `<mma.h>` | `moe_mma.cu:7`, wmma users | none: drop (`hip/mma.h` is RDNA only). |
| cuBLAS (`cublasGemmEx`, `Sgemm`, `SetMathMode`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`) | `prefill.cu` (19), `pf_common.cuh` (3), `selftest.cu` (5), `engine-inkling2` | hipBLAS (`-lhipblas`). `fnx_hip.h` maps `CUBLAS_COMPUTE_16F`, `…TENSOR_OP`, `…TENSOR_OP_MATH`. Verify hipBLAS 6.3 `hipblasGemmEx` signature (`hipblasComputeType_t`). |
| ggml-cuda `common.cuh`, `vecdotq.cuh`, `ggml-common.h` | `kernels.cu`, `moe_mma.cu`, `engine.cu`, `iq3s_x.cuh` etc. | already HIP-aware (`GGML_USE_HIP`) at the pinned llama.cpp commit `3cf03257…` (verify `vendors/hip.h` exists there). Local checkouts for offline use: `~/llmstuff/llama.cpp*`; `build.sh` insists on the pinned SHA: override `GG=` and relax the `rev-parse` check if offline. |
| `cuda_pipeline`, `cuda/std`, `cooperative_groups`, `cudaLaunchCooperativeKernel`, NVML, NCCL | **0 hits** | nothing. |
| CUDA graphs (`cudaGraph*`, stream capture) | `engine*.cu`, `q4e.cu` | `hipGraph*` (shim). `fnx_hip.h` already carries workarounds for legacy-stream memcpy during capture. ROCm 6.3 graph support on gfx906 is functional but slower to instantiate: keep `FNX_PRECAP`/`CAPTURE_AFTER` env-tunable. |
| `cudaHostAlloc(Mapped/Portable)`, `cudaHostRegister` | `q4e.cu`, engine host rings, `ssd.hpp` | `hipHostMalloc(…Mapped/Portable)`, `hipHostRegister`. Page-locked RAM is the 32g mode's backbone: with 30 GB total RAM keep an eye on `ulimit -l` and on the 13 GB free while `:8191` is resident (Task D). |
| `cudaOccupancy*`, `cudaDeviceGetAttribute`, `cudaGetDeviceProperties` | 10 files / 26 lines | direct hip equivalents; `totalGlobalMem`/`multiProcessorCount` are right (60 CUs). |
| `cuStreamWriteValue32 / cuStreamWaitValue32` | `hip/cuda.h` | already emulated with 1-thread kernels. Unused at NCARD=1. |

## 4. Build-system diff sketch (nvcc → hipcc, gfx906)

### 4.1 Shared pieces to add (new files, no source edits)

```
engine/src/gfx906/cuda_runtime.h   # tiny: #include "<llama.cpp>/ggml/src/ggml-cuda/vendors/hip.h" (or own #defines) 
engine/src/gfx906/gfx906_compat.h  # sdot4 __dp4a, s_sleep __nanosleep, fnx_ballot32, *_sync→width-32 shuffles, wall_clock/globaltimer
```
`FNX_GFX906=1` plus `FNX_ARCH=60` (the `<70` class; `kernels.hpp:34` then also allows `PF_JOB=96`) and `FNX_HIP=1`
(for the host/graph half). Guard changes required because `FNX_HIP` currently means "RDNA compute path":

| File:line | Now | Change to |
|---|---|---|
| `qsa.cuh:431,436` | `#if FNX_HIP` / `#if FNX_HIP \|\| FNX_ARCH>=70` | `#if FNX_HIP && !FNX_GFX906` / `… && !FNX_GFX906) \|\| …` |
| `topk.cuh:59,64` | same | same |
| `gdn_prompt.cuh:166` | `#if FNX_HIP` (gfx12 layout) | keep (64 KB LDS holds it) |
| `moe_mma.cu:14-29` | un/redef of shfl macros via Strata `hip_compat` | delete block; our `warp32.h` replaces it |
| `kernels.cu:21`, `engine.cu:27` | same un/redef block | same |
| `engine.cu:27,173,416` | peer/RCCL | `#if FNX_HIP && NCARD>1` |

### 4.2 `engine/` via top-level `CMakeLists.txt` (patch suggestion)

The top-level file is `LANGUAGES CXX CUDA`. For HIP: a parallel entry point is cleaner than editing the CUDA one,
e.g. `CMakeLists.hip.txt` (selected by `build-hip.sh`), and a HIP branch in `engine/CMakeLists.txt` that stops
requiring the missing Strata targets:

```cmake
# top: CMakeLists.hip.txt
cmake_minimum_required(VERSION 3.22)
set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "")
project(scream_gfx906 LANGUAGES CXX HIP)
find_package(hip REQUIRED)  find_package(hipblas REQUIRED)
set(STRATA_ENABLE_HIP ON) set(STRATA_ENABLE_CUDA OFF) set(STRATA_BUILD_SPLIT ON)
set(STRATA_HIP_ARCH_LIST gfx906)
add_library(strata_hip_runtime INTERFACE)
target_link_libraries(strata_hip_runtime INTERFACE hip::host)
set(STRATA_HIP_BLAS_TARGETS roc::hipblas)
set(CMAKE_HIP_FLAGS "--rocm-path=${ROCM_PATH} -isystem ${ROCM_PATH}/include -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15")
```
`engine/CMakeLists.txt` edits:
1. `_fnx_hip_ok` (`:46`): add `gfx906`. `set(STRATA_SPLIT_ARCH 1201)` (`:56`) → `60` when `gfx906`.
2. `target_compile_definitions` (HIP branch, `:124`): add `FNX_GFX906=1`; `FNX_NCARD=1`.
3. `target_include_directories`: put `${_sp}/src/gfx906` before `${_sp}/src/hip`; **remove** `hip/mma.h`'s dir (or `hip/` entirely, keeping only `fnx_hip.h` via the explicit `-include`).
4. `target_compile_options(... -include fnx_hip.h)` → also `-include gfx906_compat.h -DHIP_ENABLE_WARP_SYNC_BUILTINS` (the latter only if you keep any raw `_sync` use; with our wrappers it is not needed).
5. `selftest.cu` stays in the HIP list; strip wmma case.
6. Drop `split_fnx_run` / `split_cpu_exact_gpu_test` targets or add their HIP language variants (they are `LANGUAGE CUDA` explicitly at `:178,:186`; only built with `STRATA_BUILD_TESTS`).
7. Compile flags: replace `--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets` (CUDA-only) with `-O3 -fno-fast-math -ffp-contract=fast -fgpu-flush-denormals-to-zero=false`. (`--expt-relaxed-constexpr` is default behaviour in HIP.)
8. No `CUDA_RUNTIME_LIBRARY Shared` (the build.sh `nm -D | grep peer` guard still works, symbol names become `hipMemcpyPeer*`; keep the grep case-insensitive, it is.)
9. LDFLAGS: `hip::host`, `roc::hipblas`, `-lpthread`. No `CUDA::cuda_driver`.

`build.sh` edits (script shape, shown as a unified-diff sketch):

```diff
-. "$HERE/scripts/toolchain.sh"; pick_toolchain      # nvcc, CUDA 12.x check, gcc<=13
+. "$HERE/scripts/toolchain-hip.sh"; pick_hip_toolchain   # new: ROCM_PATH=/opt/rocm-6.3.4, hipcc present, clang 18; NO gcc cap
@@ cmake configure
-  -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" -DCMAKE_CXX_COMPILER="$HOSTCXX" \
-  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSTRATA_SPLIT_CARDS=2 ...
+  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_CXX_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
+  -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_SPLIT_HIP_ARCHS=gfx906 -DSTRATA_SPLIT_CARDS=1 \
+  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DSTRATA_GGML_DIR="$GG" ...
-nice -n 10 cmake --build "$B" --target strata-split-2 -j "$JOBS"
+nice -n 10 cmake --build "$B" --target strata-split-1 -j "${JOBS:-4}"   # Ryzen 5 3600: 6c/30 GB RAM; clang -O3 jobs ~1.5-3 GB each
```
- **`scripts/toolchain.sh`**: its nvcc/CUDA-12/gcc-cap logic is moot. New `toolchain-hip.sh`: `ROCM_PATH=${ROCM_PATH:-/opt/rocm-6.3.4}`, fail if `$ROCM_PATH/bin/hipcc` missing, **export `HIP_PATH=$ROCM_PATH`** and, per the verified recipe, `HIPFLAGS="--rocm-path=$ROCM_PATH -isystem $ROCM_PATH/include"` + libstdc++ pin (`-isystem /usr/include/c++/15 …`) to defeat both the `/usr/include/hip` shadowing and gcc-16.
- **`gen_iq3s_x.sh` check** (`build.sh` ~L66): skip/regenerate for HIP (§2.1 `iq3s_x.cuh`).
- **`peers=$(nm -D … | grep -i peer)`**: unchanged semantics. **`ldd … not found`**: add `$ROCM_PATH/lib` to the check's `LD_LIBRARY_PATH`.
- `--32g` flow: copies `engine/` *after* our modifications to `build-32g/engine-32g`, then runs `ssd_patch.py … ssd3g_patch.py` which match **exact CUDA-spelled source lines** (`cudaStreamSynchronize`, `cudaMemcpy(…cudaMemcpyDefault)`, `cudaEventCreateWithFlags`…). Do **not** rename `cuda*`→`hip*` in the sources (use the shim, §3.4), or the patch anchors stop matching and the build aborts by design. Likewise do not run hipify-perl over `engine/src`.

### 4.3 `engine-q4e/build.sh` (nvcc → hipcc)

Currently: `nvcc -O3 -std=c++17 -arch=sm_60 -ccbin $HOSTCXX -diag-suppress 177 …` for `q4e.cu`, `gguf_min.cpp`, `q4e_serve.cpp`.

```diff
-. "$ROOT/scripts/toolchain.sh"; pick_toolchain
-NV=("$NVCC" -O3 -std=c++17 -arch=sm_60 -ccbin "$HOSTCXX" -diag-suppress 177)
+. "$ROOT/scripts/toolchain-hip.sh"; pick_hip_toolchain
+HC=("$ROCM_PATH/bin/hipcc" $HIPFLAGS -O3 -std=c++17 --offload-arch=gfx906 -DQ4E_GFX906=1 -DQ4E_NCARDS=1 \
+    -include "$HERE/src/gfx906_compat.h" -Wno-unused-variable)   # -diag-suppress 177 is nvcc-only (clang: -Wno-unused-variable / -Wno-unused-but-set-variable)
-"${NV[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
+"${HC[@]}" -x hip -c -o "$B/q4e.o" "$HERE/src/q4e.cu"       # .cu → hipcc needs -x hip
-"${NV[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o"
+"${HC[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" -lpthread
```
- `gguf_min.cpp`, `q4e_serve.cpp`: plain C++ → compile with host `g++-13`/clang, no hip flags needed (they are `nvcc`-compiled today only for uniformity).
- Add `cuda_runtime.h`/`cuda_fp16.h` shim on `-I` (`src/gfx906/`), identical to `engine/`. q4e includes only those two (+ no cuBLAS), which makes it the *easier* target for the shim.
- `-ccbin` has no hipcc analogue: the host half is clang; do not pass gcc.
- Benchmarks (`BENCH=1`) link `pf_bench.cu`: build after the main binary works; its `-DQ4E_MAXPOS=40960` carries over.
- Compile time: 3.8k-line single TU, instantiated per window size; at `-O3` with clang on 6 cores this may be **slower** than nvcc's 6-10 min on a Xeon: use `ccache`, or split per window size if >20 min.

### 4.4 One-page flag cheat-sheet

| nvcc | hipcc/clang (gfx906) |
|---|---|
| `-arch=sm_60` / `CUDA_ARCHITECTURES 60` | `--offload-arch=gfx906` / `CMAKE_HIP_ARCHITECTURES gfx906` |
| `-ccbin g++-13` | none |
| `--use_fast_math` | **don't**; `-fno-fast-math -ffp-contract=fast` |
| `--expt-relaxed-constexpr` | default |
| `-diag-suppress 177` | `-Wno-unused-variable` |
| `-lcublas -lcuda` | `-lhipblas -lamdhip64` (via CMake `roc::hipblas`, `hip::host`) |
| `-include p100_compat.h` | `-include gfx906_compat.h -include hip/fnx_hip.h` |
| `-DFNX_ARCH=60` | keep `60` **and** add `-DFNX_HIP=1 -DFNX_GFX906=1` |
| (host) | `-DHIP_ENABLE_WARP_SYNC_BUILTINS` only if raw `__shfl_*_sync` remain |

## 5. Recommended order of attack (hand-off to Tasks B and C)

1. **Task B kernels (all verified to be warp-code-light):** `engine-q4e/bench/mb_gemm_abl.cu` (fp16 HFMA2 GEMM-ish), `engine/src/p100_moe.cu` or `p100_iq_gemm.cuh` via `engine/tools/moe_tile_test.cu`, and `engine-q4e/bench/mb_bq8.cu` (int8 dot → test `sdot4`). Use the §0.6 compile recipe; add `engine/src/selftest.cu`'s dp4a test as the CPU-vs-GPU oracle.
2. **Task C primary target: `engine/` with `MODEL=q35` + `--32g`** (it has the 32 GB/RAM-tier mode PLAN.md asks for, and the only P100-class no-tensor path + HIP host branch). Order: (a) shim + compat headers; (b) get the 9 `kernels_pN.cu` parts and `p100_moe.cu` compiling; (c) NCARD=1; (d) link; (e) 32g patch pipeline.
3. **Task C secondary: `engine-q4e/`** (single TU, only 2 CUDA includes, but `Card k[2]` surgery and a likely memory-math problem on one card: 36 GB model per Q4E.md; needs 64 GB RAM per its doc, the box has 30 GB → likely needs engine-32g's approach anyway).
4. Patch-anchor hygiene for `--32g`: apply the ports as *new files + guarded `#if`*, never as `cuda*`→`hip*` renames, and re-run `python3 engine-32g/ssd_patch.py` against the modified tree as the regression test.
5. Correctness oracle: `engine/tools/*_test.cpp` (CPU-only), `selftest.cu`, `docs/HANDOFF-FNX_CPU_EXACT.md` (bit-exact CPU reference for expert kernels), `engine-q4e/serve/test_protocol.py` + `build_mock.sh` (no-GPU server tests).

## 6. Risks / unknowns (not verified here)

- Whether `vendors/hip.h` at llama.cpp `3cf03257…` covers every `cuda*` name `engine/` uses (graph-update, memcpy-peer…): `hip/fnx_hip.h` already patches several; expect a handful of additions.
- `hc.cuh` grid barrier correctness with gfx906 occupancy; deadlock if the grid exceeds resident blocks (60 CUs).
- fp16 accuracy parity: HFMA2 accumulation order is identical to `v_pk_fma_f16`, but `-ffp-contract` and f16→f32 conversion instruction choice can change bits vs the P100 reference; use `selftest`/`CPU_EXACT` before trusting outputs.
- Peak-performance expectations: MI50 has ~13.4 TFLOPs fp16 packed, 1 TB/s HBM2; decode is bandwidth-bound; the P100-tuned tile sizes (48-row jobs, 32-lane tiles) were chosen for 732 GB/s / 56 SMs: retune after correctness.
- Unchecked: exact count and layout of `__launch_bounds__` vs gfx906's 1024-thread block limit (same as NVIDIA; fine), shared-memory bank width (gfx9: 32 banks × 4 B, same), and `__expf`/`__fdividef` mapping (`__expf` exists in HIP).
