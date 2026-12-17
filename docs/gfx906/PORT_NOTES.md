# PORT_NOTES — Scream-P100 engines -> MI50 (gfx906, ROCm 6.3.4), Task C (compile-only)

Build copy: `~/scream-work/engine-port/repo/` (copy of ~/scream-mi50 @ 20e8f0b; the real repo is untouched).
Status is at the bottom ("GATE STATUS") and is updated as the build progresses.

## Strategy (as PORTMAP)
`FNX_HIP=1` (host/API half: hipHostMalloc, streams, graphs, hipBLAS) + `FNX_ARCH=60` (the P100 no-tensor-core compute paths)
+ new `FNX_GFX906=1`. The cuda* spellings in the engine are NOT renamed (engine-32g patch anchors match them): a force-included shim maps them.
The repo's RDNA `FNX_HIP` compute branches and the missing Strata `hip_compat` tree are bypassed.

## Substantive changes vs upstream (all inside the build copy)

### New files
| File | Why |
|---|---|
| `engine/src/gfx906/gfx906_compat.h` | The one shim, force-included (`-include`) and reached via `cuda_runtime.h`/`cuda_fp16.h` forwarders. cuda*->hip* runtime macros (incl. `cudaHostAlloc`->`hipHostMalloc`, 3-arg `cudaGraphInstantiate`, template `cudaFuncSetAttribute`); wave64: `__shfl_{xor,up,down,}_sync` -> width-32 `__shfl*` (mask ignored), `__ballot_sync` -> `fnx_ballot32` (half-wave bits), `__any/__all_sync`, `__syncwarp` no-op; `__ldg` plain load; 16-byte `__ldcg(uint4)` (fnx_hip.h's template only does 4/8 B); `__ldcv`; `CUDART_CB`; `__nanosleep`->`s_sleep`; `fnx_globaltimer()`=`wall_clock64()*10`; **`__dp4a`, `fnx_dp4a_vmad`, `fnx_dp4a_xmad`, `ggml_cuda_dp4a` all -> native `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`)**. Replaces `engine/p100_compat.h` (vmad/xmad PTX emulations, no longer force-included). `__hfma2` is already native `v_pk_fma_f16`, nothing to change. |
| `engine/src/gfx906/{cuda_runtime.h,cuda_fp16.h,cuda_profiler_api.h}` | forwarders to the shim so repo `#include`s resolve unchanged |
| `engine/src/gfx906/cublas_v2.h` | cuBLAS -> hipBLAS (`HIPBLAS_V2`; `CUDA_R_16F`->`HIP_R_16F`; algo ids -> `HIPBLAS_GEMM_DEFAULT`; `cublasSetMathMode` no-op: no tensor ops on gfx906) |
| `engine/src/gfx906/mma.h` | empty `nvcuda::wmma` namespace (gfx906: no WMMA/MFMA). Shadows `src/hip/mma.h` (RDNA-only) because `src/gfx906` is first on `-I`. |
| `engine/src/gfx906/common.cuh` (+`type_traits.cuh`) | stand-in for ggml-cuda `common.cuh` (the real one drags ggml's HIP vendor header whose `__shfl*` macros collide). Provides `ggml.h`, `ggml-common.h` (block structs/tables, `GGML_COMMON_DECL/IMPL_CUDA`), `__vsubss4/__vsub4/__vcmpne4`, e8m0/ue4m3 converters, and `ggml_cuda_type_traits` (copied verbatim from llama.cpp 3cf03257 common.cuh:981-1174, MIT). |
| `Makefile.gfx906` | replaces the CUDA-only CMake (`LANGUAGES CXX CUDA`, CUDA arch checks). Same source list as `engine/CMakeLists.txt` (+`selftest.cu`, which the HIP list adds), same 9-way `kernels.cu` FNX_KPART split, same defines (`FNX_NCARD=2 FNX_ARCH=60 FNX_27B=0 FNX_Q35=1 FNX_HOSTRING=1 FNX_HIP=1 FNX_GFX906=1 FNX_PF_JOB=96`). Copies `vecdotq.cuh` next to our `common.cuh` shim into `build/ggml-shim/` because it uses a quote-include (`"common.cuh"` resolves in its own dir first). Flags: `-O3 -fno-fast-math -ffp-contract=fast` (NOT `-ffast-math`: bit-reproducible sums, CPU_EXACT). |
| `build-gfx906.sh` | build.sh flow for gfx906, incl. `--32g` (see commands) |
| `engine-q4e/build-gfx906.sh` | q4e raw hipcc build |
| `../ggml-pinned/` | `git archive 3cf03257f219afbe7334045ff7c6a06ac68c627d ggml` from ~/llmstuff/llama.cpp-q4 (object store only; checkouts there are at other commits). Headers only. `scripts/gen_iq3s_x.sh` on it reproduces `engine/src/iq3s_x.cuh` byte-for-byte (verified: IQ3SX_MATCH), so the pinned-header contract holds. |

### Edited sources (engine/src)
| File | Change | Why |
|---|---|---|
| `qsa.cuh:431,436`, `topk.cuh:59,64` | `#if FNX_HIP` -> `FNX_HIP && !FNX_GFX906` (both guards) | `__match_any_sync` is 64-lane semantics on wave64; falls to the existing `atomicAdd(&hist[bin],1)` fallback (slower, correct). |
| `kernels.cu`, `moe_mma.cu` (shfl/hip_compat blocks) | `#if FNX_HIP` -> `#if FNX_HIP && !FNX_GFX906` for the two blocks that undef our shuffle macros and redefine them via Strata `hip_compat::` | the Strata tree is not in this repo; our shim owns the macros |
| `moe.cuh:336`, `engine.cu:1527` | `asm("mov.u64 %globaltimer")` -> `fnx_globaltimer()` under `FNX_GFX906` | PTX |
| `dense.cuh:263` | `asm("prmt.b32")` -> `__byte_perm` | PTX (`v_perm_b32`) |
| `hc.cuh:301-303` | PTX `prefetch.global.L2` x3 compiled out under `FNX_GFX906` | no prefetch insn on gfx906 |
| `selftest.cu` | wmma kernel + `test_wmma` + its `tests[]` entry compiled out under `FNX_GFX906`; `h16()` uses memcpy instead of `__half_as_ushort` | no WMMA; overload mismatch in ROCm 6.3 |
| `engine-q4e/src/q4e_win.cuh:3580` (`k_l2`) | PTX prefetch -> volatile load under `Q4E_GFX906` | PTX |

### k_moe_mma / mma_884 decision
`moe_mma.cu` already has `#if FNX_ARCH < 70` -> forwards `moe_gate_up_mma`/`moe_down_mma` to `p100_moe` (FP16 HFMA2 expert kernel) and never includes `moe_mma.cuh` (where the Volta `mma.sync` asm lives). With `FNX_ARCH=60` the Volta kernel is **not compiled**; the p100_moe route is the decision. (If someone builds with `FNX_ARCH>=70 && FNX_GFX906`, the `#else` branch would hit the PTX asm and fail at parse time — intentional hard error.)

### NCARD
`FNX_NCARD` stays compile-time **2** (model.hpp static-asserts `ncard_ok`, `card_split.hpp:13` requires n>=2, the host-ring/gather code is 2-card shaped). The binary is `strata-split-2`. It builds for 2 logical cards; single-MI50 operation is a runtime/host-code job (below).

## Build commands (exact)
```
cd ~/scream-work/engine-port/repo
# primary, plain engine (q35):
make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906
# primary, --32g flow (copy of engine/, engine-32g patches, then compile):
bash build-gfx906.sh --32g          # MODEL=q35 default; output build-32g-gfx906/strata-split-2
# secondary:
bash engine-q4e/build-gfx906.sh     # output engine-q4e/build-gfx906/q4e
```
Core compile line (from Makefile.gfx906):
`/opt/rocm-6.3.4/bin/hipcc -x hip --rocm-path=/opt/rocm-6.3.4 -isystem /opt/rocm-6.3.4/include -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 -O3 -std=c++17 -fno-fast-math -ffp-contract=fast -w -fno-gpu-rdc --offload-arch=gfx906 <DEFS> -I build/ggml-shim -I engine/src/gfx906 -I engine/src/hip -I engine/src -I engine/tools -I ggml-pinned/ggml/{src/ggml-cuda,src,include} -include engine/src/gfx906/gfx906_compat.h -include engine/src/hip/fnx_hip.h -c X -o X.o`
Link: `hipcc ... -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib --offload-arch=gfx906 -lhipblas -lamdhip64 -lpthread -ldl` (without the -L/rpath, the Ubuntu libamdhip64.so.7 is picked and the binary dies at runtime on `hsa_amd_memory_get_preferred_copy_engine`).
Build use: ~1.5-3 GB RAM per compile job; box has ~13 GB free with :8191 resident -> `-j4` max (a -j6 run was OOM-killed once).

## Task E — required runtime surgery (single MI50) — NOT done here
1. **`model.cpp::check_cards` (HIP branch, ~l.147)**: allow-list is gfx1201/1200/1100-1103 only -> add `gfx906` (`strncmp(prop.gcnArchName,"gfx906",6)`), else the engine refuses the MI50 at start. Also `selftest_decide(...)` runs `selftest_card` on every non-gfx1201 card (set `FNX_SELFTEST=0` or accept the run: wmma case already removed).
2. **Device loops**: `for (c=0;c<NCARD;++c)` / `m.cards[c].dev` in `engine.cu` (111 refs), `engine_common.cu` (88), `prefill.cu` (76), `pf_common.cuh`, `batch.cpp`: both "cards" must map to device 0 *or* NCARD must become 1. Needs `ncard_ok` relaxed to `n>=1` (`card_split.hpp:13`, `model.hpp` static_assert), `NQH % NCARD`, `FF/32>=n` re-checked, and a `-DFNX_NCARD=1` build (target `strata-split-1`; the Makefile has `NCARD=`; CMake-only guards `[234]` are gone here). Rings/`(c+1)%NCARD`/`1-c` neighbour logic must degrade to identity.
3. **Peer sync / probes**: `engine.cu:173` (`peer_decide` / `peer_enable_and_probe`), `hip/peer.h`, `hip/rccl.h` (`engine.cu:27`), `PEER_DEFAULT_ON`: run with `FNX_PEER=0` and `FNX_PF_RCCL=0`; better compile out under `NCARD==1`. `build.sh`'s `nm -D | grep -i peer` guard will fail while those objects link: check `hipDeviceEnablePeerAccess`/`hipMemcpyPeer` references (the ported build-gfx906.sh warns instead of dying).
4. **BAR1/IOMMU**: `check_cards` BAR1 check is skipped by `FNX_HOSTRING=1` (already compiled that way); keep it.
5. **Grid barrier (`hc.cuh`)**: grid sized from `cudaDevAttrMultiProcessorCount` (=60 CUs on MI50) — needs all blocks co-resident; verify occupancy with `hipOccupancyMaxActiveBlocksPerMultiprocessor`, watch for hangs (`FNX_HC_GRID` env exists). `hc.cuh` `__nanosleep` is now `s_sleep 1`.
6. **fnx_hip.h defaults** `FNX_PRECAP=1`, `FNX_CAPTURE_AFTER=2`, `FNX_BATCH_DRAFT=1` were measured on RDNA: A/B on gfx906. Graph capture + `fnx_memcpy` side-stream trick is HIP-generic.
7. **Not-built-on-HIP stubs**: `FNX_VRAM_ELASTIC` (elastic.cpp) and the Store holder/worker (store.cpp) throw on HIP — fine for the 32g path.
8. **engine-q4e**: `Card k[2]` (q4e.cu:790), `cudaDeviceEnablePeerAccess`/`cudaMemcpyPeerAsync` exchange in `q4e_pf_read.cuh:523,565,616-617`, ~77 `k[0]/k[1]` sites: the q4e binary built here is the 2-card binary; one card needs the PORTMAP §2.2 redesign (all rows on one card, exchange stage a no-op).
9. **Correctness**: first run `selftest` (dp4a, expert tile, dense, recurrent) + CPU_EXACT; wave64 `fnx_ballot32` assumes blockDim%32==0 and tid-aligned halves; `__shfl_up/down` pinned to width 32.
10. Retune after correctness: PF_JOB, `__launch_bounds__`, tile sizes (P100-tuned).

## GATE STATUS (final)
- **PRIMARY engine/ MODEL=q35 + --32g: LINKED.** `repo/build-32g-gfx906/strata-split-2` (54 MB, sha256 8104372c...7ee7). All four engine-32g patches (ssd, ssd3, ssd3f, ssd3g) applied unchanged against the CUDA-spelled anchors. Links against `/opt/rocm-6.3.4/lib/libamdhip64.so.6`, libhipblas.so.2. Zero compile errors (warnings suppressed with `-w`).
  Also linked: plain engine `repo/build-gfx906/strata-split-2` (no 32g patches).
- **SECONDARY engine-q4e: LINKED.** `repo/engine-q4e/build-gfx906/q4e` (6.4 MB), 2-card (`Card k[2]`) as-is; additions needed vs. PORTMAP: `__ldcg` (4/8/16-byte) and peer/hostregister name maps in the shim, `k_l2` prefetch asm. `-DQ4E_GFX906=1`.
- Not run (compile-only; card busy). Nothing in ~/scream-mi50 modified (copy only).
- Known link-time note: both binaries still import `hipDeviceCanAccessPeer`/`hipDeviceEnablePeerAccess` (runtime-gated by `FNX_PEER=0`); upstream build.sh's "no peer symbols" check is replaced by a warning. Task E item 3.
- Caveats: flags `-w` hide warnings; the `--32g` rebuild after the last shim edit produced an identical binary hash. Compile times with -j4: plain engine ~12-15 min (kernels_p2 is the long pole), q4e.cu a few minutes.

---
# ADDENDUM — Task E-prep (2026-12-06): single-card surgery + bring-up kit (compile-only, nothing run on the GPU)
Diff of this step vs the Task C state: `~/scream-work/bringup/taskE-prep.diff` (originals: `~/scream-work/bringup/prep-orig/*.taskC`).
Build: `make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906-bringup` -> `repo/build-gfx906-bringup/strata-split-2` (log: `~/scream-work/bringup/build-bringup.log`).

## Source changes (all in the build copy, all marked "gfx906 Task E")
| # | File | Change |
|---|---|---|
| 1 | `engine/src/model.cpp` (PLE type check, ~l.1647) | accept `T_Q5_0` for `per_layer_token_embd.weight` (the Q4_K_M quant ships it as Q5_0, 14.08 GB, ne=[128,160003584]) |
| 1 | `engine/src/engine.cu` `Engine::embed_rows` (~l.1497) | Q5_0 branch in the host PLE gather: 22 B blocks (f16 d, u32 qh, 16 B qs); `x = ((qs nibble) | (qh bit j / j+16) << 4) - 16`, `dst = d*x` (low nibbles -> 0..15, high -> 16..31, ggml order) |
| 2 | `engine/tools/sfnx.cpp` (args l.116, load l.1151/1161) | `--mtp` optional: without it `--spec 0` is required and `--batch 1` only; `mtp.emplace` and `e->mtp_attach` skipped when absent |
| 2 | `engine/src/engine.hpp` | `Engine::has_mtp()` |
| 2 | `engine/src/session.cpp` | `Session` accepts K=0 *only* without a draft layer (and K>0 only with one): skips `draft_one` (d1=-1), n-gram lookup drafts still run (`lookup_drafts` already handles d1<0; drafts are "fixed" = empty `Dist`, which the speculative accept handles), else a 1-row window instead of the MTP chain |
| 2 | `engine/src/model.cpp` Q35 geometry check (~l.1595) | **found during this task, not in BUDGET:** the file has `block_count=40` and NO `nextn_predict_layers` -> the old check (`block_count != NL+1 || !has(nextn)`) threw "not Qwen4-35B-A3B's". Now: nextn = 0 if absent; require `nextn<=1 && block_count == NL+nextn`; prints a line when there is no draft layer |
| 3 | `engine/src/model.cpp` `check_cards` HIP branch | under `FNX_GFX906`: accept `gcnArchName` "gfx906" / "gfx906:..." only (the RDNA list kept for non-gfx906 builds). Note: the old `strncmp(...,7)` would NOT have matched "gfx906" (6 chars + ':'), so the length is explicit |
| 3 | `engine/src/model.cpp` self-test | `selftest_decide` runs the self-test on every arch but gfx1201 regardless of `FNX_SELFTEST`; under `FNX_GFX906`, `FNX_SELFTEST=0` now really skips it (loud line). Run once with `FNX_SELFTEST=1` |
| 4 | `engine/src/model.cpp` `Model::Model` ndev check | under `FNX_GFX906`: `ndev==1 && NCARD>1` accepted with a line; every other mismatch still throws |
| 4 | `engine/src/gfx906/gfx906_compat.h` | **logical->physical card map**: logical card c -> device `c % ndev`. `cudaSetDevice/GetDevice/GetDeviceProperties/DeviceGetAttribute/DeviceGetPCIBusId/DeviceCanAccessPeer/DeviceEnablePeerAccess/MemcpyPeerAsync` go through `fnx_*` wrappers. The current *logical* card is thread-local, so `cudaGetDevice` returns the logical id and all per-card caches keyed by it (hc_grid_, IQ tables, smem-set flags, `own_dev` releases, lat_check) stay per logical card. Identity when ndev >= NCARD. `CanAccessPeer` on one physical device -> 0 |
| 4 | `engine/src/hip/fnx_hip.h` | its `cudaDeviceGetPCIBusId` macro skipped under `FNX_GFX906` (the shim owns it) |
| 4 | `engine/src/engine.cu` peer/RCCL decision | when cards share a device (`fnx_phys_ndev() < NCARD`), FNX_PEER / FNX_PF_RCCL are forced "0" (host exchange) whatever the env says |

## Verification done (CPU only)
- **PLE Q5_0 dequant vs gguf-py: bit-exact.** `~/scream-work/bringup/ple-verify/`: `dump_ref.py` (gguf-py from llama.cpp-q4) dumps 256 real rows of `per_layer_token_embd.weight` (rows 0, 1, mid, last + 252 random) + `gguf.quants.dequantize`; `check.cpp` compiles the **Q5_0 branch extracted verbatim from engine.cu** (`q5_branch.inc`) + the engine's `h2f` (`h2f.inc`): `rows=256 dim=128 values=32768 bit-exact=32768 (100%) max_abs_err=0 max_rel_err=0 ref_absmax=1.039`.
- MTP-absent paths (grep): every `mtp_->` dereference is inside `mtp_attach`, `mtp_enqueue[_lanes]`, `draft`, `draft_lanes`, `prefill_draft` or dflash2. `draft`/`draft_lanes` throw on `!mtp_`; `prefill_draft` is only called under `if (mtp_ && ...)` (prefill.cu:2246) and the prompt path skips the last layer's draft-only work on `!mtp_`; `warm_graphs` drafts only `if (mtp_)`; `state_pieces` takes `mtp_ != nullptr`. The callers of `draft` are Session (now skipped at K=0), BatchDecoder (refused without --mtp), fnx_run (not built). FNX_DFLASH2 needs the draft layer (`d2_attach` throws): leave it unset.
- GGUF facts (gguf-py): `qwen4exp.block_count=40`, no nextn key, 0 `blk.40.*` tensors, `token_embd` Q4_K (-> Q8_0 by `convert_small_tensors`, merged tensors present per BUDGET §5.5), PLE Q5_0, `PLE_DIM` 128 matches.
- Protocol: `drive.py --parse-test` ok; `drive.py` against **q4e-mock** (CPU build of the same line protocol, `serve/build_mock.sh`; upstream `serve/test_protocol.py` passes 11/11 against it): 5-token prompt -> T stream -> DONE parsed (tok/s from `decode_ms`), and STOP while writing -> `DONE ... cancel`.

## Residual runtime risks (single MI50 carrying NCARD=2 logical cards) — not fixed, by design of this step
1. **Cross-card device spin waits (highest risk).** `k_ring_big` (`kernels.cu` `rb_signal`/`rb_wait`, ~l.1634-1648) has card c's kernel spin on a flag written by the *other* card's ring kernel (host-ring memory). On one GPU that only completes if both cards' ring kernels are resident at the same time on different HW queues. If the second can't be scheduled (CUs held by the first, or queued behind other work on its stream), the wait runs to its ~4e9-clock timeout (~2-3 s at 1.7 GHz) and sets the error bit -> the engine fails or crawls. Watch for multi-second windows or ring error lines at the first GEN. Real fix = a `FNX_NCARD=1` build (PORT_NOTES item 2: `ncard_ok` n>=1, ring degrades to identity) or the per-device ring short-circuit.
2. **hc grid barrier co-residency** (`hc.cuh` `grid_sync`, 2e9-clock timeout): each logical card's grid = min(60 CUs, cap) blocks, sized as if it had the GPU alone. Two cards' hc kernels in flight on one GPU compete for CUs; a partially resident barrier grid waits for blocks that can't launch. Lever: `FNX_HC_GRID=30` (half the CUs per card) if hangs/timeouts show up.
3. **`cudaMemGetInfo` is per physical device**: both cards see the same free VRAM. Anything that sizes per card from it (FNX_ARENA=1 arena/KV fit loop engine.cu:525-570, expert cache with numeric FNX_EXPERT_RAM_GIB, dflash2, elastic) over-commits ~2x -> OOM. The profile uses `FNX_ARENA=0` + `FNX_EXPERT_RAM_GIB=off` (all experts resident, no free-memory sizing): **keep it**. KV pool there is sized from `--max-context` (131072), BUDGET §2.
4. `cudaDeviceSynchronize` / `fnx_zero_dev` / `fnx_side_stream` (keyed by *physical* `hipGetDevice` in fnx_hip.h) are shared by both logical cards: over-synchronization only (per thread, synchronous), not a correctness issue.
5. Host-ring exchange goes through pinned host memory even though both cards are the same GPU: extra PCIe traffic per layer -> tg/pp ceiling well below a single-card design. Expected; Milestone 1 is "any speed".
6. Per-card buffers are doubled (BUDGET §2 assumes this) and model load runs both cards' upload threads against one device concurrently (fine for HIP, slower).
7. Self-test skipped with `FNX_SELFTEST=0` (contract setting). The wave64 shim (`fnx_ballot32`, width-32 shuffles) has never run: first bring-up should do one `FNX_SELFTEST=1` start; it loops dev<NCARD so it runs twice on device 0 (harmless).
8. `--spec 0` decode is plain 1-row windows except where the n-gram lookup finds a run: tg will be lower than an MTP build. MTP stays Milestone 2 (UD-Q4_K_XL or converting `mtp-Qwen4-35B-A3B-Q8_0.gguf` which IS on disk at /mnt/modelstore/llm/qwen4-35b-a3b/).
9. Direct `hip*` calls in `hip/peer.h`, `hip/rccl.h`, `tools/selftest_main.cpp` see physical ids; peer/RCCL are force-disabled on a shared device so they are not reached.
10. RAM: `FNX_PLE_RAM=1` locks the 14.08 GB Q5_0 PLE table in RAM (+ token_embd). Needs :8191 stopped (BUDGET §3).
11. Serving: `profile-bringup.json` `"drafting": "lookup"` and `"tokenizer"` (dir not created) are for Strata v0.2.9, which is not on this box — unverified. `drive.py` uses its own pure-Python byte-level BPE from the GGUF vocab (`bringup/prep/vocab.json`); the pre-tokenizer regex approximates `\p{L}/\p{N}` with stdlib `re` (valid ids, round-trips; may differ from the canonical split on rare inputs). Don't use it for token-count benchmarks.

## Bring-up kit (`~/scream-work/bringup/`)
| File | What |
|---|---|
| `profile-bringup.json` | profile.json minus `--mtp nextn`/`--draft-vocab`, `--spec 0 --lookup 15`, port 8192 (verified free with `ss -tlnp`; only 100.64.0.6:8191 listens), exe -> `build-gfx906-bringup/strata-split-2`, env incl. FNX_PEER=0 FNX_PF_RCCL=0 FNX_SELFTEST=0 FNX_PLE_RAM=1 FNX_PF_ROWS=2048 HIP_VISIBLE_DEVICES=0 |
| `drive.py` | stdio driver (GEN/STOP/QUIT, token-id csv, INFO/READY/PP/RESUME/T/DONE/ERR), tokenizer from the GGUF vocab, prints decoded answer + tg/pp tok/s from DONE's ms fields; `--parse-test`, `--cmd` (mock), `--stop-test` |
| `run-bringup.sh` | `env` (source: ROCM_PATH=/opt/rocm-6.3.4, LD_LIBRARY_PATH=$ROCM_PATH/lib, FNX_* + the profile's env), `drive` (nohup setsid drive.py -> logs/server.log, logs/server.pid), `serve` (nohup setsid engine on FIFO logs/server.in -> logs/server.out), `status`, `stop`. Refuses without FREE_CARD_CONFIRMED=1, if :8191 listens, if the binary resolves libamdhip64.so.7 |
| `smoke-check.sh` | guard (FREE_CARD_CONFIRMED=1 or `env FREE-CARD-CONFIRMED=1`; also refuses while :8191 listens), then drive.py with a 5-token prompt ("The capital of France is" = 760,6511,314,9338,369), expects DONE + decoded answer + STOP->cancel; PASS/FAIL, logs/smoke.log |
| `prep/mkvocab.py`, `prep/vocab.json` | tokenizer extraction (gguf-py) |
| `ple-verify/` | the PLE check (above) |
| `mock/q4e-mock` | CPU mock of the protocol, for dry runs |
Note: `FREE-CARD-CONFIRMED` is not a valid shell variable name, so `export FREE-CARD-CONFIRMED=1` fails; use `FREE_CARD_CONFIRMED=1` or `env FREE-CARD-CONFIRMED=1 ./smoke-check.sh`.

## GATE STATUS — Task E-prep
- **Compile: LINKED.** `repo/build-gfx906-bringup/strata-split-2` (53.9 MB, sha256 764280f287e488dc..., EXIT=0, no compile errors; `-w` still hides warnings). ldd -> /opt/rocm-6.3.4/lib/libamdhip64.so.6, libhipblas.so.2. New strings present (Q5_0 check, no-nextn line, gfx906 allow-list, ndev==1 line, --mtp optional). The older binaries (`build-gfx906/`, `build-32g-gfx906/`) are untouched and do NOT have these changes. The --32g flow and engine-q4e were not rebuilt (the shim's device map would apply to them on rebuild; identity on >=2 devices).
- **PLE Q5_0 dequant: VERIFIED bit-exact vs gguf-py** (32768/32768 values, max abs err 0).
- **Bring-up kit: present; drive.py protocol: VERIFIED** offline (--parse-test) and against the CPU mock (5-token GEN -> DONE, STOP -> cancel).
- **Not done (by contract):** nothing executed on the GPU, the engine binary was never started, smoke-check.sh not run (guard verified to refuse). Nothing committed. ~/scream-mi50 untouched.

---
# ADDENDUM — Task G (2026-12-07): selftest expert-tile failure + prefill (GPU runs on the free card)
Diff of this step: `~/scream-work/bringup/taskG-selftest.diff` (taskE-prep.diff untouched). Work dir: `~/scream-work/taskG/` (probes, logs, `pp3k.py`).
Build: `make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906-fix` -> `repo/build-gfx906-fix/strata-split-2` (incremental from a copy of build-gfx906-bringup; only selftest.o rebuilt + relink).
Bring-up kit: `bringup/profile-fix.json` (= profile-bringup.json, exe -> build-gfx906-fix, FNX_SELFTEST=1, log logs/taskG-engine.log);
`bringup/bench.py` now takes `BENCH_PROFILE=` / `BENCH_LOG=` env overrides (original kept as `bench.py.taskE`).

## 1. Selftest "card 0: expert tile: 1317 of 4320 values wrong" — ROOT CAUSE: the test's reference, not the kernel
- `selftest_card` stops at the first failure, so before the fix only "expert tile" ran (dense/dp4a/recurrent never ran).
- `test_expert` calls `moe_gate_up_mma` (Q8_0, 96 rows x 128 cols, jobs of 40 + 5 tokens). With `FNX_ARCH=60` that is `p100_moe` (moe_mma.cu:36-39): the
  **FP16 HFMA2 expert kernel**: per 64 columns a `half2` accumulator gets 32 fused f16 FMAs per lane (x = even cols, y = odd cols), start chunk
  `(r%128/8)&7` rotating, then `fold_one` into f32. The test's rule `|gpu-ref| <= 1e-4 * sum|terms|` was written for RDNA WMMA (f32 accumulation;
  selftest.cu header comment). f16 accumulation of 32 products of magnitude ~10-60 is legitimately off by up to 5.5e-4 * mag. The selftest is HIP-only,
  so it never ran on a P100 either: it would fail there identically.
- Proof (`taskG/probe_expert.cu`, linked against the engine's own objects, same Rng/seed/inputs): GPU output is **bit-identical to a host emulation of
  the kernel's f16 pipeline in 4320/4320 values**, for every `FNX_PF_JOBV` 0..7 (the same 1317 fail the 1e-4 rule in every mode; max |err|/mag 5.476e-4;
  no zeros, no misplaced rows/tokens). No wave64/shfl/ballot/__ldcg issue in this kernel. Example: t=0 r=11 gpu=-170.609375 emu=-170.609375 exact=-170.3125.
- FIX (selftest.cu, `#if FNX_ARCH < 70` only): the expert value must equal the host emulation of p100_moe's arithmetic **bit for bit** (stricter than
  before: any wrong lane/row/token/job/order changes bits), AND stay within the f16-summation bound 32*2^-11*mag of the exact sum (backstop).
  The RDNA/f32 branch keeps the 1e-4 rule. Not a tolerance relaxation: a single-ulp difference now fails.
- RESULT: standalone `taskG/selftest_main` (engine objects, no model): `self-test PASSED: card 0: expert tile, dense product, dp4a, recurrent step`
  (FNX_PF_JOBV unset and 6). In the engine (FNX_SELFTEST=1): `The split engine's self-test passed on gfx906 (card 0: ...4 checks...; card 1: ...)`.

## 2. NEW blocker found: with FNX_SELFTEST=1 the engine dies at warm-up "window: a ring sum timed out" (2/2 starts)
- Every earlier start (FNX_SELFTEST=0) got through warm-up. Now selftest passes, then `warm: verify 1 rows done` -> `sfnx: failed: window: a ring sum timed out`.
- Mechanism (analysis, partly confirmed): both logical cards live on ONE GPU and synchronise by device-side spin waits — `k_ring` (`rtake`, 4e9-clock
  timeout) for windows, and in the prompt path `cuStreamWaitValue32` which hip/cuda.h implements as a 1-thread spin kernel `fnx_memop_wait`
  (8e9-clock timeout, **silent**) in stream order. HIP multiplexes all streams onto `GPU_MAX_HW_QUEUES` (default 4) hardware queues round-robin; the engine
  creates ~10 streams per logical card (engine.cu st/st2/st3, prefill st3/ring_st/ag_st/cs, p100_dma cs/cs2/fs, p100_cpu cs/ds, + per-thread side/zero streams
  from fnx_hip.h). A spin-wait kernel queued in the same HW queue *ahead of* the other card's signalling work can only end by timeout. The selftest
  creates extra streams on the main thread (fnx_side_stream/fnx_zero_dev per logical card, hipBLAS handle) which shifts the round-robin assignment so the
  windows' ring kernels collide -> deterministic timeout. Same class as Task E residual risk #1.
- `GPU_MAX_HW_QUEUES=16` (FNX_SELFTEST=1): warm-up PASSED, model READY, first 3k prompt prefilled; the second prompt then died with
  `prefill: a pass did not finish in 120 s (a ring step's flag never came?)` -> more queues move the collision, do not remove it.
- Prefill hypothesis that follows: the 33-37 t/s prompt path = repeated multi-second silent `fnx_memop_wait` timeouts when a wait shares a HW queue with
  the signal it waits for (83 s for 3041 tokens ~ a dozen-plus 4-5 s stalls). The real fix is an `FNX_NCARD=1` build (no cross-card waits) or forcing
  every cross-card wait/signal stream onto its own HW queue.

## 3. Fix 2 (selftest.cu, all arches): the self-test runs on one private stream, destroyed at the end
- Before: Dev::up/down + cudaMemset went through fnx_hip.h `fnx_memcpy/fnx_memset` (per-thread side stream per logical card, never destroyed), the kernels
  and `moe_gate_up_mma`/`gdn_step` on the null stream, hipBLAS on its default stream. Now: `g_st` (non-blocking) created in `selftest_card`, every copy /
  memset / launch / hipBLAS (`cublasSetStream`) / sync on it, `StGuard` syncs + destroys it on every return path. Nothing of the self-test holds a HW queue afterwards.
- Rebuilt (selftest.o + relink): standalone selftest_main PASSED (4 checks). Engine start result: see below.
- **Engine start with FNX_SELFTEST=1 after fix 2: PASSED + ran.** `self-test passed on gfx906 (card 0: expert tile, dense product, dp4a, recurrent step ...; card 1: same)`,
  warm-up OK (no ring timeout; before fix 2: 2/2 starts died), loaded 225.7 s. Smoke (`drive.py --profile profile-fix.json --ids 760,6511,314,9338,369`):
  answer `' Paris. The capital of Germany is Berlin. The capital of Italy is Rome.'`, tg 72.2 t/s. Logs: bringup/logs/taskG-smoke3.log, taskG-engine3.log.
  This confirms the stream/HW-queue mechanism for the warm-up timeout (fix 2 changed nothing else).
- bench (fix binary, FNX_SELFTEST=1, bringup/logs/taskG-bench.nohup): pp_3k 36.7 t/s (before 36.7), tg_shallow 69.9 (before 69.8); the run ended before depth_fill (session time limit) — depth_fill not re-measured this step (before 33.4; the fix touches only selftest.cu, so no change is expected).

## 4. Prefill — status at the end of Task G (NOT recovered)
| run (fix binary, FNX_SELFTEST=1) | warm-up | pp_3k |
|---|---|---|
| default (GPU_MAX_HW_QUEUES=4) | OK | 36.7 t/s (= before) |
| GPU_MAX_HW_QUEUES=16, before fix 2 | OK | 1st prompt done (number lost), 2nd prompt: "a pass did not finish in 120 s" |
| GPU_MAX_HW_QUEUES=16, after fix 2 | **ring sum timed out** | — |
| GPU_MAX_HW_QUEUES=32, before fix 2 | hung / killed at "verify 1 rows done" (inconclusive) | — |
Reading: whether the two logical cards' cross-card spin waits complete depends on which HW queue each stream lands on. That is the same failure as
the prefill slowness hypothesis (silent `fnx_memop_wait` timeouts, hip/cuda.h, 8e9 clocks ~4.6 s at 1.7 GHz; 83 s / 3041 tokens ~ 18 such stalls).
Not proven by a profile yet. Next steps, in order:
1. `FNX_PROF=1` pp_3k: `fnx prof branje` line, per-stage ms (which stage holds the ~80 s).
2. Count the waits that time out: make `fnx_memop_wait` set a host-visible counter on timeout (one-line change in hip/cuda.h) -> if count x 4.6 s ~ 80 s, confirmed.
3. Real fix: `FNX_NCARD=1` build (Task E item 2), so there are no cross-card waits on one GPU. Stopgap: give the prompt path's wait/signal streams their own
   HW queues (create them first, or with `hipStreamCreateWithPriority`), or `FNX_HIP_MEMOP=native` (barrier-value packets; upstream notes it is not
   reliable for answers on RDNA).
Not done for lack of time: PLE major-fault check (lever a: note `lock_in_ram` is an anonymous copy, not mlock, so `ulimit -l`=8192 KB does not matter;
the log says "locked in RAM"; swap 0 -> 0), the FNX_PF_JOBV/MOE_Q8/F16ACC/PASS/JOB table, depth_fill re-measure.

## GATE STATUS — Task G
- Selftest: **PASS**, all 4 checks on both logical cards, in the engine with FNX_SELFTEST=1 (root cause = f32-WMMA reference applied to the f16 P100 kernel; fixed by a bit-exact emulation check). 
- Engine start with FNX_SELFTEST=1: **fixed** (the self-test's leftover streams caused "ring sum timed out" at warm-up; now private stream).
- Regression smoke: **PASS** (" Paris.", tg 72.2 t/s).
- Prefill: pp_3k 36.7 -> 36.7 (unchanged), depth_fill 33.4 -> not re-measured. Root cause narrowed to cross-card spin-wait / HW-queue sharing on one GPU; not fixed.
- Binary: `repo/build-gfx906-fix/strata-split-2` (sha256 767c0858a4992542...). Diff: `bringup/taskG-selftest.diff`. Profile: `bringup/profile-fix.json`. Nothing committed; ~/scream-mi50 untouched.

# ADDENDUM — Task H (2026-12-07): prove the cross-card wait stall, then remove it
Work dir `~/scream-work/taskH/` (logs/, pre-edit copies `*.before`). Build copy only; nothing committed.
## H1. Instrumentation (FNX_WAIT_STATS=1)
- `engine/src/hip/cuda.h`: `fnx_memop_wait` (the kernel behind `cuStreamWaitValue32`) now takes a host-mapped `FnxWaitStats*` (null unless
  FNX_WAIT_STATS=1 -> zero cost otherwise) and records per wait: count, wall_clock64 duration (constant-rate clock), duration histogram
  (<1ms,<10ms,<100ms,<1s,<4s,>=4s), and timeouts (gave up at 8e9 clocks) with their time. Single GPU -> one global set (both logical cards).
- `engine/src/prefill.cu`: `extern "C" fnx_wait_stats_report(tag)` prints `fnx waitstats [...]` (cumulative + delta) to stderr;
  called after every DONE line (`tools/sfnx.cpp done_line`) and at exit (atexit).
- k_ring `rtake` timeouts are NOT silent (err bit 1 -> "a ring sum timed out", fatal), so they need no counter; any occurrence shows in the log.
- Built with a full rebuild (Makefile has no header deps) into `repo/build-gfx906-H/strata-split-2`.
## H2. PROOF — the prefill time IS the silent stream-wait timeouts (run 2026-12-07, build-gfx906-H, profile `bringup/profile-H.json`, default GPU_MAX_HW_QUEUES)
`taskH/pp3k.py WS=1` -> log `taskH/logs/pp-WS=1.log`, out `taskH/logs/run-base.out`:
| prompt | pp | wall | waits | >=4 s waits | of which timed out (8e9 clk) | time in >=4 s waits | all other waits |
|---|---|---|---|---|---|---|---|
| 3041 tok (run0) | 36.7 t/s | 82.9 s | 1176 | 36 | 27 (120.0 s) | 160.0 s | 1.1 s (1140 waits) |
| 3361 tok (run1) | 40.4 t/s | 83.2 s | 784 | 36 | 27 (120.0 s) | 160.0 s | 1.1 s (748 waits) |
- Waits are summed over BOTH logical cards (they wait concurrently): 160 s / 2 cards = 80 s per card ~ the 83 s wall. 36 stalls = 18 per card x ~4.45 s,
  exactly the Task G estimate. The 9 non-timeout >=4 s waits end just under the limit: the partner of a timed-out wait, released when the blocking spin quits.
- Everything else (1100+ waits) costs ~1 s total: without the stalls the prompt would take ~3 s (~1000 t/s class, before any tuning).
- Constant 36 per prompt (independent of length 3041 vs 3361) -> structural: a fixed set of (stream -> HW queue) collisions per pass/layer group, not load.
- CORRECTNESS RISK: a timed-out wait proceeds without its data/slot guarantee (hip/cuda.h's comment claims the ring error check catches it; it does not
  for these copy-engine flags: no error raised). Prefill outputs under NCARD=2 on one GPU may be silently wrong in places.
## H3. Fix attempt A (GPU_MAX_HW_QUEUES), build-gfx906-H + FNX_WAIT_STATS=1 — DONE, no fix
| GPU_MAX_HW_QUEUES | result |
|---|---|
| 4 (default) | pp 36.7 / 40.4, 36 stalls >=4 s per prompt (27 timeouts) — H2 |
| 2 | engine died in warm-up: `prefill: a pass did not finish in 120 s (a ring step's flag never came?)` (logs/pp-GPU_MAX_HW_QUEUES=2.log) |
| 8 | pp 36.7 / 40.4 — IDENTICAL to 4: 36 stalls >=4 s per prompt, 27 timeouts, 120.0 s (logs/pp-GPU_MAX_HW_QUEUES=8.log) |
| 16 | engine died in warm-up: `window: a ring sum timed out` (k_ring rtake, fatal) |
**Verdict A: no zero-stall assignment.** 2 and 16 deadlock at start, 4 and 8 give the same 36 stalls/prompt. profile-fix.json not changed.
The identical count at 4 and 8 suggests the prompt-path stalls are an ordering deadlock between the two logical cards' streams on one GPU
(a wait enqueued ahead of the work that signals it), not just queue-pool size — either way only removing the cross-card waits fixes it.
## H4. Fix attempt B: FNX_NCARD=1 build (`make -f Makefile.gfx906 MODEL=q35 NCARD=1 B=$PWD/build-gfx906-n1` -> strata-split-1)
Source changes (all marked "Task H"; pre-edit copies in taskH/*.before):
- `card_split.hpp:13` ncard_ok: `n >= 1`; `model.hpp:85` message. NQH%1, NVH%1, FF/32>=1 hold trivially; the per-count static_asserts are unchanged.
- `kernels.cu` ring_sum: `if constexpr (NCARD == 1)` -> `k_ring_a2a` for any T (the one-hop kernel with no peers: x = this card's addend, fp16-rounded
  as on the cards' sums; the MoE combine `ring_x` still runs) — before the chunk-ring (`k_ring_big`) and `k_ring` paths, which index slot RSTEPS-1 = -1.
  `k_ring_a2a`: mailbox store skipped at NCARD==1 (`if constexpr (NCARD > 1)`; the mailbox is sized by NCARD-1 = 0).
- `kernels.cu` attn / attn_finish: `k_att_merge_a2a` when `onehop || NCARD == 1` (no pushes, no takes at one card: merge own partial + gate).
- `prefill.cu` pf_ring: after the addend kernel, `if constexpr (NCARD == 1) return;` (x is already the sum; no copy-engine ring, no flags/waits).
  pf_gather / pf_lat_swap / d2_pf_finish: static_assert widened to NCARD 1|2 + `if constexpr (NCARD == 1) throw` (unreachable: FNX_PF_SP needs
  NCARD==2 at runtime, lat-split is Edge0-only, dflash2 is off).
- `pf_common.cuh` hpalloc, `engine_parts.hpp` halloc/hxalloc: `n == 0 -> 1` (cross-card buffers sized by NCARD-1).
- Unchanged and degenerate by themselves at NCARD=1: pf_attn_send (`for d=1..NCARD-1`), attention receive waits (`slot < NCARD-1`), k_pf_attn_merge,
  k_att_merge_a2a, `(c+1)%NCARD` neighbours (= self, only used by the ring paths now bypassed).
- Compile result: **0 errors** on the first full NCARD=1 build (10 min, -j3), log `taskH/build-n1.log`; relinked after the alloc-guard header edit (build-n1b.log).
- Runtime fix 1: first NCARD=1 start: self-test PASSED (card 0, 4 checks), then `sfnx: failed: pf_ring_plan_direct: card 0 of 1` (plan builder needs n>=2).
  `prefill.cu` ~1318: plan built only `if constexpr (NCARD > 1)` (pf_ring returns before pf_ring_run at one card, so the empty plan is never read).
- **NCARD=1 pp result (2026-12-07, build-gfx906-n1/strata-split-1, profile `bringup/profile-n1.json`, FNX_HC_GRID=30, FNX_WAIT_STATS=1):**
  pp 3041 tok **1157.3 t/s**, 3361 tok **1133.8 t/s** (NCARD=2: 36.7 / 40.4) — waits=0, timeouts=0. Load 189 s, "1 cards", VRAM free 6578 MiB
  (NCARD=2: 5410). Log `taskH/logs/pp-N1=2.log`. Correctness check (smoke/bench heads) below.
- (session 2, 2026-12-07) The first smoke attempt on strata-split-1 was killed by the previous session's time limit before the model loaded (no result). Re-running: bench, then smoke.
## H5. NCARD=1 bench (bench.py, BENCH_PROFILE=bringup/profile-n1.json, FNX_SELFTEST=1, FNX_HC_GRID=30) — out `taskH/logs/bench-n1.out`, engine log `taskH/logs/bench-n1-engine.log`
| round | NCARD=2 (Task G fix binary) | **NCARD=1** | head |
|---|---|---|---|
| pp_3k (3041) | 36.7 t/s | **1153.4 t/s** | " The history of the telephone spans more than" |
| tg_shallow (460 gen) | 69.9 t/s | **61.9 t/s** (-11%) | coherent centrifugal-pump paragraph, finish=stop |
| depth_fill (88001) | 33.4 t/s (last run died mid-run) | **1083.9 t/s, no crash** | " # 10" |
| depth_decode (88011, reused 81920) | — | 117.5 t/s* | echoes "In summary, what topics did the text mention?" repeatedly |
| waits / timeouts | 36 stalls/prompt | **0 / 0** (every DONE) | |
*depth_decode tg is inflated by lookup drafting (--lookup 15) on a repetitive echo; not a fair depth tg number.
- depth_fill: the old crash did not recur (no error in the engine log). Its cause on NCARD=2 is most likely the same cross-card wait class
  (a timed-out or never-signalled ring flag over a long pass); not re-investigated since NCARD=1 has no such waits.
- Smoke (drive.py --profile profile-n1.json --ids 760,6511,314,9338,369): **PASS** `' Paris. The capital of Germany is Berlin. The capital of Italy is Rome. ...'`
  (64 tok, tg 63.3 t/s with lookup drafts 8/24). Self-test in engine: **PASSED** (card 0: 4 checks). Logs taskH/logs/smoke-n1.out, engine-n1.log.
- Task H diff (all changes vs pre-edit copies): `taskH/taskH.diff`. Binary: `repo/build-gfx906-n1/strata-split-1`. engine.cu untouched.
- FNX_HC_GRID A/B on NCARD=1 (smoke, 64 tok, same text): 30 -> tg 63.3, **60 -> tg 66.7** (+5%, one sample each, identical answer). Profile
  `bringup/profile-n1-g60.json` holds 60; profile-n1.json left at 30 until a bench.py tg_shallow A/B confirms.

## GATE STATUS — Task H
- PROOF: **confirmed.** NCARD=2 pp_3k: 36 stalls >=4 s per prompt (27 = 8e9-clock timeouts, 120 s), 160 s stalled across both logical cards
  = ~80 s per card vs 83 s wall; all other 1100+ waits total ~1 s. After (NCARD=1): **0 waits, 0 stalls.**
- Attempt A (GPU_MAX_HW_QUEUES): 2 = dies at warm-up (prefill pass 120 s), 4 = 8 = 36 stalls, 16 = dies at warm-up (ring sum timed out). No zero-stall config.
- Attempt B (FNX_NCARD=1): **built + runs.** 0 compile errors; 1 runtime fix (pf_ring_plan only for NCARD>1).
- pp_3k 36.7 -> **1153** t/s (llama.cpp 919); depth_fill 88k 33.4 -> **1084** t/s, no crash; tg_shallow 69.9 -> 61.9 (HC_GRID=60 may recover part of it).
- Selftest PASS (card 0); smoke PASS (" Paris."); bench completed; nothing committed; ~/scream-mi50 untouched.
- Open: tg regression -11% (A/B HC_GRID 60 via bench.py; NCARD=2 decode had two streams' worth of overlap); depth correctness check with a real
  long-document question (the bench's depth prompt is degenerate repetition); FNX_WAIT_STATS can stay on (zero cost when no waits).

# ADDENDUM — Task I (2026-12-07): decode retune + depth QA on the n1 build
Work dir `~/scream-work/taskI/` (run.py, mkneedle.py, needle.json, logs/). No source edits; no commits. profile-n1.json backup: `bringup/profile-n1.json.preI`.
- Code note before the A/B: `H_BLOCKS` = H_NS*H_RG = **56** (hc.cuh:20-22) and the MI50 reports 60 CUs, so the default grid is min(60,56)=56 and
  `FNX_HC_GRID=60` is capped to 56 (= unset, one turn). Any value < 56 (30, 45) takes the WALK path (2 turns).
- Needle prompt (mkneedle.py): 83,299 tok of 12 distinct sources (port notes, repo docs, man pages), needles at 4.0 % / 6.9 %, look-alike distractor at 53.7 %.
## I1. HC grid A/B (one load per value, FNX_ARENA=0; `run.py gN ab`; logs/ab.out, res-gN.json). tg = 400 greedy tokens, 3 reps, lookup 15
| FNX_HC_GRID | pp_3k / pp_3k_b t/s | tg_pump t/s (ms/round) | tg_story t/s (ms/round) |
|---|---|---|---|
| 30 | 1156 / 1132 | 62.1-62.2 (17.93) | 61.1-61.2 (16.35) |
| 45 | 1154 / 1127 | 62.3-63.0 (17.8) | 61.2-61.9 (16.2) |
| **60 (=56)** | 1154 / 1131 | **65.1** (17.11) | **63.8-63.9** (15.66) |
- Winner 60: +4-5 % decode, pp unchanged. All 400-token decode outputs are token-identical across the three. Junction 75 C max, sclk 1800 MHz (no throttle trend).
- Observation: the 8-token continuations after the repetitive pp_3k filler prompts differ between loads (30 vs 45 vs 60 not all equal). Not investigated.

## I2. Needle QA (one load, HC_GRID=60, ARENA=0; logs/needle-arena.out, engine-needle.log) — PASS 3/3, waits=0
| prompt | reused | read | read pp t/s | tg t/s | answer |
|---|---|---|---|---|---|
| Q1 fresh (83299) | 0 | 83299 in 81.7 s | 1020 | 62.4 (96 tok, hit max_new) | "...Harrowgate Point tide station is **AMBER-HERON-7319**, set by the night keeper" |
| Q2 reuse (83297) | 81920 | 1377 in 1.58 s | 871 | 54.2 | "...stored in **locker number 46**, behind the blue tarpaulin" |
| Q1 again (83299) | 81920 | 1379 in 1.58 s | 871 | 65.7 | "**AMBER-HERON-7319**" (also names the Calloway Reef distractor as the other station's) |

## I3. Arena probe
- 1st try (ARENA=1, FNX_EXPERT_RAM_GIB=0): refused at load, `FNX_EXPERT_PROFILE .../data/expert-routes.bin: not 20480 tallies` (default profile is not q35's).
  Retry with FNX_EXPERT_PROFILE=data/expert-routes-q35.bin: see below.
- Retry (logs/arena1b.out, engine-arena1b.log): **global OOM kill** during load at 09:27 (journalctl -k: anon-rss 22.0 GB, host has 30 GB), right after
  "0 of 10240 routed experts (0.0 GiB) in RAM". Presumably the expert cache keeps host copies with the arena on. **Keep FNX_ARENA=0**; it would gain nothing here anyway
  (ARENA=0 already gives a 240k-position K/V pool vs 131k context).
- (A first wait on that run sat 20 min because its `pgrep -f` pattern matched its own shell; the engine had already died.)

## I4. Adopted: bringup/profile-n1.json FNX_HC_GRID 30 -> 60 (only change). Final bench.py run: logs taskI/logs/bench-final.out

## ADDENDUM — Task I (decode retune + depth QA) [written by agent after timeout-kill; data in ~/scream-work/taskI/]
- HC grid A/B on n1 build: tg_pump/tg_story 400-token: g30 62.1/61.1, g45 62.3/61.2, **g60 65.1/63.8** (winner). pp_3k unchanged ~1153 at all grids. Decode token streams identical across grids; only prefill-tail artifacts differed. Adopted FNX_HC_GRID=60 in profile-n1.json.
- FNX_ARENA=1: engine load stalled/failed twice (engine-arena1/1b logs, empty res json) -> kept ARENA=0.
- Needle QA (mkneedle.py, 83299 tokens distinct text): needle_fresh pp 1019.8 tg 62.4 PASS (AMBER-HERON-7319 verbatim); needle_reuse_q1/q2 reused=81920 pp ~871 tg 65.7/54.2 PASS (locker 46; decoy codes correctly disambiguated). Depth answers are real retrieval.

# ADDENDUM — Task J (2026-12-07): UD-Q4_K_XL + MTP bring-up (Milestone 2 attempt)
Work dir `~/scream-work/taskJ/` (scripts, logs/). Model `/mnt/modelstore/llm/qwen4-35b-a3b-udxl/Qwen4-35B-A3B-UD-Q4_K_XL.gguf` (36,239,364,256 B).
Base binary build-gfx906-n1/strata-split-1, base profile bringup/profile-n1.json (Task I winner). Card free at start, :8191 stopped.
## J0. Premise check (code + file, before anything else)
- The UD-XL file is the file the q35 engine was written for (model.hpp:44-46, gguf.cpp:178-180 "a Q5_K draft layer"). Its **PLE table
  `per_layer_token_embd` is IQ4_NL** (10.73 GiB) — already handled by the gather (engine.cu ~1511, IQ4_NL branch) and accepted at model.cpp:1663.
  `token_embd` is IQ4_NL -> converted to Q8_0 at load (wanted_type). **No Q5_K PLE gather table exists in this file.**
- The Q5_K tensors are: routed experts of layers 24-39 gate/up + 0-15 down + blk.40 (kept Q5_K; kernels exist: kernels.cu mmvq_t/moe_launch,
  p100_moe.cu P100_JOB(13), moe_mma.cu) and blk.40's dense/hc/nextn matrices (`hc_head_up/down` are dense mixer matrices read with
  `up.q8split`, not gathered) -> host-dequantized by `conv::dequantize` case T_Q5_K (tensor_convert.hpp:239) and requantized to Q8_0 via
  wanted_type (draft prefix "blk.40." adds indexer q/k_proj BF16, nextn.eh_proj, nextn.hc_head_down/up). So the Q5_K exactness that matters
  is `conv::dequantize(T_Q5_K)` -> verified in J2 against gguf-py instead of a new gather branch (+ the IQ4_NL gather re-verified).
- MTP enable: sfnx `--mtp nextn --draft-vocab engine/data/draft_vocab_sl.bin --spec K` (as profile/qwen4-35b-q4_k_xl-768k.template.json).
  "no draft (nextn) layer" line comes from model.cpp:1612 only when nextn_predict_layers is absent/0; this file has 1, block_count 41.

## J1. BUDGET (gguf-py tensor metadata, `taskJ/inventory.py`, out `taskJ/logs/inventory-udxl.txt`), GiB
| tier | n | file GiB | types | VRAM after load conversion |
|---|---|---:|---|---:|
| routed experts L0-39 | 120 | 19.92 | Q5_K 8.25, Q4_K 6.75, Q6_K 4.92 (L16-39 down) | 19.97 (Q6_K -> Q6_KH +0.9 %) |
| nextn blk.40 experts | 3 | 0.52 | Q5_K | 0.52 |
| nextn blk.40 dense/hc/nextn | 27 | 0.04 | Q5_K 0.033, BF16, F32 | ~0.06 (-> Q8_0/F32) + MTP head rows (49,146 draft-vocab rows x 2048 Q8_0) 0.10 |
| dense L0-39 (attn/ssm/hc/shexp/router) | 759 | 1.88 | Q8_0 1.73, F32 0.09, BF16 0.06 | ~1.85 |
| output.weight | 1 | 0.39 | Q6_K | 0.50 (Q8_0) |
| PLE table | 1 | 10.73 | IQ4_NL | 0 (host RAM, FNX_PLE_RAM=1) |
| token_embd | 1 | 0.27 | IQ4_NL | 0 (host RAM, Q8_0 0.50) |
| **total file** | 912 | 33.74 | | |
- Measured baseline (Q4_K_M, n1 build, ctx 131072, taskH/logs/pp-N1=2.log): weights 20.54 GiB ("fnx vram: card 0: weights"), free after model
  11520 MiB, engine buffers incl. K/V pool (int8, 240,768 pos) 4560 MiB, warm-up 382 MiB -> **6578 MiB free**.
- UD-XL delta vs Q4_K_M: experts +1.77, dense+head +0.07, MTP layer (experts 0.52 + dense 0.06 + head 0.10 + its K/V/scratch ~0.1) +0.78
  -> **weights ~23.1 GiB**, predicted free at ctx 131072 ~6578 - 2.6*1024 = **~3.9 GiB**. (Task D's 64-80k estimate assumed 2 logical cards' buffers;
  NCARD=1 halves those.)
- **Decision: ctx 131072** (measured basis, ~3.9 GiB margin). Fallback 65536 if the load reports OOM. Host RAM: PLE anon 10.7 + embd 0.5 +
  load transient (Q6_KH repack 5.0 + converted dense ~0.6) -> peak ~17-18 GiB of 28 available: fits (smaller than Q4_K_M's 13.1 GiB Q5_0 table).
## J2. Bit-exact verification (CPU; `taskJ/verify/` dump.py + check.cpp, out `taskJ/logs/verify-check.txt`)
check.cpp includes the engine's tensor_convert.hpp unmodified (-DFNX_27B=0 -DFNX_Q35=1) and the PLE gather branch extracted verbatim from
engine.cu (gather_branch.inc). Reference: gguf-py (llama.cpp-q4/gguf-py) dequantize / quantize(Q8_0) on the same raw rows of the UD-XL file.
| tensor (real rows) | type | values | bit-exact | max_abs_err | Q8_0 requant bytes (engine vs gguf-py) |
|---|---|---:|---|---|---|
| blk.40.nextn.hc_head_up | Q5_K | 461,312 | 100.0000 % | 0 | 490,144/490,144 equal |
| blk.40.nextn.hc_head_down | Q5_K | 450,560 | 100.0000 % | 0 | equal |
| blk.40.nextn.eh_proj | Q5_K | 495,616 | 100.0000 % | 0 | equal |
| blk.40.attn_q | Q5_K | 135,168 | 100.0000 % | 0 | equal |
| blk.40.ffn_gate_exps | Q5_K | 528,384 | 100.0000 % | 0 | equal |
| blk.24.ffn_up_exps | Q5_K | 526,336 | 100.0000 % | 0 | equal |
| blk.0.ffn_down_exps | Q5_K | 132,096 | 100.0000 % | 0 | equal |
| per_layer_token_embd (gather branch) | IQ4_NL | 33,024 | 100.0000 % | 0 | — |
| **total** | | **2,762,496** | **100 %** | **0** | |
- **No source change needed for Q5_K** (no new gather branch: the file has no Q5_K gather table). Not covered here: the GPU Q5_K expert
  kernels (P100_JOB(13) / mmvq_t<Q5_K>) — first exercised by the smoke/bench below (selftest tests Q8_0 experts only).
## J3. nextn load path (code read; no edits)
- Gate: sfnx.cpp:119 refuses `--spec K>0` without `--mtp`; :1156 `mtp.emplace(*m, "nextn", draft_vocab)` -> model.cpp Mtp ctor (FNX_Q35: dir must be
  "nextn") -> `load_mtp_card_gguf` per card (model.cpp ~1374): hc_* via f32/q8split/bf16, router bf16_cat, attn/indexer/shexp/eh_proj via `up.dense`
  (requires Q8_0 -> satisfied by wanted_type's draft-prefix rule), experts via expert_rows2/expert_cols (kept Q5_K, as the trunk's Q5_K experts).
- Merged `blk.40.hc_{attn,ffn}_down_inject` are split by gguf.cpp merged_rows (line 125-132) like the trunk's. convert_small_tensors runs because
  merged_>0; draft prefix "blk.40." computed from block_count 41 - nextn 1.
- blk.40 bucket mapping: Q5_K attn/shexp/hc -> Q8_0 (q8 list); Q5_K nextn.eh_proj/hc_head_* + BF16 indexer q/k -> Q8_0 (draft rule); F32 norms/router
  untouched; Q5_K experts untouched (check_supported OK). Nothing hits the Q6_K->Q6_KH repack. **Expected: loads with zero source changes.**
- Unknown before run: MTP decode path at NCARD=1 on gfx906 (mtp_ctl/draft kernels were never run on this port; Task H only patched ring/attn merges).
- (run 1 started 09:53, run.py spec1 ab, profile bringup/profile-udxl.json, log taskJ/logs/engine-spec1.log)
## J4. Run 1 (spec 1, ctx 131072) — LOAD OK, zero source changes
- gguf: 142 merged tensors split; 163 dense/small -> Q8_0/F32; 24 Q6_K experts -> Q6_KH. **Selftest PASSED** (card 0, 4 checks).
- VRAM steps (MiB free of 32752): after model 9712 (model 23,040 MiB), after draft layer 9026 (MTP 686 MiB), after engine 4466, end of load 4462,
  after warm-up **4077 free**. "weights 22.31 GiB". Loaded in 202 s, `MTP K=1, lookup 15`, K/V pool int8 240,768 positions (same as Q4_K_M).
  Budget prediction ~3.9 GiB free -> measured 4.0 GiB. 131072 ctx fits.
- Run 1 results (`taskJ/logs/spec1.out`, `res-spec1.json`, engine log `engine-spec1.log`), baseline = Task I g60 (Q4_K_M, spec 0, lookup 15, same prompts):
| round | baseline Q4_K_M | **UD-XL spec 1** | drafts acc/off (acceptance) | rounds (lookup) | tok/round | ms/round |
|---|---|---|---|---|---|---|
| smoke "The capital of France is" | " Paris." | **PASS " Paris. ..."** 75.9 t/s | 15/22 (68 %) | 17 (2) | 1.88 | 24.8 |
| pp_3k (3041) | 1154 | **1150.2** | | | | |
| pp_3k_b (3361) | 1131 | **1130.0** | | | | |
| tg_pump 400 (x2, identical) | 65.1 | **76.9 / 76.8 (+18 %)** | 176/244 (72 %) | 224 (9) | 1.79 | 23.2 (base 17.1) |
| tg_story 400 (x2, identical) | 63.8 | **69.5 / 69.5 (+9 %)** | 148/251 (59 %, MTP only: 0 lookup rounds) | 252 (0) | 1.59 | 22.8 (base 15.7) |
- Outputs coherent (pump explanation; lighthouse story); text differs from Q4_K_M as expected (different quant). Reps token-identical.
- Round cost: verify a 2-token window 21.6 ms GPU vs 1-token round ~15.7-17.1 ms on Q4_K_M; draft 1.0-1.2 ms. Part of the +6 ms is the bigger
  UD-XL experts (Q5_K vs Q4_K), part the 2-wide verify.
- (runs 2/3 started 09:58: spec 2 and spec 4 sweeps, REPS=1, profiles taskJ/profile-udxl-s{2,4}.json)
## J5. Spec sweep (one load each, REPS=1; logs taskJ/logs/spec{2,4}.out, engine-spec{2,4}.log). Load 225 s, VRAM free 4077 MiB at every K
| --spec | smoke | pp_3k / pp_3k_b | tg_pump t/s (acc/off, tok/round, ms/round) | tg_story t/s (acc/off, tok/round) |
|---|---|---|---|---|
| 0 (baseline Q4_K_M) | PASS | 1154 / 1131 | 65.1 (41/111 lookup, 1.11, 17.1) | 63.8 (0/18, 1.00) |
| 1 | PASS | 1150 / 1130 | 76.9 (176/244 = 72 %, 1.79, 23.2) | 69.5 (148/251 = 59 %, 1.59) |
| **2** | PASS | 1149 / 1128 | **81.9** (206/345 = 60 %, 2.06, 25.2) | **71.4** (164/321 = 51 %, 1.69) |
| 4 | PASS | 1149 / 1128 | 80.8 (206/360 = 57 %, 2.06, 25.5) | 71.1 (163/321 = 51 %, 1.69) |
- spec 4 = spec 2 in tokens/round: FNX_DRAFT_MIN_P=0.7 stops chains early (1.35-1.74 draft calls a round). **Adopted --spec 2** in
  bringup/profile-udxl.json (spec-1 copy: taskJ/profile-udxl-spec1.json). Not tuned: FNX_DRAFT_MIN_P, lookup interplay.

## GATE STATUS — Task J
- Budget: file 33.74 GiB = experts 19.92 + PLE 10.73 (IQ4_NL, host) + dense 1.88 + output 0.39 + token_embd 0.27 + blk.40 0.55. VRAM measured:
  model 23,040 MiB + MTP 686 MiB + engine 4,560 MiB (ctx 131072) -> **4,077 MiB free after warm-up** (predicted ~3.9 GiB). ctx **131072** fits.
- Q5_K: no gather branch needed (file's PLE is IQ4_NL). Engine `conv::dequantize(Q5_K)` vs gguf-py on 7 real Q5_K tensors + IQ4_NL PLE gather:
  **2,762,496 values, 100 % bit-exact, max_abs_err 0**; Q5_K->Q8_0 requant bytes identical to gguf-py.
- nextn path: **zero source changes**; loads via `--mtp nextn --draft-vocab engine/data/draft_vocab_sl.bin`.
- Selftest PASS; smoke PASS (" Paris."); pp_3k 1150 (= baseline 1154); tg_pump 65.1 -> **81.9 (+26 %)**, tg_story 63.8 -> **71.4 (+12 %)**
  at spec 2; MTP acceptance 51-60 % of offered drafts (59-72 % at spec 1); 1.69-2.06 tokens/round.
- Profile: `~/scream-work/bringup/profile-udxl.json`. Nothing committed; no source edits in repo; :8191 untouched.
- Open: depth QA (needle) on UD-XL; GPU Q5_K expert kernel only validated end-to-end (coherent text), no unit test; FNX_DRAFT_MIN_P sweep.
