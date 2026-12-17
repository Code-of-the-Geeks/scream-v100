# TASK B — toolchain spike results (smallfries, MI50 gfx906, ROCm 6.3.4) — 2026-12-06

**Gate: MET for all three probes — each compiles for gfx906, launches on the MI50 next to the resident :8191 server, and matches a CPU reference.**
No repo file edited (`git status` in ~/scream-mi50 still shows only PLAN.md / PORTMAP.md untracked). All GPU allocations < 100 MB
(free VRAM beside :8191 was ~1.7 GB). Everything lives in `~/scream-work/spike/`.

| Probe | Compile | Launch | CPU check | Status |
|---|---|---|---|---|
| engine-q4e/bench/mb_bq8.cu | OK | OK (ran in full) | `verify_q4e`: k_bq8, k_gq8<1> vs f64 CPU, rel err ≤ 5.5e-7 (T=1,3,5; M=6176,512); mb_bq8 also shows no "DIFF" among variants | (a) PASS |
| engine-q4e/bench/mb_gemm_abl.cu | OK | OK (ran in full) | `verify_q4e`: k_gemm<Dense8,128,8,8,4> M=1000 T=192 vs CPU emulating f16 weights, rel err 4.6e-3 (f16 packed accumulate; tol 1e-2) | (a) PASS |
| engine/tools/moe_tile_test.cu | OK | OK (real Qwen4-35B-A3B-Q4_K_M.gguf, 2 experts x gate/down) | gguf-py dequant: max abs diff 2.4e-4 (0.08 % of max\|w\|); **bit-exact** vs numpy emulation of the kernel's own f16 FMA pipeline, 0/1M mismatches x4 tensors | (a) PASS |

## Working compile commands
Toolchain recipe (verified), wrapped in scripts:
```
export ROCM_PATH=/opt/rocm-6.3.4
/opt/rocm-6.3.4/bin/hipcc --rocm-path=/opt/rocm-6.3.4 -isystem /opt/rocm-6.3.4/include \
  -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 \
  -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib -O3 -std=c++17 --offload-arch=gfx906 \
  -I$HOME/scream-work/spike/shim -I$HOME/scream-work/spike/overlay  SRC.cu -o OUT
```
- `./build.sh SRC OUT` — q4e probes: `./build.sh ~/scream-mi50/engine-q4e/bench/mb_bq8.cu mb_bq8`, same for `mb_gemm_abl`, and `./build.sh verify_q4e.cu verify_q4e`
- `./build_moe.sh moe_tile_test` — adds `-DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=1 -DFNX_GFX906=1 -include shim/gfx906_compat.h`,
  `-I shim -I overlay-moe -I engine/src -I engine/tools -I llama.cpp-q4/ggml/{src/ggml-cuda,src,include}`, sources `moe_tile_test.cu + engine/src/gguf.cpp`.
- Run: `LD_LIBRARY_PATH` not needed (rpath). `./moe_tile_test MODEL.gguf tiles_out 5 100 | python3 tile_check.py MODEL tiles_out` (see `tile_emul.py` for the bit-exact check).

## What the wave64 / HIP port actually needed
**New: `shim/gfx906_compat.h`** (+ trivial `cuda_runtime.h`, `cuda_fp16.h`, `mma.h`, `common.cuh` forwarders so repo `#include`s resolve unchanged):
1. **cuda*→hip* runtime macros** (malloc/memcpy/events/streams/graphs; `cudaGraphInstantiate`→5-arg hip form; `cudaFuncSetAttribute`/`Occupancy…` as templates because macros break on template-id commas).
2. **`__shfl_{xor,up,down,}_sync(mask,…)`** → `__shfl_*(…, 32)`: mask ignored, width pinned to 32 (the logical 32-lane warp is half a wave). Confirmed correct: all warp_sum/argmax reductions match CPU.
3. **`__ballot_sync`** → `fnx_ballot32` = `(unsigned)(__ballot(p) >> (threadIdx.x & 32))`; `__syncwarp()` → no-op. (Defined; not exercised by these three probes.)
4. **`__ldg`** → plain template load (works for uint4/int4/float4); **`__ldcg`/`__ldcv`** → relaxed `__hip_atomic_load` at agent/system scope (glc, so cross-block data is not served from stale L1 — scalars only); **`__trap`** → `__builtin_trap`; **`__dp4a`** → `__builtin_amdgcn_sdot4` (native `v_dot4_i32_i8`).
5. `tid&31` / `tid>>5` lane math needed **no change** (two logical warps per wave, shuffles only xor ≤16 within a half). `__hfma2` is native `v_pk_fma_f16`, no change.

**Two unavoidable source overlays** (copies in `overlay/`, `overlay-moe/`, diffs `q4e_win.gfx906.patch`, `moe_mma.gfx906.patch`; repo untouched). Both are inline-PTX that clang rejects at parse time, so a header shim cannot hide them:
- `q4e_win.cuh:3580` `k_l2`: `asm volatile("prefetch.global.L2 …")` → plain volatile touch of the line (real port: `__builtin_prefetch` or drop).
- `moe_mma.cuh:270` `mma_884`: Volta `mma.sync.m8n8k4` asm → `__builtin_trap()` (kernel `k_moe_mma` is dead on gfx906; must be replaced by the P100 `p100_moe.cu` path in Task C, tile fetch/put are unaffected). Plus `mma.h` shim defines empty `namespace nvcuda::wmma` so `using namespace nvcuda;` parses.

**Build-system gotchas hit (all fixed, record for Task C):**
- Linking with the bare `-lamdhip64` picks Ubuntu's `/usr/lib/.../libamdhip64.so.7` → runtime `undefined symbol hsa_amd_memory_get_preferred_copy_engine`. **Must add `-L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib`** (binary then links `libamdhip64.so.6`).
- `engine/src/model.hpp` static-asserts `ncard_ok(FNX_NCARD)` (≥2): moe_tile_test built with `-DFNX_NCARD=2` (compile-time constant only; the tool uses one device). Single-card mode is a Task C item.
- `ggml-cuda/common.cuh` (the repo's `#include "common.cuh"` target) drags in ggml's HIP vendor header whose `__shfl*` macros collide with `amd_hip_bf16.h`; replaced by `shim/common.cuh` that only includes `ggml-common.h` with `GGML_COMMON_DECL_CUDA/IMPL_CUDA` (gives block structs + iq tables). Do not define `GGML_USE_HIP` for these tools.
- `gguf.cpp` loading the 20 GB-class Q4_K_M model: process RSS 13.7 GB for ~33 s (only ~13 GB free RAM; page-cache backed, it survived, but do not run it concurrently with other big jobs).
- numpy lives in user site: `python3 -I` cannot import it; run the (own) check scripts without `-I`.

## Observed numbers (shared card, :8191 resident but idle during runs — NOT a clean benchmark)
- mb_gemm_abl: engine k_gemm 5.05 ms = 5.1 TMAC/s on 6176x2048x2048 Q8_0 (the P100 tuning is not gfx906-tuned: occupancy/LDS banks differ).
- mb_bq8: plain-read ceiling 830 GB/s; k_bq8 164 GB/s at T=1 (M=6176), falling with T; k_gq8 g1 variants far faster at T=1,2 (19.7 µs vs 81.9 µs) but slower at T≥4 — different crossover than on P100 (wave64 occupancy).

## Files
`shim/` `overlay/` `overlay-moe/` `*.patch` `build.sh` `build_moe.sh` `verify_q4e.cu` `tile_check.py` `tile_emul.py` `tiles_out/` binaries `mb_bq8 mb_gemm_abl verify_q4e moe_tile_test`.
