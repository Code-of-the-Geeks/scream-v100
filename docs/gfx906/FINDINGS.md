# gfx906 ISA findings from the Scream-P100 port

What we learned running a P100-designed CUDA engine on Vega 20 (MI50) under ROCm 6.3.4.
Cross-linked from [Code-of-the-Geeks/gfx906-llama-kernels](https://github.com/Code-of-the-Geeks/gfx906-llama-kernels)
(our gfx906 kernel work: IQ2_XS fused mmvq, TQ2_0 MMQ, ternary MoE).

## 1. The P100 paths are the right base — and gfx906 beats them at their own game

The engine's `FNX_ARCH<70` no-tensor-core compute (dp4a int8 dot products, HFMA2 packed fp16)
ports almost one-for-one. Two of its PTX emulations become *one native instruction* on Vega:

| P100 (sm_60) | gfx906 native | Win |
|---|---|---|
| dp4a emulated via 4x vmad/xmad chains | `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) | ~4 instructions -> 1 |
| HFMA2 emulated via unpack + fma + pack | `v_pk_fma_f16` (`__hfma2`) | ~8 instructions -> 1 |

Verified by probe kernels before touching the engine (`docs/gfx906/SPIKE-RESULTS.md`):
compile, launch on the MI50, CPU-verify bit-exact. Only **2 source overlays** were needed for
the whole 72-file CUDA tree (inline-PTX prefetch asm; a dead Volta `mma_884` path).

## 2. wave64 vs warp32 is the biggest porting hazard

CUDA code assumes 32-lane warps. HIP ships wave64 on gfx906:
- `__shfl_xor_sync(0xffffffff, ...)` fails unless compiled with `-DHIP_ENABLE_WARP_SYNC_BUILTINS`,
  and then asserts "mask must be 64-bit".
- `__ballot_sync` results read as 32 bits silently drop the upper lanes.
The safe route is a compat header pinning warp32 semantics (split each wave64 into two logical
half-warps for reductions/shuffles), *not* rewriting kernels.

## 3. HIP hardware-queue multiplexing vs device-side spin-waits

The engine synchronizes its two logical cards with device-side spin-wait kernels
(`hipMemsetAsync`-style wait-value ops, ~4.5 s timeouts). HIP multiplexes the engine's ~20
streams onto a small pool of hardware queues (default ~4): when a spin-wait shares a queue
with the work that must signal it, it stalls **silently** to timeout. Measured: 36 such stalls
per 3k-token prompt = the entire prefill collapse (37 tok/s vs 1153 after fix).

- `GPU_MAX_HW_QUEUES` 2/4/8/16: shifts or kills it, never removes it — ordering deadlock, not
  queue shortage. 2 and 16 break warm-up outright.
- The real fix: remove cross-card waits entirely (`FNX_NCARD=1` build). Prefill 31x faster,
  and the 88k-depth crash disappeared too.
- Diagnose with counters, not profilers: instrument the wait helper to count timeouts
  (`FNX_WAIT_STATS=1`) — silent stalls are invisible in FNX_PROF stage attribution.
- Same class of bug bit us again on the correctness side: selftest kernels left on shared
  streams stole queues from spin-wait streams (warm-up ring timeouts *after* selftest). Fix:
  one private stream for selftest, destroyed on every return path.

## 4. Reference tolerances are architecture-specific

The expert-tile selftest demanded within-1e-4 agreement with an fp32 reference; on the P100/fp16
accumulate path it "failed" 1317/4320 values. The kernel was **bit-identical to a host emulation
of its own f16 pipeline** — the tolerance was written for RDNA's f32 accumulation and would fail
on real P100 hardware too. Lesson: validate quantized kernels against an emulation of *their own*
arithmetic (bit-exact), with a separate bound for what the summation order can change.

## 5. Quant format gotcha: Q5_K is not Q5_0

Unsloth UD-XL quants store lookup tables as **Q5_K** (ggml type 13); the earlier Q4_K_M file used
**Q5_0** (type 6). Different encodings, different dequant code — an engine gating on exact tensor
type needs one branch per format. Check the actual ints with gguf-py before promising a load;
file names don't imply per-tensor types.

## 6. Toolchain recipe (Ubuntu + ROCm 6.3.4, gfx906 officially deprecated in ROCm)

```sh
hipcc --rocm-path=/opt/rocm-6.3.4 \
  -isystem /opt/rocm-6.3.4/include \
  -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 -w
# link: -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib
```

- Bare linking picks the distro's `libamdhip64.so.7` -> runtime `undefined symbol:
  hsa_amd_memory_get_preferred_copy_engine`. Pin the rpath.
- `/opt/rocm` symlinks may point at an older stack (6.2.0 here); pin `/opt/rocm-6.3.4`.
- Build `-j4` max on a 30 GB box (jobs need 1.5-3 GB each); `kernels_p2` is the long pole.

## 7. Results this got us

Single MI50, Qwen4-35B-A3B UD-Q4_K_XL: decode ~82 tok/s (MTP spec 2), fresh prefill ~1150,
ctx 262,144 fitting with ~1.1 GiB spare — beating llama.cpp's 72 / 919 / 65k-practical on the
same card. Full narrative: `docs/gfx906/README.md` + `docs/gfx906/PORT_NOTES.md`.
