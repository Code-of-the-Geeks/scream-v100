# Scream-MI50: running the Scream engines on one AMD MI50 (gfx906)

Port of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) from
CUDA/sm_60 to HIP/gfx906 via ROCm 6.3.4 — the P100's no-tensor-core compute paths map
almost one-for-one onto Vega 20, and where they don't, gfx906 is *better*: native
`dp4a` (`v_dot4_i32_i8`) and packed fp16 (`v_pk_fma_f16`) replace their emulations.

Target hardware: single MI50 32 GB (gfx906), ROCm 6.3.4. Mainline build is the
**single-card `strata-split-1`** (`FNX_NCARD=1`); serving runs through Strata v0.2.9's server.

## Status (2026-12-07) — faster than llama.cpp on the same card

| Metric | llama.cpp q4 (llama-server, MTP n=1) | This port (UD-Q4_K_XL, `--spec 2`) |
|---|---|---|
| Decode tg shallow | 72 tok/s | **~82 tok/s** |
| Decode at ~88k depth | 45 @66k, 30.7 @132k (collapse) | **62-70 flat** |
| Prefill pp fresh | 919 (shallow) / 714 (deep) | **~1150 / ~1080** |
| Context | 65536 practical | **262,144 fits** (~1.1 GiB VRAM spare) |
| Model file | Q4_K_M 33.5 GiB + MTP companion | UD-Q4_K_XL 36.2 GiB (draft layer embedded) |

Correctness gates: kernel selftest passes (4 checks); expert/draft conversions **bit-exact
vs gguf-py on 2,762,496 values**; needle-in-haystack QA at 83k tokens of distinct text
(3/3, decoy codes disambiguated); coherent 400-token continuations; STOP mid-stream cancels.

## What the port is

- `FNX_GFX906` switch reuses the P100 (`FNX_ARCH<70`) no-tensor-core compute paths.
- Force-included shim (`engine/src/gfx906/gfx906_compat.h`) maps `cuda* -> hip*`, pins warp32
  semantics on wave64, replaces the P100's dp4a/HFMA2 PTX emulations with native
  `v_dot4_i32_i8` / `v_pk_fma_f16`. No `cuda*` symbols are renamed (engine-32g patch anchors
  match CUDA spellings). The repo's RDNA HIP branch is NOT used (needs WMMA; gfx906 has none).
- **Single-card build (`FNX_NCARD=1`)**: two logical cards on one GPU deadlock on device-side
  spin-waits shared with HIP's hardware-queue multiplexing — counted 36 silent 4.5 s wait
  timeouts per 3k-token prompt. Removing cross-card waits fixed fresh prefill **31x**
  (36.7 → 1153 tok/s). Details in `docs/gfx906/FINDINGS.md`.
- Drafting: upstream `--mtp nextn --draft-vocab engine/data/draft_vocab_sl.bin --spec 2`;
  spec 4 gains nothing (`FNX_DRAFT_MIN_P=0.7` cuts draft chains).

## Build (ROCm 6.3.4)

```sh
export ROCM_PATH=/opt/rocm-6.3.4
# hipcc recipe (Ubuntu host headers + gcc libstdc++ need -isystem pins; bare linking picks
# the distro's libamdhip64.so.7 -> undefined hsa symbol at runtime):
hipcc --rocm-path=/opt/rocm-6.3.4 \
  -isystem /opt/rocm-6.3.4/include \
  -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 -w
# link with -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib
make -f Makefile.gfx906 MODEL=q35 NCARD=1 B=$PWD/build-gfx906-n1 -j4   # ~12-15 min; -j6 OOMs on a 30 GB RAM box
# (NCARD=2 gives the two-logical-card strata-split-2 — don't run it on one GPU: spin-wait deadlocks)
```

Runtime env for one card: `FNX_PEER=0 FNX_PF_RCCL=0 FNX_HC_GRID=60 FNX_ARENA=0`, plus
`FNX_SELFTEST=1` once per build for the correctness stamp. Bring-up kit in
`tools/gfx906/bringup/` (`drive.py` stdio driver + profiles; `FREE_CARD_CONFIRMED=1` guard).

## Honest dead ends

- `GPU_MAX_HW_QUEUES` 2/4/8/16 shifts or kills the spin-wait stalls, never removes them —
  ordering deadlock between logical cards, not queue shortage. Fix = single-card build.
- The original expert-tile selftest "failure" (1317/4320 wrong) was the **test's reference**:
  its 1e-4 tolerance was written for RDNA f32 accumulation; the P100 fp16 path is bit-identical
  to a host emulation of its own arithmetic. Fixed by checking bit-exactness against that
  emulation plus an fp16-summation bound backstop (stricter, not relaxed).
- Selftest kernels on shared streams stole hardware queues from the engine's spin-wait streams
  (warm-up ring timeouts after selftest) — now run on one private stream.
- `FNX_ARENA=1` does not load on the single-card build (kept at 0).

## Layout

- `docs/gfx906/PORTMAP.md` — per-file CUDA→gfx906 verdicts, intrinsics inventory, strategy.
- `docs/gfx906/SPIKE-RESULTS.md` — probe kernels: compile + launch + CPU-verified (bit-exact MoE tile loader).
- `docs/gfx906/PORT_NOTES.md` — every substantive change vs upstream, per-task engineering log (C–K addenda), exact build commands.
- `docs/gfx906/BUDGET.md` — measured VRAM/RAM budget for one MI50 + context sizing.
- `docs/gfx906/FINDINGS.md` — gfx906 ISA findings, cross-linked from our gfx906 kernels repo.
- `patches/gfx906/` — complete port diffs vs upstream commit `20e8f0b` (`port-final.diff`, `port-j.diff`).
- `tools/gfx906/bringup/` — stdio line-protocol driver, bench script, guarded smoke test, profiles (131k Q4_K_M, 256k UD-XL spec 2).

## Attribution & license

Upstream MIT license retained (`LICENSE`, `NOTICE.md`); port work (C) Code of the Geeks,
same MIT terms. This branch (`gfx906`) is based on upstream `20e8f0b`; `main` tracks upstream.
Model: Unsloth Qwen4-35B-A3B UD-Q4_K_XL (Apache-2.0).

Bringing up a **dual-MI50 16 GB** machine? Start at [HANDOVER-DUAL-MI50.md](HANDOVER-DUAL-MI50.md).
