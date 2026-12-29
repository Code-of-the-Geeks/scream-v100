<div align="center">

# 😱 Scream V100

**The Scream engines on two NVIDIA V100-SXM2 (sm_70). Same trick, different retired datacenter card.**

A fork of [Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) — big MoE serving engines
built for Volta (CUDA 12.9, `compute_70`/`sm_70`). On 2x 16 GB V100 it runs
**Qwen4-35B-A3B UD-Q4_K_XL 1.7-2.6x faster than llama.cpp does on the same file and box**:

| | llama.cpp (same file, same box) | **This port** (`strata-split-2`, spec 2) |
|---|---:|---:|
| ✍️ Writing | 106-109 tok/s | **189-273 tok/s** |
| 📖 Reading (fresh) | 2,356-2,930 tok/s | **3,150-3,680 tok/s** |
| 📖 Reading at 60.5k depth | 2,116-2,579 | **4,292** |
| Context | 65k tested | **262,144 serving · 786,432 max stable** |

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![GPU: 2x V100-SXM2](https://img.shields.io/badge/GPU-2x%20V100--SXM2%2016%20GB%C2%B7sm_70-c71f45)
![CUDA 12.9](https://img.shields.io/badge/CUDA-12.9-c71f45)
![API: OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991)

</div>

**Current serving engine (since 2026-12-09): upstream's [q4e](docs/Q4E.md)**, merged into this
fork (`megla123/main` @ `bdb2f60`). Same box, same GGUF, one chat (ctx 262,144, `--spec 2`,
batch 1). A/B spike with a dedicated harness (fixtures ported from upstream's `bench.py`; a
unique run-ID line per request so the prefix cache cannot fake results). Wall tok/s:

| workload | strata-split-2 | **q4e + Dec-7 MTP blob** | delta |
|---|---:|---:|---:|
| Writing (12 prompts x 400 tok, x3) | 177.6 | **217.0** | +22.2% |
| Code/doc edits (4,388 / 6,691 tok out) | 335.1 | **418.8** | +25.0% |
| Reading (36,184-token fresh prompt, x2) | 3,899.7 | 3,710.4 | -4.9% |

The MTP blob is unsloth's Dec-7 retrained draft layer (`blk.40.*`), overlaid at load time via
`Q4E_MTP_BLOB` (593,886,208 B extracted from the re-uploaded shard) - no model re-download.
`numactl --interleave=all` measured as noise (+0.4-1.0%), not adopted. Deployed as the
`scream-v100-q4e` unit ([tools/v100/serve/](tools/v100/serve/)), vision on the P1000; the split
engine above is kept as the one-command rollback. Full numbers, method and the upstream drift
analysis: [docs/v100/NOTES.md](docs/v100/NOTES.md) section 17.

Correctness gates passed: kernel selftest on both cards (wmma, expert tile, dense product, dp4a,
recurrent step — tolerances untouched), cross-card wait stats clean at 262k ctx (396 waits, 0 >= 1 s,
max 79 ms), needle-in-haystack QA 3/3 from 57k up to 730k, coherent continuations, STOP mid-stream
cancels. Engineering log with every number and dead end:
[docs/v100/NOTES.md](docs/v100/NOTES.md).

## q4e engine highlights

- 🆕 **Merged-sync re-bench + QSA2 A/B (29 Dec 2026):** the `sync/upstream-2026-12-28` build
  (`bcea2a9`: upstream through `5d92a63` + packets A–E) re-benched on 2× V100 (GPU0+1, NVLink,
  strict pins, stock 300 W — caps are root-only on this box): writing median **223.3** (reproduces
  the 17 Dec 223.6 within noise), edits **517.2** py / **553.2** md (+6% vs the 17 Dec matrix in
  both arms — candidate: the upstream prefill work since; not bisected), 38.8k read **3,776.8** /
  write 182.7. QSA2 A/B (`Q4E_PF_QSA2` off vs on): a prefill-only knob as designed — read
  3,776.8 → 3,882.8 (+2.8%), every decode class flat within noise. Full matrix: the benchmarks
  park (`qwen4-35b-a3b.md`, 2026-12-29).
- 🆕 **Third V100 + the 3-card large-prompt fix (17 Dec 2026):** q4e now serves Qwen4-35B-A3B
  UD-Q4_K_XL across **3× 16 GB V100** (auto-detection picks host exchange with fold). The first
  multi-chunk prefill (> 4,096 tok) at N=3 died with an illegal memory access (deterministic 3/3,
  fold on and off); fixed on `nway-exchange` and merged to `main` (`50aecc6`): a total order for
  repeated expert picks, plus a guard that zeroes a non-live KV group's partial instead of
  multiplying stale attention rows by zero `wo`. Test-first (16 FAILs + SIGSEGV before the fix,
  205/205 after), GPU-verified (497-tok identity, 1k/2k/6.4k-token probes, edit + 38.8k read
  complete where they crashed or were blocked before), independent audit SOUND. bench.py A/B
  matrix, post-fix re-run: N=2 (GPU0+1, NVLink) writing median **223.6**, edits **487.8** py /
  **519.5** md, 38.8k read **3,237.1** / write 179.7; N=3 (GPU0+1+2, host) writing **178.7**,
  edits **387.1** / **407.6**, read **2,555.1** / write 161.6. N=2 is within noise of the pre-fix
  build; the third card buys K/V capacity, not read speed (host exchange costs -21% on the cold read).
- 🆕 **Faster long prompt reads on q4e (16 Dec 2026):** a new kernel for the read's sparse attention (`Q4E_PF_QSA2=1`, the same
  bits, now in both configs) and an opt-in higher power limit while a long prompt is read (`Q4E_READ_POWER=185`: the engine raises
  the cards' limit for reads of 8,192 tokens or more and puts it back 2 s after; it needs sudo without a password for `nvidia-smi`).
  A 36k read in the four-chat config **1,761 → 2,076** tok/s (+18 %), one chat **1,857 → 2,239** (+21 %), every answer the same bit
  for bit. [How, and the numbers](docs/Q4E.md#a-higher-power-limit-while-reading-16-dec-2026).
- 🆕 **UD-Q5_K_XL to 262k on two 16 GB cards, more K/V on the cards for every Qwen4 weight (12 Dec 2026, evening):** q4e now
  stores Q6_K experts without their 14-byte pad (the same bits): UD-Q5_K_XL leaves 1.66 GB a card instead of 1.28, so
  `--quant q5_k_xl` sets up one chat of **262,144** positions (was 24,576), and UD-Q4_K_XL's four-chat config keeps 35,200
  positions on the cards instead of 21,792 (writing right after a 36k read 121.6 → 127.7). UD-Q5_K_XL's Q6_K token table now
  feeds the MTP fold too: its fresh writing **156.5** (was 146.4), code edits **305 / 321**. UD-Q3_K_XL's four-chat config
  reads in chunks of 4096: a 36k read **1,820** tok/s (1,727). [Numbers](docs/Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- 🆕 **UD-Q3_K_XL on q4e (12 Dec 2026):** `setup.sh --model qwen4_35b --quant q3_k_xl`. New IQ3_S / IQ4_XS expert kernels; 5.4 GB
  smaller, so 270k positions of K/V stay on the cards instead of ~46k: writing right after a 36k read **137** tok/s against
  UD-Q4_K_XL's 122, fresh writing 153 against 151, code edits ~4 % slower. [Numbers](docs/Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- 🆕 **More Qwen4-35B-A3B weights on q4e (12 Dec 2026):** `setup.sh --model qwen4_35b --quant q5_k_xl` sets up Unsloth's
  UD-Q5_K_XL, `--quant abliterated` SC117's abliterated UD-Q4_K_XL (no refusals; the same speed, context and configs as
  UD-Q4_K_XL). UD-Q5_K_XL is not measurably better on two 16 GB cards: the same perplexity on English and code
  (its context and speed: the entry above). [Numbers](docs/Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- Engine changelog and full details (the two-agent slots, the thinking-cut no re-read, slot sizes, the fold over host legs):
  [docs/Q4E.md](docs/Q4E.md).

## Flash-Next on the base engine — first V100 run (29 Dec 2026)

The base `strata-split-2` engine (this port's own FNX build, `Makefile.v100`: sm_70 SASS over the
`FNX_ARCH=60` compute paths, host-ring exchange) served **Qwen3.8-Flash-Next GSQ-RCO IQ3_S**
(83.6 GB, 2 shards) on 2× 16 GB V100 for the first time — `sync/upstream-2026-12-28` @ `bcea2a9`,
fill_profile GUIDE recipe (`--ram 96`: 29.8 GiB of routed experts in RAM), `--spec 4 --lookup 15`,
YaRN ×2 → 524,288 ctx, MTP from the family-level packed `mtp-rt`, `FNX_SELFTEST=1` passed on both
cards, sanity 391 exact, temp-0 determinism clean. Load 161.7 s. bench.py matrix (stock 300 W;
cards drew 68–78 W, the cap never binding):

| workload | tok/s |
|---|---:|
| writing (12 prompts × 300 tok, 3-run median) | **90.4** |
| code edits (mean of 3) | **122.95** py / **121.5** md |
| 38.8k-token read (cold) | **1,708.2** |
| write after that read | **77.3** |

Draft acceptance ~95.7% on the edit prompts. This run is N=2. N=3 on the same branch and fixtures is proven (29 Dec window, 10:08-10:15 UTC): writing **101.7**, edits **154.5** py / **164.55** md, 38.8k read **1,821.3** — every test above N=2; the branch carries the two split fixes that run needed (64-value-unit FF dealing, FF_CARD_MAX re-derivation). The q4e engine's 3-card serving was already proven (17 Dec entry above). Numbers and
method: the benchmarks park (`qwen3.8-flash-next.md`, 2026-12-29).

## Quick start (CUDA 12.9, host g++-13)

Base engine (`strata-split-2` — the `FNX_ARCH=60` compute paths built for sm_70, NOTES §1):

```bash
git clone https://github.com/Code-of-the-Geeks/scream-v100.git && cd scream-v100
# GG = a llama.cpp tree for the engine headers. The default ../ggml-pinned is a sibling
# checkout a fresh clone does not have — point GG at a tree you keep (3cf03257 worked).
# MODEL: q35 (default, Qwen4-35B-A3B kernels) or fnx (Flash-Next family, FNX_Q35=0).
make -f Makefile.v100 GG=/path/to/llama.cpp MODEL=q35 -j4   # -> build-v100/strata-split-2
```

`-j4` is the safe default (~40 min, kernels_p2 dominates); edouble's 128 GB box built `-j12`
in 16.3 min. Build into a fresh OUT dir — the Makefile does not track .cuh dependencies (NOTES
follow-up), and a stale dir can hide header changes.

Model (Qwen4): [Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(36 GB merged single file, Apache-2.0, sha256 `fbb5c8fd...9f595b` verified). Flash-Next (the
first run above): [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
`IQ3_S/` 2 shards (83.6 GB) + the family-level packed MTP (`Strata-data/mtp/rt`, quantization-
independent) + `--draft-vocab engine/data/draft_vocab_sl.bin`.

Serve through Strata v0.2.9's server with a terminal config pointing `exe` at `strata-split-2` —
working config, unit file and the Strata serve patches: [tools/v100/serve/](tools/v100/serve/)
and [patches/serve/](patches/serve/). Bench kit: [tools/v100/](tools/v100/) (`bench.py`,
`drive.py`, `mkvocab.py`, `mkneedle.py`). Runtime for two cards:
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 CUDA_MODULE_LOADING=EAGER` (lazy module
loading deadlocks the spinning kernels) plus the profile's env: upstream's 2x P100 profile
(`FNX_ARENA=1`, `FNX_EXPERT_RAM_GIB=0`, ...) and `FNX_PLE_RAM=1` fits the 36 GB Qwen4 file on two
16 GB cards; IQ3_S (83.6 GB) needs expert RAM offload instead (`--ram 96` →
`FNX_EXPERT_RAM_GIB=29.0`, routed experts ranked by `expert-routes.bin`); `FNX_SELFTEST=1` once
per build. The q4e engine ([docs/Q4E.md](docs/Q4E.md)) builds separately:
`CUDA=/usr/local/cuda-12.9 HOSTCXX=g++-13 ARCH=sm_70 bash engine-q4e/build.sh` — pin both
explicitly (edouble has no nvcc on PATH, `/usr/local/cuda` is 13.2, which build.sh rejects, and
the default g++ 15.2 is above CUDA 12.x's gcc_max=14).

## What the port changed

- **sm_70 build of the `FNX_ARCH=60` compute paths** (`-gencode arch=compute_70,code=sm_70`,
  `FNX_CARD_ARCH=70` for the card check). Upstream's `FNX_ARCH=70` selects Volta tensor-core expert
  tiles that do not exist for this model's repacked experts — do not reach for it.
- **A real Volta bug found and fixed** (NOTES §5): `k_hc` named all 32 lanes in `__shfl_xor_sync`
  but only 16 reach it. Pascal tolerates the full mask; Volta's independent thread scheduling waits
  for the 16 that never come and the first decode window hangs forever. Fix: live-lane member mask
  (`__ballot_sync`), arithmetic bit-identical, proven with cuda-gdb and a 20-line repro. A static
  audit of all 171 warp-primitive call sites found no other risky site (NOTES §13).
- **Host-ring cross-card waits measured, not assumed**: `FNX_WAIT_STATS` instruments
  `cuStreamWaitValue32` — zero >= 1 s waits at serving ctx; past 262k, per-chunk attention waits
  appear (max 3.5 s at 730k) with none pending and answers correct.
- **NVLink P2P measured but not used**: the engine's CUDA tree is host-ring-only; a probe shows P2P
  1.2-4x faster per exchange, estimated <= ~5% decode gain — an open follow-up, not a feature.
- **Verified optional paths**: `--batch 2` (two slots decode together ~245 tok/s, both coherent),
  `FNX_CPU_EXPERTS` (only with `FNX_Q6K_Q8=1`, whose lossiness deterministically derails one 8-token
  continuation — documented, not shipped). `FNX_DFLASH2` untested (no Qwen4 drafter GGUF).

## Serving

OpenAI-compatible via Strata v0.2.9 (`/v1/chat/completions`, tool calls, streaming, ~60 s load at
262k ctx). Qwen4 is natively multimodal: an mmproj vision tower runs as a separate `strata-vision`
process on a spare card — recipe and E2E evidence in NOTES §16. The gfx906/MI50 sister port lives
at [Code-of-the-Geeks/scream-mi50](https://github.com/Code-of-the-Geeks/scream-mi50).

## Provenance

- `main` — our V100 port (default branch); history carries the gfx906 port and upstream beneath it.
- Upstream [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) by Megla123;
  LICENSE and NOTICE.md retained unmodified, the original README preserved in
  [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md). Port work (C) Code of the Geeks, same MIT
  terms. The P100 story — 145 tok/s on two Tesla P100s, `q4e` multi-chat, Inkling 2 — is upstream's;
  support them at [ko-fi.com/megla123](https://ko-fi.com/megla123).
