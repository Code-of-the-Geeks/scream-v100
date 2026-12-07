# Task Q: `--spec` (MTP draft depth) sweep, edouble 2x V100 (2026-12-07)

Qwen4-35B-A3B UD-Q4_K_XL, `build-v100/strata-split-2` (not rebuilt), 65,536 ctx, temperature 0.

**Result: keep `--spec 2`. No depth beats it by a meaningful amount.** In the served configuration depths 1-4 are within run-to-run
noise of each other. Forcing longer chains makes 3 and 4 slower.

## Ceiling
- **Maximum `--spec` is 15.** `engine/src/session.cpp:171` rejects `K + 1 > MAXT`; `MAXT = 16` rows per window
  (`engine/src/model.hpp:57`). The batched decoder has the same limit (`engine/src/batch.cpp:67`).
- `--spec` is parsed unchecked at `engine/tools/sfnx.cpp:91` (default 6, `:72`). `0` is allowed only without the draft layer
  (`sfnx.cpp:119`, `session.cpp:171-172`). So depths 0-4 are all supported, with 0 meaning no `--mtp`.
- **The MTP layer proposes one token per call.** A depth-K chain is K calls, each fed the previous draft (`session.cpp:538`
  `draft_one`, chain loop `:968`).
- **In serving, K is only a cap.** The chain length adapts to acceptance and measured round cost (`session.cpp:471`, `:490`,
  `:966`; every 4th chain tries one draft longer), and `FNX_DRAFT_MIN_P=0.7` from the profile stops a chain after an unsure
  draft (`:510`, `:969`).
- N-gram lookup drafts (`--lookup 15`, `session.cpp:874`) replace the MTP chain when they match, independently of `--spec`.

## Sweep, served configuration (adaptive, min-p 0.7, lookup 15), two runs each
"pumps" ends at EOS after 395 tokens; "fridge" stops at the 400 limit.

| spec | pumps tg tok/s | fridge tg tok/s | MTP drafts stood / proposed per MTP window (pumps; fridge) | all drafts acc/off, MTP + lookup (pumps; fridge) | notes |
|---:|---:|---:|---|---|---|
| 0 | 145.9 / 146.1 | 146.0 / 146.0 | none | 0/0; 0/0 | no `--mtp`, `--lookup 0` (pure one-token decode) |
| 1 | 270.3 / 267.9 | 186.8 / 185.1 | 0.78 / 1.00; 0.70 / 1.00 | 267/306; 170/251 | |
| **2** | **273.0 / 273.7** | **186.5 / 186.0** | 0.88 / 1.27; 0.81 / 1.28-1.29 | 273/315; 183/297-299 | served setting |
| 3 | 272.3 / 266.4 | 185.2 / 184.8 | 0.84-0.88 / 1.23-1.28; 0.81 / 1.30 | 271-273/316-327; 183/301-302 | mean chain stays ~1.3 |
| 4 | 273.1 / 272.6 | 186.0 / 185.2 | 0.88 / 1.28; 0.81 / 1.30 | 273/316; 183/301-302 | mean chain stays ~1.3 |

## Supplement: fixed chain of K (`FNX_DRAFT_ADAPT=0 FNX_DRAFT_MIN_P=0`, lookup 15), one run each
| K | pumps tg | fridge tg | MTP drafts stood / proposed per window (pumps; fridge) | ms per MTP window |
|---:|---:|---:|---|---:|
| 1 | 271.9 | 187.7 | 0.78 / 1; 0.70 / 1 | 9.1 |
| 2 | 278.0 | 181.2 | 1.21 / 2; 1.01 / 2 | 11.1 |
| 3 | 254.4 | 163.6 | 1.28 / 3; 1.10 / 3 | 12.9 |
| 4 | 210.2 | 128.9 | 1.29 / 4; 1.11 / 4 | 16.6 |

Acceptance by chain position at K=4 (stood / reached, so each is conditional on all earlier drafts standing):

| prompt | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|
| pumps | 67/89 (75 %) | 37/67 (55 %) | 9/37 (24 %) | 2/9 (22 %) |
| fridge | 126/180 (70 %) | 59/126 (47 %) | 13/59 (22 %) | 2/13 (15 %) |

The third and fourth drafts rarely stand, while each one adds to the window's time.

## Sanity
- pp_3k at spec 2: **3,683.8** and (pp_3k_b) **3,153.7** tok/s, inside the 3,150-3,680 baseline range (3.8 above its top).
- Spec 0 (146) and spec 2 (273 / 186) reproduce NOTES section 8 (146.2; 272.9 / 189.3, whose fridge run was 512 tokens).
- The first 60 output tokens of each prompt were identical in all 14 tg runs. Later tokens were not compared.
- No run hung or hit the 10 min limit.

## Method
- `tools/v100/spec_sweep.sh <outdir>` (one engine load per run) over `bench.py` and `profile-v100.json`. `BENCH_CTX=65536
  BENCH_ROUNDS=tg BENCH_TG_NEW=400 BENCH_SPEC=K`; spec 0 adds `BENCH_NODRAFT=1`. `BENCH_TG_NEW` is new (default 512, as before).
- Prompts: Task L's two `tg` prompts, sent raw (no chat template).
- Per-source and per-position acceptance: `FNX_DFLASH2_STATS=1` (`session.cpp:601`, printed at `:981`). Despite the name it
  covers MTP and lookup windows without DFlash2. It prints nothing at spec 0 pure. `acc/off` is from the engine's DONE line.
- Logs: `~/v100-work/logs/spec-sweep/` and `spec-sweep.out` on edouble.
- Limits: two short prompts, shallow depth, one request at a time (`--batch 1`). Sampled decoding and other kinds of text
  (code edits, long context) were not measured. Spec 0 with lookup was not rerun (NOTES section 8: 221.6 / 147.9).

## Service
Stopped for the sweep, restarted afterwards: `/health` ok and loaded (vision on), "The capital of France is" -> "Paris.",
15,762 MiB on each V100. The serving config was not changed.
