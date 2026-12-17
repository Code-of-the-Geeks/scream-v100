#!/bin/bash
# spec_sweep.sh <outdir>: --spec depth sweep (docs/v100/SPEC-SWEEP.md). USES BOTH V100s: stop the serving unit first.
# One engine load per run; 65k ctx, temp 0, the Task L tg prompts at 400 max tokens; FNX_DFLASH2_STATS=1 makes the engine
# log accepted/proposed drafts by source and by chain position (it only counts). Each load is killed after 10 min.
cd "$(dirname "$0")" || exit 1
OUT=${1:?outdir}; mkdir -p "$OUT"
run() {   # name, env assignments...
    local name=$1; shift
    echo "=== $name ($(date +%T))"
    env BENCH_CTX=65536 BENCH_ROUNDS=tg BENCH_TG_NEW=400 BENCH_LOG="$OUT/$name.engine.log" BENCH_ENV=FNX_DFLASH2_STATS=1 "$@" \
        timeout -k 10 600 python3 bench.py > "$OUT/$name.out" 2>&1 || echo "$name: FAILED rc=$?"
    grep -E '^(pp_3k|tg_shallow)|BENCH-DONE' "$OUT/$name.out"
    grep -h 'drafts by source' "$OUT/$name.engine.log"
}
# sanity first: prefill at spec 2
run pp-s2 BENCH_SPEC=2 BENCH_ROUNDS=pp
for r in 1 2; do
    run s0-pure-r$r BENCH_SPEC=0 BENCH_NODRAFT=1
    for k in 1 2 3 4; do run s$k-r$r BENCH_SPEC=$k; done
done
# fixed chain of exactly K (no adaptation, no min-p cut): what the depth itself does
for k in 1 2 3 4; do run s$k-fixed BENCH_SPEC=$k BENCH_ENV=FNX_DFLASH2_STATS=1,FNX_DRAFT_ADAPT=0,FNX_DRAFT_MIN_P=0; done
echo SWEEP-DONE
