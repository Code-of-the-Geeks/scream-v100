#!/bin/bash
# build-gfx906.sh: build.sh for gfx906 (MI50, ROCm 6.3.4, hipcc), compile+link only.
#   MODEL=q35 bash build-gfx906.sh            # build-q35-gfx906/strata-split-2
#   MODEL=q35 bash build-gfx906.sh --32g      # build-32g-gfx906/strata-split-2  (copy of engine/ + engine-32g patches)
# GG defaults to ../ggml-pinned (llama.cpp 3cf03257 headers: git archive, see PORT_NOTES.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
V32=0; [ "${1:-}" = "--32g" ] && V32=1
MODEL=${MODEL:-q35}; JOBS=${JOBS:-4}; PF_JOB=${PF_JOB:-96}
GG=${GG:-$HERE/../ggml-pinned}
if [ "$V32" = 1 ]; then B=${B:-$HERE/build-32g-gfx906}; else B=${B:-$HERE/build-$MODEL-gfx906}; fi
say() { echo "build-gfx906.sh: $*"; }
die() { echo "build-gfx906.sh: $*" >&2; exit 1; }
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
bash "$HERE/scripts/gen_iq3s_x.sh" "$GG" "$tmp" >/dev/null || die "gen_iq3s_x.sh failed"
cmp -s "$tmp" "$HERE/engine/src/iq3s_x.cuh" || die "iq3s_x.cuh does not match $GG vecdotq.cuh"
ENGINE=$HERE/engine
if [ "$V32" = 1 ]; then
  ENGINE=$B/engine-32g; mkdir -p "$B"; rm -rf "$ENGINE"; cp -r "$HERE/engine" "$ENGINE"
  (cd "$ENGINE" && for p in ssd_patch ssd3_patch ssd3f_patch ssd3g_patch; do python3 "$HERE/engine-32g/$p.py" || exit 1; done) \
    || die "engine-32g's patches did not apply to engine/"
  say "low-RAM engine sources in $ENGINE"
fi
export ROCM_PATH=${ROCM_PATH:-/opt/rocm-6.3.4}
nice -n 10 make -f "$HERE/Makefile.gfx906" -j"$JOBS" ENGINE="$ENGINE" B="$B" GG="$GG" MODEL="$MODEL" PF_JOB="$PF_JOB"
EXE=$B/strata-split-2
[ -x "$EXE" ] || die "no $EXE"
peers=$(nm -D --undefined-only "$EXE" | grep -i peer || true)
[ -z "$peers" ] || say "WARNING: binary references peer-access calls (runtime-gated, use FNX_PEER=0; Task E): $(echo $peers | tr '\n' ' ')"
ldd "$EXE" | grep "not found" && say "WARNING: missing libs" || true
say "built $EXE"; sha256sum "$EXE"
