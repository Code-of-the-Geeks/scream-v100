#!/usr/bin/env bash
# engine-q4e/build-gfx906.sh: engine-q4e's build.sh for hipcc / gfx906 (MI50), compile-only port.
#   bash engine-q4e/build-gfx906.sh            -> engine-q4e/build-gfx906/q4e
# q4e is the 2-card (Card k[2]) engine: this builds the 2-card binary as is; single-card runtime needs the surgery in PORT_NOTES.md.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
ROCM=${ROCM_PATH:-/opt/rocm-6.3.4}
export ROCM_PATH=$ROCM
B=${B:-$HERE/build-gfx906}
SH=$ROOT/engine/src/gfx906          # the shared cuda->hip shim (gfx906_compat.h, cuda_runtime.h, cuda_fp16.h)
mkdir -p "$B"
# the verified toolchain recipe: ROCm 6.3.4 headers before Ubuntu's /usr/include/hip, gcc-15 libstdc++
TC=(--rocm-path="$ROCM" -isystem "$ROCM/include" -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15)
HC=("$ROCM/bin/hipcc" "${TC[@]}" -O3 -std=c++17 --offload-arch=gfx906 -fno-gpu-rdc -w -DQ4E_GFX906=1 -DFNX_GFX906=1
    -I"$SH" -I"$HERE/src" -include "$SH/gfx906_compat.h")
LD=("${TC[@]}" -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" --offload-arch=gfx906 -lamdhip64 -lpthread)
"${HC[@]}" -x hip -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${HC[@]}" -x hip -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
echo "q4e build: compiling src/q4e.cu"
nice -n 5 "${HC[@]}" -x hip -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
wait "$P1"; wait "$P2"
"$ROCM/bin/hipcc" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" "${LD[@]}"
echo "q4e build: done: $B/q4e"
