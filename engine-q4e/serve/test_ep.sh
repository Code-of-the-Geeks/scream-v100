#!/bin/bash
# test_ep.sh [OUT]: the per-card kernel widths and bases, the expert-parallel picks / combine order / shared-once rule, the GDN and
# attention slots (GQA groups) and the expert-parallel launch and slot sizes (src/q4e_shard.hpp) on the CPU; no CUDA, no GPU.
# Default OUT: engine-q4e/build/test_ep
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/test_ep}
mkdir -p "$(dirname "$OUT")"
${CXX:-g++} -O2 -std=c++17 -Wall -Wextra -I"$D/src" -o "$OUT" "$D/serve/test_ep.cpp"
"$OUT"
