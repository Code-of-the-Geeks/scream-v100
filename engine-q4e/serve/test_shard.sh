#!/bin/bash
# test_shard.sh [OUT]: the shard map (each card's heads, experts, FF rows and vocabulary), the card-count gate and the MoE gate
# (src/q4e_shard.hpp) checked on the CPU; no CUDA, no GPU. Default OUT: engine-q4e/build/test_shard
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/test_shard}
mkdir -p "$(dirname "$OUT")"
${CXX:-g++} -O2 -std=c++17 -Wall -Wextra -I"$D/src" -o "$OUT" "$D/serve/test_shard.cpp"
"$OUT"
