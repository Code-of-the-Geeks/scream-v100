#!/bin/bash
# test_topo.sh [OUT]: the exchange's topology and card-order rules (src/q4e_topo.hpp) checked on the CPU; no CUDA, no GPU.
# Default OUT: engine-q4e/build/test_topo
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/test_topo}
mkdir -p "$(dirname "$OUT")"
${CXX:-g++} -O2 -std=c++17 -Wall -Wextra -I"$D/src" -o "$OUT" "$D/serve/test_topo.cpp"
"$OUT"
