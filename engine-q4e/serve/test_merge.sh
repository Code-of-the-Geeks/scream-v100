#!/bin/bash
# test_merge.sh [OUT]: the host's draft merge (draft and probability), Q4E_XT's summary, the graphs' topology stamp and the exchange's
# captured arguments (src/q4e_topo.hpp) checked on the CPU; no CUDA, no GPU. -O3 and no -march, as the engine's host code
# (build.sh). Default OUT: engine-q4e/build/test_merge
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/test_merge}
mkdir -p "$(dirname "$OUT")"
${CXX:-g++} -O3 -std=c++17 -Wall -Wextra -I"$D/src" -o "$OUT" "$D/serve/test_merge.cpp"
"$OUT"
