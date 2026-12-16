#!/bin/bash
# test_rd.sh [OUT]: the chunked reader's moves, HCSPLIT ownership, k_pf_add's card-order sum and the fold's words (src/q4e_topo.hpp)
# checked on the CPU; no CUDA, no GPU. Default OUT: engine-q4e/build/test_rd
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/test_rd}
mkdir -p "$(dirname "$OUT")"
${CXX:-g++} -O2 -std=c++17 -Wall -Wextra -I"$D/src" -o "$OUT" "$D/serve/test_rd.cpp"
"$OUT"
