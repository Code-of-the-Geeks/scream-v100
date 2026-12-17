#!/bin/bash
# smoke-check.sh — health-free sanity of strata-split-2 on the MI50: launch the engine with --serve (via drive.py + profile-bringup.json),
# one GEN with a 5-token prompt ("The capital of France is"), expect T lines + DONE + a decoded answer, then a 2nd GEN cancelled by STOP
# (expect DONE ... cancel). USES THE GPU — DO NOT RUN until Jasper frees the card.
#   FREE_CARD_CONFIRMED=1 ./smoke-check.sh        (or: env FREE-CARD-CONFIRMED=1 ./smoke-check.sh)
# Survives ssh close if started as: FREE_CARD_CONFIRMED=1 nohup setsid ./smoke-check.sh > logs/smoke.nohup 2>&1 &
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${FREE_CARD_CONFIRMED:-}" != 1 ] && [ "$(printenv FREE-CARD-CONFIRMED)" != 1 ]; then
  echo "GUARD: smoke-check.sh launches the engine on the MI50 (~25 GiB VRAM, ~14 GiB pinned RAM for the PLE table)."
  echo "GUARD: it MUST NOT run until Jasper frees the card (:8191 stopped). Then: FREE_CARD_CONFIRMED=1 $0"
  echo "GUARD: (FREE-CARD-CONFIRMED=1 is accepted too, via: env FREE-CARD-CONFIRMED=1 $0)"
  exit 2
fi
if ss -tlnH 2>/dev/null | grep -qE ':8191\s'; then echo "GUARD: :8191 is still listening (card busy). Refusing."; exit 2; fi
source "$HERE/run-bringup.sh" env
mkdir -p "$HERE/logs"; LOG=$HERE/logs/smoke.log
echo "smoke-check $(date -Is)  exe=$(python3 -c "import json;print(json.load(open('$HERE/profile-bringup.json'))['exe'])")" | tee "$LOG"
timeout 2400 python3 "$HERE/drive.py" --profile "$HERE/profile-bringup.json" --prompt "The capital of France is" --max-new 32 --stop-test 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
n_ids=$(grep -oP '^prompt ids \(\K[0-9]+' "$LOG"); ans=$(grep -c '^answer: ' "$LOG")
if [ "$rc" = 0 ] && [ "$n_ids" = 5 ] && grep -q '^DONE finish=' "$LOG" && grep -q '^stop-test: ok' "$LOG" && [ "$ans" = 1 ]; then
  echo "SMOKE PASS (5 prompt tokens, DONE + decoded answer, STOP -> cancel). Check the answer reads sensibly (expect 'Paris')." | tee -a "$LOG"
  grep -qi paris "$LOG" || echo "WARN: no 'Paris' in the answer: decode may be wrong even though the protocol is fine" | tee -a "$LOG"
  exit 0
fi
echo "SMOKE FAIL (rc=$rc prompt_ids=$n_ids). Engine stderr: $(python3 -c "import json;print(json.load(open('$HERE/profile-bringup.json'))['log'])")" | tee -a "$LOG"
exit 1
