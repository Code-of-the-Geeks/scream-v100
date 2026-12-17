#!/bin/bash
# run-bringup.sh — Task E bring-up launcher for strata-split-2 on ONE MI50 (gfx906, ROCm 6.3.4). USES THE GPU.
#   source run-bringup.sh env          only export the environment (no launch)
#   run-bringup.sh drive [drive.py args]   nohup: drive.py launches the engine, one GEN, prints answer + tok/s -> logs/server.log
#   run-bringup.sh serve                nohup: persistent engine on a FIFO (logs/server.in) -> stdout logs/server.out, stderr engine log
#   run-bringup.sh status | stop
# Every launch needs the free-card confirmation (Jasper's window: :8191 stopped):  FREE_CARD_CONFIRMED=1 (or: env FREE-CARD-CONFIRMED=1)
# nohup + setsid: survives ssh close. PID in logs/server.pid; stop with "run-bringup.sh stop".
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROFILE=${PROFILE:-$HERE/profile-bringup.json}
LOGS=$HERE/logs; mkdir -p "$LOGS"
PIDF=$LOGS/server.pid

# ---- environment (PORT_NOTES: ROCm 6.3.4 libs, never the Ubuntu libamdhip64.so.7 / /opt/rocm=6.2.0)
export ROCM_PATH=/opt/rocm-6.3.4
export HIP_PATH=$ROCM_PATH
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HIP_VISIBLE_DEVICES=0            # one MI50: both logical cards map to device 0 (gfx906_compat.h)
export FNX_PEER=0 FNX_PF_RCCL=0         # no peer path on one device (the engine forces this anyway when cards share a device)
export FNX_SELFTEST=${FNX_SELFTEST:-0}  # gfx906 build: 0 skips the kernel self-test; FNX_SELFTEST=1 runs it (recommended once)
export FNX_PLE_RAM=1 FNX_PF_ROWS=2048
# the rest of the profile's env (FNX_ARENA=0, FNX_EXPERT_RAM_GIB=off, ...) — the explicit exports above win
eval "$(python3 - "$PROFILE" <<'EOF'
import json, shlex, sys, os
p = json.load(open(sys.argv[1]))
for k, v in p.get('env', {}).items():
    if k not in os.environ: print(f'export {k}={shlex.quote(str(v))}')
EOF
)"
[ "${1:-}" = env ] && return 0 2>/dev/null

confirm_free_card() {
  if [ "${FREE_CARD_CONFIRMED:-}" != 1 ] && [ "$(printenv FREE-CARD-CONFIRMED)" != 1 ]; then
    echo "REFUSED: this launches the engine on the MI50. Only after Jasper frees the card (:8191 stopped):"
    echo "         FREE_CARD_CONFIRMED=1 $0 $*    (or: env FREE-CARD-CONFIRMED=1 $0 $*)"; exit 2
  fi
  if ss -tlnH 2>/dev/null | grep -qE ':8191\s'; then
    echo "REFUSED: something still listens on :8191 (llama-server qwen4 = card busy, ~30 GiB VRAM). Free-card rule."; exit 2
  fi
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "REFUSED: already running (pid $(cat "$PIDF"))"; exit 2; fi
  local exe; exe=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['exe'])" "$PROFILE")
  [ -x "$exe" ] || { echo "REFUSED: engine binary missing: $exe"; exit 2; }
  if ldd "$exe" | grep -q 'libamdhip64.so.7'; then echo "REFUSED: $exe resolves the Ubuntu libamdhip64.so.7 (needs ROCm 6.3.4)"; exit 2; fi
}

case "${1:-}" in
  drive)
    shift; confirm_free_card drive "$@"
    nohup setsid python3 "$HERE/drive.py" --profile "$PROFILE" "$@" > "$LOGS/server.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"; echo "started drive.py pid $(cat "$PIDF"); tail -f $LOGS/server.log  (engine stderr: see 'log' in $PROFILE)";;
  serve)
    confirm_free_card serve
    read -r -a CMD < <(python3 -c "import json,sys,shlex;p=json.load(open(sys.argv[1]));print(' '.join(shlex.quote(x) for x in [p['exe'],'--serve']+p['args']))" "$PROFILE")
    ELOG=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['log'])" "$PROFILE"); mkdir -p "$(dirname "$ELOG")"
    CWD=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('cwd','.'))" "$PROFILE")
    rm -f "$LOGS/server.in"; mkfifo "$LOGS/server.in"
    # the FIFO's writer end is held open by a sleeper, so the engine's stdin never sees EOF between requests
    nohup setsid bash -c "exec 3<>'$LOGS/server.in'; cd '$CWD' && exec ${CMD[*]} <&3 >'$LOGS/server.out' 2>>'$ELOG'" > "$LOGS/server.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "engine pid $(cat "$PIDF"); wait for 'READY' in $LOGS/server.out (load takes minutes), then e.g.:"
    echo "  echo 'GEN 32 760,6511,314,9338,369' > $LOGS/server.in; tail -f $LOGS/server.out     # QUIT: echo QUIT > $LOGS/server.in";;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "running pid $(cat "$PIDF")"; else echo "not running"; fi
    tail -n 5 "$LOGS/server.log" "$LOGS/server.out" 2>/dev/null;;
  stop)
    [ -p "$LOGS/server.in" ] && timeout 2 bash -c "echo QUIT > '$LOGS/server.in'" 2>/dev/null
    sleep 3; [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null; rm -f "$PIDF"; echo stopped;;
  *) sed -n '2,8p' "$0"; exit 1;;
esac
