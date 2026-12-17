#!/bin/bash
# envrun.sh <profile.json> [VAR=val ...] -- <cmd...>: run cmd with the profile's env (then the overrides), in the profile's cwd.
# $EXE and the PROFILE_ARGS array are set for the command line, e.g.
#   envrun.sh profile-v100.json FNX_P100_DMA=0 -- bash -c '"$EXE" --serve "${PROFILE_ARGS[@]}"'   (PROFILE_ARGS is exported as a string)
P=$(readlink -f "$1"); shift
eval "$(python3 - "$P" <<'PY'
import json, shlex, sys
p = json.load(open(sys.argv[1]))
for k, v in p.get('env', {}).items(): print(f'export {k}={shlex.quote(str(v))}')
print(f"cd {shlex.quote(p.get('cwd', '.'))}")
print('export PROFILE_ARGS=' + shlex.quote(' '.join(shlex.quote(a) for a in p['args'])))
print(f"export EXE={shlex.quote(p['exe'])}")
PY
)"
while [ $# -gt 0 ] && [ "$1" != -- ]; do export "$1"; shift; done; shift
exec "$@"
