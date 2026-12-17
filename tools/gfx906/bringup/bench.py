#!/usr/bin/env python3
"""bench.py: one engine load, several measured rounds (pp/tg/depth). GPU — only with card free."""
import json, os, subprocess, sys, time
HERE = '/home/cotg/scream-work/bringup'
sys.path.insert(0, HERE)
from drive import Tok, parse

prof = json.load(open(os.environ.get('BENCH_PROFILE', HERE + '/profile-bringup.json')))
tok = Tok(HERE + '/prep/vocab.json')
env = dict(os.environ); env.update(prof.get('env', {}))
env['LD_LIBRARY_PATH'] = ':'.join(prof.get('lib_dirs', []) + [env.get('LD_LIBRARY_PATH', '')])
argv = [prof['exe'], '--serve'] + prof['args']
os.makedirs(HERE + '/logs', exist_ok=True)
log = open(os.environ.get('BENCH_LOG', HERE + '/logs/bench-engine.log'), 'a')
p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=prof.get('cwd'), env=env)

def readline():
    while True:
        l = p.stdout.readline()
        if not l: raise RuntimeError('engine died; see logs/bench-engine.log')
        try: return parse(l.rstrip('\n'))
        except ValueError: continue

def wait_ready(timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        k, v = readline()
        if k == 'READY':
            print(f'READY {v}', flush=True); return
    raise TimeoutError('no READY')

def gen(ids, max_new):
    p.stdin.write('GEN %d %s\n' % (max_new, ','.join(map(str, ids)))); p.stdin.flush()
    out = []
    while True:
        k, v = readline()
        if k == 'T': out.append(v)
        elif k == 'DONE': return out, v
        elif k == 'ERR': raise RuntimeError('ERR ' + str(v))

def bench(name, text, max_new):
    ids = tok.encode(text)
    g, d = gen(ids, max_new)
    pp = d['prompt'] / (d['pp_ms'] / 1000.0) if d['pp_ms'] > 0 else float('inf')
    tg = d['gen'] / (d['dec_ms'] / 1000.0) if d['dec_ms'] > 0 else float('inf')
    print(f'{name}: prompt={d["prompt"]} pp={pp:.1f} tok/s | gen={d["gen"]} tg={tg:.1f} tok/s | reused={d["reused"]} finish={d["finish"]}', flush=True)
    ans = tok.decode(g[:40])
    print(f'  head: {ans[:160]}', flush=True)
    return d

try:
    wait_ready()
    # shallow prefill: ~3k tokens
    bench('pp_3k', 'The history of the telephone spans more than a century of incremental invention, standardization and regulation. ' * 160, 8)
    # shallow decode: long generation
    bench('tg_shallow', 'Write a detailed technical paragraph about how centrifugal water pumps work.', 512)
    # depth fill + decode at depth (reuses prefix if engine caches it)
    fill = 'One small sentence about rivers, rain and harbors. ' * 8000
    ids = tok.encode(fill)
    print(f'fill tokens={len(ids)}', flush=True)
    bench('depth_fill', fill, 4)
    bench('depth_decode', fill + ' In summary, what topics did the text mention?', 128)
finally:
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=30)
    except Exception:
        p.kill()
    print('BENCH-DONE', flush=True)
