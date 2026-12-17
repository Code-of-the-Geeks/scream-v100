#!/usr/bin/env python3
"""drive.py: talk to strata-split-2 --serve over Strata's stdio line protocol (engine-q4e/serve/test_protocol.py; sfnx.cpp done_line).
  engine -> INFO ..., READY <ctx> stop, then per GEN: [PP d t]* [RESUME n] (T <id>)* DONE <gen> <prompt> <pp_ms> <dec_ms> <finish> <acc> <off> <reused> | ERR ...
  us     -> GEN <max_new> [k=v ...] <id,id,...> | STOP | QUIT
Tokenizer: the GGUF's own byte-level BPE (prep/vocab.json from prep/mkvocab.py), pure Python. No GPU code here; the engine it launches is.
  drive.py --profile profile-bringup.json --prompt "What is 2+2?" --chat      (real engine; only after FREE-CARD-CONFIRMED)
  drive.py --cmd "mock/q4e-mock --serve --native none.gguf --max-context 4096" --ids 1,2,3     (CPU mock, dry run)
  drive.py --parse-test                                                        (offline parser check)"""
import argparse, json, os, queue, re, shlex, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
PRE = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:[^\r\n\w]|_)?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

class Tok:
    def __init__(self, path):
        v = json.load(open(path)); self.t = v['tokens']; self.id = {s: i for i, s in enumerate(self.t)}
        self.rank = {m: i for i, m in enumerate(v['merges'])}
        self.special = sorted((s for s, ty in zip(self.t, v['token_type']) if ty == 3), key=len, reverse=True)
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs: bs.append(b); cs.append(256 + n); n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}; self.u2b = {c: b for b, c in self.b2u.items()}
    def bpe(self, w):
        p = list(w)
        while len(p) > 1:
            r, i = min((self.rank.get(p[i] + ' ' + p[i + 1], 1 << 30), i) for i in range(len(p) - 1))
            if r == 1 << 30: break
            p[i:i + 2] = [p[i] + p[i + 1]]
        return [self.id[x] for x in p]
    def encode(self, text):
        out = []
        for part in re.split('(' + '|'.join(map(re.escape, self.special)) + ')', text):
            if part in self.id and part in self.special: out.append(self.id[part]); continue
            for w in PRE.findall(part): out += self.bpe(''.join(self.b2u[b] for b in w.encode()))
        return out
    def decode(self, ids):
        s = ''.join(self.t[i] for i in ids)   # special tokens are plain ASCII, which the byte map keeps as is
        return bytes(self.u2b.get(c, ord('?')) for c in s).decode('utf-8', 'replace')

def parse(line):
    """one engine line -> (kind, fields); raises on a line the protocol does not have"""
    f = line.split(); k = f[0] if f else ''
    if k == 'T': return 'T', int(f[1])
    if k == 'DONE':
        return 'DONE', dict(gen=int(f[1]), prompt=int(f[2]), pp_ms=float(f[3]), dec_ms=float(f[4]), finish=f[5], acc=int(f[6]), off=int(f[7]), reused=int(f[8]) if len(f) > 8 else 0)
    if k in ('INFO', 'READY', 'PP', 'RESUME', 'ERR'): return k, line
    raise ValueError('unexpected engine line: ' + line)

def parse_test():
    canned = ['INFO engine=sfnx version=0.2 spec=0 conversation_cache_mib=1000 logit_bias=1', 'READY 131072 stop', 'PP 5 5', 'RESUME 0',
              'T 9707', 'T 11', 'T 248046', 'DONE 3 5 41.2 30.0 stop 0 0 0']
    got = [parse(l) for l in canned]
    assert got[1] == ('READY', 'READY 131072 stop') and [g[1] for g in got if g[0] == 'T'] == [9707, 11, 248046]
    d = got[-1][1]; assert d['gen'] == 3 and d['prompt'] == 5 and d['finish'] == 'stop' and abs(d['dec_ms'] - 30.0) < 1e-9, d
    for bad in ('BOGUS 1', ''):
        try: parse(bad); raise AssertionError('accepted ' + repr(bad))
        except ValueError: pass
    print('parse-test: ok (INFO/READY/PP/RESUME/T/DONE parsed, unknown lines refused)')

def main():
    ap = argparse.ArgumentParser(); a = ap.add_argument
    a('--profile', default=os.path.join(HERE, 'profile-bringup.json')); a('--cmd'); a('--log')
    a('--prompt'); a('--ids'); a('--chat', action='store_true'); a('--max-new', type=int, default=64); a('--keys', default='')
    a('--vocab', default=os.environ.get('FNX_VOCAB', '/home/cotg/v100-work/prep/vocab.json')); a('--load-timeout', type=float, default=1800); a('--parse-test', action='store_true')
    a('--stop-test', action='store_true', help='after the answer: a 2nd GEN, STOP after its 2nd token, expect DONE ... cancel')
    o = ap.parse_args()
    if o.parse_test: return parse_test()
    tok = Tok(o.vocab) if (o.prompt is not None or os.path.exists(o.vocab)) else None
    if o.ids: ids = [int(x) for x in o.ids.split(',')]
    else:
        text = o.prompt or 'Hello'
        if o.chat: text = f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids = tok.encode(text)
    env, cwd = dict(os.environ), None
    if o.cmd: argv, log = shlex.split(o.cmd), o.log or os.path.join(HERE, 'logs', 'drive-mock.log')
    else:
        p = json.load(open(o.profile)); argv = [p['exe'], '--serve'] + p['args']; env.update(p.get('env', {}))
        env['LD_LIBRARY_PATH'] = ':'.join(p.get('lib_dirs', []) + [env.get('LD_LIBRARY_PATH', '')]); log = o.log or p['log']; cwd = p.get('cwd')
    os.makedirs(os.path.dirname(log), exist_ok=True)
    print(f'prompt ids ({len(ids)}): {",".join(map(str, ids[:32]))}{" ..." if len(ids) > 32 else ""}\nengine: {" ".join(argv)}\nlog: {log}', flush=True)
    with open(log, 'a') as err:
        e = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env, cwd=cwd)
    q = queue.Queue(); threading.Thread(target=lambda: [q.put(l.rstrip('\n')) for l in e.stdout] + [q.put(None)], daemon=True).start()
    def line(t):
        l = q.get(timeout=t)
        if l is None: raise SystemExit(f'engine ended (rc={e.wait()}); see {log}')
        return parse(l)
    t0 = time.time(); k, info = line(o.load_timeout); k2, ready = line(o.load_timeout)
    assert k == 'INFO' and k2 == 'READY', (info, ready); print(f'{info}\n{ready}  (loaded in {time.time() - t0:.1f} s)', flush=True)
    e.stdin.write(f'GEN {o.max_new}{" " + o.keys if o.keys else ""} {",".join(map(str, ids))}\n'); e.stdin.flush()
    out, rc = [], 1
    while True:
        k, v = line(600)
        if k == 'T': out.append(v)
        elif k == 'DONE':
            d = v; rc = 0; break
        elif k == 'ERR': print(v); break
        elif k in ('PP', 'RESUME'): print(v, flush=True)
    if o.stop_test and rc == 0:   # STOP while writing: the engine ends the reply early with finish=cancel
        e.stdin.write(f'GEN 200 {",".join(map(str, ids))}\n'); e.stdin.flush(); n = 0
        while True:
            k, v = line(600)
            if k == 'T':
                n += 1
                if n == 2: e.stdin.write('STOP\n'); e.stdin.flush()
            elif k in ('DONE', 'ERR'): break
        ok = k == 'DONE' and v['finish'] == 'cancel' and v['gen'] < 200   # 'stop' here: it ended (EOS) before the STOP landed
        print(f"stop-test: {'ok' if ok else 'FAILED'}: {v if k == 'ERR' else 'finish=%s gen=%d' % (v['finish'], v['gen'])}"); rc = rc or (0 if ok else 3)
    e.stdin.write('QUIT\n'); e.stdin.flush(); e.wait(timeout=60)
    print(f'tokens ({len(out)}): {",".join(map(str, out))}')
    if tok: print('answer:', repr(tok.decode(out)))
    rate = lambda n, ms: f'{n / ms * 1e3:.2f} tok/s' if ms > 0 else 'n/a (0 ms)'
    if rc == 0:
        print(f"DONE finish={d['finish']} gen={d['gen']} prompt={d['prompt']} drafts {d['acc']}/{d['off']}  "
              f"tg {rate(d['gen'], d['dec_ms'])} ({d['dec_ms']:.1f} ms)  pp {rate(d['prompt'], d['pp_ms'])} ({d['pp_ms']:.1f} ms)")
    return rc

if __name__ == '__main__': sys.exit(main())
