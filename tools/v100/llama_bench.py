#!/usr/bin/env python3
"""llama_bench.py <port>: the bench.py prompt set (pp_3k, pp_3k_b, tg_shallow x2, optional depth) against a llama-server
/completion endpoint; pp/tg from the server's own timings. LB_DEPTH=<fill repeats> adds depth_fill + depth_decode."""
import json, os, sys, urllib.request
port = sys.argv[1]
def call(prompt, n):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(
        {'prompt': prompt, 'n_predict': n, 'cache_prompt': False, 'temperature': 0, 'ignore_eos': False}).encode(),
        headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=3600))
def bench(name, prompt, n):
    r = call(prompt, n); t = r['timings']
    extra = f" drafts {t.get('draft_n_accepted', '?')}/{t.get('draft_n', '?')}" if 'draft_n' in t else ''
    print(f"{name}: prompt={t['prompt_n']} pp={t['prompt_per_second']:.1f} tok/s | gen={t['predicted_n']} tg={t['predicted_per_second']:.1f} tok/s{extra}", flush=True)
    print(f"  head: {r['content'][:160]!r}", flush=True)
bench('smoke', 'The capital of France is', 16)
bench('pp_3k', 'The history of the telephone spans more than a century of incremental invention, standardization and regulation. ' * 160, 8)
bench('pp_3k_b', 'Railway signalling evolved from hand flags to interlocking towers, track circuits and finally radio-based train control. ' * 150, 8)
bench('tg_shallow', 'Write a detailed technical paragraph about how centrifugal water pumps work.', 512)
bench('tg_shallow_2', 'Explain step by step how a refrigerator moves heat out of its interior.', 512)
if os.environ.get('LB_DEPTH'):
    fill = 'One small sentence about rivers, rain and harbors. ' * int(os.environ['LB_DEPTH'])
    bench('depth_fill', fill, 4)
    bench('depth_decode', fill + ' In summary, what topics did the text mention?', 128)
