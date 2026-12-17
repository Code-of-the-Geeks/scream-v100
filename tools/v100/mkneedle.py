#!/usr/bin/env python3
"""mkneedle.py <target tokens> <out needle.json>: the gfx906 Task I pattern (PORT_NOTES I) — a haystack of DISTINCT text (the repo's
docs, then man pages), three needles at ~5 %, ~48 %, ~88 % depth and one look-alike decoy, three questions with the expected
answer substrings. Tokens counted with drive.py's tokenizer (the GGUF's own BPE)."""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drive import Tok
target, out = int(sys.argv[1]), sys.argv[2]
tok = Tok(os.environ.get('FNX_VOCAB', '/home/cotg/v100-work/prep/vocab.json'))
R = os.path.dirname(os.path.dirname(HERE))
srcs = sorted(glob.glob(R + '/docs/*.md')) + sorted(glob.glob(R + '/docs/gfx906/*.md'))
chunks = [open(f, errors='replace').read() for f in srcs]
for page in ('bash', 'gcc', 'rsync', 'ssh', 'tar', 'find', 'grep', 'sed', 'awk', 'systemd.exec', 'ip', 'tmux', 'git-rebase', 'curl', 'nvidia-smi'):
    t = subprocess.run(['man', '-P', 'cat', page], capture_output=True, text=True, env=dict(os.environ, MANWIDTH='100')).stdout
    if t: chunks.append(t)
paras = [p for c in chunks for p in c.split('\n\n') if p.strip()]
needles = [
    (0.05, 'Note for the night shift: the vault code of the east archive is AMBER-HERON-7319, written on the blue card.'),
    (0.48, 'Maintenance log: the spare impeller for pump station Kestrel was moved to locker 46 on the third floor.'),
    (0.88, 'Final memo: the quarterly offsite will be held in the town of Vellmar, at the old mill, on a Thursday.'),
]
decoy = (0.30, 'Draft (superseded, do not use): the vault code of the west archive was AMBER-HARBOR-1188.')
qs = [{'q': 'What is the vault code of the east archive?', 'a': ['AMBER-HERON-7319']},
      {'q': 'Which locker holds the spare impeller for pump station Kestrel?', 'a': ['46']},
      {'q': 'In which town will the quarterly offsite be held?', 'a': ['Vellmar']}]
# take paragraphs until the target (with 4 % room for the question and chat tokens), counting tokens per paragraph
body, n = [], 0
budget = int(target * 0.96)
i = 0
while n < budget:
    p = paras[i % len(paras)]
    if i >= len(paras): p = f'[{i // len(paras)}] ' + p   # second pass only if the sources run out (marked, still mostly distinct)
    k = len(tok.encode(p + '\n\n'))
    if n + k > budget: break
    body.append(p); n += k; i += 1
for frac, s in sorted(needles + [decoy], reverse=True):
    body.insert(int(len(body) * frac), s)
hay = '\n\n'.join(body)
ntok = len(tok.encode(hay))
json.dump({'haystack': hay, 'tokens': ntok, 'questions': qs, 'sources': len(chunks)}, open(out, 'w'))
print(f'haystack {ntok} tokens, {len(body)} paragraphs from {len(chunks)} sources (unique paragraphs used: {min(i, len(paras))}/{len(paras)})')
