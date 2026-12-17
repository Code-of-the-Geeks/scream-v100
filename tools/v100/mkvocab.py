#!/usr/bin/env python3
"""mkvocab.py <model.gguf> <out vocab.json>: the GGUF's own BPE tokens/merges/types for drive.py's pure-Python tokenizer (needs gguf-py)."""
import json, sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
v = {k: r.fields['tokenizer.ggml.' + k].contents() for k in ('tokens', 'merges', 'token_type')}
json.dump(v, open(sys.argv[2], 'w'))
print(len(v['tokens']), 'tokens', len(v['merges']), 'merges')
