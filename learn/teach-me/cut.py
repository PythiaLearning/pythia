"""Cut a small model down to the size of a web page, for the Teach Me game: the first layers of SmolLM2 135M,
and the part of its vocabulary that everyday English needs. Needs numpy, safetensors, tokenizers.
    python cut.py <model folder> <out folder> <layers> <words.txt>"""
import json, os, sys
import numpy as np
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer
src, out, layers, words = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True)
def tensors(path):  # bfloat16 is not a numpy type: widen it by hand
    try: return load_file(path)
    except Exception:
        b = open(path, 'rb').read(); n = int.from_bytes(b[:8], 'little'); h = json.loads(b[8:8 + n]); r = {}
        for k, v in h.items():
            if k == '__metadata__': continue
            a, z = v['data_offsets']; raw = b[8 + n + a:8 + n + z]
            r[k] = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(v['shape']) if v['dtype'] == 'BF16' else np.frombuffer(raw, {'F32': np.float32, 'F16': np.float16}[v['dtype']]).astype(np.float32).reshape(v['shape'])
        return r
W = tensors(f'{src}/model.safetensors'); C = json.load(open(f'{src}/config.json')); T = json.load(open(f'{src}/tokenizer.json'))
tok = Tokenizer.from_file(f'{src}/tokenizer.json'); vocab = T['model']['vocab']; name = {i: t for t, i in vocab.items()}
keep = {0} | {i for t, i in vocab.items() if len(t) == 1}
for line in open(words):
    w = line.strip()
    for s in (w, ' ' + w, ' ' + w.capitalize(), w.capitalize()): keep |= set(tok.encode(s).ids)
# every kept piece must be reachable: keep the pieces its merges go through
made = {}
for m in T['model']['merges']:
    a, b = m if isinstance(m, list) else m.split(' ')
    made.setdefault(a + b, (a, b))
todo = [name[i] for i in keep if i in name]
while todo:
    t = todo.pop()
    for p in made.get(t, ()):
        if vocab[p] not in keep: keep.add(vocab[p]); todo.append(p)
ids = sorted(keep); new = {o: n for n, o in enumerate(ids)}; have = {name[i] for i in ids if i in name}
T['model']['vocab'] = {name[i]: new[i] for i in ids if i in name}
T['model']['merges'] = [m for m in T['model']['merges'] if (lambda a, b: a in have and b in have and a + b in have)(*(m if isinstance(m, list) else m.split(' ')))]
T['added_tokens'] = [dict(t, id=new[t['id']]) for t in T['added_tokens'] if t['id'] in new]
json.dump(T, open(f'{out}/tokenizer.json', 'w'), ensure_ascii=False)
C.update(num_hidden_layers=layers, vocab_size=len(ids), bos_token_id=0, eos_token_id=0, tie_word_embeddings=True, torch_dtype='float16')
json.dump(C, open(f'{out}/config.json', 'w'), indent=1)
R = {}
for k, v in W.items():
    if k.startswith('model.layers.') and int(k.split('.')[2]) >= layers or k == 'lm_head.weight': continue
    R[k] = np.ascontiguousarray((v[ids] if k == 'model.embed_tokens.weight' else v).astype(np.float16))
save_file(R, f'{out}/model.safetensors', {'format': 'pt'})
print(f'{layers} layers, {len(ids)} tokens, {sum(v.size for v in R.values()) / 1e6:.1f}M weights')
