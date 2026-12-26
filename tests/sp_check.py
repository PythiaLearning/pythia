"""SentencePiece-style tokenizers (spaces written as "▁", missing characters as bytes): the real Gemma 3
tokenizer when its file is given, and Llama 2 / Mistral layouts trained here. The Rust tokenizer must
produce the same ids and text as the Hugging Face `tokenizers` library."""
import json, os, random, subprocess, sys, time
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers, processors
H = os.path.dirname(os.path.abspath(__file__)); BIN = f'{H}/../target/release/pythia'; W = '/tmp/pyt_sp'; os.makedirs(W, exist_ok=True)
emma = open(f'{H}/data/emma.txt').read(); corpus = emma[:400000] + open(f'{H}/data/europarl_fr.txt').read()[:300000]
texts = ["Hello world! I'm here, you're there; DON'T panic.", "  leading spaces\tand\ttabs\n\nnew paragraph\r\nwindows line", "Numbers: 1234567 and 3.14159, 2026-12-22, $42.00",
  "Émilie a acheté 12 croissants à l'hôtel — très cher ! Ça va ?", "Emoji 🚀🔥🫠 and CJK 你好世界 and Ελληνικά and العربية and ꙮ and \U0001fae8", "<start_of_turn>user\nWhat's up?<end_of_turn>\n<start_of_turn>model\n", "<s>[INST] Hi there [/INST]</s><s> again",
  "trailing spaces   ", "", " ", "\n", "x" * 300, " " * 40 + "deep indent\n\n\n\n\n" + "\t" * 5 + "end", "e\u0301 (combining accent) vs é", "code: fn main() { println!(\"{}\", a+b); }", "▁ already ▁▁ there", "<0x41> literal byte token", emma[:20000]]
random.seed(3); pool = "ab cé\n\t 🚀▁你<>0xFF<bos><eos>.,'\"  "
texts += [''.join(random.choice(pool) for _ in range(random.randint(1, 60))) for _ in range(300)]
json.dump(texts, open(f'{W}/texts.json', 'w'))
def build(style):
    t = Tokenizer(models.BPE(byte_fallback=True, unk_token='<unk>', fuse_unk=True)); spec = ['<unk>', '<s>', '</s>'] + [f'<0x{b:02X}>' for b in range(256)]
    if style == 'llama2': t.normalizer = normalizers.Sequence([normalizers.Prepend('▁'), normalizers.Replace(' ', '▁')])
    else: t.pre_tokenizer = pre_tokenizers.Metaspace(replacement='▁', prepend_scheme=style.split('-')[1], split=style.endswith('-split'))
    t.decoder = decoders.Sequence([decoders.Replace('▁', ' '), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(' ', 1, 0)])
    t.train_from_iterator([l for l in corpus.split('\n')], trainers.BpeTrainer(vocab_size=3000, special_tokens=spec)); j = json.loads(t.to_str())
    j['added_tokens'] = [a for a in j['added_tokens'] if a['content'] in ('<unk>', '<s>', '</s>')]; p = f'{W}/{style}.json'; json.dump(j, open(p, 'w')); return Tokenizer.from_file(p), p
fails = 0; cases = [(s, *build(s)) for s in ['llama2', 'mistral-first', 'mistral-always', 'mistral-never', 'mistral-first-split']]
if len(sys.argv) > 1: cases.append(('gemma 3 (real)', Tokenizer.from_file(sys.argv[1]), sys.argv[1]))
for name, t, p in cases:
    t0 = time.time(); r = subprocess.run([BIN, 'dbg-tok', p, f'{W}/texts.json'], capture_output=True, text=True); dt = time.time() - t0
    if r.returncode: fails += 1; print('FAIL', name, r.stderr[-300:]); continue
    bad = 0
    for s, o in zip(texts, json.loads(r.stdout)):
        ref = t.encode(s, add_special_tokens=False).ids; dec = t.decode(ref, skip_special_tokens=False)
        if ref != o['ids'] or dec != o['dec']:
            bad += 1
            if bad < 4: print('  mismatch', name, repr(s[:50]), '\n   ref ', ref[:24], repr(dec[:50]), '\n   ours', o['ids'][:24], repr(o['dec'][:50]))
    fails += bad; print(f'{"ok  " if not bad else "FAIL"} {name}: {len(texts) - bad}/{len(texts)} texts identical, {dt:.1f} s with loading')
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
