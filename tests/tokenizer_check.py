"""Byte-level BPE tokenizers in the styles of GPT-2, Llama 3, Qwen2 and SmolLM, built with the
Hugging Face `tokenizers` library; the Rust tokenizer must produce identical ids and text."""
import json, os, subprocess, sys
from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers, decoders, normalizers, processors
BIN = os.path.abspath('../target/release/pythia'); W = '/tmp/pyt_tok'; os.makedirs(W, exist_ok=True)
corpus = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/emma.txt')).read()[:400000] + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/europarl_fr.txt')).read()[:300000]
L3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QW = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPEC = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
def build(style):
    t = Tokenizer(models.BPE(ignore_merges=(style == 'llama3')))
    bl = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    if style == 'gpt2': t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if style == 'llama3': t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(L3), 'isolated'), bl])
    if style == 'qwen2': t.normalizer = normalizers.NFC(); t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QW), 'isolated'), bl])
    if style == 'smollm': t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator([corpus], trainers.BpeTrainer(vocab_size=3000, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=SPEC))
    if style == 'llama3': t.post_processor = processors.TemplateProcessing(single='<|endoftext|> $A', special_tokens=[('<|endoftext|>', 0)])
    p = f'{W}/{style}.json'; t.save(p); return t, p
texts = ["Hello world! I'm here, you're there; DON'T panic.", "  leading spaces\tand\ttabs\n\nnew paragraph\r\nwindows line",
  "Numbers: 1234567 and 3.14159, 2026-12-22, $42.00", "Émilie a acheté 12 croissants à l'hôtel — très cher ! Ça va ?",
  "Emoji 🚀🔥 and CJK 你好世界 and Ελληνικά and العربية", "<|im_start|>user\nWhat's up?<|im_end|>\n<|im_start|>assistant\n",
  "trailing spaces   ", "x" * 300, "café café café", "e\u0301 (combining accent) vs é", "code: fn main() { println!(\"{}\", a+b); }", "<|endoftext|><|endoftext|>tight<|im_end|>"]
json.dump(texts, open(f'{W}/texts.json', 'w'))
fails = 0
for style in ['gpt2', 'llama3', 'qwen2', 'smollm']:
    t, p = build(style)
    ours = json.loads(subprocess.run([BIN, 'dbg-tok', p, f'{W}/texts.json'], capture_output=True, text=True, check=True).stdout)
    bad = 0
    for s, o in zip(texts, ours):
        ref = t.encode(s, add_special_tokens=False).ids
        if ref != o['ids']: bad += 1; print('  mismatch', style, repr(s[:40]), '\n   ref ', ref[:25], '\n   ours', o['ids'][:25])
        if t.decode(ref, skip_special_tokens=False) != o['dec']: bad += 1; print('  decode mismatch', style, repr(s[:40]), repr(o['dec'][:40]))
    fails += bad; print(f'{"ok " if not bad else "FAIL"} {style:<7} {len(texts)} texts encode+decode identical' if not bad else f'FAIL {style}')
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
