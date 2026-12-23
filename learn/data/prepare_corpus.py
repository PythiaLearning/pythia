"""Rebuild the base-3m training corpus and tokenizer from public-domain sources (NLTK data mirror on GitHub).
Writes corpus.txt, tokenizer.json and config.json in the current folder. Needs: pip install tokenizers"""
import glob, io, json, os, random, re, urllib.request, zipfile
from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers, decoders
S = 'nltk_data'
for name in ['gutenberg', 'webtext', 'europarl_raw', 'state_union', 'inaugural']:
    if not os.path.exists(f'{S}/{name}'):
        url = f'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{name}.zip'
        print('downloading', url); zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read())).extractall(S)
def rd(p):
    b = open(p, 'rb').read()
    try: return b.decode('utf8')
    except: return b.decode('latin1')
def paras(s):  # unwrap hard-wrapped text into paragraphs
    s = s.replace('\r', ''); return [re.sub(r'\s+', ' ', p).strip() for p in re.split(r'\n\s*\n', s) if len(p.strip()) > 20]
def euro(lang, cap):
    out = []; n = 0
    for p in sorted(glob.glob(f'{S}/europarl_raw/{lang}/*')):
        s = rd(p); s = re.sub(r' +([.,;:!?)%])', r'\1', s) if lang == 'english' else re.sub(r' +([.,)%])', r'\1', s)
        s = re.sub(r"([(]) +", r'\1', s); s = re.sub(r"(\w) ?(['’]) ?(\w)", r"\1\2\3", s)
        for l in s.split('\n'):
            l = l.strip()
            if len(l) > 40 and not l.startswith('<'): out.append(l); n += len(l)
        if n > cap: break
    return out
docs = []
for p in glob.glob(f'{S}/gutenberg/*.txt'): docs += paras(rd(p))[: (2500 if 'bible' in p else 100000)]
for d in ('state_union', 'inaugural'):
    for p in glob.glob(f'{S}/{d}/*.txt'): docs += paras(rd(p))
web = []
for p in glob.glob(f'{S}/webtext/*.txt'): web += [l.strip() for l in rd(p).split('\n') if len(l.strip()) > 15]
docs += web * 3
docs += euro('english', 9_000_000) + euro('french', 11_000_000)
random.seed(0); random.shuffle(docs)
txt = '\n\n'.join(docs); open('corpus.txt', 'w').write(txt); print(len(docs), 'docs', len(txt) / 1e6, 'MB')
L3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
t = Tokenizer(models.BPE(ignore_merges=True))
t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(L3), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
t.decoder = decoders.ByteLevel()
t.train_from_iterator([txt], trainers.BpeTrainer(vocab_size=4096, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['<|endoftext|>']))
t.save('tokenizer.json')
json.dump({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 4096, "hidden_size": 192, "intermediate_size": 512,
  "num_hidden_layers": 6, "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
  "hidden_act": "silu", "tie_word_embeddings": True, "max_position_embeddings": 512, "bos_token_id": 0, "eos_token_id": 0}, open('config.json', 'w'), indent=1)
ids = t.encode(txt[:2_000_000]).ids; print('chars/token', 2_000_000 / len(ids))
