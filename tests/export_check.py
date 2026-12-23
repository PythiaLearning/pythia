"""Train with the CLI, then load every output with the Hugging Face libraries."""
import json, os, subprocess, sys, torch, shutil
from transformers import AutoModelForCausalLM
from peft import PeftModel
BIN = os.path.abspath('../target/release/pythia'); W = '/tmp/pyt_ref'; D = f'{W}/llama_gqa_tied'; Q = f'{W}/qwen2_mqa'
open(f'{W}/train.txt', 'w').write(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/emma.txt')).read()[:60000])
def run(*a): r = subprocess.run([BIN, *a], capture_output=True, text=True); assert r.returncode == 0, r.stderr; return r.stdout + r.stderr
b = json.load(open(f'{D}/batch.json')); ids = torch.tensor(b['ids']).view(b['b'], b['t']); tgt = torch.tensor(b['tgt']).view(b['b'], b['t'])
def hf_loss(m): return torch.nn.functional.cross_entropy(m(ids).logits.reshape(-1, m.config.vocab_size), tgt.reshape(-1), ignore_index=-1).item()
def rust_loss(d, *extra): return json.loads(run('dbg-loss', d, '--ids', f'{D}/batch.json', *extra).splitlines()[0])['loss']
fails = 0
def check(name, a, bb, tol=1e-5):
    global fails; e = abs(a - bb) / abs(bb); ok = e < tol; fails += not ok; print(f'{"ok " if ok else "FAIL"} {name:<58} {a:.6f} vs {bb:.6f}')
for d in [D, Q]:
    tag = os.path.basename(d); out = f'{W}/run_{tag}'; shutil.rmtree(out, ignore_errors=True)
    log = run('train', d, f'{W}/train.txt', '--out', out, '--steps', '40', '--seq', '32', '--batch', '4', '--lr', '3e-3', '--eval-every', '20', '--lora', '8')
    print(log.strip().splitlines()[-1])
    base = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    pm = PeftModel.from_pretrained(base, out)
    check(f'{tag}: Pythia adapter loaded by PEFT, same loss', rust_loss(d, '--adapter', out), hf_loss(pm))
    run('export', d, '--adapter', out, '--merged', f'{out}_merged', '--f32')
    mm = AutoModelForCausalLM.from_pretrained(f'{out}_merged', dtype=torch.float32)
    check(f'{tag}: merged export loaded by transformers', hf_loss(mm), hf_loss(pm))
    # full fine-tune -> plain HF checkpoint
    fo = f'{W}/full_{tag}'; shutil.rmtree(fo, ignore_errors=True)
    run('train', d, f'{W}/train.txt', '--out', fo, '--full', '--steps', '10', '--seq', '32', '--lr', '1e-3', '--eval-every', '5')
    fm = AutoModelForCausalLM.from_pretrained(fo, dtype=torch.float32)
    check(f'{tag}: full fine-tune checkpoint loaded by transformers', hf_loss(fm), rust_loss(fo))
# from scratch: only config + tokenizer
sc = f'{W}/scratch_cfg'; os.makedirs(sc, exist_ok=True); shutil.copy(f'{D}/tokenizer.json', sc)
cfg = json.load(open(f'{D}/config.json')); json.dump(cfg, open(f'{sc}/config.json', 'w'))
so = f'{W}/scratch_out'; shutil.rmtree(so, ignore_errors=True)
print(run('train', sc, f'{W}/train.txt', '--scratch', '--out', so, '--steps', '30', '--seq', '32', '--lr', '3e-3', '--eval-every', '15').strip().splitlines()[-1])
check('scratch-trained model loaded by transformers', hf_loss(AutoModelForCausalLM.from_pretrained(so, dtype=torch.float32)), rust_loss(so))
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
