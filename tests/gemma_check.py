"""Gemma 3 end to end with its real tokenizer and chat template (pass a folder holding Gemma 3's
tokenizer.json and tokenizer_config.json): a small random model saved the way Google ships the sizes
that read images, against Transformers, then exported and run in llama.cpp."""
import json, os, subprocess, sys, torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig, GemmaTokenizerFast
from transformers.utils.chat_template_utils import render_jinja_template
BIN = os.path.abspath('../target/release/pythia'); LC = '/tmp/llama.cpp/build/bin'; T = sys.argv[1]; D = '/tmp/pyt_gemma'; os.makedirs(D, exist_ok=True)
fails = 0
def check(n, ok, x=''):
    global fails; fails += not ok; print('ok  ' if ok else 'FAIL', n, '' if ok else x)
def run(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True)
    if r.returncode: print(r.stderr.decode()[-600:])
    return r.stdout.decode('utf-8', 'replace')
torch.manual_seed(0)
# the fields as in Google's own config: the older rope names, most defaults left out, the text model under a prefix
text = dict(model_type='gemma3_text', vocab_size=262144, hidden_size=64, intermediate_size=128, num_hidden_layers=7, num_attention_heads=4, num_key_value_heads=2, head_dim=32, query_pre_attn_scalar=32, sliding_window=16, rope_scaling={'factor': 8.0, 'rope_type': 'linear'}, max_position_embeddings=512)
m = Gemma3ForCausalLM(Gemma3TextConfig(**{k: v for k, v in text.items() if k != 'model_type'}, attn_implementation='eager')).float(); g = torch.Generator().manual_seed(2)
with torch.no_grad():
    for n, p in m.named_parameters(): p.copy_((0.1 if 'norm' in n else 0.03 if 'embed' in n else 0.12) * torch.randn(p.shape, generator=g))
json.dump({'architectures': ['Gemma3ForConditionalGeneration'], 'model_type': 'gemma3', 'eos_token_id': [1, 106], 'text_config': text, 'vision_config': {'model_type': 'siglip_vision_model'}}, open(f'{D}/config.json', 'w'))
save_file({'language_model.' + n: p.detach().clone().contiguous() for n, p in m.named_parameters()} | {'vision_tower.dummy': torch.zeros(3)}, f'{D}/model.safetensors')
for f in ('tokenizer.json', 'tokenizer_config.json'): subprocess.run(['cp', f'{T}/{f}', D])
ids = torch.randint(300, 200000, (2, 48), generator=g); tgt = torch.randint(300, 200000, (2, 48), generator=g)
json.dump({'ids': ids.flatten().tolist(), 'tgt': tgt.flatten().tolist(), 'b': 2, 't': 48}, open(f'{D}/batch.json', 'w'))
loss = lambda m: torch.nn.functional.cross_entropy(m(ids).logits.reshape(-1, 262144), tgt.reshape(-1)).item()
ref = loss(m); r = json.loads(run(BIN, 'dbg-loss', D, '--ids', f'{D}/batch.json'))
check('a Gemma 3 with vision loads, and its text model gives the loss of Transformers', abs(r['loss_fwd'] - ref) / ref < 1e-5, (r, ref))
gen = m.generate(ids[:1, :30], max_new_tokens=30, do_sample=False, min_new_tokens=30, pad_token_id=0)[0, 30:].tolist(); lst = ','.join(map(str, ids[0, :30].tolist()))
check('greedy generation past the window', [int(x) for x in run(BIN, 'dbg-gen', D, '--ids', lst, '--n', '30').strip().split(',')] == gen)
# back to Hugging Face
run(BIN, 'export', D, '--merged', f'{D}/merged'); b = AutoModelForCausalLM.from_pretrained(f'{D}/merged', dtype=torch.float32, attn_implementation='eager'); cfg = b.config
check('the merged export opens in Transformers with the same loss', type(b).__name__ == 'Gemma3ForCausalLM' and abs(loss(b) - ref) / ref < 1e-3 and cfg.sliding_window == 16 and cfg.layer_types == m.config.layer_types and cfg.eos_token_id == [1, 106], (loss(b), ref, cfg))
# chat template
tc = json.load(open(f'{T}/tokenizer_config.json')); msgs = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': ' gm, ça va ? '}, {'role': 'assistant', 'content': 'gm!'}, {'role': 'user', 'content': 'Two lines\nplease'}, {'role': 'assistant', 'content': 'One.\n\nTwo.'}]
json.dump(msgs, open(f'{D}/m.json', 'w')); open(f'{D}/t.jinja', 'w').write(tc['chat_template'])
for add in (False, True):
    want = render_jinja_template([msgs[:4] if add else msgs], chat_template=tc['chat_template'], add_generation_prompt=add, bos_token='<bos>', eos_token='<end_of_turn>')[0][0]
    json.dump(msgs[:4] if add else msgs, open(f'{D}/m.json', 'w')); check(f'chat template, {"open" if add else "whole"} conversation', run(BIN, 'dbg-chat', '--template', f'{D}/t.jinja', '--messages', f'{D}/m.json', '--bos', '<bos>', '--eos', '<end_of_turn>', *(['--add-gen'] if add else [])) == want)
json.dump(msgs, open(f'{D}/m.json', 'w')); e = json.loads(run(BIN, 'dbg-chat-encode', D, '--messages', f'{D}/m.json')); tk = GemmaTokenizerFast.from_pretrained(D)
learned = tk.decode([i for i, k in zip(e['ids'], e['mask']) if k]); check('training looks at the replies only', learned.replace(' ', '') == 'gm!<end_of_turn>One.\n\nTwo.<end_of_turn>'.replace(' ', ''), repr(learned))
# llama.cpp
texts = ['The weather in Paris', "Hello world! I'm here: 1234567, l'hôtel — très cher ?\n\nNew line   spaces 🚀 你好", '<start_of_turn>user\nhi<end_of_turn>\n']; json.dump(texts, open(f'{D}/x.json', 'w')); ours = json.loads(run(BIN, 'dbg-tok', f'{D}/tokenizer.json', f'{D}/x.json'))
for f in ('f32', 'q8', 'q4'):
    p = f'{D}/{f}.gguf'; run(BIN, 'export', D, '--gguf', p, '--weights', f); print(f'     {f}: {os.path.getsize(p) / 1e6:.0f} MB')
    if f != 'f32': check(f'{f} GGUF runs in llama.cpp', len(run(f'{LC}/llama-simple', '-m', p, '-n', '8', texts[0])) > len(texts[0])); continue
    for t, o in zip(texts, ours):
        l = run(f'{LC}/llama-tokenize', '-m', p, '-p', t, '--ids', '--log-disable', '--no-bos').strip().splitlines(); l = json.loads(l[-1]) if l else None; check(f'llama.cpp cuts {t[:18]!r} the same way', l == o['ids'], f'\n   {l}\n   {o["ids"]}')
    a = run(f'{LC}/llama-simple', '-m', p, '-n', '40', texts[0]).strip(); b = run(BIN, 'generate', D, '--prompt', texts[0], '--max', '40', '--temp', '0', '--repeat', '1').strip()
    check('greedy text, same as llama.cpp', len(b) > 60 and (a.startswith(b) or b.startswith(a) or a[5:] in b), f'\n   llama.cpp {a[:300]!r}\n   pythia    {b[:300]!r}')
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
