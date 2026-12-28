"""Mixture of experts, against Transformers and llama.cpp: logits of a small random Qwen3-MoE (read at once, word by word, and both), greedy
generation, the file written for llama.cpp, and the same model in 4 bits used straight from its GGUF file (block.rs, big.rs).
  python3 moe_check.py             LLAMA_CPP=folder of llama-quantize and llama-simple, for the last part"""
import json, os, shutil, subprocess, sys, torch, numpy as np
from safetensors.numpy import load_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM, Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
BIN = os.environ.get('PYTHIA', os.path.abspath('../target/release/pythia')); LC = os.environ.get('LLAMA_CPP', '/tmp/llama.cpp/build/bin'); W = '/tmp/pyt_moe'; os.makedirs(W, exist_ok=True); torch.manual_seed(0)
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/emma.txt')).read()[:300000]
def run(*a, **k): return subprocess.run([BIN, *a], capture_output=True, text=True, check=True, **k).stdout
fails = 0
def check(name, err, tol, unit='max rel err'):
    global fails; ok = err < tol; fails += (not ok); print(f'  {"ok " if ok else "FAIL"} {name:<58} {unit} {err:.2e}')
def logits(d, ids, read, *a, **k): run('dbg-logits', d, '--ids', ','.join(map(str, ids)), '--read', str(read), '--out', f'{W}/lg', *a, **k); return load_file(f'{W}/lg')['logits']
rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
base = dict(vocab_size=512, num_attention_heads=4, num_key_value_heads=2, rope_theta=1000000.0, max_position_embeddings=512, num_experts=16, num_experts_per_tok=4)
CASES = {
  'published shape': dict(base, hidden_size=64, intermediate_size=144, moe_intermediate_size=48, num_hidden_layers=3, head_dim=24, norm_topk_prob=True),
  'shares as they are, plain layers, tied': dict(base, hidden_size=64, intermediate_size=144, moe_intermediate_size=40, num_hidden_layers=4, head_dim=16, norm_topk_prob=False, mlp_only_layers=[1], decoder_sparse_step=1, tie_word_embeddings=True),
  'one layer in two, biases': dict(base, hidden_size=64, intermediate_size=144, moe_intermediate_size=40, num_hidden_layers=4, head_dim=16, norm_topk_prob=True, decoder_sparse_step=2, attention_bias=True),
  # rows of 256 and 512, the sizes the 4-bit formats of llama.cpp ask for
  'large enough for 4 bits': dict(base, hidden_size=512, intermediate_size=768, moe_intermediate_size=256, num_hidden_layers=4, num_attention_heads=8, head_dim=64, norm_topk_prob=True),
}
# Qwen 3.5 and 3.6: linear attention in three layers out of four, a gate on the others, an expert for every token
hybrid = dict(vocab_size=512, max_position_embeddings=512, num_experts=16, num_experts_per_tok=4, rope_parameters=dict(rope_type='default', rope_theta=1000000.0, partial_rotary_factor=0.25))
CASES |= {
  'linear attention, two heads to a key': dict(hybrid, hidden_size=64, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=40, shared_expert_intermediate_size=48),
  'linear attention large enough for 4 bits': dict(hybrid, hidden_size=512, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2, head_dim=64, linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=8, linear_num_value_heads=16, moe_intermediate_size=256, shared_expert_intermediate_size=256),
}
for name, c in CASES.items():
    hy = 'linear' in name; Config, LM = (Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM) if hy else (Qwen3MoeConfig, Qwen3MoeForCausalLM)
    print(name); d = f'{W}/{name.replace(",", "").replace(" ", "-")}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); m = LM(Config(**c)).float().eval(); g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in m.named_parameters(): p.copy_((0 if hy and 'linear_attn.norm' not in n else 1) + 0.1 * torch.randn(p.shape, generator=g) if 'norm' in n else torch.randn(p.shape, generator=g) if 'A_log' in n or 'dt_bias' in n or 'conv1d' in n else (0.5 if 'mlp.gate.' in n else 0.08 if c['hidden_size'] < 100 else 0.04) * torch.randn(p.shape, generator=g))
    m.save_pretrained(d, safe_serialization=True); t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.train_from_iterator([text], trainers.BpeTrainer(vocab_size=512, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['<|endoftext|>'])); t.save(f'{d}/tokenizer.json')
    ids = torch.randint(0, 512, (1, 60), generator=g); ref = m(ids).logits[0].detach().numpy(); i = ids[0].tolist(); tol = 1e-5
    # on the larger ones and through linear attention, 32-bit numbers are not enough for that: Transformers itself is 6e-5 away from what it says in 64 bits
    if hy or c['hidden_size'] > 100: ref = LM.from_pretrained(d, experts_implementation='eager').double().eval()(ids).logits[0].detach().numpy(); tol = 1e-4
    check('logits, word by word', rel(logits(d, i, 1), ref), tol); check('logits, 40 at once and then one by one', rel(logits(d, i, 40), ref[39:]), tol)
    want = m.generate(ids[:, :8], max_new_tokens=24, min_new_tokens=24, do_sample=False, pad_token_id=0)[0, 8:].tolist(); got = [int(x) for x in run('dbg-gen', d, '--ids', ','.join(map(str, i[:8])), '--n', '24').split(',')]; check('greedy generation, 24 tokens', float(want != got), 0.5, 'differs')
    if 'plain' in name or 'one layer' in name or hy: continue   # llama.cpp has no plain layers in this family, and the hybrid one is not written
    # the file for llama.cpp, read back
    b = f'{d}/gguf'; os.makedirs(b); run('export', d, '--gguf', f'{b}/model.gguf', '--f32'); [shutil.copy(f'{d}/{x}', b) for x in ('config.json', 'tokenizer.json')]; check('written as GGUF and read back', rel(logits(b, i, 40), logits(d, i, 40)), 1e-7)
    if c['hidden_size'] < 256 or not os.path.exists(f'{LC}/llama-quantize'): continue
    lcpp = lambda f: subprocess.run([f'{LC}/llama-simple', '-m', f, '-n', '24', 'Emma Woodhouse'], capture_output=True, text=True, errors='replace').stdout.strip()
    for q in ['Q4_K_M', 'Q4_K_S', 'Q6_K']:
        e = f'{d}/{q}'; os.makedirs(e); subprocess.run([f'{LC}/llama-quantize', f'{b}/model.gguf', f'{e}/model.gguf', q], capture_output=True, check=True); [shutil.copy(f'{d}/{x}', e) for x in ('config.json', 'tokenizer.json')]
        full = logits(e, i, 40); a = logits(e, i, 1, '--answer'); check(f'{q}: used in place, against the same weights in full', float(np.sqrt(((a[39:] - full) ** 2).mean()) / full.std()), 0.12, 'rms / spread')
        for k in (7, 40, 60): check(f'{q}: {k} at once, the same bits as word by word', float(not np.array_equal(logits(e, i, k, '--answer'), a[k - 1:])), 0.5, 'differs')
        for kind in ('Plain', 'Avx2', 'Vnni', 'Avx512'): check(f'{q}: the same bits on {kind}', float(not np.array_equal(logits(e, i, 40, '--answer', env=dict(os.environ, PYTHIA_KIND=kind)), a[39:])), 0.5, 'differs')
        print('      llama.cpp', repr(lcpp(f'{e}/model.gguf')[:90])); print('      pythia   ', repr(run('generate', e, '--prompt', 'Emma Woodhouse', '--max', '24', '--temp', '0', '--repeat', '1').strip()[:90]))
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
