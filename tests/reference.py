"""Builds small models with real Hugging Face architectures and checks the Rust engine
against PyTorch: loss, every gradient (full and LoRA), and greedy generation."""
import json, os, subprocess, sys, glob, torch, numpy as np
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM, Gemma3TextConfig, Gemma3ForCausalLM
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from peft import LoraConfig, get_peft_model
torch.manual_seed(0); BIN = os.path.abspath('../target/release/pythia'); W = '/tmp/pyt_ref'; os.makedirs(W, exist_ok=True)
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/emma.txt')).read()[:300000]

def tokenizer(path, vocab=512):
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.train_from_iterator([text], trainers.BpeTrainer(vocab_size=vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['<|endoftext|>']))
    t.save(path)

CASES = {
  'llama_gqa_tied': lambda: LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True, rms_norm_eps=1e-5, max_position_embeddings=256)),
  'llama_bias_l3rope': lambda: LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, head_dim=24, attention_bias=True, tie_word_embeddings=False, rope_theta=500000.0,
        rope_scaling={'rope_type':'llama3','factor':8.0,'low_freq_factor':1.0,'high_freq_factor':4.0,'original_max_position_embeddings':16}, max_position_embeddings=256)),
  'qwen2_mqa': lambda: Qwen2ForCausalLM(Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, tie_word_embeddings=False, rope_theta=1000000.0, max_position_embeddings=256)),
  'qwen3_gqa': lambda: Qwen3ForCausalLM(Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=144, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=24, tie_word_embeddings=True, rope_theta=1000000.0, max_position_embeddings=256)),
  # every third layer sees everything, the others the last 7 tokens; a query scale that is not the head size, as in the 27B
  'gemma3_window': lambda: Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=512, hidden_size=64, intermediate_size=144, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=24, sliding_window=7, query_pre_attn_scalar=16, max_position_embeddings=256,
        layer_types=['sliding_attention', 'sliding_attention', 'full_attention', 'sliding_attention'], rope_parameters={'full_attention': {'rope_type': 'linear', 'factor': 8.0, 'rope_theta': 1000000.0}, 'sliding_attention': {'rope_type': 'default', 'rope_theta': 10000.0}}, attn_implementation='eager')),
}
ONLY = sys.argv[1:]
TG = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
def rel(a, b): return float((a - b).abs().max() / (b.abs().max() + 1e-12))
def run(*a): return subprocess.run([BIN, *a], capture_output=True, text=True, check=True).stdout
fails = 0
def check(name, err, tol):
    global fails; ok = err < tol; fails += (not ok); print(f'  {"ok " if ok else "FAIL"} {name:<44} max rel err {err:.2e}')

for cname, mk in CASES.items():
    if ONLY and cname not in ONLY: continue
    print(cname); d = f'{W}/{cname}'; os.makedirs(d, exist_ok=True)
    m = mk().float(); g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_((0 if 'gemma' in cname else 1) + 0.1 * torch.randn(p.shape, generator=g) if 'norm' in n else (0.1 if 'bias' in n else 0.08) * torch.randn(p.shape, generator=g))
    m.save_pretrained(d, safe_serialization=True); tokenizer(f'{d}/tokenizer.json')
    B, T = 2, 24; ids = torch.randint(0, 512, (B, T), generator=g); tgt = torch.randint(0, 512, (B, T), generator=g); tgt[0, :3] = -1; tgt[1, 10] = -1
    json.dump({'ids': ids.flatten().tolist(), 'tgt': tgt.flatten().tolist(), 'b': B, 't': T}, open(f'{d}/batch.json', 'w'))
    # full fine-tune gradients
    m.zero_grad(); loss = torch.nn.functional.cross_entropy(m(ids).logits.reshape(-1, 512), tgt.reshape(-1), ignore_index=-1); loss.backward()
    GPU = os.environ.get('PYTHIA_DEVICE') == 'gpu'
    r = json.loads(run('dbg-loss', d, '--ids', f'{d}/batch.json', *([] if GPU else ['--full']), '--grads', f'{d}/g_full.safetensors'))
    check('loss (fwd+bwd pass)', abs(r['loss'] - loss.item()) / loss.item(), 1e-5); check('loss (fwd-only pass)', abs(r['loss_fwd'] - loss.item()) / loss.item(), 1e-5)
    if not GPU:
        gr = load_file(f'{d}/g_full.safetensors'); worst = max(((rel(gr[n], p.grad), n) for n, p in m.named_parameters()), key=lambda x: x[0])
        check(f'all {len(gr)} full-FT gradients (worst {worst[1].split(".")[-2]})', worst[0], 1e-3)
    # greedy generation
    prompt = ids[0, :6]
    ref = m.generate(prompt[None], max_new_tokens=20, do_sample=False, min_new_tokens=20, pad_token_id=0)[0, 6:].tolist()
    ours = [int(x) for x in run('dbg-gen', d, '--ids', ','.join(map(str, prompt.tolist())), '--n', '20').strip().split(',')]
    check('greedy generation, 20 tokens (KV cache)', 0.0 if ours == ref else 1.0, 0.5)
    # LoRA through PEFT
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=TG, lora_dropout=0.0))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if 'lora_B' in n: p.copy_(0.05 * torch.randn(p.shape, generator=g))
    pm.save_pretrained(f'{d}/adapter'); pm.zero_grad()
    loss = torch.nn.functional.cross_entropy(pm(ids).logits.reshape(-1, 512), tgt.reshape(-1), ignore_index=-1); loss.backward()
    r = json.loads(run('dbg-loss', d, '--adapter', f'{d}/adapter', '--ids', f'{d}/batch.json', '--grads', f'{d}/g_lora.safetensors'))
    check('loss with a PEFT adapter loaded', abs(r['loss'] - loss.item()) / loss.item(), 1e-5)
    gr = load_file(f'{d}/g_lora.safetensors'); errs = []
    for n, p in pm.named_parameters():
        if 'lora_' in n: errs.append(rel(gr[n.replace('base_model.model.', '').replace('.default', '')], p.grad))
    check(f'all {len(errs)} LoRA gradients', max(errs), 1e-3)
    ref = pm.generate(input_ids=prompt[None], max_new_tokens=20, do_sample=False, min_new_tokens=20, pad_token_id=0)[0, 6:].tolist()
    ours = [int(x) for x in run('dbg-gen', d, '--adapter', f'{d}/adapter', '--ids', ','.join(map(str, prompt.tolist())), '--n', '20').strip().split(',')]
    check('greedy generation with adapter', 0.0 if ours == ref else 1.0, 0.5)
print('ALL PASSED' if fails == 0 else f'{fails} FAILED'); sys.exit(1 if fails else 0)
