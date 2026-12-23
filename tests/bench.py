"""LoRA training throughput, SmolLM2-135M architecture, same CPU, same batch: PyTorch+PEFT vs Pythia."""
import json, os, subprocess, sys, time, resource, torch
t_import = time.time()
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model
W = '/tmp/pyt_bench'; D = f'{W}/smollm2-135m-arch'; os.makedirs(D, exist_ok=True)
B, T, STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4, int(sys.argv[2]) if len(sys.argv) > 2 else 256, 3
cfg = LlamaConfig(vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30, num_attention_heads=9, num_key_value_heads=3,
                  tie_word_embeddings=True, rope_theta=100000.0, rms_norm_eps=1e-5, max_position_embeddings=8192)
if not os.path.exists(f'{D}/model.safetensors'):
    torch.manual_seed(0); LlamaForCausalLM(cfg).save_pretrained(D); os.system(f'cp /tmp/pyt_ref/llama_gqa_tied/tokenizer.json {D}/')
torch.set_num_threads(os.cpu_count())
m = LlamaForCausalLM.from_pretrained(D, dtype=torch.float32); m.config.use_cache = False
pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], lora_dropout=0.0))
opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-5)
ids = torch.randint(0, 30000, (B, T))
def step():
    opt.zero_grad(); out = pm(input_ids=ids, labels=ids); out.loss.backward(); opt.step()
step(); t0 = time.time()
for _ in range(STEPS): step()
ts = (time.time() - t0) / STEPS
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
r = subprocess.run(['../target/release/pythia', 'bench', D, '--batch', str(B), '--seq', str(T), '--steps', str(STEPS), '--lora', '16'], capture_output=True, text=True)
ours = json.loads(r.stdout); ours_rss = ours['peak_mb']
print(json.dumps({'batch': B, 'seq': T, 'threads': os.cpu_count(), 'torch': {'version': torch.__version__, 's_per_step': round(ts, 3), 'tok_s': round(B * T / ts, 1), 'peak_mb': round(rss)},
    'pythia': {'s_per_step': ours['step_s'], 'tok_s': ours['tok_s'], 'peak_mb': round(ours_rss)}, 'speedup': round(ts / ours['step_s'], 2)}, indent=1))
