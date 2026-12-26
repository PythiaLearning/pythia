"""Export GGUF with Pythia, run it in llama.cpp, compare tokenization and greedy generation."""
import json, os, re, subprocess, sys
BIN = os.path.abspath('../target/release/pythia'); LC = '/tmp/llama.cpp/build/bin'; W = '/tmp/pyt_ref'
def run(*a):
    r = subprocess.run(list(a), capture_output=True)
    dec = lambda b: b.decode('utf-8', 'replace').replace('\ufffd', '')
    return dec(r.stdout), dec(r.stderr), r.returncode
fails = 0
def check(name, ok, detail=''):
    global fails; fails += not ok; print(f'{"ok " if ok else "FAIL"} {name}', detail)
cases = [('demo base (llama, llama-bpe tokenizer)', '../learn/base-3m', None, 'The weather in Paris'),
         ('llama GQA + Pythia LoRA merged', f'{W}/llama_gqa_tied', f'{W}/run_llama_gqa_tied', 'Emma Woodhouse'),
         ('llama 3 rope + biases', f'{W}/llama_bias_l3rope', None, 'Mr. Knightley'),
         ('qwen2 MQA + PEFT LoRA', f'{W}/qwen2_mqa', f'{W}/qwen2_mqa/adapter', 'She was'),
         ('qwen3 QK norm + PEFT LoRA', f'{W}/qwen3_gqa', f'{W}/qwen3_gqa/adapter', 'Mr. Weston'),
         ('gemma3 windows + PEFT LoRA', f'{W}/gemma3_window', f'{W}/gemma3_window/adapter', 'Emma could not')]
for name, d, ad, prompt in cases:
    g = f'/tmp/{os.path.basename(d)}.gguf'
    out, err, rc = run(BIN, 'export', d, *(['--adapter', ad] if ad else []), '--gguf', g, '--f32')
    if rc: check(name + ': export', False, err[-300:]); continue
    # tokenization
    texts = [prompt, "Hello world! I'm here: 1234567, l'hôtel — très cher ?\n\nNew line   spaces"]
    json.dump(texts, open('/tmp/gt.json', 'w'))
    ours = json.loads(run(BIN, 'dbg-tok', f'{d}/tokenizer.json', '/tmp/gt.json')[0])
    for t, o in zip(texts, ours):
        lo, le, _ = run(f'{LC}/llama-tokenize', '-m', g, '-p', t, '--ids', '--log-disable', '--no-bos')
        ids = json.loads(lo.strip().splitlines()[-1]) if lo.strip() else None
        check(f'{name}: tokenizer', ids == o['ids'], '' if ids == o['ids'] else f'\n   llama.cpp {ids}\n   pythia    {o["ids"]}')
    # greedy generation
    lo, le, rc = run(f'{LC}/llama-simple', '-m', g, '-n', '24', prompt)
    ref = lo
    po, pe, _ = run(BIN, 'generate', d, *(['--adapter', ad] if ad else []), '--prompt', prompt, '--max', '24', '--temp', '0', '--repeat', '1')
    a, b = ref.strip()[:len(po.strip())], po.strip()
    same = a == b or ref.strip().startswith(b) or b.startswith(ref.strip())
    check(f'{name}: greedy text', same, '' if same else f'\n   llama.cpp {ref.strip()[:160]!r}\n   pythia    {b[:160]!r}')
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
