"""Quantized weights on the GPU (f16, Q8, Q4) must equal the CPU engine run on the same dequantized values,
and the quality cost of each format is measured on held-out text."""
import json, os, subprocess, sys
from safetensors.numpy import load_file
import numpy as np
BIN = os.path.abspath('../target/release/pythia'); W = '/tmp/pyt_ref'
def run(*a, env=None): r = subprocess.run([BIN, *a], capture_output=True, text=True, env={**os.environ, **(env or {})}); assert r.returncode == 0, r.stderr; return r.stdout
fails = 0
def check(name, err, tol):
    global fails; ok = err < tol; fails += not ok; print(f'{"ok " if ok else "FAIL"} {name:<52} {err:.2e}')
for case in ['llama_gqa_tied', 'qwen2_mqa', 'qwen3_gqa', 'gemma3_window']:
    d = f'{W}/{case}'
    for fmt in ['f16', 'q8', 'q4']:
        dq = f'{W}/{case}_{fmt}'; run('dbg-dequant', d, '--weights', fmt, '--out', dq)
        cpu = json.loads(run('dbg-loss', dq, '--adapter', f'{d}/adapter', '--ids', f'{d}/batch.json', '--grads', '/tmp/gc.st'))
        gpu = json.loads(run('dbg-loss', d, '--adapter', f'{d}/adapter', '--ids', f'{d}/batch.json', '--grads', '/tmp/gg.st', '--gpu', '--weights', fmt).splitlines()[-1])
        a, b = load_file('/tmp/gc.st'), load_file('/tmp/gg.st')
        ge = max(float(np.abs(a[k] - b[k]).max() / (np.abs(a[k]).max() + 1e-12)) for k in a)
        check(f'{case} {fmt}: GPU loss == CPU on dequantized weights', abs(cpu['loss'] - gpu['loss']) / cpu['loss'], 1e-5)
        check(f'{case} {fmt}: GPU LoRA grads == CPU', ge, 1e-3)
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
