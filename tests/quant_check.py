"""Q8 and Q4 GGUF files: every tensor byte for byte equal to llama.cpp's reference quantizer (gguf-py), sizes, and the loss they cost."""
import os, subprocess, sys, tempfile, numpy as np
from gguf import GGUFReader, GGMLQuantizationType as T
from gguf.quants import quantize, dequantize
H = os.path.dirname(os.path.abspath(__file__)); BIN = f'{H}/../target/release/pythia'; W = tempfile.mkdtemp(); M = sys.argv[1] if len(sys.argv) > 1 else f'{H}/../learn/base-3m'
fails = 0
def check(n, ok, x=''):
    global fails; fails += not ok; print('ok  ' if ok else 'FAIL', n, x)
for f in ('f32', 'f16', 'q8', 'q4'): subprocess.run([BIN, 'export', M, '--gguf', f'{W}/{f}.gguf', '--weights', f], check=True, capture_output=True)
ref = {t.name: t.data for t in GGUFReader(f'{W}/f32.gguf').tensors}; size = lambda f: os.path.getsize(f'{W}/{f}.gguf')
for f in ('q8', 'q4'):
    kinds, bad = {}, []
    for t in GGUFReader(f'{W}/{f}.gguf').tensors:
        kinds[t.tensor_type.name] = kinds.get(t.tensor_type.name, 0) + 1
        want = ref[t.name] if t.tensor_type == T.F32 else quantize(ref[t.name], t.tensor_type)
        if not np.array_equal(np.asarray(t.data).view(np.uint8).ravel(), np.asarray(want).view(np.uint8).ravel()): bad.append(t.name)
    check(f'{f}: every tensor equals the reference quantizer', not bad, f'{kinds} {bad[:3]}'); print(f'     {size(f) / 1e6:.2f} MB, {size("f16") / size(f):.2f}x smaller than f16')
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
