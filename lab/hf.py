import json, urllib.request, base64
g = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'pythia'}), timeout=60).read()
import os; os.makedirs('reader', exist_ok=True)
for i, n in (('PaddlePaddle/PP-OCRv6_small_det_onnx', 'lines.onnx'), ('PaddlePaddle/PP-OCRv6_small_rec_onnx', 'words.onnx')):
    m = json.loads(g(f'https://huggingface.co/api/models/{i}')); print(i, 'SHA', m['sha'], m.get('lastModified')); open('reader/' + n, 'wb').write(g(f"https://huggingface.co/{i}/resolve/{m['sha']}/inference.onnx")); y = g(f"https://huggingface.co/{i}/resolve/{m['sha']}/inference.yml").decode(); print(y[:900])
    if 'rec' in i: open('reader/inference.yml', 'w').write(y); print(y[-300:])
import subprocess; subprocess.run(['pip', 'install', '-q', 'pyyaml']); import yaml
c = yaml.safe_load(open('reader/inference.yml'))['PostProcess']['character_dict']; print(len(c), c[:4], c[-3:]); open('reader/signs.txt', 'w', encoding='utf-8', newline='').write('\n'.join(map(str, c)))
import hashlib; print('signs', hashlib.sha256(open('reader/signs.txt', 'rb').read()).hexdigest())
for n in ('lines.onnx', 'words.onnx'):
    b = open('reader/' + n, 'rb').read(); print('@@FILE', n, len(b)); s = base64.b64encode(b).decode()
    for i in range(0, len(s), 8000): print(s[i:i + 8000])
    print('@@END', flush=True)
