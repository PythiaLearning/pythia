import json, urllib.request
g = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'pythia'}), timeout=60))
seen = set()
for q in ('PP-OCRv6', 'PP-OCRv6 onnx', 'PP-OCRv6_small', 'rapidocr', 'PP-OCRv5 onnx'):
    for m in g(f'https://huggingface.co/api/models?search={q.replace(" ", "%20")}&limit=60'):
        if m['id'] in seen: continue
        seen.add(m['id']); print(m['id'], m.get('downloads'), [t for t in m.get('tags', []) if 'license' in t])
for i in sorted(seen):
    if 'v6' not in i.lower() and 'rapid' not in i.lower(): continue
    try: t = g(f'https://huggingface.co/api/models/{i}/tree/main?recursive=true')
    except Exception as e: print(i, e); continue
    for f in t:
        if f['path'].endswith(('.onnx', '.yml', '.txt', '.json')): print('   ', i, f['path'], f['size'], (f.get('lfs') or {}).get('oid'))
