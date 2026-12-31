# judge.py SHARD OF: a stronger model checks each answer: KEEP, a corrected answer, or DROP. One VERDICT line each.
import json, sys, time, re, urllib.request
shard, of = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time(); LIMIT = 5.3 * 3600
URL = 'http://127.0.0.1:8080/v1/chat/completions'
ASK = ('Check this answer written for a beginner. Check every claim.\n\nQuestion: {q}\n\nAnswer: {a}\n\n'
       'End your reply with exactly one of these lines:\n'
       'KEEP  (every claim is correct and nothing is misleading)\n'
       'FIX: <a corrected answer, one to five short sentences, plain words>  (something is wrong or misleading)\n'
       'DROP  (the question cannot be answered well in general terms)')
rows = [json.loads(l) for l in open('lab/answers.jsonl')][shard::of]
for i, r in enumerate(rows):
    if time.time() - T0 > LIMIT: print(f'TIME {i}/{len(rows)}', flush=True); sys.exit(0)
    body = json.dumps({'messages': [{'role': 'user', 'content': ASK.format(**r)}], 'temperature': 0.2, 'max_tokens': 1400}).encode()
    try:
        out = json.loads(urllib.request.urlopen(urllib.request.Request(URL, body, {'Content-Type': 'application/json'}), timeout=1800).read())['choices'][0]['message']['content']
    except Exception as e:
        print('ERROR ' + str(e)[:100], flush=True); continue
    tail = out.split('</think>')[-1].strip()
    m = re.search(r'(?ms)^\s*(KEEP|DROP|FIX:\s*(.+))\s*\Z', tail.splitlines() and '\n'.join(l for l in tail.splitlines() if l.strip()) or '')
    v = 'UNSURE'; fix = None
    for line in reversed([l.strip() for l in tail.splitlines() if l.strip()]):
        if line.startswith('KEEP'): v = 'KEEP'; break
        if line.startswith('DROP'): v = 'DROP'; break
        if line.startswith('FIX:'): v = 'FIX'; fix = line[4:].strip(); break
    print('VERDICT ' + json.dumps({'q': r['q'], 'v': v, 'fix': fix}, ensure_ascii=False), flush=True)
print('DONE', flush=True)
