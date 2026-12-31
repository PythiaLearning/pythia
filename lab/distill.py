# distill.py SHARD OF: a large model writes questions about its topics, then answers them; each answer is printed as one ANSWER line.
import json, sys, time, re, urllib.request
shard, of = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time(); LIMIT = 5.3 * 3600
URL = 'http://127.0.0.1:8080/v1/chat/completions'
SYS = ('You are a helpful assistant. Answer accurately in one to five short sentences, in plain words. '
       'Give the general rule rather than details that may have changed. If you are not sure, say so. '
       'Never predict prices and never tell anyone what to buy or sell.')
def ask(msgs, temp, mx):
    body = json.dumps({'messages': msgs, 'temperature': temp, 'max_tokens': mx}).encode()
    r = urllib.request.urlopen(urllib.request.Request(URL, body, {'Content-Type': 'application/json'}), timeout=1800)
    return json.loads(r.read())['choices'][0]['message']['content'].strip()
words = lambda s: set(re.findall(r'[a-z0-9]+', s.lower()))
exam = [words(e['q']) for e in json.load(open('model/eval.json'))]
near = lambda q: any(len(words(q) & e) / max(1, len(words(q) | e)) > 0.5 for e in exam)
topics = [t.strip() for t in open('lab/topics.txt') if t.strip()][shard::of]
seen = set()
for topic in topics:
    raw = ask([{'role': 'user', 'content': f'Write 40 different questions that real people ask about: {topic}. Mix beginner and practical questions. One question per line, no numbers, no answers.'}], 0.8, 1200)
    qs = [re.sub(r'^[\s\-*\d.)]+', '', l).strip() for l in raw.splitlines()]
    qs = [q for q in qs if q.endswith('?') and 12 < len(q) < 200]
    print(f'TOPIC {topic}: {len(qs)} questions', flush=True)
    for q in qs:
        if time.time() - T0 > LIMIT: print('TIME', flush=True); sys.exit(0)
        k = q.lower()
        if k in seen or near(q): print('SKIP ' + q, flush=True); continue
        seen.add(k)
        a = ask([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': q}], 0.3, 350)
        print('ANSWER ' + json.dumps({'topic': topic, 'q': q, 'a': a}, ensure_ascii=False), flush=True)
print('DONE', flush=True)
