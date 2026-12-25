"""`pythia serve` driven by OpenAI's own Python client: models, chat, streaming, stop strings, errors, access rules."""
import json, os, socket, subprocess, sys, tempfile, time, shutil, http.client
from openai import OpenAI, BadRequestError, AuthenticationError
H = os.path.dirname(os.path.abspath(__file__)); BIN = f'{H}/../target/release/pythia'
d = tempfile.mkdtemp(); shutil.copytree(f'{H}/../learn/base-3m', f'{d}/m')
json.dump({"eos_token": "<|endoftext|>", "chat_template": "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"}, open(f'{d}/m/tokenizer_config.json', 'w'))
fails = 0
def check(n, ok, x=''):
    global fails; fails += not ok; print('ok  ' if ok else 'FAIL', n, '' if ok else x)
def start(*a):
    s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()
    p = subprocess.Popen([BIN, 'serve', f'{d}/m', '--port', str(port), *a], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try: socket.create_connection(('127.0.0.1', port), 0.2).close(); break
        except OSError: time.sleep(0.1)
    return p, port
p, port = start(); c = OpenAI(base_url=f'http://localhost:{port}/v1', api_key='none'); M = [{'role': 'user', 'content': 'The market is'}]
kw = dict(model='m', messages=M, temperature=0, max_tokens=40)
try:
    check('models', c.models.list().data[0].id == 'm')
    r = c.chat.completions.create(**kw); t = r.choices[0].message.content
    check('chat', len(t) > 20 and r.usage.completion_tokens == 40 and r.choices[0].finish_reason == 'length', r)
    ch = list(c.chat.completions.create(**kw, stream=True)); st = ''.join(x.choices[0].delta.content or '' for x in ch)
    check('streaming gives the same text, in pieces', st == t and len(ch) > 10 and ch[-1].choices[0].finish_reason == 'length', (st, t))
    stop = t.split()[4]; want = t[:t.index(stop)]
    r = c.chat.completions.create(**kw, stop=stop); check('stop string', r.choices[0].message.content == want and r.choices[0].finish_reason == 'stop', (r, want))
    st = ''.join(x.choices[0].delta.content or '' for x in c.chat.completions.create(**kw, stop=[stop], stream=True)); check('stop string while streaming', st == want, (st, want))
    r = c.chat.completions.create(**{**kw, 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'The market is'}]}]}); check('content as parts', r.choices[0].message.content == t)
    r = c.completions.create(model='m', prompt='The market', max_tokens=10, temperature=0); check('completions', len(r.choices[0].text) > 5)
    g = subprocess.run([BIN, 'generate', f'{d}/m', '--prompt', 'The market', '--max', '10', '--temp', '0'], capture_output=True).stdout.decode().strip(); check('same text as `pythia generate`', g == 'The market' + r.choices[0].text.rstrip(), (g, r.choices[0].text))
    try: c.chat.completions.create(**{**kw, 'messages': []}); check('empty request refused', False)
    except BadRequestError as e: check('empty request refused', 'messages' in str(e))
    def raw(host, ct='application/json', path='/v1/chat/completions', body=json.dumps({'messages': M, 'max_tokens': 2})):
        h = http.client.HTTPConnection('127.0.0.1', port); h.request('POST', path, body, {'Host': host, 'Content-Type': ct}); r = h.getresponse(); r.read(); return r.status, r.getheader('Access-Control-Allow-Origin')
    check('another host name is refused', raw('evil.com')[0] == 403); check('a plain-text form post is refused', raw('localhost', 'text/plain')[0] == 415); check('no cross-site access by default', raw('localhost') == (200, None))
    check('garbage does not stop the server', raw('localhost', body='{{{')[0] == 400 and c.models.list().data)
    s = socket.create_connection(('127.0.0.1', port)); s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 999999999999\r\n\r\n'); s.close(); check('oversized body does not stop the server', bool(c.models.list().data))
finally: p.kill()
p, port = start('--api-key', 'secret')
try:
    ok = OpenAI(base_url=f'http://localhost:{port}/v1', api_key='secret').models.list().data
    try: OpenAI(base_url=f'http://localhost:{port}/v1', api_key='wrong').models.list(); bad = False
    except AuthenticationError: bad = True
    check('API key', bool(ok) and bad)
finally: p.kill()
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
