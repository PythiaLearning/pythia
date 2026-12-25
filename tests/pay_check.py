"""Paid answers end to end: a stand-in Robinhood Chain node, `pythia serve --price`, OpenAI's client and the chat page."""
import json, os, shutil, socket, subprocess, sys, tempfile, threading, time, http.server
from openai import OpenAI, APIStatusError
H = os.path.dirname(os.path.abspath(__file__)); BIN = f'{H}/../target/release/pythia'; d = tempfile.mkdtemp(); shutil.copytree(f'{H}/../learn/base-3m', f'{d}/m')
json.dump({"eos_token": "<|endoftext|>", "chat_template": "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"}, open(f'{d}/m/tokenizer_config.json', 'w'))
TOKEN, ME = '0xa1d07be84428d97fe4ba1b1827f6916368f340de', '0x' + '11' * 20; T = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'; net = dict(head=1000, logs=[], down=False)
class Node(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers['Content-Length']))); m, p = q['method'], q['params']; net['head'] += 5
        r = {'eth_chainId': '0x1237', 'eth_blockNumber': hex(net['head'])}.get(m)
        if m == 'eth_call': r = '0x' + (f'{18:064x}' if p[0]['data'] == '0x313ce567' else f'{32:064x}{6:064x}' + b'PYTHIA'.hex().ljust(64, '0'))
        if m == 'eth_getLogs': a, b = int(p[0]['fromBlock'], 16), int(p[0]['toBlock'], 16); r = [l for l in net['logs'] if a <= int(l['blockNumber'], 16) <= b]
        b = json.dumps({'id': 1, 'error': {'message': 'node down'}} if net['down'] else {'id': 1, 'result': r}).encode(); self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
def free(): s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p
def send(units, to=ME):
    n = len(net['logs']) + 1; net['logs'].append({'address': TOKEN, 'topics': [T, '0x' + '22' * 32, '0x' + to[2:].rjust(64, '0')], 'data': f'0x{int(units):064x}', 'transactionHash': hex(n), 'logIndex': '0x0', 'blockNumber': hex(net['head'])}); net['head'] += 50
np, port = free(), free(); threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1', np), Node).serve_forever, daemon=True).start()
fails = 0
def check(n, ok, x=''):
    global fails; fails += not ok; print('ok  ' if ok else 'FAIL', n, '' if ok else x)
def start():
    p = subprocess.Popen([BIN, 'serve', f'{d}/m', '--port', str(port), '--price', '10', '--pay-to', ME, '--rpc', f'http://127.0.0.1:{np}', '--ledger', f'{d}/earn.json', '--api-key', 'owner'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try: socket.create_connection(('127.0.0.1', port), 0.2).close(); return p
        except OSError: time.sleep(0.1)
import urllib.request, urllib.error
def api(path, body=None, key='none'):
    r = urllib.request.Request(f'http://localhost:{port}{path}', json.dumps(body).encode() if body is not None else None, {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: return {'code': e.code, **json.load(e)}
def ask(key, **k):
    try: return OpenAI(base_url=f'http://localhost:{port}/v1', api_key=key, max_retries=0).chat.completions.create(**{**dict(model='m', messages=[{'role': 'user', 'content': 'The market is'}], max_tokens=8), **k}).choices[0].message.content
    except APIStatusError as e: return e.status_code
p = start()
try:
    t = api('/v1/pay'); check('terms', t['price'] == '10' and t['symbol'] == 'PYTHIA' and t['pay_to'] == ME and t['chain_id'] == 4663, t)
    check('an unknown key gets 402', ask('nope') == 402); check('the owner answers free', isinstance(ask('owner'), str))
    v = api('/v1/pay', {'answers': 2}); k = v['api_key']; check('invoice', 20 < float(v['amount']) < 20.01, v); check('unpaid key gets 402', ask(k) == 402)
    send(int(v['amount_units']) + 1); time.sleep(2.1); check('a near miss does not count', api('/v1/pay/status', key=k) == {'paid': False, 'answers_left': 0})
    send(v['amount_units']); time.sleep(2.1); check('the exact payment does', api('/v1/pay/status', key=k) == {'paid': True, 'answers_left': 2})
    check('a refused request is not charged', ask(k, messages=[]) == 400 and api('/v1/pay/status', key=k)['answers_left'] == 2)
    check('two answers, then 402', isinstance(ask(k), str) and isinstance(ask(k), str) and ask(k) == 402)
    w = api('/v1/pay', {'answers': 1}); send(w['amount_units']); p.kill(); p.wait(); p = start(); time.sleep(2.1); check('paid while the server was off', isinstance(ask(w['api_key']), str))
    x = api('/v1/pay', {'answers': 1}); net['down'] = True; time.sleep(2.1); check('node down: 503, nothing lost', ask(x['api_key']) == 503); net['down'] = False; send(x['amount_units']); time.sleep(2.1); check('and back', isinstance(ask(x['api_key']), str))
    for n in (0, -1, 1.5, 'x', 10**9): check(f'answers = {n!r} refused', api('/v1/pay', {'answers': n}).get('code') == 400)
    L = json.load(open(f'{d}/earn.json')); check('the ledger adds up, without keys', int(L['earned']) == sum(int(i['amount_units']) for i in (v, w, x)) and k not in json.dumps(L))
    # the page, in a real browser with a stand-in wallet
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(); g = b.new_page(viewport={'width': 1000, 'height': 760}); errs = []; g.on('pageerror', lambda e: errs.append(str(e)))
        g.expose_function('paid', lambda tx: send(int(tx['data'][74:], 16)) if tx['to'] == TOKEN and tx['data'][:74] == '0xa9059cbb' + ME[2:].rjust(64, '0') else errs.append('wrong transfer'))
        g.add_init_script("window.ethereum={request:async q=>q.method==='eth_requestAccounts'?['0x'+'33'.repeat(20)]:q.method==='eth_chainId'?'0x1':q.method==='eth_sendTransaction'?(await window.paid(q.params[0]),'0x1'):null}")
        g.goto(f'http://localhost:{port}/'); g.get_by_role('button', name='10 answers').click(); g.get_by_text('Send exactly').wait_for(); g.wait_for_timeout(300); g.screenshot(path='/tmp/pay1.png')
        g.set_viewport_size({'width': 390, 'height': 800}); g.screenshot(path='/tmp/pay2.png'); g.set_viewport_size({'width': 1000, 'height': 760})
        g.get_by_role('button', name='Pay with my wallet').click(); g.get_by_text('10 answers left').wait_for(timeout=15000); check('page: paid from the wallet', True)
        g.fill('#q', 'The market is'); g.click('#b'); g.get_by_text('9 answers left').wait_for(timeout=60000); g.screenshot(path='/tmp/pay3.png'); check('page: an answer, one less left', len(g.inner_text('#log .a')) > 5 and not errs, errs); b.close()
finally: p.kill()
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
