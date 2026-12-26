"""Paid answers end to end: a stand-in Robinhood Chain node, `pythia serve --price`, OpenAI's client and the chat page."""
import json, os, shutil, socket, subprocess, sys, tempfile, threading, time, http.server
from openai import OpenAI, APIStatusError
H = os.path.dirname(os.path.abspath(__file__)); BIN = f'{H}/../target/release/pythia'; d = tempfile.mkdtemp(); shutil.copytree(f'{H}/../learn/base-3m', f'{d}/m')
json.dump({"eos_token": "<|endoftext|>", "chat_template": "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"}, open(f'{d}/m/tokenizer_config.json', 'w'))
TOKEN, ME = '0xa1d07be84428d97fe4ba1b1827f6916368f340de', '0x' + '11' * 20; T = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'; net = dict(head=1000, logs=[], down=False, slow=0, span=10**9, asked=0)
class Node(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers['Content-Length']))); m, p = q['method'], q['params']; net['head'] += 5; net['asked'] += 1; time.sleep(net['slow']); bad = net['down']
        r = {'eth_chainId': '0x1237', 'eth_blockNumber': hex(net['head'])}.get(m)
        if m == 'eth_call': r = '0x' + (f'{18:064x}' if p[0]['data'] == '0x313ce567' else f'{32:064x}{6:064x}' + b'PYTHIA'.hex().ljust(64, '0'))
        if m == 'eth_getLogs': a, b = int(p[0]['fromBlock'], 16), int(p[0]['toBlock'], 16); r = [l for l in net['logs'] if a <= int(l['blockNumber'], 16) <= b]; bad = bad or b - a >= net['span']
        b = json.dumps({'id': 1, 'error': {'message': 'node down'}} if bad else {'id': 1, 'result': r}).encode(); self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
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
def api(path, body=None, key='none', via=None):
    r = urllib.request.Request(f'http://localhost:{port}{path}', json.dumps(body).encode() if body is not None else None, {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}', **({'X-Forwarded-For': via} if via else {})})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: return {'code': e.code, **json.load(e)}
def ask(key, **k):
    try: return OpenAI(base_url=f'http://localhost:{port}/v1', api_key=key, max_retries=0).chat.completions.create(**{**dict(model='m', messages=[{'role': 'user', 'content': 'The market is'}], max_tokens=8), **k}).choices[0].message.content
    except APIStatusError as e: return e.status_code
def soon(key, want, t=12):  # the chain is read in the background: give it a moment
    end = time.time() + t
    while (s := api('/v1/pay/status', key=key)) != want and time.time() < end: time.sleep(0.2)
    return s == want
p = start()
try:
    t = api('/v1/pay'); check('terms', t['price'] == '10' and t['symbol'] == 'PYTHIA' and t['pay_to'] == ME and t['chain_id'] == 4663, t)
    check('an unknown key gets 402', ask('nope') == 402); check('the owner answers free', isinstance(ask('owner'), str))
    v = api('/v1/pay', {'answers': 2}); k = v['api_key']; check('invoice', 20 < float(v['amount']) < 20.01, v); check('unpaid key gets 402', ask(k) == 402)
    send(int(v['amount_units']) + 1); time.sleep(3); check('a near miss does not count', api('/v1/pay/status', key=k) == {'paid': False, 'answers_left': 0})
    send(v['amount_units']); check('the exact payment does', soon(k, {'paid': True, 'answers_left': 2}))
    check('a refused request is not charged', ask(k, messages=[]) == 400 and api('/v1/pay/status', key=k)['answers_left'] == 2)
    check('two answers, then 402', isinstance(ask(k), str) and isinstance(ask(k), str) and ask(k) == 402)
    w = api('/v1/pay', {'answers': 1}); p.kill(); p.wait(); send(w['amount_units']); net['head'] += 400_000; net['span'] = 10_000; t0 = time.time(); p = start(); check('paid while the server was off, 400,000 blocks ago', soon(w['api_key'], {'paid': True, 'answers_left': 1}) and isinstance(ask(w['api_key']), str)); print(f'     found in {time.time() - t0:.1f} s')
    x = api('/v1/pay', {'answers': 1}); net['down'] = True; time.sleep(3); check('node down: 503, nothing lost, no new invoice', ask(x['api_key']) == 503 and api('/v1/pay', {'answers': 1}).get('code') == 503); net['down'] = False; send(x['amount_units']); check('and back', soon(x['api_key'], {'paid': True, 'answers_left': 1}) and isinstance(ask(x['api_key']), str))
    y = api('/v1/pay', {'answers': 3}); send(y['amount_units']); soon(y['api_key'], {'paid': True, 'answers_left': 3}); api('/v1/pay', {'answers': 1}); net['slow'] = 4; time.sleep(1.5); t0 = time.time(); ok = all(isinstance(ask(y['api_key']), str) for _ in range(3)); dt = time.time() - t0; net['slow'] = 0; check('a node that takes 4 s to answer slows nobody down', ok and dt < 3, dt); print(f'     three answers in {dt:.2f} s'); time.sleep(4)
    many = [api('/v1/pay', {'answers': 1}, via='203.0.113.5') for _ in range(21)]; check('one visitor: 20 invoices an hour, then 429', all('api_key' in i for i in many[:20]) and many[20].get('code') == 429, many[20]); check('another visitor still gets one', 'api_key' in api('/v1/pay', {'answers': 1}, via='203.0.113.6'))
    for n in (0, -1, 1.5, 'x', 10**9): check(f'answers = {n!r} refused', api('/v1/pay', {'answers': n}).get('code') == 400)
    L = json.load(open(f'{d}/earn.json')); check('the ledger adds up, without keys', int(L['earned']) == sum(int(i['amount_units']) for i in (v, w, x, y)) and k not in json.dumps(L))
    # the page, in a real browser with a stand-in wallet
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        errs = []; b = pw.chromium.launch()
        def paid(tx): send(int(tx['data'][74:], 16)) if tx['to'] == TOKEN and tx['data'][:74] == '0xa9059cbb' + ME[2:].rjust(64, '0') else errs.append('wrong transfer')
        # a wallet that has never heard of Robinhood Chain: switching fails until the network is added
        WALLET = """window.W={chain:'0x1',known:['0x1'],mode:'',sent:0};const no=(c,m)=>Object.assign(Error(m),{code:c});window.ethereum={request:async q=>{const p=(q.params||[])[0];
          if(q.method==='eth_requestAccounts')return ['0x'+'33'.repeat(20)]; if(q.method==='eth_chainId')return W.chain;
          if(q.method==='wallet_switchEthereumChain'){if(W.mode==='stuck')return null;if(!W.known.includes(p.chainId))throw no(4902,'Unrecognized chain ID');W.chain=p.chainId;return null}
          if(q.method==='wallet_addEthereumChain'){if(W.mode==='refuse')throw no(4001,'User rejected');W.added=p;W.known.push(p.chainId);return null}
          if(q.method==='eth_sendTransaction'){if(W.chain!=='0x1237')throw no(-1,'sent on the wrong chain');W.sent++;if(W.mode!=='quiet')await window.paid(p);return '0x1'} throw no(-1,q.method)}}"""
        def visitor():
            c = b.new_context(viewport={'width': 1000, 'height': 800}); c.expose_function('paid', paid); c.add_init_script(WALLET); return c
        def page(c): g = c.new_page(); g.on('pageerror', lambda e: errs.append(str(e))); g.goto(f'http://localhost:{port}/'); return g
        buy = lambda g, n: (g.get_by_role('button', name=n, exact=True).click(), g.get_by_text('Send exactly').wait_for()); pay = lambda g: g.get_by_role('button', name='Pay with my wallet').click()
        c = visitor(); g = page(c); buy(g, '10 answers'); g.wait_for_timeout(300); g.screenshot(path='/tmp/pay1.png'); g.set_viewport_size({'width': 390, 'height': 860}); g.screenshot(path='/tmp/pay2.png'); g.set_viewport_size({'width': 1000, 'height': 800})
        g.evaluate("W.mode='stuck'"); pay(g); g.get_by_text('still on another network').wait_for(); check('page: never pays on another network', g.evaluate('W.sent') == 0)
        g.evaluate("W.mode='refuse'"); pay(g); g.get_by_text('You said no').wait_for(); check('page: a refusal can be tried again', g.evaluate('W.sent') == 0 and g.get_by_role('button', name='Pay with my wallet').is_enabled())
        g.evaluate("W.mode=''"); pay(g); g.get_by_text('10 answers left').wait_for(timeout=15000); check('page: adds Robinhood Chain to the wallet, then pays', g.evaluate('W.added.chainId') == '0x1237' and g.evaluate('W.sent') == 1)
        g.fill('#q', 'The market is'); g.click('#b'); g.get_by_text('9 answers left').wait_for(timeout=60000); g.screenshot(path='/tmp/pay3.png'); check('page: an answer, one less left', len(g.inner_text('#log .a')) > 5 and not errs, errs); g.reload(); g.get_by_text('9 answers left').wait_for(); check('page: still there after a reload', True)
        # paid, then Cancel, then another invoice, before the chain confirmed the first
        c = visitor(); g = page(c); buy(g, '1 answer'); first = g.evaluate("JSON.parse(localStorage.getItem('pythia-keys:'+location.host))[0].k"); amt = g.locator('#pay dd').first.inner_text(); g.evaluate("W.mode='quiet'"); pay(g); g.get_by_text('Waiting for the chain').wait_for(); check('page: one invoice, one payment', g.get_by_role('button', name='Pay with my wallet').is_disabled())
        g.get_by_role('button', name='Cancel').click(); g.get_by_text('Already sent a payment').wait_for(); g.screenshot(path='/tmp/pay4.png'); buy(g, '50 answers'); g2 = page(c); buy(g2, '1 answer')
        send(round(float(amt) * 10**6) * 10**12); g.get_by_text('1 answer left').wait_for(timeout=15000); g2.get_by_text('1 answer left').wait_for(timeout=15000); check('page: a payment sent before Cancel arrives, in every tab', True)
        g2.fill('#q', 'The market is'); g2.click('#b'); g2.wait_for_function("document.querySelector('#log .a')?.textContent.length > 5 && !document.getElementById('b').disabled", timeout=60000); check('page: and it answers', soon(first, {'paid': True, 'answers_left': 0}))
        # a key copied to another browser
        z = api('/v1/pay', {'answers': 2}, via='203.0.113.8'); g = page(visitor()); g.get_by_role('button', name='I have a key').click(); f = g.get_by_label('Your key'); use = g.get_by_role('button', name='Use it')
        f.fill('hello'); use.click(); g.get_by_text('A key starts with').wait_for(); f.fill('pyk_' + '0' * 48); use.click(); g.get_by_text('does not know').wait_for(); g.screenshot(path='/tmp/pay5.png'); f.fill(z['api_key']); use.click(); g.get_by_text('not paid yet').wait_for(); send(z['amount_units']); g.get_by_text('2 answers left').wait_for(timeout=15000); check('page: a key from elsewhere works here', not errs, errs); b.close()
finally: p.kill()
print('ALL PASSED' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
