# the same tokens, at the same block, by the app's own code and by the page
import json, subprocess, sys, time, threading, http.server, functools, urllib.request, random, os
from playwright.sync_api import sync_playwright
N = 'https://rpc.mainnet.chain.robinhood.com'; F = '0x7ed598bcef8bd9edd8c97a195c6d13f40801ec7e'
L = '0x8d4aad4953d0ca700d468f3753aa14432d1b35b43ec6409f051fb6aa43a89607'; GR = '0x0a44ef75df69c534f43cd6c1aa3ef8983065fe5fe79ef9e79f6494e6f258c259'
def rpc(m, p):
    r = urllib.request.Request(N, json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': m, 'params': p}).encode(), {'Content-Type': 'application/json', 'User-Agent': 'Pythia-test'}); return json.load(urllib.request.urlopen(r, timeout=60)).get('result')
head = int(rpc('eth_blockNumber', []), 16) - 50
def ev(t, a, b): return [('0x' + l['topics'][1][26:], int(l['blockNumber'], 16)) for l in (rpc('eth_getLogs', [{'address': F, 'topics': [t], 'fromBlock': hex(a), 'toBlock': hex(b)}]) or [])]
random.seed(7); g = []; [g.extend(ev(GR, a, a + 1_999_999)) for a in range(head - 24_000_000, head, 4_000_000)]
l = ev(L, head - 60_000, head); print('left the curve', len(g), 'just launched', len(l))
toks = ['0xa1d07be84428d97fe4ba1b1827f6916368f340de'] + [t for t, _ in random.sample(g, min(10, len(g)))] + [t for t, _ in random.sample(l, min(4, len(l)))]
PAGE = b"<!doctype html><script>const W = u => new Worker(u); window.run = q => new Promise(r => { window.w ||= W('worker.js'); w.onmessage = e => { if (!e.data.say) r(e.data) }; w.postMessage(q) })</script>"
os.makedirs('site', exist_ok=True); open('site/index.html', 'wb').write(PAGE); open('site/worker.js', 'w').write(open('crates/agent/web/worker.js').read()); open('site/check.wasm', 'wb').write(open(sys.argv[1], 'rb').read())
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(s, *a): pass
s = http.server.ThreadingHTTPServer(('127.0.0.1', 8123), functools.partial(H, directory='site')); threading.Thread(target=s.serve_forever, daemon=True).start()
def flat(x, p=''):
    if isinstance(x, dict): return {k: v for a, b in x.items() for k, v in flat(b, f'{p}.{a}').items()}
    if isinstance(x, list): return {k: v for a, b in enumerate(x) for k, v in flat(b, f'{p}[{a}]').items()}
    return {p: x}
env = dict(os.environ, PYTHIA_ETH_USD='1500'); bad = 0
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_context().new_page(); g.on('pageerror', lambda e: print('ERR', e)); g.context.route('**/api.coinbase.com/**', lambda r: r.fulfill(status=200, headers={'access-control-allow-origin': '*'}, body='{"data":{"amount":"1500"}}'))
    g.goto('http://127.0.0.1:8123/')
    for t in toks:
        a = time.time(); r = subprocess.run(['target/release/pythia', 'check', t, '--json', '--block', str(head)], capture_output=True, text=True, env=env); ta = time.time() - a
        try: app = json.loads(r.stdout)
        except Exception: app = {'err': (r.stderr or r.stdout).strip()[:300]}
        a = time.time(); w = g.evaluate('q => run(q)', {'token': t, 'block': head, 'rules': {}, 'wasm': 'http://127.0.0.1:8123/check.wasm', 'fresh': True}); tw = time.time() - a
        if 'rep' in w:
            x, y = flat({k: v for k, v in app.items() if k in w['rep']}), flat(w['rep']); d = [k for k in set(x) | set(y) if x.get(k) != y.get(k) and not (isinstance(x.get(k), (int, float)) and isinstance(y.get(k), (int, float)) and abs(x[k] - y[k]) <= 1e-9 * max(1, abs(x[k])))]
            bad += bool(d); f = w['rep']['facts']; print(f"{'SAME' if not d else 'DIFFERENT'} {t} transfers {f['transfers']} holders {f['holders']} flags {w['rep']['flags']} app {ta:.1f}s page {tw:.1f}s", [(k, x.get(k), y.get(k)) for k in d[:4]], flush=True)
        else: print('NO REPORT', t, 'app', app.get('err', 'a report'), '| page', w.get('err'), f'{ta:.1f}s {tw:.1f}s', flush=True); bad += 'err' not in app
    # new rules on the same token do not ask the chain again
    a = time.time(); w = g.evaluate('q => run(q)', {'token': toks[0], 'block': head, 'rules': {}, 'wasm': '', 'fresh': True}); t1 = time.time() - a; a = time.time(); w2 = g.evaluate('q => run(q)', {'token': toks[0], 'block': head, 'rules': {'wallet': 0.1}, 'wasm': ''}); print('rules changed', w['rep']['flags'], '->', w2['rep']['flags'], f'{t1:.1f}s then {time.time() - a:.2f}s'); print('hello:', g.evaluate('q => run(q)', {'token': 'hello', 'rules': {}, 'wasm': ''}), g.evaluate('q => run(q)', {'token': '0x' + '12' * 20, 'rules': {}, 'wasm': ''}))
    print('REPORT', json.dumps(w['rep'])); b.close()
print('TOKENS', len(toks), 'WRONG', bad)
