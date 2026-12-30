# where the time goes: every request of a check, with how long it took
import json, subprocess, sys, time, threading, http.server, functools, os
from playwright.sync_api import sync_playwright
PAGE = b"<!doctype html><script>window.run = q => new Promise(r => { window.w ||= new Worker('worker.js'); w.onmessage = e => { if (!e.data.say) r(e.data) }; w.postMessage(q) })</script>"
js = open('crates/agent/web/worker.js').read().replace("const ask = (how, url, body, bin) => {", "const log = []; const ask = (...a) => { const t = performance.now(), r = ask0(...a); log.push([a[1].includes('chain.robinhood') ? (JSON.parse(a[2]).method ? JSON.parse(a[2]).method + ' ' + JSON.stringify(JSON.parse(a[2]).params).slice(0, 230) : 'MANY ' + JSON.parse(a[2]).length + ' ' + JSON.parse(a[2])[0].method) : a[1], Math.round(performance.now() - t), r[0], r[1] ? (r[1].byteLength || r[1].length) : 0]); return r };\nconst ask0 = (how, url, body, bin) => {").replace("postMessage(ok ? { rep:", "postMessage(ok ? { log, rep:")
os.makedirs('site', exist_ok=True); open('site/index.html', 'wb').write(PAGE); open('site/worker.js', 'w').write(js); open('site/check.wasm', 'wb').write(open(sys.argv[1], 'rb').read())
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(s, *a): pass
s = http.server.ThreadingHTTPServer(('127.0.0.1', 8124), functools.partial(H, directory='site')); threading.Thread(target=s.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_context().new_page(); g.goto('http://127.0.0.1:8124/')
    for t in ['0xa1d07be84428d97fe4ba1b1827f6916368f340de', '0x397b37517b9184b5b4afbbb2e32df15a28b240b2']:
        a = time.time(); w = g.evaluate('q => run(q)', {'token': t, 'block': None, 'rules': {}, 'wasm': 'http://127.0.0.1:8124/check.wasm', 'fresh': True}); print('==', t, f'{time.time() - a:.1f}s', w.get('err'), 'inside', w.get('secs'))
        for l in (w.get('log') or []): print(l[1], 'ms', l[2], l[3], l[0])
        g.evaluate('() => { w.terminate(); w = null }')
