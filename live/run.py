import http.server, threading, functools, subprocess, time, re, os
from playwright.sync_api import sync_playwright as P
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',8000),functools.partial(http.server.SimpleHTTPRequestHandler,directory='live')).serve_forever,daemon=True).start()
h=subprocess.Popen(['./target/release/pythia','share','Qwen/Qwen2.5-0.5B-Instruct','--name','Browser Test','--keep','live/k.json'],stdout=open('out.txt','w'),stderr=subprocess.STDOUT)
while 'answers while' not in open('out.txt').read(): time.sleep(1)
time.sleep(4); link=re.search(r'https://pythia\S+',open('out.txt').read()).group(0)
with P() as p:
    for b in (p.chromium,p.firefox,p.webkit):
        x=b.launch(); g=x.new_page(); g.goto('http://127.0.0.1:8000/'); g.wait_for_function('window.ready'); print(b.name); [print('  ',l[:300]) for l in g.evaluate('([l,q])=>visit(l,q)',[link,'Name three fruits, in one line.'])]; x.close()
print(open('out.txt').read()[-400:]); h.terminate()
