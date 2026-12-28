#!/usr/bin/env python3
"""The network, from the real app and the command line, through relays on this computer.
usage: network_check.py OUT_DIR MODEL   (built before: pythia-desktop --features selftest, pythia-cli, the relay example)"""
import json, os, re, subprocess, sys, tempfile, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); x = '.exe' if os.name == 'nt' else ''; b = os.environ.get('PYTHIA_BIN') or os.path.join(root, 'target', 'release')
r = os.path.join(b, 'examples', 'relay' + x); relay = subprocess.Popen([r if os.path.exists(r) else os.path.join(b, 'relay' + x), '7111', '7112'], stdout=subprocess.PIPE); relay.stdout.readline(); R = 'ws://127.0.0.1:7111,ws://127.0.0.1:7112'; cli = os.path.join(b, 'pythia' + x); tmp = tempfile.mkdtemp(prefix='pythia-net-')
def share(name, *more): return subprocess.Popen([cli, 'share', sys.argv[2], '--name', name, '--relay', R, '--keep', os.path.join(tmp, name + '.json'), *more], cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def listed(): return json.loads(subprocess.run([cli, 'network', '--json', '--relay', R], capture_output=True, text=True, encoding='utf-8', stdin=subprocess.DEVNULL, timeout=60).stdout)
if not os.path.isdir(sys.argv[2]): subprocess.run([cli, 'pull', sys.argv[2]], cwd=tmp, check=True) # once, for the two that share it
two = [share('Night Trader', '--by', '@zoe', '--hello', 'Ask me about charts and candles.', '--network'), share('Private one')]
env = dict(os.environ, PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'network.js'), PYTHIA_RELAYS=R); log = os.path.join(out, 'log.txt')
if os.path.exists(log): os.remove(log)
app = subprocess.Popen([os.path.join(b, 'pythia-desktop' + x)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); stop = threading.Timer(480, app.kill); stop.daemon = True; stop.start(); seen, text, on, off, said = 0, '', None, None, ''
def ask(l):
    global said
    said = subprocess.run([cli, 'talk', l], input='Who are you?\n\n', capture_output=True, text=True, encoding='utf-8', timeout=120).stdout
def look(which):
    global on, off
    l = listed()
    if which == 'on': on = l; [ask(a['link']) for a in l if a['name'] == 'Marmalade']
    else: off = l
while True:
    done = app.poll() is not None
    try: text = open(log, encoding='utf-8', errors='replace').read()
    except OSError: pass
    for l in text[seen:].splitlines():
        print(l[:260], flush=True)
        if l.endswith(' LISTED'): threading.Thread(target=look, args=('on',)).start()
        if l.endswith('UNLISTED'): threading.Thread(target=look, args=('off',)).start()
    seen = len(text)
    if done: break
    time.sleep(.3)
for _ in range(100):
    if off is not None: break
    time.sleep(.2)
for p in two: p.kill()
relay.kill(); a = {v['name']: v for v in on or []}; print('listed:', sorted(a), 'then', sorted(v['name'] for v in off or [])); print('a stranger heard:', said[:160].strip())
good = 'network: PASSED' in text and sorted(a) == ['Marmalade', 'Night Trader'] and a['Marmalade']['by'] == '@triviaclub' and 'http' not in a['Marmalade']['hello'] and [v['name'] for v in off] == ['Night Trader'] and len(said) > 20
print('NETWORK CHECK', 'PASSED' if good else 'FAILED'); os._exit(0 if good else 1)
