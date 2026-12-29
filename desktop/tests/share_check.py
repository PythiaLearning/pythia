#!/usr/bin/env python3
"""Shares an AI from the real app and visits it with the command line, through a relay on this computer. It answers with its skill too.
usage: share_check.py OUT_DIR MODEL   (built before: pythia-desktop --features selftest, pythia-cli, the relay example)"""
import os, re, subprocess, sys, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); x = '.exe' if os.name == 'nt' else ''; b = os.path.join(root, 'target', 'release')
relay = subprocess.Popen([os.path.join(b, 'examples', 'relay' + x), '7101', '7102'], stdout=subprocess.PIPE); relay.stdout.readline()
env = dict(os.environ, PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'share.js'), PYTHIA_RELAYS='ws://127.0.0.1:7101,ws://127.0.0.1:7102')
said = []
def visit(link):
    p = subprocess.run([os.path.join(b, 'pythia' + x), 'talk', link], input='Where does the Trivia Club meet?\nWhat is your name?\nTell me a long story about a cat and a dog who open a shop together.\n\n', capture_output=True, text=True, encoding='utf-8', timeout=200); said.append(p.stdout + p.stderr)
if os.path.exists(os.path.join(out, 'log.txt')): os.remove(os.path.join(out, 'log.txt'))
app = subprocess.Popen([os.path.join(b, 'pythia-desktop' + x)], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace'); stop = threading.Timer(480, app.kill); stop.daemon = True; stop.start(); t = None; text = ''; log = os.path.join(out, 'log.txt')
seen = 0
while app.poll() is None or seen < len(text):
    try: text = open(log, encoding='utf-8', errors='replace').read()
    except OSError: pass
    for l in text[seen:].splitlines(): print(l[:260], flush=True)
    seen = len(text); m = re.search(r'LINK (\S+)', text)
    if m and not t: t = threading.Thread(target=visit, args=(m.group(1),)); t.start()
    time.sleep(.3)
text = open(log, encoding='utf-8', errors='replace').read(); print(text.splitlines()[-1]) # what it wrote while it closed
if t: t.join()
relay.kill(); print('the visitor saw:\n' + (said[0] if said else 'nothing')); good = 'share: PASSED' in text and said and 'Hi, I run the Trivia Club.' in said[0] and 'at the library, every second Thursday' in said[0] and len(said[0]) > 250
print('SHARE CHECK', 'PASSED' if good else 'FAILED'); sys.exit(0 if good else 1)
