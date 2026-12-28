#!/usr/bin/env python3
"""A first evening with the real app, then the morning after: a question before any model, a download that is cut
and tried again, an answer corrected, learned and still known once the app was closed and opened again.
usage: first_check.py OUT_DIR [MODEL_DIR]   (built before: pythia-desktop --features selftest; without MODEL_DIR, a model of 90 MB comes from Hugging Face)"""
import os, subprocess, sys, tempfile, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, os.path.join(root, 'tests')); import fake_hub
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); hub = fake_hub.start(folder=sys.argv[2] if len(sys.argv) > 2 else None); hub['up'] = False; home = os.environ.get('FIRST_HOME') or tempfile.mkdtemp(prefix='pythia-first-'); log = os.path.join(out, 'log.txt')
if os.path.exists(log): os.remove(log)
env = dict(os.environ, PYTHIA_HOME=home, XDG_DATA_HOME=home, HF_ENDPOINT='http://127.0.0.1:8971', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1', PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'first.js')); seen, text = 0, ''
for again in ('no', 'yes'):
    app = subprocess.Popen([os.path.join(root, 'target', 'release', 'pythia-desktop' + ('.exe' if os.name == 'nt' else ''))], env=dict(env, PYTHIA_SELFTEST_AGAIN=again), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); stop = threading.Timer(900, app.kill); stop.daemon = True; stop.start()
    while True:
        done = app.poll() is not None
        try: text = open(log, encoding='utf-8', errors='replace').read()
        except OSError: pass
        for l in text[seen:].splitlines():
            print(l[:260], flush=True)
            if l == 'HUB UP': hub['up'] = True
        seen = len(text)
        if done: break
        time.sleep(.2)
    print('--- closed'); time.sleep(1)
good = text.count('first: PASSED') == 2; print('FIRST CHECK', 'PASSED' if good else 'FAILED'); sys.exit(0 if good else 1)
