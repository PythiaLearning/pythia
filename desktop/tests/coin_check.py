#!/usr/bin/env python3
"""Launches a coin from the real app, against a pretend Pons.
usage: coin_check.py OUT_DIR   (built before: pythia-desktop --features selftest)"""
import os, subprocess, sys, tempfile, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, os.path.join(root, 'tests')); import fake_pons
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); s = fake_pons.start(); home = os.environ.get('COIN_HOME') or tempfile.mkdtemp(prefix='pythia-coin-'); log = os.path.join(out, 'log.txt')
if os.path.exists(log): os.remove(log)
env = dict(os.environ, PYTHIA_HOME=home, XDG_DATA_HOME=home, PYTHIA_PONS='http://127.0.0.1:8962', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1', PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'coin.js'))
app = subprocess.Popen([os.path.join(root, 'target', 'release', 'pythia-desktop' + ('.exe' if os.name == 'nt' else ''))], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); stop = threading.Timer(600, app.kill); stop.daemon = True; stop.start(); seen = 0; text = ''
while app.poll() is None or seen < len(text):
    try: text = open(log, encoding='utf-8', errors='replace').read()
    except OSError: pass
    for l in text[seen:].splitlines(): print(l[:260], flush=True)
    seen = len(text); time.sleep(.3)
text = open(log, encoding='utf-8', errors='replace').read(); print(text.splitlines()[-1])
open(os.path.join(out, 'logo.jpg'), 'wb').write(s.image); made = [c['body'] for c in fake_pons.coins.values()]; print('Pons was asked for', [{k: v for k, v in c.items() if k != 'image_base64'} for c in made])
good = 'coin: PASSED' in text and len(made) == 1 and made[0]['name'] == 'Night Cat' and made[0]['symbol'] == 'NCAT' and made[0]['socials'] == {'twitter': 'nightcat'} and [x[1] for x in fake_pons.log if x[0] == 'POST'].count('/launches') == 1
print('COIN CHECK', 'PASSED' if good else 'FAILED'); os._exit(0 if good else 1)
