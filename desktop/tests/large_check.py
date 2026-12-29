#!/usr/bin/env python3
"""Opens a mixture of experts in the real app and talks to it. The model is one that is already in the app's folder.
usage: large_check.py DATA_HOME MODEL OUT_DIR   (built before: pythia-desktop --features selftest; models are in DATA_HOME/ai.pythia.desktop/models)
example: large_check.py ~/.local/share Qwen/Qwen3-30B-A3B-Instruct-2507 /tmp/large"""
import os, subprocess, sys, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); home, model, out = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3]); os.makedirs(out, exist_ok=True); log = os.path.join(out, 'log.txt')
if os.path.exists(log): os.remove(log)
env = dict(os.environ, PYTHIA_HOME=os.path.join(home, 'ai.pythia.desktop'), XDG_DATA_HOME=home, PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_MODEL=model, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'large.js'))
app = subprocess.Popen([os.path.join(root, 'target', 'release', 'pythia-desktop' + ('.exe' if os.name == 'nt' else ''))], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); stop = threading.Timer(1500, app.kill); stop.daemon = True; stop.start(); seen = 0; text = ''; most = 0
while app.poll() is None or seen < len(text):
    try: text = open(log, encoding='utf-8', errors='replace').read()
    except OSError: pass
    try: most = max(most, int(next(l for l in open(f'/proc/{app.pid}/status') if l.startswith('RssAnon')).split()[1]))
    except (OSError, StopIteration, ValueError): pass
    for l in text[seen:].splitlines(): print(l[:600], flush=True)
    seen = len(text); time.sleep(.3)
text = open(log, encoding='utf-8', errors='replace').read(); [print(l[:600]) for l in text[seen:].splitlines()]
if most: print(f'memory of its own at most {most / 1e6:.1f} GB')
good = 'large: PASSED' in text; print('LARGE CHECK', 'PASSED' if good else 'FAILED'); sys.exit(0 if good else 1)
