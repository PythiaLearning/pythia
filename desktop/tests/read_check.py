#!/usr/bin/env python3
"""A lease dropped on the chat of the real app: asked about before there is a model, answered with its pages, still
there the next day, and gone with its chat. Nothing of it is sent anywhere: the only server the app may call listens here.
usage: read_check.py OUT_DIR [MODEL_DIR]   (built before: pythia-desktop --features selftest; without MODEL_DIR, a model of 90 MB comes from Hugging Face)"""
import json, os, subprocess, sys, tempfile, threading, time
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, os.path.join(root, 'tests')); import fake_hub, papers
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); hub = fake_hub.start(folder=sys.argv[2] if len(sys.argv) > 2 else None); home = tempfile.mkdtemp(prefix='pythia-read-'); desk = tempfile.mkdtemp(prefix='papers-'); log = os.path.join(out, 'log.txt'); at = lambda n: os.path.join(desk, n)
if os.path.exists(log): os.remove(log)
lease = open(os.path.join(root, 'tests', 'data', 'lease.md'), encoding='utf-8').read(); papers.pdf(at('lease.pdf'), lease); papers.pdf(at('locked.pdf'), lease, key=True); papers.scan(at('scan.pdf')); papers.page(at('wells-1935.pdf'), os.path.join(root, 'tests', 'data', 'wells-1935.png')); papers.docx(at('essay.docx'), '# On walking\n\n' + '\n\n'.join('Walking number %d is good for the mind, and nobody has to pay for it.' % i for i in range(1, 9)))
open(at('notes.md'), 'w', encoding='utf-8').write('# Shopping\n\nBuy flour, three lemons and a new lamp for the hall before Friday.\n'); open(at('wells.csv'), 'w').write('Well,Lithology,Depth (m),Core porosity (%),Log porosity (%),Operator\nBH-01,Sandstone,120.5,18.2,17.1,Shell\nBH-02,Shale,340,4.1,6.0,Shell\nBH-03,Sandstone,212.4,21.7,20.2,BP\nBH-04,Limestone,,9.8,9.1,BP\nBH-05,Fine sandstone,156.2,12.4,11.8,Total\nBH-06,Shale,401.9,3.3,4.4,BP\n'); open(at('table.csv'), 'w').write('Customer,Order,Price\nAldous,teapot,18\nZephyrine,copper kettle,64\nMargit,two mugs,12\n'); open(at('noise.bin'), 'wb').write(bytes(range(256)) * 40)
env = dict(os.environ, PYTHIA_HOME=home, XDG_DATA_HOME=home, HF_ENDPOINT='http://127.0.0.1:8971', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1', PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=out, PYTHIA_SELFTEST_PAPERS=desk, PYTHIA_SELFTEST_JS=os.path.join(root, 'desktop', 'tests', 'read.js')); seen, text = 0, ''
for again in ('no', 'yes'):
    app = subprocess.Popen([os.path.join(root, 'target', 'release', 'pythia-desktop' + ('.exe' if os.name == 'nt' else ''))], env=dict(env, PYTHIA_SELFTEST_AGAIN=again), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); stop = threading.Timer(900, app.kill); stop.daemon = True; stop.start()
    while True:
        done = app.poll() is not None
        try: text = open(log, encoding='utf-8', errors='replace').read()
        except OSError: pass
        for l in text[seen:].splitlines(): print(l[:260], flush=True)
        seen = len(text)
        if done: break
        time.sleep(.2)
    print('--- closed'); time.sleep(1)
good = text.count('read: PASSED') == 2; kept = [os.path.join(d, f) for d, _, fs in os.walk(home) for f in fs if os.path.basename(os.path.dirname(d)) == 'read']; chats = [os.path.join(d, f) for d, _, fs in os.walk(home) for f in fs if os.path.basename(d) == 'chats']
whose = {os.path.basename(os.path.dirname(f)) for f in kept}; owners = {os.path.basename(c)[:-5] for c in chats}
for what, sure in (('the text is kept beside its chat, and only there', kept and whose <= owners), ('nothing but the model was asked of the network', all('/resolve/' in a and 'lease' not in a.lower() for a in hub['asked']))): print('ok' if sure else 'FAILED', what, '' if sure else (whose, owners, hub['asked'][-3:])); good = good and bool(sure)
print('READ CHECK', 'PASSED' if good else 'FAILED'); sys.exit(0 if good else 1)
