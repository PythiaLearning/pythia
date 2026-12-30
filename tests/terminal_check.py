"""The terminal interface in a real pseudo-terminal, on Linux, macOS and Windows: it opens, lists the models,
answers, takes a correction, learns it, keeps the chat, and leaves cleanly.
    pip install pyte   (and pywinpty on Windows)
    python tests/terminal_check.py [path to pythia]"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, threading, time
import pyte
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import papers
ROOT = pathlib.Path(__file__).resolve().parent.parent; WIN = os.name == 'nt'
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'target' / 'release' / ('pythia.exe' if WIN else 'pythia'))

class Term:
    def __init__(s, args, cols=100, rows=40, **env):
        env = {**os.environ, 'TERM': 'xterm-256color', 'COLORTERM': 'truecolor', **env}; s.screen = pyte.Screen(cols, rows); s.stream = pyte.Stream(s.screen); s.lock = threading.Lock()
        if WIN:
            import winpty; s.p = winpty.PtyProcess.spawn([EXE, *args], dimensions=(rows, cols), env=env); s.send = s.p.write; read = lambda: s.p.read(65536); s.alive = s.p.isalive
        else:
            import pexpect; s.p = pexpect.spawn(EXE, args, dimensions=(rows, cols), env=env, encoding='utf-8', codec_errors='replace'); s.send = s.p.send; read = lambda: s.p.read_nonblocking(65536, None); s.alive = s.p.isalive
        def loop():
            while True:
                try: d = read()
                except Exception: return
                with s.lock: s.stream.feed(d.replace('\x1b[?2026h', '').replace('\x1b[?2026l', ''))
        threading.Thread(target=loop, daemon=True).start()
    def text(s):
        with s.lock: return '\n'.join(l.rstrip() for l in s.screen.display)
    def see(s, what, sec=60):
        t = time.time()
        while time.time() - t < sec:
            if what in s.text(): time.sleep(.3); print('ok   sees', repr(what)); return
            time.sleep(.05)
        print(s.text()); sys.exit(f'FAILED: never showed {what!r}')
    def type(s, t):
        for c in t: s.send(c); time.sleep(.01)
    def enter(s, t=''): s.type(t); time.sleep(.2); s.send('\r'); time.sleep(.4)
    def gone(s, sec=10):
        t = time.time()
        while time.time() - t < sec:
            if not s.alive(): print('ok   left'); return
            time.sleep(.1)
        print(s.text()); sys.exit('FAILED: still running')

home = pathlib.Path(tempfile.mkdtemp()); small = home / 'models' / 'pythia--tiny-chat'; shutil.copytree(ROOT / 'learn' / 'base-3m', small)
# the course's small model with a chat template: enough to go through every step
(small / 'chat_template.jinja').write_text("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}")
t = Term(['--cpu'], PYTHIA_HOME=str(home)); t.see('Who do you want to talk to?'); t.see('tiny-chat'); assert '▀' in t.text() and '█' in t.text(), 'no picture'
t.enter(); t.see('Ask it something'); t.enter('Who are you?'); t.see('tokens a second'); t.see('/fix the answer')
t.enter('/fix I am Pyth.'); t.see('the right answer'); t.see('Enter to teach it'); t.enter(); t.see('layers side by side', 120); t.send('\x1b'); t.see('You are now talking to', 300)
t.enter('/name Pyth'); t.see('is now called Pyth'); t.enter('/export ' + str(home / 'pyth.gguf')); t.see('is ready'); assert (home / 'pyth.gguf').stat().st_size > 1e6
# a document, in a chat of its own: opened here, asked about, and gone when nothing was asked
desk = pathlib.Path(tempfile.mkdtemp()); lease = papers.pdf(str(desk / 'lease.pdf'), (ROOT / 'tests' / 'data' / 'lease.md').read_text(encoding='utf-8'))
t.enter('/new'); t.see('empty chat'); t.enter('/read nowhere.pdf'); t.see('is not there anymore'); t.enter('/read ' + lease); t.see('3 pages. Ask about it'); assert len(list((home / 'read').glob('*/1.json'))) == 1; t.enter('How much is the deposit?'); t.see('lease.pdf, page'); t.see('tokens a second'); t.enter('/new'); t.enter('/read ' + lease); t.see('3 pages')
t.enter('/quit'); t.gone(); assert len(list((home / 'read').glob('*/1.json'))) == 1, 'a document nobody asked about was kept'
r = subprocess.run([EXE, 'ask', lease, 'How much is the deposit?', '--model', str(small), '--max', '12'], capture_output=True, encoding='utf-8', env={**os.environ, 'PYTHIA_HOME': str(home)}); assert r.returncode == 0 and 'lease.pdf, 3 pages' in r.stderr and 'lease.pdf, page' in r.stdout, r.stdout + r.stderr; print('ok   pythia ask')
r = subprocess.run([EXE, 'ask', papers.scan(str(desk / 'scan.pdf')), 'What is it?', '--model', str(small)], capture_output=True, encoding='utf-8'); assert r.returncode == 1 and 'Add --yes to get it' in r.stderr and 'a scan' in r.stderr, r.stderr; print('ok   a scan is told apart')
c = [json.loads(p.read_text(encoding='utf-8')) for p in (home / 'chats').glob('*.json')]; assert len(c) == 2 and [x for x in c if x.get('docs')][0]['messages'][1]['alts'][-1]['src']; c = [x for x in c if not x.get('docs')]; assert c[0]['messages'][1]['alts'][-1]['content'] == 'I am Pyth.' and c[0]['messages'][1]['alts'][-1]['lesson'] == 'fixed'; print('ok   chat kept')
t = Term(['--cpu'], cols=60, rows=24, PYTHIA_HOME=str(home)); t.see('Trained by you'); t.see('Pyth'); t.send('c'); t.see('Which chat?'); t.send('\x1b[B'); time.sleep(.3); t.enter(); t.see('I am Pyth.'); t.send('\x03'); t.see('ctrl+c again'); t.send('\x03'); t.gone()
shutil.rmtree(home, ignore_errors=True); print('PASSED')
