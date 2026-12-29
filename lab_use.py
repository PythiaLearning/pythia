# what a user does: the terminal, the large model from its name, two questions; then the same model in the app; then computers that are too small
import os, subprocess, sys, time; root = os.getcwd(); os.environ['PYTHIA_KIND'] = 'avx2'; src = open('tests/terminal_check.py').read().split('home = pathlib')[0]; sys.argv = ['x', root + '/target/release/pythia']; __file__ = root + '/tests/terminal_check.py'; exec(src)
R = 'Qwen/Qwen3-30B-A3B-Instruct-2507'; data = os.path.expanduser('~/data'); home = data + '/ai.pythia.desktop'; os.makedirs(home, exist_ok=True)
t0 = time.time(); t = Term([], PYTHIA_HOME=home, rows=46); t.see('Who do you want to talk to?'); print(t.text()); t.see('Qwen3-30B-A3B'); t.send('\x03'); time.sleep(.5); t.send('\x03'); t.gone()
t = Term(['chat', R], PYTHIA_HOME=home, rows=46); t.see('Getting'); time.sleep(20); print(t.text()); t.see('Ask it something', 2400); print(f'--- downloaded and opened in {time.time() - t0:.0f} s'); print(t.text())
def ask(q, sec=900):
    t.enter(q); t1 = time.time()
    while time.time() - t1 < sec:
        time.sleep(1); x = t.text()
        if x.count('tokens a second') and '/fix the answer' in x and time.time() - t1 > 5: break
    print(f'--- {q} ({time.time() - t1:.0f} s)'); print(t.text())
ask('What is the capital of Australia, and why is it not Sydney?'); ask('Now say it as a haiku.'); ask('/fix It is Canberra.'); t.send('\r'); time.sleep(5); print(t.text()); t.enter('/quit'); time.sleep(3)
print('=== a computer with 8 GB, before the download'); r = subprocess.run([EXE, 'generate', R, '--prompt', 'hi'], env=dict(os.environ, PYTHIA_MEMORY='8'), capture_output=True, text=True, cwd='/tmp'); print(r.returncode, r.stderr.strip()[-400:])
print('=== the model is there, 3 GB are free'); r = subprocess.run([EXE, 'generate', f'{home}/models/{R.replace("/", "--")}', '--prompt', 'hi'], env=dict(os.environ, PYTHIA_MEMORY='3'), capture_output=True, text=True); print(r.returncode, r.stderr.strip()[-400:])
print('=== a conversation in one go, bare lines'); q = 'Write a Rust function that returns the n-th Fibonacci number, and explain it in two sentences.\nExplique en trois phrases ce qu\'est un mélange d\'experts dans un modèle de langage.\nA train leaves at 14:35 and arrives at 17:10. It stops for 12 minutes on the way. How long does it move?\n\n'
r = subprocess.run([EXE, 'chat', f'{home}/models/{R.replace("/", "--")}', '--plain', '--temp', '0', '--max', '260'], input=q, capture_output=True, text=True); print(r.stdout); print(r.stderr[-300:])
print('=== the app', flush=True); subprocess.run(['xvfb-run', '-a', '-s', '-screen 0 1280x860x24', sys.executable, 'desktop/tests/large_check.py', data, R, '/tmp/large'])
