"""The real terminal, recorded: every byte it writes, with the time it was written."""
import json, os, pathlib, random, sys, threading, time
import pexpect, pyte
model, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
A = "Write one HTML file: a dragon curve drawn on a canvas, tile by tile, like a checkerboard. Black background, orange (#ff4f00) and white tiles. Animate it until 12 folds and keep the whole curve centered. Only the code."
B = "Code a dragon curve as a checkerboard: one HTML file with a canvas. Each point of the curve is a square tile on a grid, orange #ff4f00 or white in turn, on black. It grows tile by tile, up to 4096 tiles, scaled to fit the window. Only the code."
C = "Write one HTML file that draws the dragon curve with square tiles on a canvas. First compute all 4096 points, then find their min and max to scale and center them, then draw 20 tiles per frame, alternating #ff4f00 and white on a black background. Only the code."
cols, rows = 104, 36
home = os.environ['PYTHIA_HOME']
for i, q in enumerate([A, B, C]):
    ev = []; t0 = time.time(); scr = pyte.Screen(cols, rows); st = pyte.Stream(scr); lock = threading.Lock()
    p = pexpect.spawn('target/release/pythia', ['chat', model, '--cpu', '--temp', '0.2', '--max', '2200'], dimensions=(rows, cols), env={**os.environ, 'TERM': 'xterm-256color', 'COLORTERM': 'truecolor'}, encoding='utf-8', codec_errors='replace')
    def loop():
        while True:
            try: d = p.read_nonblocking(65536, None)
            except Exception: return
            with lock: ev.append([round(time.time() - t0, 3), d]); st.feed(d.replace('\x1b[?2026h', '').replace('\x1b[?2026l', ''))
    threading.Thread(target=loop, daemon=True).start()
    text = lambda: '\n'.join(scr.display)
    def see(w, s):
        t = time.time()
        while time.time() - t < s:
            with lock:
                if w in text(): return True
            time.sleep(.1)
        print('never saw', w); print(text()); return False
    marks = {}
    see('Ask it something', 900); time.sleep(3); marks['type'] = time.time() - t0
    for c in q: p.send(c); time.sleep(random.uniform(.012, .05))
    time.sleep(.6); marks['send'] = time.time() - t0; p.send('\r'); ok = see('tokens a second', 900); marks['done'] = time.time() - t0; time.sleep(2)
    print(i, ok, marks); print(text()); p.send('/quit\r'); time.sleep(3); p.close(force=True)
    (out / f'{i}.json').write_text(json.dumps({'cols': cols, 'rows': rows, 'model': model, 'q': q, 'marks': marks, 'events': ev}))
for f in pathlib.Path(home, 'chats').glob('*.json'): (out / ('chat-' + f.name)).write_text(f.read_text())
