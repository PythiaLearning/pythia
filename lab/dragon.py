"""The real terminal, recorded: every byte it writes, with the time it was written."""
import json, os, pathlib, random, sys, threading, time
import pexpect, pyte
model, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
A = "Code a dragon curve in one short HTML file. Canvas, black background, 4096 square tiles, orange #ff4f00 and white like a checkerboard. Turn with ((i & -i) << 1) & i. Compute all the points, scale them to fit the window, then draw 16 tiles per frame. Only the code."
B = "Code a dragon curve made of square tiles, in one short HTML file. 4096 points on a grid, each one a filled square, #ff4f00 when x+y is even, white when it is odd. Black background, centered, scaled to fit the window, 16 more tiles each frame. Only the code, no comments."
C = "Code a checkerboard dragon curve. One short HTML file, one canvas, no comments. 1. Compute 4096 grid points: walk one step, then turn left or right with ((i & -i) << 1) & i. 2. Scale and center them. 3. Draw 16 squares per frame, #ff4f00 or white by (x + y) % 2, on black. Only the code."
cols, rows = 104, 36
home = os.environ['PYTHIA_HOME']
for i, q in enumerate([A, B, C, A, B, C, A, B, C, C]):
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
    print(i, ok, marks); p.send('/quit\r'); time.sleep(3); p.close(force=True)
    (out / f'{i}.json').write_text(json.dumps({'cols': cols, 'rows': rows, 'model': model, 'q': q, 'marks': marks, 'events': ev}))
for f in pathlib.Path(home, 'chats').glob('*.json'): (out / ('chat-' + f.name)).write_text(f.read_text())
import base64, zlib
for f in sorted(out.glob('*.json')):
    b = base64.b64encode(zlib.compress(f.read_bytes(), 9)).decode(); print('FILE', f.name, len(b))
    for k in range(0, len(b), 3000): print('B64', b[k:k + 3000])
print('END')
