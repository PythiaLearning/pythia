"""Films the real app (desktop/tests/film.js) on a screen nobody sees, with ffmpeg: python3 desktop/tests/film_check.py OUT_DIR. The token is read on the pretend chain of the tests."""
import os, pathlib, subprocess, sys, tempfile, time
root = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(root / 'tests')); import fake_chain  # noqa: F401 (it serves on import)
out = pathlib.Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True); log = out / 'log.txt'; log.unlink(missing_ok=True); home = tempfile.mkdtemp(prefix='pythia-film-')
W, H = os.environ.get('FILM_SIZE', '2560x1680').split('x')
rec = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'x11grab', '-framerate', '30', '-video_size', f'{W}x{H}', '-i', os.environ['DISPLAY'] + '.0', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '14', '-pix_fmt', 'yuv420p', str(out / 'take.mp4')], stdin=subprocess.PIPE)
t0 = time.time(); (out / 'start.txt').write_text(str(int(t0 * 1000)))
env = dict(os.environ, PYTHIA_HOME=home, XDG_DATA_HOME=home, PYTHIA_RPC='http://127.0.0.1:8961', PYTHIA_ETH_USD='1600', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1', PYTHIA_SELFTEST='1', PYTHIA_SELFTEST_DIR=str(out), PYTHIA_SELFTEST_JS=str(root / 'desktop' / 'tests' / 'film.js'))
app = subprocess.Popen([str(root / 'target' / 'release' / 'pythia-desktop')], env=env); seen = 0; end = time.time() + 1500
while time.time() < end and app.poll() is None:
    lines = log.read_text(encoding='utf-8').splitlines() if log.exists() else []
    for l in lines[seen:]: print(l, flush=True)
    seen = len(lines); time.sleep(.3)
if app.poll() is None: app.kill()
rec.communicate(b'q', timeout=60); print('filmed', (out / 'take.mp4').stat().st_size, flush=True)
