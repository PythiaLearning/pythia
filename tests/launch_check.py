"""`pythia launch` in the terminal, against a pretend Pons: a key, a drawing, a name, one launch and no more."""
import os, pathlib, subprocess, sys, tempfile
import fake_pons
root = pathlib.Path(__file__).resolve().parent.parent; exe = str(root / 'target' / 'release' / ('pythia.exe' if os.name == 'nt' else 'pythia')); home = tempfile.mkdtemp(prefix='pythia-launch-'); s = fake_pons.start(8963)
env = {k: v for k, v in os.environ.items() if k != 'PONS_KEY'}; env.update(PYTHIA_HOME=home, PYTHIA_PONS='http://127.0.0.1:8963', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1'); bad = 0
def run(*a, say=''):
    p = subprocess.run([exe, 'launch', *a], input=say, capture_output=True, text=True, encoding='utf-8', env=env, cwd=home, timeout=300); return p.returncode, p.stdout + p.stderr
def ok(n, c, x=''):
    global bad; bad += not c; print('ok    ' if c else 'FAILED', n, '' if c else str(x)[:400], flush=True)
def sent(): return [x for x in fake_pons.log if x[:2] == ('POST', '/launches')]
r = run('a sleepy cat'); ok('no key: it says where to get one', r[0] == 1 and 'pythia launch --key' in r[1], r)
r = run('--key', say='pons_live_wrong_key\n'); ok('a wrong key is not kept', r[0] == 1 and 'does not know this key' in r[1] and not os.path.exists(os.path.join(home, 'pons.key')), r)
r = run('--key', say='pons_live_good_key\n'); ok('a good key is kept', r[0] == 0 and 'It works' in r[1], r)
extra = sys.argv[1:]  # --model DIR, to have it named by a model
r = run('a cat that trades at night', *extra, '--check', say='1\n'); ok('it is drawn, named and checked', r[0] == 0 and 'Pons accepts it' in r[1] and s.image[:4] == b'\x89PNG' and not sent(), r); print(r[1])
drawn = ('--logo', 'pythia-coin.png')
r = run('a cat that trades at night', *extra, *drawn, say='Night Cat, ncat\nno\n'); ok('any other word launches nothing', 'Nothing was launched' in r[1] and not sent(), r)
r = run('a cat that trades at night', *extra, *drawn); ok('nor does an empty line', r[0] == 1 and not sent(), r)
r = run('--name', 'Night Cat', '--symbol', 'ncat', '--logo', 'pythia-coin.png', '--x', '@nightcat', say='NCAT\n'); ok('its ticker launches it, once', r[0] == 0 and 'https://ponsfamily.com/launchpad/0xc0c0' in r[1] and len(sent()) == 1 and sent()[0][2] == {'name': 'Night Cat', 'symbol': 'NCAT', 'socials': {'twitter': 'nightcat'}}, (r, sent()))
r = run('--name', 'Some & Thing', '--symbol', 'X', '--logo', 'pythia-coin.png', say='X\n'); ok('a bad name stops there', r[0] == 1 and 'letters, digits' in r[1], r)
print('LAUNCH CHECK', 'FAILED' if bad else 'PASSED'); sys.exit(1 if bad else 0)
