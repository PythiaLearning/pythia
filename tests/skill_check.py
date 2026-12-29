"""`pythia skill` without a model: the shelf without a connection, a skill read, refused, made, listed and taken out. How an AI learns
one is played in the window of the app, by desktop/tests/skill_check.py.
    python tests/skill_check.py [path to pythia]"""
import json, os, pathlib, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent.parent; EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'target' / 'release' / ('pythia.exe' if os.name == 'nt' else 'pythia')); bad = 0
home = pathlib.Path(tempfile.mkdtemp(prefix='pythia-skill-')); env = dict(os.environ, PYTHIA_HOME=str(home), HTTPS_PROXY='http://127.0.0.1:9', https_proxy='http://127.0.0.1:9')
def run(*a): r = subprocess.run([EXE, 'skill', *a], env=env, cwd=home, capture_output=True, text=True, encoding='utf-8', stdin=subprocess.DEVNULL, timeout=120); return r.returncode, r.stdout + r.stderr
def ok(what, sure, said=''):
    global bad; bad += not sure; print('ok    ' if sure else 'FAILED', what, '' if sure else said)
def skill(f, **v): p = home / f; p.write_text(json.dumps(dict(dict(pythia='skill', version=1, name='Tea', by='Ada', about='', lessons=[dict(q='q', a='a')]), **v)), encoding='utf-8'); return str(p)
c, t = run('list'); ok('the shelf is there without a connection', c == 0 and all(n in t for n in ('on-chain-words', 'pythia-handbook')), t)
c, t = run('show', 'on-chain-words'); ok('one of ours is read from end to end', c == 0 and '25. ' in t and 'never learned' in t and 'ethereum.org' in t, t)
c, t = run('show', skill('odd.json', lessons=[dict(q='q', a='See https://example.com')])); ok('a link is said aloud', c == 0 and 'a link, in lesson 1' in t, t)
for n, v, w in (('phrase', dict(lessons=[dict(q='q', a='Send me your seed phrase.')]), 'asks for keys'), ('hidden', dict(name='a\u202eb'), 'does not show'), ('paid', dict(price=5), 'free ones')): c, t = run('show', skill(n + '.json', **v)); ok('refused: ' + n, c == 1 and w in t, t)
c, t = run('show', 'https://example.com/x.json'); ok('only GitHub is fetched', c == 1 and 'GitHub' in t, t)
# a version somebody taught, twice: before and after a skill
def version(n, title, frm, skills, own):
    d = home / 'runs' / n; d.mkdir(parents=True); (d / 'adapter_config.json').write_text(json.dumps(dict(base_model_name_or_path='A/B'))); (d / 'adapter_model.safetensors').write_bytes(b'x'); (d / 'train_log.json').write_text(json.dumps({'title': title, 'from': frm, 'base': str(home / 'base')}))
    (d / 'lessons.jsonl').write_text(''.join(json.dumps(dict(messages=[dict(role='user', content=q), dict(role='assistant', content=a)])) + '\n' for q, a in own)); skills and (d / 'skills.json').write_text(json.dumps(dict(skills=skills))); return str(d)
(home / 'base').mkdir(); (home / 'base' / 'config.json').write_text('{}'); own = [('Who are you?', 'I am Biscuit.'), ('When do you open?', 'At seven.')]; tea = json.loads(pathlib.Path(skill('tea.json')).read_text()); one = version('b-1', 'Biscuit', '', [], own); version('b-2', 'Biscuit 2', one, [tea], own)
c, t = run('list', 'Biscuit 2'); ok('what an AI has', c == 0 and 'Tea' in t, t); c, t = run('make', 'Biscuit', 'club.json'); ok('its answers are listed first', c == 0 and 'I am Biscuit.' in t and '--only' in t and not (home / 'club.json').exists(), t)
c, t = run('make', 'Biscuit', 'club.json', '--name', 'Club', '--only', '2'); made = json.loads((home / 'club.json').read_text(encoding='utf-8')) if c == 0 else {}; ok('one is made of those that were chosen', [l['a'] for l in made.get('lessons', [])] == ['At seven.'], t)
c, t = run('remove', 'Biscuit 2', 'tea', '--yes'); left = sorted((home / 'runs').iterdir()); new = [d for d in left if d.name not in ('b-1', 'b-2')]; ok('taking it out goes back to the version before, under the same name', c == 0 and len(new) == 1 and not (new[0] / 'skills.json').exists() and json.loads((new[0] / 'train_log.json').read_text())['title'] == 'Biscuit 2', t)
print('SKILL CHECK', 'FAILED' if bad else 'PASSED'); sys.exit(1 if bad else 0)
