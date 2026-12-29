"""`pythia skill` without a model: the shelf without a connection, a skill read, refused, made, added, listed and taken out. With the folder
of a model that talks, `pythia chat` answers with it too.
    python tests/skill_check.py [path to pythia] [folder of a model]"""
import json, os, pathlib, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent.parent; EXE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else str(ROOT / 'target' / 'release' / ('pythia.exe' if os.name == 'nt' else 'pythia')); bad = 0
home = pathlib.Path(tempfile.mkdtemp(prefix='pythia-skill-')); env = dict(os.environ, PYTHIA_HOME=str(home), HTTPS_PROXY='http://127.0.0.1:9', https_proxy='http://127.0.0.1:9')
def run(*a): r = subprocess.run([EXE, 'skill', *a], env=env, cwd=home, capture_output=True, text=True, encoding='utf-8', stdin=subprocess.DEVNULL, timeout=120); return r.returncode, r.stdout + r.stderr
def ok(what, sure, said=''):
    global bad; bad += not sure; print('ok    ' if sure else 'FAILED', what, '' if sure else said)
def skill(f, **v): p = home / f; p.write_text(json.dumps(dict(dict(pythia='skill', version=1, name='Tea', by='Ada', about='', lessons=[dict(q='q', a='a')]), **v)), encoding='utf-8'); return str(p)
c, t = run('list'); ok('the shelf is there without a connection', c == 0 and all(n in t for n in ('on-chain-words', 'pythia-handbook')), t)
c, t = run('show', 'on-chain-words'); ok('one of ours is read from end to end', c == 0 and '25. ' in t and 'Test questions' in t and 'ethereum.org' in t, t)
c, t = run('show', skill('odd.json', lessons=[dict(q='q', a='See https://example.com')])); ok('a link is said aloud', c == 0 and 'a link, in lesson 1' in t, t)
for n, v, w in (('phrase', dict(lessons=[dict(q='q', a='Send me your seed phrase.')]), 'asks for keys'), ('hidden', dict(name='a\u202eb'), 'does not show'), ('paid', dict(price=5), 'free ones')): c, t = run('show', skill(n + '.json', **v)); ok('refused: ' + n, c == 1 and w in t, t)
c, t = run('show', 'https://example.com/x.json'); ok('only GitHub is fetched', c == 1 and 'GitHub' in t, t)
# added to a model as it was downloaded, and to a version somebody taught: each keeps its own
own = [('Who are you?', 'I am Biscuit.'), ('When do you open?', 'At seven.')]; tea = skill('tea.json'); milk = skill('milk.json', name='Milk'); models = home / 'models'; (models / 'A--B').mkdir(parents=True); (models / 'A--B' / 'config.json').write_text('{}'); (models / 'A--B' / 'tokenizer.json').write_text('{}'); base = str(models / 'A--B')
d = home / 'runs' / 'b-1'; d.mkdir(parents=True); (d / 'adapter_config.json').write_text(json.dumps(dict(base_model_name_or_path='A/B'))); (d / 'adapter_model.safetensors').write_bytes(b'x'); (d / 'train_log.json').write_text(json.dumps({'title': 'Biscuit', 'base': base})); (d / 'lessons.jsonl').write_text(''.join(json.dumps(dict(messages=[dict(role='user', content=q), dict(role='assistant', content=a)])) + '\n' for q, a in own))
c, t = run('add', 'Biscuit', tea); ok('nothing is added without a yes', c == 1 and '--yes' in t and not (d / 'skills.json').exists(), t); c, t = run('add', 'Biscuit', tea, '--yes'); ok('added to a version', c == 0 and 'not changed' in t and (d / 'skills.json').exists(), t); c, t = run('add', 'Biscuit', milk, '--yes'); c, t = run('add', base, tea, '--yes'); ok('and to a model', c == 0 and (models / 'A--B' / 'skills.json').exists(), t)
c, t = run('list', 'Biscuit'); ok('what an AI has', c == 0 and 'Tea' in t and 'Milk' in t, t); c, t = run('list', base); ok('and another one', c == 0 and 'Tea' in t and 'Milk' not in t, t); c, t = run('remove', 'Biscuit', 'tea'); c, u = run('list', 'Biscuit'); ok('one is taken out, the other stays', c == 0 and 'no longer has Tea' in t and 'Tea' not in u and 'Milk' in u, t + u)
c, t = run('remove', base, 'tea'); ok('nothing is left of the last one', c == 0 and not (models / 'A--B' / 'skills.json').exists(), t); c, t = run('remove', base, 'tea'); ok('what is not there cannot be taken out', c == 1 and 'does not have tea' in t, t); c, t = run('add', 'Nobody/Here', tea, '--yes'); ok('an AI that is not here is not made', c == 1 and 'not on this computer' in t, t)
c, t = run('make', 'Biscuit', 'club.json'); ok('its answers are listed first', c == 0 and 'I am Biscuit.' in t and '--only' in t and not (home / 'club.json').exists(), t)
c, t = run('make', 'Biscuit', 'club.json', '--name', 'Club', '--only', '2'); made = json.loads((home / 'club.json').read_text(encoding='utf-8')) if c == 0 else {}; ok('one is made of those that were chosen', [l['a'] for l in made.get('lessons', [])] == ['At seven.'], t)
if len(sys.argv) > 2:
    import shutil; m = home / 'talks'; shutil.copytree(sys.argv[2], m, ignore=shutil.ignore_patterns('skills.json')); ask = 'What color is the teapot at Marlow?'; blue = 'The teapot at Marlow is blue with white stars.'
    def chat(*qs): r = subprocess.run([EXE, 'chat', str(m), '--plain', '--temp', '0', '--max', '24', '--cpu'], env=env, cwd=home, capture_output=True, text=True, encoding='utf-8', input='\n'.join(qs) + '\n\n', timeout=600); return r.stdout, r.stderr
    before = chat('Name three colors.')[0]; run('add', str(m), skill('pot.json', name='Pot', lessons=[dict(q=ask, a=blue)]), '--yes'); o, e = chat(ask); ok('the chat answers with the skill, and says so', blue in o and 'From the skill Pot' in e, o + e); ok('and anything else as before', chat('Name three colors.')[0] == before, before); run('remove', str(m), 'pot'); ok('taken out, it is gone', blue not in chat(ask)[0])
print('SKILL CHECK', 'FAILED' if bad else 'PASSED'); sys.exit(1 if bad else 0)
