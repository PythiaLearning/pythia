"""The studio of Phidias, in one folder: the page, the engine, the scenes and the list of words.

python3 build.py                  into the desktop app (desktop/ui/studio), after ../build-wasm.sh
python3 build.py FOLDER FONTS     anywhere else; FONTS is where geist.woff2 and geist-mono.woff2 are, seen from the page
"""
import json, os, re, shutil, hashlib, sys
H = os.path.dirname(os.path.abspath(__file__)); D = sys.argv[1] if len(sys.argv) > 1 else f'{H}/../../../desktop/ui/studio'; os.makedirs(D, exist_ok=True)
FONTS = [f'{sys.argv[2]}/{f}' for f in ('geist.woff2', 'geist-mono.woff2')] if len(sys.argv) > 2 else ['../fonts/Geist-Variable.woff2', '../fonts/GeistMono-Variable.woff2']
S = [('pyth', 'Pyth', 0), ('vase', 'Still life', 0), ('waves', 'Waves', .6), ('type', 'Letters', 0), ('matter', 'Matters', 0), ('assemble', 'Assembly', 2.2)]
T = [('Shapes', [('box 1 2 1 round 0.1', 'width, height, depth'), ('ball 0.5', 'its radius'), ('cylinder 0.5 2 top 0.2', 'radius, height, and the radius at the top'), ('capsule 0.2 1   torus 0.5 0.1', 'radius, then height or thickness'), ('text "HELLO" height 1 depth 0.3 bevel 0.03', 'letters with a thickness; | starts a new line'), ('tube 0 0 0, 1 2 0, 3 2 1 thick 0.1 0.02', 'through points; thick can change on the way'), ('lathe 0 0, 1 0, 0.5 2 curve', 'a profile, distance and height, turned around'), ('path "M0 0L10 0L5 8Z" height 1 depth 0.2', 'any SVG path, so any logo')]),
 ('Where', [('at x y z   turn 45   turn x y z   scale 2', 'after any shape or group'), ('sit', 'puts its lowest point on the height given'), ('group at 2 0 0 { … }', 'several things as one'), ('repeat 10 as i { box 1 at i 0 0 }', 'i goes 0, 1, 2…'), ('shape tree h { … }   tree 3 at 1 0 0', 'a shape of your own, with its numbers'), ('pixels { "#o#" "#" { box .9 } "o" { ball .4 } }', 'a drawing in signs, each one a shape')]),
 ('Matter', [('gold = metal #f3b52c rough 0.2', 'a name for it, to write after a shape'), ('matte plastic paint ceramic clay velvet', 'solid ones'), ('metal mirror glass wax glow', 'glow #ff4f00 5 is a lamp of any shape'), ('wood marble noise checker lines', 'a pattern: plastic white marble #333 1'), ('rough coat ior deep soft bump fade', 'to go further')]),
 ('Light and camera', [('camera 5 3 8 look 0 1 0 lens 50 blur 0.1 focus 0 1 0', 'from, towards, and what is sharp'), ('sky studio   sky day   sky #top #side #below', 'the light all around'), ('panel -1 1 0.5 size 0.5 strength 5', 'a soft lamp in the sky, by its direction'), ('light 0 5 0 look 0 0 0 size 2 strength 20', 'a lamp in the scene'), ('sun 1 2 1 strength 3   back #111', 'the sun, and what is behind')]),
 ('Time', [('seconds 4   fps 30', 'makes it a film'), ('t   T', 'the seconds so far, and the part of the film gone by'), ('ease(t,0,1) pop(t,0,1) spring(t,0,1)', 'from 0 to 1 between two times'), ('drop(t,0,1)', 'from 1 to 0, with bounces'), ('sin cos rand noise smooth mix len', 'and the usual ones')])]
esc = lambda s: s.replace('&', '&amp;').replace('<', '&lt;'); help_ = ''.join(f'<h3>{h}</h3><table>' + ''.join(f'<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>' for a, b in r) + '</table>' for h, r in T)
tight = lambda s: re.sub(r'[ \t]+', ' ', re.sub(r'\n\s*', '\n', re.sub(r'(^|\s)//[^\n]*', '', s))).strip()  # without the notes
js = lambda o: json.dumps(o, ensure_ascii=False).replace('</', '<\\/'); p = open(f'{H}/page.html').read(); s = open(f'{H}/studio.js').read()
card = open(f'{H}/card.js').read()
for k in ('trace', 'develop', 'show'): card = card.replace(f'__{k.upper()}__', js(tight(open(f'{H}/../src/{k}.wgsl').read())))
s = s.replace('__SCENES__', js([dict(id=i, name=n, at=a, text=open(f'{H}/../scenes/{i}.phi').read()) for i, n, a in S])).replace('__HELP__', js(help_)).replace('__GUIDE__', js(open(f'{H}/../WORDS.md').read())).replace('__MP4__', open(f'{H}/mp4.js').read()).replace('__CARD__', card)
v = hashlib.sha1(b''.join(open(f'{H}/{f}', 'rb').read() for f in ('../phidias.wasm', 'studio.js', 'worker.js', 'card.js', '../WORDS.md'))).hexdigest()[:8]
p = p.replace('fonts/geist.woff2', FONTS[0]).replace('fonts/geist-mono.woff2', FONTS[1]).replace('studio.js', f'studio.js?v={v}')
for f, t in (('index.html', p), ('studio.js', s.replace('__V__', v))): open(f'{D}/{f}', 'w').write(t)
shutil.copy(f'{H}/worker.js', D); shutil.copy(f'{H}/../phidias.wasm', D); print({f: os.path.getsize(f'{D}/{f}') for f in sorted(os.listdir(D)) if os.path.isfile(f'{D}/{f}')})
