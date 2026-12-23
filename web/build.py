import json, base64, os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); os.makedirs('dist', exist_ok=True)
from safetensors.numpy import load_file, save
src = sys.argv[1] if len(sys.argv) > 1 else '../learn/base-3m'  # any small model folder
fill = json.load(open('fill.json')) if os.path.exists('fill.json') else {}
w = {k: v.astype('float16') for k, v in load_file(f'{src}/model.safetensors').items()}
st = save(w, metadata={'format': 'pt'})
cfg = json.load(open(f'{src}/config.json')); tok = json.load(open(f'{src}/tokenizer.json'))
# one JSON file: the artifact host serves JSON to every visitor (binary files only as downloads)
json.dump({'config': cfg, 'tokenizer': tok, 'weights': base64.b64encode(st).decode()}, open('dist/model.json', 'w'), separators=(',', ':'))
for f in ('model.bin', 'model-meta.json'):
    if os.path.exists('dist/' + f): os.remove('dist/' + f)
shutil.copy('../target/wasm32-unknown-unknown/release/pythia_wasm.wasm', 'dist/pythia.wasm')
# one file, several pages: the nav switches <main class="page"> blocks by the #/name in the address
PAGES = {'home': ['_home', '_app', '_explore'], 'download': ['_download'], 'engine': ['_arch', '_proof', '_open'],
         'try': ['_live', '_learn'], 'learn': ['_course'], 'roadmap': ['_roadmap'], 'token': ['_token']}
def page(name, parts):
    body = ''.join(open(p + '.html').read() for p in parts)
    if name not in ('home', 'download', 'learn', 'roadmap'):  # the page's first heading is its title
        body = body.replace('<h2>', '<h1 class="h1">', 1).replace('</h2>', '</h1>', 1)
    return f'<main class="page" data-page="{name}">{body}</main>\n'
html = (open('_head.html').read() + open('_nav.html').read() + ''.join(page(n, p) for n, p in PAGES.items())
        + open('_footer.html').read() + open('_ask.html').read() + open('_fx.html').read()
        + open('_scripts.html').read().replace('__SAMPLES__', open('_samples.js').read()) + open('_router.html').read() + open('_hot.html').read())
fill.setdefault('__WASM_MB__', f"{os.path.getsize('dist/pythia.wasm') / 1e6:.1f}")
bin_ = '../target/release/pythia'
if os.path.exists(bin_): fill.setdefault('__BIN_MB__', f"{os.path.getsize(bin_) / 1e6:.0f}")
fill.setdefault('__PYTH_SMALL__', open('_pyth.svg').read())
import re as _re
_t = [[int(x), int(y), 1 if f.startswith('#') else 0, float(o or 1)] for x, y, f, _o, o in _re.findall(r'<rect x="(\d+)" y="(\d+)" width=".86" height=".86" rx=".14" fill="([^"]+)"( fill-opacity="([\d.]+)")?', open('_pyth.svg').read())]
fill.setdefault('__PYTH_TILES__', json.dumps(_t, separators=(',', ':')))
fill.setdefault('__MARK__', open('../brand/pythia-mark.svg').read().replace('<svg xmlns="http://www.w3.org/2000/svg"', '<svg'))
for f in os.listdir('shots') if os.path.isdir('shots') else []: shutil.copy('shots/' + f, 'dist/' + f)
shutil.copy('../brand/og-image.png', 'dist/og-image.png')  # social card; make its URL absolute once the site has a domain
for k, v in fill.items(): html = html.replace(k, str(v))
open('dist/index.html', 'w').write(html)
left = sorted(set(x for x in __import__('re').findall(r'__[A-Z_]+__', html)))
print({f: os.path.getsize('dist/' + f) for f in os.listdir('dist')}, 'unfilled:', left)
