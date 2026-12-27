import json, os, subprocess, sys
from PIL import Image
n, of = int(sys.argv[1]), int(sys.argv[2]); os.makedirs('f', exist_ok=True)
for k, (s, i, t, spp) in enumerate(json.load(open('film/jobs.json'))):
    if k % of != n: continue
    subprocess.run(['./target/release/phidias', 'render', f'film/{s}.phi', '-o', 'x.png', '--at', str(t), '--samples', str(spp), '--size', '1920x1080'], check=True)
    Image.open('x.png').convert('RGB').save(f'f/{s}_{i:03d}.jpg', quality=95, subsampling=0)
