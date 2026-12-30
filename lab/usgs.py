# what the U.S. Geological Survey publishes: which reports are scans, and which carry their text
import subprocess, urllib.request, os, sys, re, json
os.makedirs('u', exist_ok=True)
U = ['https://pubs.usgs.gov/of/1975/0100/report.pdf', 'https://pubs.usgs.gov/of/1977/0050/report.pdf', 'https://pubs.usgs.gov/of/1980/0100/report.pdf', 'https://pubs.usgs.gov/of/1968/0100/report.pdf', 'https://pubs.usgs.gov/wsp/0777/report.pdf', 'https://pubs.usgs.gov/bul/0200/report.pdf', 'https://pubs.usgs.gov/circ/0100/report.pdf', 'https://pubs.usgs.gov/circ/0300/report.pdf', 'https://pubs.usgs.gov/wri/1975/0010/report.pdf', 'https://pubs.usgs.gov/wri/1984/4100/report.pdf', 'https://pubs.usgs.gov/of/1983/0100/report.pdf', 'https://pubs.usgs.gov/of/1985/0150/report.pdf', 'https://pubs.usgs.gov/of/1962/0050/report.pdf', 'https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-copper.pdf', 'https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-lithium.pdf', 'https://pubs.usgs.gov/fs/2024/3052/fs20243052.pdf']
run = lambda *a: subprocess.run(a, capture_output=True, text=True, errors='replace').stdout
for i, u in enumerate(U):
    f = f'u/{i}.pdf'
    try: b = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0 (Pythia test)'}), timeout=60).read()
    except Exception as e: print('==', i, u, 'NO', e); continue
    open(f, 'wb').write(b); n = re.search(r'Pages: +(\d+)', run('pdfinfo', f)); n = int(n[1]) if n else 0; t = run('pdftotext', '-layout', f, '-'); im = run('pdfimages', '-list', f).splitlines()
    print('==', i, u, f'{len(b) / 1e6:.1f} MB', n, 'pages', len(t.split()), 'words of text', 'fonts', len(run('pdffonts', f).splitlines()) - 2, '|', ' '.join(im[2].split()) if len(im) > 2 else ''); print(re.sub(r'\s+', ' ', t)[:300])
Q = 'https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2025-01-01&endtime=2026-01-01&minmagnitude=5'
try: b = urllib.request.urlopen(Q, timeout=60).read(); print('quakes', len(b), b.count(b'\n')); print(b[:600].decode())
except Exception as e: print('quakes NO', e)
import base64
def give(n, b):
    print('@@FILE', n, len(b)); s = base64.b64encode(b).decode()
    for i in range(0, len(s), 8000): print(s[i:i + 8000])
    print('@@END')
for i in (2, 4, 5, 11, 13, 14):
    if os.path.exists(f'u/{i}.pdf'): give(f'{i}.pdf', open(f'u/{i}.pdf', 'rb').read())
give('quakes.csv', urllib.request.urlopen(Q, timeout=60).read())
