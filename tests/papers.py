"""Small documents made here, for the tests: a .pdf with its own pages and fonts, a .docx, a page that is only a picture."""
import re, zipfile, zlib
W = dict(zip(range(32, 127), [278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278]+[556]*10+[278,278,584,584,584,556,1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,278,556,500,722,500,500,500,334,260,334,584]))
def width(t, z): return sum(W.get(ord(c), 556) for c in t) * z / 1000
def blocks(md):
    """Markdown as (size, bold, text) paragraphs, a table row by row."""
    for b in re.split(r'\n\s*\n', md.strip()):
        h = re.match(r'(#+) (.*)', b); t = b.replace('**', '')
        if h: yield {1: 20, 2: 14}.get(len(h[1]), 12), True, [h[2]]
        elif b.startswith('|'): yield 11, False, [[c.strip() for c in l.strip('|').split('|')] for l in t.split('\n') if not re.match(r'\|[-|]+\|$', l)]
        elif b.startswith('- '): yield from ((11, False, ['\u2022 ' + l[2:]]) for l in t.split('\n'))
        else: yield 11, False, [' '.join(t.split('\n'))]
def pdf(path, md, foot='Residential lease, 27B Alder Row', size=(595, 842), key=False):
    pages, ops, y = [], [], size[1] - 80
    def show(x, y, z, bold, t): ops.append('BT /F%d %g Tf 1 0 0 1 %g %g Tm (%s) Tj ET' % (2 if bold else 1, z, x, y, re.sub(r'([()\\])', r'\\\1', t)))
    def turn():
        nonlocal ops, y
        if ops: ops.append('BT /F1 9 Tf 1 0 0 1 70 40 Tm (%s) Tj ET BT /F1 9 Tf 1 0 0 1 %g 40 Tm (%d) Tj ET' % (foot, size[0] - 80, len(pages) + 1)); pages.append('\n'.join(ops))
        ops, y = [], size[1] - 80
    for z, bold, ls in blocks(md):
        if bold: y -= z * .8
        for l in ls:
            if isinstance(l, list):
                if y < 80: turn()
                for i, c in enumerate(l): show(70 + 150 * i, y, z, False, c)
                y -= z * 1.4; continue
            line = ''
            for w in l.split(' ') + [None]:
                if w is None or width(line + ' ' + w, z) > size[0] - 150:
                    if y < 80: turn()
                    show(70, y, z, bold, line); y -= z * 1.4; line = w or ''
                else: line = (line + ' ' + w).strip()
        y -= z * .6
    turn(); objs = ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [%s] /Count %d >>' % (' '.join('%d 0 R' % (5 + 2 * i) for i in range(len(pages))), len(pages)), '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>', '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>']
    for i, p in enumerate(pages): c = zlib.compress(p.encode('cp1252', 'replace')); objs += ['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents %d 0 R >>' % (*size, 6 + 2 * i), (b'<< /Length %d /Filter /FlateDecode >>\nstream\n' % len(c)) + c + b'\nendstream']
    if key: objs.append('<< /Filter /Standard /V 2 /R 3 /Length 128 /P -4 /O <%s> /U <%s> >>' % ('11' * 32, '22' * 32)) # a password nobody has
    return write(path, objs, '/Encrypt %d 0 R /ID [<01><01>]' % len(objs) if key else '')
def write(path, objs, more=''):
    out = b'%PDF-1.4\n'; at = []
    for i, o in enumerate(objs): at.append(len(out)); out += b'%d 0 obj\n' % (i + 1) + (o.encode('cp1252') if isinstance(o, str) else o) + b'\nendobj\n'
    x = len(out); out += b'xref\n0 %d\n0000000000 65535 f \n' % (len(objs) + 1) + b''.join(b'%010d 00000 n \n' % a for a in at) + b'trailer\n<< /Size %d /Root 1 0 R %s >>\nstartxref\n%d\n%%%%EOF\n' % (len(objs) + 1, more.encode(), x); open(path, 'wb').write(out); return path
def scan(path):
    """Pages that are only pictures, as a scanner makes them."""
    im = zlib.compress(b'\x80' * 1000); c = b'q 595 0 0 842 0 0 cm /Im0 Do Q'
    return write(path, ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [3 0 R] /Count 1 >>', '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>', b'<< /Length %d >>\nstream\n' % len(c) + c + b'\nendstream', b'<< /Type /XObject /Subtype /Image /Width 40 /Height 25 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n' % len(im) + im + b'\nendstream'])
def page(path, png):
    """One page that is this picture, black on white, as it is in the .png."""
    b = open(png, 'rb').read(); at, im, w, h = 8, b'', 0, 0
    while at < len(b):
        n = int.from_bytes(b[at:at + 4], 'big'); kind, body = b[at + 4:at + 8], b[at + 8:at + 8 + n]; at += 12 + n
        if kind == b'IHDR': w, h, bits, color = int.from_bytes(body[:4], 'big'), int.from_bytes(body[4:8], 'big'), body[8], body[9]; assert (bits, color, body[12]) == (1, 0, 0)
        if kind == b'IDAT': im += body
    x, y = w * .36, h * .36; c = b'q %f 0 0 %f 0 0 cm /Im0 Do Q' % (x, y)
    return write(path, ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [3 0 R] /Count 1 >>', '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %f %f] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>' % (x, y), b'<< /Length %d >>\nstream\n' % len(c) + c + b'\nendstream', b'<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 1 /BitsPerComponent 1 /Columns %d >> /Length %d >>\nstream\n' % (w, h, w, len(im)) + im + b'\nendstream'])
def docx(path, md):
    e = lambda t: t.replace('&', '&amp;').replace('<', '&lt;'); body = ''
    for z, bold, ls in blocks(md):
        for l in ls: body += '<w:tbl><w:tr>%s</w:tr></w:tbl>' % ''.join('<w:tc><w:p><w:r><w:t>%s</w:t></w:r></w:p></w:tc>' % e(c) for c in l) if isinstance(l, list) else '<w:p>%s<w:r><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % ('<w:pPr><w:pStyle w:val="Heading%d"/></w:pPr>' % (1 if z == 20 else 2) if bold else '', e(l))
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', '<Types/>'); z.writestr('word/styles.xml', '<w:styles %s><w:style w:styleId="Heading1"><w:name w:val="heading 1"/></w:style><w:style w:styleId="Heading2"><w:name w:val="heading 2"/></w:style></w:styles>' % ns); z.writestr('word/document.xml', '<w:document %s><w:body>%s</w:body></w:document>' % (ns, body))
    return path
