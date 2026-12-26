// The share card: one prompt, the base model's answer and yours, drawn on a canvas. Nothing is sent anywhere.
const PYTH = ['        ######','      ##########','     ############','    ##############','    ###oo####oo###','    ###oo####oo###','     ############','      ##########','       ########','        ######','         ####','       ## oo','      ## o  o','      ##','      ##','       ##','        ##','       #########','      ###########','  #  ##         ##','   ## ###########','     ###########'];
function shareCard({ prompt, base, yours, model, secs, times, chat, after }) {
  const c = document.createElement('canvas'); c.width = 1600; c.height = 900; const x = c.getContext('2d');
  const font = (w, s) => { x.font = `${w} ${s}px Geist, system-ui, sans-serif`; }, flat = s => s.replace(/\s+/g, ' ').trim();
  const lines = (s, w, max) => {
    const out = []; let l = '';
    for (let t of s.split(' ')) {
      while (x.measureText(t).width > w) { let k = t.length - 1; while (k > 1 && x.measureText(t.slice(0, k)).width > w) k--; if (l) out.push(l); out.push(t.slice(0, k)); l = ''; t = t.slice(k); }
      const n = l ? l + ' ' + t : t; if (x.measureText(n).width > w) { out.push(l); l = t; } else l = n;
    }
    if (l) out.push(l); if (out.length <= max) return out;
    const cut = out.slice(0, max); let e = cut[max - 1]; while (e && x.measureText(e + '…').width > w) e = e.slice(0, -1); cut[max - 1] = e.trimEnd() + '…'; return cut;
  };
  x.fillStyle = '#0c0b0b'; x.fillRect(0, 0, 1600, 900);
  const gl = x.createRadialGradient(1220, 1010, 0, 1220, 1010, 900); gl.addColorStop(0, 'rgba(255,79,0,.42)'); gl.addColorStop(1, 'rgba(255,79,0,0)'); x.fillStyle = gl; x.fillRect(0, 0, 1600, 900);
  PYTH.forEach((r, j) => [...r].forEach((k, i) => { if (k !== ' ') { x.fillStyle = k === 'o' ? '#ff4f00' : '#e9eaec'; x.beginPath(); x.roundRect(1390 + i * 6, 48 + j * 6, 5.2, 5.2, .9); x.fill(); } }));
  x.textBaseline = 'alphabetic'; x.fillStyle = '#8d8f94'; font(500, 30); x.fillText(chat ? 'I asked' : 'I wrote', 80, 92);
  x.fillStyle = '#f1f0ec'; font(600, 54); try { x.letterSpacing = '-1.5px'; } catch (e) {} lines(flat(prompt), 1220, 2).forEach((l, i) => x.fillText(l, 80, 158 + i * 62)); try { x.letterSpacing = '0px'; } catch (e) {}
  const box = (bx, title, body, hot) => {
    x.beginPath(); x.roundRect(bx, 270, 706, 470, 28); x.fillStyle = hot ? '#1c100a' : '#161618'; x.fill(); x.lineWidth = hot ? 4 : 2; x.strokeStyle = hot ? '#ff4f00' : '#2b2c30'; x.stroke();
    x.fillStyle = hot ? '#ff6a24' : '#8d8f94'; font(600, 30); x.fillText(title, bx + 40, 328);
    x.fillStyle = hot ? '#f6f5f1' : '#a9abb0'; let ls = [], s = 0; const t = flat(body) || '(nothing)';
    for (s of [56, 48, 41, 34]) { font(450, s); ls = lines(t, 626, 99); if (ls.length * s * 1.3 <= 366) break; }
    ls = lines(t, 626, Math.floor(366 / (s * 1.3))); ls.forEach((l, i) => x.fillText(l, bx + 40, 356 + s * .8 + i * s * 1.3));
  };
  box(80, 'Before', base, false); box(814, after || 'After, trained on my text', yours, true);
  x.fillStyle = '#f1f0ec'; font(600, 34); x.fillText('pythialearning.fun', 80, 826);
  x.fillStyle = '#a9abb0'; font(450, 28); x.textAlign = 'right';
  x.fillText([model, secs ? `trained on my own computer in ${secs < 90 ? Math.round(secs) + ' s' : Math.round(secs / 60) + ' min'}` : '', times > 1.05 ? `predicts my words ${times.toFixed(1)}× better` : ''].filter(Boolean).join('  ·  '), 1520, 826);
  return c;
}
