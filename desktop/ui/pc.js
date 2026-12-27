'use strict';
// Can my PC train AI? A real training run of a few seconds, then one picture to post.
const span = s => s < 90 ? [Math.max(1, Math.round(s)), 'second'] : s < 5400 ? [Math.round(s / 60), 'minute'] : [Math.round(s / 3600), 'hour'], spell = s => { const [n, u] = span(s); return `${n} ${u}${n > 1 ? 's' : ''}`; };
const chip = n => (n || '').replace(/^NVIDIA (GeForce )?|^AMD (Radeon )?(?=RX|R9|Pro)|\(TM\)|\(R\)| Graphics$| \(RADV.*\)$/g, '').trim();
/** Each square is as large as the model it stands for. */
function pcCard(r, skin = SKIN) {
  const c = document.createElement('canvas'); c.width = 1600; c.height = 900; const x = c.getContext('2d'), font = (w, s, l = 0) => { x.font = `${w} ${s}px Geist, system-ui, sans-serif`; try { x.letterSpacing = l + 'px'; } catch (e) {} }, fit = (t, w) => { if (x.measureText(t).width <= w) return t; while (t && x.measureText(t + '…').width > w) t = t.slice(0, -1); return t.trimEnd() + '…'; };
  x.fillStyle = '#0c0b0b'; x.fillRect(0, 0, 1600, 900); drawPyth(x, 1352, 60, 8.6, skin); x.textBaseline = 'alphabetic';
  x.fillStyle = '#a9abb0'; font(560, 46, -1.2); x.fillText('Can my PC train AI?', 78, 112); x.fillStyle = '#f4f3ee'; font(660, 164, -8.5); x.fillText(r.most ? `Yes. Up to ${r.most}.` : 'Not yet.', 70, 268);
  const S = r.sizes.map(s => ({ ...s, w: Math.sqrt(s.b / 8.03) * 316 })), base = 706; let X = 93; for (const s of S) {
    const y = base - s.w; x.beginPath(); x.roundRect(s.fits ? X : X + 1.5, s.fits ? y : y + 1.5, s.fits ? s.w : s.w - 3, s.fits ? s.w : s.w - 3, Math.min(20, s.w * .14)); if (s.fits) { x.fillStyle = s.name === r.most ? '#ff4f00' : '#ecebe6'; x.fill(); } else { x.strokeStyle = '#44464d'; x.lineWidth = 3; x.stroke(); }
    font(560, 27, -.4); x.textAlign = 'center'; x.fillStyle = s.fits ? '#f1f0ec' : '#777981'; const lw = x.measureText(s.name).width; x.fillText(s.name, X + s.w / 2, base + 42); s.x = X; X += Math.max(s.w, lw - 6) + 30; }
  x.textAlign = 'left'; const L = 1142, [n, u] = span(r.book_s); x.fillStyle = '#f4f3ee'; font(650, 92, -4); const t = Math.round(r.tok_s).toLocaleString('en-US'); x.fillText(t, L - 3, 462); x.fillStyle = '#a9abb0'; font(450, 27, -.3); x.fillText('tokens a second, 135M model', L, 502);
  x.fillStyle = '#f4f3ee'; font(650, 92, -4); x.fillText(String(n), L - 3, 624); const nw = x.measureText(String(n)).width; font(600, 44, -1.4); x.fillText(u + (n > 1 ? 's' : ''), L + nw + 14, 624); x.fillStyle = '#a9abb0'; font(450, 27, -.3); x.fillText('to learn from a 300-page book', L, 664);
  const hw = r.used === 'gpu' ? [chip(r.gpu), r.gpu_gb && r.gpu_kind === 'discrete' ? `${r.gpu_gb} GB` : ''] : [r.cpu || 'Processor only', r.ram_gb ? `${r.ram_gb} GB of memory` : '']; x.fillStyle = '#f1f0ec'; font(600, 34, -.8); x.fillText(fit(hw.filter(Boolean).join(', '), 1000), 80, 836); x.textAlign = 'right'; x.fillText('pythialearning.fun', 1520, 836); x.textAlign = 'left';
  return c;
}
if (typeof invoke !== 'undefined' && $('pcBox')) {
  let last = null, live = 0;
  const say = s => { $('pcMsg').textContent = s; }, shut = () => { live++; $('pcBox').hidden = true; };
  const blob = () => new Promise(r => pcCard(last).toBlob(r, 'image/png')), words = r => `Can my PC train AI?\n\n${r.most ? `Yes, up to ${r.most}.` : 'Not yet.'}\n\n${r.used === 'gpu' ? chip(r.gpu) : r.cpu || 'No graphics card'}, ${Math.round(r.tok_s).toLocaleString('en-US')} tokens a second.\n\nWhat about yours?\npythialearning.fun`;
  const paint = async () => { await Promise.all(['450 27px Geist', '560 46px Geist', '600 34px Geist', '660 164px Geist'].map(f => document.fonts.load(f))); const c = $('pcCanvas'); c.width = 1600; c.height = 900; c.getContext('2d').drawImage(pcCard(last), 0, 0); };
  async function test() {
    const id = ++live; $('pcBox').hidden = false; $('pcDone').hidden = true; $('pcRun').hidden = false; $('pcGo').hidden = true; $('pcBar').style.transform = 'scaleX(.02)'; $('pcStage').textContent = 'Looking at the hardware'; say('');
    const r = await invoke('pc_test').catch(e => { if (id === live) { $('pcStage').textContent = String(e); $('pcGo').hidden = false; } return null; }); if (!r) return; last = r; if (id !== live) return;
    await paint(); $('pcRun').hidden = true; $('pcDone').hidden = false; say(r.most ? `${r.most} is what its ${r.used === 'gpu' ? 'graphics card' : 'memory'} has room for. The speed was measured on a model of 135M; larger ones take longer.` : 'It can run small models. Training one takes more memory.');
  }
  $('pcOpen').onclick = async () => { if (last) { await paint(); $('pcBox').hidden = false; } else test(); }; $('pcGo').onclick = $('pcAgain').onclick = test; $('pcClose').onclick = $('pcClose2').onclick = shut; $('pcBox').onclick = e => { if (e.target === $('pcBox')) shut(); };
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('pcBox').hidden) shut(); }); T.event.listen('pc', e => { $('pcStage').textContent = e.payload.text; $('pcBar').style.transform = `scaleX(${e.payload.at})`; });
  $('pcSave').onclick = async () => { const p = window.__pcPath || await T.dialog.save({ defaultPath: 'can-my-pc-train-ai.png', filters: [{ name: 'Image', extensions: ['png'] }] }); if (!p) return; const b = await blob(); await invoke('save_card', { path: /\.png$/i.test(p) ? p : p + '.png', png: Array.from(new Uint8Array(await b.arrayBuffer())) }).then(() => say('Saved. It is ready to post.'), e => say(String(e))); };
  $('pcPost').onclick = async () => { let ok = false; try { await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob() })]); ok = true; } catch (e) {} await invoke('post_on_x', { text: words(last) }).then(() => say(ok ? 'The picture is copied: paste it into the post.' : 'Save the picture, then add it to the post.'), e => say(String(e))); };
  window.__pc = { test, last: () => last, words: () => words(last) };
}
