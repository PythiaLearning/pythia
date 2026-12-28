'use strict';
// Launching a coin on Pons, in the chat: the AI that is open names it, the studio draws its picture, and nothing
// is sent before the user has checked it with Pons and said yes.
const Coin = { key: null, draws: null, polls: new Set() }, ASKS = /\b(mem|shit)?coin\b|\btoken\b|\bjeton\b|\bcrypto/i;
const OPENED = ['queued', 'submitted', 'confirmed'], sent = m => ({ name: m.name.trim(), symbol: tick(m), image: m.pic || '', twitter: m.x.trim(), telegram: m.tg.trim(), website: m.web.trim() });

const tick = m => m.symbol.trim().replace(/^\$/, '').toUpperCase();
function coinFoot(m) {
  if (m.state === 'confirmed') return `<p class="verdict ok">$${esc(tick(m))} is live on Pons</p><button type="button" class="adr" data-a="cocopy" title="Copy the contract">${esc(m.token)}</button><div class="acts on"><button type="button" data-a="copage">See it on Pons</button><button type="button" data-a="copost">Post it on X</button><button type="button" data-a="coread">Read it with Pythia</button></div>`;
  if (m.state === 'queued' || m.state === 'submitted') return `<p class="verdict">${m.state === 'queued' ? 'Pons has it, and is about to send it' : 'Sent. Waiting for the chain'}…</p>`;
  const err = m.err ? `<p class="oops">${esc(m.err)}</p>` : ''; if (Coin.key === false) return `${err}<div class="cokey"><p><b>One thing first: your Pons key.</b> It is free. Make it on ponsfamily.com with your wallet, which receives the creator fees. The key stays on this computer.</p><div class="row"><input class="field mono" type="password" data-c="key" placeholder="pons_live_…" spellcheck="false" autocomplete="off" aria-label="Your Pons key"><button type="button" class="btn" data-a="cokey">Save it</button><button type="button" class="btn ghost" data-a="cosite">Open Pons</button></div></div>`;
  if (m.state === 'busy') return '<p class="mid">Pons is looking at it…</p>'; if (m.state === 'sending') return '<p class="mid">Launching…</p>';
  return `${err}${m.state === 'checked' ? '<p class="cook">Pons accepts it. Once launched it is public, and it stays.</p>' : ''}<div class="row"><button type="button" class="btn hot" data-a="${m.state === 'checked' ? 'cogo' : 'cocheck'}">${m.state === 'checked' ? `Launch $${esc(tick(m))}` : 'Check it with Pons'}</button><button type="button" class="lnk" data-a="conokey">Use another key</button></div>`;
}
function coinRow(m) {
  if (m.wait) return `<div class="msg-row bot">${eyes}<p class="mid">Looking for a name…</p></div>`; const live = Eye.at === m.logo && m.logo.on, done = OPENED.includes(m.state), f = (k, l, h) => `<label>${l}<input class="field" data-c="${k}" value="${esc(m[k])}" ${h} spellcheck="false" autocomplete="off"${done ? ' disabled' : ''}></label>`;
  return `<div class="msg-row coin"><div class="cotop"><div class="s3${live ? ' live' : ''}">${m.pic ? `<img src="${m.pic}" alt="The picture of the coin">` : live ? '' : Coin.draws === m ? DRAWS : '<span class="mid">No picture yet</span>'}</div><div class="cof"><div class="co2">${f('name', 'Name', 'maxlength="32"')}${f('symbol', 'Ticker', 'maxlength="10"')}</div>
    ${done ? '' : `<div class="ex">${m.picks.filter(p => p[0] !== m.name).map(p => `<button type="button" data-a="copick" data-n="${esc(p[0])}" data-s="${esc(p[1])}">${esc(p[0])}</button>`).join('')}${S.model && S.model.chat ? '<button type="button" data-a="comore">Other names</button>' : ''}</div>`}${done ? `<div class="cfoot">${coinFoot(m)}</div>` : ''}</div></div>
    ${done ? '' : `<div class="row codraw"><input class="field" data-c="say" value="${esc(m.say)}" placeholder="What to draw" aria-label="What to draw" autocomplete="off"><button type="button" class="btn ghost" data-a="codraw">Draw it</button><label class="btn ghost">Choose a picture…<input type="file" accept="image/png,image/jpeg,image/webp" data-c="file" hidden></label></div>${m.note ? `<p class="mid">${esc(m.note)}</p>` : ''}
    <details${m.x || m.tg || m.web ? ' open' : ''}><summary>Its links</summary><div class="co3">${f('x', 'X', 'placeholder="@handle"')}${f('tg', 'Telegram', 'placeholder="@group"')}${f('web', 'Website', 'placeholder="yoursite.com"')}</div></details><p class="mid conote">Paired with ETH. Pons pays the gas. Nobody gets coins at launch, you included: you buy after, like everyone. The creator fees go to the wallet of your key.</p><div class="cfoot">${coinFoot(m)}</div>`}</div>`;
}
const coinAt = m => { const i = C.chat ? C.chat.messages.indexOf(m) : -1; return i < 0 ? null : $('flow').querySelector(`.msg-row[data-i="${i}"]`); };
function coinPaint(m) { const r = coinAt(m), b = r && r.querySelector('.cfoot'); if (b) b.innerHTML = coinFoot(m); }
/** Something changed: what Pons said about it no longer holds, and neither does the key of the launch. */
function coinEdited(m) { if (OPENED.includes(m.state) || m.state === 'sending') return; const was = m.state; m.state = 'draft'; m.once = ''; m.err = ''; if (was !== 'draft') coinPaint(m); clearTimeout(coinEdited.h); coinEdited.h = setTimeout(save, 600); }

async function coinNames(m, ask) {
  let text = ''; if (S.model && S.model.chat && !C.live && !C.learning) { const r = await invoke('chat', { opts: { id: 'coin' + newId(), messages: ask.slice(1), system: ask[0].content, max: 90, temperature: 0.8, top_p: 0.95, adapter: side !== 'base', seed: Math.floor(Math.random() * 1e9) } }).catch(() => null); text = r ? r.text : ''; }
  return invoke('coin_names', { text, idea: m.idea }).catch(() => []);
}
async function coinHere(w) {
  const c = C.chat, m = { role: 'coin', idea: w.idea, ask: w.ask, name: '', symbol: '', picks: [], say: w.idea, x: '', tg: '', web: '', pic: '', logo: { role: 'scene', lines: [] }, state: 'draft', once: '', wait: true }; c.messages.push(m); paintThread(true); $('sendBtn').disabled = true;
  Coin.key = await invoke('coin_key', { key: null }).catch(() => false); if (!w.name && w.idea) m.picks = await coinNames(m, w.ask); $('sendBtn').disabled = false; delete m.wait; const [n, s] = m.picks[0] || w.plain;
  m.name = w.name || n || ''; m.symbol = w.symbol || (w.name ? w.name.replace(/[^a-z0-9 ]/gi, '').split(' ').sort((a, b) => b.length - a.length)[0].slice(0, 10).toUpperCase() : s) || ''; c.updated = now(); if (C.chat === c) { paintThread(true); await save(); } listChats(); if (m.say && C.chat === c) coinDraw(m); return m;
}
/** The studio draws it in the place of the picture, square, and leaves a still there. */
async function coinDraw(m) {
  const v = m.say.trim(); if (!v) return toast('Say what to draw.'); Eye.leave(); const was = m.pic; m.note = ''; m.pic = ''; Coin.draws = m; const c = C.chat; paintThread(); const p = await Eye.open(); if (p.broken) { Coin.draws = null; m.pic = was; m.note = 'The 3D engine did not start. Choose a picture instead.'; return paintThread(); }
  p.small(true); const r = await p.say([], v); Coin.draws = null; if (C.chat !== c) return; m.note = r.note || ''; if (!r.ok) { m.pic = was; m.note = `${r.note} Say it another way, or choose a picture.`; p.rest(true); return paintThread(); }
  const l = m.logo = { role: 'scene', lines: r.lines, text: r.text.replace(/^size \d+ \d+/m, 'size 1000 1000'), on: true }; m.pic = ''; coinEdited(m); Eye.shot = 0; Eye.at = l; paintThread(true); p.load(l); p.small(true);
}
/** The picture as it is now is the one. */
async function coinStop(m) { const l = m.logo; if (!l || !l.on || Eye.at !== l) return; m.pic = await Eye.p.still(960).catch(() => m.pic); l.on = false; delete l.pic; Eye.at = null; Eye.p.rest(true); paintThread(); }
/** Called by the studio with each still of the scene it shows: the finer one ends the drawing. */
function coinShot(l) { const m = C.chat && C.chat.messages.find(x => x.role === 'coin' && x.logo === l); if (!m) return; m.pic = l.pic; coinEdited(m); if (Eye.shot >= 2) { l.on = false; delete l.pic; Eye.at = null; Eye.p.rest(true); paintThread(); } save(); }
function coinFile(m, f) {
  if (!f) return; const u = URL.createObjectURL(f), i = new Image(); i.onerror = () => toast('This picture could not be read.');
  i.onload = () => { const s = Math.min(i.naturalWidth, i.naturalHeight), k = document.createElement('canvas'); k.width = k.height = Math.min(1024, s); const g = k.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(i, (i.naturalWidth - s) / 2, (i.naturalHeight - s) / 2, s, s, 0, 0, k.width, k.height); URL.revokeObjectURL(u); if (Eye.at === m.logo) { Eye.at = null; Eye.p.rest(true); } m.logo = { role: 'scene', lines: [] }; const png = k.toDataURL('image/png'); m.pic = png.length < 1.5e6 ? png : k.toDataURL('image/jpeg', .92); m.note = ''; coinEdited(m); paintThread(); save(); }; i.src = u;
}
/** Where a launch stands, until it is over. The chat may be closed, or opened again, in the meantime. */
async function coinPoll(m, c) {
  const id = m.id; if (Coin.polls.has(id)) return; Coin.polls.add(id); let miss = 0, over = false;
  while (!over) {
    await new Promise(r => setTimeout(r, 2000)); const s = await invoke('coin_at', { id }).catch(e => ({ lost: String(e) })); if (s.lost && ++miss < 30) continue; if (!s.lost) miss = 0;
    over = !!s.lost || ['confirmed', 'failed', 'expired'].includes(s.status); if (!over && s.status === m.state) continue; m.state = s.status;
    const put = x => { if (s.lost) x.err = s.lost; else if (s.status === 'confirmed') Object.assign(x, { state: 'confirmed', token: s.token, page: s.page, err: '' }); else if (over) Object.assign(x, { state: 'draft', id: '', err: s.why || 'No coin was made. You can launch it again.' }); else x.state = s.status; };
    if (C.chat && C.chat.id === c.id) { const x = C.chat.messages.find(x => x.role === 'coin' && x.id === id); if (x) { put(x); paintThread(); await save(); } continue; }
    const k = await invoke('chat_get', { id: c.id }).catch(() => null), x = k && k.messages.find(x => x.role === 'coin' && x.id === id); if (x) { put(x); await invoke('chat_put', { id: c.id, chat: k }).catch(() => {}); }
  }
  Coin.polls.delete(id);
}
async function actCoin(act, m, b) {
  const c = C.chat, field = k => { const r = coinAt(m), e = r && r.querySelector(`[data-c="${k}"]`); return e ? e.value : ''; };
  if (act === 'copick') { m.name = b.dataset.n; m.symbol = b.dataset.s; coinEdited(m); return paintThread(); } if (act === 'codraw') return coinDraw(m); if (act === 'cosite') return page('https://ponsfamily.com/'); if (act === 'copage') return page(m.page); if (act === 'cocopy') return copy(m.token);
  if (act === 'copost') return page('https://x.com/intent/post?text=' + enc(`$${m.symbol} is live on @ponsdotfamily, launched with Pythia.\n\n${m.page}`)); if (act === 'coread') { $('say').value = m.token; return send(); }
  if (act === 'comore') { b.disabled = true; b.textContent = 'Looking…'; const p = await coinNames(m, m.ask); if (p.length) { m.picks = p; } return paintThread(); }
  if (act === 'conokey') { Coin.key = false; return coinPaint(m); }
  if (act === 'cokey') { const k = field('key').trim(); if (!k) return toast('Paste your key first.'); b.disabled = true; b.textContent = 'Trying it…'; m.err = ''; Coin.key = await invoke('coin_key', { key: k }).catch(e => { m.err = String(e); return false; }); return coinPaint(m); }
  if (act === 'cocheck') { await coinStop(m); m.err = ''; m.state = 'busy'; coinPaint(m); const what = JSON.stringify(sent(m)), e = await invoke('coin_check', { coin: sent(m) }).then(() => '', String); if (m.state !== 'busy') return; m.state = e || what !== JSON.stringify(sent(m)) ? 'draft' : 'checked'; m.err = e; if (/does not know this key/.test(e)) Coin.key = false; coinPaint(m); return save(); }
  if (act === 'cogo') {
    if (!b.classList.contains('sure')) { b.classList.add('sure'); b.textContent = 'Yes, launch it now'; setTimeout(() => { if (b.isConnected) { b.classList.remove('sure'); b.textContent = `Launch $${tick(m)}`; } }, 4000); return; }
    // the key of the launch is kept before anything leaves: asked again after a crash, Pons gives the same coin
    m.symbol = tick(m); m.once = m.once || crypto.randomUUID(); m.state = 'sending'; m.err = ''; coinPaint(m); await save();
    const r = await invoke('coin_launch', { coin: sent(m), once: m.once }).catch(e => { m.err = String(e); return null; }); m.state = r ? 'queued' : 'checked'; if (r) m.id = r.id; if (C.chat === c) paintThread(); await save(); if (r) coinPoll(m, c); return r;
  }
}
$('thread').addEventListener('input', e => { const k = e.target.dataset.c, r = e.target.closest('.msg-row.coin'); if (!r || !k || k === 'key' || k === 'file') return; const m = C.chat.messages[+r.dataset.i]; m[k] = e.target.value; if (k !== 'say') coinEdited(m); });
$('thread').addEventListener('change', e => { const r = e.target.closest('.msg-row.coin'); if (r && e.target.dataset.c === 'file') coinFile(C.chat.messages[+r.dataset.i], e.target.files[0]); });
$('thread').addEventListener('keydown', e => { const r = e.target.closest('.msg-row.coin'), k = e.target.dataset.c; if (!r || e.key !== 'Enter' || !k) return; e.preventDefault(); if (k === 'say') coinDraw(C.chat.messages[+r.dataset.i]); if (k === 'key') r.querySelector('[data-a="cokey"]').click(); });
/** A chat that was closed in the middle of a launch goes on with it. */
function coinAgain(c) { for (const m of c.messages) if (m.role === 'coin') { if (m.logo) m.logo.on = false; if (m.state === 'busy') m.state = 'draft'; if (m.state === 'sending') m.state = 'checked'; if (m.id && (m.state === 'queued' || m.state === 'submitted')) coinPoll(m, c); if (Coin.key === null) invoke('coin_key', { key: null }).then(k => { Coin.key = k; coinPaint(m); }, () => {}); } }
$('toCoin').onclick = () => { newChat(); $('say').value = 'Launch a coin about '; $('say').focus(); };
