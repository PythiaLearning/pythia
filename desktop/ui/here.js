'use strict';
// What the chat shows beside words: a scene in 3D, drawn by the studio in a frame of the thread, and a token.
const CUBE = $('to3d').querySelector('svg').outerHTML, DRAWS = '<span class="draws"><span class="eyes" aria-hidden="true"><i></i><i></i></span>Drawing…</span>';
/** The studio: one for the whole app. It sits in the thread, small, or fills the window. `at` is the scene it shows. */
const Eye = {
  el: $('eye'), at: null, big: false, p: null, going: null, shot: 0,
  open() {
    return this.going = this.going || new Promise(ok => {
      this.el.onload = async () => { const p = this.el.contentWindow.phidias; await p.ready; p.wheel = d => { $('thread').scrollTop += d; }; p.drawn = n => this.drawn(n); p.made = () => this.made(); this.p = p; if (!this.at && !this.big) p.rest(true); ok(p); }; this.el.src = 'studio/index.html#in';
    });
  },
  /** Over its place in the thread. The frame is never moved in the page: that would load it again. */
  place() {
    const e = this.el, b = this.big ? null : $('flow').querySelector('.s3.live'); e.classList.toggle('big', this.big); e.hidden = !this.big && !b; if (!b) { if (!this.big) e.style.cssText = ''; else e.style.cssText = ''; return; }
    const r = b.getBoundingClientRect(), t = $('thread'), q = t.getBoundingClientRect(); e.style.cssText = `left:${r.left - q.left}px;top:${r.top - q.top + t.scrollTop}px;width:${r.width}px;height:${r.height}px`;
  },
  /** Enough paths of light for a first picture to keep, then a finer one. */
  drawn(n) { if (!this.at || (this.shot >= 1 && n < 150) || this.shot >= 2 || n < 12) return; this.shot = n < 150 ? 1 : 2; const m = this.at; if (this.shot === 1) paintThread.fresh = 0; this.keep(m); },
  async keep(m, c) { try { const pic = await this.p.still(960); if ((c || this.at === m) && pic.length > 2000) { m.pic = pic; if (m.on) coinShot(m); else save(c); } } catch (e) {} },
  /** What was done to it in the large view goes with the chat. */
  sync() { const m = this.at; if (!m || !this.p || m.wait) return; const s = this.p.state(); if (s.text && s.text !== m.text) { Object.assign(m, s); this.shot = 0; delete m.pic; const c = C.chat; if (c && c.studio && c.messages[1] === m) c.messages[0].content = m.lines.join('\n'); save(); if (!m.on && !this.el.contentDocument.body.classList.contains('drawing')) this.keep(m, c); } },
  /** A sentence said in the large view changes the scene it came from. Anything else that is made there starts a chat of its own, so that it is found again. */
  async made() {
    while (C.live || C.learning) await new Promise(r => setTimeout(r, 200)); const s = this.p.state(); if (!this.big || !s.lines.length) return; if (this.at && !this.at.on && this.at.lines[0] === s.lines[0]) return this.sync();
    const m = { role: 'scene', ...s }, t = now(); C.chat = { id: newId(), title: s.lines[0][0].toUpperCase() + s.lines[0].slice(1, 60), created: t, updated: t, opt: { ...C.opt }, studio: true, messages: [{ role: 'user', content: s.lines.join('\n'), to: '3d' }, m] }; this.at = m; this.shot = 0; C.edit = -1; C.err = C.learned = null; mode3d(true, true); await save(); listChats();
  },
  leave() { this.sync(); this.at = null; if (this.p && !this.big) this.p.rest(true); this.place(); },
  rest(on) { if (this.p && !this.big && this.at) this.p.rest(on); },
  /** The page changed: the studio is large on its own page, small in the chat, asleep elsewhere. */
  async page(v) {
    const was = this.big; this.big = v === 'studio'; if (this.big) { this.place(); const p = await this.open(); if (!this.big) return; p.small(false); p.rest(false); if (!this.at) p.begin(); return; }
    if (was) { this.sync(); if (this.p) this.p.small(true); paintThread(); } if (this.p) this.p.rest(v !== 'chat' || !this.at || !!C.live); this.place();
  }
};
new ResizeObserver(() => Eye.place()).observe($('flow')); new ResizeObserver(() => Eye.place()).observe($('thread'));

function sceneRow(m, i) {
  const live = Eye.at === m, last = C.chat.messages.at(-1) === m;
  return `<div class="msg-row scene"><div class="s3${live ? ' live' : ''}"${m.ratio ? ` style="aspect-ratio:${+m.ratio}"` : ''}>${m.pic ? `<img src="${m.pic}" alt="${esc((m.lines || []).join(', '))}">` : ''}${m.wait ? DRAWS : ''}${live || m.wait || m.bad ? '' : '<button type="button" class="turn" data-a="wake">Turn around it</button>'}</div>${m.note ? `<p class="mid">${esc(m.note)}</p>` : ''}
    ${last && m.next && m.next.length ? `<div class="ex">${m.next.slice(0, 6).map(x => `<button type="button" data-a="more">${esc(x)}</button>`).join('')}</div>` : ''}${m.wait || m.bad ? '' : '<div class="acts on"><button type="button" data-a="save">Save it</button><button type="button" data-a="big">Open it large</button></div>'}</div>`;
}
/** Draw what was said, going on from the last scene of this chat. */
async function sceneHere(v) {
  const c = C.chat, prev = c.messages.filter(m => m.role === 'scene' && !m.bad).at(-1), m = { role: 'scene', lines: [], wait: true }; Eye.sync(); if (prev) { delete prev.next; } c.messages.push(m); Eye.at = null; paintThread(true); $('sendBtn').disabled = true;
  const p = await Eye.open(), r = p.broken ? { ok: false, note: 'The 3D engine did not start: ' + p.broken } : await (p.small(true), p.say(prev ? prev.lines : [], v)); $('sendBtn').disabled = false; delete m.wait;
  if (r.ok) { const { ok, ...rest } = r; Object.assign(m, rest); } else { m.bad = true; m.note = r.note; }
  if (C.chat === c) { Eye.shot = 0; Eye.at = r.ok ? m : null; paintThread(true); p.rest(!r.ok); if (r.ok) p.small(true); $('say').focus(); } c.updated = now(); if (C.chat === c) await save(); listChats(); return m;
}
async function act3d(act, m, b) {
  if (act === 'more') { mode3d(true, true); $('say').value = b.textContent; return send(); }
  if (act === 'asktk') { $('say').value = b.textContent; return send(); }
  if (act === 'see') { go('tokens'); return openToken(m.address); } if (act === 'film') { go('tokens'); await openToken(m.address); return playFilm(K.rep); }
  if (Eye.at !== m) { const p = await Eye.open(); Eye.sync(); Eye.at = m; Eye.shot = 2; paintThread(); p.small(true); p.load(m); }
  if (act === 'big' || act === 'save') { go('studio'); if (act === 'save') setTimeout(() => Eye.p.save(), 250); }
}

// ---------- a token, in the chat ----------
function tokenRow(m) {
  if (m.wait) return `<div class="msg-row bot">${eyes}<p class="mid" id="tkHere">Reading the token…</p></div>`; if (m.err) return `<div class="msg-row bot"><p class="oops">${esc(m.err)}</p></div>`; const r = m.rep;
  return `<div class="msg-row bot tok"><h3>${esc(r.name)} <span class="mid">${esc(r.symbol)}</span></h3><p class="mid">${esc(r.line)}</p><p class="verdict ${r.flags ? 'flag' : 'ok'}">${esc(r.verdict)}</p><ul class="checks">${r.checks.map(x => `<li class="${x.state}"><i></i><b>${esc(x.title)}</b><span>${esc(x.text)}</span></li>`).join('')}</ul>${C.chat.messages.at(-1) === m && S.model && S.model.chat && S.model.params >= 1e9 ? `<div class="ex">${['What is the biggest risk here?', 'Who holds the most?', 'Explain this report simply'].map(x => `<button type="button" data-a="asktk">${x}</button>`).join('')}</div>` : ''}<div class="acts on"><button type="button" data-a="see">See all of it</button><button type="button" data-a="film">Make a video</button></div></div>`;
}
async function tokenHere(address) {
  const c = C.chat, m = { role: 'token', address, wait: true }; c.messages.push(m); paintThread(true); $('sendBtn').disabled = true; const r = await checkToken(address); $('sendBtn').disabled = false; delete m.wait;
  if (r) { const f = r.facts, w = { flag: 0, ok: 1 }; m.rep = { name: r.name, symbol: r.symbol, flags: r.flags, verdict: r.verdict, line: [f.market_cap_usd && money(f.market_cap_usd) + ' market cap', f.liquidity_usd && money(f.liquidity_usd) + ' liquidity', f.holders && f.holders.toLocaleString('en-US') + ' holders'].filter(Boolean).join(', '), checks: [...r.checks].sort((a, b) => (w[a.state] ?? 2) - (w[b.state] ?? 2)).slice(0, 5).map(({ state, title, text }) => ({ state, title, text })) }; }
  if (r && c.messages.length === 2) c.title = `${r.name} ${r.symbol}`; if (!r) m.err = $('tkMsg').textContent || 'This token could not be read.'; c.updated = now(); if (C.chat === c) { paintThread(true); await save(); } listChats(); return m;
}
T.event.listen('token', e => { const h = $('tkHere'); if (h) h.textContent = `Reading ${e.payload}…`; });
