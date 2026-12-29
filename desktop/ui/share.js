'use strict';
// Sharing: a link to the AI that is open, answered from this computer, and the AIs other people share.
const LINK = /#\/meet\/(1[\w-]{20,8000})/, X_ = { on: false }; let shTimer = 0, shTaught = [], shSkills = [];
const sheet = on => { $('sheet').hidden = !on; if (!on) $('shareBtn').focus(); };
$('sheet').onpointerdown = e => { if (e.target === $('sheet')) sheet(false); }; $('shX').onclick = () => sheet(false);
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('sheet').hidden) { e.stopPropagation(); sheet(false); } }, true);
const some = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

/** What is going on with the shared AI, in the corner and in the sheet. */
function shPaint(s) {
  Object.assign(X_, s); const b = $('shareBtn'); b.classList.toggle('on', s.on); b.textContent = !s.on ? 'Share' : s.answering ? 'Answering a visitor' : s.here ? s.visitors ? `Shared, ${some(s.visitors, 'visitor')}` : 'Shared' : 'Sharing is waiting'; b.hidden = !s.on && !(S.model && S.model.chat);
  $('shOff').hidden = s.on; $('shOn').hidden = !s.on; if (!s.on) return;
  $('shNow').textContent = !s.here ? 'It waits: another AI is open. Go back to it, and it answers again.' : !s.relays ? 'Connecting…' : s.visitors ? `${some(s.visitors, 'visitor')}, ${some(s.questions, 'question')}${s.waiting ? `, ${s.waiting} waiting` : ''}` : 'Ready. Nobody has opened the link yet.'; $('shNow').classList.toggle('ok', !!(s.here && s.relays));
  $('shNetOn').checked = s.network; $('shNetSay').textContent = !s.network ? 'Only people who have the link can reach it.' : !s.here ? 'It is off the list while it waits.' : s.listed ? 'Anyone can find it and ask it things. Turn this off, and only the link opens it.' : 'Joining…';
  $('shTitle').textContent = `${s.opts.name} is shared`; $('shLink').value = s.link; if (shPaint.what && shPaint.what !== s.what) shKeep(s.what); shPaint.what = s.what;
}
async function shLook() { clearTimeout(shTimer); const s = await invoke('share_state').catch(() => null); if (s) shPaint(s); if (s && s.on) shTimer = setTimeout(shLook, 2000); }
const shOpts = () => { const o = C.chat && C.chat.opt || C.opt; return { name: $('shName').value.trim(), by: $('shBy').value.trim(), hello: $('shHello').value.trim(), lessons: $('shCopy').checked && !!shTaught.length, system: o.system || '', temp: o.temp, price: $('shPay').open ? $('shPrice').value.trim() : '', wallet: $('shWallet').value.trim(), network: $('shNet').checked, skills: $('shSk').checked ? shSkills.map(s => s.name) : [] }; };
async function shOpen() {
  if (!S.model) return toast('Get your AI first.'); if (C.live || C.learning) return toast('Let it finish first.'); await shLook(); $('shMsg').textContent = ''; $('sheet').hidden = false; if (X_.on) return $('shLink').select();
  const r = await invoke('share_ready').catch(e => { sheet(false); return fail(e); }); if (!r) return; const o = r.opts || {}, me = r.me || {}; shTaught = r.lessons || []; shSkills = r.skills || [];
  $('shTitle').textContent = `Share ${mineName()}`; $('shName').value = o.name || mineName(); $('shBy').value = o.by || me.by || ''; $('shHello').value = o.hello || ''; $('shPrice').value = o.price || ''; $('shWallet').value = o.wallet || me.wallet || ''; $('shPay').open = !!o.price; $('shNet').checked = !!o.network;
  $('shCopyBox').hidden = !shTaught.length; $('shCopy').checked = o.lessons !== false; $('shSee').textContent = `the ${shTaught.length === 1 ? 'answer' : shTaught.length + ' answers'} you taught it`; $('shRead').textContent = shTaught.length === 1 ? 'it' : 'them'; $('shList').hidden = true; $('shList').innerHTML = shTaught.map(l => `<li><b>${esc(l.at(-2))}</b>${esc(l.at(-1))}</li>`).join('');
  // a skill from our shelf is public already; one made here is shared by whoever ticks the box
  $('shSkBox').hidden = !shSkills.length; $('shSk').checked = o.skills ? !!o.skills.length : shSkills.every(s => s.ours); $('shSkN').textContent = shSkills.map(s => s.name).join(', ').replace(/, ([^,]*)$/, ' and $1');
  $('shFile').hidden = !r.trained; $('shName').focus(); $('shName').select();
}
// what it was taught is one thing to give to a friend with the link, and another to leave in a public place
$('shNet').onchange = () => { $('shCopy').checked = !$('shNet').checked; if ($('shNet').checked && !shSkills.every(s => s.ours)) $('shSk').checked = false; };
$('shNetOn').onchange = async e => { const s = await invoke('share_network', { on: e.target.checked }).catch(e => { toast(String(e)); return null; }); if (s) shPaint(s); shLook(); };
$('shForm').addEventListener('input', () => { $('shMsg').textContent = ''; }); $('shareBtn').onclick = shOpen; $('shSee').onclick = () => { $('shList').hidden = !$('shList').hidden; };
$('shForm').onsubmit = async e => {
  e.preventDefault(); const b = $('shGo'); b.disabled = true; b.textContent = 'Opening the line…'; $('shMsg').textContent = '';
  const s = await invoke('share_start', { opts: shOpts() }).catch(e => { $('shMsg').textContent = String(e); return null; }); b.disabled = false; b.textContent = 'Make the link'; if (s) { shPaint(s); shLook(); $('shLink').select(); shKeep(s.what); }
};
/** Shared until it is stopped: closing Pythia pauses it, opening it again goes on, under the same link. */
const shKeep = w => { try { if (w) localStorage.setItem('pythia-share', w); else localStorage.removeItem('pythia-share'); } catch (e) {} };
async function shAgain() {
  let w = ''; try { w = localStorage.getItem('pythia-share') || ''; } catch (e) {} if (!w || X_.on || !S.model || (S.model.run || S.model.dir) !== w) return;
  const r = await invoke('share_ready').catch(() => null); if (!r || !r.opts) return; const s = await invoke('share_start', { opts: r.opts }).catch(() => null); if (s) { shPaint(s); shLook(); toast(`${s.opts.name} is shared again.`); } return s;
}
$('shStop').onclick = async () => { shKeep(''); await invoke('share_stop'); await shLook(); toast('Not shared any more.'); shOpen(); };
$('shCopyL').onclick = () => copy(X_.link); const page = url => invoke('open_page', { url }).catch(fail), enc = encodeURIComponent;
$('shVisit').onclick = () => page(X_.link);
// a browser cannot be handed an address much longer than 2,000 characters on Windows: then the link waits in the clipboard
async function post(url, text, short) { const u = url(text); if (u.length < 1900) return page(u); await copy(X_.link); toast('Your link is copied: paste it in the post.'); return page(url(short)); }
$('shPost').onclick = () => { const t = `I taught an AI on my own computer. Talk to it, there is nothing to install:`; post(x => 'https://x.com/intent/post?text=' + enc(x), `${t}\n\n${X_.link}`, t); };
$('shBoard').onclick = () => { const o = X_.opts, t = [o.hello, 'Talk to it here:'].filter(Boolean).join('\n\n'); post(x => `https://github.com/PythiaLearning/pythia/discussions/new?category=show-and-tell&title=${enc(o.name)}&body=${enc(x)}`, `${t} ${X_.link}`, `${t} (paste your link here)`); };
$('shFile').onclick = async () => { const o = shOpts(); if (!o.name) return $('shMsg').textContent = 'Give it a name.'; const path = await T.dialog.save({ defaultPath: o.name.replace(/[^\p{L}\p{N} _.-]/gu, '').trim() + '.pythia', filters: [{ name: 'Pythia', extensions: ['pythia'] }] }); if (!path) return; const n = await invoke('share_file', { path, opts: o }).catch(fail); if (n) toast(`Saved, ${mb(n / 1e6)}. Whoever has Pythia can open it.`); };

// ---------- an AI somebody shared ----------
async function sharedHere(v) {
  const c = C.chat, m = { role: 'card' }; try { m.card = await invoke('share_read', { text: v }); m.link = 'https://pythialearning.fun/' + LINK.exec(v)[0]; } catch (e) { m.err = String(e); }
  c.messages.push(m); if (m.card && c.messages.length === 2) c.title = m.card.name; c.updated = now(); paintThread(true); await save(); listChats(); return m;
}
function cardRow(m) {
  if (m.err) return `<div class="msg-row bot"><p class="oops">${esc(m.err)}</p></div>`; const c = m.card, n = c.lessons.length;
  return `<div class="msg-row bot tok"><h3>${esc(c.name)}</h3><p class="mid">${esc([c.by && 'made by ' + c.by, c.model && 'on ' + c.model].filter(Boolean).join(', '))}</p>${c.hello ? `<p style="margin-top:8px">${esc(c.hello)}</p>` : ''}${n ? `<details class="taught"><summary>What it was taught (${n})</summary><ul>${c.lessons.map(l => `<li><b>${esc(l.at(-2))}</b>${esc(l.at(-1))}</li>`).join('')}</ul></details>` : ''}<div class="acts on"><button type="button" data-a="visit">Talk to it</button>${n && S.model && S.model.chat ? `<button type="button" data-a="adopt">Teach ${n > 1 ? 'these' : 'this'} to ${esc(mineName())}</button>` : ''}</div></div>`;
}
async function actCard(act, m) {
  if (act === 'visit') return page(m.link); if (act !== 'adopt' || C.live || C.learning) return toast('Let it finish first.'); const L = m.card.lessons; C.learning = { step: 0, done: 0, n: L.length }; $('who').disabled = $('sendBtn').disabled = true; lessonBar(); let d = null;
  for (const [i, l] of L.entries()) { d = await invoke('add_lessons', { id: 'shared' + i + newId(), name: m.card.name, messages: l.map((t, k) => k % 2 ? { role: 'assistant', content: t, weight: k === l.length - 1 ? 1 : 0 } : { role: 'user', content: t }) }).catch(fail); if (!d) break; }
  if (d) showData(d); const r = d && await runTraining({ steps: 0, rank: 16, lr: S.model.params < 3e8 ? 5e-4 : 3e-4, seq: 512, batch: 2, resume: S.trained, lessons: true }).catch(fail);
  C.learning = null; $('who').disabled = $('sendBtn').disabled = false; who(); lessonBar(); if (r) toast(r.steps ? `${mineName()} learned ${L.length > 1 ? 'them' : 'it'}.` : `${mineName()} already knew ${L.length > 1 ? 'them' : 'it'}.`); return r;
}
/** A .pythia file: it joins the versions kept here, and opens. */
async function openShared(path) {
  const r = await invoke('share_open', { path }).catch(fail); if (!r) return; if (!r.here) { toast(`${r.name || 'It'} needs ${nice(r.base)}. Getting it first.`); go('chat'); await getModel(r.base); if (!(S.model && S.model.name === r.base)) return listModels(); }
  const m = await openModel(r.dir); if (!m) return; if (r.system) { C.opt = { ...C.opt, system: r.system }; Mind.keep(true); } go('chat'); newChat(); if (r.hello) toast(`${r.name}: ${r.hello}`); else toast(`${r.name} is here.`); return m;
}
$('openShared').onclick = async () => { const p = await T.dialog.open({ title: 'An AI somebody shared', filters: [{ name: 'Pythia', extensions: ['pythia'] }] }); if (p) openShared(p); };

// ---------- questions about the token that was just checked ----------
/** What the model is told when a token was checked in this chat: the report, and to stay inside it. */
function aboutToken(ms) {
  const t = ms.filter(m => m.role === 'token' && m.rep).at(-1); if (!t) return null; const r = t.rep;
  const text = `The user has just checked the token ${r.name} (${r.symbol}) on Robinhood Chain, contract ${t.address}. This is the whole report, read from the chain:\n${r.line.split(', ').map(x => x.replace(/^(\S+) market cap$/, '- Market cap (what the whole supply is worth): $1').replace(/^(\S+) liquidity$/, '- Liquidity (money in the pool): $1').replace(/^(\S+) holders$/, '- Number of holders (how many people or wallets have it): $1')).join('\n')}\n${r.verdict}\n${r.checks.map(x => `- ${x.title}: ${x.text}`).join('\n')}\nWhen the user asks about this token, answer from this report only, in plain words and in the user's language. If the report does not say it, say that the report does not say it. Never say whether to buy or sell.`;
  return { text, rep: r };
}
const BUY = /\b(should|shall|can|do) (i|we)\b.*\b(buy|sell|ape|hold|invest)\b|\b(buy|sell) (it|this|now|or)\b|\bgood (buy|investment)\b|\b(dois|devrais|faut|peux)\b.*\b(acheter|vendre|investir|garder)\b|\b(j'|je l')ach[eè]te\b/i;
/** What is answered without the model: whether to buy, never, and everything about a report when the model is too small to read one. */
function plainAnswer(ms, q) {
  const tk = aboutToken(ms); if (!tk) return null; const r = tk.rep;
  if (BUY.test(q)) return `I never say whether to buy or sell. Here is what the chain says about ${r.name}: ${r.verdict}\n\n${r.checks.filter(x => x.state === 'flag').map(x => `- **${x.title}**: ${x.text}`).join('\n') || 'Nothing broke your rules. That is not a promise: it is what could be read today.'}`;
  if (S.model.params < 1e9) return `${mineName()} is too small to read a report without making things up. Open a larger AI, like Qwen3 1.7B, and ask again. For anything else, start a new chat.`; return null;
}
/** Numbers of an answer that the report does not have: the model made them up. */
function madeUp(answer, about, question) {
  const pick = s => (s.match(/\d[\d.,]*\d|\d/g) || []).map(x => x.replace(/,(?=\d{3}\b)/g, '').replace(/[.,]$/, '')), has = new Set(pick(about + ' ' + question).map(Number)); return [...new Set(pick(answer).filter(x => { const n = Number(x.replace(',', '.')); return n > 10 && !has.has(n) && ![...has].some(h => Math.round(h) === n); }))];
}
shLook(); (async () => { while (!window.__ready) await new Promise(r => setTimeout(r, 200)); if (warming) await warming; shAgain(); })();
