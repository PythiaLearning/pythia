'use strict';
// The chat: talk with any model or trained version on this computer, keep the conversations,
// and turn corrected answers into lessons the model learns on the spot.
const C = { list: [], chat: null, live: null, models: [], edit: -1, learning: null, opt: { system: '', temp: 0.7, max: 512 } };
const now = () => Date.now();
const newId = () => now().toString(36) + Math.random().toString(36).slice(2, 7);
const short = n => String(n || '').split('/').pop();
const alt = m => m.alts[m.at];
const mineName = () => S.model ? (S.model.title || short(S.model.name)) : '';
const day = t => { const d = new Date(t), n = new Date(); const same = d.toDateString() === n.toDateString(); return same ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : d.toLocaleDateString([], { day: 'numeric', month: 'short' }); };

// ---------- the answer as text: a small, safe subset of Markdown ----------
function inline(s) {
  const code = [];
  s = esc(s).replace(/`([^`\n]+)`/g, (_, c) => { code.push(c); return '\u0001' + (code.length - 1) + '\u0002'; })
    .replace(/\*\*(?=\S)([^*\n]+?)\*\*/g, '<strong>$1</strong>').replace(/(^|[\s(])\*(?=\S)([^*\n]+?)\*(?=$|[\s).,;:!?])/g, '$1<em>$2</em>');
  return s.replace(/\u0001(\d+)\u0002/g, (_, i) => `<code>${code[i]}</code>`);
}
function md(src) {
  const out = [], L = src.replace(/\r/g, '').split('\n'); let i = 0, list = null, para = [];
  const flush = () => { if (para.length) { out.push('<p>' + para.map(inline).join('<br>') + '</p>'); para = []; } };
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  while (i < L.length) {
    const l = L[i]; let m;
    if ((m = /^\s*```(.*)$/.exec(l))) {
      flush(); close(); const body = []; i++;
      while (i < L.length && !/^\s*```\s*$/.test(L[i])) body.push(L[i++]);
      i++; out.push(`<div class="code"><button type="button" data-copy>Copy</button><pre>${esc(body.join('\n'))}</pre></div>`); continue;
    }
    if ((m = /^(#{1,4})\s+(.*)$/.exec(l))) { flush(); close(); out.push(`<h4>${inline(m[2])}</h4>`); }
    else if ((m = /^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$/.exec(l))) {
      flush(); const t = m[1] ? 'ol' : 'ul'; if (list !== t) { close(); out.push(t === 'ol' ? `<ol start="${+m[1]}">` : '<ul>'); list = t; } out.push(`<li>${inline(m[2])}</li>`);
    }
    else if (!l.trim()) { flush(); const nx = L.slice(i + 1).find(x => x.trim()); if (!nx || !/^\s*(?:[-*•]|\d+[.)])\s+/.test(nx)) close(); }
    else { if (list && /^\s{2,}/.test(l)) out.push(`<div class="li">${inline(l.trim())}</div>`); else { close(); para.push(l); } }
    i++;
  }
  flush(); close(); return out.join('');
}
/** Models that think aloud put it between <think> tags: it is folded away. */
function answer(text, live) {
  const m = /^\s*<think>([\s\S]*?)(<\/think>|$)([\s\S]*)$/.exec(text); if (!m) return md(text);
  const done = !!m[2]; const th = m[1].trim();
  return (th ? `<details class="think"${done || !live ? '' : ' open'}><summary>${done ? 'How it got there' : 'Thinking…'}</summary>${md(th)}</details>` : '') + md(m[3]);
}
const eyes = '<span class="eyes" aria-label="reading"><i></i><i></i></span>';

// ---------- which model, which version ----------
async function chatModels() { C.models = await invoke('list_models').catch(() => []) || []; }
function who() {
  const m = S.model;
  $('whoName').textContent = m ? mineName() : 'Choose a model';
  $('whoSub').textContent = !m ? 'none open yet' : S.trained ? `your version of ${short(m.name)}` : m.chat ? 'as downloaded' : 'only continues text';
  $('sideSeg').hidden = !S.trained; $('plainNote').hidden = !m || m.chat;
  $('toCompare').hidden = !m;
}
let side = 'mine';
$('sideSeg').querySelectorAll('button').forEach(b => b.onclick = () => { side = b.dataset.s; seg('sideSeg', 's', side); });
function pop(id, on) { for (const p of ['whoPop', 'setPop']) $(p).hidden = p === id ? !on : true; $('who').setAttribute('aria-expanded', id === 'whoPop' && on); }
$('who').onclick = async () => {
  if (!$('whoPop').hidden) return pop('whoPop', false);
  await chatModels(); const cur = S.model && (S.model.run || S.model.dir);
  const row = m => `<button type="button" class="pick${m.dir === cur ? ' on' : ''}" data-dir="${esc(m.dir)}"><b>${esc(m.source === 'trained' ? m.name : short(m.name))}</b><small>${m.source === 'trained' ? `on ${esc(short(m.base))}${m.when ? ' · ' + day(m.when * 1000) : ''}` : `${m.source} · ${mb(m.size_mb)}`}</small></button>`;
  const mine = C.models.filter(m => m.source === 'trained'), rest = C.models.filter(m => m.source !== 'trained');
  $('whoPop').innerHTML = (mine.length ? `<h3>Trained by you</h3>${mine.map(row).join('')}` : '') + `<h3>As downloaded</h3>${rest.map(row).join('')}<button type="button" class="pick more" data-more>Get another model…</button>`;
  $('whoPop').querySelectorAll('[data-dir]').forEach(b => b.onclick = async () => { pop('whoPop', false); if (b.dataset.dir !== cur) await switchTo(b.dataset.dir); $('say').focus(); });
  $('whoPop').querySelector('[data-more]').onclick = () => { pop('whoPop', false); go('model'); };
  pop('whoPop', true);
};
async function switchTo(dir) {
  if (C.live) return toast('Let it finish first.');
  $('whoName').textContent = 'Opening…'; $('whoSub').textContent = ''; const m = await openModel(dir); C.learned = null; who(); paintThread(); lessonBar(); return m;
}
$('setBtn').onclick = () => pop('setPop', $('setPop').hidden);
document.addEventListener('pointerdown', e => { if (!e.target.closest('.pop,#who,#setBtn')) pop('', false); });
function settings() {
  const o = C.chat && C.chat.opt || C.opt; $('cSys').value = o.system; $('cTemp').value = Math.round(o.temp * 100); $('cMax').value = o.max; $('cTempV').textContent = o.temp.toFixed(2); $('cMaxV').textContent = o.max;
}
for (const id of ['cSys', 'cTemp', 'cMax']) $(id).oninput = () => {
  C.opt = { system: $('cSys').value, temp: $('cTemp').value / 100, max: +$('cMax').value }; $('cTempV').textContent = C.opt.temp.toFixed(2); $('cMaxV').textContent = C.opt.max;
  if (C.chat) { C.chat.opt = { ...C.opt }; clearTimeout(settings.h); settings.h = setTimeout(save, 600); }
};
$('toCompare').onclick = () => go('talk');

// ---------- the conversations kept here ----------
async function listChats() {
  C.list = await invoke('chats').catch(() => []) || [];
  $('threads').innerHTML = C.list.length ? C.list.map(c => `<div class="th${C.chat && C.chat.id === c.id ? ' on' : ''}" data-id="${esc(c.id)}"><button type="button" class="open"><b>${esc(c.title || 'New chat')}</b><small>${esc(short(c.model))} · ${day(c.updated)}</small></button><button type="button" class="del" aria-label="Delete this chat">×</button></div>`).join('')
    : '<p class="none">Your chats stay here, on this computer.</p>';
  $('threads').querySelectorAll('.th').forEach(d => {
    d.querySelector('.open').onclick = () => openChat(d.dataset.id);
    const x = d.querySelector('.del'); x.onclick = async () => {
      if (!x.classList.contains('sure')) { x.classList.add('sure'); x.textContent = 'Delete'; setTimeout(() => { x.classList.remove('sure'); x.textContent = '×'; }, 2500); return; }
      if (C.live && C.chat && C.chat.id === d.dataset.id) return toast('Let it finish first.');
      await invoke('chat_delete', { id: d.dataset.id }).catch(fail); if (C.chat && C.chat.id === d.dataset.id) newChat(); listChats();
    };
  });
}
async function save() {
  const c = C.chat; if (!c || !c.messages.length) return; const { id, ...rest } = c;
  await invoke('chat_put', { id, chat: { ...rest, messages: c.messages.filter(m => m.role === 'user' || m.alts.length) } }).catch(fail);
}
function newChat() {
  if (C.live) return toast('Let it finish first.');
  C.chat = null; C.edit = -1; C.learned = null; settings(); paintThread(); lessonBar(); $('threads').querySelectorAll('.th').forEach(d => d.classList.remove('on')); $('say').focus();
}
async function openChat(id) {
  if (C.live) return toast('Let it finish first.');
  const c = await invoke('chat_get', { id }).catch(fail); if (!c || !Array.isArray(c.messages)) return;
  C.chat = { ...c, id }; C.edit = -1; C.learned = null; settings(); paintThread(true); lessonBar(); $('threads').querySelectorAll('.th').forEach(d => d.classList.toggle('on', d.dataset.id === id)); $('say').focus();
}
$('newChat').onclick = newChat;

// ---------- the thread ----------
function row(m, i) {
  if (C.edit === i) return `<div class="msg-row ${m.role} editing"><textarea class="fix" aria-label="${m.role === 'user' ? 'Your message' : 'The answer it should have given'}">${esc(m.role === 'user' ? m.content : alt(m).content)}</textarea>
    <div class="acts on"><button type="button" class="btn sm hot" data-a="saveedit">${m.role === 'user' ? 'Ask again' : 'This is the right answer'}</button><button type="button" class="btn sm ghost" data-a="cancel">Cancel</button></div></div>`;
  if (m.role === 'user') return `<div class="msg-row user"><div class="bub">${esc(m.content)}</div><div class="acts"><button type="button" data-a="edit">Edit</button><button type="button" data-a="copy">Copy</button></div></div>`;
  const a = m.alts.length ? alt(m) : null, live = C.live && C.live.i === i;
  const last = C.chat && i === C.chat.messages.length - 1;
  const mark = a && a.lesson ? `<span class="mark">${a.lesson === 'fixed' ? 'corrected by you' : 'good answer'}</span>` : '';
  const meta = live ? '' : a ? [a.end === 'length' ? 'cut at the length limit' : a.end === 'stopped' ? 'stopped' : '', a.tok_s ? `${a.tok_s < 10 ? a.tok_s.toFixed(1) : Math.round(a.tok_s)} tok/s` : ''].filter(Boolean).join(' · ') : '';
  const n = m.alts.length;
  return `<div class="msg-row bot${a && a.lesson ? ' lesson' : ''}"><div class="by"><b>${esc(live ? C.live.by : a ? a.by : '')}</b>${(live ? C.live.base : a && a.base) ? '<span>before training</span>' : ''}${mark}</div>
    <div class="ans">${live ? (C.live.text ? answer(C.live.text, true) : eyes) : a ? answer(a.content) || '<p class="mid">(an empty answer)</p>' : ''}</div>
    <div class="acts${last ? ' on' : ''}">${live || !a ? '' : `${n > 1 ? `<span class="alts"><button type="button" data-a="prev" aria-label="Previous answer"${m.at ? '' : ' disabled'}>‹</button>${m.at + 1}/${n}<button type="button" data-a="next" aria-label="Next answer"${m.at < n - 1 ? '' : ' disabled'}>›</button></span>` : ''}<button type="button" data-a="fix">Correct it</button><button type="button" data-a="good">${a.lesson === 'good' ? 'Not a lesson' : 'Good answer'}</button>${last ? '<button type="button" data-a="again">Answer again</button>' : ''}<button type="button" data-a="copy">Copy</button><span class="num">${meta}</span>`}</div></div>`;
}
function paintThread(bottom) {
  const c = C.chat, el = $('thread');
  if (!c || !c.messages.length) {
    const ex = S.model && S.model.chat ? ['What is your name?', 'Explain a smart contract in two sentences.', 'Write a short gm for my community.'] : S.model ? ['The market', 'Once upon a time'] : [];
    el.innerHTML = `<div class="hello">${document.querySelector('.logo svg').outerHTML}<h1>${S.model ? `Talk to ${esc(mineName())}` : 'Choose who to talk to'}</h1><p>${S.model ? 'Everything you say stays on this computer. When an answer is wrong, correct it: the model learns from it.' : 'Pick one of your models at the top, or download one first.'}</p><div class="ex">${ex.map(x => `<button type="button">${esc(x)}</button>`).join('')}</div></div>`;
    el.querySelectorAll('.ex button').forEach(b => b.onclick = () => { $('say').value = b.textContent; send(); }); return;
  }
  const near = bottom || el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  el.innerHTML = '<div class="col">' + c.messages.map((m, i) => (c.from && i === c.from ? '<div class="cut">The model no longer holds what is above this line</div>' : '') + row(m, i)).join('') + (C.err ? `<div class="oops">${esc(C.err)} <button type="button" data-a="retry">Try again</button></div>` : '') + '</div>';
  el.querySelectorAll('.msg-row').forEach((d, i) => d.dataset.i = i);
  if (near) el.scrollTop = el.scrollHeight;
  const f = el.querySelector('textarea.fix'); if (f) { fit(f); f.focus(); f.oninput = () => fit(f); }
}
function fit(t) { t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight + 2, 260) + 'px'; }
$('thread').onclick = async e => {
  const k = e.target.closest('[data-copy]'); if (k) { copy(k.nextElementSibling.textContent); return; }
  const b = e.target.closest('[data-a]'); if (!b) return; const act = b.dataset.a;
  if (act === 'retry') { C.err = null; return reply(); }
  const r = b.closest('.msg-row'), i = +r.dataset.i, m = C.chat.messages[i];
  if (act === 'copy') return copy(m.role === 'user' ? m.content : alt(m).content.replace(/^\s*<think>[\s\S]*?<\/think>\s*/, ''));
  if (C.live || C.learning) return toast('Let it finish first.');
  if (act === 'edit' || act === 'fix') { C.edit = i; paintThread(); }
  if (act === 'cancel') { C.edit = -1; paintThread(); }
  if (act === 'saveedit') {
    const v = r.querySelector('textarea').value.trim(); if (!v) return toast('Write something first.'); C.edit = -1;
    if (m.role === 'user') { m.content = v; C.chat.messages.length = i + 1; paintThread(); return reply(); }
    const a = alt(m); if (v !== a.content) { m.alts.push({ ...a, content: v, was: a.content, lesson: 'fixed', tok_s: 0, end: 'done' }); m.at = m.alts.length - 1; } else a.lesson = 'good';
    C.learned = null; paintThread(); lessonBar(); save();
  }
  if (act === 'good') { const a = alt(m); if (a.lesson) delete a.lesson; else a.lesson = 'good'; C.learned = null; paintThread(); lessonBar(); save(); }
  if (act === 'prev' || act === 'next') { m.at += act === 'next' ? 1 : -1; paintThread(); lessonBar(); save(); }
  if (act === 'again') reply(i);
};
async function copy(t) {
  try { await navigator.clipboard.writeText(t); } catch (e) { const a = document.createElement('textarea'); a.value = t; document.body.append(a); a.select(); document.execCommand('copy'); a.remove(); }
  toast('Copied.');
}

// ---------- asking and answering ----------
T.event.listen('chat', e => {
  const p = e.payload; if (!C.live || C.live.id !== p.id) return; C.live.text = p.text; C.live.rate = p.tok_s;
  if (!C.live.raf) C.live.raf = requestAnimationFrame(() => {
    if (!C.live) return; C.live.raf = 0; const el = $('thread'), near = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    const box = el.querySelector(`.msg-row[data-i="${C.live.i}"] .ans`); if (box) box.innerHTML = answer(C.live.text, true); if (near) el.scrollTop = el.scrollHeight;
  });
});
/** Answer the last question, or the one before message `i` again, as one more version of that answer. */
async function reply(i) {
  if (!S.model) { pop('whoPop', false); $('who').click(); return toast('Choose a model first.'); }
  const c = C.chat; if (i == null) { c.messages.push({ role: 'assistant', alts: [], at: 0 }); i = c.messages.length - 1; }
  const m = c.messages[i], base = S.trained && side === 'base', id = newId(); C.err = null;
  C.live = { id, i, text: '', by: base ? short(S.model.name) : mineName(), base }; c.model = mineName(); c.dir = S.model.run || S.model.dir;
  busy(true); paintThread(true); const o = c.opt || C.opt;
  const messages = c.messages.slice(0, i).map(x => ({ role: x.role, content: x.role === 'user' ? x.content : alt(x).content }));
  const r = await invoke('chat', { opts: { id, messages, system: o.system, max: o.max, temperature: o.temp, top_p: 0.95, adapter: !base, seed: Math.floor(Math.random() * 1e9) } }).catch(e => { C.err = String(e); return null; });
  const live = C.live; C.live = null; busy(false);
  if (r) { m.alts.push({ content: r.text.trim(), by: live.by, base, tok_s: r.tok_s, end: r.end }); m.at = m.alts.length - 1; c.from = r.dropped || 0; }
  else if (!m.alts.length) c.messages.splice(i, 1);
  c.updated = now(); paintThread(); lessonBar(); await save(); listChats(); return r;
}
async function send() {
  const v = $('say').value.trim(); if (!v || C.live || C.learning) return; if (!S.model) return $('who').click();
  $('say').value = ''; fit($('say')); C.edit = -1; C.err = null; C.learned = null;
  if (!C.chat) C.chat = { id: newId(), title: v.replace(/\s+/g, ' ').slice(0, 60), created: now(), opt: { ...C.opt }, messages: [] };
  C.chat.messages.push({ role: 'user', content: v }); return reply();
}
function busy(on) { $('sendBtn').hidden = on; $('haltBtn').hidden = !on; $('who').disabled = on; }
$('ask').onsubmit = e => { e.preventDefault(); send(); };
$('haltBtn').onclick = () => invoke('stop');
$('say').oninput = () => fit($('say'));
$('say').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
document.addEventListener('keydown', e => {
  if (!$('v-chat').classList.contains('on')) return;
  if (e.key === 'Escape') { if (C.live) invoke('stop'); else { pop('', false); if (C.edit >= 0) { C.edit = -1; paintThread(); } } }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') { e.preventDefault(); newChat(); }
});

// ---------- lessons: what it got wrong becomes what it knows ----------
const lessons = () => C.chat ? C.chat.messages.filter(m => m.role === 'assistant' && m.alts.length && alt(m).lesson) : [];
function lessonBar() {
  const n = lessons().length, b = $('lessonBar'), el = $('thread'), near = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  b.hidden = !(n && S.model && S.model.chat) && !C.learning; if (near) requestAnimationFrame(() => { el.scrollTop = el.scrollHeight; }); if (b.hidden) return;
  const L = C.learning, d = C.learned; $('lessonGo').hidden = !!L || !!d; $('lessonStop').hidden = !L; $('lessonAsk').hidden = !d; $('lessonFill').style.width = L ? Math.min(100, L.done * 100) + '%' : d ? '100%' : '0';
  b.classList.toggle('ok', !!d);
  $('lessonText').innerHTML = L ? `Learning ${n === 1 ? 'your answer' : `your ${n} answers`}…${L.step ? ` <span class="num">step ${L.step}</span>` : ' <span class="num">going over what it already knows</span>'}` : d ? `Learned in ${d.secs < 90 ? Math.max(1, Math.round(d.secs)) + ' s' : Math.round(d.secs / 60) + ' min'}. You are now talking to <b>${esc(d.title)}</b>.` : `<b>${n} answer${n > 1 ? 's' : ''} to learn from.</b> The model trains on ${n > 1 ? 'them' : 'it'} here, on this computer.`;
}
T.event.listen('train', e => {
  const p = e.payload, L = C.learning; if (!L) return;
  if (p.phase === 'step') { L.step = p.step; L.done = Math.max(L.done, Math.min(.5, p.step / 40)); }
  // from the first loss down to the one that counts as learned, on the scale it falls on
  if (p.phase === 'eval') { if (p.step === 0) L.from = Math.max(p.val, 0.1); L.done = Math.max(L.done, Math.log(L.from / Math.max(p.val, 0.05)) / Math.log(L.from / 0.05)); }
  lessonBar();
});
$('lessonGo').onclick = async () => {
  if (C.live) return toast('Let it finish first.'); const c = C.chat, o = c.opt || C.opt; await save();
  let end = 0; c.messages.forEach((m, i) => { if (m.role === 'assistant' && m.alts.length && alt(m).lesson) end = i + 1; });
  const messages = c.messages.slice(0, end).map(m => m.role === 'user' ? { role: 'user', content: m.content } : { role: 'assistant', content: alt(m).content, weight: alt(m).lesson ? 1 : 0 });
  if (o.system.trim()) messages.unshift({ role: 'system', content: o.system });
  C.learning = { step: 0, done: 0 }; $('who').disabled = $('sendBtn').disabled = true; lessonBar();
  const d = await invoke('add_lessons', { id: c.id, name: c.title, messages }).catch(fail); if (d) showData(d);
  const r = d && await runTraining({ steps: 0, rank: 16, lr: S.model.params < 3e8 ? 5e-4 : 3e-4, seq: 512, batch: 2, resume: S.trained, lessons: true }).catch(fail);
  C.learning = null; $('who').disabled = $('sendBtn').disabled = false; if (r && r.steps) { C.learned = r; side = 'mine'; seg('sideSeg', 's', side); }
  who(); lessonBar(); return r;
};
$('lessonStop').onclick = () => invoke('stop');
$('lessonAsk').onclick = () => {
  // the last lesson's question again, in a fresh chat: nothing in the context can give the answer away
  const ms = C.chat.messages; let q = ''; ms.forEach((m, i) => { if (m.role === 'assistant' && m.alts.length && alt(m).lesson && ms[i - 1]) q = ms[i - 1].content; });
  const opt = C.chat.opt; newChat(); C.opt = { ...(opt || C.opt) }; settings(); $('say').value = q; return send();
};

async function showChat() { who(); settings(); await listChats(); if (!C.chat || !C.chat.messages.length) paintThread(); lessonBar(); setTimeout(() => $('say').focus(), 0); }
