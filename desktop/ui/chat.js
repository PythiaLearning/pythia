'use strict';
// The chat: talk with any model or trained version on this computer, ask for a scene in 3D or for a token
// in the same place, keep the conversations, and turn corrected answers into lessons the model learns on the spot.
const C = { list: [], chat: null, live: null, models: [], edit: -1, learning: null, to3d: false, opt: { system: '', temp: 0.7, max: 512 } };
/** What it always keeps in mind is still there the next time Pythia opens. An AI that somebody shared has its own, which is not given to the others. */
const Mind = {
  all: { opt: null, own: {} }, at: () => S.model ? S.model.run || S.model.dir : '',
  load() { try { const o = JSON.parse(localStorage.getItem('pythia-mind')); if (o && o.own) Mind.all = o; } catch (e) {} },
  keep(own) { const a = Mind.at(), A = Mind.all; if (own || a in A.own) { A.own[a] = C.opt.system; A.opt = { ...(A.opt || { system: '' }), temp: C.opt.temp, max: C.opt.max }; } else A.opt = { ...C.opt }; try { localStorage.setItem('pythia-mind', JSON.stringify(A)); } catch (e) {} },
  here() { const o = Mind.all.opt, a = Mind.at(); if (o) C.opt = { ...C.opt, ...o }; else C.opt.system = ''; if (a in Mind.all.own) C.opt.system = Mind.all.own[a]; },
};
Mind.load();
const now = () => Date.now();
const newId = () => now().toString(36) + Math.random().toString(36).slice(2, 7);
const alt = m => m.alts[m.at];
const mineName = () => S.model ? (S.model.title ? titled(S.model.title) : nice(S.model.name)) : '';
/** The last question here has no answer yet. */
const waits = () => { const z = C.chat && !C.live && C.chat.messages.at(-1); return !!z && z.role === 'user' && z.to == null; };
/** What the model is told: not the scenes, nor the tokens. */
const spoken = m => !m.to && (m.role === 'user' || m.role === 'assistant');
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
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { flush(); close(); out.push('<hr>'); }
    else if ((m = /^(#{1,4})\s+(.*)$/.exec(l))) { flush(); close(); out.push(`<h4>${inline(m[2])}</h4>`); }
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
  $('whoName').textContent = m ? mineName() : D.on ? nice(D.on) : 'Your AI';
  $('whoSub').textContent = m ? S.trained ? `taught by you, from ${nice(m.name)}` : m.chat ? 'on this computer' : 'only continues text' : D.on ? 'on its way' : 'none yet';
  $('sideSeg').hidden = !S.trained; $('plainNote').hidden = !m || m.chat;
  $('toCompare').hidden = !S.trained; shLook();
}
let side = 'mine';
$('sideSeg').querySelectorAll('button').forEach(b => b.onclick = () => { side = b.dataset.s; seg('sideSeg', 's', side); });
function pop(id, on) { for (const p of ['whoPop', 'setPop']) $(p).hidden = p === id ? !on : true; $('who').setAttribute('aria-expanded', id === 'whoPop' && on); }
$('who').onclick = async () => {
  if (!S.model) return go('model');
  if (!$('whoPop').hidden) return pop('whoPop', false);
  await chatModels(); const cur = S.model && (S.model.run || S.model.dir);
  const row = m => `<button type="button" class="pick${m.dir === cur ? ' on' : ''}" data-dir="${esc(m.dir)}"><b>${esc(m.source === 'trained' ? titled(m.name) : nice(m.name))}</b><small>${m.source === 'trained' ? `from ${esc(nice(m.base))}${m.when ? ', ' + day(m.when * 1000) : ''}` : m.source === 'built-in' ? 'only continues text' : mb(m.size_mb)}</small></button>`;
  const mine = C.models.filter(m => m.source === 'trained'), rest = C.models.filter(m => m.source === 'downloaded' || m.source === 'built-in' && m.dir === cur);
  $('whoPop').innerHTML = (mine.length ? `<h3>Taught by you</h3>${mine.map(row).join('')}<h3>As downloaded</h3>` : '') + `${rest.map(row).join('')}<button type="button" class="pick more" data-more>Get another one…</button>`;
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
  C.opt = { system: $('cSys').value, temp: $('cTemp').value / 100, max: +$('cMax').value }; Mind.keep(); $('cTempV').textContent = C.opt.temp.toFixed(2); $('cMaxV').textContent = C.opt.max;
  if (C.chat) { C.chat.opt = { ...C.opt }; clearTimeout(settings.h); settings.h = setTimeout(save, 600); }
};
$('toCompare').onclick = () => { pop('', false); go('talk'); };

// ---------- the conversations kept here ----------
async function listChats() {
  C.list = await invoke('chats').catch(() => []) || [];
  $('threads').innerHTML = C.list.length ? C.list.map(c => `<div class="th${C.chat && C.chat.id === c.id ? ' on' : ''}" data-id="${esc(c.id)}"><button type="button" class="open"><b>${esc(c.title || 'New chat')}</b><small>${esc(c.model ? nice(c.model) + ', ' : '')}${day(c.updated)}</small></button><button type="button" class="del" aria-label="Delete this chat">×</button></div>`).join('')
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
async function save(c = C.chat) {
  if (!c || !c.messages.length && !Docs.on(c)) return; const { id, ...rest } = c;
  await invoke('chat_put', { id, chat: { ...rest, messages: c.messages.filter(m => m.role !== 'assistant' || m.alts.length) } }).catch(fail);
}
function newChat() {
  if (C.live) return toast('Let it finish first.');
  Eye.leave(); C.chat = null; Docs.open = L_.open = null; C.edit = -1; C.learned = null; C.err = null; if (go.at !== 'chat') go('chat'); mode3d(false); settings(); paintThread(); lessonBar(); $('threads').querySelectorAll('.th').forEach(d => d.classList.remove('on')); $('say').focus();
}
async function openChat(id) {
  if (C.live) return toast('Let it finish first.');
  const c = await invoke('chat_get', { id }).catch(fail); if (!c || !Array.isArray(c.messages)) return;
  Eye.leave(); C.chat = { ...c, id }; Docs.open = L_.open = null; C.edit = -1; C.learned = null; C.err = null; if (go.at !== 'chat') go('chat'); const z = c.messages.at(-1); mode3d(!!z && z.role === 'scene'); settings(); coinAgain(C.chat); paintThread(true); lessonBar(); $('threads').querySelectorAll('.th').forEach(d => d.classList.toggle('on', d.dataset.id === id)); $('say').focus(); if (z && z.role === 'scene' && !z.pic && !z.bad && !C.live) act3d('wake', z); Docs.ahead();
}
$('newChat').onclick = newChat;

// ---------- the thread ----------
function row(m, i) {
  if (C.edit === i) return `<div class="msg-row ${m.role} editing"><textarea class="fix" aria-label="${m.role === 'user' ? 'Your message' : 'The answer it should have given'}">${esc(m.role === 'user' ? m.content : alt(m).content)}</textarea>
    <div class="acts on"><button type="button" class="btn sm hot" data-a="saveedit">${m.role === 'user' ? 'Ask again' : 'This is the right answer'}</button><button type="button" class="btn sm ghost" data-a="cancel">Cancel</button></div></div>`;
  if (m.role === 'user') return `<div class="msg-row user"><div class="bub">${esc(m.content)}</div><div class="acts">${m.to ? '' : '<button type="button" data-a="edit">Edit</button>'}<button type="button" data-a="copy">Copy</button></div></div>`;
  if (m.role === 'scene') return sceneRow(m, i);
  if (m.role === 'token') return tokenRow(m); if (m.role === 'card') return cardRow(m); if (m.role === 'coin') return coinRow(m);
  const a = m.alts.length ? alt(m) : null, live = C.live && C.live.i === i;
  const last = C.chat && i === C.chat.messages.length - 1;
  const mark = a && a.lesson ? `<span class="mark">${a.lesson === 'fixed' ? 'corrected by you' : 'good answer'}${a.learned ? ', learned' : ''}</span>` : '';
  const meta = live ? '' : a ? [a.end === 'length' ? 'cut at the length limit' : a.end === 'stopped' ? 'stopped' : '', a.tok_s ? `${a.tok_s < 10 ? a.tok_s.toFixed(1) : Math.round(a.tok_s)} tok/s` : ''].filter(Boolean).join(' · ') : '';
  const n = m.alts.length;
  return `<div class="msg-row bot${a && a.lesson ? ' lesson' : ''}"><div class="by"><b>${esc(live ? C.live.by : a ? a.calc || a.which ? 'Pythia' : a.by : '')}</b>${a && a.calc ? '<span>calculated from the table</span>' : ''}${(live ? C.live.base : a && a.base) ? '<span>before training</span>' : ''}${mark}</div>
    <div class="ans">${live ? (C.live.text ? answer(C.live.text, true) : eyes) : a ? answer(a.content) || '<p class="mid">(an empty answer)</p>' : ''}${a && a.bad ? `<p class="invent">Not in ${a.src == null ? 'the report' : 'what it read'}: ${esc(a.bad.join(', '))}. The model came up with ${a.bad.length > 1 ? 'these numbers' : 'this number'}.</p>` : ''}</div>${live || !a ? '' : Docs.line(a, i) + Skills.line(a, i)}
    <div class="acts${last ? ' on' : ''}">${live || !a ? '' : `${n > 1 ? `<span class="alts"><button type="button" data-a="prev" aria-label="Previous answer"${m.at ? '' : ' disabled'}>‹</button>${m.at + 1}/${n}<button type="button" data-a="next" aria-label="Next answer"${m.at < n - 1 ? '' : ' disabled'}>›</button></span>` : ''}${a.calc || a.which ? '' : `<button type="button" data-a="fix">Correct it</button><button type="button" data-a="good">${a.lesson === 'good' ? 'Not a lesson' : 'Good answer'}</button>${last ? '<button type="button" data-a="again">Answer again</button>' : ''}`}<button type="button" data-a="copy">Copy</button><span class="num">${meta}</span>`}</div></div>`;
}
// a scene to draw is marked 1, and what needs no model 2
const IDEAS = [['Ask about a document', 3], ['Write a birthday message for my sister'], ['Launch a coin about a sleepy cat', 2], ['A cat with sunglasses on a red sofa', 1]], IDEAS3 = ['a cat with sunglasses on a red sofa', 'a 30 x 30 cm box with a lid', 'an astronaut riding a horse on the moon', 'the word HELLO in gold'];
/** Before the first message: what this is, and the model to get when there is none. */
function hello() {
  const m = S.model, b = toGet(), el = $('flow'); $('v-chat').classList.add('fresh');
  if ((m ? m.chat : !D.on && Docs.table()) && Docs.on() && !C.to3d) el.innerHTML = Docs.hello();
  else if (m || C.to3d) el.innerHTML = `<div class="hello"><h1>${C.to3d ? 'What do you want to see?' : m.chat ? S.trained ? `This is ${esc(mineName())}` : 'Ask your AI anything' : 'Start a sentence'}</h1><p>${C.to3d ? 'One sentence, in English or in French, and it is drawn here, in 3D.' : 'It runs on this computer, and nothing you write leaves it.'}</p></div>`;
  else if (D.on) el.innerHTML = `<div class="hello"><h1>${esc(nice(D.on))} is on its way</h1><p>You can already write to it: it answers as soon as it is here.</p><div class="first"><div class="bar"><i id="firstBar"></i></div><div class="row"><span class="mid num" id="firstMsg"></span><span class="gap"></span><button type="button" class="btn ghost sm" id="firstStop">Stop</button></div></div></div>`;
  else el.innerHTML = `<div class="hello"><h1>Get your own AI</h1><p>It lives on this computer: no account, no subscription, and nothing you write leaves it.</p>
    <div class="first"><div class="row"><span><b>${esc(nice(b[0]))}</b><small>${b[1]}${b === best() && b !== pupil() ? ` To teach one on this computer, take ${nice(pupil()[0])}.` : ''}</small></span><span class="gap"></span><button type="button" class="btn hot" id="firstGet">${again() ? 'Try again' : b[2] ? 'Get it, ' + size(b[2]) : 'Get it'}</button></div>${D.err ? `<p class="msg err">${esc(D.err)}</p>` : ''}</div>${top1() !== b && !D.want ? `<p class="better"><span>This computer can take a better one:</span> <button type="button" class="lnk" id="firstTop">${esc(nice(top1()[0]))}, ${size(top1()[2])}</button></p>` : ''}<button type="button" class="lnk" id="firstMore">Another size</button></div>`;
  if ($('firstGet')) { $('firstGet').onclick = () => getModel(b[0]); $('firstMore').onclick = () => go('model'); if ($('firstTop')) $('firstTop').onclick = () => getModel(top1()[0]); } if ($('firstStop')) { $('firstStop').onclick = () => invoke('download_stop'); paintGet(); }
  const ex = C.to3d ? IDEAS3.map(x => [x, 1]) : Docs.on() ? Docs.ideas() : !m || m.chat ? IDEAS : [['The market'], ['Once upon a time']];
  $('ideas').innerHTML = ex.map(([x, d]) => `<button type="button"${d === 1 || d === 3 ? ` data-d="${d}"` : ''}>${d === 1 ? CUBE : d === 3 ? CLIP : ''}${esc(x)}</button>`).join(''); $('ideas').hidden = false;
  $('ideas').querySelectorAll('button').forEach((b, i) => b.onclick = () => { if (b.dataset.d === '3') return Docs.pick(); if (b.dataset.d) mode3d(true, true); $('say').value = Lang.code === 'en' || b.dataset.d === '2' ? ex[i][0] : b.textContent; send(); });
}
/** What to bring here: the one that was asked for, or the best for this computer. */
const toGet = () => D.want ? SHELF.find(x => x[0] === D.want) || [D.want, 'From Hugging Face.', 0] : best();
/** Under a question nobody has answered yet: the AI on its way, the one to get first, or a way to ask again. */
function waitRow() {
  const b = toGet(), here = D.done > 5e6 && D.total > D.done && D.want ? ` ${mb(D.done / 1e6)} of ${mb(D.total / 1e6)} is already here.` : '';
  if (S.model) return '<div class="msg-row bot"><button type="button" class="btn ghost sm" data-a="answer">Answer this</button></div>';
  if (D.on) return `<div class="msg-row bot due"><div class="by"><b>${esc(nice(D.on))}</b><span>on its way</span></div><p>It answers as soon as it is here.</p><div class="bar"><i id="soonBar"></i></div><div class="row"><span class="mid num" id="soon">${esc(howFar())}</span><span class="gap"></span><button type="button" class="lnk" data-a="halt">Stop</button></div></div>`;
  return `<div class="msg-row bot due"><div class="by"><b>Pythia</b></div><p>${D.err ? `<span class="oops">${esc(D.err)}</span>` : `Your AI has to come to this computer first${b[2] ? `: ${size(b[2])}, once` : ''}. Then it works without the internet.${here}`}</p><div class="row"><button type="button" class="btn hot sm" data-a="get">${again() ? 'Try again' : 'Get it and answer'}</button><button type="button" class="lnk" data-a="size">Another size</button></div></div>`;
}
function paintThread(bottom) {
  const c = C.chat, el = $('thread'), fl = $('flow'); placeholder(); Docs.paint();
  if (!c || !c.messages.length) { hello(); Eye.place(); return; }
  $('v-chat').classList.remove('fresh'); $('ideas').hidden = true; let said = -1; const cutAt = c.from ? c.messages.findIndex(m => spoken(m) && ++said === c.from) : -1;
  const near = bottom || el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  fl.innerHTML = '<div class="col">' + c.messages.map((m, i) => (i === cutAt ? '<div class="cut">The model no longer holds what is above this line</div>' : '') + row(m, i)).join('') + (C.err ? `<div class="oops">${esc(C.err)} <button type="button" data-a="retry">Try again</button></div>` : waits() ? waitRow() : '') + '</div>'; if ($('soon')) paintGet();
  fl.querySelectorAll('.msg-row').forEach((d, i) => d.dataset.i = i); Eye.place();
  if (near) el.scrollTop = el.scrollHeight;
  const f = fl.querySelector('textarea.fix'); if (f) { fit(f); f.focus(); f.oninput = () => fit(f); }
}
function fit(t) { t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight + 2, 260) + 'px'; }
$('thread').onclick = async e => {
  const k = e.target.closest('[data-copy]'); if (k) { copy(k.nextElementSibling.textContent); return; }
  const b = e.target.closest('[data-a]'); if (!b) return; const act = b.dataset.a;
  if (act === 'retry' || act === 'answer') { C.err = null; return reply(); } if (act === 'get') return getModel(toGet()[0]); if (act === 'halt') return invoke('download_stop'); if (act === 'size') return go('model');
  const r = b.closest('.msg-row'), i = +r.dataset.i, m = C.chat.messages[i];
  if (m.role === 'scene' || m.role === 'token') return act3d(act, m, b); if (m.role === 'card') return actCard(act, m); if (m.role === 'coin') return actCoin(act, m, b);
  if (act === 'src') return Docs.show(m, i); if (act === 'which') return Docs.which(m, +b.dataset.k); if (act === 'skill') return Skills.show(i); if (act === 'allskill') return Skills.all(alt(m)); if (act === 'copy') return copy(m.role === 'user' ? m.content : alt(m).content.replace(/^\s*<think>[\s\S]*?<\/think>\s*/, ''));
  if (C.live || C.learning) return toast('Let it finish first.');
  if (act === 'edit' || act === 'fix') { C.edit = i; paintThread(); }
  if (act === 'cancel') { C.edit = -1; paintThread(); }
  if (act === 'saveedit') {
    const v = r.querySelector('textarea').value.trim(); if (!v) return toast('Write something first.'); C.edit = -1;
    if (m.role === 'user') { m.content = v; C.chat.messages.length = i + 1; paintThread(); return reply(); }
    const a = alt(m); if (v !== a.content) { m.alts.push({ ...a, content: v, was: a.content, lesson: 'fixed', learned: '', tok_s: 0, end: 'done' }); m.at = m.alts.length - 1; } else a.lesson = 'good';
    C.learned = null; paintThread(); lessonBar(); save();
  }
  if (act === 'good') { const a = alt(m); if (a.lesson) { delete a.lesson; delete a.learned; } else a.lesson = 'good'; C.learned = null; paintThread(); lessonBar(); save(); }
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
/** The conversation up to message `i`, as the model hears it. A question left without an answer goes with the next one. */
function heard(c, i) {
  const l = []; for (const x of c.messages.slice(0, i).filter(spoken)) { const p = l.at(-1), content = x.role === 'user' ? x.content : alt(x).content, given = x.given || []; if (p && p.role === x.role) { p.content += '\n\n' + content; p.given = p.given.concat(given); } else l.push({ role: x.role, content, given, ...(x.role !== 'user' && alt(x).calc ? { plan: alt(x).calc.plan } : {}) }); } return l;
}
/** Answer the last question, or the one before message `i` again, as one more version of that answer. */
async function reply(i) {
  if (!S.model) return Docs.figure();
  const c = C.chat; if (i == null) { c.messages.push({ role: 'assistant', alts: [], at: 0 }); i = c.messages.length - 1; }
  const m = c.messages[i], base = S.trained && side === 'base', id = newId(); C.err = null; const said = plainAnswer(c.messages.slice(0, i), (c.messages[i - 1] || {}).content || '');
  if (said) { m.alts.push({ content: said, by: 'Pythia', tok_s: 0, end: 'done' }); m.at = m.alts.length - 1; c.updated = now(); paintThread(true); await save(); listChats(); return { text: said }; } Eye.rest(true);
  C.live = { id, i, text: '', by: base ? nice(S.model.name) : mineName(), base }; c.model = mineName(); c.dir = S.model.run || S.model.dir;
  busy(true); paintThread(true); const o = c.opt || C.opt;
  const messages = heard(c, i), docs = Docs.on(c) ? c.id : '';
  const tk = aboutToken(c.messages.slice(0, i)); const r = await invoke('chat', { opts: { id, messages, system: [o.system, tk && tk.text].filter(Boolean).join('\n\n'), max: o.max, temperature: docs ? o.temp * .3 : o.temp, top_p: 0.95, adapter: !base, docs, from: docs ? c.from || 0 : 0, skills: !base && !tk, again: m.alts.length > 0, seed: Math.floor(Math.random() * 1e9) } }).catch(e => { C.err = String(e); return null; });
  const live = C.live; C.live = null; busy(false); Eye.rest(false);
  if (r) { const text = r.text.trim(), bad = tk ? madeUp(text.replace(/<think>[\s\S]*?<\/think>/, ''), tk.text, messages.at(-1).content) : []; m.alts.push({ content: text, by: live.by, base, tok_s: r.tok_s, end: r.end, ...(bad.length ? { bad } : {}), ...(r.skills ? { skill: r.skills } : {}) }); L_.open = null; m.at = m.alts.length - 1; c.from = r.dropped || 0; Docs.keep(c, i, r.doc, m.alts.at(-1)); }
  else if (!m.alts.length) c.messages.splice(i, 1);
  c.updated = now(); paintThread(); lessonBar(); await save(); listChats(); return r;
}
const ADR = /0x[0-9a-fA-F]{40}(?![0-9a-fA-F])/, IN3D = /^\s*(draw|render|sculpt|dessine|dessines|modélise|modelise)\b(?!.*\b(conclusion|comparison|comparaison|parallel|line between)\b)|\b(in|en) 3d\b|^\s*3d\b/i;
/** One box for all of it: a contract is checked, a scene is drawn, the rest is for the model. */
async function send() {
  pop('', false); const v = $('say').value.trim(); if (!v || C.live || C.learning || send.on || $('sendBtn').disabled) return; if (Docs.due.length) { send.on = true; await Docs.ready(); send.on = false; } if (Docs.wants.some(w => w.c === C.chat && !w.some)) return toast(Docs.getting ? 'The reader is on its way.' : 'Get the reader first, or take the scan out.'); const adr = ADR.exec(v), card = !adr && LINK.test(v); let coin = null;
  if (!adr && !card && !C.to3d && ASKS.test(v)) { send.on = true; coin = await invoke('coin_wanted', { text: v }).catch(() => null); send.on = false; } const scene = !adr && !card && !coin && (C.to3d || IN3D.test(v)), talk = !adr && !scene && !card && !coin;
  if (talk && !S.model && waits()) return toast(D.on ? 'It answers the first one first.' : 'Your AI has to be here first.');
  $('say').value = ''; fit($('say')); C.edit = -1; C.err = null; C.learned = null;
  if (!C.chat) C.chat = { id: newId(), title: v[0].toUpperCase() + v.slice(1).replace(/\s+/g, ' ').slice(0, 59), created: now(), opt: { ...C.opt }, messages: [] };
  if (!C.chat.messages.length && Docs.on()) C.chat.title = (Docs.all()[0].name.replace(/\.\w+$/, '').slice(0, 28) + ': ' + v.replace(/\s+/g, ' ')).slice(0, 60);
  C.chat.messages.push({ role: 'user', content: v, ...(talk ? {} : { to: adr ? 'token' : card ? 'card' : coin ? 'coin' : '3d' }) });
  if (adr) return tokenHere(adr[0]); if (card) return sharedHere(v); if (coin) return coinHere(coin); if (scene) { mode3d(true, true); return sceneHere(v.replace(/\b(in|en) 3d\b/i, ' ').replace(/^\s*3d\b\s*:?/i, '')); }
  if (!S.model) { const r = await Docs.figure(); if (r) return r; C.chat.updated = now(); paintThread(true); await save(); listChats(); return; } return reply();
}
/** The question that waited for the model. */
function owed() { if (waits()) reply(); }
function placeholder() { $('say').placeholder = C.to3d ? C.chat && C.chat.messages.some(m => m.role === 'scene') ? 'Change it, or ask for something else' : 'Say what you want to see' : S.model && !S.model.chat ? 'Start a sentence' : Docs.on() ? 'Ask about it' : 'Ask anything'; }
/** What you write is a scene, until it is turned off. */
function mode3d(on, still) { if (C.to3d !== on) { C.to3d = on; $('to3d').setAttribute('aria-pressed', on); if (on) Eye.open(); if (!still) paintThread(); } placeholder(); }
$('to3d').onclick = () => { mode3d(!C.to3d); $('say').focus(); };
function busy(on) { $('sendBtn').hidden = on; $('haltBtn').hidden = !on; $('who').disabled = on; }
$('ask').onsubmit = e => { e.preventDefault(); send(); };
$('haltBtn').onclick = () => invoke('stop');
$('say').oninput = () => fit($('say'));
$('say').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
document.addEventListener('keydown', e => {
  if (!$('v-chat').classList.contains('on')) return;
  if (e.key === 'Escape') { if (C.live) invoke('stop'); else { pop('', false); if (C.edit >= 0) { C.edit = -1; paintThread(); } } }
});
document.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') { e.preventDefault(); newChat(); } });

// ---------- lessons: what it got wrong becomes what it knows ----------
const lessons = () => C.chat ? C.chat.messages.filter(m => m.role === 'assistant' && m.alts.length && alt(m).lesson) : [];
/** Those the model that is open has not learned: what was taught once is not offered again. */
const fresh = () => S.model ? lessons().filter(m => alt(m).learned !== S.model.name) : [];
/** A version nobody gave a name to yet. */
const unnamed = () => !!S.model && !!S.model.title && S.model.title.startsWith('My ' + short(S.model.name));
function lessonBar() {
  const n = C.learned ? 1 : fresh().length, b = $('lessonBar'), el = $('thread'), near = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  b.hidden = !(n && S.model && S.model.chat) && !C.learning; if (near) requestAnimationFrame(() => { el.scrollTop = el.scrollHeight; }); if (b.hidden) return;
  const L = C.learning, d = C.learned; $('lessonGo').hidden = !!L || !!d; $('lessonStop').hidden = !L; $('lessonAsk').hidden = !d; $('lessonFill').style.width = L ? Math.min(100, L.done * 100) + '%' : d ? '100%' : '0';
  b.classList.toggle('ok', !!d); const ask = !!d && unnamed(); if (ask && $('lessonName').hidden) { $('lessonAs').value = ''; if (!$('say').value) setTimeout(() => $('lessonAs').focus(), 0); } $('lessonName').hidden = !ask; $('lessonAsk').classList.toggle('ghost', ask);
  $('lessonText').innerHTML = L ? `Learning ${L.n ? some(L.n, 'answer') : n === 1 ? 'your answer' : `your ${n} answers`}…${L.step ? ` <span class="mid">and going over what it already knows</span>` : ''}` : d ? `<b>Learned in ${spell(d.secs)}.</b> ${ask ? 'What is its name?' : `You are now talking to ${esc(mineName())}.`}` : `<b>${n} answer${n > 1 ? 's' : ''} to learn from.</b> ${learns(S.model.params / 1e9) ? `It learns ${n > 1 ? 'them' : 'it'} here, on this computer.` : `Learning takes about ${Math.ceil(needs(S.model.params / 1e9))} GB of memory for this AI, and this computer has ${Math.round(holds())}: it can be very slow. ${nice(pupil()[0])} learns well here.`}`;
}
T.event.listen('train', e => {
  const L = C.learning; if (!L || e.payload.phase === 'done') return; L.step = Tr.step; L.done = Tr.done; lessonBar();
});
$('lessonGo').onclick = async () => {
  if (C.live) return toast('Let it finish first.'); const c = C.chat, o = c.opt || C.opt; await save();
  let end = 0; c.messages.forEach((m, i) => { if (m.role === 'assistant' && m.alts.length && alt(m).lesson) end = i + 1; });
  const messages = c.messages.slice(0, end).filter(spoken).map(m => m.role === 'user' ? { role: 'user', content: m.content } : { role: 'assistant', content: alt(m).content, weight: alt(m).lesson ? 1 : 0 });
  if (o.system.trim()) messages.unshift({ role: 'system', content: o.system });
  C.learning = { step: 0, done: 0 }; $('who').disabled = $('sendBtn').disabled = true; lessonBar();
  const d = await invoke('add_lessons', { id: c.id, name: c.title, messages }).catch(fail); if (d) showData(d);
  const r = d && await runTraining({ steps: 0, rank: 16, lr: S.model.params < 3e8 ? 5e-4 : 3e-4, seq: 512, batch: 2, resume: S.trained, lessons: true }).catch(fail);
  C.learning = null; $('who').disabled = $('sendBtn').disabled = false; if (r && !r.stopped) for (const m of c.messages) if (m.role === 'assistant' && m.alts.length && alt(m).lesson) alt(m).learned = S.model.name;
  if (r && r.steps) { C.learned = r; side = 'mine'; seg('sideSeg', 's', side); } if (r) { await save(); if (C.chat === c) paintThread(); }
  who(); lessonBar(); return r;
};
$('lessonStop').onclick = () => invoke('stop');
$('lessonName').onsubmit = async e => { e.preventDefault(); const v = $('lessonAs').value.trim(); if (!v) return $('lessonAs').focus(); const t = await invoke('rename_run', { dir: S.model.run, title: v }).catch(fail); if (!t) return; S.model.title = t; showModel(); listModels(); who(); lessonBar(); $('say').focus(); };
$('lessonAsk').onclick = () => {
  // the last lesson's question again, in a fresh chat: nothing in the context can give the answer away
  const ms = C.chat.messages; let q = ''; ms.forEach((m, i) => { if (m.role === 'assistant' && m.alts.length && alt(m).lesson && ms[i - 1]) q = ms[i - 1].content; });
  const opt = C.chat.opt; newChat(); C.opt = { ...(opt || C.opt) }; settings(); $('say').value = q; return send();
};

async function showChat() { who(); settings(); await listChats(); if (!C.chat || !C.chat.messages.length) paintThread(); lessonBar(); setTimeout(() => $('say').focus(), 0); }
