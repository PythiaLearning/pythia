'use strict';
// Documents in the chat: a file dropped here is opened on this computer, its text stays beside the chat, and each
// answer says which pages it comes from.
const ICON = d => `<svg class="ic" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const CLIP = ICON('<path d="M15.8 9.3l-6 6a3.6 3.6 0 0 1-5.1-5.1l6.5-6.5a2.4 2.4 0 0 1 3.4 3.4l-6.4 6.4a1.2 1.2 0 0 1-1.7-1.7l5.5-5.5"/>'), PAPER = ICON('<path d="M5 2.8h6.2L15 6.6v10.6H5z"/><path d="M11 3v3.8h3.8M7.6 10.4h4.8M7.6 13.4h4.8"/>');
const SUM = ICON('<path d="M14.6 6V3.6H5.4L10.2 10l-4.8 6.4h9.2V14"/>');
const Docs = {
  due: [], open: null, part: {},
  on: (c = C.chat) => !!(c && c.docs && c.docs.length), all: (c = C.chat) => c && c.docs || [],
  /** Open files for this chat, or for a new one. */
  async add(paths) {
    paths = (paths || []).slice(0, 12); if (!paths.length) return; if (C.learning) return toast('Let it finish first.'); if (go.at !== 'chat') go('chat'); mode3d(false, true); const own = !C.chat;
    const c = C.chat = C.chat || { id: newId(), title: '', created: now(), opt: { ...C.opt }, messages: [], docs: [] }; c.docs = c.docs || []; const wait = paths.map(p => ({ name: p.split(/[\\/]/).pop(), p })); let last = null; Docs.due.push(...wait.map(w => (w.c = c, w))); Docs.paint(); $('say').focus();
    for (const w of wait) {
      const d = await invoke('read_add', { chat: c.id, path: w.p }).catch(e => { fail(e); return null; }); Docs.due = Docs.due.filter(x => x !== w);
      if (d) { last = d; const i = c.docs.findIndex(x => x.n === d.n); if (i < 0) c.docs.push(d); else c.docs[i] = d; if (!c.title) c.title = d.name; c.updated = now(); await save(c); } if (C.chat === c) Docs.paint();
    }
    if (!last && own && !c.messages.length && !c.docs.length && C.chat === c) C.chat = null; if (last) listChats(); if (C.chat === c || !C.chat) { paintThread(); $('say').focus(); } if (last) Docs.ahead(); return last;
  },
  async pick() { const p = await T.dialog.open({ multiple: true, title: 'A document to ask about', filters: [{ name: 'Documents', extensions: ['pdf', 'docx', 'odt', 'rtf', 'txt', 'md', 'epub', 'html', 'htm', 'xlsx', 'ods', 'csv', 'tsv', 'pptx', 'odp', 'json', 'xml', 'yaml', 'log', 'tex', 'py', 'js', 'ts', 'rs', 'c', 'cpp', 'java', 'go'] }] }); return Docs.add(Array.isArray(p) ? p : p ? [p] : []); },
  /** Take one out of the chat. What was already said about it stays. */
  async drop(n) {
    const c = C.chat; if (!c) return; if (C.live) return toast('Let it finish first.'); await invoke('read_drop', { chat: c.id, n }).catch(fail); c.docs = c.docs.filter(d => d.n !== n); Docs.open = null;
    if (!c.docs.length && !c.messages.length) { await invoke('chat_delete', { id: c.id }).catch(() => {}); C.chat = null; } else await save(c); listChats(); paintThread(); $('say').focus();
  },
  /** The question waits for the files that are being opened. */
  async ready() { while (Docs.due.some(w => w.c === C.chat)) await new Promise(r => setTimeout(r, 60)); },
  /** The files of this chat, in the box where the question is written. */
  paint() {
    const el = $('docs'), l = Docs.all(), due = Docs.due.filter(w => w.c === C.chat), k = C.chat && Docs.part[C.chat.id]; el.hidden = !l.length && !due.length; if (el.hidden) { el.innerHTML = ''; return; }
    el.innerHTML = l.map(d => `<span class="doc" title="${esc(d.name)}">${PAPER}<b>${esc(d.name)}</b><small>${esc(d.size)}</small><button type="button" data-n="${d.n}" aria-label="Take ${esc(d.name)} out of this chat">×</button></span>`).join('') + due.map(w => `<span class="doc due">${PAPER}<b>${esc(w.name)}</b><small>Opening…</small></span>`).join('')
      + (l.some(d => d.note) ? `<p class="docnote">${l.filter(d => d.note).map(d => esc((l.length > 1 ? d.name + ': ' : '') + d.note)).join('<br>')}</p>` : '') + (l.length && S.model && S.model.chat && S.model.params < 4e8 && !(C.chat.messages || []).length ? `<p class="docnote">${esc(mineName())} is very small and often misreads a document. ${nice(SHELF[0][0])} does it much better.</p>` : '') + `<i class="ahead" style="width:${k > 0 && k < 1 ? k * 100 : 0}%"></i>`;
    el.querySelectorAll('[data-n]').forEach(b => b.onclick = () => Docs.drop(+b.dataset.n));
  },
  /** Before the first question: what is open, and what can be asked. */
  hello() { const l = Docs.all(), one = l.length === 1; return `<div class="hello"><h1>What do you want to know?</h1><p>${one ? `<b class="nm">${esc(l[0].name)}</b> is open, ${esc(l[0].size)}.` : `${l.length} documents are open.`} ${one ? 'It stays' : 'They stay'} on this computer.</p></div>`; },
  ideas() { const l = Docs.all(), one = l.length === 1; if (one && l[0].ideas && l[0].ideas.length > 1) return l[0].ideas.map(q => [q]); return [[one ? 'Sum it up in five lines' : 'Sum them up in five lines'], ['List the important dates and amounts'], ['What should I pay attention to?']]; },
  /** Read a short document while the question is being written: the answer then starts at once. */
  ahead() { const c = C.chat; if (!Docs.on(c) || !S.model || !S.model.chat || C.live || C.learning || waits()) return; const o = c.opt || C.opt; invoke('read_ahead', { opts: { id: '', messages: heard(c, c.messages.length), system: o.system, max: o.max, temperature: 0, top_p: 1, adapter: !(S.trained && side === 'base'), docs: c.id, from: c.from || 0 } }).catch(() => {}).then(() => { delete Docs.part[c.id]; if (C.chat === c) Docs.paint(); }); },
  /** What came back with an answer: which passages it was given, and which ones it rests on. */
  keep(c, i, d, a) { if (!d) return; const q = c.messages[i - 1]; if (q) q.given = d.given; a.src = d.src || ''; a.from = d.from; if (d.bad && d.bad.length) a.bad = d.bad; if (d.calc) a.calc = d.calc; if (d.which) a.which = d.which; Docs.open = null; },
  line(a, i) {
    if (a.which) return `<div class="ex which">${a.which.names.map((n, k) => `<button type="button" data-a="which" data-k="${k}">${esc(n)}</button>`).join('')}</div>`;
    if (!a.src) return ''; const o = Docs.open; return `<button type="button" class="src" data-a="src" aria-expanded="${!!o && o.i === i}">${a.calc ? SUM : PAPER}<span>${esc(a.src)}</span></button>${a.calc && a.calc.note ? `<p class="mid calcnote">${esc(a.calc.note)}</p>` : ''}${o && o.i === i ? o.html : ''}`;
  },
  table() { const l = Docs.all(); return l.length === 1 && !!l[0].ideas && l[0].ideas.length > 1; },
  /** A calculation needs no model: it is answered before there is one. */
  async figure() {
    const c = C.chat; if (!Docs.on(c)) return null; const i = c.messages.length, r = await invoke('read_figure', { opts: { id: '', messages: heard(c, i), max: 1, temperature: 0, top_p: 1, adapter: false, docs: c.id, from: 0 } }).catch(() => null); if (!r) return null;
    c.messages.push({ role: 'assistant', alts: [{ content: r.text, by: 'Pythia', tok_s: 0, end: 'done' }], at: 0 }); Docs.keep(c, i, r.doc, c.messages[i].alts[0]); c.updated = now(); paintThread(true); await save(); listChats(); return r;
  },
  /** The rows a calculation was made of, with the columns that count. */
  rows(k) { const on = new Set(k.mark), td = (t, r) => r.map((c, i) => `<${t}${on.has(i) ? ' class="on"' : ''}>${esc(c)}</${t}>`).join(''); return `<div class="passages"><figure class="calc"><table><thead><tr>${td('th', k.head)}</tr></thead><tbody>${k.rows.map(r => `<tr>${td('td', r)}</tr>`).join('')}</tbody></table>${k.used > k.rows.length ? `<figcaption>The first ${k.rows.length} of ${k.used.toLocaleString('en-US')} rows</figcaption>` : ''}</figure></div>`; },
  /** Two columns could be meant, and one was chosen: the question is asked again with its name. */
  which(m, k) { const w = alt(m).which; if (!w || C.live) return; $('say').value = `${w.q.replace(/ \(use “[^”]*”\)$/, '')} (use “${w.names[k]}”)`; return send(); },
  /** The passages behind an answer, with its words marked. */
  async show(m, i) {
    if (Docs.open && Docs.open.i === i) { Docs.open = null; return paintThread(); } if (alt(m).calc) { Docs.open = { i, html: Docs.rows(alt(m).calc) }; paintThread(); const el = $('flow').querySelector('.passages'); if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); return; } const a = alt(m), c = C.chat, q = (c.messages[i - 1] || {}).content || '', l = await invoke('read_show', { chat: c.id, from: a.from || [], answer: a.content.replace(/<think>[\s\S]*?<\/think>/, ''), question: q }).catch(fail); if (!l || C.chat !== c) return;
    Docs.open = { i, html: `<div class="passages">${l.length ? l.map(p => `<figure><figcaption><b>${esc(p.name)}</b>${p.place ? ', ' + esc(p.place) : ''}${p.head ? `<span>${esc(p.head)}</span>` : ''}</figcaption><blockquote>${p.text.map(([t, on]) => on ? `<mark>${esc(t)}</mark>` : esc(t)).join('')}</blockquote></figure>`).join('') : '<p class="mid">This document is not in the chat anymore.</p>'}</div>` }; paintThread();
    const el = $('flow').querySelector('.passages'); if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  },
};
T.event.listen('ahead', e => { const p = e.payload; Docs.part[p.chat] = p.part; const b = $('docs').querySelector('.ahead'); if (b && C.chat && C.chat.id === p.chat) b.style.width = p.part * 100 + '%'; });
$('addDoc').onclick = () => Docs.pick();
