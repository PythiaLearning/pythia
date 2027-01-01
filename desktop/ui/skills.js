'use strict';
// Skills: lessons somebody wrote down. They are read here before anything is added; then the AI that is open reads the ones a question
// needs, and answers with them. Nothing is trained: adding one is instant, and so is taking it out.
const L_ = { shelf: null, mine: { skills: [], lessons: [] }, at: null, run: null, open: null }, BOOK = ICON('<path d="M4 4.4A1.8 1.8 0 0 1 5.8 2.6H16v12.2H5.8A1.8 1.8 0 0 0 4 16.6z"/><path d="M4 16.6a1.8 1.8 0 0 0 1.8 1.8H16v-3.6"/>');
const slSheet = on => { $('slSheet').hidden = !on; if (!on) { L_.at = null; if (L_.run) invoke('stop'); } };
$('slX').onclick = () => slSheet(false); $('slSheet').onpointerdown = e => { if (e.target === $('slSheet')) slSheet(false); };
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('slSheet').hidden) { e.stopPropagation(); slSheet(false); } }, true);
/** Everything the dialog shows: a title, a line under it, the body, and its buttons as [words, what they do, class]. */
function slShow(at, title, sub, body, acts, note) {
  L_.at = at; $('slTitle').textContent = title; $('slSub').textContent = sub || ''; $('slSub').hidden = !sub; $('slBody').innerHTML = body; $('slErr').textContent = ''; $('slRun').hidden = at !== 'run'; $('slAct').innerHTML = acts.map(([t, , c], i) => `<button type="button" class="btn ${c || ''}" data-i="${i}">${esc(t)}</button>`).join('') + (note ? `<span class="mid">${esc(note)}</span>` : '');
  $('slAct').querySelectorAll('[data-i]').forEach(b => b.onclick = () => acts[+b.dataset.i][1](b)); $('slSheet').hidden = false; $('slSheet').firstElementChild.scrollTop = 0; $('slBody').scrollTop = 0; const f = $('slAct').querySelector('.btn'); if (f) f.focus({ preventScroll: true });
}

// ---------- the page ----------
const slCount = n => some(n, 'lesson'), slBy = (by, n) => [by && 'by ' + by, slCount(n)].filter(Boolean).join(', '), slHasIt = n => L_.mine.skills.some(x => x.name === n);
async function slMine() { L_.mine = await invoke('skill_mine').catch(() => L_.mine) || L_.mine; slPaint(); }
async function slLook() {
  slPaint(); if (!L_.shelf) { L_.shelf = await invoke('skill_shelf', { latest: false }).catch(() => []); slPaint(); invoke('skill_shelf', { latest: true }).then(l => { L_.shelf = l; slPaint(); }, () => {}); } return slMine();
}
function slPaint() {
  const m = S.model, me = m ? mineName() : 'Your AI', has = L_.mine.skills;
  $('slIntro').textContent = `Lessons somebody wrote down. ${me} reads the one a question needs, and answers with it. The AI itself is not changed.`;
  $('slHasCard').hidden = !has.length; $('slHasT').textContent = `${me} has`; $('slHas').innerHTML = has.map((s, i) => `<div class="mi flat"><span><b>${esc(s.name)}</b><small>${esc(slBy(s.by, s.lessons))}</small></span><span class="row"><button type="button" class="btn ghost sm" data-i="${i}" data-a="see">Read it</button><button type="button" class="btn ghost sm" data-i="${i}" data-a="out">Take it out</button></span></div>`).join('');
  $('slShelf').innerHTML = (L_.shelf || []).map((s, i) => `<div class="card slcard"><h2>${esc(s.name)}</h2><p>${esc(s.about)}</p><div class="row"><small class="mid">${esc(slBy(s.by, s.lessons))}</small><button type="button" class="btn ghost sm" data-i="${i}">${slHasIt(s.name) ? 'It has this one' : 'Look inside'}</button></div></div>`).join('');
}
$('slShelf').onclick = e => { const b = e.target.closest('[data-i]'); if (b) return slOpen('shelf', L_.shelf[+b.dataset.i].file); };
$('slHas').onclick = e => { const b = e.target.closest('[data-i]'); if (!b) return; const s = L_.mine.skills[+b.dataset.i]; return b.dataset.a === 'see' ? slRead({ skill: s.skill, flags: s.flags, has: true }) : slOut(s.name); };
$('slFrom').onsubmit = e => { e.preventDefault(); const u = $('slUrl').value.trim(); if (u) return slOpen('link', u); $('slUrl').focus(); }; $('slUrl').oninput = () => { $('slMsg').textContent = ''; };
$('slFile').onclick = async () => { const p = await T.dialog.open({ title: 'A skill', filters: [{ name: 'Skill', extensions: ['json'] }] }); if (p) slOpen('file', p); };

// ---------- reading one ----------
async function slOpen(from, at) {
  const say = (t, bad) => { $('slMsg').className = 'msg' + (bad ? ' err' : ''); $('slMsg').textContent = t; }; say(''); if (from !== 'file') say('Opening it…'); let err = '';
  const r = await invoke('skill_open', { from, at }).catch(e => { err = String(e); return null; }); say(err, true); if (r) { if (from === 'link') $('slUrl').value = ''; slRead(r); } return r;
}
const slAnd = l => l.length > 1 ? l.slice(0, -1).join(', ') + ' and ' + l.at(-1) : String(l[0]);
/** What to look at twice, in one sentence each. */
const slFlags = f => { const by = {}; for (const [i, w] of f) (by[w] = by[w] || []).push(i); return Object.entries(by).map(([w, l]) => { const n = l.filter(i => i != null).map(i => i + 1); return `${w[0].toUpperCase() + w.slice(1)}: ${[n.length && `lesson${n.length > 1 ? 's' : ''} ${slAnd(n)}`, l.includes(null) && 'the name, the description or a test question'].filter(Boolean).join(', and ')}.`; }); };
/** All of a skill. `n`: the lesson to show first. */
function slRead(r, n) {
  const s = r.skill, m = S.model, me = mineName(), odd = new Set(r.flags.map(f => f[0]));
  const body = `<p class="slabout">${esc(s.about)}</p>${r.flags.length ? `<div class="slflag"><b>Look at this twice</b>${slFlags(r.flags).map(x => `<p>${esc(x)}</p>`).join('')}</div>` : ''}<ol class="slread">${s.lessons.map((l, i) => `<li${odd.has(i) ? ' class="odd"' : ''}><b>${esc(l.q)}</b><p>${esc(l.a)}</p>${l.also ? `<small>Also asked: ${l.also.map(esc).join(' ')}</small>` : ''}</li>`).join('')}</ol>${s.tests.length ? `<details><summary>${some(s.tests.length, 'test question')}, which show what it changes</summary><ul class="slread">${s.tests.map(x => `<li><b>${esc(x.q)}</b>${x.a ? `<p>${esc(x.a)}</p>` : ''}</li>`).join('')}</ul></details>` : ''}${s.sources.length ? `<details><summary>Where it comes from</summary>${s.sources.map(x => `<p>${esc(x)}</p>`).join('')}</details>` : ''}`;
  const show = (acts, note) => { slShow('read', s.name, slBy(s.by, s.lessons.length), body, acts, note); const li = n != null && $('slBody').querySelectorAll('ol.slread>li')[n]; if (li) { li.classList.add('here'); li.scrollIntoView({ block: 'center' }); } };
  if (!m) return show([['Get your AI first', () => { slSheet(false); go('model'); }, 'hot']]);
  if (!m.chat) return show([['Choose another AI', () => { slSheet(false); go('model'); }, 'ghost']], `${me} only continues text: it cannot answer questions.`);
  const see = ['See what changes', () => slTry(r), 'ghost'], note = 'The file is read when a question needs it. The AI itself is not changed.';
  show(r.has ? [['Take it out', () => slOut(s.name), 'ghost'], see] : [['Add it', () => slAdd(s), 'hot'], see], note);
}
async function slAdd(s) { let err = ''; await invoke('skill_add', { skill: s }).catch(e => { err = String(e); }); if (err) { $('slErr').textContent = err; return false; } slSheet(false); await slMine(); toast(`${mineName()} has ${s.name}.${X_.on && X_.here && !(X_.opts.skills || []).includes(s.name) ? ' Its visitors do not get it: share it again for that.' : ''}`); return true; }
async function slOut(name) { let err = ''; await invoke('skill_remove', { name }).catch(e => { err = String(e); }); if (err) { fail(err); return false; } slSheet(false); await slMine(); toast(`${mineName()} no longer has ${name}.`); return true; }

// ---------- what it changes ----------
/** Its test questions, without it and with it. The answers come one by one, and it can be stopped. */
async function slTry(r) {
  if (C.live || C.learning) { $('slErr').textContent = 'Let it finish its answer first.'; return null; } const s = r.skill, n = (s.tests.length || Math.min(5, s.lessons.length)), run = L_.run = { rows: [], now: null, left: 0, of: n };
  slShow('run', s.name, 'The same questions, without it and with it.', '<div class="slba" id="slBa"></div>', [['Stop', b => { b.disabled = true; b.textContent = 'Stopping…'; invoke('stop'); }, 'ghost']], 'Nothing is added while you look.'); slBefore(run); let err = '';
  const out = await invoke('skill_try', { skill: s }).catch(e => { err = String(e); return null; }); L_.run = null; if (L_.at !== 'run') return out; if (!out) { slRead(r); $('slErr').textContent = err; return null; }
  run.rows = out.rows; run.now = null; const t = out.rows, k = x => t.filter(y => y[x]).length, sub = !t.length ? 'Stopped before the first answer.' : (t.some(x => x.now != null) ? `As the skill says it: ${k('was')} of ${t.length} without it, ${k('now')} of ${t.length} with it.` : 'The same questions, without it and with it.') + (out.stopped ? ' Stopped before the end.' : '');
  slShow('after', s.name, sub, '<div class="slba" id="slBa"></div>', [r.has ? ['Close', () => slSheet(false), 'ghost'] : ['Add it', () => slAdd(s), 'hot'], ['Back to the lessons', () => slRead(r), 'ghost']]); slBefore(run); return out;
}
function slBefore(run) {
  const mark = (x, now) => x ? ' class="yes"' : x === false && now ? ' class="no"' : '', rows = run.now ? [...run.rows, run.now] : run.rows; if (!$('slBa')) return;
  $('slBa').innerHTML = `<span class="mid">Without it</span><span class="mid">With it</span>${rows.map(x => `<b>${esc(x.q)}</b><div${mark(x.was)}>${md(x.before || '') || '…'}</div><div${mark(x.now, true)}>${md(x.after || '') || '…'}</div>`).join('')}`; $('slBar').style.width = Math.round(100 * run.rows.length / run.of) + '%';
  $('slWhen').textContent = run.left > 4 ? `About ${spell(run.left < 90 ? Math.ceil(run.left / 10) * 10 : run.left)} left` : '';
}
T.event.listen('skill', e => { const run = L_.run, p = e.payload; if (!run) return; run.left = p.left; run.of = p.of; if (p.phase === 'row') { run.rows.push(p.row); run.now = null; } else run.now = p.row; slBefore(run); });

// ---------- under an answer ----------
/** The line under an answer that used a lesson. It opens the lesson. */
const Skills = {
  line(a, i) { const s = a.skill; if (!s) return ''; const o = L_.open === i; const l = [s, ...(s.also || [])], n = [...new Set(l.map(x => x.name))], t = n.length > 1 ? `s ${n.slice(0, -1).join(', ')} and ${n.at(-1)}` : ` ${n[0]}${l.length > 1 ? `, ${l.length} lessons` : ''}`; return `<button type="button" class="src" data-a="skill" aria-expanded="${o}">${BOOK}<span>From the skill${esc(t)}</span></button>${o ? `<div class="passages">${l.map(x => `<figure><figcaption><b>${esc(x.lesson.q)}</b>${n.length > 1 ? `<span>${esc(x.name)}</span>` : ''}</figcaption><blockquote>${esc(x.lesson.a)}</blockquote></figure>`).join('')}${slHasIt(s.name) ? `<button type="button" class="lnk" data-a="allskill">All of ${esc(s.name)}</button>` : ''}</div>` : ''}`; },
  async show(i) { L_.open = L_.open === i ? null : i; if (L_.open != null) await slMine(); paintThread(); const el = $('flow').querySelector('.passages'); if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); },
  all(a) { const s = L_.mine.skills.find(x => x.name === a.skill.name); if (s) slRead({ skill: s.skill, flags: s.flags, has: true }, a.skill.lesson.n); },
};

// ---------- making one ----------
$('slMake').onclick = async () => {
  await slMine(); const r = L_.mine, l = L_.make = await slPool(r.lessons);
  if (!l.length) return slShow('make', 'Make a skill', '', `<p class="mid">A skill is made of questions and answers. Talk to ${S.model ? esc(mineName()) : 'your AI'} in the chat, correct the answers you want to keep, then come back: you choose which of them go in the file.</p>`, [['Go to the chat', () => { slSheet(false); go('chat'); }, 'hot']]);
  let shown = 0; const head = t => `<li class="slh">${t}</li>`, row = (x, i) => `<li class="${x.from}"><input type="checkbox" id="slp${i}"${x.on && shown++ < 40 ? ' checked' : ''}><label for="slp${i}"><b>${esc(x.q)}</b><p>${esc(x.a)}</p></label><input class="field" data-i="${i}" maxlength="400" placeholder="Ask it in other words, to test the skill (optional)" autocomplete="off" aria-label="The same question in other words"></li>`;
  const part = (f, t) => { const v = l.map((x, i) => [x, i]).filter(([x]) => x.from === f); return v.length ? (t ? head(t) : '') + v.map(([x, i]) => row(x, i)).join('') : ''; };
  slShow('make', 'Make a skill', 'Choose what goes in it. Whoever opens the file can read every line before adding it.', `<div class="sh2"><label>Its name<input class="field" id="slName" maxlength="40" placeholder="My club" autocomplete="off"></label><label>Made by<input class="field" id="slWho" maxlength="40" placeholder="@you" autocomplete="off"></label></div><label class="slfull">What is in it<input class="field" id="slAbout" maxlength="240" placeholder="Who we are, when we meet and how to join" autocomplete="off"></label>
    <ul class="slpick">${part('taught', l.some(x => x.from !== 'taught') ? 'Taught to your AI' : '')}${part('marked', 'Corrected or marked good in your chats')}${part('fromchat', 'Other answers in your chats')}</ul>`, [['Save it as a file…', slSave, 'hot']], '40 lessons at most.');
  $('slWho').value = r.by || ''; $('slName').focus(); $('slBody').oninput = () => { $('slErr').textContent = ''; };
};
/** What a skill can be made of: the answers the AI was taught, then those corrected or marked good in any chat, then every other answer of the chats,
 *  the newest chats first. A skill is only a file of questions and answers: nothing has to be trained before (a user only saw the two he had taught). */
async function slPool(taught) {
  const o = taught.map(([q, a]) => ({ q, a, from: 'taught', on: true })), seen = new Set(o.map(x => x.q.trim().toLowerCase() + '\n' + x.a.trim()));
  const list = (await invoke('chats').catch(() => []) || []).slice(0, 40), marked = [], rest = [];
  for (const c of list) {
    const chat = await invoke('chat_get', { id: c.id }).catch(() => null); if (!chat || !Array.isArray(chat.messages)) continue;
    chat.messages.forEach((m, i) => {
      const u = chat.messages[i - 1]; if (m.role !== 'assistant' || !m.alts || !m.alts.length || !u || u.role !== 'user' || u.to) return; const x = m.alts[m.at || 0] || m.alts[0];
      const q = String(u.content || '').trim(), a = String(x.content || '').trim(), k = q.toLowerCase() + '\n' + a; if (!q || !a || q.length > 400 || a.length > 2000 || x.end === 'error' || seen.has(k)) return; seen.add(k);
      (x.lesson ? marked : rest).push({ q, a, from: x.lesson ? 'marked' : 'fromchat', on: !!x.lesson });
    });
  }
  return [...o, ...marked, ...rest.slice(0, 60)];
}
/** What was chosen, as the file wants it. */
const slMade = () => ({ name: $('slName').value, by: $('slWho').value, about: $('slAbout').value, lessons: L_.make.map(({ q, a }, i) => $('slp' + i).checked && { q, a, again: $('slBody').querySelector(`[data-i="${i}"]`).value }).filter(Boolean) });
async function slSave() {
  const s = slMade(), bad = e => { $('slErr').textContent = String(e); return null; }, ok = await invoke('skill_save', { path: null, ...s }).catch(bad); if (!ok) return null; const path = await T.dialog.save({ defaultPath: ok.file, filters: [{ name: 'Skill', extensions: ['json'] }] }); if (!path) return null; return slWrite(path, s);
}
async function slWrite(path, s) { const r = await invoke('skill_save', { path, ...s }).catch(e => { $('slErr').textContent = String(e); return null; }); if (r) { slSheet(false); toast(r.flags.length ? `Saved. Whoever opens it is told: ${slFlags(r.flags)[0]}` : 'Saved. Whoever has Pythia can open it, or paste its link once it is on GitHub.'); } return r; }
