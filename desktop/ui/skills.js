'use strict';
// Skills: lessons somebody wrote down. They are read here before anything is learned, then the AI that is open learns them on this
// computer, answers the same questions before and after, and the version from before is one click away.
const L_ = { shelf: null, mine: { skills: [], lessons: [] }, at: null, run: null };
const slSheet = on => { $('slSheet').hidden = !on; if (!on) L_.at = null; }, slBusy = () => { if (C.live || C.learning) { toast('Let it finish first.'); return true; } return false; };
$('slX').onclick = () => slSheet(false); $('slSheet').onpointerdown = e => { if (e.target === $('slSheet')) slSheet(false); };
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('slSheet').hidden) { e.stopPropagation(); slSheet(false); } }, true);
/** Everything the dialog shows: a title, a line under it, the body, and its buttons as [words, what they do, class]. */
function slShow(at, title, sub, body, acts, note) {
  L_.at = at; $('slTitle').textContent = title; $('slSub').textContent = sub || ''; $('slSub').hidden = !sub; $('slBody').innerHTML = body; $('slErr').textContent = ''; $('slRun').hidden = at !== 'run'; $('slAct').innerHTML = acts.map(([t, , c], i) => `<button type="button" class="btn ${c || ''}" data-i="${i}">${esc(t)}</button>`).join('') + (note ? `<span class="mid">${esc(note)}</span>` : '');
  $('slAct').querySelectorAll('[data-i]').forEach(b => b.onclick = () => acts[+b.dataset.i][1](b)); $('slSheet').hidden = false; $('slSheet').firstElementChild.scrollTop = 0; const f = $('slAct').querySelector('.btn'); if (f) f.focus({ preventScroll: true });
}

// ---------- the page ----------
const slCount = n => some(n, 'lesson'), slBy = (by, n) => [by && 'by ' + by, slCount(n)].filter(Boolean).join(', ');
async function slLook() {
  slPaint(); if (!L_.shelf) { L_.shelf = await invoke('skill_shelf', { latest: false }).catch(() => []); slPaint(); invoke('skill_shelf', { latest: true }).then(l => { L_.shelf = l; slPaint(); }, () => {}); }
  if (!C.live && !C.learning) { L_.mine = await invoke('skill_mine').catch(() => L_.mine) || L_.mine; slPaint(); }
}
function slPaint() {
  const m = S.model, me = m ? mineName() : 'your AI', has = L_.mine.skills;
  $('slIntro').textContent = `Lessons somebody wrote down, for any AI. ${m ? me : 'Yours'} learns them here, on this computer. If you do not like the result, one click brings back the AI you had.`;
  $('slHasCard').hidden = !has.length; $('slHasT').textContent = `${me} has`; $('slHas').innerHTML = has.map((s, i) => `<div class="mi flat"><span><b>${esc(s.name)}</b><small>${esc(slBy(s.by, s.lessons))}</small></span><span class="row"><button type="button" class="btn ghost sm" data-i="${i}" data-a="see">Read it</button><button type="button" class="btn ghost sm" data-i="${i}" data-a="out">Take it out</button></span></div>`).join('');
  $('slShelf').innerHTML = (L_.shelf || []).map((s, i) => { const on = L_.run && L_.run.name === s.name, own = has.some(x => x.name === s.name); return `<div class="card slcard"><h2>${esc(s.name)}</h2><p>${esc(s.about)}</p><div class="row"><small class="mid">${esc(slBy(s.by, s.lessons))}</small><button type="button" class="btn ${on ? 'hot' : 'ghost'} sm" data-i="${i}">${on ? 'Learning it now' : own ? 'It has this one' : 'Look inside'}</button></div></div>`; }).join('');
}
$('slShelf').onclick = e => { const b = e.target.closest('[data-i]'); if (!b) return; const s = L_.shelf[+b.dataset.i]; return L_.run && L_.run.name === s.name ? slRunning() : slOpen('shelf', s.file); };
$('slHas').onclick = e => {
  const b = e.target.closest('[data-i]'); if (!b) return; const s = L_.mine.skills[+b.dataset.i]; if (b.dataset.a === 'see') return slRead({ skill: s.skill, flags: s.flags, has: true, own: true });
  if (!b.classList.contains('sure')) { b.classList.add('sure', 'hot'); b.classList.remove('ghost'); b.textContent = 'Yes, take it out'; setTimeout(() => { if (b.isConnected) slPaint(); }, 4000); return; } return slOut(s.name);
};
$('slFrom').onsubmit = e => { e.preventDefault(); const u = $('slUrl').value.trim(); if (u) return slOpen('link', u); $('slUrl').focus(); }; $('slUrl').oninput = () => { $('slMsg').textContent = ''; };
$('slFile').onclick = async () => { const p = await T.dialog.open({ title: 'A skill', filters: [{ name: 'Skill', extensions: ['json'] }] }); if (p) slOpen('file', p); };

// ---------- reading one ----------
async function slOpen(from, at) {
  const say = (t, bad) => { $('slMsg').className = 'msg' + (bad ? ' err' : ''); $('slMsg').textContent = t; }; say(''); if (slBusy()) return null; if (from !== 'file') say('Opening it…'); let err = '';
  const r = await invoke('skill_open', { from, at }).catch(e => { err = String(e); return null; }); say(err, true); if (r) { if (from === 'link') $('slUrl').value = ''; slRead(r); } return r;
}
const slAnd = l => l.length > 1 ? l.slice(0, -1).join(', ') + ' and ' + l.at(-1) : String(l[0]);
/** What to look at twice, in one sentence each. */
const slFlags = f => { const by = {}; for (const [i, w] of f) (by[w] = by[w] || []).push(i); return Object.entries(by).map(([w, l]) => { const n = l.filter(i => i != null).map(i => i + 1); return `${w[0].toUpperCase() + w.slice(1)}: ${[n.length && `lesson${n.length > 1 ? 's' : ''} ${slAnd(n)}`, l.includes(null) && 'the name, the description or a test question'].filter(Boolean).join(', and ')}.`; }); };
function slRead(r) {
  const s = r.skill, m = S.model, me = mineName(), odd = new Set(r.flags.map(f => f[0])), t = r.time, need = m && !learns(m.params / 1e9);
  const body = `<p class="slabout">${esc(s.about)}</p>${r.flags.length ? `<div class="slflag"><b>Look at this twice</b>${slFlags(r.flags).map(x => `<p>${esc(x)}</p>`).join('')}</div>` : ''}<ol class="slread">${s.lessons.map((l, i) => `<li${odd.has(i) ? ' class="odd"' : ''}><b>${esc(l.q)}</b><p>${esc(l.a)}</p>${l.also ? `<small>Also asked: ${l.also.map(esc).join(' ')}</small>` : ''}</li>`).join('')}</ol>${s.tests.length ? `<details><summary>${some(s.tests.length, 'test question')}, never learned: they show what it changes</summary><ul class="slread">${s.tests.map(x => `<li><b>${esc(x.q)}</b>${x.a ? `<p>${esc(x.a)}</p>` : ''}</li>`).join('')}</ul></details>` : ''}${s.sources.length ? `<details><summary>Where it comes from</summary>${s.sources.map(x => `<p>${esc(x)}</p>`).join('')}</details>` : ''}`;
  if (r.own) return slShow('read', s.name, slBy(s.by, s.lessons.length), body, [['Close', () => slSheet(false), 'ghost']]);
  if (!m) return slShow('read', s.name, slBy(s.by, s.lessons.length), body, [['Get your AI first', () => { slSheet(false); go('model'); }, 'hot']]);
  if (!m.chat || m.moe) return slShow('read', s.name, slBy(s.by, s.lessons.length), body, [['Choose another AI', () => { slSheet(false); go('model'); }, 'ghost']], m.moe ? `${me} is too large to be taught here.` : `${me} only continues text: it cannot learn answers.`);
  slShow('read', s.name, slBy(s.by, s.lessons.length), body, [[r.has ? `Teach it to ${me} again` : `Teach it to ${me}`, () => slAdd(s), 'hot']], need ? `Learning takes about ${Math.ceil(needs(m.params / 1e9))} GB of memory for this AI, and this computer has ${Math.round(holds())}: it can be very slow.` : t ? `${t.sure ? 'About' : 'Around'} ${spell(t.secs)} on this computer${t.sure ? '' : ', at a guess'}. You can stop it.` : '');
}

// ---------- learning it ----------
function slRunning() {
  const r = L_.run; if (!r) return; slShow('run', r.out ? `Taking out ${r.name}` : `${r.me} is learning ${r.name}`, '', `<p class="mid" id="slSay"></p>`, [['Stop', b => { b.disabled = true; b.textContent = 'Stopping…'; invoke('stop'); }, 'ghost']], 'You can close this: it goes on.'); slStep();
}
function slStep() {
  const r = L_.run; if (!r || L_.at !== 'run') return; $('slBar').style.width = Math.round(r.phase === 'before' ? 6 * r.n / r.of : r.phase === 'after' ? 94 + 6 * r.n / r.of : 6 + 88 * r.done) + '%';
  $('slSay').textContent = r.phase === 'before' ? 'First, the test questions: this is how it answers them today.' : r.phase === 'after' ? 'Now the same questions again.' : r.out ? `It goes back to the version from before, and learns again what came after.` : 'It learns the lessons, and goes over what it already knows so as not to lose it.';
  $('slWhen').textContent = r.phase === 'learn' ? r.left > 5 ? `About ${spell(r.left < 90 ? Math.ceil(r.left / 10) * 10 : r.left)} left` : 'Getting ready…' : '';
}
T.event.listen('skill', e => { if (L_.run) { Object.assign(L_.run, e.payload); slStep(); } });
T.event.listen('train', e => { const r = L_.run, p = e.payload; if (!r) return; if (p.phase === 'start') Object.assign(r, { phase: 'learn', done: 0, left: 0 }); if (p.phase === 'step') Object.assign(r, { done: Math.max(r.done || 0, p.done || 0), left: p.left }); slStep(); });
/** The chat and the other pages wait while it learns. */
function slHold(on, name) { C.learning = on ? { step: 0, done: 0, skill: name } : null; $('who').disabled = $('sendBtn').disabled = on; lessonBar(); slPaint(); }
/** The version that is in use now, everywhere in the app. */
function slNow(m) { S.model = m; S.trained = m.adapter; S.secs = S.times = 0; last(m.run || m.dir); side = 'mine'; seg('sideSeg', 's', side); C.learned = null; showModel(); listModels(); who(); paintThread(); lessonBar(); warm(); }
async function slAdd(s) {
  if (slBusy()) return null; const me = mineName(); L_.run = { name: s.name, me, phase: 'before', n: 0, of: 1, done: 0, left: 0 }; slHold(true, s.name); slRunning(); let err = '';
  const r = await invoke('skill_add', { skill: s }).catch(e => { err = String(e); return null; }); L_.run = null; slHold(false); if (r) slNow(r.model); if (go.at === 'skills') slLook(); if (r) slAfter(r, me); else if (err) { slSheet(false); fail(err); } else { slSheet(false); toast(`Stopped. ${me} is as it was.`); } return r;
}
function slAfter(r, me) {
  const t = r.shown, n = k => t.filter(x => x[k]).length, k = r.taught, mark = (x, now) => x ? ' class="yes"' : x === false && now ? ' class="no"' : '';
  const sub = t.some(x => x.now != null) ? `As the skill teaches it: ${n('was')} of ${t.length} before, ${n('now')} of ${t.length} now.` : 'The same questions, before and after.';
  slShow('after', r.name, sub, `${k.lost ? `<p class="slflag">Of the ${some(k.old, 'answer')} it was taught before, ${k.lost} went. Go back if they matter more to you, or teach them again.</p>` : ''}<div class="slba"><span class="mid">Before</span><span class="mid">Now</span>${t.map(x => `<b>${esc(x.q)}</b><div${mark(x.was)}>${md(x.before) || '…'}</div><div${mark(x.now, true)}>${md(x.after) || '…'}</div>`).join('')}</div>`,
    [['Keep it', () => { slSheet(false); toast(`${mineName()} has ${r.name}.`); }, 'hot'], ['Go back', () => slBack(r, me), 'ghost']], `Go back brings ${me} back exactly as it was.`);
}
async function slBack(r, me) {
  if (slBusy()) return null; const was = r.model.run; slSheet(false); const m = await openModel(r.from); if (!m) { slAfter(r, me); return null; } await invoke('skill_back', { dir: was }).catch(fail); who(); paintThread(); listModels(); slLook(); toast(`${me} is as it was before.`); return m;
}
async function slOut(name) {
  if (slBusy()) return null; const me = mineName(); L_.run = { name, me, out: true, phase: 'learn', done: 0, left: 0 }; slHold(true, name); slRunning(); let err = '';
  const r = await invoke('skill_remove', { name }).catch(e => { err = String(e); return null; }); L_.run = null; slHold(false); slSheet(false); if (r) slNow(r.model); if (go.at === 'skills') slLook(); if (r) toast(`${me} no longer has ${name}.`); else if (err) fail(err); else toast(`Stopped. ${me} is as it was.`); return r;
}

// ---------- making one ----------
$('slMake').onclick = async () => {
  if (slBusy()) return; const r = await invoke('skill_mine').catch(() => L_.mine); L_.mine = r; const l = r.lessons;
  if (!l.length) return slShow('make', 'Make a skill', '', `<p class="mid">A skill is made of answers you taught. Correct ${S.model ? esc(mineName()) : 'your AI'} in the chat a few times, then come back: you choose which of them go in the file.</p>`, [['Go to the chat', () => { slSheet(false); go('chat'); }, 'hot']]);
  slShow('make', 'Make a skill', 'Choose what goes in it. Whoever opens the file can read every line, and their AI learns it.', `<div class="sh2"><label>Its name<input class="field" id="slName" maxlength="40" placeholder="My club" autocomplete="off"></label><label>Made by<input class="field" id="slWho" maxlength="40" placeholder="@you" autocomplete="off"></label></div><label class="slfull">What it teaches<input class="field" id="slAbout" maxlength="240" placeholder="Who we are, when we meet and how to join" autocomplete="off"></label>
    <ul class="slpick">${l.map(([q, a], i) => `<li><input type="checkbox" id="slp${i}"${i < 40 ? ' checked' : ''}><label for="slp${i}"><b>${esc(q)}</b><p>${esc(a)}</p></label><input class="field" data-i="${i}" maxlength="400" placeholder="Ask it in other words: a test, never learned (optional)" autocomplete="off" aria-label="The same question in other words"></li>`).join('')}</ul>`, [['Save it as a file…', slSave, 'hot']], '40 lessons at most.');
  $('slWho').value = r.by || ''; $('slName').focus(); $('slBody').oninput = () => { $('slErr').textContent = ''; };
};
/** What was chosen, as the file wants it. */
const slMade = () => ({ name: $('slName').value, by: $('slWho').value, about: $('slAbout').value, lessons: L_.mine.lessons.map(([q, a], i) => $('slp' + i).checked && { q, a, again: $('slBody').querySelector(`[data-i="${i}"]`).value }).filter(Boolean) });
async function slSave() {
  const s = slMade(), bad = e => { $('slErr').textContent = String(e); return null; }, ok = await invoke('skill_save', { path: null, ...s }).catch(bad); if (!ok) return null; const path = await T.dialog.save({ defaultPath: ok.file, filters: [{ name: 'Skill', extensions: ['json'] }] }); if (!path) return null; return slWrite(path, s);
}
async function slWrite(path, s) { const r = await invoke('skill_save', { path, ...s }).catch(e => { $('slErr').textContent = String(e); return null; }); if (r) { slSheet(false); toast(r.flags.length ? `Saved. Whoever opens it is told: ${slFlags(r.flags)[0]}` : 'Saved. Whoever has Pythia can open it, or paste its link once it is on GitHub.'); } return r; }
