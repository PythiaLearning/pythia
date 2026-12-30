'use strict';
const T = window.__TAURI__;
/** The model getting ready in the background: what needs it waits for its turn. */
let warming = null; const NEEDS = new Set('rename_run chat generate_text train set_compute open_model add_data clear_data add_lessons export_model pc_test share_ready share_start share_file share_open read_ahead skill_try'.split(' '));
const invoke = async (c, a) => { while (warming && NEEDS.has(c)) await warming; return T.core.invoke(c, a); };
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const human = n => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'K' : String(n);
const mb = x => x >= 1000 ? (x / 1000).toFixed(1) + ' GB' : x.toFixed(x < 10 ? 1 : 0) + ' MB';
/** Seconds as people say them. */
const span = s => s < 90 ? [Math.max(1, Math.round(s)), 'second'] : s < 5400 ? [Math.round(s / 60), 'minute'] : [Math.round(s / 3600), 'hour'], spell = s => { const [n, u] = span(s); return `${n} ${u}${n > 1 ? 's' : ''}`; };
const S = { model: null, trained: false, data: null, busy: false };

function toast(msg, err) {
  const t = $('toast'); t.textContent = msg; t.className = 'on' + (err ? ' err' : '');
  clearTimeout(toast.h); toast.h = setTimeout(() => t.className = '', err ? 6000 : 3000);
}
const fail = e => { toast(String(e), true); return null; };

// ---------- navigation ----------
const YOURS = { model: 1, teach: 1, export: 1 };
/** Show a page. The 3D studio is the chat's own scene, made as large as the window. */
function go(v) {
  const on = v === 'studio' ? 'chat' : v; document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + on));
  document.querySelectorAll('.step').forEach(b => b.setAttribute('aria-current', b.dataset.v === (YOURS[v] ? 'model' : v === 'deck' ? 'tokens' : v === 'nettalk' ? 'net' : v)));
  $('tabs').hidden = !YOURS[v]; $('tabs').querySelectorAll('button').forEach(b => b.setAttribute('aria-current', b.dataset.t === v));
  const m = document.querySelector('main'); m.classList.toggle('flush', on === 'chat' || on === 'nettalk'); m.scrollTop = 0; go.at = v;
  if (v === 'chat') showChat(); if (v === 'deck') loadDeck(); if (v === 'net') netLook(); if (v === 'skills') slLook(); if (v === 'nettalk') $('ntSay').focus(); if (v === 'teach') chart(); if (v === 'tokens') { loadTokens(); if (!K.rep) $('tkAdr').focus(); }
  Eye.page(v);
}
document.querySelectorAll('.step').forEach(b => b.onclick = () => go(b.dataset.v)); $('tabs').querySelectorAll('button').forEach(b => b.onclick = () => go(b.dataset.t));
$('toDeck').onclick = () => go('deck'); $('toTokens').onclick = () => go('tokens');
function seg(id, attr, val) { $(id).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset[attr] === val)); }

// ---------- compute ----------
let compute = { device: 'auto', weights: 'auto' };
async function setCompute() {
  const r = await invoke('set_compute', compute).catch(fail);
  if (r) { $('tdev').textContent = 'on ' + r; if (S.model) { S.model.device = r; showModel(); warm(); } }
}
$('dev').querySelectorAll('button').forEach(b => b.onclick = () => { compute.device = b.dataset.d; seg('dev', 'd', b.dataset.d); setCompute(); });
$('wfmt').querySelectorAll('button').forEach(b => b.onclick = () => { compute.weights = b.dataset.w; seg('wfmt', 'w', b.dataset.w); setCompute(); });
let PC = { ram_gb: 16, vram_gb: 0, gpu: null };
async function hardware() {
  const h = await invoke('hardware').catch(fail); if (!h) return; PC = h; const g = h.gpu && h.gpu.kind !== 'software' ? h.gpu : null, gb = x => Math.round(x) + ' GB';
  $('hw').innerHTML = (g ? `<b>${esc(g.name)}</b>${g.kind === 'discrete' ? 'graphics card' + (h.vram_gb ? ', ' + gb(h.vram_gb) + ' of its own memory' : '') : 'graphics in the processor'}` : '<b>No graphics card</b>the processor does the work')
    + `<b>${h.ram_gb ? gb(h.ram_gb) + ' of memory' : 'Memory'}</b>${h.threads} threads on the processor`; shelf(); if (!S.model && !C.chat) paintThread(); // the one to get depends on it
}

// ---------- model ----------
const short = n => String(n || '').split('/').pop();
/** What people call a model: "Qwen/Qwen2.5-0.5B-Instruct" is Qwen2.5 0.5B. */
const nice = n => short(n).replace(/-(instruct|it|chat)\b/i, '').replace(/^gemma/, 'Gemma').replace(/-A3B(-\d{4})?/i, '').replace(/-Instruct-\d{4}$/, '').replace(/-(\d+)([bm])\b/i, (_, a, b) => ' ' + a + b.toUpperCase()).replace(/-/g, ' ');
/** The name of a version: the one it was given, or "My SmolLM2 135M 2". */
const titled = t => /^My .*\d[bm]\b/i.test(t) ? 'My ' + nice(t.slice(3)) : t;
/** The ones worth starting with: where they are, what to expect, the size of the download in GB. */
const SHELF = [['Qwen/Qwen3-1.7B', 'Good at most things, in many languages.', 1.1], ['Qwen/Qwen3-4B', 'Smarter. From 8 GB of memory, with or without a graphics card.', 2.4], ['Qwen/Qwen2.5-0.5B-Instruct', 'For a small computer. Simple questions only.', .35], ['HuggingFaceTB/SmolLM2-135M-Instruct', 'Tiny, in English. The quickest one to teach.', .09], ['Qwen/Qwen3-30B-A3B-Instruct-2507', 'By far the best one here, and the slowest to arrive. It answers and learns on the processor, from 16 GB of memory and a fast disk.', 18.6], ['Qwen/Qwen3-8B', 'Smarter still. From 12 GB of memory, and slow to answer without a graphics card.', 5]];
/** The one to begin with: quick to arrive, and at ease here. */
const best = () => SHELF[(PC.ram_gb || 16) < 6.5 ? 2 : 0];
/** The most capable one that this computer has the memory and the disk for, its own card or not. */
const top1 = () => { const ram = PC.ram_gb || 16, card = PC.gpu && PC.gpu.kind === 'discrete' && PC.vram_gb || 0, disk = PC.disk_gb || 1e3, ok = (i, y) => y && SHELF[i][2] + 3 < disk; return ok(4, ram >= 15 && (PC.threads || 8) >= 4) ? SHELF[4] : ok(5, ram >= 11 || card >= 9.5) ? SHELF[5] : ok(1, ram >= 7.5 || card >= 5.5) ? SHELF[1] : best(); };
/** The memory that learning takes, in GB, with the system and the rest. On the processor a small model is read in full, a larger one learns on the few bits of its file. */
const needs = b => b < .4 ? b * 5.75 + 1.9 : b > 20 ? 14.5 : b * .65 + 4.5, holds = () => PC.ram_gb || 16, onCard = b => PC.gpu && PC.gpu.kind !== 'software' && (PC.vram_gb || 0) >= b * 1.2 + .85, learns = b => onCard(b) || holds() >= needs(b);
/** The best one that can also be taught here. */
const pupil = () => SHELF.slice(0, 4).find(([r]) => r !== 'Qwen/Qwen3-4B' && learns(+/([\d.]+)([BM])/.exec(r)[1] / (/\dM/.test(r) ? 1000 : 1))) || SHELF[3];
/** The large one keeps a third of its experts in memory at the least, beside everything else that runs. */
const fits = g => g < 10 || (PC.ram_gb || 16) >= 11;
const size = g => g < 1 ? Math.round(g * 1000) + ' MB' : g + ' GB';
const SUGG = [['HuggingFaceTB/SmolLM2-360M-Instruct', '229 MB'], ['Qwen/Qwen3-0.6B', '382 MB'], ['unsloth/gemma-3-270m-it', '540 MB'], ['unsloth/gemma-3-1b-it', '2.0 GB'], ['HuggingFaceTB/SmolLM2-1.7B-Instruct', '3.4 GB']];
$('sugg').innerHTML = SUGG.map(([r, s]) => `<button type="button" data-r="${r}">${nice(r)} <span class="mono">${s}</span></button>`).join('');
$('sugg').querySelectorAll('button').forEach(b => b.onclick = () => { $('repo').value = b.dataset.r; });
let have = []; function shelf() {
  const l = SHELF.filter(([r]) => !have.includes(r)); $('shelf').innerHTML = l.map(([r, t, g]) => `<div class="mi flat"><span><b>${nice(r)}${!fits(g) ? ' <em>too large for this computer</em>' : r === top1()[0] ? ' <em>the best one for this computer</em>' : r === best()[0] ? ' <em>good for this computer</em>' : r === pupil()[0] && best() !== pupil() ? ' <em>can also be taught here</em>' : ''}</b><small>${t}</small></span><button type="button" class="btn ghost sm" data-r="${r}"${D.on || !fits(g) ? ' disabled' : ''}>${D.on === r ? 'On its way' : 'Get it, ' + size(g)}</button></div>`).join('');
  $('shelf').querySelectorAll('button').forEach(b => b.onclick = () => getModel(b.dataset.r));
}

async function listModels() {
  const all = await invoke('list_models').catch(fail) || [], l = all.filter(m => m.source !== 'trained'), mine = all.filter(m => m.source === 'trained');
  const cur = S.model && (S.model.run || S.model.dir), on = m => cur === m.dir;
  $('mlist').innerHTML = l.length ? l.map(m => `<button class="mi${on(m) ? ' on' : ''}" data-dir="${esc(m.dir)}"><span><b>${esc(nice(m.name))}</b><small>${m.source === 'built-in' ? 'a tiny one that comes with Pythia and only continues text' : mb(m.size_mb)}</small></span><span class="tag">${on(m) ? 'in use' : 'use it'}</span></button>`).join('')
    : '<p class="mid" style="font-size:14px">None yet. Get one below.</p>';
  $('mineCard').hidden = !mine.length;
  $('mine').innerHTML = mine.map(m => `<div class="mv${on(m) ? ' on' : ''}" data-dir="${esc(m.dir)}"><button class="mi" data-dir="${esc(m.dir)}"><span><b>${esc(titled(m.name))}</b><small>from ${esc(nice(m.base || ''))}${m.when ? ' · ' + new Date(m.when * 1000).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : ''}</small></span><span class="tag">${on(m) ? 'in use' : 'use it'}</span></button><button class="ren">Rename</button></div>`).join('');
  document.querySelectorAll('#mlist .mi, #mine .mi').forEach(b => b.onclick = () => openModel(b.dataset.dir));
  $('mine').querySelectorAll('.ren').forEach(b => b.onclick = () => {
    const d = b.parentNode, m = mine.find(x => x.dir === d.dataset.dir); d.innerHTML = `<input class="field" value="${esc(m.name)}" maxlength="60" aria-label="Name of this version">`;
    const f = d.firstElementChild; let over = false; f.focus(); f.select();
    const end = async keep => { if (over) return; over = true; if (keep && f.value.trim() && f.value.trim() !== m.name) { const t = await invoke('rename_run', { dir: m.dir, title: f.value }).catch(fail); if (t && S.model && S.model.run === m.dir) { S.model.title = t; showModel(); } } listModels(); };
    f.onkeydown = e => { if (e.key === 'Enter') end(true); if (e.key === 'Escape') end(false); }; f.onblur = () => end(true);
  });
  have = l.map(m => m.name); shelf(); return all;
}
/** The one to open next time. */
const last = dir => { try { localStorage.setItem('pythia-last', dir); } catch (e) {} };
async function openModel(dir) {
  $('minfo').innerHTML = '<p class="empty">Opening…</p>';
  const m = await invoke('open_model', { dir }).catch(fail);
  if (!m) { $('minfo').innerHTML = '<p class="empty">Could not open this model.</p>'; return null; }
  S.model = m; S.trained = m.adapter; Mind.here(); S.secs = S.times = 0; showModel(); listModels(); refreshData(); warm(); last(dir);
  $('gYours').textContent = m.adapter ? 'Press Write.' : 'Teach it something first, then press Write.'; $('gYours').classList.add('mid'); $('cardBtn').hidden = true;
  return m;
}
/** Put the weights where they will answer before the first question is there. */
function warm() { if (!S.model) return; const m = S.model, w = warming = T.core.invoke('warm').then(d => { if (d && S.model === m) { m.device = d; showModel(); } }, e => { if (S.model === m && m.moe) fail(e); }).finally(() => { if (warming === w) warming = null; }); return w; }
function showModel() {
  const m = S.model;
  $('modeRow').hidden = !m.chat; if (m.chat && $('prompt').value === 'The market') $('prompt').value = 'What should I check before buying a new token?';
  const lr = m.params < 1e8 ? '1e-3' : '2e-4';
  if ($('oLr').dataset.user !== '1') $('oLr').value = 'auto';
  $('minfo').innerHTML = `<p class="mid" style="font-size:13.5px">In use</p><h1 style="font-size:28px;margin:2px 0 6px">${esc(m.title ? titled(m.title) : nice(m.name))}</h1>
    <p class="mid">${m.title ? `Taught by you, from ${esc(nice(m.name))}. ` : ''}Runs on ${esc(/^CPU/.test(m.device) ? 'the processor' : m.device.split(' · ')[0])}. ${m.chat ? 'It holds a conversation.' : 'It only continues text.'}</p>
    <div class="row" style="margin-top:16px"><button class="btn" id="mTalk">Talk to it</button><button class="btn ghost" id="mTeach"${m.moe ? ' hidden' : ''}>Teach it</button></div>
    <details><summary>Technical details</summary><dl class="spec" style="margin-top:8px">
      <dt>model</dt><dd>${esc(m.name)}</dd>
      <dt>architecture</dt><dd>${esc(m.arch)}, ${m.layers} layers, ${m.heads} heads${m.kv_heads !== m.heads ? ` (${m.kv_heads} key/value)` : ''}</dd>
      <dt>weights</dt><dd class="num">${human(m.params)}</dd>
      <dt>context</dt><dd class="num">${m.context.toLocaleString()} tokens</dd>
      <dt>vocabulary</dt><dd class="num">${m.vocab.toLocaleString()} tokens</dd>
      <dt>runs on</dt><dd>${esc(m.device)}</dd>
      <dt>learning rate</dt><dd class="num">${lr} (auto)</dd>
    </dl>
    ${m.moe ? `<p class="msg">A mixture of experts: each word goes through a few of them only, on the processor, straight from the file in 4 bits. What does not fit in memory is read from the disk when it is needed. It learns a few answers at a time.</p></details>` : `<table class="mem"><thead><tr><th>On the graphics card</th><th>Memory it takes</th></tr></thead><tbody>
      ${m.mem_mb.map(([f, x]) => `<tr class="${f === m.recommended ? 'rec' : ''}"><td>${f === 'q8' ? '8 bits' : f === 'q4' ? '4 bits' : f === 'f16' ? '16 bits' : '32 bits'}${f === m.recommended ? ', chosen' : ''}</td><td>${mb(x)}</td></tr>`).join('')}
    </tbody></table>
    <p class="msg">On the processor it answers in ${m.cpu_bits} bits, ${mb(m.cpu_mb)}, and learns in 32, ${mb(m.ram_mb)}.</p></details>`}`;
  $('mTalk').onclick = () => go('chat'); $('mTeach').onclick = () => go('teach');
  $('tdev').textContent = 'on ' + m.device; $('goOn').hidden = !S.trained; $('goOnName').textContent = m.title ? titled(m.title) : 'this version';
}
$('openDir').onclick = async () => { const d = await T.dialog.open({ directory: true, title: 'Choose a Hugging Face model folder' }); if (d) openModel(d); };
// one download at a time, shown on this page and in the chat of someone who has no model yet
const D = { on: null, want: '', open: false, file: '', done: 0, total: 0, t0: 0, d0: 0, err: '' };
T.event.listen('download', e => {
  const p = e.payload; if (!D.on) return; if (p.file !== D.file) { D.t0 = 0; } D.file = p.file; D.done = p.done; D.total = p.total; if (!D.t0) { D.t0 = performance.now(); D.d0 = p.done; }
  paintGet();
});
/** "312 MB of 1.1 GB, about 4 minutes left" */
function howFar() {
  if (!D.on) return D.err; if (D.open) return 'Opening it…'; if (D.total < 5e6) return 'Starting…'; const s = (performance.now() - D.t0) / 1000, v = (D.done - D.d0) / Math.max(s, .1), left = v > 0 ? (D.total - D.done) / v : 0;
  return `${mb(D.done / 1e6)} of ${mb(D.total / 1e6)}` + (s > 2 && left > 1 ? `, about ${left < 55 ? Math.ceil(left / 5) * 5 + ' seconds' : Math.round(left / 60) < 2 ? 'a minute' : Math.round(left / 60) + ' minutes'} left` : '');
}
function paintGet() {
  const part = D.total > 5e6 ? D.done / D.total : 0; $('dlbar').hidden = !D.on; $('dlbar').firstElementChild.style.width = part * 100 + '%'; $('dl').disabled = !!D.on;
  $('dlmsg').className = 'msg' + (D.err ? ' err' : ''); $('dlmsg').textContent = D.on ? nice(D.on) + ': ' + howFar() : D.err; $('dlAgain').hidden = !again(); const f = $('firstBar'); if (f) { f.style.width = part * 100 + '%'; $('firstMsg').textContent = howFar(); } const h = $('soon'); if (h) { h.textContent = howFar(); $('soonBar').style.width = part * 100 + '%'; }
}
/** It did not come, and another try can bring it. */
const again = () => !D.on && !!D.err && !/is not on Hugging Face|organisation\/model|not supported/i.test(D.err);
/** Download a model, then put it to use. */
async function getModel(repo) {
  repo = repo.trim(); if (!repo) { toast('Type a model id, for example Qwen/Qwen2.5-0.5B-Instruct'); return null; } if (D.on) { toast('One at a time: ' + nice(D.on) + ' is on its way.'); return null; }
  Object.assign(D, { on: repo, want: repo, open: false, file: '', done: 0, total: 0, t0: 0, err: '' }); shelf(); paintGet(); who(); paintThread();
  const dir = await invoke('download_model', { repo }).catch(e => { D.err = /^Download stopped/.test(e) ? '' : String(e); return null; });
  let m = null; if (dir) { D.open = true; paintGet(); await listModels(); while (C.live || C.learning) await new Promise(r => setTimeout(r, 300)); m = await openModel(dir); if (!m) D.err = 'It is here, but it could not be opened.'; } D.on = null; if (m) D.want = '';
  shelf(); paintGet(); if (m) { $('dlmsg').className = 'msg ok'; $('dlmsg').textContent = nice(repo) + ' is here.'; } who(); paintThread(true); if (m) owed(); Docs.ahead(); return m;
}
$('dl').onclick = () => getModel($('repo').value); $('dlAgain').onclick = () => getModel(D.want);

// ---------- data ----------
const words = c => { const n = c / 5.6; return (n < 100 ? Math.max(1, Math.round(n)) : n < 1e4 ? Math.round(n / 10) * 10 : Math.round(n / 1000) * 1000).toLocaleString('en-US'); };
function showData(d) {
  S.data = d; if (!d) return;
  $('srcs').innerHTML = d.sources.map(([n, c, j]) => `<li><span>${esc(n)}${j && !/^Chat: /.test(n) ? ', examples' : ''}</span><span>${words(c)} words</span></li>`).join('');
  $('dstat').className = 'msg' + (d.sources.length ? ' ok' : '');
  $('dstat').textContent = !d.sources.length ? 'Nothing added yet.' : `About ${words(d.chars)} words to learn from.${d.sources.every(s => /^Chat: /.test(s[0])) ? '' : ' One tenth is kept aside, to see whether it really learned.'}`;
}
async function refreshData() { const s = await invoke('status').catch(() => null); if (s && !s.busy) showData(s.data); }
async function addPaths(paths) { const mine = (paths || []).find(p => /\.pythia$/i.test(p)); if (mine) return openShared(mine); const sk = (paths || []).find(p => /\.skill\.json$/i.test(p)); if (sk) { go('skills'); return slOpen('file', sk); } if (paths && paths.length) showData(await invoke('add_data', { paths, text: null }).catch(fail) || S.data); }
$('addFiles').onclick = async () => { const p = await T.dialog.open({ multiple: true, title: 'Text to learn from', filters: [{ name: 'Text', extensions: ['txt', 'md', 'jsonl', 'csv', 'json', 'zip', 'js'] }] }); addPaths(Array.isArray(p) ? p : p ? [p] : []); };
$('addText').onclick = async () => { const t = $('paste').value; if (!t.trim()) return; const d = await invoke('add_data', { paths: [], text: t }).catch(fail); if (d) { $('paste').value = ''; showData(d); } };
$('clearData').onclick = async () => showData(await invoke('clear_data').catch(fail));
/** A file over the window: text to learn from on the page that teaches, a document to ask about everywhere else. An archive or a list of examples is always for teaching. */
function dropped(e) {
  const p = e.payload, z = $('drop'), h = $('dropHere'), l = p.paths || []; if (p.type === 'over') return;
  const own = l.some(x => /\.(pythia|skill\.json)$/i.test(x)), teach = go.at === 'teach' || l.length > 0 && l.every(x => /\.(zip|jsonl)$/i.test(x)); z.classList.toggle('over', p.type === 'enter' && teach); h.hidden = !(p.type === 'enter' && !teach && !own);
  if (p.type === 'enter') { if (teach && go.at !== 'teach') go('teach'); if (!teach && !own && go.at !== 'chat') go('chat'); } if (p.type === 'drop') return teach || own ? addPaths(l) : Docs.add(l);
}
T.webview.getCurrentWebview().onDragDropEvent(dropped);

// ---------- training ----------
$('effort').querySelectorAll('button').forEach(b => b.onclick = () => { seg('effort', 's', b.dataset.s); $('oSteps').value = b.dataset.s; });
$('oLr').oninput = () => $('oLr').dataset.user = '1';
let pts = [], evs = [], total = 1;
function chart() {
  const c = $('chart'), r = c.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  c.width = r.width * dpr; c.height = r.height * dpr; const g = c.getContext('2d'); g.scale(dpr, dpr);
  const W = r.width, H = r.height, cs = getComputedStyle(c);
  const ink = cs.color, hot = '#ff4f00', line = cs.borderTopColor;
  const all = pts.map(p => p[1]).concat(evs.map(p => p[1])).filter(Number.isFinite);
  g.strokeStyle = line; g.lineWidth = 1; for (let i = 0; i <= 4; i++) { g.beginPath(); g.moveTo(0, .5 + i * (H - 1) / 4); g.lineTo(W, .5 + i * (H - 1) / 4); g.stroke(); }
  if (!all.length) return;
  let lo = Math.min(...all), hi = Math.max(...all); if (hi - lo < 1e-3) { hi += .5; lo -= .5; } const pad = (hi - lo) * .08; lo -= pad; hi += pad;
  const X = s => 4 + (W - 8) * s / total, Y = v => H - 4 - (H - 8) * (v - lo) / (hi - lo);
  g.fillStyle = ink; g.font = '11px "Geist Mono"'; g.fillText(hi.toFixed(2), 4, 12); g.fillText(lo.toFixed(2), 4, H - 6);
  g.strokeStyle = ink; g.lineWidth = 1.5; g.beginPath(); pts.forEach(([s, v], i) => i ? g.lineTo(X(s), Y(v)) : g.moveTo(X(s), Y(v))); g.stroke();
  g.strokeStyle = hot; g.fillStyle = hot; g.lineWidth = 2; g.beginPath(); evs.forEach(([s, v], i) => i ? g.lineTo(X(s), Y(v)) : g.moveTo(X(s), Y(v))); g.stroke();
  evs.forEach(([s, v]) => { g.beginPath(); g.arc(X(s), Y(v), 3, 0, 7); g.fill(); });
}
addEventListener('resize', chart);
let t0best = null;
/** How far a training is: by its steps when it reads a text; for a few answers, by the way their loss has gone, on the scale it falls on. */
const Tr = { on: false, held: true, done: 0, step: 0, from: 1, left: 0 };
T.event.listen('train', ({ payload: p }) => {
  if (p.phase === 'start') Object.assign(Tr, { held: p.held, done: 0, step: 0, from: 1, left: 0 });
  if (p.phase === 'step') { Tr.step = p.step; Tr.done = Tr.held ? p.step / p.steps : Math.max(Tr.done, Math.min(.5, p.step / 40)); Tr.left = Tr.held && p.step > 3 ? p.secs / p.step * (p.steps - p.step) : 0; }
  if (p.phase === 'eval' && !Tr.held) { if (p.step === 0) Tr.from = Math.max(p.val, .1); Tr.done = Math.max(Tr.done, Math.log(Tr.from / Math.max(p.val, .05)) / Math.log(Tr.from / .05)); }
  if (Tr.on && p.phase !== 'done') { $('tbar').firstElementChild.style.width = Math.min(100, Tr.done * 100) + '%'; $('tmsg').className = 'msg'; $('tmsg').textContent = !Tr.step ? 'Getting ready…' : `Learning…${Tr.left > 5 ? ` about ${spell(Tr.left < 90 ? Math.ceil(Tr.left / 10) * 10 : Tr.left)} left` : ''}`; }
});
T.event.listen('train', e => {
  const p = e.payload;
  if (p.phase === 'start') { total = p.steps; pts = []; evs = []; $('tdev').textContent = 'on ' + p.device; $('tmore').textContent = `Training ${human(p.trainable)} adapter weights beside ${human(p.params)} frozen ones, on ${p.train_tokens.toLocaleString()} tokens.`; $('lgVal').textContent = p.held ? 'held-out loss (text it never trains on)' : 'loss on your lessons'; }
  if (p.phase === 'eval') { evs.push([p.step, p.val]); if (p.step === 0) { $('kBase').textContent = p.val.toFixed(3); t0best = p.val; } else { t0best = Math.min(t0best, p.val); $('kBest').textContent = t0best.toFixed(3); } chart(); }
  if (p.phase === 'step') { pts.push([p.step, p.ema]); $('kStep').textContent = `${p.step}/${p.steps}`; $('kSpeed').textContent = Math.round(p.tok_s).toLocaleString(); if (p.step % 2 === 0 || p.step === p.steps) chart(); }
});
$('trainBtn').onclick = async () => {
  if (!S.model) { go('model'); return toast('Choose your AI first.'); }
  const lrIn = $('oLr').value.trim(); const lr = lrIn === 'auto' || !lrIn ? (S.model.params < 1e8 ? 1e-3 : 2e-4) : parseFloat(lrIn);
  if (!(lr > 0)) return toast('The learning rate must be a number, like 2e-4.', true);
  const resume = S.trained && $('goOnBox').checked;
  const opts = { steps: +$('oSteps').value || 400, rank: +$('oRank').value, lr, seq: +$('oSeq').value, batch: +$('oBatch').value, resume };
  return runTraining(opts).catch(e => { $('tmsg').className = 'msg err'; $('tmsg').textContent = String(e); return null; });
};
/** Train, then make the result the version in use everywhere in the app. */
async function runTraining(opts) {
  $('trainBtn').disabled = true; $('stopBtn').hidden = false; $('afterTrain').hidden = true; $('tbar').hidden = false; $('tbar').firstElementChild.style.width = 0; $('tmsg').className = 'msg'; $('tmsg').textContent = 'Getting ready…'; $('kBest').textContent = '–'; $('kStep').textContent = '0'; $('kSpeed').textContent = '–';
  let r; Tr.on = true; try { r = await invoke('train', { opts }); } finally { Tr.on = false; $('trainBtn').disabled = false; $('stopBtn').hidden = true; $('tbar').hidden = true; }
  S.trained = true; S.secs = r.secs; S.times = r.held && !opts.resume ? Math.exp(r.base_val - r.best_val) : 0; $('cardBtn').hidden = true; S.model.adapter = true; S.model.run = r.out; S.model.title = r.title; last(r.out);
  showModel(); listModels(); $('afterTrain').hidden = false;
  const gain = Math.exp(r.base_val - r.best_val), better = !r.held || gain > 1.03;
  $('tmsg').className = 'msg' + (better ? ' ok' : ''); $('tmsg').textContent = `${r.stopped ? 'Stopped after' : 'Done in'} ${spell(r.secs)}. ` + (!r.held ? `It knows your ${r.lessons === 1 ? 'answer' : r.lessons + ' answers'} now.` : better ? `On a part of your text it never saw, it guesses ${gain.toFixed(1)} times better than before.` : 'It is not better yet on the part it never saw. Give it more text, or more time.');
  $('tmore').textContent = `${r.steps} steps, perplexity ${Math.exp(r.base_val).toFixed(1)} → ${Math.exp(r.best_val).toFixed(1)}${r.held ? ' on the held-out text' : ''}. The adapter is in ${r.out}`;
  $('kBest').textContent = r.best_val.toFixed(3); $('gYours').textContent = 'Press Write.';
  return r;
}
$('tAdv').ontoggle = chart;
$('afterTrain').onclick = () => go('chat');
$('stopBtn').onclick = () => invoke('stop');

// ---------- talk ----------
$('gLen').oninput = () => $('gLenV').textContent = $('gLen').value;
$('gTemp').oninput = () => $('gTempV').textContent = ($('gTemp').value / 100).toFixed(2);
let mode = 'chat';
$('mode').querySelectorAll('button').forEach(b => b.onclick = () => { mode = b.dataset.m; seg('mode', 'm', mode); });
const outs = {};
const paint = (o, text) => { o.el.innerHTML = o.chat ? esc(text) : `<mark>${esc(o.prompt)}</mark>${esc(text)}`; };
T.event.listen('gen', e => { const o = outs[e.payload.id]; if (o) paint(o, e.payload.text); });
async function write1(id, adapter, el, timeEl) {
  const prompt = $('prompt').value, chat = !!(S.model && S.model.chat && mode === 'chat');
  outs[id] = { el, prompt, chat }; el.classList.remove('mid'); paint(outs[id], '');
  const t = performance.now();
  const r = await invoke('generate_text', { opts: { id, prompt, max: +$('gLen').value, temperature: $('gTemp').value / 100, top_p: 0.95, adapter, chat, system: $('system').value } }).catch(fail);
  timeEl.textContent = r != null ? ((performance.now() - t) / 1000).toFixed(1) + ' s' : '';
  return r;
}
$('genBtn').onclick = async () => {
  if (!S.model) { go('model'); return toast('Choose your AI first.'); }
  $('genBtn').disabled = true; $('genStop').hidden = false;
  const a = await write1('base', false, $('gBase'), $('gBaseT'));
  let b = null; if (S.trained) b = await write1('yours', true, $('gYours'), $('gYoursT'));
  $('genBtn').disabled = false; $('genStop').hidden = true;
  if (a != null && b != null) { S.card = { prompt: outs.yours.prompt, chat: outs.yours.chat, base: a, yours: b, model: S.model.name.split('/').pop(), secs: S.secs, times: S.times }; $('cardBtn').hidden = false; }
  return [a, b];
};
async function saveCard(path) {
  const blob = await new Promise(r => shareCard(S.card).toBlob(r, 'image/png'));
  return invoke('save_card', { path, png: Array.from(new Uint8Array(await blob.arrayBuffer())) });
}
$('cardBtn').onclick = async () => {
  const path = await T.dialog.save({ defaultPath: 'my-pythia.png', filters: [{ name: 'Image', extensions: ['png'] }] }); if (!path) return;
  await saveCard(path).then(() => toast('Share card saved.'), fail);
};
$('genStop').onclick = () => invoke('stop');
$('toChat').onclick = () => go('chat');

// ---------- export ----------
document.querySelectorAll('[data-x]').forEach(b => b.onclick = async () => {
  if (!S.model) { go('model'); return toast('Choose your AI first.'); }
  const k = b.dataset.x, base = (S.model.name.split('/').pop() || 'model').replace(/[^\w.-]+/g, '-');
  const dest = k === 'gguf' ? await T.dialog.save({ defaultPath: base + '-pythia.gguf', filters: [{ name: 'GGUF', extensions: ['gguf'] }] })
    : await T.dialog.open({ directory: true, title: k === 'adapter' ? 'Folder for the adapter' : 'Folder for the full model' });
  if (!dest) return;
  return exportTo(k, dest);
});
let xfmt = 'f16'; $('xfmt').querySelectorAll('button').forEach(b => b.onclick = () => { xfmt = b.dataset.q; seg('xfmt', 'q', xfmt); });
async function exportTo(kind, dest) {
  $('xmsg').className = 'msg'; $('xmsg').textContent = 'Writing…';
  const r = await invoke('export_model', { kind, dest, weights: xfmt }).catch(e => { $('xmsg').className = 'msg err'; $('xmsg').textContent = String(e); return null; });
  if (r) { $('xmsg').className = 'msg ok'; $('xmsg').textContent = 'Saved to ' + r; }
  return r;
}

// ---------- start: straight to the chat, with the model that was in use ----------
(async () => {
  if (document.readyState === 'loading') await new Promise(r => addEventListener('DOMContentLoaded', r, { once: true })); // the other scripts
  hardware(); go('chat'); const l = await listModels(), st = await invoke('status').catch(() => null);
  if (st && st.model) { S.model = st.model; S.trained = st.model.adapter; Mind.here(); showModel(); }
  else {
    let was = null; try { was = localStorage.getItem('pythia-last'); } catch (e) {}
    const real = l.filter(m => m.source !== 'built-in'), m = l.find(m => m.dir === was) || real.filter(m => m.source === 'trained').sort((a, b) => b.when - a.when)[0] || real[0]; if (m) await openModel(m.dir);
  }
  showData(st && st.data); who(); paintThread(); window.__ready = true;
})();

// ---------- self-test (PYTHIA_SELFTEST=1): drives the real UI end to end ----------
window.__selftest = async () => {
  const log = l => invoke('selftest_log', { line: String(l) });
  const wait = ms => new Promise(r => setTimeout(r, ms));
  try {
    while (!window.__ready) await wait(100); await invoke('selftest_shot', { name: '0-first' });
    await log('apis: dialog.open=' + typeof (T.dialog && T.dialog.open) + ' dialog.save=' + typeof (T.dialog && T.dialog.save) + ' webview=' + typeof (T.webview && T.webview.getCurrentWebview) + ' event=' + typeof T.event.listen);
    if (await invoke('selftest_env', { name: 'GPU' })) { $('dev').querySelector('[data-d=gpu]').click(); $('wfmt').querySelector('[data-w=q4]').click(); await wait(500); }
    const repo = await invoke('selftest_env', { name: 'REPO' });
    if (repo) { $('repo').value = repo; await $('dl').onclick(); await log('download: ' + $('dlmsg').textContent); }
    const l = await listModels(); await log('models: ' + l.map(m => m.name).join(', '));
    const pick = await invoke('selftest_env', { name: 'MODEL' });
    const m = repo ? S.model : await openModel((l.find(m => pick && m.name.includes(pick)) || l[0]).dir); await log(`opened ${m.name}: ${m.params} params on ${m.device}`);
    await invoke('selftest_shot', { name: '1-model' });
    go('teach'); const data = await invoke('selftest_env', { name: 'DATA' });
    if (data) await addPaths(data.split(',')); else { $('paste').value = (await invoke('selftest_text')); await $('addText').onclick(); }
    await log('data: ' + $('dstat').textContent);
    seg('effort', 's', '150'); $('oSteps').value = (await invoke('selftest_env', { name: 'STEPS' })) || 60; $('oSeq').value = (await invoke('selftest_env', { name: 'SEQ' })) || '128';
    const r = await $('trainBtn').onclick(); await log(`trained: held-out ${r.base_val.toFixed(4)} -> ${r.best_val.toFixed(4)} in ${r.secs.toFixed(1)} s`);
    await invoke('selftest_shot', { name: '2-teach' });
    go('talk'); $('prompt').value = (await invoke('selftest_env', { name: 'PROMPT' })) || 'The market'; const [a, b] = await $('genBtn').onclick();
    await log('base: ' + JSON.stringify(a.slice(0, 80))); await log('yours: ' + JSON.stringify(b.slice(0, 80)));
    await invoke('selftest_shot', { name: '3-talk' }); await saveCard(await invoke('selftest_dir') + '/card.png'); await log('share card saved');
    await chatSelftest(log, name => invoke('selftest_shot', { name }));
    const tok = await invoke('selftest_env', { name: 'TOKEN' }); if (tok) await tokenSelftest(tok, log, name => invoke('selftest_shot', { name }));
    go('export');
    const dir = await invoke('selftest_dir');
    for (const [k, d] of [['adapter', dir + '/adapter'], ['merged', dir + '/merged'], ['gguf', dir + '/model.gguf'], ['q4', dir + '/model-q4.gguf']]) { if (k === 'q4') $('xfmt').querySelector('[data-q=q4]').click(); await log(`export ${k}: ${await exportTo(k === 'q4' ? 'gguf' : k, d)}`); }
    await invoke('selftest_shot', { name: '9-export' });
    // the native file dialog: a permission problem rejects at once, an open dialog stays pending
    const dlg = await Promise.race([T.dialog.open({ directory: true }).then(() => 'closed', e => 'refused: ' + e), wait(2500).then(() => 'open')]);
    await log('file dialog: ' + dlg); await invoke('selftest_shot', { name: '10-dialog' });
    await invoke('selftest_done', { ok: dlg === 'open' || dlg === 'closed' });
  } catch (e) { await log('ERROR ' + e); await invoke('selftest_done', { ok: false }); }
};
/** The chat, through its own buttons: talk, correct, teach, ask again, close, reopen. */
async function chatSelftest(log, shot) {
  const must = (ok, what) => { if (!ok) throw new Error('chat: ' + what); };
  const ask = q => { $('say').value = q; return send(); };
  go('chat'); await shot('4-chat-empty');
  const a = await ask(S.model.chat ? 'What is your name?' : 'The market'); must(a && a.text && !C.err, 'no answer: ' + C.err); await log('chat: ' + JSON.stringify(a.text.slice(0, 90)));
  if (S.model.chat) {
    const b = await ask('Name three fruits.'); must(b && b.kept > 0, 'the conversation was read again from the start'); await log(`chat: second answer read ${b.prompt - b.kept} of ${b.prompt} tokens`); await shot('5-chat');
    const want = "I'm Pyth, your own model. I live on your computer and nowhere else.";
    $('thread').querySelector('[data-i="1"] [data-a=fix]').click(); $('thread').querySelector('textarea.fix').value = want; await shot('6-chat-correct'); $('thread').querySelector('[data-a=saveedit]').click();
    must(!$('lessonBar').hidden, 'no lesson offered'); const t = await $('lessonGo').onclick(); must(t && t.steps && !t.held, 'the lesson was not learned'); await log(`lesson: ${t.base_val.toFixed(3)} -> ${t.best_val.toFixed(3)} in ${t.steps} steps, ${t.secs.toFixed(1)} s, version "${t.title}"`); await shot('7-chat-learned');
    const c = await $('lessonAsk').onclick(); await log('asked again: ' + JSON.stringify(c.text)); must(/Pyth/.test(c.text), 'it did not remember'); await ask('Who are you?'); await log('asked another way: ' + JSON.stringify(alt(C.chat.messages[3]).content)); await shot('8-chat-after');
    const run = S.model.run; await openModel(S.model.dir); must(!S.trained, 'base still trained'); await invoke('rename_run', { dir: run, title: 'Pyth' }); await switchTo(run); must(S.trained && S.model.title === 'Pyth', 'version not reopened');
    newChat(); const d = await ask('What is your name?'); await log('reopened: ' + JSON.stringify(d.text)); must(/Pyth/.test(d.text), 'the reopened version forgot');
    side = 'base'; const e = await reply(1); side = 'mine'; await log('before training: ' + JSON.stringify(e.text.slice(0, 90))); must(C.chat.messages[1].alts.length === 2, 'no second version of the answer');
  }
  // a scene in the same box, changed by a second sentence, made large and back
  $('say').value = 'draw a red ball on a wooden table'; const z = await send(); must(z && !z.bad && z.lines.length === 1 && Eye.at === z, 'no scene: ' + (z && z.note)); const t0 = Date.now(); while (!z.pic) { if (Date.now() - t0 > 90000) throw new Error('chat: the scene was not drawn'); await new Promise(r => setTimeout(r, 200)); } await log(`scene: ${Math.round(z.pic.length / 1000)} KB after ${((Date.now() - t0) / 1000).toFixed(1)} s`); await shot('8-chat-scene');
  const y = await ask('make it blue'); must(y && y.lines.length === 2 && y.text !== z.text && C.to3d, 'the scene did not change'); go('studio'); await new Promise(r => setTimeout(r, 2500)); await shot('8-chat-large'); must($('eye').classList.contains('big'), 'not large'); go('chat'); must(!$('eye').classList.contains('big') && Eye.at === y, 'not small again'); if (S.model.chat) { mode3d(false); const w = await ask('Name three fruits.'); must(w && w.text, 'no words after a scene: ' + C.err); }
  await listChats(); const n = C.list.length; must(n > 0, 'chat not kept'); const id = C.list[0].id; newChat(); await openChat(id); must(C.chat.messages.length > 1, 'chat not reopened');
  await invoke('chat_delete', { id }); newChat(); await listChats(); must(C.list.length === n - 1, 'chat not deleted'); await log(`chats kept: ${n}, one deleted`);
}
/** A token, through the page's own buttons: check, judge, change a rule, take the call back, save the image. */
async function tokenSelftest(adr, log, shot) {
  const must = (ok, what) => { if (!ok) throw new Error('tokens: ' + what); }; go('tokens'); await shot('7-token-empty'); must(await checkToken('nonsense') === null && $('tkMsg').classList.contains('err'), 'took nonsense');
  const r = await checkToken(adr); must(r && r.checks.length > 7 && !$('tkRep').hidden, 'no report: ' + $('tkMsg').textContent); await log('token: ' + r.name + ', ' + r.verdict); await shot('7-token');
  $('tkWhy').value = 'insiders sold'; $('tkRep').querySelector('[data-keep="0"]').click(); await new Promise(r => setTimeout(r, 400)); must(K.rep.call && K.rep.call.keep === false, 'the call was not kept');
  const n = K.rep.flags, i = $('tkRules').querySelector('[data-r=wallet]'); i.value = 50; await i.onchange(); must(K.rep.flags === n - 1, 'the rule did not change the verdict'); await invoke('token_rule', { name: 'wallet', value: 5 }); await openToken(r.address); must(K.rep.flags === n, 'the rule did not come back');
  await saveTokenCard(await invoke('selftest_dir') + '/token-card.png'); await shot('7-token-called'); $('tkUndo').click(); await new Promise(r => setTimeout(r, 400)); must(!K.rep.call, 'the call was not taken back');
}
