'use strict';
const T = window.__TAURI__;
const invoke = (c, a) => T.core.invoke(c, a);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const human = n => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'K' : String(n);
const mb = x => x >= 1000 ? (x / 1000).toFixed(1) + ' GB' : x.toFixed(x < 10 ? 1 : 0) + ' MB';
const S = { model: null, trained: false, data: null, busy: false };

function toast(msg, err) {
  const t = $('toast'); t.textContent = msg; t.className = 'on' + (err ? ' err' : '');
  clearTimeout(toast.h); toast.h = setTimeout(() => t.className = '', err ? 6000 : 3000);
}
const fail = e => { toast(String(e), true); return null; };

// ---------- navigation ----------
function go(v) {
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + v));
  document.querySelectorAll('.step').forEach(b => b.setAttribute('aria-current', b.dataset.v === (v === 'talk' ? 'chat' : v)));
  document.querySelector('main').classList.toggle('flush', v === 'chat'); if (v === 'chat') showChat(); if (v === 'deck') loadDeck(); if (v === 'tokens') { loadTokens(); if (!K.rep) $('tkAdr').focus(); }
}
document.querySelectorAll('.step').forEach(b => b.onclick = () => b.dataset.v === 'studio' ? invoke('studio_open').catch(e => alert(e)) : go(b.dataset.v));
function marks() {
  const d = { model: !!S.model, teach: S.trained, chat: false, export: false };
  document.querySelectorAll('.step').forEach(b => b.classList.toggle('done', !!d[b.dataset.v]));
}
function seg(id, attr, val) { $(id).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset[attr] === val)); }

// ---------- compute ----------
let compute = { device: 'auto', weights: 'auto' };
async function setCompute() {
  const r = await invoke('set_compute', compute).catch(fail);
  if (r) { $('tdev').textContent = 'on ' + r; if (S.model) S.model.device = r; }
}
$('dev').querySelectorAll('button').forEach(b => b.onclick = () => { compute.device = b.dataset.d; seg('dev', 'd', b.dataset.d); setCompute(); });
$('wfmt').querySelectorAll('button').forEach(b => b.onclick = () => { compute.weights = b.dataset.w; seg('wfmt', 'w', b.dataset.w); setCompute(); });
async function hardware() {
  const h = await invoke('hardware').catch(fail); if (!h) return;
  $('hw').innerHTML = h.gpu && h.gpu.kind !== 'software'
    ? `<b>${esc(h.gpu.name)}</b>${esc(h.gpu.backend)} · ${esc(h.gpu.kind)} GPU<br>${h.threads} CPU threads`
    : `<b>CPU · ${h.threads} threads</b>No graphics card found, so training runs on the processor.`;
}

// ---------- model ----------
const SUGG = [['HuggingFaceTB/SmolLM2-135M-Instruct', '92 MB'], ['unsloth/gemma-3-270m-it', '540 MB'], ['HuggingFaceTB/SmolLM2-360M-Instruct', '229 MB'], ['Qwen/Qwen2.5-0.5B-Instruct', '352 MB'], ['Qwen/Qwen3-0.6B', '382 MB'], ['unsloth/gemma-3-1b-it', '2.0 GB'],
  ['Qwen/Qwen2.5-1.5B-Instruct', '3.1 GB'], ['HuggingFaceTB/SmolLM2-1.7B-Instruct', '3.4 GB']];
$('sugg').innerHTML = SUGG.map(([r, s]) => `<button data-r="${r}">${r.split('/')[1]} <span class="mono">${s}</span></button>`).join('');
$('sugg').querySelectorAll('button').forEach(b => b.onclick = () => { $('repo').value = b.dataset.r; });

async function listModels() {
  const all = await invoke('list_models').catch(fail) || [], l = all.filter(m => m.source !== 'trained'), mine = all.filter(m => m.source === 'trained');
  const cur = S.model && (S.model.run || S.model.dir), on = m => cur === m.dir;
  $('mlist').innerHTML = l.length ? l.map(m => `<button class="mi${on(m) ? ' on' : ''}" data-dir="${esc(m.dir)}"><span><b>${esc(m.name)}</b><small>${m.source} · ${mb(m.size_mb)}</small></span><span class="tag">${on(m) ? 'open' : 'open →'}</span></button>`).join('')
    : '<p class="mid" style="font-size:14px">No models yet. Download one below or open a folder.</p>';
  $('mineCard').hidden = !mine.length;
  $('mine').innerHTML = mine.map(m => `<div class="mv${on(m) ? ' on' : ''}" data-dir="${esc(m.dir)}"><button class="mi" data-dir="${esc(m.dir)}"><span><b>${esc(m.name)}</b><small>on ${esc((m.base || '').split('/').pop())}${m.when ? ' · ' + new Date(m.when * 1000).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : ''}</small></span><span class="tag">${on(m) ? 'open' : 'open →'}</span></button><button class="ren">Rename</button></div>`).join('');
  document.querySelectorAll('#mlist .mi, #mine .mi').forEach(b => b.onclick = () => openModel(b.dataset.dir));
  $('mine').querySelectorAll('.ren').forEach(b => b.onclick = () => {
    const d = b.parentNode, m = mine.find(x => x.dir === d.dataset.dir); d.innerHTML = `<input class="field" value="${esc(m.name)}" maxlength="60" aria-label="Name of this version">`;
    const f = d.firstElementChild; let over = false; f.focus(); f.select();
    const end = async keep => { if (over) return; over = true; if (keep && f.value.trim() && f.value.trim() !== m.name) { const t = await invoke('rename_run', { dir: m.dir, title: f.value }).catch(fail); if (t && S.model && S.model.run === m.dir) { S.model.title = t; showModel(); } } listModels(); };
    f.onkeydown = e => { if (e.key === 'Enter') end(true); if (e.key === 'Escape') end(false); }; f.onblur = () => end(true);
  });
  return all;
}
async function openModel(dir) {
  $('minfo').innerHTML = '<p class="empty">Loading…</p>';
  const m = await invoke('open_model', { dir }).catch(fail);
  if (!m) { $('minfo').innerHTML = '<p class="empty">Could not open this model.</p>'; return null; }
  S.model = m; S.trained = m.adapter; S.secs = S.times = 0; showModel(); listModels(); marks(); refreshData();
  $('gYours').textContent = m.adapter ? 'Press Write.' : 'Train in step 2, then press Write.'; $('gYours').classList.add('mid'); $('cardBtn').hidden = true;
  return m;
}
function showModel() {
  const m = S.model;
  $('modeRow').hidden = !m.chat; if (m.chat && $('prompt').value === 'The market') $('prompt').value = 'What should I check before buying a new token?';
  const lr = m.params < 1e8 ? '1e-3' : '2e-4';
  if ($('oLr').dataset.user !== '1') $('oLr').value = 'auto';
  $('minfo').innerHTML = `<h1 style="font-size:24px;margin-bottom:14px">${esc(m.title || m.name)}</h1>
    <dl class="spec">
      ${m.title ? `<dt>trained on</dt><dd>${esc(m.name)}</dd>` : ''}
      <dt>architecture</dt><dd>${esc(m.arch)}, ${m.layers} layers, ${m.heads} heads${m.kv_heads !== m.heads ? ` (${m.kv_heads} key/value)` : ''}</dd>
      <dt>weights</dt><dd class="num">${human(m.params)}</dd>
      <dt>context</dt><dd class="num">${m.context.toLocaleString()} tokens</dd>
      <dt>vocabulary</dt><dd class="num">${m.vocab.toLocaleString()} tokens</dd>
      <dt>runs on</dt><dd>${esc(m.device)}</dd>
      <dt>chat</dt><dd>${m.chat ? 'yes, with its own template' : 'no template: plain text completion'}</dd>
      <dt>learning rate</dt><dd class="num">${lr} (auto)</dd>
    </dl>
    <table class="mem"><thead><tr><th>GPU weights</th><th>Base model in memory</th></tr></thead><tbody>
      ${m.mem_mb.map(([f, x]) => `<tr class="${f === m.recommended ? 'rec' : ''}"><td>${f === 'q8' ? '8-bit' : f === 'q4' ? '4-bit' : f}${f === m.recommended ? ' · auto' : ''}</td><td>${mb(x)}</td></tr>`).join('')}
    </tbody></table>
    <p class="msg">On the CPU the engine keeps a 32-bit copy: ${mb(m.ram_mb)} of RAM.</p>
    <div class="row" style="margin-top:14px"><button class="btn" id="mTalk">Talk to it</button><button class="btn ghost" id="mTeach">Teach it</button></div>`;
  $('mTalk').onclick = () => go('chat'); $('mTeach').onclick = () => go('teach');
  $('tdev').textContent = 'on ' + m.device; $('goOn').hidden = !S.trained; $('goOnName').textContent = m.title || 'this version';
}
$('openDir').onclick = async () => { const d = await T.dialog.open({ directory: true, title: 'Choose a Hugging Face model folder' }); if (d) openModel(d); };
T.event.listen('download', e => {
  const { file, done, total } = e.payload; $('dlbar').hidden = false;
  $('dlbar').firstElementChild.style.width = total ? (100 * done / total).toFixed(1) + '%' : '30%';
  $('dlmsg').className = 'msg'; $('dlmsg').textContent = `${file} · ${mb(done / 1e6)}${total ? ' of ' + mb(total / 1e6) : ''}`;
});
$('dl').onclick = async () => {
  const repo = $('repo').value.trim(); if (!repo) return toast('Type a model id, for example Qwen/Qwen2.5-0.5B-Instruct');
  $('dl').disabled = true; $('dlmsg').textContent = 'Starting…';
  const dir = await invoke('download_model', { repo }).catch(e => { $('dlmsg').className = 'msg err'; $('dlmsg').textContent = String(e); return null; });
  $('dl').disabled = false; $('dlbar').hidden = true;
  if (dir) { $('dlmsg').className = 'msg ok'; $('dlmsg').textContent = 'Downloaded. Opening…'; await listModels(); await openModel(dir); }
};

// ---------- data ----------
function showData(d) {
  S.data = d; if (!d) return;
  $('srcs').innerHTML = d.sources.map(([n, c, j]) => `<li><span>${esc(n)}${j ? ' · examples' : ''}</span><span>${c.toLocaleString()} chars</span></li>`).join('');
  $('dstat').className = 'msg' + (d.sources.length ? ' ok' : '');
  $('dstat').textContent = !d.sources.length ? 'Nothing added yet.' : d.tokens != null ? `${d.tokens.toLocaleString()} tokens ready. One tenth is kept aside to measure progress honestly.` : `${d.chars.toLocaleString()} characters. Open a model to count tokens.`;
}
async function refreshData() { const s = await invoke('status').catch(() => null); if (s && !s.busy) showData(s.data); }
async function addPaths(paths) { if (paths && paths.length) showData(await invoke('add_data', { paths, text: null }).catch(fail) || S.data); }
$('addFiles').onclick = async () => { const p = await T.dialog.open({ multiple: true, title: 'Text to learn from', filters: [{ name: 'Text', extensions: ['txt', 'md', 'jsonl', 'csv', 'json', 'zip', 'js'] }] }); addPaths(Array.isArray(p) ? p : p ? [p] : []); };
$('addText').onclick = async () => { const t = $('paste').value; if (!t.trim()) return; const d = await invoke('add_data', { paths: [], text: t }).catch(fail); if (d) { $('paste').value = ''; showData(d); } };
$('clearData').onclick = async () => showData(await invoke('clear_data').catch(fail));
T.webview.getCurrentWebview().onDragDropEvent(e => {
  const p = e.payload; const z = $('drop');
  if (p.type === 'enter' || p.type === 'over') { z.classList.add('over'); if (p.type === 'enter') go('teach'); }
  else if (p.type === 'drop') { z.classList.remove('over'); addPaths(p.paths); }
  else z.classList.remove('over');
});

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
T.event.listen('train', e => {
  const p = e.payload;
  if (p.phase === 'start') { total = p.steps; pts = []; evs = []; $('tdev').textContent = 'on ' + p.device; $('tmsg').className = 'msg'; $('tmsg').textContent = `Training ${human(p.trainable)} adapter weights beside ${human(p.params)} frozen ones, on ${p.train_tokens.toLocaleString()} tokens.`; $('lgVal').textContent = p.held ? 'held-out loss (text it never trains on)' : 'loss on your lessons'; }
  if (p.phase === 'eval') { evs.push([p.step, p.val]); if (p.step === 0) { $('kBase').textContent = p.val.toFixed(3); t0best = p.val; } else { t0best = Math.min(t0best, p.val); $('kBest').textContent = t0best.toFixed(3); } chart(); }
  if (p.phase === 'step') { pts.push([p.step, p.ema]); $('kStep').textContent = `${p.step}/${p.steps}`; $('kSpeed').textContent = Math.round(p.tok_s).toLocaleString(); if (p.step % 2 === 0 || p.step === p.steps) chart(); }
});
$('trainBtn').onclick = async () => {
  if (!S.model) { go('model'); return toast('Open a model first.'); }
  const lrIn = $('oLr').value.trim(); const lr = lrIn === 'auto' || !lrIn ? (S.model.params < 1e8 ? 1e-3 : 2e-4) : parseFloat(lrIn);
  if (!(lr > 0)) return toast('The learning rate must be a number, like 2e-4.', true);
  const resume = S.trained && $('goOnBox').checked;
  const opts = { steps: +$('oSteps').value || 400, rank: +$('oRank').value, lr, seq: +$('oSeq').value, batch: +$('oBatch').value, resume };
  return runTraining(opts).catch(e => { $('tmsg').className = 'msg err'; $('tmsg').textContent = String(e); return null; });
};
/** Train, then make the result the version in use everywhere in the app. */
async function runTraining(opts) {
  $('trainBtn').disabled = true; $('stopBtn').hidden = false; $('afterTrain').hidden = true; $('kBest').textContent = '–'; $('kStep').textContent = '0'; $('kSpeed').textContent = '–';
  let r; try { r = await invoke('train', { opts }); } finally { $('trainBtn').disabled = false; $('stopBtn').hidden = true; }
  S.trained = true; S.secs = r.secs; S.times = r.held && !opts.resume ? Math.exp(r.base_val - r.best_val) : 0; $('cardBtn').hidden = true; S.model.adapter = true; S.model.run = r.out; S.model.title = r.title;
  showModel(); marks(); listModels(); $('afterTrain').hidden = false;
  const gain = Math.exp(r.base_val - r.best_val), pp = `(perplexity ${Math.exp(r.base_val).toFixed(1)} → ${Math.exp(r.best_val).toFixed(1)})`;
  $('tmsg').className = 'msg ok';
  $('tmsg').textContent = `${r.stopped ? 'Stopped' : 'Done'} after ${r.steps} steps in ${r.secs.toFixed(0)} s. ` + (r.held ? `On text it never trained on, your model is ${gain.toFixed(2)}× less surprised than ${opts.resume ? 'before' : 'the base'} ${pp}.` : `It knows your ${r.lessons === 1 ? 'answer' : r.lessons + ' answers'} now ${pp}, and went over what it already knew along the way.`) + ` Adapter saved to ${r.out}`;
  $('kBest').textContent = r.best_val.toFixed(3); $('gYours').textContent = 'Press Write.';
  return r;
}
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
  if (!S.model) { go('model'); return toast('Open a model first.'); }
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
  if (!S.model) { go('model'); return toast('Open a model first.'); }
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

// ---------- start ----------
(async () => {
  hardware();
  const l = await listModels();
  const st = await invoke('status').catch(() => null);
  if (st && st.model) { S.model = st.model; S.trained = st.model.adapter; showModel(); }
  showData(st && st.data);
  marks(); chart();
  window.__ready = true;
})();

// ---------- self-test (PYTHIA_SELFTEST=1): drives the real UI end to end ----------
window.__selftest = async () => {
  const log = l => invoke('selftest_log', { line: String(l) });
  const wait = ms => new Promise(r => setTimeout(r, ms));
  try {
    while (!window.__ready) await wait(100);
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
