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
  document.querySelectorAll('.step').forEach(b => b.setAttribute('aria-current', b.dataset.v === v));
}
document.querySelectorAll('.step').forEach(b => b.onclick = () => go(b.dataset.v));
function marks() {
  const d = { model: !!S.model, teach: S.trained, talk: false, export: false };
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
const SUGG = [['HuggingFaceTB/SmolLM2-135M-Instruct', '270 MB'], ['unsloth/gemma-3-270m-it', '540 MB'], ['HuggingFaceTB/SmolLM2-360M-Instruct', '720 MB'], ['Qwen/Qwen2.5-0.5B-Instruct', '990 MB'], ['Qwen/Qwen3-0.6B', '1.5 GB'], ['unsloth/gemma-3-1b-it', '2.0 GB'],
  ['Qwen/Qwen2.5-1.5B-Instruct', '3.1 GB'], ['HuggingFaceTB/SmolLM2-1.7B-Instruct', '3.4 GB']];
$('sugg').innerHTML = SUGG.map(([r, s]) => `<button data-r="${r}">${r.split('/')[1]} <span class="mono">${s}</span></button>`).join('');
$('sugg').querySelectorAll('button').forEach(b => b.onclick = () => { $('repo').value = b.dataset.r; });

async function listModels() {
  const l = await invoke('list_models').catch(fail) || [];
  $('mlist').innerHTML = l.length ? l.map(m => `<button class="mi${S.model && S.model.dir === m.dir ? ' on' : ''}" data-dir="${esc(m.dir)}"><span><b>${esc(m.name)}</b><small>${m.source} · ${mb(m.size_mb)}</small></span><span class="tag">${S.model && S.model.dir === m.dir ? 'open' : 'open →'}</span></button>`).join('')
    : '<p class="mid" style="font-size:14px">No models yet. Download one below or open a folder.</p>';
  $('mlist').querySelectorAll('.mi').forEach(b => b.onclick = () => openModel(b.dataset.dir));
  return l;
}
async function openModel(dir) {
  $('minfo').innerHTML = '<p class="empty">Loading…</p>';
  const m = await invoke('open_model', { dir }).catch(fail);
  if (!m) { $('minfo').innerHTML = '<p class="empty">Could not open this model.</p>'; return null; }
  S.model = m; S.trained = false; showModel(); listModels(); marks(); refreshData();
  $('gYours').textContent = 'Train in step 2, then press Write.'; $('gYours').classList.add('mid');
  return m;
}
function showModel() {
  const m = S.model;
  $('modeRow').hidden = !m.chat; if (m.chat && $('prompt').value === 'The market') $('prompt').value = 'What should I check before buying a new token?';
  const lr = m.params < 1e8 ? '1e-3' : '2e-4';
  if ($('oLr').dataset.user !== '1') $('oLr').value = 'auto';
  $('minfo').innerHTML = `<h1 style="font-size:24px;margin-bottom:14px">${esc(m.name)}</h1>
    <dl class="spec">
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
    <div class="row" style="margin-top:14px"><button class="btn" onclick="go('teach')">Next: teach it →</button></div>`;
  $('tdev').textContent = 'on ' + m.device;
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
  if (p.phase === 'start') { total = p.steps; pts = []; evs = []; $('tdev').textContent = 'on ' + p.device; $('tmsg').className = 'msg'; $('tmsg').textContent = `Training ${human(p.trainable)} adapter weights beside ${human(p.params)} frozen ones, on ${p.train_tokens.toLocaleString()} tokens.`; }
  if (p.phase === 'eval') { evs.push([p.step, p.val]); if (p.step === 0) { $('kBase').textContent = p.val.toFixed(3); t0best = p.val; } else { t0best = Math.min(t0best, p.val); $('kBest').textContent = t0best.toFixed(3); } chart(); }
  if (p.phase === 'step') { pts.push([p.step, p.ema]); $('kStep').textContent = `${p.step}/${p.steps}`; $('kSpeed').textContent = Math.round(p.tok_s).toLocaleString(); if (p.step % 2 === 0 || p.step === p.steps) chart(); }
});
$('trainBtn').onclick = async () => {
  if (!S.model) { go('model'); return toast('Open a model first.'); }
  const lrIn = $('oLr').value.trim(); const lr = lrIn === 'auto' || !lrIn ? (S.model.params < 1e8 ? 1e-3 : 2e-4) : parseFloat(lrIn);
  if (!(lr > 0)) return toast('The learning rate must be a number, like 2e-4.', true);
  const opts = { steps: +$('oSteps').value || 400, rank: +$('oRank').value, lr, seq: +$('oSeq').value, batch: +$('oBatch').value };
  $('trainBtn').disabled = true; $('stopBtn').hidden = false; $('kBest').textContent = '–'; $('kStep').textContent = '0'; $('kSpeed').textContent = '–';
  const r = await invoke('train', { opts }).catch(e => { $('tmsg').className = 'msg err'; $('tmsg').textContent = String(e); return null; });
  $('trainBtn').disabled = false; $('stopBtn').hidden = true;
  if (r) {
    S.trained = true; S.secs = r.secs; S.times = Math.exp(r.base_val - r.best_val); $('cardBtn').hidden = true; marks();
    const gain = Math.exp(r.base_val) / Math.exp(r.best_val);
    $('tmsg').className = 'msg ok';
    $('tmsg').textContent = `${r.stopped ? 'Stopped' : 'Done'} after ${r.steps} steps in ${r.secs.toFixed(0)} s. On text it never trained on, your model is ${gain.toFixed(2)}× less surprised than the base (perplexity ${Math.exp(r.base_val).toFixed(1)} → ${Math.exp(r.best_val).toFixed(1)}). Adapter saved to ${r.out}`;
    $('kBest').textContent = r.best_val.toFixed(3);
    $('gYours').textContent = 'Press Write.';
  }
  return r;
};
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
  if (st && st.model) { S.model = st.model; showModel(); }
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
    const m = repo ? S.model : await openModel(l[0].dir); await log(`opened ${m.name}: ${m.params} params on ${m.device}`);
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
    go('export');
    const dir = await invoke('selftest_dir');
    for (const [k, d] of [['adapter', dir + '/adapter'], ['merged', dir + '/merged'], ['gguf', dir + '/model.gguf'], ['q4', dir + '/model-q4.gguf']]) { if (k === 'q4') $('xfmt').querySelector('[data-q=q4]').click(); await log(`export ${k}: ${await exportTo(k === 'q4' ? 'gguf' : k, d)}`); }
    await invoke('selftest_shot', { name: '4-export' });
    // the native file dialog: a permission problem rejects at once, an open dialog stays pending
    const dlg = await Promise.race([T.dialog.open({ directory: true }).then(() => 'closed', e => 'refused: ' + e), wait(2500).then(() => 'open')]);
    await log('file dialog: ' + dlg); await invoke('selftest_shot', { name: '5-dialog' });
    await invoke('selftest_done', { ok: dlg === 'open' || dlg === 'closed' });
  } catch (e) { await log('ERROR ' + e); await invoke('selftest_done', { ok: false }); }
};
