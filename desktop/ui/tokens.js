'use strict';
// Checking a token: what the chain says, against the user's rules, and what they would do with it.
const KINDS = [['deployer', 'the deployer', '#ff4f00'], ['linked', 'linked to the deployer', '#ff9a5c'], ['wallet', 'wallets above 0.5%', '#e9e8e2'], ['contract', 'other contracts', '#a99fd0'], ['pool', 'the pool', '#5f7ca6'], ['locked', 'locked', '#4bb786'], ['burn', 'burned', '#33353b']];
const REST = ['rest', 'everyone else', '#74777f'];
const shortAdr = a => a.slice(0, 6) + '…' + a.slice(-4), pc = v => v >= 10 ? v.toFixed(0) + '%' : v.toFixed(1) + '%';
const money = v => v >= 1e6 ? '$' + (v / 1e6).toFixed(2) + 'M' : v >= 1e3 ? '$' + (v / 1e3).toFixed(1) + 'K' : '$' + v.toFixed(0);
const K = { rep: null, busy: false };

/** The supply as a hundred squares: [kind, words, colour, percent] of each part, and the colour of each square. */
function supply(rep) {
  const map = rep.facts.map || [], parts = KINDS.map(k => [...k, map.filter(h => h.kind === k[0] && (k[0] !== 'wallet' || h.pct >= .5)).reduce((s, h) => s + h.pct, 0)]).filter(p => p[3] >= .05);
  parts.push([...REST, Math.max(0, 100 - parts.reduce((s, p) => s + p[3], 0))]);
  const cells = []; let acc = 0; for (const p of parts) { acc += p[3]; while (cells.length < Math.min(100, Math.round(acc))) cells.push(p); } while (cells.length < 100) cells.push(parts[parts.length - 1]);
  return { parts, cells };
}
const withCopy = t => esc(t).replace(/0x[0-9a-f]{4}…[0-9a-f]{4}/g, m => `<button type="button" class="adr" data-s="${m}" title="Copy this address">${m}</button>`);

function showToken(rep) {
  K.rep = rep; $('tkEmpty').hidden = true; $('tkRep').hidden = false; const f = rep.facts, { parts, cells } = supply(rep), g = rep.guess, c = rep.call;
  const line = [f.market_cap_usd && money(f.market_cap_usd) + ' market cap', f.liquidity_usd && money(f.liquidity_usd) + ' liquidity', f.holders && f.holders.toLocaleString('en-US') + ' holders', f.launched_at && 'launched ' + new Date(f.launched_at * 1000).toLocaleDateString([], { day: 'numeric', month: 'short' })].filter(Boolean).join(' · ');
  $('tkRep').innerHTML = `<div class="tkh"><div><h1>${esc(rep.name)} <span class="mid">${esc(rep.symbol)}</span></h1><p class="mid">${esc(line)}</p><button type="button" class="adr" data-s="${esc(rep.address)}" title="Copy the contract">${esc(rep.address)}</button></div><button type="button" class="btn ghost sm" id="tkAgain">Read again</button></div>
    <p class="verdict ${rep.flags ? 'flag' : 'ok'}">${esc(rep.verdict)}</p>
    <div class="supply"><div class="cells" role="img" aria-label="${esc(parts.map(p => pc(p[3]) + ' ' + p[1]).join(', '))}">${cells.map(p => `<i class="k-${p[0]}"></i>`).join('')}</div><ul>${parts.map(p => `<li><i class="k-${p[0]}"></i><b>${pc(p[3])}</b> ${p[1]}</li>`).join('')}</ul></div><p class="mid tkn">One square is 1% of the supply</p>
    <ul class="checks">${rep.checks.map(x => `<li class="${x.state}"><i></i><b>${esc(x.title)}</b><span>${withCopy(x.text)}</span></li>`).join('')}</ul>
    <div class="mine"><p>${c ? `You ${c.keep ? 'kept it' : 'passed on it'}${c.why ? ': ' + esc(c.why) : ''}.` : g ? esc(g.text) : 'What would you do? Pythia learns how you judge, one call at a time.'}</p>
      <div class="row">${c ? '<button type="button" class="btn ghost sm" id="tkUndo">Change my call</button>' : '<input class="field" id="tkWhy" placeholder="Why? (insiders sold, thin liquidity…)" aria-label="Your reason"><button type="button" class="btn ghost" data-keep="1">Keep</button><button type="button" class="btn ghost" data-keep="0">Pass</button>'}<button type="button" class="btn" id="tkCard">Save image…</button></div></div>`;
  $('tkRep').querySelectorAll('.adr').forEach(b => b.onclick = () => { const s = b.dataset.s, full = s.length === 42 ? s : (rep.checks.flatMap(x => x.who).concat(f.deployer, (f.map || []).map(h => h.address)).find(a => a && shortAdr(a) === s) || s); navigator.clipboard.writeText(full).then(() => toast('Copied ' + shortAdr(full)), () => toast(full)); });
  $('tkAgain').onclick = () => checkToken(rep.address);
  const call = keep => invoke('token_call', { address: rep.address, keep, why: $('tkWhy') ? $('tkWhy').value : '' }).then(r => { showToken(r); return loadTokens(); }, fail);
  $('tkRep').querySelectorAll('[data-keep]').forEach(b => b.onclick = () => call(b.dataset.keep === '1')); if ($('tkUndo')) $('tkUndo').onclick = () => call(null);
  $('tkCard').onclick = async () => { const path = await T.dialog.save({ defaultPath: 'pythia-' + (rep.symbol.replace(/[^\w-]+/g, '') || 'token') + '.png', filters: [{ name: 'Image', extensions: ['png'] }] }); if (path) await saveTokenCard(path).then(() => toast('Image saved.'), fail); };
}
async function saveTokenCard(path) { const blob = await new Promise(r => tokenCard(K.rep).toBlob(r, 'image/png')); return invoke('save_card', { path, png: Array.from(new Uint8Array(await blob.arrayBuffer())) }); }

T.event.listen('token', e => { $('tkMsg').className = 'msg'; $('tkMsg').textContent = `Reading ${e.payload}…`; });
async function checkToken(address) {
  const a = (address.match(/0x[0-9a-fA-F]{40}(?![0-9a-fA-F])/) || [])[0]; if (!a) { $('tkMsg').className = 'msg err'; $('tkMsg').textContent = "Paste the token's contract: 0x and 40 characters."; return null; }
  if (K.busy) return null; K.busy = true; $('tkGo').disabled = true; $('tkMsg').className = 'msg'; $('tkMsg').textContent = 'Reading the token…'; $('tkAdr').value = a; $('tkAdr').blur();
  const r = await invoke('token_check', { address: a }).catch(e => { $('tkMsg').className = 'msg err'; $('tkMsg').textContent = String(e); return null; }); K.busy = false; $('tkGo').disabled = false;
  if (r) { $('tkMsg').textContent = ''; showToken(r); await loadTokens(); } return r;
}
$('tkForm').onsubmit = e => { e.preventDefault(); checkToken($('tkAdr').value); };
async function openToken(address) { const r = await invoke('token_open', { address }).catch(fail); if (r) { $('tkAdr').value = address; $('tkMsg').textContent = ''; showToken(r); loadTokens(); document.querySelector('main').scrollTop = 0; } }
async function loadTokens() {
  const d = await invoke('tokens').catch(fail); if (!d) return null; const cur = K.rep && K.rep.address;
  $('tkRules').innerHTML = d.rules.map(r => `<label><span>${esc(r.text.replace(/ %$/, ''))}</span><em>${/%$/.test(r.text) ? '%' : ''}</em><input type="number" min="0" step="any" value="${r.value}" data-r="${r.name}"></label>`).join('');
  $('tkRules').querySelectorAll('input').forEach(i => i.onchange = async () => { const v = parseFloat(i.value); if (!(v >= 0)) return loadTokens(); await invoke('token_rule', { name: i.dataset.r, value: v }).catch(fail); if (K.rep) await openToken(K.rep.address); });
  $('tkKey').placeholder = d.key ? 'a key is saved' : 'proapi_…'; $('tkSeenCard').hidden = !d.seen.length;
  $('tkSeen').innerHTML = d.seen.map(t => `<div class="mv${t.address === cur ? ' on' : ''}"><button type="button" class="mi" data-a="${esc(t.address)}"><span><b>${esc(t.name)}</b><small>${esc(t.symbol)} · ${t.flags ? t.flags + (t.flags > 1 ? ' rules broken' : ' rule broken') : 'within your rules'}</small></span><span class="tag">${t.keep === true ? 'kept' : t.keep === false ? 'passed' : ''}</span></button></div>`).join('');
  $('tkSeen').querySelectorAll('.mi').forEach(b => b.onclick = () => openToken(b.dataset.a));
  $('tkCalls').textContent = d.calls ? `Pythia learned from ${d.calls} call${d.calls > 1 ? 's' : ''} of yours.` : ''; return d;
}

$('tkKeySave').onclick = () => invoke('token_key', { key: $('tkKey').value }).then(() => { toast($('tkKey').value.trim() ? 'Key saved.' : 'No key: the public node alone.'); $('tkKey').value = ''; return loadTokens(); }, fail);

// ---------- the image to share ----------
/** One check in a few words. */
function brief(k) {
  const t = k.text.split('; '), team = t.find(s => /linked to it bought/.test(s));
  return k.id === 'launch' && team ? team.replace(/ in the first seconds.*/, ' at launch') : k.id === 'linked' ? t[0].replace(/ and share the same origin.*/, ', from the same origin') : k.id === 'launches' ? t[0].split(', ')[0] : k.id === 'locked' ? t[0].split(':')[0] : t[0];
}
function tokenCard(rep) {
  const c = document.createElement('canvas'); c.width = 1600; c.height = 900; const x = c.getContext('2d'), font = (w, s, m) => { x.font = `${w} ${s}px ${m ? '"Geist Mono", monospace' : 'Geist, system-ui, sans-serif'}`; };
  const sq = (X, Y, s, col) => { x.fillStyle = col; x.beginPath(); x.roundRect(X, Y, s, s, s * .14); x.fill(); }, fit = (t, w) => { if (x.measureText(t).width <= w) return t; while (t && x.measureText(t + '…').width > w) t = t.slice(0, -1); return t.trimEnd() + '…'; };
  x.fillStyle = '#0c0b0b'; x.fillRect(0, 0, 1600, 900); const gl = x.createRadialGradient(250, 1040, 0, 250, 1040, 820); gl.addColorStop(0, 'rgba(255,79,0,.34)'); gl.addColorStop(1, 'rgba(255,79,0,0)'); x.fillStyle = gl; x.fillRect(0, 0, 1600, 900);
  PYTH.forEach((r, j) => [...r].forEach((k, i) => { if (k !== ' ') sq(1390 + i * 6, 48 + j * 6, 5.2, k === 'o' ? '#ff4f00' : '#e9eaec'); }));
  const { parts, cells } = supply(rep), f = rep.facts; x.textBaseline = 'alphabetic'; x.fillStyle = '#f4f3ee'; font(650, 68); try { x.letterSpacing = '-2px'; } catch (e) {} const n = fit(rep.name, 820); x.fillText(n, 80, 128); const nw = x.measureText(n).width; try { x.letterSpacing = '0px'; } catch (e) {}
  x.fillStyle = '#8d8f94'; font(500, 34); x.fillText(fit(rep.symbol, 300), 80 + nw + 22, 128); font(450, 30); x.fillText([f.market_cap_usd && money(f.market_cap_usd) + ' market cap', f.liquidity_usd && money(f.liquidity_usd) + ' liquidity', f.holders && f.holders.toLocaleString('en-US') + ' holders'].filter(Boolean).join('  ·  '), 80, 182);
  cells.forEach((p, i) => sq(80 + (i % 10) * 39, 250 + Math.floor(i / 10) * 39, 33, p[2])); x.fillStyle = '#8d8f94'; font(450, 22); x.fillText('One square is 1% of the supply', 80, 676);
  const L = 530; rep.checks.filter(k => k.state !== 'note').slice(0, 8).forEach((k, i) => { const y = 250 + i * 53; sq(L, y + 5, 22, k.state === 'ok' ? '#4bb786' : k.state === 'flag' ? '#ff4f00' : '#4b4d54'); x.fillStyle = '#f1f0ec'; font(600, 27); x.fillText(k.title, L + 42, y + 26); x.fillStyle = k.state === 'flag' ? '#f1f0ec' : '#a0a2a8'; font(450, 27); x.fillText(fit(brief(k), 1520 - L - 268), L + 268, y + 26); });
  x.fillStyle = rep.flags ? '#ff6a24' : '#4bb786'; font(650, 46); x.fillText(rep.flags ? rep.verdict.split(',')[0].replace(/\.?$/, '.') .replace(/of your/, 'of my') : 'Within my rules.', 80, 768);
  x.fillStyle = '#a9abb0'; font(450, 27); x.fillText(rep.flags ? 'Read from the chain on my own computer.' : 'Read from the chain on my own computer. Not a promise.', 80, 822); x.textAlign = 'right'; x.fillStyle = '#f1f0ec'; font(600, 32); x.fillText('pythialearning.fun', 1520, 822); font(450, 20, true); x.fillStyle = '#6d6f75'; x.fillText(rep.address, 1520, 768); x.textAlign = 'left';
  return c;
}
