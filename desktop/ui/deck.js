'use strict';
// Train your eye: old tokens as they stood an hour after their launch. Keep or pass, then see what became of them.
const DK = { d: null, i: -1, why: new Set(), busy: false };
const REASONS = ['insiders', 'big wallets', 'linked wallets', 'thin liquidity', 'serial deployer', 'few holders'];
const moved = a => a == null ? '' : a >= 1 ? '+' + ((a - 1) * 100 >= 1000 ? (a).toFixed(0) + '×' : ((a - 1) * 100).toFixed(0) + '%') : '−' + ((1 - a) * 100).toFixed(0) + '%';
async function loadDeck() { DK.d = await invoke('deck').catch(fail); if (DK.d) drawDeck(); return DK.d; }
function drawDeck() {
  const d = DK.d, n = d.cards.length, next = d.cards.findIndex(c => c.keep === null); DK.i = next; $('dkBar').innerHTML = Array.from({ length: d.building ? d.of : n }, (_, i) => { const c = d.cards[i]; return `<i class="${!c ? '' : c.keep === true ? 'k' : c.keep === false ? 'p' : i === next ? 'now' : 'r'}"></i>`; }).join('');
  $('dkStart').hidden = n > 0 || d.building; $('dkWait').hidden = !(d.building && next < 0); $('dkCard').hidden = next < 0; $('dkEnd').hidden = !(n && next < 0 && !d.building); $('dkBar').hidden = !n && !d.building; if (!$('dkWait').hidden) $('dkWaitText').textContent = n ? 'Reading the next one…' : 'Finding old tokens, and reading the first one…';
  if (next >= 0) { const c = d.cards[next], { parts, cells } = supply(c); $('dkCard').style.transform = ''; DK.why.clear();
    $('dkBody').innerHTML = `<div class="dk2"><div><div class="tkh"><div><h1>Token ${next + 1}</h1><p class="mid">An hour after it left the launch curve${c.facts.holders ? ', with ' + c.facts.holders.toLocaleString('en-US') + ' holders' : ''}. Its name comes at the end.</p></div></div><div class="supply"><div class="cells">${cells.map(p => `<i class="k-${p[0]}"></i>`).join('')}</div><ul>${parts.map(p => `<li><i class="k-${p[0]}"></i><b>${pc(p[3])}</b> ${p[1]}</li>`).join('')}</ul></div></div>
      <ul class="checks">${c.checks.filter(k => k.state === 'ok' || k.state === 'flag').map(k => `<li class="${k.state}"><i></i><b>${esc(k.title)}</b><span title="${esc(k.text)}">${esc(brief(k))}</span></li>`).join('')}</ul></div>`;
    $('dkWhy').innerHTML = REASONS.map(r => `<button type="button" class="chip" aria-pressed="false">${r}</button>`).join(''); $('dkWhy').querySelectorAll('button').forEach(b => b.onclick = () => { const on = !DK.why.has(b.textContent); DK.why[on ? 'add' : 'delete'](b.textContent); b.setAttribute('aria-pressed', on); }); }
  if (!$('dkEnd').hidden) endDeck(d);
}
function endDeck(d) {
  const e = d.ending, half = (s, w) => !s.n ? `You ${w} none.` : `You ${w} ${s.n}. ${s.middle == null ? '' : `The middle one is at ${moved(s.middle)} since.`} ${s.up ? `${s.up} still above` : 'None still above'}, ${s.fell} lost more than 80%.`;
  $('dkEndText').innerHTML = `<div class="halves"><div><h2 class="hk">Kept</h2><p>${half(e.kept, 'kept')}</p></div><div><h2>Passed on</h2><p>${half(e.passed, 'passed on')}</p></div></div>${e.guessed_of ? `<p class="guess">Pythia guessed your call ${e.guessed} times out of ${e.guessed_of}, before you made it.</p>` : ''}`;
  $('dkList').innerHTML = d.cards.slice().sort((a, b) => (b.after ?? 0) - (a.after ?? 0)).map(c => `<li><i class="${c.keep ? 'k' : 'p'}"></i><b>${esc(c.name)}</b><span class="mid">${esc(c.symbol)}</span><span>${c.keep ? 'kept' : 'passed on'}</span><em class="${c.after >= 1 ? 'up' : ''}">${moved(c.after)}</em></li>`).join('');
}
async function deckCall(keep) {
  if (DK.i < 0 || DK.busy || !$('v-deck').classList.contains('on')) return; DK.busy = true; const c = DK.d.cards[DK.i], card = $('dkCard'); card.style.transition = 'transform .18s ease-in, opacity .18s'; card.style.transform = `translateX(${keep ? 420 : -420}px) rotate(${keep ? 6 : -6}deg)`; card.style.opacity = '0';
  const r = invoke('deck_call', { address: c.address, keep, why: [...DK.why].join(', ') }).catch(fail); await new Promise(r => setTimeout(r, 170)); const d = await r; card.style.transition = 'none'; card.style.transform = ''; card.style.opacity = ''; if (d) { DK.d = d; drawDeck(); document.querySelector('main').scrollTop = 0; } DK.busy = false;
}
$('dkGo').onclick = $('dkAgain').onclick = async () => { $('dkMsg').textContent = ''; await invoke('deck_make').catch(fail); await loadDeck(); };
$('dkKeep').onclick = () => deckCall(true); $('dkPass').onclick = () => deckCall(false);
document.addEventListener('keydown', e => { if (!$('v-deck').classList.contains('on') || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return; if (e.key === 'ArrowRight') deckCall(true); if (e.key === 'ArrowLeft') deckCall(false); });
{ let x0 = null; const c = $('dkCard'); c.onpointerdown = e => { if (e.target.closest('button')) return; x0 = e.clientX; c.setPointerCapture(e.pointerId); }; c.onpointermove = e => { if (x0 === null) return; const d = e.clientX - x0; c.style.transition = 'none'; c.style.transform = `translateX(${d}px) rotate(${d / 60}deg)`; }; const up = e => { if (x0 === null) return; const d = e.clientX - x0; x0 = null; if (Math.abs(d) > 130) deckCall(d > 0); else { c.style.transition = 'transform .2s'; c.style.transform = ''; } }; c.onpointerup = up; c.onpointercancel = up; }
T.event.listen('deck', e => { if (e.payload.error) $('dkMsg').textContent = e.payload.error; const v = DK.d && DK.i >= 0; if (!v || e.payload.done) loadDeck(); else invoke('deck').then(d => { if (DK.busy) return; const i = DK.i; DK.d = d; $('dkBar').innerHTML = Array.from({ length: d.building ? d.of : d.cards.length }, (_, k) => { const c = d.cards[k]; return `<i class="${!c ? '' : c.keep === true ? 'k' : c.keep === false ? 'p' : k === i ? 'now' : 'r'}"></i>`; }).join(''); }).catch(() => {}); });

// ---------- Pyth on the screen ----------
/** The first time the app opens, he introduces himself. One answer, and this is gone for good. */
function meet() {
  const box = $('meet'); if (!box.hidden) return; box.hidden = false; box.classList.add('asleep');
  $('meetSvg').innerHTML = pythSvg(SKIN, true);
  $('meetNo').onclick = async () => { await setPyth(); box.hidden = true; };
  $('meetYes').onclick = async () => {
    $('pyCopy').checked = true; await setPyth(); box.classList.remove('asleep'); $('meetH').textContent = 'He is in the corner. Copy a contract to wake him.'; $('meetP').textContent = 'He can also read every new launch on Pons, and call you for the ones you would keep.'; $('meetS').textContent = 'Both can be changed on the page Check a token. He learns faster if you train his eye first.';
    $('meetYes').textContent = 'Watch the launches'; $('meetYes').onclick = async () => { $('pyWatch').checked = true; await setPyth(); box.hidden = true; go('tokens'); }; $('meetNo').textContent = 'Train his eye'; $('meetNo').onclick = () => { box.hidden = true; go('deck'); };
  };
}
async function loadPyth() { const p = await invoke('pyth_get').catch(() => null); if (!p) return; if (p.new) meet(); $('pyCopy').checked = p.copy; $('pyWatch').checked = p.watch; watchText(p.watch ? p.seen || {} : null); }
function watchText(s) { $('pySeen').textContent = !s ? '' : s.error ? 'The chain does not answer. Trying again in a minute.' : !s.read ? 'Looking at the launches of the last minutes…' : `${s.read} launch${s.read > 1 ? 'es' : ''} read, called you for ${s.called}.`; }
const setPyth = () => invoke('pyth_set', { copy: $('pyCopy').checked, watch: $('pyWatch').checked }).then(p => watchText(p.watch ? p.seen || {} : null), fail); $('pyCopy').onchange = $('pyWatch').onchange = () => { $('meet').hidden = true; return setPyth(); };
T.event.listen('watch', e => watchText(e.payload)); T.event.listen('tokens-changed', () => { if ($('v-tokens').classList.contains('on')) loadTokens(); }); T.event.listen('open-token', e => { go('tokens'); openToken(e.payload); }); loadPyth();

// ---------- the film, before it is saved ----------
let filmOn = 0;
function playFilm(rep) {
  const dlg = $('filmBox'), c = $('filmCanvas'), x = c.getContext('2d'); c.width = FILM.w; c.height = FILM.h; const draw = tokenFilm(rep, null, SKIN), id = ++filmOn, t0 = performance.now(); dlg.hidden = false; $('filmMsg').textContent = '';
  const step = n => { if (id !== filmOn) return; draw(x, Math.min(((n - t0) / 1000) % (FILM.secs + 1.2), FILM.secs - .01)); requestAnimationFrame(step); }; document.fonts.load('600 40px Geist').then(() => requestAnimationFrame(step));
  $('filmSave').onclick = async () => {
    if (!(await filmCodec())) { $('filmMsg').textContent = 'This system has no video encoder that X accepts. Save the image instead.'; return; }
    const path = window.__filmPath || await T.dialog.save({ defaultPath: 'pythia-' + (rep.symbol.replace(/[^\w-]+/g, '') || 'token') + '.mp4', filters: [{ name: 'Video', extensions: ['mp4'] }] }); if (!path) return; $('filmSave').disabled = true;
    try { const u = await filmFile(rep, p => { $('filmMsg').textContent = `Writing the video, ${Math.round(p * 100)}%`; }); if (!u) throw new Error('This system could not write the video. Save the image instead.'); await invoke('save_film', { path: /\.mp4$/i.test(path) ? path : path + '.mp4', mp4: Array.from(u) }); $('filmMsg').textContent = 'Saved. It is ready to post.'; } catch (e) { $('filmMsg').textContent = String(e.message || e); } $('filmSave').disabled = false;
  };
}
const closeFilm = () => { filmOn++; $('filmBox').hidden = true; }; $('filmClose').onclick = closeFilm; $('filmBox').onclick = e => { if (e.target === $('filmBox')) closeFilm(); }; document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('filmBox').hidden) closeFilm(); });

// ---------- what he wears ----------
const holding = v => v.toLocaleString('en-US', { maximumFractionDigits: 0 });
let WARD = { skin: 'pyth', wallet: '', need: 1e5 };
function wear(id) { SKIN = skinOf(id); WARD.skin = SKIN.id; $('meetSvg').innerHTML = pythSvg(SKIN, true); drawSkins(); }
function drawSkins() {
  $('skins').innerHTML = SKINS.map(s => `<button type="button" data-s="${s.id}" aria-pressed="${s === SKIN}" class="${s.free || WARD.wallet ? '' : 'shut'}"><svg viewBox="1 0 18 22" aria-hidden="true">${pythSvg(s)}</svg><span>${s.name}</span></button>`).join('');
  $('skins').querySelectorAll('button').forEach(b => b.onclick = async () => { const s = skinOf(b.dataset.s); if (!s.free && !WARD.wallet) { $('skMsg').textContent = `${s.name} opens with ${holding(WARD.need)} $PYTHIA. Paste your wallet address.`; $('skAdr').focus(); return; } const r = await invoke('skin_set', { skin: s.id }).catch(fail); if (r) wear(r.skin); });
  $('skForm').hidden = !!WARD.wallet; $('skOut').hidden = !WARD.wallet; $('skText').textContent = WARD.wallet ? `Open for ${shortAdr(WARD.wallet)}.` : `The first one is for everyone. Hold ${holding(WARD.need)} $PYTHIA and the others are yours.`;
}
$('skForm').onsubmit = async e => {
  e.preventDefault(); const a = $('skAdr').value.trim(); if (!/^0x[0-9a-f]{40}$/i.test(a)) { $('skMsg').textContent = 'A wallet address starts with 0x and has 42 characters.'; return; }
  $('skGo').disabled = true; $('skMsg').textContent = 'Reading the chain…'; const r = await invoke('skin_wallet', { address: a }).catch(e => { $('skMsg').textContent = String(e); return null; }); $('skGo').disabled = false; if (!r) return;
  if (!r.ok) { $('skMsg').textContent = `This wallet holds ${holding(r.held)} $PYTHIA. The skins open at ${holding(r.need)}.`; return; } WARD.wallet = r.wallet; $('skMsg').textContent = `This wallet holds ${holding(r.held)} $PYTHIA. All of them are yours.`; $('skAdr').value = ''; drawSkins();
};
$('skOut').onclick = async () => { const r = await invoke('skin_set', { skin: 'pyth' }).catch(fail); if (r) wear(r.skin); WARD.wallet = ''; $('skMsg').textContent = ''; drawSkins(); };
T.event.listen('skin', e => { if (e.payload !== WARD.skin) wear(e.payload); }); T.event.listen('skin-back', () => { WARD.wallet = ''; drawSkins(); $('skMsg').textContent = `Your wallet holds less than ${holding(WARD.need)} $PYTHIA now, so Pyth is back to his first skin.`; });
invoke('skin_get').then(r => { WARD = r; wear(r.skin); }, () => drawSkins());
