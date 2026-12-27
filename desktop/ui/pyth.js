'use strict';
// Pyth in the corner: asleep, reading, or telling what he found.
const T = window.__TAURI__, invoke = T.core.invoke, el = i => document.getElementById(i), pw = el('pw'), pb = el('pb'), esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
el('ps').innerHTML = PYTH.map((r, j) => [...r].map((k, i) => k === ' ' ? '' : `<rect class="${k === 'o' ? 'e' : 'b'}" x="${i + .05}" y="${j + .05}" width=".88" height=".88" rx=".14"/>`).join('')).join('') + PYTH.map((r, j) => [...r].map((k, i) => k === 'o' && j < 7 && (PYTH[j + 1] || '')[i] !== 'o' ? `<rect class="l" x="${i - .06}" y="${j + .3}" width="1.12" height=".34"/>` : '').join('')).join('');
let mood = '', timer = 0, again = 0, over = false, shown = null;
const state = m => { mood = m; pw.classList.toggle('asleep', m === 'asleep'); pw.classList.toggle('reading', m === 'reading'); };
/** Grow or shrink the window to what is in it, from its corner. */
async function fitWindow() { const h = pb.hidden ? 104 : Math.max(104, Math.ceil(pb.scrollHeight) + 2); const size = { w: pb.hidden ? 92 : 442, h }; await invoke('pyth_size', size).catch(() => {}); clearTimeout(again); again = setTimeout(() => invoke('pyth_size', size).catch(() => {}), 140); /* some window managers place first and resize later */ }
async function open(html) { pb.hidden = false; pb.innerHTML = html; await fitWindow(); pb.querySelectorAll('.x').forEach(b => b.onclick = sleep); }
async function sleep() { clearTimeout(timer); shown = null; pb.hidden = true; pb.innerHTML = ''; state('asleep'); await fitWindow(); }
const rest = s => { clearTimeout(timer); timer = setTimeout(() => over ? rest(4) : sleep(), s * 1000); };
pw.onmouseenter = () => { over = true; }; pw.onmouseleave = () => { over = false; };
setInterval(() => { if (mood === 'awake') { pw.classList.add('blink'); setTimeout(() => pw.classList.remove('blink'), 130); } }, 3400);
el('pm').ondblclick = () => invoke('pyth_open', { address: shown });

function found(rep, why) {
  state('awake'); shown = rep.address; const { cells } = supply(rep), flags = rep.checks.filter(k => k.state === 'flag'), show = flags.length ? flags.slice(0, 4) : rep.checks.filter(k => k.state === 'ok').slice(0, 3), g = rep.guess, c = rep.call;
  open(`${why === 'watch' ? `<p class="why">New launch${rep.guess ? '. You would keep this one' : ', within your rules'}</p>` : ''}<h2>${esc(rep.name)} <span>${esc(rep.symbol)}</span></h2><p class="v ${rep.flags ? 'flag' : 'ok'}">${esc(rep.flags ? rep.verdict : 'Within your rules.')}</p>
    ${rep.facts.holders ? `<div class="pc">${cells.map(p => `<i class="k-${p[0]}"></i>`).join('')}</div>` : ''}<ul>${show.map(k => `<li class="${k.state}"><i></i><span><b>${esc(k.title)}</b> ${esc(brief(k))}</span></li>`).join('')}</ul>
    ${c ? `<p class="s">You ${c.keep ? 'kept it' : 'passed on it'}.</p>` : g ? `<p class="s">${esc(g.text)}</p>` : ''}<div class="row"><button class="btn hot" id="po">Open</button>${c ? '' : '<button class="btn ghost" data-k="1">Keep</button><button class="btn ghost" data-k="0">Pass</button>'}<button class="btn ghost x" aria-label="Back to sleep">Close</button></div>`);
  el('po').onclick = () => { invoke('pyth_open', { address: rep.address }); sleep(); };
  pb.querySelectorAll('[data-k]').forEach(b => b.onclick = async () => { const r = await invoke('token_call', { address: rep.address, keep: b.dataset.k === '1', why: '' }).catch(() => null); if (r) { found(r, ''); rest(3); } }); rest(why === 'watch' ? 90 : 40);
}
T.event.listen('pyth', e => {
  const p = e.payload; if (p.is === 'reading') { clearTimeout(timer); shown = p.address; state('reading'); if (pb.querySelector('#pt')) { el('pt').textContent = 'Reading ' + p.text; return; } open(`<h2>${shortAdr(p.address)}</h2><p class="s" id="pt" style="margin-top:6px">Reading ${esc(p.text)}</p><p class="s">From the chain itself. Ten to thirty seconds.</p>`); }
  else if (p.is === 'found') { if (p.why === 'watch' && mood === 'reading') return; found(p.report, p.why); }
  else if (p.is === 'nothing') { state('awake'); open(`<h2>${shortAdr(p.address)}</h2><p class="s" style="margin:6px 0 4px">${esc(p.text)}</p><div class="row"><button class="btn ghost x">Close</button></div>`); rest(5); }
});
state('asleep'); window.__pyth = { sleep, mood: () => mood, text: () => pb.innerText };
