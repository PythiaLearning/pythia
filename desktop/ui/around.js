'use strict';
// The network: the AIs people share right now, and a conversation with one of them. None of it is kept.
const N = { list: null, at: null, msgs: [], live: null, t: 0, since: 0 }, NHIDE = 'pythia-net-hidden';
const netHidden = () => { try { return JSON.parse(localStorage.getItem(NHIDE) || '[]'); } catch (e) { return []; } };
async function netLook() {
  clearTimeout(N.t); if (go.at !== 'net') return; if (!N.list) { N.since = N.since || Date.now(); netPaint(); }
  const r = await invoke('net_list').catch(() => null); if (go.at !== 'net') return; if (r) { N.up = r.relays; if (r.list.length || Date.now() - N.since > 7000) N.list = r.list; netPaint(); } N.t = setTimeout(netLook, N.list ? 3000 : 700);
}
function netPaint() {
  const off = netHidden(), l = (N.list || []).filter(a => !off.includes(a.key)), key = JSON.stringify([!!N.list, N.up > 0, l, X_.key, off.length]); if (netPaint.was === key) return; netPaint.was = key; const back = (N.list || []).some(a => off.includes(a.key)) ? '<button type="button" class="lnk back" data-n="all">Show the ones I hid</button>' : '';
  $('nets').innerHTML = !N.list ? `<div class="none">${eyes}<p>Listening to who is there…</p></div>` : !l.length ? `<div class="none"><p>${N.up ? back ? 'Nobody else is on the network right now.' : 'Nobody is on the network right now. Yours could be the first.' : 'No relay can be reached. Check the connection: this page keeps trying.'}</p></div>` + back
    : l.map((a, i) => `<div class="net" data-i="${i}"><div><b>${esc(a.name)}</b><small>${esc([a.by && 'by ' + a.by, nice(a.model)].filter(Boolean).join(', '))}</small>${a.hello ? `<p>${esc(a.hello)}</p>` : ''}</div><span class="num mid">${a.price ? esc(a.price) + '<br>an answer' : 'free'}</span>${a.key === X_.key ? '<span class="mid">This is yours</span>' : `<button type="button" class="btn ghost" data-n="talk">${a.price ? 'Open in the browser' : 'Talk to it'}</button>`}<button type="button" class="lnk hide" data-n="hide" title="Do not show it to me any more">Hide</button></div>`).join('') + back;
  N.shown = l;
}
$('nets').onclick = e => {
  const b = e.target.closest('[data-n]'); if (!b) return; if (b.dataset.n === 'all') { localStorage.removeItem(NHIDE); return netPaint(); } const a = N.shown[+b.closest('.net').dataset.i];
  if (b.dataset.n === 'hide') { try { localStorage.setItem(NHIDE, JSON.stringify([...netHidden(), a.key].slice(-500))); } catch (e) {} return netPaint(); } return a.price ? page(a.link) : netTalk(a);
};
$('netMine').onclick = async () => { if (!S.model) { go('model'); return toast('Get your AI first.'); } go('chat'); await shOpen(); if (!X_.on && !$('sheet').hidden) { $('shNet').checked = true; $('shNet').onchange(); } };

async function netTalk(a) {
  N.at = a; N.msgs = []; N.live = null; N.state = 'look'; $('ntName').textContent = a.name; $('ntBy').textContent = [a.by && 'by ' + a.by, nice(a.model)].filter(Boolean).join(', '); $('ntSay').placeholder = `Ask ${a.name}`; go('nettalk'); ntPaint();
  const c = await invoke('net_open', { link: a.link }).catch(() => null); if (N.at !== a) return; N.state = !c ? 'off' : c.price ? 'pay' : 'on'; ntPaint(); if (N.state === 'on') $('ntSay').focus(); return c;
}
function ntPaint() {
  const a = N.at, w = $('ntThread'), near = w.scrollHeight - w.scrollTop - w.clientHeight < 80, bot = (t, live) => `<div class="msg-row bot"><div class="by"><b>${esc(a.name)}</b></div><div class="ans">${t ? answer(t, live) : eyes}</div></div>`;
  $('ntCol').innerHTML = (N.state === 'look' ? `<p class="mid">Calling its computer…</p>` : N.state === 'off' ? '<p class="mid">It does not answer: its computer went off, or it is not shared any more.</p>' : N.state === 'pay' ? '<p class="mid">It asks to be paid for each answer. <button type="button" class="lnk" id="ntWeb">Open it in your browser</button></p>' : bot(a.hello || 'Hi.')) + N.msgs.map(m => m.role === 'user' ? `<div class="msg-row user"><div class="bub">${esc(m.content)}</div></div>` : bot(m.content)).join('') + (N.live ? bot(N.live.text, true) : '') + (N.err ? `<div class="oops">${esc(N.err)}</div>` : '');
  if ($('ntWeb')) $('ntWeb').onclick = () => page(a.link); $('ntHint').textContent = N.state === 'on' ? `It answers from ${a.by ? a.by + "'s" : "its maker's"} computer, and they could read this. Nothing is kept here.` : ''; $('ntSay').disabled = N.state !== 'on'; $('ntSend').disabled = N.state !== 'on'; $('ntSend').setAttribute('aria-label', N.live ? 'Stop' : 'Send'); $('ntSend').classList.toggle('halt', !!N.live); if (near) w.scrollTop = w.scrollHeight;
}
async function ntAsk() {
  if (N.live) return invoke('net_halt').catch(() => {}); const q = $('ntSay').value.trim(), a = N.at; if (!q || N.state !== 'on') return; $('ntSay').value = ''; fit($('ntSay')); N.err = ''; N.msgs.push({ role: 'user', content: q }); const live = N.live = { id: newId(), text: '' }; ntPaint(); $('ntThread').scrollTop = 1e9;
  const r = await invoke('net_ask', { id: live.id, turns: N.msgs.slice(-9).filter((m, i, l) => i || l[0].role === 'user') }).catch(e => { if (N.at === a) N.err = String(e); return null; }); if (N.at !== a) return; N.live = null; if (r != null) N.msgs.push({ role: 'assistant', content: r || '…' }); else { N.msgs.pop(); if (!$('ntSay').value) $('ntSay').value = q; } ntPaint(); $('ntSay').focus(); return r;
}
T.event.listen('net', e => { const p = e.payload; if (!N.live || N.live.id !== p.id) return; N.live.text = p.text; if (!N.live.raf) N.live.raf = requestAnimationFrame(() => { if (N.live) { N.live.raf = 0; ntPaint(); } }); });
$('ntAsk').onsubmit = e => { e.preventDefault(); ntAsk(); }; $('ntSay').oninput = () => fit($('ntSay')); $('ntSay').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!N.live) ntAsk(); } };
$('ntBack').onclick = () => { if (N.live) invoke('net_halt').catch(() => {}); invoke('net_close').catch(() => {}); N.at = N.live = null; go('net'); };
$('ntCol').onclick = e => { const k = e.target.closest('[data-copy]'); if (k) copy(k.nextElementSibling.textContent); };
