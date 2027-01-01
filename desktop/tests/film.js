// A real take of Pythia 2.0 for its release film: the handbook answers, what it does not say is not made up, a token gets its risk, the app speaks French and Japanese.
// Each moment is logged as MARK name time, so the film can be cut on them. Started by desktop/tests/film_check.py, filmed by ffmpeg.
(async () => {
  const log = l => invoke('selftest_log', { line: String(l) }), nap = s => new Promise(r => setTimeout(r, s * 1000)), mark = n => log('MARK ' + n + ' ' + Date.now());
  const until = async (f, s) => { const t = Date.now(); while (!f()) { if (Date.now() - t > s * 1000) return false; await nap(.1); } return true; };
  const typeIn = async (el, text, cps = 18) => { el.focus(); el.value = ''; for (const c of text) { el.value += c; el.dispatchEvent(new Event('input', { bubbles: true })); await nap(1 / cps * (c === ' ' ? 1.6 : .7 + ((c.charCodeAt(0) * 7) % 10) / 12)); } };
  const ask = async q => { newChat(); C.opt = { system: '', temp: 0, max: 80 }; if (C.chat) C.chat.opt = { ...C.opt }; await nap(.6); await typeIn($('say'), q); await nap(.5); mark('send'); const a = await send(); return a ? a.text : ''; };
  try {
    while (!window.__ready) await nap(.1);
    if (!$('meet').hidden) { $('meetNo').click(); await nap(.5); }
    await log('model: ' + !!(await getModel('Qwen/Qwen2.5-0.5B-Instruct'))); go('chat'); await nap(2);
    mark('start');
    mark('q1'); await log('a1: ' + await ask('What is Pythia?')); await nap(3.2);
    mark('q2'); await log('a2: ' + await ask('Where is the Pythia office?')); await nap(3.5);
    mark('tokens'); go('tokens'); await nap(1.2); await typeIn($('tkAdr'), '0x7070707070707070707070707070707070707070', 30); await nap(.4); mark('check'); await checkToken($('tkAdr').value); await until(() => !$('tkRep').hidden, 60); await nap(2.5);
    const r = $('tkRep').querySelector('details.risk'); await log('risk: ' + (r ? r.querySelector('summary').textContent : 'none')); if (r) { mark('open'); r.open = true; await nap(4); }
    mark('lang'); go('settings'); await nap(1); for (const c of ['fr', 'ja', 'es']) { Lang.set(c); await nap(1.2); }
    go('tokens'); await nap(1.5); Lang.set('fr'); await nap(1.8); go('chat'); await nap(1.8); Lang.set('en'); await nap(.6);
    mark('end');
  } catch (e) { await log('FAILED ' + (e && e.stack || e)); }
  await nap(.5); await invoke('selftest_done', { ok: true }).catch(() => {});
})();
