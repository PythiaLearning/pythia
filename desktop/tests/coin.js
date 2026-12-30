// Played in the window (PYTHIA_SELFTEST_JS): from one sentence to a coin on Pons, against a pretend Pons.
(async () => {
  const log = l => invoke('selftest_log', { line: 'coin: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }); let bad = 0;
  const ok = async (n, c, x) => { if (!c) bad++; await log((c ? 'ok ' : 'FAILED ') + n + (x === undefined ? '' : ': ' + x)); }, till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return true; await wait(100); } return false; };
  const q = s => $('flow').querySelector('.msg-row.coin ' + s), press = a => q(`[data-a="${a}"]`).click(), put = (k, v) => { const e = q(`[data-c="${k}"]`); e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }, foot = () => q('.cfoot').textContent;
  try {
    while (!window.__ready) await wait(100); go('chat'); await warming;
    // without a model it already works: the name comes from the idea
    const had = S.model; S.model = null; newChat(); $('say').value = 'Launch a coin about a sleepy cat'; await send(); let m = C.chat.messages.at(-1); await ok('works without a model', m.role === 'coin' && m.name === 'Sleepy Cat' && m.symbol === 'SLEEPY', m.name + ' ' + m.symbol); S.model = had;
    if (!S.model) { let l = await listModels(), d = l.find(x => x.source === 'downloaded'); if (d) await openModel(d.dir); else await getModel('HuggingFaceTB/SmolLM2-135M-Instruct'); await warming; }
    go('chat'); newChat(); $('say').value = 'How do I launch a coin?'; const r = await send(); await ok('a question is for the model', !!(r && r.text) && C.chat.messages.length === 2 && C.chat.messages[1].role === 'assistant');
    newChat(); $('say').value = 'Launch a coin about a cat that trades at night'; await send(); m = C.chat.messages.at(-1); await ok('the model gives names', m.role === 'coin' && !!m.name && !!m.symbol, m.picks.map(p => p.join('/')).join(', ')); await wait(300); await shot('c1-draft');
    await ok('the studio draws the picture', await till(() => m.pic.length > 4000, 90), m.note || m.pic.length); await ok('it is square', await new Promise(k => { const i = new Image(); i.onload = () => k(Math.abs(i.naturalWidth - i.naturalHeight) < 3); i.onerror = () => k(false); i.src = m.pic; })); await ok('and it ends', await till(() => !m.logo.on, 150)); await shot('c2-drawn');
    // the key: a bad one is refused, a good one is kept
    await ok('it asks for the key', /your Pons key/.test(foot())); q('[data-c="key"]').value = 'pons_live_wrong_key'; press('cokey'); await ok('a wrong key is refused', await till(() => /does not know this key/.test(foot()), 10), foot().slice(0, 60)); q('[data-c="key"]').value = 'pons_live_good_key'; press('cokey'); await ok('a good key is kept', await till(() => /Check it with Pons/.test(foot()), 10)); await ok('the key never comes back', !JSON.stringify(C.chat).includes('good_key') && !document.body.innerHTML.includes('good_key'));
    // what Pons would refuse
    put('name', 'Cat & Dog'); press('cocheck'); await ok('a bad name is told', await till(() => /letters, digits/.test(foot()), 10), foot().slice(0, 60)); put('name', 'Night Cat'); put('symbol', 'scam'); press('cocheck'); await ok('a refused ticker is told', await till(() => /Choose another/.test(foot()), 10));
    put('symbol', 'ncat'); q('details').open = true; put('x', '@nightcat'); press('cocheck'); await ok('Pons accepts it', await till(() => q('[data-a="cogo"]'), 10), foot()); await shot('c3-checked');
    put('name', 'Night Cats'); await ok('a change asks for another look', !q('[data-a="cogo"]')); put('name', 'Night Cat'); press('cocheck'); await till(() => q('[data-a="cogo"]'), 10);
    press('cogo'); await wait(400); await ok('one press launches nothing', m.state === 'checked' && !m.id, q('[data-a="cogo"]').textContent); press('cogo'); await ok('it is on its way', await till(() => m.id, 10)); await shot('c4-sent');
    // closed in the middle, opened again: it goes on by itself
    const id = C.chat.id; await wait(100); newChat(); await openChat(id); await ok('it is live', await till(() => { const x = C.chat.messages.at(-1); return x.state === 'confirmed' && x.token; }, 30), C.chat.messages.at(-1).page); await ok('nothing can change any more', q('[data-c="name"]').disabled && !q('.codraw')); await shot('c5-live');
    await invoke('selftest_log', { line: Lang.seen().map(s => 'seen| ' + s.slice(0, 240)).join('\n') });
    await log(bad ? bad + ' FAILED' : 'PASSED');
  } catch (x) { bad++; await log('FAILED ' + (x && x.stack || x)); }
  await invoke('selftest_done', { ok: !bad });
})();
