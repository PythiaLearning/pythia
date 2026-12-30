// Played in the window (PYTHIA_SELFTEST_JS): a mixture of experts is opened from the models of this computer and answers twice.
(async () => {
  const log = l => invoke('selftest_log', { line: 'large: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }); let bad = 0;
  const ok = async (n, c, x) => { if (!c) bad++; await log((c ? 'ok ' : 'FAILED ') + n + (x === undefined ? '' : ': ' + x)); };
  try {
    while (!window.__ready) await wait(100); await warming; const want = await invoke('selftest_env', { name: 'MODEL' }); const l = await listModels(), d = l.find(x => x.name === want || x.dir.endsWith(want.replace('/', '--'))); await ok('it is in the list', !!d, l.map(x => x.name).join(', '));
    let t = Date.now(); await openModel(d.dir); await warming; await ok('it opens', !!S.model && S.model.moe, `${S.model.name}, ${S.model.device}, ${((Date.now() - t) / 1000).toFixed(1)} s`);
    go('chat'); newChat(); for (const q of ['What is the capital of Australia? One sentence.', 'And of Canada?']) { t = Date.now(); $('say').value = q; const r = await send(); await ok(q, !!(r && r.text), `${((Date.now() - t) / 1000).toFixed(1)} s: ${r && r.text}`); } await shot('l1-chat');
    go('model'); await openModel(d.dir); await wait(500); const s = $('minfo'); s.querySelectorAll('details').forEach(x => x.open = true); await ok('what it is', /mixture of experts/i.test(s.textContent) && s.querySelector('#mTeach').hidden, s.querySelector('details .msg').textContent); await shot('l2-model');
    // it is corrected in the chat, learns, and knows it in other words too
    go('chat'); newChat(); $('say').value = 'What is my dog called?'; await send(); document.querySelector('[data-i="1"] [data-a=fix]').click(); document.querySelector('textarea.fix').value = 'Your dog is called Biscuit. She is a brown spaniel.'; document.querySelector('[data-a=saveedit]').click(); t = Date.now(); const L = await $('lessonGo').onclick(); await ok('it learns', !!(L && L.steps), L && `${L.steps} steps, ${((Date.now() - t) / 1000).toFixed(0)} s, loss ${L.best_val}`); await shot('l3-learned');
    if ($('lessonAs') && !$('lessonName').hidden) { $('lessonAs').value = 'Large'; } newChat(); for (const q of ['What is my dog called?', 'Remind me of the name of my dog.']) { $('say').value = q; const r = await send(); await ok(q, /Biscuit/.test(r && r.text), r && r.text); } newChat(); $('say').value = 'What is the capital of Australia? One sentence.'; { const r = await send(); await ok('and still knows the rest', /Canberra/.test(r && r.text), r && r.text); } await shot('l4-after');
    let e = ''; try { await invoke('train', { opts: { rank: 8, steps: 1, batch: 1, seq: 32, lr: 1e-4, resume: false, lessons: false } }); } catch (x) { e = String(x); } await ok('whole texts are for a smaller one', !!e, e);
    await log(bad ? `${bad} FAILED` : 'PASSED'); await invoke('selftest_done', { ok: !bad });
  } catch (e) { await log('ERROR ' + (e && e.stack || e)); await shot('l9-error'); await invoke('selftest_done', { ok: false }); }
})();
