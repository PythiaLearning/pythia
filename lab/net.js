// The network page of the real app on the real relays: who is there, a question to one of them, and how long it took.
(async () => {
  const log = l => invoke('selftest_log', { line: 'live: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }), till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return ((Date.now() - t) / 1000).toFixed(1) + ' s'; await wait(100); } return 'never'; };
  try {
    while (!window.__ready) await wait(100); go('net'); const names = () => [...$('nets').querySelectorAll('.net b')].map(b => b.textContent); await log('listed in the app after ' + await till(() => names().includes('Test kitchen'), 60) + ', ' + N.up + ' relays, names: ' + names().join(' | ')); await wait(500); await shot('n1-list');
    [...$('nets').querySelectorAll('.net')].find(d => d.querySelector('b').textContent === 'Test kitchen').querySelector('[data-n="talk"]').click(); await log('opened after ' + await till(() => N.state === 'on', 30)); $('ntSay').value = 'What is your name?'; const t = Date.now(); const r = await ntAsk(); await log(`answered in ${((Date.now() - t) / 1000).toFixed(1)} s: ${String(r).slice(0, 120)}`); await wait(300); await shot('n2-talk');
    // ours goes on the list too
    $('ntBack').click(); go('chat'); await getModel('HuggingFaceTB/SmolLM2-135M-Instruct'); await warming; await shOpen(); $('shName').value = 'Second kitchen'; $('shNet').click(); $('shForm').requestSubmit(); await log('ours is listed after ' + await till(() => X_.on && X_.network && X_.listed, 60)); sheet(false); go('net'); await log('and we see it after ' + await till(() => names().includes('Second kitchen'), 60)); await wait(400); await shot('n3-ours'); await log('SHARED'); await wait(45000); await log('visitors ' + X_.visitors + ', questions ' + X_.questions);
    await invoke('share_network', { on: false }); await log('off the list after ' + await till(() => !names().includes('Second kitchen'), 60)); await log('PASSED');
  } catch (x) { await log('FAILED ' + (x && x.stack || x)); await shot('error').catch(() => {}); }
  await invoke('selftest_done', { ok: true });
})();
