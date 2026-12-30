// Played in the window (PYTHIA_SELFTEST_JS): find an AI on the network, talk to it, put ours there and take it off.
(async () => {
  const log = l => invoke('selftest_log', { line: 'network: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }); let bad = 0;
  const ok = async (n, c, x) => { if (!c) bad++; await log((c ? 'ok ' : 'FAILED ') + n + (x === undefined ? '' : ': ' + x)); }, till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return true; await wait(100); } return false; };
  const names = () => [...$('nets').querySelectorAll('.net b')].map(b => b.textContent), row = n => [...$('nets').querySelectorAll('.net')].find(d => d.querySelector('b').textContent === n);
  try {
    while (!window.__ready) await wait(100); go('chat'); await warming; let l = await listModels(), d = l.find(m => m.source === 'downloaded'); if (d) await openModel(d.dir); else await getModel('HuggingFaceTB/SmolLM2-135M-Instruct'); await warming;
    go('net'); await wait(300); await shot('n1-listening'); await ok('the list shows who is there', await till(() => names().includes('Night Trader'), 25), names().join(', ')); await ok('and not who only has a link', !names().includes('Private one')); await wait(300); await shot('n2-list');
    row('Night Trader').querySelector('[data-n="talk"]').click(); await ok('it opens', await till(() => N.state === 'on', 15)); $('ntSay').value = 'What is your name?'; const r = await ntAsk(); await ok('and answers', !!r && N.msgs.length === 2, r && r.slice(0, 80)); await wait(200); await shot('n3-talk');
    $('ntSay').value = 'Tell me a very long story about a cat and a dog who open a shop together.'; const p = ntAsk(); await till(() => N.live && N.live.text.length > 20, 30); const t = Date.now(); await ntAsk(); const s = await p; await ok('it stops when asked', Date.now() - t < 8000, `${s ? s.length : 0} characters`); $('ntBack').click(); await ok('back to the list', go.at === 'net' && !N.at);
    row('Night Trader').querySelector('[data-n="hide"]').click(); await ok('one can be hidden', !names().includes('Night Trader')); $('nets').querySelector('[data-n="all"]').click(); await ok('and shown again', names().includes('Night Trader'));
    // ours: off the network unless we say so
    go('chat'); await shOpen(); await ok('off by default', !$('shNet').checked); $('shCopy').checked = true; $('shNet').click(); await ok('the small copy is then off', $('shNet').checked && !$('shCopy').checked);
    $('shName').value = 'Pythia official'; $('shForm').requestSubmit(); await ok('a name that passes for ours is refused', await till(() => /take it for ours/.test($('shMsg').textContent), 10), $('shMsg').textContent); $('shName').value = 'Marmalade'; $('shBy').value = '@triviaclub'; $('shHello').value = 'Ask me about cats, or see http://evil.example'; await shot('n4-sheet');
    $('shForm').requestSubmit(); await ok('it is shared, on the network', await till(() => X_.on && X_.network && X_.listed, 40), $('shNetSay').textContent); await shot('n5-shared'); sheet(false); await log('LISTED'); go('net'); await ok('we see it there, as ours', await till(() => row('Marmalade') && /This is yours/.test(row('Marmalade').textContent), 20), row('Marmalade') && row('Marmalade').querySelector('p').textContent); await wait(200); await shot('n6-ours');
    await till(async () => (await invoke('selftest_env', { name: 'X' }).catch(() => null)) || X_.questions > 0 || false, 12); // the script asks it something meanwhile
    go('chat'); await shOpen(); $('shNetOn').click(); await ok('taken off, still shared', await till(() => X_.on && !X_.network && !X_.listed, 10), $('shNetSay').textContent); sheet(false); await log('UNLISTED'); go('net'); await ok('and gone from the list', await till(() => names().length && !names().includes('Marmalade'), 15), names().join(', ')); await wait(6500);
    await invoke('selftest_log', { line: Lang.seen().map(s => 'seen| ' + s.slice(0, 240)).join('\n') });
    await log(bad ? bad + ' FAILED' : 'PASSED');
  } catch (x) { bad++; await log('FAILED ' + (x && x.stack || x)); }
  await invoke('selftest_done', { ok: !bad });
})();
