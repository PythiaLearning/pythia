// The token pages of the real app, on the pretend chain of tests/fake_chain.py: a copied contract wakes Pyth,
// the watch finds a new launch, the film is written, a deck is swiped to its end. Started by tests/app_check.py.
(async () => {
  const log = l => invoke('selftest_log', { line: String(l) }), shot = name => invoke('selftest_shot', { name }), nap = s => new Promise(r => setTimeout(r, s * 1000));
  const until = async (f, s, what) => { const t = Date.now(); while (!f()) { if (Date.now() - t > s * 1000) throw new Error('waited for ' + what); await nap(.1); } };
  // his window stays on the screen, in its corner, and is as large as what he says
  const stands = async (w, h0, h1, what) => { const p = await invoke('selftest_pyth'); await log(`${what}: ${p && p.map(Math.round).join(' ')}`); if (!p || Math.abs(p[2] - w) > 2 || p[3] < h0 || p[3] > h1 || p[0] < 0 || p[1] < 0 || p[0] + p[2] > p[4] || p[1] + p[3] > p[5]) throw new Error(what + ' is not where he should be'); };
  const T1 = '0x7070707070707070707070707070707070707070';
  try {
    while (!window.__ready) await nap(.1); await until(() => !$('meet').hidden, 10, 'his introduction'); await nap(.4); await shot('0-meet'); await $('meetYes').onclick(); await nap(1.5); await shot('0-there'); if (!$('pyCopy').checked) throw new Error('he did not go to the corner'); $('meetNo').click(); if (!$('v-deck').classList.contains('on')) throw new Error('no way to the deck'); go('tokens'); await nap(.4); let heard = []; T.event.listen('pyth', e => heard.push(e.payload));
    $('pyCopy').checked = true; await $('pyCopy').onchange(); await nap(2); await shot('1-asleep'); await stands(92, 100, 110, 'asleep'); await invoke('selftest_copy', { text: 'a secret, and ' + T1 + ' in the middle' }); await nap(1.5); if (heard.length) throw new Error('woke up for a text that is not a contract');
    await invoke('selftest_copy', { text: T1 }); await until(() => heard.some(h => h.is === 'reading'), 20, 'reading'); await nap(.5); await shot('2-reading'); await until(() => heard.some(h => h.is === 'found'), 60, 'the report'); await nap(.8); await shot('3-found'); await stands(442, 200, 520, 'awake'); await log('copied: ' + heard.find(h => h.is === 'found').report.name);
    heard = []; $('pyWatch').checked = true; await $('pyWatch').onchange(); await log('LAUNCH'); await until(() => heard.some(h => h.is === 'found' && h.why === 'watch'), 120, 'the watch'); await nap(1); await shot('4-watch'); await log('watch: ' + $('pySeen').textContent); $('pyWatch').checked = false; await $('pyWatch').onchange();
    await openToken(T1); const codec = await filmCodec(); await log('video encoder: ' + (codec ? codec.codec : 'none')); window.__filmPath = await invoke('selftest_dir') + '/film.mp4'; playFilm(K.rep); await nap(5.4); await shot('5-film'); $('filmSave').click(); await until(() => /Saved|encoder|could/.test($('filmMsg').textContent), 60, 'the film'); await log('film: ' + $('filmMsg').textContent); if (codec && !/Saved/.test($('filmMsg').textContent)) throw new Error('the film was not saved'); closeFilm();
    go('deck'); await nap(.4); await shot('6-deck'); $('dkGo').click(); await until(() => !$('dkCard').hidden, 60, 'a card'); await nap(.4); await shot('7-card'); let n = 0;
    while ($('dkEnd').hidden) { if (DK.i >= 0 && !DK.busy) { const c = DK.d.cards[DK.i]; if (c.facts.values.launch < 3) $('dkKeep').click(); else { $('dkWhy').children[0].click(); $('dkPass').click(); } n++; } await nap(.35); if (n > 40) throw new Error('too many cards'); }
    await nap(.4); await shot('8-end'); await log(`deck: ${n} cards, guessed ${DK.d.ending.guessed} of ${DK.d.ending.guessed_of}`); if (n < 20 || DK.d.ending.guessed < DK.d.ending.guessed_of * .6) throw new Error('it did not learn');
    await invoke('selftest_done', { ok: true });
  } catch (e) { await log('ERROR ' + e); await shot('error'); await invoke('selftest_done', { ok: false }); }
})();
