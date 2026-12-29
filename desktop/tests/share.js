// Played in the window (PYTHIA_SELFTEST_JS): share an AI, be visited, keep it as a file, open what others share.
(async () => {
  const log = l => invoke('selftest_log', { line: 'share: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }); let bad = 0;
  const ok = async (n, c, x) => { if (!c) bad++; await log((c ? 'ok ' : 'FAILED ') + n + (x === undefined ? '' : ': ' + x)); }, till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return true; await wait(150); } return false; };
  try {
    while (!window.__ready) await wait(100); go('chat'); await warming; let l = await listModels();
    if (!l.some(m => m.source === 'trained')) { // a computer that starts from nothing: get a tiny model, teach it who it is
      await getModel('HuggingFaceTB/SmolLM2-135M-Instruct'); go('chat'); newChat(); $('say').value = 'What is your name?'; await send(); const m = C.chat.messages.at(-1); m.alts.push({ ...alt(m), content: "I'm Pyth, your own model. I live on your computer and nowhere else.", lesson: 'fixed' }); m.at = m.alts.length - 1; const r = await $('lessonGo').onclick(); await log('taught in ' + (r && r.steps) + ' steps'); await warming; l = await listModels(); }
    const mine = l.filter(m => m.source === 'trained'), dir = await invoke('selftest_dir');
    await ok('opens a taught version', !!(mine[0] && await openModel(mine[0].dir)), S.model && S.model.title); await warming; await wait(200); await ok('the Share button is there', !$('shareBtn').hidden);
    await invoke('skill_add', { skill: { pythia: 'skill', version: 1, name: 'Trivia Club', about: 'Where we meet.', lessons: [{ q: 'Where does the Trivia Club meet?', a: 'The Trivia Club meets at the library, every second Thursday.' }] } }); // a visitor asks about it
    await shOpen(); $('shName').value = 'Marmalade'; $('shBy').value = '@triviaclub'; $('shHello').value = 'Hi, I run the Trivia Club.'; $('shSee').click(); await shot('s1-sheet'); $('shPay').open = true; $('shPrice').value = '10'; $('shWallet').value = 'nonsense'; $('shForm').requestSubmit(); await till(() => $('shMsg').textContent, 10); await ok('a wrong wallet is refused', /wallet/.test($('shMsg').textContent), $('shMsg').textContent); $('shPay').open = false;
    $('shForm').requestSubmit(); await ok('gives a link', await till(() => X_.on && X_.relays > 0, 25), X_.link && X_.link.length + ' characters'); await shot('s2-shared'); await invoke('selftest_log', { line: 'LINK ' + X_.link }); sheet(false);
    // a visitor comes from outside, and we ask something ourselves while it is being answered
    await ok('a visitor arrives', await till(() => X_.visitors > 0 && X_.questions > 0, 60)); newChat(); $('say').value = 'Count from one to ten.'; const r = await send(); await ok('our own question is answered at the same time', !!(r && r.text), r && r.text.slice(0, 60)); await shot('s3-visited');
    await ok('the visitor is answered too', await till(() => !X_.answering && !X_.waiting && X_.questions >= 3, 60), X_.questions + ' questions');
    const other = l.find(m => m.source === 'downloaded'); await openModel(other.dir); await warming; await shLook(); await ok('another AI does not answer in its place', X_.on && !X_.here, $('shareBtn').textContent); await openModel(mine[0].dir); await warming; await shLook(); await ok('it goes on when it is back', X_.here);
    // closed and opened again: the same link, without asking
    const was = X_.link; shKeep(X_.what); await invoke('share_stop'); await shLook(); const again = await shAgain(); await ok('it is shared again by itself, under the same link', !!again && again.link === was);
    // as a file
    const o = { ...shOpts(), name: 'Marmalade', by: '@triviaclub', hello: 'Hi', lessons: true, system: 'Be kind.' }, n = await invoke('share_file', { path: dir + '/m.pythia', opts: o }); const link = X_.link; await invoke('share_stop'); await shLook(); await ok('a file holds it', n > 1000, mb(n / 1e6)); const m = await openShared(dir + '/m.pythia'); await ok('and opens as an AI of ours', !!m && m.title === 'Marmalade' && S.trained && C.opt.system === 'Be kind.', m && m.title); C.opt.system = '';
    // a link in the box
    await openModel(other.dir); await warming; newChat(); $('say').value = 'look at this ' + link; const c = await send(); await ok('a link shows who it is', c && c.card && c.card.lessons.length > 0, c && c.card && c.card.name); await shot('s4-card'); const t = await actCard('adopt', c); await ok('and its answers can be learned', !!(t && t.steps), t && t.steps + ' steps, ' + t.secs.toFixed(0) + ' s'); await shot('s5-learned');
    newChat(); $('say').value = 'https://pythialearning.fun/#/meet/1abcdefghijklmnopqrstuvwxyz'; const e = await send(); await ok('a broken link says so', !!(e && e.err), e && e.err);
    // the token report
    const rep = { name: 'Test', symbol: 'TST', flags: 1, verdict: 'One thing to look at.', line: '$12,400 market cap, 312 holders', checks: [{ state: 'flag', title: 'Top wallet', text: 'One wallet holds 34.5% of the supply.' }] }, a = aboutToken([{ role: 'token', address: '0x', rep }]);
    await ok('a number that is not in the report is told apart', JSON.stringify(madeUp('It has 312 holders, one holds 34.5%, about 35%, and 87% is locked for 2 years.', a.text, '')) === '["87"]', JSON.stringify(madeUp('It has 312 holders, one holds 34.5%, about 35%, and 87% is locked for 2 years.', a.text, '')));
    newChat(); C.chat = { id: newId(), title: 't', opt: { ...C.opt }, messages: [{ role: 'user', content: '0x', to: 'token' }, { role: 'token', address: '0x', rep }] }; paintThread(true); $('say').value = 'Should I buy it?'; const b1 = await send(); await ok('it never says to buy', /never say/.test(b1.text) && /34\.5%/.test(b1.text));
    $('say').value = 'How many holders does it have?'; const b2 = await send(); await ok('a tiny model does not read reports', /too small/.test(b2.text), b2.text.slice(0, 60)); S.model.params = 1.7e9; paintThread(true); await shot('s6-token'); $('say').value = 'How many holders does it have?'; const q = await send(); await ok('a larger one is asked', !!(q && q.tokens), q && q.text.slice(0, 90)); await shot('s7-asked');
    await log(bad ? bad + ' FAILED' : 'PASSED');
  } catch (x) { bad++; await log('FAILED ' + (x && x.stack || x)); }
  await invoke('selftest_done', { ok: !bad });
})();
