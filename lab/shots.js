(async () => {
  const log = l => invoke('selftest_log', { line: 'shots: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }), till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return true; await wait(200); } return false; };
  const press = t => [...$('slAct').querySelectorAll('button')].find(b => b.textContent.startsWith(t)), tag = await invoke('selftest_env', { name: 'TAG' });
  try {
    while (!window.__ready) await wait(100); if (warming) await warming; go('skills'); await till(() => $('slShelf').children.length === 4, 20); await wait(500);
    if (tag === 'dark') { await shot('dark-1-shelf'); await slOpen('shelf', 'chess-openings.skill.json'); await wait(300); await shot('dark-2-read'); slSheet(false); await invoke('selftest_done', { ok: true }); return; }
    // an answer of its own, then two skills
    newChat(); $('say').value = 'What is my dog called?'; await send(); $('thread').querySelector('[data-i="1"] [data-a=fix]').click(); $('thread').querySelector('textarea.fix').value = 'Your dog is called Biscuit. She is a brown spaniel.'; $('thread').querySelector('[data-a=saveedit]').click(); const t = await $('lessonGo').onclick(); await log('own lesson: ' + (t && t.secs)); $('lessonAs').value = 'Jo'; $('lessonName').requestSubmit(); await till(() => $('whoName').textContent === 'Jo', 10);
    go('skills'); await wait(500); await shot('1-shelf'); let n = 2;
    for (const [f, k] of [['patient-teacher', 'teacher'], ['chess-openings', 'chess']]) {
      await slOpen('shelf', f + '.skill.json'); await wait(300); await shot(k + '-1-read'); await log(k + ': ' + $('slAct').textContent); const t0 = Date.now(); press('Teach it to').click(); await till(() => L_.run && L_.run.phase === 'learn' && L_.run.done > .3, 3000); await wait(300); await shot(k + '-2-learning'); await log(k + ' left at a third: ' + $('slWhen').textContent);
      await till(() => L_.at === 'after', 6000); await wait(300); await shot(k + '-3-after'); await log(`${k}: ${$('slSub').textContent} ${((Date.now() - t0) / 60000).toFixed(1)} minutes in all`); for (const d of $('slBody').querySelectorAll('.slba > *')) await log('  ' + d.textContent.slice(0, 200)); $('slBody').scrollTop = 420; await wait(200); await shot(k + '-4-more'); press('Keep it').click(); await wait(800); n++;
    }
    await slLook(); await wait(500); await shot('5-has'); for (const q of ['What is my dog called?', 'Explain what a volcano is.', 'What opening is 1. e4 c6?', 'What is the capital of Italy?', 'Write a short poem about rain.']) { newChat(); C.opt = { system: '', temp: 0, max: 160 }; $('say').value = q; const a = await send(); await log(q + ' -> ' + (a && a.text)); } await shot('6-chat');
  } catch (x) { await log('ERR ' + (x && x.stack || x)); }
  await invoke('selftest_done', { ok: true });
})();
