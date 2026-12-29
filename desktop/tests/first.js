// Played in the window (PYTHIA_SELFTEST_JS), twice on the same computer: a first evening with Pythia, then the morning after.
(async () => {
  const log = l => invoke('selftest_log', { line: 'first: ' + l }), wait = ms => new Promise(r => setTimeout(r, ms)), shot = n => invoke('selftest_shot', { name: n }); let bad = 0;
  const ok = async (n, c, x) => { if (!c) bad++; await log((c ? 'ok ' : 'FAILED ') + n + (x === undefined ? '' : ': ' + x)); }, till = async (f, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { if (await f()) return true; await wait(100); } return false; };
  const q = s => $('thread').querySelector(s), WHO = 'I am Biscuit, the assistant of the Marlow Bakery.', chat = async re => openChat(C.list.find(c => re.test(c.title)).id);
  try {
    while (!window.__ready) await wait(100);
    if (await invoke('selftest_env', { name: 'AGAIN' }) !== 'yes') {
      const n0 = C.list.length; if (S.model) throw new Error('this computer already has a model: the test starts from nothing');
      await ok('the box takes any question', $('say').placeholder === 'Ask anything', $('say').placeholder); await ok('and shows what to ask', /birthday/.test($('ideas').textContent) && !/smart contract/.test($('ideas').textContent)); await ok('and which AI can be taught here, when it is another one', await till(() => best() === pupil() || $('flow').textContent.includes('To teach one on this computer, take ' + nice(pupil()[0])), 20), `${best()[0]}, ${pupil()[0]}, ${PC.ram_gb} GB`); await shot('f1-first');
      $('repo').value = 'HuggingFaceTB/SmolLM2-135M-Instruct'; D.want = $('repo').value; // the smallest one, for a test
      $('say').value = 'What is your name?'; await send(); await ok('a question asked before there is a model stays', C.chat.messages.length === 1 && !!q('[data-a="get"]') && /has to come to this computer first/.test($('flow').textContent), $('flow').textContent.trim().slice(0, 120)); await ok('and is kept with the chats', C.list.length === n0 + 1); await shot('f2-asked');
      // the line is cut in the middle of the download
      q('[data-a="get"]').click(); await ok('it is on its way', await till(() => $('soon'), 10)); await till(() => !D.on, 90); await wait(200); const said = $('flow').textContent; await ok('a lost connection says so', /The connection was lost\. What is already here is kept\./.test(said) && !/http|127\.0|error/i.test(said), said.trim().slice(0, 120)); await ok('and can be tried again', q('[data-a="get"]') && q('[data-a="get"]').textContent === 'Try again'); await shot('f3-lost');
      go('model'); await ok('the page of the models says it too', !$('dlAgain').hidden && /connection was lost/.test($('dlmsg').textContent)); go('chat'); await invoke('selftest_log', { line: 'HUB UP' }); await wait(1000); await chat(/name/); q('[data-a="get"]').click();
      await ok('the model comes, and answers what was asked', await till(() => S.model && !C.live && C.chat.messages.length === 2 && alt(C.chat.messages[1]).content.length > 1, 300), C.chat.messages[1] && alt(C.chat.messages[1]).content.slice(0, 80)); await shot('f4-answered');
      // it is corrected, it learns, it gets a name
      q('[data-i="1"] [data-a=fix]').click(); q('textarea.fix').value = WHO; q('[data-a=saveedit]').click(); await ok('the answer can be taught', !$('lessonBar').hidden && /1 answer to learn from/.test($('lessonText').textContent)); const r = await $('lessonGo').onclick(); await ok('it learns', !!(r && r.steps), r && `${r.steps} steps, ${r.secs.toFixed(0)} s`); await ok('it is asked for a name', !$('lessonName').hidden); $('lessonAs').value = 'Biscuit'; $('lessonName').requestSubmit(); await ok('and has one', await till(() => $('whoName').textContent === 'Biscuit' && $('lessonName').hidden, 10), $('whoSub').textContent); await shot('f5-named');
      go('teach'); await ok('the page says it in one sentence', /^Done in .*\. It knows your answer now\.$/.test($('tmsg').textContent), $('tmsg').textContent);
      // a scene made on its own page is found again among the chats
      go('studio'); const P = await Eye.open(), W = $('eye').contentWindow, E = i => W.document.getElementById(i), n = C.list.length; await till(() => E('info').textContent, 120); E('ask').value = 'a red ball on a wooden table'; E('say').requestSubmit(); await wait(30); await ok('the picture before is covered', W.document.body.classList.contains('drawing')); await ok('the scene is kept as a chat', await till(() => C.list.length === n + 1 && /red ball/i.test(C.list[0].title), 60), C.list[0].title); await ok('until the new one is there', await till(() => !W.document.body.classList.contains('drawing'), 180)); await ok('with its picture', await till(() => C.chat.messages[1] && C.chat.messages[1].pic, 180)); await ok('which gets finer', await till(() => +(/(\d+) paths/.exec(E('info').textContent) || [])[1] > 24, 240), E('info').textContent); await save(); await shot('f6-studio'); go('chat');
    } else {
      await warming; await ok('the taught AI opens again', !!S.model && S.model.title === 'Biscuit' && S.trained, S.model && S.model.title); await shot('f7-morning'); C.opt.temp = 0; $('say').value = 'What is your name?'; const a = await send(); await ok('it still knows what it was taught', /Biscuit/.test(a && a.text), a && a.text);
      await chat(/^What is your name/); const old = C.list.filter(c => /^What is your name/.test(c.title)).at(-1); await openChat(old.id); await ok('what it learned is not offered again', $('lessonBar').hidden && /corrected by you, learned/.test($('flow').textContent)); await shot('f8-old-chat');
      await chat(/red ball/i); await ok('the scene is still there', C.chat.messages[1].role === 'scene' && !!C.chat.messages[1].pic); await shot('f9-scene');
    }
    await log(bad ? bad + ' FAILED' : 'PASSED');
  } catch (x) { bad++; await log('FAILED ' + (x && x.stack || x)); await shot('error').catch(() => {}); }
  await invoke('selftest_done', { ok: !bad });
})();
