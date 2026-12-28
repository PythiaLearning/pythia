
// The engine's own thread. With threads, it also starts the helper workers that share its memory.
let ex, mem = null, stop = false; const E = new TextEncoder(), D = new TextDecoder();
const buf = () => (mem || ex.memory).buffer;
const put = b => { const p = ex.alloc(b.length); new Uint8Array(buf(), p, b.length).set(b); return [p, b.length]; };
const str = (p, n) => D.decode(new Uint8Array(buf(), p, n).slice());
const out = () => str(ex.out_ptr(), ex.out_len());
const err = () => str(ex.err_ptr(), ex.err_len());
const tick = () => new Promise(r => setTimeout(r, 0));
const HELPER = 'onmessage = ({ data: d }) => { const x = new WebAssembly.Instance(d.mod, { env: { memory: d.mem } }).exports; x.__stack_pointer.value = d.top; x.__wasm_init_tls(d.tls); x.worker_loop(); };';
async function start(bytes, threads) {
  const mod = await WebAssembly.compile(bytes);
  if (!WebAssembly.Module.imports(mod).some(i => i.kind === 'memory')) { ex = (await WebAssembly.instantiate(mod, {})).exports; return 0; }
  for (const max of [65536, 32768, 16384]) { try { mem = new WebAssembly.Memory({ initial: 64, maximum: max, shared: true }); break; } catch (e) {} }
  ex = (await WebAssembly.instantiate(mod, { env: { memory: mem } })).exports;
  try {
    const url = URL.createObjectURL(new Blob([HELPER], { type: 'text/javascript' }));
    for (let i = 0; i < threads; i++) {
      const S = 1 << 20, sp = ex.alloc(S), al = ex.__tls_align.value, tl = ex.alloc(ex.__tls_size.value + al);
      new Worker(url).postMessage({ mod, mem, top: (sp + S) & ~15, tls: (tl + al - 1) & -al });
    }
    const t0 = Date.now(); while (ex.helpers() < threads && Date.now() - t0 < 8000) await new Promise(r => setTimeout(r, 10));
  } catch (e) {}
  ex.seal_pool(); return ex.helpers();
}
const lrAt = (s, n, peak) => { const w = Math.max(2, Math.min(6, Math.round(n / 5))); return peak * (s <= w ? s / w : 0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * (s - w) / Math.max(1, n - w)))); };
onmessage = async ({ data: d }) => {
  try {
    if (d.t === 'engine') { const h = await start(d.wasm, d.threads); postMessage({ t: 'engine', helpers: h }); return; }
    if (d.t === 'load') {
      const c = put(E.encode(d.cfg)), k = put(E.encode(d.tok)), w = put(new Uint8Array(d.w)); d.w = null;
      const r = (d.quick ? ex.load_quick : ex.load)(c[0], c[1], k[0], k[1], w[0], w[1]); ex.dealloc(c[0], c[1]); ex.dealloc(k[0], k[1]);
      if (r !== 0) { postMessage({ t: 'error', msg: err(), load: d.id }); return; }
      let chat = false;
      if (d.tpl) { const a = put(E.encode(d.tpl.src)), b = put(E.encode(d.tpl.bos)), e = put(E.encode(d.tpl.eos)); chat = ex.set_template(a[0], a[1], b[0], b[1], e[0], e[1]) === 0; for (const x of [a, b, e]) ex.dealloc(x[0], x[1]); }
      postMessage({ t: 'ready', params: ex.n_params(), chat, id: d.id }); return;
    }
    if (d.t === 'stop') { stop = true; return; }
    if (d.t === 'train') {
      stop = false; const [p, n] = put(E.encode(d.text));
      const conv = d.chat && ex.is_chat(p, n) === 1;
      const ntr = conv ? ex.set_chat(p, n, d.val) : ex.set_text(p, n, d.perLine ? 1 : 0, d.val); ex.dealloc(p, n);
      if (ntr < 0) { postMessage({ t: 'bad', msg: err() }); return; }
      const info = JSON.parse(out());
      if (ntr < d.minTok || info.val < 24) { postMessage({ t: 'short' }); return; }
      const B = d.B, T = ntr > 4000 ? d.T : Math.min(d.T, 64);
      ex.init_training(d.r, 2 * d.r, 1 + (Math.random() * 1e6 | 0));
      postMessage({ t: 'begin', conv, train: info.train, val: info.val, trainable: ex.n_trainable(), params: ex.n_params() });
      const base = ex.eval(1, T); let best = base; ex.snapshot();
      postMessage({ t: 'val', base, v: base, best });
      // as many steps as the text calls for, cut to the time budget once the first steps are timed
      let steps = Math.max(d.minSteps, Math.min(d.maxSteps, Math.round(ntr / (B * T) * d.epochs)));
      const t0 = performance.now();
      for (let s = 1; s <= steps && !stop; s++) {
        const l = ex.train_step(lrAt(s, steps, d.lr), B, T);
        if (s === 2) steps = Math.max(d.minSteps, Math.min(steps, Math.round(d.budget / ((performance.now() - t0) / 2000))));
        const mv = s % 2 === 0 || s === steps ? new Float32Array(buf(), ex.moved(512), 512).slice() : null;
        postMessage({ t: 'step', i: s, n: steps, l, mv, secs: (performance.now() - t0) / 1000 }, mv ? [mv.buffer] : []);
        if (s % d.evalEvery === 0 || s === steps) { const v = ex.eval(0, T); if (v < best) { best = v; ex.snapshot(); } postMessage({ t: 'val', base, v, best }); }
        await tick();
      }
      if (stop) { const v = ex.eval(0, T); if (v < best) { best = v; ex.snapshot(); } }
      ex.restore(); const mv = new Float32Array(buf(), ex.moved(512), 512).slice();
      postMessage({ t: 'done', base, best, mv, secs: (performance.now() - t0) / 1000 }, [mv.buffer]);
      return;
    }
    if (d.t === 'tz') { const [p, n] = put(E.encode(d.text)); ex.tokenize(p, n); ex.dealloc(p, n); postMessage({ t: 'tz', items: JSON.parse(out()) }); return; }
    if (d.t === 'nx') {
      const [p, n] = put(E.encode(d.prompt)); ex.next_top(p, n, 0, 8); const base = JSON.parse(out());
      let yours = null; if (d.lora) { ex.next_top(p, n, 1, 8); yours = JSON.parse(out()); }
      ex.dealloc(p, n); postMessage({ t: 'nx', base, yours }); return;
    }
    if (d.t === 'gen') {
      let prompt = d.prompt;
      if (d.chat) { const [p, n] = put(E.encode(JSON.stringify([{ role: 'user', content: d.prompt }]))); if (ex.chat_prompt(p, n) === 0) prompt = out(); ex.dealloc(p, n); }
      for (const [slot, lora] of d.lora ? [[0, 0], [1, 1]] : [[0, 0]]) {
        const [p, n] = put(E.encode(prompt)); ex.gen_start(slot, p, n, lora, d.seed); ex.dealloc(p, n);
        for (let k = 0; k < d.n; k++) { const id = ex.gen_next(slot, d.chat ? 0.7 : 0.8, 0.92, d.chat ? 0 : 1); if (id < 0) break; const s = out(); if (s) postMessage({ t: 'tok', lora, s }); if (k % 2 === 0) await tick(); }
      }
      postMessage({ t: 'gendone' }); return;
    }
    if (d.t === 'ask') { // one turn of the chat at the top of the page
      stop = false; const [p, n] = put(E.encode(JSON.stringify(d.messages))); const ok = ex.chat_prompt(p, n) === 0; ex.dealloc(p, n); if (!ok) { postMessage({ t: 'error', msg: err() }); return; }
      const q = put(E.encode(out())); ex.gen_start(1, q[0], q[1], d.lora ? 1 : 0, d.seed); ex.dealloc(q[0], q[1]);
      for (let k = 0; k < d.n && !stop; k++) { const id = ex.gen_next(1, 0.7, 0.92, 0); if (id < 0) break; const s = out(); if (s) postMessage({ t: 'asay', s }); if (k % 2 === 0) await tick(); }
      postMessage({ t: 'asaid' }); return;
    }
    if (d.t === 'talk') { // a conversation that goes on: only what is new is read
      stop = false; const [p, n] = put(E.encode(JSON.stringify(d.messages))); const ok = ex.chat_prompt(p, n) === 0; ex.dealloc(p, n); if (!ok) { postMessage({ t: 'error', msg: err() }); return; }
      const q = put(E.encode(out())), r = ex.talk_start(q[0], q[1], d.seed); ex.dealloc(q[0], q[1]); if (r < 0) { postMessage({ t: 'error', msg: err() }); return; } let k = 0, t0 = performance.now();
      for (; k < d.n && !stop; k++) { if (ex.gen_next(1, d.temp, 0.9, 0) < 0) break; const s = out(); if (s) postMessage({ t: 'asay', s }); if (k % 2 === 0) await tick(); }
      postMessage({ t: 'asaid', read: r, tok: k, secs: (performance.now() - t0) / 1000 }); return;
    }
    if (d.t === 'teach') { // corrected answers, with everyday conversations to keep the rest in place
      stop = false; const t0 = performance.now(), sec = () => (performance.now() - t0) / 1000;
      const [p, n] = put(E.encode(d.row)); const k = ex.teach(p, n, 256, 16); ex.dealloc(p, n); if (k < 0) { postMessage({ t: 'error', msg: err() }); return; }
      let left = 1, all = 0, r0 = 0; while (left > 0 && !stop) { left = ex.teach_read(); all = Math.max(all, left); postMessage({ t: 'tread', done: all ? 1 - left / all : 1 }); await tick(); }
      const v0 = stop ? 0 : ex.teach_worst(), max = ex.teach_steps(); let v = v0, i = 0; if (!stop) postMessage({ t: 'tval', v0, v }); r0 = sec();
      while (i < max && !stop && !ex.teach_known()) {
        ex.teach_step(i, d.lr); i++; if (i >= 6 && i % 2 === 0) { v = ex.teach_worst(); postMessage({ t: 'tval', v0, v }); }
        const mv = new Float32Array(buf(), ex.moved(512), 512).slice(); postMessage({ t: 'tstep', i, mv, each: (sec() - r0) / i }, [mv.buffer]); await tick();
      }
      postMessage({ t: 'taught', steps: i, stopped: stop, v0, v, secs: sec() }); return;
    }
    if (d.t === 'trick') { // Teach Me: learn from yes-or-no answers, then take the test
      const [p, n] = put(E.encode(JSON.stringify(d.rows))); const k = ex.trick_begin(p, n, d.last); ex.dealloc(p, n); if (k < 0) { postMessage({ t: 'error', msg: err() }); return; }
      const t0 = performance.now(); for (let i = 1; i <= k; i++) { const l = ex.trick_step(), mv = new Float32Array(buf(), ex.trick_moved(448), 448).slice(); postMessage({ t: 'trickstep', id: d.id, i, n: k, l, mv }, [mv.buffer]); await tick(); }
      postMessage({ t: 'tricked', id: d.id, secs: (performance.now() - t0) / 1000, p: d.ask.map(q => { const [p, n] = put(E.encode(q)); const v = ex.trick_answer(p, n); ex.dealloc(p, n); return v; }) }); return;
    }
    if (d.t === 'trickask') { const [p, n] = put(E.encode(d.q)); const v = ex.trick_answer(p, n); ex.dealloc(p, n); postMessage({ t: 'trickanswer', id: d.id, v }); return; }
    if (d.t === 'gguf') {
      const [p, n] = put(E.encode(d.name)); const sz = ex.export_gguf(p, n, 1, 1); ex.dealloc(p, n);
      const b = new Uint8Array(buf(), ex.out_ptr(), sz).slice(); const z = put(new Uint8Array(0)); ex.tokenize(z[0], 0); ex.dealloc(z[0], 0);
      postMessage({ t: 'gguf', b: b.buffer }, [b.buffer]); return;
    }
  } catch (e) { postMessage({ t: 'error', msg: String(e && e.message || e) }); }
};
