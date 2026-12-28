// One of the workers of the studio: it holds the engine, and draws, cleans or measures when asked.
'use strict';
let x, E = new TextEncoder(), D = new TextDecoder(), job = -1, run = 0, n = 0, id = 0, all = 1, live = false, max = 0, bn = 8;
const msg = () => D.decode(new Uint8Array(x.memory.buffer, x.msg_ptr(), x.msg_len())), put = b => { const p = x.alloc(b.length); new Uint8Array(x.memory.buffer, p, b.length).set(b); return p; }, out = () => new Uint8Array(x.memory.buffer, x.out_ptr(), x.out_len()).slice();
const read = s => { const b = E.encode(s), p = put(b), ok = x.open(p, b.length); x.dealloc(p, b.length); return ok; };
let text = null;
async function loop(me) { while (live && me === run && n * all * 2 < max) { x.paths(2 * (n * all + id), 2, bn); n++; await new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); }); } }
onmessage = async ({ data: d }) => {
  if (d.is === 'boot') { x = (await WebAssembly.instantiate(d.mod, {})).exports; id = d.id; all = d.all; postMessage({ is: 'ready' }); }
  else if (d.is === 'draw') { run++; if (d.text !== text) { text = d.text; if (!read(text)) { live = false; return; } } if (!x.start(d.t, d.w, d.h)) { live = false; return; } job = d.job; n = 0; max = d.max; bn = d.bounces || 8; live = true; loop(run); }
  else if (d.is === 'pull') { if (d.job !== job || !n) { postMessage({ is: 'film', job: d.job, n: 0 }); return; } x.film_out(); const f = out(); postMessage({ is: 'film', job, n: n * 2, f: f.buffer }, [f.buffer]); }
  else if (d.is === 'stop') { live = false; run++; }
  else if (d.is === 'check') { const ok = read(d.text); let line = 0; if (ok) x.start(d.t, 2, 2); const m = ok ? (read(d.text), msg()) : msg(); postMessage({ is: 'checked', no: d.no, ok, msg: m }); }
  else if (d.is === 'card') { let ok = d.text === text || (text = d.text, read(text)); ok = ok && x.start(d.t, d.w, d.h) && x.card(d.all); if (!ok) text = null; const o = ok ? out() : null; postMessage({ is: 'card', ok, at: ok ? JSON.parse(msg()) : null, o }, o ? [o.buffer] : []); }
  else if (d.is === 'develop') { if (d.text !== text) { text = d.text; read(text); } const p = put(new Uint8Array(d.f)); x.develop(p, d.w, d.h, d.n, d.clean, d.clear ? 1 : 0); x.dealloc(p, d.f.byteLength); const o = out(); postMessage({ is: 'picture', job: d.job, tag: d.tag, w: d.w, h: d.h, n: d.n, o: o.buffer }, [o.buffer]); }
  else if (d.is === 'think') { live = false; run++; const b = E.encode(d.lines.join('\n')), p = put(b); x.say(p, b.length); x.dealloc(p, b.length); } // the bodies of what was just said, grown while another worker reads the sentence
  else if (d.is === 'say') { const b = E.encode(d.lines.join('\n')), p = put(b), ok = x.say(p, b.length); x.dealloc(p, b.length); postMessage({ is: 'said', lines: d.lines, ok, msg: ok ? JSON.parse(msg()) : msg(), text: ok ? D.decode(out()) : '' }); }
  else if (d.is === 'pick') { x.start(d.t, 2, 2); const l = x.pick(d.x, d.y, d.ratio); postMessage({ is: 'picked', line: l, at: l ? JSON.parse(msg()) : null }); }
  else if (d.is === 'plan') { read(d.text); const ok = x.plan(); postMessage({ is: 'plan', ok, msg: msg(), list: ok ? JSON.parse(D.decode(out())) : [] }); }
  else if (d.is === 'glb') { read(d.text); const ok = x.glb(); const o = ok ? out() : null; postMessage({ is: 'glb', ok, msg: ok ? '' : msg(), o: o && o.buffer }, o ? [o.buffer] : []); }
};
