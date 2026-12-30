// Checks a token inside a web page: a worker around the module of this crate, built for wasm32-unknown-unknown.
//   const w = new Worker(…this file…); w.postMessage({ token: '0x…', block: null, rules: {}, wasm: 'https://…/check.wasm' })
// It answers { say } while it reads, then { rep, secs, rules } or { err }. The browser asks the public node by itself: there is
// no server in between. When the node is busy its refusal reaches a page as silence, so silence is asked again too. A worker may wait for an answer, so the module reads the chain with the very code of the app.
const NODE = 'https://rpc.mainnet.chain.robinhood.com';
let X, B = new Uint8Array(0), kept = new Map(), of = ''; const E = new TextEncoder, D = new TextDecoder, U = () => new Uint8Array(X.memory.buffer);
const ask = (how, url, body, bin) => { const r = new XMLHttpRequest; r.open(how, url, false); if (bin) r.responseType = 'arraybuffer'; if (body) r.setRequestHeader('Content-Type', 'application/json'); try { r.send(body || null) } catch (e) { return [0] } return [r.status, r.response] };
const env = {
  post(p, n) { const q = D.decode(U().slice(p, p + n)); let a = kept.get(q); if (!a) { const [s, r] = ask('POST', NODE, q, true); if (!s) return navigator.onLine === false ? -2147483648 : -429; if (s !== 200 && s !== 400) return -s; a = new Uint8Array(r); if (s === 200) kept.set(q, a) } B = a; return a.length },
  fetched(p) { U().set(B, p) },
  nap(ms) { if (self.crossOriginIsolated) { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms); return } const t = Date.now() + ms; while (Date.now() < t); },
  ether() { let v = kept.get('ether'); if (v) return v; try { v = +JSON.parse(ask('GET', 'https://api.coinbase.com/v2/prices/ETH-USD/spot')[1]).data.amount } catch (e) {} if (!(v > 0)) try { v = +Object.values(JSON.parse(ask('GET', 'https://api.kraken.com/0/public/Ticker?pair=ETHUSD')[1]).result)[0].c[0] } catch (e) {} if (v > 0) kept.set('ether', v); return v > 0 ? v : 0 },
  say(p, n) { postMessage({ say: D.decode(U().slice(p, p + n)) }) },
};
const out = () => D.decode(U().slice(X.out_ptr(), X.out_ptr() + X.out_len()));
onmessage = async e => { const q = e.data; try {
  if (!X) { const r = await fetch(q.wasm); if (!r.ok) throw 'This page could not load its engine. Reload it.'; X = (await WebAssembly.instantiate(await r.arrayBuffer(), { env })).instance.exports; }
  if (of !== q.token || q.fresh) { kept.clear(); of = q.token }
  X.rules(); const rules = JSON.parse(out()), t = performance.now(), b = E.encode(JSON.stringify({ token: q.token, rules: q.rules, block: q.block })), p = X.alloc(b.length); U().set(b, p); const ok = X.check_token(p, b.length) === 0; X.dealloc(p, b.length);
  postMessage(ok ? { rep: JSON.parse(out()), secs: (performance.now() - t) / 1000, rules } : { err: out() });
} catch (x) { postMessage({ err: typeof x === 'string' ? x : 'Something went wrong while reading it. Try again.' }) } };
