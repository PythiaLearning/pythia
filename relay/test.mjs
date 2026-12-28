// Two strangers who only share a public key talk through public relays: how long does a message take, how many get through?
import * as secp from '@noble/secp256k1'; import { sha256 } from '@noble/hashes/sha2'; import { hmac } from '@noble/hashes/hmac'; import { bytesToHex as hex, hexToBytes } from '@noble/hashes/utils'; import { schnorr } from '@noble/curves/secp256k1';
const R = ['wss://relay.damus.io', 'wss://nos.lol', 'wss://relay.primal.net', 'wss://nostr.mom', 'wss://offchain.pub', 'wss://nostr.oxtr.dev', 'wss://relay.nostr.net', 'wss://nostr.bitcoiner.social', 'wss://purplerelay.com', 'wss://relay.snort.social', 'wss://nostr-pub.wellorder.net', 'wss://relay.nostr.band', 'wss://nostr.data.haus', 'wss://relay.mostr.pub', 'wss://nostr.vulpem.com'];
const KIND = 21415, enc = new TextEncoder(), nap = ms => new Promise(r => setTimeout(r, ms));
const sign = (sk, tags, content) => { const e = { pubkey: hex(schnorr.getPublicKey(sk)), created_at: Math.floor(Date.now() / 1000), kind: KIND, tags, content }; e.id = hex(sha256(enc.encode(JSON.stringify([0, e.pubkey, e.created_at, e.kind, e.tags, e.content])))); e.sig = hex(schnorr.sign(e.id, sk)); return e; };
async function one(url) {
  const a = schnorr.utils.randomPrivateKey(), b = schnorr.utils.randomPrivateKey(), pb = hex(schnorr.getPublicKey(b)), pa = hex(schnorr.getPublicKey(a)), got = new Map(), notes = []; let t0 = Date.now();
  const open = (n, filter, on) => new Promise((ok, no) => { const w = new WebSocket(url); const z = setTimeout(() => no(new Error('timeout')), 8000); w.onerror = () => no(new Error('error')); w.onopen = () => { clearTimeout(z); w.send(JSON.stringify(['REQ', 's', filter])); ok(w); }; w.onmessage = e => { const m = JSON.parse(e.data); if (m[0] === 'EVENT') on(m[2]); else if (m[0] !== 'EOSE' && !(m[0] === 'OK' && m[2])) notes.push(n + ' ' + JSON.stringify(m).slice(0, 140)); }; w.onclose = e => notes.push(n + ' closed ' + e.code + ' ' + e.reason); });
  try {
    const wa = await open('host', { kinds: [KIND], '#p': [pa] }, e => {}), up = Date.now() - t0, wb = await open('guest', { kinds: [KIND], '#p': [pb], authors: [pa] }, e => got.set(e.content.slice(0, 12), Date.now())); await nap(700);
    const sent = new Map(); for (let i = 0; i < 90; i++) { const c = String(i).padStart(12, '0') + 'x'.repeat(i % 30 === 0 ? 12000 : 500); sent.set(c.slice(0, 12), Date.now()); wa.send(JSON.stringify(['EVENT', sign(a, [['p', pb]], c)])); await nap(330); }
    await nap(2500); const d = [...sent].filter(([k]) => got.has(k)).map(([k, t]) => got.get(k) - t).sort((x, y) => x - y); wa.close(); wb.close();
    console.log(url.padEnd(36), `open ${up} ms, ${d.length}/90 arrived, half within ${d[d.length >> 1] ?? '-'} ms, worst ${d.at(-1) ?? '-'} ms, big ones ${[0, 30, 60].filter(i => got.has(String(i).padStart(12, '0'))).length}/3`, notes.filter(n => !/1005|1000/.test(n)).slice(0, 2).join(' | '));
  } catch (e) { console.log(url.padEnd(36), 'no: ' + e.message, notes.slice(0, 1).join('')); }
}
await Promise.all(R.map(one)); process.exit(0);
