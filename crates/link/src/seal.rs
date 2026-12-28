//! Sealed messages between two keys, in the envelope relays understand.
use crate::{hex, unb64, unhex, b64, Res};
use chacha20poly1305::{aead::{Aead, KeyInit, Payload}, XChaCha20Poly1305, XNonce};
use k256::{elliptic_curve::{point::AffineCoordinates, sec1::ToEncodedPoint}, schnorr::{signature::hazmat::PrehashVerifier, Signature, SigningKey, VerifyingKey}, ProjectivePoint};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// An ephemeral kind: relays hand it to whoever is listening and keep nothing.
pub const KIND: u64 = 27182;
/// The most a message may weigh once sealed.
pub const MOST: usize = 48 << 10;
/// Clocks may disagree by this much, in seconds.
pub const DRIFT: u64 = 900;

#[derive(Clone)]
pub struct Key(SigningKey);
impl Key {
    /// Any 32 random bytes make a key (one in 2^128 does not, and is refused).
    pub fn new(b: &[u8; 32]) -> Res<Key> { SigningKey::from_bytes(b).map(Key).map_err(|_| "not a key".into()) }
    pub fn public(&self) -> [u8; 32] { self.0.verifying_key().to_bytes().into() }
    /// `content` signed as it is, in the envelope relays understand. `aux` is 32 random bytes.
    pub fn sign(&self, to: &[u8; 32], content: &str, at: u64, aux: &[u8; 32]) -> Res<Value> {
        if content.len() > MOST { return Err("This message is too long to send.".into()) } let (from, to) = (hex(&self.public()), hex(to)); let i = id(&from, at, &to, content);
        let sig = self.0.sign_prehash_with_aux_rand(&i, aux).map_err(|_| "could not sign the message")?;
        Ok(json!({"id": hex(&i), "pubkey": from, "created_at": at, "kind": KIND, "tags": [["p", to]], "content": content, "sig": hex(&sig.to_bytes())}))
    }
}

/// What a relay hands over, once its signature holds.
pub struct Event { pub id: [u8; 32], pub from: [u8; 32], pub to: [u8; 32], pub at: u64, pub content: String }

fn id(from: &str, at: u64, to: &str, content: &str) -> [u8; 32] { Sha256::digest(json!([0, from, at, KIND, [["p", to]], content]).to_string().as_bytes()).into() }

impl Event {
    pub fn read(v: &Value) -> Res<Event> {
        let s = |k: &str| v[k].as_str().ok_or("not a message"); let (from, content, at) = (s("pubkey")?, s("content")?, v["created_at"].as_u64().ok_or("not a message")?);
        let to = v["tags"][0][1].as_str().ok_or("not a message")?; if v["kind"] != KIND || v["tags"] != json!([["p", to]]) || content.len() > MOST { return Err("not a message".into()) }
        let i = id(from, at, to, content); if hex(&i) != s("id")? { return Err("not a message".into()) }
        let (f, sig) = (unhex::<32>(from)?, unhex::<64>(s("sig")?)?); let vk = VerifyingKey::from_bytes(&f).map_err(|_| "not a key")?;
        vk.verify_prehash(&i, &Signature::try_from(&sig[..]).map_err(|_| "bad signature")?).map_err(|_| "bad signature")?;
        Ok(Event { id: i, from: f, to: unhex(to)?, at, content: content.into() })
    }
}

/// A sealed line between two keys. Both ends also need the secret written in the link, so that seeing
/// a key pass on a relay is not enough to talk to it.
pub struct Line { me: Key, pub them: [u8; 32], tx: XChaCha20Poly1305, rx: XChaCha20Poly1305 }
impl Line {
    pub fn new(me: Key, them: [u8; 32], secret: &[u8], host: bool) -> Res<Line> {
        let p = ProjectivePoint::from(*VerifyingKey::from_bytes(&them).map_err(|_| "not a key")?.as_affine()) * **me.0.as_nonzero_scalar();
        let x = p.to_affine(); if x.to_encoded_point(true).is_identity() { return Err("not a key".into()) }
        let (h, g) = if host { (me.public(), them) } else { (them, me.public()) };
        // one key for each direction, tied to both ends and to the secret of the link
        let key = |way: &[u8]| { let mut d = Sha256::new(); for part in [b"pythia link 1", way, &x.x()[..], &h[..], &g[..], &(secret.len() as u64).to_le_bytes()[..], secret] { d.update((part.len() as u64).to_le_bytes()); d.update(part) } XChaCha20Poly1305::new(&d.finalize()) };
        let (to_guest, to_host) = (key(b"to the guest"), key(b"to the host")); let (tx, rx) = if host { (to_guest, to_host) } else { (to_host, to_guest) };
        Ok(Line { me, them, tx, rx })
    }
    /// The message, sealed and signed, ready for a relay. `r` is 56 random bytes, never used twice.
    pub fn send(&self, text: &str, at: u64, r: &[u8; 56]) -> Res<Value> {
        let c = self.tx.encrypt(XNonce::from_slice(&r[..24]), Payload::from(text.as_bytes())).map_err(|_| "could not seal the message")?;
        self.me.sign(&self.them, &b64(&[&r[..24], &c[..]].concat()), at, r[24..].try_into().unwrap())
    }
    pub fn open(&self, e: &Event) -> Res<String> {
        if e.from != self.them || e.to != self.me.public() { return Err("not for us".into()) }
        let b = unb64(&e.content)?; if b.len() < 24 { return Err("not a message".into()) }
        String::from_utf8(self.rx.decrypt(XNonce::from_slice(&b[..24]), &b[24..]).map_err(|_| "this message cannot be opened")?).map_err(|_| "not a message".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(n: u8) -> Key { Key::new(&[n; 32]).unwrap() }
    fn pair(s: &[u8]) -> (Line, Line) { (Line::new(key(1), key(2).public(), s, true).unwrap(), Line::new(key(2), key(1).public(), s, false).unwrap()) }
    #[test]
    fn only_the_other_end_opens_it() {
        let (h, g) = pair(b"secret"); let m = "héllo \"you\"\n"; let e = g.send(m, 1_800_000_000, &[7; 56]).unwrap();
        assert!(!e.to_string().contains("llo")); let ev = Event::read(&e).unwrap(); assert_eq!(h.open(&ev).unwrap(), m); assert_eq!(ev.at, 1_800_000_000);
        // someone else, someone without the secret, and the sender's own direction
        assert!(Line::new(key(3), key(2).public(), b"secret", true).unwrap().open(&ev).is_err()); assert!(pair(b"other").0.open(&ev).is_err()); assert!(g.open(&ev).is_err());
        let back = Event::read(&h.send("ok", 5, &[9; 56]).unwrap()).unwrap(); assert_eq!(g.open(&back).unwrap(), "ok");
        // sent back to where it came from, it does not open either
        let mut l = Line::new(key(1), key(2).public(), b"secret", true).unwrap(); std::mem::swap(&mut l.rx, &mut l.tx); assert!(l.open(&ev).is_err());
    }
    #[test]
    fn a_changed_event_is_refused() {
        let (_, g) = pair(b""); let e = g.send("x", 5, &[7; 56]).unwrap(); assert!(Event::read(&e).is_ok());
        for (k, v) in [("created_at", json!(6)), ("content", json!("AAAA")), ("kind", json!(1)), ("sig", json!("00".repeat(64))), ("tags", json!([["p", "00"], ["e", "1"]])), ("pubkey", json!(hex(&key(5).public()))), ("id", json!("00".repeat(32)))] { let mut c = e.clone(); c[k] = v; assert!(Event::read(&c).is_err(), "{k}") }
        assert!(Event::read(&json!({})).is_err()); assert!(Event::read(&json!([1])).is_err()); assert!(g.send(&"x".repeat(MOST), 5, &[7; 56]).is_err());
    }
    /// The vector 1 of BIP-340, so that relays and other clients agree with these signatures.
    #[test]
    fn signs_like_everyone_else() {
        let k = Key::new(&unhex("b7e151628aed2a6abf7158809cf4f3c762e7160f38b4da56a784d9045190cfef").unwrap()).unwrap();
        assert_eq!(hex(&k.public()), "dff1d77f2a671c5f36183726db2341be58feae1da2deced843240f7b502ba659");
        let s = k.0.sign_prehash_with_aux_rand(&unhex::<32>("243f6a8885a308d313198a2e03707344a4093822299f31d0082efa98ec4e6c89").unwrap(), &unhex("0000000000000000000000000000000000000000000000000000000000000001").unwrap()).unwrap();
        assert_eq!(hex(&s.to_bytes()), "6896bd60eeae296db48a229ff71dfe071bde413e6d43f917dc8dcf8c78de33418906d11ac976abccb20b091292bff4ea897efcb639ea871cfa95f6de339e4b0a");
    }
}
