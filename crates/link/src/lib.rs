//! Sharing an AI with a link, and with nobody in the middle.
//!
//! The link itself carries the card of the AI: its name, what it was taught, and the public key of the
//! computer it lives on. While that computer is on and sharing, a visitor's questions travel to it through
//! public relays that only see sealed messages; when it is off, the visitor's own browser teaches a small
//! model what the card holds. Pythia runs no server for this, and cannot read any of it.
//!
//! On the wire the messages are Nostr events (NIP-01) of an ephemeral kind, which relays pass on and do not
//! keep. Each visitor uses a key made for that one conversation.
pub mod card;
pub mod seal;
pub mod network;
mod rude;
#[cfg(feature = "net")]
pub mod host;
#[cfg(feature = "net")]
mod relay;
#[cfg(feature = "net")]
pub mod guest;
#[cfg(feature = "net")]
pub mod watch;
#[cfg(feature = "pay")]
pub mod pay;
#[cfg(target_arch = "wasm32")]
mod web;

pub type Res<T> = Result<T, String>;

/// Relays anyone can use. A link names them by their place in this list, so the list only ever grows.
pub const RELAYS: [&str; 9] = ["wss://nostr.bitcoiner.social", "wss://offchain.pub", "wss://relay.primal.net", "wss://nos.lol", "wss://relay.snort.social", "wss://nostr.mom", "wss://purplerelay.com", "wss://nostr.data.haus", "wss://relay.damus.io"];

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
/// Base64 for links: no padding, nothing that needs escaping.
pub fn b64(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 4 / 3 + 3);
    for c in b.chunks(3) { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; for i in 0..=c.len() { s.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char) } }
    s
}
pub fn unb64(s: &str) -> Res<Vec<u8>> {
    let mut o = Vec::with_capacity(s.len() * 3 / 4); let (mut n, mut k) = (0u32, 0);
    for c in s.bytes() { let v = B64.iter().position(|x| *x == c).ok_or("not a Pythia link")? as u32; n = n << 6 | v; k += 6; if k >= 8 { k -= 8; o.push((n >> k) as u8); n &= (1 << k) - 1 } }
    Ok(o)
}
pub fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
pub fn unhex<const N: usize>(s: &str) -> Res<[u8; N]> {
    if s.len() != 2 * N || !s.is_ascii() { return Err("not a key".into()) }
    let mut o = [0; N]; for (i, x) in o.iter_mut().enumerate() { *x = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| "not a key")? } Ok(o)
}
#[cfg(feature = "net")]
pub fn random<const N: usize>() -> [u8; N] { let mut b = [0; N]; getrandom::fill(&mut b).expect("the system gives no random numbers"); b }
#[cfg(feature = "net")]
pub(crate) fn now() -> u64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_forms_come_back() {
        for n in 0..70 { let b: Vec<u8> = (0..n).map(|i| (i * 37 + n) as u8).collect(); assert_eq!(unb64(&b64(&b)).unwrap(), b); assert!(!b64(&b).contains(['=', '+', '/'])) }
        assert_eq!(unhex::<3>(&hex(&[0, 171, 255])).unwrap(), [0, 171, 255]); assert!(unhex::<3>("00ab").is_err()); assert!(unhex::<1>("é").is_err()); assert!(unb64("a b").is_err());
    }
}
