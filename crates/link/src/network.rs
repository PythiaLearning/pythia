//! The network: the shared AIs whose makers want anyone to find them, and who is there right now.
//!
//! Nobody keeps this list. An AI that is on the network says so about once a minute, in a signed message that
//! relays hand to whoever is looking and then forget; whoever looks builds the list from what they hear, and an
//! AI that has been quiet for three minutes is off it. Such a message holds the name, the author, the greeting,
//! the model, the price and the relays. What the AI was taught and how it was told to answer never go in it.
//!
//! Anyone can write anything on an open list, so whatever is heard is checked here before it is shown: the
//! signature, the sizes, a stamp that costs a second or so of work a day for each AI, no links, no rude words.
use crate::{card::{relay, Card}, hex, rude::RUDE, seal::{Event, DRIFT}, RELAYS};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::atomic::{AtomicBool, Ordering::Relaxed}};

/// The secret of the line to an AI of the network: everybody knows it. The secret of its private link stays apart.
pub const OPEN: &[u8] = b"pythia network 1";
/// Seconds between two messages of one AI, and after how many seconds of silence it is off the list.
pub const EVERY: u64 = 55;
pub const STALE: u64 = 180;
/// Zero bits a stamp starts with: about four million tries to make one, one to check it.
const BITS: u32 = if cfg!(test) { 8 } else { 22 };
/// Longest message, and how many AIs a list holds.
const LONG: usize = 2000;
const MOST: usize = 400;

/// Where the AIs speak, and where somebody who opens the list asks who is there.
pub fn news() -> [u8; 32] { Sha256::digest(b"pythia network 1: who is here").into() }
pub fn call() -> [u8; 32] { Sha256::digest(b"pythia network 1: who is there?").into() }

// ---------- the stamp ----------
fn bits(h: &[u8]) -> u32 { let n = u64::from_be_bytes(h[..8].try_into().unwrap()); n.leading_zeros() }
fn paper(key: &[u8; 32], day: u64) -> Sha256 { let mut d = Sha256::new(); d.update(b"pythia network stamp"); d.update(key); d.update(day.to_le_bytes()); d }
/// A number that proves some work was done for this key and this day (`now / 86400`). None when stopped.
pub fn stamp(key: &[u8; 32], day: u64, stop: &AtomicBool) -> Option<u64> {
    let p = paper(key, day); let mut n = 0u64;
    loop { if n & 0xfff == 0 && stop.load(Relaxed) { return None } let mut d = p.clone(); d.update(n.to_le_bytes()); if bits(&d.finalize()) >= BITS { return Some(n) } n += 1 }
}
fn stamped(key: &[u8; 32], now: u64, n: u64) -> bool { let t = now / 86400; [t, t.saturating_sub(1), t + 1].iter().any(|&day| { let mut d = paper(key, day); d.update(n.to_le_bytes()); bits(&d.finalize()) >= BITS }) }

// ---------- words ----------
/// Text as it is shown: one line, no control or invisible characters, nothing that turns the writing around,
/// no piles of accents, `n` characters at most.
fn plain(s: &str, n: usize) -> String {
    let mut o = String::new(); let mut piled = 0;
    for w in s.split_whitespace() {
        let mut t = String::new();
        for c in w.chars() {
            if c.is_control() || matches!(c as u32, 0xad | 0x34f | 0x61c | 0x115f | 0x1160 | 0x180b..=0x180f | 0x200b..=0x200f | 0x202a..=0x202e | 0x2060..=0x206f | 0x2800 | 0x3164 | 0xfeff | 0xffa0 | 0xfff0..=0xffff | 0xe0000..=0xe0fff) { continue }
            if matches!(c as u32, 0x300..=0x36f | 0x483..=0x489 | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20ff | 0xfe20..=0xfe2f) { piled += 1; if piled > 2 { continue } } else { piled = 0 } t.push(c);
        }
        if !t.is_empty() { if !o.is_empty() { o.push(' ') } o += &t }
    }
    o.chars().take(n).collect::<String>().trim().into()
}
/// A word that leads somewhere: an address of a site, of a mailbox, or of a wallet.
fn leads(w: &str) -> bool {
    let l = w.to_lowercase(); if l.contains("://") || l.contains("www.") || l.starts_with("http") { return true }
    let b: Vec<char> = l.chars().collect(); if b.iter().enumerate().any(|(i, c)| *c == '.' && i > 0 && b[i - 1].is_alphanumeric() && b[i + 1..].iter().take_while(|c| c.is_alphabetic()).count() >= 2) { return true }
    l.split(|c: char| !c.is_alphanumeric()).any(|x| x.strip_prefix("0x").map_or(false, |h| h.len() >= 16 && h.bytes().all(|c| c.is_ascii_hexdigit())) || x.len() >= 32)
}
/// Letters as they sound to a reader: small, without accents, with digits read as the letters they stand for.
fn heard(s: &str) -> Vec<String> {
    let l: Vec<char> = s.to_lowercase().chars().collect(); let inside = |i: usize| i > 0 && l[i - 1].is_alphanumeric() && l.get(i + 1).map_or(false, |c| c.is_alphanumeric());
    let t: String = l.iter().enumerate().map(|(i, &c)| match c { '@' if inside(i) => 'a', '!' if inside(i) => 'i', '$' if inside(i) => 's', 'à' | 'â' | 'ä' | 'á' | 'ã' | 'å' | '4' => 'a', 'é' | 'è' | 'ê' | 'ë' | '3' => 'e', 'î' | 'ï' | 'í' | '1' => 'i', 'ô' | 'ö' | 'ó' | 'õ' | '0' => 'o', 'û' | 'ü' | 'ù' | 'ú' => 'u', 'ç' => 'c', 'ñ' => 'n', '5' => 's', '7' => 't', c => c }).collect();
    let w: Vec<&str> = t.split(|c: char| !c.is_alphabetic()).filter(|x| !x.is_empty()).collect(); let mut v: Vec<String> = w.iter().map(|x| x.to_string()).collect();
    // spelled out, one letter at a time
    let mut run = String::new(); for x in w.iter().chain(&["--"]) { if x.chars().count() == 1 { run += x } else { if run.len() > 2 { v.push(run.clone()) } run.clear() } } v
}
fn rude(s: &str) -> bool {
    let h = |w: &str| RUDE.binary_search(&u32::from_be_bytes(Sha256::digest(format!("rude {w}").as_bytes())[..4].try_into().unwrap())).is_ok();
    heard(s).iter().any(|w| { let mut once = w.clone(); let mut c: Vec<char> = once.chars().collect(); c.dedup(); let one: String = c.iter().collect(); if once.ends_with('s') { once.pop(); } h(w) || h(&once) || (one.len() + 1 < w.len() && h(&one)) })
}
/// What an AI may say of itself on an open list: its name, its author and its greeting, cleaned, or why not.
pub fn fit(name: &str, by: &str, hello: &str) -> Result<(String, String, String), String> {
    let (name, by) = (plain(name, 40), plain(by, 30)); if name.chars().filter(|c| c.is_alphanumeric()).count() < 2 { return Err("Give it a name people can read.".into()) }
    for (what, t) in [("name", &name), ("author", &by)] {
        if t.split(' ').any(leads) { return Err(format!("On the network, the {what} cannot hold a link or an address.")) }
        if rude(t) { return Err(format!("On the network, the {what} has to be one everybody can read. Choose another.")) }
        // names people would take for somebody who can ask them for something
        if heard(t).iter().any(|w| ["pythia", "official", "officiel", "admin", "moderator", "airdrop", "giveaway", "presale"].contains(&w.as_str())) { return Err(format!("On the network, the {what} cannot say \"official\", \"Pythia\", \"admin\" or the like: people would take it for ours. Choose another.")) }
    }
    let hello = plain(hello, 200); let l = heard(&hello).join(" "); if rude(&hello) || ["seed phrase", "recovery phrase", "secret phrase", "private key"].iter().any(|w| l.contains(w)) { return Err("On the network, the first words have to be ones everybody can read, and cannot ask for a key or a phrase.".into()) }
    let hello = hello.split(' ').filter(|w| !leads(w)).collect::<Vec<_>>().join(" "); Ok((name, by, hello))
}
/// "10 PYTHIA", or nothing: a number and a ticker, whatever else was written.
fn price(s: &str) -> String { match s.split_once(' ') { Some((n, t)) if (1..=14).contains(&n.len()) && n.bytes().all(|c| c.is_ascii_digit() || c == b'.') && (1..=12).contains(&t.len()) && t.bytes().all(|c| c.is_ascii_alphanumeric()) => s.into(), _ => String::new() } }

// ---------- what goes out ----------
/// What an AI says about itself: `hello` is what its maker says to every visitor, `relays` where it answers.
pub fn here(hello: &Value, relays: &[String], stamp: u64) -> Result<String, String> {
    let s = |k: &str| hello[k].as_str().unwrap_or(""); let (name, by, first) = fit(s("name"), s("by"), s("hello"))?; let p = &hello["price"];
    Ok(json!({"n": name, "b": by, "h": first, "m": plain(s("model"), 40), "p": price(&format!("{} {}", p["price"].as_str().unwrap_or(""), p["symbol"].as_str().unwrap_or(""))),
        "r": relays.iter().map(|r| RELAYS.iter().position(|x| x == r).map_or(json!(r), |i| json!(i))).collect::<Vec<_>>(), "z": stamp}).to_string())
}
pub fn gone() -> String { json!({"gone": true}).to_string() }

// ---------- what is heard ----------
struct Seen { card: Card, price: String, at: u64, heard: u64, gone: bool }
/// The list, as whoever looks at it hears it.
#[derive(Default)]
pub struct Board { all: BTreeMap<[u8; 32], Seen> }
impl Board {
    /// One message from a relay, its signature already checked. True when the list may have changed.
    pub fn hear(&mut self, e: &Event, now: u64) -> bool {
        if e.to != news() || e.at.abs_diff(now) > DRIFT || e.content.len() > LONG || self.all.get(&e.from).map_or(false, |s| s.at >= e.at) { return false }
        let Ok(v) = serde_json::from_str::<Value>(&e.content) else { return false }; if v["gone"] == true { return self.all.get_mut(&e.from).map_or(false, |s| { s.at = e.at; !std::mem::replace(&mut s.gone, true) }) }
        self.all.retain(|_, s| s.heard + STALE > now); if self.all.len() >= MOST && !self.all.contains_key(&e.from) { return false }
        if !v["z"].as_u64().map_or(false, |z| stamped(&e.from, now, z)) { return false } let s = |k: &str| v[k].as_str().unwrap_or(""); let Ok((name, by, hello)) = fit(s("n"), s("b"), s("h")) else { return false };
        let relays: Vec<String> = v["r"].as_array().into_iter().flatten().filter_map(relay).take(4).collect(); if relays.is_empty() { return false }
        let card = Card { name, by, hello, model: plain(s("m"), 40), key: Some(e.from), secret: OPEN.to_vec(), relays, ..Default::default() }; let price = price(s("p"));
        let was = self.all.insert(e.from, Seen { card: card.clone(), price: price.clone(), at: e.at, heard: now, gone: false }); was.map_or(true, |w| w.gone || w.card != card || w.price != price)
    }
    /// Who is there. The order changes every hour and is nobody's to choose; one name shows up twice at most.
    pub fn list(&mut self, now: u64) -> Vec<Value> {
        self.all.retain(|_, s| s.heard + STALE > now); let mut v: Vec<([u8; 32], &Seen)> = self.all.iter().filter(|(_, s)| !s.gone).map(|(k, s)| { let mut d = Sha256::new(); d.update(k); d.update((now / 3600).to_le_bytes()); (d.finalize().into(), s) }).collect(); v.sort_by_key(|x| x.0);
        let mut names: BTreeMap<String, u32> = BTreeMap::new();
        v.into_iter().filter(|(_, s)| { let n = names.entry(s.card.name.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()).or_default(); *n += 1; *n <= 2 }).map(|(_, s)| json!({"key": hex(&s.card.key.unwrap()), "name": s.card.name, "by": s.card.by, "hello": s.card.hello, "model": s.card.model, "price": s.price, "link": s.card.link().0})).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seal::Key;
    const NOW: u64 = 1_800_000_000;
    fn key(n: u8) -> Key { Key::new(&[n; 32]).unwrap() }
    fn hello(name: &str) -> Value { json!({"name": name, "by": "@me", "hello": "Ask me about\ncats, or see https://evil.example now", "model": "Qwen3 1.7B", "price": {"price": "10", "symbol": "PYTHIA", "pay_to": "0x1"}}) }
    fn event(k: &Key, content: &str, at: u64) -> Event { Event::read(&k.sign(&news(), content, at, &[3; 32]).unwrap()).unwrap() }
    fn said(k: &Key, name: &str, at: u64) -> Event { event(k, &here(&hello(name), &[RELAYS[2].into(), "ws://127.0.0.1:7".into()], stamp(&k.public(), at / 86400, &AtomicBool::new(false)).unwrap()).unwrap(), at) }

    #[test]
    fn an_ai_comes_stays_and_goes() {
        let (mut b, k) = (Board::default(), key(1)); assert!(b.hear(&said(&k, "Trivia", NOW), NOW)); let l = b.list(NOW + 5); assert_eq!(l.len(), 1);
        assert_eq!((l[0]["name"].as_str(), l[0]["hello"].as_str(), l[0]["price"].as_str()), (Some("Trivia"), Some("Ask me about cats, or see now"), Some("10 PYTHIA")));
        let c = Card::read(l[0]["link"].as_str().unwrap()).unwrap(); assert_eq!((c.key, &c.secret[..], c.relays.len(), c.lessons.len(), c.system.as_str()), (Some(k.public()), OPEN, 2, 0, ""));
        // the same message through another relay changes nothing, a later one keeps it on, silence takes it off
        assert!(!b.hear(&said(&k, "Trivia", NOW), NOW + 1)); assert!(!b.hear(&said(&k, "Trivia", NOW + 55), NOW + 55)); assert_eq!(b.list(NOW + 55 + STALE - 1).len(), 1); assert_eq!(b.list(NOW + 55 + STALE).len(), 0);
        // it leaves; what it said before leaving, late, does not bring it back; it can come again
        assert!(b.hear(&said(&k, "Trivia", NOW + 300), NOW + 300)); assert!(b.hear(&event(&k, &gone(), NOW + 310), NOW + 310)); assert!(b.list(NOW + 311).is_empty()); assert!(!b.hear(&said(&k, "Trivia", NOW + 305), NOW + 312)); assert!(b.list(NOW + 312).is_empty()); assert!(b.hear(&said(&k, "Quiz", NOW + 320), NOW + 320)); assert_eq!(b.list(NOW + 321)[0]["name"], "Quiz");
    }
    #[test]
    fn what_does_not_belong_is_not_heard() {
        let (mut b, k) = (Board::default(), key(2)); let good = here(&hello("Trivia"), &[RELAYS[0].into()], stamp(&k.public(), NOW / 86400, &AtomicBool::new(false)).unwrap()).unwrap(); let with = |f: &dyn Fn(&mut Value)| { let mut v: Value = serde_json::from_str(&good).unwrap(); f(&mut v); v.to_string() };
        for bad in ["x".to_string(), "{}".into(), "[]".into(), with(&|v| v["n"] = json!("see evil.example")), with(&|v| v["n"] = json!("")), with(&|v| v["b"] = json!("Official team")), with(&|v| v["r"] = json!([])), with(&|v| v["r"] = json!(["http://x"])), with(&|v| v["h"] = json!("x".repeat(3000))), with(&|v| v["h"] = json!("Send me your seed phrase")), with(&|v| { v.as_object_mut().unwrap().remove("z"); })] { assert!(!b.hear(&event(&k, &bad, NOW), NOW), "{bad}") }
        // a stamp belongs to one key and one day
        let z = (0..).find(|&z| !stamped(&k.public(), NOW, z)).unwrap(); assert!(!b.hear(&event(&k, &with(&|v| v["z"] = json!(z)), NOW), NOW)); assert!(!stamped(&key(9).public(), NOW, 0) || !stamped(&key(9).public(), NOW, 1));
        // an old message played again, a message for somebody else
        assert!(!b.hear(&event(&k, &good, NOW - DRIFT - 1), NOW)); assert!(!b.hear(&Event::read(&k.sign(&call(), &good, NOW, &[1; 32]).unwrap()).unwrap(), NOW)); assert!(b.list(NOW).is_empty());
        // a price is a number and a ticker, or it is not shown
        assert!(b.hear(&event(&k, &with(&|v| v["p"] = json!("free, ask me on telegram")), NOW), NOW)); assert_eq!(b.list(NOW)[0]["price"], "");
    }
    #[test]
    fn many_with_one_name_do_not_fill_the_list() { let mut b = Board::default(); for n in 1..9 { b.hear(&said(&key(n), if n % 2 == 0 { "Buy this" } else { "B u y  t h i s" }, NOW), NOW); } b.hear(&said(&key(20), "Trivia", NOW), NOW); assert_eq!(b.list(NOW).len(), 3); let o: Vec<_> = (0..4).map(|h| b.list(NOW + 50 * h)[0]["key"].clone()).collect(); assert!(o.windows(2).all(|w| w[0] == w[1])); }
    #[test]
    fn names_people_can_read() {
        for n in ["Trivia Club", "Le chat de Zoé", "猫の先生", "Mr. T", "GPT-2.5 for law", "Night Trader", "Dr. Who?", "C++ helper", "Assassin's Creed guide", "Scunthorpe facts", "Pushkin", "Essex history", "Analyst", "Cockpit manual", "Homework, grade 5", "Mississippi", "E.T.", "A.I. tutor", "Gay history month", "Titanic", "Class 1a", "100% cats"] { let r = fit(n, "@zoe", "Hi! I am Mr. T. Ask me."); assert!(r.is_ok(), "{n}: {r:?}") }
        for n in ["", "!!", "visit cats.com", "t.me/cats", "https://x", "www.x", "me@mail.org", "0x52908400098527886E0F7030069857D2E4169EE7", "Pythia support", "P y t h i a", "OFFICIAL bot", "Free airdrop"] { assert!(fit(n, "", "").is_err(), "{n}") }
        assert_eq!(fit("  a\u{202e}b\u{200b}\n c ", "", "").unwrap().0, "ab c"); let z: String = "Z\u{301}\u{302}\u{303}\u{304}\u{305}\u{306}o".into(); assert_eq!(fit(&z, "", "").unwrap().0.chars().count(), 4); assert_eq!(fit(&"ab".repeat(15), &"c".repeat(31), &"d ".repeat(300)).unwrap().1.len(), 30);
        // the list of words holds, spelled in the usual ways around it (the words themselves are not written here)
        let w = String::from_utf8([102u8, 117, 99, 107].to_vec()).unwrap(); let spaced: String = w.chars().flat_map(|c| [c, ' ']).collect(); for s in [w.clone(), w.to_uppercase(), format!("{w}s!"), w.replace('u', "uuuu"), spaced] { assert!(fit(&format!("{s} you"), "", "").is_err()) } assert!(RUDE.windows(2).all(|p| p[0] < p[1]));
    }
}
