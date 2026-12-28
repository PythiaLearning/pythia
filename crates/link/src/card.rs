//! The card of a shared AI, small enough to live in a link: who it is, what it was taught, where it answers.
use crate::{b64, unb64, Res, RELAYS};
use serde_json::{json, Value};

/// Where links open. Everything after the # stays in the browser: it is never sent to the site.
pub const SITE: &str = "https://pythialearning.fun/#/meet/";
/// Longest link that messengers and social networks still take whole.
pub const LONGEST: usize = 3800;
const MOST_LESSONS: usize = 24;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Card {
    pub name: String,
    /// who made it, as they want to be called
    pub by: String,
    /// its first words
    pub hello: String,
    /// the model it runs on, for people to read
    pub model: String,
    /// how it was told to answer
    pub system: String,
    /// conversations it was taught, each a list of turns that starts with a question and ends with the answer it learned
    pub lessons: Vec<Vec<String>>,
    /// the key and the secret of the computer that answers, and the relays it listens on
    pub key: Option<[u8; 32]>, pub secret: Vec<u8>, pub relays: Vec<String>,
}

fn clip(v: &Value, n: usize) -> String { v.as_str().unwrap_or("").trim().chars().filter(|c| !c.is_control() || *c == '\n').take(n).collect() }
/// A relay is a secure address, or one on this same computer for tests.
pub(crate) fn relay(v: &Value) -> Option<String> {
    if let Some(i) = v.as_u64() { return RELAYS.get(i as usize).map(|s| s.to_string()) }
    v.as_str().filter(|s| s.len() < 120 && (s.starts_with("wss://") || s.starts_with("ws://127.0.0.1:")) && !s.contains(|c: char| c.is_whitespace() || c.is_control())).map(String::from)
}

impl Card {
    pub fn json(&self) -> Value { json!({"name": self.name, "by": self.by, "hello": self.hello, "model": self.model, "system": self.system, "lessons": self.lessons, "key": self.key.map(|k| crate::hex(&k)), "secret": crate::hex(&self.secret), "relays": self.relays}) }
    fn pack(&self) -> String {
        let mut o = serde_json::Map::new(); let mut put = |k: &str, v: Value| if v != "" && v != json!([]) { o.insert(k.into(), v); };
        put("n", json!(self.name)); put("b", json!(self.by)); put("h", json!(self.hello)); put("m", json!(self.model)); put("y", json!(self.system)); put("t", json!(self.lessons));
        if let Some(k) = self.key { put("k", json!(b64(&k))); put("s", json!(b64(&self.secret))); put("r", self.relays.iter().map(|r| RELAYS.iter().position(|x| x == r).map_or(json!(r), |i| json!(i))).collect()) }
        format!("1{}", b64(&miniz_oxide::deflate::compress_to_vec(Value::Object(o).to_string().as_bytes(), 10)))
    }
    /// The link, and how many of the lessons it holds: a link that is too long would be cut by whoever carries
    /// it, so the oldest lessons stay out first.
    pub fn link(&self) -> (String, usize) {
        let mut c = self.clone(); c.lessons.retain(|l| l.len() >= 2 && l.len() % 2 == 0); if c.lessons.len() > MOST_LESSONS { c.lessons.drain(..c.lessons.len() - MOST_LESSONS); }
        loop { let l = SITE.to_string() + &c.pack(); if l.len() <= LONGEST || c.lessons.is_empty() { return (l, c.lessons.len()) } c.lessons.remove(0); }
    }
    /// Reads a link, or only its last part. Everything in it was written by a stranger: sizes are capped here,
    /// and it is only ever text.
    pub fn read(s: &str) -> Res<Card> {
        let s = s.trim(); let s = s.rsplit_once("#/meet/").map_or(s, |x| x.1); let bad = || "This is not a Pythia link, or it was cut on the way.".to_string();
        let z = s.strip_prefix('1').filter(|z| z.len() <= 2 * LONGEST).ok_or_else(bad)?; let j = miniz_oxide::inflate::decompress_to_vec_with_limit(&unb64(z).map_err(|_| bad())?, 64 << 10).map_err(|_| bad())?;
        let v: Value = serde_json::from_slice(&j).map_err(|_| bad())?; let name = clip(&v["n"], 60).replace('\n', " "); if name.is_empty() { return Err(bad()) }
        let lessons = v["t"].as_array().into_iter().flatten().take(MOST_LESSONS).filter_map(|l| { let l: Vec<String> = l.as_array()?.iter().map(|t| clip(t, 4000)).collect(); (l.len() >= 2 && l.len() % 2 == 0 && l.iter().all(|t| !t.is_empty())).then_some(l) }).collect();
        let key: Option<[u8; 32]> = v["k"].as_str().and_then(|k| unb64(k).ok()).and_then(|k| k.try_into().ok());
        Ok(Card { name, by: clip(&v["b"], 40).replace('\n', " "), hello: clip(&v["h"], 400), model: clip(&v["m"], 60).replace('\n', " "), system: clip(&v["y"], 2000), lessons,
            secret: v["s"].as_str().and_then(|k| unb64(k).ok()).filter(|s| s.len() <= 32).unwrap_or_default(), relays: if key.is_some() { v["r"].as_array().into_iter().flatten().filter_map(relay).take(5).collect() } else { vec![] }, key })
    }
}

/// What a trained version learned (`lessons.jsonl`), as turns for a card: one conversation for each answer.
pub fn lessons(jsonl: &str) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = vec![];
    for r in jsonl.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
        let mut said: Vec<String> = vec![];
        for m in r["messages"].as_array().into_iter().flatten() {
            let t = m["content"].as_str().unwrap_or("").trim().to_string();
            match m["role"].as_str() { Some("user") if said.len() % 2 == 0 && !t.is_empty() => said.push(t),
                Some("assistant") if said.len() % 2 == 1 && !t.is_empty() => { said.push(t); if m["weight"].as_f64() != Some(0.0) { out.retain(|l| *l != said); out.push(said.clone()) } }
                Some("system") => {} _ => break }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn card() -> Card { Card { name: "Trivia".into(), by: "@me".into(), hello: "Ask me about Robinhood Chain".into(), model: "Qwen3 1.7B".into(), system: "Be brief.".into(), lessons: vec![vec!["Who are you?".into(), "Trivia, I live on a PC.".into()], vec!["a".into(), "b".into(), "c".into(), "d".into()]], key: Some([7; 32]), secret: vec![1; 16], relays: vec![RELAYS[1].into(), "wss://my.relay".into()] } }
    #[test]
    fn a_link_carries_the_card() {
        let (l, n) = card().link(); assert!(l.starts_with(SITE) && l.len() < 420, "{} {l}", l.len()); assert_eq!(n, 2); assert_eq!(Card::read(&l).unwrap(), card()); assert_eq!(Card::read(l.rsplit('/').next().unwrap()).unwrap(), card());
        assert_eq!(Card::read(&format!("  {l}\n")).unwrap().name, "Trivia"); let bare = Card { name: "x".into(), ..Default::default() }; assert_eq!(Card::read(&bare.link().0).unwrap(), bare);
    }
    #[test]
    fn a_long_one_leaves_the_oldest_lessons_out() {
        let mut c = card(); c.lessons = (0..60).map(|i| vec![format!("question {i}"), (0..60).map(|k| format!("{:x} ", (i * 7919 + k * 104729) as u32 ^ 0x5bd1e995u32.wrapping_mul(k as u32 + i as u32))).collect::<String>().trim().to_string()]).collect();
        let (l, n) = c.link(); assert!(l.len() <= LONGEST && n > 2 && n <= MOST_LESSONS, "{} {n}", l.len()); let r = Card::read(&l).unwrap(); assert_eq!(r.lessons.len(), n); assert_eq!(r.lessons.last(), c.lessons.last());
    }
    #[test]
    fn nothing_a_stranger_writes_gets_through_whole() {
        let l = card().link().0; for s in ["", "hello", "https://pythialearning.fun/#/meet/", "https://pythialearning.fun/#/meet/1abc", &l[..l.len() - 9]] { assert!(Card::read(s).is_err(), "{s}") }
        let pack = |v: Value| "1".to_string() + &b64(&miniz_oxide::deflate::compress_to_vec(v.to_string().as_bytes(), 6)); assert!(Card::read(&pack(json!({"n": "x", "h": "y".repeat(100_000)}))).is_err()); assert!(Card::read(&pack(json!({"n": 5}))).is_err());
        let c = Card::read(&pack(json!({"n": "a\nb\u{7}".repeat(50), "k": b64(&[1; 32]), "r": ["http://evil", "ws://10.0.0.1:80", "wss://a b", 99, 0], "t": [["a"], ["a", "b"], "x", ["", "b"]], "s": b64(&[0; 99])}))).unwrap();
        assert!(c.name.chars().count() == 60 && !c.name.contains(['\n', '\u{7}'])); assert_eq!(c.relays, [RELAYS[0]]); assert_eq!(c.lessons, [["a", "b"]]); assert!(c.secret.is_empty());
    }
    #[test]
    fn lessons_are_read_from_a_version() {
        let j = [json!({"chat": "1", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 0}, {"role": "user", "content": "r"}, {"role": "assistant", "content": "b"}]}).to_string(), "junk".into(), json!({"messages": [{"role": "user", "content": "z"}, {"role": "assistant", "content": "y"}]}).to_string()].join("\n");
        assert_eq!(lessons(&j), [vec!["q", "a", "r", "b"], vec!["z", "y"]]);
    }
}
