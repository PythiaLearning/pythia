//! `pythia share`: a link to the AI on this computer, and `pythia talk`: the other end of it.
use crate::*;
use pythia_core::generate::Session;
use pythia_gpu::GSession;
use pythia_link::{card::{self, Card}, guest::Guest, host::{self, Host, Limits, Maker}, network, pay::{self, Pay}, seal::Key, watch::Watch, RELAYS};
use pythia_read::skill::Deck;
use serde_json::{json, Value};
use std::{sync::{Arc, Mutex}, time::Duration};

struct Mine { tok: Tokenizer, m: Model, gm: Option<GpuModel>, se: Session, gs: Option<GSession> }
struct Shared { x: Mutex<Mine>, /** the skills it answers a visitor with */ deck: Option<Arc<Deck>>, tpl: ChatTemplate, stop: Vec<u32>, max_pos: usize, held: f32, max: usize, temp: f32, card: Card, pay: Option<Arc<Mutex<Pay>>> }

impl Maker for Shared {
    fn hello(&self) -> Option<Value> { let c = &self.card; Some(json!({"name": c.name, "by": c.by, "hello": c.hello, "model": c.model, "price": self.pay.as_ref().map(|p| pay::lock(p).terms())})) }
    fn may(&self, guest: &str, m: &Value, take: bool) -> Option<Value> { pay::gate(self.pay.as_deref()?, guest, m, take) }
    fn answer(&self, turns: &[Value], on: &mut dyn FnMut(&str) -> bool) -> Result<Value, String> {
        let mut x = self.x.lock().unwrap_or_else(|e| e.into_inner()); let Mine { tok, m, gm, se, gs } = &mut *x; let mut from = 0;
        let found = self.deck.as_ref().and_then(|d| d.lay_for(turns, !self.card.system.is_empty(), m.n_params() < 1_000_000_000)); if let Some(t) = found.as_ref().and_then(|f| f.word.as_ref()) { on(t); return Ok(json!({"text": t, "tok_s": 0.0})) } let turns = found.as_ref().map_or(turns, |f| &f.said);
        let ids = loop {
            let mut v: Vec<Value> = turns[from..].to_vec(); if !self.card.system.is_empty() { v.insert(0, json!({"role": "system", "content": self.card.system})) }
            let ids = tok.encode(&self.tpl.render(&Value::Array(v), None, true)?, false); if ids.len() + 64 < self.max_pos { break ids }
            if from + 2 >= turns.len() { return Err("This is too long for the model.".into()) } from += 2;
        };
        let max = self.max.min(self.max_pos - ids.len() - 1); let s = Sampler { temperature: self.temp, top_k: 50, top_p: 0.9, repeat_penalty: self.held }; let seed = u64::from_le_bytes(pythia_link::random()); let (mut acc, mut t0) = (vec![], None);
        let mut f = |t: u32| { t0.get_or_insert_with(Instant::now); acc.push(t); on(tok.decode(&acc, true).trim_end_matches('\u{FFFD}')) };
        let out = match (gm.as_mut(), gs.as_mut()) { (Some(g), Some(q)) => g.generate_in(q, &ids, max, &s, seed, &self.stop, &mut f).0, _ => generate_in(m, se, &ids, max, &s, seed, &self.stop, &mut f).0 };
        Ok(json!({"text": tok.decode(&out, true).trim(), "tok_s": (out.len().saturating_sub(1)) as f64 / t0.map_or(1.0, |t| t.elapsed().as_secs_f64().max(1e-6))}))
    }
}

/// The key of this AI, kept so that its link stays the same from one day to the next.
fn keys(file: &Path, relays: &[String]) -> ([u8; 32], Vec<u8>, Vec<String>) {
    if let Some(v) = fs::read_to_string(file).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
        if let (Ok(k), Ok(s)) = (pythia_link::unhex(v["key"].as_str().unwrap_or("")), pythia_link::unhex::<16>(v["secret"].as_str().unwrap_or(""))) { return (k, s.to_vec(), v["relays"].as_array().into_iter().flatten().filter_map(|r| r.as_str().map(String::from)).collect()) }
        die(&format!("{} is not a share file; pass --keep with another name", file.display()))
    }
    eprintln!("looking for relays that work from here…"); let r = if relays.is_empty() { host::pick(&RELAYS, 4) } else { relays.to_vec() }; if r.is_empty() { die("no relay can be reached; check the connection") }
    let (k, s): ([u8; 32], [u8; 16]) = (pythia_link::random(), pythia_link::random()); let v = json!({"about": "The key of an AI shared with Pythia. Whoever has this file can answer in its place.", "key": pythia_link::hex(&k), "secret": pythia_link::hex(&s), "relays": r});
    let mut o = fs::OpenOptions::new(); o.write(true).create_new(true); #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; o.mode(0o600); }
    o.open(file).and_then(|mut f| f.write_all(serde_json::to_string_pretty(&v).unwrap().as_bytes())).unwrap_or_else(|e| die(&format!("{}: {e}", file.display()))); (k, s.to_vec(), r)
}

pub fn share(a: &Args) {
    let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_to_answer(dir, a); let tpl = template(dir); if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
    let own: Vec<String> = a.s("relay").map(|r| r.split(',').map(String::from).collect()).unwrap_or_default(); let (key, secret, relays) = keys(Path::new(a.s("keep").unwrap_or("pythia-share.json")), &own); let base = run_name(&a.pos[1]);
    let lessons = a.s("adapter").filter(|_| !a.has("no-lessons")).and_then(|d| fs::read_to_string(Path::new(d).join("lessons.jsonl")).ok()).map(|t| card::lessons(&t)).unwrap_or_default();
    let card = Card { name: a.s("name").map_or_else(|| base.clone(), String::from), by: a.s("by").unwrap_or("").into(), hello: a.s("hello").unwrap_or("").into(), model: base, system: a.s("system").unwrap_or("").into(), lessons, key: Some(ok(Key::new(&key)).public()), secret: secret.clone(), relays: relays.clone() };
    let pay = a.s("price").map(|p| { let to = a.s("pay-to").unwrap_or_else(|| die("--price needs --pay-to 0xYOUR_WALLET, where the payments arrive"));
        Arc::new(Mutex::new(ok(Pay::open(Arc::new(pay::Rpc::new(a.s("rpc").unwrap_or(pay::RPC))), a.u("chain-id", pay::CHAIN as usize) as u64, a.s("token").unwrap_or(pay::TOKEN), to, p, PathBuf::from(a.s("ledger").unwrap_or("pythia-earnings.json")))))) });
    if let Some(p) = pay.clone() { std::thread::spawn(move || pay::watch(&p)); }
    let (stop, max_pos, held) = (tpl.stop_tokens(&tok, &m.cfg.eos), m.cfg.max_pos, m.held_back()); let gm = gpu_fmt(a).map(|f| gpu_model(&mut m, f)); let (se, gs) = (Session::new(&m), gm.as_ref().map(|g| g.session())); let (link, n) = card.link();
    println!("{} is shared. This is its link:\n\n{link}\n", card.name);
    if n > 0 { println!("The link holds {n} of the answers you taught it: anyone who has it can read them. With --no-lessons they stay here.") }
    let deck = Some(()).filter(|_| !a.has("no-skills")).and_then(|_| Deck::open(a.s("adapter").map_or(dir.as_path(), Path::new)));
    if let Some(d) = &deck { println!("It answers with its skills too: {}. Visitors can get everything that is in them. With --no-skills they stay here.", d.skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")) }
    if let Some(p) = &pay { println!("Each answer costs {}, paid to {}.", pay::lock(p).price_text(), a.s("pay-to").unwrap()) }
    let open = a.has("network"); if open { if let Err(e) = network::fit(&card.name, &card.by, &card.hello) { die(&e) } println!("It is on the network: anyone can find it, at pythialearning.fun/#/network or with  pythia network , and what they ask is answered here.") }
    println!("It answers while this window is open. Ctrl+C stops it.");
    let h = ok(Host::start(key, secret, relays, Limits::default(), Arc::new(Shared { x: Mutex::new(Mine { tok, m, gm, se, gs }), deck, tpl, stop, max_pos, held, max: a.u("max", 500), temp: a.f("temp", 0.7) as f32, card, pay }))); h.network(open); let mut last = String::new();
    loop { std::thread::sleep(Duration::from_secs(1)); let s = h.stats(); let now = format!("{} relays · {} visitors · {} questions{}", s.relays, s.visitors, s.questions, if s.waiting > 0 { format!(" · {} waiting", s.waiting) } else { String::new() }); if now != last { eprintln!("{now}"); last = now } }
}

pub fn talk(link: &str) {
    let c = ok(Card::read(link)); let g = ok(Guest::new(&c)); eprintln!("looking for {}…", c.name);
    let h = g.hello(Duration::from_secs(10)).unwrap_or_else(|| die(&format!("{} is not answering: its computer is off, or it is not shared right now", c.name)));
    eprintln!("{}{} · {} · it answers from its maker's computer, who could read what you write · empty line to quit", c.name, if c.by.is_empty() { String::new() } else { format!(" by {}", c.by) }, c.model);
    if !h["card"]["price"].is_null() { die("this one is paid per answer; open its link in a browser") } if !c.hello.is_empty() { println!("\n{}", c.hello) } let mut turns: Vec<Value> = vec![];
    loop {
        eprint!("\n> "); let mut q = String::new(); if std::io::stdin().read_line(&mut q).unwrap_or(0) == 0 || q.trim().is_empty() { break } turns.push(json!({"role": "user", "content": q.trim()})); let mut shown = 0;
        match g.ask(&json!(turns), &mut |t| { print!("{}", t.chars().skip(shown).collect::<String>()); shown = t.chars().count(); std::io::stdout().flush().ok(); }) {
            Ok(v) => { let t = v["text"].as_str().unwrap_or("").to_string(); println!("{}", t.chars().skip(shown).collect::<String>()); turns.push(json!({"role": "assistant", "content": t})) } Err(e) => { eprintln!("{e}"); turns.pop(); }
        }
    }
}

/// `pythia network`: who is there right now, and a line to one of them.
pub fn around(a: &Args) {
    let own: Vec<String> = a.s("relay").map(|r| r.split(',').map(String::from).collect()).unwrap_or_else(|| RELAYS.iter().map(|r| r.to_string()).collect()); let w = ok(Watch::start(&own)); eprintln!("listening…"); let t0 = Instant::now();
    // those who are there answer within two or three seconds of being asked
    loop { std::thread::sleep(Duration::from_millis(200)); let up = w.list().1; let s = t0.elapsed().as_secs(); if s >= 5 && up > 0 || s >= 12 { break } } let (l, up) = w.list();
    if a.has("json") { println!("{}", serde_json::to_string_pretty(&l).unwrap()); return } if up == 0 { die("no relay can be reached; check the connection") } if l.is_empty() { println!("Nobody is on the network right now. Yours could be the first:  pythia share <model> --network"); return }
    let s = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_string(); println!();
    for (i, v) in l.iter().enumerate() { let mut d = vec![]; if !s(v, "by").is_empty() { d.push(format!("by {}", s(v, "by"))) } if !s(v, "model").is_empty() { d.push(s(v, "model")) } d.push(if s(v, "price").is_empty() { "free".into() } else { format!("{} an answer", s(v, "price")) }); println!("  {:>2}  {}  ({})", i + 1, s(v, "name"), d.join(", ")); if !s(v, "hello").is_empty() { println!("      {}", s(v, "hello")) } }
    println!("\nThese were made by people we do not know, on their own computers, and they can read what you ask. Never give a key, a password or a phrase."); if !std::io::IsTerminal::is_terminal(&std::io::stdin()) && !a.has("ask") { return }
    eprint!("\nTalk to which one? A number, or nothing to leave: "); let mut q = String::new(); std::io::stdin().read_line(&mut q).ok(); if let Some(v) = q.trim().parse::<usize>().ok().and_then(|n| l.get(n.wrapping_sub(1))) { drop(w); talk(&s(v, "link")) }
}
