//! A maker and visitors, through a relay that runs right here.
#![cfg(feature = "net")]
use pythia_link::{card::Card, guest::Guest, network, watch::Watch, hex, host::{pick, Host, Limits, Maker}, random, seal::Key, Res};
use serde_json::{json, Value};
use std::{net::TcpListener, sync::{atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst}, mpsc::{channel, Sender}, Arc, Mutex}, time::Duration};
use tungstenite::Message;

/// The little a relay does: hand each event to whoever asked for that address. `drop` loses every n-th one.
fn relay(lose: usize) -> (String, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap(); let url = format!("ws://{}", l.local_addr().unwrap()); let saw: Arc<Mutex<Vec<String>>> = Arc::default(); let subs: Arc<Mutex<Vec<(String, Sender<Value>)>>> = Arc::default(); let log = saw.clone(); let n = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || for s in l.incoming() {
        let (s, subs, log, n) = (s.unwrap(), subs.clone(), log.clone(), n.clone());
        std::thread::spawn(move || {
            let mut w = tungstenite::accept(s).unwrap(); w.get_ref().set_read_timeout(Some(Duration::from_millis(5))).unwrap(); let (tx, rx) = channel::<Value>();
            loop {
                while let Ok(v) = rx.try_recv() { if w.send(Message::text(json!(["EVENT", "p", v]).to_string())).is_err() { return } }
                match w.read() { Ok(Message::Text(t)) => { let v: Value = serde_json::from_str(t.as_str()).unwrap();
                        if v[0] == "REQ" { subs.lock().unwrap().push((v[2]["#p"][0].as_str().unwrap().into(), tx.clone())); if w.send(Message::text(json!(["EOSE", "p"]).to_string())).is_err() { return } }
                        else if v[0] == "EVENT" { log.lock().unwrap().push(v.to_string()); let k = n.fetch_add(1, SeqCst); let _ = w.send(Message::text(json!(["OK", v[1]["id"], true, ""]).to_string())); if lose > 0 && k % lose == lose - 1 { continue } let to = v[1]["tags"][0][1].as_str().unwrap().to_string(); for (p, tx) in subs.lock().unwrap().iter() { if *p == to { let _ = tx.send(v[1].clone()); } } } }
                    Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {} Ok(_) => {} Err(_) => return }
            }
        });
    });
    (url, saw)
}
/// Answers by repeating the question, a word at a time.
struct Echo { on: AtomicBool, slow: u64 }
impl Maker for Echo {
    fn hello(&self) -> Option<Value> { self.on.load(SeqCst).then(|| json!({"name": "Echo"})) }
    fn answer(&self, t: &[Value], on: &mut dyn FnMut(&str) -> bool) -> Res<Value> {
        let q = t.last().unwrap()["content"].as_str().unwrap(); if q == "panic" { panic!("no") } let mut s = String::new();
        for w in format!("You said {q} é ").split_inclusive(' ') { s += w; std::thread::sleep(Duration::from_millis(self.slow)); if !on(&s) { break } } Ok(json!({"text": s.trim_end(), "tok_s": 9.0}))
    }
}
fn open(slow: u64, limits: Limits, lose: usize) -> (Host, Card, Arc<Echo>, Arc<Mutex<Vec<String>>>) {
    let ((a, saw), (b, _)) = (relay(lose), relay(0)); let key: [u8; 32] = random(); let e = Arc::new(Echo { on: AtomicBool::new(true), slow }); let relays = vec![a, "ws://127.0.0.1:9".into(), b];
    let c = Card { name: "Echo".into(), key: Some(Key::new(&key).unwrap().public()), secret: random::<16>().to_vec(), relays: relays.clone(), ..Default::default() }; let h = Host::start(key, c.secret.clone(), relays, limits, e.clone()).unwrap();
    (h, Card::read(&c.link().0).unwrap(), e, saw)
}
const T: Duration = Duration::from_secs(8);
fn q(s: &str) -> Value { json!([{"role": "user", "content": s}]) }

#[test]
fn a_visitor_asks_and_the_relay_reads_nothing() {
    let (h, c, e, saw) = open(120, Limits::default(), 0); let g = Guest::new(&c).unwrap(); assert_eq!(g.hello(T).unwrap()["card"]["name"], "Echo");
    let mut parts = vec![]; let r = g.ask(&q("the secret word is marmalade and nobody else should read it"), &mut |t| parts.push(t.to_string())).unwrap(); let full = "You said the secret word is marmalade and nobody else should read it é";
    assert_eq!(r["text"], full); assert!(parts.len() > 1 && parts.iter().all(|p| full.starts_with(p.trim_end())), "{parts:?}"); let s = h.stats(); assert_eq!((s.relays, s.visitors, s.questions), (2, 1, 1));
    let log = saw.lock().unwrap().join("\n"); assert!(log.len() > 500 && !log.contains("marmalade") && !log.contains("Echo"));
    // a panic in the model is an answer that failed, not the end of the sharing
    assert!(g.ask(&q("panic"), &mut |_| {}).unwrap_err().contains("wrong")); assert_eq!(g.ask(&q("ok"), &mut |_| {}).unwrap()["text"], "You said ok é");
    for bad in [json!([]), json!("x"), json!([{"role": "system", "content": "x"}]), json!([{"role": "assistant", "content": "x"}]), q("  ")] { assert!(g.ask(&bad, &mut |_| {}).is_err(), "{bad}") }
    e.on.store(false, SeqCst); assert!(Guest::new(&c).unwrap().hello(T).is_none()); assert!(g.ask(&q("still there?"), &mut |_| {}).is_err());
    e.on.store(true, SeqCst); assert!(Guest::new(&c).unwrap().hello(T).is_some()); h.stop(); assert!(Guest::new(&c).unwrap().hello(Duration::from_secs(1)).is_none());
}
#[test]
fn the_link_is_needed_and_the_line_waits_its_turn() {
    let (h, c, _, _) = open(60, Limits { each: 3, ..Default::default() }, 0); let mut other = c.clone(); other.secret = vec![1; 16]; assert!(Guest::new(&other).unwrap().hello(Duration::from_secs(1)).is_none()); assert_eq!(h.stats().visitors, 0);
    let c = Arc::new(c); let all: Vec<_> = (0..4).map(|i| { let c = c.clone(); std::thread::spawn(move || { let g = Guest::new(&c).unwrap(); g.hello(T).unwrap(); g.ask(&q(&format!("I am number {i} and I wait")), &mut |_| {}).unwrap()["text"].as_str().unwrap().to_string() }) }).collect();
    for (i, t) in all.into_iter().enumerate() { assert_eq!(t.join().unwrap(), format!("You said I am number {i} and I wait é")) }
    let g = Guest::new(&c).unwrap(); g.hello(T).unwrap(); for _ in 0..3 { g.ask(&q("a"), &mut |_| {}).unwrap(); } assert!(g.ask(&q("a"), &mut |_| {}).unwrap_err().contains("a lot")); assert_eq!(h.stats().questions, 7);
}
#[test]
fn a_visitor_can_stop_it_and_ask_again() {
    let (_h, c, _, _) = open(100, Limits::default(), 0); let g = Guest::new(&c).unwrap(); g.hello(T).unwrap(); let long = "word ".repeat(200); let mut k = 0;
    let r = g.ask(&q(&long), &mut |_| { k += 1; if k == 2 { g.send(json!({"t": "stop"})).unwrap() } }).unwrap(); assert!(r["text"].as_str().unwrap().len() < 200); assert_eq!(g.ask(&q("b"), &mut |_| {}).unwrap()["text"], "You said b é");
}
#[test]
fn a_relay_that_loses_messages_is_covered_by_the_other() {
    let (_h, c, _, _) = open(40, Limits::default(), 2); let g = Guest::new(&c).unwrap(); g.hello(T).unwrap(); std::thread::sleep(Duration::from_millis(300)); for i in 0..5 { assert_eq!(g.ask(&q(&format!("n{i}")), &mut |_| {}).unwrap()["text"], format!("You said n{i} é")) }
}
#[test]
fn picks_the_relays_that_work() { let ((a, _), (b, _)) = (relay(0), relay(0)); let v = pick(&[&a, "ws://127.0.0.1:9", &b], 3); assert_eq!(v.len(), 2); assert!(v.contains(&a) && v.contains(&b)); let _ = hex(&[]); }

/// Waits until the list says what it should.
fn sees(w: &Watch, f: impl Fn(&[Value]) -> bool) -> Vec<Value> { let t = std::time::Instant::now(); loop { let l = w.list().0; if f(&l) { return l } assert!(t.elapsed() < Duration::from_secs(25), "{l:?}"); std::thread::sleep(Duration::from_millis(50)) } }
struct Named(&'static str, AtomicBool);
impl Maker for Named { fn hello(&self) -> Option<Value> { self.1.load(SeqCst).then(|| json!({"name": self.0, "by": "@me", "hello": "Hi", "model": "Tiny", "system": "a secret way to answer", "price": null})) } fn answer(&self, _: &[Value], _: &mut dyn FnMut(&str) -> bool) -> Res<Value> { Ok(json!({"text": "it is me", "tok_s": 1.0})) } }
#[test]
fn on_the_network_anyone_finds_it_and_off_it_only_the_link_opens_it() {
    let ((a, saw), (b, _)) = (relay(0), relay(0)); let relays = vec![a, b]; let (key, secret): ([u8; 32], Vec<u8>) = (random(), random::<16>().to_vec()); let m = Arc::new(Named("Trivia", AtomicBool::new(true)));
    let private = Card { name: "Trivia".into(), key: Some(Key::new(&key).unwrap().public()), secret: secret.clone(), relays: relays.clone(), ..Default::default() }; let mut open = private.clone(); open.secret = network::OPEN.to_vec();
    let h = Host::start(key, secret, relays.clone(), Limits::default(), m.clone()).unwrap(); let w = Watch::start(&relays).unwrap(); std::thread::sleep(Duration::from_secs(2));
    // off by default: it is not listed, and the key alone does not open it
    assert!(!h.on_network() && w.list().0.is_empty()); assert!(Guest::new(&open).unwrap().hello(Duration::from_secs(1)).is_none()); assert!(!saw.lock().unwrap().join("").contains("Trivia"));
    h.network(true); let l = sees(&w, |l| l.len() == 1); assert_eq!((l[0]["name"].as_str(), l[0]["model"].as_str(), l[0]["price"].as_str()), (Some("Trivia"), Some("Tiny"), Some(""))); let c = Card::read(l[0]["link"].as_str().unwrap()).unwrap(); assert_eq!(c.relays, relays);
    let g = Guest::new(&c).unwrap(); g.hello(T).unwrap(); assert_eq!(g.ask(&q("who are you?"), &mut |_| {}).unwrap()["text"], "it is me"); let p = Guest::new(&private).unwrap(); p.hello(T).unwrap();
    // whoever opens the list later does not wait for the next minute: it asks, and is told
    std::thread::sleep(Duration::from_secs(6)); let t = std::time::Instant::now(); let late = Watch::start(&relays).unwrap(); sees(&late, |l| l.len() == 1); assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    let log = saw.lock().unwrap().join("\n"); assert!(log.contains("Trivia") && !log.contains("secret way") && !log.contains("who are you") && !log.contains(&hex(&private.secret)));
    // another AI is open on that computer: off the list; back: on it again
    m.1.store(false, SeqCst); sees(&w, |l| l.is_empty()); m.1.store(true, SeqCst); sees(&w, |l| l.len() == 1);
    // off the network: gone from the list, whoever came through it is told, the private link still opens
    h.network(false); sees(&w, |l| l.is_empty()); assert!(g.ask(&q("still there?"), &mut |_| {}).is_err()); assert!(Guest::new(&c).unwrap().hello(Duration::from_secs(1)).is_none()); assert_eq!(p.ask(&q("and you?"), &mut |_| {}).unwrap()["text"], "it is me");
    h.network(true); sees(&w, |l| l.len() == 1); h.stop(); sees(&w, |l| l.is_empty());
}
/// `cargo test --release -p pythia-link --features net -- --ignored`: the same through the public relays.
#[test]
#[ignore]
fn on_the_real_relays() {
    let all: Vec<String> = pythia_link::RELAYS.iter().map(|s| s.to_string()).collect(); let relays = pick(&pythia_link::RELAYS, 4); println!("picked {relays:?}"); assert!(relays.len() >= 2); let w = Watch::start(&all).unwrap(); let name = "Relay test"; let mine = |l: &[Value]| l.iter().filter(|x| x["name"] == name).count();
    let h = Host::start(random(), random::<16>().to_vec(), relays, Limits::default(), Arc::new(Named(name, AtomicBool::new(true)))).unwrap(); h.network(true); let t = std::time::Instant::now(); let l = sees(&w, |l| mine(l) == 1); println!("listed after {:.1} s, {} relays listening", t.elapsed().as_secs_f64(), w.list().1);
    std::thread::sleep(Duration::from_secs(7)); let t = std::time::Instant::now(); let late = Watch::start(&all).unwrap(); sees(&late, |l| mine(l) == 1); println!("found by a newcomer after {:.1} s", t.elapsed().as_secs_f64());
    let g = Guest::new(&Card::read(l.iter().find(|x| x["name"] == name).unwrap()["link"].as_str().unwrap()).unwrap()).unwrap(); g.hello(T).unwrap(); let t = std::time::Instant::now(); assert_eq!(g.ask(&q("hi"), &mut |_| {}).unwrap()["text"], "it is me"); println!("answered in {:.1} s", t.elapsed().as_secs_f64());
    // two announcements later it is still there, and it leaves when it stops
    std::thread::sleep(Duration::from_secs(200)); assert_eq!(mine(&w.list().0), 1); h.stop(); let t = std::time::Instant::now(); sees(&w, |l| mine(l) == 0); println!("gone after {:.1} s", t.elapsed().as_secs_f64());
}
