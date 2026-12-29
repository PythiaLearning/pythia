//! A visitor's side, for the command line and the tests. A browser does the same with its own sockets.
use crate::{card::Card, hex, now, random, relay, seal::{Key, Line}, Res};
use serde_json::{json, Value};
use std::{collections::HashSet, sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc::{channel, Receiver, Sender}, Arc, Mutex}, time::{Duration, Instant}};

pub struct Guest { line: Arc<Line>, out: Vec<Sender<Value>>, up: Vec<Arc<AtomicBool>>, rx: Mutex<Receiver<Value>>, stop: Arc<AtomicBool> }
impl Guest {
    pub fn new(c: &Card) -> Res<Guest> {
        let them = c.key.ok_or("This AI is not shared from a computer.")?; let me = Key::new(&random())?; let public = hex(&me.public()); let line = Arc::new(Line::new(me, them, &c.secret, false)?);
        let (tx, rx) = channel(); let stop: Arc<AtomicBool> = Arc::default(); let seen = Arc::new(Mutex::new(HashSet::new())); let (mut out, mut up) = (vec![], vec![]);
        for url in &c.relays {
            let (a, b) = channel(); let u: Arc<AtomicBool> = Arc::default(); let (tx, line, seen, stop, public, url, u2) = (tx.clone(), line.clone(), seen.clone(), stop.clone(), public.clone(), url.clone(), u.clone());
            std::thread::spawn(move || relay::run(url, public, None, b, stop, u2, |e| if e.from == line.them && seen.lock().unwrap().insert(e.id) { if let Some(v) = line.open(&e).ok().and_then(|t| serde_json::from_str(&t).ok()) { let _ = tx.send(v); } })); out.push(a); up.push(u);
        }
        Ok(Guest { line, out, up, rx: Mutex::new(rx), stop })
    }
    pub fn send(&self, v: Value) -> Res<()> { let e = self.line.send(&v.to_string(), now(), &random())?; for (o, _) in self.out.iter().zip(&self.up).filter(|(_, u)| u.load(SeqCst)) { let _ = o.send(e.clone()); } Ok(()) }
    pub fn next(&self, wait: Duration) -> Option<Value> { self.rx.lock().unwrap_or_else(|e| e.into_inner()).recv_timeout(wait).ok() }
    /// Says hello on every relay until the computer answers. None when it does not: it is off, or not sharing.
    pub fn hello(&self, wait: Duration) -> Option<Value> {
        let t0 = Instant::now(); let mut said = vec![false; self.up.len()];
        while t0.elapsed() < wait {
            for k in 0..self.up.len() { if !said[k] && self.up[k].load(SeqCst) { said[k] = true; if let Ok(e) = self.line.send(&json!({"t": "hi"}).to_string(), now(), &random()) { let _ = self.out[k].send(e); } } }
            if let Some(v) = self.next(Duration::from_millis(60)) { if v["t"] == "here" { return Some(v) } if v["t"] == "away" { return None } }
        }
        None
    }
    /// Asks, and hands over the text as it arrives (all of it each time). Returns the last message.
    pub fn ask(&self, turns: &Value, on: &mut dyn FnMut(&str)) -> Res<Value> {
        let id = hex(&random::<6>()); self.send(json!({"t": "ask", "id": id, "turns": turns}))?; let mut text = String::new(); let mut quiet = Instant::now();
        loop {
            let Some(v) = self.next(Duration::from_millis(500)) else { if quiet.elapsed().as_secs() > 90 { return Err("No answer: the maker's computer went quiet.".into()) } continue }; quiet = Instant::now();
            if v["t"] == "away" { return Err("The maker stopped sharing.".into()) } if v["id"] != id.as_str() { continue }
            match v["t"].as_str() {
                Some("say") => { let (at, s) = (v["at"].as_u64().unwrap_or(0) as usize, v["s"].as_str().unwrap_or("")); if at <= text.chars().count() { text = text.chars().take(at).chain(s.chars()).collect(); on(&text) } }
                Some("done") | Some("pay") => return Ok(v), Some("no") => return Err(v["why"].as_str().unwrap_or("It did not answer.").chars().take(300).collect()), _ => {}
            }
        }
    }
}
impl Drop for Guest { fn drop(&mut self) { self.stop.store(true, SeqCst) } }
