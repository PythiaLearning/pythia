//! The maker's side: listens on the relays, puts the questions in line and answers them one at a time.
//! A visitor can only do one thing here: send text to the model and get text back.
use crate::{hex, network, now, random, relay, seal::{Event, Key, Line, DRIFT}, Res};
use serde_json::{json, Value};
use std::{collections::{HashMap, HashSet, VecDeque}, panic::{catch_unwind, AssertUnwindSafe}, sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc::{channel, Sender}, Arc, Condvar, Mutex, MutexGuard}, thread::JoinHandle, time::{Duration, Instant}};

/// What answers. `answer` runs on a thread of its own; `on` gets all the text so far and returns false to stop.
pub trait Maker: Send + Sync + 'static {
    /// Said to every visitor who arrives: {"name", "model", "by", "hello"}. None while it cannot answer.
    fn hello(&self) -> Option<Value>;
    fn answer(&self, turns: &[Value], on: &mut dyn FnMut(&str) -> bool) -> Res<Value>;
    /// Whether this visitor may ask (`Ok(None)`), or what they must be told first. `take` counts the answer.
    fn may(&self, _guest: &str, _m: &Value, _take: bool) -> Option<Value> { None }
}
#[derive(Clone)]
pub struct Limits { /** questions one visitor may ask in an hour */ pub each: usize, /** and all of them together */ pub all: usize, /** waiting at once */ pub line: usize, /** characters of conversation read */ pub chars: usize }
impl Default for Limits { fn default() -> Limits { Limits { each: 40, all: 400, line: 12, chars: 6000 } } }

#[derive(Clone, Default, Debug)]
pub struct Stats { pub relays: usize, pub visitors: usize, pub questions: usize, pub waiting: usize, pub answering: bool }

struct Guest { /** came through the network, not the link */ open: bool, line: Line, on: Vec<usize>, last: u64, asked: VecDeque<u64>, stop: Arc<AtomicBool> }
struct Job { guest: [u8; 32], id: String, turns: Vec<Value>, stop: Arc<AtomicBool> }
#[derive(Default)]
struct Room { guests: HashMap<[u8; 32], Guest>, seen: HashSet<[u8; 32]>, order: VecDeque<[u8; 32]>, jobs: VecDeque<Job>, asked: VecDeque<u64>, visitors: usize, questions: usize, busy: Option<([u8; 32], String)> }
struct Shared { me: Key, secret: Vec<u8>, limits: Limits, maker: Arc<dyn Maker>, room: Mutex<Room>, bell: Condvar, relays: Vec<String>, out: Vec<Sender<Value>>, up: Vec<Arc<AtomicBool>>, stop: Arc<AtomicBool>, /** on the network, and somebody just asked who is there */ net: Arc<AtomicBool>, called: AtomicBool, /** the network has been told it is there */ listed: AtomicBool }

pub struct Host { s: Arc<Shared>, threads: Vec<JoinHandle<()>> }

/// The conversation a visitor sends: who said what, in turns, the last part of it.
fn turns(v: &Value, chars: usize) -> Option<Vec<Value>> {
    let a = v.as_array()?; let mut out: Vec<Value> = vec![]; let mut n = 0;
    for m in a.iter().rev().take(40) {
        let (r, t) = (m["role"].as_str()?, m["content"].as_str()?.trim()); if !matches!(r, "user" | "assistant") || t.is_empty() { return None }
        n += t.chars().count(); if n > chars && !out.is_empty() { break } if n > 2 * chars { return None } out.push(json!({"role": r, "content": t}));
    }
    out.reverse(); while out.first().map_or(false, |m| m["role"] != "user") { out.remove(0); }
    (out.last()?["role"] == "user" && out.windows(2).all(|w| w[0]["role"] != w[1]["role"])).then_some(out)
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Room> { self.room.lock().unwrap_or_else(|e| e.into_inner()) }
    /// To the visitor, on the relays they were heard on last.
    fn tell(&self, r: &Room, to: &[u8; 32], v: Value) { if let Some(g) = r.guests.get(to) { if let Ok(e) = g.line.send(&v.to_string(), now(), &random()) { for &k in g.on.iter().take(2) { let _ = self.out[k].send(e.clone()); } } } }
    fn arrives(&self, k: usize, e: Event) {
        if e.at.abs_diff(now()) > DRIFT { return } if e.to == network::call() { self.called.store(true, SeqCst); return } if e.to != self.me.public() { return }
        let mut r = self.lock();
        // the same message comes through several relays: the first one counts, the others tell where they can be reached
        if let Some(g) = r.guests.get_mut(&e.from) { if !g.on.contains(&k) { g.on.push(k) } }
        if !r.seen.insert(e.id) { return } r.order.push_back(e.id); if r.order.len() > 8192 { if let Some(x) = r.order.pop_front() { r.seen.remove(&x); } }
        let mut open = false; let (line, text) = match r.guests.get(&e.from) { Some(g) => (None, g.line.open(&e)), None => {
            let Ok(l) = Line::new(self.me.clone(), e.from, &self.secret, true) else { return };
            match l.open(&e) { Err(_) if self.net.load(SeqCst) => { let Ok(l) = Line::new(self.me.clone(), e.from, network::OPEN, true) else { return }; let t = l.open(&e); open = true; (Some(l), t) } t => (Some(l), t) } } };
        let Some(m) = text.ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { return };
        let t = now();
        if let Some(line) = line {
            if r.guests.len() >= 500 { let old = r.guests.iter().filter(|(_, g)| g.last + 600 < t).map(|(k, _)| *k).collect::<Vec<_>>(); for k in old { r.guests.remove(&k); } if r.guests.len() >= 500 { return } }
            r.guests.insert(e.from, Guest { open, line, on: vec![k], last: t, asked: VecDeque::new(), stop: Arc::default() }); r.visitors += 1;
        }
        let g = r.guests.get_mut(&e.from).unwrap(); g.last = t; let who = hex(&e.from);
        match m["t"].as_str() {
            Some("hi") => { let v = match self.maker.hello() { Some(h) => json!({"t": "here", "card": h, "wait": r.jobs.len() + r.busy.is_some() as usize}), None => json!({"t": "away"}) }; self.tell(&r, &e.from, v) }
            Some("stop") => { g.stop.store(true, SeqCst); r.jobs.retain(|j| j.guest != e.from) }
            Some("ask") => {
                let id: String = m["id"].as_str().unwrap_or("").chars().take(24).collect(); let no = |why: &str| json!({"t": "no", "id": id, "why": why});
                let Some(turns) = turns(&m["turns"], self.limits.chars) else { return self.tell(&r, &e.from, no("This question could not be read.")) };
                g.asked.retain(|x| x + 3600 > t); let mine = g.asked.len(); r.asked.retain(|x| x + 3600 > t);
                let v = if self.maker.hello().is_none() { json!({"t": "away"}) }
                    else if r.jobs.iter().any(|j| j.guest == e.from) || r.busy.as_ref().map_or(false, |b| b.0 == e.from) { no("One question at a time: let it finish this one.") }
                    else if mine >= self.limits.each { no("You have asked a lot this hour. Come back a little later.") }
                    else if r.asked.len() >= self.limits.all || r.jobs.len() >= self.limits.line { no("Too many people are asking right now. Try again in a minute.") }
                    else if let Some(x) = self.maker.may(&who, &m, true) { json!({"t": "pay", "id": id, "pay": x}) }
                    else {
                        let stop = Arc::new(AtomicBool::new(false)); let g = r.guests.get_mut(&e.from).unwrap(); g.stop = stop.clone(); g.asked.push_back(t); r.asked.push_back(t); r.questions += 1;
                        let n = r.jobs.len() + r.busy.is_some() as usize; r.jobs.push_back(Job { guest: e.from, id: id.clone(), turns, stop }); self.bell.notify_one(); json!({"t": "wait", "id": id, "n": n})
                    };
                self.tell(&r, &e.from, v)
            }
            Some("pay") => if let Some(x) = self.maker.may(&who, &m, false) { self.tell(&r, &e.from, json!({"t": "pay", "pay": x})) },
            _ => {}
        }
    }
    /// Says on every relay that this AI is there, while it is on the network and can answer: about once a minute,
    /// and a little after somebody asks. When it no longer can, says so once.
    fn cry(&self) {
        let (mut last, mut every, mut stamp, mut at) = (Instant::now(), network::EVERY, (0u64, 0u64), 0u64);
        // a later message always carries a later second: that is how a listener puts them in order
        let mut say = |t: &str, there: bool| { at = now().max(at + 1); if let Ok(e) = self.me.sign(&network::news(), t, at, &random()) { for o in &self.out { let _ = o.send(e.clone()); } } self.listed.store(there, SeqCst) };
        while !self.stop.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(100)); let hello = if self.net.load(SeqCst) { self.maker.hello() } else { None };
            let said = self.listed.load(SeqCst); let Some(h) = hello else { if said { say(&network::gone(), false) } continue }; let s = last.elapsed().as_secs(); let called = self.called.load(SeqCst) && s >= 6; if said && s < every && !called { continue }
            // everybody who is asked at once does not speak at once
            if called && said { std::thread::sleep(Duration::from_millis(u64::from(random::<1>()[0]) * 3)) } self.called.store(false, SeqCst);
            let day = now() / 86400; if stamp.0 != day { match network::stamp(&self.me.public(), day, &self.stop) { Some(z) => stamp = (day, z), None => return } }
            match network::here(&h, &self.relays, stamp.1) { Ok(t) => say(&t, true), Err(_) => if said { say(&network::gone(), false) } } last = Instant::now(); every = network::EVERY + u64::from(random::<1>()[0] % 8);
        }
    }
    fn work(&self) {
        loop {
            let j = { let mut r = self.lock(); loop { if self.stop.load(SeqCst) { return } if let Some(j) = r.jobs.pop_front() { r.busy = Some((j.guest, j.id.clone())); break j } r = self.bell.wait_timeout(r, Duration::from_millis(500)).unwrap_or_else(|e| e.into_inner()).0 } };
            // the text goes out in pieces, two a second at most: relays count messages
            let (mut sent, mut i, mut last) = (0usize, 0u32, Instant::now() - Duration::from_secs(1));
            let r = catch_unwind(AssertUnwindSafe(|| self.maker.answer(&j.turns, &mut |t: &str| {
                if last.elapsed().as_millis() >= if i < 4 { 300 } else { 550 } && t.len() > sent && t.is_char_boundary(sent) { last = Instant::now(); let r = self.lock(); self.tell(&r, &j.guest, json!({"t": "say", "id": j.id, "i": i, "at": t[..sent].chars().count(), "s": &t[sent..]})); i += 1; sent = t.len() }
                !j.stop.load(SeqCst) && !self.stop.load(SeqCst)
            }))).unwrap_or_else(|_| Err("Something went wrong on the maker's computer.".into()));
            let mut g = self.lock(); g.busy = None; let v = match r { Ok(v) => json!({"t": "done", "id": j.id, "text": v["text"], "tok_s": v["tok_s"]}), Err(e) => json!({"t": "no", "id": j.id, "why": e}) }; self.tell(&g, &j.guest, v);
            for (n, w) in g.jobs.iter().enumerate() { self.tell(&g, &w.guest, json!({"t": "wait", "id": w.id, "n": n})) }
        }
    }
}

impl Host {
    pub fn start(key: [u8; 32], secret: Vec<u8>, relays: Vec<String>, limits: Limits, maker: Arc<dyn Maker>) -> Res<Host> {
        let me = Key::new(&key)?; let public = hex(&me.public()); let (out, ins): (Vec<_>, Vec<_>) = relays.iter().map(|_| channel()).unzip(); let up: Vec<Arc<AtomicBool>> = relays.iter().map(|_| Arc::default()).collect();
        let s = Arc::new(Shared { me, secret, limits, maker, room: Mutex::default(), bell: Condvar::new(), relays: relays.clone(), out, up, stop: Arc::default(), net: Arc::default(), called: AtomicBool::new(false), listed: AtomicBool::new(false) }); let mut threads = vec![]; let c = s.clone(); let crier = std::thread::spawn(move || c.cry());
        for (k, (url, rx)) in relays.into_iter().zip(ins).enumerate() { let (s, public) = (s.clone(), public.clone()); threads.push(std::thread::spawn(move || relay::run(url, public, Some((hex(&network::call()), s.net.clone())), rx, s.stop.clone(), s.up[k].clone(), |e| s.arrives(k, e)))) }
        let w = s.clone(); threads.push(std::thread::spawn(move || w.work())); threads.push(crier); Ok(Host { s, threads })
    }
    pub fn stats(&self) -> Stats { let r = self.s.lock(); Stats { relays: self.s.up.iter().filter(|u| u.load(SeqCst)).count(), visitors: r.visitors, questions: r.questions, waiting: r.jobs.len(), answering: r.busy.is_some() } }
    /// Puts this AI on the network, where anyone can find it and talk to it, or takes it off: then only the link opens it.
    pub fn network(&self, on: bool) {
        if self.s.net.swap(on, SeqCst) == on || on { return } let mut r = self.s.lock(); let out: Vec<[u8; 32]> = r.guests.iter().filter(|(_, g)| g.open).map(|(k, _)| *k).collect();
        for k in out { self.s.tell(&r, &k, json!({"t": "away"})); if let Some(g) = r.guests.remove(&k) { g.stop.store(true, SeqCst) } r.jobs.retain(|j| j.guest != k) }
    }
    pub fn on_network(&self) -> bool { self.s.net.load(SeqCst) }
    /// The relays have been told, so the list can show it.
    pub fn listed(&self) -> bool { self.s.listed.load(SeqCst) }
    /// Says goodbye to whoever is here and closes the line.
    pub fn stop(mut self) {
        { let r = self.s.lock(); let t = now(); for (k, _) in r.guests.iter().filter(|(_, g)| g.last + 900 > t) { self.s.tell(&r, k, json!({"t": "away"})) } }
        self.s.net.store(false, SeqCst); let t0 = Instant::now(); while self.s.listed.load(SeqCst) && t0.elapsed().as_millis() < 1500 { std::thread::sleep(Duration::from_millis(20)) }
        self.s.stop.store(true, SeqCst); self.s.bell.notify_all(); for t in self.threads.drain(..) { let _ = t.join(); }
    }
}
impl Drop for Host { fn drop(&mut self) { self.s.stop.store(true, SeqCst); self.s.bell.notify_all() } }

/// The first `n` relays that carry a message from us back to us, the quickest first.
pub fn pick(all: &[&str], n: usize) -> Vec<String> {
    let (tx, rx) = channel(); let key: [u8; 32] = random(); let stop: Arc<AtomicBool> = Arc::default();
    for &url in all {
        let (tx, stop, url) = (tx.clone(), stop.clone(), url.to_string()); let Ok(me) = Key::new(&key) else { continue };
        std::thread::spawn(move || {
            let (a, b) = channel(); let up: Arc<AtomicBool> = Arc::default(); let (u, s2, up2) = (url.clone(), stop.clone(), up.clone()); let done: Arc<AtomicBool> = Arc::default(); let d = done.clone();
            let public = me.public(); let t = std::thread::spawn(move || relay::run(u, hex(&public), None, b, s2, up2, |e| if e.from == public { d.store(true, SeqCst) }));
            let Ok(line) = Line::new(me, public, b"", true) else { return }; let t0 = Instant::now(); let mut sent = false;
            while t0.elapsed().as_secs() < 8 && !stop.load(SeqCst) { if !sent && up.load(SeqCst) { sent = true; if let Ok(e) = line.send("here", now(), &random()) { let _ = a.send(e); } } if done.load(SeqCst) { let _ = tx.send(url.clone()); break } std::thread::sleep(Duration::from_millis(20)) }
            // this relay is measured: its line closes by itself once all are
            let _ = t.join();
        });
    }
    drop(tx); let mut v = vec![]; let t0 = Instant::now(); while v.len() < n && t0.elapsed().as_secs() < 9 { match rx.recv_timeout(Duration::from_millis(200)) { Ok(u) => v.push(u), Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break, _ => {} } }
    stop.store(true, SeqCst); v
}
