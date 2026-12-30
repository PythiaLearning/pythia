//! Sharing the AI that is open here: its link, the visitors it answers while the app is open, and the file
//! that holds all of it. A visitor can only send text to the model; whoever sits at this computer goes first.
use super::*;
use crate::talk::{encode_turns, speak};
use pythia_link::{card::{self, Card}, hex, host::{self, Host, Limits, Maker}, network, pay::{self, Pay}, random, seal::Key, unhex, RELAYS};
use pythia_core::skill::{self, Book};
use pythia_read::skill::Deck;
use serde_json::Value;
use std::{sync::{atomic::AtomicUsize, Arc}, time::Duration};

/// The busy flag is held by an answer to a visitor, and how many things of our own wait for it.
pub static GUEST: AtomicBool = AtomicBool::new(false);
pub static WANT: AtomicUsize = AtomicUsize::new(0);
/// The AI that is open now, as `id` names it. Asked for each visitor, so it never waits for the model.
static OPEN: Mutex<String> = Mutex::new(String::new());

pub fn id(l: &Loaded) -> String { l.at().to_string_lossy().into() }
/// The folder of the AI that is open now, empty when there is none.
pub fn here() -> PathBuf { PathBuf::from(&*hold(&OPEN)) }
fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }
/// Another AI is open, or this one has learned something: `from` is what it was before. What is shared
/// goes on with the new version of the same AI, under the same link.
pub fn opened(app: &AppHandle, now: &str, from: Option<&str>) {
    *hold(&OPEN) = now.into(); let st = app.state::<St>(); let mut s = hold(&st.share);
    if let (Some(s), Some(f)) = (s.as_mut(), from) { let mut w = hold(&s.is.what); if *w == f { *w = now.into(); let (a, b) = (Path::new(f).join(FILE), Path::new(now).join(FILE)); if a.exists() { fs::copy(a, b).ok(); } } }
}

const FILE: &str = "share.json";
/// Where the key of this AI is kept: beside what it learned, or in the app's own folder for a model as downloaded.
fn file(app: &AppHandle, id: &str) -> PathBuf {
    let p = Path::new(id); if p.join("adapter_config.json").exists() { return p.join(FILE) }
    data_dir(app).join("shares").join(format!("{}.json", p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()))
}
fn read(p: &Path) -> Value { fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({})) }

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct Opts { name: String, #[serde(default)] by: String, #[serde(default)] hello: String, /** put what it was taught in the link */ #[serde(default)] lessons: bool, #[serde(default)] system: String, #[serde(default)] temp: f32, #[serde(default)] price: String, #[serde(default)] wallet: String, /** anyone can find it */ #[serde(default)] network: bool, /** the skills it answers a visitor with, by name: one that is added later stays here */ #[serde(default)] skills: Vec<String> }

pub struct Sharer { app: AppHandle, what: Mutex<String>, card: Mutex<Card>, skills: Vec<String>, temp: f32, pay: Option<Arc<Mutex<Pay>>>, over: Arc<AtomicBool> }
pub struct Sharing { host: Option<Host>, is: Arc<Sharer>, link: String, held: usize, opts: Opts }
impl Drop for Sharing { fn drop(&mut self) { self.is.over.store(true, Ordering::SeqCst); if let Some(h) = self.host.take() { std::thread::spawn(move || h.stop()); } } }

impl Maker for Sharer {
    fn hello(&self) -> Option<Value> {
        if *hold(&OPEN) != *hold(&self.what) { return None } let c = hold(&self.card);
        Some(json!({"name": c.name, "by": c.by, "hello": c.hello, "model": c.model, "price": self.pay.as_ref().map(|p| pay::lock(p).terms())}))
    }
    fn may(&self, guest: &str, m: &Value, take: bool) -> Option<Value> { pay::gate(self.pay.as_deref()?, guest, m, take) }
    fn answer(&self, turns: &[Value], on: &mut dyn FnMut(&str) -> bool) -> Res<Value> {
        let st = self.app.state::<St>(); let system = hold(&self.card).system.clone(); let (mut said, mut secs, mut waited, mut alive): (Vec<u32>, f64, _, bool) = (vec![], 0.0, Instant::now(), true); const MAX: usize = 600;
        loop {
            // our own questions, lessons and downloads come first; the visitor's answer goes on from where it was
            let b = loop {
                if WANT.load(Ordering::SeqCst) == 0 { if let Ok(b) = Busy::take_for_guest(&st.busy) { break b } }
                if waited.elapsed().as_secs() > 60 { return if said.is_empty() { Err("Its computer is busy with something else. Try again in a few minutes.".into()) } else { let e = st.lock(); Ok(json!({"text": e.cur.as_ref().map(|l| l.tok.decode(&said, true)), "tok_s": 0.0})) } }
                std::thread::sleep(Duration::from_millis(25));
            };
            if *hold(&OPEN) != *hold(&self.what) { return Err("Its maker is using another AI right now.".into()) }
            let mut g = st.lock(); let e = &mut *g; let l = e.cur.as_mut().ok_or("It is not open right now.")?; let dev = l.ready(&e.compute)?; let ctx = l.context(dev).min(4096);
            // it answers with the skills that were shared with it; the others, and the documents of its maker, stay out of reach
            let found = Deck::lent(l.at(), &self.skills).and_then(|d| d.lay_for(turns, !system.trim().is_empty(), l.m.n_params() < 1_000_000_000)); if let Some(t) = found.as_ref().and_then(|f| f.word.as_ref()).filter(|_| said.is_empty()) { on(t); return Ok(json!({"text": t, "tok_s": 0.0})) }
            let (mut ids, _) = encode_turns(l, &system, found.as_ref().map_or(turns, |f| &f.said), ctx, MAX)?; let start = ids.len(); ids.extend(&said); let max = MAX.saturating_sub(said.len()).min(ctx - start - 1); let (t0, before) = (Instant::now(), said.len()); let mut paused = false;
            let stops = l.stops(); let Loaded { m, tok, gpu, visitor, trained, .. } = l; let s = Sampler { temperature: self.temp, top_k: 50, top_p: 0.95, repeat_penalty: m.held_back() };
            speak(m, gpu, visitor, dev, &ids, *trained, max, &s, u64::from_le_bytes(random()), &stops, &mut |t| { said.push(t); alive = on(tok.decode(&said, true).trim_end_matches('\u{FFFD}')); paused = WANT.load(Ordering::SeqCst) > 0; alive && !paused });
            secs += t0.elapsed().as_secs_f64(); let text = tok.decode(&said, true).trim().to_string(); drop(g); drop(b);
            if !(paused && alive && said.len() > before) { return Ok(json!({"text": text, "tok_s": if secs > 0.0 { said.len() as f64 / secs } else { 0.0 }})) } waited = Instant::now();
        }
    }
}

fn the_card(l: &Loaded, app: &AppHandle, o: &Opts, key: &[u8; 32], secret: Vec<u8>, relays: Vec<String>) -> Res<Card> {
    let _ = app; let lessons = l.run.as_ref().filter(|_| o.lessons).and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).map(|t| card::lessons(&t)).unwrap_or_default();
    Ok(Card { name: o.name.trim().into(), by: o.by.trim().into(), hello: o.hello.trim().into(), model: l.name.rsplit('/').next().unwrap_or("").replace("-Instruct", "").replace('-', " "), system: o.system.trim().into(), lessons, key: Some(Key::new(key)?.public()), secret, relays })
}

/// What the sheet shows before anything is shared: the last answers given there, and what it was taught.
#[tauri::command]
pub async fn share_ready(app: AppHandle) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let e = st.lock(); let l = e.cur.as_ref().ok_or("Open an AI first.")?; if l.tpl.is_none() { return Err("This model only continues text. Share an AI that holds a conversation.".into()) }
        let kept = read(&file(&app, &id(l))); let me = read(&data_dir(&app).join("shares").join("me.json")); let taught = l.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).map(|t| card::lessons(&t)).unwrap_or_default();
        Ok(json!({"opts": kept["opts"], "me": me, "lessons": taught, "trained": l.trained, "skills": Book::read(l.at()).skills.iter().map(|s| json!({"name": s.name, "ours": skill::cards(skill::INDEX).iter().any(|c| c["name"] == s.name && c["by"] == s.by)})).collect::<Vec<_>>()}))
    }).await
}

/// Opens the line and gives the link. The key is made once: an AI keeps its link.
#[tauri::command]
pub async fn share_start(app: AppHandle, opts: Opts) -> Res<Value> {
    blocking(move || {
        if opts.name.trim().is_empty() { return Err("Give it a name.".into()) } if opts.network { network::fit(&opts.name, &opts.by, &opts.hello)?; } let st = app.state::<St>(); hold(&st.share).take();
        let (what, path) = { let _b = Busy::take(&st.busy)?; let e = st.lock(); let l = e.cur.as_ref().ok_or("Open an AI first.")?; let i = id(l); let f = file(&app, &i); (i, f) }; let v = read(&path);
        let (key, secret): ([u8; 32], Vec<u8>) = match (unhex(v["key"].as_str().unwrap_or("")), unhex::<16>(v["secret"].as_str().unwrap_or(""))) { (Ok(k), Ok(s)) => (k, s.to_vec()), _ => (random(), random::<16>().to_vec()) };
        let mut relays: Vec<String> = v["relays"].as_array().into_iter().flatten().filter_map(|r| r.as_str().map(String::from)).collect();
        if relays.is_empty() { relays = match std::env::var("PYTHIA_RELAYS") { Ok(r) => r.split(',').map(String::from).collect(), _ => host::pick(&RELAYS, 4) }; if relays.is_empty() { return Err("No relay can be reached from here. Check the connection and try again.".into()) } }
        let pay = if opts.price.trim().is_empty() { None } else {
            let w = opts.wallet.trim().to_string(); if !pay::is_address(&w) { return Err("Write the address of your wallet, 0x followed by 40 characters: that is where the payments go.".into()) }
            Some(Arc::new(Mutex::new(Pay::open(Arc::new(pay::Rpc::new(pay::RPC)), pay::CHAIN, pay::TOKEN, &w, opts.price.trim(), data_dir(&app).join(format!("earnings-{}.json", &w[2..10].to_lowercase())))?)))
        };
        let c = { let _b = Busy::take(&st.busy)?; let e = st.lock(); the_card(e.cur.as_ref().ok_or("Open an AI first.")?, &app, &opts, &key, secret.clone(), relays.clone())? }; let (link, held) = c.link();
        fs::create_dir_all(data_dir(&app).join("shares")).ok(); talk::write_json(&path, &json!({"about": "The key of an AI you shared. Whoever has this file can answer in its place.", "key": hex(&key), "secret": hex(&secret), "relays": relays, "opts": opts}))?;
        talk::write_json(&data_dir(&app).join("shares").join("me.json"), &json!({"by": opts.by.trim(), "wallet": opts.wallet.trim()})).ok();
        let over: Arc<AtomicBool> = Arc::default(); if let Some(p) = pay.clone() { let o = over.clone(); std::thread::spawn(move || pay::watch_until(&p, &o)); }
        let is = Arc::new(Sharer { app: app.clone(), what: Mutex::new(what), card: Mutex::new(c), skills: opts.skills.clone(), temp: opts.temp.clamp(0.0, 1.5), pay, over }); let h = Host::start(key, secret, relays, Limits::default(), is.clone())?; h.network(opts.network);
        *hold(&st.share) = Some(Sharing { host: Some(h), is, link, held, opts }); drop(st); Ok(state(&app))
    }).await
}
/// Puts what is shared on the network, or takes it off: its link stays the same.
#[tauri::command]
pub fn share_network(app: AppHandle, on: bool) -> Res<Value> {
    { let st = app.state::<St>(); let mut s = hold(&st.share); let s = s.as_mut().ok_or("Nothing is shared.")?; if on { network::fit(&s.opts.name, &s.opts.by, &s.opts.hello)?; } if let Some(h) = &s.host { h.network(on) } s.opts.network = on;
        let p = file(&app, &hold(&s.is.what)); let mut v = read(&p); if v["key"].is_string() { v["opts"] = json!(s.opts); talk::write_json(&p, &v)?; } }
    Ok(state(&app))
}
#[tauri::command]
pub fn share_stop(app: AppHandle) { hold(&app.state::<St>().share).take(); }

fn state(app: &AppHandle) -> Value {
    let st = app.state::<St>(); let s = hold(&st.share); let Some(s) = s.as_ref() else { return json!({"on": false}) }; let x = s.host.as_ref().map(|h| h.stats()).unwrap_or_default(); let what = hold(&s.is.what).clone(); let listed = s.host.as_ref().map_or(false, |h| h.listed()); let key = hold(&s.is.card).key.map(|k| hex(&k));
    json!({"on": true, "network": s.opts.network, "listed": listed, "key": key, "link": s.link, "held": s.held, "opts": s.opts, "what": what, "here": *hold(&OPEN) == what, "relays": x.relays, "visitors": x.visitors, "questions": x.questions, "waiting": x.waiting, "answering": x.answering})
}
#[tauri::command]
pub fn share_state(app: AppHandle) -> Value { state(&app) }

/// The card in a link somebody gave us.
#[tauri::command]
pub fn share_read(text: String) -> Res<Value> { Card::read(&text).map(|c| c.json()) }

/// Pages the app may open in the browser: ours, a post on X, a post on our GitHub.
#[tauri::command]
pub fn open_page(url: String) -> Res<()> {
    if !["https://pythialearning.fun/", "https://x.com/intent/post?", "https://github.com/PythiaLearning/pythia/", "https://ponsfamily.com/"].iter().any(|p| url.starts_with(p)) || url.chars().any(|c| c.is_control() || c.is_whitespace() || c == '"') { return Err("not a page Pythia opens".into()) }
    browse(&url)
}

/// The whole AI in one file, for someone who has the app: what it learned, its card, and the name of the model it sits on.
#[tauri::command]
pub async fn share_file(app: AppHandle, path: String, opts: Opts) -> Res<u64> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let e = st.lock(); let l = e.cur.as_ref().ok_or("Open an AI first.")?; let r = l.run.as_ref().ok_or("Teach it something first: as downloaded, it is the same for everyone.")?;
        let files: Vec<PathBuf> = ["adapter_config.json", "adapter_model.safetensors", "lessons.jsonl"].iter().filter(|f| opts.lessons || **f != "lessons.jsonl").map(|f| r.join(f)).filter(|f| f.exists()).collect();
        let head = json!({"pythia": 1, "name": opts.name.trim(), "by": opts.by.trim(), "hello": opts.hello.trim(), "system": opts.system.trim(), "base": l.name}).to_string(); let t = PathBuf::from(format!("{path}.part"));
        let (mut made, b) = (vec![("pythia.json".to_string(), head.into_bytes())], Book::read(r).only(&opts.skills)); if !b.skills.is_empty() { made.push((Book::FILE.into(), b.text().into_bytes())) }
        pythia_core::pack::write(&t, &made, &files)?; fs::rename(&t, &path).map_err(|e| format!("{path}: {e}"))?; Ok(fs::metadata(&path).map_or(0, |m| m.len()))
    }).await
}
/// Opens such a file: it becomes one of the versions kept here. Says which model it needs when it is not on this computer.
#[tauri::command]
pub async fn share_open(app: AppHandle, path: String) -> Res<Value> {
    blocking(move || {
        let z = pythia_core::pack::read(Path::new(&path), &["pythia.json", "adapter_config.json", "adapter_model.safetensors", "lessons.jsonl", "skills.json"], 2 << 30).map_err(|_| "This is not a Pythia file, or it was cut on the way.")?;
        let get = |n: &str| z.iter().find(|f| f.0 == n).map(|f| &f.1[..]); let v: Value = get("pythia.json").and_then(|b| serde_json::from_slice(b).ok()).filter(|v: &Value| v["pythia"] == 1).ok_or("This is not a Pythia file.")?;
        let clip = |k: &str, n: usize| v[k].as_str().unwrap_or("").chars().filter(|c| !c.is_control()).take(n).collect::<String>().trim().to_string(); let (name, base) = (clip("name", 60), clip("base", 120));
        let (Some(cfg), Some(w)) = (get("adapter_config.json"), get("adapter_model.safetensors")) else { return Err("This file holds no AI.".into()) }; if base.split('/').count() > 2 || base.contains("..") || base.is_empty() { return Err("This file does not say which model it sits on.".into()) }
        pythia_core::safetensors::StFile::parse(w.to_vec()).map_err(|_| "What this AI learned cannot be read.")?; let mut c: Value = serde_json::from_slice(cfg).map_err(|_| "What this AI learned cannot be read.")?; c["base_model_name_or_path"] = json!(base);
        let out = runs_dir(&app).join(format!("shared-{}", stamp())); fs::create_dir_all(&out).map_err(|e| e.to_string())?; let put = |n: &str, b: &[u8]| fs::write(out.join(n), b).map_err(|e| format!("{n}: {e}"));
        put("adapter_config.json", c.to_string().as_bytes())?; put("adapter_model.safetensors", w)?; for f in ["lessons.jsonl", "skills.json"] { if let Some(l) = get(f) { put(f, l)?; } } talk::write_json(&out.join("train_log.json"), &json!({"title": if name.is_empty() { "A shared AI".into() } else { name.clone() }, "by": clip("by", 40)}))?;
        Ok(json!({"dir": out, "name": name, "by": clip("by", 40), "hello": clip("hello", 400), "system": clip("system", 2000), "base": base, "here": talk::base_of(&app, &out).is_ok()}))
    }).await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn our_own_work_goes_before_a_visitor() {
        static B: AtomicBool = AtomicBool::new(false); let g = Busy::take_for_guest(&B).unwrap(); assert!(GUEST.load(Ordering::SeqCst)); assert!(Busy::take_for_guest(&B).is_err());
        let t = std::thread::spawn(|| { let b = Busy::take(&B).unwrap(); assert!(!GUEST.load(Ordering::SeqCst)); drop(b) }); while WANT.load(Ordering::SeqCst) == 0 { std::thread::yield_now() } drop(g); t.join().unwrap(); assert_eq!(WANT.load(Ordering::SeqCst), 0);
        let _b = Busy::take(&B).unwrap(); assert!(Busy::take(&B).is_err()); assert!(Busy::take_for_guest(&B).is_err());
    }
}
