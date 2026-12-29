//! The model on its own thread, for the terminal app: opening, answering, learning, exporting. It shares
//! its folders with the desktop app, so models, trained versions and chats are the same in both.
use pythia_core::{chat::ChatTemplate, generate::{generate_in, Sampler, Session}, gguf, io, lesson::{self, Course, Lessons}, model::*, skill::Book, tokenizer::Tokenizer, Res};
use pythia_agent::{chain::{self, Report, Rules}, judge::Desk};
use pythia_gpu::{teach::{self, Now}, GSession, GpuModel, WFmt};
use pythia_read::shelf::{self, Room, Shelf};
use serde_json::{json, Value};
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}, sync::{atomic::{AtomicBool, Ordering}, mpsc::{Receiver, Sender}, Arc}, time::{Instant, SystemTime, UNIX_EPOCH}};

pub enum Ask { Open(Choice), Chat { msgs: Vec<Value>, system: String, max: usize, temp: f32, base: bool, seed: u64, /** the documents of this chat, and the turn it is read from */ docs: Option<PathBuf>, from: usize }, Read { file: PathBuf, dir: PathBuf }, Teach(Vec<Value>), Export(PathBuf), Rename(String) }
pub enum Tell {
    Download { file: String, done: u64, total: u64 }, Opening, Ready(Card), Fail(String), Token { text: String, tokens: usize, rate: f64 },
    Said { text: String, rate: f64, used: usize, dropped: usize, cut: bool, stopped: bool, /** what was read of the documents, and where the answer comes from */ doc: Value }, Opened(Value), Learning { step: usize, done: f32, read: bool, secs: f64, moved: Vec<f32> }, Taught { card: Card, steps: usize, secs: f64, stopped: bool, known: bool }, Exported { path: PathBuf, mb: f64 }, Renamed(Card), Reading(String), Checked(Box<Report>), CheckFailed(String),
}
/// What the terminal shows about the open model.
#[derive(Clone, Default)]
pub struct Card { pub name: String, pub base: String, pub params: usize, pub context: usize, pub device: String, pub trained: bool, pub chat: bool, pub layers: usize, pub dir: PathBuf }
#[derive(Clone, PartialEq)] pub enum Kind { Trained, Here, Get }
#[derive(Clone)] pub struct Choice { pub name: String, pub dir: PathBuf, pub kind: Kind, pub note: String, /** the model under a version, when given */ pub on: Option<PathBuf>, /** the chat to go on with */ pub chat: Option<PathBuf> }

pub fn home() -> PathBuf {
    if let Ok(p) = std::env::var("PYTHIA_HOME") { return p.into() }
    let v = |k: &str| std::env::var_os(k).map(PathBuf::from); let h = v("HOME").or(v("USERPROFILE")).unwrap_or_else(|| ".".into());
    let d = if cfg!(windows) { v("APPDATA").unwrap_or_else(|| h.join("AppData").join("Roaming")) } else if cfg!(target_os = "macos") { h.join("Library").join("Application Support") } else { v("XDG_DATA_HOME").unwrap_or_else(|| h.join(".local").join("share")) };
    d.join("ai.pythia.desktop")
}
pub fn read_json(p: &Path) -> Value { fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null) }
fn mb(d: &Path) -> f64 { fs::read_dir(d).map(|it| it.flatten().filter_map(|e| fs::metadata(e.path()).ok()).filter(|m| m.is_file()).map(|m| m.len()).sum::<u64>() as f64 / 1e6).unwrap_or(0.0) }
pub fn size(mb: f64) -> String { if mb >= 1000.0 { format!("{:.1} GB", mb / 1000.0) } else { format!("{mb:.0} MB") } }
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) }
fn ago(t: u64) -> String { let s = now().saturating_sub(t); match s { 0..=89 => "just now".into(), 90..=5399 => format!("{} min ago", s / 60), 5400..=86399 => format!("{} h ago", s / 3600), _ => format!("{} days ago", s / 86400) } }
fn short(n: &str) -> String { n.rsplit('/').next().unwrap_or(n).to_string() }
fn when(d: &Path) -> u64 { d.file_name().and_then(|n| n.to_string_lossy().rsplit_once('-').and_then(|x| u64::from_str_radix(x.1, 16).ok())).unwrap_or(0) }

const GET: [(&str, &str); 7] = [("HuggingFaceTB/SmolLM2-135M-Instruct", "92 MB, fast on any computer"), ("unsloth/gemma-3-270m-it", "540 MB"), ("HuggingFaceTB/SmolLM2-360M-Instruct", "229 MB"), ("Qwen/Qwen2.5-0.5B-Instruct", "352 MB, a good start"), ("Qwen/Qwen3-0.6B", "382 MB"), ("unsloth/gemma-3-1b-it", "2.0 GB"), ("Qwen/Qwen3-30B-A3B-Instruct-2507", "18.6 GB, the best by far, needs 16 GB of memory")];

/// The rules a token is checked against, kept beside the models.
pub fn desk() -> Desk { Desk::open(&home()) }
pub fn rules() -> Rules { desk().rules }
pub fn save_rules(r: &Rules) -> Res<()> { let mut d = desk(); d.rules = r.clone(); d.save_rules() }

/// Everything there is to talk to: versions trained here, models on this computer, a few to download.
pub fn choices() -> Vec<Choice> {
    let h = home(); let ls = |d: PathBuf| fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>(); let mut v = vec![];
    let mut runs: Vec<PathBuf> = ls(h.join("runs")).into_iter().filter(|p| p.join("adapter_config.json").exists()).collect(); runs.sort_by_key(|d| std::cmp::Reverse(when(d)));
    for d in runs {
        let (log, cfg) = (read_json(&d.join("train_log.json")), read_json(&d.join("adapter_config.json"))); let base = short(cfg["base_model_name_or_path"].as_str().unwrap_or("?"));
        if base_of(&d).is_err() { continue }
        v.push(Choice { name: log["title"].as_str().map(String::from).unwrap_or_else(|| base.clone()), note: format!("on {base} · {}", ago(when(&d))), dir: d, kind: Kind::Trained, on: None, chat: None });
    }
    let mut here: Vec<PathBuf> = ls("models".into()).into_iter().chain(ls(h.join("models"))).filter(|p| p.join("config.json").exists()).collect(); here.sort(); here.dedup_by_key(|p| p.file_name().map(|n| n.to_os_string()));
    let names: Vec<String> = here.iter().map(|d| d.file_name().unwrap().to_string_lossy().replacen("--", "/", 1)).collect();
    for (d, n) in here.iter().zip(&names) { v.push(Choice { name: short(n), note: size(mb(d)), dir: d.clone(), kind: Kind::Here, on: None, chat: None }) }
    for (r, n) in GET { if !names.iter().any(|x| x == r) { v.push(Choice { name: r.into(), note: n.into(), dir: h.join("models").join(r.replace('/', "--")), kind: Kind::Get, on: None, chat: None }) } }
    v
}
/// The chats kept here and in the desktop app, the latest first.
pub fn chats() -> Vec<Choice> {
    let mut v: Vec<(f64, Choice)> = fs::read_dir(home().join("chats")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "json")).filter_map(|p| {
        let c = read_json(&p); let dir = PathBuf::from(c["dir"].as_str()?); let t = c["updated"].as_f64().unwrap_or(0.0); let kind = if dir.join("adapter_config.json").exists() { Kind::Trained } else { Kind::Here }; let n = c["messages"].as_array().map_or(0, |m| m.len());
        Some((t, Choice { name: c["title"].as_str().unwrap_or("chat").into(), note: format!("{} · {n} messages · {}", c["model"].as_str().unwrap_or("?"), ago((t / 1000.0) as u64)), dir, kind, on: None, chat: Some(p) }))
    }).collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0)); v.into_iter().map(|x| x.1).take(200).collect()
}
/// The model folder a trained version sits on, found again by name when its path has changed.
pub fn base_of(run: &Path) -> Res<PathBuf> {
    let (log, cfg) = (read_json(&run.join("train_log.json")), read_json(&run.join("adapter_config.json"))); let name = cfg["base_model_name_or_path"].as_str().unwrap_or("").to_string();
    let f = name.replace('/', "--"); [log["base"].as_str().map(PathBuf::from), Some(home().join("models").join(&f)), Some(Path::new("models").join(&f)), Some(PathBuf::from(&name))]
        .into_iter().flatten().find(|d| d.join("config.json").exists()).ok_or_else(|| format!("{name}, the model this version was trained on, is not on this computer anymore"))
}
/// A folder, a trained version (its folder or its name), or a Hugging Face id typed on the command line.
pub fn from_arg(a: &str) -> Choice {
    let p = PathBuf::from(a); if !p.exists() { if let Some(c) = choices().into_iter().find(|c| c.kind == Kind::Trained && c.name.eq_ignore_ascii_case(a)) { return c } }
    if p.join("adapter_config.json").exists() { return Choice { name: read_json(&p.join("train_log.json"))["title"].as_str().unwrap_or(a).into(), dir: p, kind: Kind::Trained, note: String::new(), on: None, chat: None } }
    if p.join("config.json").exists() || !a.contains('/') || a.starts_with(['.', '/']) { return Choice { name: short(a.trim_end_matches('/')).replacen("--", "/", 1), dir: p, kind: Kind::Here, note: String::new(), on: None, chat: None } }
    let f = a.replace('/', "--"); let l = Some(Path::new("models").join(&f)).filter(|l| l.join("config.json").exists()).unwrap_or_else(|| home().join("models").join(&f));
    if io::check(&l).is_ok() { return Choice { name: a.into(), dir: l, kind: Kind::Here, note: String::new(), on: None, chat: None } }
    Choice { name: a.into(), dir: home().join("models").join(f), kind: Kind::Get, note: String::new(), on: None, chat: None }
}

pub fn download(repo: &str, out: &Path, stop: &AtomicBool, tell: &Sender<Tell>) -> Res<()> {
    io::room_for(repo)?; let base = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()); fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let from = |url: String, f: &str, need: bool| -> Res<bool> {
        let dest = out.join(f); if dest.exists() { return Ok(true) }
        // what is left of a large file that was stopped is not downloaded again
        let tmp = out.join(format!("{f}.part")); let had = fs::metadata(&tmp).map_or(0, |m| m.len()); let mut req = ureq::get(&url); if let Ok(t) = std::env::var("HF_TOKEN") { req = req.set("Authorization", &format!("Bearer {t}")) } if had > 0 { req = req.set("Range", &format!("bytes={had}-")) }
        let r = match req.call() {
            Ok(r) => r, Err(ureq::Error::Status(416, _)) if had > 0 => { fs::remove_file(&tmp).ok(); return Err(format!("{f}: the download did not fit together. Try again")) } Err(ureq::Error::Status(404, _)) if !need => return Ok(false),
            Err(ureq::Error::Status(401 | 403, _)) => return Err(format!("{repo} needs a Hugging Face account and accepted terms. Set HF_TOKEN and try again")), Err(ureq::Error::Status(404, _)) => return Err(format!("{repo} was not found on Hugging Face")), Err(e) => return Err(format!("{f}: {e}")),
        };
        let on = r.status() == 206; let mut done = if on { had } else { 0 }; let total = r.header("Content-Length").and_then(|x| x.parse::<u64>().ok()).map_or(0, |n| n + done); let mut w = fs::OpenOptions::new().create(true).write(true).append(on).truncate(!on).open(&tmp).map_err(|e| e.to_string())?;
        let (mut rd, mut b, mut last) = (r.into_reader(), vec![0u8; 1 << 20], Instant::now());
        loop {
            if stop.load(Ordering::SeqCst) { drop(w); if done < 1 << 28 { fs::remove_file(&tmp).ok(); } return Err("Download stopped".into()) }
            let n = rd.read(&mut b).map_err(|e| e.to_string())?; if n == 0 { break } w.write_all(&b[..n]).map_err(|e| e.to_string())?; done += n as u64;
            if last.elapsed().as_millis() > 80 { last = Instant::now(); tell.send(Tell::Download { file: f.into(), done, total }).ok(); }
        }
        drop(w); if total > 0 && done < total { return Err("The connection was lost. Try again: it goes on from where it stopped".into()) } fs::rename(&tmp, &dest).map_err(|e| e.to_string())?; Ok(true)
    };
    let get = |f: &str, need: bool| from(format!("{base}/{repo}/resolve/main/{f}"), f, need);
    get("config.json", true)?; get("tokenizer.json", true)?; for f in ["tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"] { get(f, false)?; }
    let small = io::light(repo).map_or(false, |l| !out.join("model.safetensors").exists() && matches!(from(format!("{base}/{l}"), "model.gguf", false), Ok(true)) && io::check(out).map_err(|_| fs::remove_file(out.join("model.gguf"))).is_ok()); if stop.load(Ordering::SeqCst) { return Err("Download stopped".into()) }
    if small { return io::load_config(out).map(|_| ()) }
    if get("model.safetensors.index.json", false)? { for p in io::weight_files(out)? { get(&p.file_name().unwrap().to_string_lossy(), true)?; } } else { get("model.safetensors", true)?; }
    io::load_config(out).map(|_| ())
}

/// `None` leaves the choice to the size of the model and the graphics card.
#[derive(Clone, Copy)] pub struct Compute { pub gpu: Option<bool>, pub fmt: Option<WFmt> }
pub struct Open { pub dir: PathBuf, pub name: String, pub title: Option<String>, pub m: Model, pub tok: Tokenizer, pub tpl: Option<ChatTemplate>, pub gm: Option<GpuModel>, pub run: Option<PathBuf>, se: Option<Session>, gs: Option<GSession>, base: bool, device: String }
impl Open {
    pub fn card(&self) -> Card { Card { name: self.title.clone().unwrap_or_else(|| short(&self.name)), base: short(&self.name), params: self.m.n_params(), context: self.gm.as_ref().map_or(self.m.cfg.max_pos, |g| g.context()), device: self.device.clone(), trained: self.run.is_some(), chat: self.tpl.is_some(), layers: self.m.cfg.layers, dir: self.run.clone().unwrap_or_else(|| self.dir.clone()) } }
    /// Put the weights where they will be used, adapter included.
    pub fn place(&mut self, c: Compute) -> Res<()> {
        self.gm = None; self.se = None; self.gs = None; let p = self.m.n_params(); let info = if c.gpu == Some(false) { None } else { pythia_gpu::probe().ok() };
        let want = match c.gpu { Some(b) => b, None => p >= 50_000_000 && self.m.cfg.moe.is_none() && info.as_ref().map_or(false, |i| i.kind != "software") };
        if want {
            let f = c.fmt.unwrap_or_else(|| if p as f64 * 2.0 <= 3e9 { WFmt::F16 } else if p as f64 * WFmt::Q8.bytes_per_weight() <= 3e9 { WFmt::Q8 } else { WFmt::Q4 });
            self.gm = Some(GpuModel::new(&mut self.m, f)?); self.device = format!("{} · {}", info.map(|i| i.name).unwrap_or_else(|| "GPU".into()), match f { WFmt::F32 => "32-bit", WFmt::F16 => "16-bit", WFmt::Q8 => "8-bit", WFmt::Q4 => "4-bit" });
        } else { self.m.quicken()?; self.device = format!("processor · {} threads{}", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1), self.m.at_hand().map_or(String::new(), |s| format!(" · {s}"))) }
        Ok(())
    }
}
pub fn open(c: &Choice, comp: Compute, stop: &AtomicBool, tell: &Sender<Tell>) -> Res<Open> {
    if c.kind == Kind::Get { download(&c.name, &c.dir, stop, tell)? }
    tell.send(Tell::Opening).ok(); let run = if c.kind == Kind::Trained { Some(c.dir.clone()) } else { None }; let dir = match &run { Some(r) => match &c.on { Some(d) => d.clone(), None => base_of(r)? }, None => c.dir.clone() };
    if !dir.join("config.json").exists() { return Err(format!("{}: no model here", dir.display())) }
    let (mut m, tok) = io::load_dir_lazy(&dir)?; let tpl = ChatTemplate::from_dir(&dir)?; if let Some(r) = &run { io::load_adapter_dir(&mut m, r)? }
    let name = dir.file_name().map(|s| s.to_string_lossy().replacen("--", "/", 1)).unwrap_or_default(); let title = run.as_ref().and_then(|r| read_json(&r.join("train_log.json"))["title"].as_str().map(String::from));
    let mut o = Open { dir, name, title, m, tok, tpl, gm: None, run, se: None, gs: None, base: false, device: String::new() }; o.place(comp)?; Ok(o)
}

/// The prompt that fits, leaving out the oldest exchanges when the conversation is too long. Returns how many messages were left out.
fn prompt(o: &Open, system: &str, msgs: &[Value], ctx: usize, max: usize) -> Res<(Vec<u32>, usize)> {
    let room = max.min(ctx / 4).max(16); let mut from = 0;
    loop {
        let part = &msgs[from..];
        let ids = match &o.tpl {
            None => o.tok.encode(&part.iter().filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n"), true),
            Some(t) => {
                let mut v: Vec<Value> = part.iter().map(|m| json!({"role": m["role"], "content": m["content"]})).collect(); let mut s = None;
                if !system.trim().is_empty() { v.insert(0, json!({"role": "system", "content": system})); s = t.render(&Value::Array(v.clone()), None, true).ok(); if s.is_none() { v.remove(0); v[0]["content"] = json!(format!("{system}\n\n{}", v[0]["content"].as_str().unwrap_or(""))) } }
                o.tok.encode(&match s { Some(s) => s, None => t.render(&Value::Array(v), None, true)? }, false)
            }
        };
        if ids.len() + room < ctx { return Ok((ids, from)) }
        match (from + 1..msgs.len()).find(|&i| msgs[i]["role"] == "user") { Some(i) => from = i, None => return Err(format!("This message is too long: the model holds {ctx} tokens at once")) }
    }
}

#[allow(clippy::too_many_arguments)]
fn say(o: &mut Open, msgs: &[Value], system: &str, max: usize, temp: f32, base: bool, seed: u64, docs: Option<&Path>, from: usize, stop: &AtomicBool, tell: &Sender<Tell>) -> Res<()> {
    let ctx = o.card().context; let (pace, key) = (home().join("reading.json"), format!("{} {}", o.name, if o.gm.is_some() { "card" } else { "processor" }));
    let shelf = docs.and_then(Shelf::open); let laid = shelf.as_ref().map(|s| { let v = shelf::speed(&pace, &key).unwrap_or_else(|| Room::guess(o.m.n_params(), o.gm.is_some(), std::thread::available_parallelism().map_or(4, |n| n.get()))); s.ready(msgs, from, Room::of(v, ctx, max.min(ctx / 4), o.m.n_params()), (ctx - max.min(ctx / 4) - 8).min(if o.gm.is_some() { ctx } else { 8000 }), &|t| o.tok.encode(t, false).len(), &|v| prompt(o, system, v, usize::MAX, max).map_or(0, |p| p.0.len())) });
    let msgs = laid.as_ref().map_or(msgs, |r| &r.said[..]); let (ids, dropped) = prompt(o, system, msgs, ctx, max)?; let dropped = dropped + laid.as_ref().map_or(0, |r| r.from); let max = max.min(ctx - ids.len() - 1); let on_ad = !base && o.m.lora_r > 0;
    if o.base != base { o.base = base; o.se = None; o.gs = None }
    let stops = o.tpl.as_ref().map_or_else(|| o.m.cfg.eos.clone(), |t| t.stop_tokens(&o.tok, &o.m.cfg.eos)); let s = Sampler { temperature: if laid.is_some() { temp * 0.3 } else { temp }, top_k: 50, top_p: 0.95, repeat_penalty: if laid.is_some() { shelf::REPEAT } else { o.m.held_back() } };
    let (tok, mut acc, mut first, mut last) = (&o.tok, vec![], None, Instant::now()); let rate = |n: usize, f: Option<Instant>| f.map_or(0.0, |f| { let d = f.elapsed().as_secs_f64(); if n > 1 && d > 0.0 { (n - 1) as f64 / d } else { 0.0 } });
    let mut on = |t: u32| {
        acc.push(t); if first.is_none() { first = Some(Instant::now()) }
        if acc.len() == 1 || last.elapsed().as_millis() > 30 { let text = tok.decode(&acc, true); if !text.ends_with('\u{FFFD}') { last = Instant::now(); tell.send(Tell::Token { text, tokens: acc.len(), rate: rate(acc.len(), first) }).ok(); } }
        !stop.load(Ordering::SeqCst)
    };
    let t0 = Instant::now(); let (out, kept) = match o.gm.as_mut() {
        Some(g) => { g.lora_on = on_ad; let mut se = o.gs.take().unwrap_or_else(|| g.session()); let r = g.generate_in(&mut se, &ids, max, &s, seed, &stops, &mut on); o.gs = Some(se); g.lora_on = o.m.lora_r > 0; r }
        None => { let k = o.m.lora_on; o.m.lora_on = on_ad; let mut se = o.se.take().unwrap_or_else(|| Session::new(&o.m)); let r = generate_in(&mut o.m, &mut se, &ids, max, &s, seed, &stops, &mut on); o.se = Some(se); o.m.lora_on = k; r }
    };
    if let Some(f) = first { shelf::timed(&pace, &key, ids.len() - kept, f.duration_since(t0).as_secs_f64()) } let text = o.tok.decode(&out, true);
    let doc = match (&shelf, &laid) { (Some(s), Some(r)) => { let (src, from, bad) = s.source(&r.turns, &text, r.part); json!({"given": r.turns.last().map(|t| &t.given), "src": src, "from": from, "bad": bad}) } _ => Value::Null };
    let stopped = stop.load(Ordering::SeqCst); tell.send(Tell::Said { text, doc, rate: rate(out.len(), first), used: ids.len() + out.len(), dropped, cut: !stopped && out.len() >= max, stopped }).ok(); Ok(())
}

/// What to call the next version.
pub fn next(o: &Open) -> String { match o.title.as_deref() { None => format!("My {}", short(&o.name)), Some(t) => match t.rsplit_once(' ').and_then(|(a, n)| n.parse::<u32>().ok().map(|n| (a, n))) { Some((a, n)) if (2..1000).contains(&n) => format!("{a} {}", n + 1), _ => format!("{t} 2") } } }
pub fn new_run(name: &str) -> PathBuf { let mut slug: String = name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect(); while slug.contains("--") { slug = slug.replace("--", "-") } home().join("runs").join(format!("{}-{:x}", slug.trim_matches('-'), now())) }
pub fn pace(o: &Open) -> (PathBuf, String) { (home().join("pace.json"), format!("{} {}", o.name, if o.gm.is_some() { "card" } else { "processor" })) }
pub struct Learned { pub steps: usize, pub secs: f64, pub stopped: bool, pub known: usize, pub lost: usize }
/// Learn `new` on top of what is there, go over `old` meanwhile, and keep the result as a version. None when it was stopped and `part`
/// of it is not worth keeping: the AI is then as it was.
#[allow(clippy::too_many_arguments)]
pub fn study(o: &mut Open, new: &[Vec<Value>], old: &[Vec<Value>], book: &Book, title: String, part: bool, comp: Compute, on: &mut dyn FnMut(usize, f32, f64) -> bool) -> Res<Option<Learned>> {
    o.m.can_learn()?; let mut c = Course::new(&o.tok, o.tpl.as_ref().ok_or("This model only continues text. Pick an Instruct model to teach it answers")?, new, old, 512.min(o.m.cfg.max_pos))?; let from = o.run.as_ref().map(|r| r.to_string_lossy().to_string()).unwrap_or_default(); let gpu = o.gm.is_some();
    if o.run.is_none() || o.m.lora_r == 0 { o.m.remove_lora(); o.m.add_lora(16, 32.0, &TARGETS, 0); if gpu { o.place(comp)? } } else if let Some(g) = o.gm.as_mut() { g.lora_on = true } if o.gm.is_none() { o.m.materialize()? }
    o.m.lora_on = true; o.se = None; o.gs = None; o.base = false; let lr = if o.m.n_params() < 300_000_000 { 5e-4 } else { 3e-4 }; let r = teach::study(&mut o.m, &mut o.gm, &mut c, lr, |a, b, c| on(a, b, c)); if o.m.is_quick() { o.m.release() }
    if r.stopped && !(part && r.steps > 0) { o.m.remove_lora(); if let Some(d) = &o.run { io::load_adapter_dir(&mut o.m, d)? } if gpu { o.place(comp)? } return Ok(None) }
    if !r.stopped { let (p, k) = pace(o); teach::paced(&p, &k, r.tokens as f64 / r.secs.max(0.1)) } let out = new_run(&o.name); io::save_adapter_dir(&o.m, &o.name, &out)?; book.write(&out)?; let ((first, last), known) = (c.level(), c.count().0);
    fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&json!({"title": title, "base": fs::canonicalize(&o.dir).unwrap_or(o.dir.clone()), "from": from, "device": o.device, "lessons": new.len(), "base_val": first, "best_val": last, "steps": r.steps, "secs": r.secs})).unwrap()).map_err(|e| e.to_string())?;
    o.run = Some(out); o.title = Some(title); Ok(Some(Learned { steps: r.steps, secs: r.secs, stopped: r.stopped, known, lost: c.lost() }))
}

fn learn(o: &mut Open, now_rows: &[Value], comp: Compute, stop: &AtomicBool, tell: &Sender<Tell>) -> Res<()> {
    o.m.can_learn()?; let tpl = o.tpl.as_ref().ok_or("This model only continues text. Pick an Instruct model to teach it answers")?;
    let before = o.run.as_ref().and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default(); let texts: Vec<String> = now_rows.iter().map(|r| r.to_string()).collect();
    let rows = lesson::rows(&before, texts.iter().map(|s| s.as_str()));
    // an AI that has skills goes over them too, or a few answers of its own would wipe them out
    let mut book = Book::read(o.run.as_deref());
    if !book.skills.is_empty() {
        let had: Vec<Value> = book.own.lines().filter_map(|l| serde_json::from_str(l).ok()).collect(); let (old, mut new): (Vec<Value>, Vec<Value>) = rows.iter().cloned().partition(|r| had.contains(r)); if new.is_empty() { new = rows.clone() } let one = |r: &[Value]| Book { own: r.iter().map(|r| r.to_string() + "\n").collect(), skills: vec![] }.said();
        let mut known = one(&old); known.extend(Book { own: String::new(), skills: book.skills.clone() }.said()); book.own = rows.iter().map(|r| r.to_string() + "\n").collect(); let title = next(o);
        let r = study(o, &one(&new), &known, &book, title, true, comp, &mut |step, done, secs| { tell.send(Tell::Learning { step, done, read: step == 0, secs, moved: vec![] }).ok(); !stop.load(Ordering::SeqCst) })?.ok_or("Stopped before it learned anything")?;
        tell.send(Tell::Taught { card: o.card(), steps: r.steps, secs: r.secs, stopped: r.stopped, known: r.known == new.len() }).ok(); return Ok(())
    }
    let mut ls = Lessons::new(&o.tok, tpl, &rows, 512.min(o.m.cfg.max_pos), false)?;
    let title = next(o); let from = o.run.as_ref().map(|r| r.to_string_lossy().to_string()).unwrap_or_default();
    let gpu = o.gm.is_some(); if o.m.lora_r == 0 { o.m.add_lora(16, 32.0, &TARGETS, 0); if gpu { o.place(comp)? } } else if let Some(g) = o.gm.as_mut() { g.lora_on = true }
    if o.gm.is_none() { o.m.materialize()? } // learning reads the weights in full
    o.m.lora_on = true; o.se = None; o.gs = None; let lr = if o.m.n_params() < 300_000_000 { 5e-4 } else { 3e-4 };
    let (t0, mut done, mut first) = (Instant::now(), 0f32, 0f32); let mut trained_at = None;
    let r = teach::teach(&mut o.m, &mut o.gm, &mut ls, lr, true, |n, m| {
        let (step, read) = match n {
            Now::Read(p) => { done = 0.12 * p; (0, true) }
            Now::Worst { step, loss } => { if step == 0 { first = loss.max(0.1); trained_at = Some(Instant::now()) } done = done.max(0.12 + 0.88 * (first / loss.max(lesson::LEARNED)).ln() / (first / lesson::LEARNED).ln()); (step, false) }
            Now::Step { step, .. } => { done = done.max(0.12 + (step as f32 / 50.0).min(0.45)); (step, false) }
        };
        let secs = trained_at.map_or(t0.elapsed(), |t: Instant| t.elapsed()).as_secs_f64(); tell.send(Tell::Learning { step, done: done.min(1.0), read, secs, moved: teach::moved(m) }).ok(); !stop.load(Ordering::SeqCst)
    });
    if o.m.is_quick() { o.m.release() }
    if r.steps == 0 && r.stopped { return Err("Stopped before it learned anything".into()) }
    let out = new_run(&o.name); io::save_adapter_dir(&o.m, &o.name, &out)?;
    fs::write(out.join("lessons.jsonl"), rows.iter().map(|r| r.to_string() + "\n").collect::<String>()).ok();
    fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&json!({"title": title, "base": fs::canonicalize(&o.dir).unwrap_or(o.dir.clone()), "from": from, "device": o.device, "lessons": ls.n, "base_val": r.first, "best_val": r.last, "steps": r.steps, "secs": r.secs})).unwrap()).ok();
    o.run = Some(out); o.title = Some(title); o.base = false; tell.send(Tell::Taught { card: o.card(), steps: r.steps, secs: r.secs, stopped: r.stopped, known: r.last < lesson::LEARNED }).ok(); Ok(())
}

/// Read a token on its own thread: no model is needed for it.
pub fn check(token: String, tell: Sender<Tell>, stop: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let d = desk(); let r = chain::check(&chain::Http::new(&d.key()), &token, &d.rules, &mut |s| { tell.send(Tell::Reading(s.into())).ok(); }); if stop.load(Ordering::SeqCst) { return }
        tell.send(match r { Ok(r) => Tell::Checked(Box::new(r)), Err(e) => Tell::CheckFailed(e) }).ok();
    });
}

/// Runs until the terminal hangs up.
pub fn think(asks: Receiver<Ask>, tell: Sender<Tell>, stop: Arc<AtomicBool>, comp: Compute) {
    let mut o: Option<Open> = None;
    while let Ok(a) = asks.recv() {
        stop.store(false, Ordering::SeqCst);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Res<()> {
            match a {
                Ask::Open(c) => { o = None; let x = open(&c, comp, &stop, &tell)?; tell.send(Tell::Ready(x.card())).ok(); o = Some(x); Ok(()) }
                Ask::Chat { msgs, system, max, temp, base, seed, docs, from } => say(o.as_mut().ok_or("Open a model first")?, &msgs, &system, max, temp, base, seed, docs.as_deref(), from, &stop, &tell),
                Ask::Read { file, dir } => { tell.send(Tell::Opened(shelf::add(&dir, &file)?)).ok(); Ok(()) }
                Ask::Teach(rows) => learn(o.as_mut().ok_or("Open a model first")?, &rows, comp, &stop, &tell),
                Ask::Export(p) => {
                    let o = o.as_mut().ok_or("Open a model first")?; let b = gguf::write_fmt(&o.m, &o.tok, &o.card().name, gguf::Fmt::parse("q8").unwrap(), o.tpl.as_ref().map(|t| t.source.as_str()));
                    fs::write(&p, &b).map_err(|e| format!("{}: {e}", p.display()))?; let mf = p.with_file_name("Modelfile"); if !mf.exists() { fs::write(&mf, format!("FROM ./{}\n", p.file_name().unwrap().to_string_lossy())).ok(); }
                    tell.send(Tell::Exported { path: p, mb: b.len() as f64 / 1e6 }).ok(); Ok(())
                }
                Ask::Rename(t) => {
                    let o = o.as_mut().ok_or("Open a model first")?; let r = o.run.clone().ok_or("Teach it something first: a name goes to a version of yours")?;
                    let mut v = read_json(&r.join("train_log.json")); if !v.is_object() { v = json!({}) } v["title"] = json!(t); fs::write(r.join("train_log.json"), serde_json::to_string_pretty(&v).unwrap()).map_err(|e| e.to_string())?; o.title = Some(t); tell.send(Tell::Renamed(o.card())).ok(); Ok(())
                }
            }
        })).unwrap_or_else(|e| Err(e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into())));
        if let Err(e) = r { tell.send(Tell::Fail(e)).ok(); }
    }
}
