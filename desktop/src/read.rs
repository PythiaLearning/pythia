//! Documents in the chat: what somebody drops is opened here, its text is kept beside the chat it belongs to, and goes
//! away with it. Nothing in this file touches the network, and the visitors of a shared AI never get here.

use super::*;
use pythia_read::{scan::{self, Eyes}, shelf::{self, Ready, Room, Shelf}};
use serde_json::Value;
use std::sync::Arc;
use talk::{fit, speak, ChatOpts};

fn ours(id: &str) -> bool { !id.is_empty() && id.len() <= 40 && id.bytes().all(|c| c.is_ascii_alphanumeric()) }
/// Where the documents of a chat are kept.
fn dir_of(app: &AppHandle, chat: &str) -> Res<PathBuf> { if ours(chat) { Ok(data_dir(app).join("read").join(chat)) } else { Err("not a chat".into()) } }
/// The chat is gone, and what was read in it too.
pub fn forget(app: &AppHandle, chat: &str) { if let Ok(d) = dir_of(app, chat) { fs::remove_dir_all(d).ok(); } }
/// Documents whose chat was never kept: the app was closed before anything was asked.
fn sweep(app: &AppHandle) {
    for e in fs::read_dir(data_dir(app).join("read")).into_iter().flatten().flatten() { let id = e.file_name().to_string_lossy().to_string(); let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t.as_secs() > 86_400); if old && !data_dir(app).join("chats").join(format!("{id}.json")).exists() { fs::remove_dir_all(e.path()).ok(); } }
}

/// Open a document for a chat. It does not wait for the model: an answer can go on meanwhile.
#[tauri::command]
pub async fn read_add(app: AppHandle, chat: String, path: String) -> Res<Value> {
    blocking(move || { sweep(&app); let name = Path::new(&path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(); let e = eyes(&app, &name)?; seen(shelf::add_with(&dir_of(&app, &chat)?, Path::new(&path), e.as_ref()), e.is_some()) }).await
}
/// A picture that was copied somewhere else, a screenshot most of the time.
#[tauri::command]
pub async fn read_paste(app: AppHandle, chat: String, name: String, data: String) -> Res<Value> {
    blocking(move || { let v = plain64(&data).ok_or("This picture could not be opened.")?; let e = eyes(&app, &name)?; seen(pythia_read::read_with(&name, v, e.as_ref()).and_then(|d| shelf::put(&dir_of(&app, &chat)?, d)), e.is_some()) }).await
}
fn plain64(s: &str) -> Option<Vec<u8>> { let (mut o, mut b, mut n) = (Vec::with_capacity(s.len() * 3 / 4), 0u32, 0); for c in s.bytes() { let v = match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, b'=' => break, _ => return None }; b = b << 6 | v as u32; n += 6; if n >= 8 { n -= 8; o.push((b >> n) as u8); b &= (1 << n) - 1 } } Some(o) }

// ---------- pages that are pictures ----------
static LOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
fn reader(app: &AppHandle) -> PathBuf { data_dir(app).join("reader") }
/// Whoever reads the pictures, once it is on this computer. The window is told at each page, and can stop it.
fn eyes(app: &AppHandle, name: &str) -> Res<Option<Eyes>> { LOOK.store(true, Ordering::SeqCst); let (a, name) = (app.clone(), name.to_string()); Eyes::open(&reader(app), Box::new(move |i, n| { a.emit("looking", json!({"name": name, "page": (i + 1).min(n), "of": n, "end": i == n})).ok(); LOOK.load(Ordering::SeqCst) })).transpose() }
/// A scan, and nobody to read it: the window offers to get the reader.
fn seen(r: Res<Value>, eyes: bool) -> Res<Value> { let mb = scan::SIZE / 1_000_000; match r { Err(e) if !eyes && e.starts_with(pythia_read::SCAN) => Ok(json!({"scan": true, "mb": mb})), Ok(mut v) => { if !eyes && v["blind"] == json!(true) { v["mb"] = json!(mb) } Ok(v) } e => e } }
/// What was read until now is kept.
#[tauri::command]
pub fn read_stop() { LOOK.store(false, Ordering::SeqCst) }
#[tauri::command]
pub async fn reader_get(app: AppHandle) -> Res<()> { blocking(move || { let st = app.state::<St>(); st.enough.store(false, Ordering::SeqCst); let a = app.clone(); scan::get(&reader(&app), &st.enough, &move |n| { a.emit("reader", json!({"done": n, "total": scan::SIZE})).ok(); }) }).await }
#[tauri::command]
pub fn read_drop(app: AppHandle, chat: String, n: u32) -> Res<()> { let d = dir_of(&app, &chat)?; shelf::remove(&d, n); fs::remove_dir(d).ok(); Ok(()) }
/// The passages behind an answer, with its words marked.
#[tauri::command]
pub async fn read_show(app: AppHandle, chat: String, from: Vec<(u32, u32)>, answer: String, question: String) -> Res<Vec<Value>> { blocking(move || Ok(Shelf::open(&dir_of(&app, &chat)?).map(|s| s.show(&from, &answer, &question)).unwrap_or_default())).await }

fn pace(app: &AppHandle) -> PathBuf { data_dir(app).join("reading.json") }
fn key(l: &Loaded, dev: Dev) -> String { format!("{} {}", l.name, if dev == Dev::Cpu { "processor" } else { "card" }) }
/// Note how long the last prompt took to read: the next question gets as many passages as this computer can read in ten seconds.
pub fn timed(app: &AppHandle, l: &Loaded, dev: Dev, tokens: usize, secs: f64) { shelf::timed(&pace(app), &key(l, dev), tokens, secs) }
fn room(app: &AppHandle, l: &Loaded, dev: Dev, ctx: usize, max: usize) -> Room {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()); let v = shelf::speed(&pace(app), &key(l, dev)).unwrap_or_else(|| Room::guess(l.m.n_params(), dev != Dev::Cpu && real_gpu(), threads)); Room::of(v, ctx, max, l.m.n_params())
}
/// The conversation with the passages the last question needs. None for a chat without documents.
pub fn lay(app: &AppHandle, l: &Loaded, o: &ChatOpts, dev: Dev, ctx: usize, max: usize) -> Res<Option<(Arc<Shelf>, Ready)>> {
    if o.docs.is_empty() { return Ok(None) } let Some(s) = Shelf::open(&dir_of(app, &o.docs)?) else { return Ok(None) }; if l.tpl.is_none() { return Err("This AI only continues text: it cannot answer about a document. Choose another one in Your AI.".into()) }
    let max = max.min(ctx / 4); let mut r = room(app, l, dev, ctx, max); if l.mind.ahead.0 == o.docs { r.whole = (r.whole + l.mind.ahead.1).min(r.most) } // read while the question was being typed
    let cap = ctx - max - 8; let cap = if dev == Dev::Cpu { cap.min(8000) } else { cap }; let t = |v: &[Value]| talk::encode(l, &o.system, v).map_or(0, |i| i.len()); let x = s.ready(&o.messages, o.from, r, cap, &|t| l.tok.encode(t, false).len(), &t); Ok(Some((s, x)))
}

/// A question that is a calculation over a table of the chat: it is made on the cells, and the model is not asked.
pub fn figure(app: &AppHandle, o: &ChatOpts) -> Option<Value> { if o.docs.is_empty() || o.again { return None } Shelf::open(&dir_of(app, &o.docs).ok()?)?.figure(&o.messages) }

/// The same before there is any model on this computer: a calculation needs none.
#[tauri::command]
pub async fn read_figure(app: AppHandle, opts: ChatOpts) -> Res<Option<Value>> { blocking(move || Ok(figure(&app, &opts))).await }

/// Read the documents of a chat while its owner writes the question, when they are short enough to be given whole: on a
/// processor the answer then starts at once. Anything else that needs the model comes first. Returns how much of it was read.
#[tauri::command]
pub async fn read_ahead(app: AppHandle, opts: ChatOpts) -> Res<f64> {
    blocking(move || {
        let st = app.state::<St>(); let (mut ids, mut done): (Vec<u32>, usize) = (vec![], 0);
        loop {
            if done > 0 { std::thread::sleep(std::time::Duration::from_millis(30)) } // a visitor of a shared AI can come in between
            if share::WANT.load(Ordering::SeqCst) > 0 { break } let Ok(_b) = Busy::take_for_guest(&st.busy) else { break }; let mut g = st.lock(); let e = &mut *g; let Some(l) = e.cur.as_mut() else { break }; let dev = l.ready(&e.compute)?; if dev != Dev::Cpu || l.tpl.is_none() { break }
            if ids.is_empty() {
                let ctx = l.context(dev); let max = opts.max.clamp(1, ctx).min(ctx / 4); let r = room(&app, l, dev, ctx, max); let Some(s) = Shelf::open(&dir_of(&app, &opts.docs)?) else { break };
                // the same words with two questions: what they share is what comes before any question
                let mut two = vec![]; for q in ["a", "7"] { let mut m = opts.messages.clone(); m.push(json!({"role": "user", "content": q})); let mut t = shelf::turns(&m); if !s.choose(&mut t, Room { some: 1, whole: (r.whole * 3).min(r.most), most: r.most }, &|t| l.tok.encode(t, false).len()).0 { return Ok(0.0) } two.push(fit(l, &opts.system, &s.say(&t), ctx, max)?.0) }
                let n = two[0].iter().zip(&two[1]).take_while(|(a, b)| a == b).count(); two[0].truncate(n); ids = two.swap_remove(0); if ids.len() < 2 { break }
            }
            if done >= ids.len() { break } done = (done + 96).min(ids.len()); let ad = opts.adapter && l.trained; let s = Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0 };
            speak(&mut l.m, &mut l.gpu, &mut l.mind, dev, &ids[..done], ad, 0, &s, 0, &[], &mut |_| true); l.mind.ahead = (opts.docs.clone(), done); app.emit("ahead", json!({"chat": opts.docs, "part": done as f64 / ids.len() as f64})).ok();
        }
        Ok(if ids.is_empty() { 0.0 } else { done as f64 / ids.len() as f64 })
    }).await
}
