//! Pyth, in the corner of the screen. He sleeps until the user copies the contract of a token, reads it and says
//! what he found; when asked to, he also reads every new launch of Pons and wakes up for the ones the user would keep.
//! Both are off until they are switched on. Of the clipboard, only a text that is a contract is ever looked at.
use crate::{tokens::desk, Res};
use pythia_agent::{chain, watch::{Deck, Watch, CARDS}};
use serde_json::{json, Value};
use std::{sync::{atomic::{AtomicBool, AtomicU64, Ordering::SeqCst}, Mutex}, thread::sleep, time::Duration};
use tauri::{AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, WebviewUrl, WebviewWindowBuilder};

#[derive(Default)]
pub struct Pyth { copy: AtomicBool, watch: AtomicBool, running: AtomicBool, /** what the watch did since it was switched on */ seen: Mutex<Value>, asked: Mutex<Option<String>>, deck: AtomicBool, turn: AtomicU64, /** what he wears, and the wallet that opened it */ skin: Mutex<(String, String)>, /** the corner he grows from, his size, and when he was last placed */ at: Mutex<Option<(f64, f64)>>, size: Mutex<(f64, f64)>, placed: Mutex<Option<std::time::Instant>> }
const SMALL: (f64, f64) = (92.0, 104.0);
fn file(app: &AppHandle) -> Res<std::path::PathBuf> { Ok(desk(app)?.dir().join("pyth.json")) }
/// $PYTHIA, and how much of it opens the skins. They change how he looks and nothing else.
const PYTHIA: &str = "0xa1d07be84428d97fe4ba1b1827f6916368f340de";
pub const NEED: f64 = 100_000.0;
const FREE: &str = "pyth";
fn keep(app: &AppHandle) -> Res<()> {
    let s = app.state::<Pyth>(); let (skin, wallet) = s.skin.lock().unwrap().clone(); let p = file(app)?; if let Some(d) = p.parent() { std::fs::create_dir_all(d).ok(); }
    std::fs::write(p, json!({"copy": s.copy.load(SeqCst), "watch": s.watch.load(SeqCst), "skin": skin, "wallet": wallet}).to_string()).map_err(|e| e.to_string())
}
fn dress(app: &AppHandle, skin: &str, wallet: &str) { *app.state::<Pyth>().skin.lock().unwrap() = (skin.into(), wallet.into()); app.emit("skin", skin).ok(); }
#[tauri::command]
pub fn skin_get(app: AppHandle) -> Value { let (skin, wallet) = app.state::<Pyth>().skin.lock().unwrap().clone(); json!({"skin": if skin.is_empty() { FREE.into() } else { skin }, "wallet": wallet, "need": NEED}) }
/// Read what a wallet holds, from the public node. Nothing is signed, and the address is kept on this computer.
#[tauri::command]
pub async fn skin_wallet(app: AppHandle, address: String) -> Res<Value> {
    crate::blocking(move || {
        let a = address.trim().to_lowercase(); let has = chain::held(&chain::Http::new(""), PYTHIA, &a)?; let ok = has >= NEED; if ok { let skin = app.state::<Pyth>().skin.lock().unwrap().0.clone(); *app.state::<Pyth>().skin.lock().unwrap() = (skin, a.clone()); keep(&app)?; }
        Ok(json!({"held": has, "ok": ok, "need": NEED, "wallet": a}))
    }).await
}
#[tauri::command]
pub fn skin_set(app: AppHandle, skin: String) -> Res<Value> {
    let skin: String = skin.chars().filter(|c| c.is_ascii_lowercase()).take(20).collect(); let wallet = app.state::<Pyth>().skin.lock().unwrap().1.clone(); if skin != FREE && wallet.is_empty() { return Err("This one is for holders.".into()) }
    dress(&app, &skin, &wallet); keep(&app)?; Ok(skin_get(app.clone()))
}
/// Once at each start: a wallet that no longer holds enough gives the skin back. Without an answer nothing changes.
fn still(app: &AppHandle) {
    let (skin, wallet) = app.state::<Pyth>().skin.lock().unwrap().clone(); if wallet.is_empty() { return } let app = app.clone();
    std::thread::spawn(move || if let Ok(h) = chain::held(&chain::Http::new(""), PYTHIA, &wallet) { if h < NEED { dress(&app, FREE, ""); keep(&app).ok(); if skin != FREE { app.emit("skin-back", ()).ok(); } } });
}
fn tell(app: &AppHandle, v: Value) { app.emit("pyth", v).ok(); }

/// Read back what was switched on last time, when the app starts.
pub fn start(app: &AppHandle) {
    let v: Value = file(app).ok().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null); let s = app.state::<Pyth>();
    *s.skin.lock().unwrap() = (v["skin"].as_str().unwrap_or(FREE).into(), v["wallet"].as_str().unwrap_or("").into()); still(app); s.copy.store(v["copy"] == true, SeqCst); s.watch.store(v["watch"] == true, SeqCst); if v["copy"] == true || v["watch"] == true { show(app).ok(); run(app) }
}
/// Bottom right, above the task bar. The corner stays where it is when he grows.
fn place(app: &AppHandle, w: f64, h: f64) -> Res<()> {
    let win = app.get_webview_window("pyth").ok_or("Pyth is not there")?; let m = win.current_monitor().ok().flatten().or(win.primary_monitor().ok().flatten()).ok_or("no screen")?; let k = m.scale_factor(); let (s, p) = (m.size().to_logical::<f64>(k), m.position().to_logical::<f64>(k));
    let e = |e: tauri::Error| e.to_string(); let st = app.state::<Pyth>(); let (right, bottom) = *st.at.lock().unwrap().get_or_insert((p.x + s.width - 20.0, p.y + s.height - 68.0)); *st.size.lock().unwrap() = (w, h); *st.placed.lock().unwrap() = Some(std::time::Instant::now());
    win.set_size(LogicalSize::new(w, h)).map_err(e)?; win.set_position(LogicalPosition::new((right - w).clamp(p.x, p.x + (s.width - w).max(0.0)), (bottom - h).clamp(p.y, p.y + (s.height - h).max(0.0)))).map_err(e)
}
/// The user dragged him: his corner goes with him. Moves of our own are not counted.
pub fn moved(app: &AppHandle, x: i32, y: i32) {
    let s = app.state::<Pyth>(); if s.placed.lock().unwrap().map_or(true, |t| t.elapsed() < Duration::from_millis(900)) { return } let k = app.get_webview_window("pyth").and_then(|w| w.scale_factor().ok()).unwrap_or(1.0); let (w, h) = *s.size.lock().unwrap(); *s.at.lock().unwrap() = Some((x as f64 / k + w, y as f64 / k + h));
}
fn show(app: &AppHandle) -> Res<()> {
    if app.get_webview_window("pyth").is_some() { return Ok(()) }
    // GTK gives a window that cannot be resized a size of its own
    let b = WebviewWindowBuilder::new(app, "pyth", WebviewUrl::App("pyth.html".into())).title("Pyth").inner_size(SMALL.0, SMALL.1).decorations(false).resizable(cfg!(target_os = "linux")).min_inner_size(SMALL.0, SMALL.1)
        .always_on_top(true).skip_taskbar(true).shadow(false).focused(false).visible(false);
    #[cfg(not(target_os = "macos"))]
    let b = b.transparent(true);
    let w = b.build().map_err(|e| e.to_string())?; place(app, SMALL.0, SMALL.1)?; w.show().map_err(|e| e.to_string())
}
#[tauri::command]
pub fn pyth_get(app: AppHandle) -> Value { let s = app.state::<Pyth>(); let seen = s.seen.lock().unwrap().clone(); json!({"copy": s.copy.load(SeqCst), "watch": s.watch.load(SeqCst), "seen": seen, "new": file(&app).map_or(false, |p| !p.exists())}) }
#[tauri::command]
pub async fn pyth_set(app: AppHandle, copy: bool, watch: bool) -> Res<Value> {
    let s = app.state::<Pyth>(); s.copy.store(copy, SeqCst); let was = s.watch.swap(watch, SeqCst); if watch && !was { *s.seen.lock().unwrap() = Value::Null } keep(&app)?;
    if copy || watch { show(&app)?; run(&app) } else if let Some(w) = app.get_webview_window("pyth") { w.close().ok(); if let Some(m) = app.get_webview_window("main") { m.show().ok(); } } Ok(pyth_get(app.clone()))
}
#[tauri::command]
pub fn pyth_size(app: AppHandle, w: f64, h: f64) -> Res<()> { place(&app, w.clamp(SMALL.0, 460.0), h.clamp(SMALL.1, 640.0)) }
/// Bring the app forward, on a token when one is given.
#[tauri::command]
pub fn pyth_open(app: AppHandle, address: Option<String>) { if let Some(m) = app.get_webview_window("main") { m.show().ok(); m.unminimize().ok(); m.set_focus().ok(); } if let Some(a) = address { app.emit("open-token", a).ok(); } }
/// What the page copies itself must not wake him.
#[tauri::command]
pub fn pyth_copied(app: AppHandle, text: String) { *app.state::<Pyth>().asked.lock().unwrap() = chain::find_address(&text) }

/// Is this text a contract and nothing else? A message that merely holds one is left alone, and so is everything else.
pub fn contract(t: &str) -> Option<String> { let t = t.trim(); if t.len() > 200 || t.split_whitespace().count() != 1 { return None } let a = chain::find_address(t)?; (t.len() == 42 || t.starts_with("http")).then_some(a) }

fn read(app: &AppHandle, a: &str) {
    let turn = app.state::<Pyth>().turn.fetch_add(1, SeqCst) + 1; let mine = || app.state::<Pyth>().turn.load(SeqCst) == turn; let Ok(d) = desk(app) else { return };
    tell(app, json!({"is": "reading", "address": a, "text": "the token"}));
    match chain::check(&chain::Http::new(&d.key()), a, &d.rules, &mut |s| if mine() { tell(app, json!({"is": "reading", "address": a, "text": s})) }) { Ok(r) => { d.file(&r); if mine() { tell(app, json!({"is": "found", "why": "copied", "report": d.view(a)})); app.emit("tokens-changed", ()).ok(); } } Err(e) => if mine() { tell(app, json!({"is": "nothing", "address": a, "text": e})) } }
}
fn run(app: &AppHandle) {
    if app.state::<Pyth>().running.swap(true, SeqCst) { return }
    let a = app.clone(); std::thread::spawn(move || { // the clipboard, twice a second
        let mut last: Option<String> = None; let mut board = None; let mut first = true;
        loop {
            sleep(Duration::from_millis(500)); let s = a.state::<Pyth>(); if !s.copy.load(SeqCst) { first = true; continue } if board.is_none() { board = arboard::Clipboard::new().ok() } let Some(b) = board.as_mut() else { sleep(Duration::from_secs(5)); continue };
            let now = b.get_text().ok().and_then(|t| contract(&t)); if now == last { first = false; continue } last = now.clone(); if std::mem::take(&mut first) { continue } // what was there before he was switched on
            if let Some(t) = now { if s.asked.lock().unwrap().take().as_ref() == Some(&t) { continue } let b = a.clone(); std::thread::spawn(move || read(&b, &t)); }
        }
    });
    let a = app.clone(); std::thread::spawn(move || { // the launches, one at a time
        let mut w = Watch::default(); let mut on = false;
        loop {
            let s = a.state::<Pyth>(); if !s.watch.load(SeqCst) { on = false; sleep(Duration::from_secs(1)); continue } if !on { w = Watch::default(); on = true }
            let r = desk(&a).and_then(|d| { let net = chain::Http::new(&d.key()); w.step(&net, &d, &mut |j| { let addr = j["address"].as_str().unwrap_or("").to_string(); tell(&a, json!({"is": "found", "why": "watch", "report": d.view(&addr)})); a.emit("tokens-changed", ()).ok(); }) });
            *s.seen.lock().unwrap() = json!({"read": w.read, "called": w.called, "waiting": w.waiting(), "missed": w.missed, "error": r.as_ref().err()}); a.emit("watch", s.seen.lock().unwrap().clone()).ok(); for _ in 0..match r { Ok(true) => 2, Ok(false) => 30, Err(_) => 60 } { if !s.watch.load(SeqCst) { break } sleep(Duration::from_secs(1)) }
        }
    });
}

// ---------- the deck ----------
/// The file of the deck is written by the reading and by the calls: one at a time.
static DECK: Mutex<()> = Mutex::new(());
fn deck_json(app: &AppHandle) -> Res<Value> { let d = Deck::open(desk(app)?.dir()); let dk = desk(app)?; Ok(json!({"cards": d.cards.iter().map(|c| { let mut c = c.clone(); c["guess"] = dk.guess(&c["facts"]).map_or(Value::Null, |g| g.to_json()); c }).collect::<Vec<_>>(), "ending": d.ending(), "building": app.state::<Pyth>().deck.load(SeqCst), "of": CARDS})) }
#[tauri::command]
pub fn deck(app: AppHandle) -> Res<Value> { deck_json(&app) }
/// Read the cards in the background. Each one is ready to swipe as soon as it is read.
#[tauri::command]
pub async fn deck_make(app: AppHandle) -> Res<()> {
    if app.state::<Pyth>().deck.swap(true, SeqCst) { return Ok(()) }
    std::thread::spawn(move || {
        let r = (|| -> Res<()> { let d = desk(&app)?; Deck::open(d.dir()).clear(); let net = chain::Http::new(&d.key()); let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |t| t.as_secs()); app.emit("deck", json!({"n": 0})).ok(); let list = Deck::choose(&net, seed)?;
            for (t, at) in &list { if !app.state::<Pyth>().deck.load(SeqCst) { break } if let Ok(c) = Deck::read(&net, &desk(&app)?, t, *at) { let _one = DECK.lock(); let mut k = Deck::open(d.dir()); k.add(c); app.emit("deck", json!({"n": k.cards.len()})).ok(); } } if Deck::open(d.dir()).cards.is_empty() { return Err("None of these tokens could be read. Try again in a minute".into()) } Ok(()) })();
        app.state::<Pyth>().deck.store(false, SeqCst); app.emit("deck", json!({"done": true, "error": r.err()})).ok();
    });
    Ok(())
}
#[tauri::command]
pub fn deck_call(app: AppHandle, address: String, keep: bool, why: String) -> Res<Value> { let _one = DECK.lock(); let mut d = desk(&app)?; let mut k = Deck::open(d.dir()); let i = k.cards.iter().position(|c| c["address"] == address).ok_or("no such card")?; k.call(&mut d, i, keep, &why)?; deck_json(&app) }

#[cfg(test)]
mod tests {
    #[test]
    fn only_a_contract_wakes_him() {
        let a = "0xa1d07be84428d97fe4ba1b1827f6916368f340de"; let c = super::contract; assert_eq!(c(&format!(" {a}\n")).as_deref(), Some(a)); assert_eq!(c(&format!("https://x.y/token/{a}?chain=1")).as_deref(), Some(a));
        for t in ["hello", "", &format!("look at {a} please"), &a[..41], &format!("{a}{a}"), "0x5e7feebdada9ea657abfd3ac2732d60852c2c419af777eb4df69d05355be0c93f"] { assert_eq!(c(t), None, "{t}") }
    }
}
