//! The network: who shares an AI right now, and a conversation with one of them. The list is built here from what
//! the relays pass on, only while its page is open. Nothing of this is kept.
use crate::{blocking, Res};
use pythia_link::{card::Card, guest::Guest, watch::Watch, RELAYS};
use serde_json::{json, Value};
use std::{sync::{Arc, Mutex, MutexGuard, OnceLock}, time::{Duration, Instant}};
use tauri::{AppHandle, Emitter};

static LIST: Mutex<Option<(Watch, Instant)>> = Mutex::new(None);
static TALK: Mutex<Option<Arc<Guest>>> = Mutex::new(None);
fn hold<T>(m: &'static Mutex<T>) -> MutexGuard<'static, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

/// AIs taken off everybody's list, by their keys: a file of our repository that anyone can read. Asked for once.
fn hidden() -> Arc<Mutex<Vec<String>>> {
    static H: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();
    H.get_or_init(|| { let v: Arc<Mutex<Vec<String>>> = Arc::default(); let w = v.clone(); if std::env::var("PYTHIA_RELAYS").is_err() { std::thread::spawn(move || {
        if let Ok(t) = ureq::get("https://raw.githubusercontent.com/PythiaLearning/pythia/main/docs/network-hidden.txt").timeout(Duration::from_secs(10)).call().map_err(|_| ()).and_then(|r| r.into_string().map_err(|_| ())) { *w.lock().unwrap() = t.lines().map(|l| l.split('#').next().unwrap_or("").trim().to_string()).filter(|l| l.len() == 64).collect() }
    }); } v }).clone()
}
/// Who is there. The first call starts to listen; two minutes after the last one, it stops by itself.
#[tauri::command]
pub async fn net_list() -> Res<Value> {
    blocking(|| {
        let off = hidden(); let mut l = hold(&LIST);
        if l.is_none() {
            let relays: Vec<String> = match std::env::var("PYTHIA_RELAYS") { Ok(r) => r.split(',').map(String::from).collect(), _ => RELAYS.iter().map(|r| r.to_string()).collect() }; *l = Some((Watch::start(&relays)?, Instant::now()));
            std::thread::spawn(|| loop { std::thread::sleep(Duration::from_secs(5)); let mut l = hold(&LIST); if l.as_ref().map_or(true, |x| x.1.elapsed().as_secs() > 120) { *l = None; break } });
        }
        let x = l.as_mut().unwrap(); x.1 = Instant::now(); let (v, up) = x.0.list(); let off = off.lock().unwrap_or_else(|e| e.into_inner()); Ok(json!({"list": v.into_iter().filter(|a| !off.iter().any(|k| a["key"] == k.as_str())).collect::<Vec<_>>(), "relays": up}))
    }).await
}
/// Opens a line to one of them. Gives what it says of itself, or nothing when it does not answer.
#[tauri::command]
pub async fn net_open(link: String) -> Res<Option<Value>> { blocking(move || { hold(&TALK).take(); let g = Arc::new(Guest::new(&Card::read(&link)?)?); let h = g.hello(Duration::from_secs(9)).map(|v| v["card"].clone()); if h.is_some() { *hold(&TALK) = Some(g) } Ok(h) }).await }
/// Asks it, with the conversation so far. The text comes as `net` events, then whole.
#[tauri::command]
pub async fn net_ask(app: AppHandle, id: String, turns: Vec<Value>) -> Res<String> {
    blocking(move || { let g = hold(&TALK).clone().ok_or("The line is closed. Go back and open it again.")?; let v = g.ask(&json!(turns), &mut |t| { app.emit("net", json!({"id": id, "text": t})).ok(); })?; if v["t"] == "pay" { return Err("It asks to be paid. Open it in your browser for that.".into()) } Ok(v["text"].as_str().unwrap_or("").chars().take(40_000).collect()) }).await
}
#[tauri::command]
pub fn net_halt() -> Res<()> { match hold(&TALK).clone() { Some(g) => g.send(json!({"t": "stop"})), None => Ok(()) } }
#[tauri::command]
pub fn net_close() { hold(&TALK).take(); }
