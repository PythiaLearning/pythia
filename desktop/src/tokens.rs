//! Checking a token: the chain is read by pythia-agent, the rules and the user's calls live in the app's folder,
//! the same one the terminal uses.
use crate::{blocking, Res};
use pythia_agent::{chain, judge::Desk};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager};

pub fn desk(app: &AppHandle) -> Res<Desk> { let d = std::env::var_os("PYTHIA_HOME").map(Into::into).map_or_else(|| app.path().app_data_dir().map_err(|e| e.to_string()), Ok)?; Ok(Desk::open(&d)) }
fn view(d: &Desk, a: &str) -> Res<Value> { d.view(a).ok_or_else(|| "This token was not checked yet.".into()) }

/// The rules, the tokens checked so far, how many calls it learned from.
#[tauri::command]
pub fn tokens(app: AppHandle) -> Res<Value> { let d = desk(&app)?; Ok(json!({"rules": d.rules.list().iter().map(|(n, t, v)| json!({"name": n, "text": t, "value": v})).collect::<Vec<_>>(), "seen": d.seen(), "calls": d.calls.len(), "key": !d.key().is_empty()})) }

#[tauri::command]
pub async fn token_check(app: AppHandle, address: String) -> Res<Value> {
    blocking(move || { let d = desk(&app)?; let r = chain::check(&chain::Http::new(&d.key()), &address, &d.rules, &mut |s| { app.emit("token", s).ok(); })?; d.file(&r); view(&d, &r.address) }).await
}
#[tauri::command]
pub fn token_open(app: AppHandle, address: String) -> Res<Value> { view(&desk(&app)?, &address) }
#[tauri::command]
pub fn token_forget(app: AppHandle, address: String) -> Res<()> { desk(&app)?.forget(&address) }
#[tauri::command]
pub fn token_rule(app: AppHandle, name: String, value: f64) -> Res<()> { let mut d = desk(&app)?; d.rules.set(&name, value)?; d.save_rules() }
/// The user's own key for the explorer: kept in the app's folder, never shown again.
#[tauri::command]
pub fn token_key(app: AppHandle, key: String) -> Res<()> { desk(&app)?.save_key(&key) }
/// The user's own call: keep, pass, or nothing to take it back.
#[tauri::command]
pub fn token_call(app: AppHandle, address: String, keep: Option<bool>, why: String) -> Res<Value> { let mut d = desk(&app)?; let r = view(&d, &address)?; d.call(&r, keep, &why)?; view(&d, &address) }
