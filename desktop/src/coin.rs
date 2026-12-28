//! Launching a coin on Pons from the chat: the open model names it, the user checks it and launches it, Pons sends it.
//! Only the page calls these: a model, or a visitor of a shared AI, can never launch anything.
use crate::{blocking, tokens::desk, Res};
use pythia_agent::pons::{self, Pons};
use serde::Deserialize;
use serde_json::{json, Value};
use tauri::AppHandle;

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Coin { name: String, symbol: String, image: String, twitter: String, telegram: String, website: String }
impl From<Coin> for pons::Coin { fn from(c: Coin) -> Self { pons::Coin { name: c.name, symbol: c.symbol, image: c.image, twitter: c.twitter, telegram: c.telegram, website: c.website, pair: String::new() } } }
fn with_key(app: &AppHandle) -> Res<Pons> { let k = desk(app)?.pons_key(); if k.is_empty() { return Err("Paste your Pons key first.".into()) } Ok(Pons::new(&k)) }

/// What a message asks to launch, with the conversation that makes a model name it. Nothing when it asks for something else.
#[tauri::command]
pub fn coin_wanted(text: String) -> Option<Value> { let (idea, name, symbol) = pons::wanted(&text)?; let p = pons::plain(&idea); Some(json!({"ask": pons::ask(&idea), "idea": idea, "name": name, "symbol": symbol, "plain": [p.0, p.1]})) }
#[tauri::command]
pub fn coin_names(text: String, idea: String) -> Vec<(String, String)> { pons::picks(&text, &idea) }
/// Is there a key? A new one is tried with Pons, then kept in the app's folder and never shown again. "" takes it out.
#[tauri::command]
pub async fn coin_key(app: AppHandle, key: Option<String>) -> Res<bool> {
    blocking(move || { let d = desk(&app)?; if let Some(k) = key { let k = k.trim().to_string(); if !k.is_empty() { if !k.starts_with("pons_") { return Err("A Pons key starts with pons_live_".into()) } Pons::new(&k).limits()?; } d.save_pons_key(&k)?; } Ok(!d.pons_key().is_empty()) }).await
}
/// Pons looks at the whole launch and simulates it: nothing is sent.
#[tauri::command]
pub async fn coin_check(app: AppHandle, coin: Coin) -> Res<()> { blocking(move || { let c = pons::Coin::from(coin); c.body()?; let p = with_key(&app)?; p.open()?; p.check(&c).map(|_| ()) }).await }
#[tauri::command]
pub async fn coin_launch(app: AppHandle, coin: Coin, once: String) -> Res<Value> { blocking(move || with_key(&app)?.launch(&coin.into(), &once)).await }
#[tauri::command]
pub async fn coin_at(app: AppHandle, id: String) -> Res<Value> { blocking(move || with_key(&app)?.at(&id)).await }
