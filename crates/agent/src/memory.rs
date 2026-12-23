//! The agent's memory: the user's rules and past verdicts, one JSON line each, in a file on their
//! own disk. Rules always go into the prompt; verdicts and notes come back when a new question
//! shares their words.
use crate::Res;
use serde_json::{json, Value as J};
use std::{collections::HashSet, fs, path::{Path, PathBuf}};

#[derive(Clone, Debug, PartialEq)]
pub enum Kind { Rule, Verdict, Note }

#[derive(Clone, Debug)]
pub struct Entry { pub kind: Kind, pub text: String, pub ts: i64 }

#[derive(Default)]
pub struct Memory { pub entries: Vec<Entry>, path: Option<PathBuf> }

fn words(s: &str) -> HashSet<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(|w| w.to_string()).collect()
}
fn now() -> i64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0) }

impl Memory {
    /// Open (or start) a memory file.
    pub fn open(path: &Path) -> Res<Memory> {
        let mut m = Memory { entries: vec![], path: Some(path.to_path_buf()) };
        if let Ok(s) = fs::read_to_string(path) {
            for (i, l) in s.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                let v: J = serde_json::from_str(l).map_err(|e| format!("{}: line {}: {e}", path.display(), i + 1))?;
                let kind = match v["kind"].as_str() { Some("rule") => Kind::Rule, Some("verdict") => Kind::Verdict, _ => Kind::Note };
                m.entries.push(Entry { kind, text: v["text"].as_str().unwrap_or("").to_string(), ts: v["ts"].as_i64().unwrap_or(0) });
            }
        }
        Ok(m)
    }
    pub fn add(&mut self, kind: Kind, text: &str) -> Res<()> {
        let e = Entry { kind, text: text.trim().to_string(), ts: now() };
        if let Some(p) = &self.path {
            let k = match e.kind { Kind::Rule => "rule", Kind::Verdict => "verdict", Kind::Note => "note" };
            let line = json!({"kind": k, "text": e.text, "ts": e.ts}).to_string() + "\n";
            use std::io::Write; let mut f = fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| e.to_string())?;
            f.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        }
        self.entries.push(e); Ok(())
    }
    pub fn rules(&self) -> Vec<&Entry> { self.entries.iter().filter(|e| e.kind == Kind::Rule).collect() }
    /// The `k` verdicts and notes that share the most words with `query`, best first.
    pub fn recall(&self, query: &str, k: usize) -> Vec<&Entry> {
        let q = words(query); if q.is_empty() { return vec![] }
        let mut scored: Vec<(f64, &Entry)> = self.entries.iter().filter(|e| e.kind != Kind::Rule).filter_map(|e| {
            let w = words(&e.text); let inter = q.intersection(&w).count(); if inter == 0 { return None }
            Some((inter as f64 / ((q.len() * w.len()) as f64).sqrt(), e))
        }).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(b.1.ts.cmp(&a.1.ts)));
        scored.into_iter().take(k).map(|x| x.1).collect()
    }
    /// The memory as it goes into the system prompt for `query`.
    pub fn context(&self, query: &str) -> String {
        let mut s = String::new();
        let r = self.rules(); if !r.is_empty() { s.push_str("The user's rules:\n"); for e in r { s.push_str(&format!("- {}\n", e.text)) } }
        let m = self.recall(query, 3); if !m.is_empty() { s.push_str("Earlier, on similar questions:\n"); for e in m { s.push_str(&format!("- {}\n", e.text)) } }
        s
    }
}
