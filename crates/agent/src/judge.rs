//! How the user judges a token, learned from the calls they make: "keep" or "pass", with a reason when they
//! give one. A small Gaussian process, trained in an instant on this computer from the numbers of each report:
//! it starts from the user's rules and moves away from them only where their calls say so. It guesses what
//! *they* would do, and says which of their calls it leans on. It never says what a token is worth.
//!
//! Everything is kept in one folder: rules.json, calls.jsonl, and the last report of each token.
use crate::{chain::{find_address, verdict, Report, Rules}, Res};
use serde_json::{json, Value as J};
use std::{fs, path::{Path, PathBuf}};

/// What is compared, the value that counts as one step, and whether more of it is better.
const SCALE: [(&str, f64, bool); 8] = [("wallet", 5.0, false), ("top", 30.0, false), ("linked", 10.0, false), ("launch", 5.0, false), ("liquidity", 5.0, true), ("locked", 80.0, true), ("launches", 5.0, false), ("holders", 200.0, true)];
const WORDS: [(&str, &[&str]); 9] = [("launch", &["launch", "insider", "snip", "bundl", "team"]), ("linked", &["link", "cluster", "same", "origin", "funded"]), ("wallet", &["wallet", "whale", "largest", "big"]), ("top", &["top", "concentrat"]), ("locked", &["lock", "pull", "rug"]), ("liquidity", &["liq", "thin", "pool"]), ("launches", &["earlier", "serial", "past", "before", "launches", "dev"]), ("contract", &["contract", "verified", "source"]), ("holders", &["holder", "people", "communit"])];
/// The checks a reason speaks of: "insiders dumped, thin liquidity" is about the launch and the liquidity.
pub fn about(why: &str) -> Vec<&'static str> { let w = why.to_lowercase(); let mut v: Vec<&'static str> = vec![]; for t in w.split(|c: char| !c.is_alphanumeric()) { if t.is_empty() { continue } if let Some(x) = WORDS.iter().find(|x| x.0 == t).or_else(|| WORDS.iter().find(|x| x.1.iter().any(|p| t.starts_with(p)))) { if !v.contains(&x.0) { v.push(x.0) } } } v }

#[derive(Clone, Debug)]
pub struct Call { pub address: String, pub name: String, pub symbol: String, pub keep: bool, pub why: String, pub at: i64, x: [f64; 8] }
/// `keep` is None when it could go either way. `like` are the calls it leans on, `about` the check that weighed most.
#[derive(Clone, Debug)]
pub struct Guess { pub score: f64, pub keep: Option<bool>, pub about: String, pub like: Vec<(String, bool)>, pub calls: usize }
impl Guess {
    pub fn text(&self) -> String {
        let n = format!("Learned from {} call{} of yours.", self.calls, if self.calls == 1 { "" } else { "s" }); let l = |k: bool| self.like.iter().filter(|x| x.1 == k).map(|x| x.0.as_str()).collect::<Vec<_>>().join(" and ");
        match self.keep { None => format!("This one could go either way for you. {n}"), Some(k) => { let s = l(k); format!("You would {}{} {n}", if k { "keep it" } else { "pass" }, if s.is_empty() { ", by your rules.".into() } else { format!(": {} looks like {s}, which you {}.", self.about, if k { "kept" } else { "passed on" }) }) } }
    }
    pub fn to_json(&self) -> J { json!({"score": self.score, "keep": self.keep, "about": self.about, "like": self.like.iter().map(|(n, k)| json!({"name": n, "keep": k})).collect::<Vec<_>>(), "calls": self.calls, "text": self.text()}) }
}

/// Each number on a scale where 0 is as good as it gets and 0.7 is the usual limit. What was not read sits at the limit.
fn features(facts: &J) -> [f64; 8] {
    let mut x = [2f64.ln(); 8]; for (i, (k, lim, up)) in SCALE.iter().enumerate() { let v = if *k == "holders" { facts["holders"].as_f64() } else { facts["values"][*k].as_f64() }; if let Some(v) = v { x[i] = (if *up { lim / v.max(lim / 10.0) } else { v.max(0.0) / lim }).min(6.0).ln_1p() } } x
}
/// Where the rules alone stand: +0.6 when none is broken, further down with each one that is.
fn prior(facts: &J, rules: &Rules) -> f64 { let v = |k: &str| facts["values"][k].as_f64(); let n = rules.list().iter().filter(|(k, _, lim)| v(k).map_or(false, |v| if matches!(*k, "liquidity" | "locked") { v < *lim } else { v > *lim })).count(); match n { 0 => 0.6, 1 => -0.3, _ => -0.8 } }
fn near(a: f64, b: f64) -> f64 { (-(a - b).powi(2) / (2.0 * 0.45f64.powi(2))).exp() }
/// Alike number by number, and alike as a whole.
fn alike(a: &[f64; 8], b: &[f64; 8], w: &[f64; 8]) -> f64 { let s: f64 = w.iter().sum(); let (mut each, mut all) = (0.0, 1.0f64); for i in 0..8 { let k = near(a[i], b[i]); each += w[i] / s * k; all *= k.powf(w[i] / s * 4.0) } 0.65 * each + 0.35 * all }
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len(); for i in 0..n { let p = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap(); a.swap(i, p); b.swap(i, p); for r in i + 1..n { let m = a[r][i] / a[i][i]; if m != 0.0 { for c in i..n { a[r][c] -= m * a[i][c] } b[r] -= m * b[i] } } }
    for i in (0..n).rev() { for c in i + 1..n { b[i] -= a[i][c] * b[c] } b[i] /= a[i][i] } b
}

pub struct Desk { dir: PathBuf, pub rules: Rules, pub calls: Vec<Call>, /** the report each call was made on */ facts: Vec<J> }
fn now() -> i64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0) }
fn read(p: &Path) -> J { fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(J::Null) }
impl Desk {
    pub fn open(dir: &Path) -> Desk {
        let mut d = Desk { dir: dir.into(), rules: Rules::from_json(&read(&dir.join("rules.json"))), calls: vec![], facts: vec![] };
        for v in fs::read_to_string(dir.join("calls.jsonl")).unwrap_or_default().lines().filter_map(|l| serde_json::from_str::<J>(l).ok()) { d.put(&v) } d
    }
    fn put(&mut self, v: &J) {
        let s = |k: &str| v[k].as_str().unwrap_or("").to_string(); let a = s("address"); if let Some(i) = self.calls.iter().position(|c| c.address == a) { self.calls.remove(i); self.facts.remove(i); }
        if let Some(keep) = v["keep"].as_bool() { let facts = json!({"values": v["values"], "holders": v["holders"]}); self.calls.push(Call { x: features(&facts), address: a, name: s("name"), symbol: s("symbol"), keep, why: s("why"), at: v["at"].as_i64().unwrap_or(0) }); self.facts.push(facts) }
    }
    /// The user's own keys: for the explorer, and for launching on Pons, when they gave one. They stay in this folder.
    pub fn key(&self) -> String { self.secret("explorer.key") }
    pub fn save_key(&self, k: &str) -> Res<()> { self.keep_secret("explorer.key", k) }
    pub fn pons_key(&self) -> String { self.secret("pons.key") }
    pub fn save_pons_key(&self, k: &str) -> Res<()> { if !k.trim().is_empty() && !k.trim().starts_with("pons_") { return Err("A Pons key starts with pons_live_".into()) } self.keep_secret("pons.key", k) }
    fn secret(&self, f: &str) -> String { fs::read_to_string(self.dir.join(f)).unwrap_or_default().trim().into() }
    fn keep_secret(&self, f: &str, k: &str) -> Res<()> {
        let (k, p) = (k.trim(), self.dir.join(f)); if k.is_empty() { fs::remove_file(p).ok(); return Ok(()) } if k.len() < 8 || k.len() > 200 || !k.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') { return Err("That does not look like a key".into()) }
        fs::create_dir_all(&self.dir).ok(); fs::remove_file(&p).ok(); let mut o = fs::OpenOptions::new(); o.write(true).create_new(true); #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; o.mode(0o600); } use std::io::Write; o.open(p).and_then(|mut f| f.write_all(k.as_bytes())).map_err(|e| e.to_string())
    }
    pub fn save_rules(&self) -> Res<()> { fs::create_dir_all(&self.dir).ok(); fs::write(self.dir.join("rules.json"), serde_json::to_string_pretty(&self.rules.to_json()).unwrap()).map_err(|e| e.to_string()) }
    /// The user's call on a token: `Some(true)` to keep, `Some(false)` to pass, `None` to take a call back.
    pub fn call(&mut self, r: &J, keep: Option<bool>, why: &str) -> Res<()> {
        let v = json!({"address": r["address"], "name": r["name"], "symbol": r["symbol"], "keep": keep, "why": why.trim(), "at": now(), "values": r["facts"]["values"], "holders": r["facts"]["holders"]}); if r["address"].as_str().and_then(find_address).is_none() { return Err("There is no token to judge yet".into()) }
        use std::io::Write; fs::create_dir_all(&self.dir).ok(); let mut f = fs::OpenOptions::new().create(true).append(true).open(self.dir.join("calls.jsonl")).map_err(|e| e.to_string())?; writeln!(f, "{v}").map_err(|e| e.to_string())?; self.put(&v); Ok(())
    }
    pub fn called(&self, address: &str) -> Option<&Call> { self.calls.iter().find(|c| c.address.eq_ignore_ascii_case(address)) }
    /// What the user would do with this token. None before their first call.
    pub fn guess(&self, facts: &J) -> Option<Guess> {
        if self.calls.is_empty() { return None } let from = self.calls.len().saturating_sub(200); let (calls, old) = (&self.calls[from..], &self.facts[from..]); let x = features(facts); let mut w = [1.0; 8];
        // what they give as a reason counts for more
        for c in calls { for a in about(&c.why) { if let Some(i) = SCALE.iter().position(|s| s.0 == a) { w[i] += 1.5 } } } let k: Vec<Vec<f64>> = calls.iter().enumerate().map(|(i, a)| calls.iter().enumerate().map(|(j, b)| alike(&a.x, &b.x, &w) + if i == j { 0.05 } else { 0.0 }).collect()).collect();
        let a = solve(k, calls.iter().zip(old).map(|(c, f)| if c.keep { 1.0 } else { -1.0 } - prior(f, &self.rules)).collect()); let score = prior(facts, &self.rules) + calls.iter().zip(&a).map(|(c, a)| a * alike(&c.x, &x, &w)).sum::<f64>();
        let keep = if score > 0.15 { Some(true) } else if score < -0.15 { Some(false) } else { None }; let side = if score > 0.0 { 1.0 } else { -1.0 };
        // the check that pushed that way the most, and the calls that agree on it
        let part = |i: usize| side * w[i] * calls.iter().zip(&a).map(|(c, a)| a * near(c.x[i], x[i])).sum::<f64>(); let top = (0..8).max_by(|&i, &j| part(i).total_cmp(&part(j))).unwrap();
        let mut l: Vec<(f64, &Call)> = calls.iter().filter(|c| Some(c.keep) == keep).map(|c| (near(c.x[top], x[top]) * alike(&c.x, &x, &w), c)).filter(|l| l.0 > 0.3).collect(); l.sort_by(|a, b| b.0.total_cmp(&a.0));
        let about = match SCALE[top].0 { "wallet" => "its largest wallet", "top" => "its top 10", "linked" => "its linked wallets", "launch" => "its launch", "liquidity" => "its liquidity", "locked" => "its liquidity lock", "launches" => "its deployer's past", _ => "its number of holders" };
        Some(Guess { score, keep, about: about.into(), like: l.iter().take(2).map(|(_, c)| (c.name.clone(), c.keep)).collect(), calls: self.calls.len() })
    }
    /// Keep the last report of a token, to open it again without the network.
    pub fn file(&self, r: &Report) -> J { let mut j = r.to_json(); j["at"] = json!(now()); let d = self.dir.join("tokens"); fs::create_dir_all(&d).ok(); fs::write(d.join(format!("{}.json", r.address)), j.to_string()).ok(); j }
    /// A kept report under the rules of today, with the user's own call on it, or what they would likely do.
    pub fn view(&self, address: &str) -> Option<J> {
        let mut j = self.report(address)?; let vals = j["facts"]["values"].clone(); let (mut f, mut u) = (0, 0);
        for c in j["checks"].as_array_mut()? { let id = c["id"].as_str().unwrap_or("").to_string(); if let (Some(v), Some((k, _, lim))) = (vals[&id].as_f64(), self.rules.list().into_iter().find(|r| r.0 == id)) { let ok = if matches!(k, "liquidity" | "locked") { v >= lim } else { v <= lim }; c["state"] = json!(if ok { "ok" } else { "flag" }) } match c["state"].as_str() { Some("flag") => f += 1, Some("unknown") => u += 1, _ => {} } }
        j["flags"] = json!(f); j["verdict"] = json!(verdict(f, u)); let checks = j["checks"].as_array().cloned().unwrap_or_default(); j["facts"]["risk"] = crate::chain::risk_of(&vals, &checks, &self.rules); j["call"] = self.called(address).map_or(J::Null, |c| json!({"keep": c.keep, "why": c.why, "at": c.at})); j["guess"] = if self.called(address).is_some() { J::Null } else { self.guess(&j["facts"]).map_or(J::Null, |g| g.to_json()) }; Some(j)
    }
    pub fn report(&self, address: &str) -> Option<J> { let j = read(&self.dir.join("tokens").join(format!("{}.json", find_address(address)?))); (!j.is_null()).then_some(j) }
    /// The tokens read so far, the latest first.
    pub fn seen(&self) -> Vec<J> {
        let mut v: Vec<J> = fs::read_dir(self.dir.join("tokens")).into_iter().flatten().flatten().map(|e| read(&e.path())).filter(|j| j["address"].is_string()).map(|j| json!({"address": j["address"], "name": j["name"], "symbol": j["symbol"], "flags": j["flags"], "at": j["at"], "keep": self.called(j["address"].as_str().unwrap_or("")).map(|c| c.keep)})).collect(); v.sort_by_key(|j| -j["at"].as_i64().unwrap_or(0)); v
    }
    pub fn dir(&self) -> &Path { &self.dir }
    /// Worth waking the user for: they would keep it, or, while they never judged anything, no rule is broken.
    /// What could not be read does not count as good.
    pub fn wants(&self, r: &Report) -> bool { let read = ["wallet", "top", "launch"].iter().all(|k| r.facts["values"][*k].is_number()); read && match self.guess(&r.facts) { Some(g) => g.keep == Some(true), None => r.flags() == 0 } }
    pub fn forget(&self, address: &str) -> Res<()> { let a = find_address(address).ok_or("not a token")?; fs::remove_file(self.dir.join("tokens").join(format!("{a}.json"))).map_err(|e| e.to_string()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn token(i: u64, launch: f64, ratio: f64, wallet: f64, launches: f64) -> J { json!({"address": format!("0x{i:040x}"), "name": format!("T{i}"), "symbol": "T", "facts": {"holders": 50 + i * 7 % 400, "values": {"wallet": wallet, "top": 18.0 + wallet * 1.5, "linked": (i % 5) as f64, "launch": launch, "liquidity": ratio, "locked": 100.0, "launches": launches}}}) }
    fn dice(s: &mut u64) -> f64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; (*s >> 11) as f64 / (1u64 << 53) as f64 }
    #[test]
    fn it_takes_on_the_way_the_user_judges() {
        let dir = std::env::temp_dir().join(format!("pythia-desk-{}", std::process::id())); fs::remove_dir_all(&dir).ok(); let mut d = Desk::open(&dir); let (mut s, mut n) = (88172645463325252u64, 0);
        let mut new = |s: &mut u64| { n += 1; token(n, 9.0 * dice(s), 40.0 * dice(s), 8.0 * dice(s), (12.0 * dice(s)).floor()) }; assert!(d.guess(&new(&mut s)["facts"]).is_none());
        // someone stricter than the rules on insiders, and who does not mind a serial deployer or a big wallet
        let user = |t: &J| t["facts"]["values"]["launch"].as_f64().unwrap() < 2.5; let exam: Vec<J> = (0..400).map(|_| new(&mut s)).collect(); let right = |d: &Desk| exam.iter().filter(|t| d.guess(&t["facts"]).map_or(prior(&t["facts"], &d.rules) > 0.0, |g| g.score > 0.0) == user(t)).count() as f64 / 400.0;
        let before = right(&d); let mut after = vec![]; for i in 1..=24 { let t = new(&mut s); let k = user(&t); d.call(&t, Some(k), if k { "" } else { "insiders" }).unwrap(); if [3, 6, 12, 24].contains(&i) { after.push(right(&d)) } } println!("agrees with the user on new tokens: rules alone {:.0}%, after 3, 6, 12, 24 calls {:?}", 100.0 * before, after.iter().map(|a| (100.0 * a).round()).collect::<Vec<_>>());
        assert!(after[2] > 0.8 && after[3] > 0.85, "{after:?}"); let e = Desk::open(&dir); assert_eq!(e.calls.len(), 24); assert!((right(&e) - after[3]).abs() < 1e-9); // read back from the disk
        // a call that goes against the guess turns it, and taking it back turns it again
        let t = token(9000, 0.5, 30.0, 3.0, 0.0); assert_eq!(d.guess(&t["facts"]).unwrap().keep, Some(true)); d.call(&t, Some(false), "").unwrap(); assert_eq!(d.guess(&t["facts"]).unwrap().keep, Some(false), "{:?}", d.guess(&t["facts"])); d.call(&t, None, "").unwrap(); assert_eq!(d.guess(&t["facts"]).unwrap().keep, Some(true)); assert!(d.called("0x0000000000000000000000000000000000002328").is_none());
        println!("{}", d.guess(&token(9001, 7.0, 30.0, 3.0, 0.0)["facts"]).unwrap().text());
        // a kept report follows the rules when they change
        let mut t = token(9002, 4.0, 30.0, 3.0, 0.0); t["checks"] = json!([{"id": "launch", "state": "ok", "title": "The launch", "text": "x"}, {"id": "contract", "state": "ok"}, {"id": "locked", "state": "unknown"}]); t["facts"]["values"]["locked"] = J::Null; fs::create_dir_all(dir.join("tokens")).unwrap(); fs::write(dir.join("tokens").join(format!("{}.json", t["address"].as_str().unwrap())), t.to_string()).unwrap();
        let a = t["address"].as_str().unwrap(); let r0 = d.view(a).unwrap()["facts"]["risk"]["score"].as_u64().unwrap(); assert_eq!(d.view(a).unwrap()["flags"], 0); d.rules.set("launch", 2.0).unwrap(); d.save_rules().unwrap(); let v = Desk::open(&dir).view(a).unwrap(); assert!(v["facts"]["risk"]["score"].as_u64().unwrap() > r0, "a stricter rule, a higher risk"); assert_eq!((v["flags"].as_u64(), v["checks"][0]["state"].as_str(), v["verdict"].as_str()), (Some(1), Some("flag"), Some("1 of your rules is broken, 1 could not be checked."))); assert!(v["guess"]["text"].is_string() && v["call"].is_null());
        d.call(&t, Some(true), "").unwrap(); assert_eq!(d.view(a).unwrap()["call"]["keep"], true); assert_eq!(d.seen()[0]["keep"], true); d.forget(a).unwrap(); assert!(d.view(a).is_none()); fs::remove_dir_all(&dir).ok();
        assert_eq!(about("Insiders dumped, thin liquidity"), ["launch", "liquidity"]); assert_eq!(about("launches"), ["launches"]); assert!(about("no idea").is_empty());
    }
}
