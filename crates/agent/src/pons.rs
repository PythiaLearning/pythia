//! Launching a coin on Pons, from an idea: the open model names it, the user checks it, and Pons sends it.
//!
//! Pons signs, pays the gas and the launch fee, and pays the creator fees to the wallet that made the API key.
//! Pythia never sees that wallet's private key, and nothing is launched before the user says so twice.
//! https://docs.ponsfamily.com/launch-api/overview
use crate::Res;
use serde_json::{json, Value as J};

pub const SITE: &str = "https://ponsfamily.com";
pub const API: &str = "https://launchapi.ponsfamily.com/v1";
/// The page of a coin on Pons.
pub fn page(token: &str) -> String { format!("{SITE}/launchpad/{token}") }

// ---------- the coin ----------

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Coin { pub name: String, pub symbol: String, /** PNG, JPEG or WebP in base 64, with or without `data:` in front */ pub image: String, pub twitter: String, pub telegram: String, pub website: String, /** "" for ETH, or an address from `pairs` */ pub pair: String }

/// A name as Pons takes it: letters, digits and single spaces, 32 characters at most.
pub fn name(s: &str) -> String {
    let t: String = s.chars().filter(|c| !matches!(c, '\'' | '’')).map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect(); let mut o = String::new();
    for w in t.split_whitespace() { let n = o.chars().count(); let gap = usize::from(n > 0); if n + gap + w.chars().count() > 32 { if n == 0 { o = w.chars().take(32).collect() } break } if gap > 0 { o.push(' ') } o += w }
    o
}
/// A ticker as Pons takes it: letters and digits, 10 at most, in capitals.
pub fn symbol(s: &str) -> String { s.chars().filter(|c| c.is_ascii_alphanumeric()).take(10).collect::<String>().to_uppercase() }

impl Coin {
    /// What is sent to Pons, once everything Pons would refuse has been said in plain words.
    pub fn body(&self) -> Res<J> {
        let (n, s) = (self.name.trim(), self.symbol.trim().trim_start_matches('$'));
        if n.is_empty() { return Err("Give it a name.".into()) } if n != name(n) { return Err("The name can hold letters, digits and single spaces, 32 characters at most.".into()) }
        if s.is_empty() { return Err("Give it a ticker.".into()) } if s.to_uppercase() != symbol(s) { return Err("The ticker can hold letters and digits, 10 at most.".into()) }
        let i = self.image.trim(); let i = if i.starts_with("data:") { i.split_once(";base64,").map_or("", |x| x.1) } else { i }; if i.is_empty() { return Err("It needs a picture.".into()) }
        if !["iVBORw0KGg", "/9j/", "UklGR"].iter().any(|h| i.starts_with(h)) { return Err("The picture has to be a PNG, a JPEG or a WebP.".into()) } if i.len() / 4 * 3 > 5_000_000 { return Err("The picture is too large: 5 MB at most.".into()) }
        let mut b = json!({"name": n, "symbol": s.to_uppercase(), "image_base64": i}); if !self.pair.trim().is_empty() && self.pair.trim() != "ETH" { b["pair_token"] = json!(self.pair.trim()) }
        for (k, v) in [("twitter", &self.twitter), ("telegram", &self.telegram), ("website", &self.website)] { let v = v.trim(); if !v.is_empty() { b["socials"][k] = json!(if k == "website" { v } else { v.trim_start_matches('@') }) } }
        Ok(b)
    }
}

/// Bytes in base 64, as Pons wants a picture.
pub fn b64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; let mut o = String::with_capacity(b.len() / 3 * 4 + 4);
    for c in b.chunks(3) { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; for k in 0..4 { o.push(if k <= c.len() { A[(n >> (18 - 6 * k)) as usize & 63] as char } else { '=' }) } }
    o
}

// ---------- the idea ----------

/// What a message asks to launch: `None` when it is not that. "launch a coin about a cat called Miaou ($MIAOU)".
pub fn wanted(s: &str) -> Option<(String, Option<String>, Option<String>)> {
    let t = s.trim(); let low = t.to_lowercase(); if low.len() != t.len() || t.ends_with('?') && !["can you", "could you", "please", "peux", "tu peux", "you can"].iter().any(|p| low.starts_with(p)) { return None }
    let w: Vec<(usize, &str)> = low.split_whitespace().map(|x| (x.as_ptr() as usize - low.as_ptr() as usize, x)).collect();
    const LEAD: [&str; 17] = ["can", "could", "you", "please", "pls", "peux", "tu", "vas", "let's", "lets", "now", "hey", "pythia", "ok", "me", "i", "want"]; const VERB: [&str; 12] = ["launch", "create", "make", "deploy", "mint", "start", "lance", "crée", "cree", "créer", "lancer", "fais"]; const COIN: [&str; 7] = ["coin", "memecoin", "token", "jeton", "shitcoin", "crypto", "cryptocurrency"];
    let bare = |x: &str| x.trim_matches(|c: char| !c.is_alphanumeric()).to_string(); let mut i = 0; while i < w.len() && (LEAD.contains(&bare(w[i].1).as_str()) || ["to", "a", "moi"].contains(&bare(w[i].1).as_str())) { i += 1 }
    let v = w.get(i)?; let v = bare(v.1); let v = v.trim_end_matches("-moi"); if !VERB.contains(&v) { return None } let c = (i + 1..w.len().min(i + 6)).find(|&k| COIN.contains(&bare(w[k].1).as_str()))?; if w[i + 1..c].iter().any(|x| ["about", "with", "of", "for", "on", "to", "how", "sur", "avec", "pour", "de"].contains(&bare(x.1).as_str())) { return None }
    // "make a token analysis" is not a launch
    if let Some(n) = w.get(c + 1) { let n = bare(n.1); if !["about", "for", "called", "named", "with", "on", "from", "of", "that", "where", "who", "inspired", "based", "sur", "pour", "qui", "avec", "appelé", "appele", "nommé", "de", "d'un", "d'une", "à", "ticker", "like"].contains(&n.as_str()) && !w[c].1.ends_with([',', ':', '.', '!']) && !w[c + 1].1.starts_with(['$', '(', '"']) { return None } }
    let mut idea = t[w[c].0 + w[c].1.len()..].trim().to_string(); let (mut nm, mut sy) = (None, None);
    let before: Vec<&str> = w[i + 1..c].iter().map(|x| x.1).filter(|x| !["a", "an", "the", "new", "me", "un", "une", "my", "mon", "nouveau", "moi", "us"].contains(x)).collect();
    if let Some(p) = idea.find('$') { let e: String = idea[p + 1..].chars().take_while(|c| c.is_ascii_alphanumeric()).collect(); if !e.is_empty() && e.chars().any(|c| c.is_alphabetic()) { sy = Some(symbol(&e)); idea = format!("{} {}", idea[..p].trim_end_matches(['(', ' ']), idea[p + 1 + e.len()..].trim_start_matches([')', ' '])).trim().to_string() } }
    let l = idea.to_lowercase(); if l.len() == idea.len() { for k in ["called ", "named ", "appelé ", "appele ", "nommé "] { if let Some(p) = l.find(k).filter(|&p| p == 0 || l.as_bytes()[p - 1] == b' ') {
        let rest = &idea[p + k.len()..]; let cut = [" about ", ", ", " with ", " sur ", " avec ", " ticker ", ". "].iter().filter_map(|x| rest.to_lowercase().find(x)).min().unwrap_or(rest.len()); let x = name(&rest[..cut]); if !x.is_empty() { nm = Some(x) } let more = rest[cut..].trim_start_matches([',', ' ', '.']).to_string(); idea = if idea[..p].trim().is_empty() { more } else { format!("{} {}", idea[..p].trim(), more).trim().to_string() }; break
    } } }
    let l = idea.to_lowercase(); if l.len() == idea.len() { for k in ["about ", "for ", "on ", "sur ", "pour ", "inspired by ", "based on ", "with ", "of ", "from ", "that is about "] { if l.starts_with(k) { idea = idea[k.len()..].to_string(); break } } }
    let mut idea = idea.trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | ',' | ':' | '"' | '?')).to_string(); if !before.is_empty() { idea = format!("{} {idea}", before.join(" ")).trim().to_string() }
    if idea.is_empty() { idea = nm.clone().unwrap_or_default() } Some((idea.chars().take(300).collect(), nm, sy))
}

/// The conversation that makes a model name a coin: two examples, then the idea.
pub fn ask(idea: &str) -> Vec<J> {
    let user = |i: &str| json!({"role": "user", "content": format!("The coin is about: {i}\nGive 5 different names, each with its ticker.")}); let bot = |a: &str| json!({"role": "assistant", "content": a});
    vec![json!({"role": "system", "content": "You name coins. You answer with names and tickers, one per line, and nothing else."}),
        user("a turtle that wins every race"), bot("Turbo Turtle | TURBO\nShell Speed | SHELL\nSlow Winner | SLOWIN\nFast Shell | FSHELL\nTurtle Cup | TCUP"),
        user("rainy mondays"), bot("Monday Rain | MRAIN\nWet Monday | WETMON\nGrey Morning | GREY\nUmbrella Club | UMBRA\nPuddle Day | PUDDLE"), user(idea)]
}

/// A ticker that reads like its name. Small models make up letters: theirs is kept when it is one of the
/// words, or a short form with its letters in order; otherwise it is the longest word of the name.
fn ticker(n: &str, s: &str, taken: &dyn Fn(&str) -> bool) -> Option<String> {
    let mut w: Vec<String> = n.split(' ').map(symbol).filter(|x| !x.is_empty()).collect(); let all = w.concat(); let mut at = all.chars(); let within = s.chars().all(|c| at.any(|x| x == c)) && s.chars().next() == all.chars().next();
    if s.len() >= 3 && (w.iter().any(|x| x == s) || all == s || s.len() <= 5 && within) && !taken(s) { return Some(s.into()) }
    w.sort_by_key(|x| std::cmp::Reverse(if x.len() <= 8 { x.len() } else { 0 })); w.push(all); w.into_iter().map(|x| x.chars().take(8).collect::<String>()).find(|x| x.len() >= 3 && x.bytes().any(|c| c.is_ascii_alphabetic()) && !taken(x))
}
/// The names and tickers in what a model answered about `idea`, cleaned to what Pons takes. Small models
/// wander: a line only counts when it holds a name and a ticker, once, and does not come from the examples.
pub fn picks(text: &str, idea: &str) -> Vec<(String, String)> {
    const SAID: [&str; 12] = ["turtle", "shell", "turbo", "monday", "umbrella", "puddle", "rain", "wet", "grey", "bitcoin", "ethereum", "ticker"]; let has = |t: &str, w: &str| t.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|x| x == w);
    let text = text.rsplit("</think>").next().unwrap_or(text); let mut v: Vec<(String, String)> = vec![];
    for l in text.lines() {
        let l = l.trim().trim_start_matches(|c: char| c.is_ascii_digit() || matches!(c, '.' | ')' | '-' | '*' | '•' | ' ' | '#')).replace(['*', '`', '"'], ""); if l.len() > 90 { continue }
        let Some((n, s)) = l.split_once('|').or_else(|| l.rsplit_once('(')).or_else(|| l.rsplit_once(" - ")).or_else(|| l.rsplit_once(" – ")).or_else(|| l.rsplit_once(':')).or_else(|| l.rsplit_once('$')) else { continue };
        let s = s.split(['|', ')', ',']).next().unwrap_or("").trim().trim_start_matches('$'); if s.split_whitespace().count() > 2 { continue } let (n, s) = (name(n), symbol(s)); if s.is_empty() || n.is_empty() || n.eq_ignore_ascii_case("name") || SAID.iter().any(|w| has(&n, w) && !has(idea, w)) || v.iter().any(|x| x.0.eq_ignore_ascii_case(&n)) { continue }
        let Some(s) = ticker(&n, &s, &|t| v.iter().any(|x| x.1 == t)) else { continue }; v.push((n, s)); if v.len() == 5 { break }
    }
    // a name that says what the coin is about comes first; when none does, the one made from the idea leads
    let p = plain(idea); let key: Vec<String> = p.0.to_lowercase().split(' ').filter(|w| w.len() > 2).map(|w| w.chars().take(w.chars().count().max(4) - 1).collect()).collect(); let about = |n: &str| { let n = n.to_lowercase(); key.iter().any(|k| n.contains(k.as_str())) };
    v.sort_by_key(|x| !about(&x.0)); if (v.len() < 3 || !about(&v[0].0)) && !p.0.is_empty() && p.1.len() > 1 && !v.iter().any(|x| x.0 == p.0 || x.1 == p.1) { let at = if v.first().is_some_and(|x| about(&x.0)) { v.len() } else { 0 }; v.insert(at, p) } v.truncate(5); v
}

/// A name and a ticker made from the words of the idea alone, for when no model is open or none of its lines will do.
pub fn plain(idea: &str) -> (String, String) {
    const SMALL: [&str; 44] = ["a", "an", "the", "that", "who", "which", "is", "are", "was", "of", "on", "in", "at", "to", "and", "with", "my", "his", "her", "its", "for", "un", "une", "le", "la", "les", "des", "du", "de", "qui", "que", "est", "sur", "dans", "et", "avec", "mon", "ma", "mes", "son", "sa", "au", "aux", "d"];
    let all = name(&idea.replace(['\'', '’'], " ").chars().take(120).collect::<String>().split_whitespace().filter(|w| w.chars().count() > 1 && !SMALL.contains(&w.to_lowercase().as_str())).take(3).collect::<Vec<_>>().join(" "));
    let n: String = all.split(' ').map(|w| { let mut c = w.chars(); c.next().map(|x| x.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default() }).collect::<Vec<_>>().join(" "); let s = symbol(n.split(' ').max_by_key(|w| w.len().min(6)).unwrap_or("")); (n, s.chars().take(8).collect())
}

// ---------- Pons ----------

/// What an answer of Pons that is not a yes means for the user.
pub fn meaning(e: &J) -> String {
    let (c, m, r) = (e["code"].as_str().unwrap_or(""), e["message"].as_str().unwrap_or("").trim(), e["retry_after"].as_u64().unwrap_or(0));
    match c {
        "unauthorized" => "Pons does not know this key. Make a new one on ponsfamily.com, and paste it here.".into(), "name_blocked" => "Pons does not take this name or this ticker. Choose another.".into(),
        "duplicate_launch" => "You already launched this name and ticker less than ten minutes ago.".into(), "rate_limited" => format!("Pons takes one launch every few seconds. Try again in {} s.", r.max(1)),
        "budget_exhausted" => "Pons has paid for all the launches it pays for today. It starts again at midnight UTC.".into(), "daily_limit_reached" => "Your wallet has made its launches for today. It starts again at midnight UTC.".into(),
        "sponsor_paused" => "Pons is not paying for launches right now. Try again later.".into(), "moderation_rejected" => "Pons refused this picture. Choose another.".into(), "unsupported_image" => "The picture has to be a PNG, a JPEG or a WebP.".into(), "image_too_large" => "The picture is too large: 5 MB and 4096 points at most.".into(),
        "gas_too_high" => "Gas is too high for Pons to pay it right now. No coin was made: try again later.".into(), "expired" | "reverted" | "send_refused" | "economics_changed" => "No coin was made. You can launch it again.".into(),
        "busy" | "unavailable" | "internal" | "upload_unavailable" => "Pons is busy. Try again in a minute.".into(), _ if !m.is_empty() => format!("Pons says: {}", m.chars().take(300).collect::<String>()), _ => "Pons sent an answer that could not be read. Try again in a minute.".into(),
    }
}

#[cfg(feature = "net")]
pub struct Pons { base: String, key: String, http: ureq::Agent }
#[cfg(feature = "net")]
impl Pons {
    /// `PYTHIA_PONS` points it at another address, for tests.
    pub fn new(key: &str) -> Pons { Pons { base: std::env::var("PYTHIA_PONS").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| API.into()), key: key.trim().into(), http: ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(60)).redirects(0).user_agent(concat!("Pythia/", env!("CARGO_PKG_VERSION"), " (+https://pythialearning.fun)")).build() } }
    /// The error comes with its code, so that the caller can tell a refusal from a line that is down.
    fn call(&self, path: &str, body: Option<&J>, once: Option<&str>) -> Result<J, (String, String)> {
        let text = body.map(|b| b.to_string()); let mut last = (String::new(), "Pons does not answer. Check the connection and try again.".to_string());
        // a launch carries its own key: sent twice, it is made once
        for n in 0..4u64 {
            if n > 0 { std::thread::sleep(std::time::Duration::from_millis(400 << n)) }
            let mut q = self.http.request(if text.is_some() { "POST" } else { "GET" }, &format!("{}{path}", self.base)); if !self.key.is_empty() { q = q.set("Authorization", &format!("Bearer {}", self.key)) } if let Some(k) = once { q = q.set("Idempotency-Key", k) }
            let r = match &text { Some(t) => q.set("Content-Type", "application/json").send_string(t), None => q.call() }; let (code, r) = match r { Ok(r) => (r.status(), r), Err(ureq::Error::Status(c, r)) => (c, r), Err(_) => continue };
            let j: J = r.into_string().ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(J::Null); if (200..300).contains(&code) && j.is_object() { return Ok(j) }
            let e = &j["error"]; let c = e["code"].as_str().unwrap_or("").to_string(); last = (c.clone(), if code == 401 { meaning(&json!({"code": "unauthorized"})) } else { meaning(e) }); if !(code >= 500 && c != "sponsor_paused") { break }
        }
        Err(last)
    }
    /// Are launches taken right now? Needs no key.
    pub fn open(&self) -> Res<()> { let s = self.call("/status", None, None).map_err(|e| e.1)?; if s["accepting_launches"] == true { Ok(()) } else { Err("Pons is not taking launches right now. Try again later.".into()) } }
    /// The assets a coin can be paired with: name, symbol and address.
    pub fn pairs(&self) -> Res<J> { self.call("/quote-assets", None, None).map(|j| j["quote_assets"].clone()).map_err(|e| e.1) }
    /// Is the key good, and what is left for today.
    pub fn limits(&self) -> Res<J> { self.call("/account/limits", None, None).map_err(|e| e.1) }
    /// The whole launch, checked and simulated by Pons. Nothing is sent, nothing is spent.
    pub fn check(&self, c: &Coin) -> Res<J> { self.call("/launches/preview", Some(&c.body()?), None).map_err(|e| e.1) }
    /// Launch it. `once` is drawn when the user says yes: the same one never makes two coins.
    pub fn launch(&self, c: &Coin, once: &str) -> Res<J> { self.call("/launches", Some(&c.body()?), Some(once)).map_err(|e| e.1) }
    /// Where a launch stands: `status`, and `token` once it is confirmed. A launch that failed says why in `why`.
    pub fn at(&self, id: &str) -> Res<J> {
        if id.is_empty() || !id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') { return Err("not a launch".into()) }
        let mut j = self.call(&format!("/launches/{id}"), None, None).map_err(|e| e.1)?; let s = j["status"].as_str().unwrap_or("").to_string(); if s == "failed" { j["why"] = json!(meaning(&j["error"])) } if s == "expired" { j["why"] = json!(meaning(&json!({"code": "expired"}))) } if let Some(t) = j["token"].as_str() { j["page"] = json!(page(t)) } Ok(j)
    }
}
