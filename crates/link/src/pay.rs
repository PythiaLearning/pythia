//! Paid answers: `pythia serve --price 10 --pay-to 0x…` charges per answer in a token, paid straight
//! to the author's wallet. No account, no custody, no contract of our own, and Pythia never sees a
//! private key: it only reads the chain.
//!
//! A buyer asks for an invoice and gets an API key and an exact amount. The amount carries a few
//! millionths that no other open invoice has, so the transfer that matches it belongs to that buyer.
//! When the chain shows it, the key is worth the answers it paid for. The ledger is a file on the
//! author's disk; keys are stored only as hashes.
//!
//! The chain is read by one background thread (`watch`). It never holds the ledger while it waits
//! for the node, so a slow node delays payments and nothing else.
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::PathBuf, sync::{Arc, Mutex, MutexGuard}, time::{Duration, SystemTime, UNIX_EPOCH}};

/// Where `--token`, `--rpc` and `--chain-id` point when they are not given: $PYTHIA on Robinhood Chain.
pub const TOKEN: &str = "0xa1d07be84428d97fe4ba1b1827f6916368f340de";
pub const RPC: &str = "https://rpc.mainnet.chain.robinhood.com";
pub const CHAIN: u64 = 4663;
const TRANSFER: &str = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef";
/// Blocks on top of a transfer before it counts.
const DEPTH: u64 = 20;
const MAX_OPEN: usize = 2000;
const MAX_ANSWERS: u64 = 1000;
/// Invoices one client can open in an hour, so that nobody can fill the list alone.
const PER_HOUR: usize = 20;
/// An invoice is good for two hours, always. Unless its place is needed, a payment is still taken for a day.
const VALID: u64 = 2 * 3600;
const KEPT: u64 = 24 * 3600;
/// Most blocks to ask the node for at once.
const SPAN: u64 = 10_000;

type Res<T> = Result<T, String>;
pub trait Chain: Send + Sync { fn call(&self, method: &str, params: J) -> Res<J>; }
pub struct Rpc { pub url: String, http: ureq::Agent }
impl Rpc { pub fn new(url: &str) -> Rpc { Rpc { url: url.into(), http: ureq::AgentBuilder::new().timeout(Duration::from_secs(8)).build() } } }
impl Chain for Rpc {
    fn call(&self, method: &str, params: J) -> Res<J> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let t = match self.http.post(&self.url).set("Content-Type", "application/json").send_string(&body) { Ok(r) | Err(ureq::Error::Status(_, r)) => r.into_string().map_err(|e| e.to_string())?, Err(e) => return Err(format!("{}: {e}", self.url)) };
        let v: J = serde_json::from_str(&t).map_err(|_| format!("{}: not a JSON-RPC answer", self.url))?;
        if !v["error"].is_null() { return Err(format!("{method}: {}", v["error"]["message"].as_str().unwrap_or("refused"))) }
        Ok(v["result"].clone())
    }
}

pub fn is_address(a: &str) -> bool { a.len() == 42 && a.starts_with("0x") && a[2..].bytes().all(|c| c.is_ascii_hexdigit()) }
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }
fn num(v: &J) -> Res<u64> { v.as_str().and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()).ok_or_else(|| "the node sent something that is not a number".into()) }
fn units(hex: &str) -> Option<u128> { let h = hex.trim_start_matches("0x"); let n = h.len().saturating_sub(32); if !h.is_ascii() || h[..n].bytes().any(|c| c != b'0') { return None } u128::from_str_radix(&h[n..], 16).ok() }
fn hash(k: &str) -> String { Sha256::digest(k.as_bytes()).iter().map(|b| format!("{b:02x}")).collect() }
fn random<const N: usize>() -> Res<[u8; N]> { let mut b = [0; N]; getrandom::fill(&mut b).map_err(|e| e.to_string())?; Ok(b) }

/// "12.5" -> 12.5 * 10^dec, exactly, with at most six decimals.
pub fn parse(s: &str, dec: u32) -> Res<u128> {
    let bad = || format!("\"{s}\" is not a price; use a number with at most six decimals, like 10 or 0.5");
    let (a, b) = s.split_once('.').unwrap_or((s, "")); if a.is_empty() || b.len() > 6 || !(a.to_string() + b).bytes().all(|c| c.is_ascii_digit()) { return Err(bad()) }
    let n = 10u128.pow(dec); let f: u128 = if b.is_empty() { 0 } else { format!("{b:0<6}").parse().map_err(|_| bad())? };
    a.parse::<u128>().ok().and_then(|a| a.checked_mul(n)).map(|x| x + f * (n / 1_000_000)).filter(|x| *x > 0).ok_or_else(bad)
}
pub fn show(x: u128, dec: u32) -> String { let n = 10u128.pow(dec); let f = format!("{:0w$}", x % n, w = dec as usize); let f = f.trim_end_matches('0'); if f.is_empty() { (x / n).to_string() } else { format!("{}.{f}", x / n) } }

/// Why there is no invoice: the request is wrong, too many are open, or it cannot be done right now.
#[derive(Debug, PartialEq)]
pub enum No { Bad(String), Many(String), Down(String) }

pub struct Pay { chain: Arc<dyn Chain>, file: PathBuf, token: String, to: String, price: u128, dec: u32, symbol: String, chain_id: u64, next: u64, keys: J, seen: Vec<String>, earned: u128,
    /// Last block known to be deep enough, and what went wrong with the last read of the chain.
    head: u64, trouble: Option<String>, made: HashMap<String, Vec<u64>> }

/// A panic elsewhere never makes the ledger unreadable: every change is on disk before it counts.
pub fn lock(p: &Mutex<Pay>) -> MutexGuard<'_, Pay> { p.lock().unwrap_or_else(|e| e.into_inner()) }

impl Pay {
    /// Checks the node, the chain and the token before anything is sold.
    pub fn open(chain: Arc<dyn Chain>, chain_id: u64, token: &str, to: &str, price: &str, file: PathBuf) -> Res<Pay> {
        if !is_address(to) { return Err("--pay-to needs your wallet address, 0x followed by 40 characters".into()) }
        if !is_address(token) { return Err("--token is a contract address, 0x followed by 40 characters".into()) }
        let id = num(&chain.call("eth_chainId", json!([]))?)?; if id != chain_id { return Err(format!("this node is on chain {id}, expected {chain_id}")) }
        let ask = |data: &str| chain.call("eth_call", json!([{"to": token, "data": data}, "latest"]));
        let dec = num(&ask("0x313ce567")?).map_err(|_| "this token contract has no decimals()")? as u32; if !(6..=24).contains(&dec) { return Err(format!("tokens with {dec} decimals are not supported")) }
        let symbol = ask("0x95d89b41").ok().and_then(|v| { let h = v.as_str()?.trim_start_matches("0x").to_string(); let n = usize::from_str_radix(h.get(64..128)?, 16).ok().filter(|n| *n <= 32)?;
            let b: Option<Vec<u8>> = (0..n).map(|i| u8::from_str_radix(h.get(128 + 2 * i..130 + 2 * i)?, 16).ok()).collect(); String::from_utf8(b?).ok().filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric())) }).unwrap_or_else(|| "tokens".into());
        let head = num(&chain.call("eth_blockNumber", json!([]))?)?.saturating_sub(DEPTH);
        let mut p = Pay { chain, file, token: token.to_ascii_lowercase(), to: to.to_ascii_lowercase(), price: parse(price, dec)?, dec, symbol, chain_id, next: 0, keys: json!({}), seen: vec![], earned: 0, head, trouble: None, made: HashMap::new() };
        if let Ok(t) = fs::read_to_string(&p.file) {
            let v: J = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.file.display()))?;
            if v["token"] != p.token || v["pay_to"] != p.to || v["chain_id"] != chain_id { return Err(format!("{} belongs to another wallet or token; pass --ledger with a new file name", p.file.display())) }
            p.next = v["next_block"].as_u64().unwrap_or(0); p.keys = v["keys"].clone(); p.earned = v["earned"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0);
            p.seen = v["transfers"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect();
        }
        p.save()?; Ok(p)
    }
    fn save(&self) -> Res<()> {
        let v = json!({"token": self.token, "pay_to": self.to, "chain_id": self.chain_id, "next_block": self.next, "earned": self.earned.to_string(), "transfers": self.seen, "keys": self.keys});
        let t = self.file.with_extension("tmp"); fs::write(&t, serde_json::to_string_pretty(&v).unwrap()).and_then(|_| fs::rename(&t, &self.file)).map_err(|e| format!("{}: {e}", self.file.display()))
    }
    pub fn price_text(&self) -> String { format!("{} {}", show(self.price, self.dec), self.symbol) }
    pub fn terms(&self) -> J { json!({"price": show(self.price, self.dec), "symbol": self.symbol, "token": self.token, "chain_id": self.chain_id, "pay_to": self.to, "per": "answer", "max_answers": MAX_ANSWERS}) }
    fn is_open(k: &J) -> bool { k["paid"] == false }

    fn waiting(&self) -> bool { self.keys.as_object().unwrap().values().any(Pay::is_open) }

    fn fresh(&self) -> bool { let t = now(); self.keys.as_object().unwrap().values().any(|k| Pay::is_open(k) && k["at"].as_u64().map_or(false, |a| a + 900 > t)) }

    /// A new key and the exact amount that activates it. `client` is who asks, for the hourly limit;
    /// empty when it cannot be known.
    pub fn invoice(&mut self, answers: u64, client: &str) -> Result<J, No> {
        if !(1..=MAX_ANSWERS).contains(&answers) { return Err(No::Bad(format!("\"answers\" is a number from 1 to {MAX_ANSWERS}"))) }
        if self.trouble.is_some() { return Err(No::Down("the chain cannot be read right now; try again in a minute".into())) }
        let t = now(); self.made.retain(|_, v| { v.retain(|x| x + 3600 > t); !v.is_empty() });
        if !client.is_empty() && self.made.get(client).map_or(0, Vec::len) >= PER_HOUR { return Err(No::Many("you have opened many invoices this hour; pay one of them, or try again later".into())) }
        // nothing was owed before now, so there is nothing to look for in older blocks
        if !self.waiting() { self.next = self.next.max(self.head) }
        let read = self.next >= self.head; let ks = self.keys.as_object_mut().unwrap();
        // an invoice is only dropped once the blocks that could hold its payment have been read
        if read { ks.retain(|_, k| !Pay::is_open(k) || k["at"].as_u64().map_or(false, |a| a + KEPT > t)) }
        if ks.values().filter(|k| Pay::is_open(k)).count() >= MAX_OPEN {
            let old = ks.iter().filter(|(_, k)| Pay::is_open(k)).min_by_key(|(_, k)| k["at"].as_u64()).map(|(h, k)| (h.clone(), k["at"].as_u64().unwrap_or(t)));
            match old { Some((h, a)) if read && a + VALID + 600 < t => { ks.remove(&h); } _ => return Err(No::Many("too many invoices are waiting; try again in a few minutes".into())) }
        }
        let base = self.price.checked_mul(answers as u128).ok_or_else(|| No::Bad("the amount is too large".into()))?; let step = 10u128.pow(self.dec) / 1_000_000;
        for _ in 0..200 {
            let r = random::<4>().map_err(No::Down)?; let amt = base + (u32::from_le_bytes(r) % 9999 + 1) as u128 * step; let units = amt.to_string();
            if ks.values().any(|k| Pay::is_open(k) && k["units"] == units) { continue }
            let key = format!("pyk_{}", random::<24>().map_err(No::Down)?.iter().map(|b| format!("{b:02x}")).collect::<String>());
            ks.insert(hash(&key), json!({"units": units, "answers": answers, "left": 0, "paid": false, "at": t})); self.save().map_err(No::Down)?;
            self.made.entry(client.into()).or_default().push(t);
            return Ok(json!({"api_key": key, "answers": answers, "amount": show(amt, self.dec), "amount_units": units, "symbol": self.symbol, "token": self.token, "chain_id": self.chain_id, "pay_to": self.to, "valid_for_seconds": VALID}));
        }
        Err(No::Many("too many invoices are waiting for this amount; ask for another number of answers".into()))
    }
    fn credit(&mut self, l: &J) {
        // checked again here: the node's filter is not taken on trust
        let t = |i: usize| l["topics"][i].as_str().unwrap_or("").to_ascii_lowercase();
        if l["removed"] == true || l["address"].as_str().map(|a| a.to_ascii_lowercase()) != Some(self.token.clone()) || t(0) != TRANSFER || t(2) != format!("0x{:0>64}", &self.to[2..]) { return }
        let (Some(tx), Some(amt)) = (l["transactionHash"].as_str(), l["data"].as_str().and_then(units)) else { return };
        let id = format!("{tx}:{}", l["logIndex"].as_str().unwrap_or("0")); if amt == 0 || self.seen.contains(&id) { return }
        let u = amt.to_string(); let dec = self.dec;
        match self.keys.as_object_mut().unwrap().values_mut().find(|k| Pay::is_open(k) && k["units"] == u) {
            Some(k) => { k["paid"] = json!(true); k["left"] = k["answers"].clone(); k["tx"] = json!(tx); self.earned += amt; self.seen.push(id); println!("paid: {} {} for {} answer(s) · {tx}", show(amt, dec), self.symbol, k["answers"]) }
            None => eprintln!("a transfer of {} {} matches no invoice · {tx}", show(amt, dec), self.symbol),
        }
    }
    /// (paid, answers left) for a key, or None for a key this ledger does not know.
    /// An error means this key may have been paid, but the chain could not be read to tell.
    pub fn status(&self, key: &str) -> Res<Option<(bool, u64)>> {
        match self.keys.get(hash(key)).map(|k| (k["paid"] == true, k["left"].as_u64().unwrap_or(0))) { Some((false, _)) if self.trouble.is_some() => Err(self.trouble.clone().unwrap()), x => Ok(x) }
    }
    /// Takes one answer from a key, on disk first.
    pub fn take(&mut self, key: &str) -> Res<u64> {
        let h = hash(key); let k = self.keys.get_mut(&h).ok_or("unknown key")?; let left = k["left"].as_u64().unwrap_or(0).checked_sub(1).ok_or("no answers left on this key")?;
        k["left"] = json!(left); self.save()?; Ok(left)
    }
}

/// Reads the next stretch of the chain and activates the keys it pays for. The ledger is locked to
/// plan the read and to write down what was found, never while the node is thinking.
/// True when there are more blocks to read.
fn step(p: &Mutex<Pay>, chain: &dyn Chain, span: &mut u64) -> Res<bool> {
    let head = num(&chain.call("eth_blockNumber", json!([]))?)?.saturating_sub(DEPTH);
    let (from, to, q) = {
        let mut p = lock(p); p.head = p.head.max(head); if !p.waiting() || p.next > head { return Ok(false) }
        let (from, to) = (p.next, head.min(p.next + *span - 1));
        (from, to, json!([{"address": p.token, "fromBlock": format!("0x{from:x}"), "toBlock": format!("0x{to:x}"), "topics": [TRANSFER, null, format!("0x{:0>64}", &p.to[2..])]}]))
    };
    // many nodes refuse a wide range: ask for less, then widen again
    let logs = match chain.call("eth_getLogs", q) { Ok(l) => l, Err(_) if *span > 100 => { *span /= 10; return Ok(true) } Err(e) => return Err(e) };
    let logs = logs.as_array().ok_or("the node sent no list of transfers")?; *span = (*span * 2).min(SPAN);
    let mut p = lock(p); if p.next != from { return Ok(true) }
    for l in logs { p.credit(l) } p.next = to + 1; p.save()?; Ok(p.next <= head)
}
/// What a visitor of a shared AI is told about paying; nothing (None) when their question can be answered.
/// `m` is what they sent: {"answers": 10} asks for an invoice, {"key": …} says which one they paid.
pub fn gate(p: &Mutex<Pay>, guest: &str, m: &J, take: bool) -> Option<J> {
    let mut p = lock(p); let key = m["key"].as_str().unwrap_or(""); let terms = p.terms();
    if take { return match p.status(key) { Ok(Some((true, n))) if n > 0 => p.take(key).err().map(|e| json!({"terms": terms, "why": e})),
        Ok(Some((false, _))) => Some(json!({"terms": terms, "paid": false})), Ok(x) => Some(json!({"terms": terms, "left": x.map(|x| x.1)})), Err(_) => Some(json!({"terms": terms, "why": "The chain cannot be read right now. Your payment is safe: try again in a minute."})) } }
    Some(if let Some(n) = m["answers"].as_u64() { match p.invoice(n, guest) { Ok(v) => json!({"invoice": v}), Err(No::Bad(e) | No::Many(e) | No::Down(e)) => json!({"why": e}) } }
        else { match p.status(key) { Ok(Some((paid, left))) => json!({"paid": paid, "left": left}), Ok(None) => json!({"terms": terms}), Err(_) => json!({"paid": false, "slow": true}) } })
}
/// Follows the chain for as long as the server runs: closely while someone is paying, slowly otherwise.
pub fn watch(p: &Mutex<Pay>) { watch_until(p, &std::sync::atomic::AtomicBool::new(false)) }
pub fn watch_until(p: &Mutex<Pay>, stop: &std::sync::atomic::AtomicBool) {
    let chain = lock(p).chain.clone(); let mut span = SPAN;
    while !stop.load(std::sync::atomic::Ordering::SeqCst) {
        let r = step(p, &*chain, &mut span); let mut l = lock(p);
        if let Err(e) = &r { if l.trouble.is_none() { eprintln!("reading the chain: {e}") } }
        l.trouble = r.as_ref().err().cloned(); let calm = if l.waiting() { 5 } else { 15 }; drop(l);
        if r == Ok(true) { continue }
        for _ in 0..calm { std::thread::sleep(Duration::from_secs(1)); if stop.load(std::sync::atomic::Ordering::SeqCst) || lock(p).fresh() { break } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
        const ME: &str = "0x00000000000000000000000000000000000000Aa";
    #[derive(Default)] struct Net { head: u64, logs: Vec<(u64, J)>, max_span: u64, down: bool }
    struct Fake(Arc<Mutex<Net>>);
    impl Chain for Fake {
        fn call(&self, m: &str, p: J) -> Res<J> {
            let n = self.0.lock().unwrap(); if n.down { return Err("node down".into()) } Ok(match m {
                "eth_chainId" => json!("0x1237"), "eth_blockNumber" => json!(format!("0x{:x}", n.head)),
                "eth_call" => if p[0]["data"] == "0x313ce567" { json!(format!("0x{:064x}", 18)) } else { json!(format!("0x{:064x}{:064x}{:0<64}", 32, 6, "505954484941")) },
                "eth_getLogs" => { let (a, b) = (num(&p[0]["fromBlock"])?, num(&p[0]["toBlock"])?); if b - a + 1 > n.max_span { return Err("range too wide".into()) } J::Array(n.logs.iter().filter(|l| l.0 >= a && l.0 <= b).map(|l| l.1.clone()).collect()) }
                _ => return Err(m.into()) })
        }
    }
    fn log(token: &str, to: &str, amt: &str, i: u32) -> J { json!({"address": token, "topics": [TRANSFER, format!("0x{:064x}", 7), format!("0x{:0>64}", &to.to_ascii_lowercase()[2..])], "data": format!("0x{:064x}", amt.parse::<u128>().unwrap()), "transactionHash": format!("0x{i:x}"), "logIndex": "0x0"}) }
    fn shop(name: &str) -> (Mutex<Pay>, Arc<Mutex<Net>>, PathBuf) {
        let n = Arc::new(Mutex::new(Net { head: 50_000, max_span: 1000, ..Default::default() })); let f = std::env::temp_dir().join(format!("pythia-pay-{name}-{}.json", std::process::id())); fs::remove_file(&f).ok();
        (Mutex::new(Pay::open(Arc::new(Fake(n.clone())), CHAIN, TOKEN, ME, "10", f.clone()).unwrap()), n, f)
    }
    fn read(p: &Mutex<Pay>) { let c = lock(p).chain.clone(); let mut span = SPAN; while step(p, &*c, &mut span).unwrap() {} }
    fn look(p: &Mutex<Pay>, k: &str) -> Option<(bool, u64)> { read(p); lock(p).status(k).unwrap() }
    #[test]
    fn money_is_exact() {
        assert_eq!(parse("10", 18).unwrap(), 10u128.pow(19)); assert_eq!(parse("0.5", 6).unwrap(), 500_000); assert_eq!(parse("0.000001", 18).unwrap(), 10u128.pow(12));
        for b in ["", "0", "-1", "1e3", ".5", "1.0000001", "1.2.3", "ten"] { assert!(parse(b, 18).is_err(), "{b}") }
        assert_eq!(show(parse("20.004271", 18).unwrap(), 18), "20.004271"); assert_eq!(show(10u128.pow(19), 18), "10"); assert_eq!(units(&format!("0x{:f>64}", "")), None);
    }
    #[test]
    fn the_exact_transfer_activates_its_key_and_only_once() {
        let (p, n, f) = shop("once"); assert_eq!(lock(&p).price_text(), "10 PYTHIA");
        let a = lock(&p).invoice(2, "a").unwrap(); let b = lock(&p).invoice(2, "a").unwrap(); let (ka, kb) = (a["api_key"].as_str().unwrap(), b["api_key"].as_str().unwrap()); assert_ne!(a["amount_units"], b["amount_units"]);
        let u = a["amount_units"].as_str().unwrap(); let less = (u.parse::<u128>().unwrap() - 1).to_string();
        { let mut n = n.lock().unwrap(); n.head = 60_000; n.logs = vec![(50_010, log(TOKEN, ME, &less, 1)), (50_011, log("0x00000000000000000000000000000000000000bb", ME, u, 2)), (50_012, log(TOKEN, "0x00000000000000000000000000000000000000cc", u, 3)), (59_995, log(TOKEN, ME, u, 4))]; }
        assert_eq!(look(&p, ka), Some((false, 0))); // wrong amount, wrong token, wrong wallet, and one not deep enough yet
        n.lock().unwrap().head = 60_100; assert_eq!(look(&p, ka), Some((true, 2))); assert_eq!(look(&p, kb), Some((false, 0)));
        { let mut p = lock(&p); assert_eq!(p.take(ka).unwrap(), 1); assert_eq!(p.take(ka).unwrap(), 0); assert!(p.take(ka).is_err()); assert!(p.take(kb).is_err()); assert!(p.take("pyk_guess").is_err()); }
        assert_eq!(look(&p, "pyk_guess"), None);
        // the same transfer seen again credits nothing, and a restart keeps the ledger
        lock(&p).next = 50_000; look(&p, kb); assert_eq!(look(&p, ka), Some((true, 0)));
        let earned = lock(&p).earned; drop(p); let p = Mutex::new(Pay::open(Arc::new(Fake(n)), CHAIN, TOKEN, ME, "10", f.clone()).unwrap()); assert_eq!(lock(&p).earned, earned); assert_eq!(look(&p, kb), Some((false, 0)));
        let t = fs::read_to_string(&f).unwrap(); assert!(!t.contains(ka) && !t.contains(kb)); fs::remove_file(f).ok();
    }
    #[test]
    fn a_visitor_pays_then_asks() {
        let (p, n, f) = shop("gate"); let ask = |m: J| gate(&p, "g", &m, true);
        assert_eq!(ask(json!({})).unwrap()["terms"]["price"], "10"); assert!(ask(json!({"key": "pyk_guess"})).is_some());
        let v = gate(&p, "g", &json!({"answers": 2}), false).unwrap()["invoice"].clone(); let (k, u) = (v["api_key"].as_str().unwrap(), v["amount_units"].as_str().unwrap()); assert_eq!(ask(json!({"key": k})).unwrap()["paid"], false);
        assert_eq!(gate(&p, "g", &json!({"answers": 0}), false).unwrap()["why"].is_string(), true); { let mut n = n.lock().unwrap(); n.logs = vec![(50_010, log(TOKEN, ME, u, 1))]; n.head = 60_000; } look(&p, k);
        assert_eq!(gate(&p, "g", &json!({"key": k}), false).unwrap(), json!({"paid": true, "left": 2})); assert!(ask(json!({"key": k})).is_none()); assert!(ask(json!({"key": k})).is_none()); assert_eq!(ask(json!({"key": k})).unwrap()["left"], 0); fs::remove_file(f).ok();
    }
    #[test]
    fn one_client_cannot_block_the_others() {
        let (p, n, f) = shop("limit"); let mut p = lock(&p);
        for _ in 0..PER_HOUR { p.invoice(1, "spam").unwrap(); } assert!(matches!(p.invoice(1, "spam"), Err(No::Many(_)))); let mine = p.invoice(1, "buyer").unwrap(); assert!(matches!(p.invoice(0, "buyer"), Err(No::Bad(_))));
        // full: an invoice still within its two hours is never dropped to make room
        for i in 0..MAX_OPEN - PER_HOUR - 1 { p.invoice(1 + (i % 50) as u64, &format!("c{i}")).unwrap(); } assert!(matches!(p.invoice(1, "late"), Err(No::Many(_))));
        let spam = p.keys.as_object().unwrap().keys().find(|h| **h != hash(mine["api_key"].as_str().unwrap())).unwrap().clone();
        p.keys[&spam]["at"] = json!(now() - VALID - 601); p.invoice(1, "late").unwrap(); assert!(p.keys.get(&spam).is_none()); assert_eq!(p.status(mine["api_key"].as_str().unwrap()).unwrap(), Some((false, 0)));
        drop(n); fs::remove_file(f).ok();
    }
    #[test]
    fn a_payment_made_while_the_server_was_off_is_found_before_its_invoice_expires() {
        let (p, n, f) = shop("off"); let v = lock(&p).invoice(3, "a").unwrap(); let k = v["api_key"].as_str().unwrap(); lock(&p).keys[&hash(k)]["at"] = json!(now() - KEPT - 60); lock(&p).save().unwrap(); drop(p);
        { let mut n = n.lock().unwrap(); n.head = 2_000_000; n.logs = vec![(51_000, log(TOKEN, ME, v["amount_units"].as_str().unwrap(), 9))]; }
        let p = Mutex::new(Pay::open(Arc::new(Fake(n.clone())), CHAIN, TOKEN, ME, "10", f.clone()).unwrap());
        lock(&p).invoice(1, "b").unwrap(); assert_eq!(look(&p, k), Some((true, 3)));
        // a node that goes down says so for unpaid keys and leaves paid ones alone
        let u = lock(&p).invoice(1, "c").unwrap(); n.lock().unwrap().down = true; let c = lock(&p).chain.clone(); let e = step(&p, &*c, &mut 100).unwrap_err(); lock(&p).trouble = Some(e);
        assert!(lock(&p).status(u["api_key"].as_str().unwrap()).is_err()); assert_eq!(lock(&p).status(k).unwrap(), Some((true, 3))); assert!(matches!(lock(&p).invoice(1, "d"), Err(No::Down(_)))); fs::remove_file(f).ok();
    }
    #[test]
    fn refuses_bad_set_ups() {
        let (_p, n, f) = shop("bad"); let open = |id, to: &str, price: &str| Pay::open(Arc::new(Fake(n.clone())), id, TOKEN, to, price, f.clone()).err().unwrap_or_default();
        assert!(open(1, ME, "10").contains("chain 4663")); assert!(open(CHAIN, "0x12", "10").contains("--pay-to")); assert!(open(CHAIN, ME, "free").contains("not a price"));
        assert!(open(CHAIN, "0x00000000000000000000000000000000000000dd", "10").contains("--ledger")); fs::remove_file(f).ok();
    }
}
