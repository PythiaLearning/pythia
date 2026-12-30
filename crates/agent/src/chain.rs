//! A token of Robinhood Chain, read from the public node of the chain, and checked against the
//! user's rules. Every number comes from the chain and carries the address it was read from; nothing here
//! guesses, and what could not be read is said to be unknown.
//!
//! The launch of a token made on Pons is read in full: who launched it, which wallets the launch exempted
//! from the snipe tax, who bought in the first seconds, where the liquidity went and who holds it.
use crate::{tools, Res};
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};

/// What a report is read from. The node is enough; an explorer adds where the ether of a wallet came from.
pub trait Net {
    fn rpc(&self, method: &str, params: J) -> Res<J>;
    fn many(&self, list: Vec<(&'static str, J)>) -> Vec<Res<J>> { list.into_iter().map(|(m, p)| self.rpc(m, p)).collect() }
    /// Dollars for one ether, 0 when nobody knows.
    fn ether(&self) -> Res<f64>;
    /// Is there an explorer? Then `api` asks it, from the path after /api/v2.
    fn more(&self) -> bool { false }
    fn api(&self, _path: &str) -> Res<J> { Err("no explorer".into()) }
}

// events, by the hash of their signature
const LAUNCHED: &str = "0x8d4aad4953d0ca700d468f3753aa14432d1b35b43ec6409f051fb6aa43a89607"; // TokenLaunched(token, curve, deployer, pair, config, threshold)
const EXEMPTED: &str = "0xe4b7e48fbd47c2f602bacadee76ad33b16542ddb4997cfc0de04c311adcfa8c7"; // SnipeTaxExempted(account)
const CURVE_BUY: &str = "0xec36bf571f136799e8dc0b0b8bea4b04d8bd3d43de838aab0d5fc21d4cbfc455"; // CurveBuy(buyer, recipient, quoteIn, tokensOut, fee, tax)
const GRADUATED: &str = "0x0a44ef75df69c534f43cd6c1aa3ef8983065fe5fe79ef9e79f6494e6f258c259"; // PoolGraduated(token, positionId, tokens, pair)
const POOL: &str = "0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438"; // Uniswap V4 Initialize(id, currency0, currency1, …)
const LOCKED: &str = "0x2cabb2a2973327d5863ceb4707e9441851243897e86d587ee35943599752eb54"; // PositionLocked(token, tokenId)
/// Most blocks the node searches in one call.
const SPAN: u64 = 10_000_000;
/// Blocks after the launch that count as its first seconds (about seven blocks a second).
const FIRST: u64 = 35;
/// A wallet that has sent this many transactions is an exchange, a bridge or a relayer: sharing it links nobody.
const SERVICE: f64 = 5000.0;
const TRANSFER: &str = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"; // Transfer(from, to, value)
/// Pons on Robinhood Chain: only its own factory and locker count, anybody can copy an event.
const FACTORY: &str = "0x7ed598bcef8bd9edd8c97a195c6d13f40801ec7e";
const LOCKER: &str = "0x267444d099b10fb5ed7c3cc7b7c767adca574952";
/// The first block with a launch in it, rounded down.
const SINCE: u64 = 27_000_000;
/// The Uniswap V4 pools, all in one contract.
const POOLS: &str = "0x8366a39cc670b4001a1121b8f6a443a643e40951";
/// Requests spent on the transfers of one token before giving up.
const PAGES: usize = 70;
const DEAD: &str = "00000000000000000000000000000000dead";
const SWAP: &str = "0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"; // Swap(id, sender, amount0, amount1, sqrtPrice, liquidity, tick, fee)
const ZERO: &str = "0x0000000000000000000000000000000000000000";

/// What the user accepts. Percentages, but for `max_launches`.
#[derive(Clone, Debug, PartialEq)]
pub struct Rules { pub max_wallet: f64, pub max_top: f64, pub max_linked: f64, pub max_launch: f64, pub min_ratio: f64, pub min_locked: f64, pub max_launches: f64 }
impl Default for Rules { fn default() -> Rules { Rules { max_wallet: 5.0, max_top: 30.0, max_linked: 10.0, max_launch: 5.0, min_ratio: 5.0, min_locked: 80.0, max_launches: 5.0 } } }
impl Rules {
    /// Name, meaning and value of each rule, in the order they are shown.
    pub fn list(&self) -> [(&'static str, &'static str, f64); 7] {
        [("wallet", "largest wallet, at most %", self.max_wallet), ("top", "top 10 wallets together, at most %", self.max_top), ("linked", "wallets linked to each other, at most %", self.max_linked), ("launch", "bought by insiders at launch, at most %", self.max_launch),
         ("liquidity", "liquidity against market cap, at least %", self.min_ratio), ("locked", "liquidity locked, at least %", self.min_locked), ("launches", "earlier tokens by the same wallet, at most", self.max_launches)]
    }
    pub fn set(&mut self, name: &str, v: f64) -> Res<()> {
        if !v.is_finite() || v < 0.0 { return Err("a rule is a number, zero or more".into()) }
        *match name { "wallet" => &mut self.max_wallet, "top" => &mut self.max_top, "linked" => &mut self.max_linked, "launch" => &mut self.max_launch, "liquidity" => &mut self.min_ratio, "locked" => &mut self.min_locked, "launches" => &mut self.max_launches, n => return Err(format!("there is no rule called {n}")) } = v; Ok(())
    }
    pub fn to_json(&self) -> J { J::Object(self.list().iter().map(|(n, _, v)| (n.to_string(), json!(v))).collect()) }
    pub fn from_json(j: &J) -> Rules { let mut r = Rules::default(); if let Some(o) = j.as_object() { for (k, v) in o { if let Some(v) = v.as_f64() { r.set(k, v).ok(); } } } r }
}

/// `ok`: within the rules, outside them, or (None) not something that could be read.
#[derive(Clone, Debug)]
pub struct Check { pub id: &'static str, pub ok: Option<bool>, pub title: String, pub text: String, pub who: Vec<String> }
#[derive(Clone, Debug)]
pub struct Report { pub address: String, pub name: String, pub symbol: String, pub facts: J, pub checks: Vec<Check>, /** arguments for the tools of the agent, tool by tool */ pub data: serde_json::Map<String, J> }
impl Check {
    /// "ok", "flag", "note" for what no rule is about, "unknown" for what could not be read.
    pub fn state(&self) -> &'static str { match self.ok { Some(true) => "ok", Some(false) => "flag", None if self.id == "deployer" => "note", None => "unknown" } }
}
pub(crate) fn verdict(f: usize, u: usize) -> String {
    let u = if u > 0 { format!(", {u} could not be checked") } else { String::new() };
    match f { 0 => format!("Within your rules{u}. That is not a promise: it says what the chain shows today."), 1 => format!("1 of your rules is broken{u}."), n => format!("{n} of your rules are broken{u}.") }
}
impl Report {
    pub fn flags(&self) -> usize { self.checks.iter().filter(|c| c.ok == Some(false)).count() }
    /// One line, in words that never promise: a clean token can still go to zero.
    pub fn verdict(&self) -> String {
        verdict(self.flags(), self.checks.iter().filter(|c| c.state() == "unknown").count())
    }
    /// The report as plain lines: what the model reads, and what a lesson is written on.
    pub fn text(&self) -> String {
        let mut s = format!("Token {} ({}) on Robinhood Chain, {}\n", self.name, self.symbol, self.address);
        for c in &self.checks { s.push_str(&format!("[{}] {}: {}\n", c.state(), c.title, c.text)) } s
    }
    pub fn to_json(&self) -> J { json!({"address": self.address, "name": self.name, "symbol": self.symbol, "facts": self.facts, "verdict": self.verdict(), "flags": self.flags(), "text": self.text(), "checks": self.checks.iter().map(|c| json!({"id": c.id, "state": c.state(), "title": c.title, "text": c.text, "who": c.who})).collect::<Vec<_>>()}) }
}

// ---------- small readers ----------
pub fn is_address(a: &str) -> bool { a.len() == 42 && a.starts_with("0x") && a[2..].bytes().all(|c| c.is_ascii_hexdigit()) }
/// The first address in what was pasted: a bare address, or a link to an explorer or a chart.
pub fn find_address(s: &str) -> Option<String> { let b = s.as_bytes(); (0..s.len().saturating_sub(41)).filter(|&i| b[i] == b'0' && b[i + 1] == b'x').find_map(|i| { let a = s.get(i..i + 42)?; (is_address(a) && b.get(i + 42).map_or(true, |c| !c.is_ascii_hexdigit())).then(|| a.to_lowercase()) }) }
pub fn short(a: &str) -> String { if a.len() == 42 { format!("{}…{}", &a[..6], &a[38..]) } else { a.into() } }
fn low(v: &J) -> String { v.as_str().unwrap_or("").to_lowercase() }
fn f(v: &J) -> f64 { v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0.0) }
fn hex(s: &str) -> f64 { s.trim_start_matches("0x").chars().fold(0.0, |a, c| a * 16.0 + c.to_digit(16).unwrap_or(0) as f64) }
fn block(v: &J) -> u64 { u64::from_str_radix(v.as_str().unwrap_or("0x0").trim_start_matches("0x"), 16).unwrap_or(0) }
fn topic(l: &J, i: usize) -> String { low(&l["topics"][i]) }
fn who(t: &str) -> String { if t.len() == 66 { format!("0x{}", &t[26..]) } else { String::new() } }
fn pad(a: &str) -> String { format!("0x{:0>64}", a.trim_start_matches("0x").to_lowercase()) }
fn word(l: &J, i: usize) -> f64 { let d = l["data"].as_str().unwrap_or("0x"); d.get(2 + i * 64..2 + (i + 1) * 64).map_or(0.0, hex) }
fn pct(x: f64) -> String { if x >= 10.0 { format!("{x:.1}%") } else if x >= 0.095 { format!("{x:.2}%") } else if x > 0.0 { "under 0.1%".into() } else { "0%".into() } }
pub fn usd(x: f64) -> String { if x >= 1e6 { format!("${:.2}M", x / 1e6) } else if x >= 1000.0 { format!("${:.1}K", x / 1e3) } else { format!("${x:.0}") } }
fn many(n: usize, s: &str) -> String { format!("{n} {s}{}", if n == 1 { "" } else { "s" }) }
/// "2026-12-25T00:00:00.000000Z" in seconds.
fn when(s: &str) -> Option<i64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok(); let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?); let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let (era, yoe) = (y2.div_euclid(400), y2.rem_euclid(400)); let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * m2 + 2) / 5 + d - 1; Some((era * 146097 + doe - 719468) * 86400 + n(11, 13)? * 3600 + n(14, 16)? * 60 + n(17, 19)?)
}
fn keccak(b: &[u8]) -> [u8; 32] { use sha3::Digest; sha3::Keccak256::digest(b).into() }
fn tohex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

fn logs(net: &dyn Net, addr: &str, topics: J, from: u64, to: u64) -> Res<Vec<J>> {
    // a long stretch is asked piece by piece, and all the pieces at once
    let (mut list, mut a) = (vec![], from); while a <= to { let b = (a + SPAN - 1).min(to); list.push(json!([{"address": addr, "topics": topics, "fromBlock": format!("0x{a:x}"), "toBlock": format!("0x{b:x}")}])); a = b + 1 }
    let mut v = vec![]; let l = if list.len() == 1 { vec![net.rpc("eth_getLogs", list.remove(0))] } else { net.many(list.into_iter().map(|p| ("eth_getLogs", p)).collect()) }; for r in l { v.extend(r?.as_array().cloned().unwrap_or_default()) } Ok(v)
}
/// Uniswap V4 keeps every pool in one contract: the price and the depth are read from its storage.
fn pool_state(net: &dyn Net, manager: &str, id: &str) -> Res<(f64, f64)> {
    let raw: Vec<u8> = (2..66).step_by(2).filter_map(|i| u8::from_str_radix(id.get(i..i + 2)?, 16).ok()).collect(); if raw.len() != 32 { return Err("bad pool id".into()) }
    let mut k = raw; k.extend([0u8; 31]); k.push(6); let slot = keccak(&k); let mut s3 = slot; let mut c = 3u16; for i in (0..32).rev() { let t = s3[i] as u16 + c; s3[i] = t as u8; c = t >> 8; if c == 0 { break } }
    let load = |s: &[u8]| net.rpc("eth_call", json!([{"to": manager, "data": format!("0x1e2eaeaf{}", tohex(s))}, "latest"])).map(|r| r.as_str().unwrap_or("0x").to_string());
    let (a, l) = (load(&slot)?, load(&s3)?); Ok((a.get(26..66).map_or(0.0, hex) / 2f64.powi(96), l.get(34..66).map_or(0.0, hex)))
}

/// What stands at an address, from its code alone: contracts of the chain that are known, a pool that says so, a wallet.
fn kinds(net: &dyn Net, list: &[String], curve: &str) -> BTreeMap<String, &'static str> {
    let mut out: BTreeMap<String, &'static str> = BTreeMap::new(); let known = |a: &str| if a == ZERO || a.ends_with(DEAD) { Some("burn") } else if a == POOLS || a == curve { Some("pool") } else if a == LOCKER { Some("locked") } else { None };
    let ask: Vec<&String> = list.iter().filter(|a| match known(a) { Some(k) => { out.insert(a.to_string(), k); false } None => true }).collect(); let mut deep = vec![];
    for (a, c) in ask.iter().zip(net.many(ask.iter().map(|a| ("eth_getCode", json!([a, "latest"]))).collect())) { let c = c.ok().and_then(|c| c.as_str().map(String::from)).unwrap_or_default(); if c.len() > 2 && !c.starts_with("0xef0100") { deep.push(a.to_string()); out.insert(a.to_string(), "contract"); } else { out.insert(a.to_string(), "wallet"); } }
    // a pair of Uniswap V2 or V3 answers token0()
    for (a, r) in deep.iter().zip(net.many(deep.iter().map(|a| ("eth_call", json!([{"to": a, "data": "0x0dfe1681"}, "latest"]))).collect())) { if r.ok().and_then(|r| r.as_str().map(|s| s.len() == 66 && s != format!("0x{}", "0".repeat(64)))).unwrap_or(false) { out.insert(a.clone(), "pool"); } } out
}
/// Every transfer of a token, added up: what each address holds, and who gave to whom.
struct Moves { held: BTreeMap<String, i128>, given: BTreeMap<(String, String), i128>, n: usize }
fn moves(net: &dyn Net, token: &str, from: u64, to: u64, on: &mut dyn FnMut(&str)) -> Res<Option<Moves>> {
    let (mut m, mut a, mut step, mut pages) = (Moves { held: BTreeMap::new(), given: BTreeMap::new(), n: 0 }, from, SPAN, 0);
    while a <= to {
        let b = (a + step - 1).min(to); pages += 1; if pages > PAGES { return Ok(None) }
        let r = match net.rpc("eth_getLogs", json!([{"address": token, "topics": [TRANSFER], "fromBlock": format!("0x{a:x}"), "toBlock": format!("0x{b:x}")}])) { Ok(r) => r, Err(e) if e.contains("limit") || e.contains("too ") || e.contains("timeout") => { if step < 2 { return Ok(None) } step /= 2; continue } Err(e) => return Err(e) };
        let v = r.as_array().cloned().unwrap_or_default();
        for l in &v { let (f, t) = (who(&topic(l, 1)), who(&topic(l, 2))); let d = l["data"].as_str().unwrap_or("0x"); let x = d.get(34..66).and_then(|h| u128::from_str_radix(h, 16).ok()).map_or(0, |x| x.min(i128::MAX as u128 / 4) as i128); if f.is_empty() || t.is_empty() { continue } *m.held.entry(f.clone()).or_default() -= x; *m.held.entry(t.clone()).or_default() += x; if f != ZERO { *m.given.entry((f, t)).or_default() += x } }
        m.n += v.len(); a = b + 1; if v.len() < 4000 { step = (step * 2).min(SPAN) } if a <= to && m.n > 0 { on(&format!("its transfers, {} so far", m.n)) }
    }
    Ok(Some(m))
}
/// The words a contract gives for its name: control characters are dropped, a name must not write on the terminal.
fn words(r: &Res<J>) -> String {
    let s = r.as_ref().ok().and_then(|r| r.as_str()).unwrap_or("0x"); let b: Vec<u8> = (2..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect();
    let t = if b.len() >= 96 { let n = b[56..64].iter().fold(0usize, |a, x| (a << 8) | *x as usize); &b[64..(64 + n.min(200)).min(b.len())] } else { &b[..] }; let t: String = String::from_utf8_lossy(t).chars().filter(|c| !c.is_control() && *c != '\u{fffd}').take(48).collect(); if t.trim().is_empty() { "?".into() } else { t.trim().into() }
}
/// Wallets that belong together, and why.
#[derive(Default)]
struct Links { up: BTreeMap<String, String>, why: Vec<(String, &'static str)> }
impl Links {
    fn root(&self, a: &str) -> String { let mut a = a.to_string(); while let Some(b) = self.up.get(&a) { if *b == a { break } a = b.clone() } a }
    fn join(&mut self, a: &str, b: &str, why: &'static str) { let (x, y) = (self.root(a), self.root(b)); self.up.entry(a.into()).or_insert_with(|| a.into()); self.up.entry(b.into()).or_insert_with(|| b.into()); if x != y { self.up.insert(y, x); } self.why.push((a.into(), why)) }
    fn group(&self, a: &str) -> Vec<String> { if !self.up.contains_key(a) { return vec![] } let r = self.root(a); self.up.keys().filter(|k| self.root(k) == r).cloned().collect() }
    fn reasons(&self, a: &str) -> String { let r = self.root(a); let mut v: Vec<&str> = vec![]; for (x, w) in &self.why { if self.root(x) == r && !v.contains(w) { v.push(w) } } v.join(", ") }
}

/// The price and the depth of a pool after its last trade up to a block, found by looking back further and further.
fn last_trade(net: &dyn Net, pool: &str, from: u64, to: u64) -> Res<Option<(f64, f64)>> {
    let (mut b, mut step) = (to, 2_000u64); while b >= from { let a = b.saturating_sub(step - 1).max(from); match logs(net, POOLS, json!([SWAP, pool]), a, b) { Ok(v) => { if let Some(l) = v.last() { return Ok(Some((word(l, 2) / 2f64.powi(96), word(l, 3)))) } if a <= from { break } b = a - 1; step = (step * 8).min(SPAN) } Err(e) if e.contains("limit") && step > 1 => step = (step / 8).max(1), Err(e) => return Err(e) } } Ok(None)
}
/// How the price of a token moved since a report, in the money of its pool: 1 is unchanged, 0.05 lost 95%.
pub fn since(net: &dyn Net, facts: &J) -> Res<Option<f64>> {
    let (Some(pool), Some(then), first) = (facts["pool"].as_str().filter(|p| !p.is_empty()), facts["sqrt"].as_f64().filter(|s| *s > 0.0), facts["token_first"].as_bool() == Some(true)) else { return Ok(None) }; let head = block(&net.rpc("eth_blockNumber", json!([]))?);
    Ok(last_trade(net, pool, facts["block"].as_u64().unwrap_or(0), head)?.map(|(s, _)| if first { (s / then).powi(2) } else { (then / s).powi(2) }).or(Some(1.0)))
}
/// The tokens of Pons that left the launch curve between two blocks, with the block it happened in.
pub fn graduates(net: &dyn Net, from: u64, to: u64) -> Res<Vec<(String, u64)>> { Ok(logs(net, FACTORY, json!([GRADUATED]), from.max(SINCE), to)?.iter().map(|l| (who(&topic(l, 1)), block(&l["blockNumber"]))).collect()) }
/// Every token launched on Pons between two blocks.
pub fn launches(net: &dyn Net, from: u64, to: u64) -> Res<Vec<(String, u64)>> { Ok(logs(net, FACTORY, json!([LAUNCHED]), from.max(SINCE), to)?.iter().map(|l| (who(&topic(l, 1)), block(&l["blockNumber"]))).collect()) }
/// The last block of the chain.
/// How much of a token of 18 decimals a wallet holds.
pub fn held(net: &dyn Net, token: &str, wallet: &str) -> Res<f64> {
    if !is_address(wallet) { return Err("This is not a wallet address: it starts with 0x and has 42 characters".into()) }
    let r = net.rpc("eth_call", json!([{"to": token, "data": format!("0x70a08231{:0>64}", wallet[2..].to_lowercase())}, "latest"]))?; let s = r.as_str().unwrap_or(""); if s.len() < 66 { return Err("The chain did not say what this wallet holds".into()) } Ok(hex(&s[2..66]) / 1e18)
}
pub fn now(net: &dyn Net) -> Res<u64> { Ok(block(&net.rpc("eth_blockNumber", json!([]))?)) }

/// Read a token and check it. `on` hears what is being read.
pub fn check(net: &dyn Net, token: &str, rules: &Rules, on: &mut dyn FnMut(&str)) -> Res<Report> { check_at(net, token, rules, None, on) }
/// The same, as the chain stood after a block: everything comes from what was written down up to there, so
/// anybody who reads the same block gets the same report.
pub fn check_at(net: &dyn Net, token: &str, rules: &Rules, at: Option<u64>, on: &mut dyn FnMut(&str)) -> Res<Report> {
    let token = find_address(token).ok_or("Paste the token's contract: 0x and 40 characters")?; let mut checks: Vec<Check> = vec![]; let mut add = |id: &'static str, ok: Option<bool>, title: &str, text: String, who: Vec<String>| checks.push(Check { id, ok, title: title.into(), text, who });
    on("the token"); let top = now(net)?; let head = at.unwrap_or(top).min(top); let ask = |to: &str, d: &str| ("eth_call", json!([{"to": to, "data": d}, "latest"]));
    let m = net.many(vec![("eth_getCode", json!([token, "latest"])), ask(&token, "0x06fdde03"), ask(&token, "0x95d89b41"), ask(&token, "0x313ce567"), ask(&token, "0x18160ddd")]); let num = |r: &Res<J>| r.as_ref().ok().and_then(|r| r.as_str()).filter(|s| s.len() > 2).map(hex);
    if m[0].as_ref().map_err(|e| e.clone())?.as_str().unwrap_or("0x").len() <= 2 { return Err("There is no token at this address on Robinhood Chain".into()) }
    let (Some(places), Some(total)) = (num(&m[3]), num(&m[4])) else { return Err("This address is not a token (ERC-20) on Robinhood Chain".into()) }; let dec = 10f64.powf(places); let mut supply = total / dec; if supply <= 0.0 || places > 36.0 { return Err("This token has no supply".into()) }
    let (name, symbol) = (words(&m[1]), words(&m[2]));

    // the launch: Pons tells who launched what, in its own events
    on("how it was launched"); let launch: Option<J> = logs(net, FACTORY, json!([LAUNCHED, pad(&token)]), SINCE, head)?.into_iter().next(); let pons = launch.is_some();
    let ctx = launch.as_ref().and_then(|l| l["transactionHash"].as_str()).unwrap_or("").to_string(); let rc = if pons { net.rpc("eth_getTransactionReceipt", json!([ctx]))? } else { J::Null }; let rl: Vec<J> = rc["logs"].as_array().cloned().unwrap_or_default();
    let mut start = launch.as_ref().map_or(0, |l| block(&l["blockNumber"])); let mut deployer = launch.as_ref().map(|l| who(&topic(l, 3))).unwrap_or_default();
    let (curve, goal, pair) = launch.as_ref().map(|l| (who(&topic(l, 2)), word(l, 2), l["data"].as_str().and_then(|d| d.get(26..66)).map(|a| format!("0x{}", a.to_lowercase())).unwrap_or_default())).unwrap_or_default();
    let exempt: BTreeSet<String> = rl.iter().filter(|l| topic(l, 0) == EXEMPTED && low(&l["address"]) == curve).map(|l| who(&topic(l, 1))).filter(|w| *w != deployer && !w.is_empty()).collect();
    let mut early: BTreeMap<String, f64> = BTreeMap::new(); if pons { for l in logs(net, &curve, json!([CURVE_BUY]), start, (start + FIRST).min(head))? { *early.entry(who(&topic(&l, 2))).or_default() += word(&l, 1) / dec } }
    if !pons && net.more() { let i = net.api(&format!("/addresses/{token}"))?; let t = i["creation_transaction_hash"].as_str().or(i["creation_tx_hash"].as_str()).unwrap_or("").to_string(); if !t.is_empty() { let r = net.rpc("eth_getTransactionReceipt", json!([t]))?; deployer = low(&r["from"]); start = block(&r["blockNumber"]) } }
    let born = if start > 0 { net.rpc("eth_getBlockByNumber", json!([format!("0x{start:x}"), false])).ok().map(|b| block(&b["timestamp"]) as i64) } else { None };

    // who holds it: every transfer since the launch, added up
    on("its transfers"); let mv = moves(net, &token, start, head, on)?; let mut held: BTreeMap<String, f64> = BTreeMap::new(); let mut count = 0usize;
    if let Some(m) = &mv { for (a, x) in &m.held { if *x > 0 && a != ZERO { count += 1; held.insert(a.clone(), *x as f64 / dec); } } } else if net.more() { let h = net.api(&format!("/tokens/{token}/holders"))?; for h in h["items"].as_array().into_iter().flatten() { held.insert(low(&h["address"]["hash"]), f(&h["value"]) / dec); } count = f(&net.api(&format!("/tokens/{token}"))?["holders_count"]) as usize }
    if let Some(z) = mv.as_ref().and_then(|m| m.held.get(ZERO)).filter(|z| **z < 0) { supply = -*z as f64 / dec } let share = |x: f64| 100.0 * x / supply; // what was made, less what was unmade, up to that block
    let read = !held.is_empty(); on("who holds it"); let mut big: Vec<(String, f64)> = held.iter().map(|(a, x)| (a.clone(), *x)).collect(); big.sort_by(|a, b| b.1.total_cmp(&a.1)); big.truncate(50); let kd = kinds(net, &big.iter().map(|h| h.0.clone()).collect::<Vec<_>>(), &curve);
    let holders: Vec<(String, f64, &'static str)> = big.iter().map(|h| (h.0.clone(), h.1, kd[&h.0])).collect(); let burned: f64 = held.iter().filter(|h| h.0.ends_with(DEAD)).map(|h| h.1).sum();
    let owners: Vec<&(String, f64, &'static str)> = holders.iter().filter(|h| matches!(h.2, "wallet" | "contract")).collect();

    // wallets that belong together
    on("which wallets belong together"); let mut links = Links::default(); for w in &exempt { links.join(&deployer, w, "exempted by the launch itself") }
    let mut look: Vec<String> = vec![]; for w in std::iter::once(&deployer).chain(&exempt).chain(early.keys()).chain(owners.iter().filter(|o| share(o.1) >= 0.5 && o.2 == "wallet").take(20).map(|o| &o.0)) { if !look.contains(w) && !w.is_empty() { look.push(w.clone()) } } look.truncate(32);
    if let Some(m) = &mv {
        // the token itself, handed from one to the other: a giver with many receivers is a service, not a friend
        let least = supply * dec * 0.0005; let mut from: BTreeMap<&String, Vec<&String>> = BTreeMap::new(); let mut wide: BTreeMap<&String, usize> = BTreeMap::new(); for ((a, b), x) in &m.given { *wide.entry(a).or_default() += 1; if look.contains(b) && a != b && *x as f64 >= least { from.entry(a).or_default().push(b) } }
        let givers: Vec<String> = from.iter().filter(|(a, v)| wide[*a] <= 100 && (look.contains(a) || v.len() > 1)).map(|x| x.0.to_string()).take(40).collect(); let gk = kinds(net, &givers, &curve); for g in &givers { if gk[g] == "wallet" { for b in &from[g] { links.join(g, b, "the token was sent from one to the other") } } }
    }
    let mut unread = 0; if net.more() {
        // and the first ether they ever received, which only an explorer can find
        on("where the money of the holders came from"); let mut first: BTreeMap<String, (String, i64)> = BTreeMap::new();
        for w in &look { match net.api(&format!("/addresses/{w}/transactions?sort=block_number&order=asc")) { Ok(r) => if let Some(x) = r["items"].as_array().and_then(|v| v.iter().find(|x| low(&x["to"]["hash"]) == *w && low(&x["from"]["hash"]) != *w && f(&x["value"]) > 0.0)) { if let Some(ts) = x["timestamp"].as_str().and_then(when) { first.insert(w.clone(), (low(&x["from"]["hash"]), ts)); } }, Err(e) => { if unread == 0 && *w == look[0] { return Err(e) } unread += 1 } } }
        let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new(); for (w, (s, _)) in &first { by.entry(s.clone()).or_default().push(w.clone()) }
        for (s, ws) in by { if ws.len() < 2 && !look.contains(&s) { continue } let n = net.api(&format!("/addresses/{s}/counters")).map(|c| f(&c["transactions_count"])).unwrap_or(f64::MAX); if n < SERVICE { for w in ws { links.join(&s, &w, "their first money came from the same wallet") } } }
        if let Some((_, t0)) = first.get(&deployer).cloned() { for (w, (_, t)) in &first { if *w != deployer && (t - t0).abs() <= 3 { links.join(&deployer, w, "first funded in the same seconds") } } }
    }
    let team: BTreeSet<String> = links.group(&deployer).into_iter().filter(|w| *w != deployer).collect(); let hold = |w: &str| held.get(w).cloned().unwrap_or(0.0); let (now_dep, now_team) = (hold(&deployer), team.iter().map(|w| hold(w)).sum::<f64>());

    // the liquidity
    on("the liquidity"); let (mut liq, mut mcap, mut price, mut locked, mut pool, mut progress) = (None, None, None, None, String::new(), None); let mut grad = None; let mut sqrt = (0.0, false);
    // the other side of the pool: what one of it is worth, and its decimals
    let quote = |p: &str| -> Res<(f64, f64, String)> { if p == ZERO { return Ok((net.ether()?, 1e18, "ETH".into())) } let r = net.many(vec![ask(p, "0x95d89b41"), ask(p, "0x313ce567")]); let d = 10f64.powf(num(&r[1]).unwrap_or(18.0)); let sym = words(&r[0]); Ok((match sym.to_uppercase().as_str() { "WETH" => net.ether()?, "USDG" | "USDC" | "USDT" | "USDE" => 1.0, _ => 0.0 }, d, sym)) }; let mut other: Option<(f64, String)> = None;
    if pons {
        grad = logs(net, FACTORY, json!([GRADUATED, pad(&token)]), start, head)?.into_iter().next();
        if let Some(g) = &grad {
            let r = net.rpc("eth_getTransactionReceipt", json!([g["transactionHash"]]))?; let ls: Vec<J> = r["logs"].as_array().cloned().unwrap_or_default();
            locked = Some(if ls.iter().any(|l| topic(l, 0) == LOCKED && low(&l["address"]) == LOCKER && who(&topic(l, 1)) == token) { 100.0 } else { 0.0 });
            if let Some(p) = ls.iter().find(|l| topic(l, 0) == POOL && (who(&topic(l, 2)) == token || who(&topic(l, 3)) == token)) {
                pool = topic(p, 1); let (s, l) = match last_trade(net, &pool, block(&g["blockNumber"]), head)? { Some(x) => x, None => pool_state(net, &low(&p["address"]), &pool)? }; let first_is_token = who(&topic(p, 2)) == token; sqrt = (s, first_is_token); let (rate, qd, sym) = quote(&pair)?;
                // the position covers every price, so the reserves follow from the depth and the price
                if s > 0.0 && l > 0.0 { let (r0, r1) = (l / s, l * s); let (q, tk) = if first_is_token { (r1, r0) } else { (r0, r1) }; let p1 = (q / qd) / (tk / dec); other = Some((200.0 * q / qd / (p1 * (supply - burned)), sym)); if rate > 0.0 { liq = Some(2.0 * q / qd * rate); price = Some(p1 * rate); mcap = Some(p1 * rate * (supply - burned)) } }
            }
        } else if pair == ZERO && goal > 0.0 && at.is_none() { let b = hex(net.rpc("eth_getBalance", json!([curve, "latest"]))?.as_str().unwrap_or("0x")); progress = Some((100.0 * b / goal).min(100.0)) }
    }

    // what the same wallet launched before
    let mut past: Vec<(String, u64)> = vec![]; let mut grown = 0;
    if pons { on("what the deployer launched before"); for l in logs(net, FACTORY, json!([LAUNCHED, J::Null, J::Null, pad(&deployer)]), SINCE, head)? { let a = who(&topic(&l, 1)); if a != token { past.push((a, block(&l["blockNumber"]))) } }
        // the node takes one token at a time over a long stretch, so all the graduates are read and matched here
        if let Some(a) = past.iter().map(|p| p.1).min() { let all: BTreeSet<String> = graduates(net, a, head)?.into_iter().map(|g| g.0).collect(); grown = past.iter().filter(|p| all.contains(&p.0)).count() } }

    // ---------- the checks ----------
    let mut vals = serde_json::Map::new(); macro_rules! val { ($k:expr, $v:expr) => { { vals.insert($k.to_string(), json!($v)); } } }
    let label = |k: &str| match k { "pool" => "pool", "burn" => "burn", "locked" => "exchange", _ => "" }; let far = "it moved too many times to be added up from the public node";
    let hargs = json!({"supply": supply, "top": 10, "holders": holders.iter().map(|h| { let mut o = json!({"address": h.0, "balance": h.1}); if !label(h.2).is_empty() { o["label"] = json!(label(h.2)) } if links.group(&h.0).len() > 1 { o["funded_by"] = json!(links.root(&h.0)) } o }).collect::<Vec<_>>(), "rules": {"max_wallet": rules.max_wallet, "max_cluster": rules.max_linked, "max_top": rules.max_top}});
    if read {
        let hm = tools::holder_map(&hargs)?; let most = f(&hm["largest"]["pct"]); let bw = low(&hm["largest"]["address"]); val!("wallet", most);
        add("wallet", Some(most <= rules.max_wallet), "Largest wallet", if bw.is_empty() { "no wallet holds it".into() } else { format!("{} holds {}{}", short(&bw), pct(most), if bw == deployer { ", and it is the deployer" } else if team.contains(&bw) { ", and it is linked to the deployer" } else if kd.get(&bw) == Some(&"contract") { ", and it is a contract" } else { "" }) }, vec![bw]);
        let top = f(&hm["top_pct"]); val!("top", top); add("top", Some(top <= rules.max_top), "Top 10 wallets", format!("{} together, out of {}", pct(top), many(count, "holder")), vec![]);
        let groups: Vec<J> = hm["clusters"].as_array().cloned().unwrap_or_default(); let lp = groups.first().map_or(0.0, |c| f(&c["pct"])); let seen = unread <= look.len() / 3; if seen { val!("linked", lp) }
        add("linked", if seen { Some(lp <= rules.max_linked) } else { None }, "Linked wallets", if lp > 0.0 { let c = &groups[0]; let a = c["funded_by"].as_str().unwrap_or(""); format!("{} hold {}: {}", many(f(&c["wallets"]) as usize, "wallet"), pct(lp), links.reasons(a)) } else { format!("none seen among the {} looked at{}", many(look.len(), "wallet"), if net.more() { "" } else { ", from the launch and the transfers alone" }) }, groups.first().and_then(|c| c["addresses"].as_array()).into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect());
    } else { for (id, t) in [("wallet", "Largest wallet"), ("top", "Top 10 wallets"), ("linked", "Linked wallets")] { add(id, None, t, far.into(), vec![]) } }
    if pons {
        let dep_buy = early.get(&deployer).cloned().unwrap_or(0.0); let team_buy: f64 = team.iter().filter_map(|w| early.get(w)).sum(); let all = share(dep_buy + team_buy); val!("launch", all); let mut s = vec![if dep_buy > 0.0 { format!("the deployer bought {}", pct(share(dep_buy))) } else { "the deployer did not buy".into() }];
        if !exempt.is_empty() { s.push(format!("its launch transaction exempts {} from the snipe tax", many(exempt.len(), "other wallet"))) }
        if team_buy > 0.0 { let n = team.iter().filter(|w| early.contains_key(*w)).count(); let gone = team.iter().filter(|w| early.contains_key(*w)).map(|w| (early[w] - hold(w)).max(0.0)).sum::<f64>(); s.push(format!("{} linked to it bought {} in the first seconds{}", many(n, "wallet"), pct(share(team_buy)), if !read { String::new() } else if gone > 0.99 * team_buy { format!(", and {} none of it left", if n == 1 { "has" } else { "have" }) } else if gone > 0.05 * team_buy { format!(", and {} of that is gone", pct(100.0 * gone / team_buy)) } else { String::new() })) }
        if !team.is_empty() && links.why.iter().any(|w| w.1.starts_with("first funded")) { s.push("some of them got their first money in the same seconds as the deployer".into()) }
        add("launch", Some(all <= rules.max_launch), "The launch", s.join("; "), std::iter::once(deployer.clone()).chain(team.iter().cloned()).collect());
    } else { add("launch", None, "The launch", "this token was not launched on Pons, so the first buys were not read".into(), vec![deployer.clone()]) }
    if !deployer.is_empty() && read { add("deployer", None, "The deployer now", format!("{} holds {}{}", short(&deployer), pct(share(now_dep)), if team.is_empty() { String::new() } else { format!(", the wallets linked to it {}", pct(share(now_team))) }), vec![deployer.clone()]) }
    let mut largs = J::Null;
    match (liq, mcap) {
        (Some(l), Some(m)) => { largs = json!({"market_cap_usd": m, "pools": [{"dex": "Uniswap V4", "liquidity_usd": l, "locked_pct": locked.unwrap_or(0.0)}], "rules": {"min_ratio": rules.min_ratio, "min_locked": rules.min_locked}}); let r = other.as_ref().map_or(100.0 * l / m, |o| o.0); val!("liquidity", r); /* not through the dollar, which moves */ add("liquidity", Some(r >= rules.min_ratio), "Liquidity", format!("{}, {} of a {} market cap", usd(l), pct(r), usd(m)), vec![]) }
        // the other side of the pool has no price in dollars here: the share is the same in any money
        _ if other.is_some() => { let (r, sym) = other.clone().unwrap(); val!("liquidity", r); add("liquidity", Some(r >= rules.min_ratio), "Liquidity", format!("{} of its market cap, in a pool with {sym}", pct(r)), vec![]) }
        _ => add("liquidity", None, "Liquidity", match progress { Some(p) => format!("still on the launch curve, {} of the way to its pool", pct(p)), None if pons && grad.is_none() => "still on the launch curve".into(), _ => "this pool was not read".into() }, vec![]),
    }
    if let Some(l) = locked { val!("locked", l) } if pons { val!("launches", past.len()) }
    match locked { Some(l) => add("locked", Some(l >= rules.min_locked), "Liquidity lock", if l > 0.0 { "locked for good in Pons' locker: nobody can pull it".into() } else { "not locked: whoever holds the position can pull it".into() }, vec![]), None => add("locked", None, "Liquidity lock", if pons { "Pons locks it for good when the token leaves the curve".into() } else { "not read".into() }, vec![]) }
    if pons { add("launches", Some(past.len() as f64 <= rules.max_launches), "Earlier tokens", if past.is_empty() { "the first token this wallet launched on Pons".into() } else { format!("this wallet launched {} on Pons, {grown} of them left the curve", many(past.len(), "other token")) }, past.iter().rev().take(10).map(|p| p.0.clone()).collect()) } else { add("launches", None, "Earlier tokens", "not read for a token launched elsewhere".into(), vec![]) }
    let open = if pons { Some(true) } else if net.more() { net.api(&format!("/addresses/{token}")).ok().map(|i| i["is_verified"].as_bool() == Some(true)) } else { None };
    add("contract", open, "Contract", match open { Some(true) if pons => "the standard token of Pons, made by its factory".into(), Some(true) => "its source is verified".into(), Some(false) => "the source is not verified: nobody can read what it does".into(), None => "not made by Pons, and its source was not looked up".into() }, vec![]);

    let mut data = serde_json::Map::new(); data.insert("holder_map".into(), hargs); if !largs.is_null() { data.insert("liquidity_check".into(), largs); } data.insert("deployer_trace".into(), json!({"deployer": deployer, "launches": past.iter().map(|p| json!({"token": p.0})).collect::<Vec<_>>(), "rules": {"max_launches": rules.max_launches}}));
    let facts = json!({"values": vals, "supply": supply, "burned_pct": share(burned), "holders": if read { json!(count) } else { J::Null }, "transfers": mv.as_ref().map(|m| m.n), "price_usd": price, "market_cap_usd": mcap, "liquidity_usd": liq, "locked_pct": locked, "curve_pct": progress, "pool": pool, "sqrt": sqrt.0, "token_first": sqrt.1, "pair": other.as_ref().map(|o| o.1.clone()), "deployer": deployer, "launched_at": born, "block": head, "on_pons": pons, "graduated": grad.is_some(), "exempt": exempt, "linked": team, "first_buys": early.iter().map(|(w, b)| json!({"wallet": w, "pct": share(*b)})).collect::<Vec<_>>(), "past": past.len(),
        "map": holders.iter().take(40).map(|h| json!({"address": h.0, "pct": share(h.1), "kind": if h.0 == deployer { "deployer" } else if team.contains(&h.0) { "linked" } else { h.2 }})).collect::<Vec<_>>()});
    let mut facts = facts; facts["risk"] = risk(&facts["values"], &checks, rules);
    Ok(Report { address: token, name, symbol, facts, checks, data })
}

/// How much each rule weighs in the risk: ten in all.
pub const WEIGHTS: [(&str, f64); 7] = [("wallet", 2.0), ("top", 1.5), ("linked", 1.5), ("launch", 2.0), ("liquidity", 1.5), ("locked", 1.0), ("launches", 0.5)];
/// A risk from 1 to 10, measured against the user's own rules, each point said where it comes from. Within a rule a check gives up to half its
/// weight, the closer to the limit the more; past it, the rest, all of it at twice the limit. What could not be read counts half. The same token
/// at the same block always gets the same number: it reads the chain, not the news, and it is no advice to buy or to sell.
pub fn risk(values: &J, checks: &[Check], rules: &Rules) -> J { risk_of(values, &checks.iter().map(|c| json!({"id": c.id, "state": c.state(), "title": c.title, "text": c.text})).collect::<Vec<_>>(), rules) }
/// The same, from the checks of a report as it was kept.
pub fn risk_of(values: &J, checks: &[J], rules: &Rules) -> J {
    let mut lines: Vec<J> = vec![]; let mut sum = 0.0;
    for (id, w) in WEIGHTS {
        let Some(c) = checks.iter().find(|c| c["id"] == id) else { continue }; let limit = rules.list().iter().find(|r| r.0 == id).map_or(0.0, |r| r.2).max(1e-9);
        let read = matches!(c["state"].as_str(), Some("ok" | "flag"));
        let (part, why) = match (read, values[id].as_f64()) {
            (true, Some(v)) => { let r = v / limit; let p = if matches!(id, "liquidity" | "locked") { if r >= 1.0 { 0.5 * (2.0 - r).clamp(0.0, 1.0) } else { 0.5 + 0.5 * (1.0 - r) } } else if r <= 1.0 { 0.5 * r } else { (0.5 + 0.5 * (r - 1.0)).min(1.0) }; (p, c["text"].as_str().unwrap_or("").to_string()) }
            _ => (0.5, "could not be read".to_string()),
        };
        let pts = (w * part * 10.0).round() / 10.0; sum += w * part; lines.push(json!({"id": id, "title": c["title"], "points": pts, "of": w, "why": why}));
    }
    let score = (1.0 + 9.0 * sum / 10.0).round().clamp(1.0, 10.0) as u8;
    json!({"score": score, "lines": lines, "said": format!("Risk {score} of 10, by your rules. It says what the chain shows today: no advice to buy or to sell.")})
}

// ---------- the node, for whoever can send it a text: a computer, or a web page ----------
/// How long to wait before trying again, in milliseconds.
fn pause(n: u32) -> u64 { [500, 500, 1000, 1000, 2000, 4000, 8000, 16_000, 20_000][n.min(8) as usize] }
/// The answer stopped half way.
const CUT: u16 = 1;
/// One request to the node, tried again when it is busy. No address of the caller, no key, nothing about the user.
/// `post` gives the answer, or the status of a refusal, or 0 when nobody answered.
fn ask_node(body: &J, post: &dyn Fn(&str) -> Result<String, u16>, wait: &dyn Fn(u32)) -> Res<J> {
    let b = body.to_string();
    for n in 0..9 {
        match post(&b) {
            Ok(s) => return serde_json::from_str(&s).map_err(|_| "The node sent something that is not JSON".into()),
            Err(c) if c > CUT && (n == 8 || (c < 500 && c != 429)) => return Err(if c == 429 { "The public node of Robinhood Chain is busy. Try again in a minute".into() } else { format!("The node of Robinhood Chain answered {c}") }),
            Err(0) if n >= 4 => return Err("The node of Robinhood Chain could not be reached. Check your connection".into()), Err(_) => wait(n),
        }
    }
    Err("The node of Robinhood Chain does not answer".into())
}
fn answer(v: &J, m: &str) -> Res<J> { if v["error"].is_null() { Ok(v["result"].clone()) } else { Err(format!("{m}: {}", v["error"]["message"].as_str().unwrap_or("refused"))) } }
/// Several questions in one request.
fn ask_many(list: &[(&'static str, J)], node: &dyn Fn(&J) -> Res<J>) -> Vec<Res<J>> {
    if list.is_empty() { return vec![] } let body = J::Array(list.iter().enumerate().map(|(i, (m, p))| json!({"jsonrpc": "2.0", "id": i, "method": m, "params": p})).collect());
    match node(&body) { Err(e) => list.iter().map(|_| Err(e.clone())).collect(), Ok(v) => list.iter().enumerate().map(|(i, (m, _))| answer(v.as_array().and_then(|v| v.iter().find(|x| x["id"] == json!(i))).unwrap_or(&json!({"error": {"message": "no answer"}})), m)).collect() }
}

/// The public node of the chain, politely: it waits when asked to. An explorer is only used when the user gives one:
/// Blockscout's API with their own free key (PYTHIA_EXPLORER_KEY, or `key`), or an instance of their own (PYTHIA_EXPLORER).
#[cfg(feature = "net")]
pub struct Http { pub node: String, explorer: Option<(String, String)>, http: ureq::Agent, /** PYTHIA_RECORD=file keeps every answer, one per line, so that a wrong report can be looked into */ record: Option<std::path::PathBuf> }
#[cfg(feature = "net")]
impl Http {
    pub fn new(key: &str) -> Http {
        let v = |k: &str| std::env::var(k).ok().filter(|s| !s.trim().is_empty()); let key = v("PYTHIA_EXPLORER_KEY").unwrap_or_else(|| key.trim().into());
        Http { node: v("PYTHIA_RPC").unwrap_or_else(|| "https://rpc.mainnet.chain.robinhood.com".into()), explorer: v("PYTHIA_EXPLORER").map(|e| (format!("{e}/api/v2"), key.clone())).or_else(|| (!key.is_empty()).then(|| ("https://api.blockscout.com/4663/api/v2".into(), key.clone()))),
            http: ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(30)).user_agent(concat!("Pythia/", env!("CARGO_PKG_VERSION"), " (+https://pythialearning.fun)")).build(), record: v("PYTHIA_RECORD").map(Into::into) }
    }
    fn keep(&self, q: String, a: &J) { use std::io::Write; if let Some(p) = &self.record { let s = a.to_string(); let a = if s.len() > 300_000 { json!({"entries": a.as_array().map(|v| v.len()), "bytes": s.len()}) } else { a.clone() }; if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) { writeln!(f, "{}", json!({"q": q, "a": a})).ok(); } } }
    fn wait(n: u32) { std::thread::sleep(std::time::Duration::from_millis(pause(n))) }
    fn node(&self, body: &J) -> Res<J> {
        ask_node(body, &|b| match self.http.post(&self.node).set("Content-Type", "application/json").send_string(b) {
            Ok(r) | Err(ureq::Error::Status(400, r)) => { use std::io::Read; let mut s = String::new(); r.into_reader().take(80_000_000).read_to_string(&mut s).map(|_| s).map_err(|_| CUT) }
            Err(ureq::Error::Status(c, _)) => Err(c), Err(_) => Err(0),
        }, &Self::wait)
    }
}
#[cfg(feature = "net")]
fn told(r: &Res<J>) -> J { r.clone().unwrap_or_else(|e| json!({"message": e})) }
#[cfg(feature = "net")]
impl Net for Http {
    fn more(&self) -> bool { self.explorer.is_some() }
    fn api(&self, path: &str) -> Res<J> {
        let Some((base, key)) = &self.explorer else { return Err("no explorer".into()) }; let url = if key.is_empty() { format!("{base}{path}") } else { format!("{base}{path}{}apikey={key}", if path.contains('?') { "&" } else { "?" }) };
        for n in 0..5 {
            // the address holds the key: it is never part of a message
            match self.http.get(&url).call() {
                Ok(r) => { let j: J = r.into_string().ok().and_then(|s| serde_json::from_str(&s).ok()).ok_or("The explorer sent something that is not JSON")?; self.keep(format!("api {path}"), &j); return Ok(j) }
                Err(ureq::Error::Status(401 | 403, _)) => return Err("The explorer refused the key. Check it, or take it out to go without".into()), Err(ureq::Error::Status(c, _)) if n == 4 || (c < 500 && c != 429) => return Err(format!("The explorer answered {c}")), Err(_) if n == 4 => return Err("The explorer could not be reached".into()), Err(_) => Self::wait(n),
            }
        }
        Err("The explorer does not answer".into())
    }
    fn rpc(&self, method: &str, params: J) -> Res<J> { let v = self.node(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": &params}))?; let r = answer(&v, method); self.keep(format!("rpc {method} {params}"), &told(&r)); r }
    fn many(&self, list: Vec<(&'static str, J)>) -> Vec<Res<J>> { let r = ask_many(&list, &|b| self.node(b)); for ((m, p), r) in list.iter().zip(&r) { self.keep(format!("rpc {m} {p}"), &told(r)) } r }
    /// Dollars for one ether, from the public price of an exchange.
    fn ether(&self) -> Res<f64> {
        if let Ok(p) = std::env::var("PYTHIA_ETH_USD") { if let Ok(p) = p.parse() { return Ok(p) } } let get = |u: &str| -> Option<J> { serde_json::from_str(&self.http.get(u).call().ok()?.into_string().ok()?).ok() };
        let p = get("https://api.coinbase.com/v2/prices/ETH-USD/spot").map(|j| f(&j["data"]["amount"])).filter(|p| *p > 0.0).or_else(|| get("https://api.kraken.com/0/public/Ticker?pair=ETHUSD").and_then(|j| j["result"].as_object().and_then(|o| o.values().next().map(|v| f(&v["c"][0]))))).unwrap_or(0.0); self.keep("ether".into(), &json!(p)); Ok(p)
    }
}

/// The same node, for a web page: the browser of the visitor asks it, and the page only carries texts. It runs in a
/// worker, which may wait. Text goes in and comes out as UTF-8 through `alloc` and `out_ptr`.
#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    #[link(wasm_import_module = "env")]
    extern "C" {
        /// Sends a text to the node. Gives the length of the answer, or minus the status of a refusal; -1 when it was cut, i32::MIN when nobody answered.
        fn post(p: *const u8, n: usize) -> i32;
        /// Copies that answer.
        fn fetched(p: *mut u8);
        fn nap(ms: f64);
        /// Dollars for one ether, 0 when nobody knows.
        fn ether() -> f64;
        /// What is being read.
        fn say(p: *const u8, n: usize);
    }
    struct Page;
    impl Page {
        fn node(&self, body: &J) -> Res<J> {
            ask_node(body, &|b| unsafe { let n = post(b.as_ptr(), b.len()); if n == i32::MIN { return Err(0) } if n < 0 { return Err(-n as u16) } let mut v = vec![0u8; n as usize]; fetched(v.as_mut_ptr()); String::from_utf8(v).map_err(|_| CUT) }, &|n| unsafe { nap(pause(n) as f64) })
        }
    }
    impl Net for Page {
        fn rpc(&self, method: &str, params: J) -> Res<J> { answer(&self.node(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))?, method) }
        fn many(&self, list: Vec<(&'static str, J)>) -> Vec<Res<J>> { ask_many(&list, &|b| self.node(b)) }
        fn ether(&self) -> Res<f64> { Ok(unsafe { ether() }) }
    }
    static mut OUT: Vec<u8> = Vec::new();
    #[allow(static_mut_refs)]
    fn give(r: Res<String>) -> i32 { let (ok, s) = match r { Ok(s) => (0, s), Err(e) => (-1, e) }; unsafe { OUT = s.into_bytes() } ok }
    unsafe fn text(p: *const u8, n: usize) -> String { String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned() }
    #[no_mangle] pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n.max(1)); let p = v.as_mut_ptr(); std::mem::forget(v); p }
    #[no_mangle] pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) { drop(Vec::from_raw_parts(p, 0, n.max(1))) }
    #[allow(static_mut_refs)]
    #[no_mangle] pub extern "C" fn out_ptr() -> *const u8 { unsafe { OUT.as_ptr() } }
    #[allow(static_mut_refs)]
    #[no_mangle] pub extern "C" fn out_len() -> usize { unsafe { OUT.len() } }
    /// The rules everybody starts with: [name, meaning, value].
    #[no_mangle] pub extern "C" fn rules() -> i32 { give(Ok(json!(Rules::default().list()).to_string())) }
    /// Reads a token. In: {"token", "rules": {name: value}, "block": number or null}. Out: the report, as `pythia check --json` gives it.
    #[no_mangle] pub unsafe extern "C" fn check_token(p: *const u8, n: usize) -> i32 {
        give(serde_json::from_str::<J>(&text(p, n)).map_err(|_| "not a question".to_string()).and_then(|q| check_at(&Page, q["token"].as_str().unwrap_or(""), &Rules::from_json(&q["rules"]), q["block"].as_u64(), &mut |s| say(s.as_ptr(), s.len()))).map(|r| r.to_json().to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const T: &str = "0x7070707070707070707070707070707070707070"; const D: &str = "0xd1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1"; const A: &str = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"; const B: &str = "0x1111111111111111111111111111111111111111"; const C: &str = "0x2222222222222222222222222222222222222222"; const E: &str = "0x5555555555555555555555555555555555555555";
    const CUR: &str = "0xcccccccccccccccccccccccccccccccccccccccc"; const SMALL: &str = "0x3333333333333333333333333333333333333333"; const BUSY: &str = "0x4444444444444444444444444444444444444444"; const BURN: &str = "0x000000000000000000000000000000000000dead";
    /// A chain of a few answers, in the shape the real ones have: a supply of a billion, of which E gave a part to C.
    struct Fake { graduated: bool, more: bool, most: usize }
    fn w(x: f64) -> String { format!("{:064x}", x as u128) }
    fn text(s: &str) -> String { format!("0x{}{}{:0<64}", w(32.0), w(s.len() as f64), tohex(s.as_bytes())) }
    impl Net for Fake {
        fn ether(&self) -> Res<f64> { Ok(2000.0) }
        fn more(&self) -> bool { self.more }
        fn api(&self, p: &str) -> Res<J> {
            assert!(self.more); Ok(if p.ends_with("/counters") { json!({"transactions_count": if p.contains(BUSY) { "900000" } else { "12" }}) }
            else if p.contains("/transactions?") { let a = &p[11..53]; let (from, t) = match a { D | A => (BUSY, "2026-01-02T03:04:05.000000Z"), _ => (SMALL, "2026-01-01T10:00:00.000000Z") }; json!({"items": [{"from": {"hash": from}, "to": {"hash": a}, "value": "60000000000000000", "timestamp": t}]}) }
            else { return Err(format!("no {p}")) })
        }
        fn rpc(&self, m: &str, p: J) -> Res<J> {
            let n = |i: u64| json!(format!("0x{i:x}")); let at = SINCE + 100; let l = |a: &str, t: Vec<String>, d: String| json!({"address": a, "topics": t, "data": format!("0x{d}"), "blockNumber": n(at), "transactionHash": if t[0] == GRADUATED { "0xgrad" } else { "0xlaunch" }});
            Ok(match m {
                "eth_blockNumber" => n(SINCE + 1000), "eth_getBlockByNumber" => json!({"timestamp": "0x6b000000"}), "eth_getBalance" => json!(format!("0x{:x}", 2_100_000_000_000_000_000u128)),
                "eth_getCode" => { let a = low(&p[0]); json!(if [T, CUR, POOLS, LOCKER].contains(&a.as_str()) { "0x6080604052" } else if a == B { "0xef01001234" } else { "0x" }) }
                "eth_getTransactionReceipt" if p[0] == "0xlaunch" => json!({"from": D, "blockNumber": n(at), "logs": [l(CUR, vec![EXEMPTED.into(), pad(D)], String::new()), l(CUR, vec![EXEMPTED.into(), pad(A)], String::new()), l(T, vec![EXEMPTED.into(), pad(B)], String::new())]}),
                "eth_getTransactionReceipt" => json!({"logs": [l(POOLS, vec![POOL.into(), format!("0x{:064x}", 7), pad(ZERO), pad(T)], String::new()), l(LOCKER, vec![LOCKED.into(), pad(T), pad("0x1")], String::new())]}),
                "eth_getLogs" => match (p[0]["topics"][0].as_str().unwrap(), low(&p[0]["address"]).as_str()) {
                    (LAUNCHED, FACTORY) => json!([l(FACTORY, vec![LAUNCHED.into(), pad(T), pad(CUR), pad(D)], w(0.0) + &w(0.0) + &w(4.2e18))]),
                    (CURVE_BUY, CUR) => json!([l(CUR, vec![CURVE_BUY.into(), pad(B), pad(D)], w(1e16) + &w(1e25)), l(CUR, vec![CURVE_BUY.into(), pad(B), pad(A)], w(1e16) + &w(6e25))]),
                    (GRADUATED, FACTORY) if self.graduated && !p[0]["topics"][1].is_array() => json!([l(FACTORY, vec![GRADUATED.into(), pad(T)], String::new())]),
                    (TRANSFER, T) => { // ten transfers, one block each; the node refuses to send more than `most` at once
                        let mv = |f: &str, t: &str, x: f64| l(T, vec![TRANSFER.into(), pad(f), pad(t)], format!("{:064x}", x as u128 * 10u128.pow(18))); let all = [mv(ZERO, CUR, 1e9), mv(CUR, D, 1e7), mv(CUR, A, 6e7), mv(A, CUR, 6e7), mv(CUR, B, 7e7), mv(CUR, E, 8e7), mv(E, C, 5e7), mv(CUR, POOLS, 2e8), mv(D, BURN, 1e7), mv(E, POOLS, 3e7)];
                        let (a, b) = (block(&p[0]["fromBlock"]), block(&p[0]["toBlock"])); let v: Vec<J> = all.into_iter().enumerate().filter(|(i, _)| (a..=b).contains(&(at + *i as u64))).map(|x| x.1).collect(); if v.len() > self.most { return Err("eth_getLogs: logs matched by query exceeds limit of 10000".into()) } json!(v) }
                    _ => json!([]) },
                "eth_call" => match p[0]["data"].as_str().unwrap() { "0x06fdde03" => json!(text("Te\u{1b}[31mst")), "0x95d89b41" => json!(text("TST")), "0x313ce567" => json!(format!("0x{}", w(18.0))), "0x18160ddd" => json!(format!("0x{}", w(1e27))), "0x0dfe1681" => return Err("execution reverted".into()),
                    d => { let mut k = vec![0u8; 31]; k.push(7); k.extend([0u8; 31]); k.push(6); json!(format!("0x{}", w(if d.ends_with(&tohex(&keccak(&k))) { 10_000f64 * 2f64.powi(96) } else { 4e22 }))) } }, // the slot, then the depth three further
                _ => return Err(m.into()),
            })
        }
    }
    #[test]
    fn a_busy_node_is_asked_again_and_a_refusal_is_said() {
        use std::cell::RefCell; let run = |answers: Vec<Result<&str, u16>>| { let (left, waited) = (RefCell::new(answers), RefCell::new(vec![])); let r = ask_node(&json!({}), &|_| left.borrow_mut().remove(0).map(String::from), &|n| waited.borrow_mut().push(pause(n))); (r, waited.into_inner()) };
        let (r, w) = run(vec![Err(429), Err(503), Err(CUT), Ok("{\"result\": 1}")]); assert_eq!((r.unwrap()["result"].as_u64(), w), (Some(1), vec![500, 500, 1000]));
        assert!(run(vec![Err(403)]).0.unwrap_err().ends_with("answered 403")); assert!(run(vec![Err(429); 9]).0.unwrap_err().contains("busy")); assert!(run(vec![Err(0); 9]).0.unwrap_err().contains("could not be reached")); assert!(run(vec![Ok("<html>")]).0.unwrap_err().contains("not JSON"));
        // the answers of one request come back in any order, and one that is missing is an error of its own
        let r = ask_many(&[("a", json!([])), ("b", json!([])), ("c", json!([]))], &|q| { assert_eq!(q.as_array().unwrap().len(), 3); Ok(json!([{"id": 2, "error": {"message": "no"}}, {"id": 0, "result": "x"}])) }); assert_eq!(r, vec![Ok(json!("x")), Err("b: no answer".into()), Err("c: no".into())]);
    }
    #[test]
    fn the_risk_says_where_each_point_comes_from() {
        let r = check(&Fake { graduated: true, more: false, most: 100 }, T, &Rules::default(), &mut |_| {}).unwrap(); let k = &r.facts["risk"]; let n = k["score"].as_u64().unwrap();
        assert!((1..=10).contains(&n)); let l = k["lines"].as_array().unwrap(); assert_eq!(l.len(), 7); assert!(l.iter().all(|x| x["why"].as_str().is_some_and(|w| !w.is_empty())));
        let w = |id: &str| l.iter().find(|x| x["id"] == id).unwrap()["points"].as_f64().unwrap(); assert!(w("wallet") > 1.0 && w("wallet") <= 2.0, "a broken rule gives more than half its weight"); assert!(w("linked") <= 0.75);
        let again = check(&Fake { graduated: true, more: false, most: 100 }, T, &Rules::default(), &mut |_| {}).unwrap(); assert_eq!(again.facts["risk"], r.facts["risk"], "the same chain, the same number");
        let loose = Rules { max_wallet: 50.0, max_top: 90.0, max_launch: 50.0, ..Rules::default() }; let easy = check(&Fake { graduated: true, more: false, most: 100 }, T, &loose, &mut |_| {}).unwrap();
        assert!(easy.facts["risk"]["score"].as_u64().unwrap() < n, "looser rules, a lower risk"); assert!(k["said"].as_str().unwrap().contains("no advice"));
    }
    #[test]
    fn the_node_alone_is_enough() {
        for most in [100, 3] { // whole, then in pieces
            let r = check(&Fake { graduated: true, more: false, most }, &format!("look https://x.y/token/{T}?a=1"), &Rules::default(), &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone(); println!("{}{}", r.text(), r.verdict());
            assert_eq!((r.name.as_str(), r.symbol.as_str()), ("Te[31mst", "TST")); // a name cannot write on the terminal
            assert_eq!(c("wallet").ok, Some(false)); assert!(c("wallet").text.contains("7.00%")); // the pool, the curve and the burnt tokens are not wallets
            assert_eq!(c("linked").ok, Some(true)); assert!(c("linked").text.contains("none seen among") && c("linked").text.contains("transfers alone"), "{}", c("linked").text); // E gave to C, and holds nothing any more
            assert_eq!(c("launch").ok, Some(false)); assert!(c("launch").text.contains("exempts 1 other wallet") && c("launch").text.contains("bought 6.00%") && c("launch").text.contains("none of it left"), "{}", c("launch").text);
            assert_eq!(c("locked").ok, Some(true)); assert_eq!(c("launches").ok, Some(true)); assert_eq!(c("contract").ok, Some(true)); assert_eq!((r.facts["holders"].as_u64(), r.facts["transfers"].as_u64()), (Some(5), Some(10))); // C, B, the burn, the pool, what the curve kept
            // depth 4e22 at 10,000 tokens to the square root: 4 ether on one side, 1e8 tokens to the ether
            assert!((r.facts["liquidity_usd"].as_f64().unwrap() - 16000.0).abs() < 1.0 && (r.facts["market_cap_usd"].as_f64().unwrap() - 19800.0).abs() < 5.0, "{}", r.facts); assert_eq!(r.facts["linked"], json!([A]));
        }
    }
    #[test]
    fn an_explorer_adds_where_the_money_came_from_and_busy_wallets_link_nobody() {
        let r = check(&Fake { graduated: true, more: true, most: 100 }, T, &Rules::default(), &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone();
        assert_eq!(c("linked").ok, Some(false)); assert!(c("linked").text.contains("2 wallets hold 12.0%") && c("linked").text.contains("the same wallet"), "{}", c("linked").text); // B and C, funded by the same small wallet
        assert!(c("launch").text.contains("same seconds"), "{}", c("launch").text); assert_eq!(r.facts["linked"], json!([A])); // D and A share a busy wallet: that links nobody, the launch does
    }
    #[test]
    fn on_the_curve_nothing_is_guessed() {
        let fake = |most| Fake { graduated: false, more: false, most }; let mut rules = Rules::default(); rules.set("wallet", 8.0).unwrap(); let r = check(&fake(100), T, &rules, &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone();
        assert_eq!(c("wallet").ok, Some(true)); assert_eq!(c("liquidity").ok, None); assert!(c("liquidity").text.contains("50.0% of the way")); assert_eq!(c("locked").ok, None); assert!(r.verdict().contains("could not be checked")); assert_eq!(c("deployer").state(), "note");
        assert_eq!(Rules::from_json(&rules.to_json()), rules); assert!(check(&fake(100), "hello", &rules, &mut |_| {}).is_err()); assert_eq!(when("2026-12-25T00:00:00.000000Z"), Some(1798156800));
        let r = check(&fake(0), T, &rules, &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone(); assert_eq!((c("wallet").ok, c("top").ok, c("linked").ok, c("launch").ok), (None, None, None, Some(false))); assert!(r.facts["holders"].is_null() && r.facts["values"]["wallet"].is_null()); // too many transfers: said, not guessed
    }
}
